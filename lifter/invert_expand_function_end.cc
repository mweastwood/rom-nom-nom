#include "lifter/invert_expand_function_end.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "core/c_ast.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/expand_function_end_model.h"
#include "lifter/pipeline_search.h"

namespace rom_nom_nom::lifter {
namespace {

using expand_function_end_model::ExpandFunctionEndReplayResult;
using expand_function_end_model::ExpandFunctionEndTargetConfig;
using expand_function_end_model::VerifyExpandFunctionEndReplay;

inline constexpr uint8_t kExpandFunctionEndChoiceNamespace = 0xD2;

enum class ExpandFunctionEndChoiceKind : uint8_t {
  kRetainCoalescedEndLabel = 1,
  kObeyRegdeclsParmUseCount = 2,
};

// Namespaces Step 55 choice IDs with top byte `0xD2` on
// `PipelineStage::kStage13Expand` (disjoint from Step 54's `0xD1` and
// Steps 56..67's `0xD3..0xDD`).
uint64_t MakeExpandFunctionEndChoiceId(size_t input_block_idx, size_t sub_idx,
                                       ExpandFunctionEndChoiceKind kind) {
  return (uint64_t{kExpandFunctionEndChoiceNamespace} << 56) |
         ((static_cast<uint64_t>(input_block_idx) & 0xFFFFFFULL) << 32) |
         ((static_cast<uint64_t>(sub_idx) & 0xFFFFFFULL) << 8) | static_cast<uint64_t>(kind);
}

ConflictWitness MakeGlobalConflict(std::string reason) {
  ConflictWitness w;
  w.failing_stage = PipelineStage::kStage13Expand;
  w.is_global_conflict = true;
  w.reason = std::move(reason);
  return w;
}

ConflictWitness MakeBlocksConflict(absl::btree_set<size_t> blamed_blocks, std::string reason) {
  ConflictWitness w;
  w.failing_stage = PipelineStage::kStage13Expand;
  w.is_global_conflict = blamed_blocks.empty();
  w.blamed_blocks = std::move(blamed_blocks);
  w.reason = std::move(reason);
  return w;
}

bool IsValidRegNoteKind(RtlMachineMode kind) {
  switch (kind) {
    case RtlMachineMode::kRegDead:
    case RtlMachineMode::kRegUnused:
    case RtlMachineMode::kRegInc:
    case RtlMachineMode::kRegEquiv:
    case RtlMachineMode::kRegEqual:
    case RtlMachineMode::kRegNonneg:
    case RtlMachineMode::kRegNoConflict:
    case RtlMachineMode::kRegLibcall:
    case RtlMachineMode::kRegRetval:
    case RtlMachineMode::kRegWas0:
    case RtlMachineMode::kRegCcSetter:
    case RtlMachineMode::kRegCcUser:
    case RtlMachineMode::kRegLabel:
    case RtlMachineMode::kRegDepAnti:
    case RtlMachineMode::kRegDepOutput:
      return true;
    default:
      return false;
  }
}

bool HasOutOfRangeRegno(const RtlExpr& expr, int64_t* bad_regno) {
  bool bad = false;
  expr.Visit([&](const RtlExpr& node) {
    if (!bad && node.op == RtlOp::kReg &&
        (node.int_val < 0 || node.int_val >= std::numeric_limits<int>::max())) {
      bad = true;
      if (bad_regno != nullptr) {
        *bad_regno = node.int_val;
      }
    }
  });
  return bad;
}

std::string LabelRefTokenOf(const RtlExpr& label_ref) {
  if (!label_ref.str_val.empty()) {
    return label_ref.str_val;
  }
  return absl::StrCat(label_ref.int_val);
}

bool IsJumpPatternAst(const RtlExpr& pat) {
  if (pat.op == RtlOp::kReturn) {
    return true;
  }
  if (pat.IsSet() && pat.SetDest().op == RtlOp::kPc) {
    return true;
  }
  if (pat.op == RtlOp::kParallel && !pat.children.empty()) {
    const RtlExpr& first = pat.children[0];
    return first.op == RtlOp::kReturn || (first.IsSet() && first.SetDest().op == RtlOp::kPc);
  }
  return false;
}

bool IsConditionalJumpAst(const RtlExpr& pat) {
  const RtlExpr* main_pat = &pat;
  if (pat.op == RtlOp::kParallel && !pat.children.empty()) {
    main_pat = &pat.children[0];
  }
  return main_pat->IsSet() && main_pat->SetDest().op == RtlOp::kPc &&
         main_pat->SetSrc().op == RtlOp::kIfThenElse;
}

bool IsTableJumpPatternAst(const RtlExpr& pat) {
  if (pat.op != RtlOp::kParallel) {
    return false;
  }
  bool has_pc_reg = false;
  bool has_use_label = false;
  for (const RtlExpr& child : pat.children) {
    if (child.IsSet() && child.SetDest().op == RtlOp::kPc && child.SetSrc().op == RtlOp::kReg) {
      has_pc_reg = true;
    } else if (child.op == RtlOp::kUse && child.children.size() == 1 &&
               child.children[0].op == RtlOp::kLabelRef) {
      has_use_label = true;
    }
  }
  return has_pc_reg && has_use_label;
}

bool ExprReferencesLabelToken(const RtlExpr& expr, std::string_view token) {
  bool found = false;
  expr.Visit([&](const RtlExpr& node) {
    if (!found && node.op == RtlOp::kLabelRef && LabelRefTokenOf(node) == token) {
      found = true;
    }
  });
  return found;
}

struct ParsedPostInsn {
  bool is_loop_note = false;
  RtlPatternAndNotes pn;
  bool has_explicit_call_fusage = false;
};

struct ParsedPostCfg {
  std::vector<std::vector<ParsedPostInsn>> blocks;
  std::vector<std::string> block_canonical_labels;
  absl::btree_set<std::string> valid_canonical_labels;
};

bool ValidateSideband(const RtlSidebandState& sideband, ConflictWitness* conflict) {
  if (sideband.max_regno < 0) {
    *conflict =
        MakeGlobalConflict(absl::StrFormat("Negative sideband max_regno (%d)", sideband.max_regno));
    return false;
  }
  auto check_regno = [&](int r, std::string_view field) -> bool {
    if (r < 0 || r >= std::numeric_limits<int>::max()) {
      *conflict =
          MakeGlobalConflict(absl::StrFormat("Out-of-range sideband %s regno (%d)", field, r));
      return false;
    }
    return true;
  };
  for (int r : sideband.pointer_regnos) {
    if (!check_regno(r, "pointer_regnos")) return false;
  }
  for (const auto& [r, _] : sideband.reg_renumber) {
    if (!check_regno(r, "reg_renumber")) return false;
  }
  for (const auto& [r, _] : sideband.reg_n_refs) {
    if (!check_regno(r, "reg_n_refs")) return false;
  }
  for (const auto& [r, _] : sideband.reg_n_sets) {
    if (!check_regno(r, "reg_n_sets")) return false;
  }
  for (const auto& [r, _] : sideband.reg_n_deaths) {
    if (!check_regno(r, "reg_n_deaths")) return false;
  }
  for (const auto& [r, _] : sideband.reg_live_length) {
    if (!check_regno(r, "reg_live_length")) return false;
  }
  for (const auto& [r, _] : sideband.reg_n_calls_crossed) {
    if (!check_regno(r, "reg_n_calls_crossed")) return false;
  }
  for (const auto& [_, live_set] : sideband.basic_block_live_at_start) {
    for (int r : live_set) {
      if (!check_regno(r, "basic_block_live_at_start")) return false;
    }
  }
  return true;
}

bool ValidateAndParsePostCfg(const RtlControlFlowGraph& post_cfg_x, ParsedPostCfg* out,
                             ConflictWitness* conflict) {
  const size_t n_blocks = post_cfg_x.rpo_blocks.size();
  if (n_blocks == 0) {
    *conflict = MakeGlobalConflict("Empty CFG for InvertExpandFunctionEnd");
    return false;
  }
  if (!ValidateSideband(post_cfg_x.sideband, conflict)) {
    return false;
  }

  out->blocks.clear();
  out->blocks.resize(n_blocks);
  out->block_canonical_labels.assign(n_blocks, "");
  out->valid_canonical_labels.clear();

  size_t next_label_idx = 0;
  for (size_t b = 0; b < n_blocks; ++b) {
    const RtlBasicBlock& blk = post_cfg_x.rpo_blocks[b];
    if (blk.has_label) {
      std::string lbl = absl::StrCat("L", next_label_idx++);
      out->block_canonical_labels[b] = lbl;
      out->valid_canonical_labels.insert(std::move(lbl));
    }
    for (size_t s : blk.successors) {
      if (s >= n_blocks) {
        *conflict = MakeBlocksConflict(
            {b}, absl::StrFormat("Block %zu has out-of-range successor %zu (n_blocks=%zu)", b, s,
                                 n_blocks));
        return false;
      }
    }
    for (size_t t : blk.addr_vec_targets) {
      if (t >= n_blocks) {
        *conflict = MakeBlocksConflict(
            {b}, absl::StrFormat("Block %zu has out-of-range addr_vec_target %zu (n_blocks=%zu)", b,
                                 t, n_blocks));
        return false;
      }
    }

    auto& dst_insns = out->blocks[b];
    dst_insns.reserve(blk.instructions.size());
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      ParsedPostInsn item;
      const bool rtl_is_loop_note =
          (i < blk.rtl_insns.size() && blk.rtl_insns[i].loop_note_kind.has_value());
      if (rtl_is_loop_note || ParseRtlLoopNoteKind(blk.instructions[i]).has_value()) {
        item.is_loop_note = true;
        dst_insns.push_back(std::move(item));
        continue;
      }
      absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(blk.instructions[i]);
      if (!pn.ok()) {
        *conflict =
            MakeBlocksConflict({b}, absl::StrFormat("Malformed RTL in block %zu insn %zu: %s", b, i,
                                                    pn.status().message()));
        return false;
      }
      int64_t bad_regno = -1;
      if (HasOutOfRangeRegno(pn->pattern, &bad_regno)) {
        *conflict =
            MakeBlocksConflict({b}, absl::StrFormat("Out-of-range regno %lld in block %zu insn %zu",
                                                    static_cast<long long>(bad_regno), b, i));
        return false;
      }
      for (const RtlRegNote& note : pn->reg_notes) {
        if (!IsValidRegNoteKind(note.kind)) {
          *conflict = MakeBlocksConflict(
              {b}, absl::StrFormat("Invalid REG_NOTE kind in block %zu insn %zu", b, i));
          return false;
        }
        if (HasOutOfRangeRegno(note.datum, &bad_regno)) {
          *conflict = MakeBlocksConflict(
              {b}, absl::StrFormat("Out-of-range REG_NOTE regno %lld in block %zu insn %zu",
                                   static_cast<long long>(bad_regno), b, i));
          return false;
        }
      }
      if (i < blk.rtl_insns.size() && blk.rtl_insns[i].has_explicit_call_fusage) {
        pn->has_explicit_call_fusage = true;
        pn->call_fusage = blk.rtl_insns[i].call_fusage;
      }
      item.has_explicit_call_fusage = pn->has_explicit_call_fusage;
      if (item.has_explicit_call_fusage) {
        for (const RtlExpr& u : pn->call_fusage) {
          if (HasOutOfRangeRegno(u, &bad_regno)) {
            *conflict = MakeBlocksConflict(
                {b}, absl::StrFormat("Out-of-range call_fusage regno %lld in block %zu insn %zu",
                                     static_cast<long long>(bad_regno), b, i));
            return false;
          }
        }
      }
      item.pn = std::move(*pn);
      dst_insns.push_back(std::move(item));
    }
    if (!dst_insns.empty() && !dst_insns.back().is_loop_note &&
        IsTableJumpPatternAst(dst_insns.back().pn.pattern)) {
      out->valid_canonical_labels.insert(absl::StrCat("L", next_label_idx++));
    }
  }

  // Verify every `(label_ref <tok>)` refers to an emitted canonical `L<k>` label.
  for (size_t b = 0; b < n_blocks; ++b) {
    for (size_t i = 0; i < out->blocks[b].size(); ++i) {
      const ParsedPostInsn& insn = out->blocks[b][i];
      if (insn.is_loop_note) {
        continue;
      }
      std::string bad_tok;
      auto check_expr = [&](const RtlExpr& expr) {
        expr.Visit([&](const RtlExpr& node) {
          if (bad_tok.empty() && node.op == RtlOp::kLabelRef) {
            const std::string tok = LabelRefTokenOf(node);
            if (!out->valid_canonical_labels.contains(tok)) {
              bad_tok = tok;
            }
          }
        });
      };
      check_expr(insn.pn.pattern);
      for (const RtlRegNote& note : insn.pn.reg_notes) {
        check_expr(note.datum);
      }
      for (const RtlExpr& fu : insn.pn.call_fusage) {
        check_expr(fu);
      }
      if (!bad_tok.empty()) {
        *conflict = MakeBlocksConflict(
            {b}, absl::StrFormat("Non-canonical or un-emitted label_ref '%s' in block %zu insn %zu",
                                 bad_tok, b, i));
        return false;
      }
    }
  }
  return true;
}

bool IsStrictIntegratedV0Reg(const RtlExpr& expr, RtlMachineMode pmode) {
  return expr.op == RtlOp::kReg && !expr.IsArgPointerReg() && expr.int_val == 2 &&
         expr.mode == pmode && expr.flags.integrated && !expr.flags.in_struct &&
         !expr.flags.volatil && !expr.flags.unchanging && !expr.flags.frame_related;
}

bool IsStructReturnPtrPseudo72(const RtlExpr& expr, RtlMachineMode pmode) {
  // Require pseudo `72`, `Pmode`, and `volatil == true` (`/v`, `REG_USERVAR_P`).
  // Allow sticky `/s`, `/u`, `/i` flags from `ParseRtx` canonical pseudo sharing
  // (`gcc_context.cc:2705-2720`); `VerifyExpandFunctionEndReplay` enforces exact
  // bit-for-bit flag parity with `body_cfg`.
  return expr.op == RtlOp::kReg && !expr.IsArgPointerReg() &&
         expr.int_val == kMipsFirstUserPseudoRegister && expr.mode == pmode && expr.flags.volatil &&
         !expr.flags.frame_related;
}

bool ValidateAndClassifyReturnBlock(const RtlControlFlowGraph& post_cfg_x,
                                    const ParsedPostCfg& parsed, RtlMachineMode pmode,
                                    bool* out_returns_struct, ConflictWitness* conflict) {
  const size_t last_idx = post_cfg_x.rpo_blocks.size() - 1;
  const RtlBasicBlock& b_end = post_cfg_x.rpo_blocks[last_idx];
  const auto& insns = parsed.blocks[last_idx];

  if (!b_end.has_label) {
    *conflict = MakeBlocksConflict(
        {last_idx},
        absl::StrFormat("Trailing block %zu is missing required return_label", last_idx));
    return false;
  }
  if (b_end.has_trailing_barrier) {
    *conflict = MakeBlocksConflict(
        {last_idx}, absl::StrFormat("Trailing return block %zu has trailing barrier", last_idx));
    return false;
  }
  if (!b_end.successors.empty()) {
    *conflict = MakeBlocksConflict(
        {last_idx}, absl::StrFormat("Trailing return block %zu has outgoing successors", last_idx));
    return false;
  }
  if (!b_end.addr_vec_targets.empty()) {
    *conflict = MakeBlocksConflict(
        {last_idx}, absl::StrFormat("Trailing return block %zu has addr_vec_targets", last_idx));
    return false;
  }

  if (insns.empty()) {
    *out_returns_struct = false;
    return true;
  }

  if (insns.size() == 2 && !insns[0].is_loop_note && !insns[1].is_loop_note &&
      insns[0].pn.reg_notes.empty() && insns[1].pn.reg_notes.empty() &&
      !insns[0].has_explicit_call_fusage && !insns[1].has_explicit_call_fusage) {
    const RtlExpr& p0 = insns[0].pn.pattern;
    const RtlExpr& p1 = insns[1].pn.pattern;
    if (p0.IsSet() && IsStrictIntegratedV0Reg(p0.SetDest(), pmode) &&
        IsStructReturnPtrPseudo72(p0.SetSrc(), pmode) && p1.op == RtlOp::kUse &&
        p1.children.size() == 1 && IsStrictIntegratedV0Reg(p1.children[0], pmode)) {
      *out_returns_struct = true;
      return true;
    }
  }

  *conflict = MakeBlocksConflict(
      {last_idx}, absl::StrFormat("Trailing return block %zu instructions are not in the image of "
                                  "expand_function_end",
                                  last_idx));
  return false;
}

bool HasNonReturnJumpRefToEndBlock(const RtlControlFlowGraph& post_cfg_x,
                                   const ParsedPostCfg& parsed) {
  const size_t last_idx = post_cfg_x.rpo_blocks.size() - 1;
  const std::string_view end_label = parsed.block_canonical_labels[last_idx];
  for (size_t b = 0; b < last_idx; ++b) {
    const RtlBasicBlock& blk = post_cfg_x.rpo_blocks[b];
    for (size_t t : blk.addr_vec_targets) {
      if (t == last_idx) {
        return true;
      }
    }
    const auto& insns = parsed.blocks[b];
    if (!insns.empty() && !insns.back().is_loop_note &&
        IsConditionalJumpAst(insns.back().pn.pattern) &&
        ExprReferencesLabelToken(insns.back().pn.pattern, end_label)) {
      for (size_t s : blk.successors) {
        if (s != last_idx) {
          return true;
        }
      }
    }
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].is_loop_note) {
        continue;
      }
      if ((i + 1 < insns.size() || !IsJumpPatternAst(insns[i].pn.pattern)) &&
          ExprReferencesLabelToken(insns[i].pn.pattern, end_label)) {
        return true;
      }
      for (const RtlRegNote& note : insns[i].pn.reg_notes) {
        if (ExprReferencesLabelToken(note.datum, end_label)) {
          return true;
        }
      }
    }
  }
  return false;
}

struct TrailingUseInfo {
  int regno = 0;
  RtlMachineMode mode = RtlMachineMode::kSi;
  RtlFlags flags;

  bool operator==(const TrailingUseInfo& other) const {
    return regno == other.regno && mode == other.mode && flags == other.flags;
  }
  bool operator!=(const TrailingUseInfo& other) const { return !(*this == other); }
};

struct ObeyUseCandidate {
  size_t k = 0;  // Ascending parameter USEs `72..72+k-1`.
  std::vector<TrailingUseInfo> parm_uses;
  std::vector<TrailingUseInfo> save_expr_uses;
  std::vector<int> save_expr_regnos;
  size_t save_expr_birth_insn_index = 0;
};

std::optional<TrailingUseInfo> ExtractPlainPseudoUseInfo(const ParsedPostInsn& insn) {
  if (insn.is_loop_note || !insn.pn.reg_notes.empty() || insn.has_explicit_call_fusage) {
    return std::nullopt;
  }
  const RtlExpr& pat = insn.pn.pattern;
  if (pat.op != RtlOp::kUse || pat.children.size() != 1) {
    return std::nullopt;
  }
  const RtlExpr& reg = pat.children[0];
  if (reg.op != RtlOp::kReg || reg.IsArgPointerReg() ||
      reg.int_val < kMipsFirstUserPseudoRegister) {
    return std::nullopt;
  }
  return TrailingUseInfo{
      .regno = static_cast<int>(reg.int_val),
      .mode = reg.mode,
      .flags = reg.flags,
  };
}

// Finds the matching reversed `use_variable_after(..., parm_birth_insn)` run
// `[save_expr_uses.back(), ..., save_expr_uses.front()]` inside block 0
// (`function.c:5328-5332`). When `n_blocks == 2`, restricts the search to the
// prefix strictly before `max_b0_end` so birth USEs never overlap trailing USEs.
std::optional<size_t> FindReversedSaveExprBirthRunInBlock0(
    const ParsedPostCfg& parsed, absl::Span<const TrailingUseInfo> save_expr_uses,
    size_t max_b0_end) {
  const size_t s = save_expr_uses.size();
  if (s == 0 || parsed.blocks.empty() || max_b0_end < s) {
    return std::nullopt;
  }
  const auto& b0 = parsed.blocks[0];
  const size_t limit = std::min(b0.size(), max_b0_end);
  if (limit < s) {
    return std::nullopt;
  }
  for (size_t pos = 0; pos + s <= limit; ++pos) {
    bool all_match = true;
    for (size_t j = 0; j < s; ++j) {
      const std::optional<TrailingUseInfo> info = ExtractPlainPseudoUseInfo(b0[pos + j]);
      if (!info.has_value() || *info != save_expr_uses[s - 1 - j]) {
        all_match = false;
        break;
      }
    }
    if (all_match) {
      return pos;
    }
  }
  return std::nullopt;
}

// Collects all mathematically feasible `-O0` (`obey_regdecls`) trailing USE
// decompositions of `B_{last_idx - 1}` (`function.c:5320-5335`):
//  1. Paired `save_expr_regs` decompositions (`s >= 1`) whose exact reversed
//     `use_variable_after(..., parm_birth_insn)` birth run appears in `B0`
//     (covering both `m >= 1` ascending `72..72+m-1` + `s` save_expr USEs and
//     `m == 0` when `k_min == 0`).
//  2. Pure ascending parameter USE suffix `72..72+m-1` (`s == 0`, `m >= max(1, k_min)`).
//  3. Zero-strip baseline (`k == 0, s == 0`, only when `k_min == 0`).
// Paired `save_expr_regs` candidates come first so a verified birth/end pair
// (including when a `SAVE_EXPR` reg equals `max_parm_reg`) is preferred and
// never masked by Step 2.
std::vector<ObeyUseCandidate> CollectFeasibleObeyUseCandidates(
    const RtlControlFlowGraph& post_cfg_x, const ParsedPostCfg& parsed, size_t k_min) {
  std::vector<ObeyUseCandidate> out;
  const size_t n_blocks = post_cfg_x.rpo_blocks.size();
  if (n_blocks < 2) {
    return out;
  }
  const size_t prev_idx = n_blocks - 2;
  const RtlBasicBlock& prev_blk = post_cfg_x.rpo_blocks[prev_idx];
  const auto& prev_insns = parsed.blocks[prev_idx];

  std::vector<TrailingUseInfo> tail_uses;
  if (!prev_blk.has_trailing_barrier && !prev_insns.empty() &&
      (prev_insns.back().is_loop_note || !IsJumpPatternAst(prev_insns.back().pn.pattern))) {
    for (size_t k = prev_insns.size(); k > 0; --k) {
      const std::optional<TrailingUseInfo> info = ExtractPlainPseudoUseInfo(prev_insns[k - 1]);
      if (!info.has_value()) {
        break;
      }
      tail_uses.push_back(*info);
    }
    std::reverse(tail_uses.begin(), tail_uses.end());
  }

  auto make_save_expr_cand = [&](size_t parm_start, size_t m, size_t se_start, size_t birth_pos) {
    ObeyUseCandidate cand;
    cand.k = m;
    cand.parm_uses.assign(tail_uses.begin() + static_cast<ptrdiff_t>(parm_start),
                          tail_uses.begin() + static_cast<ptrdiff_t>(parm_start + m));
    cand.save_expr_uses.assign(tail_uses.begin() + static_cast<ptrdiff_t>(se_start),
                               tail_uses.end());
    cand.save_expr_regnos.reserve(cand.save_expr_uses.size());
    for (const TrailingUseInfo& u : cand.save_expr_uses) {
      cand.save_expr_regnos.push_back(u.regno);
    }
    cand.save_expr_birth_insn_index = birth_pos;
    return cand;
  };

  // 1a. Ascending `72..72+m-1` (`m >= max(1, k_min)`) + `s >= 1` paired `save_expr_regs`.
  for (size_t start = 0; start < tail_uses.size(); ++start) {
    if (tail_uses[start].regno != kMipsFirstUserPseudoRegister) {
      continue;
    }
    size_t max_m = 1;
    while (start + max_m < tail_uses.size() &&
           tail_uses[start + max_m].regno ==
               kMipsFirstUserPseudoRegister + static_cast<int>(max_m)) {
      ++max_m;
    }
    const size_t min_m = std::max<size_t>(1, k_min);
    for (size_t m = max_m; m >= min_m; --m) {
      const size_t se_start = start + m;
      if (se_start >= tail_uses.size()) {
        continue;
      }
      const size_t se_count = tail_uses.size() - se_start;
      const absl::Span<const TrailingUseInfo> cand_se(tail_uses.data() + se_start, se_count);
      const size_t max_b0_end =
          (prev_idx == 0) ? (prev_insns.size() - (m + se_count)) : parsed.blocks[0].size();
      const std::optional<size_t> birth_pos =
          FindReversedSaveExprBirthRunInBlock0(parsed, cand_se, max_b0_end);
      if (birth_pos.has_value()) {
        out.push_back(make_save_expr_cand(start, m, se_start, *birth_pos));
      }
    }
  }

  // 1b. Zero parameter USEs (`m == 0`, only when `k_min == 0`) + `s >= 1` paired `save_expr_regs`.
  if (k_min == 0) {
    for (size_t se_start = 0; se_start < tail_uses.size(); ++se_start) {
      const size_t se_count = tail_uses.size() - se_start;
      const absl::Span<const TrailingUseInfo> cand_se(tail_uses.data() + se_start, se_count);
      const size_t max_b0_end =
          (prev_idx == 0) ? (prev_insns.size() - se_count) : parsed.blocks[0].size();
      const std::optional<size_t> birth_pos =
          FindReversedSaveExprBirthRunInBlock0(parsed, cand_se, max_b0_end);
      if (birth_pos.has_value()) {
        out.push_back(make_save_expr_cand(se_start, /*m=*/0, se_start, *birth_pos));
      }
    }
  }

  // 2. Pure ascending parameter USE suffix `72..72+m-1` (`s == 0`, `m >= max(1, k_min)`).
  for (size_t start = 0; start < tail_uses.size(); ++start) {
    bool matches = true;
    for (size_t j = start; j < tail_uses.size(); ++j) {
      if (tail_uses[j].regno != kMipsFirstUserPseudoRegister + static_cast<int>(j - start)) {
        matches = false;
        break;
      }
    }
    const size_t m = tail_uses.size() - start;
    if (matches && m >= k_min) {
      ObeyUseCandidate cand;
      cand.k = m;
      cand.parm_uses.assign(tail_uses.begin() + static_cast<ptrdiff_t>(start), tail_uses.end());
      out.push_back(std::move(cand));
      break;
    }
  }

  // 3. Zero-strip baseline (`k == 0, s == 0`, only when `k_min == 0`).
  if (k_min == 0) {
    out.push_back(ObeyUseCandidate{});
  }
  return out;
}

// Pop trailing instructions directly from BOTH `instructions` and `rtl_insns`
// without calling `SyncRtlInsnsFromInstructions()`, preserving exact
// `call_fusage` / `has_explicit_call_fusage` and loop-note metadata on every
// retained earlier instruction.
void PopTrailingInstructionsPreservingMetadata(RtlBasicBlock* blk, size_t count) {
  const size_t n = blk->instructions.size();
  const size_t keep = (count <= n) ? (n - count) : 0;
  blk->instructions.resize(keep);
  if (blk->rtl_insns.size() > keep) {
    blk->rtl_insns.resize(keep);
  }
}

void EraseInstructionRangePreservingMetadata(RtlBasicBlock* blk, size_t pos, size_t count) {
  if (count == 0 || pos >= blk->instructions.size()) {
    return;
  }
  const size_t end = std::min(blk->instructions.size(), pos + count);
  blk->instructions.erase(blk->instructions.begin() + static_cast<ptrdiff_t>(pos),
                          blk->instructions.begin() + static_cast<ptrdiff_t>(end));
  if (pos < blk->rtl_insns.size()) {
    const size_t rtl_end = std::min(blk->rtl_insns.size(), pos + count);
    blk->rtl_insns.erase(blk->rtl_insns.begin() + static_cast<ptrdiff_t>(pos),
                         blk->rtl_insns.begin() + static_cast<ptrdiff_t>(rtl_end));
  }
}

size_t MapBodyInsnToInputInsn(size_t b, size_t i, size_t b0_erased_pos, size_t b0_erased_count) {
  if (b == 0 && b0_erased_count > 0 && i >= b0_erased_pos) {
    return i + b0_erased_count;
  }
  return i;
}

void PruneSuccessorsAndRebuildPredecessors(RtlControlFlowGraph* cfg) {
  const size_t n = cfg->rpo_blocks.size();
  for (RtlBasicBlock& blk : cfg->rpo_blocks) {
    blk.successors.erase(std::remove_if(blk.successors.begin(), blk.successors.end(),
                                        [n](size_t s) { return s >= n; }),
                         blk.successors.end());
    blk.predecessors.clear();
  }
  for (size_t b = 0; b < n; ++b) {
    for (size_t s : cfg->rpo_blocks[b].successors) {
      cfg->rpo_blocks[s].predecessors.push_back(b);
    }
  }
}

bool BlockEndsInJumpOrBarrier(const RtlControlFlowGraph& cfg, const ParsedPostCfg& parsed,
                              size_t blk_idx) {
  if (cfg.rpo_blocks[blk_idx].has_trailing_barrier) {
    return true;
  }
  const auto& insns = parsed.blocks[blk_idx];
  return !insns.empty() && !insns.back().is_loop_note && IsJumpPatternAst(insns.back().pn.pattern);
}

// Constructs a candidate `body_cfg` by stripping `k + save_expr_count` trailing
// `-O0` USEs from `B_{last_idx - 1}` (plus any paired `save_expr_count` birth
// USEs at `save_expr_birth_insn_index` in `B0`) and either stripping `B_end`
// (`retain_end_label == false`) or retaining empty labeled `B_end`
// (`retain_end_label == true`, only valid when `k == 0 && save_expr_count == 0`).
RtlControlFlowGraph BuildCandidateBodyCfg(const RtlControlFlowGraph& post_cfg_x,
                                          const ParsedPostCfg& parsed, size_t k,
                                          bool retain_end_label, size_t save_expr_count = 0,
                                          size_t save_expr_birth_insn_index = 0) {
  RtlControlFlowGraph body = post_cfg_x;
  const size_t n = body.rpo_blocks.size();
  const size_t last_idx = n - 1;

  if (k > 0 || save_expr_count > 0) {
    // When `k + save_expr_count > 0`, `B_end` is ALWAYS stripped.
    RtlBasicBlock& prev = body.rpo_blocks[last_idx - 1];
    PopTrailingInstructionsPreservingMetadata(&prev, k + save_expr_count);
    if (save_expr_count > 0) {
      EraseInstructionRangePreservingMetadata(&body.rpo_blocks[0], save_expr_birth_insn_index,
                                              save_expr_count);
    }
    body.rpo_blocks.pop_back();
    if (prev.instructions.empty() && !prev.has_label && (last_idx - 1) > 0 &&
        BlockEndsInJumpOrBarrier(post_cfg_x, parsed, last_idx - 2)) {
      body.rpo_blocks.pop_back();
    }
    PruneSuccessorsAndRebuildPredecessors(&body);
    return body;
  }

  // `k == 0`:
  if (retain_end_label) {
    body.rpo_blocks[last_idx].instructions.clear();
    body.rpo_blocks[last_idx].rtl_insns.clear();
    return body;
  }

  if (n == 1) {
    body.rpo_blocks[0].has_label = false;
    body.rpo_blocks[0].instructions.clear();
    body.rpo_blocks[0].rtl_insns.clear();
    return body;
  }

  body.rpo_blocks.pop_back();
  PruneSuccessorsAndRebuildPredecessors(&body);
  return body;
}

absl::btree_set<int> CollectMentionedPseudosInBody(const RtlControlFlowGraph& body_cfg,
                                                   const ParsedPostCfg& parsed,
                                                   size_t b0_erased_pos, size_t b0_erased_count) {
  absl::btree_set<int> mentioned;
  auto visit_expr = [&](const RtlExpr& expr) {
    expr.Visit([&](const RtlExpr& node) {
      if (node.op == RtlOp::kReg && !node.IsArgPointerReg() &&
          node.int_val >= kMipsFirstUserPseudoRegister) {
        mentioned.insert(static_cast<int>(node.int_val));
      }
    });
  };
  const size_t n = body_cfg.rpo_blocks.size();
  for (size_t b = 0; b < n; ++b) {
    const size_t m = body_cfg.rpo_blocks[b].instructions.size();
    for (size_t i = 0; i < m; ++i) {
      const size_t in_i = MapBodyInsnToInputInsn(b, i, b0_erased_pos, b0_erased_count);
      const ParsedPostInsn& insn = parsed.blocks[b][in_i];
      if (insn.is_loop_note) {
        continue;
      }
      visit_expr(insn.pn.pattern);
      for (const RtlRegNote& note : insn.pn.reg_notes) {
        if (note.list_op == RtlOp::kExprList) {
          visit_expr(note.datum);
        }
      }
      for (const RtlExpr& fu : insn.pn.call_fusage) {
        visit_expr(fu);
      }
    }
  }
  return mentioned;
}

CType MakeCanonicalAggregateReturnType() {
  auto rec = std::make_shared<CRecordType>();
  rec->tag = "__ret_agg";
  rec->fields = {
      {.name = "f0", .type = CType::S32()}, {.name = "f1", .type = CType::S32()},
      {.name = "f2", .type = CType::S32()}, {.name = "f3", .type = CType::S32()},
      {.name = "f4", .type = CType::S32()},
  };
  return CType::Record(std::move(rec));
}

CType MakeCanonicalSmallBlk3ParamType() {
  auto rec = std::make_shared<CRecordType>();
  rec->tag = "__parm_blk3";
  rec->fields = {
      {.name = "a", .type = CType::S8()},
      {.name = "b", .type = CType::S8()},
      {.name = "c", .type = CType::S8()},
  };
  return CType::Record(std::move(rec));
}

CType MakeCanonicalSmallBlk5ParamType() {
  auto rec = std::make_shared<CRecordType>();
  rec->tag = "__parm_blk5";
  rec->fields = {
      {.name = "a", .type = CType::S8()}, {.name = "b", .type = CType::S8()},
      {.name = "c", .type = CType::S8()}, {.name = "d", .type = CType::S8()},
      {.name = "e", .type = CType::S8()},
  };
  return CType::Record(std::move(rec));
}

CType MakeCanonicalRegStructQiParamType() {
  auto rec = std::make_shared<CRecordType>();
  rec->tag = "__parm_reg_qi";
  rec->fields = {{.name = "a", .type = CType::S8()}};
  return CType::Record(std::move(rec));
}

CType MakeCanonicalRegStructHiParamType(bool flag_pack_struct) {
  auto rec = std::make_shared<CRecordType>();
  if (flag_pack_struct) {
    // `stor-layout.c:596-597`: `PCC_BITFIELD_TYPE_MATTERS` preserves 16-bit
    // alignment (`HImode`) on union bitfields even under `-fpack-struct`.
    rec->tag = "__parm_reg_hi_u";
    rec->is_union = true;
    rec->fields = {{.name = "a", .type = CType::S16(), .bitfield_width = 16}};
  } else {
    rec->tag = "__parm_reg_hi";
    rec->fields = {{.name = "a", .type = CType::S16()}};
  }
  return CType::Record(std::move(rec));
}

CType MakeCanonicalRegStructSiParamType(bool flag_pack_struct) {
  auto rec = std::make_shared<CRecordType>();
  if (flag_pack_struct) {
    // `stor-layout.c:267-278, 365-392`: a 32-bit bitfield at offset 0 upgrades
    // to `SImode` (`align = 32`, `size = 32`) even under `-fpack-struct -mint64`.
    rec->tag = "__parm_reg_si_bf";
    rec->fields = {{.name = "a", .type = CType::S64(), .bitfield_width = 32}};
  } else {
    // `stor-layout.c:862-872`: 4-byte naturally aligned record gets `SImode`
    // (`has_small_struct_arg == false`, not promoted by `PROMOTE_PROTOTYPES`).
    rec->tag = "__parm_reg_si";
    rec->fields = {{.name = "a", .type = CType::F32()}};
  }
  return CType::Record(std::move(rec));
}

CType RecoverCanonicalReturnType(const RtlControlFlowGraph& body_cfg, const ParsedPostCfg& parsed,
                                 bool returns_struct, size_t b0_erased_pos,
                                 size_t b0_erased_count) {
  if (returns_struct) {
    return MakeCanonicalAggregateReturnType();
  }
  std::optional<RtlMachineMode> ret_mode;
  const size_t n = body_cfg.rpo_blocks.size();
  for (size_t b = 0; b < n && !ret_mode.has_value(); ++b) {
    const size_t m = body_cfg.rpo_blocks[b].instructions.size();
    for (size_t i = 0; i < m && !ret_mode.has_value(); ++i) {
      const size_t in_i = MapBodyInsnToInputInsn(b, i, b0_erased_pos, b0_erased_count);
      const ParsedPostInsn& insn = parsed.blocks[b][in_i];
      if (insn.is_loop_note) {
        continue;
      }
      insn.pn.pattern.Visit([&](const RtlExpr& node) {
        if (!ret_mode.has_value() && node.op == RtlOp::kReg && !node.IsArgPointerReg() &&
            node.flags.integrated && (node.int_val == 2 || node.int_val == 32)) {
          ret_mode = node.mode;
        }
      });
    }
  }
  if (!ret_mode.has_value()) {
    return CType::Void();
  }
  switch (*ret_mode) {
    case RtlMachineMode::kSf:
      return CType::F32();
    case RtlMachineMode::kDf:
      return CType::F64();
    case RtlMachineMode::kDi:
      return CType::S64();
    case RtlMachineMode::kSi:
      return CType::S32();
    case RtlMachineMode::kHi:
      return CType::S16();
    case RtlMachineMode::kQi:
      return CType::S8();
    default:
      return CType::Void();
  }
}

enum class ParmSlotChoice : uint8_t {
  kNone = 0,
  kNonRegS8OneSlot,
  kNonRegS8TwoSlot,
  kNonRegS16TwoSlot,
  kSmallBlkOneSlot,
  kRegS32,
  kRegS64,
  kRegF32,
  kRegF64,
  kRegS8TwoSlot,
  kRegS16TwoSlot,
  kRegS8ThreeSlot,
  kRegS16ThreeSlot,
  kRegStructQi,
  kRegStructHi,
  kRegStructSi,
};

struct ParmPartitionCell {
  bool reachable = false;
  ParmSlotChoice choice = ParmSlotChoice::kNone;
  uint8_t step = 0;
  uint8_t next_aw = 0;
};

std::optional<FunctionDeclaration> BuildCandidateFuncDecl(
    const RtlControlFlowGraph& body_cfg, const ParsedPostCfg& parsed,
    const ExpandFunctionEndTargetConfig& cfg, bool returns_struct, size_t k,
    absl::Span<const TrailingUseInfo> suffix_uses, bool prefer_small_blk3_sideband,
    size_t b0_erased_pos, size_t b0_erased_count, std::string_view function_name) {
  CType ret_type =
      RecoverCanonicalReturnType(body_cfg, parsed, returns_struct, b0_erased_pos, b0_erased_count);
  std::string name = function_name.empty() ? "harness_func" : std::string(function_name);

  std::vector<CParameter> params;
  const size_t k_min = returns_struct ? 1u : 0u;
  if (cfg.obey_regdecls && k > k_min) {
    if (suffix_uses.size() < k) {
      return std::nullopt;
    }
    const absl::btree_set<int> mentioned =
        CollectMentionedPseudosInBody(body_cfg, parsed, b0_erased_pos, b0_erased_count);
    const size_t extra_params = k - k_min;
    const size_t suffix_offset = suffix_uses.size() - k;
    const bool mint64_64bit = cfg.target_int64 && cfg.combine_cfg.target_64bit;
    const RtlMachineMode int_mode = cfg.IntMode();
    const bool int_is_double_word = (int_mode == RtlMachineMode::kDi);

    // Exact compatibility between a candidate `assign_parms` slot `(slot_mode, slot_user_var)`
    // and observed trailing USE `u`: if `u.regno` is mentioned in `body_cfg`, `ParseRtx`
    // overwrites its mode and sticky-ORs flags, so `slot_user_var = true` requires
    // `u.flags.volatil`; if unmentioned, `assign_parms` owns both exact mode and flags.
    auto slot_matches = [&](const TrailingUseInfo& u, RtlMachineMode slot_mode,
                            bool slot_user_var) {
      if (mentioned.contains(u.regno)) {
        return !slot_user_var || u.flags.volatil;
      }
      return u.mode == slot_mode && u.flags.volatil == slot_user_var && !u.flags.in_struct &&
             !u.flags.unchanging && !u.flags.integrated && !u.flags.frame_related;
    };
    auto advance_aw = [&](int aw, bool double_word_on_32bit) -> uint8_t {
      if (double_word_on_32bit && !cfg.combine_cfg.target_64bit) {
        aw += (aw & 1);
        aw += 2;
      } else {
        aw += 1;
      }
      return static_cast<uint8_t>(std::min(aw, 4));
    };

    // Exact backward DP over `(slot_index, arg_words_clamped_to_4)` so every
    // emitted `CParameter` consumes the exact number of `assign_parms` pseudo
    // slots (1, 2, or 3) across all MIPS profiles including `-mips3 -mint64`.
    std::vector<std::array<ParmPartitionCell, 5>> dp(extra_params + 1);
    for (int aw = 0; aw <= 4; ++aw) {
      dp[extra_params][aw].reachable = true;
    }

    for (size_t i = extra_params; i > 0; --i) {
      const size_t idx = i - 1;
      const TrailingUseInfo& u0 = suffix_uses[suffix_offset + k_min + idx];
      for (int aw = 0; aw <= 4; ++aw) {
        auto try_trans = [&](ParmSlotChoice choice, uint8_t step, bool double_word_on_32bit) {
          const uint8_t naw = advance_aw(aw, double_word_on_32bit);
          if (dp[idx + step][naw].reachable) {
            dp[idx][aw] = ParmPartitionCell{
                .reachable = true,
                .choice = choice,
                .step = step,
                .next_aw = naw,
            };
            return true;
          }
          return false;
        };

        if (!mint64_64bit && slot_matches(u0, int_mode, false) &&
            try_trans(ParmSlotChoice::kNonRegS8OneSlot, 1, int_is_double_word)) {
          continue;
        }
        if (mint64_64bit && idx + 1 < extra_params) {
          const TrailingUseInfo& u1 = suffix_uses[suffix_offset + k_min + idx + 1];
          if (slot_matches(u0, RtlMachineMode::kDi, false) &&
              slot_matches(u1, RtlMachineMode::kQi, false) &&
              try_trans(ParmSlotChoice::kNonRegS8TwoSlot, 2, false)) {
            continue;
          }
          if (slot_matches(u0, RtlMachineMode::kDi, false) &&
              slot_matches(u1, RtlMachineMode::kHi, false) &&
              try_trans(ParmSlotChoice::kNonRegS16TwoSlot, 2, false)) {
            continue;
          }
        }
        if (cfg.combine_cfg.target_big_endian && aw < 4 &&
            slot_matches(u0, cfg.WordMode(), false) &&
            try_trans(ParmSlotChoice::kSmallBlkOneSlot, 1, false)) {
          continue;
        }
        if (u0.flags.volatil) {
          if (!cfg.target_int64 && slot_matches(u0, RtlMachineMode::kSi, true) &&
              try_trans(ParmSlotChoice::kRegS32, 1, false)) {
            continue;
          }
          if (slot_matches(u0, RtlMachineMode::kDi, true) &&
              try_trans(ParmSlotChoice::kRegS64, 1, true)) {
            continue;
          }
          if (!cfg.flag_float_store && slot_matches(u0, RtlMachineMode::kSf, true) &&
              try_trans(ParmSlotChoice::kRegF32, 1, false)) {
            continue;
          }
          if (!cfg.flag_float_store && slot_matches(u0, RtlMachineMode::kDf, true) &&
              try_trans(ParmSlotChoice::kRegF64, 1, true)) {
            continue;
          }
          if (!mint64_64bit && idx + 1 < extra_params) {
            const TrailingUseInfo& u1 = suffix_uses[suffix_offset + k_min + idx + 1];
            if (slot_matches(u0, RtlMachineMode::kQi, true) && slot_matches(u1, int_mode, false) &&
                try_trans(ParmSlotChoice::kRegS8TwoSlot, 2, int_is_double_word)) {
              continue;
            }
            if (slot_matches(u0, RtlMachineMode::kHi, true) && slot_matches(u1, int_mode, false) &&
                try_trans(ParmSlotChoice::kRegS16TwoSlot, 2, int_is_double_word)) {
              continue;
            }
          }
          if (mint64_64bit && idx + 2 < extra_params) {
            const TrailingUseInfo& u1 = suffix_uses[suffix_offset + k_min + idx + 1];
            const TrailingUseInfo& u2 = suffix_uses[suffix_offset + k_min + idx + 2];
            if (slot_matches(u0, RtlMachineMode::kQi, true) &&
                slot_matches(u1, RtlMachineMode::kDi, false) &&
                slot_matches(u2, RtlMachineMode::kQi, false) &&
                try_trans(ParmSlotChoice::kRegS8ThreeSlot, 3, false)) {
              continue;
            }
            if (slot_matches(u0, RtlMachineMode::kHi, true) &&
                slot_matches(u1, RtlMachineMode::kDi, false) &&
                slot_matches(u2, RtlMachineMode::kHi, false) &&
                try_trans(ParmSlotChoice::kRegS16ThreeSlot, 3, false)) {
              continue;
            }
          }
          // Fallback 1-slot `register` scalar-mode aggregate params (`QI`, `HI`,
          // and `SI` under `-mint64`), which are not promoted by `PROMOTE_PROTOTYPES`.
          if (slot_matches(u0, RtlMachineMode::kQi, true) &&
              try_trans(ParmSlotChoice::kRegStructQi, 1, false)) {
            continue;
          }
          if (slot_matches(u0, RtlMachineMode::kHi, true) &&
              try_trans(ParmSlotChoice::kRegStructHi, 1, false)) {
            continue;
          }
          if (cfg.target_int64 && slot_matches(u0, RtlMachineMode::kSi, true) &&
              try_trans(ParmSlotChoice::kRegStructSi, 1, false)) {
            continue;
          }
        }
      }
    }

    const uint8_t initial_aw =
        returns_struct
            ? ((cfg.Pmode() == RtlMachineMode::kDi && !cfg.combine_cfg.target_64bit) ? 2u : 1u)
            : 0u;
    if (!dp[0][initial_aw].reachable) {
      return std::nullopt;
    }

    params.reserve(extra_params);
    size_t cur_i = 0;
    uint8_t cur_aw = initial_aw;
    while (cur_i < extra_params) {
      const ParmPartitionCell& cell = dp[cur_i][cur_aw];
      std::string pname = absl::StrCat("p", params.size());
      switch (cell.choice) {
        case ParmSlotChoice::kNonRegS8OneSlot:
        case ParmSlotChoice::kNonRegS8TwoSlot:
          params.push_back(CParameter{CType::S8(), std::move(pname)});
          break;
        case ParmSlotChoice::kNonRegS16TwoSlot:
          params.push_back(CParameter{CType::S16(), std::move(pname)});
          break;
        case ParmSlotChoice::kSmallBlkOneSlot: {
          const bool use_blk5 = cfg.combine_cfg.target_64bit && !prefer_small_blk3_sideband;
          params.push_back(CParameter{
              use_blk5 ? MakeCanonicalSmallBlk5ParamType() : MakeCanonicalSmallBlk3ParamType(),
              std::move(pname)});
          break;
        }
        case ParmSlotChoice::kRegS32:
          params.push_back(CParameter{CType::S32(), std::move(pname), /*is_register=*/true});
          break;
        case ParmSlotChoice::kRegS64:
          params.push_back(CParameter{CType::S64(), std::move(pname), /*is_register=*/true});
          break;
        case ParmSlotChoice::kRegF32:
          params.push_back(CParameter{CType::F32(), std::move(pname), /*is_register=*/true});
          break;
        case ParmSlotChoice::kRegF64:
          params.push_back(CParameter{CType::F64(), std::move(pname), /*is_register=*/true});
          break;
        case ParmSlotChoice::kRegS8TwoSlot:
        case ParmSlotChoice::kRegS8ThreeSlot:
          params.push_back(CParameter{CType::S8(), std::move(pname), /*is_register=*/true});
          break;
        case ParmSlotChoice::kRegS16TwoSlot:
        case ParmSlotChoice::kRegS16ThreeSlot:
          params.push_back(CParameter{CType::S16(), std::move(pname), /*is_register=*/true});
          break;
        case ParmSlotChoice::kRegStructQi:
          params.push_back(CParameter{MakeCanonicalRegStructQiParamType(), std::move(pname),
                                      /*is_register=*/true});
          break;
        case ParmSlotChoice::kRegStructHi:
          params.push_back(CParameter{MakeCanonicalRegStructHiParamType(cfg.flag_pack_struct),
                                      std::move(pname), /*is_register=*/true});
          break;
        case ParmSlotChoice::kRegStructSi:
          params.push_back(CParameter{MakeCanonicalRegStructSiParamType(cfg.flag_pack_struct),
                                      std::move(pname), /*is_register=*/true});
          break;
        case ParmSlotChoice::kNone:
          return std::nullopt;
      }
      cur_i += cell.step;
      cur_aw = cell.next_aw;
    }
  }
  return FunctionDeclaration(std::move(ret_type), std::move(name), std::move(params),
                             std::make_unique<CompoundStatement>());
}

void PopulateProvenance(size_t input_num_blocks, const RtlControlFlowGraph& body_cfg,
                        size_t b0_erased_pos, size_t b0_erased_count, StageStepOutput* out) {
  const size_t m = body_cfg.rpo_blocks.size();
  out->output_block_to_input_blocks.clear();
  out->output_block_to_input_blocks.resize(m);
  for (size_t b = 0; b < m; ++b) {
    out->output_block_to_input_blocks[b].insert(b);
  }
  if (m > 0) {
    for (size_t stripped_b = m; stripped_b < input_num_blocks; ++stripped_b) {
      out->output_block_to_input_blocks[m - 1].insert(stripped_b);
    }
  }

  out->output_insn_to_input_insn.clear();
  out->output_insn_to_input_insn.resize(m);
  out->output_insn_must_precede.clear();
  out->output_insn_must_precede.resize(m);
  for (size_t b = 0; b < m; ++b) {
    const size_t n_insns = body_cfg.rpo_blocks[b].instructions.size();
    out->output_insn_to_input_insn[b].reserve(n_insns);
    for (size_t i = 0; i < n_insns; ++i) {
      out->output_insn_to_input_insn[b].push_back(
          MapBodyInsnToInputInsn(b, i, b0_erased_pos, b0_erased_count));
    }
  }
}

ConflictWitness BuildConflictFromReplay(const ExpandFunctionEndReplayResult& replay,
                                        size_t fallback_block_idx) {
  ConflictWitness w;
  w.failing_stage = PipelineStage::kStage13Expand;
  w.reason = absl::StrCat("Input CFG is not in the image of expand_function_end: ",
                          replay.first_diff_detail);
  if (!replay.pointer_regnos_match) {
    w.is_global_conflict = true;
    w.blamed_blocks = replay.mismatched_blocks;
    return w;
  }
  if (!replay.mismatched_blocks.empty()) {
    w.is_global_conflict = false;
    w.blamed_blocks = replay.mismatched_blocks;
    return w;
  }
  w.is_global_conflict = false;
  w.blamed_blocks.insert(fallback_block_idx);
  return w;
}

}  // namespace

StageStepOutput InvertExpandFunctionEndWithChoices(const RtlControlFlowGraph& post_cfg_x,
                                                   const CompilationProfile& profile,
                                                   const StageAssignments& assignments,
                                                   const StageGuidance& guidance,
                                                   ExpandFunctionEndPreImage* out_preimage,
                                                   std::string_view function_name) {
  StageStepOutput out;
  const ExpandFunctionEndTargetConfig cfg = ExpandFunctionEndTargetConfig::FromProfile(profile);

  ParsedPostCfg parsed;
  if (!ValidateAndParsePostCfg(post_cfg_x, &parsed, &out.conflict)) {
    out.ok = false;
    return out;
  }

  const size_t n_blocks = post_cfg_x.rpo_blocks.size();
  const size_t last_idx = n_blocks - 1;
  bool returns_struct = false;
  if (!ValidateAndClassifyReturnBlock(post_cfg_x, parsed, cfg.Pmode(), &returns_struct,
                                      &out.conflict)) {
    out.ok = false;
    return out;
  }

  const bool has_non_return_jump_ref = HasNonReturnJumpRefToEndBlock(post_cfg_x, parsed);
  const bool prefer_small_blk3_sideband =
      post_cfg_x.sideband.returns_aggregate_in_memory || !post_cfg_x.sideband.prologue_args.empty();

  // Step 1: Analyze `-O0` (`obey_regdecls`) trailing ascending parameter USEs
  // and optional `save_expr_regs` suffix paired with block-0 birth USEs.
  const size_t k_min = (cfg.obey_regdecls && returns_struct) ? 1u : 0u;
  std::vector<ObeyUseCandidate> obey_candidates;
  if (cfg.obey_regdecls) {
    if (n_blocks == 1) {
      if (returns_struct) {
        out.ok = false;
        out.conflict = MakeBlocksConflict(
            {0},
            "Single-block CFG cannot satisfy -O0 struct return (missing pre-label USE of "
            "pseudo 72)");
        return out;
      }
    } else {
      obey_candidates = CollectFeasibleObeyUseCandidates(post_cfg_x, parsed, k_min);
      if (obey_candidates.empty()) {
        out.ok = false;
        out.conflict = MakeBlocksConflict(
            {last_idx - 1, last_idx},
            absl::StrFormat("Missing required -O0 (use (reg... 72)) before return block %zu",
                            last_idx));
        return out;
      }
    }
  }

  // Helper: test whether `(cand, retain_end_label)` replays identically.
  auto verify_candidate = [&](const ObeyUseCandidate& cand, bool retain_end_label,
                              ExpandFunctionEndReplayResult* last_replay) -> bool {
    const absl::Span<const int> se_regs(cand.save_expr_regnos);
    const size_t se_birth = !se_regs.empty() ? cand.save_expr_birth_insn_index : 0;
    RtlControlFlowGraph trial_body = BuildCandidateBodyCfg(
        post_cfg_x, parsed, cand.k, retain_end_label, se_regs.size(), se_birth);
    std::optional<FunctionDeclaration> trial_decl =
        BuildCandidateFuncDecl(trial_body, parsed, cfg, returns_struct, cand.k, cand.parm_uses,
                               prefer_small_blk3_sideband, se_birth, se_regs.size(), function_name);
    if (!trial_decl.has_value()) {
      if (last_replay != nullptr) {
        ExpandFunctionEndReplayResult fail;
        fail.exact_match = false;
        fail.first_diff_detail =
            "No exact assign_parms parameter partition for trailing -O0 USE slots";
        if (last_idx > 0) {
          fail.mismatched_blocks.insert(last_idx - 1);
        }
        *last_replay = std::move(fail);
      }
      return false;
    }
    ExpandFunctionEndReplayResult replay = VerifyExpandFunctionEndReplay(
        trial_body, *trial_decl, post_cfg_x, profile, se_regs, se_birth);
    const bool matched = replay.exact_match;
    if (last_replay != nullptr) {
      *last_replay = std::move(replay);
    }
    return matched;
  };

  ObeyUseCandidate selected_cand;
  bool any_verified_has_save_expr = false;
  std::optional<ChoicePoint> pending_kind2_choice;
  ExpandFunctionEndReplayResult last_failed_replay;
  bool have_failed_replay = false;

  if (cfg.obey_regdecls && n_blocks >= 2) {
    const size_t use_input_blk = last_idx - 1;
    const uint64_t cid2 = MakeExpandFunctionEndChoiceId(
        use_input_blk, /*sub_idx=*/0, ExpandFunctionEndChoiceKind::kObeyRegdeclsParmUseCount);
    const size_t explicit_alt2 = LookupChoiceAssignment(assignments, cid2);
    const bool suppress_kind2 =
        guidance.suppress_choice_blocks.contains(use_input_blk) && (explicit_alt2 == 0);

    std::vector<ObeyUseCandidate> verified_candidates;
    for (const ObeyUseCandidate& cand : obey_candidates) {
      bool ok_cand = false;
      ExpandFunctionEndReplayResult rep;
      if (cand.k > 0 || !cand.save_expr_regnos.empty()) {
        ok_cand = verify_candidate(cand, /*retain_end_label=*/false, &rep);
      } else {
        if (!has_non_return_jump_ref) {
          ok_cand = verify_candidate(cand, /*retain_end_label=*/false, &rep);
        }
        if (!ok_cand) {
          ok_cand = verify_candidate(cand, /*retain_end_label=*/true, &rep);
        }
      }
      if (ok_cand) {
        if (!cand.save_expr_regnos.empty()) {
          any_verified_has_save_expr = true;
        }
        verified_candidates.push_back(cand);
        if (suppress_kind2) {
          break;
        }
      } else if (!have_failed_replay) {
        last_failed_replay = std::move(rep);
        have_failed_replay = true;
      }
    }

    if (verified_candidates.empty()) {
      out.ok = false;
      out.conflict = have_failed_replay
                         ? BuildConflictFromReplay(last_failed_replay, last_idx)
                         : MakeBlocksConflict({last_idx - 1, last_idx},
                                              "No replay-verified -O0 parameter USE suffix count");
      return out;
    }

    size_t alt2 = 0;
    if (verified_candidates.size() >= 2 && !suppress_kind2) {
      alt2 = std::min(explicit_alt2, verified_candidates.size() - 1);
      ChoicePoint cp;
      cp.stage = PipelineStage::kStage13Expand;
      cp.choice_id = cid2;
      cp.num_alternatives = verified_candidates.size();
      size_t max_verified_strip = 0;
      for (const ObeyUseCandidate& vc : verified_candidates) {
        max_verified_strip = std::max(max_verified_strip, vc.k + vc.save_expr_regnos.size());
        for (size_t r = 0; r < vc.k; ++r) {
          cp.scope.pseudo_regs.insert(kMipsFirstUserPseudoRegister + static_cast<int>(r));
        }
        for (int r : vc.save_expr_regnos) {
          cp.scope.pseudo_regs.insert(r);
        }
      }
      cp.debug_label =
          absl::StrFormat("obey_regdecls_use_count_b%zu_max%zu", use_input_blk, max_verified_strip);
      pending_kind2_choice = std::move(cp);
    }
    selected_cand = std::move(verified_candidates[alt2]);
  }

  // Step 2: Resolve `B_end` coalesced-label retention (`Kind 1`).
  bool selected_retain_end = false;
  std::optional<ChoicePoint> pending_kind1_choice;

  if (selected_cand.k > 0 || !selected_cand.save_expr_regnos.empty()) {
    selected_retain_end = false;
  } else if (has_non_return_jump_ref) {
    selected_retain_end = true;
  } else {
    const uint64_t cid1 = MakeExpandFunctionEndChoiceId(
        last_idx, /*sub_idx=*/0, ExpandFunctionEndChoiceKind::kRetainCoalescedEndLabel);
    const size_t explicit_alt1 = LookupChoiceAssignment(assignments, cid1);
    const bool suppress_kind1 =
        guidance.suppress_choice_blocks.contains(last_idx) && (explicit_alt1 == 0);

    std::vector<bool> verified_retain_opts;
    ExpandFunctionEndReplayResult rep0;
    if (verify_candidate(selected_cand, /*retain_end_label=*/false, &rep0)) {
      verified_retain_opts.push_back(false);
    } else if (!have_failed_replay) {
      last_failed_replay = std::move(rep0);
      have_failed_replay = true;
    }
    if (verified_retain_opts.empty() || !suppress_kind1) {
      ExpandFunctionEndReplayResult rep1;
      if (verify_candidate(selected_cand, /*retain_end_label=*/true, &rep1)) {
        verified_retain_opts.push_back(true);
      } else if (!have_failed_replay) {
        last_failed_replay = std::move(rep1);
        have_failed_replay = true;
      }
    }

    if (verified_retain_opts.empty()) {
      out.ok = false;
      out.conflict =
          have_failed_replay
              ? BuildConflictFromReplay(last_failed_replay, last_idx)
              : MakeBlocksConflict({last_idx}, "No replay-verified return block stripping option");
      return out;
    }

    size_t alt1 = 0;
    if (verified_retain_opts.size() >= 2 && !suppress_kind1) {
      alt1 = std::min(explicit_alt1, verified_retain_opts.size() - 1);
      ChoicePoint cp;
      cp.stage = PipelineStage::kStage13Expand;
      cp.choice_id = cid1;
      cp.num_alternatives = verified_retain_opts.size();
      cp.debug_label = absl::StrFormat("retain_coalesced_end_label_b%zu", last_idx);
      pending_kind1_choice = std::move(cp);
    }
    selected_retain_end = verified_retain_opts[alt1];
  }

  // Step 3: Materialize final preimage, attach exact output-space choice scopes
  // & provenance, and run mandatory final local replay verification.
  const std::vector<int>& selected_save_expr_regnos = selected_cand.save_expr_regnos;
  const size_t selected_save_expr_birth =
      !selected_save_expr_regnos.empty() ? selected_cand.save_expr_birth_insn_index : 0;
  RtlControlFlowGraph body_cfg =
      BuildCandidateBodyCfg(post_cfg_x, parsed, selected_cand.k, selected_retain_end,
                            selected_save_expr_regnos.size(), selected_save_expr_birth);
  std::optional<FunctionDeclaration> func_decl = BuildCandidateFuncDecl(
      body_cfg, parsed, cfg, returns_struct, selected_cand.k, selected_cand.parm_uses,
      prefer_small_blk3_sideband, selected_save_expr_birth, selected_save_expr_regnos.size(),
      function_name);
  if (!func_decl.has_value()) {
    out.ok = false;
    out.conflict =
        MakeBlocksConflict({last_idx > 0 ? last_idx - 1 : 0},
                           "No exact assign_parms parameter partition for trailing -O0 USE slots");
    return out;
  }

  const ExpandFunctionEndReplayResult final_replay =
      VerifyExpandFunctionEndReplay(body_cfg, *func_decl, post_cfg_x, profile,
                                    selected_save_expr_regnos, selected_save_expr_birth);
  if (!final_replay.exact_match) {
    out.ok = false;
    out.conflict = BuildConflictFromReplay(final_replay, last_idx);
    return out;
  }

  const size_t output_n = body_cfg.rpo_blocks.size();
  const size_t output_boundary_blk = output_n - 1;
  auto block_has_successor = [&](size_t blk_idx, size_t target) {
    const auto& succs = post_cfg_x.rpo_blocks[blk_idx].successors;
    return std::find(succs.begin(), succs.end(), target) != succs.end();
  };
  if (pending_kind2_choice.has_value()) {
    pending_kind2_choice->scope.block_indices.insert(output_boundary_blk);
    if (last_idx > 0) {
      pending_kind2_choice->scope.block_indices.insert(std::min(last_idx - 1, output_boundary_blk));
    }
    if (any_verified_has_save_expr) {
      pending_kind2_choice->scope.block_indices.insert(0);
    }
    // Include every surviving predecessor whose `successors` changes when
    // stripping/retaining `B_end` (`last_idx`) or empty `B_{last_idx - 1}`.
    for (size_t p = 0; p < output_n; ++p) {
      if (block_has_successor(p, last_idx) ||
          (last_idx > 0 && block_has_successor(p, last_idx - 1))) {
        pending_kind2_choice->scope.block_indices.insert(p);
      }
    }
    out.choice_points.push_back(std::move(*pending_kind2_choice));
  }
  if (pending_kind1_choice.has_value()) {
    pending_kind1_choice->scope.block_indices.insert(output_boundary_blk);
    // Include every surviving predecessor of `B_end` (`last_idx`) whose
    // `successors` mutates between `alt == 0` (stripped) and `alt == 1` (retained).
    for (size_t p = 0; p < output_n; ++p) {
      if (block_has_successor(p, last_idx)) {
        pending_kind1_choice->scope.block_indices.insert(p);
      }
    }
    out.choice_points.push_back(std::move(*pending_kind1_choice));
  }

  PopulateProvenance(n_blocks, body_cfg, selected_save_expr_birth, selected_save_expr_regnos.size(),
                     &out);

  out.ok = true;
  if (out_preimage != nullptr) {
    out_preimage->body_cfg = body_cfg;
    out_preimage->func_decl = std::move(*func_decl);
    out_preimage->save_expr_regnos = selected_save_expr_regnos;
    out_preimage->save_expr_birth_insn_index = selected_save_expr_birth;
  }
  out.cfg = std::move(body_cfg);
  return out;
}

absl::StatusOr<ExpandFunctionEndPreImage> InvertExpandFunctionEnd(
    const RtlControlFlowGraph& post_cfg_x, const CompilationProfile& profile,
    std::string_view function_name) {
  const StageAssignments empty_assignments;
  StageGuidance suppress_all;
  for (size_t b = 0; b < post_cfg_x.rpo_blocks.size(); ++b) {
    suppress_all.suppress_choice_blocks.insert(b);
  }
  ExpandFunctionEndPreImage preimage;
  const StageStepOutput step = InvertExpandFunctionEndWithChoices(
      post_cfg_x, profile, empty_assignments, suppress_all, &preimage, function_name);
  if (!step.ok) {
    return absl::InvalidArgumentError(step.conflict.reason);
  }
  return preimage;
}

}  // namespace rom_nom_nom::lifter
