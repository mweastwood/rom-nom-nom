#include "lifter/invert_expand_function_end.h"

#include <algorithm>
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
inline constexpr size_t kMaxObeyUseAlternatives = 16;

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
};

// Finds the longest contiguous suffix of plain `(use (reg... r))` instructions
// at the end of `B_{last_idx - 1}` whose regnos form an exact ascending
// sequence `72, 73, ..., 72 + m - 1`.
std::vector<TrailingUseInfo> FindMaxAscendingObeyUseSuffix(const RtlControlFlowGraph& post_cfg_x,
                                                           const ParsedPostCfg& parsed) {
  const size_t n_blocks = post_cfg_x.rpo_blocks.size();
  if (n_blocks < 2) {
    return {};
  }
  const size_t prev_idx = n_blocks - 2;
  const RtlBasicBlock& prev_blk = post_cfg_x.rpo_blocks[prev_idx];
  const auto& prev_insns = parsed.blocks[prev_idx];
  if (prev_blk.has_trailing_barrier || prev_insns.empty()) {
    return {};
  }
  if (!prev_insns.back().is_loop_note && IsJumpPatternAst(prev_insns.back().pn.pattern)) {
    return {};
  }

  std::vector<TrailingUseInfo> tail_uses;
  for (size_t k = prev_insns.size(); k > 0; --k) {
    const ParsedPostInsn& insn = prev_insns[k - 1];
    if (insn.is_loop_note || !insn.pn.reg_notes.empty() || insn.has_explicit_call_fusage) {
      break;
    }
    const RtlExpr& pat = insn.pn.pattern;
    if (pat.op != RtlOp::kUse || pat.children.size() != 1) {
      break;
    }
    const RtlExpr& reg = pat.children[0];
    if (reg.op != RtlOp::kReg || reg.IsArgPointerReg() ||
        reg.int_val < kMipsFirstUserPseudoRegister) {
      break;
    }
    tail_uses.push_back(TrailingUseInfo{
        .regno = static_cast<int>(reg.int_val),
        .mode = reg.mode,
        .flags = reg.flags,
    });
  }
  std::reverse(tail_uses.begin(), tail_uses.end());

  for (size_t start = 0; start < tail_uses.size(); ++start) {
    bool matches = true;
    for (size_t j = start; j < tail_uses.size(); ++j) {
      if (tail_uses[j].regno != kMipsFirstUserPseudoRegister + static_cast<int>(j - start)) {
        matches = false;
        break;
      }
    }
    if (matches) {
      return std::vector<TrailingUseInfo>(tail_uses.begin() + static_cast<ptrdiff_t>(start),
                                          tail_uses.end());
    }
  }
  return {};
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

// Constructs a candidate `body_cfg` by stripping `k` trailing `-O0` USEs from
// `B_{last_idx - 1}` and either stripping `B_end` (`retain_end_label == false`)
// or retaining empty labeled `B_end` (`retain_end_label == true`, only valid
// when `k == 0`).
RtlControlFlowGraph BuildCandidateBodyCfg(const RtlControlFlowGraph& post_cfg_x,
                                          const ParsedPostCfg& parsed, size_t k,
                                          bool retain_end_label) {
  RtlControlFlowGraph body = post_cfg_x;
  const size_t n = body.rpo_blocks.size();
  const size_t last_idx = n - 1;

  if (k > 0) {
    // When `k > 0`, `B_end` is ALWAYS stripped.
    RtlBasicBlock& prev = body.rpo_blocks[last_idx - 1];
    PopTrailingInstructionsPreservingMetadata(&prev, k);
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
                                                   const ParsedPostCfg& parsed) {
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
      const ParsedPostInsn& insn = parsed.blocks[b][i];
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

CType RecoverCanonicalReturnType(const RtlControlFlowGraph& body_cfg, const ParsedPostCfg& parsed,
                                 bool returns_struct) {
  if (returns_struct) {
    return MakeCanonicalAggregateReturnType();
  }
  std::optional<RtlMachineMode> ret_mode;
  const size_t n = body_cfg.rpo_blocks.size();
  for (size_t b = 0; b < n && !ret_mode.has_value(); ++b) {
    const size_t m = body_cfg.rpo_blocks[b].instructions.size();
    for (size_t i = 0; i < m && !ret_mode.has_value(); ++i) {
      const ParsedPostInsn& insn = parsed.blocks[b][i];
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

FunctionDeclaration BuildCandidateFuncDecl(const RtlControlFlowGraph& body_cfg,
                                           const ParsedPostCfg& parsed,
                                           const ExpandFunctionEndTargetConfig& cfg,
                                           bool returns_struct, size_t k,
                                           absl::Span<const TrailingUseInfo> suffix_uses,
                                           std::string_view function_name) {
  CType ret_type = RecoverCanonicalReturnType(body_cfg, parsed, returns_struct);
  std::string name = function_name.empty() ? "harness_func" : std::string(function_name);

  std::vector<CParameter> params;
  const size_t k_min = returns_struct ? 1u : 0u;
  if (cfg.obey_regdecls && k > k_min) {
    const absl::btree_set<int> mentioned = CollectMentionedPseudosInBody(body_cfg, parsed);
    const size_t extra_params = k - k_min;
    const size_t suffix_offset = suffix_uses.size() - k;
    int arg_words = returns_struct ? 1 : 0;
    params.reserve(extra_params);
    for (size_t i = 0; i < extra_params; ++i) {
      const TrailingUseInfo& slot_use = suffix_uses[suffix_offset + k_min + i];
      // If `slot_use.regno` is unmentioned in `body_cfg`, `assign_parms` owns its
      // initial mode (`SI` for `s8` `tempreg`, or `DI` under `-mips3` big-endian
      // (`expr.c:1754` `BYTES_BIG_ENDIAN`) for a 3-byte `BLKmode` arg-reg struct
      // shift pseudo). If it IS mentioned in `body_cfg` (pattern, `REG_NOTES`, or
      // `call_fusage`), `ParseRtx` / `restore_reg_data` updates `regno_reg_rtx[r]`
      // from `body_cfg`.
      if (!mentioned.contains(slot_use.regno) && slot_use.mode == RtlMachineMode::kDi &&
          !slot_use.flags.Any() && cfg.combine_cfg.target_64bit &&
          cfg.combine_cfg.target_big_endian && arg_words < 4) {
        params.push_back(CParameter{MakeCanonicalSmallBlk3ParamType(), absl::StrCat("p", i)});
      } else {
        params.push_back(CParameter{CType::S8(), absl::StrCat("p", i)});
      }
      ++arg_words;
    }
  }
  return FunctionDeclaration(std::move(ret_type), std::move(name), std::move(params),
                             std::make_unique<CompoundStatement>());
}

std::vector<size_t> BuildBoundedObeyKCandidates(size_t k_min, size_t max_k) {
  std::vector<size_t> candidates;
  if (max_k < k_min) {
    return candidates;
  }
  const size_t total = max_k - k_min + 1;
  if (total <= kMaxObeyUseAlternatives) {
    candidates.reserve(total);
    for (size_t offset = 0; offset < total; ++offset) {
      candidates.push_back(max_k - offset);
    }
    return candidates;
  }
  candidates.reserve(kMaxObeyUseAlternatives);
  for (size_t offset = 0; offset + 1 < kMaxObeyUseAlternatives; ++offset) {
    candidates.push_back(max_k - offset);
  }
  candidates.push_back(k_min);
  return candidates;
}

void PopulateProvenance(size_t input_num_blocks, const RtlControlFlowGraph& body_cfg,
                        StageStepOutput* out) {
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
      out->output_insn_to_input_insn[b].push_back(i);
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

  // Step 1: Analyze `-O0` (`obey_regdecls`) trailing ascending parameter USEs.
  const size_t k_min = (cfg.obey_regdecls && returns_struct) ? 1u : 0u;
  std::vector<TrailingUseInfo> suffix_uses;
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
      suffix_uses = FindMaxAscendingObeyUseSuffix(post_cfg_x, parsed);
      if (suffix_uses.size() < k_min) {
        out.ok = false;
        out.conflict = MakeBlocksConflict(
            {last_idx - 1, last_idx},
            absl::StrFormat("Missing required -O0 (use (reg... 72)) before return block %zu",
                            last_idx));
        return out;
      }
    }
  }

  // Helper: test whether `k` has at least one replay-verified candidate.
  auto verify_candidate = [&](size_t k, bool retain_end_label,
                              ExpandFunctionEndReplayResult* last_replay) -> bool {
    RtlControlFlowGraph trial_body = BuildCandidateBodyCfg(post_cfg_x, parsed, k, retain_end_label);
    FunctionDeclaration trial_decl = BuildCandidateFuncDecl(trial_body, parsed, cfg, returns_struct,
                                                            k, suffix_uses, function_name);
    ExpandFunctionEndReplayResult replay =
        VerifyExpandFunctionEndReplay(trial_body, trial_decl, post_cfg_x, profile);
    const bool matched = replay.exact_match;
    if (last_replay != nullptr) {
      *last_replay = std::move(replay);
    }
    return matched;
  };

  size_t selected_k = 0;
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

    const std::vector<size_t> k_candidates = BuildBoundedObeyKCandidates(k_min, suffix_uses.size());
    std::vector<size_t> verified_k;
    for (size_t cand_k : k_candidates) {
      bool ok_k = false;
      ExpandFunctionEndReplayResult rep;
      if (cand_k > 0) {
        ok_k = verify_candidate(cand_k, /*retain_end_label=*/false, &rep);
      } else {
        if (!has_non_return_jump_ref) {
          ok_k = verify_candidate(/*k=*/0, /*retain_end_label=*/false, &rep);
        }
        if (!ok_k) {
          ok_k = verify_candidate(/*k=*/0, /*retain_end_label=*/true, &rep);
        }
      }
      if (ok_k) {
        verified_k.push_back(cand_k);
        if (suppress_kind2) {
          break;
        }
      } else if (!have_failed_replay) {
        last_failed_replay = std::move(rep);
        have_failed_replay = true;
      }
    }

    if (verified_k.empty()) {
      out.ok = false;
      out.conflict = have_failed_replay
                         ? BuildConflictFromReplay(last_failed_replay, last_idx)
                         : MakeBlocksConflict({last_idx - 1, last_idx},
                                              "No replay-verified -O0 parameter USE suffix count");
      return out;
    }

    size_t alt2 = 0;
    if (verified_k.size() >= 2 && !suppress_kind2) {
      alt2 = std::min(explicit_alt2, verified_k.size() - 1);
      ChoicePoint cp;
      cp.stage = PipelineStage::kStage13Expand;
      cp.choice_id = cid2;
      cp.num_alternatives = verified_k.size();
      const size_t max_verified_k = verified_k.front();
      for (size_t r = 0; r < max_verified_k; ++r) {
        cp.scope.pseudo_regs.insert(kMipsFirstUserPseudoRegister + static_cast<int>(r));
      }
      cp.debug_label =
          absl::StrFormat("obey_regdecls_use_count_b%zu_max%zu", use_input_blk, max_verified_k);
      pending_kind2_choice = std::move(cp);
    }
    selected_k = verified_k[alt2];
  }

  // Step 2: Resolve `B_end` coalesced-label retention (`Kind 1`).
  bool selected_retain_end = false;
  std::optional<ChoicePoint> pending_kind1_choice;

  if (selected_k > 0) {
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
    if (verify_candidate(/*k=*/0, /*retain_end_label=*/false, &rep0)) {
      verified_retain_opts.push_back(false);
    } else if (!have_failed_replay) {
      last_failed_replay = std::move(rep0);
      have_failed_replay = true;
    }
    if (verified_retain_opts.empty() || !suppress_kind1) {
      ExpandFunctionEndReplayResult rep1;
      if (verify_candidate(/*k=*/0, /*retain_end_label=*/true, &rep1)) {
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

  // Step 3: Materialize final preimage, attach output-space choice scopes &
  // provenance, and run mandatory final local replay verification.
  RtlControlFlowGraph body_cfg =
      BuildCandidateBodyCfg(post_cfg_x, parsed, selected_k, selected_retain_end);
  FunctionDeclaration func_decl = BuildCandidateFuncDecl(body_cfg, parsed, cfg, returns_struct,
                                                         selected_k, suffix_uses, function_name);

  const ExpandFunctionEndReplayResult final_replay =
      VerifyExpandFunctionEndReplay(body_cfg, func_decl, post_cfg_x, profile);
  if (!final_replay.exact_match) {
    out.ok = false;
    out.conflict = BuildConflictFromReplay(final_replay, last_idx);
    return out;
  }

  const size_t output_boundary_blk = body_cfg.rpo_blocks.size() - 1;
  if (pending_kind2_choice.has_value()) {
    if (last_idx > 0) {
      pending_kind2_choice->scope.block_indices.insert(std::min(last_idx - 1, output_boundary_blk));
    }
    pending_kind2_choice->scope.block_indices.insert(output_boundary_blk);
    out.choice_points.push_back(std::move(*pending_kind2_choice));
  }
  if (pending_kind1_choice.has_value()) {
    pending_kind1_choice->scope.block_indices.insert(output_boundary_blk);
    out.choice_points.push_back(std::move(*pending_kind1_choice));
  }

  PopulateProvenance(n_blocks, body_cfg, &out);

  out.ok = true;
  if (out_preimage != nullptr) {
    out_preimage->body_cfg = body_cfg;
    out_preimage->func_decl = std::move(func_decl);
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
