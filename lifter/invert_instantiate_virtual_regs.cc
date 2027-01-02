#include "lifter/invert_instantiate_virtual_regs.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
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
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/combine_model.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/pipeline_search.h"
#include "lifter/rtl_cfg_utils.h"
#include "lifter/virtual_regs_model.h"

namespace rom_nom_nom::lifter {
namespace {

using combine_model::CombineTargetConfig;
using combine_model::HostWideInt;
using combine_model::IsConstantP;
using combine_model::UHostWideInt;
using virtual_regs_model::ComputeVirtualRegsOffsets;
using virtual_regs_model::FormatPatternAndNotesExact;
using virtual_regs_model::kFirstUserPseudoRegnum;
using virtual_regs_model::kVirtualIncomingArgsRegnum;
using virtual_regs_model::kVirtualOutgoingArgsRegnum;
using virtual_regs_model::kVirtualStackDynamicRegnum;
using virtual_regs_model::kVirtualStackVarsRegnum;
using virtual_regs_model::PlusConstant;
using virtual_regs_model::RunInstantiateVirtualRegsPass;
using virtual_regs_model::SingleSetOfPattern;
using virtual_regs_model::StrictRtxEqualP;
using virtual_regs_model::VerifyInstantiateVirtualRegsReplay;
using virtual_regs_model::VirtualRegsOffsets;
using virtual_regs_model::VirtualRegsPassResult;
using virtual_regs_model::VirtualRegsReplayResult;

inline constexpr int kStackPointerRegnum = 29;
inline constexpr int kFramePointerRegnum = 30;
inline constexpr size_t kMaxSplitSuffixAlternatives = 8;

enum class VirtualRegsChoiceKind : uint8_t {
  kStackPointerMemOrigin = 1,
  kStackPointerValueOrigin = 2,
  kCollapseVirtualRegSplit = 3,
  kFramePointerOrigin = 4,
};

enum class SpOrigin : uint8_t {
  kKeepNativeSp = 0,
  kVirtualOutgoingArgs = 1,
  kVirtualStackDynamic = 2,
};

// Namespaces Step 54 choice IDs with top byte `0xD1` on
// `PipelineStage::kStage13Expand` (disjoint from Steps 55..67: `0xD2..0xDD`).
uint64_t MakeVirtualRegsChoiceId(size_t block_idx, size_t insn_idx, VirtualRegsChoiceKind kind) {
  return (uint64_t{0xD1} << 56) | ((static_cast<uint64_t>(block_idx) & 0xFFFFFFULL) << 32) |
         ((static_cast<uint64_t>(insn_idx) & 0xFFFFFFULL) << 8) | static_cast<uint64_t>(kind);
}

HostWideInt Wrap32(int64_t val) {
  return static_cast<HostWideInt>(static_cast<UHostWideInt>(val));
}

HostWideInt NegateWrap32(int64_t val) {
  return static_cast<HostWideInt>(UHostWideInt{0} - static_cast<UHostWideInt>(val));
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

bool IsVirtualReg(const RtlExpr& expr, int* out_regno = nullptr) {
  if (expr.op == RtlOp::kReg && !expr.IsArgPointerReg() &&
      expr.RegNo() >= kVirtualIncomingArgsRegnum && expr.RegNo() <= kVirtualOutgoingArgsRegnum) {
    if (out_regno != nullptr) {
      *out_regno = expr.RegNo();
    }
    return true;
  }
  return false;
}

bool IsPlainArgp(const RtlExpr& expr, RtlMachineMode pmode) {
  return expr.IsArgPointerReg() && expr.mode == pmode && !expr.flags.Any();
}

bool IsPlainFp(const RtlExpr& expr, RtlMachineMode pmode) {
  return expr.IsHardReg() && expr.RegNo() == kFramePointerRegnum && expr.mode == pmode &&
         !expr.flags.Any();
}

bool IsPlainSp(const RtlExpr& expr, RtlMachineMode pmode) {
  return expr.IsHardReg() && expr.RegNo() == kStackPointerRegnum && expr.mode == pmode &&
         !expr.flags.Any();
}

bool IsNonVirtualReg(const RtlExpr& expr) {
  return expr.op == RtlOp::kReg && !IsVirtualReg(expr);
}

bool IsPlainUserPseudo(const RtlExpr& expr, RtlMachineMode pmode, int* out_regno = nullptr) {
  if (expr.op == RtlOp::kReg && !expr.IsArgPointerReg() && expr.mode == pmode &&
      !expr.flags.Any() && expr.RegNo() >= kFirstUserPseudoRegnum) {
    if (out_regno != nullptr) {
      *out_regno = expr.RegNo();
    }
    return true;
  }
  return false;
}

// Extracts an optional pseudo `(clobber (reg:SI T_clob))` from a 2-element
// `DImode` `PARALLEL` emitted by `adddi3`/`subdi3`/`negdi2` under `!TARGET_64BIT`.
std::optional<int> ExtractPseudoClobberReg(const RtlExpr& pat) {
  if (pat.op != RtlOp::kParallel || pat.children.size() != 2) {
    return std::nullopt;
  }
  const RtlExpr& c = pat.children[1];
  if (c.op == RtlOp::kClobber && c.children.size() == 1 && c.children[0].op == RtlOp::kReg &&
      !c.children[0].IsArgPointerReg() && c.children[0].RegNo() >= kFirstUserPseudoRegnum) {
    return c.children[0].RegNo();
  }
  return std::nullopt;
}

const RtlExpr* FindRegEqualNoteDatum(absl::Span<const RtlRegNote> notes) {
  for (const RtlRegNote& note : notes) {
    if (note.list_op == RtlOp::kExprList && note.kind == RtlMachineMode::kRegEqual) {
      return &note.datum;
    }
  }
  return nullptr;
}

bool ContainsRegno(const RtlExpr& expr, int regno) {
  bool found = false;
  expr.Visit([&](const RtlExpr& node) {
    if (!found && node.op == RtlOp::kReg && !node.IsArgPointerReg() && node.RegNo() == regno) {
      found = true;
    }
  });
  return found;
}

void CollectUserPseudosInExpr(const RtlExpr& expr, absl::btree_set<int>* out) {
  expr.Visit([&](const RtlExpr& node) {
    if (node.op == RtlOp::kReg && !node.IsArgPointerReg() &&
        node.RegNo() >= kFirstUserPseudoRegnum) {
      out->insert(node.RegNo());
    }
  });
}

void CollectVirtualRegsInExpr(const RtlExpr& expr, absl::btree_set<int>* out) {
  expr.Visit([&](const RtlExpr& node) {
    int vreg = -1;
    if (IsVirtualReg(node, &vreg)) {
      out->insert(vreg);
    }
  });
}

struct ParsedInsnEntry {
  size_t orig_post_idx = 0;
  bool is_loop_note = false;
  std::optional<RtlLoopNoteKind> loop_note_kind;
  std::string raw_instruction;
  bool is_call = false;
  RtlPatternAndNotes pn;
  RtlInsn orig_rtl_insn;
  bool has_orig_rtl_insn = false;
};

struct ParsedPostCfg {
  std::vector<std::vector<ParsedInsnEntry>> blocks;
  bool has_dynamic_sp_adjust = false;
};

ConflictWitness MakeGlobalConflict(std::string reason) {
  ConflictWitness w;
  w.failing_stage = PipelineStage::kStage13Expand;
  w.is_global_conflict = true;
  w.reason = std::move(reason);
  return w;
}

ConflictWitness MakeBlockConflict(size_t block_idx, std::string reason,
                                  absl::btree_set<int> blamed_pseudos = {}) {
  ConflictWitness w;
  w.failing_stage = PipelineStage::kStage13Expand;
  w.is_global_conflict = false;
  w.blamed_blocks.insert(block_idx);
  w.blamed_pseudos = std::move(blamed_pseudos);
  w.reason = std::move(reason);
  return w;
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

bool ValidateAndParsePostCfg(const RtlControlFlowGraph& post_cfg_x, RtlMachineMode pmode,
                             ParsedPostCfg* out, ConflictWitness* conflict) {
  const size_t n_blocks = post_cfg_x.rpo_blocks.size();
  if (n_blocks == 0) {
    *conflict = MakeGlobalConflict("Empty CFG for InvertInstantiateVirtualRegs");
    return false;
  }
  constexpr int kMaxSafeOutgoingArgsSize = std::numeric_limits<int>::max() - 8;
  if (post_cfg_x.sideband.outgoing_args_size < 0 ||
      post_cfg_x.sideband.outgoing_args_size > kMaxSafeOutgoingArgsSize) {
    *conflict = MakeGlobalConflict(absl::StrFormat("Out-of-range outgoing_args_size (%d)",
                                                   post_cfg_x.sideband.outgoing_args_size));
    return false;
  }
  if (post_cfg_x.sideband.max_regno < 0) {
    *conflict = MakeGlobalConflict(
        absl::StrFormat("Negative sideband max_regno (%d)", post_cfg_x.sideband.max_regno));
    return false;
  }
  auto check_sideband_regno = [&](int r, std::string_view field) -> bool {
    if (r < 0 || r >= std::numeric_limits<int>::max()) {
      *conflict =
          MakeGlobalConflict(absl::StrFormat("Out-of-range sideband %s regno (%d)", field, r));
      return false;
    }
    return true;
  };
  for (int r : post_cfg_x.sideband.pointer_regnos) {
    if (!check_sideband_regno(r, "pointer_regnos")) return false;
  }
  for (const auto& [r, _] : post_cfg_x.sideband.reg_renumber) {
    if (!check_sideband_regno(r, "reg_renumber")) return false;
  }
  for (const auto& [r, _] : post_cfg_x.sideband.reg_n_refs) {
    if (!check_sideband_regno(r, "reg_n_refs")) return false;
  }
  for (const auto& [r, _] : post_cfg_x.sideband.reg_n_sets) {
    if (!check_sideband_regno(r, "reg_n_sets")) return false;
  }
  for (const auto& [r, _] : post_cfg_x.sideband.reg_n_deaths) {
    if (!check_sideband_regno(r, "reg_n_deaths")) return false;
  }
  for (const auto& [r, _] : post_cfg_x.sideband.reg_live_length) {
    if (!check_sideband_regno(r, "reg_live_length")) return false;
  }
  for (const auto& [r, _] : post_cfg_x.sideband.reg_n_calls_crossed) {
    if (!check_sideband_regno(r, "reg_n_calls_crossed")) return false;
  }
  for (const auto& [_, live_set] : post_cfg_x.sideband.basic_block_live_at_start) {
    for (int r : live_set) {
      if (!check_sideband_regno(r, "basic_block_live_at_start")) return false;
    }
  }

  out->blocks.clear();
  out->blocks.resize(n_blocks);
  out->has_dynamic_sp_adjust = false;

  int loop_depth = 0;
  size_t total_insns = 0;

  for (size_t b = 0; b < n_blocks; ++b) {
    const RtlBasicBlock& blk = post_cfg_x.rpo_blocks[b];
    for (size_t succ : blk.successors) {
      if (succ >= n_blocks) {
        *conflict = MakeGlobalConflict(absl::StrFormat(
            "Block %zu has out-of-range successor %zu (num_blocks=%zu)", b, succ, n_blocks));
        return false;
      }
    }
    for (size_t target : blk.addr_vec_targets) {
      if (target >= n_blocks) {
        *conflict = MakeGlobalConflict(
            absl::StrFormat("Block %zu has out-of-range addr_vec_target %zu (num_blocks=%zu)", b,
                            target, n_blocks));
        return false;
      }
    }

    absl::btree_set<int> residual_vregs_in_block;
    out->blocks[b].reserve(blk.instructions.size());
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      ++total_insns;
      ParsedInsnEntry entry;
      entry.orig_post_idx = i;
      entry.raw_instruction = blk.instructions[i];
      entry.has_orig_rtl_insn = (i < blk.rtl_insns.size());
      if (entry.has_orig_rtl_insn) {
        entry.orig_rtl_insn = blk.rtl_insns[i];
      }

      std::optional<RtlLoopNoteKind> loop_kind;
      if (entry.has_orig_rtl_insn && entry.orig_rtl_insn.loop_note_kind.has_value()) {
        loop_kind = entry.orig_rtl_insn.loop_note_kind;
      } else {
        loop_kind = ParseRtlLoopNoteKind(blk.instructions[i]);
      }
      if (loop_kind.has_value()) {
        entry.is_loop_note = true;
        entry.loop_note_kind = loop_kind;
        if (*loop_kind == RtlLoopNoteKind::kLoopBeg) {
          ++loop_depth;
        } else if (*loop_kind == RtlLoopNoteKind::kLoopEnd) {
          --loop_depth;
          if (loop_depth < 0) {
            *conflict = MakeGlobalConflict(
                absl::StrFormat("Unbalanced NOTE_INSN_LOOP_END at block %zu insn %zu", b, i));
            return false;
          }
        }
        out->blocks[b].push_back(std::move(entry));
        continue;
      }

      absl::StatusOr<RtlPatternAndNotes> parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        *conflict = MakeBlockConflict(b, absl::StrFormat("Block %zu insn %zu malformed RTL: %s", b,
                                                         i, parsed.status().message()));
        return false;
      }
      if (!IsValidRtlExprSubtree(parsed->pattern)) {
        *conflict = MakeBlockConflict(
            b, absl::StrFormat("Block %zu insn %zu invalid RTL pattern subtree", b, i));
        return false;
      }
      int64_t bad_regno = 0;
      if (HasOutOfRangeRegno(parsed->pattern, &bad_regno)) {
        *conflict =
            MakeBlockConflict(b, absl::StrFormat("Block %zu insn %zu out-of-range regno (%lld)", b,
                                                 i, static_cast<long long>(bad_regno)));
        return false;
      }
      for (const RtlRegNote& note : parsed->reg_notes) {
        if (!IsValidRegNoteKind(note.kind)) {
          *conflict = MakeBlockConflict(
              b, absl::StrFormat("Block %zu insn %zu invalid REG_NOTE kind", b, i));
          return false;
        }
        if (note.list_op == RtlOp::kExprList) {
          if (!IsValidRtlExprSubtree(note.datum)) {
            *conflict = MakeBlockConflict(
                b, absl::StrFormat("Block %zu insn %zu invalid REG_NOTE datum subtree", b, i));
            return false;
          }
          if (HasOutOfRangeRegno(note.datum, &bad_regno)) {
            *conflict = MakeBlockConflict(
                b, absl::StrFormat("Block %zu insn %zu out-of-range REG_NOTE regno (%lld)", b, i,
                                   static_cast<long long>(bad_regno)));
            return false;
          }
        }
      }

      // Check for residual virtual registers (`68..71`) in `PATTERN` and
      // `REG_NOTES` (`call_fusage` is explicitly exempt per `function.c:2476-2477`).
      CollectVirtualRegsInExpr(parsed->pattern, &residual_vregs_in_block);
      for (const RtlRegNote& note : parsed->reg_notes) {
        if (note.list_op == RtlOp::kExprList) {
          CollectVirtualRegsInExpr(note.datum, &residual_vregs_in_block);
        }
      }

      if (!parsed->has_explicit_call_fusage && entry.has_orig_rtl_insn &&
          entry.orig_rtl_insn.has_explicit_call_fusage) {
        parsed->has_explicit_call_fusage = true;
        parsed->call_fusage = entry.orig_rtl_insn.call_fusage;
      }
      for (const RtlExpr& fu : parsed->call_fusage) {
        if (HasOutOfRangeRegno(fu, &bad_regno)) {
          *conflict = MakeBlockConflict(
              b, absl::StrFormat("Block %zu insn %zu out-of-range call_fusage regno (%lld)", b, i,
                                 static_cast<long long>(bad_regno)));
          return false;
        }
      }

      entry.is_call = parsed->pattern.IsCallPattern();
      if (parsed->pattern.IsSet() && IsPlainSp(parsed->pattern.SetDest(), pmode) &&
          (parsed->pattern.SetSrc().op == RtlOp::kPlus ||
           parsed->pattern.SetSrc().op == RtlOp::kMinus) &&
          parsed->pattern.SetSrc().children.size() == 2 &&
          IsPlainSp(parsed->pattern.SetSrc().children[0], pmode)) {
        out->has_dynamic_sp_adjust = true;
      }
      entry.pn = std::move(*parsed);
      out->blocks[b].push_back(std::move(entry));
    }

    if (!residual_vregs_in_block.empty()) {
      *conflict = MakeBlockConflict(b,
                                    absl::StrFormat("Block %zu contains residual un-instantiated "
                                                    "virtual register(s) in PATTERN/REG_NOTES",
                                                    b),
                                    std::move(residual_vregs_in_block));
      return false;
    }
  }

  if (loop_depth != 0) {
    *conflict = MakeGlobalConflict(
        absl::StrFormat("Unbalanced NOTE_INSN_LOOP_BEG/END (final depth=%d)", loop_depth));
    return false;
  }
  if (total_insns == 0) {
    *conflict = MakeGlobalConflict("Input CFG contains zero instructions");
    return false;
  }
  return true;
}

struct PseudoUsageSummary {
  absl::btree_map<int, absl::btree_set<std::pair<size_t, size_t>>> pattern_insns;
  absl::btree_map<int, absl::btree_set<std::pair<size_t, size_t>>> reg_note_insns;
  absl::btree_set<int> fusage_or_sideband_pseudos;
  absl::btree_set<int> all_used_pseudos;
};

PseudoUsageSummary AnalyzePseudoUsage(const RtlControlFlowGraph& post_cfg_x,
                                      const ParsedPostCfg& parsed) {
  PseudoUsageSummary usage;
  auto add_sideband = [&](int r) {
    if (r >= kFirstUserPseudoRegnum) {
      usage.fusage_or_sideband_pseudos.insert(r);
      usage.all_used_pseudos.insert(r);
    }
  };
  for (int r : post_cfg_x.sideband.pointer_regnos) add_sideband(r);
  for (const auto& [r, _] : post_cfg_x.sideband.reg_renumber) add_sideband(r);
  for (const auto& [r, _] : post_cfg_x.sideband.reg_n_refs) add_sideband(r);
  for (const auto& [r, _] : post_cfg_x.sideband.reg_n_sets) add_sideband(r);
  for (const auto& [r, _] : post_cfg_x.sideband.reg_n_deaths) add_sideband(r);
  for (const auto& [r, _] : post_cfg_x.sideband.reg_live_length) add_sideband(r);
  for (const auto& [r, _] : post_cfg_x.sideband.reg_n_calls_crossed) add_sideband(r);
  for (const auto& [_, live_set] : post_cfg_x.sideband.basic_block_live_at_start) {
    for (int r : live_set) add_sideband(r);
  }

  for (size_t b = 0; b < parsed.blocks.size(); ++b) {
    for (size_t i = 0; i < parsed.blocks[b].size(); ++i) {
      const ParsedInsnEntry& entry = parsed.blocks[b][i];
      if (entry.is_loop_note) {
        continue;
      }
      absl::btree_set<int> pat_regs;
      CollectUserPseudosInExpr(entry.pn.pattern, &pat_regs);
      for (int r : pat_regs) {
        usage.pattern_insns[r].insert({b, i});
        usage.all_used_pseudos.insert(r);
      }
      for (const RtlRegNote& note : entry.pn.reg_notes) {
        if (note.list_op != RtlOp::kExprList) {
          continue;
        }
        absl::btree_set<int> note_regs;
        CollectUserPseudosInExpr(note.datum, &note_regs);
        for (int r : note_regs) {
          usage.reg_note_insns[r].insert({b, i});
          usage.all_used_pseudos.insert(r);
        }
      }
      for (const RtlExpr& fu : entry.pn.call_fusage) {
        absl::btree_set<int> fu_regs;
        CollectUserPseudosInExpr(fu, &fu_regs);
        for (int r : fu_regs) add_sideband(r);
      }
    }
  }
  return usage;
}

bool IsPseudoPrivateToProducerRange(const PseudoUsageSummary& usage, int regno, size_t block_idx,
                                    size_t prod_start, size_t prod_end, bool allow_consumer,
                                    size_t consumer_idx) {
  if (regno < kFirstUserPseudoRegnum || usage.fusage_or_sideband_pseudos.contains(regno)) {
    return false;
  }
  if (auto it = usage.reg_note_insns.find(regno); it != usage.reg_note_insns.end()) {
    for (const auto& [nb, ni] : it->second) {
      if (nb != block_idx || ni < prod_start || ni >= prod_end) {
        return false;
      }
    }
  }
  if (auto it = usage.pattern_insns.find(regno); it != usage.pattern_insns.end()) {
    for (const auto& [pb, pi] : it->second) {
      const bool in_prod = (pb == block_idx && pi >= prod_start && pi < prod_end);
      const bool in_cons = (allow_consumer && pb == block_idx && pi == consumer_idx);
      if (!in_prod && !in_cons) {
        return false;
      }
    }
  }
  return true;
}

bool IsContiguousPseudoRange(const absl::btree_set<int>& pseudos, int* out_min, int* out_max) {
  if (pseudos.empty()) {
    return false;
  }
  const int lo = *pseudos.begin();
  const int hi = *pseudos.rbegin();
  const int64_t span = static_cast<int64_t>(hi) - static_cast<int64_t>(lo) + 1;
  if (span <= 0 || static_cast<uint64_t>(span) != pseudos.size()) {
    return false;
  }
  *out_min = lo;
  *out_max = hi;
  return true;
}

void ReplaceRegInTree(RtlExpr* expr, int regno, RtlMachineMode mode, const RtlExpr& replacement) {
  if (expr->op == RtlOp::kReg && !expr->IsArgPointerReg() && expr->RegNo() == regno &&
      expr->mode == mode) {
    *expr = replacement;
    return;
  }
  for (RtlExpr& child : expr->children) {
    ReplaceRegInTree(&child, regno, mode, replacement);
  }
}

void ReplacePlusBaseRegInTree(RtlExpr* expr, const RtlExpr& base, int regno, RtlMachineMode pmode,
                              const RtlExpr& replacement) {
  if (expr->op == RtlOp::kPlus && expr->mode == pmode && expr->children.size() == 2 &&
      StrictRtxEqualP(expr->children[0], base) && expr->children[1].op == RtlOp::kReg &&
      !expr->children[1].IsArgPointerReg() && expr->children[1].RegNo() == regno &&
      expr->children[1].mode == pmode) {
    *expr = replacement;
    return;
  }
  for (RtlExpr& child : expr->children) {
    ReplacePlusBaseRegInTree(&child, base, regno, pmode, replacement);
  }
}

struct UnwoundSnapshot {
  size_t prod_start = 0;
  RtlExpr expr;
  int t_min = 0;
  int t_max = 0;
  absl::btree_set<int> defined_pseudos;
};

// Unwinds consecutive single-use helper instructions backwards from `last_idx`
// (`[prod_start, prev_end)`), recording every clean contiguous-pseudo snapshot.
// Handles `ForceOperand`/`ExpandBinop` chains including `-32768` double
// `REG_EQUAL`, `-fpic` `REG_EQUAL` constants, `ExpandMult` `REG_EQUAL`, and
// `!TARGET_64BIT` `DImode` scratch clobbers.
std::vector<UnwoundSnapshot> UnwindForceOperandChain(const ParsedPostCfg& parsed,
                                                     const PseudoUsageSummary& usage,
                                                     size_t block_idx, size_t last_idx,
                                                     size_t prev_end, size_t consumer_idx,
                                                     RtlMachineMode pmode) {
  std::vector<UnwoundSnapshot> snapshots;
  const ParsedInsnEntry& tail = parsed.blocks[block_idx][last_idx];
  if (tail.is_loop_note || tail.is_call || IsAnyJumpOrReturnTopExpr(tail.pn.pattern)) {
    return snapshots;
  }
  const RtlExpr* tail_set = SingleSetOfPattern(tail.pn.pattern);
  int t_out = -1;
  if (tail_set == nullptr || !IsPlainUserPseudo(tail_set->SetDest(), pmode, &t_out)) {
    return snapshots;
  }

  absl::btree_set<int> defined;
  defined.insert(t_out);
  if (std::optional<int> clob = ExtractPseudoClobberReg(tail.pn.pattern); clob.has_value()) {
    defined.insert(*clob);
  }

  RtlExpr cur_expr = tail_set->SetSrc();
  absl::btree_set<int> pending_subtemps;
  size_t cur_start = last_idx;

  auto maybe_record_snapshot = [&]() {
    if (!pending_subtemps.empty()) {
      return;
    }
    int lo = 0;
    int hi = 0;
    if (!IsContiguousPseudoRange(defined, &lo, &hi)) {
      return;
    }
    for (int r : defined) {
      if (!IsPseudoPrivateToProducerRange(usage, r, block_idx, cur_start, prev_end,
                                          /*allow_consumer=*/(r == t_out), consumer_idx)) {
        return;
      }
    }
    snapshots.push_back(UnwoundSnapshot{
        .prod_start = cur_start,
        .expr = cur_expr,
        .t_min = lo,
        .t_max = hi,
        .defined_pseudos = defined,
    });
  };

  auto has_earlier_pattern_use = [&](int regno, size_t before_idx) -> bool {
    const auto it = usage.pattern_insns.find(regno);
    if (it == usage.pattern_insns.end()) {
      return false;
    }
    for (const auto& [pb, pi] : it->second) {
      if (pb == block_idx && pi < before_idx) {
        return true;
      }
    }
    return false;
  };

  auto is_eq_shortcut_applicable = [](const RtlExpr* eq, const RtlExpr& rhs) -> bool {
    return eq != nullptr && ((IsConstantP(*eq) && !IsConstantP(rhs)) ||
                             (eq->op == RtlOp::kMult && eq->children.size() == 2 &&
                              eq->children[1].op == RtlOp::kConstInt && rhs.op != RtlOp::kMult));
  };

  auto queue_private_rhs_subtemps = [&](const RtlExpr& rhs, const RtlExpr& skip_expr, int dest_reg,
                                        size_t insn_idx) {
    absl::btree_set<int> rhs_regs;
    CollectUserPseudosInExpr(rhs, &rhs_regs);
    for (int r : rhs_regs) {
      const bool can_queue =
          !defined.contains(r) || (r == dest_reg && has_earlier_pattern_use(r, insn_idx));
      if (can_queue && !ContainsRegno(skip_expr, r) &&
          IsPseudoPrivateToProducerRange(usage, r, block_idx, /*prod_start=*/0, prev_end,
                                         /*allow_consumer=*/(r == t_out), consumer_idx)) {
        pending_subtemps.insert(r);
      }
    }
  };

  // Handle PIC / `synth_mult` `REG_EQUAL` shortcut on `tail` itself if applicable.
  if (const RtlExpr* eq = FindRegEqualNoteDatum(tail.pn.reg_notes);
      is_eq_shortcut_applicable(eq, cur_expr)) {
    const RtlExpr orig_rhs = cur_expr;
    absl::btree_set<int> rhs_regs;
    CollectUserPseudosInExpr(orig_rhs, &rhs_regs);
    if (eq->op == RtlOp::kMult || !rhs_regs.empty()) {
      cur_expr = *eq;
      queue_private_rhs_subtemps(orig_rhs, *eq, t_out, last_idx);
    }
  }
  maybe_record_snapshot();

  constexpr size_t kMaxUnwindSteps = 16;
  for (size_t step = 0; step < kMaxUnwindSteps && cur_start > 0; ++step) {
    const size_t prev_idx = cur_start - 1;
    const ParsedInsnEntry& prev = parsed.blocks[block_idx][prev_idx];
    if (prev.is_loop_note || prev.is_call || IsAnyJumpOrReturnTopExpr(prev.pn.pattern)) {
      break;
    }
    const RtlExpr* prev_set = SingleSetOfPattern(prev.pn.pattern);
    int t_p = -1;
    if (prev_set == nullptr || !IsPlainUserPseudo(prev_set->SetDest(), pmode, &t_p)) {
      break;
    }
    const bool in_expr = ContainsRegno(cur_expr, t_p);
    const bool in_pending = pending_subtemps.contains(t_p);
    if (!in_expr && !in_pending) {
      break;
    }
    // Check that `t_p` is NOT used outside `[0, prev_end)` (and never in consumer
    // unless `t_p == t_out` via in-place reuse!). Earlier occurrences `< prev_idx`
    // inside `block_idx` are allowed so `-O0`/`-O1` `synth_mult` in-place `accum`
    // reuse (`expmed.c:2234-2312`) can unwind cleanly; `maybe_record_snapshot()`
    // still enforces exact `[cur_start, prev_end)` privacy.
    if (!IsPseudoPrivateToProducerRange(usage, t_p, block_idx, /*prod_start=*/0, prev_end,
                                        /*allow_consumer=*/(t_p == t_out), consumer_idx)) {
      break;
    }

    cur_start = prev_idx;
    defined.insert(t_p);
    if (std::optional<int> clob = ExtractPseudoClobberReg(prev.pn.pattern); clob.has_value()) {
      defined.insert(*clob);
    }
    pending_subtemps.erase(t_p);

    const RtlExpr& prev_rhs = prev_set->SetSrc();
    const RtlExpr* eq = FindRegEqualNoteDatum(prev.pn.reg_notes);
    if (in_expr && is_eq_shortcut_applicable(eq, prev_rhs)) {
      ReplaceRegInTree(&cur_expr, t_p, pmode, *eq);
      queue_private_rhs_subtemps(prev_rhs, *eq, t_p, prev_idx);
    } else if (in_expr) {
      ReplaceRegInTree(&cur_expr, t_p, pmode, prev_rhs);
    } else {
      // `t_p` was in `pending_subtemps`: add any earlier private temps from `prev_rhs`.
      queue_private_rhs_subtemps(prev_rhs, cur_expr, t_p, prev_idx);
    }
    maybe_record_snapshot();
  }
  return snapshots;
}

struct CollapsedSplit {
  size_t block_idx = 0;
  size_t consumer_idx = 0;
  size_t prod_start = 0;
  size_t prod_end = 0;
  int t_min = 0;
  int t_max = 0;
  // Pattern of the consumer AFTER collapsing this split (and any later splits
  // on the same consumer if collapsed together).
  RtlExpr pre_consumer_pat_with_later;
  // Standalone pattern transformation applied to a consumer AST when collapsing
  // ONLY this split (supports partial suffix cutoffs on multi-split consumers).
  enum class TransformKind : uint8_t {
    kReplaceSetPattern,
    kReplacePlusBaseTemp,
    kReplaceTemp,
  };
  TransformKind transform_kind = TransformKind::kReplaceTemp;
  int temp_regno = 0;
  RtlExpr match_base;
  RtlExpr replacement_expr;
};

void ApplySplitTransformToPattern(const CollapsedSplit& s, RtlMachineMode pmode, RtlExpr* pat) {
  switch (s.transform_kind) {
    case CollapsedSplit::TransformKind::kReplaceSetPattern:
      *pat = s.replacement_expr;
      return;
    case CollapsedSplit::TransformKind::kReplacePlusBaseTemp:
      ReplacePlusBaseRegInTree(pat, s.match_base, s.temp_regno, pmode, s.replacement_expr);
      return;
    case CollapsedSplit::TransformKind::kReplaceTemp:
      ReplaceRegInTree(pat, s.temp_regno, pmode, s.replacement_expr);
      return;
  }
}

bool VerifySplitCandidateLocally(const RtlControlFlowGraph& post_cfg_x,
                                 const ParsedInsnEntry& consumer, const CompilationProfile& profile,
                                 size_t block_idx, size_t prod_start, size_t consumer_idx,
                                 int t_min, int expected_post_max_regno,
                                 const RtlExpr& pre_consumer_pat) {
  RtlControlFlowGraph mini;
  mini.pass = post_cfg_x.pass;
  mini.sideband.outgoing_args_size = post_cfg_x.sideband.outgoing_args_size;
  mini.sideband.max_regno = t_min;
  RtlBasicBlock blk;
  blk.id = 0;
  RtlInsn insn;
  if (consumer.is_call) {
    insn.canonical_pattern = CanonicalizeRtlPattern(pre_consumer_pat.ToGccPrintRtlString());
    insn.has_explicit_call_fusage = consumer.pn.has_explicit_call_fusage;
    insn.call_fusage = consumer.pn.call_fusage;
  } else {
    insn.canonical_pattern = FormatPatternAndNotesExact(pre_consumer_pat, consumer.pn.reg_notes);
  }
  blk.AddInsn(std::move(insn));
  mini.rpo_blocks.push_back(std::move(blk));

  const VirtualRegsPassResult res = RunInstantiateVirtualRegsPass(mini, profile);
  if (!res.ok || res.post_cfg.rpo_blocks.size() != 1) {
    return false;
  }
  if (res.post_cfg.sideband.max_regno != expected_post_max_regno) {
    return false;
  }
  const auto& got = res.post_cfg.rpo_blocks[0].instructions;
  const auto& exp_blk = post_cfg_x.rpo_blocks[block_idx].instructions;
  const size_t expected_len = consumer_idx - prod_start + 1;
  if (got.size() != expected_len) {
    return false;
  }
  for (size_t k = 0; k < expected_len; ++k) {
    if (CanonicalizeRtlPattern(got[k]) != CanonicalizeRtlPattern(exp_blk[prod_start + k])) {
      return false;
    }
  }
  return true;
}

std::vector<std::pair<int, int>> CandidateBaseVirtualMappings(const RtlExpr& base,
                                                              const VirtualRegsOffsets& offsets) {
  std::vector<std::pair<int, int>> out;
  if (IsPlainArgp(base, offsets.pmode)) {
    out.push_back({kVirtualIncomingArgsRegnum, offsets.in_arg_offset});
  } else if (IsPlainFp(base, offsets.pmode)) {
    out.push_back({kVirtualStackVarsRegnum, offsets.var_offset});
  } else if (IsPlainSp(base, offsets.pmode)) {
    out.push_back({kVirtualStackDynamicRegnum, offsets.dynamic_offset});
    out.push_back({kVirtualOutgoingArgsRegnum, offsets.out_arg_offset});
  }
  return out;
}

// Checks whether every occurrence of `(reg:Pmode temp_regno)` inside `expr` is
// child 1 of `(plus:Pmode BASE (reg:Pmode temp_regno))` with identical `BASE`,
// returning that `BASE` if found.
std::optional<RtlExpr> FindUniformPlusBaseForTemp(const RtlExpr& expr, int temp_regno,
                                                  RtlMachineMode pmode) {
  std::optional<RtlExpr> found_base;
  bool valid = true;
  auto dfs = [&](auto& self, const RtlExpr& node) -> void {
    if (!valid) {
      return;
    }
    if (node.op == RtlOp::kPlus && node.mode == pmode && node.children.size() == 2 &&
        node.children[1].op == RtlOp::kReg && !node.children[1].IsArgPointerReg() &&
        node.children[1].RegNo() == temp_regno && node.children[1].mode == pmode) {
      const RtlExpr& b = node.children[0];
      if (!IsPlainArgp(b, pmode) && !IsPlainFp(b, pmode) && !IsPlainSp(b, pmode)) {
        valid = false;
        return;
      }
      if (!found_base.has_value()) {
        found_base = b;
      } else if (!StrictRtxEqualP(*found_base, b)) {
        valid = false;
      }
      return;
    }
    if (node.op == RtlOp::kReg && !node.IsArgPointerReg() && node.RegNo() == temp_regno) {
      valid = false;
      return;
    }
    for (const RtlExpr& ch : node.children) {
      self(self, ch);
    }
  };
  dfs(dfs, expr);
  if (!valid || !found_base.has_value()) {
    return std::nullopt;
  }
  return found_base;
}

std::optional<CollapsedSplit> TryExtractNextSplitOnConsumer(
    const RtlControlFlowGraph& post_cfg_x, const ParsedPostCfg& parsed,
    const PseudoUsageSummary& usage, const VirtualRegsOffsets& offsets,
    const CompilationProfile& profile, size_t b, size_t c_idx, size_t prev_end,
    const RtlExpr& cur_consumer_pat, int expected_t_max, int consumer_t_max,
    int max_all_used_pseudo) {
  if (prev_end == 0) {
    return std::nullopt;
  }
  const size_t last_idx = prev_end - 1;
  const ParsedInsnEntry& consumer = parsed.blocks[b][c_idx];
  const ParsedInsnEntry& tail = parsed.blocks[b][last_idx];
  if (tail.is_loop_note || tail.is_call || IsAnyJumpOrReturnTopExpr(tail.pn.pattern)) {
    return std::nullopt;
  }
  const RtlExpr* tail_set = SingleSetOfPattern(tail.pn.pattern);
  int t_out = -1;
  if (tail_set == nullptr || !IsPlainUserPseudo(tail_set->SetDest(), offsets.pmode, &t_out)) {
    return std::nullopt;
  }
  if (!ContainsRegno(cur_consumer_pat, t_out)) {
    return std::nullopt;
  }

  const std::vector<UnwoundSnapshot> snaps =
      UnwindForceOperandChain(parsed, usage, b, last_idx, prev_end, c_idx, offsets.pmode);
  if (snaps.empty()) {
    return std::nullopt;
  }

  auto try_candidate = [&](size_t prod_start, int t_min, int t_max,
                           CollapsedSplit::TransformKind kind, const RtlExpr& match_base,
                           const RtlExpr& repl) -> std::optional<CollapsedSplit> {
    if (expected_t_max >= 0) {
      if (t_max != expected_t_max) {
        return std::nullopt;
      }
    } else if (t_max < max_all_used_pseudo) {
      return std::nullopt;
    }
    const int eff_consumer_t_max = (consumer_t_max >= 0) ? consumer_t_max : t_max;
    CollapsedSplit cand;
    cand.block_idx = b;
    cand.consumer_idx = c_idx;
    cand.prod_start = prod_start;
    cand.prod_end = prev_end;
    cand.t_min = t_min;
    cand.t_max = t_max;
    cand.transform_kind = kind;
    cand.temp_regno = t_out;
    cand.match_base = match_base;
    cand.replacement_expr = repl;
    cand.pre_consumer_pat_with_later = cur_consumer_pat;
    ApplySplitTransformToPattern(cand, offsets.pmode, &cand.pre_consumer_pat_with_later);
    if (VerifySplitCandidateLocally(post_cfg_x, consumer, profile, b, prod_start, c_idx, t_min,
                                    eff_consumer_t_max + 1, cand.pre_consumer_pat_with_later)) {
      return cand;
    }
    return std::nullopt;
  };

  // 1. Matcher S4 (`function.c:2673-2707`): `(set BASE (reg T_out))`.
  if (cur_consumer_pat.IsSet() && cur_consumer_pat.SetSrc().op == RtlOp::kReg &&
      !cur_consumer_pat.SetSrc().IsArgPointerReg() && cur_consumer_pat.SetSrc().RegNo() == t_out &&
      cur_consumer_pat.SetSrc().mode == offsets.pmode) {
    const RtlExpr& dst_base = cur_consumer_pat.SetDest();
    const auto mappings = CandidateBaseVirtualMappings(dst_base, offsets);
    for (size_t si = snaps.size(); si > 0; --si) {
      const UnwoundSnapshot& snap = snaps[si - 1];
      for (const auto& [vreg, off] : mappings) {
        if (off != 0) {
          if (snap.expr.op == RtlOp::kPlus && snap.expr.mode == offsets.pmode &&
              snap.expr.children.size() == 2 && snap.expr.children[1].op == RtlOp::kConstInt &&
              Wrap32(snap.expr.children[1].int_val) == NegateWrap32(off)) {
            const RtlExpr& src_cand = snap.expr.children[0];
            if (IsNonVirtualReg(src_cand) || src_cand.op == RtlOp::kPlus) {
              const RtlExpr repl =
                  RtlExpr::MakeSet(RtlExpr::MakeReg(offsets.pmode, vreg), src_cand);
              if (auto ok = try_candidate(snap.prod_start, snap.t_min, snap.t_max,
                                          CollapsedSplit::TransformKind::kReplaceSetPattern,
                                          dst_base, repl);
                  ok.has_value()) {
                return ok;
              }
            }
          }
        } else if (snap.expr.op == RtlOp::kPlus) {
          const RtlExpr repl = RtlExpr::MakeSet(RtlExpr::MakeReg(offsets.pmode, vreg), snap.expr);
          if (auto ok =
                  try_candidate(snap.prod_start, snap.t_min, snap.t_max,
                                CollapsedSplit::TransformKind::kReplaceSetPattern, dst_base, repl);
              ok.has_value()) {
            return ok;
          }
        }
      }
    }
  }

  auto wrap_pic_const = [&](const RtlExpr& e) -> RtlExpr {
    if (e.op == RtlOp::kPlus && e.mode == offsets.pmode && e.children.size() == 2 &&
        e.children[0].op == RtlOp::kSymbolRef && e.children[1].op == RtlOp::kConstInt) {
      return RtlExpr::MakeUnary(RtlOp::kConst, offsets.pmode, e);
    }
    return e;
  };

  // 2. Matcher S1 (`function.c:2793-2796`): `(set T_out C_post)` (or PIC move) +
  //    consumer containing `(plus BASE T_out)`.
  //    Always emit `(plus vreg c_pre)` even when `c_pre == 0`, because S1 only
  //    executes inside `case PLUS:` (`function.c:2743-2796`), never `case REG:`
  //    (which calls `force_operand` -> S2b instead of `gen_move_insn`).
  if (std::optional<RtlExpr> base =
          FindUniformPlusBaseForTemp(cur_consumer_pat, t_out, offsets.pmode);
      base.has_value()) {
    const auto mappings = CandidateBaseVirtualMappings(*base, offsets);
    for (const UnwoundSnapshot& snap : snaps) {
      const RtlExpr const_cand = wrap_pic_const(snap.expr);
      if (!IsConstantP(const_cand)) {
        continue;
      }
      for (const auto& [vreg, off] : mappings) {
        const RtlExpr c_pre = PlusConstant(const_cand, NegateWrap32(off));
        const RtlExpr repl = RtlExpr::MakeBinary(RtlOp::kPlus, offsets.pmode,
                                                 RtlExpr::MakeReg(offsets.pmode, vreg), c_pre);
        if (auto ok =
                try_candidate(snap.prod_start, snap.t_min, snap.t_max,
                              CollapsedSplit::TransformKind::kReplacePlusBaseTemp, *base, repl);
            ok.has_value()) {
          return ok;
        }
      }
    }
  }

  // 3. Matcher S3 (`function.c:2793, 2797-2814`) & Matcher S2 (`function.c:2950-2958`).
  for (const UnwoundSnapshot& snap : snaps) {
    if (snap.expr.op != RtlOp::kPlus || snap.expr.mode != offsets.pmode ||
        snap.expr.children.size() != 2) {
      continue;
    }
    const RtlExpr& lhs = snap.expr.children[0];
    const RtlExpr& rhs = snap.expr.children[1];
    const RtlExpr rhs_const = wrap_pic_const(rhs);

    // 3a. S3-nested: `(plus (plus BASE foo) C_post)` with burnt temp `t_burnt = t_min - 1`.
    const int t_burnt = snap.t_min - 1;
    const bool burnt_ok =
        (t_burnt >= kFirstUserPseudoRegnum && !usage.all_used_pseudos.contains(t_burnt));
    if (burnt_ok && IsConstantP(rhs_const) && lhs.op == RtlOp::kPlus && lhs.children.size() == 2) {
      const RtlExpr& inner_base = lhs.children[0];
      const RtlExpr& foo = lhs.children[1];
      for (const auto& [vreg, off] : CandidateBaseVirtualMappings(inner_base, offsets)) {
        const RtlExpr c_pre = PlusConstant(rhs_const, NegateWrap32(off));
        const RtlExpr inner = RtlExpr::MakeBinary(RtlOp::kPlus, offsets.pmode,
                                                  RtlExpr::MakeReg(offsets.pmode, vreg), foo);
        const RtlExpr repl = RtlExpr::MakeBinary(RtlOp::kPlus, offsets.pmode, inner, c_pre);
        if (auto ok = try_candidate(snap.prod_start, t_burnt, snap.t_max,
                                    CollapsedSplit::TransformKind::kReplaceTemp, inner_base, repl);
            ok.has_value()) {
          return ok;
        }
      }
    }

    // 3b. S3-flat: `(plus BASE C_post)` with burnt temp `t_burnt = t_min - 1`.
    if (burnt_ok && IsConstantP(rhs_const)) {
      for (const auto& [vreg, off] : CandidateBaseVirtualMappings(lhs, offsets)) {
        const RtlExpr c_pre = PlusConstant(rhs_const, NegateWrap32(off));
        const RtlExpr repl = RtlExpr::MakeBinary(RtlOp::kPlus, offsets.pmode,
                                                 RtlExpr::MakeReg(offsets.pmode, vreg), c_pre);
        if (auto ok = try_candidate(snap.prod_start, t_burnt, snap.t_max,
                                    CollapsedSplit::TransformKind::kReplaceTemp, lhs, repl);
            ok.has_value()) {
          return ok;
        }
      }
    }

    // 3c. S2 (a & b): bare virtual reg `(reg 69)` or `(reg 70)` with `offset != 0`,
    //     unwound to `(plus BASE (const_int offset))` (NO burnt temp).
    if (rhs.op == RtlOp::kConstInt) {
      for (const auto& [vreg, off] : CandidateBaseVirtualMappings(lhs, offsets)) {
        if (off != 0 && Wrap32(rhs.int_val) == Wrap32(off)) {
          const RtlExpr repl = RtlExpr::MakeReg(offsets.pmode, vreg);
          if (auto ok = try_candidate(snap.prod_start, snap.t_min, snap.t_max,
                                      CollapsedSplit::TransformKind::kReplaceTemp, lhs, repl);
              ok.has_value()) {
            return ok;
          }
        }
      }
    }
  }
  return std::nullopt;
}

int ComputeMaxNonSplitRegno(const RtlControlFlowGraph& post_cfg_x, const ParsedPostCfg& parsed,
                            absl::Span<const CollapsedSplit> active_splits) {
  absl::btree_set<std::pair<size_t, size_t>> removed_insns;
  absl::btree_set<int> collapsed_pseudos;
  for (const CollapsedSplit& s : active_splits) {
    for (size_t i = s.prod_start; i < s.prod_end; ++i) {
      removed_insns.insert({s.block_idx, i});
    }
    for (int64_t r = s.t_min; r <= s.t_max; ++r) {
      collapsed_pseudos.insert(static_cast<int>(r));
    }
  }

  int max_r = kFirstUserPseudoRegnum - 1;
  auto note_reg = [&](int r) {
    if (r >= kFirstUserPseudoRegnum && !collapsed_pseudos.contains(r)) {
      max_r = std::max(max_r, r);
    }
  };
  for (int r : post_cfg_x.sideband.pointer_regnos) note_reg(r);
  for (const auto& [r, _] : post_cfg_x.sideband.reg_renumber) note_reg(r);
  for (const auto& [r, _] : post_cfg_x.sideband.reg_n_refs) note_reg(r);
  for (const auto& [r, _] : post_cfg_x.sideband.reg_n_sets) note_reg(r);
  for (const auto& [r, _] : post_cfg_x.sideband.reg_n_deaths) note_reg(r);
  for (const auto& [r, _] : post_cfg_x.sideband.reg_live_length) note_reg(r);
  for (const auto& [r, _] : post_cfg_x.sideband.reg_n_calls_crossed) note_reg(r);
  for (const auto& [_, live_set] : post_cfg_x.sideband.basic_block_live_at_start) {
    for (int r : live_set) note_reg(r);
  }
  for (size_t b = 0; b < parsed.blocks.size(); ++b) {
    for (size_t i = 0; i < parsed.blocks[b].size(); ++i) {
      if (removed_insns.contains({b, i}) || parsed.blocks[b][i].is_loop_note) {
        continue;
      }
      absl::btree_set<int> regs;
      CollectUserPseudosInExpr(parsed.blocks[b][i].pn.pattern, &regs);
      for (const RtlRegNote& note : parsed.blocks[b][i].pn.reg_notes) {
        if (note.list_op == RtlOp::kExprList) {
          CollectUserPseudosInExpr(note.datum, &regs);
        }
      }
      for (const RtlExpr& fu : parsed.blocks[b][i].pn.call_fusage) {
        CollectUserPseudosInExpr(fu, &regs);
      }
      for (int r : regs) note_reg(r);
    }
  }
  return max_r;
}

std::vector<CollapsedSplit> DiscoverMaximalSplitSuffix(const RtlControlFlowGraph& post_cfg_x,
                                                       const ParsedPostCfg& parsed,
                                                       const PseudoUsageSummary& usage,
                                                       const VirtualRegsOffsets& offsets,
                                                       const CompilationProfile& profile) {
  int max_all_used = kFirstUserPseudoRegnum - 1;
  if (!usage.all_used_pseudos.empty()) {
    max_all_used = *usage.all_used_pseudos.rbegin();
  }
  // Enforce exact upper bound `T_max(S_m) == post_cfg_x.sideband.max_regno - 1`
  // when `post_cfg_x.sideband.max_regno > 0`.
  int expected_t_max =
      (post_cfg_x.sideband.max_regno > 0) ? (post_cfg_x.sideband.max_regno - 1) : -1;

  std::vector<CollapsedSplit> rev_splits;
  for (size_t b = parsed.blocks.size(); b > 0; --b) {
    const size_t blk_idx = b - 1;
    const auto& insns = parsed.blocks[blk_idx];
    size_t c_idx = insns.size();
    while (c_idx > 0) {
      --c_idx;
      if (insns[c_idx].is_loop_note) {
        continue;
      }
      RtlExpr cur_pat = insns[c_idx].pn.pattern;
      size_t prev_end = c_idx;
      int consumer_t_max = -1;
      while (prev_end > 0) {
        std::optional<CollapsedSplit> split = TryExtractNextSplitOnConsumer(
            post_cfg_x, parsed, usage, offsets, profile, blk_idx, c_idx, prev_end, cur_pat,
            expected_t_max, consumer_t_max, max_all_used);
        if (!split.has_value()) {
          break;
        }
        if (consumer_t_max < 0) {
          consumer_t_max = split->t_max;
        }
        cur_pat = split->pre_consumer_pat_with_later;
        prev_end = split->prod_start;
        expected_t_max = split->t_min - 1;
        rev_splits.push_back(std::move(*split));
      }
      c_idx = prev_end;
    }
  }

  std::reverse(rev_splits.begin(), rev_splits.end());

  // Trim prefix so `T_min(S_1) > max_non_split_regno` holds strictly.
  size_t start = 0;
  while (start < rev_splits.size()) {
    const absl::Span<const CollapsedSplit> suffix(rev_splits.data() + start,
                                                  rev_splits.size() - start);
    const int max_non_split = ComputeMaxNonSplitRegno(post_cfg_x, parsed, suffix);
    if (suffix[0].t_min > max_non_split) {
      break;
    }
    ++start;
  }
  if (start > 0) {
    rev_splits.erase(rev_splits.begin(), rev_splits.begin() + static_cast<ptrdiff_t>(start));
  }
  return rev_splits;
}

struct WorkingInsn {
  ParsedInsnEntry entry;
};

struct WorkingCfg {
  std::vector<std::vector<WorkingInsn>> blocks;
  int pre_max_regno = 0;
  std::vector<int> block_entry_next_regno;
};

WorkingCfg BuildWorkingCfgForSplitSuffix(const RtlControlFlowGraph& post_cfg_x,
                                         const ParsedPostCfg& parsed,
                                         absl::Span<const CollapsedSplit> active_splits) {
  WorkingCfg work;
  const size_t n_blocks = parsed.blocks.size();
  work.blocks.resize(n_blocks);
  work.pre_max_regno =
      active_splits.empty() ? post_cfg_x.sideband.max_regno : active_splits[0].t_min;

  absl::btree_set<std::pair<size_t, size_t>> removed_insns;
  absl::btree_map<std::pair<size_t, size_t>, std::vector<const CollapsedSplit*>> by_consumer;
  for (const CollapsedSplit& s : active_splits) {
    for (size_t i = s.prod_start; i < s.prod_end; ++i) {
      removed_insns.insert({s.block_idx, i});
    }
    by_consumer[{s.block_idx, s.consumer_idx}].push_back(&s);
  }

  work.block_entry_next_regno.assign(n_blocks, work.pre_max_regno);
  int running_next = work.pre_max_regno;
  for (size_t b = 0; b < n_blocks; ++b) {
    work.block_entry_next_regno[b] = running_next;
    for (const CollapsedSplit& s : active_splits) {
      if (s.block_idx == b) {
        running_next = std::max(running_next, s.t_max + 1);
      }
    }
  }

  for (size_t b = 0; b < n_blocks; ++b) {
    work.blocks[b].reserve(parsed.blocks[b].size());
    for (size_t i = 0; i < parsed.blocks[b].size(); ++i) {
      if (removed_insns.contains({b, i})) {
        continue;
      }
      WorkingInsn w;
      w.entry = parsed.blocks[b][i];
      if (auto it = by_consumer.find({b, i}); it != by_consumer.end()) {
        // Apply per-consumer splits in reverse chronological order so multi-split
        // consumers compose cleanly for any suffix cutoff.
        const auto& splits_for_c = it->second;
        for (size_t k = splits_for_c.size(); k > 0; --k) {
          const CollapsedSplit* sp = splits_for_c[k - 1];
          const RtlMachineMode pmode = sp->replacement_expr.IsSet()
                                           ? sp->replacement_expr.SetDest().mode
                                           : sp->replacement_expr.mode;
          ApplySplitTransformToPattern(*sp, pmode, &w.entry.pn.pattern);
        }
      }
      work.blocks[b].push_back(std::move(w));
    }
  }
  return work;
}

struct UninstantiateOptions {
  VirtualRegsOffsets offsets;
  SpOrigin sp_mem_origin = SpOrigin::kVirtualOutgoingArgs;
  SpOrigin sp_value_origin = SpOrigin::kKeepNativeSp;
  bool rewrite_fp_special = true;
};

void UninstantiateExpr(RtlExpr* expr, bool inside_mem, bool inside_subreg, bool in_reg_notes,
                       const UninstantiateOptions& opts) {
  const RtlMachineMode pmode = opts.offsets.pmode;
  switch (expr->op) {
    case RtlOp::kConstInt:
    case RtlOp::kConstDouble:
    case RtlOp::kConst:
    case RtlOp::kSymbolRef:
    case RtlOp::kCodeLabel:
    case RtlOp::kPc:
    case RtlOp::kCc0:
    case RtlOp::kAsmInput:
    case RtlOp::kAddrVec:
    case RtlOp::kAddrDiffVec:
    case RtlOp::kReturn:
    case RtlOp::kNil:
    case RtlOp::kConstString:
    case RtlOp::kLabelRef:
    case RtlOp::kScratch:
    case RtlOp::kNote:
      return;

    case RtlOp::kSet: {
      if (expr->children.size() != 2) {
        return;
      }
      // If S4 already restored a virtual `SET_DEST`, `function.c:2673-2707` does
      // not recurse into `SET_SRC`; leave the `SET` intact.
      if (IsVirtualReg(expr->children[0])) {
        return;
      }
      const bool dst_is_special_hard = IsPlainArgp(expr->children[0], pmode) ||
                                       IsPlainFp(expr->children[0], pmode) ||
                                       IsPlainSp(expr->children[0], pmode);
      if (dst_is_special_hard) {
        UninstantiateExpr(&expr->children[1], /*inside_mem=*/false, /*inside_subreg=*/false,
                          in_reg_notes, opts);
        // `function.c:2702-2704` unconditionally aborts on virtual `SET_DEST`
        // whenever `extra_insns == 0` (i.e. inside `REG_NOTES`).
        if (in_reg_notes || !IsNonVirtualReg(expr->children[1])) {
          return;
        }
        if (IsPlainArgp(expr->children[0], pmode)) {
          expr->children[0] = RtlExpr::MakeReg(pmode, kVirtualIncomingArgsRegnum);
        } else if (IsPlainFp(expr->children[0], pmode)) {
          if (opts.offsets.var_offset == 0 && opts.rewrite_fp_special) {
            expr->children[0] = RtlExpr::MakeReg(pmode, kVirtualStackVarsRegnum);
          }
        } else if (IsPlainSp(expr->children[0], pmode)) {
          if (opts.sp_value_origin == SpOrigin::kVirtualOutgoingArgs) {
            expr->children[0] = RtlExpr::MakeReg(pmode, kVirtualOutgoingArgsRegnum);
          } else if (opts.sp_value_origin == SpOrigin::kVirtualStackDynamic &&
                     opts.offsets.dynamic_offset == 0) {
            expr->children[0] = RtlExpr::MakeReg(pmode, kVirtualStackDynamicRegnum);
          }
        }
        return;
      }
      UninstantiateExpr(&expr->children[0], /*inside_mem=*/false, /*inside_subreg=*/false,
                        in_reg_notes, opts);
      UninstantiateExpr(&expr->children[1], /*inside_mem=*/false, /*inside_subreg=*/false,
                        in_reg_notes, opts);
      return;
    }

    case RtlOp::kMem:
      if (!expr->children.empty()) {
        UninstantiateExpr(&expr->children[0], /*inside_mem=*/true, /*inside_subreg=*/false,
                          in_reg_notes, opts);
      }
      return;

    case RtlOp::kSubreg:
      if (!expr->children.empty()) {
        UninstantiateExpr(&expr->children[0], inside_mem, /*inside_subreg=*/true, in_reg_notes,
                          opts);
      }
      return;

    case RtlOp::kPlus: {
      if (expr->children.size() == 2 && expr->mode == pmode && IsConstantP(expr->children[1])) {
        const bool is_const_zero =
            (expr->children[1].op == RtlOp::kConstInt && Wrap32(expr->children[1].int_val) == 0);
        const SpOrigin sp_orig = inside_mem ? opts.sp_mem_origin : opts.sp_value_origin;
        auto map_base = [&](const RtlExpr& b, int* out_vreg, int* out_off) -> bool {
          if (IsPlainArgp(b, pmode)) {
            *out_vreg = kVirtualIncomingArgsRegnum;
            *out_off = opts.offsets.in_arg_offset;
            return true;
          }
          if (IsPlainFp(b, pmode)) {
            *out_vreg = kVirtualStackVarsRegnum;
            *out_off = opts.offsets.var_offset;
            return true;
          }
          if (IsPlainSp(b, pmode)) {
            if (sp_orig == SpOrigin::kVirtualOutgoingArgs) {
              *out_vreg = kVirtualOutgoingArgsRegnum;
              *out_off = opts.offsets.out_arg_offset;
              return true;
            }
            if (sp_orig == SpOrigin::kVirtualStackDynamic) {
              *out_vreg = kVirtualStackDynamicRegnum;
              *out_off = opts.offsets.dynamic_offset;
              return true;
            }
          }
          return false;
        };

        // Nested `(plus (plus BASE foo) CONST)` (`function.c:2720-2741`).
        if (expr->children[0].op == RtlOp::kPlus && expr->children[0].children.size() == 2) {
          const RtlExpr& inner_base = expr->children[0].children[0];
          if (is_const_zero && (IsPlainFp(inner_base, pmode) || IsPlainArgp(inner_base, pmode) ||
                                IsPlainSp(inner_base, pmode))) {
            // `function.c:2768-2770` folds `new_offset == 0` away to `(plus BASE foo)`
            // whenever valid; keep native `BASE` and recurse only into `foo`.
            UninstantiateExpr(&expr->children[0].children[1], inside_mem, /*inside_subreg=*/false,
                              in_reg_notes, opts);
            return;
          }
          int vreg = -1;
          int off = 0;
          if (map_base(inner_base, &vreg, &off)) {
            UninstantiateExpr(&expr->children[0].children[1], inside_mem, /*inside_subreg=*/false,
                              in_reg_notes, opts);
            expr->children[0].children[0] = RtlExpr::MakeReg(pmode, vreg);
            expr->children[1] = PlusConstant(expr->children[1], NegateWrap32(off));
            return;
          }
        }

        // Flat `(plus BASE CONST)` (`function.c:2743-2770`).
        if (is_const_zero &&
            (IsPlainFp(expr->children[0], pmode) || IsPlainArgp(expr->children[0], pmode) ||
             IsPlainSp(expr->children[0], pmode))) {
          // `function.c:2768-2770` folds `new_offset == 0` away to bare `BASE`
          // whenever valid; preserve native `BASE` so `(plus BASE 0)` replays verbatim.
          return;
        }
        int vreg = -1;
        int off = 0;
        if (map_base(expr->children[0], &vreg, &off)) {
          const RtlExpr c_pre = PlusConstant(expr->children[1], NegateWrap32(off));
          if (off != 0 && c_pre.op == RtlOp::kConstInt && c_pre.int_val == 0) {
            *expr = RtlExpr::MakeReg(pmode, vreg);
          } else {
            expr->children[0] = RtlExpr::MakeReg(pmode, vreg);
            expr->children[1] = c_pre;
          }
          return;
        }
      }
      for (RtlExpr& ch : expr->children) {
        UninstantiateExpr(&ch, inside_mem, /*inside_subreg=*/false, in_reg_notes, opts);
      }
      return;
    }

    case RtlOp::kReg: {
      if (IsPlainArgp(*expr, pmode)) {
        *expr = RtlExpr::MakeReg(pmode, kVirtualIncomingArgsRegnum);
        return;
      }
      if (IsPlainFp(*expr, pmode)) {
        if (opts.offsets.var_offset == 0) {
          *expr = RtlExpr::MakeReg(pmode, kVirtualStackVarsRegnum);
        } else if (!inside_subreg && opts.rewrite_fp_special) {
          *expr = RtlExpr::MakeBinary(RtlOp::kPlus, pmode,
                                      RtlExpr::MakeReg(pmode, kVirtualStackVarsRegnum),
                                      RtlExpr::MakeConstInt(NegateWrap32(opts.offsets.var_offset)));
        }
        return;
      }
      if (IsPlainSp(*expr, pmode)) {
        const SpOrigin sp_orig = inside_mem ? opts.sp_mem_origin : opts.sp_value_origin;
        if (sp_orig == SpOrigin::kVirtualOutgoingArgs) {
          *expr = RtlExpr::MakeReg(pmode, kVirtualOutgoingArgsRegnum);
        } else if (sp_orig == SpOrigin::kVirtualStackDynamic) {
          if (opts.offsets.dynamic_offset == 0) {
            *expr = RtlExpr::MakeReg(pmode, kVirtualStackDynamicRegnum);
          } else if (!inside_subreg) {
            *expr = RtlExpr::MakeBinary(
                RtlOp::kPlus, pmode, RtlExpr::MakeReg(pmode, kVirtualStackDynamicRegnum),
                RtlExpr::MakeConstInt(NegateWrap32(opts.offsets.dynamic_offset)));
          }
        }
      }
      return;
    }

    default:
      for (RtlExpr& ch : expr->children) {
        UninstantiateExpr(&ch, inside_mem, /*inside_subreg=*/false, in_reg_notes, opts);
      }
      return;
  }
}

RtlInsn UninstantiateAndFormatInsn(const WorkingInsn& w, const UninstantiateOptions& opts) {
  if (w.entry.is_loop_note) {
    if (w.entry.has_orig_rtl_insn) {
      return w.entry.orig_rtl_insn;
    }
    RtlInsn insn;
    insn.loop_note_kind = w.entry.loop_note_kind;
    insn.canonical_pattern = w.entry.raw_instruction;
    return insn;
  }
  RtlPatternAndNotes pn = w.entry.pn;
  UninstantiateExpr(&pn.pattern, /*inside_mem=*/false, /*inside_subreg=*/false,
                    /*in_reg_notes=*/false, opts);
  if (!w.entry.is_call) {
    for (RtlRegNote& note : pn.reg_notes) {
      if (note.list_op == RtlOp::kExprList) {
        UninstantiateExpr(&note.datum, /*inside_mem=*/false, /*inside_subreg=*/false,
                          /*in_reg_notes=*/true, opts);
      }
    }
  }
  RtlInsn out = w.entry.has_orig_rtl_insn ? w.entry.orig_rtl_insn : RtlInsn{};
  if (w.entry.is_call) {
    out.canonical_pattern = CanonicalizeRtlPattern(pn.pattern.ToGccPrintRtlString());
    out.has_explicit_call_fusage = pn.has_explicit_call_fusage;
    out.call_fusage = std::move(pn.call_fusage);
  } else {
    out.canonical_pattern = FormatPatternAndNotesExact(pn.pattern, pn.reg_notes);
  }
  return out;
}

struct InsnSiteAnalysis {
  bool has_mem_sp = false;
  bool has_non_mem_sp = false;
  bool has_sp_set_dest = false;
  bool has_sp_plus_dynamic_offset = false;
  bool has_sp_plus_other_const = false;
  bool has_bare_fp_nonzero_var_offset = false;
  bool has_fp_set_dest_zero_var_offset_reg_src = false;
};

void ScanExprSites(const RtlExpr& expr, bool inside_mem, bool inside_subreg, bool in_reg_notes,
                   const VirtualRegsOffsets& offsets, InsnSiteAnalysis* out) {
  const RtlMachineMode pmode = offsets.pmode;
  switch (expr.op) {
    case RtlOp::kConstInt:
    case RtlOp::kConstDouble:
    case RtlOp::kConst:
    case RtlOp::kSymbolRef:
    case RtlOp::kCodeLabel:
    case RtlOp::kPc:
    case RtlOp::kCc0:
    case RtlOp::kAsmInput:
    case RtlOp::kAddrVec:
    case RtlOp::kAddrDiffVec:
    case RtlOp::kReturn:
    case RtlOp::kNil:
    case RtlOp::kConstString:
    case RtlOp::kLabelRef:
    case RtlOp::kScratch:
    case RtlOp::kNote:
      return;

    case RtlOp::kSet: {
      if (expr.children.size() != 2 || IsVirtualReg(expr.children[0])) {
        return;
      }
      const RtlExpr& dst = expr.children[0];
      const RtlExpr& src = expr.children[1];
      if (IsPlainSp(dst, pmode)) {
        if (!in_reg_notes) {
          out->has_sp_set_dest = true;
          if (IsNonVirtualReg(src)) {
            out->has_non_mem_sp = true;
          }
        }
        ScanExprSites(src, /*inside_mem=*/false, /*inside_subreg=*/false, in_reg_notes, offsets,
                      out);
        return;
      }
      if (IsPlainFp(dst, pmode)) {
        if (!in_reg_notes && offsets.var_offset == 0 && IsNonVirtualReg(src)) {
          out->has_fp_set_dest_zero_var_offset_reg_src = true;
        }
        ScanExprSites(src, /*inside_mem=*/false, /*inside_subreg=*/false, in_reg_notes, offsets,
                      out);
        return;
      }
      if (IsPlainArgp(dst, pmode)) {
        ScanExprSites(src, /*inside_mem=*/false, /*inside_subreg=*/false, in_reg_notes, offsets,
                      out);
        return;
      }
      ScanExprSites(dst, /*inside_mem=*/false, /*inside_subreg=*/false, in_reg_notes, offsets, out);
      ScanExprSites(src, /*inside_mem=*/false, /*inside_subreg=*/false, in_reg_notes, offsets, out);
      return;
    }

    case RtlOp::kMem:
      if (!expr.children.empty()) {
        ScanExprSites(expr.children[0], /*inside_mem=*/true, /*inside_subreg=*/false, in_reg_notes,
                      offsets, out);
      }
      return;

    case RtlOp::kSubreg:
      if (!expr.children.empty()) {
        ScanExprSites(expr.children[0], inside_mem, /*inside_subreg=*/true, in_reg_notes, offsets,
                      out);
      }
      return;

    case RtlOp::kPlus: {
      if (expr.children.size() == 2 && expr.mode == pmode && IsConstantP(expr.children[1])) {
        const bool is_const_zero =
            (expr.children[1].op == RtlOp::kConstInt && Wrap32(expr.children[1].int_val) == 0);
        if (expr.children[0].op == RtlOp::kPlus && expr.children[0].children.size() == 2) {
          const RtlExpr& ib = expr.children[0].children[0];
          if (IsPlainSp(ib, pmode)) {
            if (!is_const_zero) {
              if (inside_mem) {
                out->has_mem_sp = true;
              } else {
                out->has_non_mem_sp = true;
              }
            }
            ScanExprSites(expr.children[0].children[1], inside_mem, /*inside_subreg=*/false,
                          in_reg_notes, offsets, out);
            return;
          }
          if (IsPlainFp(ib, pmode) || IsPlainArgp(ib, pmode)) {
            ScanExprSites(expr.children[0].children[1], inside_mem, /*inside_subreg=*/false,
                          in_reg_notes, offsets, out);
            return;
          }
        }
        if (IsPlainSp(expr.children[0], pmode)) {
          if (!is_const_zero) {
            if (inside_mem) {
              out->has_mem_sp = true;
            } else {
              out->has_non_mem_sp = true;
              if (offsets.dynamic_offset > 0 && expr.children[1].op == RtlOp::kConstInt &&
                  Wrap32(expr.children[1].int_val) == Wrap32(offsets.dynamic_offset)) {
                out->has_sp_plus_dynamic_offset = true;
              } else {
                out->has_sp_plus_other_const = true;
              }
            }
          }
          return;
        }
        if (IsPlainFp(expr.children[0], pmode) || IsPlainArgp(expr.children[0], pmode)) {
          return;
        }
      }
      for (const RtlExpr& ch : expr.children) {
        ScanExprSites(ch, inside_mem, /*inside_subreg=*/false, in_reg_notes, offsets, out);
      }
      return;
    }

    case RtlOp::kReg:
      if (IsPlainSp(expr, pmode)) {
        if (inside_mem) {
          out->has_mem_sp = true;
        } else {
          out->has_non_mem_sp = true;
        }
      } else if (IsPlainFp(expr, pmode) && offsets.var_offset != 0 && !inside_subreg) {
        out->has_bare_fp_nonzero_var_offset = true;
      }
      return;

    default:
      for (const RtlExpr& ch : expr.children) {
        ScanExprSites(ch, inside_mem, /*inside_subreg=*/false, in_reg_notes, offsets, out);
      }
      return;
  }
}

InsnSiteAnalysis AnalyzeWorkingInsnSites(const WorkingInsn& w, const VirtualRegsOffsets& offsets) {
  InsnSiteAnalysis info;
  if (w.entry.is_loop_note) {
    return info;
  }
  ScanExprSites(w.entry.pn.pattern, /*inside_mem=*/false, /*inside_subreg=*/false,
                /*in_reg_notes=*/false, offsets, &info);
  if (!w.entry.is_call) {
    for (const RtlRegNote& note : w.entry.pn.reg_notes) {
      if (note.list_op == RtlOp::kExprList) {
        ScanExprSites(note.datum, /*inside_mem=*/false, /*inside_subreg=*/false,
                      /*in_reg_notes=*/true, offsets, &info);
      }
    }
  }
  return info;
}

std::vector<SpOrigin> PreferredSpValueOrder(const InsnSiteAnalysis& site,
                                            const VirtualRegsOffsets& offsets,
                                            bool has_dynamic_sp_adjust) {
  if (site.has_sp_set_dest) {
    return {SpOrigin::kKeepNativeSp, SpOrigin::kVirtualOutgoingArgs,
            SpOrigin::kVirtualStackDynamic};
  }
  if (site.has_sp_plus_dynamic_offset) {
    return {SpOrigin::kVirtualStackDynamic, SpOrigin::kVirtualOutgoingArgs,
            SpOrigin::kKeepNativeSp};
  }
  if (site.has_sp_plus_other_const) {
    return {SpOrigin::kVirtualOutgoingArgs, SpOrigin::kKeepNativeSp,
            SpOrigin::kVirtualStackDynamic};
  }
  if (offsets.dynamic_offset == 0 && has_dynamic_sp_adjust) {
    return {SpOrigin::kVirtualStackDynamic, SpOrigin::kKeepNativeSp,
            SpOrigin::kVirtualOutgoingArgs};
  }
  return {SpOrigin::kKeepNativeSp, SpOrigin::kVirtualOutgoingArgs, SpOrigin::kVirtualStackDynamic};
}

bool VerifySingleBlockLocally(const RtlControlFlowGraph& post_cfg_x, size_t block_idx,
                              int block_entry_next_regno, absl::Span<const RtlInsn> pre_block_insns,
                              const CompilationProfile& profile) {
  RtlControlFlowGraph mini;
  mini.pass = post_cfg_x.pass;
  mini.sideband.outgoing_args_size = post_cfg_x.sideband.outgoing_args_size;
  mini.sideband.max_regno = block_entry_next_regno;
  RtlBasicBlock blk;
  blk.id = 0;
  for (const RtlInsn& insn : pre_block_insns) {
    blk.AddInsn(insn);
  }
  mini.rpo_blocks.push_back(std::move(blk));

  const VirtualRegsPassResult res = RunInstantiateVirtualRegsPass(mini, profile);
  if (!res.ok || res.post_cfg.rpo_blocks.size() != 1) {
    return false;
  }
  const RtlBasicBlock& act = res.post_cfg.rpo_blocks[0];
  const RtlBasicBlock& exp = post_cfg_x.rpo_blocks[block_idx];
  if (act.instructions.size() != exp.instructions.size() || act.LoopNotes() != exp.LoopNotes()) {
    return false;
  }
  for (size_t k = 0; k < act.instructions.size(); ++k) {
    if (CanonicalizeRtlPattern(act.instructions[k]) !=
        CanonicalizeRtlPattern(exp.instructions[k])) {
      return false;
    }
    const bool act_fu = k < act.rtl_insns.size() && act.rtl_insns[k].has_explicit_call_fusage;
    const bool exp_fu = k < exp.rtl_insns.size() && exp.rtl_insns[k].has_explicit_call_fusage;
    if (act_fu != exp_fu ||
        (act_fu && act.rtl_insns[k].call_fusage != exp.rtl_insns[k].call_fusage)) {
      return false;
    }
  }
  return true;
}

RtlControlFlowGraph AssemblePreCfgWithBlockInsns(
    const RtlControlFlowGraph& post_cfg_x, int pre_max_regno,
    const std::vector<std::vector<RtlInsn>>& pre_blocks) {
  RtlControlFlowGraph pre = post_cfg_x;
  pre.sideband.max_regno = pre_max_regno;
  for (size_t b = 0; b < pre.rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = pre.rpo_blocks[b];
    blk.instructions.clear();
    blk.rtl_insns.clear();
    for (const RtlInsn& insn : pre_blocks[b]) {
      blk.AddInsn(insn);
    }
  }
  return pre;
}

std::vector<size_t> BuildBoundedSplitCutoffs(size_t num_splits) {
  const size_t total = num_splits + 1;
  std::vector<size_t> cutoffs;
  if (total <= kMaxSplitSuffixAlternatives) {
    cutoffs.reserve(total);
    for (size_t r = 0; r <= num_splits; ++r) {
      cutoffs.push_back(r);
    }
    return cutoffs;
  }
  // Always keep `r = 0` (collapse all) as `alt == 0` and `r = num_splits`
  // (collapse none) as `alt == last`, evenly sampling intermediate cutoffs.
  cutoffs.push_back(0);
  const size_t inner = kMaxSplitSuffixAlternatives - 2;
  for (size_t k = 1; k <= inner; ++k) {
    const size_t r = (k * num_splits) / (inner + 1);
    if (r > cutoffs.back() && r < num_splits) {
      cutoffs.push_back(r);
    }
  }
  cutoffs.push_back(num_splits);
  return cutoffs;
}

// Resolves all per-block `MEM($sp)`, per-insn non-`MEM` `$sp`, and per-insn
// bare/zero-offset `$fp` choices on `work`, populating `pre_blocks` and
// emitting locally replay-verified `ChoicePoint`s (unless `emit_choices` is
// false).
void ResolveUninstantiateChoicesOnWorkingCfg(
    const RtlControlFlowGraph& post_cfg_x, const ParsedPostCfg& parsed, const WorkingCfg& work,
    const VirtualRegsOffsets& offsets, const CompilationProfile& profile,
    const StageAssignments& assignments, const StageGuidance& guidance, bool emit_choices,
    std::vector<std::vector<RtlInsn>>* pre_blocks, std::vector<ChoicePoint>* choice_points) {
  const size_t n_blocks = work.blocks.size();
  pre_blocks->clear();
  pre_blocks->resize(n_blocks);

  for (size_t b = 0; b < n_blocks; ++b) {
    const auto& w_insns = work.blocks[b];
    const size_t n_insns = w_insns.size();
    const bool block_suppressed = guidance.suppress_choice_blocks.contains(b);

    std::vector<InsnSiteAnalysis> sites(n_insns);
    bool block_has_mem_sp = false;
    std::vector<SpOrigin> cur_sp_val(n_insns, SpOrigin::kKeepNativeSp);
    std::vector<uint8_t> cur_fp_special(n_insns, 1);

    for (size_t j = 0; j < n_insns; ++j) {
      sites[j] = AnalyzeWorkingInsnSites(w_insns[j], offsets);
      if (sites[j].has_mem_sp) {
        block_has_mem_sp = true;
      }
      if (sites[j].has_non_mem_sp) {
        cur_sp_val[j] = PreferredSpValueOrder(sites[j], offsets, parsed.has_dynamic_sp_adjust)[0];
      }
    }

    auto render_block = [&](SpOrigin mem_orig, absl::Span<const SpOrigin> val_origs,
                            absl::Span<const uint8_t> fp_flags) -> std::vector<RtlInsn> {
      std::vector<RtlInsn> out;
      out.reserve(n_insns);
      for (size_t j = 0; j < n_insns; ++j) {
        UninstantiateOptions opts;
        opts.offsets = offsets;
        opts.sp_mem_origin = mem_orig;
        opts.sp_value_origin = val_origs[j];
        opts.rewrite_fp_special = (fp_flags[j] != 0);
        out.push_back(UninstantiateAndFormatInsn(w_insns[j], opts));
      }
      return out;
    };

    // Stabilize per-insn defaults (in case `alt == 0` fails local replay on an
    // exotic pattern such as `match_dup` or `SUBREG`).
    SpOrigin cur_mem_origin = SpOrigin::kVirtualOutgoingArgs;
    if (!VerifySingleBlockLocally(post_cfg_x, b, work.block_entry_next_regno[b],
                                  render_block(cur_mem_origin, cur_sp_val, cur_fp_special),
                                  profile)) {
      for (size_t j = 0; j < n_insns; ++j) {
        if (sites[j].has_bare_fp_nonzero_var_offset ||
            sites[j].has_fp_set_dest_zero_var_offset_reg_src) {
          cur_fp_special[j] = 0;
          if (VerifySingleBlockLocally(post_cfg_x, b, work.block_entry_next_regno[b],
                                       render_block(cur_mem_origin, cur_sp_val, cur_fp_special),
                                       profile)) {
            break;
          }
          cur_fp_special[j] = 1;
        }
      }
      if (!VerifySingleBlockLocally(post_cfg_x, b, work.block_entry_next_regno[b],
                                    render_block(cur_mem_origin, cur_sp_val, cur_fp_special),
                                    profile)) {
        for (size_t j = 0; j < n_insns; ++j) {
          if (sites[j].has_non_mem_sp) {
            cur_sp_val[j] = SpOrigin::kKeepNativeSp;
          }
          if (sites[j].has_bare_fp_nonzero_var_offset ||
              sites[j].has_fp_set_dest_zero_var_offset_reg_src) {
            cur_fp_special[j] = 0;
          }
        }
        cur_mem_origin = SpOrigin::kKeepNativeSp;
      }
    }

    // 1. Block-grouped `kStackPointerMemOrigin = 1` (`ChoiceScope = {block_indices = {b}}`,
    //    `hard_regs` STRICTLY EMPTY).
    if (block_has_mem_sp) {
      static constexpr SpOrigin kMemCandidates[] = {
          SpOrigin::kVirtualOutgoingArgs,
          SpOrigin::kKeepNativeSp,
          SpOrigin::kVirtualStackDynamic,
      };
      std::vector<SpOrigin> verified_mem;
      absl::btree_set<std::string> seen_sigs;
      for (SpOrigin cand_orig : kMemCandidates) {
        const std::vector<RtlInsn> cand_blk = render_block(cand_orig, cur_sp_val, cur_fp_special);
        std::string sig;
        for (const RtlInsn& insn : cand_blk) {
          absl::StrAppend(&sig, insn.canonical_pattern, "\n");
        }
        if (seen_sigs.contains(sig)) {
          continue;
        }
        if (VerifySingleBlockLocally(post_cfg_x, b, work.block_entry_next_regno[b], cand_blk,
                                     profile)) {
          seen_sigs.insert(std::move(sig));
          verified_mem.push_back(cand_orig);
          if (!emit_choices || block_suppressed) {
            break;
          }
        }
      }
      if (!verified_mem.empty()) {
        cur_mem_origin = verified_mem[0];
      }
      if (verified_mem.size() >= 2 && emit_choices && !block_suppressed) {
        const uint64_t cid = MakeVirtualRegsChoiceId(b, /*insn_idx=*/0,
                                                     VirtualRegsChoiceKind::kStackPointerMemOrigin);
        ChoicePoint cp;
        cp.stage = PipelineStage::kStage13Expand;
        cp.choice_id = cid;
        cp.scope.block_indices.insert(b);
        cp.num_alternatives = verified_mem.size();
        cp.debug_label = absl::StrFormat("sp_mem_origin_b%zu", b);
        choice_points->push_back(std::move(cp));
        const size_t alt =
            std::min(LookupChoiceAssignment(assignments, cid), verified_mem.size() - 1);
        cur_mem_origin = verified_mem[alt];
      }
    }

    // 2. Per-insn `kStackPointerValueOrigin = 2` (`ChoiceScope = {block_indices = {b}}`,
    //    `hard_regs` STRICTLY EMPTY) and `kFramePointerOrigin = 4`.
    std::vector<RtlInsn> cur_blk = render_block(cur_mem_origin, cur_sp_val, cur_fp_special);
    for (size_t j = 0; j < n_insns; ++j) {
      const size_t post_idx = w_insns[j].entry.orig_post_idx;
      if (sites[j].has_non_mem_sp) {
        const std::vector<SpOrigin> order =
            PreferredSpValueOrder(sites[j], offsets, parsed.has_dynamic_sp_adjust);
        std::vector<SpOrigin> verified_vals;
        absl::btree_set<std::string> seen_pats;
        for (SpOrigin cand_orig : order) {
          UninstantiateOptions opts;
          opts.offsets = offsets;
          opts.sp_mem_origin = cur_mem_origin;
          opts.sp_value_origin = cand_orig;
          opts.rewrite_fp_special = (cur_fp_special[j] != 0);
          RtlInsn trial_insn = UninstantiateAndFormatInsn(w_insns[j], opts);
          if (seen_pats.contains(trial_insn.canonical_pattern)) {
            continue;
          }
          RtlInsn saved = std::move(cur_blk[j]);
          cur_blk[j] = std::move(trial_insn);
          const bool ok = VerifySingleBlockLocally(post_cfg_x, b, work.block_entry_next_regno[b],
                                                   cur_blk, profile);
          std::string pat_sig = cur_blk[j].canonical_pattern;
          cur_blk[j] = std::move(saved);
          if (ok) {
            seen_pats.insert(std::move(pat_sig));
            verified_vals.push_back(cand_orig);
            if (!emit_choices || block_suppressed) {
              break;
            }
          }
        }
        if (!verified_vals.empty()) {
          size_t alt = 0;
          if (verified_vals.size() >= 2 && emit_choices && !block_suppressed) {
            const uint64_t cid = MakeVirtualRegsChoiceId(
                b, post_idx, VirtualRegsChoiceKind::kStackPointerValueOrigin);
            ChoicePoint cp;
            cp.stage = PipelineStage::kStage13Expand;
            cp.choice_id = cid;
            cp.scope.block_indices.insert(b);
            cp.num_alternatives = verified_vals.size();
            cp.debug_label = absl::StrFormat("sp_value_origin_b%zu_i%zu", b, post_idx);
            choice_points->push_back(std::move(cp));
            alt = std::min(LookupChoiceAssignment(assignments, cid), verified_vals.size() - 1);
          }
          cur_sp_val[j] = verified_vals[alt];
          UninstantiateOptions opts;
          opts.offsets = offsets;
          opts.sp_mem_origin = cur_mem_origin;
          opts.sp_value_origin = cur_sp_val[j];
          opts.rewrite_fp_special = (cur_fp_special[j] != 0);
          cur_blk[j] = UninstantiateAndFormatInsn(w_insns[j], opts);
        }
      }

      if (sites[j].has_bare_fp_nonzero_var_offset ||
          sites[j].has_fp_set_dest_zero_var_offset_reg_src) {
        static constexpr bool kFpFlags[] = {true, false};
        std::vector<bool> verified_fp;
        absl::btree_set<std::string> seen_pats;
        for (bool flag : kFpFlags) {
          UninstantiateOptions opts;
          opts.offsets = offsets;
          opts.sp_mem_origin = cur_mem_origin;
          opts.sp_value_origin = cur_sp_val[j];
          opts.rewrite_fp_special = flag;
          RtlInsn trial_insn = UninstantiateAndFormatInsn(w_insns[j], opts);
          if (seen_pats.contains(trial_insn.canonical_pattern)) {
            continue;
          }
          RtlInsn saved = std::move(cur_blk[j]);
          cur_blk[j] = std::move(trial_insn);
          const bool ok = VerifySingleBlockLocally(post_cfg_x, b, work.block_entry_next_regno[b],
                                                   cur_blk, profile);
          std::string pat_sig = cur_blk[j].canonical_pattern;
          cur_blk[j] = std::move(saved);
          if (ok) {
            seen_pats.insert(std::move(pat_sig));
            verified_fp.push_back(flag);
            if (!emit_choices || block_suppressed) {
              break;
            }
          }
        }
        if (!verified_fp.empty()) {
          size_t alt = 0;
          if (verified_fp.size() >= 2 && emit_choices && !block_suppressed) {
            const uint64_t cid =
                MakeVirtualRegsChoiceId(b, post_idx, VirtualRegsChoiceKind::kFramePointerOrigin);
            ChoicePoint cp;
            cp.stage = PipelineStage::kStage13Expand;
            cp.choice_id = cid;
            cp.scope.block_indices.insert(b);
            cp.num_alternatives = verified_fp.size();
            cp.debug_label = absl::StrFormat("fp_origin_b%zu_i%zu", b, post_idx);
            choice_points->push_back(std::move(cp));
            alt = std::min(LookupChoiceAssignment(assignments, cid), verified_fp.size() - 1);
          }
          cur_fp_special[j] = verified_fp[alt] ? 1 : 0;
          UninstantiateOptions opts;
          opts.offsets = offsets;
          opts.sp_mem_origin = cur_mem_origin;
          opts.sp_value_origin = cur_sp_val[j];
          opts.rewrite_fp_special = (cur_fp_special[j] != 0);
          cur_blk[j] = UninstantiateAndFormatInsn(w_insns[j], opts);
        }
      }
    }

    (*pre_blocks)[b] = std::move(cur_blk);
  }
}

ConflictWitness BuildConflictWitnessFromReplay(const VirtualRegsReplayResult& replay) {
  ConflictWitness w;
  w.failing_stage = PipelineStage::kStage13Expand;
  w.reason = absl::StrCat("Input CFG is not in the image of instantiate_virtual_regs: ",
                          replay.first_diff_detail);
  if (!replay.mismatched_blocks.empty() && replay.pointer_regnos_match) {
    w.is_global_conflict = false;
    w.blamed_blocks = replay.mismatched_blocks;
  } else {
    w.is_global_conflict = true;
    w.blamed_blocks = replay.mismatched_blocks;
  }
  return w;
}

void PopulateProvenance(const WorkingCfg& work, StageStepOutput* out) {
  const size_t n_blocks = work.blocks.size();
  out->output_block_to_input_blocks = MakeIdentityBlockProvenance(n_blocks);
  out->output_insn_to_input_insn.resize(n_blocks);
  out->output_insn_must_precede.resize(n_blocks);
  for (size_t b = 0; b < n_blocks; ++b) {
    out->output_insn_to_input_insn[b].reserve(work.blocks[b].size());
    for (const WorkingInsn& w : work.blocks[b]) {
      out->output_insn_to_input_insn[b].push_back(w.entry.orig_post_idx);
    }
  }
}

}  // namespace

StageStepOutput InvertInstantiateVirtualRegsWithChoices(const RtlControlFlowGraph& post_cfg_x,
                                                        const CompilationProfile& profile,
                                                        const StageAssignments& assignments,
                                                        const StageGuidance& guidance) {
  StageStepOutput out;
  const CombineTargetConfig cfg = CombineTargetConfig::FromProfile(profile);
  const VirtualRegsOffsets offsets = ComputeVirtualRegsOffsets(post_cfg_x.sideband, cfg);

  ParsedPostCfg parsed;
  if (!ValidateAndParsePostCfg(post_cfg_x, offsets.pmode, &parsed, &out.conflict)) {
    out.ok = false;
    if (!post_cfg_x.rpo_blocks.empty()) {
      out.output_block_to_input_blocks = MakeIdentityBlockProvenance(post_cfg_x.rpo_blocks.size());
    }
    return out;
  }

  const PseudoUsageSummary usage = AnalyzePseudoUsage(post_cfg_x, parsed);
  const std::vector<CollapsedSplit> splits =
      DiscoverMaximalSplitSuffix(post_cfg_x, parsed, usage, offsets, profile);

  // Determine bounded replay-verified suffix cutoffs for `kCollapseVirtualRegSplit = 3`.
  size_t selected_split_cutoff = splits.size();
  if (!splits.empty()) {
    bool any_split_block_suppressed = false;
    ChoiceScope split_scope;
    for (const CollapsedSplit& s : splits) {
      split_scope.block_indices.insert(s.block_idx);
      if (guidance.suppress_choice_blocks.contains(s.block_idx)) {
        any_split_block_suppressed = true;
      }
      for (int64_t r = s.t_min; r <= s.t_max; ++r) {
        split_scope.pseudo_regs.insert(static_cast<int>(r));
      }
    }

    const std::vector<size_t> candidate_cutoffs = BuildBoundedSplitCutoffs(splits.size());
    std::vector<size_t> verified_cutoffs;
    const StageAssignments empty_assignments;
    const StageGuidance empty_guidance;
    for (size_t r : candidate_cutoffs) {
      const absl::Span<const CollapsedSplit> active(splits.data() + r, splits.size() - r);
      const WorkingCfg trial_work = BuildWorkingCfgForSplitSuffix(post_cfg_x, parsed, active);
      std::vector<std::vector<RtlInsn>> trial_blocks;
      std::vector<ChoicePoint> unused_choices;
      ResolveUninstantiateChoicesOnWorkingCfg(
          post_cfg_x, parsed, trial_work, offsets, profile, empty_assignments, empty_guidance,
          /*emit_choices=*/false, &trial_blocks, &unused_choices);
      const RtlControlFlowGraph trial_cfg =
          AssemblePreCfgWithBlockInsns(post_cfg_x, trial_work.pre_max_regno, trial_blocks);
      if (VerifyInstantiateVirtualRegsReplay(trial_cfg, post_cfg_x, profile).exact_match) {
        verified_cutoffs.push_back(r);
        if (any_split_block_suppressed) {
          break;
        }
      }
    }

    if (!verified_cutoffs.empty()) {
      size_t alt = 0;
      if (verified_cutoffs.size() >= 2 && !any_split_block_suppressed) {
        const uint64_t cid =
            MakeVirtualRegsChoiceId(splits[0].block_idx, splits[0].consumer_idx,
                                    VirtualRegsChoiceKind::kCollapseVirtualRegSplit);
        ChoicePoint cp;
        cp.stage = PipelineStage::kStage13Expand;
        cp.choice_id = cid;
        cp.scope = std::move(split_scope);
        cp.num_alternatives = verified_cutoffs.size();
        cp.debug_label = absl::StrFormat("collapse_vreg_splits_b%zu_i%zu_n%zu", splits[0].block_idx,
                                         splits[0].consumer_idx, splits.size());
        out.choice_points.push_back(std::move(cp));
        alt = std::min(LookupChoiceAssignment(assignments, cid), verified_cutoffs.size() - 1);
      }
      selected_split_cutoff = verified_cutoffs[alt];
    }
  }

  const absl::Span<const CollapsedSplit> active_splits(splits.data() + selected_split_cutoff,
                                                       splits.size() - selected_split_cutoff);
  const WorkingCfg work = BuildWorkingCfgForSplitSuffix(post_cfg_x, parsed, active_splits);

  std::vector<std::vector<RtlInsn>> pre_blocks;
  ResolveUninstantiateChoicesOnWorkingCfg(post_cfg_x, parsed, work, offsets, profile, assignments,
                                          guidance, /*emit_choices=*/true, &pre_blocks,
                                          &out.choice_points);
  RtlControlFlowGraph cand_pre =
      AssemblePreCfgWithBlockInsns(post_cfg_x, work.pre_max_regno, pre_blocks);

  PopulateProvenance(work, &out);

  const VirtualRegsReplayResult replay =
      VerifyInstantiateVirtualRegsReplay(cand_pre, post_cfg_x, profile);
  if (!replay.exact_match) {
    out.ok = false;
    out.conflict = BuildConflictWitnessFromReplay(replay);
    return out;
  }

  out.ok = true;
  out.cfg = std::move(cand_pre);
  return out;
}

absl::StatusOr<RtlControlFlowGraph> InvertInstantiateVirtualRegsCfg(
    const RtlControlFlowGraph& post_cfg_x, const CompilationProfile& profile) {
  const StageAssignments empty_assignments;
  StageGuidance suppress_all;
  for (size_t b = 0; b < post_cfg_x.rpo_blocks.size(); ++b) {
    suppress_all.suppress_choice_blocks.insert(b);
  }
  StageStepOutput step =
      InvertInstantiateVirtualRegsWithChoices(post_cfg_x, profile, empty_assignments, suppress_all);
  if (!step.ok) {
    return absl::InvalidArgumentError(step.conflict.reason);
  }
  return std::move(step.cfg);
}

RtlControlFlowGraph InvertInstantiateVirtualRegs(const RtlControlFlowGraph& post_cfg_x,
                                                 const CompilationProfile& profile) {
  absl::StatusOr<RtlControlFlowGraph> res = InvertInstantiateVirtualRegsCfg(post_cfg_x, profile);
  return res.ok() ? std::move(*res) : RtlControlFlowGraph{};
}

}  // namespace rom_nom_nom::lifter
