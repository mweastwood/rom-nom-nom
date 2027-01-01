#include "lifter/invert_relax_delay_slots.h"

#include <algorithm>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/mips_idiom_utils.h"
#include "lifter/reconstruct_hard_reg_liveness.h"
#include "lifter/reorg_model.h"
#include "lifter/rtl_cfg_utils.h"

namespace rom_nom_nom::lifter {
namespace {

std::string MakeJumpSequenceString(const RtlPatternAndNotes& jump_pn,
                                   const RtlPatternAndNotes& slot_pn,
                                   RtlFlags jump_flags = RtlFlags{},
                                   RtlFlags slot_flags = RtlFlags{}) {
  return RtlExpr::MakeSequence({
                                   RtlExpr::MakeInsnWrapper(RtlOp::kJumpInsn, jump_flags, jump_pn),
                                   RtlExpr::MakeInsnWrapper(RtlOp::kInsn, slot_flags, slot_pn),
                               })
      .ToGccPrintRtlString();
}

bool HasRegDeadRegNote(const RtlPatternAndNotes& pat_notes) {
  for (const RtlRegNote& note : pat_notes.reg_notes) {
    if (note.kind == RtlMachineMode::kRegDead && note.datum.IsReg()) {
      return true;
    }
  }
  return false;
}

int GetSingleSetDestRegNo(const RtlExpr& pat) {
  if (!pat.IsSet()) {
    return -1;
  }
  const RtlExpr& dst = pat.SetDest();
  if (dst.IsReg()) {
    return dst.RegNo();
  }
  if (dst.IsSubreg() && !dst.children.empty() && dst.children[0].IsReg()) {
    return dst.children[0].RegNo() + static_cast<int>(dst.int_val);
  }
  return -1;
}

bool ExprSetsOrClobbersReg(const RtlExpr& expr, int regno) {
  bool found = false;
  expr.Visit([&found, regno](const RtlExpr& node) {
    if (found) {
      return;
    }
    if (node.IsSet() || node.op == RtlOp::kClobber) {
      const RtlExpr& dst = node.children[0];
      if (dst.IsReg()) {
        const int r = dst.RegNo();
        const int n = (dst.mode == RtlMachineMode::kDi || dst.mode == RtlMachineMode::kDf) ? 2 : 1;
        if (regno >= r && regno < r + n) {
          found = true;
        }
      } else if (dst.IsSubreg() && !dst.children.empty() && dst.children[0].IsReg() &&
                 dst.children[0].RegNo() + static_cast<int>(dst.int_val) == regno) {
        found = true;
      }
    }
  });
  return found;
}

void CollectRegs(const RtlExpr& expr, std::vector<int>* out) {
  expr.Visit([out](const RtlExpr& node) {
    if (node.IsReg()) {
      out->push_back(node.RegNo());
    }
  });
}

bool ExprWritesMem(const RtlExpr& expr) {
  bool writes = false;
  expr.Visit([&writes](const RtlExpr& node) {
    if (writes || (!node.IsSet() && node.op != RtlOp::kClobber) || node.children.empty()) return;
    const RtlExpr* dst = &node.children[0];
    while ((dst->op == RtlOp::kSubreg || dst->op == RtlOp::kStrictLowPart ||
            dst->op == RtlOp::kZeroExtract || dst->op == RtlOp::kSignExtract) &&
           !dst->children.empty()) {
      dst = &dst->children[0];
    }
    if (dst->IsMem()) writes = true;
  });
  return writes;
}

std::string ExtractCallSymbolFromInsnExpr(const RtlExpr& expr) {
  const RtlExpr* search_root = &expr;
  if (expr.op == RtlOp::kSequence && !expr.children.empty() &&
      expr.children[0].op == RtlOp::kCallInsn && !expr.children[0].children.empty()) {
    search_root = &expr.children[0].children[0];
  }
  std::string sym;
  search_root->Visit([&sym](const RtlExpr& node) {
    if (sym.empty() && node.op == RtlOp::kCall && !node.children.empty() &&
        node.children[0].IsMem() && node.children[0].MemAddr().IsSymbolRef()) {
      sym = std::string(node.children[0].MemAddr().SymbolName());
    }
  });
  return sym;
}

// Mirrors `reorg.c:790-795, 3594-3617, 3775-3780, 3940-3974`: restores a
// deleted jump-to-next before a labeled `(use ...)`/`(clobber ...)` bridge
// witnessed by `FindSharedUseBridgeTarget`.
void RewrapSharedUseBridgePredecessors(RtlControlFlowGraph* out_ptr,
                                       const CompilationProfile& profile) {
  RtlControlFlowGraph& out = *out_ptr;
  const auto preds = BuildPredecessors(out);
  const MipsDelaySlotOptions jump_slot_opts =
      MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kJump);
  const size_t num_blocks = out.rpo_blocks.size();
  for (size_t b = 0; b + 2 < num_blocks; ++b) {
    const std::optional<size_t> bridge_b = FindSharedUseBridgeTarget(out, preds, b);
    if (!bridge_b.has_value()) {
      continue;
    }
    auto& blk = out.rpo_blocks[b];
    auto last_parsed = ParsePatternAndNotes(blk.instructions.back());
    if (!last_parsed.ok() || IsAnyJumpOrReturnTopExpr(last_parsed->pattern)) {
      continue;
    }
    const std::string target_label = CanonicalLabelTokenForBlock(out, *bridge_b);
    if (IsEligibleForMipsDelaySlot(last_parsed->pattern, jump_slot_opts)) {
      for (RtlRegNote& note : last_parsed->reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead && note.datum.IsReg()) {
          note.datum = RtlExpr::MakeConstInt(0);
        }
      }
      RtlPatternAndNotes jump_pat_notes;
      jump_pat_notes.pattern =
          RtlExpr::MakeSet(RtlExpr::MakePc(), RtlExpr::MakeSymbolicLabelRef(target_label));
      blk.instructions.back() = MakeJumpSequenceString(jump_pat_notes, *last_parsed);
    } else {
      RtlExpr jump_expr =
          RtlExpr::MakeSet(RtlExpr::MakePc(), RtlExpr::MakeSymbolicLabelRef(target_label));
      blk.instructions.push_back(jump_expr.ToGccPrintRtlString());
    }
    out.rpo_blocks[*bridge_b].has_label = true;
  }
}

// Matches a function-epilogue return-value `(use (reg ...))` (`function.c:5398`,
// `stmt.c:2532`), excluding mid-function stack-tie `(use (mem ...))` barriers
// emitted for `alloca` / `save_stack_block`.
bool BlockStartsWithUseInsn(const RtlBasicBlock& blk) {
  for (const std::string& s : blk.instructions) {
    auto parsed = ParsePatternAndNotes(s);
    if (!parsed.ok()) {
      return false;
    }
    if (parsed->pattern.op == RtlOp::kNote) {
      continue;
    }
    return parsed->pattern.op == RtlOp::kUse && !parsed->pattern.children.empty() &&
           parsed->pattern.children[0].IsReg();
  }
  return false;
}

bool BlockHasActiveNonNoteInsn(const RtlBasicBlock& blk) {
  for (const std::string& s : blk.instructions) {
    auto parsed = ParsePatternAndNotes(s);
    if (parsed.ok() && parsed->pattern.op != RtlOp::kNote) {
      return true;
    }
  }
  return false;
}

bool IsMetaInsnOp(RtlOp op) {
  return op == RtlOp::kNote || op == RtlOp::kUse || op == RtlOp::kClobber;
}

void PrependInsnAfterNotes(RtlBasicBlock* blk, const std::string& insn_str) {
  size_t pos = 0;
  while (pos < blk->instructions.size()) {
    auto pn = ParsePatternAndNotes(blk->instructions[pos]);
    if (!pn.ok() || pn->pattern.op != RtlOp::kNote) break;
    ++pos;
  }
  blk->instructions.insert(blk->instructions.begin() + static_cast<ptrdiff_t>(pos), insn_str);
}

// Mirrors GCC `next_active_insn` (`emit-rtl.c:1854-1871`, called at
// `reorg.c:3790`): skips `NOTE`, `USE`, and `CLOBBER` after reload.
std::optional<RtlExpr> FirstRealActiveInsn(const RtlBasicBlock& blk) {
  for (const std::string& s : blk.instructions) {
    auto parsed = ParsePatternAndNotes(s);
    if (!parsed.ok()) return std::nullopt;
    if (IsMetaInsnOp(parsed->pattern.op)) continue;
    return parsed->pattern;
  }
  return std::nullopt;
}

bool BlockEndsWithReturnInsn(const RtlBasicBlock& blk) {
  for (size_t i = blk.instructions.size(); i > 0;) {
    --i;
    auto parsed = ParsePatternAndNotes(blk.instructions[i]);
    if (!parsed.ok() || parsed->pattern.op == RtlOp::kNote) {
      continue;
    }
    return IsReturnExpr(parsed->pattern);
  }
  return false;
}

// `reorg.c:1659-1662, 2704-2705, 3375-3411, 3940-3974`: when `fill_simple_delay_slots`
// packs `(set (reg R) ...)` into an unconditional jump to `b + 1`, `update_block`
// leaves `(use (insn (set (reg R) ...)))` in `b`. During `fill_eager_delay_slots`,
// `mark_target_live_regs` (`reorg.c:2704-2705`) unconditionally ORs `R` into
// `opposite_needed.regs` even if an earlier instruction in `b` already killed `R`,
// forcing an earlier conditional branch `j < b` whose fallthrough reaches `b` to
// annul (`jump_insn/u`) a non-trapping, non-MEM-store `insn/s` slot setting `R`.
// `relax_delay_slots` (`reorg.c:3940-3974`) then deletes `b`'s jump to `b + 1`.
bool HasEarlierAnnulledBranchWitnessForUnpackedUncondSlot(const RtlControlFlowGraph& cfg, size_t b,
                                                          int last_dst_reg,
                                                          const RtlPatternAndNotes& last_parsed,
                                                          const CompilationProfile& profile) {
  if (last_dst_reg <= 0 || HasRegDeadRegNote(last_parsed)) {
    return false;
  }
  const MipsDelaySlotOptions jump_opts =
      MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kJump);
  if (!IsEligibleForMipsDelaySlot(last_parsed.pattern, jump_opts)) {
    return false;
  }
  const size_t num_blocks = cfg.rpo_blocks.size();
  for (size_t j = 0; j < b; ++j) {
    const auto& jblk = cfg.rpo_blocks[j];
    if (jblk.instructions.empty() || jblk.successors.size() != 2) {
      continue;
    }
    auto jlast = ParsePatternAndNotes(jblk.instructions.back());
    if (!jlast.ok() || jlast->pattern.op != RtlOp::kSequence ||
        jlast->pattern.children.size() != 2 || jlast->pattern.children[0].op != RtlOp::kJumpInsn ||
        !jlast->pattern.children[0].flags.unchanging ||
        !jlast->pattern.children[1].flags.in_struct) {
      continue;
    }
    auto jjump = RtlPatternAndNotes::FromSequenceSubInsn(jlast->pattern.children[0]);
    auto jslot = RtlPatternAndNotes::FromSequenceSubInsn(jlast->pattern.children[1]);
    if (!jjump.ok() || !jslot.ok() || !IsCondJumpExpr(jjump->pattern) ||
        PatternMayTrapForReorg(jslot->pattern) ||
        (jslot->pattern.IsSet() && jslot->pattern.SetDest().IsMem()) ||
        GetSingleSetDestRegNo(jslot->pattern) != last_dst_reg) {
      continue;
    }
    const size_t ft_j = j + 1;
    if (ft_j >= num_blocks || (jblk.successors[0] != ft_j && jblk.successors[1] != ft_j)) {
      continue;
    }
    if (IsAnyDefinedHardRegLiveAtBlockEntry(cfg, jslot->pattern, ft_j)) {
      continue;
    }
    size_t cur = ft_j;
    for (size_t steps = 0; steps < num_blocks && cur < num_blocks; ++steps) {
      if (cur == b) {
        return true;
      }
      if (cfg.rpo_blocks[cur].successors.size() != 1) {
        break;
      }
      cur = cfg.rpo_blocks[cur].successors[0];
    }
  }
  return false;
}

// Mirrors `reorg.c:3940-3974`: re-wraps multi-instruction or trailing blocks
// whose tail `(jump_insn (set (pc) (label_ref L_next)))` `SEQUENCE` was
// deleted by `relax_delay_slots`, evidenced by `(REG_DEAD (const_int 0))`
// (`reorg.c:918-920`), a preceding `(use (reg last_dst_reg))`, or an earlier
// annulled branch witness (`reorg.c:2704-2705`). Runs immediately after Pass 3
// so Pass 3 still sees multi-instruction fallthrough / `pred_of_target` blocks
// before re-wrapping, while skipping fallthrough blocks whose tail was just
// copied from `b - 1`'s delay slot by Pass 2 (`try_merge_delay_insns`).
void RewrapUnpackedUncondJumpToNext(RtlControlFlowGraph* out_ptr,
                                    const std::vector<bool>& flavour_4a_restored_blocks,
                                    const CompilationProfile& profile) {
  RtlControlFlowGraph& out = *out_ptr;
  const auto preds = BuildPredecessors(out);
  const MipsDelaySlotOptions jump_opts =
      MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kJump);
  const size_t num_blocks = out.rpo_blocks.size();
  for (size_t b = 0; b + 1 < num_blocks; ++b) {
    if (b > 0 && b - 1 < flavour_4a_restored_blocks.size() && flavour_4a_restored_blocks[b - 1]) {
      continue;
    }
    auto& blk = out.rpo_blocks[b];
    if (blk.successors.size() != 1 || blk.successors[0] != b + 1 || blk.instructions.empty()) {
      continue;
    }
    const bool next_is_trailing_empty_labeled = (b + 2 == num_blocks) &&
                                                out.rpo_blocks[b + 1].instructions.empty() &&
                                                out.rpo_blocks[b + 1].successors.empty();
    if (preds[b + 1].size() < 2 && !next_is_trailing_empty_labeled) {
      continue;
    }
    auto last_parsed = ParsePatternAndNotes(blk.instructions.back());
    if (!last_parsed.ok() || last_parsed->pattern.op == RtlOp::kSequence ||
        IsAnyJumpOrReturnTopExpr(last_parsed->pattern) ||
        !IsEligibleForMipsDelaySlot(last_parsed->pattern, jump_opts)) {
      continue;
    }
    const int last_dst_reg = GetSingleSetDestRegNo(last_parsed->pattern);

    bool should_wrap_uncond_seq = false;
    bool wrap_slot_in_struct = false;
    bool preceded_by_matching_use = false;
    if (last_dst_reg >= 0 && !HasRegDeadRegNote(*last_parsed) && blk.instructions.size() >= 2) {
      auto prev_use = ParsePatternAndNotes(blk.instructions[blk.instructions.size() - 2]);
      if (prev_use.ok() && prev_use->pattern.op == RtlOp::kUse &&
          prev_use->pattern.children.size() == 1 && prev_use->pattern.children[0].IsReg() &&
          !prev_use->pattern.children[0].IsArgPointerReg() &&
          prev_use->pattern.children[0].RegNo() == last_dst_reg) {
        preceded_by_matching_use = true;
      }
    }
    if ((HasRegDeadConstZeroNote(*last_parsed) || preceded_by_matching_use) &&
        (next_is_trailing_empty_labeled || preds[b + 1].size() >= 2)) {
      should_wrap_uncond_seq = true;
      if (preds[b + 1].size() >= 2) {
        for (size_t p : preds[b + 1]) {
          if (p == b || out.rpo_blocks[p].instructions.empty()) {
            continue;
          }
          auto plast = ParsePatternAndNotes(out.rpo_blocks[p].instructions.back());
          if (plast.ok() && plast->pattern.op == RtlOp::kSequence &&
              plast->pattern.children.size() == 2 &&
              plast->pattern.children[0].op == RtlOp::kJumpInsn &&
              plast->pattern.children[1].flags.in_struct) {
            auto pslot = RtlPatternAndNotes::FromSequenceSubInsn(plast->pattern.children[1]);
            if (pslot.ok() && pslot->pattern == last_parsed->pattern) {
              wrap_slot_in_struct = true;
              break;
            }
          }
        }
      }
    }
    if (!should_wrap_uncond_seq && preds[b + 1].size() >= 2 &&
        HasEarlierAnnulledBranchWitnessForUnpackedUncondSlot(out, b, last_dst_reg, *last_parsed,
                                                             profile)) {
      should_wrap_uncond_seq = true;
    }
    if (should_wrap_uncond_seq) {
      out.rpo_blocks[b + 1].has_label = true;
      RtlPatternAndNotes jump_pat_notes;
      jump_pat_notes.pattern =
          RtlExpr::MakeSet(RtlExpr::MakePc(),
                           RtlExpr::MakeSymbolicLabelRef(CanonicalLabelTokenForBlock(out, b + 1)));
      RtlFlags slot_flags;
      slot_flags.in_struct = wrap_slot_in_struct;
      blk.instructions.back() =
          MakeJumpSequenceString(jump_pat_notes, *last_parsed, RtlFlags{}, slot_flags);
    }
  }
}

bool TargetStartsWithUnfilledCallAcceptingSlot(const RtlBasicBlock& tgt_blk,
                                               const RtlExpr& slot_pat,
                                               const MipsDelaySlotOptions& call_opts) {
  if (!IsEligibleForMipsDelaySlot(slot_pat, call_opts) || PatternMayTrapForReorg(slot_pat)) {
    return false;
  }
  const int slot_dst_reg = GetSingleSetDestRegNo(slot_pat);
  if (slot_dst_reg == 31 || ExprReferencesRegInSrcOrMem(slot_pat, 31)) {
    return false;
  }
  // Mirrors `reorg.c:530-586, 2905-2954`: `fill_simple_delay_slots(first, 1)`
  // runs with `include_delayed_effects = 0`, so an unfilled direct `symbol_ref`
  // `CALL_INSN` only sets `$ra` (31) and would consume `slot_pat` backward.
  for (const std::string& ts : tgt_blk.instructions) {
    auto tp = ParsePatternAndNotes(ts);
    if (!tp.ok() || IsMetaInsnOp(tp->pattern.op)) continue;
    return tp->pattern.op != RtlOp::kSequence &&
           !ExtractCallSymbolFromInsnExpr(tp->pattern).empty();
  }
  return false;
}

bool FallthroughWouldTriggerOptimizeSkip(const RtlBasicBlock& ft_blk,
                                         const MipsDelaySlotOptions& annul_false_opts) {
  std::optional<RtlExpr> sole_active;
  for (const std::string& fs : ft_blk.instructions) {
    auto fp = ParsePatternAndNotes(fs);
    if (!fp.ok() || IsMetaInsnOp(fp->pattern.op)) continue;
    if (sole_active.has_value() || fp->pattern.op == RtlOp::kSequence ||
        IsAnyJumpOrReturnTopExpr(fp->pattern) ||
        !ExtractCallSymbolFromInsnExpr(fp->pattern).empty()) {
      return false;
    }
    sole_active = fp->pattern;
  }
  return sole_active.has_value() && IsEligibleForMipsDelaySlot(*sole_active, annul_false_opts);
}

// Mirrors `reorg.c:1817-1854, 4041` (`try_merge_delay_insns`) when a branch
// stole a post-clobber `(set (subreg:SI (reg:DI dh) w) rhs)` from `tgt_blk`
// (`INSN_FROM_TARGET_P = 1`) and `try_merge_delay_insns` skipped `CLOBBER` in
// `ft_blk`, deleted an identical instruction in `ft_blk`, and cleared
// `INSN_FROM_TARGET_P` (`in_struct`).
bool TryRestoreTryMergeDelayInsnDiSubreg(RtlBasicBlock* blk, RtlBasicBlock* ft_blk,
                                         const RtlBasicBlock& tgt_blk, const RtlExpr& jump_sub,
                                         const RtlExpr& slot_sub,
                                         const RtlPatternAndNotes& jump_pat_notes,
                                         const RtlPatternAndNotes& slot_pat_notes) {
  const std::optional<size_t> ft_consumer =
      FindPostClobberDiSubregConsumerIndex(*ft_blk, slot_pat_notes.pattern);
  if (!ft_consumer.has_value()) {
    return false;
  }
  const std::optional<size_t> tgt_consumer =
      FindPostClobberDiSubregConsumerIndex(tgt_blk, slot_pat_notes.pattern);
  if (!tgt_consumer.has_value()) {
    return false;
  }
  RtlFlags new_b_slot_flags = slot_sub.flags;
  new_b_slot_flags.in_struct = true;
  blk->instructions.back() =
      MakeJumpSequenceString(jump_pat_notes, slot_pat_notes, jump_sub.flags, new_b_slot_flags);
  RtlPatternAndNotes restored_ft;
  restored_ft.pattern = slot_pat_notes.pattern;
  ft_blk->instructions.insert(ft_blk->instructions.begin() + static_cast<ptrdiff_t>(*ft_consumer),
                              restored_ft.ToGccPrintRtlString());
  return true;
}

size_t FirstNonNoteInsnIndex(const RtlBasicBlock& blk) {
  size_t i = 0;
  while (i < blk.instructions.size()) {
    auto p = ParsePatternAndNotes(blk.instructions[i]);
    if (!p.ok() || p->pattern.op != RtlOp::kNote) break;
    ++i;
  }
  return i;
}

size_t CountNonNoteInsns(const RtlBasicBlock& blk) {
  size_t count = 0;
  for (const std::string& s : blk.instructions) {
    auto p = ParsePatternAndNotes(s);
    if (!p.ok() || p->pattern.op != RtlOp::kNote) ++count;
  }
  return count;
}

void InvertRelaxUncondAndMergedDelaySlots(RtlControlFlowGraph* out_ptr,
                                          std::vector<bool>* flavour_4a_restored_blocks_ptr,
                                          const CompilationProfile& profile) {
  RtlControlFlowGraph& out = *out_ptr;
  std::vector<bool>& flavour_4a_restored_blocks = *flavour_4a_restored_blocks_ptr;
  const MipsDelaySlotOptions branch_opts =
      MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kBranch);
  const MipsDelaySlotOptions annul_false_opts = MakeMipsDelaySlotOptions(
      profile, MipsDelaySlotKind::kBranch, MipsDelaySlotAnnulMode::kAnnulFalse);
  const MipsDelaySlotOptions call_opts =
      MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kCall);

  // Pass 1: Invert Category 1 (non-annulled `SEQUENCE` unconditional jump to
  // `b + 1` unwrapped by `reorg.c:3940-3974`, Subcase II.5) and Category 2
  // (bare unconditional jump to `b + 1` after a non-jump `parallel` instruction
  // deleted by `reorg.c:3775-3780`, Subcase I.1).
  {
    const auto preds = BuildPredecessors(out);
    const size_t num_blocks = out.rpo_blocks.size();
    for (size_t b = 0; b + 1 < num_blocks; ++b) {
      auto& blk = out.rpo_blocks[b];
      if (blk.successors.size() != 1 || blk.successors[0] != b + 1 || blk.instructions.empty() ||
          preds[b + 1].size() < 2) {
        continue;
      }
      auto last_parsed = ParsePatternAndNotes(blk.instructions.back());
      if (!last_parsed.ok()) {
        continue;
      }

      // Category 2: `b` ends with a non-jump `parallel` instruction (which
      // cannot occupy a delay slot per `config/mips/mips.md:125-138`) and
      // `b - 1` ends with a conditional `SEQUENCE` with `insn/s` targeting
      // `b + 1` and falling through to `b`.
      if (b > 0 && last_parsed->pattern.op == RtlOp::kParallel &&
          !IsAnyJumpOrReturnTopExpr(last_parsed->pattern) &&
          !out.rpo_blocks[b - 1].instructions.empty()) {
        const auto& prev_blk = out.rpo_blocks[b - 1];
        auto prev_last = ParsePatternAndNotes(prev_blk.instructions.back());
        if (prev_last.ok() && prev_last->pattern.op == RtlOp::kSequence &&
            prev_last->pattern.children.size() == 2 &&
            prev_last->pattern.children[0].op == RtlOp::kJumpInsn &&
            prev_last->pattern.children[1].flags.in_struct && prev_blk.successors.size() == 2 &&
            ((prev_blk.successors[0] == b + 1 && prev_blk.successors[1] == b) ||
             (prev_blk.successors[0] == b && prev_blk.successors[1] == b + 1))) {
          out.rpo_blocks[b + 1].has_label = true;
          RtlExpr jump_expr = RtlExpr::MakeSet(
              RtlExpr::MakePc(),
              RtlExpr::MakeSymbolicLabelRef(CanonicalLabelTokenForBlock(out, b + 1)));
          blk.instructions.push_back(jump_expr.ToGccPrintRtlString());
          continue;
        }
      }

      // Category 1: `b` ends with a non-jump instruction that was in the delay
      // slot of `(sequence [(jump_insn (set (pc) (label_ref L_next))) ...])`
      // before `reorg.c:3940-3974` deleted the jump-to-next and re-emitted the
      // delay slot standalone (leaving `(REG_DEAD (const_int 0))` from
      // `reorg.c:918-920`).
      if (last_parsed->pattern.op == RtlOp::kSequence ||
          IsAnyJumpOrReturnTopExpr(last_parsed->pattern)) {
        continue;
      }
      const int last_dst_reg = GetSingleSetDestRegNo(last_parsed->pattern);

      bool should_wrap_uncond_seq = false;
      if (last_dst_reg >= 0 && preds[b + 1].size() >= 2 && b > 0 &&
          !out.rpo_blocks[b - 1].instructions.empty()) {
        const auto& prev_blk = out.rpo_blocks[b - 1];
        auto prev_last = ParsePatternAndNotes(prev_blk.instructions.back());
        if (prev_last.ok() && prev_last->pattern.op == RtlOp::kSequence &&
            prev_last->pattern.children.size() == 2 &&
            prev_last->pattern.children[0].op == RtlOp::kJumpInsn &&
            !prev_last->pattern.children[0].children.empty()) {
          const RtlExpr& prev_jump_pat = prev_last->pattern.children[0].children[0];
          // Subcase 1a: `b - 1` ends with an unconditional `SEQUENCE` jump to
          // `b + 1` (e.g. switch decision tree arms or shared epilogue jumps).
          if (CountNonNoteInsns(blk) == 1 && BlockStartsWithUseInsn(out.rpo_blocks[b + 1]) &&
              IsSimpleUncondJumpExpr(prev_jump_pat) && prev_blk.successors.size() == 1 &&
              prev_blk.successors[0] == b + 1 && !HasRegDeadRegNote(*last_parsed)) {
            should_wrap_uncond_seq = true;
          }
          // Subcase 1b: `b` is a 1-instruction fallthrough block of a
          // conditional `SEQUENCE` in `b - 1` with `insn/s` targeting `b + 1`,
          // setting the same destination register, where either `b`'s
          // instruction has `REG_DEAD (const_int 0)` or `b - 1` is annulled
          // (`/u`) or `b + 1` does not start with `(use ...)`.
          if (!should_wrap_uncond_seq && CountNonNoteInsns(blk) == 1 && !blk.has_label &&
              IsCondJumpExpr(prev_jump_pat) && prev_last->pattern.children[1].flags.in_struct &&
              prev_blk.successors.size() == 2 &&
              ((prev_blk.successors[0] == b + 1 && prev_blk.successors[1] == b) ||
               (prev_blk.successors[0] == b && prev_blk.successors[1] == b + 1))) {
            const int prev_slot_dst =
                GetSingleSetDestRegNo(prev_last->pattern.children[1].children[0]);
            if (prev_slot_dst == last_dst_reg &&
                (HasRegDeadConstZeroNote(*last_parsed) ||
                 prev_last->pattern.children[0].flags.unchanging ||
                 (!HasRegDeadRegNote(*last_parsed) && !ExprHasMem(last_parsed->pattern) &&
                  !ExprHasMem(prev_last->pattern.children[1].children[0]) &&
                  !ExprReferencesRegInSrcOrMem(prev_last->pattern.children[1].children[0],
                                               last_dst_reg)) ||
                 (!HasRegDeadRegNote(*last_parsed) &&
                  !BlockStartsWithUseInsn(out.rpo_blocks[b + 1])))) {
              should_wrap_uncond_seq = true;
            }
          }
        }
      }

      if (should_wrap_uncond_seq) {
        out.rpo_blocks[b + 1].has_label = true;
        RtlPatternAndNotes jump_pat_notes;
        jump_pat_notes.pattern = RtlExpr::MakeSet(
            RtlExpr::MakePc(),
            RtlExpr::MakeSymbolicLabelRef(CanonicalLabelTokenForBlock(out, b + 1)));
        blk.instructions.back() = MakeJumpSequenceString(jump_pat_notes, *last_parsed);
      }
    }
  }

  // Pass 2: Invert Category 4 (`try_merge_delay_insns`, `reorg.c:4039-4044` &
  // `reorg.c:1777-1931`, Subcase II.7).
  {
    const auto preds = BuildPredecessors(out);
    const size_t num_blocks = out.rpo_blocks.size();
    for (size_t b = 0; b < num_blocks; ++b) {
      if (flavour_4a_restored_blocks[b]) {
        continue;
      }
      auto& blk = out.rpo_blocks[b];
      if (blk.instructions.empty() || blk.successors.size() != 2) {
        continue;
      }
      const size_t fallthrough_b = b + 1;
      size_t target_b = blk.successors[0];
      if (target_b == fallthrough_b) {
        target_b = blk.successors[1];
      }
      if (fallthrough_b >= num_blocks || target_b >= num_blocks) {
        continue;
      }

      auto last_parsed = ParsePatternAndNotes(blk.instructions.back());
      if (!last_parsed.ok() || last_parsed->pattern.op != RtlOp::kSequence ||
          last_parsed->pattern.children.size() != 2) {
        continue;
      }
      const RtlExpr& jump_sub = last_parsed->pattern.children[0];
      const RtlExpr& slot_sub = last_parsed->pattern.children[1];
      if (jump_sub.op != RtlOp::kJumpInsn || jump_sub.flags.unchanging ||
          slot_sub.flags.in_struct || jump_sub.children.empty() || slot_sub.children.empty()) {
        continue;
      }
      auto jump_pat_notes = RtlPatternAndNotes::FromSequenceSubInsn(jump_sub);
      auto slot_pat_notes = RtlPatternAndNotes::FromSequenceSubInsn(slot_sub);
      if (!jump_pat_notes.ok() || !slot_pat_notes.ok() ||
          !IsCondJumpExpr(jump_pat_notes->pattern)) {
        continue;
      }
      const int slot_dst_reg = GetSingleSetDestRegNo(slot_pat_notes->pattern);
      if (slot_dst_reg < 0) {
        continue;
      }

      // Flavour 4a: Fallthrough block `b + 1` (`!has_label`, single pred `b`)
      // consists of a single bare conditional jump whose branch target is also
      // `target_b` (`reorg.c:1866-1884` on `next_to_match = next_active_insn(insn)`).
      // Mirrors `reorg.c:2901-2955, 4330-4333`: `fill_simple_delay_slots` runs
      // before `fill_eager_delay_slots`, so `b` can only have received an
      // `INSN_FROM_TARGET_P` slot when `b` had no backward simple delay-slot
      // candidate and `target_b` did not begin with an unfilled call that
      // `slot` would have filled backward first.
      auto& ft_blk = out.rpo_blocks[fallthrough_b];
      const size_t ft_target_b =
          (ft_blk.successors.size() == 2 && ft_blk.successors[0] == fallthrough_b + 1)
              ? ft_blk.successors[1]
              : (ft_blk.successors.empty() ? num_blocks : ft_blk.successors[0]);
      const size_t ft_first_idx = FirstNonNoteInsnIndex(ft_blk);
      if (!ft_blk.has_label && preds[fallthrough_b].size() == 1 && preds[fallthrough_b][0] == b &&
          CountNonNoteInsns(ft_blk) == 1 && ft_first_idx < ft_blk.instructions.size() &&
          ft_blk.successors.size() == 2 && ft_target_b == target_b &&
          !TargetStartsWithUnfilledCallAcceptingSlot(out.rpo_blocks[target_b],
                                                     slot_pat_notes->pattern, call_opts)) {
        auto ft_parsed = ParsePatternAndNotes(ft_blk.instructions[ft_first_idx]);
        if (ft_parsed.ok() && IsCondJumpExpr(ft_parsed->pattern) &&
            !ExprReferencesRegInSrcOrMem(ft_parsed->pattern, slot_dst_reg)) {
          bool slot_dst_live_on_ft_fallthrough = ExprHasMem(slot_pat_notes->pattern);
          if (!slot_dst_live_on_ft_fallthrough && fallthrough_b + 1 < out.rpo_blocks.size()) {
            slot_dst_live_on_ft_fallthrough = IsAnyDefinedHardRegLiveAtBlockEntry(
                out, slot_pat_notes->pattern, fallthrough_b + 1);
          }
          // When `slot` is dead on `ft_blk`'s fallthrough, it can execute
          // unconditionally on both paths, so an eligible backward simple
          // candidate in `blk` proves `fill_simple_delay_slots` filled `blk`
          // rather than `fill_eager_delay_slots` + `try_merge_delay_insns`.
          if (!slot_dst_live_on_ft_fallthrough &&
              HasBackwardSimpleDelaySlotCandidate(blk, jump_pat_notes->pattern, branch_opts)) {
            continue;
          }
          RtlFlags new_b_jump_flags = jump_sub.flags;
          if (slot_dst_live_on_ft_fallthrough) {
            new_b_jump_flags.unchanging = true;
          }
          RtlFlags new_b_slot_flags = slot_sub.flags;
          new_b_slot_flags.in_struct = true;
          blk.instructions.back() = MakeJumpSequenceString(*jump_pat_notes, *slot_pat_notes,
                                                           new_b_jump_flags, new_b_slot_flags);

          RtlFlags ft_slot_flags = slot_sub.flags;
          ft_slot_flags.in_struct = true;
          ft_blk.instructions[ft_first_idx] =
              MakeJumpSequenceString(*ft_parsed, *slot_pat_notes, RtlFlags{}, ft_slot_flags);
          flavour_4a_restored_blocks[b] = true;
          flavour_4a_restored_blocks[fallthrough_b] = true;
          continue;
        }
      }

      // Flavour 4b: Target block `target_b` (`own_thread_p`: single pred `b`,
      // no fallthrough from `target_b - 1`) consists of a single bare
      // conditional jump (`reorg.c:4041-4043` + `1802-1803` + `1866-1884`).
      auto& tgt_blk = out.rpo_blocks[target_b];
      const bool target_is_own_thread =
          preds[target_b].size() == 1 && preds[target_b][0] == b &&
          (target_b == 0 || std::find(out.rpo_blocks[target_b - 1].successors.begin(),
                                      out.rpo_blocks[target_b - 1].successors.end(),
                                      target_b) == out.rpo_blocks[target_b - 1].successors.end());
      bool slot_kills_any_reg =
          std::any_of(slot_pat_notes->reg_notes.begin(), slot_pat_notes->reg_notes.end(),
                      [](const RtlRegNote& n) {
                        return n.kind == RtlMachineMode::kRegDead && n.datum.IsReg();
                      });
      const size_t tgt_first_idx = FirstNonNoteInsnIndex(tgt_blk);
      if (!slot_kills_any_reg && target_is_own_thread && CountNonNoteInsns(blk) >= 2 &&
          CountNonNoteInsns(tgt_blk) == 1 && tgt_blk.successors.size() == 2) {
        std::vector<int> slot_src_regs;
        slot_pat_notes->pattern.Visit([&](const RtlExpr& node) {
          if (node.IsReg() && !node.IsArgPointerReg()) {
            const int r = node.RegNo();
            if (r >= 2 && r < 64 && r != 28 && r != 29 && r != 30 && r != slot_dst_reg &&
                ExprReferencesRegInSrcOrMem(slot_pat_notes->pattern, r) &&
                !ExprReferencesRegInSrcOrMem(jump_pat_notes->pattern, r) &&
                std::find(slot_src_regs.begin(), slot_src_regs.end(), r) == slot_src_regs.end()) {
              slot_src_regs.push_back(r);
            }
          }
        });
        if (!slot_src_regs.empty()) {
          const auto live_in = ComputePostReloadHardRegLiveIn(out);
          const auto is_live_at = [&](size_t blk_i, int r) {
            return blk_i < live_in.size() && std::find(live_in[blk_i].begin(), live_in[blk_i].end(),
                                                       r) != live_in[blk_i].end();
          };
          for (int r : slot_src_regs) {
            if (is_live_at(fallthrough_b, r) || is_live_at(target_b, r)) {
              continue;
            }
            for (size_t rev = blk.instructions.size() - 1; rev > 0; --rev) {
              auto prev_p = ParsePatternAndNotes(blk.instructions[rev - 1]);
              if (!prev_p.ok()) {
                break;
              }
              if (ExprSetsOrClobbersReg(prev_p->pattern, r)) {
                slot_kills_any_reg = true;
                break;
              }
              if (ExprReferencesRegInSrcOrMem(prev_p->pattern, r)) {
                break;
              }
            }
            if (slot_kills_any_reg) {
              break;
            }
          }
        }
      }
      if (target_is_own_thread && !slot_kills_any_reg && CountNonNoteInsns(tgt_blk) == 1 &&
          tgt_first_idx < tgt_blk.instructions.size() && tgt_blk.successors.size() == 2 &&
          !ExprReferencesRegInSrcOrMem(slot_pat_notes->pattern, slot_dst_reg)) {
        bool slot_live_after_target = ExprHasMem(slot_pat_notes->pattern);
        if (!slot_live_after_target) {
          for (size_t tgt_succ : tgt_blk.successors) {
            if (tgt_succ < out.rpo_blocks.size() &&
                IsAnyDefinedHardRegLiveAtBlockEntry(out, slot_pat_notes->pattern, tgt_succ)) {
              slot_live_after_target = true;
              break;
            }
          }
        }
        auto tgt_parsed = ParsePatternAndNotes(tgt_blk.instructions[tgt_first_idx]);
        if (slot_live_after_target && tgt_parsed.ok() && IsCondJumpExpr(tgt_parsed->pattern) &&
            !ExprReferencesRegInSrcOrMem(tgt_parsed->pattern, slot_dst_reg)) {
          tgt_blk.instructions[tgt_first_idx] =
              MakeJumpSequenceString(*tgt_parsed, *slot_pat_notes);
          flavour_4a_restored_blocks[b] = true;
          flavour_4a_restored_blocks[target_b] = true;
          continue;
        }
      }

      // Flavour 4c: Fallthrough block `b + 1` (`!has_label`, single pred `b`)
      // had a normal instruction matching `slot_pat_notes` deleted by
      // `try_merge_delay_insns` (`reorg.c:1817-1854`).
      if (!ft_blk.has_label && preds[fallthrough_b].size() == 1 && preds[fallthrough_b][0] == b &&
          !ft_blk.instructions.empty()) {
        auto ft_last = ParsePatternAndNotes(ft_blk.instructions.back());
        if (target_b == b + 2 && ft_blk.successors.size() == 1 && ft_blk.successors[0] == b + 2 &&
            ft_last.ok()) {
          bool conflict = false;
          for (const std::string& s : ft_blk.instructions) {
            auto p = ParsePatternAndNotes(s);
            if (p.ok() && (p->pattern.op == RtlOp::kSequence ||
                           ExprReferencesRegInSrcOrMem(p->pattern, slot_dst_reg) ||
                           ExprSetsOrClobbersReg(p->pattern, slot_dst_reg))) {
              conflict = true;
              break;
            }
          }
          // Mirrors `reorg.c:1143-1213, 2901-2970, 4039-4041, 4330-4333`:
          // `fill_simple_delay_slots` (backward scan and `optimize_skip`) runs
          // before `fill_eager_delay_slots`, so `b` cannot have received an
          // `INSN_FROM_TARGET_P` slot merged by `try_merge_delay_insns` if `b`
          // had a backward simple candidate or `ft_blk` would have been
          // consumed by `optimize_skip` (`ANNUL_IFFALSE_SLOTS`).
          if (!conflict && ft_last->pattern.op == RtlOp::kNote &&
              !HasBackwardSimpleDelaySlotCandidate(blk, jump_pat_notes->pattern, branch_opts) &&
              !FallthroughWouldTriggerOptimizeSkip(ft_blk, annul_false_opts)) {
            RtlFlags new_b_jump_flags = jump_sub.flags;
            new_b_jump_flags.unchanging = true;
            RtlFlags new_b_slot_flags = slot_sub.flags;
            new_b_slot_flags.in_struct = true;
            blk.instructions.back() = MakeJumpSequenceString(*jump_pat_notes, *slot_pat_notes,
                                                             new_b_jump_flags, new_b_slot_flags);
            ft_blk.instructions.push_back(slot_pat_notes->ToGccPrintRtlString());
            flavour_4a_restored_blocks[b] = true;
            continue;
          }
          if (!conflict && ft_last->pattern.op != RtlOp::kNote &&
              !ExprHasMem(slot_pat_notes->pattern) &&
              (ExprReferencesRegInSrcOrMem(jump_pat_notes->pattern, slot_dst_reg) ||
               (blk.has_label && CountNonNoteInsns(blk) == 1))) {
            bool tgt_reads_slot_dst_first = false;
            for (const std::string& ts : tgt_blk.instructions) {
              auto tp = ParsePatternAndNotes(ts);
              if (!tp.ok()) {
                break;
              }
              if (ExprReferencesRegInSrcOrMem(tp->pattern, slot_dst_reg)) {
                tgt_reads_slot_dst_first = true;
                break;
              }
              if (ExprSetsOrClobbersReg(tp->pattern, slot_dst_reg)) {
                break;
              }
            }
            if (tgt_reads_slot_dst_first) {
              RtlFlags new_b_slot_flags = slot_sub.flags;
              new_b_slot_flags.in_struct = true;
              blk.instructions.back() = MakeJumpSequenceString(*jump_pat_notes, *slot_pat_notes,
                                                               jump_sub.flags, new_b_slot_flags);
              ft_blk.instructions.push_back(slot_pat_notes->ToGccPrintRtlString());
              flavour_4a_restored_blocks[b] = true;
              continue;
            }
          }
        }

        if (target_b == b + 2 && ft_first_idx < ft_blk.instructions.size() &&
            tgt_first_idx < tgt_blk.instructions.size()) {
          auto ft_first = ParsePatternAndNotes(ft_blk.instructions[ft_first_idx]);
          auto tgt_first = ParsePatternAndNotes(tgt_blk.instructions[tgt_first_idx]);
          // Mirrors `reorg.c:2901-2955, 4330-4333`: `fill_simple_delay_slots`
          // runs before `fill_eager_delay_slots`, so a branch-delay-slot-
          // eligible insn can only have sat ahead of `tgt_first` for eager
          // stealing + `try_merge_delay_insns` deletion when `tgt_first`'s own
          // call delay slot was already filled (`SEQUENCE`).
          if (ft_first.ok() && tgt_first.ok() && ft_first->pattern.op == RtlOp::kSequence &&
              tgt_first->pattern.op == RtlOp::kSequence) {
            const std::string ft_sym = ExtractCallSymbolFromInsnExpr(ft_first->pattern);
            const std::string tgt_sym = ExtractCallSymbolFromInsnExpr(tgt_first->pattern);
            if (!ft_sym.empty() && ft_sym == tgt_sym &&
                !ExprSetsOrClobbersReg(ft_first->pattern, slot_dst_reg)) {
              RtlFlags new_b_slot_flags = slot_sub.flags;
              new_b_slot_flags.in_struct = true;
              blk.instructions.back() = MakeJumpSequenceString(*jump_pat_notes, *slot_pat_notes,
                                                               jump_sub.flags, new_b_slot_flags);
              ft_blk.instructions.insert(
                  ft_blk.instructions.begin() + static_cast<ptrdiff_t>(ft_first_idx),
                  slot_pat_notes->ToGccPrintRtlString());
              continue;
            }
          }
        }

        if (TryRestoreTryMergeDelayInsnDiSubreg(&blk, &ft_blk, tgt_blk, jump_sub, slot_sub,
                                                *jump_pat_notes, *slot_pat_notes)) {
          flavour_4a_restored_blocks[b] = true;
          continue;
        }
      }
    }
  }
}

}  // namespace

namespace {

// Mirrors `jump.c:427-463` (`jump_optimize` no-op move `remove_death` scan) +
// `reorg.c:3788-3819`: `jump2` runs strictly before `reorg` and walks backward
// from every plain register-to-register move `(set (reg dreg) (reg sreg))`
// (`dreg != sreg`), stopping at the first `CODE_LABEL` (`jump.c:453`), and
// removes the first matching `(REG_DEAD dreg)` note (`jump.c:455-458`). If the
// `CODE_LABEL`-free run starting at `fallthrough_b` contains such a move and
// the `CODE_LABEL`-free run ending at `b` contains an instruction reading a
// non-reload value in `dreg` that must have carried `(REG_DEAD dreg)` before
// `jump2` (either overwritten later in the same block or explicitly defined in
// that block and dead at block exit) yet is missing `(REG_DEAD dreg)`, then
// `fallthrough_b` could not have carried a `CODE_LABEL` during `jump2`, so
// `relax_delay_slots` did not invert `b` around an unconditional jump and
// delete a label at `fallthrough_b`.
bool FallthroughMoveConsumedPredRegDead(const RtlControlFlowGraph& out,
                                        const CompilationProfile& profile, size_t b,
                                        size_t fallthrough_b, bool gp64, bool fp64) {
  struct NativeStep {
    size_t block_idx = 0;
    bool from_delay_slot = false;
    RtlPatternAndNotes pn;
  };
  auto collect_native_steps_range = [&](size_t start_b, size_t end_b) {
    std::vector<NativeStep> steps;
    for (size_t blk_i = start_b; blk_i <= end_b; ++blk_i) {
      for (const std::string& raw : out.rpo_blocks[blk_i].instructions) {
        auto parsed = ParsePatternAndNotes(raw);
        if (!parsed.ok()) continue;
        if (parsed->pattern.op == RtlOp::kSequence && parsed->pattern.children.size() == 2) {
          if (!parsed->pattern.children[1].flags.in_struct) {
            if (auto slot = RtlPatternAndNotes::FromSequenceSubInsn(parsed->pattern.children[1]);
                slot.ok()) {
              steps.push_back(NativeStep{blk_i, /*from_delay_slot=*/true, std::move(*slot)});
            }
          }
          if (auto head = RtlPatternAndNotes::FromSequenceSubInsn(parsed->pattern.children[0]);
              head.ok()) {
            steps.push_back(NativeStep{blk_i, /*from_delay_slot=*/false, std::move(*head)});
          }
        } else {
          steps.push_back(NativeStep{blk_i, /*from_delay_slot=*/false, std::move(*parsed)});
        }
      }
    }
    return steps;
  };
  auto span_overlaps = [](int r1, int n1, int r2, int n2) -> bool {
    return r1 < r2 + n2 && r2 < r1 + n1;
  };
  auto has_reg_dead_covering_base = [&](const RtlPatternAndNotes& pn, int dreg) -> bool {
    // Mirrors `jump.c:455` / `rtlanal.c:1229-1249` (`find_regno_note(trial,
    // REG_DEAD, dreg)`): matches only a `REG_DEAD` note covering base `dreg`.
    for (const RtlRegNote& n : pn.reg_notes) {
      if (n.kind != RtlMachineMode::kRegDead || !n.datum.IsHardReg() || n.datum.IsArgPointerReg()) {
        continue;
      }
      const int nr = n.datum.RegNo();
      const int nspan = std::max(1, MipsHardRegNregs(nr, n.datum.mode, gp64, fp64));
      if (nr <= dreg && dreg < nr + nspan) return true;
    }
    return false;
  };
  auto collect_read_write_regs = [&](const RtlExpr& pat, absl::btree_set<int>* reads,
                                     absl::btree_set<int>* writes) {
    auto add_span = [&](const RtlExpr& r, absl::btree_set<int>* dst) {
      if (!r.IsHardReg() || r.IsArgPointerReg()) return;
      const int regno = r.RegNo();
      const int nw = std::max(1, MipsHardRegNregs(regno, r.mode, gp64, fp64));
      for (int k = 0; k < nw; ++k) dst->insert(regno + k);
    };
    auto walk_reads = [&](auto& self, const RtlExpr& e) -> void {
      if (e.op == RtlOp::kClobber) return;
      if (e.IsHardReg() && !e.IsArgPointerReg()) {
        add_span(e, reads);
        return;
      }
      for (const RtlExpr& ch : e.children) self(self, ch);
    };
    auto handle_elem = [&](const RtlExpr& elem) {
      if (elem.op == RtlOp::kClobber && !elem.children.empty()) {
        add_span(elem.children[0], writes);
        return;
      }
      if (elem.IsSet() && elem.children.size() == 2) {
        const RtlExpr& dst = elem.SetDest();
        if (dst.IsHardReg() && !dst.IsArgPointerReg()) {
          add_span(dst, writes);
        } else if (dst.op == RtlOp::kSubreg && !dst.children.empty() &&
                   dst.children[0].IsHardReg() && !dst.children[0].IsArgPointerReg()) {
          add_span(dst.children[0], writes);
        } else if (dst.op == RtlOp::kMem) {
          walk_reads(walk_reads, dst);
        }
        walk_reads(walk_reads, elem.SetSrc());
        return;
      }
      walk_reads(walk_reads, elem);
    };
    if (pat.IsParallel()) {
      for (const RtlExpr& ch : pat.children) handle_elem(ch);
    } else {
      handle_elem(pat);
    }
  };
  auto single_set_of = [](const RtlExpr& pat) -> const RtlExpr* {
    if (pat.IsSet() && pat.children.size() == 2) return &pat;
    if (!pat.IsParallel()) return nullptr;
    const RtlExpr* found = nullptr;
    for (const RtlExpr& ch : pat.children) {
      if (ch.IsSet() && ch.children.size() == 2) {
        if (found != nullptr) return nullptr;
        found = &ch;
      }
    }
    return found;
  };
  auto is_stack_slot_mem = [fp_needed =
                                out.sideband.frame_pointer_needed](const RtlExpr& mem) -> bool {
    if (mem.op != RtlOp::kMem || mem.children.size() != 1) return false;
    const RtlExpr& addr = mem.children[0];
    if (addr.IsHardReg() && !addr.IsArgPointerReg()) {
      return addr.RegNo() == 29 || (fp_needed && addr.RegNo() == 30);
    }
    if (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].IsHardReg() &&
        !addr.children[0].IsArgPointerReg() && addr.children[1].IsConstInt()) {
      return addr.children[0].RegNo() == 29 || (fp_needed && addr.children[0].RegNo() == 30);
    }
    return false;
  };
  auto reg_covers_base = [&](const RtlExpr& reg, int dreg) -> bool {
    if (!reg.IsHardReg() || reg.IsArgPointerReg()) return false;
    const int r = reg.RegNo();
    const int rspan = std::max(1, MipsHardRegNregs(r, reg.mode, gp64, fp64));
    return r <= dreg && dreg < r + rspan;
  };
  auto is_reload_spill_def = [&](const std::vector<NativeStep>& steps, size_t def_idx,
                                 int dreg) -> bool {
    const size_t def_blk = steps[def_idx].block_idx;
    const RtlPatternAndNotes& pn = steps[def_idx].pn;
    const RtlExpr* set_pat = single_set_of(pn.pattern);
    if (set_pat == nullptr) return false;
    const RtlExpr& dst = set_pat->SetDest();
    const RtlExpr& src = set_pat->SetSrc();
    if (!reg_covers_base(dst, dreg) || dst.flags.integrated || dst.flags.volatil) return false;
    // 1. Reload load (allowing address `REG_DEAD` or `REG_EQUAL`/`REG_EQUIV`
    //    notes on the loaded `MEM`) or note-less reload move / constant load.
    if (pn.pattern.IsSet()) {
      if (src.op == RtlOp::kMem) {
        absl::btree_set<int> addr_reads;
        absl::btree_set<int> addr_writes;
        collect_read_write_regs(src, &addr_reads, &addr_writes);
        const bool notes_ok =
            std::all_of(pn.reg_notes.begin(), pn.reg_notes.end(), [&](const RtlRegNote& n) {
              if (n.kind == RtlMachineMode::kRegEqual || n.kind == RtlMachineMode::kRegEquiv) {
                return true;
              }
              return n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() &&
                     !n.datum.IsArgPointerReg() && addr_reads.contains(n.datum.RegNo());
            });
        if (notes_ok) return true;
      } else if (pn.reg_notes.empty() &&
                 (src.IsHardReg() || src.IsConstInt() || src.op == RtlOp::kConstDouble)) {
        return true;
      }
    }
    // 2. Output-reloaded spill-reg ALU def (`reload1.c:emit_reload_insns`):
    //    first consumer of `dreg` before any redef/call/jump is a stack-slot
    //    spill store or cross-bank output reload move lacking `REG_DEAD dreg`.
    for (size_t k = def_idx + 1; k < steps.size() && steps[k].block_idx == def_blk; ++k) {
      const RtlPatternAndNotes& kpn = steps[k].pn;
      if (ContainsCallInExpr(kpn.pattern) || IsAnyJumpOrReturnTopExpr(kpn.pattern)) break;
      absl::btree_set<int> kreads, kwrites;
      collect_read_write_regs(kpn.pattern, &kreads, &kwrites);
      if (kreads.contains(dreg)) {
        if (kpn.pattern.IsSet() && kpn.pattern.children.size() == 2 &&
            !has_reg_dead_covering_base(kpn, dreg)) {
          const RtlExpr& odst = kpn.pattern.SetDest();
          const RtlExpr& osrc = kpn.pattern.SetSrc();
          if (reg_covers_base(osrc, dreg) && !osrc.flags.integrated) {
            if (is_stack_slot_mem(odst)) return true;
            if (odst.IsHardReg() && !odst.IsArgPointerReg() && !odst.flags.integrated &&
                odst.mode == osrc.mode &&
                (odst.mode == RtlMachineMode::kSf || odst.mode == RtlMachineMode::kDf) &&
                osrc.RegNo() >= 32 && osrc.RegNo() < 64 &&
                ((odst.RegNo() >= 2 && odst.RegNo() <= 25) || odst.RegNo() == 30)) {
              return true;
            }
          }
        }
        break;
      }
      if (kwrites.contains(dreg)) break;
    }
    return false;
  };
  auto is_reg_to_reg_move_to = [&](const RtlExpr& pat, int dreg, int dspan) -> bool {
    if (!pat.IsSet() || pat.children.size() != 2 || IsAnyJumpOrReturnTopExpr(pat) ||
        ContainsCallInExpr(pat)) {
      return false;
    }
    const RtlExpr& dst = pat.SetDest();
    const RtlExpr& src = pat.SetSrc();
    if (!dst.IsHardReg() || dst.IsArgPointerReg() || !src.IsHardReg() || src.IsArgPointerReg() ||
        dst.RegNo() == src.RegNo()) {
      return false;
    }
    const int nspan = std::max(1, MipsHardRegNregs(dst.RegNo(), dst.mode, gp64, fp64));
    return span_overlaps(dst.RegNo(), nspan, dreg, dspan);
  };
  auto reads_exact_base_reg = [&](const RtlExpr& pat, int dreg) -> bool {
    bool found = false;
    auto walk = [&](auto& self, const RtlExpr& e) -> void {
      if (found || e.op == RtlOp::kClobber) return;
      if (e.IsHardReg() && !e.IsArgPointerReg()) {
        if (e.RegNo() == dreg) found = true;
        return;
      }
      for (const RtlExpr& ch : e.children) self(self, ch);
    };
    auto handle = [&](const RtlExpr& elem) {
      if (elem.op == RtlOp::kClobber) return;
      if (elem.IsSet() && elem.children.size() == 2) {
        if (elem.SetDest().op == RtlOp::kMem) walk(walk, elem.SetDest());
        walk(walk, elem.SetSrc());
        return;
      }
      walk(walk, elem);
    };
    if (pat.IsParallel()) {
      for (const RtlExpr& ch : pat.children) handle(ch);
    } else {
      handle(pat);
    }
    return found;
  };
  auto annulled_slot_reads_reg = [&](size_t blk_i, int dreg) -> bool {
    const auto& insns = out.rpo_blocks[blk_i].instructions;
    if (insns.empty()) return false;
    auto last = ParsePatternAndNotes(insns.back());
    if (!last.ok() || last->pattern.op != RtlOp::kSequence || last->pattern.children.size() != 2 ||
        !last->pattern.children[1].flags.in_struct) {
      return false;
    }
    auto slot = RtlPatternAndNotes::FromSequenceSubInsn(last->pattern.children[1]);
    if (!slot.ok()) return false;
    absl::btree_set<int> sreads, swrites;
    collect_read_write_regs(slot->pattern, &sreads, &swrites);
    return sreads.contains(dreg);
  };

  // Mirrors `jump.c:453`: `remove_death` scans backward across basic blocks
  // until the first `CODE_LABEL` (or jump-table barrier).
  size_t pred_start = b;
  while (pred_start > 0 && !out.rpo_blocks[pred_start].has_label &&
         out.rpo_blocks[pred_start - 1].addr_vec_targets.empty()) {
    --pred_start;
  }
  size_t ft_end = fallthrough_b;
  while (ft_end + 1 < out.rpo_blocks.size() && !out.rpo_blocks[ft_end + 1].has_label &&
         out.rpo_blocks[ft_end].addr_vec_targets.empty()) {
    ++ft_end;
  }

  const std::vector<NativeStep> ft_steps = collect_native_steps_range(fallthrough_b, ft_end);
  const std::vector<NativeStep> pred_steps = collect_native_steps_range(pred_start, b);
  if (ft_steps.empty() || pred_steps.empty()) return false;

  std::optional<HardRegDataflowResult> df_opt;

  for (size_t fi = 0; fi < ft_steps.size(); ++fi) {
    const RtlExpr& pat = ft_steps[fi].pn.pattern;
    if (!pat.IsSet() || pat.children.size() != 2 || IsAnyJumpOrReturnTopExpr(pat) ||
        ContainsCallInExpr(pat)) {
      continue;
    }
    const RtlExpr& dst = pat.SetDest();
    const RtlExpr& src = pat.SetSrc();
    if (!dst.IsHardReg() || dst.IsArgPointerReg() || !src.IsHardReg() || src.IsArgPointerReg()) {
      continue;
    }
    const int dreg = dst.RegNo();
    const int sreg = src.RegNo();
    // Mirrors `flow.c:2427-2446`: `$sp`, fixed `$fp` (`frame_pointer_needed`),
    // `$gp`, `$ra`, `$k0`/`$k1`, `$zero`, and pseudo-fixed regs do not receive
    // normal `REG_DEAD` notes.
    if (dreg == sreg || dreg <= 0 || dreg == 26 || dreg == 27 || dreg == 28 || dreg == 29 ||
        dreg == 31 || (dreg == 30 && out.sideband.frame_pointer_needed) || dreg >= 66) {
      continue;
    }
    const int dspan = std::max(1, MipsHardRegNregs(dreg, dst.mode, gp64, fp64));

    bool stopped_in_ft = false;
    for (size_t k = fi; k > 0; --k) {
      if (has_reg_dead_covering_base(ft_steps[k - 1].pn, dreg)) {
        stopped_in_ft = true;
        break;
      }
    }
    if (stopped_in_ft) continue;

    size_t cur_pb = pred_steps.back().block_idx;
    bool overwritten_after = false;
    bool read_after = false;
    bool intra_run_move_to_dreg = false;
    for (size_t bi = pred_steps.size(); bi > 0; --bi) {
      const size_t idx = bi - 1;
      const size_t pb = pred_steps[idx].block_idx;
      if (pb != cur_pb) {
        cur_pb = pb;
        overwritten_after = false;
        read_after = false;
      }
      const RtlPatternAndNotes& step = pred_steps[idx].pn;
      if (has_reg_dead_covering_base(step, dreg)) {
        break;
      }
      if (is_reg_to_reg_move_to(step.pattern, dreg, dspan)) {
        intra_run_move_to_dreg = true;
      }
      absl::btree_set<int> reads;
      absl::btree_set<int> writes;
      collect_read_write_regs(step.pattern, &reads, &writes);
      if (ContainsCallInExpr(step.pattern)) {
        if (step.has_explicit_call_fusage) {
          for (const RtlExpr& fu : step.call_fusage) {
            collect_read_write_regs(fu, &reads, &writes);
          }
        } else if ((dreg >= 4 && dreg <= 7) || (dreg >= 44 && dreg <= 47)) {
          reads.insert(dreg);
        }
      }
      const bool reads_base = reads.contains(dreg);
      const bool writes_base = writes.contains(dreg);
      const bool is_real_non_ctrl =
          !ContainsCallInExpr(step.pattern) && !IsAnyJumpOrReturnTopExpr(step.pattern) &&
          step.pattern.op != RtlOp::kUse && step.pattern.op != RtlOp::kClobber &&
          step.pattern.op != RtlOp::kNote;
      if (is_real_non_ctrl && reads_base && !writes_base && !read_after &&
          !intra_run_move_to_dreg) {
        bool dead_at_pb_exit = false;
        if (!overwritten_after && !pred_steps[idx].from_delay_slot &&
            !out.rpo_blocks[pb].successors.empty() && reads_exact_base_reg(step.pattern, dreg)) {
          if (!df_opt.has_value()) {
            df_opt =
                RunHardRegDataflow(out, &profile,
                                   /*dbr_post_simple_markers=*/(out.pass == RtlPassKind::kDbr));
          }
          dead_at_pb_exit = pb < df_opt->live_out.size() &&
                            (df_opt->live_out[pb] & (HardRegMask{1} << dreg)) == 0 &&
                            !annulled_slot_reads_reg(pb, dreg);
        }
        if (overwritten_after || dead_at_pb_exit) {
          bool found_def_in_pb = false;
          bool defined_by_reload_spill = false;
          for (size_t prev = idx; prev > 0 && pred_steps[prev - 1].block_idx == pb; --prev) {
            const RtlPatternAndNotes& pstep = pred_steps[prev - 1].pn;
            if (ContainsCallInExpr(pstep.pattern) || IsAnyJumpOrReturnTopExpr(pstep.pattern)) {
              break;
            }
            absl::btree_set<int> preads, pwrites;
            collect_read_write_regs(pstep.pattern, &preads, &pwrites);
            if (pwrites.contains(dreg)) {
              found_def_in_pb = true;
              if (is_reload_spill_def(pred_steps, prev - 1, dreg)) {
                defined_by_reload_spill = true;
              }
              break;
            }
          }
          if (!defined_by_reload_spill && (overwritten_after || found_def_in_pb)) {
            return true;
          }
        }
      }
      if (writes_base && !reads_base && !is_reload_spill_def(pred_steps, idx, dreg)) {
        overwritten_after = true;
        read_after = false;
      } else if (reads_base) {
        read_after = true;
      }
    }
  }
  return false;
}

// Mirrors `reorg.c:3788-3819` (`relax_delay_slots` bare conditional branch
// inverted around a bare unconditional jump, where `reorg.c:3815-3816` deleted
// `target_label` when `--LABEL_NUSES (target_label) == 0`).
void RestoreBareInvertedCondJumpAroundUncondJump(
    RtlControlFlowGraph* out, const CompilationProfile& profile, bool cfg_has_any_sequence,
    bool input_is_unpacked_jump2, std::vector<bool>* must_stay_unlabeled, BlockProvenance* prov) {
  bool gp64 = false;
  bool fp64 = false;
  DetectMipsRegisterWidthFlags(*out, &profile, &gp64, &fp64);
  const MipsDelaySlotOptions branch_opts =
      MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kBranch);
  const MipsDelaySlotOptions jump_opts =
      MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kJump);

  auto preds = BuildPredecessors(*out);
  size_t b = 0;
  while (b + 1 < out->rpo_blocks.size()) {
    auto& blk = out->rpo_blocks[b];
    if (blk.instructions.empty() || blk.successors.size() != 2) {
      ++b;
      continue;
    }
    const size_t fallthrough_b = b + 1;
    const size_t target_b =
        (blk.successors[0] == fallthrough_b) ? blk.successors[1] : blk.successors[0];
    if (target_b == fallthrough_b || target_b >= out->rpo_blocks.size()) {
      ++b;
      continue;
    }
    // `reorg.c:3815-3816`: deleting `target_label` leaves `fallthrough_b`
    // unlabeled with `b` as its sole predecessor.
    if (out->rpo_blocks[fallthrough_b].has_label || preds[fallthrough_b].size() != 1 ||
        preds[fallthrough_b][0] != b) {
      ++b;
      continue;
    }
    auto last_parsed = ParsePatternAndNotes(blk.instructions.back());
    if (!last_parsed.ok() || !IsCondJumpExpr(last_parsed->pattern)) {
      ++b;
      continue;
    }
    const std::optional<RtlExpr> ft_first_active =
        FirstRealActiveInsn(out->rpo_blocks[fallthrough_b]);
    auto is_bare_or_seq_uncond_jump = [](const RtlExpr& expr) -> bool {
      if (IsSimpleUncondJumpExpr(expr)) {
        return true;
      }
      if (expr.op == RtlOp::kSequence && !expr.children.empty()) {
        auto head = RtlPatternAndNotes::FromSequenceSubInsn(expr.children[0]);
        return head.ok() && IsSimpleUncondJumpExpr(head->pattern);
      }
      return false;
    };
    if (!ft_first_active.has_value() || is_bare_or_seq_uncond_jump(*ft_first_active)) {
      ++b;
      continue;
    }
    RtlPatternAndNotes inverted_branch = *last_parsed;
    if (!TryInvertCondJumpExpr(&inverted_branch.pattern)) {
      ++b;
      continue;
    }

    // Full-stage `reorg_model` feasibility witness: in a delay-slot-scheduled
    // CFG (`cfg_has_any_sequence`), neither `b` nor the restored bare
    // trampoline `j target_b` could have been filled by
    // `fill_simple_delay_slots` (`reorg.c:2901-2955`) or
    // `fill_eager_delay_slots` (`reorg.c:3632-3742, 3674-3697`) /
    // `fill_slots_from_thread` (`reorg.c:3258-3620`).
    const bool full_stage_witness =
        cfg_has_any_sequence &&
        !HasBackwardSimpleDelaySlotCandidate(blk, inverted_branch.pattern, branch_opts) &&
        !CanThreadSupplyDelaySlot(*out, preds, target_b, b, jump_opts) &&
        !CanThreadSupplyDelaySlot(*out, preds, fallthrough_b, b, branch_opts,
                                  /*allow_annul_false=*/true);
    // Standalone `relax_delay_slots` witness for bare `SEQUENCE`-free `.12.dbr`
    // CFGs whose fallthrough exits via `(return)` (never emitted at `-O0`, and
    // skipped once pass 1 has already unpacked the CFG to `.11.jump2`).
    const bool standalone_bare_witness = !cfg_has_any_sequence && !input_is_unpacked_jump2 &&
                                         target_b > b &&
                                         out->rpo_blocks[fallthrough_b].successors.empty() &&
                                         BlockEndsWithReturnInsn(out->rpo_blocks[fallthrough_b]);
    // `reorg.c:2545-2628`: `mark_target_live_regs` walks forward from the
    // enclosing basic-block start (`b == 0 ? get_insns() : basic_block_head[b]`),
    // carrying registers stored in `b` across an unlabeled `fallthrough_b` into
    // `fallthrough_b + 1`. If `fallthrough_b` ends in an annulled `insn/s`
    // branch whose slot writes a register defined in `b`, untouched earlier in
    // `fallthrough_b`, and not statically live at `fallthrough_b + 1`, then
    // `fallthrough_b` could not have had a `CODE_LABEL` before `relax_delay_slots`.
    bool ft_annul_depends_on_unlabeled_b_def = false;
    if (!out->rpo_blocks[fallthrough_b].instructions.empty() &&
        fallthrough_b + 1 < out->rpo_blocks.size()) {
      auto ft_last = ParsePatternAndNotes(out->rpo_blocks[fallthrough_b].instructions.back());
      if (ft_last.ok() && ft_last->pattern.op == RtlOp::kSequence &&
          ft_last->pattern.children.size() == 2 &&
          ft_last->pattern.children[0].op == RtlOp::kJumpInsn &&
          ft_last->pattern.children[0].flags.unchanging &&
          ft_last->pattern.children[1].flags.in_struct) {
        auto ft_slot = RtlPatternAndNotes::FromSequenceSubInsn(ft_last->pattern.children[1]);
        if (ft_slot.ok()) {
          const int slot_dst = GetSingleSetDestRegNo(ft_slot->pattern);
          if (slot_dst > 0 &&
              !IsAnyDefinedHardRegLiveAtBlockEntry(*out, ft_slot->pattern, fallthrough_b + 1)) {
            bool b_defines_slot_dst = false;
            for (size_t bi = 0; bi + 1 < blk.instructions.size(); ++bi) {
              auto bp = ParsePatternAndNotes(blk.instructions[bi]);
              if (bp.ok() && ExprSetsOrClobbersReg(bp->pattern, slot_dst)) {
                b_defines_slot_dst = true;
                break;
              }
            }
            bool ft_defines_slot_dst = false;
            for (size_t fi = 0; fi + 1 < out->rpo_blocks[fallthrough_b].instructions.size(); ++fi) {
              auto fp = ParsePatternAndNotes(out->rpo_blocks[fallthrough_b].instructions[fi]);
              if (fp.ok() && ExprSetsOrClobbersReg(fp->pattern, slot_dst)) {
                ft_defines_slot_dst = true;
                break;
              }
            }
            if (b_defines_slot_dst && !ft_defines_slot_dst) {
              ft_annul_depends_on_unlabeled_b_def = true;
            }
          }
        }
      }
    }
    const bool ft_must_stay_unlabeled =
        (must_stay_unlabeled != nullptr && fallthrough_b < must_stay_unlabeled->size() &&
         (*must_stay_unlabeled)[fallthrough_b]) ||
        FallthroughMoveConsumedPredRegDead(*out, profile, b, fallthrough_b, gp64, fp64);
    if (ft_annul_depends_on_unlabeled_b_def || ft_must_stay_unlabeled ||
        (!full_stage_witness && !standalone_bare_witness)) {
      ++b;
      continue;
    }

    blk.instructions.back() = inverted_branch.ToGccPrintRtlString();
    out->rpo_blocks[fallthrough_b].has_label = true;
    out->rpo_blocks[target_b].has_label = true;

    RtlBasicBlock tramp_blk;
    tramp_blk.id = static_cast<uint32_t>(b + 1);
    tramp_blk.has_label = false;
    tramp_blk.instructions = {
        RtlExpr::MakeSet(RtlExpr::MakePc(),
                         RtlExpr::MakeSymbolicLabelRef(CanonicalLabelTokenForBlock(*out, target_b)))
            .ToGccPrintRtlString()};
    const size_t shifted_target_b = (target_b >= b + 1) ? (target_b + 1) : target_b;
    tramp_blk.successors = {shifted_target_b};
    InsertBlockAt(out, b + 1, std::move(tramp_blk), prov, (*prov)[b]);
    if (must_stay_unlabeled != nullptr && b + 1 <= must_stay_unlabeled->size()) {
      must_stay_unlabeled->insert(must_stay_unlabeled->begin() + static_cast<ptrdiff_t>(b + 1),
                                  false);
    }
    out->rpo_blocks[b].successors = {b + 2, b + 1};
    preds = BuildPredecessors(*out);
    b += 2;
  }
}

// Mirrors `reorg.c:2018-2141` (`redundant_insn(cand_pat, seq_insn, 0)`):
// returns true when `cand_pat` is self-consistent, neither `jump_pat` nor
// `slot_pat` clobbers its referenced/set resources, and scanning backward from
// `b`'s trailing `SEQUENCE` (crossing unlabeled single-fallthrough blocks up to
// a `CODE_LABEL` or barrier per `reorg.c:2064-2066`) finds an identical
// instruction before any conflicting write, call, or volatile/asm barrier.
bool IsRedundantInsnEarlierInBlock(const RtlControlFlowGraph& out,
                                   const std::vector<std::vector<size_t>>& preds, size_t b,
                                   const RtlExpr& cand_pat, const RtlExpr& jump_pat,
                                   const RtlExpr& slot_pat, bool gp64, bool fp64,
                                   std::vector<size_t>* traversed_unlabeled_blocks = nullptr,
                                   bool* out_unused_along_single_exit = nullptr) {
  if (out_unused_along_single_exit != nullptr) {
    *out_unused_along_single_exit = false;
  }
  if (cand_pat.op == RtlOp::kSequence || cand_pat.op == RtlOp::kNote ||
      cand_pat.op == RtlOp::kUse || cand_pat.op == RtlOp::kClobber ||
      IsAnyJumpOrReturnTopExpr(cand_pat) || ContainsCallInExpr(cand_pat) ||
      ExprHasVolatileOrAsm(cand_pat)) {
    return false;
  }
  constexpr size_t kNumHardRegs = 68;
  using RegBits = std::bitset<kNumHardRegs>;
  auto mark_reg_span = [&](RegBits* bits, int regno, RtlMachineMode mode) {
    if (regno < 0 || regno >= static_cast<int>(kNumHardRegs)) return;
    const int nregs = std::max(1, MipsHardRegNregs(regno, mode, gp64, fp64));
    for (int k = 0; k < nregs && regno + k < static_cast<int>(kNumHardRegs); ++k) {
      bits->set(static_cast<size_t>(regno + k));
    }
  };
  auto collect_set_regs = [&](const RtlExpr& expr) {
    RegBits set_bits;
    expr.Visit([&](const RtlExpr& node) {
      if ((!node.IsSet() && node.op != RtlOp::kClobber) || node.children.empty()) return;
      const RtlExpr& dst = node.children[0];
      if (dst.IsHardReg() && !dst.IsArgPointerReg()) {
        mark_reg_span(&set_bits, dst.RegNo(), dst.mode);
      } else if (dst.IsSubreg() && !dst.children.empty() && dst.children[0].IsHardReg() &&
                 !dst.children[0].IsArgPointerReg()) {
        mark_reg_span(&set_bits, dst.children[0].RegNo() + static_cast<int>(dst.int_val), dst.mode);
      }
    });
    return set_bits;
  };
  auto collect_read_resources = [&](const RtlExpr& expr, RegBits* read_bits, bool* reads_mem) {
    auto walk = [&](const auto& self, const RtlExpr& e, bool in_set_dst) -> void {
      if (e.op == RtlOp::kClobber) return;
      if (e.IsSet() && e.children.size() >= 2) {
        if (!e.SetDest().IsReg()) self(self, e.SetDest(), /*in_set_dst=*/true);
        self(self, e.SetSrc(), /*in_set_dst=*/false);
        return;
      }
      if (e.op == RtlOp::kMem) {
        if (!in_set_dst) *reads_mem = true;
        for (const RtlExpr& ch : e.children) self(self, ch, /*in_set_dst=*/false);
        return;
      }
      if (e.IsSubreg() && !e.children.empty() && e.children[0].IsHardReg() &&
          !e.children[0].IsArgPointerReg()) {
        if (!in_set_dst) {
          mark_reg_span(read_bits, e.children[0].RegNo() + static_cast<int>(e.int_val), e.mode);
        }
        return;
      }
      if (!in_set_dst && e.IsHardReg() && !e.IsArgPointerReg()) {
        mark_reg_span(read_bits, e.RegNo(), e.mode);
        return;
      }
      for (const RtlExpr& ch : e.children) self(self, ch, in_set_dst);
    };
    walk(walk, expr, /*in_set_dst=*/false);
  };

  const RegBits cand_set = collect_set_regs(cand_pat);
  RegBits cand_read;
  bool cand_reads_mem = false;
  collect_read_resources(cand_pat, &cand_read, &cand_reads_mem);
  const bool cand_sets_mem = ExprWritesMem(cand_pat);
  if ((cand_set & cand_read).any() || (cand_sets_mem && cand_reads_mem)) {
    return false;
  }
  const RegBits cand_all_regs = cand_set | cand_read;
  const bool cand_any_mem = cand_sets_mem || cand_reads_mem;

  auto clobbers_cand = [&](const RtlExpr& e) -> bool {
    if (ContainsCallInExpr(e) || ExprHasVolatileOrAsm(e)) return true;
    if (cand_any_mem && ExprWritesMem(e)) return true;
    return (collect_set_regs(e) & cand_all_regs).any();
  };
  if (clobbers_cand(jump_pat) || clobbers_cand(slot_pat)) {
    return false;
  }
  auto expr_reads_cand_set = [&](const RtlExpr& e) -> bool {
    RegBits rbits;
    bool rmem = false;
    collect_read_resources(e, &rbits, &rmem);
    return (rbits & cand_set).any();
  };
  bool saw_cand_set_read = expr_reads_cand_set(jump_pat) || expr_reads_cand_set(slot_pat);
  bool saw_side_exit = (out.rpo_blocks[b].successors.size() != 1);

  size_t cur_b = b;
  size_t limit = out.rpo_blocks[b].instructions.size() - 1;
  while (true) {
    const auto& cur_blk = out.rpo_blocks[cur_b];
    for (size_t i = limit; i > 0;) {
      --i;
      auto prev_p = ParsePatternAndNotes(cur_blk.instructions[i]);
      if (!prev_p.ok()) return false;
      const RtlExpr& pat = prev_p->pattern;
      if (pat.op == RtlOp::kNote || pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber) {
        continue;
      }
      if (pat.op == RtlOp::kSequence) {
        if (pat.children.empty() || pat.children[0].op == RtlOp::kCallInsn) return false;
        const bool head_annulled = pat.children[0].flags.unchanging;
        for (size_t si = pat.children.size() - 1; si > 0; --si) {
          if (head_annulled && pat.children[si].flags.in_struct) continue;
          auto sp = RtlPatternAndNotes::FromSequenceSubInsn(pat.children[si]);
          if (!sp.ok()) return false;
          if (sp->pattern == cand_pat && !pat.children[si].flags.in_struct) {
            if (out_unused_along_single_exit != nullptr) {
              *out_unused_along_single_exit = (!saw_side_exit && !saw_cand_set_read);
            }
            return true;
          }
          if (clobbers_cand(sp->pattern)) return false;
          if (expr_reads_cand_set(sp->pattern)) saw_cand_set_read = true;
        }
        auto hp = RtlPatternAndNotes::FromSequenceSubInsn(pat.children[0]);
        if (!hp.ok() || clobbers_cand(hp->pattern)) return false;
        if (expr_reads_cand_set(hp->pattern)) saw_cand_set_read = true;
        continue;
      }
      if (pat == cand_pat) {
        if (out_unused_along_single_exit != nullptr) {
          *out_unused_along_single_exit = (!saw_side_exit && !saw_cand_set_read);
        }
        return true;
      }
      if (clobbers_cand(pat)) return false;
      if (expr_reads_cand_set(pat)) saw_cand_set_read = true;
    }
    if (cur_b == 0 || cur_blk.has_label || preds[cur_b].size() != 1 ||
        preds[cur_b][0] != cur_b - 1 || out.rpo_blocks[cur_b - 1].has_trailing_barrier) {
      break;
    }
    if (out.rpo_blocks[cur_b - 1].successors.size() != 1) {
      saw_side_exit = true;
    }
    if (traversed_unlabeled_blocks != nullptr) {
      traversed_unlabeled_blocks->push_back(cur_b);
    }
    cur_b = cur_b - 1;
    limit = out.rpo_blocks[cur_b].instructions.size();
  }
  return false;
}

void RedirectAndCoalesceRedundantTargetBlocks(bool gp64, bool fp64, RtlControlFlowGraph* out_ptr,
                                              BlockProvenance* prov) {
  RtlControlFlowGraph& out = *out_ptr;
  auto preds = BuildPredecessors(out);
  std::vector<size_t> redirected_targets;
  for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
    auto& blk = out.rpo_blocks[b];
    if (blk.instructions.empty() || (blk.successors.size() != 1 && blk.successors.size() != 2)) {
      continue;
    }
    const bool is_uncond = (blk.successors.size() == 1);
    const size_t target_b =
        is_uncond ? blk.successors[0]
                  : ((blk.successors[0] == b + 1) ? blk.successors[1] : blk.successors[0]);
    if (target_b == 0 || target_b >= out.rpo_blocks.size()) {
      continue;
    }
    auto last_parsed = ParsePatternAndNotes(blk.instructions.back());
    if (!last_parsed.ok() || last_parsed->pattern.op != RtlOp::kSequence ||
        last_parsed->pattern.children.size() != 2 ||
        last_parsed->pattern.children[0].op != RtlOp::kJumpInsn ||
        last_parsed->pattern.children[0].children.empty() ||
        last_parsed->pattern.children[1].children.empty() ||
        last_parsed->pattern.children[0].flags.unchanging) {
      continue;
    }
    auto jump_pn = RtlPatternAndNotes::FromSequenceSubInsn(last_parsed->pattern.children[0]);
    auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(last_parsed->pattern.children[1]);
    if (!jump_pn.ok() || !slot_pn.ok()) {
      continue;
    }
    if (is_uncond ? !IsSimpleUncondJumpExpr(jump_pn->pattern) : !IsCondJumpExpr(jump_pn->pattern)) {
      continue;
    }

    // Mirrors `reorg.c:2018-2141, 3873-3915` & `jump.c:2946-2967` (`condjump_p`
    // covers both conditional branches and simple unconditional jumps): when
    // `cand_b = target_b - 1` (either already labeled or orphaned by this
    // redirection, excluding unlabeled entry block `0`) falls through to
    // labeled `target_b` and contains a single active instruction redundant
    // with an earlier instruction reaching `b`'s `SEQUENCE`, re-vector `b`
    // back to `cand_b`.
    const size_t cand_b = target_b - 1;
    if (cand_b == b || (!is_uncond && cand_b == b + 1)) {
      continue;
    }
    auto& cand_blk = out.rpo_blocks[cand_b];
    if ((!cand_blk.has_label && (cand_b == 0 || !preds[cand_b].empty())) ||
        !out.rpo_blocks[target_b].has_label || cand_blk.has_trailing_barrier ||
        cand_blk.successors.size() != 1 || cand_blk.successors[0] != target_b ||
        cand_blk.instructions.empty()) {
      continue;
    }
    bool cand_only_leading_notes = true;
    for (size_t ci = 0; ci + 1 < cand_blk.instructions.size(); ++ci) {
      auto np = ParsePatternAndNotes(cand_blk.instructions[ci]);
      if (!np.ok() || np->pattern.op != RtlOp::kNote) {
        cand_only_leading_notes = false;
        break;
      }
    }
    if (!cand_only_leading_notes) {
      continue;
    }
    auto cand_parsed = ParsePatternAndNotes(cand_blk.instructions.back());
    if (!cand_parsed.ok() ||
        !IsRedundantInsnEarlierInBlock(out, preds, b, cand_parsed->pattern, jump_pn->pattern,
                                       slot_pn->pattern, gp64, fp64)) {
      continue;
    }
    for (size_t& succ : blk.successors) {
      if (succ == target_b) {
        succ = cand_b;
      }
    }
    cand_blk.has_label = true;
    redirected_targets.push_back(target_b);
    preds = BuildPredecessors(out);
  }

  // When re-vectoring every matching jump back to `cand_b = target_b - 1`
  // eliminates all jump edges into `target_b` (leaving only fallthrough from
  // `cand_b` and no jump-table entry), coalesce `target_b` back into `cand_b`
  // to invert the `CODE_LABEL` inserted by `reorg.c:3911` (`get_label_before`).
  if (redirected_targets.empty()) {
    return;
  }
  std::sort(redirected_targets.begin(), redirected_targets.end());
  redirected_targets.erase(std::unique(redirected_targets.begin(), redirected_targets.end()),
                           redirected_targets.end());
  const auto post_preds = BuildPredecessors(out);
  std::vector<bool> is_addr_vec_target(out.rpo_blocks.size(), false);
  for (const auto& blk : out.rpo_blocks) {
    for (size_t t : blk.addr_vec_targets) {
      if (t < is_addr_vec_target.size()) is_addr_vec_target[t] = true;
    }
  }
  for (auto it = redirected_targets.rbegin(); it != redirected_targets.rend(); ++it) {
    const size_t target_b = *it;
    if (target_b == 0 || target_b >= out.rpo_blocks.size() || is_addr_vec_target[target_b]) {
      continue;
    }
    const size_t cand_b = target_b - 1;
    auto& cand_blk = out.rpo_blocks[cand_b];
    auto& tgt_blk = out.rpo_blocks[target_b];
    if (post_preds[target_b].size() != 1 || post_preds[target_b][0] != cand_b ||
        cand_blk.has_trailing_barrier || cand_blk.successors.size() != 1 ||
        cand_blk.successors[0] != target_b) {
      continue;
    }
    const bool had_aligned_rtl = (cand_blk.rtl_insns.size() == cand_blk.instructions.size() &&
                                  tgt_blk.rtl_insns.size() == tgt_blk.instructions.size());
    cand_blk.instructions.insert(cand_blk.instructions.end(),
                                 std::make_move_iterator(tgt_blk.instructions.begin()),
                                 std::make_move_iterator(tgt_blk.instructions.end()));
    if (had_aligned_rtl) {
      cand_blk.rtl_insns.insert(cand_blk.rtl_insns.end(),
                                std::make_move_iterator(tgt_blk.rtl_insns.begin()),
                                std::make_move_iterator(tgt_blk.rtl_insns.end()));
    } else {
      cand_blk.SyncRtlInsnsFromInstructions();
    }
    cand_blk.successors = std::move(tgt_blk.successors);
    cand_blk.has_trailing_barrier = tgt_blk.has_trailing_barrier;
    cand_blk.addr_vec_targets = std::move(tgt_blk.addr_vec_targets);
    cand_blk.end_vram = tgt_blk.end_vram;
    out.rpo_blocks.erase(out.rpo_blocks.begin() + static_cast<ptrdiff_t>(target_b));
    if (prov != nullptr && target_b < prov->size() && cand_b < prov->size()) {
      (*prov)[cand_b].insert((*prov)[target_b].begin(), (*prov)[target_b].end());
      prov->erase(prov->begin() + static_cast<ptrdiff_t>(target_b));
    }
    for (size_t rb = 0; rb < out.rpo_blocks.size(); ++rb) {
      out.rpo_blocks[rb].id = static_cast<uint32_t>(rb);
      for (size_t& s : out.rpo_blocks[rb].successors) {
        if (s > target_b) --s;
      }
      for (size_t& t : out.rpo_blocks[rb].addr_vec_targets) {
        if (t > target_b) --t;
      }
    }
  }
}

// Mirrors `reload1.c:2362-2371, 2928-2934` + `reorg.c:3903-3915`: when
// `RestoreRedundantSkippedTargetSuffix` moves `(use (mem [sp+uoff]))` +
// `(set (reg hr) (mem [sp+loff]))` spill-reload loads back to the head of
// `target_b`, strip any Stage-0 dataflow-synthesized `(REG_DEAD hr)` on the
// consumer in `target_b` (or upgrade it to `(REG_DEAD use_mem)` if the spill
// slot dies at that consumer).
void NormalizeRetractedSpillLoadDeadNotes(RtlControlFlowGraph* out_ptr, size_t target_b,
                                          size_t prefix_start, size_t prefix_end, bool gp64,
                                          bool fp64) {
  RtlControlFlowGraph& out = *out_ptr;
  auto& tgt_blk = out.rpo_blocks[target_b];
  const bool fp_needed = out.sideband.frame_pointer_needed;
  auto extract_stack_range = [&](const RtlExpr& mem, int64_t* out_off, int64_t* out_sz) -> bool {
    if (mem.op != RtlOp::kMem || mem.children.size() != 1) return false;
    const int64_t sz = MipsModeByteSize(mem.mode);
    if (sz <= 0) return false;
    const RtlExpr& addr = mem.children[0];
    if (addr.IsHardReg()) {
      if (addr.RegNo() == 29 || (fp_needed && addr.RegNo() == 30)) {
        *out_off = 0;
        *out_sz = sz;
        return true;
      }
      return false;
    }
    if (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].IsHardReg() &&
        addr.children[1].IsConstInt()) {
      const int base = addr.children[0].RegNo();
      if (base == 29 || (fp_needed && base == 30)) {
        *out_off = addr.children[1].int_val;
        *out_sz = sz;
        return true;
      }
    }
    return false;
  };
  struct RetractedUseMem {
    int64_t off = 0;
    int64_t sz = 0;
    RtlExpr mem;
  };
  struct RetractedLoad {
    int hr = -1;
    RtlMachineMode mode = RtlMachineMode::kSi;
    const RetractedUseMem* use_info = nullptr;
  };
  std::vector<RetractedUseMem> retracted_uses;
  std::vector<RetractedLoad> retracted_loads;
  for (size_t i = prefix_start; i < prefix_end && i < tgt_blk.instructions.size(); ++i) {
    auto pn = ParsePatternAndNotes(tgt_blk.instructions[i]);
    if (!pn.ok()) continue;
    int64_t off = 0, sz = 0;
    if (pn->pattern.op == RtlOp::kUse && pn->pattern.children.size() == 1 &&
        extract_stack_range(pn->pattern.children[0], &off, &sz)) {
      retracted_uses.push_back({off, sz, pn->pattern.children[0]});
    }
  }
  if (retracted_uses.empty()) return;
  for (size_t i = prefix_start; i < prefix_end && i < tgt_blk.instructions.size(); ++i) {
    auto pn = ParsePatternAndNotes(tgt_blk.instructions[i]);
    if (!pn.ok() || !pn->pattern.IsSet() || !pn->pattern.SetDest().IsHardReg()) continue;
    int64_t loff = 0, lsz = 0;
    if (!extract_stack_range(pn->pattern.SetSrc(), &loff, &lsz)) continue;
    for (const RetractedUseMem& u : retracted_uses) {
      if (loff >= u.off && loff + lsz <= u.off + u.sz) {
        retracted_loads.push_back(RetractedLoad{.hr = pn->pattern.SetDest().RegNo(),
                                                .mode = pn->pattern.SetDest().mode,
                                                .use_info = &u});
        break;
      }
    }
  }
  if (retracted_loads.empty()) return;

  auto slot_read_after = [&](size_t consumer_idx, int64_t uoff, int64_t usz) -> bool {
    auto mem_overlaps_slot = [&](const RtlExpr& m) {
      int64_t mo = 0, ms = 0;
      return extract_stack_range(m, &mo, &ms) && mo < uoff + usz && uoff < mo + ms;
    };
    auto insn_reads_or_writes = [&](const RtlExpr& pat, bool* reads, bool* full_writes) {
      *reads = false;
      *full_writes = false;
      if (pat.op == RtlOp::kUse || pat.op == RtlOp::kNote || pat.op == RtlOp::kClobber) return;
      auto inspect = [&](const RtlExpr& p) {
        if (p.IsSet() && p.children.size() == 2) {
          p.SetSrc().Visit([&](const RtlExpr& n) {
            if (n.op == RtlOp::kMem && mem_overlaps_slot(n)) *reads = true;
          });
          int64_t wo = 0, ws = 0;
          if (extract_stack_range(p.SetDest(), &wo, &ws) && wo == uoff && ws == usz) {
            *full_writes = true;
          }
          return;
        }
        p.Visit([&](const RtlExpr& n) {
          if (n.op == RtlOp::kMem && mem_overlaps_slot(n)) *reads = true;
        });
      };
      if (pat.op == RtlOp::kSequence) {
        for (const RtlExpr& sub : pat.children) {
          if (auto sp = RtlPatternAndNotes::FromSequenceSubInsn(sub); sp.ok()) inspect(sp->pattern);
        }
      } else {
        inspect(pat);
      }
    };
    for (size_t k = consumer_idx + 1; k < tgt_blk.instructions.size(); ++k) {
      auto kp = ParsePatternAndNotes(tgt_blk.instructions[k]);
      if (!kp.ok()) continue;
      bool r = false, w = false;
      insn_reads_or_writes(kp->pattern, &r, &w);
      if (r) return true;
      if (w) return false;
    }
    const size_t nb = out.rpo_blocks.size();
    std::vector<bool> visited(nb, false);
    std::vector<size_t> worklist;
    for (size_t succ : tgt_blk.successors) {
      if (succ < nb && !visited[succ]) {
        visited[succ] = true;
        worklist.push_back(succ);
      }
    }
    for (size_t wi = 0; wi < worklist.size(); ++wi) {
      const auto& blk = out.rpo_blocks[worklist[wi]];
      bool killed = false;
      for (const std::string& raw : blk.instructions) {
        auto kp = ParsePatternAndNotes(raw);
        if (!kp.ok()) continue;
        bool r = false, w = false;
        insn_reads_or_writes(kp->pattern, &r, &w);
        if (r) return true;
        if (w) {
          killed = true;
          break;
        }
      }
      if (!killed) {
        for (size_t succ : blk.successors) {
          if (succ < nb && !visited[succ]) {
            visited[succ] = true;
            worklist.push_back(succ);
          }
        }
        for (size_t succ : blk.addr_vec_targets) {
          if (succ < nb && !visited[succ]) {
            visited[succ] = true;
            worklist.push_back(succ);
          }
        }
      }
    }
    return false;
  };

  bool any_changed = false;
  for (const RetractedLoad& entry : retracted_loads) {
    const int hr = entry.hr;
    const RetractedUseMem* use_info = entry.use_info;
    const int hr_nw = std::max(1, MipsHardRegNregs(hr, entry.mode, gp64, fp64));
    auto pat_overwrites_hr = [&](const RtlExpr& p) -> bool {
      bool overwrites = false;
      p.Visit([&](const RtlExpr& n) {
        if (overwrites || (n.op != RtlOp::kSet && n.op != RtlOp::kClobber) || n.children.empty()) {
          return;
        }
        const RtlExpr& dst = n.children[0];
        int dr = -1;
        int dnw = 0;
        if (dst.IsHardReg()) {
          dr = dst.RegNo();
          dnw = std::max(1, MipsHardRegNregs(dr, dst.mode, gp64, fp64));
        } else if (dst.IsSubreg() && !dst.children.empty() && dst.children[0].IsHardReg()) {
          dr = dst.children[0].RegNo() + static_cast<int>(dst.int_val);
          dnw = std::max(1, MipsHardRegNregs(dr, dst.mode, gp64, fp64));
        }
        if (dr >= 0 && dr < hr + hr_nw && hr < dr + dnw) {
          overwrites = true;
        }
      });
      return overwrites;
    };
    for (size_t k = prefix_end; k < tgt_blk.instructions.size(); ++k) {
      auto kp = ParsePatternAndNotes(tgt_blk.instructions[k]);
      if (!kp.ok() || kp->pattern.op == RtlOp::kNote || kp->pattern.op == RtlOp::kUse) continue;
      auto strip_or_upgrade = [&](std::vector<RtlRegNote>* notes) -> bool {
        for (size_t ni = 0; ni < notes->size(); ++ni) {
          if ((*notes)[ni].kind == RtlMachineMode::kRegDead && (*notes)[ni].datum.IsHardReg() &&
              (*notes)[ni].datum.RegNo() == hr) {
            if (slot_read_after(k, use_info->off, use_info->sz)) {
              notes->erase(notes->begin() + static_cast<ptrdiff_t>(ni));
            } else {
              bool already_has_mem_dead = false;
              for (size_t oj = 0; oj < notes->size(); ++oj) {
                if (oj != ni && (*notes)[oj].kind == RtlMachineMode::kRegDead &&
                    (*notes)[oj].datum == use_info->mem) {
                  already_has_mem_dead = true;
                  break;
                }
              }
              if (already_has_mem_dead) {
                notes->erase(notes->begin() + static_cast<ptrdiff_t>(ni));
              } else {
                (*notes)[ni].datum = use_info->mem;
              }
            }
            return true;
          }
        }
        return false;
      };
      if (kp->pattern.op == RtlOp::kSequence && !kp->pattern.children.empty()) {
        std::vector<size_t> order;
        if (kp->pattern.children.size() == 2 && kp->pattern.children[0].op == RtlOp::kCallInsn) {
          order = {1, 0};
        } else {
          for (size_t ci = 0; ci < kp->pattern.children.size(); ++ci) order.push_back(ci);
        }
        bool seq_changed = false;
        for (size_t ci : order) {
          auto spn = RtlPatternAndNotes::FromSequenceSubInsn(kp->pattern.children[ci]);
          if (!spn.ok()) continue;
          if (strip_or_upgrade(&spn->reg_notes)) {
            const RtlExpr& wrap = kp->pattern.children[ci];
            kp->pattern.children[ci] = RtlExpr::MakeInsnWrapper(wrap.op, wrap.flags, *spn);
            seq_changed = true;
            break;
          }
          if (ContainsCallInExpr(spn->pattern) || pat_overwrites_hr(spn->pattern)) {
            break;
          }
        }
        if (seq_changed) {
          tgt_blk.instructions[k] = kp->ToGccPrintRtlString();
          any_changed = true;
        }
        break;
      }
      if (strip_or_upgrade(&kp->reg_notes)) {
        tgt_blk.instructions[k] = kp->ToGccPrintRtlString();
        any_changed = true;
        break;
      }
      if (ContainsCallInExpr(kp->pattern) || pat_overwrites_hr(kp->pattern)) break;
    }
  }
  if (any_changed) {
    tgt_blk.SyncRtlInsnsFromInstructions();
  }
}

// Mirrors `reorg.c:3349-3370, 3594-3614, 3903-3915` (`fill_slots_from_thread`
// and `relax_delay_slots`): when every non-fallthrough jump predecessor `p` of
// labeled `target_b` skipped past a suffix of pure stack-load instructions
// `[split_idx..end)` at the tail of fallthrough predecessor `cand_b = target_b
// - 1` because each load was redundant with an earlier unclobbered load along
// `p`, move that suffix back to the head of `target_b`.
void RestoreRedundantSkippedTargetSuffix(bool gp64, bool fp64, RtlControlFlowGraph* out_ptr,
                                         std::vector<bool>* must_stay_unlabeled,
                                         BlockProvenance* prov) {
  RtlControlFlowGraph& out = *out_ptr;
  const size_t nb = out.rpo_blocks.size();
  if (must_stay_unlabeled != nullptr && must_stay_unlabeled->size() < nb) {
    must_stay_unlabeled->resize(nb, false);
  }
  const auto preds = BuildPredecessors(out);
  std::vector<bool> is_addr_vec_target(nb, false);
  for (const auto& blk : out.rpo_blocks) {
    for (size_t t : blk.addr_vec_targets) {
      if (t < nb) is_addr_vec_target[t] = true;
    }
  }
  constexpr size_t kNumHardRegs = 68;
  using RegBits = std::bitset<kNumHardRegs>;
  auto mark_reg_span = [&](RegBits* bits, int regno, RtlMachineMode mode) {
    if (regno < 0 || regno >= static_cast<int>(kNumHardRegs)) return;
    const int nregs = std::max(1, MipsHardRegNregs(regno, mode, gp64, fp64));
    for (int k = 0; k < nregs && regno + k < static_cast<int>(kNumHardRegs); ++k) {
      bits->set(static_cast<size_t>(regno + k));
    }
  };
  auto collect_set_regs = [&](const RtlExpr& expr) {
    RegBits set_bits;
    expr.Visit([&](const RtlExpr& node) {
      if ((!node.IsSet() && node.op != RtlOp::kClobber) || node.children.empty()) return;
      const RtlExpr& dst = node.children[0];
      if (dst.IsHardReg() && !dst.IsArgPointerReg()) {
        mark_reg_span(&set_bits, dst.RegNo(), dst.mode);
      } else if (dst.IsSubreg() && !dst.children.empty() && dst.children[0].IsHardReg() &&
                 !dst.children[0].IsArgPointerReg()) {
        mark_reg_span(&set_bits, dst.children[0].RegNo() + static_cast<int>(dst.int_val), dst.mode);
      }
    });
    return set_bits;
  };
  auto collect_read_regs = [&](const RtlExpr& expr) {
    RegBits read_bits;
    auto walk = [&](const auto& self, const RtlExpr& e, bool in_set_dst) -> void {
      if (e.op == RtlOp::kClobber) return;
      if (e.IsSet() && e.children.size() >= 2) {
        if (!e.SetDest().IsReg()) self(self, e.SetDest(), /*in_set_dst=*/true);
        self(self, e.SetSrc(), /*in_set_dst=*/false);
        return;
      }
      if (e.op == RtlOp::kMem) {
        for (const RtlExpr& ch : e.children) self(self, ch, /*in_set_dst=*/false);
        return;
      }
      if (e.IsSubreg() && !e.children.empty() && e.children[0].IsHardReg() &&
          !e.children[0].IsArgPointerReg()) {
        if (!in_set_dst) {
          mark_reg_span(&read_bits, e.children[0].RegNo() + static_cast<int>(e.int_val), e.mode);
        }
        return;
      }
      if (!in_set_dst && e.IsHardReg() && !e.IsArgPointerReg()) {
        mark_reg_span(&read_bits, e.RegNo(), e.mode);
        return;
      }
      for (const RtlExpr& ch : e.children) self(self, ch, in_set_dst);
    };
    walk(walk, expr, /*in_set_dst=*/false);
    return read_bits;
  };
  auto is_sp_fp_mem_load = [&](const RtlExpr& pat) -> bool {
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || pat.SetDest().IsArgPointerReg() ||
        pat.SetSrc().op != RtlOp::kMem || pat.SetSrc().children.size() != 1 || ExprWritesMem(pat) ||
        ExprHasVolatileOrAsm(pat) || ContainsCallInExpr(pat)) {
      return false;
    }
    const int dst = pat.SetDest().RegNo();
    if (dst <= 0) return false;
    RegBits dst_span;
    mark_reg_span(&dst_span, dst, pat.SetDest().mode);
    if ((dst_span & collect_read_regs(pat)).any()) return false;
    const RtlExpr& addr = pat.SetSrc().children[0];
    if (addr.IsHardReg()) {
      return addr.RegNo() == 29 || (out.sideband.frame_pointer_needed && addr.RegNo() == 30);
    }
    if (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].IsHardReg() &&
        addr.children[1].IsConstInt()) {
      const int base = addr.children[0].RegNo();
      return base == 29 || (out.sideband.frame_pointer_needed && base == 30);
    }
    return false;
  };
  auto block_reads_reg_before_def = [&](const RtlBasicBlock& blk, const RegBits& dst_span) -> bool {
    RegBits live = dst_span;
    for (const std::string& raw : blk.instructions) {
      auto tp = ParsePatternAndNotes(raw);
      if (!tp.ok()) return false;
      if (tp->pattern.op == RtlOp::kNote) continue;
      if (tp->pattern.op == RtlOp::kSequence) {
        for (const RtlExpr& sub : tp->pattern.children) {
          auto sp = RtlPatternAndNotes::FromSequenceSubInsn(sub);
          if (!sp.ok()) return false;
          if ((collect_read_regs(sp->pattern) & live).any()) return true;
          if (ContainsCallInExpr(sp->pattern)) return false;
          live &= ~collect_set_regs(sp->pattern);
          if (live.none()) return false;
        }
        continue;
      }
      if ((collect_read_regs(tp->pattern) & live).any()) return true;
      if (ContainsCallInExpr(tp->pattern)) return false;
      live &= ~collect_set_regs(tp->pattern);
      if (live.none()) return false;
    }
    return false;
  };

  for (size_t target_b = 1; target_b < nb; ++target_b) {
    auto& tgt_blk = out.rpo_blocks[target_b];
    const size_t cand_b = target_b - 1;
    auto& cand_blk = out.rpo_blocks[cand_b];
    if (!tgt_blk.has_label || is_addr_vec_target[target_b] || tgt_blk.instructions.empty() ||
        BlockStartsWithUseInsn(tgt_blk) || cand_blk.has_trailing_barrier ||
        cand_blk.successors.size() != 1 || cand_blk.successors[0] != target_b ||
        cand_blk.instructions.size() < 2) {
      continue;
    }
    struct JumpPredInfo {
      size_t blk_idx = 0;
      RtlExpr jump_pat;
      RtlExpr slot_pat;
    };
    std::vector<JumpPredInfo> jump_preds;
    bool all_preds_eligible = true;
    for (size_t p : preds[target_b]) {
      if (p == cand_b) continue;
      const auto& pblk = out.rpo_blocks[p];
      if (pblk.instructions.empty() ||
          (pblk.successors.size() != 1 && pblk.successors.size() != 2)) {
        all_preds_eligible = false;
        break;
      }
      const bool p_uncond = (pblk.successors.size() == 1);
      const size_t p_tgt =
          p_uncond ? pblk.successors[0]
                   : ((pblk.successors[0] == p + 1) ? pblk.successors[1] : pblk.successors[0]);
      if (p_tgt != target_b) {
        all_preds_eligible = false;
        break;
      }
      auto plast = ParsePatternAndNotes(pblk.instructions.back());
      if (!plast.ok()) {
        all_preds_eligible = false;
        break;
      }
      if (plast->pattern.op == RtlOp::kSequence) {
        if (plast->pattern.children.size() != 2 ||
            plast->pattern.children[0].op != RtlOp::kJumpInsn ||
            plast->pattern.children[0].flags.unchanging ||
            plast->pattern.children[1].flags.in_struct) {
          all_preds_eligible = false;
          break;
        }
        auto jpn = RtlPatternAndNotes::FromSequenceSubInsn(plast->pattern.children[0]);
        auto spn = RtlPatternAndNotes::FromSequenceSubInsn(plast->pattern.children[1]);
        if (!jpn.ok() || !spn.ok() ||
            (p_uncond ? !IsSimpleUncondJumpExpr(jpn->pattern) : !IsCondJumpExpr(jpn->pattern))) {
          all_preds_eligible = false;
          break;
        }
        jump_preds.push_back({p, jpn->pattern, spn->pattern});
      } else {
        if (p_uncond ? !IsSimpleUncondJumpExpr(plast->pattern) : !IsCondJumpExpr(plast->pattern)) {
          all_preds_eligible = false;
          break;
        }
        jump_preds.push_back({p, plast->pattern, RtlExpr::MakeConstInt(0)});
      }
    }
    if (!all_preds_eligible || jump_preds.empty()) continue;

    auto extract_sp_fp_mem_range = [&](const RtlExpr& mem, int64_t* out_off,
                                       int64_t* out_sz) -> bool {
      if (mem.op != RtlOp::kMem || mem.children.size() != 1) return false;
      const int64_t sz = MipsModeByteSize(mem.mode);
      if (sz <= 0) return false;
      const RtlExpr& addr = mem.children[0];
      if (addr.IsHardReg()) {
        if (addr.RegNo() == 29 || (out.sideband.frame_pointer_needed && addr.RegNo() == 30)) {
          *out_off = 0;
          *out_sz = sz;
          return true;
        }
        return false;
      }
      if (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].IsHardReg() &&
          addr.children[1].IsConstInt()) {
        const int base = addr.children[0].RegNo();
        if (base == 29 || (out.sideband.frame_pointer_needed && base == 30)) {
          *out_off = addr.children[1].int_val;
          *out_sz = sz;
          return true;
        }
      }
      return false;
    };

    size_t split_idx = cand_blk.instructions.size();
    RegBits moved_dst_regs;
    std::vector<std::pair<int64_t, int64_t>> moved_load_ranges;
    std::vector<size_t> suffix_traversed_unlabeled;
    // Mirrors `reorg.c:3790, 3903-3915` (`next_active_insn` / `relax_delay_slots`):
    // `next_active_insn` skips `reload1.c:2928-2934` `(use (mem [sp+off]))`
    // markers while scanning redundant target-head stack loads, so traverse past
    // intervening `(use (mem ...))` insns and carry matching leading `USE`s
    // back to `target_b` alongside the retracted loads.
    for (size_t idx = cand_blk.instructions.size(); idx > 1; --idx) {
      const size_t ci = idx - 1;
      auto cp = ParsePatternAndNotes(cand_blk.instructions[ci]);
      if (!cp.ok()) break;
      int64_t uoff = 0, usz = 0;
      if (cp->pattern.op == RtlOp::kUse && cp->pattern.children.size() == 1 &&
          extract_sp_fp_mem_range(cp->pattern.children[0], &uoff, &usz)) {
        continue;
      }
      if (!is_sp_fp_mem_load(cp->pattern)) break;
      RegBits dst_span;
      mark_reg_span(&dst_span, cp->pattern.SetDest().RegNo(), cp->pattern.SetDest().mode);
      // Reject if a later already-accepted suffix insn overwrites any word of `dst_span`.
      if ((moved_dst_regs & dst_span).any()) {
        break;
      }
      if (!block_reads_reg_before_def(tgt_blk, dst_span)) break;
      int64_t cand_loff = 0, cand_lsz = 0;
      const bool cand_is_stack_load =
          extract_sp_fp_mem_range(cp->pattern.SetSrc(), &cand_loff, &cand_lsz);
      bool redundant_on_all = true;
      std::vector<size_t> insn_traversed;
      for (const JumpPredInfo& jp : jump_preds) {
        // Mirrors `jump.c:2537-2584` (`do_cross_jump`) + `reorg.c:3349-3370,
        // 3901-3915`: if `jp`'s matching earlier stack load of `dst_span` has
        // zero active reads and zero side-exit branches before `jp`'s
        // unconditional jump to `target_b`, retracting `cp->pattern` into
        // `target_b` would leave a dead zero-use stack load in `jp` immediately
        // overwritten at `target_b` (a partial `do_cross_jump` tail, not a
        // skipped target head).
        bool unused_along_single_exit = false;
        if (!IsRedundantInsnEarlierInBlock(out, preds, jp.blk_idx, cp->pattern, jp.jump_pat,
                                           jp.slot_pat, gp64, fp64, &insn_traversed,
                                           &unused_along_single_exit) ||
            (cand_is_stack_load && unused_along_single_exit)) {
          redundant_on_all = false;
          break;
        }
      }
      if (!redundant_on_all) break;
      moved_dst_regs |= dst_span;
      int64_t loff = 0, lsz = 0;
      if (extract_sp_fp_mem_range(cp->pattern.SetSrc(), &loff, &lsz)) {
        moved_load_ranges.emplace_back(loff, lsz);
      }
      suffix_traversed_unlabeled.insert(suffix_traversed_unlabeled.end(), insn_traversed.begin(),
                                        insn_traversed.end());
      split_idx = ci;
    }
    if (split_idx >= cand_blk.instructions.size()) continue;
    // Pull any immediately preceding `(use (mem [sp+...]))` markers that cover
    // one of the retracted stack loads back into `target_b` as well.
    while (split_idx > 1) {
      auto up = ParsePatternAndNotes(cand_blk.instructions[split_idx - 1]);
      int64_t uoff = 0, usz = 0;
      if (!up.ok() || up->pattern.op != RtlOp::kUse || up->pattern.children.size() != 1 ||
          !extract_sp_fp_mem_range(up->pattern.children[0], &uoff, &usz)) {
        break;
      }
      const bool covers_moved_load = std::any_of(
          moved_load_ranges.begin(), moved_load_ranges.end(),
          [&](const auto& lr) { return lr.first >= uoff && lr.first + lr.second <= uoff + usz; });
      if (!covers_moved_load) break;
      --split_idx;
    }
    if (must_stay_unlabeled != nullptr) {
      for (size_t ub : suffix_traversed_unlabeled) {
        if (ub < must_stay_unlabeled->size()) (*must_stay_unlabeled)[ub] = true;
      }
    }

    size_t insert_pos = 0;
    while (insert_pos < tgt_blk.instructions.size()) {
      auto tp = ParsePatternAndNotes(tgt_blk.instructions[insert_pos]);
      if (!tp.ok() || tp->pattern.op != RtlOp::kNote) break;
      ++insert_pos;
    }
    // Mirrors `reload1.c:2928-2934, 5641-6150`: place all retracted `(use (mem ...))`
    // markers ahead of the retracted input-reload loads in relative order.
    std::vector<size_t> suffix_order;
    std::vector<size_t> suffix_loads;
    for (size_t ci = split_idx; ci < cand_blk.instructions.size(); ++ci) {
      auto cp = ParsePatternAndNotes(cand_blk.instructions[ci]);
      if (cp.ok() && cp->pattern.op == RtlOp::kUse) {
        suffix_order.push_back(ci);
      } else {
        suffix_loads.push_back(ci);
      }
    }
    suffix_order.insert(suffix_order.end(), suffix_loads.begin(), suffix_loads.end());

    const bool had_aligned_rtl = (cand_blk.rtl_insns.size() == cand_blk.instructions.size() &&
                                  tgt_blk.rtl_insns.size() == tgt_blk.instructions.size());
    std::vector<std::string> moved_insns;
    moved_insns.reserve(suffix_order.size());
    std::vector<RtlInsn> moved_rtl;
    if (had_aligned_rtl) moved_rtl.reserve(suffix_order.size());
    for (size_t ci : suffix_order) {
      moved_insns.push_back(std::move(cand_blk.instructions[ci]));
      if (had_aligned_rtl) moved_rtl.push_back(std::move(cand_blk.rtl_insns[ci]));
    }
    tgt_blk.instructions.insert(tgt_blk.instructions.begin() + static_cast<ptrdiff_t>(insert_pos),
                                std::make_move_iterator(moved_insns.begin()),
                                std::make_move_iterator(moved_insns.end()));
    cand_blk.instructions.erase(cand_blk.instructions.begin() + static_cast<ptrdiff_t>(split_idx),
                                cand_blk.instructions.end());
    if (had_aligned_rtl) {
      tgt_blk.rtl_insns.insert(tgt_blk.rtl_insns.begin() + static_cast<ptrdiff_t>(insert_pos),
                               std::make_move_iterator(moved_rtl.begin()),
                               std::make_move_iterator(moved_rtl.end()));
      cand_blk.rtl_insns.erase(cand_blk.rtl_insns.begin() + static_cast<ptrdiff_t>(split_idx),
                               cand_blk.rtl_insns.end());
    } else {
      cand_blk.SyncRtlInsnsFromInstructions();
      tgt_blk.SyncRtlInsnsFromInstructions();
    }
    NormalizeRetractedSpillLoadDeadNotes(out_ptr, target_b, insert_pos,
                                         insert_pos + suffix_order.size(), gp64, fp64);
    if (prov != nullptr && target_b < prov->size() && cand_b < prov->size()) {
      (*prov)[target_b].insert((*prov)[cand_b].begin(), (*prov)[cand_b].end());
    }
  }
}

// Mirrors `reorg.c:3901-3915` (`relax_delay_slots` + `redundant_insn`) +
// `reload1.c:3445-3508` (`spill_hard_reg`): when a non-annulled filled
// `SEQUENCE` branch `b` is the sole predecessor of barrier-preceded `target_b`
// (`preds[target_b] == {b}` and `out.rpo_blocks[target_b - 1].has_trailing_barrier`)
// and `target_b` reads a caller-saved FPR `r` proven to be a reload spill
// register before defining it, while `b` executed an unclobbered cross-bank
// GPR->FPR reload `S = (set (reg:SF/DF r) (reg:SF/DF gpr))`, `relax_delay_slots`
// redirected `b` past `S` at `target_b[0]` and deleted `S`. Restore `S` at the
// head of `target_b`.
void RestoreDeletedOwnThreadRedundantFpReloadAtTarget(bool gp64, bool fp64,
                                                      RtlControlFlowGraph* out_ptr) {
  RtlControlFlowGraph& out = *out_ptr;
  const size_t nb = out.rpo_blocks.size();
  const auto preds = BuildPredecessors(out);
  auto extract_sp_fp_mem_off = [&](const RtlExpr& e, int64_t* off_out) -> bool {
    if (e.op != RtlOp::kMem || e.children.size() != 1) return false;
    const RtlExpr& addr = e.children[0];
    if (addr.IsHardReg() &&
        (addr.RegNo() == 29 || (out.sideband.frame_pointer_needed && addr.RegNo() == 30))) {
      *off_out = 0;
      return true;
    }
    if (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].IsHardReg() &&
        addr.children[1].IsConstInt()) {
      const int base = addr.children[0].RegNo();
      if (base == 29 || (out.sideband.frame_pointer_needed && base == 30)) {
        *off_out = addr.children[1].int_val;
        return true;
      }
    }
    return false;
  };
  auto is_cross_bank_gpr_to_fp = [](const RtlExpr& pat) -> bool {
    if (!pat.IsSet() || !pat.SetDest().IsHardReg() || !pat.SetSrc().IsHardReg() ||
        pat.SetDest().IsArgPointerReg() || pat.SetSrc().IsArgPointerReg() ||
        pat.SetDest().mode != pat.SetSrc().mode) {
      return false;
    }
    if (pat.SetDest().mode != RtlMachineMode::kSf && pat.SetDest().mode != RtlMachineMode::kDf) {
      return false;
    }
    const int dr = pat.SetDest().RegNo();
    const int sr = pat.SetSrc().RegNo();
    return dr >= 32 && dr < 52 && ((sr >= 2 && sr <= 25) || sr == 30);
  };

  absl::btree_set<int64_t> fp_stored_stack_offs;
  for (const auto& blk : out.rpo_blocks) {
    for (const std::string& raw : blk.instructions) {
      auto pn = ParsePatternAndNotes(raw);
      if (!pn.ok()) continue;
      auto check_pat = [&](const RtlExpr& p) {
        int64_t off = 0;
        if (p.IsSet() && p.SetSrc().IsHardReg() && p.SetSrc().RegNo() >= 32 &&
            p.SetSrc().RegNo() < 52 && extract_sp_fp_mem_off(p.SetDest(), &off)) {
          fp_stored_stack_offs.insert(off);
        }
      };
      if (pn->pattern.op == RtlOp::kSequence) {
        for (const RtlExpr& sub : pn->pattern.children) {
          auto sp = RtlPatternAndNotes::FromSequenceSubInsn(sub);
          if (sp.ok()) check_pat(sp->pattern);
        }
      } else {
        check_pat(pn->pattern);
      }
    }
  }
  absl::btree_set<int> proven_fp_spill_regs;
  for (const auto& blk : out.rpo_blocks) {
    absl::btree_map<int, int> blk_cross_bank_defs;
    for (const std::string& raw : blk.instructions) {
      auto pn = ParsePatternAndNotes(raw);
      if (!pn.ok()) continue;
      auto check_pat = [&](const RtlExpr& p) {
        int64_t off = 0;
        if (p.IsSet() && p.SetDest().IsHardReg() && p.SetDest().RegNo() >= 32 &&
            p.SetDest().RegNo() < 52 && extract_sp_fp_mem_off(p.SetSrc(), &off) &&
            fp_stored_stack_offs.contains(off)) {
          proven_fp_spill_regs.insert(p.SetDest().RegNo());
        }
        if (is_cross_bank_gpr_to_fp(p)) {
          if (++blk_cross_bank_defs[p.SetDest().RegNo()] >= 2) {
            proven_fp_spill_regs.insert(p.SetDest().RegNo());
          }
        }
      };
      if (pn->pattern.op == RtlOp::kSequence) {
        for (const RtlExpr& sub : pn->pattern.children) {
          auto sp = RtlPatternAndNotes::FromSequenceSubInsn(sub);
          if (sp.ok()) check_pat(sp->pattern);
        }
      } else {
        check_pat(pn->pattern);
      }
    }
  }
  if (proven_fp_spill_regs.empty()) return;

  for (size_t b = 0; b < nb; ++b) {
    const auto& blk = out.rpo_blocks[b];
    if (blk.instructions.size() < 2 || (blk.successors.size() != 1 && blk.successors.size() != 2)) {
      continue;
    }
    const bool is_uncond = (blk.successors.size() == 1);
    const size_t target_b =
        is_uncond ? blk.successors[0]
                  : ((blk.successors[0] == b + 1) ? blk.successors[1] : blk.successors[0]);
    if (target_b == 0 || target_b >= nb || target_b == b + 1 || preds[target_b].size() != 1 ||
        preds[target_b][0] != b || out.rpo_blocks[target_b].instructions.empty() ||
        BlockStartsWithUseInsn(out.rpo_blocks[target_b])) {
      continue;
    }
    auto last_parsed = ParsePatternAndNotes(blk.instructions.back());
    if (!last_parsed.ok() || last_parsed->pattern.op != RtlOp::kSequence ||
        last_parsed->pattern.children.size() != 2 ||
        last_parsed->pattern.children[0].op != RtlOp::kJumpInsn ||
        last_parsed->pattern.children[0].flags.unchanging) {
      continue;
    }
    auto jpn = RtlPatternAndNotes::FromSequenceSubInsn(last_parsed->pattern.children[0]);
    auto spn = RtlPatternAndNotes::FromSequenceSubInsn(last_parsed->pattern.children[1]);
    if (!jpn.ok() || !spn.ok() ||
        (is_uncond ? !IsSimpleUncondJumpExpr(jpn->pattern) : !IsCondJumpExpr(jpn->pattern))) {
      continue;
    }
    const auto tgt_first = FirstRealActiveInsn(out.rpo_blocks[target_b]);
    absl::btree_set<int> tried_regs;
    for (size_t i = blk.instructions.size() - 1; i > 0; --i) {
      auto pn = ParsePatternAndNotes(blk.instructions[i - 1]);
      if (!pn.ok()) break;
      if (ContainsCallInExpr(pn->pattern) || ExprHasVolatileOrAsm(pn->pattern)) break;
      if (!is_cross_bank_gpr_to_fp(pn->pattern)) continue;
      const int fpr_r = pn->pattern.SetDest().RegNo();
      if (!proven_fp_spill_regs.contains(fpr_r) || !tried_regs.insert(fpr_r).second) continue;
      if (tgt_first.has_value() && *tgt_first == pn->pattern) continue;
      if (!IsRedundantInsnEarlierInBlock(out, preds, b, pn->pattern, jpn->pattern, spn->pattern,
                                         gp64, fp64)) {
        continue;
      }
      bool tgt_reads_before_def = false;
      for (const std::string& raw : out.rpo_blocks[target_b].instructions) {
        auto tp = ParsePatternAndNotes(raw);
        if (!tp.ok()) break;
        if (tp->pattern.op == RtlOp::kNote) continue;
        if (tp->pattern.op == RtlOp::kSequence) {
          bool reads = false, sets = false;
          for (const RtlExpr& sub : tp->pattern.children) {
            auto ssp = RtlPatternAndNotes::FromSequenceSubInsn(sub);
            if (!ssp.ok()) break;
            if (ExprReferencesRegInSrcOrMem(ssp->pattern, fpr_r)) {
              reads = true;
              break;
            }
            if (ExprSetsOrClobbersReg(ssp->pattern, fpr_r) || ContainsCallInExpr(ssp->pattern)) {
              sets = true;
            }
          }
          if (reads) tgt_reads_before_def = true;
          if (reads || sets) break;
          continue;
        }
        if (ExprReferencesRegInSrcOrMem(tp->pattern, fpr_r)) {
          tgt_reads_before_def = true;
          break;
        }
        if (ExprSetsOrClobbersReg(tp->pattern, fpr_r) || ContainsCallInExpr(tp->pattern)) break;
      }
      if (!tgt_reads_before_def) continue;
      const int gpr_r = pn->pattern.SetSrc().RegNo();
      const RtlExpr gpr_expr = pn->pattern.SetSrc();
      // Mirrors `flow.c:2506-2515` + `reload1.c:3965-3981, 5186-5258`: when
      // Stage 0 ran before `target_b[0]` was restored, `gpr_r` appeared dead
      // at `b[i - 1]` and `fpr_r` carried `REG_DEAD` on its dying consumers in
      // `target_b` and along `b`'s unlabeled fallthrough path. Reconcile those
      // notes when `b[i - 1]` carried `(REG_DEAD gpr_r)` (proving `gpr_r` has
      // no other downstream uses) or `target_b` carried `(REG_DEAD fpr_r)`.
      auto replace_or_strip_fpr_dead_in_block = [&](RtlBasicBlock* mod_blk, bool attach_gpr_dead) {
        for (size_t k = 0; k < mod_blk->instructions.size(); ++k) {
          auto tp = ParsePatternAndNotes(mod_blk->instructions[k]);
          if (!tp.ok()) break;
          if (tp->pattern.op == RtlOp::kNote) continue;
          if (tp->pattern.op == RtlOp::kSequence) break;
          bool modified = false;
          for (auto it = tp->reg_notes.begin(); it != tp->reg_notes.end();) {
            if (it->kind == RtlMachineMode::kRegDead && it->datum.IsHardReg() &&
                !it->datum.IsArgPointerReg() && it->datum.RegNo() == fpr_r) {
              if (attach_gpr_dead) {
                it->datum = gpr_expr;
                ++it;
              } else {
                it = tp->reg_notes.erase(it);
              }
              modified = true;
            } else {
              ++it;
            }
          }
          if (modified) {
            mod_blk->instructions[k] = tp->ToGccPrintRtlString();
            return true;
          }
          if (ExprSetsOrClobbersReg(tp->pattern, fpr_r) || ContainsCallInExpr(tp->pattern)) break;
        }
        return false;
      };
      bool stripped_b_gpr_dead = false;
      for (auto it = pn->reg_notes.begin(); it != pn->reg_notes.end();) {
        if (it->kind == RtlMachineMode::kRegDead && it->datum.IsHardReg() &&
            !it->datum.IsArgPointerReg() && it->datum.RegNo() == gpr_r) {
          it = pn->reg_notes.erase(it);
          stripped_b_gpr_dead = true;
        } else {
          ++it;
        }
      }
      if (stripped_b_gpr_dead) {
        out.rpo_blocks[b].instructions[i - 1] = pn->ToGccPrintRtlString();
      }
      replace_or_strip_fpr_dead_in_block(&out.rpo_blocks[target_b], stripped_b_gpr_dead);
      if (stripped_b_gpr_dead && !is_uncond) {
        for (size_t fb = b + 1; fb < nb; ++fb) {
          if (out.rpo_blocks[fb].has_label || preds[fb].size() != 1 || preds[fb][0] != fb - 1) {
            break;
          }
          if (replace_or_strip_fpr_dead_in_block(&out.rpo_blocks[fb], /*attach_gpr_dead=*/true)) {
            break;
          }
          bool fb_kills = false;
          for (const std::string& raw : out.rpo_blocks[fb].instructions) {
            auto fp = ParsePatternAndNotes(raw);
            if (!fp.ok() || ExprSetsOrClobbersReg(fp->pattern, fpr_r) ||
                ContainsCallInExpr(fp->pattern)) {
              fb_kills = true;
              break;
            }
          }
          if (fb_kills || out.rpo_blocks[fb].has_trailing_barrier) break;
        }
      }
      PrependInsnAfterNotes(&out.rpo_blocks[target_b], pn->pattern.ToGccPrintRtlString());
      break;
    }
  }
}

void RestoreRelaxedTargetBlockRedundantInsns(RtlControlFlowGraph* out_ptr,
                                             const CompilationProfile& profile,
                                             std::vector<bool>* must_stay_unlabeled,
                                             BlockProvenance* prov) {
  RtlControlFlowGraph& out = *out_ptr;
  bool gp64 = false;
  bool fp64 = false;
  DetectMipsRegisterWidthFlags(out, &profile, &gp64, &fp64);
  auto preds = BuildPredecessors(out);
  auto find_read_reg_expr = [](const RtlExpr& root, int regno, RtlMachineMode fallback_mode) {
    RtlExpr found = MakeGccHardReg(fallback_mode, regno);
    bool have = false;
    auto visit = [&](const auto& self, const RtlExpr& e, bool in_dst) -> void {
      if (have || e.op == RtlOp::kClobber) return;
      if (e.IsSet()) {
        if (!e.SetDest().IsReg()) self(self, e.SetDest(), true);
        self(self, e.SetSrc(), false);
        return;
      }
      if (in_dst && e.op == RtlOp::kMem) {
        for (const RtlExpr& ch : e.children) self(self, ch, false);
        return;
      }
      if (!in_dst && e.IsReg() && !e.IsArgPointerReg() && e.RegNo() == regno) {
        found = e;
        have = true;
        return;
      }
      for (const RtlExpr& ch : e.children) self(self, ch, in_dst);
    };
    visit(visit, root, false);
    return found;
  };
  for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
    auto& blk = out.rpo_blocks[b];
    if (blk.instructions.empty() || (blk.successors.size() != 1 && blk.successors.size() != 2)) {
      continue;
    }
    const bool is_uncond = (blk.successors.size() == 1);
    const size_t target_b =
        is_uncond ? blk.successors[0]
                  : ((blk.successors[0] == b + 1) ? blk.successors[1] : blk.successors[0]);
    if (target_b == 0 || target_b >= out.rpo_blocks.size()) {
      continue;
    }
    auto last_parsed = ParsePatternAndNotes(blk.instructions.back());
    if (!last_parsed.ok() || last_parsed->pattern.op != RtlOp::kSequence ||
        last_parsed->pattern.children.size() != 2 ||
        last_parsed->pattern.children[0].op != RtlOp::kJumpInsn ||
        last_parsed->pattern.children[0].children.empty() ||
        last_parsed->pattern.children[1].children.empty()) {
      continue;
    }

    // `reorg.c:3903-3915`: when `b`'s non-annulled conditional `SEQUENCE`
    // delay slot sets `cand_dst` with `(REG_UNUSED cand_dst)` yet `target_b`
    // (`preds[target_b] == {b}`) immediately reads `cand_dst` before defining
    // it, `relax_delay_slots` redirected `b` past a matching redundant
    // instruction at the head of `target_b` (leaving `target_b[0]` deleted).
    if (!is_uncond && !last_parsed->pattern.children[0].flags.unchanging &&
        IsCondJumpExpr(last_parsed->pattern.children[0].children[0]) &&
        preds[target_b].size() == 1 && preds[target_b][0] == b &&
        !out.rpo_blocks[target_b].instructions.empty() &&
        !BlockStartsWithUseInsn(out.rpo_blocks[target_b])) {
      auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(last_parsed->pattern.children[1]);
      if (slot_pn.ok() && slot_pn->pattern.IsSet() && !ExprHasMem(slot_pn->pattern)) {
        const int cand_dst = GetSingleSetDestRegNo(slot_pn->pattern);
        const bool slot_has_reg_unused =
            cand_dst >= 0 && std::any_of(slot_pn->reg_notes.begin(), slot_pn->reg_notes.end(),
                                         [cand_dst](const RtlRegNote& n) {
                                           return n.kind == RtlMachineMode::kRegUnused &&
                                                  n.datum.IsReg() && !n.datum.IsArgPointerReg() &&
                                                  n.datum.RegNo() == cand_dst;
                                         });
        // Also covers `reorg.c:3376, 3903-3915` when both fallthrough and
        // `target_b` read `cand_dst` (so `slot_pn` has no `REG_UNUSED`), yet
        // the branch condition itself reads `cand_dst` (proving `slot_pn`
        // could not come from before `b` via `fill_simple_delay_slots`).
        const bool eager_both_threads_read =
            !slot_has_reg_unused && !last_parsed->pattern.children[1].flags.in_struct &&
            cand_dst >= 0 && target_b != b + 1 &&
            ExprReferencesRegInSrcOrMem(last_parsed->pattern.children[0].children[0], cand_dst) &&
            b + 1 < out.rpo_blocks.size() &&
            IsAnyDefinedHardRegLiveAtBlockEntry(out, slot_pn->pattern, b + 1);
        if (slot_has_reg_unused || eager_both_threads_read) {
          bool tgt_reads_cand_dst = false;
          for (const std::string& t_insn : out.rpo_blocks[target_b].instructions) {
            auto tp = ParsePatternAndNotes(t_insn);
            if (!tp.ok()) {
              break;
            }
            if (tp->pattern.op == RtlOp::kNote) {
              continue;
            }
            if (tp->pattern.op == RtlOp::kSequence) {
              bool seq_reads = false;
              bool seq_sets = false;
              for (const RtlExpr& sub : tp->pattern.children) {
                auto sp = RtlPatternAndNotes::FromSequenceSubInsn(sub);
                if (!sp.ok()) {
                  continue;
                }
                if (ExprReferencesRegInSrcOrMem(sp->pattern, cand_dst)) {
                  seq_reads = true;
                  break;
                }
                if (ExprSetsOrClobbersReg(sp->pattern, cand_dst)) {
                  seq_sets = true;
                }
              }
              if (seq_reads) {
                tgt_reads_cand_dst = true;
                break;
              }
              if (seq_sets) {
                break;
              }
              continue;
            }
            if (ExprReferencesRegInSrcOrMem(tp->pattern, cand_dst)) {
              tgt_reads_cand_dst = true;
              break;
            }
            if (ExprSetsOrClobbersReg(tp->pattern, cand_dst)) {
              break;
            }
          }
          if (tgt_reads_cand_dst) {
            RtlPatternAndNotes restored;
            restored.pattern = slot_pn->pattern;
            for (const RtlRegNote& n : slot_pn->reg_notes) {
              if (n.kind == RtlMachineMode::kRegUnused ||
                  (!eager_both_threads_read && n.kind == RtlMachineMode::kRegDead &&
                   n.datum.IsConstInt() && n.datum.int_val == 0)) {
                continue;
              }
              restored.reg_notes.push_back(n);
            }
            PrependInsnAfterNotes(&out.rpo_blocks[target_b], restored.ToGccPrintRtlString());
            continue;
          }
        }
      }
    }

    if (blk.instructions.size() < 2) {
      continue;
    }

    if (!is_uncond && target_b == b + 2 &&
        IsCondJumpExpr(last_parsed->pattern.children[0].children[0])) {
      auto& ft_blk = out.rpo_blocks[b + 1];
      auto& tgt_blk = out.rpo_blocks[target_b];
      const size_t min_ft_insns = last_parsed->pattern.children[0].flags.unchanging ? 1 : 2;
      if (!ft_blk.has_label && preds[b + 1].size() == 1 && preds[b + 1][0] == b &&
          ft_blk.instructions.size() >= min_ft_insns && ft_blk.successors.size() == 1 &&
          ft_blk.successors[0] == target_b && tgt_blk.has_label && preds[target_b].size() == 2 &&
          !tgt_blk.instructions.empty() && !BlockStartsWithUseInsn(tgt_blk)) {
        auto tgt_first = ParsePatternAndNotes(tgt_blk.instructions.front());
        auto cand_parsed = ParsePatternAndNotes(ft_blk.instructions.back());
        const RtlOp cand_src_op = (cand_parsed.ok() && cand_parsed->pattern.IsSet())
                                      ? cand_parsed->pattern.SetSrc().op
                                      : RtlOp::kUnknown;
        const bool cand_is_const_src =
            cand_src_op == RtlOp::kConstInt || cand_src_op == RtlOp::kConstDouble ||
            cand_src_op == RtlOp::kConst || cand_src_op == RtlOp::kSymbolRef ||
            cand_src_op == RtlOp::kLabelRef;
        if (tgt_first.ok() && tgt_first->pattern.op != RtlOp::kNote && cand_parsed.ok() &&
            cand_parsed->pattern.IsSet() && !ExprHasMem(cand_parsed->pattern) &&
            cand_is_const_src) {
          const int cand_dst = GetSingleSetDestRegNo(cand_parsed->pattern);
          if (cand_dst >= 0 &&
              !ExprReferencesRegInSrcOrMem(last_parsed->pattern.children[0].children[0],
                                           cand_dst) &&
              !ExprSetsOrClobbersReg(last_parsed->pattern.children[1].children[0], cand_dst)) {
            bool ft_conflict = false;
            for (size_t fi = 0; fi + 1 < ft_blk.instructions.size(); ++fi) {
              auto fp = ParsePatternAndNotes(ft_blk.instructions[fi]);
              if (!fp.ok() || ExprReferencesRegInSrcOrMem(fp->pattern, cand_dst) ||
                  ExprSetsOrClobbersReg(fp->pattern, cand_dst)) {
                ft_conflict = true;
                break;
              }
            }
            bool tgt_reads_cand_dst = false;
            if (!ft_conflict) {
              for (const std::string& t_insn : tgt_blk.instructions) {
                auto tp = ParsePatternAndNotes(t_insn);
                if (!tp.ok()) {
                  break;
                }
                if (ExprReferencesRegInSrcOrMem(tp->pattern, cand_dst)) {
                  tgt_reads_cand_dst = true;
                  break;
                }
                if (ExprSetsOrClobbersReg(tp->pattern, cand_dst)) {
                  break;
                }
              }
            }
            if (!ft_conflict && tgt_reads_cand_dst) {
              std::vector<int> cand_regs;
              CollectRegs(cand_parsed->pattern, &cand_regs);
              bool matched_without_conflict = false;
              size_t matched_idx = blk.instructions.size();
              for (size_t i = blk.instructions.size() - 1; i > 0;) {
                --i;
                auto prev_p = ParsePatternAndNotes(blk.instructions[i]);
                if (!prev_p.ok()) {
                  break;
                }
                if (prev_p->pattern == cand_parsed->pattern) {
                  bool conflict = false;
                  for (size_t k = i + 1; k < blk.instructions.size(); ++k) {
                    auto kp = ParsePatternAndNotes(blk.instructions[k]);
                    if (!kp.ok()) {
                      conflict = true;
                      break;
                    }
                    for (int r : cand_regs) {
                      if (ExprSetsOrClobbersReg(kp->pattern, r)) {
                        conflict = true;
                        break;
                      }
                    }
                  }
                  if (!conflict) {
                    matched_without_conflict = true;
                    matched_idx = i;
                  }
                  break;
                }
              }
              if (matched_without_conflict) {
                if (profile.optimize_level > 0 &&
                    !ExprReferencesRegInSrcOrMem(last_parsed->pattern.children[1].children[0],
                                                 cand_dst)) {
                  for (size_t rev_k = blk.instructions.size() - 1; rev_k > matched_idx + 1;
                       --rev_k) {
                    const size_t k = rev_k - 1;
                    auto kp = ParsePatternAndNotes(blk.instructions[k]);
                    if (!kp.ok()) break;
                    if (ExprReferencesRegInSrcOrMem(kp->pattern, cand_dst)) {
                      bool only_reads_cand_dst = true;
                      auto scan_src_regs = [&](const auto& self, const RtlExpr& e,
                                               bool in_set_dst) -> void {
                        if (e.op == RtlOp::kSet && e.children.size() >= 2) {
                          if (e.children[0].op == RtlOp::kMem) {
                            self(self, e.children[0], false);
                          }
                          for (size_t c = 1; c < e.children.size(); ++c) {
                            self(self, e.children[c], false);
                          }
                          return;
                        }
                        if (e.op == RtlOp::kClobber) return;
                        if (!in_set_dst && e.IsHardReg() && !e.IsArgPointerReg()) {
                          const int r = e.RegNo();
                          if (r != cand_dst && r != 0 && r != 28 && r != 29 && r != 31 &&
                              (!out.sideband.frame_pointer_needed || r != 30)) {
                            only_reads_cand_dst = false;
                          }
                          return;
                        }
                        for (const RtlExpr& ch : e.children) self(self, ch, in_set_dst);
                      };
                      scan_src_regs(scan_src_regs, kp->pattern, false);
                      const bool has_dead = std::any_of(
                          kp->reg_notes.begin(), kp->reg_notes.end(), [&](const RtlRegNote& n) {
                            if (n.kind != RtlMachineMode::kRegDead) return false;
                            if (only_reads_cand_dst && n.datum.IsConstInt() &&
                                n.datum.int_val == 0) {
                              return true;
                            }
                            return n.datum.IsReg() && !n.datum.IsArgPointerReg() &&
                                   n.datum.RegNo() == cand_dst;
                          });
                      if (!has_dead) {
                        kp->reg_notes.insert(
                            kp->reg_notes.begin(),
                            RtlRegNote{
                                .kind = RtlMachineMode::kRegDead,
                                .list_op = RtlOp::kExprList,
                                .datum = find_read_reg_expr(kp->pattern, cand_dst,
                                                            cand_parsed->pattern.SetDest().mode),
                            });
                        blk.instructions[k] = kp->ToGccPrintRtlString();
                      }
                      break;
                    }
                  }
                }
                std::string moved_insn = std::move(ft_blk.instructions.back());
                ft_blk.instructions.pop_back();
                tgt_blk.instructions.insert(tgt_blk.instructions.begin(), std::move(moved_insn));
                if (prov != nullptr && target_b < prov->size() && b + 1 < prov->size()) {
                  (*prov)[target_b].insert((*prov)[b + 1].begin(), (*prov)[b + 1].end());
                }
                if (ft_blk.instructions.empty()) {
                  out.rpo_blocks.erase(out.rpo_blocks.begin() + static_cast<ptrdiff_t>(b + 1));
                  if (prov != nullptr && b + 1 < prov->size()) {
                    prov->erase(prov->begin() + static_cast<ptrdiff_t>(b + 1));
                  }
                  for (size_t rb = 0; rb < out.rpo_blocks.size(); ++rb) {
                    out.rpo_blocks[rb].id = static_cast<uint32_t>(rb);
                    for (size_t& s : out.rpo_blocks[rb].successors) {
                      if (s > b + 1) {
                        --s;
                      }
                    }
                    for (size_t& t : out.rpo_blocks[rb].addr_vec_targets) {
                      if (t > b + 1) {
                        --t;
                      }
                    }
                  }
                  out.rpo_blocks[b].successors = {b + 1, b + 1};
                  preds = BuildPredecessors(out);
                }
                continue;
              }
            }
          }
        }
      }
    }
  }
  RedirectAndCoalesceRedundantTargetBlocks(gp64, fp64, out_ptr, prov);
  RestoreRedundantSkippedTargetSuffix(gp64, fp64, out_ptr, must_stay_unlabeled, prov);
  RestoreDeletedOwnThreadRedundantFpReloadAtTarget(gp64, fp64, out_ptr);
}

// Pass 3: Invert Category 3 (non-annulled `SEQUENCE` conditional branch
// inverted around a bare unconditional jump to the end-of-function or shared
// return epilogue label, `reorg.c:3994-4035`, Subcase II.6).
// `reorg.c:3903-3915` runs before `reorg.c:3994-4035` in `relax_delay_slots`:
// returns true when `eff_ft_blk`'s first active `SET` is already redundant with
// an unmodified earlier instruction in `blk` (including `slot_pat`), proving
// `b` could not have been inverted around an unconditional jump without
// `reorg.c:3903-3915` having already skipped `eff_ft_blk[0]`.
bool IsFallthroughFirstActiveRedundantInPredecessor(const RtlBasicBlock& blk,
                                                    const RtlBasicBlock& eff_ft_blk,
                                                    const RtlExpr& slot_pat) {
  std::optional<RtlExpr> ft_first_active = FirstRealActiveInsn(eff_ft_blk);
  if (!ft_first_active.has_value() || !ft_first_active->IsSet() ||
      IsAnyJumpOrReturnTopExpr(*ft_first_active)) {
    return false;
  }
  std::vector<int> ft_regs;
  CollectRegs(*ft_first_active, &ft_regs);
  const bool ft_has_mem = ExprHasMem(*ft_first_active);
  for (size_t bi = blk.instructions.size() - 1; bi > 0;) {
    --bi;
    auto bp = ParsePatternAndNotes(blk.instructions[bi]);
    if (!bp.ok() || bp->pattern.op == RtlOp::kNote || bp->pattern.op == RtlOp::kUse ||
        bp->pattern.op == RtlOp::kClobber) {
      continue;
    }
    if (bp->pattern == *ft_first_active) {
      for (size_t k = bi + 1; k + 1 < blk.instructions.size(); ++k) {
        auto kp = ParsePatternAndNotes(blk.instructions[k]);
        if (!kp.ok() || kp->pattern.op == RtlOp::kNote || kp->pattern.op == RtlOp::kUse ||
            kp->pattern.op == RtlOp::kClobber) {
          continue;
        }
        if (!ExtractCallSymbolFromInsnExpr(kp->pattern).empty() ||
            (ft_has_mem && kp->pattern.IsSet() && kp->pattern.SetDest().IsMem())) {
          return false;
        }
        for (int r : ft_regs) {
          if (ExprSetsOrClobbersReg(kp->pattern, r)) {
            return false;
          }
        }
      }
      for (int r : ft_regs) {
        if (ExprSetsOrClobbersReg(slot_pat, r)) {
          return false;
        }
      }
      return !(ft_has_mem && slot_pat.IsSet() && slot_pat.SetDest().IsMem());
    }
  }
  return false;
}

enum class FallthroughBridgeKind {
  kNone,
  kNoteOnly,
  kUseOnly,
};

// Mirrors `reorg.c:3994-4035` + `emit-rtl.c:1854-1871` (`next_active_insn`
// skips `NOTE`, `USE`, and `CLOBBER` insns): detects whether `fallthrough_b`
// is an unlabeled single-successor bridge containing only `NOTE`s or only
// `USE`/`CLOBBER` (and `NOTE`) insns leading into the labeled/targeted block
// `fallthrough_b + 1`.
FallthroughBridgeKind DetectFallthroughBridgeKind(const RtlControlFlowGraph& out,
                                                  size_t fallthrough_b, bool ft_only_from_b) {
  const auto& ft_blk = out.rpo_blocks[fallthrough_b];
  if (ft_blk.instructions.empty() || ft_blk.successors.size() != 1 ||
      ft_blk.successors[0] != fallthrough_b + 1 || fallthrough_b + 1 >= out.rpo_blocks.size() ||
      !BlockHasActiveNonNoteInsn(out.rpo_blocks[fallthrough_b + 1])) {
    return FallthroughBridgeKind::kNone;
  }
  bool next_has_label_or_jump_pred = out.rpo_blocks[fallthrough_b + 1].has_label;
  for (size_t pb = 0; !next_has_label_or_jump_pred && pb < out.rpo_blocks.size(); ++pb) {
    if (pb == fallthrough_b) {
      continue;
    }
    const auto& psuccs = out.rpo_blocks[pb].successors;
    if (std::find(psuccs.begin(), psuccs.end(), fallthrough_b + 1) != psuccs.end()) {
      next_has_label_or_jump_pred = true;
    }
  }
  if (!next_has_label_or_jump_pred) {
    return FallthroughBridgeKind::kNone;
  }
  if ((!ft_blk.has_label || ft_only_from_b) && !BlockHasActiveNonNoteInsn(ft_blk)) {
    return FallthroughBridgeKind::kNoteOnly;
  }
  if (!ft_blk.has_label && ft_only_from_b && BlockHasOnlyUseOrClobberInsns(ft_blk)) {
    return FallthroughBridgeKind::kUseOnly;
  }
  return FallthroughBridgeKind::kNone;
}

// Restores the deleted unconditional jump `j target_b` between `b` and its
// fallthrough block for Pass 3 (`reorg.c:3994-4035`), returning the next block
// index `b` to resume scanning from.
size_t RestoreBranchAroundJumpTrampoline(RtlControlFlowGraph* out_ptr,
                                         std::vector<bool>* flavour_4a_restored_blocks,
                                         BlockProvenance* prov, size_t b, size_t fallthrough_b,
                                         size_t target_b, FallthroughBridgeKind bridge_kind,
                                         bool split_leading_notes, size_t leading_notes) {
  RtlControlFlowGraph& out = *out_ptr;
  out.rpo_blocks[target_b].has_label = true;
  if (bridge_kind == FallthroughBridgeKind::kUseOnly) {
    // Preserve the `(use ...)`/`(clobber ...)` insns that `next_active_insn`
    // (`emit-rtl.c:1854-1871`) skipped ahead of the deleted bare `j target_b`
    // by appending `j target_b` in-place to `fallthrough_b` (`b + 1`).
    out.rpo_blocks[fallthrough_b].has_label = false;
    out.rpo_blocks[fallthrough_b].instructions.push_back(
        RtlExpr::MakeSet(RtlExpr::MakePc(),
                         RtlExpr::MakeSymbolicLabelRef(CanonicalLabelTokenForBlock(out, target_b)))
            .ToGccPrintRtlString());
    out.rpo_blocks[fallthrough_b].successors = {target_b};
    out.rpo_blocks[fallthrough_b + 1].has_label = true;
    out.rpo_blocks[b].successors = {b + 2, b + 1};
    if (prov != nullptr && b < prov->size() && fallthrough_b < prov->size()) {
      (*prov)[fallthrough_b].insert((*prov)[b].begin(), (*prov)[b].end());
    }
    return b + 2;
  }
  if (bridge_kind != FallthroughBridgeKind::kNoteOnly) {
    out.rpo_blocks[fallthrough_b].has_label = true;
  }
  RtlBasicBlock tramp_blk;
  tramp_blk.id = static_cast<uint32_t>(b + 1);
  tramp_blk.has_label = false;
  tramp_blk.instructions = {
      RtlExpr::MakeSet(RtlExpr::MakePc(),
                       RtlExpr::MakeSymbolicLabelRef(CanonicalLabelTokenForBlock(out, target_b)))
          .ToGccPrintRtlString()};
  const size_t shifted_target_b = (target_b >= b + 1) ? (target_b + 1) : target_b;
  tramp_blk.successors = {shifted_target_b};
  InsertBlockAt(&out, b + 1, std::move(tramp_blk), prov, (*prov)[b]);
  flavour_4a_restored_blocks->insert(
      flavour_4a_restored_blocks->begin() + static_cast<ptrdiff_t>(b + 1), false);
  if (bridge_kind == FallthroughBridgeKind::kNoteOnly) {
    out.rpo_blocks[b + 2].has_label = false;
    out.rpo_blocks[b + 3].has_label = true;
    out.rpo_blocks[b].successors = {b + 3, b + 1};
    return b + 3;
  }
  out.rpo_blocks[b].successors = {b + 2, b + 1};
  if (split_leading_notes) {
    // Split `b + 2` into an unlabeled note block at `b + 2` falling through
    // to the labeled `SEQUENCE` block at `b + 3`, and point `b` to `b + 3`.
    std::vector<std::string> note_insns(
        out.rpo_blocks[b + 2].instructions.begin(),
        out.rpo_blocks[b + 2].instructions.begin() + static_cast<ptrdiff_t>(leading_notes));
    out.rpo_blocks[b + 2].instructions.erase(
        out.rpo_blocks[b + 2].instructions.begin(),
        out.rpo_blocks[b + 2].instructions.begin() + static_cast<ptrdiff_t>(leading_notes));
    RtlBasicBlock note_blk;
    note_blk.id = static_cast<uint32_t>(b + 2);
    note_blk.has_label = false;
    note_blk.instructions = std::move(note_insns);
    note_blk.successors = {b + 3};
    const absl::btree_set<size_t> note_sources =
        (prov != nullptr && b + 2 < prov->size()) ? (*prov)[b + 2] : absl::btree_set<size_t>{};
    InsertBlockAt(&out, b + 2, std::move(note_blk), prov, note_sources);
    flavour_4a_restored_blocks->insert(
        flavour_4a_restored_blocks->begin() + static_cast<ptrdiff_t>(b + 2), false);
    out.rpo_blocks[b + 3].has_label = true;
    out.rpo_blocks[b].successors = {b + 3, b + 1};
    return b + 3;
  }
  return b + 2;
}

void InvertSequenceBranchAroundUncondJump(RtlControlFlowGraph* out_ptr,
                                          std::vector<bool>* flavour_4a_restored_blocks_ptr,
                                          const CompilationProfile& profile,
                                          BlockProvenance* prov) {
  RtlControlFlowGraph& out = *out_ptr;
  std::vector<bool>& flavour_4a_restored_blocks = *flavour_4a_restored_blocks_ptr;
  size_t b = 0;
  while (b < out.rpo_blocks.size()) {
    auto& blk = out.rpo_blocks[b];
    if (blk.instructions.empty() || blk.successors.size() != 2 || b + 1 >= out.rpo_blocks.size()) {
      ++b;
      continue;
    }
    const size_t fallthrough_b = b + 1;
    size_t target_b = blk.successors[0];
    if (target_b == fallthrough_b) {
      target_b = blk.successors[1];
    }
    if (target_b == fallthrough_b || target_b >= out.rpo_blocks.size()) {
      ++b;
      continue;
    }

    auto last_parsed = ParsePatternAndNotes(blk.instructions.back());
    if (!last_parsed.ok() || last_parsed->pattern.op != RtlOp::kSequence ||
        last_parsed->pattern.children.size() != 2) {
      ++b;
      continue;
    }
    const RtlExpr& jump_sub = last_parsed->pattern.children[0];
    const RtlExpr& slot_sub = last_parsed->pattern.children[1];
    if (jump_sub.op != RtlOp::kJumpInsn) {
      ++b;
      continue;
    }
    auto jump_pat_notes = RtlPatternAndNotes::FromSequenceSubInsn(jump_sub);
    auto slot_pat_notes = RtlPatternAndNotes::FromSequenceSubInsn(slot_sub);
    if (!jump_pat_notes.ok() || !slot_pat_notes.ok() || !IsCondJumpExpr(jump_pat_notes->pattern)) {
      ++b;
      continue;
    }

    const auto& ft_blk = out.rpo_blocks[fallthrough_b];
    bool ft_only_from_b = true;
    for (size_t pb = 0; pb < out.rpo_blocks.size(); ++pb) {
      if (pb == b) {
        continue;
      }
      const auto& psuccs = out.rpo_blocks[pb].successors;
      if (std::find(psuccs.begin(), psuccs.end(), fallthrough_b) != psuccs.end()) {
        ft_only_from_b = false;
        break;
      }
    }
    const FallthroughBridgeKind bridge_kind =
        DetectFallthroughBridgeKind(out, fallthrough_b, ft_only_from_b);
    const bool ft_has_note_only_bridge = (bridge_kind == FallthroughBridgeKind::kNoteOnly);
    const bool ft_has_any_bridge = (bridge_kind != FallthroughBridgeKind::kNone);
    if (!ft_has_any_bridge && (ft_blk.has_label || !BlockHasActiveNonNoteInsn(ft_blk))) {
      ++b;
      continue;
    }
    const size_t eff_ft_b = ft_has_any_bridge ? (fallthrough_b + 1) : fallthrough_b;
    const auto& eff_ft_blk = out.rpo_blocks[eff_ft_b];

    // Check whether `target_b` is either:
    // (a) the trailing empty `end_of_function_label` block targeted by the
    //     deleted bare unconditional jump `next`, OR
    // (b) the shared return epilogue block starting with `(use ...)` where
    //     `ft_blk` does not end with an unconditional jump/`SEQUENCE` (and if
    //     `ft_blk` ends with a conditional `SEQUENCE`, `ft_blk` starts with
    //     loop notes).
    if (jump_sub.flags.unchanging) {
      ++b;
      continue;
    }
    bool pred_of_target_starts_with_same_slot = false;
    bool pred_of_target_ends_with_same_slot = false;
    if (target_b > 0) {
      const auto& pred_of_target = out.rpo_blocks[target_b - 1];
      bool pred_falls_through =
          std::find(pred_of_target.successors.begin(), pred_of_target.successors.end(), target_b) !=
          pred_of_target.successors.end();
      if (pred_falls_through && !pred_of_target.instructions.empty()) {
        auto p_tail = ParsePatternAndNotes(pred_of_target.instructions.back());
        if (p_tail.ok() && IsUncondJumpOrReturnOrTableJumpTopExpr(p_tail->pattern)) {
          pred_falls_through = false;
        }
      }
      if (pred_falls_through) {
        for (const std::string& s : pred_of_target.instructions) {
          auto p = ParsePatternAndNotes(s);
          if (p.ok() && p->pattern.op != RtlOp::kNote && p->pattern.op != RtlOp::kUse &&
              p->pattern.op != RtlOp::kClobber) {
            if (p->pattern == slot_pat_notes->pattern) {
              pred_of_target_starts_with_same_slot = true;
            }
            break;
          }
        }
        auto find_last_real_active = [](const RtlBasicBlock& cand_blk) -> std::optional<RtlExpr> {
          for (size_t rev = cand_blk.instructions.size(); rev > 0; --rev) {
            auto p = ParsePatternAndNotes(cand_blk.instructions[rev - 1]);
            if (!p.ok() || p->pattern.op == RtlOp::kNote || p->pattern.op == RtlOp::kUse ||
                p->pattern.op == RtlOp::kClobber) {
              continue;
            }
            return p->pattern;
          }
          return std::nullopt;
        };
        std::optional<RtlExpr> last_real = find_last_real_active(pred_of_target);
        if (!last_real.has_value() && target_b >= 2 && target_b - 2 != b &&
            !pred_of_target.has_label) {
          const auto& pred2 = out.rpo_blocks[target_b - 2];
          if (std::find(pred2.successors.begin(), pred2.successors.end(), target_b - 1) !=
              pred2.successors.end()) {
            last_real = find_last_real_active(pred2);
          }
        }
        if (last_real.has_value() && !IsAnyJumpOrReturnTopExpr(*last_real) &&
            *last_real == slot_pat_notes->pattern) {
          pred_of_target_ends_with_same_slot = true;
        }
      }
    }
    bool pred_of_target_ends_with_use = false;
    if (target_b > 0 && out.rpo_blocks[target_b - 1].instructions.size() >= 2 &&
        std::find(out.rpo_blocks[target_b - 1].successors.begin(),
                  out.rpo_blocks[target_b - 1].successors.end(),
                  target_b) != out.rpo_blocks[target_b - 1].successors.end()) {
      auto pred_last = ParsePatternAndNotes(out.rpo_blocks[target_b - 1].instructions.back());
      if (pred_last.ok() &&
          (pred_last->pattern.op == RtlOp::kUse || pred_last->pattern.op == RtlOp::kClobber)) {
        pred_of_target_ends_with_use = true;
      }
    }
    bool only_b_and_prev_jump_to_target = target_b > 0;
    for (size_t pb = 0; only_b_and_prev_jump_to_target && pb < out.rpo_blocks.size(); ++pb) {
      const auto& pblk = out.rpo_blocks[pb];
      if (std::find(pblk.addr_vec_targets.begin(), pblk.addr_vec_targets.end(), target_b) !=
          pblk.addr_vec_targets.end()) {
        only_b_and_prev_jump_to_target = false;
        break;
      }
      if (pb == b || pb + 1 == target_b) {
        continue;
      }
      if (std::find(pblk.successors.begin(), pblk.successors.end(), target_b) !=
          pblk.successors.end()) {
        only_b_and_prev_jump_to_target = false;
        break;
      }
    }
    const bool is_flavour_4a_restored =
        b < flavour_4a_restored_blocks.size() && flavour_4a_restored_blocks[b];
    const bool target_is_trailing_empty_return_label =
        !is_flavour_4a_restored && slot_sub.flags.in_struct && !ft_has_note_only_bridge &&
        !pred_of_target_ends_with_same_slot &&
        (target_b + 1 == out.rpo_blocks.size() && out.rpo_blocks[target_b].instructions.empty() &&
         (eff_ft_blk.successors.size() == 1 ||
          (eff_ft_blk.successors.size() == 2 && pred_of_target_ends_with_use)) &&
         !pred_of_target_starts_with_same_slot);
    const bool target_is_return_after_use =
        target_b > 0 && out.rpo_blocks[target_b].successors.empty() &&
        out.rpo_blocks[target_b].instructions.size() == 1 && pred_of_target_ends_with_use &&
        only_b_and_prev_jump_to_target && [&]() {
          auto ft_l = ParsePatternAndNotes(eff_ft_blk.instructions.back());
          auto tp = ParsePatternAndNotes(out.rpo_blocks[target_b].instructions[0]);
          return ft_l.ok() && !IsUncondJumpOrReturnOrTableJumpTopExpr(ft_l.value().pattern) &&
                 tp.ok() && IsReturnExpr(tp->pattern);
        }();
    bool target_is_shared_epilogue_jump = false;
    if (!is_flavour_4a_restored && slot_sub.flags.in_struct &&
        !target_is_trailing_empty_return_label && !pred_of_target_ends_with_same_slot &&
        (BlockStartsWithUseInsn(out.rpo_blocks[target_b]) || target_is_return_after_use)) {
      auto ft_last = ParsePatternAndNotes(eff_ft_blk.instructions.back());
      auto ft_first = ParsePatternAndNotes(eff_ft_blk.instructions.front());
      if (ft_last.ok() && ft_first.ok()) {
        if (!IsAnyJumpOrReturnTopExpr(ft_last->pattern)) {
          target_is_shared_epilogue_jump = true;
        } else if ((ft_has_note_only_bridge || ft_first->pattern.op == RtlOp::kNote) &&
                   !IsUncondJumpOrReturnOrTableJumpTopExpr(ft_last->pattern)) {
          target_is_shared_epilogue_jump = true;
        } else if (HasRegDeadConstZeroNote(*slot_pat_notes) &&
                   !IsUncondJumpOrReturnOrTableJumpTopExpr(ft_last->pattern)) {
          target_is_shared_epilogue_jump = true;
        } else if ((!IsUncondJumpOrReturnOrTableJumpTopExpr(ft_last->pattern) ||
                    HasRegDeadConstZeroNote(*slot_pat_notes) ||
                    (out.rpo_blocks[target_b].successors.size() == 1 &&
                     out.rpo_blocks[target_b].successors[0] == target_b + 1)) &&
                   target_b > 0 && target_b - 1 != b && !pred_of_target_starts_with_same_slot &&
                   std::find(out.rpo_blocks[target_b - 1].successors.begin(),
                             out.rpo_blocks[target_b - 1].successors.end(),
                             target_b) != out.rpo_blocks[target_b - 1].successors.end() &&
                   !out.rpo_blocks[target_b - 1].instructions.empty()) {
          auto pred_last_parsed =
              ParsePatternAndNotes(out.rpo_blocks[target_b - 1].instructions.back());
          if (pred_last_parsed.ok() && !IsAnyJumpOrReturnTopExpr(pred_last_parsed->pattern) &&
              pred_last_parsed->pattern != slot_pat_notes->pattern) {
            bool other_jumper_has_same_target_slot = false;
            const bool prev_last_has_reg_dead_reg_note = HasRegDeadRegNote(*pred_last_parsed);
            const bool target_is_use_bridge =
                !prev_last_has_reg_dead_reg_note &&
                !IsUncondJumpOrReturnOrTableJumpTopExpr(ft_last->pattern) &&
                out.rpo_blocks[target_b].successors.size() == 1 &&
                out.rpo_blocks[target_b].successors[0] == target_b + 1;
            if (!IsUncondJumpOrReturnOrTableJumpTopExpr(ft_last->pattern)) {
              for (size_t ob = 0; ob < out.rpo_blocks.size(); ++ob) {
                if (ob == b || out.rpo_blocks[ob].instructions.empty()) {
                  continue;
                }
                const auto& oblk = out.rpo_blocks[ob];
                bool jumps_to_shared_ret = false;
                for (size_t s : oblk.successors) {
                  if (s != ob + 1 &&
                      (s == target_b || (target_is_use_bridge && s == target_b + 1))) {
                    jumps_to_shared_ret = true;
                    break;
                  }
                }
                if (!jumps_to_shared_ret) {
                  continue;
                }
                auto ol = ParsePatternAndNotes(oblk.instructions.back());
                if (ol.ok() && ol->pattern.op == RtlOp::kSequence &&
                    ol->pattern.children.size() == 2 &&
                    ol->pattern.children[0].op == RtlOp::kJumpInsn &&
                    ol->pattern.children[1].flags.in_struct) {
                  auto os = RtlPatternAndNotes::FromSequenceSubInsn(ol->pattern.children[1]);
                  if (os.ok() && os->pattern == slot_pat_notes->pattern) {
                    other_jumper_has_same_target_slot = true;
                    break;
                  }
                }
              }
            }
            if (!other_jumper_has_same_target_slot) {
              target_is_shared_epilogue_jump = true;
            }
          }
        }
      }
    } else if (!is_flavour_4a_restored && !ft_has_any_bridge && !jump_sub.flags.unchanging &&
               !pred_of_target_starts_with_same_slot && ft_blk.successors.size() == 2 &&
               !ft_blk.instructions.empty() &&
               (out.rpo_blocks[target_b].successors.empty() ||
                (slot_sub.flags.in_struct && target_b == b + 2 && !ft_blk.has_label))) {
      const int slot_dst_reg = GetSingleSetDestRegNo(slot_pat_notes->pattern);
      const bool is_adjacent_in_struct =
          slot_sub.flags.in_struct && target_b == b + 2 && !ft_blk.has_label;
      const bool is_return_cond_ref =
          out.rpo_blocks[target_b].successors.empty() &&
          ExprReferencesRegInSrcOrMem(jump_pat_notes->pattern, slot_dst_reg);
      if (slot_dst_reg > 0 && !ExprHasMem(slot_pat_notes->pattern) &&
          (is_adjacent_in_struct || is_return_cond_ref)) {
        bool blk_defines_slot_reg_earlier = is_adjacent_in_struct && !is_return_cond_ref;
        for (size_t i = 0; !blk_defines_slot_reg_earlier && i + 1 < blk.instructions.size(); ++i) {
          auto bp = ParsePatternAndNotes(blk.instructions[i]);
          if (bp.ok() && ExprSetsOrClobbersReg(bp->pattern, slot_dst_reg)) {
            blk_defines_slot_reg_earlier = true;
            break;
          }
        }
        bool tgt_reads_slot_reg_first = is_return_cond_ref;
        if (!tgt_reads_slot_reg_first) {
          for (const std::string& ts : out.rpo_blocks[target_b].instructions) {
            auto tp = ParsePatternAndNotes(ts);
            if (!tp.ok()) {
              break;
            }
            if (ExprReferencesRegInSrcOrMem(tp->pattern, slot_dst_reg)) {
              tgt_reads_slot_reg_first = true;
              break;
            }
            if (ExprSetsOrClobbersReg(tp->pattern, slot_dst_reg)) {
              break;
            }
          }
        }
        bool ft_prefix_clean = blk_defines_slot_reg_earlier && tgt_reads_slot_reg_first;
        for (size_t i = 0; ft_prefix_clean && i + 1 < ft_blk.instructions.size(); ++i) {
          auto fp = ParsePatternAndNotes(ft_blk.instructions[i]);
          if (!fp.ok() || IsAnyJumpOrReturnTopExpr(fp->pattern) ||
              !ExtractCallSymbolFromInsnExpr(fp->pattern).empty() ||
              ExprReferencesRegInSrcOrMem(fp->pattern, slot_dst_reg) ||
              ExprSetsOrClobbersReg(fp->pattern, slot_dst_reg)) {
            ft_prefix_clean = false;
          }
        }
        if (ft_prefix_clean) {
          auto ft_last = ParsePatternAndNotes(ft_blk.instructions.back());
          if (ft_last.ok() && ft_last->pattern.op == RtlOp::kSequence &&
              ft_last->pattern.children.size() == 2 &&
              ft_last->pattern.children[0].op == RtlOp::kJumpInsn &&
              !ft_last->pattern.children[0].flags.unchanging) {
            auto ft_jump = RtlPatternAndNotes::FromSequenceSubInsn(ft_last->pattern.children[0]);
            auto ft_slot = RtlPatternAndNotes::FromSequenceSubInsn(ft_last->pattern.children[1]);
            if (ft_jump.ok() && ft_slot.ok() && IsCondJumpExpr(ft_jump->pattern) &&
                !ExprReferencesRegInSrcOrMem(ft_jump->pattern, slot_dst_reg) &&
                !ExprReferencesRegInSrcOrMem(ft_slot->pattern, slot_dst_reg) &&
                ExprSetsOrClobbersReg(ft_slot->pattern, slot_dst_reg)) {
              target_is_shared_epilogue_jump = true;
            }
          }
        }
      }
    }
    // `reorg.c:3320, 3375-3377, 3994-4035, 4330-4332`: `fill_eager_delay_slots`
    // can never emit a non-annulled `INSN_FROM_TARGET_P` (`insn/s`) slot when:
    //  (1) `slot` traps or stores memory (`other_needed->memory == 1`),
    //  (2) `slot` writes a register live and untouched on the fallthrough
    //      thread (including across a note-only bridge), or
    //  (3) `blk` still contains an earlier `fill_simple_delay_slots` candidate
    //      for `jump_pat_notes` (so the branch could never have reached
    //      `fill_eager_delay_slots` unfilled, and `fill_simple_delay_slots`
    //      never sets `INSN_FROM_TARGET_P` on a conditional branch).
    // When `target_b` cannot supply a delay slot for a bare `j target_b`, the
    // only GCC source is `relax_delay_slots` (`reorg.c:3994-4035`) inverting a
    // `fill_simple_delay_slots`-filled conditional branch around `j target_b`
    // and flipping `INSN_FROM_TARGET_P`.
    if (!target_is_trailing_empty_return_label && !target_is_shared_epilogue_jump &&
        !is_flavour_4a_restored && slot_sub.flags.in_struct && !jump_sub.flags.unchanging &&
        !pred_of_target_starts_with_same_slot && !pred_of_target_ends_with_same_slot &&
        !PatternsConflictForReorg(slot_pat_notes->pattern, jump_pat_notes->pattern)) {
      const bool slot_traps_or_stores_mem =
          PatternMayTrapForReorg(slot_pat_notes->pattern) ||
          (slot_pat_notes->pattern.IsSet() && slot_pat_notes->pattern.SetDest().IsMem());
      const size_t live_check_b = eff_ft_b;
      bool slot_live_untouched_on_ft = false;
      if (!slot_traps_or_stores_mem && live_check_b < out.rpo_blocks.size() &&
          IsAnyDefinedHardRegLiveAtBlockEntry(out, slot_pat_notes->pattern, live_check_b)) {
        std::vector<int> slot_dst_regs;
        if (slot_pat_notes->pattern.IsSet()) {
          const RtlExpr& dst = slot_pat_notes->pattern.SetDest();
          if (dst.IsReg() && !dst.IsArgPointerReg() && dst.RegNo() > 0) {
            slot_dst_regs.push_back(dst.RegNo());
          } else if (dst.op == RtlOp::kSubreg && !dst.children.empty() && dst.children[0].IsReg() &&
                     !dst.children[0].IsArgPointerReg()) {
            const int tr = TrueRegnum(dst);
            if (tr > 0) {
              slot_dst_regs.push_back(tr);
            }
          }
        }
        bool ft_modifies_slot_dst = slot_dst_regs.empty();
        if (!ft_has_any_bridge) {
          for (const std::string& fs : ft_blk.instructions) {
            if (ft_modifies_slot_dst) {
              break;
            }
            auto fp = ParsePatternAndNotes(fs);
            if (!fp.ok() || !ExtractCallSymbolFromInsnExpr(fp->pattern).empty()) {
              ft_modifies_slot_dst = true;
              break;
            }
            for (int r : slot_dst_regs) {
              if (ExprSetsOrClobbersReg(fp->pattern, r)) {
                ft_modifies_slot_dst = true;
                break;
              }
            }
          }
        }
        slot_live_untouched_on_ft = !ft_modifies_slot_dst;
      }
      const MipsDelaySlotOptions branch_opts =
          MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kBranch);
      const bool has_competing_simple_candidate =
          HasBackwardSimpleDelaySlotCandidate(blk, jump_pat_notes->pattern, branch_opts);
      if (slot_traps_or_stores_mem || slot_live_untouched_on_ft || has_competing_simple_candidate) {
        const auto cur_preds = BuildPredecessors(out);
        const MipsDelaySlotOptions jump_opts =
            MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kJump);
        if (!CanThreadSupplyDelaySlot(out, cur_preds, target_b, b, jump_opts)) {
          target_is_shared_epilogue_jump = true;
        }
      }
    }
    if (!target_is_trailing_empty_return_label && !target_is_shared_epilogue_jump) {
      ++b;
      continue;
    }

    if (IsFallthroughFirstActiveRedundantInPredecessor(blk, eff_ft_blk, slot_pat_notes->pattern)) {
      ++b;
      continue;
    }

    if (!TryInvertCondJumpExpr(&jump_pat_notes->pattern)) {
      ++b;
      continue;
    }

    RtlFlags new_slot_flags = slot_sub.flags;
    new_slot_flags.in_struct = false;
    blk.instructions.back() =
        MakeJumpSequenceString(*jump_pat_notes, *slot_pat_notes, jump_sub.flags, new_slot_flags);

    // Check if `ft_blk` starts with leading `(note ...)` instructions before
    // a conditional `SEQUENCE`, where deleting the bare unconditional jump in
    // `reorg.c:3994-4035` merged those notes onto the front of `ft_blk`
    // ahead of the original fallthrough `code_label`.
    size_t leading_notes = 0;
    if (!target_is_trailing_empty_return_label) {
      while (leading_notes < out.rpo_blocks[fallthrough_b].instructions.size()) {
        auto p = ParsePatternAndNotes(out.rpo_blocks[fallthrough_b].instructions[leading_notes]);
        if (p.ok() && p->pattern.op == RtlOp::kNote) {
          ++leading_notes;
        } else {
          break;
        }
      }
    }
    auto ft_last_check = ParsePatternAndNotes(out.rpo_blocks[fallthrough_b].instructions.back());
    const bool split_leading_notes =
        (!ft_has_any_bridge && !target_is_trailing_empty_return_label && leading_notes >= 2 &&
         leading_notes < out.rpo_blocks[fallthrough_b].instructions.size() && ft_last_check.ok() &&
         ft_last_check->pattern.op == RtlOp::kSequence &&
         IsCondJumpExpr(ft_last_check->pattern.children[0].children[0]));

    b = RestoreBranchAroundJumpTrampoline(&out, &flavour_4a_restored_blocks, prov, b, fallthrough_b,
                                          target_b, bridge_kind, split_leading_notes,
                                          leading_notes);
  }
}

// Pass 4: Invert Category 5 (`reorg.c:3830-3852`, Subcase I.3: bare
// conditional jump in `b` followed by bare unconditional jump in `b + 1` where
// `0 < mostly_true_jump (other, ...)` caused `relax_delay_slots` to invert `b`
// and swap targets with `b + 1`).
void InvertMostlyTrueBareCondUncondSwap(RtlControlFlowGraph* out_ptr,
                                        const CompilationProfile& profile,
                                        bool cfg_has_any_sequence, BlockProvenance* prov) {
  RtlControlFlowGraph& out = *out_ptr;
  auto preds = BuildPredecessors(out);
  const MipsDelaySlotOptions branch_opts =
      MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kBranch);
  const MipsDelaySlotOptions jump_opts =
      MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kJump);
  const bool has_unfilled_trivial_simple =
      !cfg_has_any_sequence && HasAnyUnfilledTrivialSimpleDelaySlot(out, profile);
  for (size_t b = 0; b + 1 < out.rpo_blocks.size(); ++b) {
    const size_t num_blocks = out.rpo_blocks.size();
    auto& blk = out.rpo_blocks[b];
    auto& next_blk = out.rpo_blocks[b + 1];
    if (blk.instructions.empty() || blk.successors.size() != 2 || next_blk.has_label ||
        preds[b + 1].size() != 1 || preds[b + 1][0] != b || next_blk.instructions.size() != 1 ||
        next_blk.successors.size() != 1) {
      continue;
    }
    const size_t t1 = (blk.successors[0] == b + 1) ? blk.successors[1] : blk.successors[0];
    const size_t t2 = next_blk.successors[0];
    const bool surviving_jump_to_next = (t2 == b + 2);
    // `reorg.c:3775-3780, 3788-3819` precede `reorg.c:3830-3852`, so `t1` may
    // not target `b + 2`; however `t2 == b + 2` arises when `reorg.c:3769-3783`
    // threads `b + 1` past an intervening hop trampoline `b + 2: j t1` (deleting
    // the hop) and then `reorg.c:3830-3852` swaps `b` and `b + 1` in one pass.
    if (t1 == t2 || t1 == b + 2 || t1 >= num_blocks || t2 >= num_blocks) {
      continue;
    }
    auto b_last = ParsePatternAndNotes(blk.instructions.back());
    auto next_only = ParsePatternAndNotes(next_blk.instructions[0]);
    if (!b_last.ok() || !next_only.ok() || !IsCondJumpExpr(b_last->pattern) ||
        !IsSimpleUncondJumpExpr(next_only->pattern)) {
      continue;
    }
    RtlPatternAndNotes candidate_b_last = *b_last;
    if (!TryInvertCondJumpExpr(&candidate_b_last.pattern)) {
      continue;
    }
    const RtlExpr* b_ite = GetCondJumpIfThenElse(b_last->pattern);
    const bool compares_against_zero =
        b_ite != nullptr && b_ite->children[0].children.size() == 2 &&
        b_ite->children[0].children[1].IsConstInt() && b_ite->children[0].children[1].IntVal() == 0;
    const bool dbr_feasible =
        (cfg_has_any_sequence || !has_unfilled_trivial_simple) &&
        !HasBackwardSimpleDelaySlotCandidate(blk, b_last->pattern, branch_opts) &&
        (surviving_jump_to_next || !CanThreadSupplyDelaySlot(out, preds, t1, b, jump_opts));
    // Pre-image check (`reorg.c:3835`): `relax_delay_slots` swaps when
    // `0 < mostly_true_jump (other, ...)`. Checking `candidate_b_last > 0`
    // is idempotent whenever `b_last <= 0`, and preserves the exact single-pass
    // involution when both `t1` and `t2` are `NOTE_INSN_LOOP_BEG` targets.
    if (dbr_feasible && (surviving_jump_to_next || compares_against_zero || t1 <= b || t2 <= b) &&
        MostlyTrueJumpScore(out, b, candidate_b_last.pattern, t2) > 0) {
      if (surviving_jump_to_next) {
        const size_t shifted_t1 = (t1 >= b + 2) ? (t1 + 1) : t1;
        const size_t shifted_t2 = b + 3;
        RtlBasicBlock hop_blk;
        hop_blk.has_label = true;
        hop_blk.has_trailing_barrier = true;
        hop_blk.instructions.push_back(
            RtlExpr::MakeSet(RtlExpr::MakePc(), RtlExpr::MakeSymbolicLabelRef("L0"))
                .ToGccPrintRtlString());
        hop_blk.successors = {shifted_t1};
        InsertBlockAt(&out, b + 2, std::move(hop_blk), prov, (*prov)[b]);
        out.rpo_blocks[b].instructions.back() = candidate_b_last.ToGccPrintRtlString();
        out.rpo_blocks[b].successors = {shifted_t2, b + 1};
        out.rpo_blocks[b + 1].successors = {b + 2};
        out.rpo_blocks[shifted_t2].has_label = true;
        out.rpo_blocks[shifted_t1].has_label = true;
        preds = BuildPredecessors(out);
        b += 2;
      } else {
        blk.instructions.back() = candidate_b_last.ToGccPrintRtlString();
        blk.successors = {t2, b + 1};
        next_blk.successors = {t1};
        out.rpo_blocks[t2].has_label = true;
        out.rpo_blocks[t1].has_label = true;
      }
    }
  }
}

// Pass 5 (7b): Un-thread conditional jumps through a labeled trampoline block
// (`reorg.c:3769-3783, 3884-3899`, `follow_jumps`).
void UnthreadJumpsThroughOrphanedTrampoline(RtlControlFlowGraph* out_ptr) {
  RtlControlFlowGraph& out = *out_ptr;
  const auto preds = BuildPredecessors(out);
  const size_t num_blocks = out.rpo_blocks.size();
  for (size_t tramp_b = 1; tramp_b < num_blocks; ++tramp_b) {
    const auto& tramp_blk = out.rpo_blocks[tramp_b];
    if (tramp_blk.has_label || preds[tramp_b].size() != 1 || preds[tramp_b][0] != tramp_b - 1 ||
        tramp_blk.instructions.size() != 1 || tramp_blk.successors.size() != 1) {
      continue;
    }
    const size_t final_b = tramp_blk.successors[0];
    if (final_b <= tramp_b + 1 || final_b >= num_blocks) {
      continue;
    }
    auto tramp_insn = ParsePatternAndNotes(tramp_blk.instructions[0]);
    if (!tramp_insn.ok() || !IsSimpleUncondJumpExpr(tramp_insn->pattern)) {
      continue;
    }
    const auto& prev_blk = out.rpo_blocks[tramp_b - 1];
    if (prev_blk.instructions.empty() || prev_blk.successors.size() != 2) {
      continue;
    }
    auto prev_last = ParsePatternAndNotes(prev_blk.instructions.back());
    if (!prev_last.ok() || prev_last->pattern.op != RtlOp::kSequence ||
        prev_last->pattern.children.size() != 2 ||
        prev_last->pattern.children[0].op != RtlOp::kJumpInsn ||
        !prev_last->pattern.children[0].flags.unchanging ||
        prev_last->pattern.children[0].children.empty() ||
        !IsCondJumpExpr(prev_last->pattern.children[0].children[0])) {
      continue;
    }
    for (size_t b = 0; b + 1 < tramp_b; ++b) {
      auto& blk = out.rpo_blocks[b];
      if (blk.instructions.empty() || blk.successors.size() != 2) {
        continue;
      }
      auto b_last = ParsePatternAndNotes(blk.instructions.back());
      if (!b_last.ok() || b_last->pattern.op != RtlOp::kSequence ||
          b_last->pattern.children.size() != 2 ||
          b_last->pattern.children[0].op != RtlOp::kJumpInsn ||
          b_last->pattern.children[0].flags.unchanging ||
          b_last->pattern.children[0].children.empty() ||
          !IsCondJumpExpr(b_last->pattern.children[0].children[0])) {
        continue;
      }
      for (size_t& succ : blk.successors) {
        if (succ == final_b && succ != b + 1) {
          succ = tramp_b;
          out.rpo_blocks[tramp_b].has_label = true;
        }
      }
    }
  }
}

// Mirrors `reorg.c:2050-2120, 3442-3448, 3903-3915`: when a non-annulled
// conditional branch `src_b` target-stole `shared_b[0]` from `shared_b`
// (leaving `shared_b` ahead of `after_b = shared_b + 1`), and later jumpers `p`
// in `(src_b, shared_b)` skipped past `shared_b` via `redundant_insn` (which
// clears `INSN_FROM_TARGET_P` on `src_b`'s slot at `reorg.c:2109` and may or may
// not leave `shared_b` orphaned), restore `src_b`'s `in_struct` bit and
// re-vector the matching jumpers `p` back to `shared_b`.
void RestoreRedundantInsnOrphanedTargetBlocks(RtlControlFlowGraph* out_ptr) {
  RtlControlFlowGraph& out = *out_ptr;
  const auto preds = BuildPredecessors(out);
  for (size_t orphan_b = 1; orphan_b + 1 < out.rpo_blocks.size(); ++orphan_b) {
    auto& orphan_blk = out.rpo_blocks[orphan_b];
    const bool is_orphaned = !orphan_blk.has_label && preds[orphan_b].empty();
    if (orphan_blk.instructions.size() != 1 || orphan_blk.successors.size() != 1 ||
        orphan_blk.successors[0] != orphan_b + 1) {
      continue;
    }
    auto orphan_pn = ParsePatternAndNotes(orphan_blk.instructions[0]);
    if (!orphan_pn.ok() || orphan_pn->pattern.op == RtlOp::kSequence ||
        orphan_pn->pattern.op == RtlOp::kNote || orphan_pn->pattern.op == RtlOp::kUse ||
        orphan_pn->pattern.op == RtlOp::kClobber || IsAnyJumpOrReturnTopExpr(orphan_pn->pattern)) {
      continue;
    }
    const size_t after_b = orphan_b + 1;
    std::vector<int> orphan_regs;
    CollectRegs(orphan_pn->pattern, &orphan_regs);
    const bool orphan_has_mem = ExprHasMem(orphan_pn->pattern);
    const bool orphan_is_volatile = ExprHasVolatileOrAsm(orphan_pn->pattern);
    // Mirrors `reorg.c:2042-2044, 2080, 2117, 2135` (`redundant_insn`): stop on
    // any direct/indirect call, volatile/asm node, memory write (when `orphan`
    // accesses memory), any memory access (when `orphan` is volatile), or write
    // to any register referenced by `orphan`.
    auto block_clobbers_orphan = [&](const RtlBasicBlock& blk) -> bool {
      for (const std::string& raw : blk.instructions) {
        auto parsed = ParsePatternAndNotes(raw);
        if (!parsed.ok()) return true;
        const RtlExpr& pat = parsed->pattern;
        if (pat.op == RtlOp::kNote || pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber) {
          continue;
        }
        auto check_expr = [&](const RtlExpr& e) -> bool {
          if (ContainsCallInExpr(e) || ExprHasVolatileOrAsm(e)) return true;
          if (orphan_is_volatile && ExprHasMem(e)) return true;
          if (orphan_has_mem && ExprWritesMem(e)) return true;
          for (int r : orphan_regs) {
            if (ExprSetsOrClobbersReg(e, r)) return true;
          }
          return false;
        };
        if (pat.op == RtlOp::kSequence) {
          for (const RtlExpr& sub : pat.children) {
            auto sp = RtlPatternAndNotes::FromSequenceSubInsn(sub);
            if (!sp.ok() || check_expr(sp->pattern)) return true;
          }
        } else if (check_expr(pat)) {
          return true;
        }
      }
      return false;
    };
    for (size_t src_b = 0; src_b < orphan_b; ++src_b) {
      const auto& blk = out.rpo_blocks[src_b];
      if (blk.instructions.empty() || blk.successors.size() != 2) {
        continue;
      }
      const size_t tgt_b = (blk.successors[0] == src_b + 1) ? blk.successors[1] : blk.successors[0];
      if (tgt_b != after_b) {
        continue;
      }
      auto last = ParsePatternAndNotes(blk.instructions.back());
      if (!last.ok() || last->pattern.op != RtlOp::kSequence ||
          last->pattern.children.size() != 2 || last->pattern.children[0].op != RtlOp::kJumpInsn ||
          last->pattern.children[0].flags.unchanging ||
          last->pattern.children[1].op != RtlOp::kInsn ||
          last->pattern.children[1].flags.in_struct) {
        continue;
      }
      auto jpn = RtlPatternAndNotes::FromSequenceSubInsn(last->pattern.children[0]);
      auto spn = RtlPatternAndNotes::FromSequenceSubInsn(last->pattern.children[1]);
      if (!jpn.ok() || !spn.ok() || !IsCondJumpExpr(jpn->pattern) ||
          spn->pattern != orphan_pn->pattern) {
        continue;
      }
      std::vector<size_t> redirect_jumpers;
      if (is_orphaned) {
        for (size_t p = src_b + 1; p < orphan_b; ++p) {
          const auto& pblk = out.rpo_blocks[p];
          bool targets_after = false;
          for (size_t s : pblk.successors) {
            if (s == after_b) {
              targets_after = true;
              break;
            }
          }
          if (!targets_after || pblk.instructions.empty()) {
            continue;
          }
          auto plast = ParsePatternAndNotes(pblk.instructions.back());
          if (plast.ok() && plast->pattern.op == RtlOp::kSequence &&
              plast->pattern.children.size() == 2) {
            auto pslot = RtlPatternAndNotes::FromSequenceSubInsn(plast->pattern.children[1]);
            if (pslot.ok() && pslot->pattern == orphan_pn->pattern) {
              continue;
            }
          }
          redirect_jumpers.push_back(p);
        }
      } else {
        // Non-orphaned `shared_b` still has other predecessors: strictly mirror
        // `reorg.c:2050-2120` (`redundant_insn` backward scan stops at labels,
        // barriers, calls, or any clobber of `orphan_pn`'s registers).
        for (size_t p = src_b + 1; p < orphan_b; ++p) {
          const auto& pblk = out.rpo_blocks[p];
          if (pblk.has_label || preds[p].size() != 1 || preds[p][0] != p - 1 ||
              pblk.instructions.empty() || block_clobbers_orphan(pblk)) {
            break;
          }
          const bool targets_after = std::find(pblk.successors.begin(), pblk.successors.end(),
                                               after_b) != pblk.successors.end();
          auto plast = ParsePatternAndNotes(pblk.instructions.back());
          bool p_has_same_slot = false;
          bool p_ends_uncond = false;
          if (plast.ok() && plast->pattern.op == RtlOp::kSequence &&
              plast->pattern.children.size() == 2) {
            auto pjump = RtlPatternAndNotes::FromSequenceSubInsn(plast->pattern.children[0]);
            auto pslot = RtlPatternAndNotes::FromSequenceSubInsn(plast->pattern.children[1]);
            p_has_same_slot = pslot.ok() && pslot->pattern == orphan_pn->pattern;
            p_ends_uncond = pjump.ok() && IsUncondJumpOrReturnOrTableJumpTopExpr(pjump->pattern);
          } else if (plast.ok()) {
            p_ends_uncond = IsUncondJumpOrReturnOrTableJumpTopExpr(plast->pattern);
          }
          if (targets_after && !p_has_same_slot) {
            redirect_jumpers.push_back(p);
          }
          if (p_ends_uncond) {
            break;
          }
        }
      }
      if (redirect_jumpers.empty()) {
        continue;
      }
      RtlFlags new_slot_flags = last->pattern.children[1].flags;
      new_slot_flags.in_struct = true;
      out.rpo_blocks[src_b].instructions.back() =
          MakeJumpSequenceString(*jpn, *spn, last->pattern.children[0].flags, new_slot_flags);
      orphan_blk.has_label = true;
      for (size_t p : redirect_jumpers) {
        for (size_t& s : out.rpo_blocks[p].successors) {
          if (s == after_b) {
            s = orphan_b;
          }
        }
      }
      break;
    }
  }
}

// Mirrors `reorg.c:2050-2135, 3349-3368, 3865-3870, 3994-4035`: when an earlier
// insn or non-annulled-from-target `SEQUENCE` slot in `b0` executes a pure
// non-RMW reg `SET` `S = (set (reg r) expr)` and a later unfilled conditional
// branch or simple unconditional jump `b1` in the same label-free fallthrough
// run (skipping annulled-from-target slots per `reorg.c:2115-2118`) lost `S`
// via `reorg.c:3865`, restore:
//  - Subcase A: un-invert `b0` around a trampoline and restore `S` at owned
//    consumer blocks (`b0_tgt`/`b1_tgt`, and `b1_ft` if it needs `S`).
//  - Subcase B: re-wrap `b1` with `S`, restore `S` at owned deleted successors
//    (`reorg.c:3361`), and unwrap `b0` if it targeted `b1 + 1`.
void RestoreRelaxedRedundantDeletedDelaySlots(RtlControlFlowGraph* out_ptr,
                                              const CompilationProfile& profile,
                                              BlockProvenance* prov) {
  RtlControlFlowGraph& out = *out_ptr;
  bool gp64 = false, fp64 = false;
  DetectMipsRegisterWidthFlags(out, &profile, &gp64, &fp64);
  const MipsDelaySlotOptions branch_opts = MakeMipsDelaySlotOptions(
      profile, MipsDelaySlotKind::kBranch, MipsDelaySlotAnnulMode::kNormal, gp64, fp64);
  const MipsDelaySlotOptions annul_false_opts = MakeMipsDelaySlotOptions(
      profile, MipsDelaySlotKind::kBranch, MipsDelaySlotAnnulMode::kAnnulFalse, gp64, fp64);
  const MipsDelaySlotOptions jump_opts = MakeMipsDelaySlotOptions(
      profile, MipsDelaySlotKind::kJump, MipsDelaySlotAnnulMode::kNormal, gp64, fp64);

  auto starts_with_pat = [](const RtlBasicBlock& blk, const RtlExpr& pat) {
    auto first = FirstRealActiveInsn(blk);
    return first.has_value() && *first == pat;
  };
  // Returns {state, idx}: >0 if `blk` reads `r` before def/clobber, <0 if def/clobber first.
  auto first_access = [&](const RtlBasicBlock& blk, int r) -> std::pair<int, size_t> {
    auto chk = [&](const RtlExpr& e) {
      return ExprReferencesRegInSrcOrMem(e, r)
                 ? 1
                 : ((ExprSetsOrClobbersReg(e, r) || ContainsCallInExpr(e)) ? -1 : 0);
    };
    for (size_t idx = 0; idx < blk.instructions.size(); ++idx) {
      auto pn = ParsePatternAndNotes(blk.instructions[idx]);
      if (!pn.ok()) return {-1, idx};
      if (IsMetaInsnOp(pn->pattern.op)) continue;
      if (pn->pattern.op != RtlOp::kSequence) {
        if (int st = chk(pn->pattern); st != 0) return {st, idx};
        continue;
      }
      for (const RtlExpr& sub : pn->pattern.children) {
        auto sp = RtlPatternAndNotes::FromSequenceSubInsn(sub);
        if (int st = sp.ok() ? chk(sp->pattern) : -1; st != 0) return {st, idx};
      }
    }
    return {0, blk.instructions.size()};
  };
  auto is_pure_non_rmw_set = [&](const RtlExpr& pat, int* out_r) {
    const int r = pat.IsSet() ? GetSingleSetDestRegNo(pat) : -1;
    if (r <= 0 || ExprHasMem(pat) || ExprHasVolatileOrAsm(pat) ||
        ExprReferencesRegInSrcOrMem(pat, r) || !IsEligibleForMipsDelaySlot(pat, branch_opts)) {
      return false;
    }
    *out_r = r;
    return true;
  };
  auto expr_clobbers = [](const RtlExpr& e, const std::vector<int>& regs) {
    return ContainsCallInExpr(e) || ExprHasVolatileOrAsm(e) ||
           std::any_of(regs.begin(), regs.end(),
                       [&](int r) { return ExprSetsOrClobbersReg(e, r); });
  };
  auto insn_clobbers = [&](const RtlExpr& p, const std::vector<int>& regs, bool skip_annul_tgt) {
    if (IsMetaInsnOp(p.op)) return false;
    if (p.op != RtlOp::kSequence) return expr_clobbers(p, regs);
    if (p.children.size() != 2 || p.children[0].op == RtlOp::kCallInsn) return true;
    for (size_t si = 0; si < 2; ++si) {
      if (si == 1 && skip_annul_tgt && p.children[0].flags.unchanging &&
          p.children[1].flags.in_struct) {
        continue;
      }
      auto sp = RtlPatternAndNotes::FromSequenceSubInsn(p.children[si]);
      if (!sp.ok() || expr_clobbers(sp->pattern, regs)) return true;
    }
    return false;
  };
  struct SourceCand {
    RtlExpr slot_pat;
    int dst_r = -1;
    bool from_cond_seq = false, b0_annulled = false, b0_in_struct = false;
    RtlPatternAndNotes b0_jpn;
    size_t b0_tgt = 0;
  };

  for (size_t b0 = 0; b0 + 1 < out.rpo_blocks.size(); ++b0) {
    const auto preds = BuildPredecessors(out);
    const RtlBasicBlock& b0_blk = out.rpo_blocks[b0];
    if (b0_blk.instructions.empty() || b0_blk.has_trailing_barrier) continue;
    std::vector<SourceCand> sources;
    auto b0_last = ParsePatternAndNotes(b0_blk.instructions.back());
    const RtlExpr* b0_ctrl = nullptr;
    if (b0_last.ok()) {
      const RtlExpr& lp = b0_last->pattern;
      if (lp.op == RtlOp::kSequence && lp.children.size() == 2 &&
          lp.children[0].op == RtlOp::kJumpInsn && !lp.children[0].children.empty()) {
        b0_ctrl = &lp.children[0].children[0];
        auto jpn = RtlPatternAndNotes::FromSequenceSubInsn(lp.children[0]);
        auto spn = RtlPatternAndNotes::FromSequenceSubInsn(lp.children[1]);
        int dst_r = -1;
        if (lp.children[1].op == RtlOp::kInsn &&
            !(lp.children[0].flags.unchanging && lp.children[1].flags.in_struct) &&
            b0_blk.successors.size() == 2 && jpn.ok() && spn.ok() && IsCondJumpExpr(jpn->pattern) &&
            is_pure_non_rmw_set(spn->pattern, &dst_r)) {
          sources.push_back(
              {spn->pattern, dst_r, true, lp.children[0].flags.unchanging,
               lp.children[1].flags.in_struct, *jpn,
               b0_blk.successors[0] == b0 + 1 ? b0_blk.successors[1] : b0_blk.successors[0]});
        }
      } else {
        b0_ctrl = &lp;
      }
    }
    // `reorg.c:2131-2132`: collect unclobbered standalone reg-`SET`s in `b0`.
    if (b0_ctrl == nullptr || !IsUncondJumpOrReturnOrTableJumpTopExpr(*b0_ctrl)) {
      for (size_t i = b0_blk.instructions.size(); i > 0; --i) {
        auto pn = ParsePatternAndNotes(b0_blk.instructions[i - 1]);
        if (!pn.ok() || ContainsCallInExpr(pn->pattern) || ExprHasVolatileOrAsm(pn->pattern)) break;
        int dst_r = -1;
        if (IsMetaInsnOp(pn->pattern.op) || pn->pattern.op == RtlOp::kSequence ||
            !is_pure_non_rmw_set(pn->pattern, &dst_r)) {
          continue;
        }
        std::vector<int> s_regs;
        CollectRegs(pn->pattern, &s_regs);
        bool ok = true;
        for (size_t j = i; j < b0_blk.instructions.size() && ok; ++j) {
          auto lpn = ParsePatternAndNotes(b0_blk.instructions[j]);
          ok = lpn.ok() && !insn_clobbers(lpn->pattern, s_regs, true);
        }
        if (ok && std::none_of(sources.begin(), sources.end(),
                               [&](const SourceCand& s) { return s.slot_pat == pn->pattern; })) {
          sources.push_back({pn->pattern, dst_r});
        }
      }
    }
    auto preds_subset = [&](size_t t, std::initializer_list<size_t> ok_preds) {
      return !preds[t].empty() && std::all_of(preds[t].begin(), preds[t].end(), [&](size_t p) {
        return std::find(ok_preds.begin(), ok_preds.end(), p) != ok_preds.end();
      });
    };

    bool inserted_block = false;
    for (const SourceCand& src : sources) {
      std::vector<int> s_regs;
      CollectRegs(src.slot_pat, &s_regs);
      const RtlExpr& s_pat = src.slot_pat;
      const std::string s_str = s_pat.ToGccPrintRtlString();
      const int dst_r = src.dst_r;
      for (size_t b1 = b0 + 1; b1 < out.rpo_blocks.size(); ++b1) {
        RtlBasicBlock& b1_blk = out.rpo_blocks[b1];
        if (b1_blk.has_label || preds[b1] != std::vector<size_t>{b1 - 1} ||
            b1_blk.instructions.empty()) {
          break;
        }
        bool clobbered = false;
        for (size_t i = 0; i + 1 < b1_blk.instructions.size() && !clobbered; ++i) {
          auto pn = ParsePatternAndNotes(b1_blk.instructions[i]);
          clobbered = !pn.ok() || insn_clobbers(pn->pattern, s_regs, false);
        }
        auto b1_last = ParsePatternAndNotes(b1_blk.instructions.back());
        if (clobbered || !b1_last.ok()) break;
        if (b1_last->pattern.op == RtlOp::kSequence) {
          if (b1_last->pattern.children.size() != 2 ||
              b1_last->pattern.children[0].children.empty() ||
              insn_clobbers(b1_last->pattern, s_regs, true) ||
              IsUncondJumpOrReturnOrTableJumpTopExpr(b1_last->pattern.children[0].children[0]) ||
              b1_blk.has_trailing_barrier) {
            break;
          }
          continue;
        }
        // `reorg.c:3865` runs before `reorg.c:3873`: also recover unfilled simple jumps.
        if (IsSimpleUncondJumpExpr(b1_last->pattern) && b1_blk.successors.size() == 1 &&
            b1_blk.successors[0] < out.rpo_blocks.size()) {
          if (!HasBackwardSimpleDelaySlotCandidate(b1_blk, b1_last->pattern, jump_opts) &&
              IsEligibleForMipsDelaySlot(s_pat, jump_opts) &&
              starts_with_pat(out.rpo_blocks[b1_blk.successors[0]], s_pat)) {
            b1_blk.instructions.back() = MakeJumpSequenceString(
                *b1_last,
                {s_pat, {{RtlMachineMode::kRegUnused, RtlOp::kExprList, s_pat.SetDest()}}});
          }
          break;
        }
        if (!IsCondJumpExpr(b1_last->pattern) || b1_blk.successors.size() != 2 ||
            b1 + 1 >= out.rpo_blocks.size() ||
            ExprReferencesRegInSrcOrMem(b1_last->pattern, dst_r) ||
            HasBackwardSimpleDelaySlotCandidate(b1_blk, b1_last->pattern, branch_opts)) {
          if (expr_clobbers(b1_last->pattern, s_regs) ||
              IsUncondJumpOrReturnOrTableJumpTopExpr(b1_last->pattern) ||
              b1_blk.has_trailing_barrier) {
            break;
          }
          continue;
        }
        const size_t b1_ft = b1 + 1;
        const size_t b1_tgt =
            (b1_blk.successors[0] == b1_ft) ? b1_blk.successors[1] : b1_blk.successors[0];
        if (b1_tgt >= out.rpo_blocks.size()) break;
        const bool ft_s = starts_with_pat(out.rpo_blocks[b1_ft], s_pat);
        const bool tgt_s = starts_with_pat(out.rpo_blocks[b1_tgt], s_pat);
        const auto [ft_st, ft_idx] = first_access(out.rpo_blocks[b1_ft], dst_r);
        const bool ft_reads = ft_st > 0;
        const bool tgt_reads = first_access(out.rpo_blocks[b1_tgt], dst_r).first > 0;
        const bool own_ft =
            !out.rpo_blocks[b1_ft].has_label && preds[b1_ft] == std::vector<size_t>{b1};

        // Subcase A: Pass-2 `relax_delay_slots` un-inversion witness.
        const auto tfirst = FirstRealActiveInsn(out.rpo_blocks[b1_tgt]);
        RtlPatternAndNotes inv_b0_jpn = src.b0_jpn;
        const bool ft_needs_s =
            !ft_s &&
            (ft_reads ||
             (ft_st == 0 && std::any_of(out.rpo_blocks[b1_ft].successors.begin(),
                                        out.rpo_blocks[b1_ft].successors.end(), [&](size_t s) {
                                          return s < out.rpo_blocks.size() && s != src.b0_tgt &&
                                                 s != b1_tgt &&
                                                 first_access(out.rpo_blocks[s], dst_r).first > 0;
                                        })));
        if (src.from_cond_seq && !src.b0_annulled && b1 == b0 + 1 && !tgt_s && tgt_reads &&
            tfirst.has_value() && IsEligibleForMipsDelaySlot(*tfirst, annul_false_opts) &&
            src.b0_tgt < out.rpo_blocks.size() && src.b0_tgt != b1 &&
            !starts_with_pat(out.rpo_blocks[src.b0_tgt], s_pat) &&
            first_access(out.rpo_blocks[src.b0_tgt], dst_r).first > 0 &&
            preds_subset(src.b0_tgt, {b0, b1, b1_ft}) && preds_subset(b1_tgt, {b0, b1, b1_ft}) &&
            (!ft_needs_s || own_ft) && TryInvertCondJumpExpr(&inv_b0_jpn.pattern)) {
          PrependInsnAfterNotes(&out.rpo_blocks[src.b0_tgt], s_str);
          if (b1_tgt != src.b0_tgt) PrependInsnAfterNotes(&out.rpo_blocks[b1_tgt], s_str);
          if (ft_needs_s) {
            if (ft_reads && ft_idx < out.rpo_blocks[b1_ft].instructions.size()) {
              out.rpo_blocks[b1_ft].instructions.insert(
                  out.rpo_blocks[b1_ft].instructions.begin() + static_cast<ptrdiff_t>(ft_idx),
                  s_str);
            } else {
              PrependInsnAfterNotes(&out.rpo_blocks[b1_ft], s_str);
            }
          }
          out.rpo_blocks[b0].instructions.back() = inv_b0_jpn.ToGccPrintRtlString();
          InsertBlockAt(&out, b0 + 1,
                        {.instructions = {RtlExpr::MakeSet(RtlExpr::MakePc(),
                                                           RtlExpr::MakeSymbolicLabelRef("L0"))
                                              .ToGccPrintRtlString()},
                         .successors = {src.b0_tgt >= b0 + 1 ? src.b0_tgt + 1 : src.b0_tgt},
                         .has_trailing_barrier = true},
                        prov, (*prov)[b0]);
          out.rpo_blocks[b0].successors = {b0 + 2, b0 + 1};
          out.rpo_blocks[b0 + 2].has_label = true;
          inserted_block = true;
          break;
        }

        // Subcase B: direct `reorg.c:3865` deleted delay slot (`reorg.c:3361` ownership).
        const bool b1_ft_only_b0_b1 =
            src.from_cond_seq && b1_ft == src.b0_tgt && preds_subset(b1_ft, {b0, b1});
        const bool tgt_del = !tgt_s && tgt_reads && preds[b1_tgt] == std::vector<size_t>{b1};
        const bool ft_del = !ft_s && ft_reads && (own_ft || (b1_ft_only_b0_b1 && tgt_del));
        const bool b0_no_bwd =
            src.from_cond_seq && !HasBackwardSimpleDelaySlotCandidate(
                                     out.rpo_blocks[b0], src.b0_jpn.pattern, branch_opts);
        if (ft_s || tgt_s || (b1_ft_only_b0_b1 && ft_del && tgt_del && b0_no_bwd)) {
          if (ft_del) PrependInsnAfterNotes(&out.rpo_blocks[b1_ft], s_str);
          if (tgt_del && b1_tgt != b1_ft) PrependInsnAfterNotes(&out.rpo_blocks[b1_tgt], s_str);
          RtlPatternAndNotes slot_b1{.pattern = s_pat};
          if (starts_with_pat(out.rpo_blocks[b1_ft], s_pat) &&
              starts_with_pat(out.rpo_blocks[b1_tgt], s_pat)) {
            slot_b1.reg_notes.push_back(
                {RtlMachineMode::kRegUnused, RtlOp::kExprList, s_pat.SetDest()});
          }
          b1_blk.instructions.back() = MakeJumpSequenceString(*b1_last, slot_b1);
          if (!src.b0_annulled && !src.b0_in_struct && ft_del && b1_ft_only_b0_b1 && b0_no_bwd) {
            out.rpo_blocks[b0].instructions.back() = src.b0_jpn.ToGccPrintRtlString();
            break;
          }
        }
        if (expr_clobbers(b1_last->pattern, s_regs) || b1_blk.has_trailing_barrier) break;
      }
      if (inserted_block) break;
    }
    if (inserted_block) ++b0;
  }
}

// `reorg.c:3940-3974, 4330-4332`: when a block `b` ends with a conditional
// branch `SEQUENCE` whose non-`in_struct` delay slot conflicts with the branch
// (proving `fill_eager_delay_slots` stole it from the fallthrough thread) yet
// `b` still contains an earlier `fill_simple_delay_slots` candidate before the
// branch's condition-chain prefix, `relax_delay_slots` deleted a jump-to-next
// and its target `CODE_LABEL`, merging the preceding block onto `b`. Restore
// the `CODE_LABEL` barrier by splitting `b` ahead of the condition-chain prefix
// and wrapping the prefix's last instruction in a `(jump L_next)` `SEQUENCE`.
void SplitMergedDeadLabelBeforeFallthroughStolenCondBranch(RtlControlFlowGraph* out_ptr,
                                                           const CompilationProfile& profile,
                                                           BlockProvenance* prov) {
  RtlControlFlowGraph& out = *out_ptr;
  const MipsDelaySlotOptions branch_opts =
      MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kBranch);
  const MipsDelaySlotOptions jump_opts =
      MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kJump);

  size_t b = 0;
  while (b < out.rpo_blocks.size()) {
    auto& blk = out.rpo_blocks[b];
    if (blk.instructions.size() < 2 || blk.successors.size() != 2) {
      ++b;
      continue;
    }
    auto last_parsed = ParsePatternAndNotes(blk.instructions.back());
    if (!last_parsed.ok() || last_parsed->pattern.op != RtlOp::kSequence ||
        last_parsed->pattern.children.size() != 2 ||
        last_parsed->pattern.children[0].op != RtlOp::kJumpInsn) {
      ++b;
      continue;
    }
    const bool slot_from_target = last_parsed->pattern.children[1].flags.in_struct;
    const bool jump_is_annulled = last_parsed->pattern.children[0].flags.unchanging;
    auto jump_pn = RtlPatternAndNotes::FromSequenceSubInsn(last_parsed->pattern.children[0]);
    auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(last_parsed->pattern.children[1]);
    if (!jump_pn.ok() || !slot_pn.ok() || !IsCondJumpExpr(jump_pn->pattern) ||
        blk.successors[0] == blk.successors[1] ||
        (!PatternsConflictForReorg(slot_pn->pattern, jump_pn->pattern) && !slot_from_target) ||
        (!jump_is_annulled && slot_from_target &&
         !PatternsConflictForReorg(slot_pn->pattern, jump_pn->pattern) &&
         b + 1 < out.rpo_blocks.size() &&
         IsFallthroughFirstActiveRedundantInPredecessor(blk, out.rpo_blocks[b + 1],
                                                        slot_pn->pattern)) ||
        !HasBackwardSimpleDelaySlotCandidate(blk, jump_pn->pattern, branch_opts)) {
      ++b;
      continue;
    }

    std::vector<int> needed_regs;
    jump_pn->pattern.Visit([&](const RtlExpr& e) {
      if (e.IsReg() && !e.IsArgPointerReg()) {
        const int r = e.RegNo();
        if (r > 0 && r != 29 && r != 30 &&
            std::find(needed_regs.begin(), needed_regs.end(), r) == needed_regs.end()) {
          needed_regs.push_back(r);
        }
      }
    });

    size_t split_idx = blk.instructions.size() - 1;
    while (split_idx > 0) {
      auto p = ParsePatternAndNotes(blk.instructions[split_idx - 1]);
      if (!p.ok()) {
        break;
      }
      if (p->pattern.op == RtlOp::kNote) {
        --split_idx;
        continue;
      }
      bool feeds_needed = false;
      for (int r : needed_regs) {
        if (ExprSetsOrClobbersReg(p->pattern, r)) {
          feeds_needed = true;
          break;
        }
      }
      if (!feeds_needed) {
        break;
      }
      needed_regs.erase(std::remove_if(needed_regs.begin(), needed_regs.end(),
                                       [&](int r) { return ExprSetsOrClobbersReg(p->pattern, r); }),
                        needed_regs.end());
      p->pattern.Visit([&](const RtlExpr& e) {
        if (e.IsReg() && !e.IsArgPointerReg()) {
          const int r = e.RegNo();
          if (r > 0 && r != 29 && r != 30 && ExprReferencesRegInSrcOrMem(p->pattern, r) &&
              std::find(needed_regs.begin(), needed_regs.end(), r) == needed_regs.end()) {
            needed_regs.push_back(r);
          }
        }
      });
      --split_idx;
    }
    if (split_idx == 0 || split_idx >= blk.instructions.size()) {
      ++b;
      continue;
    }

    auto pre_last = ParsePatternAndNotes(blk.instructions[split_idx - 1]);
    if (!pre_last.ok() || pre_last->pattern.op == RtlOp::kNote ||
        pre_last->pattern.op == RtlOp::kSequence || IsAnyJumpOrReturnTopExpr(pre_last->pattern) ||
        HasRegDeadRegNote(*pre_last) || !IsEligibleForMipsDelaySlot(pre_last->pattern, jump_opts) ||
        (slot_from_target && !PatternsConflictForReorg(slot_pn->pattern, jump_pn->pattern) &&
         PatternsConflictForReorg(pre_last->pattern, slot_pn->pattern))) {
      ++b;
      continue;
    }
    // `reorg.c:3528-3586`: an opposite-arithmetic compensation `(set r (+ r C))`
    // inserted at the start of fallthrough block `b` by `fill_eager_delay_slots`
    // on `b - 1`'s target-stolen `(set r (+ r -C))` did not exist during
    // `fill_simple_delay_slots` and must not be split as a merged predecessor.
    if (split_idx == 1 && b > 0 && pre_last->pattern.IsSet() &&
        pre_last->pattern.SetDest().IsReg() && !pre_last->pattern.SetDest().IsArgPointerReg() &&
        pre_last->pattern.SetSrc().op == RtlOp::kPlus &&
        pre_last->pattern.SetSrc().children.size() == 2 &&
        pre_last->pattern.SetSrc().children[0].IsReg() &&
        pre_last->pattern.SetSrc().children[0].RegNo() == pre_last->pattern.SetDest().RegNo() &&
        pre_last->pattern.SetSrc().children[1].IsConstInt() &&
        !out.rpo_blocks[b - 1].instructions.empty()) {
      auto prev_last = ParsePatternAndNotes(out.rpo_blocks[b - 1].instructions.back());
      if (prev_last.ok() && prev_last->pattern.op == RtlOp::kSequence &&
          prev_last->pattern.children.size() == 2 &&
          prev_last->pattern.children[1].flags.in_struct) {
        auto prev_slot = RtlPatternAndNotes::FromSequenceSubInsn(prev_last->pattern.children[1]);
        if (prev_slot.ok() && prev_slot->pattern.IsSet() && prev_slot->pattern.SetDest().IsReg() &&
            prev_slot->pattern.SetDest().RegNo() == pre_last->pattern.SetDest().RegNo() &&
            prev_slot->pattern.SetSrc().op == RtlOp::kPlus &&
            prev_slot->pattern.SetSrc().children.size() == 2 &&
            prev_slot->pattern.SetSrc().children[0].IsReg() &&
            prev_slot->pattern.SetSrc().children[0].RegNo() ==
                pre_last->pattern.SetDest().RegNo() &&
            prev_slot->pattern.SetSrc().children[1].IsConstInt() &&
            prev_slot->pattern.SetSrc().children[1].int_val ==
                -pre_last->pattern.SetSrc().children[1].int_val) {
          ++b;
          continue;
        }
      }
    }

    RtlBasicBlock post_blk;
    post_blk.id = static_cast<uint32_t>(b + 1);
    post_blk.has_label = true;
    post_blk.has_trailing_barrier = blk.has_trailing_barrier;
    post_blk.instructions.assign(blk.instructions.begin() + static_cast<ptrdiff_t>(split_idx),
                                 blk.instructions.end());
    for (size_t s : blk.successors) {
      post_blk.successors.push_back((s >= b + 1) ? (s + 1) : s);
    }

    blk.instructions.erase(blk.instructions.begin() + static_cast<ptrdiff_t>(split_idx),
                           blk.instructions.end());
    blk.has_trailing_barrier = true;
    RtlPatternAndNotes jump_pat_notes;
    jump_pat_notes.pattern =
        RtlExpr::MakeSet(RtlExpr::MakePc(), RtlExpr::MakeSymbolicLabelRef("L0"));
    blk.instructions.back() = MakeJumpSequenceString(jump_pat_notes, *pre_last);

    InsertBlockAt(&out, b + 1, std::move(post_blk), prov, (*prov)[b]);
    out.rpo_blocks[b].successors = {b + 1};
    b += 2;
  }
}

// `reorg.c:3940-3974`: when `relax_delay_slots` deletes an unconditional
// jump-to-next `SEQUENCE` whose target `CODE_LABEL` had `LABEL_NUSES == 1`, it
// re-emits the delay-slot instruction standalone (keeping its
// `(REG_DEAD (const_int 0))` note from `reorg.c:918-920`) and deletes the dead
// label, merging the unpacked instruction onto the front of the following block.
// Split the block right after that instruction and re-wrap it in an
// unconditional jump-to-next `SEQUENCE` so `InvertFillSimpleDelaySlots` and
// replay `fill_simple_delay_slots` reproduce the `(REG_DEAD (const_int 0))`.
void SplitMergedMidBlockRelaxedZeroDeadJumpToNext(RtlControlFlowGraph* out_ptr,
                                                  const CompilationProfile& profile,
                                                  BlockProvenance* prov) {
  RtlControlFlowGraph& out = *out_ptr;
  const MipsDelaySlotOptions jump_opts =
      MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kJump);
  size_t b = 0;
  while (b < out.rpo_blocks.size()) {
    auto& blk = out.rpo_blocks[b];
    if (blk.instructions.size() < 2) {
      ++b;
      continue;
    }
    std::optional<size_t> split_idx;
    RtlPatternAndNotes slot_pn;
    bool seen_non_note = false;
    for (size_t i = 0; i + 1 < blk.instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        seen_non_note = true;
        continue;
      }
      if (parsed->pattern.op == RtlOp::kNote) {
        continue;
      }
      const bool is_first_non_note = !seen_non_note;
      seen_non_note = true;
      if (parsed->pattern.op == RtlOp::kSequence || parsed->pattern.op == RtlOp::kUse ||
          parsed->pattern.op == RtlOp::kClobber || IsAnyJumpOrReturnTopExpr(parsed->pattern) ||
          !ExtractCallSymbolFromInsnExpr(parsed->pattern).empty()) {
        continue;
      }
      if (HasRegDeadConstZeroNote(*parsed) &&
          IsEligibleForMipsDelaySlot(parsed->pattern, jump_opts)) {
        if (is_first_non_note) {
          // Do not split a redundant target-head instruction just restored by
          // `RestoreRelaxedTargetBlockRedundantInsns` (`reorg.c:3903-3915`),
          // which inserts at the first non-`NOTE` instruction in `blk`.
          const auto cur_preds = BuildPredecessors(out);
          if (cur_preds[b].size() == 1 && !out.rpo_blocks[cur_preds[b][0]].instructions.empty()) {
            auto pred_last =
                ParsePatternAndNotes(out.rpo_blocks[cur_preds[b][0]].instructions.back());
            if (pred_last.ok() && pred_last->pattern.op == RtlOp::kSequence &&
                pred_last->pattern.children.size() == 2 &&
                !pred_last->pattern.children[0].flags.unchanging) {
              auto pred_slot =
                  RtlPatternAndNotes::FromSequenceSubInsn(pred_last->pattern.children[1]);
              if (pred_slot.ok() && pred_slot->pattern == parsed->pattern &&
                  HasRegDeadConstZeroNote(*pred_slot)) {
                continue;
              }
            }
          }
        }
        split_idx = i;
        slot_pn = std::move(*parsed);
        break;
      }
    }
    if (!split_idx.has_value()) {
      ++b;
      continue;
    }
    const size_t cut = *split_idx + 1;
    RtlBasicBlock post_blk;
    post_blk.id = static_cast<uint32_t>(b + 1);
    post_blk.has_label = true;
    post_blk.has_trailing_barrier = blk.has_trailing_barrier;
    post_blk.instructions.assign(blk.instructions.begin() + static_cast<ptrdiff_t>(cut),
                                 blk.instructions.end());
    for (size_t s : blk.successors) {
      post_blk.successors.push_back((s >= b + 1) ? (s + 1) : s);
    }
    for (size_t t : blk.addr_vec_targets) {
      post_blk.addr_vec_targets.push_back((t >= b + 1) ? (t + 1) : t);
    }

    blk.instructions.erase(blk.instructions.begin() + static_cast<ptrdiff_t>(cut),
                           blk.instructions.end());
    blk.addr_vec_targets.clear();
    blk.has_trailing_barrier = true;
    RtlPatternAndNotes jump_pat_notes;
    jump_pat_notes.pattern =
        RtlExpr::MakeSet(RtlExpr::MakePc(), RtlExpr::MakeSymbolicLabelRef("L0"));
    blk.instructions.back() = MakeJumpSequenceString(jump_pat_notes, slot_pn);

    InsertBlockAt(&out, b + 1, std::move(post_blk), prov, (*prov)[b]);
    out.rpo_blocks[b].successors = {b + 1};
    ++b;
  }
}

// Mirrors `reorg.c:1700-1765, 3335-3388, 3500-3520`
// (`steal_delay_list_from_fallthrough`, `fill_slots_from_thread`): returns true
// when `b`'s unfilled trailing unconditional jump was legitimately emptied by
// `b - 1`'s non-annulled conditional branch stealing its delay slot, so `b`
// must NOT be split into a synthetic dead-label trampoline.
bool IsStealFromFallthroughVictim(const RtlControlFlowGraph& out,
                                  const std::vector<std::vector<size_t>>& preds, size_t b,
                                  const CompilationProfile& profile) {
  if (b == 0 || b >= out.rpo_blocks.size()) {
    return false;
  }
  const RtlBasicBlock& blk = out.rpo_blocks[b];
  if (blk.has_label || blk.instructions.size() < 2 || preds[b].size() != 1 ||
      preds[b][0] != b - 1) {
    return false;
  }
  const RtlBasicBlock& pred_blk = out.rpo_blocks[b - 1];
  if (pred_blk.instructions.empty() || pred_blk.successors.size() != 2 ||
      pred_blk.successors[1] != b) {
    return false;
  }
  const size_t cond_target_b = pred_blk.successors[0];
  auto pred_last = ParsePatternAndNotes(pred_blk.instructions.back());
  if (!pred_last.ok() || pred_last->pattern.op != RtlOp::kSequence ||
      pred_last->pattern.children.size() != 2) {
    return false;
  }
  const RtlExpr& jump_sub = pred_last->pattern.children[0];
  const RtlExpr& slot_sub = pred_last->pattern.children[1];
  if (jump_sub.op != RtlOp::kJumpInsn || jump_sub.flags.unchanging || slot_sub.flags.in_struct) {
    return false;
  }
  auto jump_pn = RtlPatternAndNotes::FromSequenceSubInsn(jump_sub);
  auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(slot_sub);
  if (!jump_pn.ok() || !slot_pn.ok() || !IsCondJumpExpr(jump_pn->pattern)) {
    return false;
  }
  const RtlExpr& slot_pat = slot_pn->pattern;
  if (PatternMayTrapForReorg(slot_pat) || (slot_pat.IsSet() && slot_pat.SetDest().IsMem())) {
    return false;
  }
  if (cond_target_b < out.rpo_blocks.size() &&
      IsAnyDefinedHardRegLiveAtBlockEntry(out, slot_pat, cond_target_b)) {
    return false;
  }
  const MipsDelaySlotOptions branch_opts =
      MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kBranch);
  std::vector<int> slot_defs;
  CollectDefinedRegs(slot_pat, &slot_defs);
  std::vector<int> jump_uses;
  CollectRegs(jump_pn->pattern, &jump_uses);
  const bool jump_reads_slot_def = std::any_of(slot_defs.begin(), slot_defs.end(), [&](int d) {
    return std::find(jump_uses.begin(), jump_uses.end(), d) != jump_uses.end();
  });
  if (!jump_reads_slot_def &&
      HasBackwardSimpleDelaySlotCandidate(pred_blk, jump_pn->pattern, branch_opts)) {
    return false;
  }
  std::vector<RtlExpr> earlier_active;
  for (size_t k = 0; k + 1 < blk.instructions.size(); ++k) {
    auto mid_parsed = ParsePatternAndNotes(blk.instructions[k]);
    if (!mid_parsed.ok()) {
      return false;
    }
    const RtlExpr& mpat = mid_parsed->pattern;
    if (mpat.op == RtlOp::kNote || mpat.op == RtlOp::kUse || mpat.op == RtlOp::kClobber) {
      continue;
    }
    bool has_call = false;
    mpat.Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kCall) {
        has_call = true;
      }
    });
    if (has_call || mpat.op == RtlOp::kSequence || IsAnyJumpOrReturnTopExpr(mpat) ||
        PatternsConflictForReorg(mpat, slot_pat)) {
      return false;
    }
    bool blocked_by_earlier = false;
    for (const RtlExpr& prev_e : earlier_active) {
      if (PatternsConflictForReorg(prev_e, mpat)) {
        blocked_by_earlier = true;
        break;
      }
    }
    const bool cannot_fill_branch = blocked_by_earlier || PatternMayTrapForReorg(mpat) ||
                                    (mpat.IsSet() && mpat.SetDest().IsMem()) ||
                                    !IsEligibleForMipsDelaySlot(mpat, branch_opts) ||
                                    (cond_target_b < out.rpo_blocks.size() &&
                                     IsAnyDefinedHardRegLiveAtBlockEntry(out, mpat, cond_target_b));
    if (!cannot_fill_branch) {
      return false;
    }
    earlier_active.push_back(mpat);
  }
  return true;
}

// `reorg.c:3765-3783, 3884-3899, 4330-4333`: recovers a trampoline block
// (`L_tramp: j tgt_b`) whose `CODE_LABEL` was deleted by `relax_delay_slots`
// after threading a sibling `SEQUENCE` jumper past it: (1) an unfilled simple
// jump with a `kJump`-eligible backward candidate, or (2) a Pass-2 non-`/s`
// simple-jump `SEQUENCE` targeting `tgt_b` past a `(use)/(clobber)`-only block
// `use_b = tgt_b - 1` (`next_active_insn` vs `next_real_insn`).
void SplitMergedDeadLabelBeforeUnfilledSimpleJump(RtlControlFlowGraph* out_ptr,
                                                  const CompilationProfile& profile,
                                                  BlockProvenance* prov) {
  RtlControlFlowGraph& out = *out_ptr;
  bool gp64 = false, fp64 = false;
  DetectMipsRegisterWidthFlags(out, &profile, &gp64, &fp64);
  const MipsDelaySlotOptions jump_opts = MakeMipsDelaySlotOptions(
      profile, MipsDelaySlotKind::kJump, MipsDelaySlotAnnulMode::kNormal, gp64, fp64);
  auto is_uncond_seq = [](const RtlExpr& p, bool reject_in_struct) {
    return p.op == RtlOp::kSequence && p.children.size() == 2 &&
           p.children[0].op == RtlOp::kJumpInsn && !p.children[0].flags.unchanging &&
           (!reject_in_struct || !p.children[1].flags.in_struct) &&
           !p.children[0].children.empty() && IsSimpleUncondJumpExpr(p.children[0].children[0]);
  };
  for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
    auto& blk = out.rpo_blocks[b];
    if (blk.instructions.empty() || blk.successors.size() != 1 || blk.successors[0] == b + 1 ||
        blk.successors[0] >= out.rpo_blocks.size()) {
      continue;
    }
    const size_t tgt_b = blk.successors[0];
    auto last_parsed = ParsePatternAndNotes(blk.instructions.back());
    if (!last_parsed.ok()) continue;
    bool is_pass2_use_skip = false;
    size_t tramp_tgt_b = tgt_b;
    std::string slot_str, jump_str;
    if (last_parsed->pattern.op != RtlOp::kSequence) {
      if (blk.instructions.size() < 2 || !IsSimpleUncondJumpExpr(last_parsed->pattern) ||
          !HasBackwardSimpleDelaySlotCandidate(blk, last_parsed->pattern, jump_opts) ||
          IsStealFromFallthroughVictim(out, BuildPredecessors(out), b, profile)) {
        continue;
      }
      jump_str = blk.instructions.back();
    } else {
      const size_t use_b = tgt_b > 0 ? tgt_b - 1 : tgt_b;
      if (!is_uncond_seq(last_parsed->pattern, /*reject_in_struct=*/true) || tgt_b == 0 ||
          use_b == b || !BlockHasOnlyUseOrClobberInsns(out.rpo_blocks[use_b], true) ||
          out.rpo_blocks[use_b].successors != std::vector<size_t>{tgt_b}) {
        continue;
      }
      auto head_pn = RtlPatternAndNotes::FromSequenceSubInsn(last_parsed->pattern.children[0]);
      auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(last_parsed->pattern.children[1]);
      if (!head_pn.ok() || !slot_pn.ok()) continue;
      is_pass2_use_skip = true;
      tramp_tgt_b = use_b;
      slot_str = slot_pn->ToGccPrintRtlString();
      jump_str = head_pn->ToGccPrintRtlString();
    }
    std::optional<size_t> sibling_seq_b;
    for (size_t sb = 0, lim = is_pass2_use_skip ? b : out.rpo_blocks.size(); sb < lim; ++sb) {
      if (sb == b || out.rpo_blocks[sb].instructions.empty() ||
          out.rpo_blocks[sb].successors != std::vector<size_t>{tramp_tgt_b}) {
        continue;
      }
      auto slast = ParsePatternAndNotes(out.rpo_blocks[sb].instructions.back());
      if (slast.ok() && is_uncond_seq(slast->pattern, is_pass2_use_skip)) {
        sibling_seq_b = sb;
        break;
      }
    }
    if (!sibling_seq_b.has_value()) continue;
    blk.instructions.pop_back();
    if (is_pass2_use_skip) blk.instructions.push_back(std::move(slot_str));
    blk.has_trailing_barrier = false;
    InsertBlockAt(
        &out, b + 1,
        RtlBasicBlock{.id = static_cast<uint32_t>(b + 1),
                      .instructions = {std::move(jump_str)},
                      .successors = {tramp_tgt_b >= b + 1 ? tramp_tgt_b + 1 : tramp_tgt_b},
                      .has_label = true,
                      .has_trailing_barrier = true},
        prov, (*prov)[b]);
    out.rpo_blocks[b].successors = {b + 1};
    out.rpo_blocks[*sibling_seq_b >= b + 1 ? *sibling_seq_b + 1 : *sibling_seq_b].successors = {b +
                                                                                                1};
    ++b;
  }
}

// Mirrors `reorg.c:3765-3783, 3884-3899, 3994-4035`: when a non-annulled
// conditional `SEQUENCE` at `b` targets `target_b` and `b + 1` is an unlabeled
// bare simple unconditional jump to the same `target_b` with zero active insns
// between `b + 1` and `target_b`, `reorg.c:3997` (`next_active_insn(target) ==
// next_active_insn(next)`) would invert `b` and delete `b + 1` on replay. That
// configuration survives `relax_delay_slots` when a labeled jump-to-next block
// originally sat at `b + 2` targeting `target_b`, separating `b + 1` from
// `target_b` until `reorg.c:3775-3780` deleted the jump-to-next after `b` and
// `b + 1` threaded past it.
void RestoreDeletedJumpToNextAfterSeqBranchAroundSameTargetJump(
    RtlControlFlowGraph* out_ptr, std::vector<bool>* flavour_4a_restored_blocks_ptr,
    BlockProvenance* prov) {
  RtlControlFlowGraph& out = *out_ptr;
  size_t b = 0;
  while (b + 2 < out.rpo_blocks.size()) {
    const auto preds = BuildPredecessors(out);
    const auto& blk = out.rpo_blocks[b];
    const size_t ft_b = b + 1;
    const auto& ft_blk = out.rpo_blocks[ft_b];
    if (blk.instructions.empty() || blk.successors.size() != 2 || ft_blk.has_label ||
        preds[ft_b].size() != 1 || preds[ft_b][0] != b || ft_blk.instructions.size() != 1 ||
        ft_blk.successors.size() != 1) {
      ++b;
      continue;
    }
    const size_t target_b = (blk.successors[0] == ft_b) ? blk.successors[1] : blk.successors[0];
    if (target_b < b + 2 || target_b >= out.rpo_blocks.size() || ft_blk.successors[0] != target_b) {
      ++b;
      continue;
    }
    auto last_parsed = ParsePatternAndNotes(blk.instructions.back());
    auto ft_parsed = ParsePatternAndNotes(ft_blk.instructions[0]);
    if (!last_parsed.ok() || last_parsed->pattern.op != RtlOp::kSequence ||
        last_parsed->pattern.children.size() != 2 ||
        last_parsed->pattern.children[0].op != RtlOp::kJumpInsn ||
        last_parsed->pattern.children[0].flags.unchanging || !ft_parsed.ok() ||
        ft_parsed->pattern.op == RtlOp::kSequence || !IsSimpleUncondJumpExpr(ft_parsed->pattern)) {
      ++b;
      continue;
    }
    auto jump_pn = RtlPatternAndNotes::FromSequenceSubInsn(last_parsed->pattern.children[0]);
    if (!jump_pn.ok() || !IsCondJumpExpr(jump_pn->pattern)) {
      ++b;
      continue;
    }
    bool zero_active_between = true;
    for (size_t k = b + 2; k < target_b; ++k) {
      for (const std::string& ks : out.rpo_blocks[k].instructions) {
        auto kp = ParsePatternAndNotes(ks);
        if (kp.ok() && kp->pattern.op != RtlOp::kNote && kp->pattern.op != RtlOp::kUse &&
            kp->pattern.op != RtlOp::kClobber) {
          zero_active_between = false;
          break;
        }
      }
      if (!zero_active_between) {
        break;
      }
    }
    if (!zero_active_between) {
      ++b;
      continue;
    }
    const size_t ins_pos = b + 2;
    const size_t shifted_target_b = target_b + 1;
    RtlBasicBlock del_jmp;
    del_jmp.has_label = true;
    del_jmp.has_trailing_barrier = true;
    del_jmp.instructions.push_back(
        RtlExpr::MakeSet(RtlExpr::MakePc(), RtlExpr::MakeSymbolicLabelRef("L0"))
            .ToGccPrintRtlString());
    del_jmp.successors = {shifted_target_b};
    InsertBlockAt(&out, ins_pos, std::move(del_jmp), prov, (*prov)[b]);
    if (flavour_4a_restored_blocks_ptr != nullptr &&
        ins_pos <= flavour_4a_restored_blocks_ptr->size()) {
      flavour_4a_restored_blocks_ptr->insert(
          flavour_4a_restored_blocks_ptr->begin() + static_cast<ptrdiff_t>(ins_pos), false);
    }
    out.rpo_blocks[shifted_target_b].has_label = true;
    for (size_t& s : out.rpo_blocks[b].successors) {
      if (s == shifted_target_b) {
        s = ins_pos;
      }
    }
    out.rpo_blocks[ft_b].successors = {ins_pos};
    b = ins_pos + 1;
  }
}

}  // namespace

RtlControlFlowGraph InvertRelaxDelaySlots(const RtlControlFlowGraph& dbr_relaxed_cfg_x,
                                          const CompilationProfile& profile,
                                          BlockProvenance* out_provenance) {
  if (!IsValidCfg(dbr_relaxed_cfg_x)) {
    return {};
  }

  RtlControlFlowGraph out = dbr_relaxed_cfg_x;
  out.pass = RtlPassKind::kDbr;
  BlockProvenance prov = MakeIdentityBlockProvenance(out.rpo_blocks.size());
  // Preserve trailing empty `CODE_LABEL` block (`reorg.c:3772-3780`,
  // `core/rtl_sexpr_utils.cc:1036, 1071`).
  const bool had_trailing_empty_labeled_block =
      !out.rpo_blocks.empty() && out.rpo_blocks.back().instructions.empty() &&
      out.rpo_blocks.back().successors.empty() &&
      (out.rpo_blocks.back().has_label ||
       (out.rpo_blocks.size() >= 2 &&
        out.rpo_blocks[out.rpo_blocks.size() - 2].successors ==
            std::vector<size_t>{out.rpo_blocks.size() - 1} &&
        std::none_of(out.rpo_blocks.begin(), out.rpo_blocks.end(),
                     [](const RtlBasicBlock& blk) { return blk.has_label; })));

  // `toplev.c:3165-3167`: `dbr_schedule` (and thus `relax_delay_slots`) only
  // executes when `optimize > 0 && flag_delayed_branch`.
  if (!RunsDbrSchedule(profile)) {
    SynchronizeCanonicalLabels(&out);
    if (had_trailing_empty_labeled_block && !out.rpo_blocks.empty() &&
        out.rpo_blocks.back().instructions.empty() && out.rpo_blocks.back().successors.empty()) {
      out.rpo_blocks.back().has_label = true;
    }
    const auto passthrough_preds = BuildPredecessors(out);
    for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
      out.rpo_blocks[b].id = static_cast<uint32_t>(b);
      out.rpo_blocks[b].predecessors = passthrough_preds[b];
      out.rpo_blocks[b].SyncRtlInsnsFromInstructions();
    }
    if (out_provenance != nullptr) {
      *out_provenance = std::move(prov);
    }
    return out;
  }

  bool cfg_has_any_sequence = false;
  for (const auto& blk : out.rpo_blocks) {
    for (const std::string& s : blk.instructions) {
      auto parsed = ParsePatternAndNotes(s);
      if (parsed.ok() && parsed->pattern.op == RtlOp::kSequence) {
        cfg_has_any_sequence = true;
        break;
      }
    }
    if (cfg_has_any_sequence) {
      break;
    }
  }

  const bool input_is_unpacked_jump2 = (dbr_relaxed_cfg_x.pass == RtlPassKind::kJump2);
  std::vector<bool> flavour_4a_restored_blocks(out.rpo_blocks.size(), false);
  InvertRelaxUncondAndMergedDelaySlots(&out, &flavour_4a_restored_blocks, profile);
  if (!input_is_unpacked_jump2 && cfg_has_any_sequence) {
    RestoreDeletedJumpToNextAfterSeqBranchAroundSameTargetJump(&out, &flavour_4a_restored_blocks,
                                                               &prov);
  }
  InvertSequenceBranchAroundUncondJump(&out, &flavour_4a_restored_blocks, profile, &prov);
  RewrapUnpackedUncondJumpToNext(&out, flavour_4a_restored_blocks, profile);
  InvertMostlyTrueBareCondUncondSwap(&out, profile, cfg_has_any_sequence, &prov);
  UnthreadJumpsThroughOrphanedTrampoline(&out);
  RestoreRedundantInsnOrphanedTargetBlocks(&out);
  if (!input_is_unpacked_jump2 && cfg_has_any_sequence) {
    RestoreRelaxedRedundantDeletedDelaySlots(&out, profile, &prov);
  }

  // 7c: Target-block redundant instruction re-vectoring
  // (`reorg.c:3903-3915`, `redundant_insn(trial, insn, 0)`).
  std::vector<bool> must_stay_unlabeled(out.rpo_blocks.size(), false);
  RestoreRelaxedTargetBlockRedundantInsns(&out, profile, &must_stay_unlabeled, &prov);

  RewrapSharedUseBridgePredecessors(&out, profile);

  // 7a: Bare conditional branch inverted around a bare unconditional jump
  // (`reorg.c:3788-3819`, Subcase I.2).
  RestoreBareInvertedCondJumpAroundUncondJump(&out, profile, cfg_has_any_sequence,
                                              input_is_unpacked_jump2, &must_stay_unlabeled, &prov);
  SplitMergedDeadLabelBeforeFallthroughStolenCondBranch(&out, profile, &prov);
  if (!input_is_unpacked_jump2 && cfg_has_any_sequence) {
    SplitMergedMidBlockRelaxedZeroDeadJumpToNext(&out, profile, &prov);
    SplitMergedDeadLabelBeforeUnfilledSimpleJump(&out, profile, &prov);
  }

  SynchronizeCanonicalLabels(&out);
  if (had_trailing_empty_labeled_block && !out.rpo_blocks.empty() &&
      out.rpo_blocks.back().instructions.empty() && out.rpo_blocks.back().successors.empty()) {
    out.rpo_blocks.back().has_label = true;
  }
  const auto final_preds = BuildPredecessors(out);
  for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
    out.rpo_blocks[b].id = static_cast<uint32_t>(b);
    out.rpo_blocks[b].predecessors = final_preds[b];
    out.rpo_blocks[b].SyncRtlInsnsFromInstructions();
  }
  RecomputePostReloadLiveAtStart(&out, profile);
  if (out_provenance != nullptr) {
    *out_provenance = std::move(prov);
  }
  return out;
}

RtlControlFlowGraph InvertRelaxDelaySlots(const RtlControlFlowGraph& dbr_relaxed_cfg_x) {
  const CompilationProfile default_profile{.optimize_level = 2};
  return InvertRelaxDelaySlots(dbr_relaxed_cfg_x, default_profile);
}

}  // namespace rom_nom_nom::lifter
