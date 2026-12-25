#ifndef ROM_NOM_NOM_LIFTER_SCHED_STAGE0_POST_RELOAD_INTERNAL_H_
#define ROM_NOM_NOM_LIFTER_SCHED_STAGE0_POST_RELOAD_INTERNAL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/hard_reg_dataflow.h"
#include "lifter/sched_model.h"
#include "lifter/stack_frame_slot_classifier.h"

namespace rom_nom_nom::lifter::sched_model::stage0_internal {

struct Stage0StepRef {
  size_t insn_idx = 0;
  bool is_seq = false;
  bool in_slot = false;
  RtlPatternAndNotes* pn = nullptr;
};

struct Stage0BlockParsed {
  Stage0BlockParsed() = default;
  Stage0BlockParsed(const Stage0BlockParsed&) = delete;
  Stage0BlockParsed& operator=(const Stage0BlockParsed&) = delete;
  Stage0BlockParsed(Stage0BlockParsed&&) = default;
  Stage0BlockParsed& operator=(Stage0BlockParsed&&) = delete;

  std::vector<RtlPatternAndNotes> tops;
  std::vector<RtlExpr> seq_head_wraps;
  std::vector<RtlExpr> seq_slot_wraps;
  std::vector<RtlPatternAndNotes> seq_heads;
  std::vector<RtlPatternAndNotes> seq_slots;
  std::vector<bool> is_seq;
  std::vector<bool> dirty;
  std::vector<Stage0StepRef> steps;
};

struct Stage0MemEquivLayout {
  int elim_to_reg = 29;
  bool frame_pointer_needed = false;
  bool float_store = false;
  int64_t starting_frame_offset = 0;
  int64_t min_spill_base = 0;
  int64_t post_reload_tsize = 0;
  absl::btree_set<int64_t> written_incoming_offsets;
  absl::btree_map<int64_t, int> incoming_load_counts;
  absl::btree_set<int64_t> spilled_incoming_arg_offsets;
};

template <typename Fn>
void ForEachStage0CfgSucc(const RtlBasicBlock& blk, size_t nb, Fn&& fn) {
  for (size_t succ : blk.successors) {
    if (succ < nb) {
      fn(succ);
    }
  }
  for (size_t target : blk.addr_vec_targets) {
    if (target < nb &&
        std::find(blk.successors.begin(), blk.successors.end(), target) == blk.successors.end()) {
      fn(target);
    }
  }
}

void ParseStage0Blocks(const RtlControlFlowGraph& cfg, std::vector<Stage0BlockParsed>* out_bp);

void ComputeStage0BlockLiveAfterSteps(const RtlControlFlowGraph& cfg,
                                      const HardRegDataflowResult& df, size_t b,
                                      const Stage0BlockParsed& blk_bp,
                                      std::vector<HardRegElemSummary>* out_esums,
                                      std::vector<HardRegMask>* out_live_after);

void FlushNormalizedStage0BlockInsns(size_t b, const Stage0BlockParsed& bp_b,
                                     RtlControlFlowGraph* cfg);

bool StripStage0RegDeadOnStep(Stage0BlockParsed* blk_parsed, Stage0StepRef* st, int regno);
inline bool ExtractStage0SpMem(const RtlExpr& mem, int64_t* out_off, int64_t* out_sz) {
  return ExtractNonVolatileStackMem(mem, /*expected_base_reg=*/29, out_off, out_sz);
}
bool Stage0ExprHasCallOp(const RtlExpr& expr);
HardRegElemSummary SummarizeStage0Step(const Stage0StepRef& st, const HardRegDataflowResult& df);
const RtlExpr* ExtractStage0SingleSet(const RtlExpr& pat);
bool HasStage0LibcallOrRetvalNote(const Stage0StepRef& st);
bool HasStage0OnlyUnpinnedReadsOfMask(const RtlExpr& pat, const HardRegDataflowResult& df, int hr,
                                      RtlMachineMode req_mode, HardRegMask hr_m);
bool IsSimpleUncondJumpSummaryPattern(const RtlExpr& pat);
bool IsStage0ConstantReloadSrc(const RtlExpr& src);
bool Stage0ConstantAddrBaseP(const RtlExpr& e);
const RtlExpr& Stage0UnwrapMemBaseOffset(const RtlExpr& raw_addr, int64_t* offset_accum);
bool IsLiveGprCrossBankFprReloadStep(const std::vector<Stage0StepRef>& steps,
                                     const std::vector<HardRegElemSummary>& esums,
                                     const HardRegDataflowResult& df, size_t s, int r,
                                     RtlMachineMode m, HardRegMask rm, HardRegMask after_mask);

// Collects non-stack pointer base GPRs dereferenced by a `MEM` inside a
// non-annulled (`!head.flags.unchanging`), non-return `SEQUENCE` delay slot
// (`reorg.c:320, 625, 712-718`: `resource_conflicts_p` rejects `MEM_VOLATILE_P`
// in all non-annulled delay-slot fills). Annulled `jump_insn/u` slots filled by
// `optimize_skip` (`reorg.c:1143-1213, 2961-2969`), epilogue `(return)` slots,
// and GAS-reordered `-Wa,-O1/-O2` slots CAN hold volatile `MEM`s and are NOT
// collected.
absl::btree_set<std::pair<int, int64_t>> CollectNonAnnulledDelaySlotMemBaseOffsets(
    const RtlControlFlowGraph& cfg, bool gas_reorders_insns);
absl::btree_set<int> CollectNonAnnulledDelaySlotMemBaseRegs(const RtlControlFlowGraph& cfg,
                                                            bool gas_reorders_insns);

int64_t InferStage0EffectiveOutgoingArgsSize(const RtlControlFlowGraph& cfg,
                                             const HardRegDataflowResult& df,
                                             const std::vector<Stage0BlockParsed>& bp,
                                             bool found_b0_sp, int64_t frame_non_save_cap);

PostReloadFrameSlotClassification ClassifyStage0FrameSlots(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df,
    const std::vector<Stage0BlockParsed>& bp,
    bool allow_write_only_inherited_output_reloads = true);

HardRegMask CollectStage0NonDummyBlockSpillLoadRegs(
    const HardRegDataflowResult& df, size_t b, bool found_b0_sp, size_t b0_sp_step,
    const absl::btree_set<size_t>& prologue_save_steps, const std::vector<Stage0StepRef>& steps,
    const std::vector<HardRegElemSummary>& esums, const std::vector<HardRegMask>& live_after_step,
    const absl::btree_set<int64_t>& caller_save_offsets,
    const absl::btree_set<int64_t>& proven_spill_offsets);

bool HasStage0EarlierSameBlockDef(const std::vector<Stage0StepRef>& steps,
                                  const std::vector<HardRegElemSummary>& esums, size_t step_idx,
                                  HardRegMask mask);
bool IsStage0DeleteOutputReloadSpillRmw(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df,
    const std::vector<Stage0StepRef>& steps, const std::vector<HardRegElemSummary>& esums,
    const std::vector<HardRegMask>& live_after_step, size_t rmw_step, int scr, RtlMachineMode mode,
    HardRegMask scr_m, HardRegMask block_non_dummy_spill_load_regs,
    HardRegMask func_non_dummy_spill_load_regs);
bool Stage0InsnReadsHardRegDiPair(const RtlExpr& pat, int pair_base);

void AttachStage0SplitLocalToGlobalRmwRegDeadNotes(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df,
    const CompilationProfile& profile, size_t b, const std::vector<Stage0BlockParsed>& all_bp,
    const std::vector<HardRegElemSummary>& esums, const std::vector<HardRegMask>& live_after_step,
    const absl::btree_set<int64_t>& caller_save_offsets,
    const absl::btree_set<int64_t>& proven_spill_offsets,
    HardRegMask func_non_dummy_spill_load_regs, Stage0BlockParsed* blk_parsed);

Stage0MemEquivLayout ComputeStage0MemEquivLayout(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df,
    const ParsedCompilerFlags& flags, const std::vector<Stage0BlockParsed>& bp, bool found_b0_sp,
    size_t b0_sp_step, const absl::btree_set<size_t>& prologue_save_steps,
    const absl::btree_set<int64_t>& caller_save_offsets,
    const absl::btree_set<int64_t>& proven_spill_offsets);

void SynthesizeStage0MemRegEquivNotesForBlock(
    const RtlControlFlowGraph& cfg, const HardRegDataflowResult& df,
    const ParsedCompilerFlags& flags, const MachineModel& mm, const Stage0MemEquivLayout& layout,
    size_t b, bool found_b0_sp, size_t b0_sp_step,
    const absl::btree_set<size_t>& prologue_save_steps,
    const absl::btree_set<int64_t>& caller_save_offsets,
    const absl::btree_set<int64_t>& proven_spill_offsets,
    const std::vector<Stage0BlockParsed>& all_bp,
    const std::vector<std::vector<HardRegElemSummary>>& all_esums,
    const std::vector<std::vector<HardRegMask>>& all_live_after,
    const std::vector<std::vector<size_t>>& block_preds, Stage0BlockParsed* blk_bp);

}  // namespace rom_nom_nom::lifter::sched_model::stage0_internal

#endif  // ROM_NOM_NOM_LIFTER_SCHED_STAGE0_POST_RELOAD_INTERNAL_H_
