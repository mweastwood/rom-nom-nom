#ifndef ROM_NOM_NOM_LIFTER_INVERT_SCHEDULE_BLOCK_H_
#define ROM_NOM_NOM_LIFTER_INVERT_SCHEDULE_BLOCK_H_

#include <vector>

#include "core/rtl_cfg.h"

namespace rom_nom_nom::lifter {

// Inverts `sched.c:schedule_block` (and `sched.c:schedule_insns`) for both
// post-reload instruction scheduling (Stage 3, `RtlPassKind::kSched2` ->
// `RtlPassKind::kGreg`) and pre-allocation instruction scheduling (Stage 6,
// `RtlPassKind::kSched` -> `RtlPassKind::kCombine`).
//
// Within each basic block, identifies high-latency producers (such as memory
// loads) that `schedule_block` hoisted ahead of independent single-cycle ALU or
// frame-setup instructions to fill latency slots before a shared consumer, and
// restores them to their pre-schedule positions while preserving `REG_NOTES`
// (`REG_DEAD`, `REG_UNUSED`, `REG_EQUAL`, `REG_EQUIV`).
//
// Returns an empty `RtlControlFlowGraph` if `scheduled_cfg` is empty or
// structurally invalid.
RtlControlFlowGraph InvertScheduleBlock(const RtlControlFlowGraph& scheduled_cfg);
RtlControlFlowGraph InvertScheduleBlock(const RtlControlFlowGraph& scheduled_cfg,
                                        const CompilationProfile& profile);

// Inverts `function.c:thread_prologue_and_epilogue_insns` /
// `mips.c:mips_expand_prologue` in post-reload Stage 3 (`RtlPassKind::kSched2`):
// recovers `< 4`-byte by-value struct shift specs (`prologue_args`), variadic
// GP argument home stores (`is_variadic`, `prologue_args`), stack frame size
// (including `> 32KB` `$12`/`$13` large-frame sequences), saved GPR/FPR sets,
// leaf status, and hard-frame-pointer usage into `sideband`, and strips all
// prologue instructions from the entry basic block.
RtlControlFlowGraph InvertThreadPrologueAndEpilogueInsns(const RtlControlFlowGraph& scheduled_cfg);
RtlControlFlowGraph InvertThreadPrologueAndEpilogueInsns(const RtlControlFlowGraph& scheduled_cfg,
                                                         const CompilationProfile& profile);

// Restores non-block-end post-reload noop self-moves `(set r r)` (and shared /
// early-return register moves) deleted by `sched2` (`sched.c:4803-4821` when
// `reload_completed != 0` and `insn != basic_block_end[b]`).
void RestoreSched2DeletedNoopMoves(RtlControlFlowGraph* cfg, const CompilationProfile& profile);

// Restores post-reload noop self-moves `(set r r)` deleted by `sched2` prior to
// `schedule_block` (`sched.c:4803-4821`), including multi-cycle entry blocks,
// non-entry pre-call argument self-moves, post-call return-value self-moves,
// and `emit_no_conflict_block` (`optabs.c:2485-2526`) extend `REG_RETVAL` moves.
void RestoreSched2PreScheduleDeletedNoopMoves(RtlControlFlowGraph* cfg,
                                              const CompilationProfile& profile);

// Read-only Stage 3 query returning the hard-register numbers of entry-block
// (`B0`) incoming ABI parameter self-moves `(set (reg:M hr) (reg:M hr))` that
// Stage 3 restores for `cfg` under `profile`, so `sched1` pre-image projection
// keeps `reg_n_sets` aligned with Stage 4/5 `assign_parms` pseudo recovery.
std::vector<int> PredictSched2RestoredEntryArgSelfMoveRegs(const RtlControlFlowGraph& cfg,
                                                           const CompilationProfile& profile);

}  // namespace rom_nom_nom::lifter

#endif  // ROM_NOM_NOM_LIFTER_INVERT_SCHEDULE_BLOCK_H_
