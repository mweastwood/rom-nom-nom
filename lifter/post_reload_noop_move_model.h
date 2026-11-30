#ifndef ROM_NOM_NOM_LIFTER_POST_RELOAD_NOOP_MOVE_MODEL_H_
#define ROM_NOM_NOM_LIFTER_POST_RELOAD_NOOP_MOVE_MODEL_H_

#include <vector>

#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"

namespace rom_nom_nom::lifter::post_reload_noop_model {

// Identifies which GCC 2.7.2 post-reload noop-move deletion site is being
// inverted:
// - `kJump2`: `jump.c:308, 427-433` (`jump_optimize` `noop_moves`): restores
//   all deleted noop self-moves when `!RunsSched2()` (`-O1`), or only
//   block-end noop self-moves (`sched.c:4806-4807` skips `basic_block_end[b]`,
//   leaving block-end self-moves for `jump2`) when `RunsSched2()`.
// - `kSched2PostSchedule`: `sched.c:4803-4821` (`schedule_insns` deleting
//   non-block-end post-reload noop self-moves), respecting `MachineModel`
//   multi-cycle scheduling shadows at the `InvertScheduleBlock` boundary.
// - `kSched2PreSchedule`: `sched.c:4803-4821` pre-`schedule_block` restoration
//   at the `InvertThreadPrologueAndEpilogueInsns` -> Stage 4 (`kGreg`)
//   boundary (ignoring post-schedule multi-cycle shadows, and additionally
//   restoring pre-call argument, post-call return, and `REG_NO_CONFLICT`
//   sign-/zero-extend self-moves).
enum class DeletionStage {
  kJump2,
  kSched2PostSchedule,
  kSched2PreSchedule,
};

// Restores post-reload noop self-moves `(set (reg:M hr) (reg:M hr))` deleted
// at `stage` using pure-forward `local_alloc_model`, `global_alloc_model`, and
// `sched_model::MachineModel` verification.
void RestoreDeletedNoopMoves(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                             DeletionStage stage);

// Predicts which incoming block-0 ABI parameter registers (`$a0..$a3`,
// `$f12..$f15`) have deleted entry `(set (reg:M hr) (reg:M hr))` self-moves
// required by `local_alloc_model` / `global_alloc_model` / `sched1` (pure
// read-only query; never mutates `cfg`).
std::vector<int> PredictRestoredEntryArgSelfMoveRegs(const RtlControlFlowGraph& cfg,
                                                     const CompilationProfile& profile);

// Pure-forward `global_alloc_model` query returning true iff a multi-block
// scalar return `(ret_hr, ret_mode)` requires a deleted shared-return
// self-move `(set (reg/i:M ret_hr) (reg:M ret_hr))` ahead of
// `(use (reg/i:M ret_hr))` to explain observed higher-order allocations.
bool RequiresSharedReturnNoopMove(const RtlControlFlowGraph& cfg, const CompilationProfile& profile,
                                  int ret_hr, RtlMachineMode ret_mode);

}  // namespace rom_nom_nom::lifter::post_reload_noop_model

#endif  // ROM_NOM_NOM_LIFTER_POST_RELOAD_NOOP_MOVE_MODEL_H_
