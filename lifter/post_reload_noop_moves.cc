#include "lifter/post_reload_noop_moves.h"

#include <vector>

#include "core/rtl_cfg.h"
#include "lifter/post_reload_noop_move_model.h"

namespace rom_nom_nom::lifter {

// Mirrors `jump.c:308, 427-433` (`jump_optimize` with `noop_moves = 1`) and
// `sched.c:4803-4820` (skipping `insn == basic_block_end[b]`): delegates to
// the shared pure-forward `local_alloc_model` / `global_alloc_model` /
// `sched_model` solver at `DeletionStage::kJump2`.
void RestoreJump2DeletedNoopMoves(RtlControlFlowGraph* cfg, const CompilationProfile& profile) {
  post_reload_noop_model::RestoreDeletedNoopMoves(cfg, profile,
                                                  post_reload_noop_model::DeletionStage::kJump2);
}

// Mirrors `function.c:3629-3641` + `jump.c:427-433` / `sched.c:4803-4820`:
// read-only entry-block parameter self-move prediction retained for Stage 1
// until Phase 6 migrates Stage 1 off `:post_reload_noop_moves`.
std::vector<int> PredictRestoredEntryArgSelfMoveRegs(const RtlControlFlowGraph& cfg,
                                                     const CompilationProfile& profile) {
  return post_reload_noop_model::PredictRestoredEntryArgSelfMoveRegs(cfg, profile);
}

}  // namespace rom_nom_nom::lifter
