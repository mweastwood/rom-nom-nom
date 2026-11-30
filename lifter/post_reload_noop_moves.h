#ifndef ROM_NOM_NOM_LIFTER_POST_RELOAD_NOOP_MOVES_H_
#define ROM_NOM_NOM_LIFTER_POST_RELOAD_NOOP_MOVES_H_

#include <vector>

#include "core/rtl_cfg.h"

namespace rom_nom_nom::lifter {

// Restores post-reload noop self-moves `(set r r)` deleted by `jump2`
// (`jump.c:jump_optimize` with `noop_moves = 1`). When `sched2` ran prior to
// `jump2`, restores only block-end noop self-moves (`insn == basic_block_end[b]`)
// that survived `sched2`; when `sched2` did not run, restores all post-reload
// noop self-moves at the `jump2` boundary.
void RestoreJump2DeletedNoopMoves(RtlControlFlowGraph* cfg, const CompilationProfile& profile);

// Read-only query returning the hard-register numbers of entry-block (`B0`)
// incoming ABI parameter self-moves `(set (reg:M hr) (reg:M hr))` restored
// for `cfg` under `profile`. Retained for Stage 1 until Phase 6 migrates Stage 1
// off `:post_reload_noop_moves`.
std::vector<int> PredictRestoredEntryArgSelfMoveRegs(const RtlControlFlowGraph& cfg,
                                                     const CompilationProfile& profile);

}  // namespace rom_nom_nom::lifter

#endif  // ROM_NOM_NOM_LIFTER_POST_RELOAD_NOOP_MOVES_H_
