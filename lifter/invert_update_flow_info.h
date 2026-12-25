#ifndef ROM_NOM_NOM_LIFTER_INVERT_UPDATE_FLOW_INFO_H_
#define ROM_NOM_NOM_LIFTER_INVERT_UPDATE_FLOW_INFO_H_

#include "core/rtl_cfg.h"

namespace rom_nom_nom::lifter {

// Inverts `sched.c:update_flow_info` + `try_split` (`sched.c:4271-4660,
// 4825-4848`) for pre-allocation Stage 6 (`RtlPassKind::kSched`): re-merges
// split 32-bit `large_int` immediate moves (`config/mips/mips.md:3208-3221`:
// `(set OP0 (const_int HI))` followed by `(set OP0 (ior:SI OP0 (const_int LO)))`
// where `OP0` is `(reg:SI R)` or `(subreg:SI (reg ...) W)`, adjacent or
// separated only by instructions independent of `R`) back into a single
// `(set OP0 (const_int (HI | LO)))` instruction, restores `REG_NOTES` onto the
// merged instruction, preserves explicit `CALL_INSN_FUNCTION_USAGE`, and
// decrements `sideband.reg_n_sets[R]`.
//
// When `place_at_first_insn` is false (default), a non-adjacent split pair is
// merged into the `ori` slot (`j`) and the `lui` slot (`i`) is removed; when
// true, it is merged into the `lui` slot (`i`) and the `ori` slot (`j`) is
// removed (mirroring `sched.c:3098, 4825-4854` where `try_split` splits a
// `large_int` in place before `schedule_block` interleaves intervening insns).
//
// Returns an empty `RtlControlFlowGraph` if `scheduled_cfg` is empty or
// structurally invalid.
RtlControlFlowGraph InvertUpdateFlowInfo(const RtlControlFlowGraph& scheduled_cfg,
                                         bool place_at_first_insn = false);

// Reconstructs pre-`sched1` `flow.c` liveness (`basic_block_live_at_start`,
// `REG_DEAD`/`REG_UNUSED` notes, and pre-sched register life statistics) on an
// unscheduled `.06.combine` CFG so GCC `sched.c:2715-2728, 3575-3583,
// 3967-3968` (`dead_notes` conservation) holds uniformly without branching on
// incoming sideband presence, while preserving `combine.c` `reg_n_refs`,
// negative `reg_live_length` sentinels (`sched.c:4946`), and `REG_BLOCK_GLOBAL`
// `reg_n_calls_crossed` (`sched.c:4962-4964`).
void RestorePreSched1FlowLiveness(RtlControlFlowGraph* cfg, const CompilationProfile& profile);

// Composes `InvertUpdateFlowInfo` + `RestorePreSched1FlowLiveness` with a
// `kSched1` forward-replay soundness guard (`sched.c:4825-4854`,
// `config/mips/mips.md:3208-3221`): first merges split `large_int` pairs at
// their `ori` slot; for any changed block whose `kSched1` replay mismatches
// `sched1_cfg_x`, retries merging at the `lui` slot (`place_at_first_insn =
// true`), and unconditionally reverts to `unsched_cfg` on any block where
// neither merged placement replays `kSched1` while reverting restores exact
// replay.
RtlControlFlowGraph InvertUpdateFlowInfoForSched1Replay(const RtlControlFlowGraph& unsched_cfg,
                                                        const RtlControlFlowGraph& sched1_cfg_x,
                                                        const CompilationProfile& profile);

}  // namespace rom_nom_nom::lifter

#endif  // ROM_NOM_NOM_LIFTER_INVERT_UPDATE_FLOW_INFO_H_
