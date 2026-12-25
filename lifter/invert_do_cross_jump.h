#ifndef LIFTER_INVERT_DO_CROSS_JUMP_H_
#define LIFTER_INVERT_DO_CROSS_JUMP_H_

#include <vector>

#include "core/rtl_cfg.h"
#include "lifter/pipeline_search.h"
#include "lifter/rtl_cfg_utils.h"

namespace rom_nom_nom::lifter {

// Right-inverse $g_{\text{do\_cross\_jump}}$ of GCC 2.7.2's post-reload `jump2`
// subfunction boundary (`SubfunctionId::kDoCrossJump`,
// `jump.c:jump_optimize(insns, /*cross_jump=*/1, /*noop_moves=*/1,
// /*after_regscan=*/0)`).
//
// Given a post-`jump2` control-flow graph `jump2_cfg_x` (`RtlPassKind::kJump2`),
// reconstructs a pre-`jump2` (`.10.sched2`, `RtlPassKind::kSched2`)
// control-flow graph by:
//   1. Un-merging cross-jumped tail instructions (`find_cross_jump` /
//      `do_cross_jump`) from join blocks back into incoming predecessors,
//   2. Restoring `noop_moves` death notes and deleted call-arg / HI-LO moves,
//   3. Un-expanding post-reload `HAVE_return` trailing `return_internal`
//      insertions (`jump.c:289-306, 2065-2081`) on zero-frame
//      `simple_epilogue_p()` leaf functions,
// such that executing `SubfunctionId::kDoCrossJump` reproduces `jump2_cfg_x`
// bit-for-bit.
//
// Returns an empty `RtlControlFlowGraph` if `jump2_cfg_x` has no basic blocks
// or contains malformed RTL instruction patterns or out-of-range edges.
RtlControlFlowGraph InvertDoCrossJump(const RtlControlFlowGraph& jump2_cfg_x);
RtlControlFlowGraph InvertDoCrossJump(const RtlControlFlowGraph& jump2_cfg_x,
                                      const CompilationProfile& profile,
                                      BlockProvenance* out_provenance = nullptr);
RtlControlFlowGraph InvertDoCrossJumpWithChoices(const RtlControlFlowGraph& jump2_cfg_x,
                                                 const CompilationProfile& profile,
                                                 const StageAssignments& assignments,
                                                 BlockProvenance* out_provenance = nullptr,
                                                 std::vector<ChoicePoint>* out_choices = nullptr);

}  // namespace rom_nom_nom::lifter

namespace rom_nom_nom {
using lifter::InvertDoCrossJump;
using lifter::InvertDoCrossJumpWithChoices;
}  // namespace rom_nom_nom

#endif  // LIFTER_INVERT_DO_CROSS_JUMP_H_
