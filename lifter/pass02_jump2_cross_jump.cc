#include "lifter/pass02_jump2_cross_jump.h"

#include "core/rtl_cfg.h"
#include "lifter/invert_do_cross_jump.h"

namespace rom_nom_nom::lifter {

// Stage 2 (`jump.c:jump_optimize(..., cross_jump=1, noop_moves=1,
// after_regscan=0)`) right-inverse stitcher: delegates to `InvertDoCrossJump`
// (`SubfunctionId::kDoCrossJump`).
RtlControlFlowGraph InvertPass02Jump2CrossJump(const RtlControlFlowGraph& jump2_cfg_x) {
  return InvertPass02Jump2CrossJump(jump2_cfg_x, CompilationProfile{.optimize_level = 2});
}

RtlControlFlowGraph InvertPass02Jump2CrossJump(const RtlControlFlowGraph& jump2_cfg_x,
                                               const CompilationProfile& profile,
                                               BlockProvenance* out_provenance) {
  return InvertDoCrossJump(jump2_cfg_x, profile, out_provenance);
}

RtlControlFlowGraph InvertPass02Jump2CrossJumpWithChoices(const RtlControlFlowGraph& jump2_cfg_x,
                                                          const CompilationProfile& profile,
                                                          const StageAssignments& assignments,
                                                          BlockProvenance* out_provenance,
                                                          std::vector<ChoicePoint>* out_choices) {
  return InvertDoCrossJumpWithChoices(jump2_cfg_x, profile, assignments, out_provenance,
                                      out_choices);
}

}  // namespace rom_nom_nom::lifter
