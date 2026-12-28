#include "lifter/pass07_combine.h"

#include <utility>

#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "lifter/invert_try_combine.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/pipeline_search.h"

namespace rom_nom_nom::lifter {

StageStepOutput InvertPass07CombineWithChoices(const RtlControlFlowGraph& combine_cfg_x,
                                               const CompilationProfile& profile,
                                               const StageAssignments& assignments,
                                               const StageGuidance& guidance,
                                               bool require_both_dispatch_modes) {
  if (combine_cfg_x.rpo_blocks.empty()) {
    StageStepOutput empty_fail;
    empty_fail.ok = false;
    empty_fail.conflict.failing_stage = PipelineStage::kStage7Combine;
    empty_fail.conflict.is_global_conflict = true;
    empty_fail.conflict.reason = "InvertPass07Combine: input CFG has no basic blocks";
    return empty_fail;
  }

  // Outer pass gate (`toplev.c:3003-3004`): `if (optimize > 0) combine_instructions(...)`.
  // `InvertTryCombineWithChoices` validates structure unconditionally and returns an
  // exact `-O0` passthrough (`kCombine` -> `kFlow`) when `!RunsOptimizerPasses()`.
  CompilationProfile effective_profile = profile;
  if (!ParseProfileFlags(profile).RunsOptimizerPasses()) {
    effective_profile.optimize_level = 0;
  }
  StageStepOutput step = InvertTryCombineWithChoices(combine_cfg_x, effective_profile, assignments,
                                                     guidance, require_both_dispatch_modes);
  if (step.ok) {
    step.cfg.pass = RtlPassKind::kFlow;
  }
  return step;
}

RtlControlFlowGraph InvertPass07Combine(const RtlControlFlowGraph& combine_cfg_x,
                                        const CompilationProfile& profile) {
  StageStepOutput step =
      InvertPass07CombineWithChoices(combine_cfg_x, profile, /*assignments=*/{}, /*guidance=*/{},
                                     /*require_both_dispatch_modes=*/false);
  if (!step.ok || step.cfg.rpo_blocks.empty()) {
    return {};
  }
  return std::move(step.cfg);
}

}  // namespace rom_nom_nom::lifter
