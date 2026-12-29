#include "lifter/pass08_flow_analysis.h"

#include <cstddef>
#include <iterator>
#include <utility>

#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "lifter/flow_model.h"
#include "lifter/invert_find_basic_blocks.h"
#include "lifter/invert_propagate_block.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/pipeline_search.h"

namespace rom_nom_nom::lifter {

StageStepOutput InvertPass08FlowAnalysisWithChoices(const RtlControlFlowGraph& flow_cfg_x,
                                                    const CompilationProfile& profile,
                                                    const StageAssignments& assignments,
                                                    const StageGuidance& guidance,
                                                    bool require_both_dispatch_modes) {
  if (flow_cfg_x.rpo_blocks.empty()) {
    StageStepOutput empty_fail;
    empty_fail.ok = false;
    empty_fail.conflict.failing_stage = PipelineStage::kStage8Flow;
    empty_fail.conflict.is_global_conflict = true;
    empty_fail.conflict.reason = "InvertPass08FlowAnalysis: input CFG has no basic blocks";
    return empty_fail;
  }

  // Normalize `-O0` profile gate (`toplev.c:2954-2990`): `c_flags` containing
  // `-O0` overrides `optimize_level > 0` identically to GCC option parsing.
  CompilationProfile effective_profile = profile;
  if (!ParseProfileFlags(profile).RunsOptimizerPasses()) {
    effective_profile.optimize_level = 0;
  }

  // Step 1 (Stage 8b): Strip flow-generated notes/sideband while preserving
  // `flow_cfg_x`'s `has_label` mask, then run `InvertFindBasicBlocksWithChoices`
  // with a `flow_model::VerifyFlowReplay` filter on ambiguous deficit segments
  // (`0x8B`-namespaced choices). On normal zero-deficit CFGs, the filter is
  // never invoked.
  const RtlControlFlowGraph stripped = flow_model::StripFlowNotesAndSideband(flow_cfg_x);
  auto flow_accepts_labels = [&](const RtlControlFlowGraph& cand) -> bool {
    const flow_model::FlowReplayResult granular = flow_model::VerifyFlowReplay(
        cand, flow_cfg_x, effective_profile, flow_model::FlowDispatchMode::kGranularPropagateBlock);
    if (require_both_dispatch_modes) {
      if (!granular.exact_rtl_match) {
        return false;
      }
      return flow_model::VerifyFlowReplay(cand, flow_cfg_x, effective_profile,
                                          flow_model::FlowDispatchMode::kGccFlowAnalysis)
          .exact_rtl_match;
    }
    if (granular.exact_rtl_match) {
      return true;
    }
    return flow_model::VerifyFlowReplay(cand, flow_cfg_x, effective_profile,
                                        flow_model::FlowDispatchMode::kGccFlowAnalysis)
        .exact_rtl_match;
  };

  StageStepOutput step8b = InvertFindBasicBlocksWithChoices(
      stripped, effective_profile, assignments, guidance, flow_accepts_labels);
  if (!step8b.ok) {
    return step8b;
  }

  // Step 2 (Stage 8a): Copy Stage 8b's selected `has_label` flags onto
  // `flow_cfg_x` and run `InvertPropagateBlockWithChoices` with
  // `restore_label_deficits = false` (`0x00`-namespaced choices).
  RtlControlFlowGraph flow_with_labels = flow_cfg_x;
  for (size_t b = 0; b < flow_with_labels.rpo_blocks.size(); ++b) {
    flow_with_labels.rpo_blocks[b].has_label = step8b.cfg.rpo_blocks[b].has_label;
  }

  StageStepOutput step8a = InvertPropagateBlockWithChoices(
      flow_with_labels, effective_profile, assignments, guidance,
      flow_model::FlowDispatchMode::kGranularPropagateBlock, require_both_dispatch_modes,
      /*restore_label_deficits=*/false);
  if (!step8a.ok && !require_both_dispatch_modes) {
    StageStepOutput full_flow_step = InvertPropagateBlockWithChoices(
        flow_with_labels, effective_profile, assignments, guidance,
        flow_model::FlowDispatchMode::kGccFlowAnalysis,
        /*require_both_dispatch_modes=*/false, /*restore_label_deficits=*/false);
    if (full_flow_step.ok) {
      step8a = std::move(full_flow_step);
    }
  }
  if (!step8a.ok) {
    return step8a;
  }

  // Assemble the combined Stage 8 output: `0x00`-namespaced Stage 8a choices
  // followed by strictly disjoint `0x8B`-namespaced Stage 8b choices, exact
  // Stage 8a provenance (Stage 8b is strictly instruction-preserving), and
  // `.04.cse2` pass metadata.
  StageStepOutput out;
  out.ok = true;
  out.cfg = std::move(step8a.cfg);
  out.cfg.pass = RtlPassKind::kCse2;
  out.cfg.sideband.cse_jumps_altered = false;
  out.choice_points = std::move(step8a.choice_points);
  out.choice_points.insert(out.choice_points.end(),
                           std::make_move_iterator(step8b.choice_points.begin()),
                           std::make_move_iterator(step8b.choice_points.end()));
  out.output_block_to_input_blocks = std::move(step8a.output_block_to_input_blocks);
  out.output_insn_to_input_insn = std::move(step8a.output_insn_to_input_insn);
  out.output_insn_must_precede = std::move(step8a.output_insn_must_precede);
  return out;
}

RtlControlFlowGraph InvertPass08FlowAnalysis(const RtlControlFlowGraph& flow_cfg_x,
                                             const CompilationProfile& profile) {
  StageStepOutput step =
      InvertPass08FlowAnalysisWithChoices(flow_cfg_x, profile, /*assignments=*/{}, /*guidance=*/{},
                                          /*require_both_dispatch_modes=*/false);
  if (!step.ok || step.cfg.rpo_blocks.empty()) {
    return {};
  }
  return std::move(step.cfg);
}

}  // namespace rom_nom_nom::lifter
