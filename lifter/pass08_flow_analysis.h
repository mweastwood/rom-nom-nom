#ifndef ROM_NOM_NOM_LIFTER_PASS08_FLOW_ANALYSIS_H_
#define ROM_NOM_NOM_LIFTER_PASS08_FLOW_ANALYSIS_H_

#include "core/rtl_cfg.h"
#include "lifter/pipeline_search.h"

namespace rom_nom_nom::lifter {

// Whole-stage right-inverse $g_{\text{flow}}$ of Stage 8 (`flow.c:flow_analysis`
// = `find_basic_blocks` + `life_analysis` / `propagate_block` at `-O1/-O2/-O3`;
// `stupid.c:stupid_life_analysis` at `-O0`, `toplev.c:2954-2990`).
//
// Given a post-`flow` `.05.flow` `RtlControlFlowGraph` `flow_cfg_x`
// (`RtlPassKind::kFlow`) and `CompilationProfile` `profile`, recovers a
// recognizable pre-`flow` `.04.cse2` (`RtlPassKind::kCse2`)
// `RtlControlFlowGraph` such that re-running Stage 8 reproduces `flow_cfg_x`
// bit-for-bit.
//
// Returns an empty `RtlControlFlowGraph` (`rpo_blocks.empty()`) if `flow_cfg_x`
// is empty, malformed, loop-unbalanced, or out of the image of Stage 8.
RtlControlFlowGraph InvertPass08FlowAnalysis(const RtlControlFlowGraph& flow_cfg_x,
                                             const CompilationProfile& profile = {
                                                 .optimize_level = 2, .c_flags = {"-O2"}});

// Choice-aware `PipelineSolver` Stage 8 entry point.
// Composes Stage 8b (`InvertFindBasicBlocksWithChoices`, `0x8B`-namespaced
// label-deficit choices filtered by `flow_model::VerifyFlowReplay`) and Stage 8a
// (`InvertPropagateBlockWithChoices`, `0x00`-namespaced dead-insn restoration
// choices with `restore_label_deficits = false`), preserving exact Stage 8a
// block/instruction provenance and minimal `ConflictWitness` attribution.
//
// When `require_both_dispatch_modes` is true, requires the recovered `.04.cse2`
// preimage to replay identically under BOTH `kGranularPropagateBlock` (used by
// `VerifySuffixRightInverse`) and `kGccLifeAnalysis` / `kGccFlowAnalysis` (used
// by `VerifyFlowStageRightInverse`).
StageStepOutput InvertPass08FlowAnalysisWithChoices(const RtlControlFlowGraph& flow_cfg_x,
                                                    const CompilationProfile& profile,
                                                    const StageAssignments& assignments,
                                                    const StageGuidance& guidance = {},
                                                    bool require_both_dispatch_modes = false);

inline RtlControlFlowGraph InvertFlowAnalysis(const RtlControlFlowGraph& flow_cfg_x,
                                              const CompilationProfile& profile = {
                                                  .optimize_level = 2, .c_flags = {"-O2"}}) {
  return InvertPass08FlowAnalysis(flow_cfg_x, profile);
}

}  // namespace rom_nom_nom::lifter

namespace rom_nom_nom {
using lifter::InvertFlowAnalysis;
using lifter::InvertPass08FlowAnalysis;
}  // namespace rom_nom_nom

#endif  // ROM_NOM_NOM_LIFTER_PASS08_FLOW_ANALYSIS_H_
