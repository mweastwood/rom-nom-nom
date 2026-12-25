#ifndef ROM_NOM_NOM_LIFTER_PASS07_COMBINE_H_
#define ROM_NOM_NOM_LIFTER_PASS07_COMBINE_H_

#include "core/rtl_cfg.h"
#include "lifter/pipeline_search.h"

namespace rom_nom_nom::lifter {

// Whole-stage right-inverse $g_{\text{combine}}$ of Stage 7
// (`combine.c:combine_instructions` / `try_combine` -> `subst` ->
// `simplify_rtx`), gated on `optimize > 0` (`toplev.c:3003-3004`).
//
// Given a post-`combine` `.06.combine` `RtlControlFlowGraph` `combine_cfg_x`
// (`RtlPassKind::kCombine`) and `CompilationProfile` `profile`, recovers a
// recognizable pre-`combine` `.05.flow` (`RtlPassKind::kFlow`)
// `RtlControlFlowGraph` such that re-running Stage 7 reproduces `combine_cfg_x`
// bit-for-bit.
//
// Returns an empty `RtlControlFlowGraph` (`rpo_blocks.empty()`) if
// `combine_cfg_x` is empty or contains invalid / malformed RTL patterns,
// sideband, or CFG edges.
RtlControlFlowGraph InvertPass07Combine(const RtlControlFlowGraph& combine_cfg_x,
                                        const CompilationProfile& profile = {.optimize_level = 2,
                                                                             .c_flags = {"-O2"}});

// Choice-aware `PipelineSolver` Stage 7 entry point.
// When `require_both_dispatch_modes` is true, requires the recovered `.05.flow`
// preimage to replay identically under BOTH `kGranularPass` (used by
// `VerifySuffixRightInverse`) and `kGccCombineInstructions` (used by
// `VerifyCombineStageRightInverse`), emitting a minimal block-scoped
// `ConflictWitness` otherwise.
StageStepOutput InvertPass07CombineWithChoices(const RtlControlFlowGraph& combine_cfg_x,
                                               const CompilationProfile& profile,
                                               const StageAssignments& assignments,
                                               const StageGuidance& guidance = {},
                                               bool require_both_dispatch_modes = false);

inline RtlControlFlowGraph InvertCombine(const RtlControlFlowGraph& combine_cfg_x,
                                         const CompilationProfile& profile = {.optimize_level = 2,
                                                                              .c_flags = {"-O2"}}) {
  return InvertPass07Combine(combine_cfg_x, profile);
}

}  // namespace rom_nom_nom::lifter

namespace rom_nom_nom {
using lifter::InvertCombine;
using lifter::InvertPass07Combine;
}  // namespace rom_nom_nom

#endif  // ROM_NOM_NOM_LIFTER_PASS07_COMBINE_H_
