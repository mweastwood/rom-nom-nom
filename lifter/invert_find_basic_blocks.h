#ifndef ROM_NOM_NOM_LIFTER_INVERT_FIND_BASIC_BLOCKS_H_
#define ROM_NOM_NOM_LIFTER_INVERT_FIND_BASIC_BLOCKS_H_

#include <functional>

#include "absl/status/statusor.h"
#include "core/rtl_cfg.h"
#include "lifter/pipeline_search.h"

namespace rom_nom_nom::lifter {

// Inverts GCC 2.7.2 `flow.c:find_basic_blocks` (`-O1/-O2/-O3`) and `-O0`
// pass-through (Stage 8b: post-`find_basic_blocks` `RtlPassKind::kFlow` ->
// `.04.cse2` `RtlPassKind::kCse2`).
//
// Preserves all non-flow metadata verbatim without fabricating bogus dead
// blocks at `alt == 0`, restores implicit unreferenced block labels (both
// structural empty/fallthrough splits and exact label-index deficit recovery),
// and verifies exact image conformance via `flow_model::VerifyFindBasicBlocksReplay`.
// Returns an error status on empty, malformed, loop-unbalanced, or out-of-image
// input CFGs.
absl::StatusOr<RtlControlFlowGraph> InvertFindBasicBlocksCfg(
    const RtlControlFlowGraph& flow_cfg_x, const CompilationProfile& profile = {});

// Convenience wrapper returning an empty `RtlControlFlowGraph` on invalid or
// out-of-image input.
RtlControlFlowGraph InvertFindBasicBlocks(const RtlControlFlowGraph& flow_cfg_x,
                                          const CompilationProfile& profile = {});

// Choice-aware `PipelineSolver` Stage 8b entry point.
//
// Exposes a bounded, segment-scoped `ChoicePoint` (`kPlaceUnreferencedBlockLabel`,
// `0x8B`-namespaced `choice_id`, widened contiguous `ChoiceScope`, `<= 8`
// locally replay-verified alternatives) ONLY when a post-`find_basic_blocks`
// label-index deficit directly witnesses ambiguous unreferenced `CODE_LABEL`
// placement (`seg_deficit > 0 && eligible.size() > seg_deficit`). On normal
// injective CFGs emits zero choices (`backtracks == 0`). Emits exact identity
// block/instruction provenance and minimal 1-block (or global) `ConflictWitness`
// on failure.
// When `candidate_accept_fn` is non-empty, each `find_basic_blocks`-verified
// label-placement subset is also filtered through `candidate_accept_fn` (e.g.,
// full `flow_model::VerifyFlowReplay` when composed inside Stage 8), promoting
// the first accepted subset to `alt == 0` even when choices are suppressed or
// only one subset passes.
StageStepOutput InvertFindBasicBlocksWithChoices(
    const RtlControlFlowGraph& flow_cfg_x, const CompilationProfile& profile,
    const StageAssignments& assignments, const StageGuidance& guidance = {},
    std::function<bool(const RtlControlFlowGraph&)> candidate_accept_fn = {});

}  // namespace rom_nom_nom::lifter

#endif  // ROM_NOM_NOM_LIFTER_INVERT_FIND_BASIC_BLOCKS_H_
