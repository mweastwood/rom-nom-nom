#ifndef ROM_NOM_NOM_LIFTER_INVERT_PROPAGATE_BLOCK_H_
#define ROM_NOM_NOM_LIFTER_INVERT_PROPAGATE_BLOCK_H_

#include "absl/status/statusor.h"
#include "core/rtl_cfg.h"
#include "lifter/flow_model.h"
#include "lifter/pipeline_search.h"

namespace rom_nom_nom::lifter {

// Inverts GCC 2.7.2 `flow.c:propagate_block` / `life_analysis` (`-O1/-O2/-O3`)
// and `stupid.c:stupid_life_analysis` (`-O0`) (Stage 8a: `.05.flow` ->
// post-`find_basic_blocks` pre-`life_analysis`).
//
// Strips `flow`-generated `REG_DEAD`/`REG_UNUSED` notes and flow-computed
// sideband maps while preserving all non-liveness notes, `CALL_INSN`
// `call_fusage`, `max_regno`, and `pointer_regnos`, then verifies exact image
// conformance via `flow_model`. Returns an error status on empty, malformed,
// loop-unbalanced, or out-of-image input CFGs.
absl::StatusOr<RtlControlFlowGraph> InvertPropagateBlockCfg(
    const RtlControlFlowGraph& flow_cfg_x, const CompilationProfile& profile = {},
    flow_model::FlowDispatchMode mode = flow_model::FlowDispatchMode::kGranularPropagateBlock);

// Convenience wrapper returning an empty `RtlControlFlowGraph` on invalid or
// out-of-image input.
RtlControlFlowGraph InvertPropagateBlock(const RtlControlFlowGraph& flow_cfg_x,
                                         const CompilationProfile& profile = {});

// Choice-aware `PipelineSolver` Stage 8a entry point.
//
// Exposes factored block-scoped `ChoicePoint`s (`alt == 0` canonical fast path;
// `alt >= 1` locally verified witnessed dead-insn restorations for orphaned
// `REG_WAS_0` and orphaned non-call `REG_LIBCALL` `CLOBBER` insns), exact
// block/instruction provenance (`output_block_to_input_blocks`,
// `output_insn_to_input_insn`, `output_insn_must_precede`), and a minimal
// 1-block `ConflictWitness` (with `preferred_block_dead_note_orders` on
// permutation mismatches and `blamed_pseudos` strictly for cross-block
// mismatched pseudos) whenever `flow_model` rejects a block.
//
// When `require_both_dispatch_modes` is true, requires the candidate pre-flow
// CFG to match BOTH `mode` and its paired dispatch mode
// (`kGranularPropagateBlock` <-> `kGccLifeAnalysis`).
//
// When `restore_label_deficits` is true (default), automatically detects and
// restores sequential `L<k>` unreferenced `CODE_LABEL` deficits stripped by
// `BuildCanonicalCfgFromFlatRtlItems` on `pass == kFlow` (with ranked-subset
// fallback if canonical `S0` splits a `last_mem_set` block). Pass `false` when
// Stage 8b (`InvertFindBasicBlocksWithChoices`) has already selected `has_label`
// placements on the input CFG.
StageStepOutput InvertPropagateBlockWithChoices(
    const RtlControlFlowGraph& flow_cfg_x, const CompilationProfile& profile,
    const StageAssignments& assignments, const StageGuidance& guidance = {},
    flow_model::FlowDispatchMode mode = flow_model::FlowDispatchMode::kGranularPropagateBlock,
    bool require_both_dispatch_modes = false, bool restore_label_deficits = true);

}  // namespace rom_nom_nom::lifter

#endif  // ROM_NOM_NOM_LIFTER_INVERT_PROPAGATE_BLOCK_H_
