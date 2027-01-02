#ifndef ROM_NOM_NOM_LIFTER_INVERT_INSTANTIATE_VIRTUAL_REGS_H_
#define ROM_NOM_NOM_LIFTER_INVERT_INSTANTIATE_VIRTUAL_REGS_H_

#include "absl/status/statusor.h"
#include "core/rtl_cfg.h"
#include "lifter/pipeline_search.h"

namespace rom_nom_nom::lifter {

// Inverts GCC 2.7.2 `function.c:instantiate_virtual_regs` (Stage 13:
// post-`instantiate_virtual_regs` `.00.rtl` -> pre-`instantiate_virtual_regs`
// `.00.rtl`).
//
// Operates strictly on structured `RtlExpr` ASTs (`pattern` and `EXPR_LIST`
// `REG_NOTES` on non-`CALL_INSN`s), preserving `call_fusage`, `INSN_LIST`
// notes, loop notes, labels, barriers, `addr_vec_targets`, and
// `sideband.pointer_regnos` verbatim. Performs iterative backward multi-split
// collapsing (`S1`/`S2a`/`S2b`/`S3`/`S4`), restores MIPS virtual registers
// `68..71` (`virtual_incoming_args_rtx`, `virtual_stack_vars_rtx`,
// `virtual_stack_dynamic_rtx`, `virtual_outgoing_args_rtx`), and verifies exact
// image conformance via `virtual_regs_model::VerifyInstantiateVirtualRegsReplay`.
// Returns an error status on empty, malformed, loop-unbalanced, residual
// virtual-reg, or out-of-image input CFGs.
absl::StatusOr<RtlControlFlowGraph> InvertInstantiateVirtualRegsCfg(
    const RtlControlFlowGraph& post_cfg_x, const CompilationProfile& profile = {});

// Convenience wrapper returning an empty `RtlControlFlowGraph` on invalid or
// out-of-image input.
RtlControlFlowGraph InvertInstantiateVirtualRegs(const RtlControlFlowGraph& post_cfg_x,
                                                 const CompilationProfile& profile = {});

// Choice-aware `PipelineSolver` Stage 13 (`PipelineStage::kStage13Expand`)
// entry point.
//
// Exposes factored `0xD1`-namespaced `ChoicePoint`s strictly filtered by
// `virtual_regs_model::VerifyInstantiateVirtualRegsReplay`:
// - `kStackPointerMemOrigin` (1): block-grouped `MEM($sp)` origin choice,
//   `ChoiceScope = {block_indices = {b}}` (`hard_regs` strictly empty).
// - `kStackPointerValueOrigin` (2): per-insn non-`MEM` `$sp` value choice,
//   `ChoiceScope = {block_indices = {b}}` (`hard_regs` strictly empty).
// - `kCollapseVirtualRegSplit` (3): suffix-cutoff split choice (`<= 8`
//   alternatives), `ChoiceScope = {block_indices, pseudo_regs}`.
// - `kFramePointerOrigin` (4): bare `$fp` (outside `SUBREG` when
//   `var_offset != 0`) or zero-offset `SET_DEST == $fp` with non-virtual `REG`
//   source, `ChoiceScope = {block_indices = {b}}` (`hard_regs` strictly empty).
//
// Honors `guidance.suppress_choice_blocks`, emits identity block provenance and
// exact instruction provenance (mapping collapsed consumers to their original
// post-pass instruction indices), and returns minimal 1-block (or global)
// `ConflictWitness` on failure.
StageStepOutput InvertInstantiateVirtualRegsWithChoices(const RtlControlFlowGraph& post_cfg_x,
                                                        const CompilationProfile& profile,
                                                        const StageAssignments& assignments,
                                                        const StageGuidance& guidance = {});

}  // namespace rom_nom_nom::lifter

#endif  // ROM_NOM_NOM_LIFTER_INVERT_INSTANTIATE_VIRTUAL_REGS_H_
