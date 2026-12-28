#ifndef ROM_NOM_NOM_LIFTER_INVERT_TRY_COMBINE_H_
#define ROM_NOM_NOM_LIFTER_INVERT_TRY_COMBINE_H_

#include "absl/status/statusor.h"
#include "core/rtl_cfg.h"
#include "lifter/pipeline_search.h"

namespace rom_nom_nom::lifter {

// Inverts GCC 2.7.2 `combine.c:try_combine` / `combine_instructions`
// (Stage 7: `RtlPassKind::kCombine` -> `RtlPassKind::kFlow`).
//
// Recovers authentic `.05.flow` MIPS preimages for combined `mips.md`
// instructions (extended loads, compound memory addresses preferring phantom
// pointers with fresh-temp fallback, `TARGET_64BIT` combiner-only idioms,
// FP-mem & `fix -> mem` via `i3_subst_into_i2`, MIPS4 `fmadd`/`mad*`, SCC
// constant folds, and Tier-2 branch/algebraic/`alloca` splits), verifies exact
// replay via `combine_model`, and resolves non-idempotency hazards. Returns an
// error status on empty or malformed input CFGs.
absl::StatusOr<RtlControlFlowGraph> InvertTryCombineCfg(const RtlControlFlowGraph& combine_cfg_x,
                                                        const CompilationProfile& profile = {});

// Convenience wrapper returning an empty `RtlControlFlowGraph` on invalid input.
RtlControlFlowGraph InvertTryCombine(const RtlControlFlowGraph& combine_cfg_x,
                                     const CompilationProfile& profile = {});

// Choice-aware `PipelineSolver` Stage 7 entry point.
// Emits factored block-scoped `ChoicePoint`s (never coupling disjoint blocks
// through cross-block `pseudo_regs`), exact block/instruction provenance,
// `output_insn_must_precede` def-use edges for introduced temporaries, and a
// minimal 1-block `ConflictWitness` (with optional pass-agnostic
// `preferred_block_insn_orders`) whenever `combine_model` rejects a block.
// When `require_both_dispatch_modes` is true, requires the candidate `.05.flow`
// CFG to match BOTH `DispatchMode::kGranularPass` and
// `DispatchMode::kGccCombineInstructions`.
StageStepOutput InvertTryCombineWithChoices(const RtlControlFlowGraph& combine_cfg_x,
                                            const CompilationProfile& profile,
                                            const StageAssignments& assignments,
                                            const StageGuidance& guidance = {},
                                            bool require_both_dispatch_modes = false);

}  // namespace rom_nom_nom::lifter

#endif  // ROM_NOM_NOM_LIFTER_INVERT_TRY_COMBINE_H_
