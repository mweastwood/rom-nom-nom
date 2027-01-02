#ifndef ROM_NOM_NOM_LIFTER_INVERT_EXPAND_FUNCTION_END_H_
#define ROM_NOM_NOM_LIFTER_INVERT_EXPAND_FUNCTION_END_H_

#include <cstddef>
#include <memory>
#include <string_view>
#include <vector>

#include "absl/status/statusor.h"
#include "core/c_ast.h"
#include "core/rtl_cfg.h"
#include "lifter/pipeline_search.h"

namespace rom_nom_nom::lifter {

// Recovered pre-`expand_function_end` `(body_cfg, func_decl)` pair such that
// replaying GCC 2.7.2 `function.c:expand_function_end` reproduces `post_cfg_x`.
struct ExpandFunctionEndPreImage {
  RtlControlFlowGraph body_cfg;
  FunctionDeclaration func_decl =
      FunctionDeclaration(CType::Void(), "harness_func", {}, std::make_unique<CompoundStatement>());
  // Optional `-O0` (`obey_regdecls`) `SAVE_EXPR` pseudo-register list
  // (`function.c:5328-5332`) in `save_expr_regs` traversal order, plus the
  // instruction index in block 0 where `parm_birth_insn` sits.
  std::vector<int> save_expr_regnos;
  size_t save_expr_birth_insn_index = 0;
};

// Inverts GCC 2.7.2 `function.c:expand_function_end` (Stage 13:
// post-`expand_function_end` `.00.rtl` -> pre-`expand_function_end`
// `(body_cfg, func_decl)`).
//
// Operates strictly on structured `RtlExpr` / `RtlPatternAndNotes` ASTs,
// preserves `call_fusage` / `has_explicit_call_fusage`, loop notes, labels,
// barriers, `addr_vec_targets`, and `sideband` verbatim on retained
// instructions, recovers canonical `func_decl.ReturnType()` and `-O0`
// `obey_regdecls` parameter slots, and verifies exact image conformance via
// `expand_function_end_model::VerifyExpandFunctionEndReplay`.
absl::StatusOr<ExpandFunctionEndPreImage> InvertExpandFunctionEnd(
    const RtlControlFlowGraph& post_cfg_x, const CompilationProfile& profile = {},
    std::string_view function_name = "");

// Choice-aware `PipelineSolver` Stage 13 (`PipelineStage::kStage13Expand`)
// entry point for `function.c:expand_function_end`.
//
// Exposes factored `0xD2`-namespaced `ChoicePoint`s strictly filtered by
// `expand_function_end_model::VerifyExpandFunctionEndReplay` (`hard_regs`
// strictly empty):
// - `kRetainCoalescedEndLabel` (1): when `selected_k == 0` and no conditional
//   jump, `addr_vec_targets`, or non-final/note `label_ref` targets `B_end`,
//   chooses between stripping `B_end` (`alt == 0`) and retaining empty labeled
//   `B_end` as a coalesced end-of-body label (`alt == 1`).
// - `kObeyRegdeclsParmUseCount` (2): under `-O0` (`obey_regdecls == 1`),
//   chooses among replay-verified counts `k` of trailing ascending
//   `(use (reg... 72..72+k-1))` instructions attributed to `expand_function_end`
//   (largest verified `k` at `alt == 0`, down to smaller verified `k` values).
//
// Uses input-space `block_idx` for `choice_id` and
// `guidance.suppress_choice_blocks` (honoring explicit non-zero entries in
// `assignments`), output-space `block_indices` in `ChoiceScope`, emits exact
// block and instruction provenance maps, and returns minimal `ConflictWitness`
// on any out-of-image or malformed input.
StageStepOutput InvertExpandFunctionEndWithChoices(
    const RtlControlFlowGraph& post_cfg_x, const CompilationProfile& profile,
    const StageAssignments& assignments, const StageGuidance& guidance = {},
    ExpandFunctionEndPreImage* out_preimage = nullptr, std::string_view function_name = "");

}  // namespace rom_nom_nom::lifter

#endif  // ROM_NOM_NOM_LIFTER_INVERT_EXPAND_FUNCTION_END_H_
