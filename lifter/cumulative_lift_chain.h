#ifndef LIFTER_CUMULATIVE_LIFT_CHAIN_H_
#define LIFTER_CUMULATIVE_LIFT_CHAIN_H_

#include <string>

#include "absl/container/btree_map.h"
#include "core/rtl_cfg.h"
#include "lifter/pipeline_search.h"

namespace rom_nom_nom::lifter {

// Result of lifting a `Stage0FunctionInput` through inverse stages 0..S
// (`kDbr` -> `kJump2` -> `kSched2` -> `kGreg` -> `kLreg` -> `kSched` ->
// `kCombine`, extensible to Stages 7..13) via `PipelineSolver`.
struct CumulativeLiftChain {
  // Effective compilation profile (including linked-ROM `$gp` symbol sizes
  // inferred from `vram_to_symbol` / `vram_to_symbol_size`, matching
  // `RightInverseVerifier::VerifySuffixRightInverse`).
  CompilationProfile effective_profile;

  // Lifted CFG snapshot after each stage up to `deepest_pass`.
  absl::btree_map<RtlPassKind, RtlControlFlowGraph> stages;
  RtlPassKind deepest_pass = RtlPassKind::kDbr;
  std::string failure_stage;
  PipelineSearchStats search_stats;

  bool Ok() const { return failure_stage.empty() && stages.contains(deepest_pass); }
};

// Reconstructs the effective `CompilationProfile` for `input_x`, matching
// `RightInverseVerifier::VerifySuffixRightInverse` on both relocatable `.o`
// and fixed-VRAM linked-ROM inputs.
CompilationProfile BuildEffectiveStage0Profile(const Stage0FunctionInput& input_x);

// Lifts `input_x` from Stage 0 (`.12.dbr`) up to `target_pass` using
// `PipelineSolver`, applying active-stage gating identical to GCC 2.7.2 and
// `RightInverseVerifier::VerifySuffixRightInverse`. On search budget exhaustion
// or unresolvable schedule-replay conflict, falls back to the fast-path chain
// without replay rejection so callers still receive populated stage CFGs.
CumulativeLiftChain LiftCumulativeChain(const Stage0FunctionInput& input_x, RtlPassKind target_pass,
                                        const PipelineSearchOptions& search_options = {});

}  // namespace rom_nom_nom::lifter

#endif  // LIFTER_CUMULATIVE_LIFT_CHAIN_H_
