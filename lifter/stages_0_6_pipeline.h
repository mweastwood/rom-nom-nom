#ifndef ROM_NOM_NOM_LIFTER_STAGES_0_6_PIPELINE_H_
#define ROM_NOM_NOM_LIFTER_STAGES_0_6_PIPELINE_H_

#include "core/rtl_cfg.h"
#include "lifter/pipeline_search.h"

namespace rom_nom_nom::lifter {

struct Stages0To6PipelineOptions {
  // When true (default), Stage 3 (`kSched2`), Stage 4 (`global_alloc`),
  // Stage 5 (`local_alloc`), and Stage 6 (`kSched1`) verify forward replay and
  // emit block-scoped `ConflictWitness`es on mismatch to drive `PipelineSolver`
  // backtracking.
  bool verify_sched_replay = true;

  // Fine-grained gates (default true; also gated by `verify_sched_replay`)
  // allowing targeted Stages 3..6 callers to disable Stage 3 `kSched2` replay
  // or Stage 4/5 register-allocator replay while keeping Stage 6 `kSched1`
  // replay verification active.
  bool verify_sched2_replay = true;
  bool verify_alloc_replay = true;

  // Input pass kind for `SolveFromCfg` (defaults to `kDbr`, starting at Stage 1).
  // Setting `start_pass = RtlPassKind::kSched2` constructs a Stages 3..N solver
  // directly accepting post-`sched2` CFGs.
  RtlPassKind start_pass = RtlPassKind::kDbr;
};

// Builds a `PipelineSolver` wired across the production Stages 0..N inverse
// passes (`pass00_final_and_gas` -> `pass01_dbr_schedule` ->
// `pass02_jump2_cross_jump` -> `pass03_sched2_post_reload` ->
// `pass04_greg_reload` -> `pass05_lreg_local_alloc` ->
// `pass06_sched1_pre_alloc`) up to `target_pass`, using GCC 2.7.2 active-stage
// gating derived from `profile`.
PipelineSolver MakeStages0To6PipelineSolver(const CompilationProfile& profile,
                                            RtlPassKind target_pass = RtlPassKind::kCombine,
                                            Stages0To6PipelineOptions options = {});

// Memoized Stage 3 solver step (`InvertScheduleBlockWithChoices` + optional
// `kSched2` forward replay conflict witness +
// `InvertThreadPrologueAndEpilogueInsnsWithChoices` + post-strip liveness)
// used by `MakeStages0To6PipelineSolver`.
StageStepOutput EvaluateStages0To6Stage3Step(const RtlControlFlowGraph& sched2_cfg_x,
                                             const CompilationProfile& profile,
                                             const StageAssignments& assignments,
                                             bool verify_sched_replay = false,
                                             bool emit_stage3_choices = true,
                                             const StageGuidance& guidance = {});

}  // namespace rom_nom_nom::lifter

#endif  // ROM_NOM_NOM_LIFTER_STAGES_0_6_PIPELINE_H_
