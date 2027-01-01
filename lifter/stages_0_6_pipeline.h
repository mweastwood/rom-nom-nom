#ifndef ROM_NOM_NOM_LIFTER_STAGES_0_6_PIPELINE_H_
#define ROM_NOM_NOM_LIFTER_STAGES_0_6_PIPELINE_H_

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "core/rtl_cfg.h"
#include "lifter/local_alloc_model.h"
#include "lifter/pipeline_search.h"

namespace rom_nom_nom::lifter {

struct Stages0To6PipelineOptions {
  // When true (default), Stage 3 (`kSched2`), Stage 4 (`global_alloc`),
  // Stage 5 (`local_alloc`), Stage 6 (`kSched1`), Stage 7 (`combine`), and
  // Stage 8 (`flow`) verify forward replay and emit block-scoped
  // `ConflictWitness`es on mismatch to drive `PipelineSolver` backtracking.
  bool verify_sched_replay = true;

  // Fine-grained gates (default true; also gated by `verify_sched_replay`)
  // allowing targeted Stages 3..8 callers to disable Stage 3 `kSched2` replay,
  // Stage 4/5 register-allocator replay, Stage 7 `combine` replay, or Stage 8
  // `flow` replay while keeping other stage replay verification active.
  bool verify_sched2_replay = true;
  bool verify_alloc_replay = true;
  bool verify_combine_replay = true;
  bool verify_flow_replay = true;

  // Input pass kind for `SolveFromCfg` (defaults to `kDbr`, starting at Stage 1).
  // Setting `start_pass = RtlPassKind::kSched2` constructs a Stages 3..N solver
  // directly accepting post-`sched2` CFGs.
  RtlPassKind start_pass = RtlPassKind::kDbr;
};

// Builds a `PipelineSolver` wired across the production Stages 0..N inverse
// passes (`pass00_final_and_gas` -> `pass01_dbr_schedule` ->
// `pass02_jump2_cross_jump` -> `pass03_sched2_post_reload` ->
// `pass04_greg_reload` -> `pass05_lreg_local_alloc` ->
// `pass06_sched1_pre_alloc` -> `pass07_combine` -> `pass08_flow_analysis`) up
// to `target_pass`, using GCC 2.7.2 active-stage gating derived from `profile`.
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

// Clears thread-local stage memoization caches in `stages_0_6_pipeline`
// (primarily for cold-vs-warm equivalence and invalidation tests).
void ClearStages0To6MemoCaches();

namespace stages_0_6_internal {

struct LocalAllocReplayMismatch {
  size_t block = 0;
  size_t mismatches = 0;
  std::vector<std::vector<size_t>> guidance_perms;
};

struct LocalAllocReplayCheckResult {
  std::optional<LocalAllocReplayMismatch> mismatch;
  std::vector<std::vector<std::pair<size_t, size_t>>> must_precede;
};

// Mirrors `local-alloc.c:2073-2217` (`find_free_reg` ascending scan): extracts
// pre-`local_alloc` overlap `must_precede` edges for uniquely blocked local
// quantities on `blk`.
std::vector<std::pair<size_t, size_t>> BuildLocalAllocOverlapMustPrecedeForBlock(
    const RtlBasicBlock& blk, const LocalBlockAllocModel& model,
    const absl::btree_map<int, int>& sim_hr,
    const absl::btree_map<std::pair<size_t, size_t>, int>& sim_scratch_hr);

// Replays `local-alloc.c:block_alloc` across all blocks of `.lreg` CFG
// `lreg_cfg`, returning the first mismatched block (with verified Stage-5
// hoisting guidance permutations) or per-block overlap `must_precede` edges.
LocalAllocReplayCheckResult CheckLocalAllocReplayAndExtractMustPrecede(
    const RtlControlFlowGraph& lreg_cfg, const CompilationProfile& profile);

// Reorders only the existing `REG_DEAD` multiset on instructed outputs of a
// stage while preserving `call_fusage` and all other notes verbatim.
void ApplyPreferredOutputDeadNoteOrders(RtlControlFlowGraph* cfg, const StageGuidance& guidance);

// Mirrors `global.c:594-607` (`allocno_compare` `allocno_live_length`) +
// `reload1.c:3497` (`retry_global_alloc`): builds ranked Stage-3 guidance
// permutations for a single `global_alloc` mismatch site `(regno, target_hr,
// sim_hr, nregs)` on `.09.greg` block `b`.
std::vector<std::vector<size_t>> BuildGlobalAllocGuidanceForSingleMismatchSite(
    const RtlControlFlowGraph& greg_cfg, size_t b, int regno, int target_hr, int sim_hr, int nregs,
    const CompilationProfile& profile);

// Mirrors `reload1.c:566-583, 1917-1929` and `reload.c:2504-2508`: when Stage 4
// reconstructs an unallocated `REG_EQUIV (const_double ...)` init at its
// post-reload rematerialized site, emits a block-scoped Stage-4 `ChoicePoint`
// (`alt = 0` unchanged; `alt = 1..K` hoists `1..K` non-note insns earlier
// within the same call-free / def-free prefix) and applies `assignments`.
void ApplyStage4ConstDoubleInitHoistChoices(RtlControlFlowGraph* lreg_cfg,
                                            const StageAssignments& assignments,
                                            std::vector<ChoicePoint>* out_choices);

// Mirrors `local-alloc.c:1600-1700` and `flow.c:2185-2320`: when Stage 4's
// local-alloc priority reconciliation inflated `reg_n_refs` above authentic
// `flow.c` counts, emits a Stage-4 `ChoicePoint` (`alt = 0` keeps Stage 4's
// reconciled refs so Stages 5/6 converge first; `alt = 1` strips synthetic
// local-block ref inflation when Stage 8 reports a local-ref conflict).
void ApplyStage4AuthenticLocalRefsChoices(
    RtlControlFlowGraph* lreg_cfg, const CompilationProfile& profile,
    const StageAssignments& assignments, const StageGuidance& guidance,
    std::vector<ChoicePoint>* out_choices,
    std::optional<size_t>* out_unpaired_libcall_conflict_block = nullptr);

// Mirrors `flow.c:1907-1928, 2131-2136, 2504-2520` and `reload1.c:569, 3948`:
// canonicalizes `PARALLEL` multi-scratch `REG_UNUSED` order and restores
// `REG_DEAD` on consumers of cross-block unallocated `REG_EQUIV (const_double)`
// pseudos for Stage 4 -> Stage 8 `kCse2` chains.
void CanonicalizeStage4FlowNotesForCse2(RtlControlFlowGraph* lreg_cfg,
                                        const CompilationProfile& profile);

// Mirrors `flow.c:1218-1226, 2185-2320`: checks strictly locally on Stage 8's
// input `.05.flow` CFG `in` and inverted `.04.cse2` CFG `pre_flow_cfg` whether
// any single-block local pseudo carries an inflated `reg_n_refs` above
// `flow.c`'s forward-computed count, returning the first such block index.
std::optional<size_t> FindStage8LocalRefInflationConflictBlock(
    const RtlControlFlowGraph& in, const RtlControlFlowGraph& pre_flow_cfg,
    const CompilationProfile& profile, const StageGuidance& guidance);

// Detects trailing speculative `B0` round-trip entry call-arg copies
// (`(set p $a_i) ... (set $a_i p)`) in Stage 4's `kLreg` output when stripping
// synthetic `reg_n_refs`/`reg_live_length` edits triggers an authentic
// `global_alloc` or `B0` `local_alloc` mismatch on one of those pseudos.
absl::btree_set<int> CollectSpeculativeB0RoundTripCallArgConflictRegs(
    const RtlControlFlowGraph& lreg_cfg, const absl::btree_set<int>& auth_mismatched_pseudos,
    const CompilationProfile& profile);

// Mirrors `sched.c:4915-4965` and `local-alloc.c:1021-1064`: verifies in
// O(|pseudos|) that replaying `kSched1` does not silently flip a pseudo's
// `reg_n_sets == 1` predicate or clear a positive `reg_n_calls_crossed` count.
bool VerifySched1ReplaySidebandMatch(const RtlControlFlowGraph& in,
                                     const RtlControlFlowGraph& replayed,
                                     ConflictWitness* conflict);

// Computes full-length ranked `Phase::kSched1` instruction permutations for
// `in_cfg.rpo_blocks[block_idx]`, preserving leading/trailing `prefix`/`suffix`
// notes on any block index.
std::vector<std::vector<size_t>> BuildSched1GuidancePermutations(
    const RtlControlFlowGraph& in_cfg, const RtlControlFlowGraph& replayed_cfg, size_t block_idx,
    const CompilationProfile& profile, const StageGuidance& guidance);

}  // namespace stages_0_6_internal

}  // namespace rom_nom_nom::lifter

#endif  // ROM_NOM_NOM_LIFTER_STAGES_0_6_PIPELINE_H_
