#ifndef ROM_NOM_NOM_LIFTER_PIPELINE_SEARCH_H_
#define ROM_NOM_NOM_LIFTER_PIPELINE_SEARCH_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "core/rtl_cfg.h"

namespace rom_nom_nom::lifter {

// Inverse lifting stages in reverse GCC 2.7.2 compilation order (`Stage 0`
// through `Stage 13`, matching `RtlPassKind` progression from `.12.dbr` up to
// initial RTL/C expansion).
enum class PipelineStage : int {
  kStage0FinalAndGas = 0,
  kStage1DbrSchedule = 1,
  kStage2Jump2CrossJump = 2,
  kStage3Sched2PostReload = 3,
  kStage4GregReload = 4,
  kStage5LregLocalAlloc = 5,
  kStage6Sched1PreAlloc = 6,
  kStage7Combine = 7,
  kStage8Flow = 8,
  kStage9Cse2 = 9,
  kStage10Loop = 10,
  kStage11Cse1 = 11,
  kStage12Jump1 = 12,
  kStage13Expand = 13,
};

// Returns a stable human-readable identifier for `stage`.
std::string_view PipelineStageName(PipelineStage stage);

// Structured conflict witness returned when a downstream stage or its forward
// model rejects an upstream candidate CFG.
struct ConflictWitness {
  PipelineStage failing_stage = PipelineStage::kStage0FinalAndGas;
  absl::btree_set<size_t> blamed_blocks;
  absl::btree_set<int> blamed_hard_regs;
  absl::btree_set<int> blamed_pseudos;
  bool is_global_conflict = false;
  std::string reason;
};

// Local dependency scope attached to a revisable `ChoicePoint`. Disjoint
// scopes are solved independently without combinatorial blowup.
struct ChoiceScope {
  absl::btree_set<size_t> block_indices;
  absl::btree_set<int> hard_regs;
  absl::btree_set<int> pseudo_regs;
  bool is_global = false;

  bool Overlaps(const ConflictWitness& witness) const;
  bool OverlapsScope(const ChoiceScope& other) const;
};

// One revisable decision exposed by an inverse stage (`0` is always the
// fast-path top-1 default).
struct ChoicePoint {
  PipelineStage stage = PipelineStage::kStage0FinalAndGas;
  uint64_t choice_id = 0;
  ChoiceScope scope;
  size_t num_alternatives = 1;
  std::string debug_label;
};

// Per-stage sparse assignment mapping `choice_id -> alternative_index`.
// Omitted `choice_id`s default to `0`.
using StageAssignments = absl::btree_map<uint64_t, size_t>;

// Looks up `choice_id` in `assignments`, returning `0` (fast-path default) if absent.
inline size_t LookupChoiceAssignment(const StageAssignments& assignments, uint64_t choice_id) {
  const auto it = assignments.find(choice_id);
  return (it != assignments.end()) ? it->second : 0;
}

// Output of a single pipeline stage invocation.
struct StageStepOutput {
  bool ok = false;
  RtlControlFlowGraph cfg;
  std::vector<ChoicePoint> choice_points;
  ConflictWitness conflict;
  // Optional block-index provenance mapping `output_block_idx -> contributing
  // input block indices` (expressed in the previous stage's output block-index
  // space). Empty means identity (`out_b -> {out_b}`). Emitted `choice_points`
  // use this stage's output block indices, while downstream `ConflictWitness`
  // `blamed_blocks` are propagated backward through these maps stage by stage.
  std::vector<absl::btree_set<size_t>> output_block_to_input_blocks;
};

// Adapter interface for Stage 0 (`Stage0FunctionInput -> RtlControlFlowGraph`).
class Stage0EntryAdapter {
 public:
  virtual ~Stage0EntryAdapter() = default;
  virtual PipelineStage Stage() const { return PipelineStage::kStage0FinalAndGas; }
  virtual StageStepOutput Run(const Stage0FunctionInput& input,
                              const StageAssignments& assignments) const = 0;
};

// Adapter interface for CFG-to-CFG inverse stages (`Stage 1 .. Stage 13`).
class PipelineStageAdapter {
 public:
  virtual ~PipelineStageAdapter() = default;
  virtual PipelineStage Stage() const = 0;
  virtual StageStepOutput Run(const RtlControlFlowGraph& input,
                              const StageAssignments& assignments) const = 0;
};

// Wraps an existing single-candidate Stage 0 function into `Stage0EntryAdapter`.
std::unique_ptr<Stage0EntryAdapter> MakeSingleCandidateStage0Adapter(
    std::function<RtlControlFlowGraph(const Stage0FunctionInput&)> fn,
    std::string failure_reason = "Stage 0 produced empty CFG");

// Wraps an existing single-candidate CFG pass into `PipelineStageAdapter`.
std::unique_ptr<PipelineStageAdapter> MakeSingleCandidateStageAdapter(
    PipelineStage stage, std::function<RtlControlFlowGraph(const RtlControlFlowGraph&)> fn,
    std::string failure_reason = "");

// Wraps a multi-candidate Stage 0 callback into `Stage0EntryAdapter`.
std::unique_ptr<Stage0EntryAdapter> MakeStage0Adapter(
    std::function<StageStepOutput(const Stage0FunctionInput&, const StageAssignments&)> fn);

// Wraps a multi-candidate CFG stage callback into `PipelineStageAdapter`.
std::unique_ptr<PipelineStageAdapter> MakePipelineStageAdapter(
    PipelineStage stage,
    std::function<StageStepOutput(const RtlControlFlowGraph&, const StageAssignments&)> fn);

struct PipelineSearchOptions {
  size_t max_backtracks = 64;
  size_t max_stage_evaluations = 256;
  bool enable_conflict_directed_backjumping = true;
};

struct PipelineSearchStats {
  size_t backtracks = 0;
  size_t stage_evals = 0;
  size_t nogood_prunes = 0;
  absl::btree_map<PipelineStage, size_t> per_stage_evals;
};

struct PipelineSearchResult {
  bool ok = false;
  RtlControlFlowGraph final_cfg;
  absl::btree_map<PipelineStage, RtlControlFlowGraph> stage_cfgs;
  ConflictWitness last_conflict;
  PipelineSearchStats stats;
  absl::btree_map<PipelineStage, StageAssignments> chosen_assignments;
};

// Factored multi-candidate, conflict-directed backtracking solver across an
// ordered chain of inverse pipeline stages.
//
// Invariants:
// - Fast path: empty `StageAssignments` executes `0 .. N-1` once (`backtracks == 0`).
// - Prefix caching: backtracking to stage `k` reuses cached outputs `0 .. k-1`.
// - Conflict-directed backjumping & nogood pruning: only advances choices whose
//   scopes intersect the failing `ConflictWitness` (widening along transitive
//   overlapping-scope dependencies when direct choices are exhausted) while
//   preserving disjoint-scope assignments.
// - Strict determinism: ordered `absl::btree_*` containers and canonical
//   `(stage_idx, choice_id)` tie-breaking throughout.
class PipelineSolver {
 public:
  PipelineSolver(std::unique_ptr<Stage0EntryAdapter> stage0,
                 std::vector<std::unique_ptr<PipelineStageAdapter>> stages);

  explicit PipelineSolver(std::vector<std::unique_ptr<PipelineStageAdapter>> stages);

  PipelineSearchResult SolveFromStage0(const Stage0FunctionInput& input,
                                       const PipelineSearchOptions& options = {}) const;

  PipelineSearchResult SolveFromCfg(const RtlControlFlowGraph& input,
                                    const PipelineSearchOptions& options = {}) const;

 private:
  std::unique_ptr<Stage0EntryAdapter> stage0_;
  std::vector<std::unique_ptr<PipelineStageAdapter>> stages_;
};

}  // namespace rom_nom_nom::lifter

#endif  // ROM_NOM_NOM_LIFTER_PIPELINE_SEARCH_H_
