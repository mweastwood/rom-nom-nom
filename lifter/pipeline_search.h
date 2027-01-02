#ifndef ROM_NOM_NOM_LIFTER_PIPELINE_SEARCH_H_
#define ROM_NOM_NOM_LIFTER_PIPELINE_SEARCH_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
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
  // Optional pass-agnostic ordering witness: for a blamed block `b` (in the
  // failing stage's input block-index space), lists one or more ranked
  // preferred permutations of distinct input instruction indices that would
  // satisfy this stage.
  absl::btree_map<size_t, std::vector<std::vector<size_t>>> preferred_block_insn_orders;
  // Optional pass-agnostic per-instruction `REG_DEAD` note-order witness:
  // `preferred_block_dead_note_orders[b][i]` lists the preferred register-number
  // ordering for the existing `REG_DEAD` multiset on instruction `i` of block `b`.
  absl::btree_map<size_t, absl::btree_map<size_t, std::vector<int>>>
      preferred_block_dead_note_orders;
};

// Optional pass-agnostic refinement guidance propagated across stages:
// - `preferred_input_insn_order`: back-propagated from downstream conflicts.
// - `input_insn_must_precede`: forward-propagated partial-order edges `(u, v)`
//   on this stage's input instructions that upstream stages cannot invert.
struct StageGuidance {
  absl::btree_map<size_t, std::vector<size_t>> preferred_input_insn_order;
  absl::btree_map<size_t, std::vector<std::pair<size_t, size_t>>> input_insn_must_precede;
  // Optional pass-agnostic per-output-block `REG_DEAD` note-order refinement:
  // reorders only an instruction's already-present `REG_DEAD` multiset without
  // adding or removing any note.
  absl::btree_map<size_t, absl::btree_map<size_t, std::vector<int>>>
      preferred_output_dead_note_orders;
  // Optional solver hint: blocks whose local choices cannot be explored under
  // the current search constraint (e.g. discrepancy-first single-stage probe
  // when an upstream choice on the block is already non-zero), allowing the
  // stage to skip eager choice-alternative enumeration on those blocks.
  absl::btree_set<size_t> suppress_choice_blocks;
  // Optional solver hint: blocks for which the deepest upstream guidance-
  // capable stage has no remaining order-refinement budget, allowing downstream
  // conflict reporters to skip expensive preferred-order enumeration.
  absl::btree_set<size_t> skip_order_guidance_blocks;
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
  // When true, a non-zero assignment to this choice supersedes back-propagated
  // `StageGuidance::preferred_input_insn_order` on overlapping blocks.
  bool overrides_input_order_guidance = false;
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
  // Optional per-output-block instruction provenance mapping
  // `output_block_idx -> (output_insn_idx -> contributing input_insn_idx)`.
  // Empty means identity (`out_i -> out_i`). Used to back-propagate
  // `ConflictWitness::preferred_block_insn_orders` and forward-propagate
  // `output_insn_must_precede` stage by stage.
  std::vector<std::vector<std::optional<size_t>>> output_insn_to_input_insn;
  // Optional pass-agnostic partial-order constraints on this stage's output
  // instructions: `output_insn_must_precede[b]` lists pairs `(u, v)` of
  // instruction indices in `cfg.rpo_blocks[b].instructions` that this stage
  // cannot invert without violating its own invariant.
  std::vector<std::vector<std::pair<size_t, size_t>>> output_insn_must_precede;
  // Optional soft refinement witness attached to an otherwise valid (`ok == true`)
  // stage output. When all stages succeed (`ok == true`) and a stage reports a
  // `refinement_conflict`, `PipelineSolver` saves the valid full-pipeline
  // solution as a fallback and attempts to resolve the witness solely via
  // strictly-matching upstream choices (explicit scope overlap only, never
  // widening to `is_global` choices or all active choices) within a bounded
  // refinement budget; if no strictly-matching untried choice exists or
  // refinement fails, the saved valid solution is returned.
  std::optional<ConflictWitness> refinement_conflict;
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
  virtual bool SupportsInputOrderGuidance() const { return false; }
  virtual StageStepOutput RunWithGuidance(const RtlControlFlowGraph& input,
                                          const StageAssignments& assignments,
                                          const StageGuidance& /*guidance*/) const {
    return Run(input, assignments);
  }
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

// Wraps a multi-candidate CFG stage callback that accepts pass-agnostic
// `StageGuidance`. Set `accepts_order_refinement = true` when the stage can
// act on back-propagated `preferred_input_insn_order` refinements.
std::unique_ptr<PipelineStageAdapter> MakeGuidedPipelineStageAdapter(
    PipelineStage stage,
    std::function<StageStepOutput(const RtlControlFlowGraph&, const StageAssignments&,
                                  const StageGuidance&)>
        fn,
    bool accepts_order_refinement = true);

struct PipelineSearchOptions {
  size_t max_backtracks = 256;
  size_t max_stage_evaluations = 1536;
  bool enable_conflict_directed_backjumping = true;
  // When true on guided multi-stage pipelines, probes single-stage-per-block
  // deviations (Limited Discrepancy Search) before exploring deep multi-stage
  // Cartesian products.
  bool enable_discrepancy_first_probe = true;
};

struct PipelineSearchStats {
  size_t backtracks = 0;
  size_t stage_evals = 0;
  size_t nogood_prunes = 0;
  bool budget_exhausted = false;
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
