#ifndef ROM_NOM_NOM_LIFTER_FLOW_MODEL_H_
#define ROM_NOM_NOM_LIFTER_FLOW_MODEL_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/status/statusor.h"
#include "core/rtl_cfg.h"

namespace rom_nom_nom::lifter::flow_model {

// Selects the exact GCC 2.7.2 Stage 8 (`flow.c` / `stupid.c`) entry point
// modeled by `RunFlowPass`.
enum class FlowDispatchMode {
  // Verbatim `ExecuteSubfunctionBoundary(SubfunctionId::kPropagateBlock)`:
  // `RunFindBasicBlocks` (`elim_reg_set = {30, 66}`) + `ExecuteLifeAnalysisGranular`
  // (`gcc_harness/function_hooks.cc:4613-4614, 4679-4962, 7305-7327`) at `-O1+`;
  // `StripFlowGeneratedNotes` + `stupid_life_analysis` (`stupid.c:114-558`) at `-O0`.
  kGranularPropagateBlock,
  // Verbatim `FunctionHooks::RunLifeAnalysis()` (`gcc_harness/function_hooks.cc:4657-4670`):
  // `RunFindBasicBlocks` (`elim_reg_set = {30, 66}`) + `flow.c:life_analysis` (`877-1265`)
  // at `-O1+`; `stupid_life_analysis` (without note stripping, `toplev.c:2969-2977`) at `-O0`.
  kGccLifeAnalysis,
  // Verbatim `FunctionHooks::RunFlowAnalysis()` / real GCC `cc1` (`flow.c:316-393`):
  // `elim_reg_set = {0, 30}` (`flow.c:332-339`) + `flow.c:life_analysis` (`877-1265`)
  // at `-O1+`; `stupid_life_analysis` (without note stripping) at `-O0`.
  kGccFlowAnalysis,
};

enum class DeletedInsnReason {
  kNoopSelfMove,       // `flow.c:957-996` (`life_analysis` pre-pass)
  kDeadRegStore,       // `flow.c:1705-1796` (`insn_dead_p` reg dest)
  kRedundantMemStore,  // `flow.c:1726-1728` (`last_mem_set`)
  kDeadLibcallSpan,    // `flow.c:1503-1516, 1813-1861` (`libcall_dead_p`)
};

struct DeletedInsnEvent {
  size_t block_idx = 0;
  size_t insn_idx = 0;
  DeletedInsnReason reason = DeletedInsnReason::kDeadRegStore;
};

struct FlowPassResult {
  RtlControlFlowGraph post_cfg;
  std::vector<DeletedInsnEvent> deleted_insns;
  // Per-pseudo `reg_basic_block` (`REG_BLOCK_UNKNOWN = -1`, `REG_BLOCK_GLOBAL = -2`, or `>= 0`).
  absl::btree_map<int, int> reg_basic_block;
  // Sorted hard register numbers (`0..67`) with `regs_ever_live[r] != 0`.
  absl::btree_set<int> regs_ever_live;
  // Per-output-block mapping `out_b -> orig_b` (accounts for unlabeled blocks deleted empty).
  std::vector<size_t> out_block_to_in_block;
};

struct FlowReplayResult {
  // Matches `CompareAgainst`: blocks, edges, insns, all `REG_NOTES`, loop notes,
  // explicit `call_fusage`, and `pointer_regnos`.
  bool exact_rtl_match = false;
  // Matches full flow sideband: `max_regno`, `basic_block_live_at_start`, `reg_n_refs`,
  // `reg_n_sets`, `reg_n_deaths`, `reg_live_length`, `reg_n_calls_crossed`,
  // `saved_gpr_regnos`, and `saved_fpr_regnos` (note: excludes `-O0` `reg_renumber`).
  bool exact_sideband_match = false;
  absl::btree_set<size_t> mismatched_blocks;
  // For blocks whose sole mismatch on insn `i` is `REG_DEAD` note permutation
  // (identical pattern, identical non-`REG_DEAD` notes, identical `REG_DEAD` multiset):
  // maps `block_idx -> (insn_idx -> flow.c expected REG_DEAD regno sequence)`.
  absl::btree_map<size_t, absl::btree_map<size_t, std::vector<int>>>
      preferred_block_dead_note_orders;
  std::vector<DeletedInsnEvent> deleted_insns;
  std::string first_diff_detail;
  std::string sideband_diff_detail;
};

// Runs the deterministic forward GCC 2.7.2 `flow.c` / `stupid.c` model on `pre_cfg`.
// Returns `absl::InvalidArgumentError` on malformed inputs or unbalanced loop notes
// that would trigger `flow.c:1453-1454` `abort()`.
absl::StatusOr<FlowPassResult> RunFlowPass(
    const RtlControlFlowGraph& pre_cfg, const CompilationProfile& profile,
    FlowDispatchMode mode = FlowDispatchMode::kGranularPropagateBlock);

// Replays `RunFlowPass(candidate_pre_cfg, profile, mode)` and compares against
// `expected_flow_cfg` with per-block RTL/note diffs, `REG_DEAD` permutation diagnostics,
// and full sideband comparison.
FlowReplayResult VerifyFlowReplay(
    const RtlControlFlowGraph& candidate_pre_cfg, const RtlControlFlowGraph& expected_flow_cfg,
    const CompilationProfile& profile,
    FlowDispatchMode mode = FlowDispatchMode::kGranularPropagateBlock);

struct FindBasicBlocksPassResult {
  RtlControlFlowGraph post_cfg;
  // Input RPO block indices whose non-note instructions were deleted as
  // unreachable (`flow.c:638-696`; empty at `-O0`).
  absl::btree_set<size_t> pruned_unreachable_blocks;
  // Input RPO block indices whose trailing redundant `simplejump_p` around
  // deleted unreachable blocks was deleted (`flow.c:702-728`; empty at `-O0`).
  absl::btree_set<size_t> deleted_redundant_jumps;
  // Per-output-block mapping `out_b -> orig_b` (`0..pre_cfg.BlockCount()-1`).
  std::vector<size_t> out_block_to_in_block;
  // Per-GCC-block `basic_block_loop_depth` (`flow.c:456, 471`; empty at `-O0`).
  std::vector<int> block_loop_depth;
  // Per-GCC-block `basic_block_drops_in` (`flow.c:509-516, 627-631`; empty at `-O0`).
  std::vector<bool> block_drops_in;
};

struct FindBasicBlocksReplayResult {
  // Matches `CompareAgainst`: blocks, edges, insns, all `REG_NOTES`, loop notes,
  // explicit `call_fusage`, and `pointer_regnos`.
  bool exact_rtl_match = false;
  // Matches full `kFindBasicBlocks` sideband (`max_regno`, `pointer_regnos`,
  // `basic_block_live_at_start`, `reg_n_refs`, `reg_n_sets`, `reg_n_deaths`,
  // `reg_live_length`, `reg_n_calls_crossed`, `reg_renumber`, `saved_gpr_regnos`,
  // `saved_fpr_regnos`, `cse_jumps_altered`) + per-block `addr_vec_targets`.
  bool exact_sideband_match = false;
  absl::btree_set<size_t> mismatched_blocks;
  absl::btree_set<size_t> pruned_unreachable_blocks;
  absl::btree_set<size_t> deleted_redundant_jumps;
  std::string first_diff_detail;
  std::string sideband_diff_detail;
};

// Runs the deterministic forward GCC 2.7.2 `flow.c:find_basic_blocks` model
// (`ExecuteSubfunctionBoundary(SubfunctionId::kFindBasicBlocks)` /
// `RunFindBasicBlocks` gated on `optimize_level > 0`, `toplev.c:2954-2984`).
absl::StatusOr<FindBasicBlocksPassResult> RunFindBasicBlocksPass(const RtlControlFlowGraph& pre_cfg,
                                                                 const CompilationProfile& profile);

// Replays `RunFindBasicBlocksPass(candidate_pre_cfg, profile)` and compares
// against `expected_post_cfg` with per-block RTL/edge/note diffs, gated
// pruned-block attribution, and full sideband + `addr_vec_targets` comparison.
FindBasicBlocksReplayResult VerifyFindBasicBlocksReplay(
    const RtlControlFlowGraph& candidate_pre_cfg, const RtlControlFlowGraph& expected_post_cfg,
    const CompilationProfile& profile);

// Strips `flow`-generated `REG_DEAD`/`REG_UNUSED` notes (preserving all non-liveness
// notes and `CALL_INSN` strings/`call_fusage`) and clears flow-generated sideband maps
// while preserving `max_regno`, `pointer_regnos`, and frame/prologue/constant-pool metadata.
RtlControlFlowGraph StripFlowNotesAndSideband(const RtlControlFlowGraph& flow_cfg);

// Identifies whether a canonical sequential `L<k>` label anchor resides at a
// basic-block head or at the tablejump label immediately following a block.
enum class AnchorSlot : uint8_t {
  kBlockHead = 0,
  kTableJumpAfterBlock = 1,
};

struct AnchorKey {
  size_t block_idx = 0;
  AnchorSlot slot = AnchorSlot::kBlockHead;

  bool operator<(const AnchorKey& other) const {
    if (block_idx != other.block_idx) {
      return block_idx < other.block_idx;
    }
    return static_cast<uint8_t>(slot) < static_cast<uint8_t>(other.slot);
  }
  bool operator==(const AnchorKey& other) const {
    return block_idx == other.block_idx && slot == other.slot;
  }
};

struct LabelDeficitSegment {
  AnchorKey anchor;
  size_t deficit = 0;
  // Deterministically ranked eligible blocks for placing `deficit` unreferenced `CODE_LABEL`s.
  std::vector<size_t> eligible_ranked;
  size_t scope_min_block = 0;
  size_t scope_max_block = 0;
};

struct LabelDeficitAnalysis {
  std::vector<LabelDeficitSegment> segments;
  bool has_conflicting_anchors = false;
  bool has_unsolvable_deficit = false;
};

// Mirrors `MaterializeFromCfg` and `DematerializeToCfg` to detect sequential
// `L<k>` label-index deficits caused by unreferenced `CODE_LABEL`s stripped by
// `BuildCanonicalCfgFromFlatRtlItems` on `pass == RtlPassKind::kFlow`
// (`core/rtl_sexpr_utils.cc:1075-1077`).
LabelDeficitAnalysis AnalyzeLabelDeficitSegments(const RtlControlFlowGraph& cfg, int opt_level);

// Deterministically enumerates up to `max_subsets` k-element subsets of
// `eligible_ranked` (`k == deficit`) in ranked lexicographic index order.
std::vector<std::vector<size_t>> EnumerateRankedLabelDeficitSubsets(
    const std::vector<size_t>& eligible_ranked, size_t deficit, size_t max_subsets);

}  // namespace rom_nom_nom::lifter::flow_model

#endif  // ROM_NOM_NOM_LIFTER_FLOW_MODEL_H_
