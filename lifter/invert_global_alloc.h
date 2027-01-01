#ifndef ROM_NOM_NOM_LIFTER_INVERT_GLOBAL_ALLOC_H_
#define ROM_NOM_NOM_LIFTER_INVERT_GLOBAL_ALLOC_H_

#include <cstddef>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/status/statusor.h"
#include "core/rtl_cfg.h"

namespace rom_nom_nom::lifter {

// One primary `global_alloc` replay mismatch (`global.c:614-678, 960-1071`)
// recorded for downstream conflict-guided Stage 3 refinement.
struct GlobalAllocMismatchSite {
  int regno = -1;
  int target_hr = -1;
  int sim_hr = -1;
  int nregs = 1;
  absl::btree_set<size_t> blocks_referenced;
};

// Replay verification summary produced by `InvertGlobalAlloc` from its final
// `SimulateGlobalAlloc` pass (`global.c:global_alloc`).
struct GlobalAllocReplayReport {
  int primary_mismatches = 0;
  int secondary_mismatches = 0;
  bool from_post_reload_replay = false;
  absl::btree_set<size_t> mismatched_blocks;
  std::vector<GlobalAllocMismatchSite> mismatch_sites;
  // Pseudos whose `global_alloc` hard-register assignment would fail if all
  // synthetic `reg_n_refs`/`reg_live_length`/`reg_n_calls_crossed` edits were
  // stripped back to authentic liveness counts (`flow.c`). Populated only when
  // `primary_mismatches == 0` and synthetic edits were applied.
  absl::btree_set<int> authentic_global_mismatched_pseudos;
  absl::btree_set<size_t> authentic_global_mismatched_blocks;
  std::vector<GlobalAllocMismatchSite> authentic_global_mismatch_sites;
  // Global allocno pseudos whose `reg_n_refs` was synthetically inflated above
  // `flow.c`'s authentic count in `clean_pre_reconcile_cfg`.
  absl::btree_set<int> inflated_global_pseudos;
};

// Reverses `global.c:global_alloc` (`SubfunctionId::kGlobalAlloc`, or
// `stupid.c:stupid_life_analysis` at `-O0`) on a pre-reload `.07.greg`
// `RtlControlFlowGraph` to recover the pre-global-alloc `.06.lreg`
// (`SubfunctionId::kBlockAlloc` post-state) `RtlControlFlowGraph`:
//   1. Validates CFG structure, basic-block edges, S-expression instructions,
//      and sideband register tables.
//   2. Deterministically recomputes pseudo liveness (`basic_block_live_at_start`,
//      `reg_n_refs`, `reg_n_sets`, `reg_n_deaths`, `reg_live_length`,
//      `reg_n_calls_crossed`) from the RTL instructions and `profile` via
//      `ReconstructRtlLiveness` (preserving zero-occurrence phantom pseudos).
//   3. At `-O0` (`ParsedCompilerFlags::opt_level == 0`), clears
//      `sideband.reg_renumber` (`stupid_life_analysis` produced all hard-reg
//      assignments). At `-O1`/`-O2`/`-O3`, partitions `sideband.reg_renumber`
//      using structured `RtlExpr` def-use and recomputed liveness analysis,
//      removing assignments produced by `global.c:global_alloc` while
//      preserving single-block local allocations from `local-alloc.c:block_alloc`
//      (and restoring `MD_REGS` `DImode` widening-multiply local allocations
//      spilled during `global_alloc`).
//   4. Transitions `pass` from `RtlPassKind::kGreg` back to `RtlPassKind::kLreg`
//      so re-executing `ExecuteSubfunctionBoundary(SubfunctionId::kGlobalAlloc)`
//      reproduces `greg_cfg` and `sideband.reg_renumber` bit-for-bit.
//   5. When `allow_pseudo_renumbering` is true (e.g. full Stage 4
//      `InvertPass04GregReload`), may apply a flow-invariant bijection over
//      user pseudo register numbers (`>= kMipsFirstUserPseudoRegister`) so
//      `global.c:allocno_compare` breaks equal-priority ties (`return *v1 - *v2`)
//      without mutating `reg_n_refs` or `reg_live_length`, writing the applied
//      old->new bijection to `*pseudo_remap_out` when non-null.
absl::StatusOr<RtlControlFlowGraph> InvertGlobalAlloc(
    const RtlControlFlowGraph& greg_cfg, const CompilationProfile& profile,
    GlobalAllocReplayReport* replay_report = nullptr, bool allow_pseudo_renumbering = false,
    absl::btree_map<int, int>* pseudo_remap_out = nullptr);
absl::StatusOr<RtlControlFlowGraph> InvertGlobalAlloc(const RtlControlFlowGraph& greg_cfg);

// Applies an old->new pseudo-register bijection across all AST `(reg ...)`
// nodes (`instructions`, `REG_NOTES`, `call_fusage`, `epilogue_delay_pattern`)
// and pseudo-keyed `RtlSidebandState` tables while preserving `NOTE` insns
// verbatim. Returns true iff at least one pseudo was remapped.
bool RemapPseudoRegistersInCfg(const absl::btree_map<int, int>& remap, RtlControlFlowGraph* cfg);

// Verifies that running `global.c:global_alloc` + `reload1.c` GR/MD
// `spill_hard_reg` + `global.c:retry_global_alloc` on `lreg_cfg` reproduces
// the post-`retry_global_alloc` GPR homes in `post_reload_greg_cfg`. When
// `checked_pseudos` is non-null, only mismatches on pseudos in
// `*checked_pseudos` are reported.
void VerifyGlobalAllocPostReloadReplay(const RtlControlFlowGraph& lreg_cfg,
                                       const RtlControlFlowGraph& post_reload_greg_cfg,
                                       const CompilationProfile& profile,
                                       GlobalAllocReplayReport* replay_report,
                                       const absl::btree_set<int>* checked_pseudos = nullptr);

namespace detail {
// Alpha-renames hard-register-allocated pseudos into strict RPO birth order
// while preserving Pass-1 unallocated spilled pseudos and Pass-2
// `spill_hard_reg` (`reload1.c:3463-3508`) ascending monotonicity.
bool CanonicalizeAllocatedPseudoBirthOrder(const CompilationProfile& profile,
                                           RtlControlFlowGraph* cfg);
}  // namespace detail

}  // namespace rom_nom_nom::lifter

#endif  // ROM_NOM_NOM_LIFTER_INVERT_GLOBAL_ALLOC_H_
