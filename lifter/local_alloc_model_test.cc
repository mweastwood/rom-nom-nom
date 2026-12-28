#include "lifter/local_alloc_model.h"

#include <cstddef>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/status/statusor.h"
#include "core/round_trip_test_cases.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/shared_corpus_trace_loader.h"
#include "gtest/gtest.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/rtl_liveness.h"

namespace rom_nom_nom::lifter {
namespace {

using ::rom_nom_nom::gcc_harness::FunctionCompilationTrace;
using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;
using ::rom_nom_nom::gcc_harness::SubfunctionBoundarySnapshot;
using ::rom_nom_nom::gcc_harness::SubfunctionId;

// =============================================================================
// Unit Tests: Local Quantity Priority and Mode Tieability
// =============================================================================

TEST(LocalAllocModelUnitTest, QtyPriorityAndModesTieable) {
  EXPECT_GT(ComputeLocalQtyPriority(6, 4, 1), ComputeLocalQtyPriority(2, 4, 1));
  EXPECT_TRUE(ModesTieableForLocalAlloc({RtlMachineMode::kSi, ""}, {RtlMachineMode::kHi, ""}));
  EXPECT_TRUE(ModesTieableForLocalAlloc({RtlMachineMode::kSf, ""}, {RtlMachineMode::kDf, ""}));
  EXPECT_FALSE(ModesTieableForLocalAlloc({RtlMachineMode::kSi, ""}, {RtlMachineMode::kSf, ""}));
}

// =============================================================================
// Differential Parity Tests vs. Live GCC 2.7.2 `local-alloc.c:block_alloc`
// =============================================================================

class LocalAllocModelDifferentialTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    ctx = new GccContext();
    hooks = new FunctionHooks(ctx);
  }

  static void TearDownTestSuite() {
    delete hooks;
    hooks = nullptr;
    delete ctx;
    ctx = nullptr;
  }

  // Runs `BuildSingleBlockLocalAllocModel` + `SimulateLocalBlockAlloc` strictly
  // from `pre_state` (zero post-state peeking!) across all blocks and returns
  // the combined `pseudo -> hard_reg` map for allocated local pseudos.
  static absl::btree_map<int, int> RunForwardLocalAllocModel(const RtlControlFlowGraph& pre_state,
                                                             const CompilationProfile& profile) {
    RtlControlFlowGraph out = pre_state;
    out.sideband.reg_renumber.clear();
    RtlControlFlowGraph liveness_cfg = pre_state;
    liveness_cfg.sideband.reg_renumber.clear();
    ReconstructRtlLiveness(&liveness_cfg, profile,
                           {.reload_completed = false,
                            .update_reg_notes = true,
                            .preserve_phantom_pseudos = true,
                            .include_call_reg_notes = true});
    // Ensure `out` has flow liveness sidebands when synthetic inputs omit them.
    if (out.sideband.reg_n_refs.empty()) {
      out.sideband.max_regno = liveness_cfg.sideband.max_regno;
      out.sideband.basic_block_live_at_start = liveness_cfg.sideband.basic_block_live_at_start;
      out.sideband.reg_n_refs = liveness_cfg.sideband.reg_n_refs;
      out.sideband.reg_n_sets = liveness_cfg.sideband.reg_n_sets;
      out.sideband.reg_n_deaths = liveness_cfg.sideband.reg_n_deaths;
      out.sideband.reg_live_length = liveness_cfg.sideband.reg_live_length;
      out.sideband.reg_n_calls_crossed = liveness_cfg.sideband.reg_n_calls_crossed;
    }

    const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(profile));
    const MipsCfgRegAllocSummary summary = AnalyzeCfgForMipsRegAlloc(out, liveness_cfg, mips_cfg);

    absl::btree_map<int, int> predicted;
    for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
      std::optional<LocalBlockAllocModel> model = BuildSingleBlockLocalAllocModel(
          b, &out, liveness_cfg, mips_cfg, summary.live_at_any_block_start,
          summary.pseudo_summaries, summary.pseudo_modes, summary.float_pseudo_reg_classes,
          /*bump_caller_saves_refs=*/false);
      if (!model.has_value()) {
        continue;
      }
      absl::btree_map<int, int> sim_hr;
      SimulateLocalBlockAlloc(*model, /*custom_pass2_order=*/nullptr, &sim_hr);
      for (const auto& [p, hr] : sim_hr) {
        if (hr >= 0) {
          predicted[p] = hr;
        }
      }
    }
    return predicted;
  }

  static GccContext* ctx;
  static FunctionHooks* hooks;
};

GccContext* LocalAllocModelDifferentialTest::ctx = nullptr;
FunctionHooks* LocalAllocModelDifferentialTest::hooks = nullptr;

TEST_F(LocalAllocModelDifferentialTest, MatchesGccOnSingleBlockGprFprCopyPrefsAndCombine) {
  ctx->BeginFunction("local_model_gpr_fpr");
  const CompilationProfile o2_profile{.optimize_level = 2, .c_flags = {"-O2"}};
  hooks->ApplyCompilationProfile(o2_profile);
  regclass_init();

  RtlControlFlowGraph pre_cfg;
  pre_cfg.pass = RtlPassKind::kFlow;
  pre_cfg.rpo_blocks.resize(1);
  pre_cfg.rpo_blocks[0].id = 0;
  pre_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 11)))");
  pre_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 72))");
  pre_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DF 74) (neg:DF (reg:DF 44 $f12)))");
  pre_cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 5 a1)))");
  pre_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DF 32 $f0) (reg:DF 74))");
  pre_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  pre_cfg.rpo_blocks[0].AddPatternOnly("(use (reg:DF 32 $f0))");

  const SubfunctionBoundarySnapshot flow_snap =
      hooks->ExecuteSubfunctionBoundary(SubfunctionId::kPropagateBlock, pre_cfg);
  const SubfunctionBoundarySnapshot gcc_snap =
      hooks->ExecuteSubfunctionBoundary(SubfunctionId::kBlockAlloc, flow_snap.post_state);

  const absl::btree_map<int, int> predicted =
      RunForwardLocalAllocModel(flow_snap.post_state, o2_profile);
  ASSERT_FALSE(gcc_snap.post_state.sideband.reg_renumber.empty());
  for (const auto& [p, gcc_hr] : gcc_snap.post_state.sideband.reg_renumber) {
    ASSERT_TRUE(predicted.contains(p)) << "Missing predicted pseudo " << p;
    EXPECT_EQ(predicted.at(p), gcc_hr) << "Mismatch on pseudo " << p;
  }
  EXPECT_EQ(predicted.size(), gcc_snap.post_state.sideband.reg_renumber.size());

  // Non-vacuous negative check: corrupting a target hard reg in the model must
  // be reported as a mismatch by `SimulateLocalBlockAlloc`.
  RtlControlFlowGraph check_out = gcc_snap.post_state;
  RtlControlFlowGraph liveness_cfg = flow_snap.post_state;
  ReconstructRtlLiveness(
      &liveness_cfg, o2_profile,
      {.reload_completed = false, .update_reg_notes = true, .include_call_reg_notes = true});
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(o2_profile));
  const MipsCfgRegAllocSummary summary =
      AnalyzeCfgForMipsRegAlloc(check_out, liveness_cfg, mips_cfg);
  std::optional<LocalBlockAllocModel> model = BuildSingleBlockLocalAllocModel(
      0, &check_out, liveness_cfg, mips_cfg, summary.live_at_any_block_start,
      summary.pseudo_summaries, summary.pseudo_modes, summary.float_pseudo_reg_classes,
      /*bump_caller_saves_refs=*/false);
  ASSERT_TRUE(model.has_value());
  EXPECT_EQ(SimulateLocalBlockAlloc(*model, nullptr), 0);
  model->target_hr_by_pseudo[72] = 17;  // Wrong hard reg!
  EXPECT_GT(SimulateLocalBlockAlloc(*model, nullptr), 0);
}

TEST_F(LocalAllocModelDifferentialTest, MatchesGccOnCallCrossingCalleeSavedVsCallerSave) {
  FunctionCompilationTrace trace = hooks->TraceForwardCompilation(
      "int ext_f(int x);\n"
      "int call_crossing_local(int a, int b) {\n"
      "  int x = a + 7;\n"
      "  int y = b * 3;\n"
      "  int z = ext_f(a);\n"
      "  return x + y + z;\n"
      "}\n",
      "call_crossing_local", {"-O2"});

  bool found = false;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id != SubfunctionId::kBlockAlloc) {
      continue;
    }
    found = true;
    const absl::btree_map<int, int> predicted =
        RunForwardLocalAllocModel(snap.pre_state, trace.stage0_input.profile);
    ASSERT_FALSE(snap.post_state.sideband.reg_renumber.empty());
    for (const auto& [p, gcc_hr] : snap.post_state.sideband.reg_renumber) {
      ASSERT_TRUE(predicted.contains(p)) << "Missing predicted pseudo " << p;
      EXPECT_EQ(predicted.at(p), gcc_hr) << "Mismatch on pseudo " << p;
    }
    EXPECT_EQ(predicted.size(), snap.post_state.sideband.reg_renumber.size());
  }
  EXPECT_TRUE(found);
}

TEST_F(LocalAllocModelDifferentialTest, StratifiedCorpusParityAgainstLiveGccBlockAlloc) {
  const std::vector<RoundTripTestCase>& all_cases = GetSharedRoundTripTestCases();
  ASSERT_FALSE(all_cases.empty());

  constexpr size_t kTargetSamples = 64;
  const size_t num_profiles = GetRoundTripCompilerFlagProfiles().size();
  size_t stride = std::max<size_t>(1, all_cases.size() / kTargetSamples);
  // Keep `stride` non-divisible by `num_profiles` so stratified sampling does
  // not land exclusively on `-O0` (`idx % num_profiles == 0`).
  if (num_profiles > 1 && stride % num_profiles == 0) {
    ++stride;
  }

  size_t cases_checked = 0;
  size_t blocks_checked = 0;
  size_t pseudos_checked = 0;
  size_t pseudos_matched = 0;
  size_t cases_exact = 0;

  for (size_t idx = 0; idx < all_cases.size() && cases_checked < kTargetSamples; idx += stride) {
    const absl::StatusOr<const FunctionCompilationTrace*> trace_or =
        gcc_harness::GetCachedSharedCorpusTraceByIndex(idx);
    ASSERT_TRUE(trace_or.ok()) << all_cases[idx].test_name << ": " << trace_or.status();
    const FunctionCompilationTrace& trace = **trace_or;
    if (trace.stage0_input.profile.optimize_level <= 0) {
      continue;
    }

    for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
      if (snap.subfunction_id != SubfunctionId::kBlockAlloc) {
        continue;
      }
      ctx->BeginFunction("harness_func");
      hooks->ApplyCompilationProfile(trace.stage0_input.profile);
      regclass_init();
      const SubfunctionBoundarySnapshot live_snap =
          hooks->ExecuteSubfunctionBoundary(snap, snap.pre_state);

      const absl::btree_map<int, int> predicted =
          RunForwardLocalAllocModel(snap.pre_state, trace.stage0_input.profile);

      ++cases_checked;
      blocks_checked += snap.pre_state.rpo_blocks.size();

      bool case_all_match = true;
      for (const auto& [p, gcc_hr] : live_snap.post_state.sideband.reg_renumber) {
        ++pseudos_checked;
        auto it = predicted.find(p);
        if (it != predicted.end() && it->second == gcc_hr) {
          ++pseudos_matched;
        } else {
          case_all_match = false;
        }
      }
      if (case_all_match && predicted.size() == live_snap.post_state.sideband.reg_renumber.size()) {
        ++cases_exact;
      }
    }
  }

  std::cout << "[LocalAllocModelParity] cases_checked=" << cases_checked
            << " cases_exact=" << cases_exact << " blocks_checked=" << blocks_checked
            << " pseudos_matched=" << pseudos_matched << "/" << pseudos_checked << "\n";
  ASSERT_GE(cases_checked, 40u);
  ASSERT_GT(pseudos_checked, 100u);
  // Expect near-exact forward parity against live GCC `block_alloc`
  // (pure-forward `regclass.c` float model achieves 55/55 cases, 412/412 pseudos).
  const double match_rate =
      static_cast<double>(pseudos_matched) / static_cast<double>(pseudos_checked);
  EXPECT_GE(match_rate, 0.99) << "pseudos_matched=" << pseudos_matched << "/" << pseudos_checked;
}

TEST_F(LocalAllocModelDifferentialTest, MatchesGccOnPreBlockAllocScratchesFfsSubregAndLoopMd) {
  const CompilationProfile mips2_o2 = {.optimize_level = 2,
                                       .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto verify_exact_gcc_parity = [&](const RtlControlFlowGraph& pre_cfg,
                                     const CompilationProfile& profile, const char* label) {
    ctx->BeginFunction("fuzz_reg_check");
    hooks->ApplyCompilationProfile(profile);
    regclass_init();
    const SubfunctionBoundarySnapshot gcc_snap = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kBlockAlloc, pre_cfg, {}, profile.optimize_level, profile.c_flags);
    const absl::btree_map<int, int> predicted = RunForwardLocalAllocModel(pre_cfg, profile);
    absl::btree_map<int, int> actual;
    for (const auto& [p, hr] : gcc_snap.post_state.sideband.reg_renumber) {
      if (p >= kFirstPseudoRegister && hr >= 0) {
        actual[p] = hr;
      }
    }
    EXPECT_EQ(predicted, actual) << "Pure-forward mismatch on " << label;
  };

  // Case 1: Pre-`block_alloc` `(clobber (scratch:SI))` on `movstrsi_internal`
  // + `udivmodsi4` changes `next_qty` from 3 (`local-alloc.c:1491` `case 3` bug)
  // to 10 (`qsort`), flipping `r77`/`r78` allocation (`r78=2, r77=3`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 77) (symbol_ref:SI (\"__dst\")))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 78) (symbol_ref:SI (\"__src\")))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (mem:BLK (reg:SI 77)) (mem:BLK (reg:SI 78))) "
        "(clobber (scratch:SI)) (clobber (scratch:SI)) (clobber (scratch:SI)) "
        "(clobber (scratch:SI)) (use (const_int 16)) (use (const_int 4)) (use (const_int 0)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 76) (udiv:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(set (reg/i:SI 2 v0) (umod:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (scratch:SI)) (clobber (scratch:SI)) (clobber (scratch:SI)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    ReconstructRtlLiveness(&cfg, mips2_o2, {.reload_completed = false, .update_reg_notes = true});
    verify_exact_gcc_parity(cfg, mips2_o2, "PreBlockAllocMovstrsiAndUdivmodsi4Scratches");
  }

  // Case 2: `ffssi2` `"=&d"` earlyclobber (`config/mips/mips.md:1597`,
  // `local-alloc.c:1214-1215`) must NOT coalesce dying input `r77` with output
  // `r78`, and allocates 2 scratch qtys alongside `r74`/`r75`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:DF 75) (mult:DF (reg:DF 44 $f12) (reg:DF 46 $f14)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 77) (mem:SI (symbol_ref:SI (\"__in\"))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 78) (ffs:SI (reg:SI 77))) "
        "(clobber (scratch:SI)) (clobber (scratch:SI)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"__out\"))) (reg:SI 78))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/v:DF 74) (mem:DF (plus:SI (reg:SI 0 argp) (const_int 16)))) "
        "(expr_list:REG_EQUIV (mem:DF (plus:SI (reg:SI 0 argp) (const_int 16))) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (minus:DF (reg:DF 75) (reg/v:DF 74)))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:DF 32 $f0))");
    ReconstructRtlLiveness(&cfg, mips2_o2, {.reload_completed = false, .update_reg_notes = true});
    verify_exact_gcc_parity(cfg, mips2_o2, "Ffssi2EarlyClobberAndScratchQtys");
  }

  // Case 3: `SImode` pseudo `r74` written via `(subreg:SF (reg/v:SI 74) 0)` gets
  // `pref = FP_REGS, alt = GR_REGS` (`regclass.c:857-858, 931-976`), so Pass 1
  // rejects `$v0` for `r74`, giving `r77 -> $v0 (2)` and `r74 -> $v1 (3)`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 77) (const_int 2147418112))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (subreg:SF (reg/v:SI 74) 0) (reg:SF 44 $f12))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (and:SI (reg/v:SI 74) (reg:SI 77)))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    ReconstructRtlLiveness(&cfg, mips2_o2, {.reload_completed = false, .update_reg_notes = true});
    verify_exact_gcc_parity(cfg, mips2_o2, "SubregSfOnSiPseudoPrefFpAltGr");
  }

  // Case 4: `smulsi3_highpart` outside loop with store inside `NOTE_INSN_LOOP_BEG`
  // flips `pref_class` from `HI_REG` to `GR_REGS`, making `r77` eligible for
  // `block_alloc` (contrast: without the loop note, `r77` is deferred to global).
  {
    RtlControlFlowGraph looped;
    looped.pass = RtlPassKind::kLreg;
    looped.rpo_blocks.resize(1);
    looped.rpo_blocks[0].id = 0;
    looped.rpo_blocks[0].AddPatternOnly("(set (reg:SI 82) (mem:SI (symbol_ref:SI (\"__a\"))))");
    looped.rpo_blocks[0].AddPatternOnly("(set (reg:SI 96) (mem:SI (symbol_ref:SI (\"__b\"))))");
    looped.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 77) (truncate:SI (lshiftrt:DI (mult:DI "
        "(sign_extend:DI (reg:SI 82)) (sign_extend:DI (reg:SI 96))) (const_int 32)))) "
        "(clobber (scratch:SI)) (clobber (scratch:SI)) ] )");
    looped.rpo_blocks[0].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
    looped.rpo_blocks[0].AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"__o\"))) (reg:SI 77))");
    looped.rpo_blocks[0].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
    ReconstructRtlLiveness(&looped, mips2_o2,
                           {.reload_completed = false, .update_reg_notes = true});
    verify_exact_gcc_parity(looped, mips2_o2, "LoopWeightedSmulsi3HighpartBecomesLocal");

    RtlControlFlowGraph flat;
    flat.pass = RtlPassKind::kLreg;
    flat.rpo_blocks.resize(1);
    flat.rpo_blocks[0].id = 0;
    flat.rpo_blocks[0].AddPatternOnly("(set (reg:SI 82) (mem:SI (symbol_ref:SI (\"__a\"))))");
    flat.rpo_blocks[0].AddPatternOnly("(set (reg:SI 96) (mem:SI (symbol_ref:SI (\"__b\"))))");
    flat.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 77) (truncate:SI (lshiftrt:DI (mult:DI "
        "(sign_extend:DI (reg:SI 82)) (sign_extend:DI (reg:SI 96))) (const_int 32)))) "
        "(clobber (scratch:SI)) (clobber (scratch:SI)) ] )");
    flat.rpo_blocks[0].AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"__o\"))) (reg:SI 77))");
    ReconstructRtlLiveness(&flat, mips2_o2, {.reload_completed = false, .update_reg_notes = true});
    verify_exact_gcc_parity(flat, mips2_o2, "FlatSmulsi3HighpartStaysLikelySpilled");
  }
}

TEST(LocalAllocModelUnitTest, ScratchOnlyBlockSimulationPredictsFirstInsnEarlyclobberConflict) {
  const CompilationProfile mips1_o2 = {.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(mips1_o2));

  auto run_scratch_sim = [&](bool prepend_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].has_label = false;
    if (prepend_insn) {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (const_int 1))");
    }
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
        "(clobber (scratch:SI)) (clobber (scratch:SI)) (clobber (scratch:SI)) "
        "(clobber (scratch:SI)) (use (const_int 16)) (use (const_int 4)) (use (const_int 0)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    RtlControlFlowGraph liveness_cfg = cfg;
    ReconstructRtlLiveness(&liveness_cfg, mips1_o2,
                           {.reload_completed = false,
                            .update_reg_notes = true,
                            .preserve_phantom_pseudos = true,
                            .include_call_reg_notes = true});
    cfg.sideband.basic_block_live_at_start = liveness_cfg.sideband.basic_block_live_at_start;
    const MipsCfgRegAllocSummary summary = AnalyzeCfgForMipsRegAlloc(cfg, liveness_cfg, mips_cfg);

    // Default (`include_scratch_only_blocks = false`) skips scratch-only blocks.
    EXPECT_FALSE(BuildSingleBlockLocalAllocModel(
                     0, &cfg, liveness_cfg, mips_cfg, summary.live_at_any_block_start,
                     summary.pseudo_summaries, summary.pseudo_modes,
                     summary.float_pseudo_reg_classes,
                     /*bump_caller_saves_refs=*/false, /*include_scratch_only_blocks=*/false)
                     .has_value());

    std::optional<LocalBlockAllocModel> model = BuildSingleBlockLocalAllocModel(
        0, &cfg, liveness_cfg, mips_cfg, summary.live_at_any_block_start, summary.pseudo_summaries,
        summary.pseudo_modes, summary.float_pseudo_reg_classes,
        /*bump_caller_saves_refs=*/false, /*include_scratch_only_blocks=*/true);
    EXPECT_TRUE(model.has_value());
    absl::btree_map<std::pair<size_t, size_t>, int> scratch_hrs;
    if (model.has_value()) {
      SimulateLocalBlockAlloc(*model, /*custom_pass2_order=*/nullptr, /*sim_hr_out=*/nullptr,
                              &scratch_hrs);
    }
    return scratch_hrs;
  };

  // First insn (`insn_number == 1`, `local-alloc.c:1412-1417` never writes
  // `basic_block_live_at_start` into `regs_live_at[1]`): the 4 `movstrsi_internal`
  // scratches (`birth=1, death=3`) receive `$2, $3, $4, $5`, colliding with
  // dying inputs `$4 a0` and `$5 a1`.
  const auto first_insn = run_scratch_sim(/*prepend_insn=*/false);
  ASSERT_EQ(first_insn.size(), 4u);
  EXPECT_EQ(first_insn.at({0, 1}), 2);
  EXPECT_EQ(first_insn.at({0, 2}), 3);
  EXPECT_EQ(first_insn.at({0, 3}), 4);
  EXPECT_EQ(first_insn.at({0, 4}), 5);

  // Second insn (`insn_number == 2`, `regs_live_at[3]` already recorded
  // `$4`/`$5` live after insn 0): scratches (`birth=3, death=5`) avoid `$4`/`$5`
  // and receive `$2, $3, $6, $7`.
  const auto second_insn = run_scratch_sim(/*prepend_insn=*/true);
  ASSERT_EQ(second_insn.size(), 4u);
  EXPECT_EQ(second_insn.at({1, 1}), 2);
  EXPECT_EQ(second_insn.at({1, 2}), 3);
  EXPECT_EQ(second_insn.at({1, 3}), 6);
  EXPECT_EQ(second_insn.at({1, 4}), 7);
}

TEST(LocalAllocModelUnitTest, PreParsedInsnsAndFastCounterMatchFullLocalBlockModel) {
  const CompilationProfile mips2_o2 = {.optimize_level = 2,
                                       .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(mips2_o2));

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kLreg;
  cfg.sideband.max_regno = 76;
  cfg.sideband.reg_renumber = {{72, 2}, {73, 3}, {74, 8}, {75, 9}};
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 5 a1) (const_int 2)))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (xor:SI (reg:SI 72) (reg:SI 73)))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 74) (reg:SI 72)))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 75) (reg:SI 73)))");
  cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  RtlControlFlowGraph liveness_cfg = cfg;
  ReconstructRtlLiveness(&liveness_cfg, mips2_o2,
                         {.reload_completed = false,
                          .update_reg_notes = true,
                          .preserve_phantom_pseudos = true,
                          .include_call_reg_notes = true});
  cfg.rpo_blocks = liveness_cfg.rpo_blocks;
  cfg.sideband.basic_block_live_at_start = liveness_cfg.sideband.basic_block_live_at_start;
  cfg.sideband.reg_n_refs = liveness_cfg.sideband.reg_n_refs;
  cfg.sideband.reg_n_sets = liveness_cfg.sideband.reg_n_sets;
  cfg.sideband.reg_n_deaths = liveness_cfg.sideband.reg_n_deaths;
  cfg.sideband.reg_live_length = liveness_cfg.sideband.reg_live_length;
  cfg.sideband.reg_n_calls_crossed = liveness_cfg.sideband.reg_n_calls_crossed;
  const MipsCfgRegAllocSummary summary = AnalyzeCfgForMipsRegAlloc(cfg, liveness_cfg, mips_cfg);

  std::vector<RtlPatternAndNotes> pre_parsed;
  for (const std::string& raw : liveness_cfg.rpo_blocks[0].instructions) {
    auto pn = ParsePatternAndNotes(raw);
    ASSERT_TRUE(pn.ok()) << pn.status();
    pre_parsed.push_back(std::move(*pn));
  }

  std::optional<LocalBlockAllocModel> uncached = BuildSingleBlockLocalAllocModel(
      0, &cfg, liveness_cfg, mips_cfg, summary.live_at_any_block_start, summary.pseudo_summaries,
      summary.pseudo_modes, summary.float_pseudo_reg_classes, /*bump_caller_saves_refs=*/false);
  std::optional<LocalBlockAllocModel> cached = BuildSingleBlockLocalAllocModel(
      0, &cfg, liveness_cfg, mips_cfg, summary.live_at_any_block_start, summary.pseudo_summaries,
      summary.pseudo_modes, summary.float_pseudo_reg_classes, /*bump_caller_saves_refs=*/false,
      /*include_scratch_only_blocks=*/false, /*unclosed_qty_pseudos_out=*/nullptr, &pre_parsed);
  ASSERT_TRUE(uncached.has_value());
  ASSERT_TRUE(cached.has_value());
  ASSERT_EQ(cached->qtys.size(), uncached->qtys.size());

  absl::btree_map<int, int> map_uncached;
  absl::btree_map<int, int> map_cached;
  const int mis_uncached =
      SimulateLocalBlockAlloc(*uncached, /*custom_pass2_order=*/nullptr, &map_uncached);
  const int mis_cached_map =
      SimulateLocalBlockAlloc(*cached, /*custom_pass2_order=*/nullptr, &map_cached);
  const int mis_cached_fast =
      SimulateLocalBlockAlloc(*cached, /*custom_pass2_order=*/nullptr, /*sim_hr_out=*/nullptr);
  EXPECT_EQ(map_cached, map_uncached);
  EXPECT_EQ(mis_cached_map, mis_uncached);
  EXPECT_EQ(mis_cached_fast, mis_uncached);

  // Negative check: corrupting a target hard reg causes identical nonzero
  // mismatch count in both map-building and null-output fast paths.
  ASSERT_TRUE(map_cached.contains(72));
  cached->target_hr_by_pseudo[72] = (map_cached.at(72) == 14) ? 15 : 14;
  absl::btree_map<int, int> bad_map;
  const int bad_map_mis =
      SimulateLocalBlockAlloc(*cached, /*custom_pass2_order=*/nullptr, &bad_map);
  const int bad_fast_mis =
      SimulateLocalBlockAlloc(*cached, /*custom_pass2_order=*/nullptr, /*sim_hr_out=*/nullptr);
  EXPECT_GT(bad_map_mis, 0);
  EXPECT_EQ(bad_fast_mis, bad_map_mis);
}

TEST(LocalAllocModelUnitTest, AcceptCallClobberedExcludesOddMfp32FprsViaCallFixedRegSet) {
  auto build_model = [](bool float_64bit, RtlMachineMode mode) {
    MipsTargetConfig cfg;
    cfg.float_64bit = float_64bit;
    cfg.caller_saves = true;

    LocalBlockAllocModel m;
    m.mips_cfg = cfg;
    m.fixed_regs = FixedRegSet(cfg);
    m.call_fixed_regs = CallFixedRegSet(cfg);
    m.call_used_regs = CallUsedRegSet(cfg);
    m.eligible_pseudos = {72};
    m.reg_offset.assign(73, 0);
    m.target_hr_by_pseudo[72] = -1;
    // Mark all callee-saved FPRs (`$f20..$f31` = `52..63`) live across the
    // quantity's span so `find_free_reg` (`local-alloc.c:2101-2106, 2206-2214`)
    // must attempt `accept_call_clobbered = true`.
    HardRegSet busy;
    for (int r = 52; r <= 63; ++r) {
      busy.SetBit(r);
    }
    m.base_regs_live_at.assign(6, busy);

    LocalBlockQty q;
    q.qty_id = 0;
    q.first_reg = 72;
    q.member_regs = {72};
    q.member_offsets = {0};
    q.mode = {mode, ""};
    q.size = PseudoRegnoSize(q.mode, cfg);
    q.birth = 0;
    q.death = 4;
    q.calls_crossed = 1;
    q.min_class = MipsRegClass::kFpRegs;
    q.alt_class = MipsRegClass::kNoRegs;
    q.n_refs = 20;  // `4 * 1 < 20`: `CALLER_SAVE_PROFITABLE` holds.
    m.qtys.push_back(std::move(q));
    return m;
  };

  // Positive (`-mfp32`, `DFmode`): odd caller-saved FPRs (`33, 35, ..., 51`)
  // are in `call_fixed_regs`, so no 2-register caller-saved FP pair is valid.
  absl::btree_map<int, int> fp32_df_hr;
  SimulateLocalBlockAlloc(build_model(/*float_64bit=*/false, RtlMachineMode::kDf),
                          /*custom_pass2_order=*/nullptr, &fp32_df_hr);
  EXPECT_EQ(fp32_df_hr[72], -1);

  // Negative 1 (`-mfp32`, `SFmode`): single even FPR `$f0` (`32`) is savable.
  absl::btree_map<int, int> fp32_sf_hr;
  SimulateLocalBlockAlloc(build_model(/*float_64bit=*/false, RtlMachineMode::kSf),
                          /*custom_pass2_order=*/nullptr, &fp32_sf_hr);
  EXPECT_EQ(fp32_sf_hr[72], 32);

  // Negative 2 (`-mfp64`, `DFmode`): single 64-bit FPR `$f0` (`32`) is savable.
  absl::btree_map<int, int> fp64_df_hr;
  SimulateLocalBlockAlloc(build_model(/*float_64bit=*/true, RtlMachineMode::kDf),
                          /*custom_pass2_order=*/nullptr, &fp64_df_hr);
  EXPECT_EQ(fp64_df_hr[72], 32);
}

TEST(LocalAllocModelUnitTest, CallerSavesProfitableBumpEvaluatedAtCombinedQtyLevel) {
  const CompilationProfile mips1_o2 = {.optimize_level = 2,
                                       .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(mips1_o2));
  ASSERT_TRUE(mips_cfg.caller_saves);

  auto run_case = [&](bool extra_ref_on_r72) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.sideband.max_regno = 76;
    // Both `r72` and `r73` are copy-combined (`combine_regs`) and assigned
    // call-used `$25 t9`, with only `r73` crossing a call (`calls_crossed = 1`).
    cfg.sideband.reg_renumber = {{72, 25}, {73, 25}, {74, 8}};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    if (extra_ref_on_r72) {
      b0.AddPatternOnly("(set (reg:SI 74) (xor:SI (reg:SI 72) (const_int 3)))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 74) (xor:SI (reg:SI 5 a1) (const_int 3)))");
    }
    b0.AddPatternOnly("(set (reg:SI 73) (reg:SI 72))");
    b0.AddPatternOnly(
        "(set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI \"callee\")) (const_int 0)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 74)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");

    RtlControlFlowGraph liveness_cfg = cfg;
    ReconstructRtlLiveness(&liveness_cfg, mips1_o2,
                           {.reload_completed = false,
                            .update_reg_notes = true,
                            .preserve_phantom_pseudos = true,
                            .include_call_reg_notes = true});
    cfg.rpo_blocks = liveness_cfg.rpo_blocks;
    cfg.sideband.basic_block_live_at_start = liveness_cfg.sideband.basic_block_live_at_start;
    cfg.sideband.reg_n_refs = liveness_cfg.sideband.reg_n_refs;
    cfg.sideband.reg_n_sets = liveness_cfg.sideband.reg_n_sets;
    cfg.sideband.reg_n_deaths = liveness_cfg.sideband.reg_n_deaths;
    cfg.sideband.reg_live_length = liveness_cfg.sideband.reg_live_length;
    cfg.sideband.reg_n_calls_crossed = liveness_cfg.sideband.reg_n_calls_crossed;
    const MipsCfgRegAllocSummary summary = AnalyzeCfgForMipsRegAlloc(cfg, liveness_cfg, mips_cfg);

    std::optional<LocalBlockAllocModel> model = BuildSingleBlockLocalAllocModel(
        0, &cfg, liveness_cfg, mips_cfg, summary.live_at_any_block_start, summary.pseudo_summaries,
        summary.pseudo_modes, summary.float_pseudo_reg_classes, /*bump_caller_saves_refs=*/true);
    return std::make_pair(std::move(model), std::move(cfg));
  };

  // Positive (`local-alloc.c:2206-2217`): `r72` (3 refs, 0 calls) + `r73`
  // (2 refs, 1 call) combine into a single qty `{72, 73}` with `qty.n_refs = 5
  // > 4 * 1`. Even though `r73` alone has `n_refs = 2 <= 4`, the combined
  // quantity is already `CALLER_SAVE_PROFITABLE`, so `r73`'s `reg_n_refs` and
  // `qty.n_refs` must NOT be inflated.
  {
    auto [model, cfg] = run_case(/*extra_ref_on_r72=*/true);
    ASSERT_TRUE(model.has_value());
    const LocalBlockQty* combined = nullptr;
    for (const LocalBlockQty& q : model->qtys) {
      if (q.member_regs.size() == 2) {
        combined = &q;
      }
    }
    ASSERT_NE(combined, nullptr);
    EXPECT_EQ(combined->calls_crossed, 1);
    EXPECT_EQ(combined->n_refs, 5);
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(73), 2);
  }

  // Negative: when `r72` has only 2 refs and `r73` has 2 refs, combined
  // `qty.n_refs = 4 <= 4 * 1`, so only the exact quantity deficit (`+1`) is
  // added (`qty.n_refs: 4 -> 5`, `reg_n_refs[73]: 2 -> 3`, NOT `2 -> 5`).
  {
    auto [model, cfg] = run_case(/*extra_ref_on_r72=*/false);
    ASSERT_TRUE(model.has_value());
    const LocalBlockQty* combined = nullptr;
    for (const LocalBlockQty& q : model->qtys) {
      if (q.member_regs.size() == 2) {
        combined = &q;
      }
    }
    ASSERT_NE(combined, nullptr);
    EXPECT_EQ(combined->calls_crossed, 1);
    EXPECT_EQ(combined->n_refs, 5);
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(73), 3);
  }
}

TEST(LocalAllocModelUnitTest, TryCombineNoConflictLibcallRespectsLifoLibcallNesting) {
  const CompilationProfile mips1_o2 = {.optimize_level = 2,
                                       .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(mips1_o2));

  auto run_nested = [&](bool close_inner_libcall) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.sideband.max_regno = 76;
    cfg.sideband.reg_renumber = {{72, 16}, {73, 16}, {74, 18}};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DI 73) (mem:DI (reg:SI 4 a0)))");
    b0.AddPatternOnly("(clobber (reg:DI 72)) (expr_list:REG_LIBCALL (const_int 1) (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 72) 0) (subreg:SI (reg:DI 73) 0)) "
        "(expr_list:REG_NO_CONFLICT (reg:DI 73) (nil))");
    b0.AddPatternOnly("(clobber (reg:DI 74)) (expr_list:REG_LIBCALL (const_int 2) (nil))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 74) 0) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 74) 1) (const_int 0))");
    if (close_inner_libcall) {
      b0.AddPatternOnly(
          "(set (reg:DI 74) (reg:DI 74)) "
          "(expr_list:REG_RETVAL (const_int 2) "
          "(expr_list:REG_EQUAL (zero_extend:DI (reg:SI 5 a1)) (nil)))");
    }
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 72) 1) (plus:SI (subreg:SI (reg:DI 73) 1) (const_int 1))) "
        "(expr_list:REG_NO_CONFLICT (reg:DI 73) (nil))");
    b0.AddPatternOnly(
        "(set (reg:DI 72) (reg:DI 72)) "
        "(expr_list:REG_RETVAL (const_int 1) "
        "(expr_list:REG_EQUAL (plus:DI (reg:DI 73) (const_int 1)) (nil)))");
    b0.AddPatternOnly("(set (mem:DI (reg:SI 6 a2)) (reg:DI 72))");
    b0.AddPatternOnly("(set (mem:DI (reg:SI 7 a3)) (reg:DI 74))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");

    RtlControlFlowGraph liveness_cfg = cfg;
    ReconstructRtlLiveness(&liveness_cfg, mips1_o2,
                           {.reload_completed = false,
                            .update_reg_notes = true,
                            .preserve_phantom_pseudos = true,
                            .include_call_reg_notes = true});
    cfg.rpo_blocks = liveness_cfg.rpo_blocks;
    cfg.sideband.basic_block_live_at_start = liveness_cfg.sideband.basic_block_live_at_start;
    cfg.sideband.reg_n_refs = liveness_cfg.sideband.reg_n_refs;
    cfg.sideband.reg_n_sets = liveness_cfg.sideband.reg_n_sets;
    cfg.sideband.reg_n_deaths = liveness_cfg.sideband.reg_n_deaths;
    cfg.sideband.reg_live_length = liveness_cfg.sideband.reg_live_length;
    cfg.sideband.reg_n_calls_crossed = liveness_cfg.sideband.reg_n_calls_crossed;
    const MipsCfgRegAllocSummary summary = AnalyzeCfgForMipsRegAlloc(cfg, liveness_cfg, mips_cfg);
    return BuildSingleBlockLocalAllocModel(
        0, &cfg, liveness_cfg, mips_cfg, summary.live_at_any_block_start, summary.pseudo_summaries,
        summary.pseudo_modes, summary.float_pseudo_reg_classes, /*bump_caller_saves_refs=*/false);
  };

  auto combined_72_and_73 = [](const LocalBlockAllocModel& m) {
    for (const LocalBlockQty& q : m.qtys) {
      bool has72 = false;
      bool has73 = false;
      for (int mr : q.member_regs) {
        if (mr == 72) has72 = true;
        if (mr == 73) has73 = true;
      }
      if (has72 && has73) return true;
    }
    return false;
  };

  // Positive: properly paired inner `REG_LIBCALL .. REG_RETVAL` closes before
  // outer `REG_RETVAL`, so `TryCombineNoConflictLibcall` combines `{r72, r73}`.
  const std::optional<LocalBlockAllocModel> paired = run_nested(/*close_inner_libcall=*/true);
  ASSERT_TRUE(paired.has_value());
  EXPECT_TRUE(combined_72_and_73(*paired));

  // Negative: an unpaired inner `REG_LIBCALL` hijacks the outer `REG_RETVAL`
  // under LIFO pairing (`gcc_context.cc` / `optabs.c:2485-2526`), preventing
  // outer `REG_NO_CONFLICT` combination of `{r72, r73}`.
  const std::optional<LocalBlockAllocModel> unpaired = run_nested(/*close_inner_libcall=*/false);
  ASSERT_TRUE(unpaired.has_value());
  EXPECT_FALSE(combined_72_and_73(*unpaired));
}

TEST(LocalAllocModelUnitTest, PreParsedModelAndReusableScratchMatchBaseline) {
  const CompilationProfile mips1_o2 = {.optimize_level = 2,
                                       .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(mips1_o2));

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kLreg;
  cfg.sideband.max_regno = 76;
  cfg.sideband.reg_renumber = {{72, 3}, {73, 2}, {74, 8}};
  cfg.rpo_blocks.resize(1);
  auto& b0 = cfg.rpo_blocks[0];
  b0.id = 0;
  b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
  b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 5 a1) (const_int 2)))");
  b0.AddPatternOnly("(set (reg:SI 74) (xor:SI (reg:SI 72) (reg:SI 73)))");
  b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 74) (reg:SI 72)))");
  b0.AddPatternOnly("(use (reg/i:SI 2 v0))");

  RtlControlFlowGraph liveness_cfg = cfg;
  ReconstructRtlLiveness(&liveness_cfg, mips1_o2,
                         {.reload_completed = false,
                          .update_reg_notes = true,
                          .preserve_phantom_pseudos = true,
                          .include_call_reg_notes = true});
  cfg.rpo_blocks = liveness_cfg.rpo_blocks;
  cfg.sideband.basic_block_live_at_start = liveness_cfg.sideband.basic_block_live_at_start;
  cfg.sideband.reg_n_refs = liveness_cfg.sideband.reg_n_refs;
  cfg.sideband.reg_n_sets = liveness_cfg.sideband.reg_n_sets;
  cfg.sideband.reg_n_deaths = liveness_cfg.sideband.reg_n_deaths;
  cfg.sideband.reg_live_length = liveness_cfg.sideband.reg_live_length;
  cfg.sideband.reg_n_calls_crossed = liveness_cfg.sideband.reg_n_calls_crossed;

  std::vector<RtlPatternAndNotes> pre_parsed;
  for (const std::string& raw : liveness_cfg.rpo_blocks[0].instructions) {
    auto pn = ParsePatternAndNotes(raw);
    ASSERT_TRUE(pn.ok()) << raw;
    pre_parsed.push_back(std::move(*pn));
  }
  const MipsCfgRegAllocSummary summary = AnalyzeCfgForMipsRegAlloc(cfg, liveness_cfg, mips_cfg);

  // Positive: pre-parsed AST fast path with emptied instruction strings matches
  // the string-parsed baseline identically.
  RtlControlFlowGraph empty_str_live = liveness_cfg;
  for (std::string& raw : empty_str_live.rpo_blocks[0].instructions) raw.clear();
  RtlControlFlowGraph cfg_a = cfg;
  RtlControlFlowGraph cfg_b = cfg;
  const std::optional<LocalBlockAllocModel> m_str = BuildSingleBlockLocalAllocModel(
      0, &cfg_a, liveness_cfg, mips_cfg, summary.live_at_any_block_start, summary.pseudo_summaries,
      summary.pseudo_modes, summary.float_pseudo_reg_classes, /*bump_caller_saves_refs=*/false);
  const std::optional<LocalBlockAllocModel> m_pre = BuildSingleBlockLocalAllocModel(
      0, &cfg_b, empty_str_live, mips_cfg, summary.live_at_any_block_start,
      summary.pseudo_summaries, summary.pseudo_modes, summary.float_pseudo_reg_classes,
      /*bump_caller_saves_refs=*/false, /*include_scratch_only_blocks=*/false,
      /*unclosed_qty_pseudos_out=*/nullptr, &pre_parsed);
  ASSERT_TRUE(m_str.has_value());
  ASSERT_TRUE(m_pre.has_value());
  ASSERT_EQ(m_pre->qtys.size(), m_str->qtys.size());
  ASSERT_GE(m_pre->qtys.size(), 2u);

  // Reused `LocalBlockAllocScratch` across multiple custom pass-2 orders matches
  // fresh `scratch = nullptr` bit-for-bit.
  std::vector<int> ord_fwd(m_pre->qtys.size());
  for (size_t i = 0; i < ord_fwd.size(); ++i) ord_fwd[i] = static_cast<int>(i);
  std::vector<int> ord_rev(ord_fwd.rbegin(), ord_fwd.rend());
  LocalBlockAllocScratch scratch;
  const std::vector<const std::vector<int>*> orders = {nullptr, &ord_fwd, &ord_rev};
  for (const std::vector<int>* ord : orders) {
    absl::btree_map<int, int> hr_ref, hr_fast;
    const int mis_ref =
        SimulateLocalBlockAlloc(*m_str, ord, &hr_ref, /*sim_scratch_hr_out=*/nullptr, nullptr);
    const int mis_fast =
        SimulateLocalBlockAlloc(*m_pre, ord, &hr_fast, /*sim_scratch_hr_out=*/nullptr, &scratch);
    EXPECT_EQ(mis_fast, mis_ref);
    EXPECT_EQ(hr_fast, hr_ref);
  }

  // Negative: switching the same `scratch` to a mutated model copy with different
  // `target_hr_by_pseudo` invalidates `cached_model` and reflects the changed
  // mismatch count without stale-cache bleed.
  LocalBlockAllocModel m_alt = *m_pre;
  m_alt.target_hr_by_pseudo[72] = 9;
  absl::btree_map<int, int> hr_alt_ref, hr_alt_fast;
  const int mis_alt_ref = SimulateLocalBlockAlloc(m_alt, &ord_fwd, &hr_alt_ref, nullptr, nullptr);
  const int mis_alt_fast =
      SimulateLocalBlockAlloc(m_alt, &ord_fwd, &hr_alt_fast, nullptr, &scratch);
  EXPECT_EQ(mis_alt_fast, mis_alt_ref);
  EXPECT_EQ(hr_alt_fast, hr_alt_ref);
  EXPECT_GT(mis_alt_fast, 0);
}

}  // namespace
}  // namespace rom_nom_nom::lifter
