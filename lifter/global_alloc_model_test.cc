#include "lifter/global_alloc_model.h"

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <string>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/status/statusor.h"
#include "core/round_trip_test_cases.h"
#include "core/rtl_cfg.h"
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
// Unit Tests: Priority, Ordering, and Conflict Matrix
// =============================================================================

TEST(GlobalAllocModelUnitTest, PriorityOrderAndAsymmetricConflicts) {
  GlobalAllocModel m;
  m.max_allocno = 3;
  m.allocno_n_refs = {4, 16, 16};
  m.allocno_live_length = {4, 4, 4};
  m.allocno_size = {1, 1, 1};
  m.conflicts.assign(9, 0);

  // Higher priority first; equal priority breaks ties by ascending allocno index.
  const std::vector<int> order = SortAllocnoOrder(m);
  EXPECT_EQ(order, (std::vector<int>{1, 2, 0}));

  m.SetConflict(0, 2);
  EXPECT_TRUE(m.ConflictP(0, 2));
  EXPECT_FALSE(m.ConflictP(2, 0));
}

// =============================================================================
// Differential Parity Tests vs. Live GCC 2.7.2 `global.c:global_alloc`
// =============================================================================

class GlobalAllocModelDifferentialTest : public ::testing::Test {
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

  // Runs `BuildGlobalAllocModel` + `SimulateGlobalAlloc` strictly from
  // `pre_state` (passing an empty `greg_cfg` — zero post-state peeking!) and
  // returns the combined `pseudo -> hard_reg` map (preserved local assignments
  // minus any evictions, plus global-alloc simulated assignments).
  static absl::btree_map<int, int> RunForwardGlobalAllocModel(const RtlControlFlowGraph& pre_state,
                                                              const CompilationProfile& profile,
                                                              bool simulate_reload_spills = false) {
    RtlControlFlowGraph out = pre_state;
    RtlControlFlowGraph liveness_cfg = pre_state;
    ReconstructRtlLiveness(&liveness_cfg, profile,
                           {.reload_completed = false,
                            .update_reg_notes = true,
                            .preserve_phantom_pseudos = true,
                            .apply_post_sched_and_equiv_live_length = true,
                            .include_call_reg_notes = true});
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
    const RtlControlFlowGraph empty_greg;
    const GlobalAllocModel model = BuildGlobalAllocModel(
        out, liveness_cfg, empty_greg, mips_cfg, summary.pseudo_summaries, summary.pseudo_modes,
        summary.float_pseudo_reg_classes, summary.scratch_hard_regs);

    absl::btree_map<int, int> predicted;
    if (model.max_allocno > 0) {
      const std::vector<int> order = SortAllocnoOrder(model);
      const SimResult sim = SimulateGlobalAlloc(model, order, simulate_reload_spills);
      for (int p = kFirstPseudoRegister; p < static_cast<int>(sim.reg_renumber.size()); ++p) {
        if (sim.reg_renumber[p] >= 0) {
          predicted[p] = sim.reg_renumber[p];
        }
      }
    } else {
      for (const auto& [p, hr] : out.sideband.reg_renumber) {
        if (p >= kFirstPseudoRegister && hr >= 0) {
          predicted[p] = hr;
        }
      }
    }
    return predicted;
  }

  static GccContext* ctx;
  static FunctionHooks* hooks;
};

GccContext* GlobalAllocModelDifferentialTest::ctx = nullptr;
FunctionHooks* GlobalAllocModelDifferentialTest::hooks = nullptr;

TEST_F(GlobalAllocModelDifferentialTest, MatchesGccOnMultiBlockDiamondAndPreservedLocal) {
  ctx->BeginFunction("global_diamond_fn");
  const CompilationProfile o2_profile{.optimize_level = 2, .c_flags = {"-O2"}};
  hooks->ApplyCompilationProfile(o2_profile);
  regclass_init();

  RtlControlFlowGraph lreg_pre;
  lreg_pre.pass = RtlPassKind::kLreg;
  lreg_pre.sideband.max_regno = 75;
  lreg_pre.sideband.reg_renumber[72] = 3;  // Pre-assigned block-local pseudo.

  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.instructions = {
      "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
      "(set (reg:SI 73) (ashift:SI (reg:SI 72) (const_int 2))) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))",
      "(set (reg:SI 74) (plus:SI (reg:SI 5 a1) (const_int 7))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
      "(set (pc) (if_then_else (gt:SI (reg:SI 6 a2) (const_int 0)) (label_ref L2) (pc))) "
      "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
  };
  bb0.successors = {1, 2};
  bb0.SyncRtlInsnsFromInstructions();

  RtlBasicBlock bb1;
  bb1.id = 1;
  bb1.instructions = {
      "(set (reg:SI 73) (plus:SI (reg:SI 73) (reg:SI 74)))",
  };
  bb1.successors = {2};
  bb1.SyncRtlInsnsFromInstructions();

  RtlBasicBlock bb2;
  bb2.id = 2;
  bb2.has_label = true;
  bb2.instructions = {
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 74))) "
      "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 74) (nil)))",
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))",
  };
  bb2.successors = {};
  bb2.SyncRtlInsnsFromInstructions();
  lreg_pre.rpo_blocks = {bb0, bb1, bb2};

  const SubfunctionBoundarySnapshot snap =
      hooks->ExecuteSubfunctionBoundary(SubfunctionId::kGlobalAlloc, lreg_pre);
  ASSERT_TRUE(snap.post_state.sideband.reg_renumber.contains(73));
  ASSERT_TRUE(snap.post_state.sideband.reg_renumber.contains(74));

  const absl::btree_map<int, int> predicted =
      RunForwardGlobalAllocModel(lreg_pre, o2_profile, /*simulate_reload_spills=*/false);
  for (const auto& [p, gcc_hr] : snap.post_state.sideband.reg_renumber) {
    ASSERT_TRUE(predicted.contains(p)) << "Missing predicted pseudo " << p;
    EXPECT_EQ(predicted.at(p), gcc_hr) << "Mismatch on pseudo " << p;
  }
  EXPECT_EQ(predicted.size(), snap.post_state.sideband.reg_renumber.size());

  // Non-vacuous negative check: corrupting a target hard reg in the model must
  // trigger `primary_mismatches > 0`.
  RtlControlFlowGraph liveness_cfg = lreg_pre;
  ReconstructRtlLiveness(
      &liveness_cfg, o2_profile,
      {.reload_completed = false, .update_reg_notes = true, .include_call_reg_notes = true});
  RtlControlFlowGraph out = lreg_pre;
  out.sideband = liveness_cfg.sideband;
  out.sideband.reg_renumber = lreg_pre.sideband.reg_renumber;
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(o2_profile));
  const MipsCfgRegAllocSummary summary = AnalyzeCfgForMipsRegAlloc(out, liveness_cfg, mips_cfg);
  GlobalAllocModel model = BuildGlobalAllocModel(
      out, liveness_cfg, snap.post_state, mips_cfg, summary.pseudo_summaries, summary.pseudo_modes,
      summary.float_pseudo_reg_classes, summary.scratch_hard_regs);
  const std::vector<int> order = SortAllocnoOrder(model);
  EXPECT_EQ(SimulateGlobalAlloc(model, order, /*simulate_reload_spills=*/false).primary_mismatches,
            0);
  model.target_hr[0] = 23;  // Wrong hard reg!
  EXPECT_GT(SimulateGlobalAlloc(model, order, /*simulate_reload_spills=*/false).primary_mismatches,
            0);
}

TEST_F(GlobalAllocModelDifferentialTest, MatchesGccOnCallCrossingCalleeSavedFpAndR3000VsR4000) {
  const std::string source =
      "double ext_fn(double x);\n"
      "double loop_fp(double a, int n) {\n"
      "  int i;\n"
      "  double acc = a;\n"
      "  for (i = 0; i < n; ++i) {\n"
      "    acc += ext_fn(acc);\n"
      "  }\n"
      "  return acc;\n"
      "}\n";

  for (const std::vector<std::string>& flags : std::vector<std::vector<std::string>>{
           {"-O2"}, {"-O2", "-mcpu=r3000"}, {"-O2", "-mcpu=r4000"}}) {
    FunctionCompilationTrace trace = hooks->TraceForwardCompilation(source, "loop_fp", flags);
    bool found = false;
    for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
      if (snap.subfunction_id != SubfunctionId::kGlobalAlloc) {
        continue;
      }
      found = true;
      ctx->BeginFunction("harness_func");
      hooks->ApplyCompilationProfile(trace.stage0_input.profile);
      regclass_init();
      const SubfunctionBoundarySnapshot live_snap =
          hooks->ExecuteSubfunctionBoundary(snap, snap.pre_state);

      const absl::btree_map<int, int> predicted = RunForwardGlobalAllocModel(
          snap.pre_state, trace.stage0_input.profile, /*simulate_reload_spills=*/false);
      ASSERT_FALSE(live_snap.post_state.sideband.reg_renumber.empty());
      for (const auto& [p, gcc_hr] : live_snap.post_state.sideband.reg_renumber) {
        ASSERT_TRUE(predicted.contains(p)) << "Missing predicted pseudo " << p;
        EXPECT_EQ(predicted.at(p), gcc_hr) << "Mismatch on pseudo " << p;
      }
      for (const auto& [p, pred_hr] : predicted) {
        EXPECT_TRUE(live_snap.post_state.sideband.reg_renumber.contains(p))
            << "Extra predicted pseudo " << p << " -> hr=" << pred_hr;
      }
      EXPECT_EQ(predicted.size(), live_snap.post_state.sideband.reg_renumber.size());
    }
    EXPECT_TRUE(found);
  }
}

TEST_F(GlobalAllocModelDifferentialTest, StratifiedCorpusParityAgainstLiveGccGlobalAlloc) {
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
  size_t allocnos_checked = 0;
  size_t allocnos_matched = 0;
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
      if (snap.subfunction_id != SubfunctionId::kGlobalAlloc) {
        continue;
      }
      ctx->BeginFunction("harness_func");
      hooks->ApplyCompilationProfile(trace.stage0_input.profile);
      regclass_init();
      const SubfunctionBoundarySnapshot live_snap =
          hooks->ExecuteSubfunctionBoundary(snap, snap.pre_state);

      const absl::btree_map<int, int> predicted = RunForwardGlobalAllocModel(
          snap.pre_state, trace.stage0_input.profile, /*simulate_reload_spills=*/false);

      ++cases_checked;
      bool case_all_match = true;
      for (const auto& [p, gcc_hr] : live_snap.post_state.sideband.reg_renumber) {
        if (snap.pre_state.sideband.reg_renumber.contains(p)) {
          continue;  // Pre-assigned by local-alloc; count only global-alloc allocnos.
        }
        ++allocnos_checked;
        auto it = predicted.find(p);
        if (it != predicted.end() && it->second == gcc_hr) {
          ++allocnos_matched;
        } else {
          case_all_match = false;
        }
      }
      if (case_all_match && predicted.size() == live_snap.post_state.sideband.reg_renumber.size()) {
        ++cases_exact;
      }
    }
  }

  std::cout << "[GlobalAllocModelParity] cases_checked=" << cases_checked
            << " cases_exact=" << cases_exact << " allocnos_matched=" << allocnos_matched << "/"
            << allocnos_checked << "\n";
  ASSERT_GE(cases_checked, 40u);
  ASSERT_GT(allocnos_checked, 50u);
  const double match_rate =
      static_cast<double>(allocnos_matched) / static_cast<double>(allocnos_checked);
  EXPECT_GE(match_rate, 0.95) << "allocnos_matched=" << allocnos_matched << "/" << allocnos_checked;
}

TEST_F(GlobalAllocModelDifferentialTest, ParsedCfgCacheAndScoreOnlySimulationMatchFullModel) {
  const std::string source =
      "int ext_combine(int a, int b);\n"
      "int mix_loop(const int* p, int n) {\n"
      "  int i, s0 = 1, s1 = 2, s2 = 3, s3 = 4;\n"
      "  for (i = 0; i < n; ++i) {\n"
      "    int v = p[i];\n"
      "    s0 += ext_combine(v, s1);\n"
      "    s1 ^= s2 + v;\n"
      "    s2 += s3 ^ i;\n"
      "    s3 -= s0;\n"
      "  }\n"
      "  return s0 + s1 + s2 + s3;\n"
      "}\n";
  const std::vector<std::string> flags = {"-O2", "-mips2", "-mcpu=r4000"};
  const FunctionCompilationTrace trace = hooks->TraceForwardCompilation(source, "mix_loop", flags);
  bool found = false;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id != SubfunctionId::kGlobalAlloc) {
      continue;
    }
    found = true;
    const CompilationProfile& profile = trace.stage0_input.profile;
    RtlControlFlowGraph liveness_cfg = snap.pre_state;
    ReconstructRtlLiveness(
        &liveness_cfg, profile,
        {.reload_completed = false, .update_reg_notes = true, .include_call_reg_notes = true});
    const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(profile));
    const MipsCfgRegAllocSummary summary =
        AnalyzeCfgForMipsRegAlloc(snap.pre_state, liveness_cfg, mips_cfg);

    const ParsedGlobalAllocCfg parsed_cache = ParseCfgForGlobalAllocModel(
        snap.pre_state, liveness_cfg, mips_cfg, summary.scratch_hard_regs);
    const GlobalAllocModel uncached = BuildGlobalAllocModel(
        snap.pre_state, liveness_cfg, snap.post_state, mips_cfg, summary.pseudo_summaries,
        summary.pseudo_modes, summary.float_pseudo_reg_classes, summary.scratch_hard_regs);
    GlobalAllocModel cached = BuildGlobalAllocModel(
        snap.pre_state, liveness_cfg, snap.post_state, mips_cfg, summary.pseudo_summaries,
        summary.pseudo_modes, summary.float_pseudo_reg_classes, summary.scratch_hard_regs,
        &parsed_cache);

    ASSERT_GT(uncached.max_allocno, 0);
    EXPECT_EQ(cached.max_allocno, uncached.max_allocno);
    EXPECT_EQ(cached.allocno_reg, uncached.allocno_reg);
    EXPECT_EQ(cached.pref_class, uncached.pref_class);
    EXPECT_EQ(cached.alt_class, uncached.alt_class);
    EXPECT_EQ(cached.target_hr, uncached.target_hr);

    const std::vector<int> order = SortAllocnoOrder(cached);
    const SimResult full_sim =
        SimulateGlobalAlloc(uncached, order, /*simulate_reload_spills=*/false);
    GlobalAllocSimScratch scratch;
    const auto [pri_ok, sec_ok] = SimulateGlobalAllocScoreOnly(cached, order, &scratch,
                                                               /*simulate_reload_spills=*/false);
    EXPECT_EQ(pri_ok, full_sim.primary_mismatches);
    EXPECT_EQ(sec_ok, full_sim.secondary_mismatches);
    EXPECT_EQ(pri_ok, 0);
    EXPECT_EQ(sec_ok, 0);

    // Negative check: corrupting a target hard reg while reusing the same
    // `GlobalAllocSimScratch` must match full simulation's nonzero mismatch count.
    cached.target_hr[0] = (cached.target_hr[0] == 23) ? 22 : 23;
    const SimResult bad_full = SimulateGlobalAlloc(cached, order, /*simulate_reload_spills=*/false);
    const auto [pri_bad, sec_bad] = SimulateGlobalAllocScoreOnly(cached, order, &scratch,
                                                                 /*simulate_reload_spills=*/false);
    EXPECT_EQ(pri_bad, bad_full.primary_mismatches);
    EXPECT_EQ(sec_bad, bad_full.secondary_mismatches);
    EXPECT_GT(pri_bad + sec_bad, 0);
  }
  EXPECT_TRUE(found);
}

TEST(GlobalAllocModelUnitTest, AcceptCallClobberedExcludesOddMfp32FprsViaCallFixedRegSet) {
  auto build_model = [](bool float_64bit, RtlMachineMode mode) {
    MipsTargetConfig cfg;
    cfg.float_64bit = float_64bit;
    cfg.caller_saves = true;

    GlobalAllocModel m;
    m.mips_cfg = cfg;
    m.max_regno = 73;
    m.max_allocno = 1;
    m.num_blocks = 2;
    m.reg_allocno.assign(73, -1);
    m.reg_allocno[72] = 0;
    m.local_reg_renumber.assign(73, -1);
    m.pseudo_modes.assign(73, {mode, ""});
    m.allocno_reg = {72};
    m.allocno_size = {PseudoRegnoSize({mode, ""}, cfg)};
    m.allocno_calls_crossed = {1};
    // `4 * 1 < 20`: `CALLER_SAVE_PROFITABLE` holds (`global.c:1085`).
    m.allocno_n_refs = {20};
    m.allocno_live_length = {10};
    m.allocno_single_block = {-1};
    m.pref_class = {MipsRegClass::kFpRegs};
    m.alt_class = {MipsRegClass::kNoRegs};
    m.target_reg_renumber.assign(73, -1);
    m.target_hr = {-1};
    m.fixed_regs = FixedRegSet(cfg);
    m.call_fixed_regs = CallFixedRegSet(cfg);
    m.call_used_regs = CallUsedRegSet(cfg);
    m.no_global_alloc_regs = EliminableRegSet();
    m.bad_spill_regs = m.fixed_regs;
    m.base_regs_used_so_far = m.call_used_regs;
    m.reg_n_refs.assign(73, 0);
    m.reg_n_refs[72] = 20;
    m.base_local_reg_n_refs.assign(kFirstPseudoRegister, 0);
    m.base_local_reg_live_length.assign(kFirstPseudoRegister, 0);
    // Block all callee-saved FPRs (`$f20..$f31` = `52..63`) so `find_reg` must
    // attempt the `accept_call_clobbered = true` fallback (`global.c:922-923`).
    HardRegSet conflicts;
    for (int r = 52; r <= 63; ++r) {
      conflicts.SetBit(r);
    }
    m.base_hard_reg_conflicts = {conflicts};
    m.base_hard_reg_preferences.assign(1, {});
    m.base_hard_reg_copy_preferences.assign(1, {});
    m.base_hard_reg_full_preferences.assign(1, {});
    m.allocno_md_clobber_blocks.assign(1, {});
    m.block_md_pseudos.assign(2, {});
    m.block_hard_md_needs.assign(2, {});
    m.conflicts.assign(1, 0);
    m.sym_conflict_neighbors.assign(1, {});
    HardRegSet mode_ok;
    for (int r = 0; r < kFirstPseudoRegister; ++r) {
      if (HardRegnoModeOk(r, {mode, ""}, cfg)) {
        mode_ok.SetBit(r);
      }
    }
    m.allocno_mode_ok = {mode_ok};
    m.allocno_uniform_nregs_1 = {mode == RtlMachineMode::kSf || float_64bit ? uint8_t{1}
                                                                            : uint8_t{0}};
    return m;
  };

  // Positive (`-mfp32`, `DFmode`): every caller-saved FP pair (`32..51`)
  // includes an odd FPR marked in `call_fixed_regs`, so `find_reg` must spill
  // (`-1`) instead of illegally assigning `$f0/$f1` (`32`).
  const GlobalAllocModel fp32_df = build_model(/*float_64bit=*/false, RtlMachineMode::kDf);
  const SimResult res_fp32_df = SimulateGlobalAlloc(fp32_df, {0}, /*simulate_reload_spills=*/false);
  EXPECT_EQ(res_fp32_df.allocno_hr[0], -1);

  // Negative 1 (`-mfp32`, `SFmode`): single-register even FPR `$f0` (`32`) is
  // NOT in `call_fixed_regs`, so `accept_call_clobbered` allocates `32`.
  const GlobalAllocModel fp32_sf = build_model(/*float_64bit=*/false, RtlMachineMode::kSf);
  const SimResult res_fp32_sf = SimulateGlobalAlloc(fp32_sf, {0}, /*simulate_reload_spills=*/false);
  EXPECT_EQ(res_fp32_sf.allocno_hr[0], 32);

  // Negative 2 (`-mfp64`, `DFmode`): single 64-bit FPR `$f0` (`32`) is savable,
  // so `accept_call_clobbered` allocates `32`.
  const GlobalAllocModel fp64_df = build_model(/*float_64bit=*/true, RtlMachineMode::kDf);
  const SimResult res_fp64_df = SimulateGlobalAlloc(fp64_df, {0}, /*simulate_reload_spills=*/false);
  EXPECT_EQ(res_fp64_df.allocno_hr[0], 32);
}

TEST(GlobalAllocModelUnitTest, UseOnlyPseudoGetsZeroCostClassAndAllocaReservesFramePointer) {
  // Mirrors `regclass.c:736-743, 931-975` (`USE`-only pseudos never record
  // instruction operand costs and select the first zero-cost class `ST_REGS`,
  // which spills `SImode`) and `global.c:283-288, 312-325` +
  // `config/mips/mips.h:1302, 2095` (`FRAME_POINTER_REQUIRED ==
  // current_function_calls_alloca` reserves `$fp` = `30` in
  // `no_global_alloc_regs` even under `-fomit-frame-pointer`).
  const CompilationProfile prof{
      .optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-fomit-frame-pointer"}};
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(prof));

  auto build = [&](bool with_alloca) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.sideband.max_regno = 82;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.reg_n_refs[80] = 2;
    cfg.sideband.reg_live_length[80] = 2;
    cfg.sideband.reg_n_refs[81] = 2;
    cfg.sideband.reg_live_length[81] = 2;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    if (with_alloca) {
      b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (reg:SI 4 a0)))");
    }
    b0.AddPatternOnly("(use (reg:SI 80))");
    b0.AddPatternOnly("(set (reg:SI 81) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 81))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};

    RtlControlFlowGraph live_cfg = cfg;
    ReconstructRtlLiveness(
        &live_cfg, prof,
        {.reload_completed = false, .update_reg_notes = false, .include_call_reg_notes = true});
    const MipsCfgRegAllocSummary summary = AnalyzeCfgForMipsRegAlloc(cfg, live_cfg, mips_cfg);
    EXPECT_FALSE(summary.pseudo_summaries.at(80).has_regclass_insn_ref);
    EXPECT_TRUE(summary.pseudo_summaries.at(81).has_regclass_insn_ref);
    return BuildGlobalAllocModel(cfg, live_cfg, RtlControlFlowGraph{}, mips_cfg,
                                 summary.pseudo_summaries, summary.pseudo_modes,
                                 summary.float_pseudo_reg_classes, summary.scratch_hard_regs);
  };

  // Positive: `with_alloca = true` reserves `$fp` (`30`), gives `USE`-only
  // `r80` `kStRegs` (spilling `-1`), and gives real-insn `r81` `kGrRegs`.
  const GlobalAllocModel alloca_m = build(/*with_alloca=*/true);
  EXPECT_TRUE(alloca_m.no_global_alloc_regs.TestBit(30));
  ASSERT_GE(alloca_m.reg_allocno[80], 0);
  ASSERT_GE(alloca_m.reg_allocno[81], 0);
  EXPECT_EQ(alloca_m.pref_class[alloca_m.reg_allocno[80]], MipsRegClass::kStRegs);
  EXPECT_EQ(alloca_m.pref_class[alloca_m.reg_allocno[81]], MipsRegClass::kGrRegs);
  const SimResult alloca_sim = SimulateGlobalAlloc(alloca_m, SortAllocnoOrder(alloca_m),
                                                   /*simulate_reload_spills=*/false);
  EXPECT_EQ(alloca_sim.allocno_hr[alloca_m.reg_allocno[80]], -1);
  EXPECT_GE(alloca_sim.allocno_hr[alloca_m.reg_allocno[81]], 2);

  // Negative: without dynamic stack allocation under `-fomit-frame-pointer`,
  // `$fp` (`30`) is NOT reserved in `no_global_alloc_regs`.
  const GlobalAllocModel no_alloca_m = build(/*with_alloca=*/false);
  EXPECT_FALSE(no_alloca_m.no_global_alloc_regs.TestBit(30));
}

TEST(GlobalAllocModelTest, UnreachablePostBarrierBlockSkippedInGlobalConflicts) {
  CompilationProfile prof;
  prof.optimize_level = 2;
  prof.c_flags = {"-O2", "-G0", "-mips2"};
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(prof));

  auto build = [&](bool b1_reachable) -> GlobalAllocModel {
    RtlControlFlowGraph cfg;
    cfg.sideband.max_regno = 82;
    cfg.sideband.frame_pointer_needed = false;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 80) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    if (b1_reachable) {
      b0.AddPatternOnly(
          "(set (pc) (if_then_else (ne:SI (reg:SI 5 a1) (const_int 0)) (label_ref L0) (pc)))");
      b0.successors = {1, 2};
    } else {
      b0.AddPatternOnly("(set (pc) (label_ref L1))");
      b0.successors = {2};
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.AddPatternOnly("(set (reg:SI 2 v0) (const_int 99))");
    b1.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_sink\"))) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b1.successors = {2};
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 80) (const_int 2))) "
        "(expr_list:REG_DEAD (reg:SI 80) (nil))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    RtlControlFlowGraph live_cfg = cfg;
    ReconstructRtlLiveness(
        &live_cfg, prof,
        {.reload_completed = false, .update_reg_notes = false, .include_call_reg_notes = true});
    cfg.sideband.basic_block_live_at_start = live_cfg.sideband.basic_block_live_at_start;
    cfg.sideband.reg_n_refs = live_cfg.sideband.reg_n_refs;
    cfg.sideband.reg_live_length = live_cfg.sideband.reg_live_length;
    const MipsCfgRegAllocSummary summary = AnalyzeCfgForMipsRegAlloc(cfg, live_cfg, mips_cfg);
    return BuildGlobalAllocModel(cfg, live_cfg, RtlControlFlowGraph{}, mips_cfg,
                                 summary.pseudo_summaries, summary.pseudo_modes,
                                 summary.float_pseudo_reg_classes, summary.scratch_hard_regs);
  };

  // Positive: unreachable `B1` (post-barrier dead block skipped by
  // `flow.c:425-645` `find_basic_blocks`) does NOT conflict `2 v0` with `r80`.
  const GlobalAllocModel unreach_m = build(/*b1_reachable=*/false);
  ASSERT_GE(unreach_m.reg_allocno[80], 0);
  EXPECT_FALSE(unreach_m.base_hard_reg_conflicts[unreach_m.reg_allocno[80]].TestBit(2));

  // Negative: once `B1` is reachable from `B0`, its `2 v0` store conflicts with
  // live-across `r80`, forcing `r80` off `2 v0`.
  const GlobalAllocModel reach_m = build(/*b1_reachable=*/true);
  ASSERT_GE(reach_m.reg_allocno[80], 0);
  EXPECT_TRUE(reach_m.base_hard_reg_conflicts[reach_m.reg_allocno[80]].TestBit(2));
}

TEST(GlobalAllocModelTest, SwitchTablejumpRegLabelAndUnreachableRegsEverLive) {
  CompilationProfile prof;
  prof.optimize_level = 2;
  prof.c_flags = {"-O2", "-G0", "-mips2"};
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(prof));

  auto build = [&](bool b2_reachable) -> GlobalAllocModel {
    RtlControlFlowGraph cfg;
    cfg.sideband.max_regno = 82;
    cfg.sideband.frame_pointer_needed = false;

    // `B0` ends with a tablejump whose canonical label is `L0` (non-block
    // sentinel in `SynchronizeCanonicalLabels`), while `B1` is `L1` and `B2`
    // is `L2`. `B0` carries `(REG_LABEL (label_ref L0))` referring to the jump
    // table itself — it must NOT falsely mark unreachable `B2` reachable.
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 80) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly(
        "(set (reg:SI 81) (label_ref:SI L0)) (expr_list:REG_LABEL (label_ref L0) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (pc) (reg:SI 81)) (use (label_ref L0)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 81) (nil))");
    b0.addr_vec_targets = b2_reachable ? std::vector<size_t>{1, 2} : std::vector<size_t>{1};
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 80) (const_int 2))) "
        "(expr_list:REG_DEAD (reg:SI 80) (nil))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.AddPatternOnly("(set (reg:SI 16 s0) (const_int 7))");
    b2.AddPatternOnly(
        "(set (reg:SI 2 v0) (reg:SI 16 s0)) (expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
    b2.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_sink\"))) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b2.successors = {1};
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    RtlControlFlowGraph live_cfg = cfg;
    ReconstructRtlLiveness(
        &live_cfg, prof,
        {.reload_completed = false, .update_reg_notes = false, .include_call_reg_notes = true});
    cfg.sideband.basic_block_live_at_start = live_cfg.sideband.basic_block_live_at_start;
    cfg.sideband.reg_n_refs = live_cfg.sideband.reg_n_refs;
    cfg.sideband.reg_live_length = live_cfg.sideband.reg_live_length;
    const MipsCfgRegAllocSummary summary = AnalyzeCfgForMipsRegAlloc(cfg, live_cfg, mips_cfg);
    return BuildGlobalAllocModel(cfg, live_cfg, RtlControlFlowGraph{}, mips_cfg,
                                 summary.pseudo_summaries, summary.pseudo_modes,
                                 summary.float_pseudo_reg_classes, summary.scratch_hard_regs);
  };

  // Positive: switch tablejump `REG_LABEL (label_ref L0)` maps to sentinel
  // (NOT `B1`/`B2`), so unreachable `B2` neither conflicts `2 v0` with `r80`
  // nor pollutes `regs_ever_live` / `base_regs_used_so_far` with `16 s0`.
  const GlobalAllocModel unreach_m = build(/*b2_reachable=*/false);
  ASSERT_GE(unreach_m.reg_allocno[80], 0);
  EXPECT_FALSE(unreach_m.base_hard_reg_conflicts[unreach_m.reg_allocno[80]].TestBit(2));
  EXPECT_FALSE(unreach_m.base_regs_used_so_far.TestBit(16));
  EXPECT_FALSE(unreach_m.bad_spill_regs.TestBit(16));

  // Negative: when `B2` IS a reachable switch target, `16 s0` enters
  // `regs_ever_live` / `base_regs_used_so_far` and `2 v0` conflicts with `r80`.
  const GlobalAllocModel reach_m = build(/*b2_reachable=*/true);
  ASSERT_GE(reach_m.reg_allocno[80], 0);
  EXPECT_TRUE(reach_m.base_hard_reg_conflicts[reach_m.reg_allocno[80]].TestBit(2));
  EXPECT_TRUE(reach_m.base_regs_used_so_far.TestBit(16));
  EXPECT_TRUE(reach_m.bad_spill_regs.TestBit(16));
}

TEST(GlobalAllocModelUnitTest, ExpandPreferencesUsesOutInsnsRegDeadNotes) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(o2_prof));

  auto build = [&](bool out_has_reg_dead) -> GlobalAllocModel {
    RtlControlFlowGraph out_cfg;
    out_cfg.pass = RtlPassKind::kLreg;
    out_cfg.sideband.max_regno = 74;
    out_cfg.sideband.reg_n_refs[72] = 2;
    out_cfg.sideband.reg_n_refs[73] = 2;
    out_cfg.sideband.reg_live_length[72] = 4;
    out_cfg.sideband.reg_live_length[73] = 4;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly(out_has_reg_dead
                          ? "(set (reg:SI 73) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))"
                          : "(set (reg:SI 73) (reg:SI 72))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    out_cfg.rpo_blocks = {std::move(b0)};

    // `liveness_cfg` intentionally omits `REG_DEAD (reg:SI 72)` on insn 1 to
    // verify `FinalizeEliminableAndExpandPreferences` reads `pblk.out_insns`
    // (`global.c:781-824`), not `pblk.live_insns`.
    RtlControlFlowGraph live_cfg = out_cfg;
    live_cfg.rpo_blocks[0].instructions[1] = "(set (reg:SI 73) (reg:SI 72))";
    live_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    const MipsCfgRegAllocSummary summary = AnalyzeCfgForMipsRegAlloc(out_cfg, live_cfg, mips_cfg);
    return BuildGlobalAllocModel(out_cfg, live_cfg, RtlControlFlowGraph{}, mips_cfg,
                                 summary.pseudo_summaries, summary.pseudo_modes,
                                 summary.float_pseudo_reg_classes, summary.scratch_hard_regs);
  };

  // Positive: `REG_DEAD (reg:SI 72)` on `out_insns[1]` links `r72` and `r73`
  // via `expand_preferences`, propagating `4 a0` copy-preference to `r73` and
  // `2 v0` copy-preference to `r72`.
  const GlobalAllocModel pos = build(/*out_has_reg_dead=*/true);
  ASSERT_GE(pos.reg_allocno[72], 0);
  ASSERT_GE(pos.reg_allocno[73], 0);
  EXPECT_TRUE(pos.base_hard_reg_preferences[pos.reg_allocno[73]].TestBit(4));
  EXPECT_TRUE(pos.base_hard_reg_preferences[pos.reg_allocno[72]].TestBit(2));

  // Negative: without `REG_DEAD (reg:SI 72)` on `out_insns[1]`, `r72` and `r73`
  // conflict and `expand_preferences` MUST NOT cross-propagate preferences.
  const GlobalAllocModel neg = build(/*out_has_reg_dead=*/false);
  ASSERT_GE(neg.reg_allocno[72], 0);
  ASSERT_GE(neg.reg_allocno[73], 0);
  EXPECT_FALSE(neg.base_hard_reg_preferences[neg.reg_allocno[73]].TestBit(4));
  EXPECT_FALSE(neg.base_hard_reg_preferences[neg.reg_allocno[72]].TestBit(2));
}

TEST(GlobalAllocModelUnitTest, GrReloadSpillOrderUsesAllocnoNRefsOverStaleRegNRefs) {
  auto build_model = [](int r72_allocno_refs, int r73_allocno_refs) {
    MipsTargetConfig cfg;
    GlobalAllocModel m;
    m.mips_cfg = cfg;
    m.max_regno = 75;
    m.max_allocno = 3;
    m.num_blocks = 1;
    m.reg_allocno.assign(75, -1);
    m.reg_allocno[72] = 0;
    m.reg_allocno[73] = 1;
    m.reg_allocno[74] = 2;
    m.local_reg_renumber.assign(75, -1);
    m.pseudo_modes.assign(75, {RtlMachineMode::kSi, ""});
    m.allocno_reg = {72, 73, 74};
    m.allocno_size = {1, 1, 1};
    m.allocno_calls_crossed = {0, 0, 0};
    m.allocno_n_refs = {r72_allocno_refs, r73_allocno_refs, 5};
    // Intentionally set `m.reg_n_refs` opposite to `allocno_n_refs` to verify
    // `SimulateGlobalReloadMdAndGrSpills` consults updated `allocno_n_refs`.
    m.reg_n_refs.assign(75, 0);
    m.reg_n_refs[72] = 100;
    m.reg_n_refs[73] = 1;
    m.reg_n_refs[74] = 5;
    m.allocno_live_length = {10, 10, 10};
    m.allocno_single_block = {0, 0, 0};
    m.pref_class = {MipsRegClass::kGrRegs, MipsRegClass::kGrRegs, MipsRegClass::kHiReg};
    m.alt_class = {MipsRegClass::kNoRegs, MipsRegClass::kNoRegs, MipsRegClass::kNoRegs};
    m.target_reg_renumber.assign(75, -1);
    m.target_hr = {-1, -1, -1};
    m.fixed_regs = FixedRegSet(cfg);
    m.call_fixed_regs = CallFixedRegSet(cfg);
    m.call_used_regs = CallUsedRegSet(cfg);
    m.no_global_alloc_regs = EliminableRegSet();
    // Leave only GPRs `$2 v0` and `$3 v1` available as reload spill candidates
    // so the 2 allocnos occupy `$2` and `$3` and `r74` in `$hi` (`64`) forces
    // 1 `GR_REGS` reload spill selecting the lower `allocno_n_refs` register.
    m.bad_spill_regs = m.fixed_regs;
    HardRegSet gr_block;
    for (int r = 4; r < 32; ++r) {
      m.bad_spill_regs.SetBit(r);
      gr_block.SetBit(r);
    }
    m.base_regs_used_so_far = m.call_used_regs;
    m.base_local_reg_n_refs.assign(kFirstPseudoRegister, 0);
    m.base_local_reg_live_length.assign(kFirstPseudoRegister, 0);
    m.base_hard_reg_conflicts = {gr_block, gr_block, {}};
    m.base_hard_reg_preferences.assign(3, {});
    m.base_hard_reg_copy_preferences.assign(3, {});
    m.base_hard_reg_full_preferences.assign(3, {});
    m.allocno_md_clobber_blocks.assign(3, {});
    m.block_md_pseudos.assign(1, {});
    m.block_hard_md_needs.assign(1, {});
    m.conflicts.assign(9, 0);
    m.conflicts[0 * 3 + 1] = 1;
    m.conflicts[1 * 3 + 0] = 1;
    m.sym_conflict_neighbors = {{1}, {0}, {}};
    HardRegSet mode_ok;
    for (int r = 0; r < kFirstPseudoRegister; ++r) {
      if (HardRegnoModeOk(r, {RtlMachineMode::kSi, ""}, cfg)) mode_ok.SetBit(r);
    }
    m.allocno_mode_ok = {mode_ok, mode_ok, mode_ok};
    m.allocno_uniform_nregs_1 = {1, 1, 1};
    m.has_any_md_activity = true;
    m.non_move_read_pseudo_groups = {{74}};
    return m;
  };

  // Positive: `r72` (`$2 v0`, `allocno_n_refs = 2 < 20`) is spilled despite
  // stale `reg_n_refs[72] = 100`, while `r73` keeps `$3 v1`.
  {
    const GlobalAllocModel m = build_model(/*r72_allocno_refs=*/2, /*r73_allocno_refs=*/20);
    const SimResult res = SimulateGlobalAlloc(m, {0, 1, 2}, /*simulate_reload_spills=*/true);
    EXPECT_EQ(res.allocno_hr[0], -1);
    EXPECT_EQ(res.allocno_hr[1], 3);
  }
  // Negative: swapping `allocno_n_refs` (`20 > 2`) spills `r73` (`$3 v1`)
  // instead and preserves `r72` in `$2 v0`.
  {
    const GlobalAllocModel m = build_model(/*r72_allocno_refs=*/20, /*r73_allocno_refs=*/2);
    const SimResult res = SimulateGlobalAlloc(m, {0, 1, 2}, /*simulate_reload_spills=*/true);
    EXPECT_EQ(res.allocno_hr[0], 2);
    EXPECT_EQ(res.allocno_hr[1], -1);
  }
}

TEST(GlobalAllocModelUnitTest, PreParsedCfgAndSummaryRecomputeMatchStringParsedPath) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(o2_prof));

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kLreg;
  cfg.sideband.max_regno = 76;
  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.successors = {1};
  bb0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
  bb0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 72) (reg:SI 5 a1)))");
  bb0.AddPatternOnly("(set (reg:SI 74) (xor:SI (reg:SI 72) (reg:SI 73)))");
  bb0.SyncRtlInsnsFromInstructions();

  RtlBasicBlock bb1;
  bb1.id = 1;
  bb1.has_label = true;
  bb1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 74)))");
  bb1.AddPatternOnly("(use (reg/i:SI 2 v0))");
  bb1.SyncRtlInsnsFromInstructions();
  cfg.rpo_blocks = {bb0, bb1};

  ReconstructRtlLiveness(&cfg, o2_prof,
                         {.reload_completed = false,
                          .update_reg_notes = true,
                          .apply_post_sched_and_equiv_live_length = true,
                          .include_call_reg_notes = true});

  std::vector<std::vector<RtlPatternAndNotes>> pre_blocks(cfg.rpo_blocks.size());
  std::vector<std::vector<uint8_t>> pre_valid(cfg.rpo_blocks.size());
  for (size_t b = 0; b < cfg.rpo_blocks.size(); ++b) {
    for (const std::string& text : cfg.rpo_blocks[b].instructions) {
      auto pn = ParsePatternAndNotes(text);
      ASSERT_TRUE(pn.ok()) << text;
      pre_blocks[b].push_back(std::move(*pn));
      pre_valid[b].push_back(1);
    }
  }

  const MipsCfgRegAllocSummary summary =
      AnalyzeCfgForMipsRegAlloc(cfg, cfg, mips_cfg, &pre_blocks, &pre_valid);
  const ParsedGlobalAllocCfg from_str =
      ParseCfgForGlobalAllocModel(cfg, cfg, mips_cfg, summary.scratch_hard_regs);
  ParsedGlobalAllocCfg from_pre = BuildParsedGlobalAllocCfgFromPreParsed(
      cfg, pre_blocks, pre_valid, mips_cfg, summary.scratch_hard_regs);

  EXPECT_EQ(from_pre.reachable_blocks, from_str.reachable_blocks);
  EXPECT_EQ(from_pre.regs_ever_live, from_str.regs_ever_live);
  EXPECT_EQ(from_pre.non_move_read_pseudo_groups, from_str.non_move_read_pseudo_groups);
  EXPECT_EQ(from_pre.non_move_read_pseudo_const_masks, from_str.non_move_read_pseudo_const_masks);
  EXPECT_EQ(from_pre.const_int_equiv_values, from_str.const_int_equiv_values);

  const RtlControlFlowGraph empty_greg;
  const GlobalAllocModel m_str = BuildGlobalAllocModel(
      cfg, cfg, empty_greg, mips_cfg, summary.pseudo_summaries, summary.pseudo_modes,
      summary.float_pseudo_reg_classes, summary.scratch_hard_regs, &from_str);
  const GlobalAllocModel m_pre = BuildGlobalAllocModel(
      cfg, cfg, empty_greg, mips_cfg, summary.pseudo_summaries, summary.pseudo_modes,
      summary.float_pseudo_reg_classes, summary.scratch_hard_regs, &from_pre);
  EXPECT_EQ(SimulateGlobalAlloc(m_pre, SortAllocnoOrder(m_pre), false).reg_renumber,
            SimulateGlobalAlloc(m_str, SortAllocnoOrder(m_str), false).reg_renumber);

  // Mutate an in-place AST instruction to read a new hard reg (`$6 a2`) and
  // pseudo (`75`) and verify `RecomputeParsedGlobalAllocCfgSummaries` matches
  // fresh string parsing.
  const std::string mutated = "(set (reg:SI 74) (plus:SI (reg:SI 75) (reg:SI 6 a2)))";
  auto mutated_pn = ParsePatternAndNotes(mutated);
  ASSERT_TRUE(mutated_pn.ok());
  cfg.rpo_blocks[0].instructions[2] = mutated;
  cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
  from_pre.blocks[0].out_insns[2] = *mutated_pn;
  from_pre.blocks[0].live_insns[2] = *mutated_pn;
  RecomputeParsedGlobalAllocCfgSummaries(mips_cfg, summary.scratch_hard_regs, &from_pre);

  const ParsedGlobalAllocCfg from_mut_str =
      ParseCfgForGlobalAllocModel(cfg, cfg, mips_cfg, summary.scratch_hard_regs);
  EXPECT_EQ(from_pre.regs_ever_live, from_mut_str.regs_ever_live);
  EXPECT_TRUE(from_pre.regs_ever_live.TestBit(6));
  EXPECT_EQ(from_pre.non_move_read_pseudo_groups, from_mut_str.non_move_read_pseudo_groups);
}

TEST(GlobalAllocModelUnitTest, IncrementalBlockRecomputeAndScoreOnlyScratchMatchBaseline) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(o2_prof));

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kLreg;
  cfg.sideband.max_regno = 76;
  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.successors = {1};
  bb0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
  bb0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 72) (reg:SI 5 a1)))");
  bb0.AddPatternOnly("(set (reg:SI 74) (xor:SI (reg:SI 72) (reg:SI 73)))");
  bb0.SyncRtlInsnsFromInstructions();

  RtlBasicBlock bb1;
  bb1.id = 1;
  bb1.has_label = true;
  bb1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 74)))");
  bb1.AddPatternOnly("(use (reg/i:SI 2 v0))");
  bb1.SyncRtlInsnsFromInstructions();
  cfg.rpo_blocks = {bb0, bb1};

  ReconstructRtlLiveness(&cfg, o2_prof,
                         {.reload_completed = false,
                          .update_reg_notes = true,
                          .apply_post_sched_and_equiv_live_length = true,
                          .include_call_reg_notes = true});

  const MipsCfgRegAllocSummary base_sum = AnalyzeCfgForMipsRegAlloc(cfg, cfg, mips_cfg);
  ParsedGlobalAllocCfg inc_parsed =
      ParseCfgForGlobalAllocModel(cfg, cfg, mips_cfg, base_sum.scratch_hard_regs);

  // Positive 1: mutate block 0 in place and verify `RecomputeParsedGlobalAllocCfgBlock(0, ...)`
  // matches a fresh full `ParseCfgForGlobalAllocModel` and `BuildGlobalAllocModel`.
  const std::string mut_b0 = "(set (reg:SI 74) (plus:SI (reg:SI 72) (reg:SI 6 a2)))";
  auto mut_b0_pn = ParsePatternAndNotes(mut_b0);
  ASSERT_TRUE(mut_b0_pn.ok());
  cfg.rpo_blocks[0].instructions[2] = mut_b0;
  cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
  inc_parsed.blocks[0].out_insns[2] = *mut_b0_pn;
  inc_parsed.blocks[0].live_insns[2] = *mut_b0_pn;
  RecomputeParsedGlobalAllocCfgBlock(/*block_idx=*/0, mips_cfg, base_sum.scratch_hard_regs,
                                     &inc_parsed);

  const MipsCfgRegAllocSummary mut0_sum = AnalyzeCfgForMipsRegAlloc(cfg, cfg, mips_cfg);
  const ParsedGlobalAllocCfg full_mut0 =
      ParseCfgForGlobalAllocModel(cfg, cfg, mips_cfg, mut0_sum.scratch_hard_regs);
  EXPECT_EQ(inc_parsed.regs_ever_live, full_mut0.regs_ever_live);
  EXPECT_TRUE(inc_parsed.regs_ever_live.TestBit(6));
  EXPECT_EQ(inc_parsed.non_move_read_pseudo_groups, full_mut0.non_move_read_pseudo_groups);
  EXPECT_EQ(inc_parsed.non_move_read_pseudo_const_masks,
            full_mut0.non_move_read_pseudo_const_masks);
  EXPECT_EQ(inc_parsed.const_int_equiv_values, full_mut0.const_int_equiv_values);

  // Negative 1: mutate block 1 to read `$7 a3`; recomputing only block 0 must NOT
  // see `$7 a3`, whereas recomputing block 1 brings `inc_parsed` into exact parity.
  const std::string mut_b1 = "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 74) (reg:SI 7 a3)))";
  auto mut_b1_pn = ParsePatternAndNotes(mut_b1);
  ASSERT_TRUE(mut_b1_pn.ok());
  cfg.rpo_blocks[1].instructions[0] = mut_b1;
  cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();
  inc_parsed.blocks[1].out_insns[0] = *mut_b1_pn;
  inc_parsed.blocks[1].live_insns[0] = *mut_b1_pn;
  RecomputeParsedGlobalAllocCfgBlock(/*block_idx=*/0, mips_cfg, mut0_sum.scratch_hard_regs,
                                     &inc_parsed);
  EXPECT_FALSE(inc_parsed.regs_ever_live.TestBit(7));
  RecomputeParsedGlobalAllocCfgBlock(/*block_idx=*/1, mips_cfg, mut0_sum.scratch_hard_regs,
                                     &inc_parsed);
  const MipsCfgRegAllocSummary mut1_sum = AnalyzeCfgForMipsRegAlloc(cfg, cfg, mips_cfg);
  const ParsedGlobalAllocCfg full_mut1 =
      ParseCfgForGlobalAllocModel(cfg, cfg, mips_cfg, mut1_sum.scratch_hard_regs);
  EXPECT_TRUE(inc_parsed.regs_ever_live.TestBit(7));
  EXPECT_EQ(inc_parsed.regs_ever_live, full_mut1.regs_ever_live);
  EXPECT_EQ(inc_parsed.non_move_read_pseudo_groups, full_mut1.non_move_read_pseudo_groups);

  // Positive 2: `SimulateGlobalAllocScoreOnly` with a reused `GlobalAllocSimScratch`
  // must match `SimulateGlobalAlloc(..., scratch=nullptr)` across orders and reload modes.
  RtlControlFlowGraph greg_cfg = cfg;
  greg_cfg.sideband.reg_renumber = {{72, 4}, {73, 3}, {74, 2}};
  const GlobalAllocModel m_inc = BuildGlobalAllocModel(
      cfg, cfg, greg_cfg, mips_cfg, mut1_sum.pseudo_summaries, mut1_sum.pseudo_modes,
      mut1_sum.float_pseudo_reg_classes, mut1_sum.scratch_hard_regs, &inc_parsed);
  const GlobalAllocModel m_full = BuildGlobalAllocModel(
      cfg, cfg, greg_cfg, mips_cfg, mut1_sum.pseudo_summaries, mut1_sum.pseudo_modes,
      mut1_sum.float_pseudo_reg_classes, mut1_sum.scratch_hard_regs, /*parsed_cache=*/nullptr);
  ASSERT_EQ(m_inc.max_allocno, m_full.max_allocno);
  ASSERT_GT(m_inc.max_allocno, 1);

  std::vector<int> fwd = SortAllocnoOrder(m_inc);
  std::vector<int> rev(fwd.rbegin(), fwd.rend());
  GlobalAllocSimScratch scratch;
  for (bool sim_reload : {false, true}) {
    for (const std::vector<int>& order : {fwd, rev}) {
      const SimResult ref = SimulateGlobalAlloc(m_full, order, sim_reload, /*scratch=*/nullptr);
      const SimResult cached = SimulateGlobalAlloc(m_inc, order, sim_reload, &scratch);
      const std::pair<int, int> score_only =
          SimulateGlobalAllocScoreOnly(m_inc, order, &scratch, sim_reload);
      EXPECT_EQ(cached.allocno_hr, ref.allocno_hr);
      EXPECT_EQ(cached.primary_mismatches, ref.primary_mismatches);
      EXPECT_EQ(cached.secondary_mismatches, ref.secondary_mismatches);
      EXPECT_EQ(score_only, std::make_pair(ref.primary_mismatches, ref.secondary_mismatches));
    }
  }
}

TEST(GlobalAllocModelUnitTest,
     SimulateGlobalReloadCountsUnallocatedSpilledGprNeedPositiveAndNegative) {
  // Mirrors `reload1.c:550-573, 1169-1225, 1611-1895`: an unallocated spilled
  // non-FP GPR pseudo read in a non-move insn demands a `GR_REGS` reload reg
  // (`max_gr_need >= 1`), evicting the lowest-use occupied call-used GPR when
  // all call-used GPRs are busy; a small 16-bit `REG_EQUIV (const_int)` pseudo
  // or an already-allocated GPR pseudo does NOT demand a reload reg.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(o2_prof));

  enum class ReloadMode {
    kUnallocatedSpilledGpr,
    kSmallConstEquivPlus12,
    kConstEquivPlus40000,
    kConstEquivIor40000,
    kConstEquivMult12,
    kConstEquivStore12,
    kConstEquivStore0,
    kAllocatedGpr,
  };
  auto run_sim = [&](ReloadMode mode, bool count_unalloc_gpr) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    // Occupy all 25 allocatable GPRs (`2..25, 30`) with pseudos `72..96`,
    // giving `$3` (`r72`, NOT in `regs_ever_live` / `bad_spill_regs`) the
    // lowest ref count (`2`) so that when `max_gr_need >= 1`,
    // `SimulateGlobalReloadMdAndGrSpills` must spill `$3` (`best_gr`) and evict
    // `r72` (`hr == -1`), whereas with `max_gr_need == 0`, `r72` keeps `$3`.
    const std::vector<int> all_gprs = {3,  2,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14,
                                       15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 30};
    constexpr int kTestPseudo = 98;
    cfg.sideband.max_regno = 100;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    // Initialize `kTestPseudo` in B0 with `REG_EQUIV (const_int C)` or a MEM load.
    if (mode == ReloadMode::kSmallConstEquivPlus12 || mode == ReloadMode::kConstEquivMult12 ||
        mode == ReloadMode::kConstEquivStore12) {
      b0.AddPatternOnly(
          absl::StrCat("(set (reg:SI ", kTestPseudo,
                       ") (const_int 12)) (expr_list:REG_EQUIV (const_int 12) (nil))"));
    } else if (mode == ReloadMode::kConstEquivPlus40000 ||
               mode == ReloadMode::kConstEquivIor40000) {
      b0.AddPatternOnly(
          absl::StrCat("(set (reg:SI ", kTestPseudo,
                       ") (const_int 40000)) (expr_list:REG_EQUIV (const_int 40000) (nil))"));
    } else if (mode == ReloadMode::kConstEquivStore0) {
      b0.AddPatternOnly(absl::StrCat("(set (reg:SI ", kTestPseudo,
                                     ") (const_int 0)) (expr_list:REG_EQUIV (const_int 0) (nil))"));
    } else {
      b0.AddPatternOnly(absl::StrCat("(set (reg:SI ", kTestPseudo, ") (mem:SI (reg:SI 29 sp)))"));
    }
    for (size_t i = 0; i < all_gprs.size(); ++i) {
      const int p = 72 + static_cast<int>(i);
      b0.AddPatternOnly(absl::StrCat("(set (reg:SI ", p,
                                     ") (mem:SI (plus:SI (reg:SI 29 sp) (const_int ",
                                     4 * static_cast<int>(i + 1), "))))"));
      const int reps = (i == 0) ? 0 : 4;
      for (int r = 0; r < reps; ++r) {
        b0.AddPatternOnly(
            absl::StrCat("(set (reg:SI ", p, ") (plus:SI (reg:SI ", p, ") (const_int 1)))"));
      }
    }
    // Include an unused local `MD_REGS` pseudo (`r97 -> lo=65`, never read in
    // any non-move insn) so `has_any_md_activity == true` activates
    // `SimulateGlobalReloadMdAndGrSpills` while `r97` itself adds 0 to `max_gr_need`.
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 97) (mult:SI (reg:SI 74) (reg:SI 75))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 97) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    // Consuming instruction in B1 tests exact MIPS operand constraints
    // (`config/mips/mips.h:1507-1525`, `config/mips/mips.md`).
    if (mode == ReloadMode::kConstEquivIor40000) {
      b1.AddPatternOnly(
          absl::StrCat("(set (reg:SI 73) (ior:SI (reg:SI 73) (reg:SI ", kTestPseudo, ")))"));
    } else if (mode == ReloadMode::kConstEquivMult12) {
      b1.AddPatternOnly(absl::StrCat(
          "(parallel[ (set (reg:SI 73) (mult:SI (reg:SI 73) (reg:SI ", kTestPseudo,
          "))) (clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )"));
    } else if (mode == ReloadMode::kConstEquivStore12 || mode == ReloadMode::kConstEquivStore0) {
      b1.AddPatternOnly(absl::StrCat(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 240))) (reg:SI ", kTestPseudo, "))"));
    } else {
      b1.AddPatternOnly(
          absl::StrCat("(set (reg:SI 73) (plus:SI (reg:SI 73) (reg:SI ", kTestPseudo, ")))"));
    }
    for (size_t i = 0; i < all_gprs.size(); ++i) {
      const int p = 72 + static_cast<int>(i);
      b1.AddPatternOnly(absl::StrCat("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int ",
                                     128 + 4 * static_cast<int>(i), "))) (reg:SI ", p, "))"));
    }
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    // Mark `$31 ra` live (`bad_spill_regs`) so zero unused GPRs remain and
    // `SimulateGlobalReloadMdAndGrSpills` must spill `$3` (`r72`, lowest uses).
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};

    ReconstructRtlLiveness(&cfg, o2_prof,
                           {.reload_completed = false,
                            .update_reg_notes = true,
                            .apply_post_sched_and_equiv_live_length = true,
                            .include_call_reg_notes = true});

    for (size_t i = 0; i < all_gprs.size(); ++i) {
      cfg.sideband.reg_renumber[72 + static_cast<int>(i)] = all_gprs[i];
    }
    cfg.sideband.reg_renumber[97] = kLoRegnum;
    if (mode == ReloadMode::kAllocatedGpr) {
      cfg.sideband.reg_renumber[kTestPseudo] = 30;
    }
    // Leave `r72` unallocated in lreg so `SimulateGlobalAlloc` assigns `$3`,
    // then `SimulateGlobalReloadMdAndGrSpills` either spills `$3` (`-1`) or
    // leaves `r72` on `$3`.
    cfg.sideband.reg_renumber.erase(72);

    RtlControlFlowGraph greg_cfg = cfg;
    greg_cfg.sideband.reg_renumber.erase(97);
    greg_cfg.sideband.reg_renumber[72] = 3;

    const MipsCfgRegAllocSummary sum = AnalyzeCfgForMipsRegAlloc(cfg, cfg, mips_cfg);
    GlobalAllocModel m =
        BuildGlobalAllocModel(cfg, cfg, greg_cfg, mips_cfg, sum.pseudo_summaries, sum.pseudo_modes,
                              sum.float_pseudo_reg_classes, sum.scratch_hard_regs);
    m.count_unallocated_gpr_needs = count_unalloc_gpr;
    if (mode != ReloadMode::kAllocatedGpr) {
      const int atest = m.reg_allocno[kTestPseudo];
      if (atest >= 0) {
        for (int hr = 0; hr < kFirstPseudoRegister; ++hr) {
          m.base_hard_reg_conflicts[atest].SetBit(hr);
        }
      }
    }
    const SimResult sim =
        SimulateGlobalAlloc(m, SortAllocnoOrder(m), /*simulate_reload_spills=*/true);
    const int a72 = m.reg_allocno[72];
    EXPECT_GE(a72, 0);
    return (a72 >= 0) ? sim.allocno_hr[a72] : -2;
  };

  // Positive 1: unallocated spilled GPR `r98` forces `max_gr_need >= 1` when
  // `count_unallocated_gpr_needs` is enabled, spilling `$3` (`best_gr`, lowest
  // ref count not in `bad_spill_regs`) and evicting `r72` (`-1`).
  EXPECT_EQ(run_sim(ReloadMode::kUnallocatedSpilledGpr, /*count_unalloc_gpr=*/true), -1);

  // Positive 2 (`'I'` violation): `REG_EQUIV (const_int 40000)` exceeds signed
  // 16-bit `'I'` (`[-32768, 32767]`) in `plus:SI`, so it MUST still demand a
  // `GR_REGS` reload register and evict `r72` (`-1`).
  EXPECT_EQ(run_sim(ReloadMode::kConstEquivPlus40000, /*count_unalloc_gpr=*/true), -1);

  // Positive 3 (`"d"` only in `mult:SI`): `REG_EQUIV (const_int 12)` in
  // `mult:SI` MUST still demand a `GR_REGS` reload register (`-1`).
  EXPECT_EQ(run_sim(ReloadMode::kConstEquivMult12, /*count_unalloc_gpr=*/true), -1);

  // Positive 4 (`'J'` only in `MEM` store): `REG_EQUIV (const_int 12)` in a
  // `MEM` store MUST still demand a `GR_REGS` reload register (`-1`).
  EXPECT_EQ(run_sim(ReloadMode::kConstEquivStore12, /*count_unalloc_gpr=*/true), -1);

  // Negative 1: `REG_EQUIV (const_int 12)` satisfies `'I'` in `plus:SI`, so
  // `r72` keeps `$3`.
  EXPECT_EQ(run_sim(ReloadMode::kSmallConstEquivPlus12, /*count_unalloc_gpr=*/true), 3);

  // Negative 2: `REG_EQUIV (const_int 40000)` satisfies `'K'` (`[0, 65535]`) in
  // `ior:SI`, so `r72` keeps `$3`.
  EXPECT_EQ(run_sim(ReloadMode::kConstEquivIor40000, /*count_unalloc_gpr=*/true), 3);

  // Negative 3: `REG_EQUIV (const_int 0)` satisfies `'J'` (`0`) in a `MEM`
  // store, so `r72` keeps `$3`.
  EXPECT_EQ(run_sim(ReloadMode::kConstEquivStore0, /*count_unalloc_gpr=*/true), 3);

  // Negative 4: allocated GPR `r98` does NOT demand a reload GPR, so `r72`
  // keeps `$3`.
  EXPECT_EQ(run_sim(ReloadMode::kAllocatedGpr, /*count_unalloc_gpr=*/true), 3);

  // Negative 5: pre-reload `kGlobalAlloc` mode (`count_unallocated_gpr_needs = false`)
  // does NOT spill `$3` for unallocated GPR pseudos, so `r72` keeps `$3`.
  EXPECT_EQ(run_sim(ReloadMode::kUnallocatedSpilledGpr, /*count_unalloc_gpr=*/false), 3);
}

TEST(GlobalAllocModelUnitTest,
     ScratchClobberExclusionPreservesExplicitHardRegEverLivePositiveAndNegative) {
  // Mirrors `flow.c:2046, 2443, 2485` (`mark_set_1`, `mark_used_regs`) and
  // `local-alloc.c:1303-1363` (`scratch_list`): when a `PARALLEL` `movstrsi`
  // clobbers both `$3` (`v1`) and `$4` (`a0`) as `local_alloc`-assigned
  // `match_scratch` registers, `$3` (used nowhere else) must remain absent from
  // `regs_ever_live` / `bad_spill_regs` (negative), whereas `$4` (also read as
  // an explicit non-scratch hard register in another insn) must still be marked
  // in `regs_ever_live` and `bad_spill_regs` (positive).
  const CompilationProfile profile{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(profile));

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kLreg;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].instructions = {
      "(set (reg/i:SI 2 v0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
      "(set (reg:SI 72) (plus:SI (reg:SI 5 a1) (const_int 1)))",
      "(set (mem:SI (reg:SI 29 sp)) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))",
      "(parallel[ (set (mem:BLK (reg:SI 2 v0)) (mem:BLK (reg:SI 29 sp))) "
      "(clobber (reg:SI 3 v1)) (clobber (reg:SI 4 a0)) "
      "(use (const_int 8)) (use (const_int 4)) (use (const_int 0)) ] )",
      "(use (reg/i:SI 2 v0))",
  };
  cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
  cfg.sideband.max_regno = 73;
  ReconstructRtlLiveness(&cfg, profile, {.reload_completed = false, .update_reg_notes = true});

  const MipsCfgRegAllocSummary sum = AnalyzeCfgForMipsRegAlloc(cfg, cfg, mips_cfg);
  ASSERT_TRUE(sum.scratch_hard_regs.TestBit(3));
  ASSERT_TRUE(sum.scratch_hard_regs.TestBit(4));

  const ParsedGlobalAllocCfg parsed =
      ParseCfgForGlobalAllocModel(cfg, cfg, mips_cfg, sum.scratch_hard_regs);
  EXPECT_FALSE(parsed.regs_ever_live.TestBit(3));
  EXPECT_TRUE(parsed.regs_ever_live.TestBit(4));
  EXPECT_TRUE(parsed.regs_ever_live.TestBit(5));

  const RtlControlFlowGraph empty_greg;
  const GlobalAllocModel m =
      BuildGlobalAllocModel(cfg, cfg, empty_greg, mips_cfg, sum.pseudo_summaries, sum.pseudo_modes,
                            sum.float_pseudo_reg_classes, sum.scratch_hard_regs, &parsed);
  EXPECT_FALSE(m.bad_spill_regs.TestBit(3));
  EXPECT_TRUE(m.bad_spill_regs.TestBit(4));
}

TEST(GlobalAllocModelUnitTest, HasSurvivingLocalPreferencePositiveAndNegative) {
  // Mirrors `global.c:834-863` (`prune_preferences`) and `global.c:1545-1618`
  // (`set_preference`): `(set (reg local) (mem (reg global)))` records a raw
  // preference bit on `global`, which survives `prune_preferences` when
  // `global` dies at the load (positive), is pruned when `global` remains live
  // past the load and conflicts with `local`'s hard register (negative 1), and
  // is pruned when `global` crosses a call and `local` holds a call-used hard
  // register (negative 2).
  const CompilationProfile profile{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(profile));

  auto build_model = [&](bool keep_base_live, bool cross_call, int local_hr) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 73) (reg:SI 4 a0))",
    };
    if (cross_call) {
      cfg.rpo_blocks[0].instructions.push_back(
          "(call (mem:QI (symbol_ref:SI \"ext_fn\")) (const_int 16))");
    }
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].instructions = {
        keep_base_live
            ? "(set (reg:SI 72) (mem:SI (reg:SI 73)))"
            : "(set (reg:SI 72) (mem:SI (reg:SI 73))) (expr_list:REG_DEAD (reg:SI 73) (nil))",
        "(set (reg/i:SI 2 v0) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))",
    };
    if (keep_base_live) {
      cfg.rpo_blocks[1].instructions.push_back(
          "(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 73))) "
          "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    }
    cfg.rpo_blocks[1].instructions.push_back("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();

    cfg.sideband.max_regno = 74;
    cfg.sideband.reg_renumber[72] = local_hr;
    cfg.sideband.reg_n_refs[72] = 2;
    cfg.sideband.reg_n_refs[73] = keep_base_live ? 3 : 2;
    cfg.sideband.reg_live_length[72] = 1;
    cfg.sideband.reg_live_length[73] = 4;
    cfg.sideband.reg_n_calls_crossed[73] = cross_call ? 1 : 0;
    cfg.sideband.basic_block_live_at_start[1] = {73};

    const MipsCfgRegAllocSummary sum = AnalyzeCfgForMipsRegAlloc(cfg, cfg, mips_cfg);
    const RtlControlFlowGraph empty_greg;
    return BuildGlobalAllocModel(cfg, cfg, empty_greg, mips_cfg, sum.pseudo_summaries,
                                 sum.pseudo_modes, sum.float_pseudo_reg_classes,
                                 sum.scratch_hard_regs);
  };

  // Positive: dead base pointer in `(set local (mem global))` has no conflict
  // with `local` (`$16`), so bit 16 survives `prune_preferences`.
  {
    const GlobalAllocModel m = build_model(/*keep_base_live=*/false, /*cross_call=*/false, 16);
    const int a73 = m.reg_allocno[73];
    ASSERT_GE(a73, 0);
    EXPECT_TRUE(m.base_hard_reg_preferences[a73].TestBit(16));
    EXPECT_FALSE(m.base_hard_reg_conflicts[a73].TestBit(16));
    EXPECT_TRUE(HasSurvivingLocalPreference(m, a73, 72, 16));
  }

  // Negative 1: live base pointer in `(set local (mem global))` conflicts with
  // `local` (`$16`), so `prune_preferences` clears bit 16 despite raw
  // `set_preference` setting it.
  {
    const GlobalAllocModel m = build_model(/*keep_base_live=*/true, /*cross_call=*/false, 16);
    const int a73 = m.reg_allocno[73];
    ASSERT_GE(a73, 0);
    EXPECT_TRUE(m.base_hard_reg_preferences[a73].TestBit(16));
    EXPECT_TRUE(m.base_hard_reg_conflicts[a73].TestBit(16));
    EXPECT_FALSE(HasSurvivingLocalPreference(m, a73, 72, 16));
  }

  // Negative 2: global `r73` crosses a call and `local` holds call-used `$3`,
  // so `prune_preferences` clears bit 3 even without a hard-reg conflict.
  {
    const GlobalAllocModel m = build_model(/*keep_base_live=*/false, /*cross_call=*/true, 3);
    const int a73 = m.reg_allocno[73];
    ASSERT_GE(a73, 0);
    EXPECT_TRUE(m.base_hard_reg_preferences[a73].TestBit(3));
    EXPECT_FALSE(m.base_hard_reg_conflicts[a73].TestBit(3));
    EXPECT_FALSE(HasSurvivingLocalPreference(m, a73, 72, 3));
  }
}

}  // namespace
}  // namespace rom_nom_nom::lifter
