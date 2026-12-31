#include "lifter/rtl_liveness.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "core/compiler_flags.h"
#include "core/round_trip_test_cases.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/shared_corpus_trace_loader.h"
#include "gtest/gtest.h"
#include "lifter/reconstruct_hard_reg_liveness.h"

namespace rom_nom_nom::lifter {
namespace {

void StripAllLivenessAndSidebandStats(RtlControlFlowGraph* cfg, bool clear_call_fusage = false) {
  cfg->sideband.basic_block_live_at_start.clear();
  cfg->sideband.reg_n_refs.clear();
  cfg->sideband.reg_n_sets.clear();
  cfg->sideband.reg_n_deaths.clear();
  cfg->sideband.reg_live_length.clear();
  cfg->sideband.reg_n_calls_crossed.clear();
  for (RtlBasicBlock& blk : cfg->rpo_blocks) {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto pn = ParsePatternAndNotes(blk.instructions[i]);
      if (!pn.ok() || pn->pattern.op == RtlOp::kNote) {
        continue;
      }
      pn->reg_notes.erase(std::remove_if(pn->reg_notes.begin(), pn->reg_notes.end(),
                                         [](const RtlRegNote& n) {
                                           return n.kind == RtlMachineMode::kRegDead ||
                                                  n.kind == RtlMachineMode::kRegUnused;
                                         }),
                          pn->reg_notes.end());
      const bool is_call =
          (i < blk.rtl_insns.size() && blk.rtl_insns[i].has_explicit_call_fusage) ||
          pn->pattern.op == RtlOp::kCall ||
          (pn->pattern.IsSet() && pn->pattern.SetSrc().op == RtlOp::kCall) ||
          (pn->pattern.IsParallel() && !pn->pattern.children.empty() &&
           (pn->pattern.children[0].op == RtlOp::kCall ||
            (pn->pattern.children[0].IsSet() &&
             pn->pattern.children[0].SetSrc().op == RtlOp::kCall)));
      if (!is_call) {
        blk.instructions[i] = pn->ToGccPrintRtlString();
      }
    }
    blk.SyncRtlInsnsFromInstructions();
    if (clear_call_fusage) {
      for (RtlInsn& rinsn : blk.rtl_insns) {
        rinsn.has_explicit_call_fusage = false;
        rinsn.call_fusage.clear();
      }
    }
  }
}

TEST(RtlLivenessTest, SyntheticDiamondAndBackEdgeLoopSynthesizesFlowNotesAndLiveSets) {
  // B0 -> {B1, B2}; B1 -> B1 (loop), B2 (exit); B2 returns $2.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kFlow;
  cfg.rpo_blocks.resize(3);

  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].successors = {1, 2};
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 80) (reg:SI 4 a0))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 81) (reg:SI 5 a1))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 82) (const_int 99)) (expr_list:REG_EQUAL (const_int 99) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (le (reg:SI 81) (const_int 0)) (label_ref 2) (pc)))");

  cfg.rpo_blocks[1].id = 1;
  cfg.rpo_blocks[1].has_label = true;
  cfg.rpo_blocks[1].successors = {1, 2};
  cfg.rpo_blocks[1].AddPatternOnly("(note NOTE_INSN_LOOP_BEG)");
  cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 80) (plus:SI (reg:SI 80) (reg:SI 81)))");
  cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 81) (plus:SI (reg:SI 81) (const_int -1)))");
  cfg.rpo_blocks[1].AddPatternOnly(
      "(set (pc) (if_then_else (ne (reg:SI 81) (const_int 0)) (label_ref 1) (pc)))");
  cfg.rpo_blocks[1].AddPatternOnly("(note NOTE_INSN_LOOP_END)");

  cfg.rpo_blocks[2].id = 2;
  cfg.rpo_blocks[2].has_label = true;
  cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 80))");
  cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");

  CompilationProfile o2_profile{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  ReconstructRtlLiveness(&cfg, o2_profile, {.reload_completed = false, .update_reg_notes = true});

  EXPECT_EQ(cfg.sideband.max_regno, 83);
  // B0 live-in: incoming hard regs 4, 5 + exit-live sp(29), fp(30).
  EXPECT_TRUE(cfg.sideband.basic_block_live_at_start[0].contains(4));
  EXPECT_TRUE(cfg.sideband.basic_block_live_at_start[0].contains(5));
  EXPECT_FALSE(cfg.sideband.basic_block_live_at_start[0].contains(80));
  // B1 (loop header) live-in: pseudos 80 and 81.
  EXPECT_TRUE(cfg.sideband.basic_block_live_at_start[1].contains(80));
  EXPECT_TRUE(cfg.sideband.basic_block_live_at_start[1].contains(81));
  // B2 (exit) live-in: pseudo 80 only (81 is dead at exit).
  EXPECT_TRUE(cfg.sideband.basic_block_live_at_start[2].contains(80));
  EXPECT_FALSE(cfg.sideband.basic_block_live_at_start[2].contains(81));

  // Dead set of 82 in B0 gets `REG_UNUSED` prepended ahead of preserved `REG_EQUAL`!
  EXPECT_EQ(cfg.rpo_blocks[0].instructions[2],
            "(set (reg:SI 82) (const_int 99)) "
            "(expr_list:REG_UNUSED (reg:SI 82) (expr_list:REG_EQUAL (const_int 99) (nil)))");
  // Exit copy in B2 kills pseudo 80 via `REG_DEAD`.
  EXPECT_EQ(cfg.rpo_blocks[2].instructions[0],
            "(set (reg/i:SI 2 v0) (reg:SI 80)) (expr_list:REG_DEAD (reg:SI 80) (nil))");
  // Loop body refs for 80/81 are weighted by `loop_depth == 2`.
  EXPECT_GT(cfg.sideband.reg_n_refs[80], 3);
  EXPECT_EQ(cfg.sideband.reg_n_sets[80], 2);
}

TEST(RtlLivenessTest, MultiWordHardRegPairsAndPartialSubwordDeathsFollowTargetWidthFlags) {
  RtlControlFlowGraph base_cfg;
  base_cfg.pass = RtlPassKind::kGreg;
  base_cfg.rpo_blocks.resize(1);
  base_cfg.rpo_blocks[0].id = 0;
  // Define `DImode` in `$4` (`$4`+`$5` on `-mgp32`, single `$4` on `-mips3`), then read only `$4`!
  base_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DI 4 a0) (mem:DI (reg:SI 6 a2)))");
  base_cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
  base_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  // 1) 32-bit GPR mode (`-mips2`): `$5` is unused on insn 0 -> partial `REG_UNUSED (reg:SI 5 a1)`!
  RtlControlFlowGraph cfg32 = base_cfg;
  CompilationProfile p32{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  ReconstructRtlLiveness(&cfg32, p32, {.reload_completed = true, .update_reg_notes = true});
  EXPECT_TRUE(cfg32.sideband.basic_block_live_at_start[0].contains(6));
  EXPECT_EQ(cfg32.rpo_blocks[0].instructions[0],
            "(set (reg:DI 4 a0) (mem:DI (reg:SI 6 a2))) "
            "(expr_list:REG_DEAD (reg:SI 6 a2) (expr_list:REG_UNUSED (reg:SI 5 a1) (nil)))");

  // 2) 64-bit GPR mode (`-mips3`): `(reg:DI 4)` occupies 1 register (`nregs == 1`), so no partial
  // `REG_UNUSED` on `$5`!
  RtlControlFlowGraph cfg64 = base_cfg;
  CompilationProfile p64{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}};
  ReconstructRtlLiveness(&cfg64, p64, {.reload_completed = true, .update_reg_notes = true});
  EXPECT_EQ(cfg64.rpo_blocks[0].instructions[0],
            "(set (reg:DI 4 a0) (mem:DI (reg:SI 6 a2))) "
            "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
}

TEST(RtlLivenessTest,
     ReconstructsMissingInterBlockCallFusageAndTracksCallsCrossedWithoutCallNotes) {
  // B0 sets `$4`, branches to B1/B2; B1 sets `$5`; B2 sets `$5`; B3 calls `callee` without explicit
  // `call_fusage`, while pseudo `90` lives across the call!
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kFlow;
  cfg.rpo_blocks.resize(4);

  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].successors = {1, 2};
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 90) (reg:SI 6 a2))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 7 a3))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (eq (reg:SI 90) (const_int 0)) (label_ref 2) (pc)))");

  cfg.rpo_blocks[1].id = 1;
  cfg.rpo_blocks[1].successors = {3};
  cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 5 a1) (const_int 10))");
  cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref 3))");

  cfg.rpo_blocks[2].id = 2;
  cfg.rpo_blocks[2].has_label = true;
  cfg.rpo_blocks[2].successors = {3};
  cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 5 a1) (const_int 20))");

  cfg.rpo_blocks[3].id = 3;
  cfg.rpo_blocks[3].has_label = true;
  cfg.rpo_blocks[3].AddPatternOnly(
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16))) "
      "(clobber (reg:SI 31 ra)) ] )");
  cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 90)))");
  cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");

  ASSERT_FALSE(cfg.rpo_blocks[3].rtl_insns[0].has_explicit_call_fusage);

  CompilationProfile p{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  ReconstructRtlLiveness(&cfg, p, {.reload_completed = false, .update_reg_notes = true});

  // `call_fusage` was reconstructed on B3[0] for `$4` and `$5`, and `CALL_INSN` pattern string
  // never had `REG_NOTES` appended!
  EXPECT_TRUE(cfg.rpo_blocks[3].rtl_insns[0].has_explicit_call_fusage);
  EXPECT_EQ(cfg.rpo_blocks[3].rtl_insns[0].call_fusage.size(), 2u);
  EXPECT_EQ(cfg.rpo_blocks[3].instructions[0],
            "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
            "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
  // Both `$4` and `$5` are live at entry to B3, along with call-crossing pseudo `90`.
  EXPECT_TRUE(cfg.sideband.basic_block_live_at_start[3].contains(4));
  EXPECT_TRUE(cfg.sideband.basic_block_live_at_start[3].contains(5));
  EXPECT_TRUE(cfg.sideband.basic_block_live_at_start[3].contains(90));
  EXPECT_EQ(cfg.sideband.reg_n_calls_crossed[90], 1);
}

TEST(RtlLivenessTest, O0ProfileUsesStupidLifeAnalysisExplicitlyWithoutSynthesizingNotes) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kFlow;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 75) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"foo\"))) (const_int 16))) "
      "(clobber (reg:SI 31 ra)) ] )");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 75))) "
      "(expr_list:REG_DEAD (reg:SI 75) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  CompilationProfile o0_profile{.optimize_level = 0, .c_flags = {"-O0"}};
  ReconstructRtlLiveness(&cfg, o0_profile, {.reload_completed = false, .update_reg_notes = true});

  EXPECT_TRUE(cfg.sideband.basic_block_live_at_start.empty());
  EXPECT_TRUE(cfg.sideband.reg_n_sets.empty());
  EXPECT_TRUE(cfg.sideband.reg_live_length.empty());
  for (int r = 0; r < cfg.sideband.max_regno; ++r) {
    EXPECT_EQ(cfg.sideband.reg_n_deaths[r], 1);
  }
  EXPECT_EQ(cfg.sideband.reg_n_refs[75], 2);
  EXPECT_EQ(cfg.sideband.reg_n_calls_crossed[75], 1);
  EXPECT_EQ(cfg.rpo_blocks[0].instructions[0], "(set (reg:SI 75) (reg:SI 4 a0))");
  EXPECT_EQ(cfg.rpo_blocks[0].instructions[2],
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 75)))");
}

TEST(RtlLivenessTest, PostReloadStandaloneRegLibcallClobberPreservesCoalescedInputSubword) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  // Standalone `(clobber (reg:DI 2 v0))` tagged with `REG_LIBCALL` (`optabs.c:2488,2521`
  // `emit_no_conflict_block`) where `global_alloc` coalesced an incoming `SImode` input in `$3`
  // (`v1`) into the low subword of `(reg:DI 2 v0)`: `$3` remains live at block entry while `$2`
  // (written before any read) is not live at block entry.
  cfg.rpo_blocks[0].AddPatternOnly(
      "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (insn 2) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (const_int 0))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1)))");
  cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  CompilationProfile o2_profile{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  ReconstructRtlLiveness(&cfg, o2_profile, {.reload_completed = true, .update_reg_notes = false});

  EXPECT_FALSE(cfg.sideband.basic_block_live_at_start[0].contains(2));
  EXPECT_TRUE(cfg.sideband.basic_block_live_at_start[0].contains(3));
}

TEST(RtlLivenessTest, PostReloadSubregMultiwordHardRegOverwriteDoesNotReadOldSubword) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kSched2;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  // Post-reload `zero_extendsidi2` / `extendsidi2` (`expr.c:967-985`,
  // `optabs.c:2485-2525`) emit `REG_NO_CONFLICT` on `(subreg:SI (reg:DI 8 t0) 0)`
  // and `(subreg:SI (reg:DI 8 t0) 1)`, completely overwriting hard registers `$8`
  // and `$9` without reading their prior values.
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (subreg:SI (reg:DI 8 t0) 0) (const_int 0)) "
      "(expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (subreg:SI (reg:DI 8 t0) 1) (reg:SI 4 a0)) "
      "(expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (subreg:SI (reg:DI 8 t0) 1))");
  cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  CompilationProfile o2_profile{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  ReconstructRtlLiveness(&cfg, o2_profile, {.reload_completed = true, .update_reg_notes = false});

  EXPECT_TRUE(cfg.sideband.basic_block_live_at_start[0].contains(4));
  EXPECT_FALSE(cfg.sideband.basic_block_live_at_start[0].contains(8));
  EXPECT_FALSE(cfg.sideband.basic_block_live_at_start[0].contains(9));
}

class RtlLivenessRoundTripTest : public ::testing::TestWithParam<RoundTripTestCase> {
 protected:
  static void SetUpTestSuite() {
    ctx = new gcc_harness::GccContext();
    hooks = new gcc_harness::FunctionHooks(ctx);
  }

  static void TearDownTestSuite() {
    delete hooks;
    delete ctx;
  }

  static gcc_harness::GccContext* ctx;
  static gcc_harness::FunctionHooks* hooks;
};

gcc_harness::GccContext* RtlLivenessRoundTripTest::ctx = nullptr;
gcc_harness::FunctionHooks* RtlLivenessRoundTripTest::hooks = nullptr;

TEST_P(RtlLivenessRoundTripTest, RoundTrip4172Cases) {
  const RoundTripTestCase& tc = GetParam();
  const absl::StatusOr<const gcc_harness::FunctionCompilationTrace*> cached_trace =
      gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
  ASSERT_TRUE(cached_trace.ok()) << tc.test_name << ": " << cached_trace.status();
  const gcc_harness::FunctionCompilationTrace& trace = **cached_trace;
  const CompilationProfile& profile = trace.stage0_input.profile;

  ctx->BeginFunction("harness_func");
  hooks->ApplyCompilationProfile(profile);
  regclass_init();

  // 1. Pre-reload `.05.flow` exact comparison (notes + live sets + flow stats).
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kFlow)) << tc.test_name;
  const RtlControlFlowGraph& expected_flow = trace.pass_snapshots.at(RtlPassKind::kFlow);
  RtlControlFlowGraph rebuilt_flow = expected_flow;
  StripAllLivenessAndSidebandStats(&rebuilt_flow);

  ReconstructRtlLiveness(&rebuilt_flow, profile,
                         {.reload_completed = false, .update_reg_notes = true});

  const RtlCfgPassComparison cmp_flow = rebuilt_flow.CompareAgainst(expected_flow);
  EXPECT_TRUE(cmp_flow.MatchesExactly())
      << "Flow RTL mismatch on " << tc.test_name << ": " << cmp_flow.mismatch_detail;
  if (profile.optimize_level == 0) {
    EXPECT_TRUE(rebuilt_flow.sideband.basic_block_live_at_start.empty()) << tc.test_name;
    EXPECT_EQ(rebuilt_flow.sideband.reg_n_refs, expected_flow.sideband.reg_n_refs)
        << "Flow reg_n_refs mismatch on " << tc.test_name;
    EXPECT_EQ(rebuilt_flow.sideband.reg_n_sets, expected_flow.sideband.reg_n_sets)
        << "Flow reg_n_sets mismatch on " << tc.test_name;
    EXPECT_EQ(rebuilt_flow.sideband.reg_n_deaths, expected_flow.sideband.reg_n_deaths)
        << "Flow reg_n_deaths mismatch on " << tc.test_name;
    EXPECT_EQ(rebuilt_flow.sideband.reg_live_length, expected_flow.sideband.reg_live_length)
        << "Flow reg_live_length mismatch on " << tc.test_name;
    EXPECT_EQ(rebuilt_flow.sideband.reg_n_calls_crossed, expected_flow.sideband.reg_n_calls_crossed)
        << "Flow reg_n_calls_crossed mismatch on " << tc.test_name;
  } else {
    // Materialize `rebuilt_flow` (already in canonical RPO block order) and run
    // GCC's real `flow_analysis` so `basic_block_live_at_start` and all flow
    // stats (`reg_n_refs`, `reg_n_sets`, `reg_n_deaths`, `reg_live_length`,
    // `reg_n_calls_crossed`) match verbatim GCC `flow.c:1021-1034` (including
    // `EXIT_IGNORE_STACK` / `FRAME_POINTER_REQUIRED`).
    gcc_harness::Rtx flow_head = ctx->MaterializeFromCfg(rebuilt_flow);
    hooks->RunFlowAnalysis(flow_head, 0);
    const RtlControlFlowGraph gcc_rpo_flow = ctx->DematerializeToCfg(flow_head, RtlPassKind::kFlow);
    EXPECT_EQ(rebuilt_flow.sideband.basic_block_live_at_start,
              gcc_rpo_flow.sideband.basic_block_live_at_start)
        << "Flow live_at_start mismatch on " << tc.test_name;
    EXPECT_EQ(rebuilt_flow.sideband.reg_n_refs, gcc_rpo_flow.sideband.reg_n_refs)
        << "Flow reg_n_refs mismatch on " << tc.test_name;
    EXPECT_EQ(rebuilt_flow.sideband.reg_n_sets, gcc_rpo_flow.sideband.reg_n_sets)
        << "Flow reg_n_sets mismatch on " << tc.test_name;
    EXPECT_EQ(rebuilt_flow.sideband.reg_n_deaths, gcc_rpo_flow.sideband.reg_n_deaths)
        << "Flow reg_n_deaths mismatch on " << tc.test_name;
    EXPECT_EQ(rebuilt_flow.sideband.reg_live_length, gcc_rpo_flow.sideband.reg_live_length)
        << "Flow reg_live_length mismatch on " << tc.test_name;
    EXPECT_EQ(rebuilt_flow.sideband.reg_n_calls_crossed, gcc_rpo_flow.sideband.reg_n_calls_crossed)
        << "Flow reg_n_calls_crossed mismatch on " << tc.test_name;
  }

  // 2. Post-reload `.10.sched2` liveness preservation & reconstruction with
  // `update_reg_notes = false`.
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kSched2)) << tc.test_name;
  const RtlControlFlowGraph& expected_sched2 = trace.pass_snapshots.at(RtlPassKind::kSched2);
  RtlControlFlowGraph rebuilt_sched2 = expected_sched2;
  rebuilt_sched2.sideband.basic_block_live_at_start.clear();
  rebuilt_sched2.sideband.reg_n_refs.clear();
  rebuilt_sched2.sideband.reg_n_sets.clear();
  rebuilt_sched2.sideband.reg_n_deaths.clear();
  rebuilt_sched2.sideband.reg_live_length.clear();
  rebuilt_sched2.sideband.reg_n_calls_crossed.clear();
  ReconstructRtlLiveness(&rebuilt_sched2, profile,
                         {.reload_completed = true, .update_reg_notes = false});
  const RtlCfgPassComparison cmp_sched2 = rebuilt_sched2.CompareAgainst(expected_sched2);
  EXPECT_TRUE(cmp_sched2.MatchesExactly())
      << "Sched2 insn mismatch on " << tc.test_name << ": " << cmp_sched2.mismatch_detail;
  if (profile.optimize_level == 0) {
    EXPECT_TRUE(rebuilt_sched2.sideband.basic_block_live_at_start.empty()) << tc.test_name;
  } else {
    RtlControlFlowGraph ref_sched2 = expected_sched2;
    ref_sched2.sideband.basic_block_live_at_start = {{0, {}}};
    RecomputePostReloadLiveAtStart(&ref_sched2, profile);
    EXPECT_EQ(rebuilt_sched2.sideband.basic_block_live_at_start,
              ref_sched2.sideband.basic_block_live_at_start)
        << "Sched2 live_at_start mismatch on " << tc.test_name;
  }

  // Also verify that stripping `call_fusage` and running `ReconstructRtlLiveness`
  // populates explicit `call_fusage` on every `CALL_INSN` without mutating any
  // body instruction or `REG_NOTES`.
  RtlControlFlowGraph stripped_fusage_sched2 = expected_sched2;
  for (RtlBasicBlock& blk : stripped_fusage_sched2.rpo_blocks) {
    for (RtlInsn& rinsn : blk.rtl_insns) {
      rinsn.has_explicit_call_fusage = false;
      rinsn.call_fusage.clear();
    }
  }
  ReconstructRtlLiveness(&stripped_fusage_sched2, profile,
                         {.reload_completed = true, .update_reg_notes = false});
  for (size_t b = 0; b < stripped_fusage_sched2.rpo_blocks.size(); ++b) {
    EXPECT_EQ(stripped_fusage_sched2.rpo_blocks[b].instructions,
              expected_sched2.rpo_blocks[b].instructions)
        << tc.test_name << " block " << b;
    for (size_t i = 0; i < stripped_fusage_sched2.rpo_blocks[b].rtl_insns.size(); ++i) {
      if (expected_sched2.rpo_blocks[b].rtl_insns[i].has_explicit_call_fusage) {
        EXPECT_TRUE(stripped_fusage_sched2.rpo_blocks[b].rtl_insns[i].has_explicit_call_fusage)
            << tc.test_name << " block " << b << " insn " << i;
      }
    }
  }
}

INSTANTIATE_TEST_SUITE_P(SharedRoundTripSuite, RtlLivenessRoundTripTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

TEST(RtlLivenessTest, PreReloadVsPostReloadHardSubregAndAsmOperandsVectorOrder) {
  CompilationProfile profile;
  profile.optimize_level = 2;
  profile.c_flags = {"-O2", "-mips2"};

  // 1. `(subreg:SI (reg:DI 4 a0) 1)` read:
  // Both pre-reload (`reload_completed == false`) and post-reload (`reload_completed == true`),
  // `flow.c:2387-2406` (`mark_used_regs`, `case SUBREG:` -> `x = SUBREG_REG (x)`) and
  // `sched.c:2937-2942` (`attach_deaths`, `case SUBREG:` -> `attach_deaths (XEXP (x, 0), ...)`)
  // unwrap `SUBREG` directly to `(reg:DI 4)` and mark BOTH `$4` and `$5` live at block entry
  // (while `$30` is exit-fixed only pre-reload when `frame_pointer_needed == false`).
  RtlControlFlowGraph subreg_use_cfg;
  subreg_use_cfg.pass = RtlPassKind::kFlow;
  RtlBasicBlock b0;
  b0.id = 0;
  b0.instructions = {
      "(set (reg:SI 2 v0) (subreg:SI (reg:DI 4 a0) 1))",
      "(use (reg/i:SI 2 v0))",
  };
  b0.SyncRtlInsnsFromInstructions();
  subreg_use_cfg.rpo_blocks = {b0};

  RtlControlFlowGraph pre_subreg = subreg_use_cfg;
  ReconstructRtlLiveness(&pre_subreg, profile,
                         {.reload_completed = false, .update_reg_notes = true});
  ASSERT_TRUE(pre_subreg.sideband.basic_block_live_at_start.contains(0));
  EXPECT_TRUE(pre_subreg.sideband.basic_block_live_at_start[0].contains(4));
  EXPECT_TRUE(pre_subreg.sideband.basic_block_live_at_start[0].contains(5));
  EXPECT_TRUE(pre_subreg.sideband.basic_block_live_at_start[0].contains(30));

  RtlControlFlowGraph post_subreg = subreg_use_cfg;
  post_subreg.pass = RtlPassKind::kSched2;
  ReconstructRtlLiveness(&post_subreg, profile,
                         {.reload_completed = true, .update_reg_notes = true});
  ASSERT_TRUE(post_subreg.sideband.basic_block_live_at_start.contains(0));
  EXPECT_TRUE(post_subreg.sideband.basic_block_live_at_start[0].contains(4));
  EXPECT_TRUE(post_subreg.sideband.basic_block_live_at_start[0].contains(5));
  EXPECT_FALSE(post_subreg.sideband.basic_block_live_at_start[0].contains(30));

  // 2. Post-reload `(strict_low_part (subreg:SI (reg:DI 4 a0) 1))` destination:
  // `MarkSet1` must capture `SImode` from the `subreg:SI` (not `VOIDmode` from `strict_low_part`),
  // killing `$5` (`4 + 1` with 1-reg `SImode` span) while `$4` remains live from `strict_low_part`.
  RtlControlFlowGraph strict_low_cfg;
  strict_low_cfg.pass = RtlPassKind::kSched2;
  RtlBasicBlock sb0;
  sb0.id = 0;
  sb0.instructions = {
      "(set (strict_low_part (subreg:SI (reg:DI 4 a0) 1)) (reg:SI 6 a2))",
      "(set (reg/i:SI 2 v0) (reg:SI 5 a1))",
      "(use (reg/i:SI 2 v0))",
  };
  sb0.SyncRtlInsnsFromInstructions();
  strict_low_cfg.rpo_blocks = {sb0};
  ReconstructRtlLiveness(&strict_low_cfg, profile,
                         {.reload_completed = true, .update_reg_notes = true});
  ASSERT_TRUE(strict_low_cfg.sideband.basic_block_live_at_start.contains(0));
  EXPECT_TRUE(strict_low_cfg.sideband.basic_block_live_at_start[0].contains(6));
  auto parsed_slp = ParsePatternAndNotes(strict_low_cfg.rpo_blocks[0].instructions[0]);
  ASSERT_TRUE(parsed_slp.ok());
  for (const RtlRegNote& note : parsed_slp->reg_notes) {
    EXPECT_NE(note.kind, RtlMachineMode::kRegUnused);
  }

  // 3. `asm_operands` vector traversal order (`flow.c:2668-2673` scans `'E'` vectors forward
  // from `j = 0` (`73`) to `j = len - 1` (`74`), prepending each `REG_DEAD` note onto `REG_NOTES`
  // so `74` ends up at `reg_notes[0]` and `73` at `reg_notes[1]`, matching GCC's `flow_analysis`):
  RtlControlFlowGraph asm_cfg;
  asm_cfg.pass = RtlPassKind::kFlow;
  RtlBasicBlock ab0;
  ab0.id = 0;
  ab0.instructions = {
      "(set (reg:SI 72) (asm_operands:SI (\"addu %0,%1,%2\") (\"=r\") 0[ (reg:SI 73) "
      "(reg:SI 74) ] [ (asm_input:SI (\"r\")) (asm_input:SI (\"r\")) ] (\"t.c\") 1))",
      "(set (reg/i:SI 2 v0) (reg:SI 72))",
      "(use (reg/i:SI 2 v0))",
  };
  ab0.SyncRtlInsnsFromInstructions();
  asm_cfg.rpo_blocks = {ab0};

  gcc_harness::GccContext ctx;
  gcc_harness::FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(profile);
  ctx.BeginFunction("asm_vec_test");
  gcc_harness::Rtx asm_head = ctx.MaterializeFromCfg(asm_cfg);
  hooks.RunFlowAnalysis(asm_head, 0);
  const RtlControlFlowGraph gcc_asm_cfg = ctx.DematerializeToCfg(asm_head, RtlPassKind::kFlow);
  auto parsed_gcc_asm = ParsePatternAndNotes(gcc_asm_cfg.rpo_blocks[0].instructions[0]);
  ASSERT_TRUE(parsed_gcc_asm.ok());

  ReconstructRtlLiveness(&asm_cfg, profile, {.reload_completed = false, .update_reg_notes = true});
  auto parsed_asm = ParsePatternAndNotes(asm_cfg.rpo_blocks[0].instructions[0]);
  ASSERT_TRUE(parsed_asm.ok());
  ASSERT_EQ(parsed_asm->reg_notes.size(), 2u);
  EXPECT_EQ(parsed_asm->reg_notes[0].kind, RtlMachineMode::kRegDead);
  EXPECT_EQ(parsed_asm->reg_notes[0].datum.RegNo(), 74);
  EXPECT_EQ(parsed_asm->reg_notes[1].kind, RtlMachineMode::kRegDead);
  EXPECT_EQ(parsed_asm->reg_notes[1].datum.RegNo(), 73);
  EXPECT_EQ(parsed_asm->reg_notes, parsed_gcc_asm->reg_notes);
  EXPECT_EQ(asm_cfg.sideband.basic_block_live_at_start,
            gcc_asm_cfg.sideband.basic_block_live_at_start);
}

TEST(RtlLivenessTest, PreservePhantomPseudosOptionControlsZeroOccurrenceCombineTemporaries) {
  const CompilationProfile o2_profile{.optimize_level = 2, .c_flags = {}};
  RtlControlFlowGraph base;
  base.pass = RtlPassKind::kLreg;
  RtlBasicBlock b0;
  b0.id = 0;
  b0.instructions = {
      "(set (reg/i:SI 2 v0) (reg:SI 4 a0))",
      "(use (reg/i:SI 2 v0))",
  };
  b0.SyncRtlInsnsFromInstructions();
  base.rpo_blocks = {b0};
  base.sideband.max_regno = 76;
  base.sideband.reg_n_refs[75] = 2;
  base.sideband.reg_n_deaths[75] = 1;
  base.sideband.reg_live_length[75] = 2;

  RtlControlFlowGraph flow_cfg = base;
  ReconstructRtlLiveness(
      &flow_cfg, o2_profile,
      {.reload_completed = false, .update_reg_notes = true, .preserve_phantom_pseudos = false});
  EXPECT_FALSE(flow_cfg.sideband.reg_n_refs.contains(75));
  EXPECT_FALSE(flow_cfg.sideband.reg_n_deaths.contains(75));
  EXPECT_FALSE(flow_cfg.sideband.reg_live_length.contains(75));

  RtlControlFlowGraph post_combine_cfg = base;
  ReconstructRtlLiveness(
      &post_combine_cfg, o2_profile,
      {.reload_completed = false, .update_reg_notes = true, .preserve_phantom_pseudos = true});
  EXPECT_EQ(post_combine_cfg.sideband.reg_n_refs[75], 2);
  EXPECT_EQ(post_combine_cfg.sideband.reg_n_deaths[75], 1);
  EXPECT_EQ(post_combine_cfg.sideband.reg_live_length[75], 2);
  EXPECT_FALSE(post_combine_cfg.sideband.reg_n_sets.contains(75));
  EXPECT_FALSE(post_combine_cfg.sideband.reg_renumber.contains(75));
  EXPECT_GE(post_combine_cfg.sideband.max_regno, 76);

  const CompilationProfile o0_profile{.optimize_level = 0, .c_flags = {"-O0"}};
  RtlControlFlowGraph o0_phantom_cfg = base;
  ReconstructRtlLiveness(
      &o0_phantom_cfg, o0_profile,
      {.reload_completed = false, .update_reg_notes = false, .preserve_phantom_pseudos = true});
  EXPECT_EQ(o0_phantom_cfg.sideband.reg_n_refs[75], 2);
  EXPECT_EQ(o0_phantom_cfg.sideband.reg_n_deaths[75], 1);
  EXPECT_EQ(o0_phantom_cfg.sideband.reg_live_length[75], 2);
  EXPECT_FALSE(o0_phantom_cfg.sideband.reg_n_sets.contains(75));
  EXPECT_GE(o0_phantom_cfg.sideband.max_regno, 76);
}

TEST(RtlLivenessTest, CanonicalizeLivenessNoteOrderDistinguishesSchedAndFlowOrders) {
  // For a store `(set (mem:SI (reg:SI 72)) (reg:SI 73))`:
  // - `sched.c:2978-2985` (`attach_deaths_insn`) visits `SET_SRC` (`73`) first, then `SET_DEST`
  //   (`(mem (reg 72))` -> `72`), prepending each `REG_DEAD` note so `72` ends up before `73`.
  // - `flow.c:2491-2497` (`mark_used_regs`) visits `MEM` destination address (`72`) first, then
  //   `SET_SRC` (`73`), prepending each `REG_DEAD` note so `73` ends up before `72`.
  auto store_or = ParsePatternAndNotes(
      "(set (mem:SI (reg:SI 72)) (reg:SI 73)) "
      "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 72) (nil)))");
  ASSERT_TRUE(store_or.ok());
  RtlPatternAndNotes store = *store_or;

  EXPECT_TRUE(CanonicalizeInsnLivenessNoteOrder(&store, /*sched_note_order=*/true));
  ASSERT_EQ(store.reg_notes.size(), 2u);
  EXPECT_EQ(store.reg_notes[0].datum.RegNo(), 72);
  EXPECT_EQ(store.reg_notes[1].datum.RegNo(), 73);
  // Idempotent when already in `sched` order.
  EXPECT_FALSE(CanonicalizeInsnLivenessNoteOrder(&store, /*sched_note_order=*/true));

  // Converting back to `flow.c` order places `73` ahead of `72`.
  EXPECT_TRUE(CanonicalizeInsnLivenessNoteOrder(&store, /*sched_note_order=*/false));
  ASSERT_EQ(store.reg_notes.size(), 2u);
  EXPECT_EQ(store.reg_notes[0].datum.RegNo(), 73);
  EXPECT_EQ(store.reg_notes[1].datum.RegNo(), 72);

  // `PARALLEL` traversal (`sched.c:2990` walks elements in reverse while `flow.c:2668` walks `'E'`
  // vectors forward) AND preservation of `REG_UNUSED` order (`sched.c:3573`) + trailing
  // `REG_EQUAL`.
  auto par_or = ParsePatternAndNotes(
      "(parallel[ (set (reg:SI 74) (plus:SI (reg:SI 72) (const_int 1))) "
      "(set (reg:SI 75) (reg:SI 73)) ] ) "
      "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 72) "
      "(expr_list:REG_UNUSED (reg:SI 75) (expr_list:REG_EQUAL (const_int 9) (nil)))))");
  ASSERT_TRUE(par_or.ok());
  RtlPatternAndNotes par = *par_or;

  // `sched.c` visits elem 1 (`73`) then elem 0 (`72`), prepending so `72` is first, then `73`,
  // while keeping `REG_UNUSED (75)` and trailing `REG_EQUAL (9)` in place.
  EXPECT_TRUE(CanonicalizeInsnLivenessNoteOrder(&par, /*sched_note_order=*/true));
  ASSERT_EQ(par.reg_notes.size(), 4u);
  EXPECT_EQ(par.reg_notes[0].kind, RtlMachineMode::kRegDead);
  EXPECT_EQ(par.reg_notes[0].datum.RegNo(), 72);
  EXPECT_EQ(par.reg_notes[1].kind, RtlMachineMode::kRegDead);
  EXPECT_EQ(par.reg_notes[1].datum.RegNo(), 73);
  EXPECT_EQ(par.reg_notes[2].kind, RtlMachineMode::kRegUnused);
  EXPECT_EQ(par.reg_notes[2].datum.RegNo(), 75);
  EXPECT_EQ(par.reg_notes[3].kind, RtlMachineMode::kRegEqual);

  // CFG-level helper updates all blocks and preserves explicit `call_fusage`.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kSched;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (reg:SI 72)) (reg:SI 73)) "
      "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 73) (nil)))");
  CanonicalizeCfgLivenessNoteOrder(&cfg, /*sched_note_order=*/false);
  auto re_parsed = ParsePatternAndNotes(cfg.rpo_blocks[0].instructions[0]);
  ASSERT_TRUE(re_parsed.ok());
  ASSERT_EQ(re_parsed->reg_notes.size(), 2u);
  EXPECT_EQ(re_parsed->reg_notes[0].datum.RegNo(), 73);
  EXPECT_EQ(re_parsed->reg_notes[1].datum.RegNo(), 72);
}

TEST(RtlLivenessTest, PostReloadSingleWordSubregPreservesInnerModeInRegDead) {
  // Mirrors `flow.c:2387-2406` (`mark_used_regs`, `case SUBREG:`) &
  // `sched.c:2937-2942` (`attach_deaths`, `case SUBREG:`): both a single-word
  // narrowing `(subreg:QI (reg:SI 3 v1) 0)` and a multi-word slice
  // `(subreg:SI (reg:DI 6 a2) 1)` unwrap `SUBREG` to `SUBREG_REG(x)` and attach
  // `(REG_DEAD (reg:SI 3 v1))` and `(REG_DEAD (reg:DI 6 a2))` respectively
  // when all words of the inner register die (and emit no premature `REG_DEAD`
  // on word 0 when word 1 is still read downstream).
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 4 a0) (const_int 1)))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (mem:QI (reg:SI 29 sp)) (subreg:QI (reg:SI 3 v1) 0))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (subreg:SI (reg:DI 6 a2) 0))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 29 sp)) (subreg:SI (reg:DI 6 a2) 1))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
  cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  ReconstructRtlLiveness(&cfg, prof, {.reload_completed = true, .update_reg_notes = true});

  auto sb_parsed = ParsePatternAndNotes(cfg.rpo_blocks[0].instructions[1]);
  ASSERT_TRUE(sb_parsed.ok());
  bool saw_si_v1_dead = false;
  for (const RtlRegNote& n : sb_parsed->reg_notes) {
    if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() && n.datum.RegNo() == 3) {
      EXPECT_EQ(n.datum.mode, RtlMachineMode::kSi) << cfg.rpo_blocks[0].instructions[1];
      saw_si_v1_dead = true;
    }
  }
  EXPECT_TRUE(saw_si_v1_dead) << cfg.rpo_blocks[0].instructions[1];

  // Negative check: word-0 subreg read does NOT emit premature `(REG_DEAD (reg:SI 6 a2))`
  // while word-1 subreg read still uses `(reg:DI 6 a2)` at the next insn.
  auto sw0_parsed = ParsePatternAndNotes(cfg.rpo_blocks[0].instructions[2]);
  ASSERT_TRUE(sw0_parsed.ok());
  for (const RtlRegNote& n : sw0_parsed->reg_notes) {
    EXPECT_NE(n.kind, RtlMachineMode::kRegDead) << cfg.rpo_blocks[0].instructions[2];
  }

  // Positive check: final word-1 subreg read emits full `(REG_DEAD (reg:DI 6 a2))`.
  auto sw1_parsed = ParsePatternAndNotes(cfg.rpo_blocks[0].instructions[3]);
  ASSERT_TRUE(sw1_parsed.ok());
  bool saw_di_a2_dead = false;
  for (const RtlRegNote& n : sw1_parsed->reg_notes) {
    if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg() && n.datum.RegNo() == 6) {
      EXPECT_EQ(n.datum.mode, RtlMachineMode::kDi) << cfg.rpo_blocks[0].instructions[3];
      saw_di_a2_dead = true;
    }
  }
  EXPECT_TRUE(saw_di_a2_dead) << cfg.rpo_blocks[0].instructions[3];
}

TEST(RtlLivenessTest, PostReloadNarrowedSubregReadDoesNotEmitSpuriousSiblingWordRegDead) {
  // Post-reload `MarkSet1` narrows `(set (subreg:SI (reg:DI 8 t0) 1) ...)` to
  // kill only word 1 (`$9 t1`), leaving `$8 t0` live and `$9 t1` dead going
  // backward into the preceding word-0 RMW `(ior:SI (subreg:SI (reg:DI 8 t0) 0) ...)`.
  // `MarkUsedRegs` must NOT emit a spurious `(REG_DEAD (reg:SI 9 t1))` for the
  // unread sibling word `$9 t1` on the word-0 `ior:SI` insn.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kSched2;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].AddPatternOnly("(clobber (reg:DI 8 t0)) (insn_list:REG_LIBCALL (nil))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (subreg:SI (reg:DI 8 t0) 0) (ashift:SI (subreg:SI (reg:DI 18 s2) 0) (const_int 13)))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 2 v0) (lshiftrt:SI (subreg:SI (reg:DI 18 s2) 1) (const_int 19)))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (subreg:SI (reg:DI 8 t0) 0) (ior:SI (subreg:SI (reg:DI 8 t0) 0) (reg:SI 2 v0)))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (subreg:SI (reg:DI 8 t0) 1) (ashift:SI (subreg:SI (reg:DI 18 s2) 1) (const_int 13)))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 8 t0))");
  cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:DI 2 v0))");

  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  ReconstructRtlLiveness(&cfg, prof, {.reload_completed = true, .update_reg_notes = true});

  auto ior_parsed = ParsePatternAndNotes(cfg.rpo_blocks[0].instructions[3]);
  ASSERT_TRUE(ior_parsed.ok());
  bool saw_v0_dead = false;
  bool saw_t1_dead = false;
  for (const RtlRegNote& n : ior_parsed->reg_notes) {
    if (n.kind == RtlMachineMode::kRegDead && n.datum.IsHardReg()) {
      if (n.datum.RegNo() == 2) {
        saw_v0_dead = true;
      }
      if (n.datum.RegNo() == 9) {
        saw_t1_dead = true;
      }
    }
  }
  EXPECT_TRUE(saw_v0_dead) << cfg.rpo_blocks[0].instructions[3];
  EXPECT_FALSE(saw_t1_dead) << cfg.rpo_blocks[0].instructions[3];
}

TEST(RtlLivenessTest, PreservePhantomPseudosRetainsNegativeLiveLengthAndSkipsZero) {
  // Mirrors `global.c:388` (`reg_live_length[i] != -1`): phantom pseudos
  // marked with `reg_live_length == -1` must keep `-1` across
  // `ReconstructRtlLiveness(..., .preserve_phantom_pseudos = true)` so
  // `global_alloc` skips them, whereas `reg_live_length == 0` is omitted.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kLreg;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
  cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  cfg.sideband.max_regno = 77;
  cfg.sideband.reg_n_refs[75] = 2;
  cfg.sideband.reg_n_deaths[75] = 0;
  cfg.sideband.reg_live_length[75] = -1;
  cfg.sideband.reg_n_refs[76] = 2;
  cfg.sideband.reg_live_length[76] = 0;

  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  ReconstructRtlLiveness(
      &cfg, prof,
      {.reload_completed = false, .update_reg_notes = false, .preserve_phantom_pseudos = true});
  ASSERT_TRUE(cfg.sideband.reg_live_length.contains(75));
  EXPECT_EQ(cfg.sideband.reg_live_length.at(75), -1);
  EXPECT_FALSE(cfg.sideband.reg_live_length.contains(76));
}

TEST(RtlLivenessTest, PostReloadLibcallClobberSuppressesPartialRegUnused) {
  // Mirrors `flow.c:2530` (`mark_set_1`): at `reload_completed`, a standalone
  // `REG_LIBCALL` `(clobber (reg:DI 2 v0))` marker must NOT receive a partial
  // `(REG_UNUSED (reg:SI 3 v1))` note when only word 2 is read later, whereas a
  // normal non-libcall `(clobber (reg:DI 2 v0))` keeps standard `REG_UNUSED`.
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto run_case = [&](bool has_libcall_note) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        has_libcall_note ? "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))"
                         : "(clobber (reg:DI 2 v0))",
        "(set (reg:SI 2 v0) (const_int 0))",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0)))",
        "(use (reg/i:SI 2 v0))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    ReconstructRtlLiveness(&cfg, prof, {.reload_completed = true, .update_reg_notes = true});
    return cfg.rpo_blocks[0].instructions[0];
  };

  const std::string libcall_insn = run_case(/*has_libcall_note=*/true);
  EXPECT_EQ(libcall_insn.find("REG_UNUSED"), std::string::npos) << libcall_insn;

  const std::string plain_insn = run_case(/*has_libcall_note=*/false);
  EXPECT_NE(plain_insn.find("REG_UNUSED"), std::string::npos) << plain_insn;
}

TEST(RtlLivenessTest, PostReloadLibcallClobberKillsPseudoWhilePreservingHardRegSubword) {
  // Mirrors `flow.c:1917, 1933` (`mark_set_1`) vs `optabs.c:2488, 2521`
  // (`emit_no_conflict_block`): at `reload_completed`, a standalone
  // `REG_LIBCALL` `(clobber (reg:DI 72))` on a pseudo MUST kill `72` (so `72`
  // is NOT live at block entry), whereas after `alter_reg` replaces `72` with a
  // hard register `(clobber (reg:DI 2 v0))`, an overlapping `REG_NO_CONFLICT`
  // input word (`$3 v1`) remains live at block entry.
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  RtlControlFlowGraph pseudo_cfg;
  pseudo_cfg.pass = RtlPassKind::kGreg;
  pseudo_cfg.sideband.max_regno = 74;
  pseudo_cfg.rpo_blocks.resize(1);
  pseudo_cfg.rpo_blocks[0].id = 0;
  pseudo_cfg.rpo_blocks[0].instructions = {
      "(clobber (reg:DI 72)) (insn_list:REG_LIBCALL (nil))",
      "(set (subreg:SI (reg:DI 72) 0) (const_int 0)) "
      "(expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil))",
      "(set (subreg:SI (reg:DI 72) 1) (reg:SI 4 a0)) "
      "(expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil))",
      "(set (reg/i:SI 2 v0) (subreg:SI (reg:DI 72) 1))",
      "(use (reg/i:SI 2 v0))",
  };
  pseudo_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
  ReconstructRtlLiveness(&pseudo_cfg, prof, {.reload_completed = true, .update_reg_notes = false});
  ASSERT_TRUE(pseudo_cfg.sideband.basic_block_live_at_start.contains(0));
  EXPECT_FALSE(pseudo_cfg.sideband.basic_block_live_at_start.at(0).contains(72));

  RtlControlFlowGraph hard_cfg;
  hard_cfg.pass = RtlPassKind::kGreg;
  hard_cfg.sideband.max_regno = 72;
  hard_cfg.rpo_blocks.resize(1);
  hard_cfg.rpo_blocks[0].id = 0;
  hard_cfg.rpo_blocks[0].instructions = {
      "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))",
      "(set (reg:SI 2 v0) (const_int 0)) (expr_list:REG_NO_CONFLICT (reg:SI 3 v1) (nil))",
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1)))",
      "(use (reg/i:SI 2 v0))",
  };
  hard_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
  ReconstructRtlLiveness(&hard_cfg, prof, {.reload_completed = true, .update_reg_notes = false});
  ASSERT_TRUE(hard_cfg.sideband.basic_block_live_at_start.contains(0));
  EXPECT_TRUE(hard_cfg.sideband.basic_block_live_at_start.at(0).contains(3));
}

TEST(RtlLivenessTest, DecoupledPostFlowLiveLengthOverlaysModelSched1AndUpdateEquivRegs) {
  // Mirrors `sched.c:3191-3228, 3855-3872, 4915-4947` (entry-block hard-reg
  // argument copy prefix skip and `sched_reg_live_length`) and
  // `local-alloc.c:990-1000, 1019-1064` (`update_equiv_regs` doubling
  // `reg_live_length` on single-set `REG_EQUIV` definitions, excluding
  // retroactive same-block store `REG_EQUIV` notes and multi-set pseudos).
  RtlControlFlowGraph base;
  base.pass = RtlPassKind::kLreg;
  base.rpo_blocks.resize(1);
  base.rpo_blocks[0].id = 0;
  // Insn 0: entry hard-reg arg copy (skipped by `sched.c:3191-3215` prefix scan).
  base.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
  // Insn 1: single-set constant `REG_EQUIV` pseudo `73` (eligible for `*= 2`).
  base.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 73) (const_int 42)) (expr_list:REG_EQUIV (const_int 42) (nil))");
  // Insn 2: single-set pseudo `74` with retroactive same-block store `REG_EQUIV`
  // (`local-alloc.c:990-1000`, must NOT be doubled).
  base.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 74) (plus:SI (reg:SI 72) (reg:SI 73))) "
      "(expr_list:REG_EQUIV (mem:SI (reg:SI 29 sp)) (nil))");
  // Insn 3: same-block store back to the `REG_EQUIV` memory location.
  base.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 29 sp)) (reg:SI 74))");
  // Insn 4-5: multi-set pseudo `75` with `REG_EQUIV` (`reg_n_sets == 2`, must NOT double).
  base.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 75) (const_int 1)) (expr_list:REG_EQUIV (const_int 1) (nil))");
  base.rpo_blocks[0].AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 75) (reg:SI 74)))");
  base.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 75))");
  base.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  const CompilationProfile o2_sched{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile o2_nosched{.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips2", "-fno-schedule-insns"}};

  // 1) Pure `flow.c` baseline: insn 0 is included in `72`'s `reg_live_length`,
  //    and `73` is NOT doubled.
  RtlControlFlowGraph flow_only = base;
  ReconstructRtlLiveness(&flow_only, o2_sched,
                         {.reload_completed = false, .update_reg_notes = false});
  const int flow_len_72 = flow_only.sideband.reg_live_length.at(72);
  const int flow_len_73 = flow_only.sideband.reg_live_length.at(73);
  const int flow_len_74 = flow_only.sideband.reg_live_length.at(74);
  const int flow_len_75 = flow_only.sideband.reg_live_length.at(75);
  EXPECT_EQ(flow_len_72, 3);
  EXPECT_EQ(flow_len_73, 2);
  EXPECT_EQ(flow_len_74, 4);

  // 2) `apply_sched1_live_length` alone under `-O2`: skips entry hard-reg arg copy
  //    at insn 0 so `72` shrinks from 3 -> 2, while `73` is NOT doubled yet.
  RtlControlFlowGraph sched1_only = base;
  ReconstructRtlLiveness(
      &sched1_only, o2_sched,
      {.reload_completed = false, .update_reg_notes = false, .apply_sched1_live_length = true});
  EXPECT_EQ(sched1_only.sideband.reg_live_length.at(72), 2);
  EXPECT_EQ(sched1_only.sideband.reg_live_length.at(73), flow_len_73);
  const int sched1_len_75 = sched1_only.sideband.reg_live_length.at(75);
  EXPECT_EQ(sched1_len_75, 3);

  //    Under `-fno-schedule-insns`, `RunsSched1()` is false so `72` stays at `flow` length.
  RtlControlFlowGraph sched1_disabled = base;
  ReconstructRtlLiveness(
      &sched1_disabled, o2_nosched,
      {.reload_completed = false, .update_reg_notes = false, .apply_sched1_live_length = true});
  EXPECT_EQ(sched1_disabled.sideband.reg_live_length.at(72), flow_len_72);

  // 3) `apply_local_alloc_equiv_live_length` alone: doubles single-set `73`,
  //    leaves retroactive store `74` and multi-set `75` untouched, and does NOT run sched1.
  RtlControlFlowGraph equiv_only = base;
  ReconstructRtlLiveness(&equiv_only, o2_sched,
                         {.reload_completed = false,
                          .update_reg_notes = false,
                          .apply_local_alloc_equiv_live_length = true});
  EXPECT_EQ(equiv_only.sideband.reg_live_length.at(72), flow_len_72);
  EXPECT_EQ(equiv_only.sideband.reg_live_length.at(73), flow_len_73 * 2);
  EXPECT_EQ(equiv_only.sideband.reg_live_length.at(74), flow_len_74);
  EXPECT_EQ(equiv_only.sideband.reg_live_length.at(75), flow_len_75);

  // 4) Combined `apply_post_sched_and_equiv_live_length` shorthand applies both.
  RtlControlFlowGraph combined = base;
  ReconstructRtlLiveness(&combined, o2_sched,
                         {.reload_completed = false,
                          .update_reg_notes = false,
                          .apply_post_sched_and_equiv_live_length = true});
  EXPECT_EQ(combined.sideband.reg_live_length.at(72), 2);
  EXPECT_EQ(combined.sideband.reg_live_length.at(73), flow_len_73 * 2);
  EXPECT_EQ(combined.sideband.reg_live_length.at(74), flow_len_74);
  EXPECT_EQ(combined.sideband.reg_live_length.at(75), sched1_len_75);
}

TEST(RtlLivenessTest, EpilogueDelayPatternIsScopedStrictlyToPostReorgDbrPass) {
  // Mirrors `reorg.c:3156-3222` (`current_function_epilogue_delay_list`):
  // `epilogue_delay_pattern` only exists on post-`reorg` `.12.dbr` CFGs with
  // `reload_completed == true` and `include_epilogue_delay_slot == true`.
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto make_cfg = [](RtlPassKind pass, const std::string& ep_delay) {
    RtlControlFlowGraph cfg;
    cfg.pass = pass;
    cfg.sideband.epilogue_delay_pattern = ep_delay;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 5 a1) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  // 1) Pre-reload (`reload_completed == false`): never parsed into `max_regno` or liveness.
  RtlControlFlowGraph pre_cfg = make_cfg(RtlPassKind::kFlow, "(set (reg:SI 95) (reg:SI 6 a2))");
  ReconstructRtlLiveness(&pre_cfg, prof, {.reload_completed = false, .update_reg_notes = false});
  EXPECT_EQ(pre_cfg.sideband.max_regno, kMipsFirstPseudoRegister);
  EXPECT_FALSE(pre_cfg.sideband.basic_block_live_at_start[0].contains(6));

  // 2) Post-reload pre-`reorg` (`kSched2` / `kGreg` / `kJump2`): Stage 1
  //    `epilogue_delay_pattern` is ignored so `$6` is NOT made exit-live.
  RtlControlFlowGraph sched2_cfg =
      make_cfg(RtlPassKind::kSched2, "(set (reg/i:SI 2 v0) (reg:SI 6 a2))");
  ReconstructRtlLiveness(&sched2_cfg, prof, {.reload_completed = true, .update_reg_notes = false});
  EXPECT_FALSE(sched2_cfg.sideband.basic_block_live_at_start[0].contains(6));

  // 3) Post-`reorg` `.12.dbr` with `include_epilogue_delay_slot == true`:
  //    `$6` read in `epilogue_delay_pattern` IS live at block entry.
  RtlControlFlowGraph dbr_cfg = make_cfg(RtlPassKind::kDbr, "(set (reg/i:SI 2 v0) (reg:SI 6 a2))");
  ReconstructRtlLiveness(&dbr_cfg, prof, {.reload_completed = true, .update_reg_notes = false});
  EXPECT_TRUE(dbr_cfg.sideband.basic_block_live_at_start[0].contains(6));

  // 4) Post-`reorg` `.12.dbr` with `include_epilogue_delay_slot == false`: ignored.
  RtlControlFlowGraph dbr_opt_out =
      make_cfg(RtlPassKind::kDbr, "(set (reg/i:SI 2 v0) (reg:SI 6 a2))");
  ReconstructRtlLiveness(
      &dbr_opt_out, prof,
      {.reload_completed = true, .include_epilogue_delay_slot = false, .update_reg_notes = false});
  EXPECT_FALSE(dbr_opt_out.sideband.basic_block_live_at_start[0].contains(6));
}

TEST(RtlLivenessTest, ExitIgnoreStackOmitsSpLiveAtExitPreReloadForAllocaAndNoOmitFp) {
  // Mirrors `flow.c:1021-1030, 2636-2641` with MIPS `config/mips/mips.h:1302, 2095`
  // (`EXIT_IGNORE_STACK == 1`, `FRAME_POINTER_REQUIRED == current_function_calls_alloca`):
  // pre-reload, `$sp` (`29`) is live at function exit ONLY when
  // `!FRAME_POINTER_REQUIRED && flag_omit_frame_pointer`.
  auto make_two_block_cfg = [](bool with_alloca) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 80) (reg:SI 4 a0))");
    if (with_alloca) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (reg:SI 80)))");
    }
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 80))");
    cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile no_omit_fp_prof{.optimize_level = 2,
                                           .c_flags = {"-O2", "-mips2", "-fno-omit-frame-pointer"}};

  // Negative case: normal `-O2` without alloca marks `$sp` (`29`) live at exit block entry.
  RtlControlFlowGraph normal_cfg = make_two_block_cfg(/*with_alloca=*/false);
  ReconstructRtlLiveness(&normal_cfg, o2_prof,
                         {.reload_completed = false, .update_reg_notes = false});
  EXPECT_TRUE(normal_cfg.sideband.basic_block_live_at_start.at(1).contains(29));
  EXPECT_TRUE(normal_cfg.sideband.basic_block_live_at_start.at(1).contains(30));

  // Positive case 1: dynamic `alloca` (`FRAME_POINTER_REQUIRED`) omits `$sp` at exit block entry,
  // while `$sp` remains live in block 0 where the dynamic adjustment reads `$sp`.
  RtlControlFlowGraph alloca_cfg = make_two_block_cfg(/*with_alloca=*/true);
  ReconstructRtlLiveness(&alloca_cfg, o2_prof,
                         {.reload_completed = false, .update_reg_notes = false});
  EXPECT_FALSE(alloca_cfg.sideband.basic_block_live_at_start.at(1).contains(29));
  EXPECT_TRUE(alloca_cfg.sideband.basic_block_live_at_start.at(1).contains(30));
  EXPECT_TRUE(alloca_cfg.sideband.basic_block_live_at_start.at(0).contains(29));

  // Positive case 2: `-fno-omit-frame-pointer` (`!flag_omit_frame_pointer`) omits `$sp` pre-reload.
  RtlControlFlowGraph keep_fp_cfg = make_two_block_cfg(/*with_alloca=*/false);
  ReconstructRtlLiveness(&keep_fp_cfg, no_omit_fp_prof,
                         {.reload_completed = false, .update_reg_notes = false});
  EXPECT_FALSE(keep_fp_cfg.sideband.basic_block_live_at_start.at(1).contains(29));

  // Post-reload (`reload_completed == true`): `$sp` remains exit-live even with `alloca`.
  RtlControlFlowGraph post_reload_cfg = make_two_block_cfg(/*with_alloca=*/true);
  post_reload_cfg.pass = RtlPassKind::kSched2;
  post_reload_cfg.sideband.frame_pointer_needed = true;
  ReconstructRtlLiveness(&post_reload_cfg, o2_prof,
                         {.reload_completed = true, .update_reg_notes = false});
  EXPECT_TRUE(post_reload_cfg.sideband.basic_block_live_at_start.at(1).contains(29));
}

// Mirrors `optabs.c:2485-2526` (`emit_no_conflict_block`),
// `flow.c:2063-2067, 2501`, and `sched.c:4803-4821`: verifies
// `RestoreDeletedNoConflictRetvalRefCounts` restores `+2 * running_loop_depth`
// `reg_n_refs` for `-O1+` pseudos whose `(set p p)` `REG_RETVAL` self-move was
// deleted by `sched2` (positive, including loop-depth scaling), and skips `-O0`,
// pseudos retaining their `(set p p)` self-move, and non-`REG_LIBCALL` or
// non-`SUBREG` blocks (negative).
TEST(RtlLivenessTest, RestoreDeletedNoConflictRetvalRefCountsPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o0_prof{.optimize_level = 0,
                                   .c_flags = {"-O0", "-mips2", "-mcpu=r4000"}};

  auto make_cfg = [](bool with_libcall_note, bool with_subreg_set, bool with_self_move,
                     bool inside_loop) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    if (inside_loop) {
      b0.AddPatternOnly("(note NOTE_INSN_LOOP_BEG)");
    }
    b0.AddPatternOnly(with_libcall_note ? "(clobber (reg:DI 100)) (insn_list:REG_LIBCALL (nil))"
                                        : "(clobber (reg:DI 100))");
    if (with_subreg_set) {
      b0.AddPatternOnly("(set (subreg:SI (reg:DI 100) 1) (reg:SI 4 a0))");
      b0.AddPatternOnly("(set (subreg:SI (reg:DI 100) 0) (const_int 0))");
    } else {
      b0.AddPatternOnly("(set (reg:DI 100) (const_int 0))");
    }
    if (with_self_move) {
      b0.AddPatternOnly("(set (reg:DI 100) (reg:DI 100))");
    }
    b0.AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 100))");
    if (inside_loop) {
      b0.AddPatternOnly("(note NOTE_INSN_LOOP_END)");
    }
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));
    return cfg;
  };

  // Positive 1: `-O2` block with deleted `(set (reg:DI 100) (reg:DI 100))` gains `+2` refs.
  {
    RtlControlFlowGraph cfg = make_cfg(/*with_libcall_note=*/true, /*with_subreg_set=*/true,
                                       /*with_self_move=*/false, /*inside_loop=*/false);
    ReconstructRtlLiveness(&cfg, o2_prof, {.reload_completed = false, .update_reg_notes = false});
    const int before = cfg.sideband.reg_n_refs.at(100);
    RestoreDeletedNoConflictRetvalRefCounts(&cfg, o2_prof);
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(100), before + 2);
  }
  // Positive 2: inside one `NOTE_INSN_LOOP_BEG..LOOP_END` (`running_loop_depth = 2`), gains `+4`
  // refs.
  {
    RtlControlFlowGraph cfg = make_cfg(/*with_libcall_note=*/true, /*with_subreg_set=*/true,
                                       /*with_self_move=*/false, /*inside_loop=*/true);
    ReconstructRtlLiveness(&cfg, o2_prof, {.reload_completed = false, .update_reg_notes = false});
    const int before = cfg.sideband.reg_n_refs.at(100);
    RestoreDeletedNoConflictRetvalRefCounts(&cfg, o2_prof);
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(100), before + 4);
  }
  // Negative 1: when `(set (reg:DI 100) (reg:DI 100))` is already present, refs stay unchanged.
  {
    RtlControlFlowGraph cfg = make_cfg(/*with_libcall_note=*/true, /*with_subreg_set=*/true,
                                       /*with_self_move=*/true, /*inside_loop=*/false);
    ReconstructRtlLiveness(&cfg, o2_prof, {.reload_completed = false, .update_reg_notes = false});
    const int before = cfg.sideband.reg_n_refs.at(100);
    RestoreDeletedNoConflictRetvalRefCounts(&cfg, o2_prof);
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(100), before);
  }
  // Negative 2: without `REG_LIBCALL` note, refs stay unchanged.
  {
    RtlControlFlowGraph no_libcall = make_cfg(/*with_libcall_note=*/false, /*with_subreg_set=*/true,
                                              /*with_self_move=*/false, /*inside_loop=*/false);
    ReconstructRtlLiveness(&no_libcall, o2_prof,
                           {.reload_completed = false, .update_reg_notes = false});
    const int before = no_libcall.sideband.reg_n_refs.at(100);
    RestoreDeletedNoConflictRetvalRefCounts(&no_libcall, o2_prof);
    EXPECT_EQ(no_libcall.sideband.reg_n_refs.at(100), before);
  }
  // Negative 3: `-O0` never runs `sched2`, so refs stay unchanged.
  {
    RtlControlFlowGraph cfg_o0 = make_cfg(/*with_libcall_note=*/true, /*with_subreg_set=*/true,
                                          /*with_self_move=*/false, /*inside_loop=*/false);
    ReconstructRtlLiveness(&cfg_o0, o0_prof,
                           {.reload_completed = false, .update_reg_notes = false});
    const int before = cfg_o0.sideband.reg_n_refs.at(100);
    RestoreDeletedNoConflictRetvalRefCounts(&cfg_o0, o0_prof);
    EXPECT_EQ(cfg_o0.sideband.reg_n_refs.at(100), before);
  }
  // Negative 4: non-`SUBREG` `REG_LIBCALL` block (whole-reg set), refs stay unchanged.
  {
    RtlControlFlowGraph non_subreg = make_cfg(/*with_libcall_note=*/true, /*with_subreg_set=*/false,
                                              /*with_self_move=*/false, /*inside_loop=*/false);
    ReconstructRtlLiveness(&non_subreg, o2_prof,
                           {.reload_completed = false, .update_reg_notes = false});
    const int before = non_subreg.sideband.reg_n_refs.at(100);
    RestoreDeletedNoConflictRetvalRefCounts(&non_subreg, o2_prof);
    EXPECT_EQ(non_subreg.sideband.reg_n_refs.at(100), before);
  }
}

// Mirrors `flow.c:957-996, 1478-1518, 1705-1796` (`propagate_block`,
// `insn_dead_p`) and `rtlanal.c:1429-1486` (`volatile_refs_p`): when
// `model_dead_insn_elimination` is enabled pre-reload, dead stores transitively
// killed by a following `CALL_INSN` (and dead no-op self-moves without
// `REG_EQUAL`) are excluded from `reg_n_sets`, while `volatile` memory loads
// are preserved (positive). With `model_dead_insn_elimination = false`, all
// syntactic sets remain counted (negative).
TEST(RtlLivenessTest, ModelDeadInsnEliminationTransitiveChainAndSideEffectPreservation) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto build_cfg = []() {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kCombine;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    // Transitive dead-store chain feeding `$v0` right before a call clobbering `$v0`.
    b0.AddPatternOnly("(set (reg:SI 80) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 81) (xor:SI (reg:SI 80) (reg:SI 5 a1)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 81))");
    // Dead volatile load must NOT be eliminated (`rtlanal.c:1429-1486`).
    b0.AddPatternOnly("(set (reg:SI 82) (mem/v:SI (reg:SI 4 a0)))");
    // No-op self-move without `REG_EQUAL` is deleted (`flow.c:957-996`).
    b0.AddPatternOnly("(set (reg:SI 83) (reg:SI 83))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"ext_f\"))) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(b0));
    return cfg;
  };

  // Positive: `model_dead_insn_elimination = true` transitively eliminates
  // `r80`, `r81`, and the bare no-op self-move `r83`, while retaining `r82`
  // (`mem/v`).
  {
    RtlControlFlowGraph cfg = build_cfg();
    ReconstructRtlLiveness(&cfg, o2_prof,
                           {.reload_completed = false,
                            .update_reg_notes = false,
                            .model_dead_insn_elimination = true});
    EXPECT_FALSE(cfg.sideband.reg_n_sets.contains(80));
    EXPECT_FALSE(cfg.sideband.reg_n_sets.contains(81));
    EXPECT_FALSE(cfg.sideband.reg_n_sets.contains(83));
    ASSERT_TRUE(cfg.sideband.reg_n_sets.contains(82));
    EXPECT_EQ(cfg.sideband.reg_n_sets.at(82), 1);
  }

  // Negative: `model_dead_insn_elimination = false` counts all syntactic sets.
  {
    RtlControlFlowGraph cfg = build_cfg();
    ReconstructRtlLiveness(&cfg, o2_prof,
                           {.reload_completed = false,
                            .update_reg_notes = false,
                            .model_dead_insn_elimination = false});
    ASSERT_TRUE(cfg.sideband.reg_n_sets.contains(80));
    EXPECT_EQ(cfg.sideband.reg_n_sets.at(80), 1);
    ASSERT_TRUE(cfg.sideband.reg_n_sets.contains(81));
    EXPECT_EQ(cfg.sideband.reg_n_sets.at(81), 1);
    ASSERT_TRUE(cfg.sideband.reg_n_sets.contains(82));
    EXPECT_EQ(cfg.sideband.reg_n_sets.at(82), 1);
  }
}

// Mirrors `flow.c:434-472, 1385, 2067, 2501` (`basic_block_loop_depth`):
// when `infer_natural_loop_depth_if_no_notes = true` and a CFG lacks
// `NOTE_INSN_LOOP_BEG`/`NOTE_INSN_LOOP_END` notes, natural loops (grouped by
// dominator back-edge header, including tablejump `addr_vec_targets`) weight
// `reg_n_refs` linearly by `1 + enclosing_loops` (positives). With the flag
// disabled, explicit loop notes present, or an acyclic diamond, depths remain
// unchanged (negatives).
TEST(RtlLivenessTest, InferNaturalLoopDepthsIfNoLoopNotesPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto build_nested_loop_cfg = [](bool add_explicit_loop_note) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31};

    // B0 (depth 1): preheader
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 80) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 80) (const_int 2)))");

    // B1 (depth 2): outer header
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 5};
    b1.successors = {2};
    if (add_explicit_loop_note) {
      b1.AddLoopNote(RtlLoopNoteKind::kLoopBeg);
    }
    b1.AddPatternOnly("(set (reg:SI 81) (plus:SI (reg:SI 4 a0) (const_int 3)))");
    b1.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 81) (const_int 4)))");

    // B2 (depth 3): inner header shared by TWO latches (B3 and B4) -> +1 only.
    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1, 3, 4};
    b2.successors = {3};
    b2.AddPatternOnly("(set (reg:SI 82) (plus:SI (reg:SI 4 a0) (const_int 5)))");
    b2.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 82) (const_int 6)))");

    // B3 (depth 3): inner latch 1 -> {B2, B4}
    RtlBasicBlock b3;
    b3.id = 3;
    b3.predecessors = {2};
    b3.successors = {2, 4};
    b3.AddPatternOnly(
        "(set (pc) (if_then_else (lt:SI (reg:SI 4 a0) (const_int 10)) (label_ref L2) (pc)))");

    // B4 (depth 3): inner latch 2 -> {B2, B5}
    RtlBasicBlock b4;
    b4.id = 4;
    b4.predecessors = {3};
    b4.successors = {2, 5};
    b4.AddPatternOnly(
        "(set (pc) (if_then_else (lt:SI (reg:SI 4 a0) (const_int 20)) (label_ref L2) (pc)))");

    // B5 (depth 2): outer latch -> {B1, B6}
    RtlBasicBlock b5;
    b5.id = 5;
    b5.predecessors = {4};
    b5.successors = {1, 6};
    b5.AddPatternOnly(
        "(set (pc) (if_then_else (lt:SI (reg:SI 4 a0) (const_int 30)) (label_ref L1) (pc)))");
    if (add_explicit_loop_note) {
      b5.AddLoopNote(RtlLoopNoteKind::kLoopEnd);
    }

    // B6 (depth 1): exit
    RtlBasicBlock b6;
    b6.id = 6;
    b6.predecessors = {5};
    b6.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
    b6.AddPatternOnly("(use (reg/i:SI 2 v0))");

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3),
                      std::move(b4), std::move(b5), std::move(b6)};
    for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();
    return cfg;
  };

  // Positive 1: nested loops without loop notes; multi-latch B3/B4 sharing
  // header B2 contribute a single +1 depth (`B0=1 -> 2, B1=2 -> 4, B2=3 -> 6`).
  {
    RtlControlFlowGraph cfg = build_nested_loop_cfg(/*add_explicit_loop_note=*/false);
    ReconstructRtlLiveness(&cfg, o2_prof,
                           {.reload_completed = false,
                            .update_reg_notes = false,
                            .infer_natural_loop_depth_if_no_notes = true});
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(80), 2);
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(81), 4);
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(82), 6);
  }

  // Negative 1: flag disabled keeps all blocks at depth 1.
  {
    RtlControlFlowGraph cfg = build_nested_loop_cfg(/*add_explicit_loop_note=*/false);
    ReconstructRtlLiveness(&cfg, o2_prof,
                           {.reload_completed = false,
                            .update_reg_notes = false,
                            .infer_natural_loop_depth_if_no_notes = false});
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(80), 2);
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(81), 2);
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(82), 2);
  }

  // Negative 2: explicit loop notes suppress CFG inference (`B2` stays at
  // note-derived depth 2 -> 4 refs instead of inferred depth 3 -> 6 refs).
  {
    RtlControlFlowGraph cfg = build_nested_loop_cfg(/*add_explicit_loop_note=*/true);
    ReconstructRtlLiveness(&cfg, o2_prof,
                           {.reload_completed = false,
                            .update_reg_notes = false,
                            .infer_natural_loop_depth_if_no_notes = true});
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(80), 2);
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(81), 4);
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(82), 4);
  }

  // Positive 2: tablejump `addr_vec_targets` back-edge `B2 -> B1` forms a
  // natural loop weighting `B1` at depth 2 (`4` refs).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 80) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 80))");
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 2};
    b1.successors = {2};
    b1.AddPatternOnly("(set (reg:SI 81) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b1.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 81) (const_int 1)))");
    RtlBasicBlock b2;
    b2.id = 2;
    b2.predecessors = {1};
    b2.addr_vec_targets = {1, 3};
    b2.AddPatternOnly("(parallel[ (set (pc) (reg:SI 4 a0)) (use (label_ref L0)) ] )");
    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {2};
    b3.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
    b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();
    ReconstructRtlLiveness(&cfg, o2_prof,
                           {.reload_completed = false,
                            .update_reg_notes = false,
                            .infer_natural_loop_depth_if_no_notes = true});
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(80), 2);
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(81), 4);
  }

  // Negative 3: acyclic diamond `B0 -> {B1, B2} -> B3` stays at depth 1.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {3};
    b1.AddPatternOnly("(set (reg:SI 81) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b1.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 81) (const_int 1)))");
    b1.AddPatternOnly("(set (pc) (label_ref L3))");
    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.successors = {3};
    b2.AddPatternOnly("(set (reg:SI 4 a0) (const_int 7))");
    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {1, 2};
    b3.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
    b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    for (auto& blk : cfg.rpo_blocks) blk.SyncRtlInsnsFromInstructions();
    ReconstructRtlLiveness(&cfg, o2_prof,
                           {.reload_completed = false,
                            .update_reg_notes = false,
                            .infer_natural_loop_depth_if_no_notes = true});
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(81), 2);
  }
}

TEST(RtlLivenessTest, ComputeNaturalLoopBlockDepthsNestedTablejumpAndAcyclic) {
  // Positive 1: nested natural loop `B0 -> B1 -> B2 -> B2` (inner) and `B2 -> B1` (outer),
  // plus exit `B1 -> B3` (`flow.c:434-472`).
  {
    RtlControlFlowGraph cfg;
    cfg.rpo_blocks.resize(4);
    for (size_t i = 0; i < 4; ++i) cfg.rpo_blocks[i].id = static_cast<int>(i);
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[1].successors = {2, 3};
    cfg.rpo_blocks[2].successors = {2, 1};
    const std::vector<int> depths = ComputeNaturalLoopBlockDepths(cfg);
    ASSERT_EQ(depths.size(), 4u);
    EXPECT_EQ(depths[0], 1);
    EXPECT_EQ(depths[1], 2);
    EXPECT_EQ(depths[2], 3);
    EXPECT_EQ(depths[3], 1);
  }
  // Positive 2: back-edge carried via `addr_vec_targets` (`B1 -> B1` tablejump).
  {
    RtlControlFlowGraph cfg;
    cfg.rpo_blocks.resize(3);
    for (size_t i = 0; i < 3; ++i) cfg.rpo_blocks[i].id = static_cast<int>(i);
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[1].addr_vec_targets = {1, 2};
    const std::vector<int> depths = ComputeNaturalLoopBlockDepths(cfg);
    ASSERT_EQ(depths.size(), 3u);
    EXPECT_EQ(depths[0], 1);
    EXPECT_EQ(depths[1], 2);
    EXPECT_EQ(depths[2], 1);
  }
  // Negative: acyclic diamond stays depth 1 across all blocks.
  {
    RtlControlFlowGraph cfg;
    cfg.rpo_blocks.resize(4);
    for (size_t i = 0; i < 4; ++i) cfg.rpo_blocks[i].id = static_cast<int>(i);
    cfg.rpo_blocks[0].successors = {1, 2};
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[2].successors = {3};
    EXPECT_EQ(ComputeNaturalLoopBlockDepths(cfg), (std::vector<int>{1, 1, 1, 1}));
  }
}

TEST(RtlLivenessTest, PostReloadB0PrologueSavesSuppressedAndFramePointerLiveWhenNeeded) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto make_prologue_cfg = [](bool fp_needed, bool include_non_prologue_s1_store) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 48;
    cfg.sideband.frame_pointer_needed = fp_needed;
    RtlBasicBlock b0;
    b0.id = 0;
    // Prologue stack adjustment + callee-saved stores (`$ra`, `$fp`, `$s0`, `$f20`).
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -48)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 30 $fp))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DF 52 $f20))");
    if (include_non_prologue_s1_store) {
      // Non-stack store of `$s1` is NOT a prologue save and must mark `$17` live-in.
      b0.AddPatternOnly("(set (mem:SI (reg:SI 4 a0)) (reg:SI 17 s1))");
    }
    b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"helper\"))) (const_int 0)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  // Positive 1: `reload_completed = true`, `!frame_pointer_needed`: prologue saves
  // of `$ra (31)`, `$fp (30)`, `$s0 (16)`, and `$f20..$f21 (52..53)` are suppressed
  // from `basic_block_live_at_start[0]`, while entry argument `$a0 (4)` stays live.
  {
    RtlControlFlowGraph cfg = make_prologue_cfg(/*fp_needed=*/false, false);
    ReconstructRtlLiveness(&cfg, o2_prof, {.reload_completed = true, .update_reg_notes = false});
    const auto& live0 = cfg.sideband.basic_block_live_at_start.at(0);
    EXPECT_TRUE(live0.contains(4));
    EXPECT_FALSE(live0.contains(16));
    EXPECT_FALSE(live0.contains(30));
    EXPECT_FALSE(live0.contains(31));
    EXPECT_FALSE(live0.contains(52));
    EXPECT_FALSE(live0.contains(53));
  }

  // Positive 2: `reload_completed = true`, `frame_pointer_needed = true`: `$fp (30)`
  // stays live at B0 entry (`reload1.c:1946-1950`), while `$ra`/`$s0`/`$f20` stay suppressed.
  {
    RtlControlFlowGraph cfg = make_prologue_cfg(/*fp_needed=*/true, false);
    ReconstructRtlLiveness(&cfg, o2_prof, {.reload_completed = true, .update_reg_notes = false});
    const auto& live0 = cfg.sideband.basic_block_live_at_start.at(0);
    EXPECT_TRUE(live0.contains(30));
    EXPECT_FALSE(live0.contains(16));
    EXPECT_FALSE(live0.contains(31));
    EXPECT_FALSE(live0.contains(52));
  }

  // Negative 1: `reload_completed = false`: pre-reload liveness does NOT suppress
  // B0 stores (`$s0` and `$ra` remain live-in).
  {
    RtlControlFlowGraph cfg = make_prologue_cfg(/*fp_needed=*/false, false);
    cfg.pass = RtlPassKind::kFlow;
    ReconstructRtlLiveness(&cfg, o2_prof, {.reload_completed = false, .update_reg_notes = false});
    const auto& live0 = cfg.sideband.basic_block_live_at_start.at(0);
    EXPECT_TRUE(live0.contains(16));
    EXPECT_TRUE(live0.contains(31));
  }

  // Negative 2: non-prologue store to `(mem (reg 4 a0))` still marks `$s1 (17)` live-in.
  {
    RtlControlFlowGraph cfg = make_prologue_cfg(/*fp_needed=*/false, true);
    ReconstructRtlLiveness(&cfg, o2_prof, {.reload_completed = true, .update_reg_notes = false});
    const auto& live0 = cfg.sideband.basic_block_live_at_start.at(0);
    EXPECT_TRUE(live0.contains(17));
    EXPECT_FALSE(live0.contains(16));
  }
}

TEST(RtlLivenessTest, PreParsedInputAndSkipFormattingMatchStringParsedPath) {
  RtlControlFlowGraph base;
  base.pass = RtlPassKind::kFlow;
  base.rpo_blocks.resize(2);

  base.rpo_blocks[0].id = 0;
  base.rpo_blocks[0].successors = {1};
  base.rpo_blocks[0].AddPatternOnly("(set (reg:SI 80) (reg:SI 4 a0))");
  base.rpo_blocks[0].AddPatternOnly("(set (reg:SI 81) (const_int 7))");
  base.rpo_blocks[0].AddPatternOnly("(set (reg:SI 82) (plus:SI (reg:SI 80) (reg:SI 5 a1)))");
  base.rpo_blocks[0].SyncRtlInsnsFromInstructions();

  base.rpo_blocks[1].id = 1;
  base.rpo_blocks[1].has_label = true;
  base.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 82))");
  base.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
  base.rpo_blocks[1].SyncRtlInsnsFromInstructions();

  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  RtlControlFlowGraph str_cfg = base;
  ReconstructRtlLiveness(&str_cfg, o2_prof, {.reload_completed = false, .update_reg_notes = true});

  std::vector<std::vector<RtlPatternAndNotes>> pre_blocks(base.rpo_blocks.size());
  for (size_t b = 0; b < base.rpo_blocks.size(); ++b) {
    for (const std::string& insn : base.rpo_blocks[b].instructions) {
      auto pn = ParsePatternAndNotes(insn);
      ASSERT_TRUE(pn.ok()) << insn;
      pre_blocks[b].push_back(std::move(*pn));
    }
  }

  RtlControlFlowGraph pre_cfg = base;
  std::vector<std::vector<RtlPatternAndNotes>> out_blocks;
  std::vector<std::vector<uint8_t>> out_valid;
  ReconstructRtlLiveness(&pre_cfg, o2_prof,
                         {.reload_completed = false,
                          .update_reg_notes = true,
                          .pre_parsed_blocks = &pre_blocks,
                          .out_parsed_blocks = &out_blocks,
                          .out_parsed_valid = &out_valid,
                          .skip_instruction_string_formatting = true});

  EXPECT_EQ(pre_cfg.sideband.max_regno, str_cfg.sideband.max_regno);
  EXPECT_EQ(pre_cfg.sideband.basic_block_live_at_start, str_cfg.sideband.basic_block_live_at_start);
  EXPECT_EQ(pre_cfg.sideband.reg_n_refs, str_cfg.sideband.reg_n_refs);
  EXPECT_EQ(pre_cfg.sideband.reg_n_sets, str_cfg.sideband.reg_n_sets);
  EXPECT_EQ(pre_cfg.sideband.reg_n_deaths, str_cfg.sideband.reg_n_deaths);
  EXPECT_EQ(pre_cfg.sideband.reg_live_length, str_cfg.sideband.reg_live_length);
  EXPECT_EQ(pre_cfg.sideband.reg_n_calls_crossed, str_cfg.sideband.reg_n_calls_crossed);

  // `skip_instruction_string_formatting = true` must leave instruction strings
  // untouched while `out_parsed_blocks` carries the exact synthesized notes.
  EXPECT_EQ(pre_cfg.rpo_blocks[0].instructions, base.rpo_blocks[0].instructions);
  ASSERT_EQ(out_blocks.size(), str_cfg.rpo_blocks.size());
  ASSERT_EQ(out_valid.size(), str_cfg.rpo_blocks.size());
  for (size_t b = 0; b < str_cfg.rpo_blocks.size(); ++b) {
    ASSERT_EQ(out_blocks[b].size(), str_cfg.rpo_blocks[b].instructions.size());
    for (size_t i = 0; i < str_cfg.rpo_blocks[b].instructions.size(); ++i) {
      EXPECT_EQ(out_valid[b][i], 1u);
      EXPECT_EQ(out_blocks[b][i].ToGccPrintRtlString(), str_cfg.rpo_blocks[b].instructions[i]);
    }
  }
}

TEST(RtlLivenessTest,
     PreSched2PartialOverwriteWideRegDeadAndStrictSubregLibcallPreservePositiveAndNegative) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1. `flow.c:2506-2515` (`mark_used_regs`) + `sched.c:3764` (`attach_deaths`,
  //    skipped when `reload_completed != 0`): under `reload_completed`, a 1-word
  //    `SET` overwriting word 0 (`r`) of a dying 2-word `DI` input retains full
  //    `(REG_DEAD (reg:DI r))` at both `-O1` and `-O2`, whereas overwriting
  //    word 1 (`r + 1`) retains `(REG_DEAD (reg:DI r))` only when `!runs_sched2`
  //    (`-O1`) and NOT under `runs_sched2` (`-O2`).
  auto make_partial_overwrite_cfg = [](bool overwrite_word1) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DI 8 t0) (reg:DI 4 a0))");
    if (overwrite_word1) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 9 t1) (plus:SI (subreg:SI (reg:DI 8 t0) 0) (const_int 1)))");
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 9 t1))");
    } else {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 8 t0) (plus:SI (subreg:SI (reg:DI 8 t0) 1) (const_int 1)))");
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 8 t0))");
    }
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };
  {
    RtlControlFlowGraph w0_o1 = make_partial_overwrite_cfg(/*overwrite_word1=*/false);
    ReconstructRtlLiveness(&w0_o1, o1_prof, {.reload_completed = true, .update_reg_notes = true});
    EXPECT_NE(w0_o1.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:DI 8 t0)"), std::string::npos)
        << w0_o1.FormatSummary();

    RtlControlFlowGraph w0_o2 = make_partial_overwrite_cfg(/*overwrite_word1=*/false);
    ReconstructRtlLiveness(&w0_o2, o2_prof, {.reload_completed = true, .update_reg_notes = true});
    EXPECT_NE(w0_o2.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:DI 8 t0)"), std::string::npos)
        << w0_o2.FormatSummary();

    RtlControlFlowGraph w1_o1 = make_partial_overwrite_cfg(/*overwrite_word1=*/true);
    ReconstructRtlLiveness(&w1_o1, o1_prof, {.reload_completed = true, .update_reg_notes = true});
    EXPECT_NE(w1_o1.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:DI 8 t0)"), std::string::npos)
        << w1_o1.FormatSummary();

    RtlControlFlowGraph w1_o2 = make_partial_overwrite_cfg(/*overwrite_word1=*/true);
    ReconstructRtlLiveness(&w1_o2, o2_prof, {.reload_completed = true, .update_reg_notes = true});
    EXPECT_EQ(w1_o2.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:DI 8 t0)"), std::string::npos)
        << w1_o2.FormatSummary();
  }

  // 2. `flow.c:2360-2375, 2560-2585` (`ComputeReloadLibcallClobberPreserveMask`
  //    + strict-subword unwritten-sibling liveness at `-O1` `reload_completed`):
  //    a coalesced `REG_NO_CONFLICT` `sign_extend:DI` sequence starting with
  //    `(clobber (reg:DI 4 a0)) [REG_LIBCALL]` preserves `a0` across the
  //    clobber and attaches `(REG_DEAD (reg:SI 4 a0))` on the `ashiftrt`
  //    (positive), whereas a non-`REG_NO_CONFLICT` clobber kills `a0` (negative).
  auto make_libcall_clobber_cfg = [](bool with_no_conflict) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 6 a2) (const_int 3)))");
    cfg.rpo_blocks[0].AddPatternOnly("(clobber (reg:DI 4 a0)) (insn_list:REG_LIBCALL (nil))");
    cfg.rpo_blocks[0].AddPatternOnly(with_no_conflict
                                         ? "(set (subreg:SI (reg:DI 4 a0) 1) (reg:SI 4 a0)) "
                                           "(expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil))"
                                         : "(set (subreg:SI (reg:DI 4 a0) 1) (const_int 0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        with_no_conflict
            ? "(set (subreg:SI (reg:DI 4 a0) 0) (ashiftrt:SI (reg:SI 4 a0) (const_int 31))) "
              "(expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil))"
            : "(set (subreg:SI (reg:DI 4 a0) 0) (const_int 0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:DI 4 a0) (reg:DI 4 a0)) "
        "(insn_list:REG_RETVAL (expr_list:REG_EQUAL (sign_extend:DI (reg:SI 4 a0)) (nil)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:DI 2 v0))");
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };
  {
    RtlControlFlowGraph pos = make_libcall_clobber_cfg(/*with_no_conflict=*/true);
    ReconstructRtlLiveness(&pos, o1_prof, {.reload_completed = true, .update_reg_notes = true});
    // `a0` must NOT get `REG_UNUSED` at `B0[0]` (preserved across libcall clobber).
    EXPECT_EQ(pos.rpo_blocks[0].instructions[0].find("REG_UNUSED"), std::string::npos)
        << pos.FormatSummary();
    RtlControlFlowGraph pos_no_notes = make_libcall_clobber_cfg(/*with_no_conflict=*/true);
    ReconstructRtlLiveness(&pos_no_notes, o1_prof,
                           {.reload_completed = true, .update_reg_notes = false});
    EXPECT_EQ(pos.sideband.basic_block_live_at_start,
              pos_no_notes.sideband.basic_block_live_at_start);

    RtlControlFlowGraph neg = make_libcall_clobber_cfg(/*with_no_conflict=*/false);
    ReconstructRtlLiveness(&neg, o1_prof, {.reload_completed = true, .update_reg_notes = true});
    // Without `REG_NO_CONFLICT`, `(clobber (reg:DI 4 a0))` kills `a0`, so
    // `B0[0]` receives `(REG_UNUSED (reg:SI 4 a0))`.
    EXPECT_NE(neg.rpo_blocks[0].instructions[0].find("REG_UNUSED (reg:SI 4 a0)"), std::string::npos)
        << neg.FormatSummary();
    RtlControlFlowGraph neg_no_notes = make_libcall_clobber_cfg(/*with_no_conflict=*/false);
    ReconstructRtlLiveness(&neg_no_notes, o1_prof,
                           {.reload_completed = true, .update_reg_notes = false});
    EXPECT_EQ(neg.sideband.basic_block_live_at_start,
              neg_no_notes.sideband.basic_block_live_at_start);
  }

  // 3. `flow.c:2560-2585` (`mark_used_regs` strict subword `SET`): under
  //    `reload_completed && !runs_sched2` (`-O1`), `(set (subreg:SI (reg:DI 8 t0) 1)
  //    (reg:SI 6 a2))` marks ONLY the unwritten sibling word `8 t0` live (even
  //    when only word `9 t1` is read later, so `B0[0]` defining `8 t0` gets NO
  //    `REG_UNUSED`, while `B0[1]` defining overwritten `9 t1` gets `REG_UNUSED`),
  //    and liveness bitsets are identical for `update_reg_notes = true/false`;
  //    under `runs_sched2` (`-O2`), unwritten sibling `8 t0` is NOT marked live
  //    by the subword `SET`, so `B0[0]` receives `(REG_UNUSED (reg:SI 8 t0))`.
  auto make_strict_subreg_cfg = []() {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 9 t1) (reg:SI 5 a1))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (subreg:SI (reg:DI 8 t0) 1) (reg:SI 6 a2))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 9 t1))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };
  {
    RtlControlFlowGraph pos = make_strict_subreg_cfg();
    ReconstructRtlLiveness(&pos, o1_prof, {.reload_completed = true, .update_reg_notes = true});
    EXPECT_EQ(pos.rpo_blocks[0].instructions[0].find("REG_UNUSED"), std::string::npos)
        << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[0].instructions[1].find("REG_UNUSED (reg:SI 9 t1)"), std::string::npos)
        << pos.FormatSummary();
    RtlControlFlowGraph pos_no_notes = make_strict_subreg_cfg();
    ReconstructRtlLiveness(&pos_no_notes, o1_prof,
                           {.reload_completed = true, .update_reg_notes = false});
    EXPECT_EQ(pos.sideband.basic_block_live_at_start,
              pos_no_notes.sideband.basic_block_live_at_start);

    RtlControlFlowGraph neg = make_strict_subreg_cfg();
    ReconstructRtlLiveness(&neg, o2_prof, {.reload_completed = true, .update_reg_notes = true});
    EXPECT_NE(neg.rpo_blocks[0].instructions[0].find("REG_UNUSED (reg:SI 8 t0)"), std::string::npos)
        << neg.FormatSummary();
    RtlControlFlowGraph neg_no_notes = make_strict_subreg_cfg();
    ReconstructRtlLiveness(&neg_no_notes, o2_prof,
                           {.reload_completed = true, .update_reg_notes = false});
    EXPECT_EQ(neg.sideband.basic_block_live_at_start,
              neg_no_notes.sideband.basic_block_live_at_start);
  }
}

TEST(RtlLivenessTest, PartialDiSubregAndCrossBankSfReloadPreserveLiveDiPairWords) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // 1. Narrowing `(set (subreg:SI (reg:DI 6 a2) 0) ...)` preserves `$a2` liveness
  //    when both words of `(6, 7)` are live and no `REG_NO_CONFLICT` is present
  //    (positive), whereas adding `REG_NO_CONFLICT` kills word 0 normally (negative);
  //    `update_reg_notes = false/true` remain liveness-invariant in both cases.
  auto make_subreg_cfg = [&](bool with_no_conflict) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 6 a2) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 7 a3) (reg:SI 5 a1))");
    cfg.rpo_blocks[0].AddPatternOnly(with_no_conflict
                                         ? "(set (subreg:SI (reg:DI 6 a2) 0) (reg:SI 8 t0)) "
                                           "(expr_list:REG_NO_CONFLICT (reg:SI 8 t0) (nil))"
                                         : "(set (subreg:SI (reg:DI 6 a2) 0) (reg:SI 8 t0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 6 a2))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:DI 2 v0))");
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };
  {
    RtlControlFlowGraph pos = make_subreg_cfg(/*with_no_conflict=*/false);
    ReconstructRtlLiveness(&pos, o2_prof, {.reload_completed = true, .update_reg_notes = true});
    EXPECT_EQ(pos.rpo_blocks[0].instructions[0].find("REG_UNUSED"), std::string::npos)
        << pos.FormatSummary();
    RtlControlFlowGraph pos_no_notes = make_subreg_cfg(/*with_no_conflict=*/false);
    ReconstructRtlLiveness(&pos_no_notes, o2_prof,
                           {.reload_completed = true, .update_reg_notes = false});
    EXPECT_EQ(pos.sideband.basic_block_live_at_start,
              pos_no_notes.sideband.basic_block_live_at_start);

    RtlControlFlowGraph neg = make_subreg_cfg(/*with_no_conflict=*/true);
    ReconstructRtlLiveness(&neg, o2_prof, {.reload_completed = true, .update_reg_notes = true});
    EXPECT_NE(neg.rpo_blocks[0].instructions[0].find("REG_UNUSED (reg:SI 6 a2)"), std::string::npos)
        << neg.FormatSummary();
    RtlControlFlowGraph neg_no_notes = make_subreg_cfg(/*with_no_conflict=*/true);
    ReconstructRtlLiveness(&neg_no_notes, o2_prof,
                           {.reload_completed = true, .update_reg_notes = false});
    EXPECT_EQ(neg.sideband.basic_block_live_at_start,
              neg_no_notes.sideband.basic_block_live_at_start);
  }

  // 2. Post-reload cross-bank `(set (reg:SF 6 a2) (reg:SF 32 $f0))` into a live
  //    32-bit `DImode` GPR pair preserves `$a2` liveness (positive), whereas a
  //    plain `SImode` destination kills `$a2` (negative), with `update_reg_notes`
  //    parity across both.
  auto make_cross_bank_cfg = [&](bool di_pair_consumer) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 6 a2) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 7 a3) (reg:SI 5 a1))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SF 6 a2) (reg:SF 32 $f0))");
    if (di_pair_consumer) {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 6 a2))");
      cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:DI 2 v0))");
    } else {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 6 a2))");
      cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    }
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };
  {
    RtlControlFlowGraph pos = make_cross_bank_cfg(/*di_pair_consumer=*/true);
    ReconstructRtlLiveness(&pos, o2_prof, {.reload_completed = true, .update_reg_notes = true});
    EXPECT_EQ(pos.rpo_blocks[0].instructions[0].find("REG_UNUSED"), std::string::npos)
        << pos.FormatSummary();
    RtlControlFlowGraph pos_no_notes = make_cross_bank_cfg(/*di_pair_consumer=*/true);
    ReconstructRtlLiveness(&pos_no_notes, o2_prof,
                           {.reload_completed = true, .update_reg_notes = false});
    EXPECT_EQ(pos.sideband.basic_block_live_at_start,
              pos_no_notes.sideband.basic_block_live_at_start);

    RtlControlFlowGraph neg = make_cross_bank_cfg(/*di_pair_consumer=*/false);
    ReconstructRtlLiveness(&neg, o2_prof, {.reload_completed = true, .update_reg_notes = true});
    EXPECT_NE(neg.rpo_blocks[0].instructions[0].find("REG_UNUSED (reg:SI 6 a2)"), std::string::npos)
        << neg.FormatSummary();
    RtlControlFlowGraph neg_no_notes = make_cross_bank_cfg(/*di_pair_consumer=*/false);
    ReconstructRtlLiveness(&neg_no_notes, o2_prof,
                           {.reload_completed = true, .update_reg_notes = false});
    EXPECT_EQ(neg.sideband.basic_block_live_at_start,
              neg_no_notes.sideband.basic_block_live_at_start);
  }

  // 3. Cross-block entry `SUBREG` (`B0 -> B1`): the non-kill reset must run in
  //    BOTH the fixed-point relaxation loop (`final_pass == false`) and
  //    `final_pass == true`, independent of `update_reg_notes`, so B1's
  //    `basic_block_live_at_start[1]` retains both words `(6, 7)` (positive)
  //    and drops `6` when `REG_NO_CONFLICT` is present (negative).
  auto make_cross_block_cfg = [&](bool with_no_conflict) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 6 a2) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 7 a3) (reg:SI 5 a1))");
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].AddPatternOnly(with_no_conflict
                                         ? "(set (subreg:SI (reg:DI 6 a2) 0) (reg:SI 8 t0)) "
                                           "(expr_list:REG_NO_CONFLICT (reg:SI 8 t0) (nil))"
                                         : "(set (subreg:SI (reg:DI 6 a2) 0) (reg:SI 8 t0))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 6 a2))");
    cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:DI 2 v0))");
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    return cfg;
  };
  {
    RtlControlFlowGraph pos = make_cross_block_cfg(/*with_no_conflict=*/false);
    ReconstructRtlLiveness(&pos, o2_prof, {.reload_completed = true, .update_reg_notes = true});
    ASSERT_TRUE(pos.sideband.basic_block_live_at_start.contains(1));
    EXPECT_TRUE(pos.sideband.basic_block_live_at_start.at(1).contains(6));
    EXPECT_TRUE(pos.sideband.basic_block_live_at_start.at(1).contains(7));
    EXPECT_EQ(pos.rpo_blocks[0].instructions[0].find("REG_UNUSED"), std::string::npos)
        << pos.FormatSummary();
    RtlControlFlowGraph pos_no_notes = make_cross_block_cfg(/*with_no_conflict=*/false);
    ReconstructRtlLiveness(&pos_no_notes, o2_prof,
                           {.reload_completed = true, .update_reg_notes = false});
    EXPECT_EQ(pos.sideband.basic_block_live_at_start,
              pos_no_notes.sideband.basic_block_live_at_start);

    RtlControlFlowGraph neg = make_cross_block_cfg(/*with_no_conflict=*/true);
    ReconstructRtlLiveness(&neg, o2_prof, {.reload_completed = true, .update_reg_notes = true});
    ASSERT_TRUE(neg.sideband.basic_block_live_at_start.contains(1));
    EXPECT_FALSE(neg.sideband.basic_block_live_at_start.at(1).contains(6));
    EXPECT_TRUE(neg.sideband.basic_block_live_at_start.at(1).contains(7));
    EXPECT_NE(neg.rpo_blocks[0].instructions[0].find("REG_UNUSED (reg:SI 6 a2)"), std::string::npos)
        << neg.FormatSummary();
    RtlControlFlowGraph neg_no_notes = make_cross_block_cfg(/*with_no_conflict=*/true);
    ReconstructRtlLiveness(&neg_no_notes, o2_prof,
                           {.reload_completed = true, .update_reg_notes = false});
    EXPECT_EQ(neg.sideband.basic_block_live_at_start,
              neg_no_notes.sideband.basic_block_live_at_start);
  }

  // 4. `SEQUENCE` delay-slot cross-bank `SFmode` output reload into a live
  //    32-bit `DImode` GPR pair (`func_di_pairs` forwarded to sequence
  //    `StepSingleInsnBackward` calls).
  {
    auto make_seq_cfg = [&](bool di_pair_consumer) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;
      cfg.rpo_blocks.resize(2);
      cfg.rpo_blocks[0].id = 0;
      cfg.rpo_blocks[0].successors = {1};
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 6 a2) (reg:SI 4 a0))");
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 7 a3) (reg:SI 5 a1))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(sequence[ (jump_insn (set (pc) (label_ref L1))) "
          "(insn (set (reg:SF 6 a2) (reg:SF 32 $f0))) ] )");
      cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

      cfg.rpo_blocks[1].id = 1;
      cfg.rpo_blocks[1].has_label = true;
      cfg.rpo_blocks[1].predecessors = {0};
      if (di_pair_consumer) {
        cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 6 a2))");
        cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:DI 2 v0))");
      } else {
        cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 6 a2))");
        cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
      }
      cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();
      return cfg;
    };
    RtlControlFlowGraph pos = make_seq_cfg(/*di_pair_consumer=*/true);
    ReconstructRtlLiveness(&pos, o2_prof, {.reload_completed = true, .update_reg_notes = true});
    EXPECT_EQ(pos.rpo_blocks[0].instructions[0].find("REG_UNUSED"), std::string::npos)
        << pos.FormatSummary();
    RtlControlFlowGraph neg = make_seq_cfg(/*di_pair_consumer=*/false);
    ReconstructRtlLiveness(&neg, o2_prof, {.reload_completed = true, .update_reg_notes = true});
    EXPECT_NE(neg.rpo_blocks[0].instructions[0].find("REG_UNUSED (reg:SI 6 a2)"), std::string::npos)
        << neg.FormatSummary();
  }

  // 5. Negative (`live_di_pairs` vs unrelated function-wide `DImode` pair):
  //    `(set (reg:SF 5 a1) (reg:SF 32 $f0))` preparing a float call argument
  //    ahead of `(call ... (use (reg:SI 4 a0)) (use (reg:SF 5 a1)))` MUST still
  //    kill `$a1` (5) even when `(reg:DI 4 a0)` appears in another block.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DI 4 a0) (mem:DI (reg:SI 16 s0)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:DI (reg:SI 17 s1)) (reg:DI 4 a0))");
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 16 s0))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SF 5 a1) (reg:SF 32 $f0))");
    cfg.rpo_blocks[1].AddPatternOnly("(call (mem:QI (symbol_ref:SI (\"cb\"))) (const_int 16))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks[1].rtl_insns[2].has_explicit_call_fusage = true;
    cfg.rpo_blocks[1].rtl_insns[2].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSf, 5)),
    };

    RtlControlFlowGraph with_notes = cfg;
    ReconstructRtlLiveness(&with_notes, o2_prof,
                           {.reload_completed = true, .update_reg_notes = true});
    ASSERT_TRUE(with_notes.sideband.basic_block_live_at_start.contains(1));
    EXPECT_FALSE(with_notes.sideband.basic_block_live_at_start.at(1).contains(5))
        << with_notes.FormatSummary();

    RtlControlFlowGraph ref = cfg;
    RecomputePostReloadLiveAtStart(&ref, o2_prof);
    EXPECT_EQ(with_notes.sideband.basic_block_live_at_start,
              ref.sideband.basic_block_live_at_start);
  }

  // 6. Consecutive non-`REG_NO_CONFLICT` subword writes (`flow.c:1943-1958,
  //    2599-2625`, `sched.c:2293-2325` `subreg_p = 1`) to both words of a live
  //    `(reg:DI 8 t0)` without an enclosing `(clobber (reg:DI 8 t0))` must NOT
  //    kill `$8/$9` or attach a spurious `REG_DEAD (reg:DI 8 t0)` to an earlier
  //    read, whereas adding `REG_NO_CONFLICT` (`optabs.c:2485-2525`) DOES kill
  //    both words.
  {
    auto make_two_word_subreg_cfg = [&](bool with_no_conflict) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kSched2;
      cfg.rpo_blocks.resize(1);
      cfg.rpo_blocks[0].id = 0;
      const std::string nc =
          with_no_conflict ? " (expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil))" : "";
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 5 a1) (subreg:SI (reg:DI 8 t0) 1))");
      cfg.rpo_blocks[0].AddPatternOnly("(set (subreg:SI (reg:DI 8 t0) 0) (reg:SI 4 a0))" + nc);
      cfg.rpo_blocks[0].AddPatternOnly("(set (subreg:SI (reg:DI 8 t0) 1) (reg:SI 5 a1))" + nc);
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 8 t0))");
      cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:DI 2 v0))");
      cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
      return cfg;
    };
    RtlControlFlowGraph no_nc = make_two_word_subreg_cfg(/*with_no_conflict=*/false);
    ReconstructRtlLiveness(&no_nc, o2_prof, {.reload_completed = true, .update_reg_notes = true});
    EXPECT_EQ(no_nc.rpo_blocks[0].instructions[0].find("REG_DEAD"), std::string::npos)
        << no_nc.FormatSummary();
    RtlControlFlowGraph with_nc = make_two_word_subreg_cfg(/*with_no_conflict=*/true);
    ReconstructRtlLiveness(&with_nc, o2_prof, {.reload_completed = true, .update_reg_notes = true});
    EXPECT_NE(with_nc.rpo_blocks[0].instructions[0].find("REG_DEAD (reg:DI 8 t0)"),
              std::string::npos)
        << with_nc.FormatSummary();
  }
}

TEST(RtlLivenessTest, MarkUsedRegsWideDeathOnSingleWordDestReuseRespectsSched2) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  auto run_reuse_case = [&](int dest_word_k, const CompilationProfile& prof,
                            bool sibling_live_after) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    const std::string dst_reg = (dest_word_k == 0) ? "(reg:SI 8 t0)" : "(reg:SI 9 t1)";
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (reg:SI 4 a0)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set " + dst_reg + " (truncate:SI (reg:DI 8 t0)))");
    if (sibling_live_after) {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 8 t0))");
      cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:DI 2 v0))");
    } else {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) " + dst_reg + ")");
      cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    }
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    ReconstructRtlLiveness(&cfg, prof, {.reload_completed = true, .update_reg_notes = true});
    return cfg.rpo_blocks[0].instructions[1];
  };

  // Positive (`k == 0`, `runs_sched2 == true`): retains full wide `REG_DEAD (reg:DI 8 t0)`.
  {
    const std::string insn = run_reuse_case(/*dest_word_k=*/0, o2_prof,
                                            /*sibling_live_after=*/false);
    EXPECT_NE(insn.find("REG_DEAD (reg:DI 8 t0)"), std::string::npos) << insn;
  }

  // Negative (`k == 1`, `runs_sched2 == true`): `sched2` does NOT retain full
  // wide `REG_DEAD` on high-word reuse (`k == 1`); emits only narrow word-0 death.
  {
    const std::string insn = run_reuse_case(/*dest_word_k=*/1, o2_prof,
                                            /*sibling_live_after=*/false);
    EXPECT_EQ(insn.find("REG_DEAD (reg:DI 8 t0)"), std::string::npos) << insn;
    EXPECT_NE(insn.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << insn;
  }

  // Positive (`k == 1`, `runs_sched2 == false`): under `-O1`, `alter_reg`
  // retains full wide `REG_DEAD (reg:DI 8 t0)` for both `k == 0` and `k == 1`.
  {
    const std::string insn = run_reuse_case(/*dest_word_k=*/1, o1_prof,
                                            /*sibling_live_after=*/false);
    EXPECT_NE(insn.find("REG_DEAD (reg:DI 8 t0)"), std::string::npos) << insn;
  }

  // Negative (`k == 0`, sibling word live after): emits NO `REG_DEAD`.
  {
    const std::string insn = run_reuse_case(/*dest_word_k=*/0, o2_prof,
                                            /*sibling_live_after=*/true);
    EXPECT_EQ(insn.find("REG_DEAD"), std::string::npos) << insn;
  }
}

TEST(RtlLivenessTest, ComputeNaturalLoopBlockIntervalsPositiveAndNegative) {
  // Positive: nested natural loops `B1..B3` (outer) and `B2..B3` (inner)
  // with exit `B4` produce intervals `{(1, 3), (2, 3)}` sorted by
  // `(header asc, max_body desc)`.
  {
    RtlControlFlowGraph cfg;
    cfg.rpo_blocks.resize(5);
    for (size_t i = 0; i < 5; ++i) cfg.rpo_blocks[i].id = static_cast<int>(i);
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[3].successors = {2, 1, 4};
    const std::vector<std::pair<size_t, size_t>> expected = {{1, 3}, {2, 3}};
    EXPECT_EQ(ComputeNaturalLoopBlockIntervals(cfg), expected);
    EXPECT_EQ(ComputeNaturalLoopBlockDepths(cfg), (std::vector<int>{1, 2, 3, 3, 1}));
  }

  // Positive 2: bottom-tested rotated loop (`B0 -> B3`, `B3 -> {B1, B4}`,
  // `B1 -> B2 -> B3`) has dominating header `B3 == max_b` with contiguous body
  // `[1, 3]` and produces interval `(1, 3)`.
  {
    RtlControlFlowGraph cfg;
    cfg.rpo_blocks.resize(5);
    for (size_t i = 0; i < 5; ++i) cfg.rpo_blocks[i].id = static_cast<int>(i);
    cfg.rpo_blocks[0].successors = {3};
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[3].successors = {1, 4};
    const std::vector<std::pair<size_t, size_t>> expected = {{1, 3}};
    EXPECT_EQ(ComputeNaturalLoopBlockIntervals(cfg), expected);
    EXPECT_EQ(ComputeNaturalLoopBlockDepths(cfg), (std::vector<int>{1, 2, 2, 2, 1}));
  }

  // Negative 1: acyclic diamond CFG yields no loop intervals.
  {
    RtlControlFlowGraph cfg;
    cfg.rpo_blocks.resize(4);
    for (size_t i = 0; i < 4; ++i) cfg.rpo_blocks[i].id = static_cast<int>(i);
    cfg.rpo_blocks[0].successors = {1, 2};
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[2].successors = {3};
    EXPECT_TRUE(ComputeNaturalLoopBlockIntervals(cfg).empty());
  }

  // Negative 2: unreachable self-loop is ignored by dominator back-edge scan.
  {
    RtlControlFlowGraph cfg;
    cfg.rpo_blocks.resize(3);
    for (size_t i = 0; i < 3; ++i) cfg.rpo_blocks[i].id = static_cast<int>(i);
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[2].successors = {2};
    EXPECT_TRUE(ComputeNaturalLoopBlockIntervals(cfg).empty());
  }

  // Positive 3 (2-entry rotated bottom-tested loop): preheader `B0` enters
  // both top of body `B1` and bottom conditional test `B3`, `B1 -> B2 -> B3`,
  // `B3 -> {B1, B4}`, with no external jump into interior `B2` -> emits `(1, 3)`.
  {
    RtlControlFlowGraph cfg;
    cfg.rpo_blocks.resize(5);
    for (size_t i = 0; i < 5; ++i) cfg.rpo_blocks[i].id = static_cast<int>(i);
    cfg.rpo_blocks[0].successors = {1, 3};
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[3].successors = {1, 4};
    const std::vector<std::pair<size_t, size_t>> expected = {{1, 3}};
    EXPECT_EQ(ComputeNaturalLoopBlockIntervals(cfg), expected);
  }

  // Negative 3 (2-entry cycle with external jump into interior `B2` or
  // unconditional latch `B3 -> {B1}`): rejected.
  {
    RtlControlFlowGraph ext_mid;
    ext_mid.rpo_blocks.resize(5);
    for (size_t i = 0; i < 5; ++i) ext_mid.rpo_blocks[i].id = static_cast<int>(i);
    ext_mid.rpo_blocks[0].successors = {1, 2, 3};
    ext_mid.rpo_blocks[1].successors = {2};
    ext_mid.rpo_blocks[2].successors = {3};
    ext_mid.rpo_blocks[3].successors = {1, 4};
    EXPECT_TRUE(ComputeNaturalLoopBlockIntervals(ext_mid).empty());

    RtlControlFlowGraph uncond_latch;
    uncond_latch.rpo_blocks.resize(4);
    for (size_t i = 0; i < 4; ++i) uncond_latch.rpo_blocks[i].id = static_cast<int>(i);
    uncond_latch.rpo_blocks[0].successors = {1, 3};
    uncond_latch.rpo_blocks[1].successors = {2};
    uncond_latch.rpo_blocks[2].successors = {3};
    uncond_latch.rpo_blocks[3].successors = {1};
    EXPECT_TRUE(ComputeNaturalLoopBlockIntervals(uncond_latch).empty());
  }

  // Positive 4 (bottom-tested dominator loop with interior early exit):
  // `B0 -> B3`, `B3 -> {B1, B4}`, `B1 -> {B2, B3}`, `B2 -> B4` (early exit `B2`
  // entered only from within `[1, 3]`) -> emits `(1, 3)`.
  {
    RtlControlFlowGraph cfg;
    cfg.rpo_blocks.resize(5);
    for (size_t i = 0; i < 5; ++i) cfg.rpo_blocks[i].id = static_cast<int>(i);
    cfg.rpo_blocks[0].successors = {3};
    cfg.rpo_blocks[1].successors = {2, 3};
    cfg.rpo_blocks[2].successors = {4};
    cfg.rpo_blocks[3].successors = {1, 4};
    const std::vector<std::pair<size_t, size_t>> expected = {{1, 3}};
    EXPECT_EQ(ComputeNaturalLoopBlockIntervals(cfg), expected);
  }

  // Positive 5 vs Negative 4 (`stmt.c` structured `while (1)` vs backward
  // `goto` loops): a contiguous unconditional-latch loop `(1, 2)` is retained,
  // whereas a non-contiguous unconditional-latch loop past exit block `B3` or
  // an outer loop whose sole back-edge sits strictly inside an inner loop
  // (`B2 -> B1` inside inner `[2, 3]`) is rejected while inner `[2, 3]` stays.
  {
    RtlControlFlowGraph while1_cfg;
    while1_cfg.rpo_blocks.resize(4);
    for (size_t i = 0; i < 4; ++i) while1_cfg.rpo_blocks[i].id = static_cast<int>(i);
    while1_cfg.rpo_blocks[0].successors = {1};
    while1_cfg.rpo_blocks[1].successors = {2, 3};
    while1_cfg.rpo_blocks[2].successors = {1};
    EXPECT_EQ(ComputeNaturalLoopBlockIntervals(while1_cfg),
              (std::vector<std::pair<size_t, size_t>>{{1, 2}}));

    RtlControlFlowGraph cold_goto_cfg;
    cold_goto_cfg.rpo_blocks.resize(6);
    for (size_t i = 0; i < 6; ++i) cold_goto_cfg.rpo_blocks[i].id = static_cast<int>(i);
    cold_goto_cfg.rpo_blocks[0].successors = {1};
    cold_goto_cfg.rpo_blocks[1].successors = {2, 3};
    cold_goto_cfg.rpo_blocks[2].successors = {4, 3};
    cold_goto_cfg.rpo_blocks[3].successors = {5};
    cold_goto_cfg.rpo_blocks[4].successors = {1};
    EXPECT_TRUE(ComputeNaturalLoopBlockIntervals(cold_goto_cfg).empty());

    RtlControlFlowGraph inner_goto_cfg;
    inner_goto_cfg.rpo_blocks.resize(5);
    for (size_t i = 0; i < 5; ++i) inner_goto_cfg.rpo_blocks[i].id = static_cast<int>(i);
    inner_goto_cfg.rpo_blocks[0].successors = {1};
    inner_goto_cfg.rpo_blocks[1].successors = {2, 4};
    inner_goto_cfg.rpo_blocks[2].successors = {1, 3};
    inner_goto_cfg.rpo_blocks[3].successors = {2, 4};
    EXPECT_EQ(ComputeNaturalLoopBlockIntervals(inner_goto_cfg),
              (std::vector<std::pair<size_t, size_t>>{{2, 3}}));
  }

  // Positive 6 vs Negative 5 (2-entry rotated bottom-tested loop whose
  // preheader enters the immediate `VTOP` comparison setup block `u - 1`):
  // when `B0 -> {B1, B4}`, `B1 -> B2`, `B2 -> B3 -> B4 -> B5 -> {B2, B6}`
  // (`h = 2, u = 5 >= h + 3`, `B4` has unique succ `B5` and interior in-loop
  // pred `B3`, and preheader `B0` does not also target `B2`), emits `(2, 5)`.
  // Rejects when `B0` also targets `B2`, when a post-loop block `B6` enters
  // `B4`, or when `B0` jumps into an earlier interior block `B3 < u - 1`.
  {
    auto make_vtop_cfg = []() {
      RtlControlFlowGraph cfg;
      cfg.rpo_blocks.resize(7);
      for (size_t i = 0; i < 7; ++i) cfg.rpo_blocks[i].id = static_cast<int>(i);
      cfg.rpo_blocks[0].successors = {1, 4};
      cfg.rpo_blocks[1].successors = {2};
      cfg.rpo_blocks[2].successors = {3};
      cfg.rpo_blocks[3].successors = {4};
      cfg.rpo_blocks[4].successors = {5};
      cfg.rpo_blocks[5].successors = {2, 6};
      return cfg;
    };
    EXPECT_EQ(ComputeNaturalLoopBlockIntervals(make_vtop_cfg()),
              (std::vector<std::pair<size_t, size_t>>{{2, 5}}));

    RtlControlFlowGraph targets_both = make_vtop_cfg();
    targets_both.rpo_blocks[0].successors = {2, 4};
    EXPECT_TRUE(ComputeNaturalLoopBlockIntervals(targets_both).empty());

    RtlControlFlowGraph post_loop_entry;
    post_loop_entry.rpo_blocks.resize(8);
    for (size_t i = 0; i < 8; ++i) post_loop_entry.rpo_blocks[i].id = static_cast<int>(i);
    post_loop_entry.rpo_blocks[0].successors = {1, 6};
    post_loop_entry.rpo_blocks[1].successors = {2};
    post_loop_entry.rpo_blocks[2].successors = {3};
    post_loop_entry.rpo_blocks[3].successors = {4};
    post_loop_entry.rpo_blocks[4].successors = {5};
    post_loop_entry.rpo_blocks[5].successors = {2, 7};
    post_loop_entry.rpo_blocks[6].successors = {4};
    EXPECT_TRUE(ComputeNaturalLoopBlockIntervals(post_loop_entry).empty());

    RtlControlFlowGraph earlier_interior = make_vtop_cfg();
    earlier_interior.rpo_blocks[0].successors = {1, 3};
    EXPECT_TRUE(ComputeNaturalLoopBlockIntervals(earlier_interior).empty());
  }
}

TEST(RtlLivenessTest, PostReloadTerminalReturnUseRegDeadPositiveAndNegative) {
  // Mirrors `flow.c:1020-1075, 2505-2534`: post-reload liveness marks an
  // explicit terminal `(use (reg/i:M ret_reg))` with `(REG_DEAD (reg/i:M ret_reg))`
  // when no epilogue delay slot follows the block (positive), and omits
  // `REG_DEAD` when the block exits through an epilogue delay slot (negative).
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto run_case = [&](std::optional<std::string> epilogue_delay_pattern) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.epilogue_delay_pattern = std::move(epilogue_delay_pattern);
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    ReconstructRtlLiveness(
        &cfg, o2_prof,
        {.reload_completed = true, .include_epilogue_delay_slot = true, .update_reg_notes = true});
    return cfg.rpo_blocks[0].instructions[1];
  };

  // Positive: no epilogue delay slot -> terminal `USE` receives `REG_DEAD`.
  EXPECT_EQ(run_case(std::nullopt),
            "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  // Negative: epilogue delay slot present -> `USE` keeps `$v0` live into epilogue.
  EXPECT_EQ(run_case("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 16)))"),
            "(use (reg/i:SI 2 v0))");
}

TEST(RtlLivenessTest, CanonicalizePreservesUnusedBeforeDeadOnlyWhenSchedNoteOrderFalse) {
  // Mirrors `combine.c:2134-2160` (`i3_subst_into_i2`) vs `sched.c:2779-3018`:
  // when `sched_note_order == false` (no `sched1`), `CanonicalizeInsnLivenessNoteOrder`
  // preserves pre-existing `REG_UNUSED`-before-`REG_DEAD` partition (positive),
  // whereas `sched_note_order == true` moves `REG_DEAD` ahead of `REG_UNUSED`
  // (negative).
  const std::string input =
      "(parallel[ (set (reg/i:SI 2 v0) (fix:SI (reg:DF 44 $f12))) "
      "(clobber (scratch:SI)) (clobber (scratch:DF)) ] ) "
      "(expr_list:REG_UNUSED (scratch:DF) (expr_list:REG_UNUSED (scratch:SI) "
      "(expr_list:REG_DEAD (reg:DF 44 $f12) (nil))))";

  auto run_canon = [&](bool sched_note_order) {
    auto parsed = ParsePatternAndNotes(input);
    EXPECT_TRUE(parsed.ok());
    CanonicalizeInsnLivenessNoteOrder(&*parsed, sched_note_order, /*gp64=*/false, /*fp64=*/false,
                                      /*reload_completed=*/false);
    return parsed->ToGccPrintRtlString();
  };

  const std::string pos = run_canon(/*sched_note_order=*/false);
  EXPECT_LT(pos.find("REG_UNUSED (scratch:SI)"), pos.find("REG_DEAD (reg:DF 44 $f12)")) << pos;

  const std::string neg = run_canon(/*sched_note_order=*/true);
  EXPECT_LT(neg.find("REG_DEAD (reg:DF 44 $f12)"), neg.find("REG_UNUSED (scratch:DF)")) << neg;
}

}  // namespace
}  // namespace rom_nom_nom::lifter
