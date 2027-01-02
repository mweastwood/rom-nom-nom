#include "lifter/stages_0_6_pipeline.h"

#include <array>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "core/rtl_cfg.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/right_inverse_verifier.h"
#include "gcc_harness/subfunction_inverse_provider.h"
#include "gtest/gtest.h"
#include "lifter/cumulative_lift_chain.h"
#include "lifter/local_alloc_model.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/pipeline_search.h"

namespace rom_nom_nom::lifter {
namespace {

using ::rom_nom_nom::gcc_harness::FunctionCompilationTrace;
using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;

class Stages0To6PipelineTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    gcc_ctx = new GccContext();
    hooks = new FunctionHooks(gcc_ctx);
  }

  static void TearDownTestSuite() {
    delete hooks;
    hooks = nullptr;
    delete gcc_ctx;
    gcc_ctx = nullptr;
  }

  FunctionCompilationTrace CompileTrace(std::string_view src, std::string_view func_name,
                                        int opt_level,
                                        const std::vector<std::string>& extra_flags = {}) const {
    const std::string opt_flag = "-O" + std::to_string(opt_level);
    std::vector<std::string> c_flags = {opt_flag, "-mips2", "-mcpu=r4000", "-Wa,-g"};
    c_flags.insert(c_flags.end(), extra_flags.begin(), extra_flags.end());
    gcc_ctx->BeginFunction(func_name);
    hooks->ApplyCompilationProfile({.optimize_level = opt_level, .c_flags = c_flags});
    regclass_init();
    return hooks->TraceForwardCompilation(src, func_name, c_flags, func_name);
  }

  static GccContext* gcc_ctx;
  static FunctionHooks* hooks;
};

GccContext* Stages0To6PipelineTest::gcc_ctx = nullptr;
FunctionHooks* Stages0To6PipelineTest::hooks = nullptr;

TEST_F(Stages0To6PipelineTest, MatchesSequentialPass00To06ChainAcrossO0O1O2) {
  constexpr std::string_view kSrc = R"(
int stages06_probe(int a, int b, int n) {
  int acc = (a ^ 0x35) + b;
  int i;
  for (i = 0; i < n; ++i) {
    if ((acc & 1) != 0) {
      acc = (acc >> 1) + a;
    } else {
      acc = (acc << 1) - b;
    }
  }
  return acc;
}
)";

  constexpr std::array<std::pair<PipelineStage, RtlPassKind>, 7> kStageToPass = {{
      {PipelineStage::kStage0FinalAndGas, RtlPassKind::kDbr},
      {PipelineStage::kStage1DbrSchedule, RtlPassKind::kJump2},
      {PipelineStage::kStage2Jump2CrossJump, RtlPassKind::kSched2},
      {PipelineStage::kStage3Sched2PostReload, RtlPassKind::kGreg},
      {PipelineStage::kStage4GregReload, RtlPassKind::kLreg},
      {PipelineStage::kStage5LregLocalAlloc, RtlPassKind::kSched},
      {PipelineStage::kStage6Sched1PreAlloc, RtlPassKind::kCombine},
  }};
  constexpr std::array<std::pair<PipelineStage, RtlPassKind>, 8> kStage0To7Pass = {{
      {PipelineStage::kStage0FinalAndGas, RtlPassKind::kDbr},
      {PipelineStage::kStage1DbrSchedule, RtlPassKind::kJump2},
      {PipelineStage::kStage2Jump2CrossJump, RtlPassKind::kSched2},
      {PipelineStage::kStage3Sched2PostReload, RtlPassKind::kGreg},
      {PipelineStage::kStage4GregReload, RtlPassKind::kLreg},
      {PipelineStage::kStage5LregLocalAlloc, RtlPassKind::kSched},
      {PipelineStage::kStage6Sched1PreAlloc, RtlPassKind::kCombine},
      {PipelineStage::kStage7Combine, RtlPassKind::kFlow},
  }};

  struct FlagProfileCase {
    std::string label;
    int opt_level;
    std::vector<std::string> extra_flags;
  };
  const std::vector<FlagProfileCase> cases = {
      {"O0", 0, {}},
      {"O1", 1, {}},
      {"O2", 2, {}},
      {"O3", 3, {}},
      {"O2_no_dbr", 2, {"-fno-delayed-branch"}},
      {"O2_no_sched1", 2, {"-fno-schedule-insns"}},
      {"O2_no_sched2", 2, {"-fno-schedule-insns2"}},
  };

  for (const FlagProfileCase& tc : cases) {
    SCOPED_TRACE("profile=" + tc.label);
    const FunctionCompilationTrace trace =
        CompileTrace(kSrc, "stages06_probe", tc.opt_level, tc.extra_flags);
    ASSERT_FALSE(trace.stage0_input.machine_words.empty());

    const CumulativeLiftChain seq_chain =
        LiftCumulativeChain(trace.stage0_input, RtlPassKind::kCombine);
    ASSERT_TRUE(seq_chain.Ok()) << seq_chain.failure_stage;

    const PipelineSolver solver = MakeStages0To6PipelineSolver(seq_chain.effective_profile);
    const PipelineSearchResult solved = solver.SolveFromStage0(trace.stage0_input);
    ASSERT_TRUE(solved.ok) << solved.last_conflict.reason;
    EXPECT_EQ(solved.stats.backtracks, 0u);
    EXPECT_EQ(solved.stats.stage_evals, 7u);
    EXPECT_EQ(solved.stats.nogood_prunes, 0u);

    // Final `kCombine` CFG and every intermediate stage CFG match the sequential chain bit-for-bit.
    const RtlControlFlowGraph& seq_final = seq_chain.stages.at(RtlPassKind::kCombine);
    EXPECT_TRUE(solved.final_cfg.CompareAgainst(seq_final).MatchesExactly())
        << solved.final_cfg.CompareAgainst(seq_final).mismatch_detail;
    EXPECT_EQ(solved.final_cfg.sideband, seq_final.sideband);

    for (const auto& [stage, pass] : kStageToPass) {
      ASSERT_TRUE(solved.stage_cfgs.contains(stage));
      const RtlControlFlowGraph& got = solved.stage_cfgs.at(stage);
      const RtlControlFlowGraph& exp = seq_chain.stages.at(pass);
      EXPECT_TRUE(got.CompareAgainst(exp).MatchesExactly())
          << "stage=" << PipelineStageName(stage) << ": "
          << got.CompareAgainst(exp).mismatch_detail;
      EXPECT_EQ(got.sideband, exp.sideband);
    }

    // `SolveFromCfg` starting from Stage 0's `.12.dbr` output produces the same final CFG.
    const PipelineSearchResult from_dbr =
        solver.SolveFromCfg(seq_chain.stages.at(RtlPassKind::kDbr));
    ASSERT_TRUE(from_dbr.ok) << from_dbr.last_conflict.reason;
    EXPECT_EQ(from_dbr.stats.backtracks, 0u);
    EXPECT_EQ(from_dbr.stats.stage_evals, 6u);
    EXPECT_TRUE(from_dbr.final_cfg.CompareAgainst(seq_final).MatchesExactly());
    EXPECT_EQ(from_dbr.final_cfg.sideband, seq_final.sideband);

    // Extending target to `RtlPassKind::kFlow` runs all 8 stages (Stages 0..7).
    const CumulativeLiftChain flow_chain =
        LiftCumulativeChain(trace.stage0_input, RtlPassKind::kFlow);
    ASSERT_TRUE(flow_chain.Ok()) << flow_chain.failure_stage;
    const PipelineSolver flow_solver =
        MakeStages0To6PipelineSolver(flow_chain.effective_profile, RtlPassKind::kFlow);
    const PipelineSearchResult flow_solved = flow_solver.SolveFromStage0(trace.stage0_input);
    ASSERT_TRUE(flow_solved.ok) << flow_solved.last_conflict.reason;
    EXPECT_EQ(flow_solved.stats.backtracks, 0u);
    EXPECT_EQ(flow_solved.stats.stage_evals, 8u);
    EXPECT_EQ(flow_solved.final_cfg.pass, RtlPassKind::kFlow);
    for (const auto& [stage, pass] : kStage0To7Pass) {
      ASSERT_TRUE(flow_solved.stage_cfgs.contains(stage));
      const RtlControlFlowGraph& got = flow_solved.stage_cfgs.at(stage);
      const RtlControlFlowGraph& exp = flow_chain.stages.at(pass);
      EXPECT_TRUE(got.CompareAgainst(exp).MatchesExactly())
          << "stage=" << PipelineStageName(stage) << ": "
          << got.CompareAgainst(exp).mismatch_detail;
      EXPECT_EQ(got.sideband, exp.sideband);
    }
  }
}

TEST_F(Stages0To6PipelineTest, SupportsAllTargetPassPrefixes) {
  constexpr std::string_view kSrc = R"(
int stages06_prefix_probe(int a, int b) {
  int x = (a * 3) + (b ^ 7);
  if (x > 10) {
    return x - a;
  }
  return x + b;
}
)";
  const FunctionCompilationTrace trace =
      CompileTrace(kSrc, "stages06_prefix_probe", /*opt_level=*/2);
  ASSERT_FALSE(trace.stage0_input.machine_words.empty());

  constexpr std::array<std::pair<RtlPassKind, size_t>, 8> kTargets = {{
      {RtlPassKind::kDbr, 1},
      {RtlPassKind::kJump2, 2},
      {RtlPassKind::kSched2, 3},
      {RtlPassKind::kGreg, 4},
      {RtlPassKind::kLreg, 5},
      {RtlPassKind::kSched, 6},
      {RtlPassKind::kCombine, 7},
      {RtlPassKind::kFlow, 8},
  }};
  for (const auto& [target_pass, expected_stages] : kTargets) {
    SCOPED_TRACE(static_cast<int>(target_pass));
    const CumulativeLiftChain chain = LiftCumulativeChain(trace.stage0_input, target_pass);
    ASSERT_TRUE(chain.Ok()) << chain.failure_stage;
    EXPECT_EQ(chain.stages.size(), expected_stages);
    ASSERT_TRUE(chain.stages.contains(target_pass));

    const PipelineSolver solver =
        MakeStages0To6PipelineSolver(chain.effective_profile, target_pass);
    const PipelineSearchResult solved = solver.SolveFromStage0(trace.stage0_input);
    ASSERT_TRUE(solved.ok) << solved.last_conflict.reason;
    EXPECT_EQ(solved.stage_cfgs.size(), expected_stages);
    EXPECT_EQ(solved.final_cfg.pass, target_pass);
    EXPECT_TRUE(solved.final_cfg.CompareAgainst(chain.stages.at(target_pass)).MatchesExactly());
  }
}

TEST_F(Stages0To6PipelineTest, RejectsEmptyStage0Input) {
  const CompilationProfile profile{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const PipelineSolver solver = MakeStages0To6PipelineSolver(profile);
  const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{});
  EXPECT_FALSE(res.ok);
  EXPECT_EQ(res.last_conflict.failing_stage, PipelineStage::kStage0FinalAndGas);
  EXPECT_EQ(res.stats.backtracks, 0u);
  EXPECT_EQ(res.stats.stage_evals, 1u);
}

TEST_F(Stages0To6PipelineTest, BacktracksStage1ChoiceOnStage6Sched1Conflict) {
  // Loop-latch `.12.dbr` CFG where Stage 1's fast-path `alt = 0` places
  // `[t0 = a0 << 1; v0 += 1; bne]` (achievable in `kSched2`, NOT in `kSched1`).
  // Stage 6's `kSched1` replay check emits a block-scoped conflict witness on
  // block 1, driving `PipelineSolver` to backtrack Stage 1 to the `ChoicePoint`
  // alternative `[v0 += 1; t0 = a0 << 1; bne]` (which is in
  // `Im(F_sched1) ∩ Im(F_sched2)`). Under `-fno-schedule-insns`, Stage 6 is
  // inactive and Stage 1's fast-path order is accepted with zero backtracks.
  auto make_blk = [](uint32_t id, bool has_label, std::vector<std::string> insns,
                     std::vector<size_t> succs) {
    RtlBasicBlock blk;
    blk.id = id;
    blk.has_label = has_label;
    blk.instructions = std::move(insns);
    blk.SyncRtlInsnsFromInstructions();
    blk.successors = std::move(succs);
    return blk;
  };
  RtlControlFlowGraph dbr_cfg;
  dbr_cfg.pass = RtlPassKind::kDbr;
  dbr_cfg.rpo_blocks = {
      make_blk(0, false, {"(set (reg:SI 2 v0) (const_int 0))"}, {1}),
      make_blk(1, true,
               {
                   "(set (reg:SI 8 t0) (ashift:SI (reg:SI 4 a0) (const_int 1)))",
                   "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 8 t0) "
                   "(const_int 0)) (label_ref L0) (pc)))) "
                   "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1))))])",
               },
               {1, 2}),
      make_blk(2, false,
               {
                   "(use (reg/i:SI 2 v0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
               },
               {}),
  };

  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const PipelineSearchResult solved_o2 =
      MakeStages0To6PipelineSolver(o2_prof, RtlPassKind::kCombine).SolveFromCfg(dbr_cfg);
  ASSERT_TRUE(solved_o2.ok) << solved_o2.last_conflict.reason;
  EXPECT_GT(solved_o2.stats.backtracks, 0u);
  const RtlControlFlowGraph& s1_o2 = solved_o2.stage_cfgs.at(PipelineStage::kStage1DbrSchedule);
  ASSERT_EQ(s1_o2.rpo_blocks[1].instructions.size(), 3u);
  EXPECT_EQ(s1_o2.rpo_blocks[1].instructions[0],
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
  EXPECT_EQ(s1_o2.rpo_blocks[1].instructions[1],
            "(set (reg:SI 8 t0) (ashift:SI (reg:SI 4 a0) (const_int 1)))");

  // Negative contrast: disabling `sched1` skips Stage 6 and never backtracks.
  const CompilationProfile no_s1_prof{
      .optimize_level = 2, .c_flags = {"-O2", "-fno-schedule-insns", "-mips2", "-mcpu=r4000"}};
  const PipelineSearchResult solved_no_s1 =
      MakeStages0To6PipelineSolver(no_s1_prof, RtlPassKind::kCombine).SolveFromCfg(dbr_cfg);
  ASSERT_TRUE(solved_no_s1.ok) << solved_no_s1.last_conflict.reason;
  EXPECT_EQ(solved_no_s1.stats.backtracks, 0u);
  const RtlControlFlowGraph& s1_no_s1 =
      solved_no_s1.stage_cfgs.at(PipelineStage::kStage1DbrSchedule);
  EXPECT_EQ(s1_no_s1.rpo_blocks[1].instructions[0],
            "(set (reg:SI 8 t0) (ashift:SI (reg:SI 4 a0) (const_int 1)))");
  EXPECT_EQ(s1_no_s1.rpo_blocks[1].instructions[1],
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
}

TEST_F(Stages0To6PipelineTest, BacktracksStage1FactoredChoicesOnStage3Sched2Conflict) {
  // Multi-site block with two disjoint `CALL_INSN` delay-slot segments: Stage 1
  // emits two factored per-site `ChoicePoint`s (`s1_simple_b1_s0` and
  // `s1_simple_b1_s1`), and Stage 3's `kSched2` replay check backtracks across
  // both sites until both delay-slot constants hoist into their load-delay
  // shadows.
  auto make_blk = [](uint32_t id, bool has_label, std::vector<std::string> insns,
                     std::vector<size_t> succs) {
    RtlBasicBlock blk;
    blk.id = id;
    blk.has_label = has_label;
    blk.instructions = std::move(insns);
    blk.SyncRtlInsnsFromInstructions();
    blk.successors = std::move(succs);
    return blk;
  };
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.sideband.frame_size_bytes = 32;
  cfg.sideband.outgoing_args_size = 16;
  cfg.sideband.saved_gpr_regnos = {16, 17, 31};
  cfg.sideband.is_leaf_function = false;
  cfg.sideband.basic_block_live_at_start[0] = {5, 16, 17, 29, 31};
  cfg.sideband.basic_block_live_at_start[1] = {5, 16, 17, 29, 31};
  cfg.rpo_blocks = {
      make_blk(0, false, {"(set (pc) (label_ref L0))"}, {1}),
      make_blk(1, true,
               {
                   "(set (reg:SI 4 a0) (mem:SI (reg:SI 16 s0)))",
                   "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
                   "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI (reg:SI 4 "
                   "a0)) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
                   "(insn (set (reg:SI 5 a1) (const_int 7)))])",
                   "(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 16 s0) (const_int 4))))",
                   "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 2)))",
                   "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI (reg:SI 4 "
                   "a0)) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
                   "(insn (set (reg:SI 5 a1) (const_int 9)))])",
                   "(use (reg/i:SI 2 v0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
               },
               {}),
  };
  for (RtlInsn& ri : cfg.rpo_blocks[1].rtl_insns) {
    if (ri.canonical_pattern.find("(call_insn ") != std::string::npos) {
      ri.has_explicit_call_fusage = true;
      ri.call_fusage = {RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 5))};
    }
  }

  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const PipelineSearchResult solved =
      MakeStages0To6PipelineSolver(o2_mips1, RtlPassKind::kGreg).SolveFromCfg(cfg);
  ASSERT_TRUE(solved.ok) << solved.last_conflict.reason;
  EXPECT_GT(solved.stats.backtracks, 0u);

  const RtlBasicBlock& s1_b1 =
      solved.stage_cfgs.at(PipelineStage::kStage1DbrSchedule).rpo_blocks[1];
  auto idx_of = [&s1_b1](std::string_view needle) -> int {
    for (size_t i = 0; i < s1_b1.instructions.size(); ++i) {
      if (s1_b1.instructions[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };
  EXPECT_LT(idx_of("(set (reg:SI 5 a1) (const_int 7))"),
            idx_of("(plus:SI (reg:SI 4 a0) (const_int 1))"));
  EXPECT_LT(idx_of("(set (reg:SI 5 a1) (const_int 9))"),
            idx_of("(plus:SI (reg:SI 4 a0) (const_int 2))"));
}

TEST_F(Stages0To6PipelineTest, BacktracksStage1RegDeadTransferOnRealCompiledFunction) {
  // Real GCC 2.7.2 `-O2 -mips2 -mcpu=r4000` function exercising live Stage 6
  // non-jump `REG_DEAD` conflict detection + Stage 1 `transfer_pass`
  // backtracking from Stage 0 machine words through `.06.combine`, verifying
  // bit-exact forward replay back to `.12.dbr`.
  constexpr std::string_view kSrc = R"(
union Raw64 {
  double d;
  long long q;
  unsigned int w[2];
  float f[2];
};
struct Atom {
  unsigned int tag;
  unsigned int flags;
  union Raw64 payload;
};
long long reg_dead_bt_probe(const struct Atom* in_atoms, struct Atom* out_atoms,
                            int count, double bias) {
  int i;
  int limit = count < 0 ? 0 : (count > 32 ? 32 : count);
  long long q_acc = 0LL;
  double d_acc = bias;
  for (i = 0; i < limit; ++i) {
    struct Atom cur = in_atoms[i];
    unsigned int kind = cur.tag & 3u;
    if (kind == 0u) {
      unsigned int hi = cur.payload.w[0];
      unsigned int lo = cur.payload.w[1];
      cur.payload.w[0] = hi ^ 0x80000000u;
      cur.payload.d = cur.payload.d * 0.5 + d_acc;
      d_acc += cur.payload.d;
      q_acc += (long long)(lo & 0xffffu);
    } else if (kind == 1u) {
      unsigned int hi = cur.payload.w[0];
      unsigned int lo = cur.payload.w[1];
      cur.payload.q = (cur.payload.q << 3) ^ ((long long)hi - (long long)lo);
      q_acc += cur.payload.q;
    } else if (kind == 2u) {
      float f0 = cur.payload.f[0];
      unsigned int bits1 = cur.payload.w[1];
      cur.payload.f[0] = f0 * 1.25f + (float)i;
      cur.payload.w[1] = (bits1 & 0x7fffffffu) ^ 0x00100000u;
      d_acc += (double)cur.payload.f[0];
      q_acc ^= (long long)cur.payload.w[0];
    } else {
      unsigned int tmp = cur.payload.w[0];
      cur.payload.w[0] = cur.payload.w[1];
      cur.payload.w[1] = tmp;
      q_acc += (long long)cur.payload.w[0] - (long long)cur.payload.w[1];
    }
    cur.flags ^= (unsigned int)(q_acc & 0xffLL);
    out_atoms[i] = cur;
  }
  return q_acc + (long long)d_acc;
}
)";
  const FunctionCompilationTrace trace = CompileTrace(kSrc, "reg_dead_bt_probe", /*opt_level=*/2);
  ASSERT_FALSE(trace.stage0_input.machine_words.empty());

  const PipelineSolver solver =
      MakeStages0To6PipelineSolver(trace.stage0_input.profile, RtlPassKind::kCombine);
  const PipelineSearchResult solved = solver.SolveFromStage0(trace.stage0_input);
  ASSERT_TRUE(solved.ok) << solved.last_conflict.reason << " (bt=" << solved.stats.backtracks
                         << " evals=" << solved.stats.stage_evals
                         << " budget=" << solved.stats.budget_exhausted << ")";
  EXPECT_GT(solved.stats.backtracks, 0u);
  ASSERT_TRUE(solved.stage_cfgs.contains(PipelineStage::kStage0FinalAndGas));
  ASSERT_TRUE(solved.stage_cfgs.contains(PipelineStage::kStage6Sched1PreAlloc));

  // Verify bit-exact forward replay $F_{0..6}(\text{solved.final\_cfg}) == x_0$
  // all the way from `.06.combine` back to `.text` machine words.
  gcc_harness::SubfunctionInverseProvider noop_provider;
  gcc_harness::RightInverseVerifier verifier(gcc_ctx, hooks, &noop_provider);
  const gcc_harness::RightInverseResult replay = verifier.VerifySuffixRightInverse(
      RtlPassKind::kCombine, trace.stage0_input, solved.final_cfg);
  EXPECT_TRUE(replay.matches) << replay.diff_detail;

  // Exhausting `max_backtracks = 0` causes `PipelineSolver` to return `ok = false`
  // while `LiftCumulativeChain` falls back cleanly to a populated 7-stage chain
  // preserving `search_stats` from the exhausted search.
  const PipelineSearchOptions zero_bt{.max_backtracks = 0};
  const PipelineSearchResult exhausted = solver.SolveFromStage0(trace.stage0_input, zero_bt);
  EXPECT_FALSE(exhausted.ok);
  const CumulativeLiftChain fallback_chain =
      LiftCumulativeChain(trace.stage0_input, RtlPassKind::kCombine, zero_bt);
  EXPECT_TRUE(fallback_chain.Ok()) << fallback_chain.failure_stage;
  EXPECT_EQ(fallback_chain.stages.size(), 7u);
  EXPECT_EQ(fallback_chain.search_stats.stage_evals, exhausted.stats.stage_evals);
}

TEST_F(Stages0To6PipelineTest, BacktracksStage0VolatileBaseChoiceOnSched2ReplayConflict) {
  // Real GCC 2.7.2 `-O2 -mips2 -mcpu=r4000 -Wa,-g` function reading two
  // disjoint offsets from a `volatile` MMIO pointer (`a = mmio[0]; b = mmio[1]`)
  // where `b` feeds a long multiply chain: because there is no store or
  // self-reload witness, Stage 0 eager attribution leaves `mem` non-volatile on
  // `alt = 0`. Stage 3 `kSched2` then refutes non-volatile `H0` (hoisting the
  // higher-priority `lw 4(a0)` ahead of `lw 0(a0)`), and `PipelineSolver`
  // backtracks purely through Markovian block provenance to Stage 0's `/v`
  // `ChoicePoint` (`alt = 1`), marking `mem/v` on the pointer base and
  // achieving bit-exact forward replay back to `.text` machine words.
  constexpr std::string_view kSrc = R"(
int volatile_stage0_bt_probe(volatile int* mmio, int mask, int scale) {
  int a = mmio[0];
  int b = mmio[1];
  int c = ((b ^ mask) * scale) + b;
  return c + a;
}
)";
  const FunctionCompilationTrace trace =
      CompileTrace(kSrc, "volatile_stage0_bt_probe", /*opt_level=*/2);
  ASSERT_FALSE(trace.stage0_input.machine_words.empty());

  const PipelineSolver solver =
      MakeStages0To6PipelineSolver(trace.stage0_input.profile, RtlPassKind::kCombine);
  const PipelineSearchResult solved = solver.SolveFromStage0(trace.stage0_input);
  ASSERT_TRUE(solved.ok) << solved.last_conflict.reason << " (bt=" << solved.stats.backtracks
                         << " evals=" << solved.stats.stage_evals
                         << " budget=" << solved.stats.budget_exhausted << ")";
  EXPECT_GT(solved.stats.backtracks, 0u);
  ASSERT_TRUE(solved.stage_cfgs.contains(PipelineStage::kStage0FinalAndGas));
  EXPECT_NE(solved.stage_cfgs.at(PipelineStage::kStage0FinalAndGas).FormatSummary().find("mem/v:"),
            std::string::npos)
      << solved.stage_cfgs.at(PipelineStage::kStage0FinalAndGas).FormatSummary();
  ASSERT_TRUE(solved.chosen_assignments.contains(PipelineStage::kStage0FinalAndGas));
  bool chose_stage0_vol_alt = false;
  for (const auto& [cid, alt] : solved.chosen_assignments.at(PipelineStage::kStage0FinalAndGas)) {
    if (alt == 1u) {
      chose_stage0_vol_alt = true;
      break;
    }
  }
  EXPECT_TRUE(chose_stage0_vol_alt);

  gcc_harness::SubfunctionInverseProvider noop_provider;
  gcc_harness::RightInverseVerifier verifier(gcc_ctx, hooks, &noop_provider);
  const gcc_harness::RightInverseResult replay = verifier.VerifySuffixRightInverse(
      RtlPassKind::kCombine, trace.stage0_input, solved.final_cfg);
  EXPECT_TRUE(replay.matches) << replay.diff_detail;

  // Regression guard: a `REG_EQUIV (mem (plus (reg a0) 8))` note on a non-mem
  // ALU delay-slot sub-insn must NOT exclude `a0` from volatile attribution.
  constexpr std::string_view kRegEquivDelaySlotSrc = R"(
int volatile_reg_equiv_delay_slot_probe(volatile int* mmio, int cmd, int mask) {
  int v;
  mmio[0] = cmd;
  v = mmio[1];
  if (v & mask) {
    mmio[2] = v + 1;
    return v + 3;
  }
  return v - 1;
}
)";
  const FunctionCompilationTrace equiv_trace =
      CompileTrace(kRegEquivDelaySlotSrc, "volatile_reg_equiv_delay_slot_probe", /*opt_level=*/2);
  ASSERT_FALSE(equiv_trace.stage0_input.machine_words.empty());
  const PipelineSearchResult equiv_solved =
      MakeStages0To6PipelineSolver(equiv_trace.stage0_input.profile, RtlPassKind::kCombine)
          .SolveFromStage0(equiv_trace.stage0_input);
  ASSERT_TRUE(equiv_solved.ok) << equiv_solved.last_conflict.reason;
  EXPECT_NE(
      equiv_solved.stage_cfgs.at(PipelineStage::kStage0FinalAndGas).FormatSummary().find("mem/v:"),
      std::string::npos);
  const gcc_harness::RightInverseResult equiv_replay = verifier.VerifySuffixRightInverse(
      RtlPassKind::kCombine, equiv_trace.stage0_input, equiv_solved.final_cfg);
  EXPECT_TRUE(equiv_replay.matches) << equiv_replay.diff_detail;
}

TEST_F(Stages0To6PipelineTest, Stage3MemoPreservesChoicePointsAfterSuppressedBlockProbe) {
  // Post-`sched2` entry block with a displaced entry-argument copy (`t1 = a0`)
  // inside a load-delay shadow (`lw t0, 0(a1)`), so multiple pre-`sched2`
  // orders replay identically under `kSched2` and emit
  // `stage3_sched2_preimage_b0`. Calling Stage 3 first with
  // `suppress_choice_blocks = {0}` and then with `suppress_choice_blocks = {}`
  // on the exact same input must NOT let the inner `Stage3StepMemoEntry` return
  // the suppressed call's empty `choice_points`.
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  RtlControlFlowGraph sched2_cfg;
  sched2_cfg.pass = RtlPassKind::kSched2;
  sched2_cfg.sideband.is_leaf_function = true;
  sched2_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
  RtlBasicBlock b0;
  b0.id = 0;
  b0.AddPatternOnly(
      "(set (reg:SI 8 t0) (mem:SI (reg:SI 5 a1))) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  b0.AddPatternOnly("(set (reg:SI 9 t1) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 3)))");
  b0.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
      "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))");
  b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
  b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  b0.SyncRtlInsnsFromInstructions();
  sched2_cfg.rpo_blocks = {std::move(b0)};

  auto find_b0_preimage_choice = [](const StageStepOutput& step) -> const ChoicePoint* {
    for (const ChoicePoint& cp : step.choice_points) {
      if (cp.debug_label == "stage3_sched2_preimage_b0") {
        return &cp;
      }
    }
    return nullptr;
  };

  StageGuidance suppressed;
  suppressed.suppress_choice_blocks.insert(0);
  const StageStepOutput step_suppressed =
      EvaluateStages0To6Stage3Step(sched2_cfg, prof, {}, /*verify_sched_replay=*/false,
                                   /*emit_stage3_choices=*/true, suppressed);
  ASSERT_TRUE(step_suppressed.ok) << step_suppressed.conflict.reason;
  EXPECT_EQ(find_b0_preimage_choice(step_suppressed), nullptr);

  const StageStepOutput step_unsuppressed =
      EvaluateStages0To6Stage3Step(sched2_cfg, prof, {}, /*verify_sched_replay=*/false,
                                   /*emit_stage3_choices=*/true, StageGuidance{});
  ASSERT_TRUE(step_unsuppressed.ok) << step_unsuppressed.conflict.reason;
  const ChoicePoint* b0_cp = find_b0_preimage_choice(step_unsuppressed);
  ASSERT_NE(b0_cp, nullptr);
  EXPECT_GT(b0_cp->num_alternatives, 1u);
}

TEST_F(Stages0To6PipelineTest, BacktracksStage1ChoiceOnStage7CombineConflictWitness) {
  // `.12.dbr` CFG where Stage 1's fast-path `alt == 0` places the un-filled
  // delay-slot `(set (reg:HI 4 a0) (mem:HI (reg:SI 6 a2)))` AFTER
  // `[v1 = a0 + 1; v1 = v1 + 2; v0 += v1]`, leaving `(v1 = a0 + 1, v1 = v1 + 2)`
  // adjacent and combinable in Stage 7 (`v1 = a0 + 3`), while the `HImode` load
  // blocks Stage 7's local non-idempotency guards. Stage 7's `combine_model`
  // therefore emits a `ConflictWitness` on block 1 with order guidance;
  // `PipelineSolver` propagates the witness back through Stage 6's exact-length
  // provenance (`BuildExactLengthInsnProvenance`) and backtracks Stage 1 to hoist
  // `(set (reg:HI 4 a0) (mem:HI (reg:SI 6 a2)))` between `v1 = a0 + 1` and
  // `v1 = v1 + 2`, blocking the combination (`combine.c:1158`).
  auto make_blk = [](uint32_t id, bool has_label, std::vector<std::string> insns,
                     std::vector<size_t> succs) {
    RtlBasicBlock blk;
    blk.id = id;
    blk.has_label = has_label;
    blk.instructions = std::move(insns);
    blk.SyncRtlInsnsFromInstructions();
    blk.successors = std::move(succs);
    return blk;
  };
  RtlControlFlowGraph dbr_cfg;
  dbr_cfg.pass = RtlPassKind::kDbr;
  dbr_cfg.sideband.is_leaf_function = true;
  dbr_cfg.rpo_blocks = {
      make_blk(0, false, {"(set (reg/i:SI 2 v0) (const_int 0))"}, {1}),
      make_blk(1, true,
               {
                   "(set (reg:SI 3 v1) (plus:SI (reg:SI 4 a0) (const_int 1)))",
                   "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 2)))",
                   "(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 3 v1)))",
                   "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg/i:SI 2 v0) "
                   "(const_int 0)) (label_ref L0) (pc)))) "
                   "(insn (set (reg:HI 4 a0) (mem:HI (reg:SI 6 a2))))])",
               },
               {1, 2}),
      make_blk(2, false,
               {
                   "(use (reg/i:SI 2 v0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
               },
               {}),
  };

  // Positive: `-O2 -fno-schedule-insns -mips1` runs Stage 1 (`dbr`), Stage 3
  // (`sched2`), and Stage 7 (`combine`) while skipping `sched1` (exercising
  // Stage 6's identity provenance when `!sched1_enabled`), and Stage 7's
  // `ConflictWitness` drives backtracking to Stage 1 (`backtracks > 0`).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-fno-schedule-insns", "-mips1"}};
  const PipelineSearchResult solved_o2 =
      MakeStages0To6PipelineSolver(o2_prof, RtlPassKind::kFlow).SolveFromCfg(dbr_cfg);
  ASSERT_TRUE(solved_o2.ok) << solved_o2.last_conflict.reason;
  EXPECT_GT(solved_o2.stats.backtracks, 0u);
  EXPECT_EQ(solved_o2.final_cfg.pass, RtlPassKind::kFlow);
  const RtlBasicBlock& s1_b1 =
      solved_o2.stage_cfgs.at(PipelineStage::kStage1DbrSchedule).rpo_blocks[1];
  ASSERT_EQ(s1_b1.instructions.size(), 5u);
  // Delay-slot `a0 = mem(a2)` was hoisted between `v1 = a0 + 1` and `v1 = v1 + 2`.
  EXPECT_EQ(s1_b1.instructions[0], "(set (reg:SI 3 v1) (plus:SI (reg:SI 4 a0) (const_int 1)))");
  EXPECT_EQ(s1_b1.instructions[1], "(set (reg:HI 4 a0) (mem:HI (reg:SI 6 a2)))");
  EXPECT_EQ(s1_b1.instructions[2], "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 2)))");

  // Negative 1: disabling `verify_combine_replay` accepts Stage 1's `alt == 0` with 0 backtracks.
  const PipelineSearchResult no_verify =
      MakeStages0To6PipelineSolver(o2_prof, RtlPassKind::kFlow, {.verify_combine_replay = false})
          .SolveFromCfg(dbr_cfg);
  ASSERT_TRUE(no_verify.ok) << no_verify.last_conflict.reason;
  EXPECT_EQ(no_verify.stats.backtracks, 0u);
  EXPECT_EQ(no_verify.final_cfg.pass, RtlPassKind::kFlow);

  // Negative 2: unresolvable `.06.combine` directly at `start_pass = kCombine` returns
  // `ok == false` with `failing_stage == kStage7Combine` and `blamed_blocks == {0}`.
  RtlControlFlowGraph unresolvable_combine;
  unresolvable_combine.pass = RtlPassKind::kCombine;
  unresolvable_combine.sideband.max_regno = 80;
  unresolvable_combine.sideband.basic_block_live_at_start[0] = {4};
  unresolvable_combine.rpo_blocks.resize(1);
  unresolvable_combine.rpo_blocks[0].id = 0;
  unresolvable_combine.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  unresolvable_combine.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (const_int 2))) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))");
  unresolvable_combine.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  const PipelineSearchResult failed_s7 =
      MakeStages0To6PipelineSolver(o2_prof, RtlPassKind::kFlow,
                                   {.start_pass = RtlPassKind::kCombine})
          .SolveFromCfg(unresolvable_combine);
  EXPECT_FALSE(failed_s7.ok);
  EXPECT_EQ(failed_s7.last_conflict.failing_stage, PipelineStage::kStage7Combine);
  EXPECT_EQ(failed_s7.last_conflict.blamed_blocks, (absl::btree_set<size_t>{0}));
}

TEST_F(Stages0To6PipelineTest,
       BacktracksStage5Copy1AndStage0FinalNoteChoicesOnStage7CombineConflict) {
  // 1. Positive Stage 5 backtracking: synthetic `.08.lreg` block where
  //    `r72 = a0 (REG_DEAD a0); r73 = xor(r72, a1); r74 = ior(r72, a2) (REG_DEAD r72); v0 = r73 +
  //    r74`:
  //    - `alt == 0` reverses `optimize_reg_copy_1` (`NonDestDeath`), moving
  //      `REG_DEAD a0` onto `r73 = xor(a0, a1)` and leaving single-use
  //      `r72 = a0` consumed solely by `r74 = ior(r72, a2) (REG_DEAD r72)`.
  //      `combine` then links `r74 -> r72` and folds `r72 = a0` into `r74`
  //      (outside `Im(combine)`).
  //    - `alt == 1` skips reversing `optimize_reg_copy_1`, leaving `r72` with
  //      two independent uses (`r73`, `r74`), so `LOG_LINKS` attaches only to
  //      `r73` where `r72` is still live — a fixed point of `combine`.
  const CompilationProfile o2_nosched_prof{.optimize_level = 2,
                                           .c_flags = {"-O2", "-fno-schedule-insns", "-mips1"}};
  RtlControlFlowGraph pre_lreg_cfg;
  pre_lreg_cfg.pass = RtlPassKind::kCombine;
  pre_lreg_cfg.sideband.is_leaf_function = true;
  pre_lreg_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31};
  pre_lreg_cfg.sideband.reg_n_sets = {{72, 1}, {73, 1}, {74, 1}};
  pre_lreg_cfg.sideband.reg_n_refs = {{72, 3}, {73, 2}, {74, 2}};
  pre_lreg_cfg.sideband.reg_n_deaths = {{72, 1}, {73, 1}, {74, 1}};
  pre_lreg_cfg.sideband.reg_live_length = {{72, 3}, {73, 3}, {74, 2}};
  pre_lreg_cfg.sideband.max_regno = 75;
  pre_lreg_cfg.rpo_blocks.resize(1);
  auto& b0 = pre_lreg_cfg.rpo_blocks[0];
  b0.id = 0;
  b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  b0.AddPatternOnly(
      "(set (reg:SI 73) (xor:SI (reg:SI 72) (reg:SI 5 a1))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  b0.AddPatternOnly(
      "(set (reg:SI 74) (ior:SI (reg:SI 72) (reg:SI 6 a2))) "
      "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))");
  b0.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 74))) "
      "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 74) (nil)))");
  b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
  b0.SyncRtlInsnsFromInstructions();

  gcc_ctx->BeginFunction("stage5_copy1_backtrack_probe");
  hooks->ApplyCompilationProfile(o2_nosched_prof);
  regclass_init();
  const RtlControlFlowGraph lreg_cfg =
      hooks
          ->ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kBlockAlloc, pre_lreg_cfg, {},
                                       o2_nosched_prof.optimize_level, o2_nosched_prof.c_flags)
          .post_state;

  const PipelineSearchResult solved_s5 =
      MakeStages0To6PipelineSolver(o2_nosched_prof, RtlPassKind::kFlow,
                                   {.start_pass = RtlPassKind::kLreg})
          .SolveFromCfg(lreg_cfg);
  ASSERT_TRUE(solved_s5.ok) << solved_s5.last_conflict.reason;
  EXPECT_GT(solved_s5.stats.backtracks, 0u);
  EXPECT_EQ(solved_s5.final_cfg.pass, RtlPassKind::kFlow);
  const RtlBasicBlock& s5_b0 =
      solved_s5.stage_cfgs.at(PipelineStage::kStage5LregLocalAlloc).rpo_blocks[0];
  EXPECT_NE(s5_b0.instructions[0].find("REG_DEAD (reg:SI 4 a0)"), std::string::npos)
      << solved_s5.stage_cfgs.at(PipelineStage::kStage5LregLocalAlloc).FormatSummary();

  // Negative 1: without Stage 7 combine replay verification, `alt == 0` is
  // accepted with 0 backtracks.
  const PipelineSearchResult no_verify_s5 =
      MakeStages0To6PipelineSolver(
          o2_nosched_prof, RtlPassKind::kFlow,
          {.verify_combine_replay = false, .start_pass = RtlPassKind::kLreg})
          .SolveFromCfg(lreg_cfg);
  ASSERT_TRUE(no_verify_s5.ok) << no_verify_s5.last_conflict.reason;
  EXPECT_EQ(no_verify_s5.stats.backtracks, 0u);

  // 2. Positive Stage 0..7 end-to-end libcall + `no_conflict` suffix replay:
  //    verify clean-room 64-bit `__divdi3`/`__moddi3` and `sign_extend:DI`
  //    functions lift cleanly from Stage 0 to `.05.flow` and replay bit-exact
  //    through GCC Stages 7..0 (`VerifySuffixRightInverse`), while `-O0`
  //    completes with 0 backtracks.
  constexpr std::string_view kLibcallProbeSrc = R"(
long long libcall_end_to_end_probe(long long a, long long b) {
  long long q = a / b;
  long long r = a % b;
  return (q ^ r) + a;
}
)";
  gcc_harness::RightInverseVerifier verifier(gcc_ctx, hooks, nullptr);
  for (int opt_level : {2, 0}) {
    const FunctionCompilationTrace lc_trace =
        CompileTrace(kLibcallProbeSrc, "libcall_end_to_end_probe", opt_level);
    ASSERT_FALSE(lc_trace.stage0_input.machine_words.empty());
    const PipelineSearchResult lc_solved =
        MakeStages0To6PipelineSolver(lc_trace.stage0_input.profile, RtlPassKind::kFlow)
            .SolveFromStage0(lc_trace.stage0_input);
    ASSERT_TRUE(lc_solved.ok) << "opt_level=" << opt_level << ": "
                              << lc_solved.last_conflict.reason;
    if (opt_level == 0) {
      EXPECT_EQ(lc_solved.stats.backtracks, 0u);
    }
    const gcc_harness::RightInverseResult lc_replay = verifier.VerifySuffixRightInverse(
        RtlPassKind::kFlow, lc_trace.stage0_input, lc_solved.final_cfg);
    EXPECT_TRUE(lc_replay.matches) << "opt_level=" << opt_level << ": " << lc_replay.diff_detail;
  }
}

TEST_F(Stages0To6PipelineTest, StageMemoCachesColdVsWarmAndInvalidation) {
  constexpr std::string_view kSrc = R"(
int stage_memo_probe(int a, int b, int c) {
  int acc = a * 3 + b;
  if (c > 0) {
    acc ^= (b << 2) + c;
  } else {
    acc += (a >> 1) - c;
  }
  return acc + (a ^ b);
}
)";
  const FunctionCompilationTrace trace = CompileTrace(kSrc, "stage_memo_probe", /*opt_level=*/2);
  ASSERT_FALSE(trace.stage0_input.machine_words.empty());
  const CompilationProfile base_profile = trace.stage0_input.profile;

  // 1. Positive: cold vs warm end-to-end Stage 0..7 parity across all stage caches
  //    (Stage 1..7 `BoundedFingerprintMemo` tables).
  ClearStages0To6MemoCaches();
  const PipelineSearchResult cold = MakeStages0To6PipelineSolver(base_profile, RtlPassKind::kFlow)
                                        .SolveFromStage0(trace.stage0_input);
  ASSERT_TRUE(cold.ok) << cold.last_conflict.reason;

  const PipelineSearchResult warm = MakeStages0To6PipelineSolver(base_profile, RtlPassKind::kFlow)
                                        .SolveFromStage0(trace.stage0_input);
  ASSERT_TRUE(warm.ok) << warm.last_conflict.reason;
  EXPECT_EQ(warm.chosen_assignments, cold.chosen_assignments);
  EXPECT_EQ(warm.final_cfg.FormatSummary(), cold.final_cfg.FormatSummary());
  ASSERT_EQ(warm.stage_cfgs.size(), cold.stage_cfgs.size());
  for (const auto& [stage, cold_cfg] : cold.stage_cfgs) {
    ASSERT_TRUE(warm.stage_cfgs.contains(stage));
    EXPECT_EQ(warm.stage_cfgs.at(stage).FormatSummary(), cold_cfg.FormatSummary());
  }

  // 2. Positive: `gp_symbol_sizes` is unused by Stages 1..7 (`StageProfileFlagsEqual`);
  //    warm solve with different `gp_symbol_sizes` matches cold solve bit-for-bit.
  CompilationProfile gp_profile = base_profile;
  gp_profile.gp_symbol_sizes["s_unused_gp_sym"] = 4u;
  const PipelineSearchResult warm_gp = MakeStages0To6PipelineSolver(gp_profile, RtlPassKind::kFlow)
                                           .SolveFromStage0(trace.stage0_input);
  ASSERT_TRUE(warm_gp.ok) << warm_gp.last_conflict.reason;
  ClearStages0To6MemoCaches();
  const PipelineSearchResult cold_gp = MakeStages0To6PipelineSolver(gp_profile, RtlPassKind::kFlow)
                                           .SolveFromStage0(trace.stage0_input);
  ASSERT_TRUE(cold_gp.ok) << cold_gp.last_conflict.reason;
  EXPECT_EQ(warm_gp.final_cfg.FormatSummary(), cold_gp.final_cfg.FormatSummary());
  EXPECT_EQ(warm_gp.final_cfg.FormatSummary(), cold.final_cfg.FormatSummary());

  // 3. Negative: invalidation on compiler-flag change, input CFG mutation, and
  //    `StageGuidance` mutation on `EvaluateStages0To6Stage3Step`.
  const RtlControlFlowGraph& sched2_in = cold.stage_cfgs.at(PipelineStage::kStage2Jump2CrossJump);
  ClearStages0To6MemoCaches();
  const StageStepOutput s3_o2 = EvaluateStages0To6Stage3Step(
      sched2_in, base_profile, /*assignments=*/{}, /*verify_sched_replay=*/true,
      /*emit_stage3_choices=*/true);
  ASSERT_TRUE(s3_o2.ok) << s3_o2.conflict.reason;

  // 3a. Flag change (`-fno-schedule-insns2` disables sched2): must not return stale `-O2` entry.
  CompilationProfile no_sched2_profile = base_profile;
  no_sched2_profile.c_flags.push_back("-fno-schedule-insns2");
  const StageStepOutput s3_nosched_warm = EvaluateStages0To6Stage3Step(
      sched2_in, no_sched2_profile, /*assignments=*/{}, /*verify_sched_replay=*/true,
      /*emit_stage3_choices=*/true);
  ClearStages0To6MemoCaches();
  const StageStepOutput s3_nosched_cold = EvaluateStages0To6Stage3Step(
      sched2_in, no_sched2_profile, /*assignments=*/{}, /*verify_sched_replay=*/true,
      /*emit_stage3_choices=*/true);
  EXPECT_EQ(s3_nosched_warm.ok, s3_nosched_cold.ok);
  EXPECT_EQ(s3_nosched_warm.cfg.FormatSummary(), s3_nosched_cold.cfg.FormatSummary());
  EXPECT_EQ(s3_nosched_warm.output_insn_must_precede.empty(),
            s3_nosched_cold.output_insn_must_precede.empty());
  EXPECT_TRUE(s3_nosched_warm.output_insn_must_precede.empty());

  // 3b. Input CFG mutation: prime cache on `sched2_in`, mutate an instruction, verify fresh miss.
  ClearStages0To6MemoCaches();
  const StageStepOutput s3_orig = EvaluateStages0To6Stage3Step(
      sched2_in, base_profile, /*assignments=*/{}, /*verify_sched_replay=*/false,
      /*emit_stage3_choices=*/true);
  ASSERT_TRUE(s3_orig.ok);
  RtlControlFlowGraph mutated_in = sched2_in;
  ASSERT_FALSE(mutated_in.rpo_blocks.empty());
  mutated_in.rpo_blocks[0].AddPatternOnly("(use (reg:SI 2 v0))");
  mutated_in.rpo_blocks[0].SyncRtlInsnsFromInstructions();
  const StageStepOutput s3_mut_warm = EvaluateStages0To6Stage3Step(
      mutated_in, base_profile, /*assignments=*/{}, /*verify_sched_replay=*/false,
      /*emit_stage3_choices=*/true);
  ClearStages0To6MemoCaches();
  const StageStepOutput s3_mut_cold = EvaluateStages0To6Stage3Step(
      mutated_in, base_profile, /*assignments=*/{}, /*verify_sched_replay=*/false,
      /*emit_stage3_choices=*/true);
  EXPECT_EQ(s3_mut_warm.ok, s3_mut_cold.ok);
  EXPECT_EQ(s3_mut_warm.cfg.FormatSummary(), s3_mut_cold.cfg.FormatSummary());
  EXPECT_NE(s3_mut_warm.cfg.FormatSummary(), s3_orig.cfg.FormatSummary());

  // 3c. Guidance mutation (`suppress_choice_blocks`): warm must match fresh cold call.
  ClearStages0To6MemoCaches();
  (void)EvaluateStages0To6Stage3Step(sched2_in, base_profile, /*assignments=*/{},
                                     /*verify_sched_replay=*/false,
                                     /*emit_stage3_choices=*/true);
  StageGuidance suppress_all;
  for (size_t b = 0; b < sched2_in.rpo_blocks.size(); ++b) {
    suppress_all.suppress_choice_blocks.insert(b);
  }
  const StageStepOutput s3_sup_warm = EvaluateStages0To6Stage3Step(
      sched2_in, base_profile, /*assignments=*/{}, /*verify_sched_replay=*/false,
      /*emit_stage3_choices=*/true, suppress_all);
  ClearStages0To6MemoCaches();
  const StageStepOutput s3_sup_cold = EvaluateStages0To6Stage3Step(
      sched2_in, base_profile, /*assignments=*/{}, /*verify_sched_replay=*/false,
      /*emit_stage3_choices=*/true, suppress_all);
  EXPECT_EQ(s3_sup_warm.ok, s3_sup_cold.ok);
  EXPECT_EQ(s3_sup_warm.cfg.FormatSummary(), s3_sup_cold.cfg.FormatSummary());
  EXPECT_EQ(s3_sup_warm.choice_points.size(), s3_sup_cold.choice_points.size());
}

TEST_F(Stages0To6PipelineTest, LocalAllocOverlapMustPrecedeAndBlock0PinnedPrefix) {
  // 1. Direct positive + negative tests of
  //    `BuildLocalAllocOverlapMustPrecedeForBlock` (`local-alloc.c:2073-2217`):
  //    - Positive: a non-suggested local qty `q0` (`r80`, assigned `$v1=3`,
  //      span `[insn 1, insn 4]`) whose lower hard reg `$v0=2` is blocked
  //      solely by a single non-scratch overlapping local qty `q1` (`r81`,
  //      assigned `$v0=2`, span `[insn 2, insn 3]`) emits the exact overlap
  //      edges `{(1, 3), (2, 4)}`.
  //    - Negatives: (i) suggested qty (`num_sugg > 0`), (ii) scratch blocker
  //      (`first_reg < kFirstPseudoRegister`), and (iii) two overlapping
  //      blockers covering `$v0=2` each emit zero spurious `must_precede` edges.
  {
    RtlBasicBlock blk;
    blk.id = 1;
    blk.instructions = {
        "(set (reg:SI 79) (reg:SI 4 a0))",
        "(set (reg:SI 80) (plus:SI (reg:SI 79) (const_int 1)))",
        "(set (reg:SI 81) (plus:SI (reg:SI 79) (const_int 2)))",
        "(set (reg:SI 82) (plus:SI (reg:SI 81) (const_int 3)))",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 80) (reg:SI 82)))",
    };
    blk.SyncRtlInsnsFromInstructions();

    auto make_base_model = []() {
      LocalBlockAllocModel m;
      m.fixed_regs.SetBit(0);
      m.fixed_regs.SetBit(1);
      m.base_regs_live_at.resize(12);
      LocalBlockQty q0;
      q0.qty_id = 0;
      q0.first_reg = 80;
      q0.member_regs = {80};
      q0.mode = RegModeInfo{.mode = RtlMachineMode::kSi};
      q0.birth = 4;   // insn_num 2 -> blk idx 1
      q0.death = 10;  // insn_num 5 -> blk idx 4
      q0.min_class = MipsRegClass::kGrRegs;

      LocalBlockQty q1;
      q1.qty_id = 1;
      q1.first_reg = 81;
      q1.member_regs = {81};
      q1.mode = RegModeInfo{.mode = RtlMachineMode::kSi};
      q1.birth = 6;  // insn_num 3 -> blk idx 2
      q1.death = 8;  // insn_num 4 -> blk idx 3
      q1.min_class = MipsRegClass::kGrRegs;
      m.qtys = {q0, q1};
      return m;
    };

    const absl::btree_map<int, int> sim_hr = {{80, 3}, {81, 2}};
    const absl::btree_map<std::pair<size_t, size_t>, int> empty_scratch;

    // Positive: unique non-scratch overlapping blocker -> exact edges `(1, 3), (2, 4)`.
    {
      const LocalBlockAllocModel m = make_base_model();
      const std::vector<std::pair<size_t, size_t>> edges =
          stages_0_6_internal::BuildLocalAllocOverlapMustPrecedeForBlock(blk, m, sim_hr,
                                                                         empty_scratch);
      const std::vector<std::pair<size_t, size_t>> expected = {{1, 3}, {2, 4}};
      EXPECT_EQ(edges, expected);
    }

    // Negative 1: suggested quantity (`num_sugg > 0`) emits zero edges.
    {
      LocalBlockAllocModel m = make_base_model();
      m.qtys[0].num_sugg = 1;
      EXPECT_TRUE(stages_0_6_internal::BuildLocalAllocOverlapMustPrecedeForBlock(blk, m, sim_hr,
                                                                                 empty_scratch)
                      .empty());
    }

    // Negative 2: scratch blocker (`first_reg == -1`) emits zero edges.
    {
      LocalBlockAllocModel m = make_base_model();
      m.qtys[1].first_reg = -1;
      m.qtys[1].scratch_insn_idx = 2;
      m.qtys[1].scratch_child_idx = 1;
      const absl::btree_map<std::pair<size_t, size_t>, int> scratch_hr = {{{2, 1}, 2}};
      EXPECT_TRUE(stages_0_6_internal::BuildLocalAllocOverlapMustPrecedeForBlock(blk, m, {{80, 3}},
                                                                                 scratch_hr)
                      .empty());
    }

    // Negative 3: 2+ overlapping blockers covering `$v0=2` emit zero edges.
    {
      LocalBlockAllocModel m = make_base_model();
      LocalBlockQty q2 = m.qtys[1];
      q2.qty_id = 2;
      q2.first_reg = 82;
      q2.member_regs = {82};
      q2.birth = 4;
      q2.death = 8;
      m.qtys.push_back(q2);
      const absl::btree_map<int, int> two_blockers_hr = {{80, 3}, {81, 2}, {82, 2}};
      EXPECT_TRUE(stages_0_6_internal::BuildLocalAllocOverlapMustPrecedeForBlock(
                      blk, m, two_blockers_hr, empty_scratch)
                      .empty());
    }
  }

  // 2. Direct positive + negative test of
  //    `CheckLocalAllocReplayAndExtractMustPrecede` (`local-alloc.c:1435-1565`):
  //    when `sched2` delays an independent hard-reg setup `(set (reg:SI 2 v0) ...)`
  //    past local pseudo `r80` (which expects `$v1=3`), Stage 5 detects the
  //    mismatch and synthesizes a hoisting guidance permutation that eliminates
  //    the local-alloc mismatch cleanly (`1 -> 0` mismatches).
  {
    const CompilationProfile o2_prof{.optimize_level = 2,
                                     .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
    RtlControlFlowGraph lreg_cfg;
    lreg_cfg.pass = RtlPassKind::kLreg;
    lreg_cfg.sideband.max_regno = 81;
    lreg_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6};
    lreg_cfg.sideband.reg_n_refs[80] = 2;
    lreg_cfg.sideband.reg_n_sets[80] = 1;
    lreg_cfg.sideband.reg_n_deaths[80] = 1;
    lreg_cfg.sideband.reg_live_length[80] = 2;
    lreg_cfg.sideband.reg_n_calls_crossed[80] = 0;
    lreg_cfg.sideband.reg_renumber = {{80, 3}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.instructions = {
        "(set (reg:SI 80) (plus:SI (reg:SI 4 a0) (const_int 5)))",
        "(set (mem:SI (reg:SI 6 a2)) (reg:SI 80)) "
        "(expr_list:REG_DEAD (reg:SI 80) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 9))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(use (reg/i:SI 2 v0))",
    };
    b0.SyncRtlInsnsFromInstructions();
    lreg_cfg.rpo_blocks = {std::move(b0)};

    const stages_0_6_internal::LocalAllocReplayCheckResult bad_check =
        stages_0_6_internal::CheckLocalAllocReplayAndExtractMustPrecede(lreg_cfg, o2_prof);
    ASSERT_TRUE(bad_check.mismatch.has_value());
    EXPECT_EQ(bad_check.mismatch->block, 0u);
    EXPECT_EQ(bad_check.mismatch->mismatches, 1u);
    ASSERT_FALSE(bad_check.mismatch->guidance_perms.empty());

    // Apply the first Stage-5 guidance permutation and confirm mismatches drop to 0.
    const std::vector<size_t>& perm = bad_check.mismatch->guidance_perms[0];
    ASSERT_EQ(perm.size(), lreg_cfg.rpo_blocks[0].instructions.size());
    RtlControlFlowGraph reordered = lreg_cfg;
    for (size_t i = 0; i < perm.size(); ++i) {
      reordered.rpo_blocks[0].instructions[i] = lreg_cfg.rpo_blocks[0].instructions[perm[i]];
    }
    reordered.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const stages_0_6_internal::LocalAllocReplayCheckResult fixed_check =
        stages_0_6_internal::CheckLocalAllocReplayAndExtractMustPrecede(reordered, o2_prof);
    EXPECT_FALSE(fixed_check.mismatch.has_value());
  }

  // 3. Live-GCC end-to-end contrast (`-O2 -mips1` vs `-O0`).
  constexpr std::string_view kSrc = R"(
int overlap_and_prefix_probe(int a, int b, int c, int d, int *out) {
  int x0 = (a ^ 0x1357) + b;
  int x1 = (b ^ 0x2468) + c;
  int x2 = (c ^ 0x3579) + d;
  int x3 = (d ^ 0x468a) + a;
  int y0 = x0 * 3 + x2;
  int y1 = x1 * 5 + x3;
  out[0] = y0 ^ x1;
  out[1] = y1 ^ x0;
  return (y0 + y1) ^ (x2 + x3);
}
)";
  const FunctionCompilationTrace o2_trace =
      CompileTrace(kSrc, "overlap_and_prefix_probe", /*opt_level=*/2,
                   {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"});
  ASSERT_FALSE(o2_trace.stage0_input.machine_words.empty());
  const PipelineSearchResult o2_res =
      MakeStages0To6PipelineSolver(o2_trace.stage0_input.profile, RtlPassKind::kCombine)
          .SolveFromStage0(o2_trace.stage0_input);
  EXPECT_TRUE(o2_res.ok) << o2_res.last_conflict.reason;
  ASSERT_TRUE(o2_res.stage_cfgs.contains(PipelineStage::kStage5LregLocalAlloc));
  ASSERT_TRUE(o2_res.stage_cfgs.contains(PipelineStage::kStage6Sched1PreAlloc));

  const FunctionCompilationTrace o0_trace =
      CompileTrace(kSrc, "overlap_and_prefix_probe", /*opt_level=*/0, {"-O0", "-mips2"});
  ASSERT_FALSE(o0_trace.stage0_input.machine_words.empty());
  const PipelineSearchResult o0_res =
      MakeStages0To6PipelineSolver(o0_trace.stage0_input.profile, RtlPassKind::kCombine)
          .SolveFromStage0(o0_trace.stage0_input);
  EXPECT_TRUE(o0_res.ok) << o0_res.last_conflict.reason;
  EXPECT_EQ(o0_res.stats.backtracks, 0u);
}

TEST_F(Stages0To6PipelineTest, LocalAllocGuidanceBackwardSinkMultiWordScratchPositiveAndNegative) {
  // Mirrors `local-alloc.c:1277-1305, 1435-1565, 2073-2217` +
  // `sched.c:2385-2429`:
  // 1. Positive (Direction B backward sink on multi-word `DF` scratch clobber):
  //    when `sched2` hoists an independent dying consumer of `$f8:$f9`
  //    (`(REG_DEAD (reg:DF 40 $f8))`) BEFORE a `fix:SI` instruction whose
  //    `(clobber (reg:DF 44 $f12))` expects `$f12` (because `$f8:$f9` was still
  //    live across `fix:SI` in pre-`sched2` order), Stage 5 detects the
  //    multi-word scratch mismatch (`got = 40`, `exp = 44`) and synthesizes a
  //    backward-sink permutation moving the dying consumer past `fix:SI`,
  //    reducing mismatches `1 -> 0`.
  // 2. Negative: when `fix:SI` depends directly on the result of the hoisted
  //    consumer (so sinking it past `fix:SI` violates a true data dependency),
  //    no invalid permutation is emitted (or guidance preserves all true deps).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto make_cfg = [](bool true_dep_blocks_sink) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.sideband.max_regno = 85;
    cfg.sideband.basic_block_live_at_start[0] = {4,  5,  32, 33, 34, 35, 36,
                                                 37, 38, 39, 40, 41, 42, 43};
    cfg.sideband.reg_n_refs[80] = 2;
    cfg.sideband.reg_n_sets[80] = 1;
    cfg.sideband.reg_n_deaths[80] = 1;
    cfg.sideband.reg_live_length[80] = 2;
    cfg.sideband.reg_n_calls_crossed[80] = 0;
    cfg.sideband.reg_n_refs[81] = 2;
    cfg.sideband.reg_n_sets[81] = 1;
    cfg.sideband.reg_n_deaths[81] = 1;
    cfg.sideband.reg_live_length[81] = 2;
    cfg.sideband.reg_n_calls_crossed[81] = 0;
    cfg.sideband.reg_renumber = {{81, 2}};
    RtlBasicBlock b0;
    b0.id = 0;
    if (true_dep_blocks_sink) {
      b0.instructions = {
          "(set (reg:DF 46 $f14) (plus:DF (reg:DF 40 $f8) (reg:DF 32 $f0))) "
          "(expr_list:REG_DEAD (reg:DF 40 $f8) (nil))",
          "(parallel[ (set (reg:SI 81) (fix:SI (reg:DF 46 $f14))) (clobber (reg:SI 3 v1)) "
          "(clobber (reg:DF 44 $f12)) ] ) (expr_list:REG_DEAD (reg:DF 46 $f14) "
          "(expr_list:REG_UNUSED (reg:SI 3 v1) (expr_list:REG_UNUSED (reg:DF 44 $f12) (nil))))",
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 81) (reg:SI 4 a0))) "
          "(expr_list:REG_DEAD (reg:SI 81) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))",
          "(use (reg/i:SI 2 v0))",
      };
    } else {
      b0.instructions = {
          "(set (reg:DF 46 $f14) (plus:DF (reg:DF 40 $f8) (reg:DF 32 $f0))) "
          "(expr_list:REG_DEAD (reg:DF 40 $f8) (nil))",
          "(parallel[ (set (reg:SI 81) (fix:SI (reg:DF 34 $f2))) (clobber (reg:SI 3 v1)) "
          "(clobber (reg:DF 44 $f12)) ] ) "
          "(expr_list:REG_UNUSED (reg:SI 3 v1) (expr_list:REG_UNUSED (reg:DF 44 $f12) (nil)))",
          "(set (mem:DF (reg:SI 5 a1)) (reg:DF 46 $f14)) "
          "(expr_list:REG_DEAD (reg:DF 46 $f14) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 81) (reg:SI 4 a0))) "
          "(expr_list:REG_DEAD (reg:SI 81) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))",
          "(use (reg/i:SI 2 v0))",
      };
    }
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  // Positive: independent dying `$f8` consumer is sunk past `fix:SI`, reducing
  // the multi-word `DF` scratch clobber mismatch (`$f8` vs `$f12`) to 0.
  {
    const RtlControlFlowGraph pos_cfg = make_cfg(/*true_dep_blocks_sink=*/false);
    const stages_0_6_internal::LocalAllocReplayCheckResult bad_check =
        stages_0_6_internal::CheckLocalAllocReplayAndExtractMustPrecede(pos_cfg, o2_prof);
    ASSERT_TRUE(bad_check.mismatch.has_value());
    EXPECT_EQ(bad_check.mismatch->block, 0u);
    EXPECT_GE(bad_check.mismatch->mismatches, 1u);
    ASSERT_FALSE(bad_check.mismatch->guidance_perms.empty());

    const std::vector<size_t>& perm = bad_check.mismatch->guidance_perms[0];
    ASSERT_EQ(perm.size(), pos_cfg.rpo_blocks[0].instructions.size());
    RtlControlFlowGraph reordered = pos_cfg;
    for (size_t i = 0; i < perm.size(); ++i) {
      reordered.rpo_blocks[0].instructions[i] = pos_cfg.rpo_blocks[0].instructions[perm[i]];
    }
    reordered.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const stages_0_6_internal::LocalAllocReplayCheckResult fixed_check =
        stages_0_6_internal::CheckLocalAllocReplayAndExtractMustPrecede(reordered, o2_prof);
    EXPECT_FALSE(fixed_check.mismatch.has_value());
  }

  // Negative 1: true data dependency (`reg:DF 46 $f14` feeds `fix:SI`) prevents
  // sinking insn 0 past insn 1, so no invalid permutation reordering 0 after 1
  // is emitted.
  {
    const RtlControlFlowGraph neg_cfg = make_cfg(/*true_dep_blocks_sink=*/true);
    const stages_0_6_internal::LocalAllocReplayCheckResult neg_check =
        stages_0_6_internal::CheckLocalAllocReplayAndExtractMustPrecede(neg_cfg, o2_prof);
    ASSERT_TRUE(neg_check.mismatch.has_value());
    for (const auto& perm : neg_check.mismatch->guidance_perms) {
      auto it0 = std::find(perm.begin(), perm.end(), 0u);
      auto it1 = std::find(perm.begin(), perm.end(), 1u);
      ASSERT_NE(it0, perm.end());
      ASSERT_NE(it1, perm.end());
      EXPECT_LT(it0, it1);
    }
  }

  // Negative 2 (`local-alloc.c:2158-2182` ascending `find_free_reg` monotonicity):
  // when `blocked_hr > exp_hr` (scratch receives `$f12` (44) while target is
  // lower `$f8` (40)), blocking `$f12` cannot reach lower `$f8`, so Direction B
  // does not emit any guidance permutation.
  {
    RtlControlFlowGraph hi_cfg = make_cfg(/*true_dep_blocks_sink=*/false);
    hi_cfg.rpo_blocks[0].instructions[0] =
        "(set (reg:DF 46 $f14) (plus:DF (reg:DF 44 $f12) (reg:DF 32 $f0))) "
        "(expr_list:REG_DEAD (reg:DF 44 $f12) (nil))";
    hi_cfg.rpo_blocks[0].instructions[1] =
        "(parallel[ (set (reg:SI 81) (fix:SI (reg:DF 34 $f2))) (clobber (reg:SI 3 v1)) "
        "(clobber (reg:DF 40 $f8)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 3 v1) (expr_list:REG_UNUSED (reg:DF 40 $f8) (nil)))";
    hi_cfg.rpo_blocks[0].instructions[2] =
        "(set (mem:DF (reg:SI 5 a1)) (plus:DF (reg:DF 46 $f14) (reg:DF 40 $f8))) "
        "(expr_list:REG_DEAD (reg:DF 46 $f14) (expr_list:REG_DEAD (reg:DF 40 $f8) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))))";
    hi_cfg.sideband.basic_block_live_at_start[0] = {4,  5,  32, 33, 34, 35, 36, 37,
                                                    38, 39, 40, 41, 42, 43, 44, 45};
    hi_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const stages_0_6_internal::LocalAllocReplayCheckResult hi_check =
        stages_0_6_internal::CheckLocalAllocReplayAndExtractMustPrecede(hi_cfg, o2_prof);
    ASSERT_TRUE(hi_check.mismatch.has_value());
    EXPECT_TRUE(hi_check.mismatch->guidance_perms.empty());
  }
}

TEST_F(Stages0To6PipelineTest, LocalAllocGuidanceFreshNotesExtendedDirAAndDirCPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  auto apply_perm = [](const RtlControlFlowGraph& cfg, const std::vector<size_t>& perm) {
    RtlControlFlowGraph reordered = cfg;
    for (size_t i = 0; i < perm.size(); ++i) {
      reordered.rpo_blocks[0].instructions[i] = cfg.rpo_blocks[0].instructions[perm[i]];
    }
    reordered.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return reordered;
  };

  // 1. Fresh `REG_DEAD` recomputation on reordered readers + multi-step
  //    `depth >= 1` frontier (`LocalAllocBlockTrialEvaluator::Evaluate`):
  //    (a) Reordered readers: insn 0 kills `$f8` and also reads `$f10`; insn 1
  //        kills `$f10`. Sinking insn 0 past `fix:SI` (insn 2) makes insn 0 the
  //        new last reader of `$f10`, so fresh liveness moves `(REG_DEAD $f10)`
  //        off insn 1 onto insn 0 (after `fix:SI`), resolving `mis` 1 -> 0 in a
  //        single step (`[1, 2, 0, ...]`).
  //    (b) Multi-step `depth >= 1` frontier: insn 0 kills `$f8` and independent
  //        insn 1 kills `$f10`, requiring depth 0 (sink insn 0, advancing scratch
  //        `$f8 -> $f10`) followed by depth 1 (sink insn 1, advancing `$f10 -> $f12`)
  //        using the updated `best_frontier->blk` to reach `mis == 0`.
  for (bool two_step_frontier : {false, true}) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.sideband.max_regno = 85;
    cfg.sideband.basic_block_live_at_start[0] = {4,  5,  6,  32, 33, 34, 35, 36,
                                                 37, 38, 39, 40, 41, 42, 43};
    cfg.sideband.reg_n_refs[81] = 2;
    cfg.sideband.reg_n_sets[81] = 1;
    cfg.sideband.reg_n_deaths[81] = 1;
    cfg.sideband.reg_live_length[81] = 2;
    cfg.sideband.reg_n_calls_crossed[81] = 0;
    cfg.sideband.reg_renumber = {{81, 2}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.instructions = {
        two_step_frontier ? "(set (reg:DF 46 $f14) (plus:DF (reg:DF 40 $f8) (reg:DF 32 $f0))) "
                            "(expr_list:REG_DEAD (reg:DF 40 $f8) (nil))"
                          : "(set (reg:DF 46 $f14) (plus:DF (reg:DF 40 $f8) (reg:DF 42 $f10))) "
                            "(expr_list:REG_DEAD (reg:DF 40 $f8) (nil))",
        "(set (reg:DF 48 $f16) (mult:DF (reg:DF 42 $f10) (reg:DF 34 $f2))) "
        "(expr_list:REG_DEAD (reg:DF 42 $f10) (nil))",
        "(parallel[ (set (reg:SI 81) (fix:SI (reg:DF 34 $f2))) (clobber (reg:SI 3 v1)) "
        "(clobber (reg:DF 44 $f12)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 3 v1) (expr_list:REG_UNUSED (reg:DF 44 $f12) (nil)))",
        "(set (mem:DF (reg:SI 5 a1)) (reg:DF 46 $f14)) "
        "(expr_list:REG_DEAD (reg:DF 46 $f14) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
        "(set (mem:DF (reg:SI 6 a2)) (reg:DF 48 $f16)) "
        "(expr_list:REG_DEAD (reg:DF 48 $f16) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 81) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 81) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))",
        "(use (reg/i:SI 2 v0))",
    };
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};

    const stages_0_6_internal::LocalAllocReplayCheckResult bad_check =
        stages_0_6_internal::CheckLocalAllocReplayAndExtractMustPrecede(cfg, o2_prof);
    ASSERT_TRUE(bad_check.mismatch.has_value());
    ASSERT_FALSE(bad_check.mismatch->guidance_perms.empty());
    const std::vector<size_t>& perm = bad_check.mismatch->guidance_perms[0];
    if (!two_step_frontier) {
      // Single-step sink of insn 0 past insn 2 (`[1, 2, 0, ...]`) suffices once
      // fresh liveness relocates `(REG_DEAD $f10)` off insn 1 onto insn 0.
      EXPECT_EQ(perm[0], 1u);
      EXPECT_EQ(perm[1], 2u);
      EXPECT_EQ(perm[2], 0u);
    } else {
      // Multi-step frontier sinks both insn 0 and insn 1 past insn 2 (`fix:SI`).
      EXPECT_EQ(perm[0], 2u);
    }
    RtlControlFlowGraph reordered = apply_perm(cfg, perm);
    if (!two_step_frontier) {
      // Reflect post-permutation liveness relocation of `(REG_DEAD $f10)` from
      // old insn 1 (now at idx 0) onto old insn 0 (now at idx 2).
      reordered.rpo_blocks[0].instructions[0] =
          "(set (reg:DF 48 $f16) (mult:DF (reg:DF 42 $f10) (reg:DF 34 $f2)))";
      reordered.rpo_blocks[0].instructions[2] =
          "(set (reg:DF 46 $f14) (plus:DF (reg:DF 40 $f8) (reg:DF 42 $f10))) "
          "(expr_list:REG_DEAD (reg:DF 40 $f8) (expr_list:REG_DEAD (reg:DF 42 $f10) (nil)))";
      reordered.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    }
    const stages_0_6_internal::LocalAllocReplayCheckResult fixed_check =
        stages_0_6_internal::CheckLocalAllocReplayAndExtractMustPrecede(reordered, o2_prof);
    EXPECT_FALSE(fixed_check.mismatch.has_value());
  }

  // 2. Direction A extended (renumbered pseudo setup hoist) + negative
  //    `unspec_volatile` scheduling barrier (`sched.c:1945-1971`):
  //    Local pseudo `r80` (`target = $v1=3`) gets `$v0=2` because an
  //    independent setup of pseudo `r81` (`reg_renumber[81] = 2`, live across
  //    the rest of the block) was delayed past `r80`. Direction A extended
  //    hoists `r81`'s def ahead of `r80` (`mis` 1 -> 0); inserting an
  //    `unspec_volatile` barrier between `r80` and `r81` blocks the hoist.
  for (bool insert_volatile_barrier : {false, true}) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.sideband.max_regno = 85;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6};
    cfg.sideband.reg_n_refs[80] = 2;
    cfg.sideband.reg_n_sets[80] = 1;
    cfg.sideband.reg_n_deaths[80] = 1;
    cfg.sideband.reg_live_length[80] = 2;
    cfg.sideband.reg_n_calls_crossed[80] = 0;
    cfg.sideband.reg_n_refs[81] = 2;
    cfg.sideband.reg_n_sets[81] = 1;
    cfg.sideband.reg_n_deaths[81] = 1;
    cfg.sideband.reg_live_length[81] = 2;
    cfg.sideband.reg_n_calls_crossed[81] = 0;
    cfg.sideband.reg_renumber = {{80, 3}, {81, 2}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.instructions = {
        "(set (reg:SI 80) (plus:SI (reg:SI 4 a0) (const_int 5)))",
        "(set (mem:SI (reg:SI 6 a2)) (reg:SI 80)) "
        "(expr_list:REG_DEAD (reg:SI 80) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))",
    };
    if (insert_volatile_barrier) {
      b0.instructions.push_back("(unspec_volatile [ (const_int 0) ] 0)");
    }
    b0.instructions.push_back(
        "(set (reg:SI 81) (plus:SI (reg:SI 5 a1) (const_int 9))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.instructions.push_back(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 81) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 81) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil)))");
    b0.instructions.push_back("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};

    const stages_0_6_internal::LocalAllocReplayCheckResult check =
        stages_0_6_internal::CheckLocalAllocReplayAndExtractMustPrecede(cfg, o2_prof);
    ASSERT_TRUE(check.mismatch.has_value());
    if (insert_volatile_barrier) {
      EXPECT_TRUE(check.mismatch->guidance_perms.empty());
    } else {
      ASSERT_FALSE(check.mismatch->guidance_perms.empty());
      const RtlControlFlowGraph reordered = apply_perm(cfg, check.mismatch->guidance_perms[0]);
      const stages_0_6_internal::LocalAllocReplayCheckResult fixed =
          stages_0_6_internal::CheckLocalAllocReplayAndExtractMustPrecede(reordered, o2_prof);
      EXPECT_FALSE(fixed.mismatch.has_value());
    }
  }

  // 3. Direction C (`local-alloc.c:1277-1305` `qty_compare_1` 1-step span
  //    adjustment): overlapping Pass-2 local pseudos `r80` (`target = 2`, span
  //    `[0, 3]`) and `r81` (`target = 3`, span `[1, 2]`) swap assignments
  //    because `r81` has a shorter span (`mis == 2`). Writing their dying
  //    results into cross-block pseudos `r82`/`r83` ensures neither gets a
  //    Pass-1 hard-reg suggestion (`phys_sugg`). Direction C shifts one
  //    boundary insn by 1 step (`[0, 1, 3, 2, ...]`), restoring `r80 -> 2`,
  //    `r81 -> 3` (`mis == 0`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.sideband.max_regno = 85;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5};
    cfg.sideband.basic_block_live_at_start[1] = {82, 83};
    for (int p : {80, 81, 82, 83}) {
      cfg.sideband.reg_n_refs[p] = 2;
      cfg.sideband.reg_n_sets[p] = 1;
      cfg.sideband.reg_n_deaths[p] = 1;
      cfg.sideband.reg_live_length[p] = 2;
      cfg.sideband.reg_n_calls_crossed[p] = 0;
    }
    cfg.sideband.reg_renumber = {{80, 2}, {81, 3}, {82, 8}, {83, 9}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.instructions = {
        "(set (reg:SI 80) (plus:SI (reg:SI 4 a0) (const_int 1)))",
        "(set (reg:SI 81) (plus:SI (reg:SI 5 a1) (const_int 2)))",
        "(set (reg:SI 82) (xor:SI (reg:SI 81) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 81) (nil))",
        "(set (reg:SI 83) (xor:SI (reg:SI 80) (const_int 5))) "
        "(expr_list:REG_DEAD (reg:SI 80) (nil))",
        "(set (reg:SI 82) (plus:SI (reg:SI 82) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 83) (plus:SI (reg:SI 83) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
    };
    b0.SyncRtlInsnsFromInstructions();
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.instructions = {
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 82) (reg:SI 83))) "
        "(expr_list:REG_DEAD (reg:SI 82) (expr_list:REG_DEAD (reg:SI 83) (nil)))",
        "(use (reg/i:SI 2 v0))",
    };
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};

    const stages_0_6_internal::LocalAllocReplayCheckResult bad_check =
        stages_0_6_internal::CheckLocalAllocReplayAndExtractMustPrecede(cfg, o2_prof);
    ASSERT_TRUE(bad_check.mismatch.has_value());
    EXPECT_EQ(bad_check.mismatch->mismatches, 2u);
    ASSERT_FALSE(bad_check.mismatch->guidance_perms.empty());
    const RtlControlFlowGraph reordered = apply_perm(cfg, bad_check.mismatch->guidance_perms[0]);
    const stages_0_6_internal::LocalAllocReplayCheckResult fixed =
        stages_0_6_internal::CheckLocalAllocReplayAndExtractMustPrecede(reordered, o2_prof);
    EXPECT_FALSE(fixed.mismatch.has_value());
  }
}

TEST(Stages06PipelineTest,
     LocalAllocDirectionCCombinedQtySpanAndSiblingClobberGroupHoistPositiveAndNegative) {
  // Mirrors `local-alloc.c:1277-1305` (`qty_compare_1` over combined
  // `LocalBlockQty` spans) and `sched.c:2385-2429` (order-preserving sibling
  // `REG_LIBCALL` clobber-group hoist):
  // - Positive: two overlapping combined `LocalBlockQty` chains (`r80`+`r81`
  //   with `target = $2`, birth at a load `idx 0`, and `r82`+`r83` with
  //   `target = $3`, birth at `idx 2`) have inverted `qty_compare_1` order
  //   because `r80`'s load was hoisted too early; Direction C computes the exact
  //   combined-qty tie-break load sink and reduces mismatches to 0.
  // - Negative: inserting an `unspec_volatile` scheduling barrier between the
  //   birth load and the overlapping quantity prevents any legal Direction C
  //   move from reaching `mis == 0`, so `guidance_perms` stays empty.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto apply_perm = [](const RtlControlFlowGraph& in, const std::vector<size_t>& perm) {
    RtlControlFlowGraph out = in;
    std::vector<std::string> reordered;
    reordered.reserve(perm.size());
    for (size_t idx : perm) {
      reordered.push_back(in.rpo_blocks[0].instructions[idx]);
    }
    out.rpo_blocks[0].instructions = std::move(reordered);
    out.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return out;
  };

  for (bool insert_barrier : {false, true}) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.sideband.max_regno = 90;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6};
    cfg.sideband.basic_block_live_at_start[1] = {86, 87};
    for (int p : {80, 81, 82, 83, 86, 87}) {
      cfg.sideband.reg_n_refs[p] = 2;
      cfg.sideband.reg_n_sets[p] = 1;
      cfg.sideband.reg_n_deaths[p] = 1;
      cfg.sideband.reg_live_length[p] = 3;
      cfg.sideband.reg_n_calls_crossed[p] = 0;
    }
    // Combined qty `{80, 81}` expects `$2`; combined qty `{82, 83}` expects `$3`.
    cfg.sideband.reg_renumber = {
        {80, 2}, {81, 2}, {82, 3}, {83, 3}, {86, 8}, {87, 9},
    };
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    // `r80` born at a hoisted load (`idx 0`), combined into `r81` (`idx 4`)
    // dying at `idx 7`; `r82` born at `idx 2`, combined into `r83` (`idx 3`)
    // dying at `idx 6`. Initial combined spans: `{80,81}` = `[0,7]` (len 7) vs
    // `{82,83}` = `[2,6]` (len 4) -> `local_alloc` gives `$2` to `{82,83}` and
    // `$3` to `{80,81}` (`mismatches == 4`). Sinking the load `idx 0` shrinks
    // `{80,81}` below `{82,83}` and restores `{80,81} -> $2, {82,83} -> $3`.
    b0.instructions.push_back("(set (reg:SI 80) (mem:SI (reg:SI 6 a2)))");
    if (insert_barrier) {
      b0.instructions.push_back("(unspec_volatile [ (const_int 0) ] 0)");
    }
    b0.instructions.push_back("(set (reg:SI 86) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.instructions.push_back("(set (reg:SI 82) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    b0.instructions.push_back(
        "(set (reg:SI 83) (reg:SI 82)) (expr_list:REG_DEAD (reg:SI 82) (nil))");
    b0.instructions.push_back(
        "(set (reg:SI 81) (reg:SI 80)) (expr_list:REG_DEAD (reg:SI 80) (nil))");
    b0.instructions.push_back("(set (reg:SI 87) (plus:SI (reg:SI 4 a0) (const_int 3)))");
    b0.instructions.push_back(
        "(set (reg:SI 86) (xor:SI (reg:SI 86) (reg:SI 83))) "
        "(expr_list:REG_DEAD (reg:SI 83) (nil))");
    b0.instructions.push_back(
        "(set (reg:SI 87) (xor:SI (reg:SI 87) (reg:SI 81))) "
        "(expr_list:REG_DEAD (reg:SI 81) (nil))");
    // Keep `$4, $5, $6` live past both quantities so neither gets a Pass-1
    // `qty_phys_sugg` (`local-alloc.c:1277-1305` pure Pass-2 competition).
    b0.instructions.push_back(
        "(set (reg:SI 86) (plus:SI (reg:SI 86) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.instructions.push_back(
        "(set (reg:SI 87) (plus:SI (reg:SI 87) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.instructions.push_back(
        "(set (reg:SI 86) (xor:SI (reg:SI 86) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.instructions = {
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 86) (reg:SI 87))) "
        "(expr_list:REG_DEAD (reg:SI 86) (expr_list:REG_DEAD (reg:SI 87) (nil)))",
        "(use (reg/i:SI 2 v0))",
    };
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};

    const stages_0_6_internal::LocalAllocReplayCheckResult check =
        stages_0_6_internal::CheckLocalAllocReplayAndExtractMustPrecede(cfg, o2_prof);
    ASSERT_TRUE(check.mismatch.has_value());
    EXPECT_EQ(check.mismatch->mismatches, 4u);
    if (insert_barrier) {
      EXPECT_TRUE(check.mismatch->guidance_perms.empty());
    } else {
      ASSERT_FALSE(check.mismatch->guidance_perms.empty());
      const RtlControlFlowGraph reordered = apply_perm(cfg, check.mismatch->guidance_perms[0]);
      const stages_0_6_internal::LocalAllocReplayCheckResult fixed =
          stages_0_6_internal::CheckLocalAllocReplayAndExtractMustPrecede(reordered, o2_prof);
      EXPECT_FALSE(fixed.mismatch.has_value());
    }
  }
}

TEST_F(Stages0To6PipelineTest,
       ApplyPreferredOutputDeadNoteOrdersPreservesCallFusagePositiveAndNegative) {
  // Positive: reordering the `REG_DEAD` multiset on a `CALL_INSN` carrying
  // inline `call_fusage` updates only the `REG_DEAD` note order while
  // preserving `call_fusage` verbatim.
  const std::string call_with_fusage =
      "(call (mem:SI (symbol_ref:SI \"helper\")) (const_int 0)) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))) "
      "(expr_list (use (reg:SI 4 a0)) (expr_list (use (reg:SI 5 a1)) (nil)))";
  auto parsed_init = ParsePatternAndNotes(call_with_fusage);
  ASSERT_TRUE(parsed_init.ok()) << parsed_init.status();
  ASSERT_EQ(parsed_init->call_fusage.size(), 2u);

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kCombine;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].instructions = {call_with_fusage};
  cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

  StageGuidance g_pos;
  g_pos.preferred_output_dead_note_orders[0][0] = {5, 4};
  stages_0_6_internal::ApplyPreferredOutputDeadNoteOrders(&cfg, g_pos);

  auto parsed_after = ParsePatternAndNotes(cfg.rpo_blocks[0].instructions[0]);
  ASSERT_TRUE(parsed_after.ok()) << parsed_after.status();
  ASSERT_EQ(parsed_after->reg_notes.size(), 2u);
  EXPECT_EQ(parsed_after->reg_notes[0].datum.RegNo(), 5);
  EXPECT_EQ(parsed_after->reg_notes[1].datum.RegNo(), 4);
  EXPECT_EQ(parsed_after->call_fusage, parsed_init->call_fusage)
      << cfg.rpo_blocks[0].instructions[0];

  // Negative: a mismatched desired multiset `{6, 4}` must leave the instruction
  // completely untouched (never adding, deleting, or editing notes).
  const std::string before_neg = cfg.rpo_blocks[0].instructions[0];
  StageGuidance g_neg;
  g_neg.preferred_output_dead_note_orders[0][0] = {6, 4};
  stages_0_6_internal::ApplyPreferredOutputDeadNoteOrders(&cfg, g_neg);
  EXPECT_EQ(cfg.rpo_blocks[0].instructions[0], before_neg);
}

TEST_F(Stages0To6PipelineTest, BuildGlobalAllocGuidanceSymmetricDeathSinkingPositiveAndNegative) {
  // Mirrors `global.c:594-607` (`allocno_compare` `allocno_live_length`) +
  // `reload1.c:3497` (`retry_global_alloc`): when `sched2` hoisted `target_hr`'s
  // (`$17 s1`) killing consumer `k = 1` ahead of `sim_hr`'s (`$16 s0`) killing
  // consumer `i = 2`, symmetric death-site sinking emits a guidance permutation
  // sinking `1` past `2` (`{0, 2, 1, 3}`); if `2` writes `$8 t0` read by `1`
  // (a data-dependency conflict), sinking `1` past `2` is rejected.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  auto make_cfg = [&](bool conflict_blocks_sink) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly(
        "(set (reg:SI 9 t1) (plus:SI (reg:SI 17 s1) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))");
    b0.AddPatternOnly(conflict_blocks_sink
                          ? "(set (reg:SI 8 t0) (plus:SI (reg:SI 16 s0) (const_int 3))) "
                            "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))"
                          : "(set (reg:SI 10 t2) (plus:SI (reg:SI 16 s0) (const_int 3))) "
                            "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 9 t1) (reg:SI 8 t0)))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  const std::vector<std::vector<size_t>> pos_perms =
      stages_0_6_internal::BuildGlobalAllocGuidanceForSingleMismatchSite(
          make_cfg(/*conflict_blocks_sink=*/false), /*b=*/0, /*regno=*/80, /*target_hr=*/17,
          /*sim_hr=*/16, /*nregs=*/1, o2_prof);
  const std::vector<size_t> expected_sink = {0, 2, 1, 3};
  EXPECT_NE(std::find(pos_perms.begin(), pos_perms.end(), expected_sink), pos_perms.end());

  const std::vector<std::vector<size_t>> neg_perms =
      stages_0_6_internal::BuildGlobalAllocGuidanceForSingleMismatchSite(
          make_cfg(/*conflict_blocks_sink=*/true), /*b=*/0, /*regno=*/80, /*target_hr=*/17,
          /*sim_hr=*/16, /*nregs=*/1, o2_prof);
  EXPECT_EQ(std::find(neg_perms.begin(), neg_perms.end(), expected_sink), neg_perms.end());
}

TEST(Stages0To6PipelineUnitTest, ApplyStage4ConstDoubleInitHoistChoicesPositiveAndNegative) {
  auto make_cfg = [](std::vector<std::string> insns, std::vector<std::pair<int, int>> renumber) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    RtlBasicBlock blk;
    blk.id = 0;
    blk.instructions = std::move(insns);
    blk.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(blk));
    for (const auto& [regno, hr] : renumber) {
      cfg.sideband.reg_renumber[regno] = hr;
    }
    return cfg;
  };

  // Positive: an unallocated `REG_EQUIV (const_double ...)` init preceded by
  // two non-barrier insns emits one block-scoped Stage-4 `ChoicePoint` with
  // `num_alternatives = 3` (`alt 0` unchanged; `alt 1/2` hoist 1/2 insns).
  const std::string insn0 = "(set (reg:SI 80) (plus:SI (reg:SI 4 a0) (const_int 1)))";
  const std::string insn1 = "(set (reg:SI 81) (plus:SI (reg:SI 5 a1) (const_int 2)))";
  const std::string init_insn =
      "(set (reg:DF 90) (const_double:DF (cc0) 0 0)) "
      "(expr_list:REG_EQUIV (const_double:DF (cc0) 0 0) (nil))";
  const std::string use_insn = "(set (reg:DF 91) (plus:DF (reg:DF 90) (reg:DF 44 $f12)))";

  RtlControlFlowGraph pos_alt0 =
      make_cfg({insn0, insn1, init_insn, use_insn}, {{80, 2}, {81, 3}, {90, -1}});
  std::vector<ChoicePoint> choices;
  stages_0_6_internal::ApplyStage4ConstDoubleInitHoistChoices(&pos_alt0, {}, &choices);
  ASSERT_EQ(choices.size(), 1u);
  EXPECT_EQ(choices[0].stage, PipelineStage::kStage4GregReload);
  EXPECT_EQ(choices[0].scope.block_indices, (absl::btree_set<size_t>{0}));
  EXPECT_EQ(choices[0].num_alternatives, 3u);
  EXPECT_EQ(pos_alt0.rpo_blocks[0].instructions,
            (std::vector<std::string>{insn0, insn1, init_insn, use_insn}));

  RtlControlFlowGraph pos_alt1 =
      make_cfg({insn0, insn1, init_insn, use_insn}, {{80, 2}, {81, 3}, {90, -1}});
  stages_0_6_internal::ApplyStage4ConstDoubleInitHoistChoices(&pos_alt1,
                                                              {{choices[0].choice_id, 1}}, nullptr);
  EXPECT_EQ(pos_alt1.rpo_blocks[0].instructions,
            (std::vector<std::string>{insn0, init_insn, insn1, use_insn}));
  EXPECT_EQ(pos_alt1.rpo_blocks[0].rtl_insns.size(), pos_alt1.rpo_blocks[0].instructions.size());

  RtlControlFlowGraph pos_alt2 =
      make_cfg({insn0, insn1, init_insn, use_insn}, {{80, 2}, {81, 3}, {90, -1}});
  stages_0_6_internal::ApplyStage4ConstDoubleInitHoistChoices(&pos_alt2,
                                                              {{choices[0].choice_id, 2}}, nullptr);
  EXPECT_EQ(pos_alt2.rpo_blocks[0].instructions,
            (std::vector<std::string>{init_insn, insn0, insn1, use_insn}));

  // Negative 1: when the pseudo is hard-reg allocated (`reg_renumber[90] >= 0`),
  // no Stage-4 hoist choice is emitted.
  RtlControlFlowGraph neg_alloc =
      make_cfg({insn0, insn1, init_insn, use_insn}, {{80, 2}, {81, 3}, {90, 40}});
  std::vector<ChoicePoint> neg_alloc_choices;
  stages_0_6_internal::ApplyStage4ConstDoubleInitHoistChoices(&neg_alloc, {}, &neg_alloc_choices);
  EXPECT_TRUE(neg_alloc_choices.empty());

  // Negative 2: a preceding `CALL_INSN` barrier blocks hoisting past the call
  // (`max_steps == 0` -> no choice emitted).
  const std::string call_insn = "(call (mem:SI (symbol_ref:SI \"helper\")) (const_int 16))";
  RtlControlFlowGraph neg_call =
      make_cfg({insn0, call_insn, init_insn, use_insn}, {{80, 2}, {90, -1}});
  std::vector<ChoicePoint> neg_call_choices;
  stages_0_6_internal::ApplyStage4ConstDoubleInitHoistChoices(&neg_call, {}, &neg_call_choices);
  EXPECT_TRUE(neg_call_choices.empty());

  // Negative 3: a preceding `CALL_INSN` one step earlier bounds `max_steps` to 1
  // so the init cannot hoist past the call.
  RtlControlFlowGraph neg_partial =
      make_cfg({call_insn, insn1, init_insn, use_insn}, {{81, 3}, {90, -1}});
  std::vector<ChoicePoint> neg_partial_choices;
  stages_0_6_internal::ApplyStage4ConstDoubleInitHoistChoices(&neg_partial, {},
                                                              &neg_partial_choices);
  ASSERT_EQ(neg_partial_choices.size(), 1u);
  EXPECT_EQ(neg_partial_choices[0].num_alternatives, 2u);
}

TEST(Stages0To6PipelineUnitTest, VerifySched1ReplaySidebandMatchPositiveAndNegative) {
  auto make_cfg = [](std::vector<std::pair<int, int>> reg_n_sets,
                     std::vector<std::pair<int, int>> reg_n_calls_crossed) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.SyncRtlInsnsFromInstructions();
    RtlBasicBlock b1;
    b1.id = 1;
    b1.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    for (const auto& [r, v] : reg_n_sets) cfg.sideband.reg_n_sets[r] = v;
    for (const auto& [r, v] : reg_n_calls_crossed) cfg.sideband.reg_n_calls_crossed[r] = v;
    return cfg;
  };

  // Positive: matching `reg_n_sets == 1` parity (including `2 vs 3`, both != 1)
  // and non-zero `reg_n_calls_crossed` pass cleanly.
  {
    const RtlControlFlowGraph in = make_cfg({{72, 1}, {73, 2}}, {{72, 1}});
    const RtlControlFlowGraph rep = make_cfg({{72, 1}, {73, 3}}, {{72, 2}});
    ConflictWitness conflict;
    EXPECT_TRUE(stages_0_6_internal::VerifySched1ReplaySidebandMatch(in, rep, &conflict));
    EXPECT_TRUE(conflict.blamed_blocks.empty());
  }

  // Negative 1: `reg_n_sets` flips across `== 1` (`2 -> 1`) on pseudo `73` in B1
  // -> rejected with `kStage6Sched1PreAlloc` blaming block `{1}`.
  {
    const RtlControlFlowGraph in = make_cfg({{72, 1}, {73, 2}}, {});
    const RtlControlFlowGraph rep = make_cfg({{72, 1}, {73, 1}}, {});
    ConflictWitness conflict;
    EXPECT_FALSE(stages_0_6_internal::VerifySched1ReplaySidebandMatch(in, rep, &conflict));
    EXPECT_EQ(conflict.failing_stage, PipelineStage::kStage6Sched1PreAlloc);
    EXPECT_EQ(conflict.blamed_blocks, (absl::btree_set<size_t>{1}));
  }

  // Negative 2: positive `reg_n_calls_crossed` cleared to `0` on pseudo `72` in
  // B0 -> rejected with `kStage6Sched1PreAlloc` blaming block `{0}`.
  {
    const RtlControlFlowGraph in = make_cfg({{72, 1}}, {{72, 1}});
    const RtlControlFlowGraph rep = make_cfg({{72, 1}}, {});
    ConflictWitness conflict;
    EXPECT_FALSE(stages_0_6_internal::VerifySched1ReplaySidebandMatch(in, rep, &conflict));
    EXPECT_EQ(conflict.failing_stage, PipelineStage::kStage6Sched1PreAlloc);
    EXPECT_EQ(conflict.blamed_blocks, (absl::btree_set<size_t>{0}));
  }
}

TEST_F(Stages0To6PipelineTest,
       Stage7And8DeadNoteBackPropagationCaseACaseBAndStage8MemoDeterminism) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // Build a `.07.sched` / `.06.combine` CFG where insn 2 has reversed `REG_DEAD`
  // order `(73, 72)` while GCC `flow.c` emits `(72, 73)`.
  auto make_reversed_dead_cfg = [](RtlPassKind pass) {
    RtlControlFlowGraph cfg;
    cfg.pass = pass;
    cfg.sideband.max_regno = 76;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5};
    cfg.sideband.reg_n_refs[72] = 2;
    cfg.sideband.reg_n_refs[73] = 2;
    cfg.sideband.reg_n_sets[72] = 1;
    cfg.sideband.reg_n_sets[73] = 1;
    cfg.sideband.reg_n_deaths[72] = 1;
    cfg.sideband.reg_n_deaths[73] = 1;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 72) (mem:SI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 73) (mem:SI (reg:SI 5 a1))) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 73))) "
        "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 72) (nil)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
    return cfg;
  };

  gcc_harness::RightInverseVerifier local_verifier(gcc_ctx, hooks, nullptr);

  // 1) Case A (1-hop repair at Stage 7): Stage 8 emits `preferred_block_dead_note_orders`
  //    to Stage 7 (`verify_combine_replay = false`), which reorders its `.05.flow`
  //    output in place so Stage 8 converges in 1 backtrack and replays through live GCC.
  {
    ClearStages0To6MemoCaches();
    const RtlControlFlowGraph combine_in = make_reversed_dead_cfg(RtlPassKind::kCombine);
    const PipelineSolver solver = MakeStages0To6PipelineSolver(
        o2_prof, RtlPassKind::kCse2,
        {.verify_combine_replay = false, .start_pass = RtlPassKind::kCombine});
    const PipelineSearchResult res = solver.SolveFromCfg(combine_in);
    ASSERT_TRUE(res.ok) << res.last_conflict.reason;
    EXPECT_EQ(res.stats.backtracks, 1u);
    const RtlControlFlowGraph& p7 = res.stage_cfgs.at(PipelineStage::kStage7Combine);
    const RtlControlFlowGraph& p8 = res.stage_cfgs.at(PipelineStage::kStage8Flow);
    EXPECT_EQ(p8.pass, RtlPassKind::kCse2);

    gcc_ctx->BeginFunction("s78_case_a_flow");
    hooks->ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult flow_res =
        local_verifier.VerifyFlowStageRightInverse(p7, p8);
    EXPECT_TRUE(flow_res.matches) << flow_res.diff_detail;
  }

  // 1b) Case A with `verify_combine_replay = true`: Stage 7 splits MIPS4
  //     `madd.s` (`fmadd_split`) into `t1 = f12 * f14; f0 = t1 + f2`, emitting
  //     `sub1` with `REG_DEAD` order `(f2, t1)` while `flow.c` visits
  //     `XEXP(1)=f2` before `XEXP(0)=t1` and expects `(t1, f2)`. Stage 8 sends
  //     `preferred_block_dead_note_orders` back to Stage 7; Stage 7 reorders
  //     `sub1` and replays `combine_model::RunCombinePass` cleanly because
  //     `combine` folds `sub0+sub1` back into `madd.s` and drops `REG_DEAD t1`,
  //     absorbing the `.05.flow` dead-note permutation (`backtracks == 1`),
  //     passing BOTH live GCC `VerifyCombineStageRightInverse` and
  //     `VerifyFlowStageRightInverse`.
  {
    ClearStages0To6MemoCaches();
    const CompilationProfile mips4_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips4"}};
    RtlControlFlowGraph combine_in;
    combine_in.pass = RtlPassKind::kCombine;
    combine_in.sideband.is_leaf_function = true;
    combine_in.sideband.max_regno = 72;
    combine_in.sideband.basic_block_live_at_start = {{0, {29, 31, 34, 44, 46}}};
    combine_in.rpo_blocks.resize(1);
    combine_in.rpo_blocks[0].id = 0;
    combine_in.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 32 $f0) (plus:SF (mult:SF (reg:SF 44 $f12) (reg:SF 46 $f14)) "
        "(reg:SF 34 $f2))) "
        "(expr_list:REG_DEAD (reg:SF 46 $f14) (expr_list:REG_DEAD (reg:SF 44 $f12) "
        "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))))");
    combine_in.rpo_blocks[0].AddPatternOnly(
        "(use (reg:SF 32 $f0)) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil))");

    const PipelineSolver solver =
        MakeStages0To6PipelineSolver(mips4_o2, RtlPassKind::kCse2,
                                     {.verify_combine_replay = true,
                                      .verify_flow_replay = true,
                                      .start_pass = RtlPassKind::kCombine});
    const PipelineSearchResult res = solver.SolveFromCfg(combine_in);
    ASSERT_TRUE(res.ok) << res.last_conflict.reason;
    EXPECT_EQ(res.stats.backtracks, 1u);
    const RtlControlFlowGraph& p7 = res.stage_cfgs.at(PipelineStage::kStage7Combine);
    const RtlControlFlowGraph& p8 = res.stage_cfgs.at(PipelineStage::kStage8Flow);
    EXPECT_EQ(p8.pass, RtlPassKind::kCse2);

    gcc_ctx->BeginFunction("s78_case_a_verified_combine");
    hooks->ApplyCompilationProfile(mips4_o2);
    const gcc_harness::RightInverseResult comb_res =
        local_verifier.VerifyCombineStageRightInverse(combine_in, p7);
    EXPECT_TRUE(comb_res.matches) << comb_res.diff_detail;

    gcc_ctx->BeginFunction("s78_case_a_verified_flow");
    hooks->ApplyCompilationProfile(mips4_o2);
    const gcc_harness::RightInverseResult flow_res =
        local_verifier.VerifyFlowStageRightInverse(p7, p8);
    EXPECT_TRUE(flow_res.matches) << flow_res.diff_detail;
  }

  // 2) Case B (2-hop passthrough repair: Stage 8 -> Stage 7 -> Stage 6 with full
  //    `verify_combine_replay = true` & `verify_flow_replay = true`):
  //    - Round 1: Stage 8 rejects reversed `(73, 72)` -> sends `(72, 73)` to Stage 7.
  //    - Round 2: Stage 7 reorders `p7`, replays `combine_model::RunCombinePass`,
  //      catches mismatch against `in`, diffs `replayed` directly against `in`
  //      (Case B), and forwards `(72, 73)` one hop back to Stage 6.
  //    - Round 3: Stage 6 reorders `p6` to `(72, 73)` -> Stage 7 sees zero note
  //      diff (fast-skip) -> Stage 8 converges in 2 backtracks, and BOTH
  //      `VerifyCombineStageRightInverse(p6, p7)` and `VerifyFlowStageRightInverse(p7, p8)`
  //      pass live GCC!
  {
    ClearStages0To6MemoCaches();
    const RtlControlFlowGraph sched_in = make_reversed_dead_cfg(RtlPassKind::kSched);
    const PipelineSolver solver = MakeStages0To6PipelineSolver(o1_prof, RtlPassKind::kCse2,
                                                               {.verify_sched_replay = true,
                                                                .verify_combine_replay = true,
                                                                .verify_flow_replay = true,
                                                                .start_pass = RtlPassKind::kSched});
    const PipelineSearchResult res = solver.SolveFromCfg(sched_in);
    ASSERT_TRUE(res.ok) << res.last_conflict.reason;
    EXPECT_EQ(res.stats.backtracks, 2u);
    const RtlControlFlowGraph& p6 = res.stage_cfgs.at(PipelineStage::kStage6Sched1PreAlloc);
    const RtlControlFlowGraph& p7 = res.stage_cfgs.at(PipelineStage::kStage7Combine);
    const RtlControlFlowGraph& p8 = res.stage_cfgs.at(PipelineStage::kStage8Flow);

    gcc_ctx->BeginFunction("s78_case_b_combine");
    hooks->ApplyCompilationProfile(o1_prof);
    const gcc_harness::RightInverseResult comb_res =
        local_verifier.VerifyCombineStageRightInverse(p6, p7);
    EXPECT_TRUE(comb_res.matches) << comb_res.diff_detail;

    gcc_ctx->BeginFunction("s78_case_b_flow");
    hooks->ApplyCompilationProfile(o1_prof);
    const gcc_harness::RightInverseResult flow_res =
        local_verifier.VerifyFlowStageRightInverse(p7, p8);
    EXPECT_TRUE(flow_res.matches) << flow_res.diff_detail;
  }

  // 3) Stage 8 `ClearStages0To6MemoCaches()` cold-vs-warm determinism across
  //    a full Stages 0..8 solve (`kCse2`).
  {
    constexpr std::string_view kSrc =
        "int s8_memo_probe(int a, int b) {\n"
        "  int x = a + b;\n"
        "  if (x > 3) return x ^ a;\n"
        "  return x - b;\n"
        "}\n";
    const std::vector<std::string> flags = {"-O2", "-mips2"};
    const FunctionCompilationTrace trace =
        hooks->TraceForwardCompilation(kSrc, "s8_memo_probe", flags, "s8_memo_probe");
    ASSERT_FALSE(trace.stage0_input.machine_words.empty());

    ClearStages0To6MemoCaches();
    const PipelineSolver solver =
        MakeStages0To6PipelineSolver(trace.stage0_input.profile, RtlPassKind::kCse2);
    const PipelineSearchResult cold = solver.SolveFromStage0(trace.stage0_input);
    const PipelineSearchResult warm = solver.SolveFromStage0(trace.stage0_input);
    ClearStages0To6MemoCaches();
    const PipelineSearchResult reset = solver.SolveFromStage0(trace.stage0_input);

    ASSERT_TRUE(cold.ok) << cold.last_conflict.reason;
    ASSERT_TRUE(warm.ok) << warm.last_conflict.reason;
    ASSERT_TRUE(reset.ok) << reset.last_conflict.reason;
    EXPECT_EQ(cold.stats.backtracks, warm.stats.backtracks);
    EXPECT_EQ(cold.stats.backtracks, reset.stats.backtracks);
    const RtlControlFlowGraph& c8 = cold.stage_cfgs.at(PipelineStage::kStage8Flow);
    const RtlControlFlowGraph& w8 = warm.stage_cfgs.at(PipelineStage::kStage8Flow);
    const RtlControlFlowGraph& r8 = reset.stage_cfgs.at(PipelineStage::kStage8Flow);
    EXPECT_TRUE(c8.CompareAgainst(w8).MatchesExactly());
    EXPECT_TRUE(c8.CompareAgainst(r8).MatchesExactly());
  }
}

TEST_F(Stages0To6PipelineTest,
       BuildSched1GuidancePermutationsPreservesLeadingAndTrailingNotesOnNonZeroBlock) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kSched;
  cfg.sideband.max_regno = 76;
  cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31};
  cfg.sideband.basic_block_live_at_start[1] = {4, 5, 6, 29, 31};
  cfg.sideband.reg_n_refs = {{72, 2}, {73, 2}};
  cfg.sideband.reg_n_sets = {{72, 1}, {73, 1}};
  cfg.sideband.reg_n_deaths = {{72, 1}, {73, 1}};
  cfg.sideband.reg_live_length = {{72, 2}, {73, 2}};

  RtlBasicBlock b0;
  b0.id = 0;
  b0.instructions = {"(set (reg:SI 8 t0) (const_int 1))"};
  b0.successors = {1};
  b0.SyncRtlInsnsFromInstructions();

  // Block `1` (non-zero!) has leading `NOTE_INSN_LOOP_BEG`, 3 schedulable insns,
  // and trailing `NOTE_INSN_LOOP_END`.
  RtlBasicBlock b1;
  b1.id = 1;
  b1.has_label = true;
  b1.predecessors = {0};
  b1.instructions = {
      "(note NOTE_INSN_LOOP_BEG)",
      "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))",
      "(set (reg:SI 73) (mem:SI (reg:SI 5 a1)))",
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 73))) "
      "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 73) (nil)))",
      "(use (reg/i:SI 2 v0))",
      "(note NOTE_INSN_LOOP_END)",
  };
  b1.SyncRtlInsnsFromInstructions();
  cfg.rpo_blocks = {std::move(b0), std::move(b1)};

  // Positive: every guidance permutation on non-zero `block_idx = 1` keeps full
  // instruction count, fixes index `0` (`NOTE_INSN_LOOP_BEG`) and trailing
  // `(use)` + `NOTE_INSN_LOOP_END` indices in place, and forms a valid bijection.
  {
    StageGuidance guidance;
    const std::vector<std::vector<size_t>> perms =
        stages_0_6_internal::BuildSched1GuidancePermutations(cfg, cfg, /*block_idx=*/1, o2_prof,
                                                             guidance);
    ASSERT_FALSE(perms.empty());
    const size_t n = cfg.rpo_blocks[1].instructions.size();
    for (const std::vector<size_t>& perm : perms) {
      ASSERT_EQ(perm.size(), n);
      EXPECT_EQ(perm.front(), 0u);
      EXPECT_EQ(perm.back(), n - 1);
      std::vector<size_t> sorted = perm;
      std::sort(sorted.begin(), sorted.end());
      for (size_t i = 0; i < n; ++i) {
        EXPECT_EQ(sorted[i], i);
      }
    }
  }

  // Negative: when `block_idx = 1` is suppressed via `skip_order_guidance_blocks`,
  // no guidance permutations are emitted.
  {
    StageGuidance skipped;
    skipped.skip_order_guidance_blocks.insert(1);
    EXPECT_TRUE(stages_0_6_internal::BuildSched1GuidancePermutations(cfg, cfg, /*block_idx=*/1,
                                                                     o2_prof, skipped)
                    .empty());
  }
}

TEST_F(Stages0To6PipelineTest, Stage4AuthenticLocalRefsChoicePositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // Build a 2-block `.lreg` CFG where B0 has two overlapping single-block
  // local pseudos (`r72` -> `$v1 = 3`, `r74` -> `$v0 = 2`) whose `local-alloc`
  // `qty_compare_1` order is inverted at authentic `reg_n_refs = 2` (because
  // `r72` has shorter live span `[0, 2]` than `r74`'s `[1, 4]`, so `r72` would
  // steal `$v0 = 2` unless `r74`'s `reg_n_refs` was synthetically inflated to
  // `5` OR Stage 3 reorders the block), plus cross-block global `r73` whose
  // `reg_n_refs = 6` MUST NOT be touched.
  auto make_guided_lreg_cfg = []() {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.sideband.max_regno = 76;
    cfg.sideband.reg_renumber = {{72, 3}, {74, 2}, {73, 16}};
    cfg.sideband.reg_n_refs = {{72, 2}, {74, 5}, {73, 6}};
    cfg.sideband.reg_n_sets = {{72, 1}, {74, 1}, {73, 1}};
    cfg.sideband.reg_n_deaths = {{72, 1}, {74, 1}, {73, 1}};
    cfg.sideband.reg_live_length = {{72, 2}, {74, 4}, {73, 6}};
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {4, 5, 73, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.instructions = {
        "(set (reg:SI 72) (mem/u:SI (reg:SI 5 a1)))",
        "(set (reg:SI 74) (mem/u:SI (reg:SI 4 a0)))",
        "(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))",
        "(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (reg:SI 74))) "
        "(expr_list:REG_DEAD (reg:SI 74) (nil))",
        "(set (mem:SI (reg:SI 6 a2)) (reg:SI 7 a3)) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (expr_list:REG_DEAD (reg:SI 7 a3) (nil)))",
    };
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.instructions = {
        "(set (reg:SI 75) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 75))) "
        "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 75) (nil)))",
        "(use (reg/i:SI 2 v0))",
    };
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return cfg;
  };

  // Positive 1 (guided `mis > 0` with valid Stage-3 reorder): emits a
  // 2-alternative pseudo-scoped ChoicePoint on `r74`, preserves reconciled `5`
  // at `alt == 0` so Stage 6 settles first, restores authentic `2` at
  // `alt == 1`, and leaves cross-block `r73` at `6`.
  {
    RtlControlFlowGraph cfg = make_guided_lreg_cfg();
    std::vector<ChoicePoint> choices;
    stages_0_6_internal::ApplyStage4AuthenticLocalRefsChoices(&cfg, o2_prof, /*assignments=*/{},
                                                              StageGuidance{}, &choices);
    ASSERT_EQ(choices.size(), 1u);
    EXPECT_EQ(choices[0].stage, PipelineStage::kStage4GregReload);
    EXPECT_EQ(choices[0].num_alternatives, 2u);
    EXPECT_TRUE(choices[0].scope.block_indices.empty());
    EXPECT_EQ(choices[0].scope.pseudo_regs, (absl::btree_set<int>{74}));
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(74), 5);
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(73), 6);

    RtlControlFlowGraph alt1_cfg = make_guided_lreg_cfg();
    StageAssignments alt1;
    alt1[choices[0].choice_id] = 1;
    std::vector<ChoicePoint> alt1_choices;
    stages_0_6_internal::ApplyStage4AuthenticLocalRefsChoices(&alt1_cfg, o2_prof, alt1,
                                                              StageGuidance{}, &alt1_choices);
    ASSERT_EQ(alt1_choices.size(), 1u);
    EXPECT_EQ(alt1_cfg.sideband.reg_n_refs.at(74), 2);
    EXPECT_EQ(alt1_cfg.sideband.reg_n_refs.at(73), 6);
  }

  // Positive 2 (zero-cost `mis == 0`): when authentic refs already pass
  // `local_alloc` on B0 (`r72 -> $v0 = 2`, `r74 -> $v1 = 3`), restores
  // authentic `reg_n_refs[74] = 2` directly with zero ChoicePoints—even when
  // `skip_order_guidance_blocks` contains B0.
  {
    RtlControlFlowGraph cfg = make_guided_lreg_cfg();
    cfg.sideband.reg_renumber[72] = 2;
    cfg.sideband.reg_renumber[74] = 3;
    StageGuidance skip_order;
    skip_order.skip_order_guidance_blocks.insert(0);
    std::vector<ChoicePoint> choices;
    stages_0_6_internal::ApplyStage4AuthenticLocalRefsChoices(&cfg, o2_prof, /*assignments=*/{},
                                                              skip_order, &choices);
    EXPECT_TRUE(choices.empty());
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(74), 2);
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(73), 6);
  }

  // Negative 1: suppressing B0 via `guidance.suppress_choice_blocks` emits no
  // ChoicePoint and leaves `reg_n_refs[74]` untouched.
  {
    RtlControlFlowGraph cfg = make_guided_lreg_cfg();
    StageGuidance suppressed;
    suppressed.suppress_choice_blocks.insert(0);
    std::vector<ChoicePoint> choices;
    stages_0_6_internal::ApplyStage4AuthenticLocalRefsChoices(&cfg, o2_prof, /*assignments=*/{},
                                                              suppressed, &choices);
    EXPECT_TRUE(choices.empty());
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(74), 5);
  }

  // Positive 2b & Negative 2: spill-bearing functions (`!spill_slots.empty()`)
  // and high-pressure single-block leaves (`rpo_blocks.size() == 1` with
  // callee-saved local regs) emit the same lazy Stage-4 authentic-refs
  // ChoicePoint (`alt == 0` reconciled, `alt == 1` authentic) only when a
  // `mis == 0` intra-block reorder exists on a call-free block (positive),
  // skipping multi-block spill-free `max_regno > 160` functions, low-pressure
  // single-block leaves, and call-bearing / call-crossing blocks (negative).
  {
    RtlControlFlowGraph cfg = make_guided_lreg_cfg();
    cfg.sideband.spill_slots.push_back(
        RtlSpillSlotInfo{.frame_offset = 0, .byte_size = 4, .recovered_pseudo_regno = 75});
    std::vector<ChoicePoint> choices;
    stages_0_6_internal::ApplyStage4AuthenticLocalRefsChoices(&cfg, o2_prof, /*assignments=*/{},
                                                              StageGuidance{}, &choices);
    ASSERT_EQ(choices.size(), 1u);
    EXPECT_EQ(choices[0].debug_label, "stage4_authentic_local_refs_b0");
    EXPECT_EQ(choices[0].scope.pseudo_regs, (absl::btree_set<int>{74}));
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(74), 5);

    RtlControlFlowGraph alt1_cfg = make_guided_lreg_cfg();
    alt1_cfg.sideband.spill_slots.push_back(
        RtlSpillSlotInfo{.frame_offset = 0, .byte_size = 4, .recovered_pseudo_regno = 75});
    StageAssignments alt1_assign;
    alt1_assign[choices[0].choice_id] = 1;
    std::vector<ChoicePoint> alt1_choices;
    stages_0_6_internal::ApplyStage4AuthenticLocalRefsChoices(&alt1_cfg, o2_prof, alt1_assign,
                                                              StageGuidance{}, &alt1_choices);
    ASSERT_EQ(alt1_choices.size(), 1u);
    EXPECT_EQ(alt1_cfg.sideband.reg_n_refs.at(74), 2);

    // Stage 8 matching wide local-conflict detector triggers on call-free
    // spill-bearing block (positive) and skips call-bearing block (negative).
    RtlControlFlowGraph pre_flow = cfg;
    pre_flow.pass = RtlPassKind::kCse2;
    for (auto& blk : pre_flow.rpo_blocks) {
      for (std::string& s : blk.instructions) {
        if (const size_t pos = s.find(" (expr_list:"); pos != std::string::npos) {
          s.erase(pos);
        }
      }
      blk.SyncRtlInsnsFromInstructions();
    }
    EXPECT_EQ(stages_0_6_internal::FindStage8LocalRefInflationConflictBlock(cfg, pre_flow, o2_prof,
                                                                            StageGuidance{}),
              std::optional<size_t>(0));

    // Positive + Negative: single-block spill-free `max_regno > 160` leaf
    // without callee-saved regs emits a Stage-4 authentic-local-refs choice
    // when `<= 90` insns, and stays reconciled when `> 90` insns (`91` insns).
    RtlControlFlowGraph single_wide_cfg = make_guided_lreg_cfg();
    single_wide_cfg.sideband.max_regno = 170;
    single_wide_cfg.rpo_blocks.resize(1);
    single_wide_cfg.rpo_blocks[0].successors.clear();
    single_wide_cfg.sideband.basic_block_live_at_start.erase(1);
    single_wide_cfg.sideband.reg_renumber.erase(73);
    single_wide_cfg.sideband.reg_n_refs.erase(73);
    single_wide_cfg.sideband.reg_n_sets.erase(73);
    single_wide_cfg.sideband.reg_n_deaths.erase(73);
    single_wide_cfg.sideband.reg_live_length.erase(73);
    single_wide_cfg.rpo_blocks[0].instructions[2] =
        "(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int 4))) (reg:SI 72)) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))";
    single_wide_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    {
      RtlControlFlowGraph bounded_cfg = single_wide_cfg;
      std::vector<ChoicePoint> bounded_choices;
      stages_0_6_internal::ApplyStage4AuthenticLocalRefsChoices(
          &bounded_cfg, o2_prof, /*assignments=*/{}, StageGuidance{}, &bounded_choices);
      EXPECT_EQ(bounded_choices.size(), size_t{1});
    }
    while (single_wide_cfg.rpo_blocks[0].instructions.size() <= 90) {
      single_wide_cfg.rpo_blocks[0].instructions.push_back(
          "(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int 16))) (reg:SI 4 a0))");
    }
    single_wide_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    std::vector<ChoicePoint> single_wide_choices;
    stages_0_6_internal::ApplyStage4AuthenticLocalRefsChoices(
        &single_wide_cfg, o2_prof, /*assignments=*/{}, StageGuidance{}, &single_wide_choices);
    EXPECT_TRUE(single_wide_choices.empty());
    EXPECT_EQ(single_wide_cfg.sideband.reg_n_refs.at(74), 5);

    // Negative: call-bearing block outside the tight Stage-8 gate skips wide
    // local-ref emission and Stage-8 conflict even when the diffed pseudo does
    // not cross the call.
    RtlControlFlowGraph non_crossing_call_cfg = make_guided_lreg_cfg();
    non_crossing_call_cfg.sideband.spill_slots.push_back(
        RtlSpillSlotInfo{.frame_offset = 0, .byte_size = 4, .recovered_pseudo_regno = 75});
    non_crossing_call_cfg.rpo_blocks[0].instructions.push_back(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"Helper\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    non_crossing_call_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    std::vector<ChoicePoint> non_crossing_call_choices;
    stages_0_6_internal::ApplyStage4AuthenticLocalRefsChoices(&non_crossing_call_cfg, o2_prof,
                                                              /*assignments=*/{}, StageGuidance{},
                                                              &non_crossing_call_choices);
    EXPECT_TRUE(non_crossing_call_choices.empty());
    EXPECT_EQ(non_crossing_call_cfg.sideband.reg_n_refs.at(74), 5);
    RtlControlFlowGraph non_crossing_pre_flow = non_crossing_call_cfg;
    non_crossing_pre_flow.pass = RtlPassKind::kCse2;
    for (auto& blk : non_crossing_pre_flow.rpo_blocks) {
      for (std::string& s : blk.instructions) {
        if (const size_t pos = s.find(" (expr_list:"); pos != std::string::npos) {
          s.erase(pos);
        }
      }
      blk.SyncRtlInsnsFromInstructions();
    }
    EXPECT_EQ(stages_0_6_internal::FindStage8LocalRefInflationConflictBlock(
                  non_crossing_call_cfg, non_crossing_pre_flow, o2_prof, StageGuidance{}),
              std::nullopt);

    // Negative: multi-block spill-free `max_regno > 160` functions stay
    // reconciled rather than emitting wide authentic choices.
    RtlControlFlowGraph wide_cfg = make_guided_lreg_cfg();
    wide_cfg.sideband.max_regno = 170;
    std::vector<ChoicePoint> wide_choices;
    stages_0_6_internal::ApplyStage4AuthenticLocalRefsChoices(&wide_cfg, o2_prof,
                                                              /*assignments=*/{}, StageGuidance{},
                                                              &wide_choices);
    EXPECT_TRUE(wide_choices.empty());
    EXPECT_EQ(wide_cfg.sideband.reg_n_refs.at(74), 5);

    // Negative: spill-bearing function exceeding `kStage48WideMaxMaxRegno`
    // (`> 320`) skips wide local-ref choice emission and Stage-8 conflict.
    RtlControlFlowGraph huge_regno_cfg = make_guided_lreg_cfg();
    huge_regno_cfg.sideband.spill_slots.push_back(
        RtlSpillSlotInfo{.frame_offset = 0, .byte_size = 4, .recovered_pseudo_regno = 75});
    huge_regno_cfg.sideband.max_regno = 321;
    std::vector<ChoicePoint> huge_regno_choices;
    stages_0_6_internal::ApplyStage4AuthenticLocalRefsChoices(
        &huge_regno_cfg, o2_prof, /*assignments=*/{}, StageGuidance{}, &huge_regno_choices);
    EXPECT_TRUE(huge_regno_choices.empty());
    EXPECT_EQ(huge_regno_cfg.sideband.reg_n_refs.at(74), 5);
    RtlControlFlowGraph huge_regno_pre_flow = huge_regno_cfg;
    huge_regno_pre_flow.pass = RtlPassKind::kCse2;
    for (auto& blk : huge_regno_pre_flow.rpo_blocks) {
      for (std::string& s : blk.instructions) {
        if (const size_t pos = s.find(" (expr_list:"); pos != std::string::npos) {
          s.erase(pos);
        }
      }
      blk.SyncRtlInsnsFromInstructions();
    }
    EXPECT_EQ(stages_0_6_internal::FindStage8LocalRefInflationConflictBlock(
                  huge_regno_cfg, huge_regno_pre_flow, o2_prof, StageGuidance{}),
              std::nullopt);

    // Negative: call-crossing pseudos outside the tight Stage-8 gate skip wide
    // emission to prevent cross-call schedule thrashing.
    RtlControlFlowGraph wide_cc_cfg = make_guided_lreg_cfg();
    wide_cc_cfg.sideband.spill_slots.push_back(
        RtlSpillSlotInfo{.frame_offset = 0, .byte_size = 4, .recovered_pseudo_regno = 75});
    wide_cc_cfg.rpo_blocks[0].instructions.insert(
        wide_cc_cfg.rpo_blocks[0].instructions.begin() + 3,
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"Helper\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    wide_cc_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    std::vector<ChoicePoint> wide_cc_choices;
    stages_0_6_internal::ApplyStage4AuthenticLocalRefsChoices(&wide_cc_cfg, o2_prof,
                                                              /*assignments=*/{}, StageGuidance{},
                                                              &wide_cc_choices);
    EXPECT_TRUE(wide_cc_choices.empty());
    EXPECT_EQ(wide_cc_cfg.sideband.reg_n_refs.at(74), 5);
  }

  // Negative 3: when single-block `r74` already has authentic `reg_n_refs == 2`,
  // no ChoicePoint is emitted even if cross-block `r73` has inflated refs.
  {
    RtlControlFlowGraph cfg = make_guided_lreg_cfg();
    cfg.sideband.reg_n_refs[74] = 2;
    std::vector<ChoicePoint> choices;
    stages_0_6_internal::ApplyStage4AuthenticLocalRefsChoices(&cfg, o2_prof, /*assignments=*/{},
                                                              StageGuidance{}, &choices);
    EXPECT_TRUE(choices.empty());
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(73), 6);
  }

  // Negative 4: suppressing order guidance on B0 via
  // `guidance.skip_order_guidance_blocks` suppresses the ChoicePoint when
  // `mis > 0`.
  {
    RtlControlFlowGraph cfg = make_guided_lreg_cfg();
    StageGuidance skip_order;
    skip_order.skip_order_guidance_blocks.insert(0);
    std::vector<ChoicePoint> choices;
    stages_0_6_internal::ApplyStage4AuthenticLocalRefsChoices(&cfg, o2_prof, /*assignments=*/{},
                                                              skip_order, &choices);
    EXPECT_TRUE(choices.empty());
    EXPECT_EQ(cfg.sideband.reg_n_refs.at(74), 5);
  }

  // Positive 3 vs Negative 6 (`BlockHasUnpairedDiLibcallRefDeficit`): when a
  // single-block `!gp64` `DI` pseudo with `cur_refs > auth_refs` has an
  // unpaired `(clobber (reg:DI p)) (REG_LIBCALL)` extend sequence and authentic
  // refs trigger `mis > 0`, Stage 4 reports a block conflict so CBJ flips
  // Stage 3's `stage3_disjoint_retval_b` (positive); once paired with
  // `REG_RETVAL`, no unpaired-libcall conflict is reported (negative).
  {
    auto make_di_libcall_cfg = [&](bool paired_retval) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kLreg;
      cfg.sideband.max_regno = 76;
      cfg.sideband.reg_renumber = {{72, 2}, {74, 8}};
      cfg.sideband.reg_n_refs = {{72, 4}, {74, 2}};
      cfg.sideband.reg_n_sets = {{72, 2}, {74, 1}};
      cfg.sideband.reg_n_deaths = {{72, 1}, {74, 1}};
      cfg.sideband.reg_live_length = {{72, 4}, {74, 2}};
      cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
      RtlBasicBlock b0;
      b0.id = 0;
      b0.instructions = {
          "(clobber (reg:DI 72)) (insn_list:REG_LIBCALL (nil))",
          "(set (subreg:SI (reg:DI 72) 1) (reg:SI 4 a0)) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
          "(set (subreg:SI (reg:DI 72) 0) (const_int 0))",
      };
      if (paired_retval) {
        b0.instructions.push_back(
            "(set (reg:DI 72) (reg:DI 72)) (insn_list:REG_RETVAL "
            "(expr_list:REG_EQUAL (zero_extend:DI (reg:SI 4 a0)) (nil)))");
      }
      b0.instructions.push_back(
          "(set (reg:SI 74) (plus:SI (reg:SI 5 a1) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
      b0.instructions.push_back(
          "(set (reg/i:SI 2 v0) (plus:SI (subreg:SI (reg:DI 72) 1) (reg:SI 74))) "
          "(expr_list:REG_DEAD (reg:DI 72) (expr_list:REG_DEAD (reg:SI 74) (nil)))");
      b0.instructions.push_back("(use (reg/i:SI 2 v0))");
      b0.SyncRtlInsnsFromInstructions();
      cfg.rpo_blocks = {std::move(b0)};
      return cfg;
    };

    RtlControlFlowGraph unpaired = make_di_libcall_cfg(/*paired_retval=*/false);
    // Authentic `r72` refs = 6 (`clobber` + 2x partial `subreg` read/write +
    // read) < `10`; with target `r72 -> $8, r74 -> $2`, `local_alloc` assigns
    // `r72 -> $2:$3` (`mis > 0`), triggering the unpaired `REG_LIBCALL` conflict.
    unpaired.sideband.reg_renumber = {{72, 8}, {74, 2}};
    unpaired.sideband.reg_n_refs = {{72, 10}, {74, 2}};
    std::vector<ChoicePoint> pos_choices;
    std::optional<size_t> pos_conflict;
    stages_0_6_internal::ApplyStage4AuthenticLocalRefsChoices(
        &unpaired, o2_prof, /*assignments=*/{}, StageGuidance{}, &pos_choices, &pos_conflict);
    EXPECT_EQ(pos_conflict, std::optional<size_t>{0});

    RtlControlFlowGraph paired = make_di_libcall_cfg(/*paired_retval=*/true);
    paired.sideband.reg_renumber = {{72, 8}, {74, 2}};
    paired.sideband.reg_n_refs = {{72, 12}, {74, 2}};
    std::vector<ChoicePoint> neg_choices;
    std::optional<size_t> neg_conflict;
    stages_0_6_internal::ApplyStage4AuthenticLocalRefsChoices(
        &paired, o2_prof, /*assignments=*/{}, StageGuidance{}, &neg_choices, &neg_conflict);
    EXPECT_EQ(neg_conflict, std::nullopt);

    // Negative 7: spill-heavy functions (`!spill_slots.empty()`) skip the
    // unpaired `REG_LIBCALL` conflict so Stage 4 never triggers backtrack
    // explosions on spill stress.
    RtlControlFlowGraph spilled = make_di_libcall_cfg(/*paired_retval=*/false);
    spilled.sideband.reg_renumber = {{72, 8}, {74, 2}};
    spilled.sideband.reg_n_refs = {{72, 10}, {74, 2}};
    spilled.sideband.spill_slots.push_back(
        RtlSpillSlotInfo{.frame_offset = 0, .byte_size = 4, .recovered_pseudo_regno = 75});
    std::vector<ChoicePoint> spill_choices;
    std::optional<size_t> spill_conflict;
    stages_0_6_internal::ApplyStage4AuthenticLocalRefsChoices(
        &spilled, o2_prof, /*assignments=*/{}, StageGuidance{}, &spill_choices, &spill_conflict);
    EXPECT_EQ(spill_conflict, std::nullopt);
  }
}

TEST(Stages0To6PipelineUnitTest,
     CollectSpeculativeB0RoundTripCallArgConflictRegsPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto make_lreg_cfg = [](bool with_roundtrip_a1, bool with_higher_a2_write) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.sideband.max_regno = 74;
    cfg.sideband.reg_renumber[72] = -1;
    cfg.sideband.reg_renumber[73] = -1;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 72) (const_int 1)))");
    if (with_roundtrip_a1) {
      b0.AddPatternOnly("(set (reg:SI 5 a1) (reg:SI 73))");
    }
    if (with_higher_a2_write) {
      b0.AddPatternOnly("(set (reg:SI 6 a2) (const_int 9))");
    }
    const size_t call_i = b0.instructions.size();
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    b0.rtl_insns[call_i].has_explicit_call_fusage = true;
    b0.rtl_insns[call_i].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 5)),
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
    };
    return cfg;
  };

  // Positive: trailing round-trip `(set r73 a1) ... (set a1 r73)` with `r73`
  // in `auth_mismatched_pseudos` blames hard register `5` (`$a1`).
  {
    const RtlControlFlowGraph cfg = make_lreg_cfg(/*with_roundtrip_a1=*/true,
                                                  /*with_higher_a2_write=*/false);
    EXPECT_EQ(
        stages_0_6_internal::CollectSpeculativeB0RoundTripCallArgConflictRegs(cfg, {73}, o2_prof),
        (absl::btree_set<int>{5}));
  }
  // Negative 1: unrelated pseudo `72` mismatched (not in `roundtrip_pseudos`) -> empty.
  {
    const RtlControlFlowGraph cfg = make_lreg_cfg(/*with_roundtrip_a1=*/true,
                                                  /*with_higher_a2_write=*/false);
    EXPECT_TRUE(
        stages_0_6_internal::CollectSpeculativeB0RoundTripCallArgConflictRegs(cfg, {72}, o2_prof)
            .empty());
  }
  // Negative 2: no round-trip copy or higher explicit arg `$a2` written -> empty.
  {
    const RtlControlFlowGraph no_rt = make_lreg_cfg(/*with_roundtrip_a1=*/false,
                                                    /*with_higher_a2_write=*/false);
    EXPECT_TRUE(
        stages_0_6_internal::CollectSpeculativeB0RoundTripCallArgConflictRegs(no_rt, {73}, o2_prof)
            .empty());
    const RtlControlFlowGraph hi_arg = make_lreg_cfg(/*with_roundtrip_a1=*/true,
                                                     /*with_higher_a2_write=*/true);
    EXPECT_TRUE(
        stages_0_6_internal::CollectSpeculativeB0RoundTripCallArgConflictRegs(hi_arg, {73}, o2_prof)
            .empty());
    // Negative 3: outgoing stack args (`call_arg_bytes > 16`) -> empty.
    RtlControlFlowGraph stack_arg = make_lreg_cfg(/*with_roundtrip_a1=*/true,
                                                  /*with_higher_a2_write=*/false);
    stack_arg.rpo_blocks[0].instructions.back() =
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 24)) "
        "(clobber (reg:SI 31 ra)) ] )";
    stack_arg.rpo_blocks[0].rtl_insns.back().canonical_pattern =
        stack_arg.rpo_blocks[0].instructions.back();
    EXPECT_TRUE(stages_0_6_internal::CollectSpeculativeB0RoundTripCallArgConflictRegs(stack_arg,
                                                                                      {73}, o2_prof)
                    .empty());
  }
}

TEST_F(Stages0To6PipelineTest, Stage8LocalRefInflationConflictPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};

  auto make_flow_pair = [&](std::string b0_r74_def =
                                "(set (reg:SI 74) (plus:SI (reg:SI 5 a1) (const_int 2)))") {
    RtlControlFlowGraph pre_flow;
    pre_flow.pass = RtlPassKind::kCse2;
    pre_flow.sideband.max_regno = 76;
    pre_flow.rpo_blocks.resize(2);

    RtlBasicBlock& b0 = pre_flow.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.instructions = {
        "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))",
        std::move(b0_r74_def),
        "(set (reg:SI 73) (plus:SI (reg:SI 72) (reg:SI 74)))",
        "(set (pc) (label_ref L1))",
    };
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b1 = pre_flow.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.instructions = {
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (const_int 7)))",
        "(use (reg/i:SI 2 v0))",
    };
    b1.SyncRtlInsnsFromInstructions();

    gcc_ctx->BeginFunction("stage8_local_ref_inflation_test");
    hooks->ApplyCompilationProfile(o2_prof);
    gcc_ctx->MaterializeFromCfg(pre_flow);
    regclass_init();
    hooks->RunFlowAnalysis();
    RtlControlFlowGraph post_flow =
        gcc_ctx->DematerializeToCfg(gcc_ctx->GetInsns(), RtlPassKind::kFlow);
    post_flow.sideband.reg_n_refs[74] = 5;
    post_flow.sideband.reg_n_refs[73] = 6;
    return std::make_pair(std::move(post_flow), std::move(pre_flow));
  };

  // Positive 1: single-block local pseudo `r74` with inflated `reg_n_refs = 5`
  // above `flow.c`'s count (`2`) is reported on block 0, and Stage 8 in
  // `MakeStages0To6PipelineSolver` emits a strictly Markovian pseudo-scoped
  // `kStage8Flow` conflict blaming `{74}` (`blamed_blocks` empty).
  {
    const auto [post_flow, pre_flow] = make_flow_pair();
    EXPECT_EQ(stages_0_6_internal::FindStage8LocalRefInflationConflictBlock(
                  post_flow, pre_flow, o2_prof, StageGuidance{}),
              std::optional<size_t>{0});

    const PipelineSolver solver = MakeStages0To6PipelineSolver(o2_prof, RtlPassKind::kCse2,
                                                               {.verify_sched_replay = true,
                                                                .verify_flow_replay = true,
                                                                .start_pass = RtlPassKind::kFlow});
    const PipelineSearchResult res = solver.SolveFromCfg(post_flow, {.max_backtracks = 0});
    EXPECT_FALSE(res.ok);
    EXPECT_EQ(res.last_conflict.failing_stage, PipelineStage::kStage8Flow);
    EXPECT_TRUE(res.last_conflict.blamed_blocks.empty());
    EXPECT_EQ(res.last_conflict.blamed_pseudos, (absl::btree_set<int>{74}));

    // When `verify_flow_replay == false` (fallback fast path), Stage 8 accepts.
    const PipelineSolver no_verify_solver =
        MakeStages0To6PipelineSolver(o2_prof, RtlPassKind::kCse2,
                                     {.verify_sched_replay = false,
                                      .verify_flow_replay = false,
                                      .start_pass = RtlPassKind::kFlow});
    const PipelineSearchResult fallback_res =
        no_verify_solver.SolveFromCfg(post_flow, {.max_backtracks = 0});
    EXPECT_TRUE(fallback_res.ok);
  }

  // Negative 1: when single-block `r74` has authentic `reg_n_refs == 2`,
  // inflated cross-block `r73` (`reg_n_refs = 6`) does not trigger a conflict.
  {
    auto [post_flow, pre_flow] = make_flow_pair();
    post_flow.sideband.reg_n_refs[74] = 2;
    EXPECT_EQ(stages_0_6_internal::FindStage8LocalRefInflationConflictBlock(
                  post_flow, pre_flow, o2_prof, StageGuidance{}),
              std::nullopt);
  }

  // Positive 1a & Negative 2: `-O1` (`!RunsSched2()`) skips the local-ref
  // inflation conflict; call-free spill-bearing blocks (`!spill_slots.empty()`)
  // trigger it under `-O2`, whereas call-bearing spill-bearing blocks skip it.
  {
    auto [post_flow, pre_flow] = make_flow_pair();
    EXPECT_EQ(stages_0_6_internal::FindStage8LocalRefInflationConflictBlock(
                  post_flow, pre_flow, o1_prof, StageGuidance{}),
              std::nullopt);
    post_flow.sideband.spill_slots.push_back(
        RtlSpillSlotInfo{.frame_offset = 0, .byte_size = 4, .recovered_pseudo_regno = 75});
    EXPECT_EQ(stages_0_6_internal::FindStage8LocalRefInflationConflictBlock(
                  post_flow, pre_flow, o2_prof, StageGuidance{}),
              std::optional<size_t>(0));
    // Wide spill-bearing local-ref conflict emits soft `refinement_conflict`:
    // without an upstream pseudo-scoped Stage-4 choice, `PipelineSolver`
    // returns `ok == true` with zero backtracks while recording the witness.
    {
      const PipelineSolver solver = MakeStages0To6PipelineSolver(
          o2_prof, RtlPassKind::kCse2,
          {.verify_flow_replay = true, .start_pass = RtlPassKind::kFlow});
      const PipelineSearchResult res = solver.SolveFromCfg(post_flow, {.max_backtracks = 4});
      EXPECT_TRUE(res.ok);
      EXPECT_EQ(res.stats.backtracks, size_t{0});
      EXPECT_EQ(res.last_conflict.failing_stage, PipelineStage::kStage8Flow);
      EXPECT_EQ(res.last_conflict.blamed_pseudos, (absl::btree_set<int>{74}));
    }
    post_flow.rpo_blocks[0].instructions.push_back(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"Helper\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    post_flow.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    pre_flow.rpo_blocks[0].instructions.push_back(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"Helper\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    pre_flow.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    EXPECT_EQ(stages_0_6_internal::FindStage8LocalRefInflationConflictBlock(
                  post_flow, pre_flow, o2_prof, StageGuidance{}),
              std::nullopt);
  }

  // Negative 3: suppressing block 0 via `suppress_choice_blocks` or
  // `skip_order_guidance_blocks` suppresses the conflict.
  {
    const auto [post_flow, pre_flow] = make_flow_pair();
    StageGuidance g1;
    g1.suppress_choice_blocks.insert(0);
    EXPECT_EQ(stages_0_6_internal::FindStage8LocalRefInflationConflictBlock(post_flow, pre_flow,
                                                                            o2_prof, g1),
              std::nullopt);
    StageGuidance g2;
    g2.skip_order_guidance_blocks.insert(0);
    EXPECT_EQ(stages_0_6_internal::FindStage8LocalRefInflationConflictBlock(post_flow, pre_flow,
                                                                            o2_prof, g2),
              std::nullopt);
  }

  // Positive 1b vs Negative 4 (`kMaxGuidedBlockPseudos = 16`, single-block wide
  // cap `24`): 13 and 17 inflated single-block local pseudos trigger a Stage-8
  // conflict on block 0 (positive), whereas 25 (`> 24`) or 17 in a 2-block
  // spill-free CFG (`> 16`) does not (negative).
  {
    auto build_n_pseudo_pair = [](int n_pseudos, bool add_second_block) {
      RtlControlFlowGraph pre_flow;
      pre_flow.pass = RtlPassKind::kCse2;
      pre_flow.sideband.max_regno = 72 + n_pseudos + 2;
      RtlBasicBlock b0;
      b0.id = 0;
      b0.instructions.push_back("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
      for (int i = 1; i < n_pseudos; ++i) {
        b0.instructions.push_back(absl::StrCat("(set (reg:SI ", 72 + i, ") (plus:SI (reg:SI ",
                                               72 + i - 1, ") (const_int 1)))"));
      }
      if (add_second_block) {
        b0.successors = {1};
        b0.SyncRtlInsnsFromInstructions();
        RtlBasicBlock b1;
        b1.id = 1;
        b1.predecessors = {0};
        b1.instructions.push_back("(set (reg/i:SI 2 v0) (const_int 0))");
        b1.instructions.push_back("(use (reg/i:SI 2 v0))");
        b1.SyncRtlInsnsFromInstructions();
        pre_flow.rpo_blocks = {b0, b1};
      } else {
        b0.instructions.push_back(absl::StrCat("(set (reg/i:SI 2 v0) (plus:SI (reg:SI ",
                                               72 + n_pseudos - 1, ") (const_int 1)))"));
        b0.instructions.push_back("(use (reg/i:SI 2 v0))");
        b0.SyncRtlInsnsFromInstructions();
        pre_flow.rpo_blocks = {b0};
      }
      RtlControlFlowGraph post_flow = pre_flow;
      post_flow.pass = RtlPassKind::kFlow;
      for (int i = 0; i < n_pseudos; ++i) {
        post_flow.sideband.reg_n_refs[72 + i] = 5;
      }
      return std::make_pair(std::move(post_flow), std::move(pre_flow));
    };
    const auto [post13, pre13] = build_n_pseudo_pair(13, /*add_second_block=*/false);
    EXPECT_EQ(stages_0_6_internal::FindStage8LocalRefInflationConflictBlock(post13, pre13, o2_prof,
                                                                            StageGuidance{}),
              std::optional<size_t>{0});
    const auto [post17_single, pre17_single] = build_n_pseudo_pair(17, /*add_second_block=*/false);
    EXPECT_EQ(stages_0_6_internal::FindStage8LocalRefInflationConflictBlock(
                  post17_single, pre17_single, o2_prof, StageGuidance{}),
              std::optional<size_t>{0});
    const auto [post25_single, pre25_single] = build_n_pseudo_pair(25, /*add_second_block=*/false);
    EXPECT_EQ(stages_0_6_internal::FindStage8LocalRefInflationConflictBlock(
                  post25_single, pre25_single, o2_prof, StageGuidance{}),
              std::nullopt);
    const auto [post17_multi, pre17_multi] = build_n_pseudo_pair(17, /*add_second_block=*/true);
    EXPECT_EQ(stages_0_6_internal::FindStage8LocalRefInflationConflictBlock(
                  post17_multi, pre17_multi, o2_prof, StageGuidance{}),
              std::nullopt);
  }

  // Negative 5 vs Positive 2 (`mips.md:3208-3221` `large_int` split allowance):
  // `(set (reg:SI 74) (const_int 305419896))` (`0x12345678`) adds `+2` expected
  // post-`sched1` appearances, so `reg_n_refs[74] == 4` (`flow 2 + 2`) is not
  // flagged (negative), whereas `5` (`> 4`) is flagged on block 0 (positive).
  {
    auto [post_flow, pre_flow] = make_flow_pair("(set (reg:SI 74) (const_int 305419896))");
    post_flow.sideband.reg_n_refs[74] = 4;
    EXPECT_EQ(stages_0_6_internal::FindStage8LocalRefInflationConflictBlock(
                  post_flow, pre_flow, o2_prof, StageGuidance{}),
              std::nullopt);
    post_flow.sideband.reg_n_refs[74] = 5;
    EXPECT_EQ(stages_0_6_internal::FindStage8LocalRefInflationConflictBlock(
                  post_flow, pre_flow, o2_prof, StageGuidance{}),
              std::optional<size_t>{0});
  }

  // Negative 6 vs Positive 3 (`flow.c:434-444, 1400-1404` additive `loop_depth`):
  // inside a single loop (`NOTE_INSN_LOOP_BEG`, `loop_depth == 2`), `flow.c`
  // counts `2 * 2 = 4` refs for `large_int` `r74` and the `sched1` split adds
  // `2 * 2 = 4` (`expected_refs == 8`, NOT `4 + 20 = 24`). Thus `8` is accepted
  // (negative) while `9` triggers the Stage-8 inflation conflict (positive).
  {
    RtlControlFlowGraph pre_flow;
    pre_flow.pass = RtlPassKind::kCse2;
    pre_flow.sideband.max_regno = 76;
    pre_flow.rpo_blocks.resize(2);

    RtlBasicBlock& b0 = pre_flow.rpo_blocks[0];
    b0.id = 0;
    b0.has_label = true;
    b0.predecessors = {0};
    b0.successors = {0, 1};
    b0.instructions = {
        "(note NOTE_INSN_LOOP_BEG)",
        "(set (reg:SI 74) (const_int 305419896))",
        "(set (reg:SI 73) (plus:SI (reg:SI 73) (reg:SI 74)))",
        "(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))",
    };
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b1 = pre_flow.rpo_blocks[1];
    b1.id = 1;
    b1.predecessors = {0};
    b1.instructions = {
        "(note NOTE_INSN_LOOP_END)",
        "(set (reg/i:SI 2 v0) (reg:SI 73))",
        "(use (reg/i:SI 2 v0))",
    };
    b1.SyncRtlInsnsFromInstructions();

    RtlControlFlowGraph post_flow = pre_flow;
    post_flow.pass = RtlPassKind::kFlow;
    post_flow.sideband.reg_n_refs[74] = 8;
    EXPECT_EQ(stages_0_6_internal::FindStage8LocalRefInflationConflictBlock(
                  post_flow, pre_flow, o2_prof, StageGuidance{}),
              std::nullopt);
    post_flow.sideband.reg_n_refs[74] = 9;
    EXPECT_EQ(stages_0_6_internal::FindStage8LocalRefInflationConflictBlock(
                  post_flow, pre_flow, o2_prof, StageGuidance{}),
              std::optional<size_t>{0});
  }

  // Positive + Negative 7: when any inflated pseudo crosses a call, the
  // bounded cap is `6` (`<= 6` reports block 0; `7` returns `nullopt`).
  {
    auto build_call_crossing = [](int n_pseudos) {
      RtlControlFlowGraph pre_flow;
      pre_flow.pass = RtlPassKind::kCse2;
      pre_flow.sideband.max_regno = 74 + n_pseudos;
      RtlBasicBlock b0;
      b0.id = 0;
      for (int i = 0; i < n_pseudos; ++i) {
        b0.instructions.push_back(absl::StrCat(
            "(set (reg:SI ", 72 + i, ") (plus:SI (reg:SI 4 a0) (const_int ", i + 1, ")))"));
      }
      b0.instructions.push_back(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"helper\"))) (const_int 16)) "
          "(clobber (reg:SI 31 ra)) ] )");
      b0.instructions.push_back("(set (reg/i:SI 2 v0) (reg:SI 72))");
      for (int i = 1; i < n_pseudos; ++i) {
        b0.instructions.push_back(
            absl::StrCat("(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI ", 72 + i, ")))"));
      }
      b0.instructions.push_back("(use (reg/i:SI 2 v0))");
      b0.SyncRtlInsnsFromInstructions();
      pre_flow.rpo_blocks = {std::move(b0)};
      RtlControlFlowGraph post_flow = pre_flow;
      post_flow.pass = RtlPassKind::kFlow;
      for (int i = 0; i < n_pseudos; ++i) {
        post_flow.sideband.reg_n_refs[72 + i] = 8;
      }
      return std::make_pair(std::move(pre_flow), std::move(post_flow));
    };

    const auto [pre6, post6] = build_call_crossing(6);
    EXPECT_EQ(stages_0_6_internal::FindStage8LocalRefInflationConflictBlock(post6, pre6, o2_prof,
                                                                            StageGuidance{}),
              std::optional<size_t>{0});

    const auto [pre7, post7] = build_call_crossing(7);
    EXPECT_EQ(stages_0_6_internal::FindStage8LocalRefInflationConflictBlock(post7, pre7, o2_prof,
                                                                            StageGuidance{}),
              std::nullopt);
  }
}

TEST_F(Stages0To6PipelineTest, CanonicalizeStage4FlowNotesForCse2PositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // Positive 1 (`flow.c:1907-1928, 2360`): reversed `PARALLEL` scratch
  // `REG_UNUSED` notes are reordered to ascending clobber order.
  // Negative 1: an already-ordered `PARALLEL` is left unchanged.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.sideband.max_regno = 76;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.instructions = {
        "(parallel[ (set (reg:SI 72) (fix:SI (reg:DF 44 $f12))) "
        "(clobber (scratch:SI)) (clobber (scratch:DF)) ] ) "
        "(expr_list:REG_DEAD (reg:DF 44 $f12) (expr_list:REG_UNUSED (scratch:DF) "
        "(expr_list:REG_UNUSED (scratch:SI) (nil))))",
        "(parallel[ (set (reg/i:SI 2 v0) (fix:SI (reg:DF 46 $f14))) "
        "(clobber (scratch:SI)) (clobber (scratch:DF)) ] ) "
        "(expr_list:REG_DEAD (reg:DF 46 $f14) (expr_list:REG_UNUSED (scratch:SI) "
        "(expr_list:REG_UNUSED (scratch:DF) (nil))))",
        "(use (reg/i:SI 2 v0))",
    };
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {b0};
    const std::string already_ordered = cfg.rpo_blocks[0].instructions[1];
    stages_0_6_internal::CanonicalizeStage4FlowNotesForCse2(&cfg, o2_prof);
    EXPECT_LT(cfg.rpo_blocks[0].instructions[0].find("REG_UNUSED (scratch:SI)"),
              cfg.rpo_blocks[0].instructions[0].find("REG_UNUSED (scratch:DF)"))
        << cfg.rpo_blocks[0].instructions[0];
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[1], already_ordered);
  }

  // Positive 2 vs Negative 2 (`flow.c:2504-2520`, `reload1.c:569, 3948`):
  // cross-block unallocated `REG_EQUIV (const_double ...)` pseudo `r72` gets
  // missing `REG_DEAD (reg:DF 72)` restored on its B1 consumer (positive),
  // whereas an allocated pseudo (`reg_renumber[72] = 32`) or non-`const_double`
  // `REG_EQUIV (const_int ...)` is untouched (negative).
  auto build_cd_cfg = [](bool allocate_r72, bool use_const_int) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.sideband.max_regno = 76;
    if (allocate_r72) {
      cfg.sideband.reg_renumber[72] = use_const_int ? 8 : 32;
    }
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].instructions = {
        use_const_int ? "(set (reg:SI 72) (const_int 7)) (expr_list:REG_EQUIV (const_int 7) (nil))"
                      : "(set (reg:DF 72) (const_double:DF (cc0) 0 0)) "
                        "(expr_list:REG_EQUIV (const_double:DF (cc0) 0 0) (nil))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].instructions = {
        use_const_int ? "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 72)))"
                      : "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 44 $f12) (reg:DF 72)))",
        use_const_int ? "(use (reg/i:SI 2 v0))" : "(use (reg/i:DF 32 $f0))",
    };
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    return cfg;
  };
  {
    RtlControlFlowGraph pos = build_cd_cfg(/*allocate_r72=*/false, /*use_const_int=*/false);
    stages_0_6_internal::CanonicalizeStage4FlowNotesForCse2(&pos, o2_prof);
    EXPECT_NE(pos.rpo_blocks[1].instructions[0].find("REG_DEAD (reg:DF 72)"), std::string::npos)
        << pos.rpo_blocks[1].instructions[0];

    RtlControlFlowGraph neg_alloc = build_cd_cfg(/*allocate_r72=*/true, /*use_const_int=*/false);
    stages_0_6_internal::CanonicalizeStage4FlowNotesForCse2(&neg_alloc, o2_prof);
    EXPECT_EQ(neg_alloc.rpo_blocks[1].instructions[0].find("REG_DEAD (reg:DF 72)"),
              std::string::npos);

    RtlControlFlowGraph neg_int = build_cd_cfg(/*allocate_r72=*/false, /*use_const_int=*/true);
    stages_0_6_internal::CanonicalizeStage4FlowNotesForCse2(&neg_int, o2_prof);
    EXPECT_EQ(neg_int.rpo_blocks[1].instructions[0].find("REG_DEAD (reg:SI 72)"),
              std::string::npos);
  }
}

TEST_F(Stages0To6PipelineTest, LocalAllocGuidanceSimultaneousBirthDeathSwapPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto build_equal_span_cfg = [](bool add_dep_between_births) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.sideband.max_regno = 90;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5};
    cfg.sideband.basic_block_live_at_start[1] = {86, 87};
    // Keep `$4 a0` and `$5 a1` live past both quantities and feed cross-block
    // pseudos `r86`/`r87` so neither `r72` nor `r73` gets a Pass-1
    // `qty_phys_sugg` (`local-alloc.c:1277-1305` pure Pass-2 tie).
    // Equal-span interleaved pair (`r72` born 0 dies 2 -> span 2, `r73` born 1
    // dies 3 -> span 2, both `reg_n_refs == 2`): `local_alloc` ties and gives
    // `$2` to `r72` and `$3` to `r73`, whereas target wants `r72 -> $3` and
    // `r73 -> $2`. Simultaneously swapping `(0,1)` and `(2,3)` yields
    // `[1, 0, 3, 2, 4, 5]` (0 mismatches) iff no dependency links `0 -> 1`.
    cfg.sideband.reg_renumber = {{72, 3}, {73, 2}, {86, 8}, {87, 9}};
    cfg.sideband.reg_n_refs = {{72, add_dep_between_births ? 3 : 2}, {73, 2}, {86, 4}, {87, 4}};
    cfg.sideband.reg_n_sets = {{72, 1}, {73, 1}, {86, 2}, {87, 2}};
    cfg.sideband.reg_n_deaths = {{72, 1}, {73, 1}, {86, 1}, {87, 1}};
    cfg.sideband.reg_live_length = {{72, 2}, {73, 2}, {86, 4}, {87, 4}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.instructions = {
        "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))",
        add_dep_between_births ? "(set (reg:SI 73) (plus:SI (reg:SI 72) (reg:SI 5 a1)))"
                               : "(set (reg:SI 73) (plus:SI (reg:SI 5 a1) (const_int 2)))",
        "(set (reg:SI 86) (plus:SI (reg:SI 72) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))",
        "(set (reg:SI 87) (plus:SI (reg:SI 73) (const_int 5))) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))",
        "(set (reg:SI 86) (plus:SI (reg:SI 86) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 87) (plus:SI (reg:SI 87) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
    };
    b0.SyncRtlInsnsFromInstructions();
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.instructions = {
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 86) (reg:SI 87))) "
        "(expr_list:REG_DEAD (reg:SI 86) (expr_list:REG_DEAD (reg:SI 87) (nil)))",
        "(use (reg/i:SI 2 v0))",
    };
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return cfg;
  };

  // Positive: independent births & deaths emit simultaneous swap
  // `[1, 0, 3, 2, 4, 5]` alongside single-step death swap (`>= 2` zero-mis
  // guidance perms).
  {
    const RtlControlFlowGraph cfg = build_equal_span_cfg(/*add_dep_between_births=*/false);
    const stages_0_6_internal::LocalAllocReplayCheckResult res =
        stages_0_6_internal::CheckLocalAllocReplayAndExtractMustPrecede(cfg, o2_prof);
    ASSERT_TRUE(res.mismatch.has_value());
    EXPECT_GE(res.mismatch->guidance_perms.size(), size_t{2});
    const std::vector<size_t> expected_swap = {1, 0, 3, 2, 4, 5};
    EXPECT_NE(std::find(res.mismatch->guidance_perms.begin(), res.mismatch->guidance_perms.end(),
                        expected_swap),
              res.mismatch->guidance_perms.end());
  }

  // Negative: true data dependence `0 -> 1` forbids swapping births (`1` before `0`).
  {
    const RtlControlFlowGraph cfg = build_equal_span_cfg(/*add_dep_between_births=*/true);
    const stages_0_6_internal::LocalAllocReplayCheckResult res =
        stages_0_6_internal::CheckLocalAllocReplayAndExtractMustPrecede(cfg, o2_prof);
    ASSERT_TRUE(res.mismatch.has_value());
    for (const std::vector<size_t>& perm : res.mismatch->guidance_perms) {
      const auto p0 = std::find(perm.begin(), perm.end(), size_t{0});
      const auto p1 = std::find(perm.begin(), perm.end(), size_t{1});
      EXPECT_LT(p0, p1);
    }
  }
}

TEST(Stages0To6PipelineUnitTest, O1Stage4AndStage5FlowNoteCanonicalizationPositiveAndNegative) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1. `CanonicalizeStage4FlowNotesForCse2` runs under `-O1` too (F2 polish).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.sideband.max_regno = 74;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(parallel[ (set (reg:SI 72) (const_int 1)) (clobber (scratch:SI)) "
        "(clobber (scratch:DF)) ] ) "
        "(expr_list:REG_UNUSED (scratch:DF) (expr_list:REG_UNUSED (scratch:SI) (nil)))",
        "(set (reg/i:SI 2 v0) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))",
        "(use (reg/i:SI 2 v0))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    stages_0_6_internal::CanonicalizeStage4FlowNotesForCse2(&cfg, o1_prof);
    EXPECT_NE(cfg.rpo_blocks[0].instructions[0].find(
                  "(expr_list:REG_UNUSED (scratch:SI) (expr_list:REG_UNUSED (scratch:DF) (nil)))"),
              std::string::npos)
        << cfg.rpo_blocks[0].instructions[0];
  }

  // 2. Stage 5 `-O1` hard-reg flow-note canonicalization deletes bare dead
  //    self-moves / `REG_UNUSED` hard-reg moves, orders `REG_DEAD` ahead of
  //    `REG_EQUIV`, and preserves `REG_RETVAL` self-moves (and no-ops on -O2).
  {
    auto build_lreg = []() {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kLreg;
      cfg.sideband.max_regno = 73;
      cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
      cfg.rpo_blocks.resize(1);
      cfg.rpo_blocks[0].id = 0;
      cfg.rpo_blocks[0].instructions = {
          "(set (reg:SI 4 a0) (reg:SI 4 a0))",
          "(set (reg:SI 8 t0) (reg:SI 5 a1)) (expr_list:REG_UNUSED (reg:SI 8 t0) (nil))",
          "(set (reg/i:SI 2 v0) (reg:SI 4 a0)) "
          "(expr_list:REG_EQUIV (const_int 7) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))",
          "(set (reg/i:SI 2 v0) (reg/i:SI 2 v0)) (insn_list:REG_RETVAL (nil))",
          "(use (reg/i:SI 2 v0))",
      };
      cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
      return cfg;
    };
    Stages0To6PipelineOptions opts;
    opts.start_pass = RtlPassKind::kLreg;
    opts.verify_sched_replay = false;
    const PipelineSolver o1_solver =
        MakeStages0To6PipelineSolver(o1_prof, RtlPassKind::kCse2, opts);
    const PipelineSearchResult o1_res = o1_solver.SolveFromCfg(build_lreg(), {.max_backtracks = 0});
    ASSERT_TRUE(o1_res.ok) << o1_res.last_conflict.reason;
    const RtlControlFlowGraph& sched_o1 =
        o1_res.stage_cfgs.at(PipelineStage::kStage5LregLocalAlloc);
    // Bare self-move and `REG_UNUSED` move dropped; `REG_RETVAL` self-move kept;
    // `REG_DEAD` moved ahead of `REG_EQUIV`.
    ASSERT_EQ(sched_o1.rpo_blocks[0].instructions.size(), 3u) << sched_o1.FormatSummary();
    EXPECT_LT(sched_o1.rpo_blocks[0].instructions[0].find("REG_DEAD"),
              sched_o1.rpo_blocks[0].instructions[0].find("REG_EQUIV"))
        << sched_o1.rpo_blocks[0].instructions[0];
    EXPECT_NE(sched_o1.rpo_blocks[0].instructions[1].find("REG_RETVAL"), std::string::npos);

    // Negative: under `-O2` (`RunsSched1()`), Stage 5 does NOT strip bare moves.
    const PipelineSolver o2_solver =
        MakeStages0To6PipelineSolver(o2_prof, RtlPassKind::kSched, opts);
    const PipelineSearchResult o2_res = o2_solver.SolveFromCfg(build_lreg(), {.max_backtracks = 0});
    ASSERT_TRUE(o2_res.ok) << o2_res.last_conflict.reason;
    EXPECT_EQ(o2_res.final_cfg.rpo_blocks[0].instructions.size(), 5u);
  }
}

TEST(Stages0To6PipelineUnitTest, Stage8ToStage4GlobalAllocAuthenticRefsCbjPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.sideband.max_regno = 72;
  cfg.sideband.frame_size_bytes = 0;
  cfg.sideband.outgoing_args_size = 16;
  cfg.sideband.saved_gpr_regnos = {16, 17, 31};
  cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
  cfg.sideband.basic_block_live_at_start[1] = {4, 16, 17, 29, 31};
  RtlBasicBlock b0;
  b0.id = 0;
  b0.successors = {1};
  b0.instructions = {
      "(set (reg:SI 16 s0) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
      "(set (reg:SI 2 v0) (const_int 1))",
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 2)))",
      "(set (reg:SI 17 s1) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
      "(set (reg:SI 4 a0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
  };
  b0.SyncRtlInsnsFromInstructions();
  RtlBasicBlock b1;
  b1.id = 1;
  b1.predecessors = {0};
  b1.instructions = {
      "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
      "(clobber (reg:SI 31 ra)) ] ) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
      "(set (mem:SI (symbol_ref:SI (\"g\"))) (reg:SI 16 s0)) "
      "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
      "(set (reg/i:SI 2 v0) (reg:SI 17 s1)) (expr_list:REG_DEAD (reg:SI 17 s1) (nil))",
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))",
  };
  b1.SyncRtlInsnsFromInstructions();
  b1.rtl_insns[0].has_explicit_call_fusage = true;
  b1.rtl_insns[0].call_fusage = {
      RtlExpr::MakeUnary(RtlOp::kUse, RtlMachineMode::kNone,
                         RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
  };
  cfg.rpo_blocks = {std::move(b0), std::move(b1)};

  // Positive (-O2): Stage 8 detects global ref inflation on `r73` and CBJs to
  // Stage 4's `stage4_authentic_global_refs` ChoicePoint (`alt = 1`), emitting
  // an authentic `global_alloc` replay mismatch conflict on Stage 4.
  {
    Stages0To6PipelineOptions opts;
    opts.start_pass = RtlPassKind::kGreg;
    opts.verify_sched_replay = true;
    opts.verify_sched2_replay = false;
    opts.verify_combine_replay = false;
    opts.verify_flow_replay = true;
    const PipelineSolver solver = MakeStages0To6PipelineSolver(o2_prof, RtlPassKind::kCse2, opts);
    const PipelineSearchResult res = solver.SolveFromCfg(cfg, {.max_backtracks = 4});
    EXPECT_FALSE(res.ok);
    EXPECT_GE(res.stats.backtracks, size_t{1});
    EXPECT_EQ(res.last_conflict.failing_stage, PipelineStage::kStage4GregReload);
    EXPECT_NE(res.last_conflict.reason.find("authentic global_alloc replay mismatch"),
              std::string::npos)
        << res.last_conflict.reason;
  }

  // Positive (-O1 soft-refinement): Stage 8 detects global ref inflation on
  // `r73`, emits a soft refinement conflict scoped to `r73`, backtracks once to
  // Stage 4's `stage4_authentic_global_refs` ChoicePoint, and falls back
  // cleanly (`res.ok == true`, `backtracks == 1`) when no Stage-1 fix exists.
  {
    Stages0To6PipelineOptions opts;
    opts.start_pass = RtlPassKind::kGreg;
    opts.verify_sched_replay = true;
    opts.verify_sched2_replay = false;
    opts.verify_combine_replay = false;
    opts.verify_flow_replay = true;
    const PipelineSolver solver = MakeStages0To6PipelineSolver(o1_prof, RtlPassKind::kCse2, opts);
    const PipelineSearchResult res = solver.SolveFromCfg(cfg, {.max_backtracks = 4});
    EXPECT_TRUE(res.ok) << res.last_conflict.reason;
    EXPECT_EQ(res.stats.backtracks, size_t{1});
  }

  // Negative (-O1 with authentic non-inflated refs): swapping `$s0`/`$s1` so
  // `global_alloc` assigns `r73 -> $s1`, `r74 -> $s0` with authentic refs means
  // Stage 8 sees zero ref inflation and `SolveFromCfg` succeeds with 0 backtracks.
  {
    RtlControlFlowGraph clean_cfg = cfg;
    clean_cfg.rpo_blocks[0].instructions[0] =
        "(set (reg:SI 17 s1) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))";
    clean_cfg.rpo_blocks[0].instructions[3] =
        "(set (reg:SI 16 s0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))";
    clean_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    Stages0To6PipelineOptions opts;
    opts.start_pass = RtlPassKind::kGreg;
    opts.verify_sched_replay = true;
    opts.verify_sched2_replay = false;
    opts.verify_combine_replay = false;
    opts.verify_flow_replay = true;
    const PipelineSolver solver = MakeStages0To6PipelineSolver(o1_prof, RtlPassKind::kCse2, opts);
    const PipelineSearchResult res = solver.SolveFromCfg(clean_cfg, {.max_backtracks = 4});
    EXPECT_TRUE(res.ok) << res.last_conflict.reason;
    EXPECT_EQ(res.stats.backtracks, size_t{0});
  }
}

TEST(Stages0To6PipelineUnitTest, Stage5O1HardRegFlowNotesIgnoresFixedAndPseudoFixedRegs) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kLreg;
  cfg.sideband.max_regno = 73;
  cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].instructions = {
      "(set (reg:SI 26 k0) (reg:SI 4 a0)) (expr_list:REG_UNUSED (reg:SI 26 k0) (nil))",
      "(set (reg:SI 8 t0) (reg:SI 5 a1)) (expr_list:REG_UNUSED (reg:SI 8 t0) (nil))",
      "(set (reg/i:SI 2 v0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
      "(use (reg/i:SI 2 v0))",
  };
  cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

  Stages0To6PipelineOptions opts;
  opts.start_pass = RtlPassKind::kLreg;
  opts.verify_sched_replay = false;
  const PipelineSolver o1_solver = MakeStages0To6PipelineSolver(o1_prof, RtlPassKind::kCse2, opts);
  const PipelineSearchResult o1_res = o1_solver.SolveFromCfg(cfg, {.max_backtracks = 0});
  ASSERT_TRUE(o1_res.ok) << o1_res.last_conflict.reason;
  const RtlControlFlowGraph& sched_o1 = o1_res.stage_cfgs.at(PipelineStage::kStage5LregLocalAlloc);
  // Fixed `$k0` (26) unused move is NOT stripped; normal `$t0` (8) unused move IS stripped.
  ASSERT_EQ(sched_o1.rpo_blocks[0].instructions.size(), 3u) << sched_o1.FormatSummary();
  EXPECT_NE(sched_o1.rpo_blocks[0].instructions[0].find("(set (reg:SI 26 k0)"), std::string::npos)
      << sched_o1.FormatSummary();
}

TEST(Stages0To6PipelineUnitTest, GlobalAllocGuidanceKeepsPrecedingNonMemLeafSiblingsAheadOfSite) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-G", "0", "-Wa,-O2"}};
  // Mirrors `sched.c:3525-3635`: hoisting `[4] (set $t2 0)` ahead of `[0] lw $t1,
  // 44($a0) (REG_DEAD $a0)` must emit a top-ranked permutation keeping independent
  // non-memory leaf `[3] (set $v1 0)` ahead of `[4] (set $t2 0)` while leaving
  // `[0] lw` ahead of intervening memory loads/stores `[1..2]`.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.sideband.frame_size_bytes = 32;
  cfg.sideband.outgoing_args_size = 16;
  cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
  RtlBasicBlock b0;
  b0.id = 0;
  b0.instructions = {
      "(set (reg:SI 9 t1) (mem/u:SI (plus:SI (reg:SI 4 a0) (const_int 44)))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
      "(set (reg:DF 34 $f2) (mem/u:DF (plus:SI (reg:SI 5 a1) (const_int 48))))",
      "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DF 34 $f2))",
      "(set (reg:SI 3 v1) (const_int 0))",
      "(set (reg:SI 10 t2) (const_int 0))",
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 10 t2) (reg:SI 3 v1)))",
      "(use (reg/i:SI 2 v0))",
  };
  b0.SyncRtlInsnsFromInstructions();
  cfg.rpo_blocks = {std::move(b0)};

  const std::vector<std::vector<size_t>> perms =
      stages_0_6_internal::BuildGlobalAllocGuidanceForSingleMismatchSite(
          cfg, /*b=*/0, /*regno=*/86, /*target_hr=*/10, /*sim_hr=*/4, /*nregs=*/1, o2_prof);
  ASSERT_FALSE(perms.empty());
  // Positive: first permutation keeps `[3] (set $v1 0)` then `[4] (set $t2 0)`
  // ahead of `[0] lw $t1, 44($a0)` -> `[1]` -> `[2]`.
  const std::vector<size_t> expected_front = {3, 4, 0, 1, 2, 5, 6};
  EXPECT_EQ(perms[0], expected_front);

  // Negative: when `[3]` depends on `[0]` (`(set $v1 (plus $t1 1))`), it is NOT
  // an independent non-memory leaf and must NOT be hoisted ahead of `[0]`.
  RtlControlFlowGraph dep_cfg = cfg;
  dep_cfg.rpo_blocks[0].instructions[3] =
      "(set (reg:SI 3 v1) (plus:SI (reg:SI 9 t1) (const_int 1)))";
  dep_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
  const std::vector<std::vector<size_t>> dep_perms =
      stages_0_6_internal::BuildGlobalAllocGuidanceForSingleMismatchSite(
          dep_cfg, /*b=*/0, /*regno=*/86, /*target_hr=*/10, /*sim_hr=*/4, /*nregs=*/1, o2_prof);
  for (const std::vector<size_t>& perm : dep_perms) {
    auto pos0 = std::find(perm.begin(), perm.end(), size_t{0});
    auto pos3 = std::find(perm.begin(), perm.end(), size_t{3});
    EXPECT_LT(pos0, pos3);
  }
}

TEST_F(Stages0To6PipelineTest, LocalAllocGuidanceDirectionCSbGtObLoadSinkPositiveAndNegative) {
  // Mirrors `local-alloc.c:1277-1305` (`qty_compare_1`) + `sched.c:2385-2429`:
  // when `sb > ob` and `site` (`r74`, target `$v0 = 2`, span `[1, 6]`, len 5)
  // loses `$v0` to earlier-born `other_p` (`r72`, target `$v1 = 3`, span
  // `[0, 4]`, len 4) because `sched2` hoisted `r74`'s independent non-volatile
  // load `[1]` ahead of `[2..4]`, `TryLocalAllocGuidanceDirectionC` sinks `[1]`
  // past `[2..4]` to shorten `r74`'s span below `r72`'s (positive). Marking
  // `[1]` volatile `(mem/v:SI ...)` forbids sinking `[1]` past `[2..4]` (negative).
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto build_cfg = [](bool volatile_r74_load) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.sideband.max_regno = 90;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7};
    cfg.sideband.basic_block_live_at_start[1] = {86, 87};
    cfg.sideband.reg_renumber = {{72, 3}, {74, 2}, {86, 8}, {87, 9}};
    cfg.sideband.reg_n_refs = {{72, 2}, {74, 2}, {86, 4}, {87, 4}};
    cfg.sideband.reg_n_sets = {{72, 1}, {74, 1}, {86, 2}, {87, 2}};
    cfg.sideband.reg_n_deaths = {{72, 1}, {74, 1}, {86, 1}, {87, 1}};
    cfg.sideband.reg_live_length = {{72, 4}, {74, 5}, {86, 6}, {87, 6}};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    const std::string mem_tag = volatile_r74_load ? "mem/v:SI" : "mem:SI";
    b0.instructions = {
        "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))",
        absl::StrCat("(set (reg:SI 74) (", mem_tag, " (reg:SI 5 a1)))"),
        "(set (reg:SI 86) (plus:SI (reg:SI 6 a2) (const_int 3)))",
        "(set (reg:SI 87) (plus:SI (reg:SI 7 a3) (const_int 5)))",
        "(set (reg:SI 86) (plus:SI (reg:SI 86) (reg:SI 72))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))",
        "(set (reg:SI 87) (plus:SI (reg:SI 87) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 87) (plus:SI (reg:SI 87) (reg:SI 74))) "
        "(expr_list:REG_DEAD (reg:SI 74) (nil))",
        "(set (reg:SI 86) (plus:SI (reg:SI 86) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
    };
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.instructions = {
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 86) (reg:SI 87))) "
        "(expr_list:REG_DEAD (reg:SI 86) (expr_list:REG_DEAD (reg:SI 87) (nil)))",
        "(use (reg/i:SI 2 v0))",
    };
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return cfg;
  };

  // Positive: non-volatile load `[1]` sinks past `[3]` (to index 3, right
  // before `r72`'s death `[4]`), shrinking `r74`'s span from `5` to `3` (`< 4`)
  // while keeping `[3, 6]` overlapping `[0, 4]` so `r74` wins `$v0` and `r72`
  // gets `$v1`.
  {
    const RtlControlFlowGraph cfg = build_cfg(/*volatile_r74_load=*/false);
    const stages_0_6_internal::LocalAllocReplayCheckResult res =
        stages_0_6_internal::CheckLocalAllocReplayAndExtractMustPrecede(cfg, o2_prof);
    ASSERT_TRUE(res.mismatch.has_value());
    bool found_sunk_load = false;
    for (const std::vector<size_t>& perm : res.mismatch->guidance_perms) {
      const auto p1 = std::find(perm.begin(), perm.end(), size_t{1});
      const auto p3 = std::find(perm.begin(), perm.end(), size_t{3});
      if (p1 != perm.end() && p3 != perm.end() && p1 > p3) {
        found_sunk_load = true;
        break;
      }
    }
    EXPECT_TRUE(found_sunk_load);
  }

  // Negative: volatile load `(mem/v:SI ...)` is NOT sunk by the non-volatile
  // load-sink branch (`!dm.has_volatile_mem[sb]`) past `[3]`.
  {
    const RtlControlFlowGraph cfg = build_cfg(/*volatile_r74_load=*/true);
    const stages_0_6_internal::LocalAllocReplayCheckResult res =
        stages_0_6_internal::CheckLocalAllocReplayAndExtractMustPrecede(cfg, o2_prof);
    ASSERT_TRUE(res.mismatch.has_value());
    for (const std::vector<size_t>& perm : res.mismatch->guidance_perms) {
      const auto p1 = std::find(perm.begin(), perm.end(), size_t{1});
      const auto p3 = std::find(perm.begin(), perm.end(), size_t{3});
      EXPECT_LT(p1, p3);
    }
  }
}

}  // namespace
}  // namespace rom_nom_nom::lifter
