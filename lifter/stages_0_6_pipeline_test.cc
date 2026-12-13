#include "lifter/stages_0_6_pipeline.h"

#include <array>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/rtl_cfg.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/right_inverse_verifier.h"
#include "gcc_harness/subfunction_inverse_provider.h"
#include "gtest/gtest.h"
#include "lifter/cumulative_lift_chain.h"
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

  constexpr std::array<std::pair<RtlPassKind, size_t>, 7> kTargets = {{
      {RtlPassKind::kDbr, 1},
      {RtlPassKind::kJump2, 2},
      {RtlPassKind::kSched2, 3},
      {RtlPassKind::kGreg, 4},
      {RtlPassKind::kLreg, 5},
      {RtlPassKind::kSched, 6},
      {RtlPassKind::kCombine, 7},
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

}  // namespace
}  // namespace rom_nom_nom::lifter
