#include "lifter/stages_0_6_pipeline.h"

#include <array>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/rtl_cfg.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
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

TEST_F(Stages0To6PipelineTest, RejectsEmptyStage0Input) {
  const CompilationProfile profile{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const PipelineSolver solver = MakeStages0To6PipelineSolver(profile);
  const PipelineSearchResult res = solver.SolveFromStage0(Stage0FunctionInput{});
  EXPECT_FALSE(res.ok);
  EXPECT_EQ(res.last_conflict.failing_stage, PipelineStage::kStage0FinalAndGas);
  EXPECT_EQ(res.stats.backtracks, 0u);
  EXPECT_EQ(res.stats.stage_evals, 1u);
}

}  // namespace
}  // namespace rom_nom_nom::lifter
