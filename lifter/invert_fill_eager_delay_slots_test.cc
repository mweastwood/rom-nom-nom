#include "lifter/invert_fill_eager_delay_slots.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "core/round_trip_test_cases.h"
#include "core/rtl_cfg.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/right_inverse_verifier.h"
#include "gcc_harness/shared_corpus_trace_loader.h"
#include "gcc_harness/subfunction_inverse_provider.h"
#include "gtest/gtest.h"
#include "lifter/invert_fill_simple_delay_slots.h"
#include "lifter/pass00_final_and_gas.h"
#include "lifter/pass01_dbr_schedule.h"
#include "lifter/pipeline_search.h"
#include "lifter/stages_0_6_pipeline.h"

namespace rom_nom_nom::lifter {
namespace {

using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;
using ::rom_nom_nom::gcc_harness::RightInverseResult;
using ::rom_nom_nom::gcc_harness::RightInverseVerifier;
using ::rom_nom_nom::gcc_harness::SubfunctionBoundarySnapshot;
using ::rom_nom_nom::gcc_harness::SubfunctionId;
using ::rom_nom_nom::gcc_harness::SubfunctionInverseProvider;

class ProductionFillEagerDelaySlotsProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertFinalAndGasFunction(const Stage0FunctionInput& input_x) const override {
    return ::rom_nom_nom::lifter::InvertFinalAndGasFunction(input_x);
  }

  RtlControlFlowGraph InvertFillEagerDelaySlots(
      const RtlControlFlowGraph& dbr_eager_cfg_x) const override {
    return ::rom_nom_nom::lifter::InvertFillEagerDelaySlots(dbr_eager_cfg_x);
  }

  RtlControlFlowGraph InvertFillEagerDelaySlots(const RtlControlFlowGraph& dbr_eager_cfg_x,
                                                const CompilationProfile& profile) const override {
    return ::rom_nom_nom::lifter::InvertFillEagerDelaySlots(dbr_eager_cfg_x, profile);
  }

  RtlControlFlowGraph InvertDbrSchedule(const RtlControlFlowGraph& dbr_cfg_x) const override {
    return ::rom_nom_nom::lifter::InvertPass01DbrSchedule(dbr_cfg_x);
  }

  RtlControlFlowGraph InvertDbrSchedule(const RtlControlFlowGraph& dbr_cfg_x,
                                        const CompilationProfile& profile) const override {
    return ::rom_nom_nom::lifter::InvertPass01DbrSchedule(dbr_cfg_x, profile);
  }
};

// Adversarial Stage 0..1 inverse provider that preserves the trailing
// opposite-arithmetic return `SEQUENCE` without consuming its compensation
// instruction, so `VerifySuffixRightInverse` rejects it whenever
// `InvertFillEagerDelaySlots` needed to unpack and consume that compensation
// (`reorg.c:3528-3586`).
class UnconsumedReturnCompProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertFinalAndGasFunction(const Stage0FunctionInput& input_x) const override {
    return ::rom_nom_nom::lifter::InvertFinalAndGasFunction(input_x);
  }

  RtlControlFlowGraph InvertDbrSchedule(const RtlControlFlowGraph& dbr_cfg_x) const override {
    return InvertDbrSchedule(dbr_cfg_x, CompilationProfile{.optimize_level = 2});
  }

  RtlControlFlowGraph InvertDbrSchedule(const RtlControlFlowGraph& dbr_cfg_x,
                                        const CompilationProfile& profile) const override {
    RtlControlFlowGraph cfg = ::rom_nom_nom::lifter::InvertFillEagerDelaySlots(dbr_cfg_x, profile);
    if (cfg.rpo_blocks.size() >= 2 && !dbr_cfg_x.rpo_blocks.empty()) {
      // Re-inject the original unconsumed trailing return block before
      // `InvertFillSimpleDelaySlots` to verify that omitting return-slot
      // compensation unpacking fails forward replay.
      cfg.rpo_blocks.pop_back();
      cfg.rpo_blocks.back() = dbr_cfg_x.rpo_blocks.back();
      cfg.rpo_blocks.back().id = static_cast<uint32_t>(cfg.rpo_blocks.size() - 1);
      cfg.rpo_blocks.back().SyncRtlInsnsFromInstructions();
    }
    return ::rom_nom_nom::lifter::InvertFillSimpleDelaySlots(cfg, profile);
  }
};

class FillEagerDelaySlotsCorpusTest : public ::testing::TestWithParam<RoundTripTestCase> {
 protected:
  static void SetUpTestSuite() {
    ctx = new GccContext();
    hooks = new FunctionHooks(ctx);
    provider = new ProductionFillEagerDelaySlotsProvider();
    verifier = new RightInverseVerifier(ctx, hooks, provider);
  }

  static void TearDownTestSuite() {
    delete verifier;
    delete provider;
    delete hooks;
    delete ctx;
  }

  static GccContext* ctx;
  static FunctionHooks* hooks;
  static ProductionFillEagerDelaySlotsProvider* provider;
  static RightInverseVerifier* verifier;
};

GccContext* FillEagerDelaySlotsCorpusTest::ctx = nullptr;
FunctionHooks* FillEagerDelaySlotsCorpusTest::hooks = nullptr;
ProductionFillEagerDelaySlotsProvider* FillEagerDelaySlotsCorpusTest::provider = nullptr;
RightInverseVerifier* FillEagerDelaySlotsCorpusTest::verifier = nullptr;

TEST_P(FillEagerDelaySlotsCorpusTest, RoundTrip2480Cases) {
  const RoundTripTestCase& tc = GetParam();
  const absl::StatusOr<const gcc_harness::FunctionCompilationTrace*> cached_trace =
      gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
  ASSERT_TRUE(cached_trace.ok()) << tc.test_name << ": " << cached_trace.status();
  const gcc_harness::FunctionCompilationTrace& trace = **cached_trace;

  ctx->BeginFunction("harness_func");
  hooks->ApplyCompilationProfile(trace.stage0_input.profile);
  regclass_init();

  bool found_snapshot = false;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id != SubfunctionId::kFillEagerDelaySlots) {
      continue;
    }
    found_snapshot = true;
    const RightInverseResult res = verifier->VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches)
        << "kFillEagerDelaySlots boundary mismatch for " << tc.test_name << ": " << res.diff_detail
        << "\npre_state:\n"
        << snap.pre_state.FormatSummary() << "\nlifted:\n"
        << InvertFillEagerDelaySlots(snap.post_state, trace.stage0_input.profile).FormatSummary()
        << "\nexpected:\n"
        << res.expected_summary << "\nactual:\n"
        << res.actual_summary;
  }
  EXPECT_TRUE(found_snapshot) << "Missing kFillEagerDelaySlots snapshot for " << tc.test_name;
}

INSTANTIATE_TEST_SUITE_P(SharedRoundTripSuite, FillEagerDelaySlotsCorpusTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

RtlBasicBlock MakeBlock(uint32_t id, bool has_label, std::vector<std::string> instructions,
                        std::vector<size_t> successors) {
  RtlBasicBlock blk;
  blk.id = id;
  blk.has_label = has_label;
  blk.instructions = std::move(instructions);
  blk.successors = std::move(successors);
  blk.SyncRtlInsnsFromInstructions();
  return blk;
}

TEST(InvertFillEagerDelaySlotsUnitTest, TargetThreadOwnTargetPrependAndRightInverse) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int "
                 "0)) (label_ref L0) (pc)))) (insn/s (set (reg:SI 2 v0) (const_int 7)))])"},
                {2, 1}),
      MakeBlock(1, false,
                {"(set (mem:SI (reg:SI 5 a1)) (const_int 0))",
                 "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
      MakeBlock(2, true,
                {"(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 3)))",
                 "(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
  };

  const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
  EXPECT_EQ(lifted.rpo_blocks[0].instructions.back(),
            "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
  ASSERT_EQ(lifted.rpo_blocks[2].instructions.size(), 4u);
  EXPECT_EQ(lifted.rpo_blocks[2].instructions[0], "(set (reg:SI 2 v0) (const_int 7))");

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionFillEagerDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res = verifier.VerifyFillEagerDelaySlotsRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST(InvertFillEagerDelaySlotsUnitTest, TargetThreadMultipleJumpersShareOwnTarget) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int "
                 "0)) (label_ref L0) (pc)))) (insn (set (mem:SI (reg:SI 6 a2)) (const_int 0)))])"},
                {2, 1}),
      MakeBlock(1, false,
                {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int "
                 "0)) (label_ref L1) (pc)))) (insn/s (set (reg:SI 2 v0) (const_int 9)))])"},
                {4, 2}),
      MakeBlock(2, true,
                {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int "
                 "0)) (label_ref L1) (pc)))) (insn/s (set (reg:SI 2 v0) (const_int 9)))])"},
                {4, 3}),
      MakeBlock(3, false,
                {"(set (mem:SI (reg:SI 6 a2)) (const_int 0))",
                 "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
      MakeBlock(4, true,
                {"(set (mem:SI (reg:SI 7 a3)) (reg:SI 2 v0))",
                 "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
  };

  const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 5u);
  EXPECT_EQ(lifted.rpo_blocks[1].instructions.back(),
            "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L1) (pc)))");
  EXPECT_EQ(lifted.rpo_blocks[2].instructions.back(),
            "(set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) (label_ref L1) (pc)))");
  EXPECT_EQ(lifted.rpo_blocks[4].instructions.front(), "(set (reg:SI 2 v0) (const_int 9))");

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionFillEagerDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res = verifier.VerifyFillEagerDelaySlotsRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                           << lifted.FormatSummary() << "\nactual:\n"
                           << res.actual_summary;
}

TEST(InvertFillEagerDelaySlotsUnitTest, TargetThreadSharedTargetMergePredBlock) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int "
                 "0)) (label_ref L0) (pc)))) (insn/s (set (reg:SI 2 v0) (const_int 5)))])"},
                {3, 1}),
      MakeBlock(1, false,
                {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int "
                 "0)) (label_ref L1) (pc)))) (insn (set (mem:SI (reg:SI 6 a2)) (const_int 0)))])"},
                {4, 2}),
      MakeBlock(2, false, {"(set (reg:SI 2 v0) (const_int 5))"}, {3}),
      MakeBlock(3, true,
                {"(set (mem:SI (reg:SI 7 a3)) (reg:SI 2 v0))",
                 "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
      MakeBlock(4, true, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
  };

  const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
  EXPECT_TRUE(lifted.rpo_blocks[2].has_label);
  ASSERT_EQ(lifted.rpo_blocks[2].instructions.size(), 3u);
  EXPECT_EQ(lifted.rpo_blocks[2].instructions[0], "(set (reg:SI 2 v0) (const_int 5))");
  EXPECT_EQ(lifted.rpo_blocks[2].instructions[1], "(set (mem:SI (reg:SI 7 a3)) (reg:SI 2 v0))");
  EXPECT_EQ(lifted.rpo_blocks[2].instructions[2], "(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionFillEagerDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res = verifier.VerifyFillEagerDelaySlotsRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                           << lifted.FormatSummary() << "\nactual:\n"
                           << res.actual_summary;
}

TEST(InvertFillEagerDelaySlotsUnitTest, TargetThreadSharedTargetMoveFromPredBlockWithLoopNote) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int "
                 "0)) (label_ref L0) (pc)))) (insn/s (set (reg:SI 2 v0) (const_int 5)))])"},
                {2, 1}),
      MakeBlock(1, false,
                {"(set (mem:SI (reg:SI 5 a1)) (const_int 0))", "(note NOTE_INSN_LOOP_CONT)",
                 "(set (reg:SI 2 v0) (const_int 5))"},
                {2}),
      MakeBlock(2, true,
                {"(set (mem:SI (reg:SI 7 a3)) (reg:SI 2 v0))",
                 "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
  };

  const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
  ASSERT_EQ(lifted.rpo_blocks[1].instructions.size(), 1u);
  ASSERT_EQ(lifted.rpo_blocks[2].instructions.size(), 4u);
  EXPECT_EQ(lifted.rpo_blocks[2].instructions[0], "(note NOTE_INSN_LOOP_CONT)");
  EXPECT_EQ(lifted.rpo_blocks[2].instructions[1], "(set (reg:SI 2 v0) (const_int 5))");
  EXPECT_EQ(lifted.rpo_blocks[2].instructions[2], "(set (mem:SI (reg:SI 7 a3)) (reg:SI 2 v0))");
  EXPECT_EQ(lifted.rpo_blocks[2].instructions[3], "(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionFillEagerDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res = verifier.VerifyFillEagerDelaySlotsRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                           << lifted.FormatSummary() << "\nactual:\n"
                           << res.actual_summary;
}

TEST(InvertFillEagerDelaySlotsUnitTest, TargetThreadSharedTargetSplitFallthroughBlock) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int "
                 "0)) (label_ref L0) (pc)))) (insn/s (set (reg:SI 2 v0) (const_int 5)))])"},
                {3, 1}),
      MakeBlock(1, false,
                {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int "
                 "0)) (label_ref L0) (pc)))) (insn (set (reg:SI 2 v0) (const_int 9)))])"},
                {3, 2}),
      MakeBlock(2, false,
                {"(set (mem:SI (reg:SI 6 a2)) (const_int 0))", "(set (reg:SI 2 v0) (const_int 5))"},
                {3}),
      MakeBlock(3, true,
                {"(set (mem:SI (reg:SI 7 a3)) (reg:SI 2 v0))",
                 "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
  };

  const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 5u);
  EXPECT_EQ(lifted.rpo_blocks[0].successors[0], 3u);
  EXPECT_EQ(lifted.rpo_blocks[1].successors[0], 4u);
  EXPECT_EQ(lifted.rpo_blocks[3].instructions.front(), "(set (reg:SI 2 v0) (const_int 5))");
  EXPECT_EQ(lifted.rpo_blocks[3].successors, std::vector<size_t>{4u});

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionFillEagerDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res = verifier.VerifyFillEagerDelaySlotsRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                           << lifted.FormatSummary() << "\nactual:\n"
                           << res.actual_summary;
}

TEST(InvertFillEagerDelaySlotsUnitTest, TargetThreadSharedTargetNoFallthroughInsertTrampoline) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int "
                 "0)) (label_ref L0) (pc)))) (insn/s (set (reg:SI 2 v0) (const_int 5)))])"},
                {2, 1}),
      MakeBlock(1, false,
                {"(set (mem:SI (reg:SI 5 a1)) (const_int 0))",
                 "(set (reg:SI 2 v0) (mem:SI (reg:SI 5 a1)))",
                 "(sequence [(jump_insn (set (pc) (label_ref L0))) (insn (set (mem:SI (reg:SI 6 "
                 "a2)) (const_int 0)))])"},
                {2}),
      MakeBlock(2, true,
                {"(set (mem:SI (reg:SI 7 a3)) (reg:SI 2 v0))",
                 "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
  };

  const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
  EXPECT_EQ(lifted.rpo_blocks[0].successors[0], 2u);
  EXPECT_EQ(lifted.rpo_blocks[1].successors[0], 3u);
  EXPECT_EQ(lifted.rpo_blocks[2].instructions.front(), "(set (reg:SI 2 v0) (const_int 5))");
  EXPECT_EQ(lifted.rpo_blocks[2].successors, std::vector<size_t>{3u});

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionFillEagerDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res = verifier.VerifyFillEagerDelaySlotsRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                           << lifted.FormatSummary() << "\nactual:\n"
                           << res.actual_summary;
}

TEST(InvertFillEagerDelaySlotsUnitTest, TargetThreadSharedTargetWithFallthroughStealTrampoline) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int "
                 "0)) (label_ref L0) (pc)))) (insn/s (set (reg:SI 2 v0) (const_int 5)))])"},
                {2, 1}),
      MakeBlock(1, false,
                {"(set (mem:SI (reg:SI 5 a1)) (const_int 0))",
                 "(set (reg:SI 2 v0) (mem:SI (reg:SI 5 a1)))"},
                {2}),
      MakeBlock(2, true,
                {"(set (mem:SI (reg:SI 7 a3)) (reg:SI 2 v0))",
                 "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
  };

  const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
  EXPECT_EQ(lifted.rpo_blocks[0].successors[0], 3u);
  EXPECT_EQ(lifted.rpo_blocks[3].successors, std::vector<size_t>{2u});
  EXPECT_EQ(lifted.rpo_blocks[3].instructions.front(),
            "(sequence [(jump_insn (set (pc) (label_ref L0))) (insn (set (reg:SI 2 v0) (const_int "
            "5)))])");

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionFillEagerDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res = verifier.VerifyFillEagerDelaySlotsRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                           << lifted.FormatSummary() << "\nactual:\n"
                           << res.actual_summary;
}

TEST(InvertFillEagerDelaySlotsUnitTest, FallthroughThreadOwnAndSharedFallthrough) {
  RtlControlFlowGraph own_ft_cfg;
  own_ft_cfg.pass = RtlPassKind::kDbr;
  own_ft_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int "
                 "0)) (label_ref L0) (pc)))) (insn (set (reg:SI 2 v0) (const_int 11)))])"},
                {2, 1}),
      MakeBlock(1, false,
                {"(set (mem:SI (reg:SI 5 a1)) (reg:SI 2 v0))",
                 "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
      MakeBlock(2, true,
                {"(set (mem:SI (reg:SI 6 a2)) (const_int 0))",
                 "(set (reg:SI 2 v0) (mem:SI (reg:SI 6 a2)))",
                 "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
  };

  const RtlControlFlowGraph lifted_own = InvertFillEagerDelaySlots(own_ft_cfg);
  ASSERT_EQ(lifted_own.rpo_blocks.size(), 3u);
  ASSERT_EQ(lifted_own.rpo_blocks[1].instructions.size(), 3u);
  EXPECT_EQ(lifted_own.rpo_blocks[1].instructions[0], "(set (reg:SI 2 v0) (const_int 11))");

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionFillEagerDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res_own = verifier.VerifyFillEagerDelaySlotsRightInverse(own_ft_cfg);
  EXPECT_TRUE(res_own.matches) << res_own.diff_detail << "\nlifted:\n"
                               << lifted_own.FormatSummary() << "\nactual:\n"
                               << res_own.actual_summary;

  RtlControlFlowGraph shared_ft_cfg;
  shared_ft_cfg.pass = RtlPassKind::kDbr;
  shared_ft_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int "
                 "0)) (label_ref L1) (pc)))) (insn (set (reg:SI 2 v0) (const_int 11)))])"},
                {2, 1}),
      MakeBlock(1, true,
                {"(set (mem:SI (reg:SI 5 a1)) (reg:SI 2 v0))",
                 "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
      MakeBlock(2, true,
                {"(set (mem:SI (reg:SI 6 a2)) (const_int 0))",
                 "(set (reg:SI 2 v0) (mem:SI (reg:SI 6 a2)))",
                 "(sequence [(jump_insn (set (pc) (label_ref L0))) (insn (set (mem:SI (reg:SI 7 "
                 "a3)) (const_int 0)))])"},
                {1}),
  };
  const RtlControlFlowGraph lifted_shared = InvertFillEagerDelaySlots(shared_ft_cfg);
  ASSERT_EQ(lifted_shared.rpo_blocks.size(), 4u);
  EXPECT_FALSE(lifted_shared.rpo_blocks[1].has_label);
  EXPECT_EQ(lifted_shared.rpo_blocks[1].instructions,
            std::vector<std::string>{"(set (reg:SI 2 v0) (const_int 11))"});
  EXPECT_EQ(lifted_shared.rpo_blocks[1].successors, std::vector<size_t>{2u});
  const RightInverseResult res_shared =
      verifier.VerifyFillEagerDelaySlotsRightInverse(shared_ft_cfg);
  EXPECT_TRUE(res_shared.matches) << res_shared.diff_detail << "\nlifted:\n"
                                  << lifted_shared.FormatSummary() << "\nactual:\n"
                                  << res_shared.actual_summary;
}

TEST(InvertFillEagerDelaySlotsUnitTest, FallthroughThreadStealDelayListFromFallthrough) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int "
                 "0)) (label_ref L0) (pc)))) (insn (set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) "
                 "(const_int 1))))])"},
                {2, 1}),
      MakeBlock(1, false,
                {"(set (mem:QI (reg:SI 5 a1)) (const_int 0))", "(set (pc) (label_ref L0))"}, {2}),
      MakeBlock(2, true, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
  };

  const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
  EXPECT_EQ(lifted.rpo_blocks[0].instructions.back(),
            "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
  EXPECT_EQ(lifted.rpo_blocks[1].instructions.back(),
            "(sequence [(jump_insn (set (pc) (label_ref L0))) (insn (set (reg:SI 6 a2) (plus:SI "
            "(reg:SI 6 a2) (const_int 1))))])");

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionFillEagerDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res = verifier.VerifyFillEagerDelaySlotsRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST(InvertFillEagerDelaySlotsUnitTest, PreservesOptimizeSkipAndSimpleDelaySlots) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(sequence [(jump_insn/u (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int "
                 "0)) (label_ref L0) (pc)))) (insn/s (set (reg:SI 2 v0) (const_int 1)))])"},
                {1, 1}),
      MakeBlock(1, true, {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
  };

  const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 2u);
  EXPECT_EQ(lifted.rpo_blocks[0].instructions.back(), cfg.rpo_blocks[0].instructions.back());

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionFillEagerDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res = verifier.VerifyFillEagerDelaySlotsRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST(InvertFillEagerDelaySlotsUnitTest, DiamondSubregSplitAndUseBridgeBeforeReturnRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}});
  ProductionFillEagerDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  // 1. Diamond `try_split` `DImode` `subreg:SI` register-move recombination: `B0` stole the high
  // word `(set (subreg:SI (reg:DI 2 v0) 0) (subreg:SI (reg:DI 6 a2) 0))` from `B2` where `(set
  // (subreg:SI (reg:DI 2 v0) 1) (subreg:SI (reg:DI 6 a2) 1))` remains, while `B1` writes `(set
  // (reg:DI 2 v0) (const_int 1))` and jumps to `B3`. `InvertFillEagerDelaySlots` recombines `B2`'s
  // split halves into `(set (reg:DI 2 v0) (reg:DI 6 a2))` and satisfies
  // `VerifyFillEagerDelaySlotsRightInverse`.
  {
    RtlControlFlowGraph diamond_di_cfg;
    diamond_di_cfg.pass = RtlPassKind::kDbr;
    diamond_di_cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (reg:DI 2 v0) (reg:DI 4 a0))",
                   "(sequence [(jump_insn/u (set (pc) (if_then_else (eq:SI (reg:SI 8 t0) "
                   "(const_int 0)) (label_ref L0) (pc)))) "
                   "(insn/s (set (subreg:SI (reg:DI 2 v0) 0) (subreg:SI (reg:DI 6 a2) 0)))])"},
                  {2, 1}),
        MakeBlock(1, false,
                  {"(set (mem:DI (reg:SI 9 t1)) (reg:DI 2 v0))", "(set (pc) (label_ref L1))"}, {3}),
        MakeBlock(2, true, {"(set (subreg:SI (reg:DI 2 v0) 1) (subreg:SI (reg:DI 6 a2) 1))"}, {3}),
        MakeBlock(3, true,
                  {"(use (reg/i:DI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };

    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(diamond_di_cfg);
    ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
    ASSERT_EQ(lifted.rpo_blocks[2].instructions.size(), 1u);
    EXPECT_EQ(lifted.rpo_blocks[2].instructions[0], "(set (reg:DI 2 v0) (reg:DI 6 a2))");

    const RightInverseResult res = verifier.VerifyFillEagerDelaySlotsRightInverse(diamond_di_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                             << lifted.FormatSummary() << "\nactual:\n"
                             << res.actual_summary;
  }

  // 2. Shared `(use v0)` bridge in `Im(fill_eager_delay_slots)`: `B0` (`v0 = 0` -> `B4: return`)
  // and `B1` (`v0 = 0` -> `B3: (use v0)`) share `slot_pat = (set (reg/i:SI 2 v0) (const_int 0))`,
  // while `B2` ends with a `fill_simple_delay_slots` unconditional `SEQUENCE` jump over the
  // trampoline to `B3`. `InvertFillEagerDelaySlots` reconstructs `[L0: v0 = 0]` between `B2` and
  // `[L1: (use v0), (return)]` and satisfies `VerifyFillEagerDelaySlotsRightInverse` directly.
  {
    RtlControlFlowGraph bridge_eager_cfg;
    bridge_eager_cfg.pass = RtlPassKind::kDbr;
    bridge_eager_cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (reg/i:SI 2 v0) (reg:SI 6 a2))",
                   "(sequence [(jump_insn/u (set (pc) (if_then_else (ne:SI (reg/i:SI 2 v0) "
                   "(reg:SI 4 a0)) (label_ref L1) (pc)))) "
                   "(insn/s (set (reg/i:SI 2 v0) (const_int 0)))])"},
                  {4, 1}),
        MakeBlock(1, false,
                  {"(sequence [(jump_insn/u (set (pc) (if_then_else (ne:SI (reg:SI 5 a1) "
                   "(const_int 0)) (label_ref L0) (pc)))) "
                   "(insn/s (set (reg/i:SI 2 v0) (const_int 0)))])"},
                  {3, 2}),
        MakeBlock(2, false,
                  {"(set (reg:SI 8 t0) (const_int 1))",
                   "(sequence [(jump_insn (set (pc) (label_ref L0))) "
                   "(insn (set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 8 t0))))])"},
                  {3}),
        MakeBlock(3, true, {"(use (reg/i:SI 2 v0))"}, {4}),
        MakeBlock(4, true, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };

    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(bridge_eager_cfg);
    ASSERT_EQ(lifted.rpo_blocks.size(), 5u);
    EXPECT_EQ(lifted.rpo_blocks[3].instructions,
              std::vector<std::string>{"(set (reg/i:SI 2 v0) (const_int 0))"});
    EXPECT_EQ(lifted.rpo_blocks[3].successors, std::vector<size_t>{4u});

    const RightInverseResult res = verifier.VerifyFillEagerDelaySlotsRightInverse(bridge_eager_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                             << lifted.FormatSummary() << "\nactual:\n"
                             << res.actual_summary;
  }
}

TEST(InvertFillEagerDelaySlotsUnitTest, FallthroughUseBridgePlacesTrampolineAfterBarrier) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}});
  ProductionFillEagerDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  // When `B2` genuinely falls through into `B3: L0: (use v0)` -> `B4: L1: return` without a jump
  // barrier, `B0` and `B1` stole from after-barrier `[L_tramp: j L_use; v0 = ...]` blocks and
  // target `B4` (`L1: return`); `InvertFillEagerDelaySlots` places the trampolines after the
  // return barrier and satisfies `VerifyFillEagerDelaySlotsRightInverse` directly on the unmutated
  // input.
  RtlControlFlowGraph after_barrier_eager_cfg;
  after_barrier_eager_cfg.pass = RtlPassKind::kDbr;
  after_barrier_eager_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(set (reg/i:SI 2 v0) (reg:SI 6 a2))",
                 "(sequence [(jump_insn/u (set (pc) (if_then_else (ne:SI (reg/i:SI 2 v0) "
                 "(reg:SI 4 a0)) (label_ref L1) (pc)))) "
                 "(insn/s (set (reg/i:SI 2 v0) (const_int -1)))])"},
                {4, 1}),
      MakeBlock(1, false,
                {"(sequence [(jump_insn/u (set (pc) (if_then_else (ne:SI (reg:SI 5 a1) "
                 "(const_int 0)) (label_ref L1) (pc)))) "
                 "(insn/s (set (reg/i:SI 2 v0) (const_int 0)))])"},
                {4, 2}),
      MakeBlock(2, false,
                {"(set (reg:SI 8 t0) (const_int 1))",
                 "(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 8 t0))) "
                 "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))"},
                {3}),
      MakeBlock(3, true, {"(use (reg/i:SI 2 v0))"}, {4}),
      MakeBlock(4, true, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
  };

  const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(after_barrier_eager_cfg);
  ASSERT_GE(lifted.rpo_blocks.size(), 6u);
  EXPECT_NE(lifted.rpo_blocks[2].instructions.back(), "(set (pc) (label_ref L1))");

  const RightInverseResult res =
      verifier.VerifyFillEagerDelaySlotsRightInverse(after_barrier_eager_cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nactual:\n" << res.actual_summary;
}

TEST(InvertFillEagerDelaySlotsUnitTest, RedundantPrefixTargetStealRedirectsWithoutSplitting) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}});
  ProductionFillEagerDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  RtlControlFlowGraph redundant_prefix_cfg;
  redundant_prefix_cfg.pass = RtlPassKind::kDbr;
  redundant_prefix_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(set (reg:SI 8 t0) (reg:SI 4 a0))", "(set (reg:SI 9 t1) (const_int 100))",
                 "(sequence [(jump_insn/u (set (pc) (if_then_else (ne:SI (reg:SI 6 a2) "
                 "(const_int 0)) (label_ref L0) (pc)))) "
                 "(insn/s (set (reg:SI 8 t0) (reg:SI 9 t1)))])"},
                {3, 1}),
      MakeBlock(1, false,
                {"(set (reg:SI 9 t1) (const_int -100))", "(set (reg:SI 10 t2) (reg:SI 8 t0))",
                 "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 7 a3) "
                 "(const_int 0)) (label_ref L1) (pc)))) "
                 "(insn/s (set (reg:SI 11 t3) (plus:SI (reg:SI 10 t2) (reg:SI 5 a1))))])"},
                {4, 2}),
      MakeBlock(2, false, {"(set (reg:SI 8 t0) (reg:SI 9 t1))"}, {3}),
      MakeBlock(
          3, true,
          {"(set (reg:SI 10 t2) (reg:SI 8 t0))",
           "(set (reg:SI 11 t3) (plus:SI (reg:SI 10 t2) (reg:SI 5 a1)))", "(use (reg/i:SI 2 v0))"},
          {4}),
      MakeBlock(4, true,
                {"(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                 "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 11 t3) (const_int 1))))])"},
                {}),
  };

  const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(redundant_prefix_cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
  EXPECT_EQ(lifted.rpo_blocks[0].successors, (std::vector<size_t>{2u, 1u}));
  EXPECT_EQ(lifted.rpo_blocks[1].successors, (std::vector<size_t>{3u, 2u}));

  const RightInverseResult res =
      verifier.VerifyFillEagerDelaySlotsRightInverse(redundant_prefix_cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                           << lifted.FormatSummary() << "\nactual:\n"
                           << res.actual_summary;
}

TEST(InvertFillEagerDelaySlotsUnitTest, RejectsInvalidAndMalformedCfgs) {
  // 1. Empty CFG.
  RtlControlFlowGraph empty_cfg;
  EXPECT_TRUE(InvertFillEagerDelaySlots(empty_cfg).rpo_blocks.empty());

  // 2. Single block with empty instructions.
  RtlControlFlowGraph empty_blk_cfg;
  empty_blk_cfg.rpo_blocks.push_back(MakeBlock(0, false, {}, {}));
  EXPECT_TRUE(InvertFillEagerDelaySlots(empty_blk_cfg).rpo_blocks.empty());

  // 3. Out-of-bounds successor index.
  RtlControlFlowGraph bad_succ_cfg;
  bad_succ_cfg.rpo_blocks.push_back(
      MakeBlock(0, false, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {5}));
  EXPECT_TRUE(InvertFillEagerDelaySlots(bad_succ_cfg).rpo_blocks.empty());

  // 4. Out-of-bounds addr_vec_targets index.
  RtlControlFlowGraph bad_addr_vec_cfg;
  RtlBasicBlock bad_addr_blk =
      MakeBlock(0, false, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {});
  bad_addr_blk.addr_vec_targets = {3};
  bad_addr_vec_cfg.rpo_blocks.push_back(bad_addr_blk);
  EXPECT_TRUE(InvertFillEagerDelaySlots(bad_addr_vec_cfg).rpo_blocks.empty());

  // 5. Unparseable S-expression.
  RtlControlFlowGraph bad_sexpr_cfg;
  bad_sexpr_cfg.rpo_blocks.push_back(MakeBlock(0, false, {"(set (reg:SI 2 v0)"}, {}));
  EXPECT_TRUE(InvertFillEagerDelaySlots(bad_sexpr_cfg).rpo_blocks.empty());

  // 6. Unknown RTL operator.
  RtlControlFlowGraph unknown_op_cfg;
  unknown_op_cfg.rpo_blocks.push_back(MakeBlock(0, false, {"(not_an_rtl_op (reg:SI 2 v0))"}, {}));
  EXPECT_TRUE(InvertFillEagerDelaySlots(unknown_op_cfg).rpo_blocks.empty());

  // 7. Malformed sequence with fewer than 2 children.
  RtlControlFlowGraph bad_seq_cfg;
  bad_seq_cfg.rpo_blocks.push_back(MakeBlock(
      0, false, {"(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] ))])"}, {}));
  EXPECT_TRUE(InvertFillEagerDelaySlots(bad_seq_cfg).rpo_blocks.empty());
}

TEST(InvertFillEagerDelaySlotsUnitTest, VerifierRejectsCorruptedInverse) {
  class BrokenFillEagerDelaySlotsProvider final : public SubfunctionInverseProvider {
   public:
    RtlControlFlowGraph InvertFillEagerDelaySlots(
        const RtlControlFlowGraph& dbr_eager_cfg_x) const override {
      RtlControlFlowGraph corrupted = dbr_eager_cfg_x;
      if (!corrupted.rpo_blocks.empty()) {
        corrupted.rpo_blocks[0].instructions = {"(parallel[ (return) (use (reg:SI 31 ra)) ])"};
        corrupted.rpo_blocks[0].successors.clear();
      }
      return corrupted;
    }
  };

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int "
                 "0)) (label_ref L0) (pc)))) (insn/s (set (reg:SI 2 v0) (const_int 7)))])"},
                {2, 1}),
      MakeBlock(
          1, false,
          {"(set (reg:SI 2 v0) (const_int 1))", "(parallel[ (return) (use (reg:SI 31 ra)) ])"}, {}),
      MakeBlock(2, true,
                {"(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 3)))",
                 "(parallel[ (return) (use (reg:SI 31 ra)) ])"},
                {}),
  };

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  BrokenFillEagerDelaySlotsProvider broken_provider;
  RightInverseVerifier verifier(&ctx, &hooks, &broken_provider);
  const RightInverseResult res = verifier.VerifyFillEagerDelaySlotsRightInverse(cfg);
  EXPECT_FALSE(res.matches);
}

TEST(InvertFillEagerDelaySlotsUnitTest, PreservesDiModeLibcallFusageAcrossMergedTargetBlock) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  const auto trace = hooks.TraceForwardCompilation(
      "long long DivModCombine(long long a, long long b) {\n"
      "  if (b == 0) return 0;\n"
      "  return ((a / b) << 2) + (a % b);\n"
      "}\n",
      "DivModCombine", {"-O2", "-mips2", "-mcpu=r4000"});

  const SubfunctionBoundarySnapshot* eager_snap = nullptr;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kFillEagerDelaySlots) {
      eager_snap = &snap;
      break;
    }
  }
  ASSERT_NE(eager_snap, nullptr);

  const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(eager_snap->post_state);
  size_t explicit_fusage_calls = 0;
  for (const RtlBasicBlock& blk : lifted.rpo_blocks) {
    for (const RtlInsn& rinsn : blk.rtl_insns) {
      if (rinsn.has_explicit_call_fusage) {
        ++explicit_fusage_calls;
      }
    }
  }
  EXPECT_EQ(explicit_fusage_calls, 2u);

  ProductionFillEagerDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res = verifier.VerifySubfunctionBoundaryRightInverse(*eager_snap);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     LoopBegNoteAfterFallthroughPredecessorStaysInPredecessorWithoutExtraBlock) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  const std::vector<std::string> flags = {"-O2", "-mips1"};
  hooks.ApplyCompilationProfile(CompilationProfile{.optimize_level = 2, .c_flags = flags});
  ProductionFillEagerDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  // `B0` initializes loop state (`v0 = 0`) and also holds the moved first-iteration
  // `(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 3)))` after `reorg.c` shifted `L0:`
  // past `v0 = v0 + 3` when stealing it into `B1`'s backward branch delay slot (with opposite
  // fallthrough compensation `(-3)` in `B2`, `reorg.c:3528-3586`), while Stage 0 post-`dbr` input
  // has no `NOTE_INSN_LOOP_BEG` in `B0`.
  // `InvertFillEagerDelaySlots` must move `v0 = v0 + 3` back to `B1` and attach
  // `(note NOTE_INSN_LOOP_BEG)` to the end of `B0` rather than inserting a spurious standalone
  // note-only block between `B0` and `B1`!
  RtlControlFlowGraph loop_cfg;
  loop_cfg.pass = RtlPassKind::kDbr;
  loop_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (reg:SI 2 v0) (const_int 0))",
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 3)))",
                },
                {1}),
      MakeBlock(
          1, true,
          {
              "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))",
              "(sequence [(jump_insn (set (pc) (if_then_else (gt:SI (reg:SI 4 a0) (const_int 0)) "
              "(label_ref L0) (pc)))) "
              "(insn/s (set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 3))))])",
          },
          {1, 2}),
      MakeBlock(2, false,
                {
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int -3)))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };

  const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(loop_cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 3u) << lifted.FormatSummary();
  EXPECT_EQ(lifted.rpo_blocks[0].instructions.back(), "(note NOTE_INSN_LOOP_BEG)");

  const auto eager_snap = hooks.ExecuteSubfunctionBoundary(
      rom_nom_nom::gcc_harness::SubfunctionId::kFillEagerDelaySlots, lifted, {}, 2, flags);
  const RightInverseResult res = verifier.VerifySubfunctionBoundaryRightInverse(eager_snap);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                           << lifted.FormatSummary() << "\nactual:\n"
                           << res.actual_summary;
  EXPECT_TRUE(
      InvertFillEagerDelaySlots(eager_snap.post_state).CompareAgainst(lifted).MatchesExactly());
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     OppositeArithTargetStealWhenBranchReadsSlotRegisterRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  const std::vector<std::string> flags = {"-O2", "-mips1"};
  hooks.ApplyCompilationProfile(CompilationProfile{.optimize_level = 2, .c_flags = flags});
  ProductionFillEagerDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  // Backward branch in `B1` both reads `(reg:SI 4 a0)` (`jump_reads_slot_def == true`) and steals
  // `(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))` from `L0` with opposite `+1`
  // compensation in fallthrough exit `B2` (`reorg.c:3528-3586`).
  RtlControlFlowGraph loop_cfg;
  loop_cfg.pass = RtlPassKind::kDbr;
  loop_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (reg:SI 2 v0) (const_int 0))",
                    "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))",
                },
                {1}),
      MakeBlock(
          1, true,
          {
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0)))",
              "(sequence [(jump_insn (set (pc) (if_then_else (gt:SI (reg:SI 4 a0) (const_int 0)) "
              "(label_ref L0) (pc)))) "
              "(insn/s (set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1))))])",
          },
          {1, 2}),
      MakeBlock(2, false,
                {
                    "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
                    "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0)))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };

  const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(loop_cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 3u) << lifted.FormatSummary();
  EXPECT_EQ(lifted.rpo_blocks[1].instructions.front(),
            "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))");

  const auto eager_snap = hooks.ExecuteSubfunctionBoundary(
      rom_nom_nom::gcc_harness::SubfunctionId::kFillEagerDelaySlots, lifted, {}, 2, flags);
  const RightInverseResult res = verifier.VerifySubfunctionBoundaryRightInverse(eager_snap);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                           << lifted.FormatSummary() << "\nactual:\n"
                           << res.actual_summary;
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     PostEagerTargetStolenDuplicateAttachesBranchRegDeadRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  const std::vector<std::string> flags = {"-O2", "-mips1"};
  const CompilationProfile profile{.optimize_level = 2, .c_flags = flags};
  hooks.ApplyCompilationProfile(profile);
  ProductionFillEagerDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  // `B0` sets `(reg:SI 8 t0) (const_int 1)` and jumps to `B2` (`mid_blk`: single bare conditional
  // jump reading `$8` and jumping to `B4: nxt_b`, which also starts with `(set (reg:SI 8 t0) 1)`).
  // `ApplyPostEagerDelaySlotNormalizations` duplicates `(set (reg:SI 8 t0) (const_int 1))` into
  // `B2` AND attaches `REG_DEAD (reg:SI 8 t0)` onto `B0`'s branch at `optimize_level > 0`.
  RtlControlFlowGraph post_eager_cfg;
  post_eager_cfg.pass = RtlPassKind::kDbr;
  post_eager_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (reg:SI 8 t0) (const_int 1))",
                    "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (reg:SI 8 t0)) "
                    "(label_ref L0) (pc)))",
                },
                {2, 1}),
      MakeBlock(1, false,
                {
                    "(set (reg/i:SI 2 v0) (const_int 0))",
                    "(set (pc) (label_ref L2))",
                },
                {5}),
      MakeBlock(2, true,
                {
                    "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (reg:SI 8 t0)) "
                    "(label_ref L1) (pc)))",
                },
                {4, 3}),
      MakeBlock(3, false,
                {
                    "(set (reg/i:SI 2 v0) (const_int 2))",
                    "(set (pc) (label_ref L2))",
                },
                {5}),
      MakeBlock(4, true,
                {
                    "(set (reg:SI 8 t0) (const_int 1))",
                    "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 6 a2) (reg:SI 8 t0)))",
                },
                {5}),
      MakeBlock(5, true,
                {
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };

  const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(post_eager_cfg, profile);
  ASSERT_EQ(lifted.rpo_blocks.size(), 6u);
  EXPECT_EQ(lifted.rpo_blocks[2].instructions.front(), "(set (reg:SI 8 t0) (const_int 1))");
  EXPECT_NE(lifted.rpo_blocks[0].instructions.back().find("REG_DEAD (reg:SI 8 t0)"),
            std::string::npos)
      << lifted.rpo_blocks[0].instructions.back();

  const auto replayed = hooks.ExecuteSubfunctionBoundary(
      rom_nom_nom::gcc_harness::SubfunctionId::kFillEagerDelaySlots, lifted, {}, 2, flags);
  const RightInverseResult snap_res = verifier.VerifySubfunctionBoundaryRightInverse(replayed);
  EXPECT_TRUE(snap_res.matches) << snap_res.diff_detail;
  const RightInverseResult direct_res =
      verifier.VerifyFillEagerDelaySlotsRightInverse(replayed.post_state);
  EXPECT_TRUE(direct_res.matches) << direct_res.diff_detail;
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     RelocatesEagerStolenFallthroughSlotPastOppositeLiveInsnForSched1) {
  // Mirrors `reorg.c:3258-3460` (`fill_slots_from_thread`, `ANNUL_IFTRUE == (nil)` in
  // `mips.md:125-128`): `B0` branches to `B2` (where `$5` / `a1` is live) and falls through
  // to `B1`. `reorg.c` skipped `(set a1 (plus a1 25))` because `a1` is live at `B2`, and
  // stole `(set v0 -67174400)` into `B0`'s delay slot. Under `-O2` (`RunsSched1`), restoring
  // `(set v0 -67174400)` at index 0 of `B1` is NOT `sched1`-achievable (single-set `v0` gets
  // `birthing_insn_p` priority boost over multi-set `a1`), so `InvertFillEagerDelaySlots` must
  // place it after `(set a1 (plus a1 25))`; under `-O1` (`!RunsSched1`), index 0 is preserved.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (reg:SI 5 a1) (const_int 10))",
                    "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))",
                    "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 2 v0) "
                    "(const_int 0)) (label_ref L0) (pc)))) "
                    "(insn (set (reg:SI 2 v0) (const_int -67174400)))])",
                },
                {2, 1}),
      MakeBlock(1, false,
                {
                    "(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int 25)))",
                    "(set (reg:SI 2 v0) (ior:SI (reg:SI 2 v0) (const_int 65535))) "
                    "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                    "(set (reg:SI 2 v0) (and:SI (reg:SI 3 v1) (reg:SI 2 v0))) "
                    "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))",
                    "(set (mem:SI (reg:SI 6 a2)) (reg:SI 2 v0)) "
                    "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                },
                {2}),
      MakeBlock(2, true,
                {
                    "(set (reg/i:SI 2 v0) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };

  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  std::vector<ChoicePoint> o2_choices;
  const RtlControlFlowGraph base_o2 =
      InvertFillEagerDelaySlotsWithChoices(cfg, o2_prof, {}, 0, &o2_choices);
  ASSERT_EQ(o2_choices.size(), 1u);
  ASSERT_GE(o2_choices[0].num_alternatives, 2u);
  bool found_relocated = false;
  RtlControlFlowGraph relocated_o2;
  for (size_t alt = 0; alt < o2_choices[0].num_alternatives; ++alt) {
    StageAssignments asgn;
    asgn[o2_choices[0].choice_id] = alt;
    const RtlControlFlowGraph cand =
        InvertFillEagerDelaySlotsWithChoices(cfg, o2_prof, asgn, 0, nullptr);
    if (cand.rpo_blocks.size() == 3u && cand.rpo_blocks[1].instructions.size() >= 2u &&
        cand.rpo_blocks[1].instructions[0] ==
            "(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int 25)))" &&
        cand.rpo_blocks[1].instructions[1] == "(set (reg:SI 2 v0) (const_int -67174400))") {
      found_relocated = true;
      relocated_o2 = cand;
      break;
    }
  }
  EXPECT_TRUE(found_relocated) << base_o2.FormatSummary();

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(o2_prof);
  ProductionFillEagerDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res = verifier.VerifyFillEagerDelaySlotsRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                           << base_o2.FormatSummary() << "\nactual:\n"
                           << res.actual_summary;

  // Positive `-O1` check: under `-O1` (`RunsDbrSchedule() && !RunsSched1 && !RunsSched2`),
  // legal eager delay-slot relocation choices are also emitted while preserving index 0
  // on the default path (`reorg.c:3258-3460`).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};
  std::vector<ChoicePoint> o1_choices;
  const RtlControlFlowGraph lifted_o1 =
      InvertFillEagerDelaySlotsWithChoices(cfg, o1_prof, {}, 0, &o1_choices);
  EXPECT_FALSE(o1_choices.empty());
  ASSERT_EQ(lifted_o1.rpo_blocks.size(), 3u);
  EXPECT_EQ(lifted_o1.rpo_blocks[1].instructions[0], "(set (reg:SI 2 v0) (const_int -67174400))");

  // Negative `-O0` check: without `reorg`, emits zero relocation choices.
  const CompilationProfile o0_prof{.optimize_level = 0,
                                   .c_flags = {"-O0", "-mips2", "-mcpu=r4000"}};
  std::vector<ChoicePoint> o0_choices;
  const RtlControlFlowGraph lifted_o0 =
      InvertFillEagerDelaySlotsWithChoices(cfg, o0_prof, {}, 0, &o0_choices);
  EXPECT_TRUE(o0_choices.empty());
  ASSERT_EQ(lifted_o0.rpo_blocks.size(), 3u);
  EXPECT_EQ(lifted_o0.rpo_blocks[1].instructions[0], "(set (reg:SI 2 v0) (const_int -67174400))");
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     RelocatesEagerStolenTargetSlotPastIneligibleLoadForSched2Only) {
  // Mirrors `reorg.c:3316-3460` (`fill_slots_from_thread`) + `sched.c:2779-3018`:
  // under `-O2 -fno-schedule-insns -G 0` (`!RunsSched1 && RunsSched2`), `B2`'s
  // symbolic load `(mem:SI (symbol_ref "g_val"))` has `length == 2` and is
  // skipped by `fill_slots_from_thread`, while `sched2` always issues the load
  // before `(set (reg:SI 5 a1) (const_int 7))`. `SelectSchedAchievableEagerStolenPositions`
  // must relocate `li $a1, 7` after the load for `kSched2` achievability even
  // when `sched1` is disabled (under both `-G 0` and `-G 8`), while leaving it
  // at index 0 under `-O1` or ahead of an eligible `R`-constraint store.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (reg:SI 4 a0) (mem:SI (symbol_ref:SI (\"g_cond\"))))",
                    "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 4 a0) "
                    "(const_int 0)) (label_ref L0) (pc)))) "
                    "(insn/s (set (reg:SI 5 a1) (const_int 7)))])",
                },
                {2, 1}),
      MakeBlock(1, false,
                {
                    "(set (reg/i:SI 2 v0) (const_int 0))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
      MakeBlock(2, true,
                {
                    "(set (reg:SI 2 v0) (mem:SI (symbol_ref:SI (\"g_val\"))))",
                    "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
                    "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };

  const CompilationProfile sched2_only_g0{
      .optimize_level = 2,
      .c_flags = {"-O2", "-fno-schedule-insns", "-G", "0", "-mips2", "-mcpu=r4000"}};
  const RtlControlFlowGraph lifted_s2 = InvertFillEagerDelaySlots(cfg, sched2_only_g0);
  ASSERT_EQ(lifted_s2.rpo_blocks.size(), 3u);
  ASSERT_GE(lifted_s2.rpo_blocks[2].instructions.size(), 2u);
  EXPECT_EQ(lifted_s2.rpo_blocks[2].instructions[0],
            "(set (reg:SI 2 v0) (mem:SI (symbol_ref:SI (\"g_val\"))))");
  EXPECT_EQ(lifted_s2.rpo_blocks[2].instructions[1], "(set (reg:SI 5 a1) (const_int 7))");

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(sched2_only_g0);
  ProductionFillEagerDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res = verifier.VerifyFillEagerDelaySlotsRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                           << lifted_s2.FormatSummary() << "\nactual:\n"
                           << res.actual_summary;

  // Negative check 1: under `-O1` (`!RunsSched1 && !RunsSched2`), stays at index 0.
  const CompilationProfile o1_g0{.optimize_level = 1,
                                 .c_flags = {"-O1", "-G", "0", "-mips2", "-mcpu=r4000"}};
  const RtlControlFlowGraph lifted_o1 = InvertFillEagerDelaySlots(cfg, o1_g0);
  ASSERT_EQ(lifted_o1.rpo_blocks.size(), 3u);
  EXPECT_EQ(lifted_o1.rpo_blocks[2].instructions[0], "(set (reg:SI 5 a1) (const_int 7))");

  // Positive check 2: under `-G 8`, loads STILL have `dslot == "yes"`
  // (`config/mips/mips.md:79-82`), so `fill_slots_from_thread` skips the load
  // and `li $a1, 7` is still relocated past it.
  const CompilationProfile sched2_only_g8{
      .optimize_level = 2,
      .c_flags = {"-O2", "-fno-schedule-insns", "-G", "8", "-mips2", "-mcpu=r4000"}};
  const RtlControlFlowGraph lifted_g8 = InvertFillEagerDelaySlots(cfg, sched2_only_g8);
  ASSERT_EQ(lifted_g8.rpo_blocks.size(), 3u);
  EXPECT_EQ(lifted_g8.rpo_blocks[2].instructions[0],
            "(set (reg:SI 2 v0) (mem:SI (symbol_ref:SI (\"g_val\"))))");
  EXPECT_EQ(lifted_g8.rpo_blocks[2].instructions[1], "(set (reg:SI 5 a1) (const_int 7))");

  // Negative check 2: if the leading instruction in `B2` is a `dslot == "no" &&
  // length == 1` register-indirect store (`R` constraint, `mips.c:541-542`,
  // `mips.md:3291-3300`), `-mips2` `fill_slots_from_thread` (`reorg.c:3389-3411`)
  // could have placed it in an annulled branch-likely slot rather than skipping
  // it, so `li $a1, 7` stays at index 0.
  RtlControlFlowGraph eligible_lead_cfg = cfg;
  eligible_lead_cfg.rpo_blocks[2].instructions[0] = "(set (mem:SI (reg:SI 6 a2)) (reg:SI 2 v0))";
  eligible_lead_cfg.rpo_blocks[2].SyncRtlInsnsFromInstructions();
  const RtlControlFlowGraph lifted_elig =
      InvertFillEagerDelaySlots(eligible_lead_cfg, sched2_only_g0);
  ASSERT_EQ(lifted_elig.rpo_blocks.size(), 3u);
  EXPECT_EQ(lifted_elig.rpo_blocks[2].instructions[0], "(set (reg:SI 5 a1) (const_int 7))");
}

TEST(InvertFillEagerDelaySlotsTest, RestoreCombineDeadUseForUnfilledEagerBranchClearsStaleRegDead) {
  // Mirrors `combine.c:10831-10846` + `reorg.c:2415-2430, 2613-2654, 3375-3377`:
  // an unfilled conditional branch `B1 -> (target=B3, fall=B2)` whose fallthrough
  // starts with `(set (reg:SI 3 v1) (const_int 1))` can only remain unfilled if
  // `(use (reg:SI 3 v1)) (REG_DEAD v1)` precedes `li $v1, 1` and a def-free path
  // from `B3` back to `B2` propagates `$v1` live at `B3` entry; any stale
  // `(REG_DEAD (reg:SI 3 v1))` on `B2`'s `slt` must also be stripped so
  // `mark_target_live_regs` does not kill `$v1` at `B3`'s `CODE_LABEL`.
  auto make_loop_cfg = [&](bool target_kills_v1) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    std::vector<std::string> b3_insns;
    if (target_kills_v1) {
      b3_insns.push_back("(set (reg:SI 3 v1) (const_int 9))");
    }
    b3_insns.push_back("(set (reg:SI 7 a3) (plus:SI (reg:SI 7 a3) (const_int 1)))");
    b3_insns.push_back(
        "(set (pc) (if_then_else (ne:SI (reg:SI 7 a3) (const_int 0)) (label_ref L0) (pc)))");
    cfg.rpo_blocks = {
        MakeBlock(0, true,
                  {
                      "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
                      "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                      "(label_ref L1) (pc)))",
                  },
                  {2, 1}),
        MakeBlock(1, false,
                  {
                      "(set (reg:SI 3 v1) (const_int 1))",
                      "(set (reg:SI 2 v0) (lt:SI (reg:SI 3 v1) (reg:SI 6 a2))) "
                      "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                      "(set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) "
                      "(label_ref L0) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                  },
                  {0, 2}),
        MakeBlock(2, true, std::move(b3_insns), {0, 3}),
        MakeBlock(
            3, false,
            {
                "(set (reg/i:SI 2 v0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(use (reg/i:SI 2 v0))",
                "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
            },
            {}),
    };
    return cfg;
  };

  const CompilationProfile mips1_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-mcpu=r3000"}};

  // Positive: def-free path `B2 -> B0 -> B1` allows `(use (reg:SI 3 v1))` to
  // propagate `$v1` live at `B2` entry and strips stale `REG_DEAD v1` from `slt`.
  const RtlControlFlowGraph pos_cfg = make_loop_cfg(/*target_kills_v1=*/false);
  const RtlControlFlowGraph lifted_pos = InvertFillEagerDelaySlots(pos_cfg, mips1_o2);
  ASSERT_EQ(lifted_pos.rpo_blocks.size(), 4u);
  ASSERT_GE(lifted_pos.rpo_blocks[1].instructions.size(), 4u) << lifted_pos.FormatSummary();
  EXPECT_EQ(lifted_pos.rpo_blocks[1].instructions[0],
            "(use (reg:SI 3 v1)) (expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
  EXPECT_EQ(lifted_pos.rpo_blocks[1].instructions[2].find("REG_DEAD (reg:SI 3 v1)"),
            std::string::npos)
      << lifted_pos.FormatSummary();
  ASSERT_TRUE(lifted_pos.sideband.basic_block_live_at_start.contains(2));
  EXPECT_TRUE(lifted_pos.sideband.basic_block_live_at_start.at(2).contains(3));

  // Negative: when target block `B2` kills `$v1`, no def-free path reaches `B1`,
  // so no `(use (reg:SI 3 v1))` is inserted and `slt` retains `(REG_DEAD v1)`.
  const RtlControlFlowGraph neg_cfg = make_loop_cfg(/*target_kills_v1=*/true);
  const RtlControlFlowGraph lifted_neg = InvertFillEagerDelaySlots(neg_cfg, mips1_o2);
  ASSERT_EQ(lifted_neg.rpo_blocks.size(), 4u);
  EXPECT_EQ(lifted_neg.rpo_blocks[1].instructions[0], "(set (reg:SI 3 v1) (const_int 1))");
  EXPECT_NE(lifted_neg.rpo_blocks[1].instructions[1].find("REG_DEAD (reg:SI 3 v1)"),
            std::string::npos)
      << lifted_neg.FormatSummary();
}

TEST(InvertFillEagerDelaySlotsTest,
     UnpacksReturnSequenceCompensatingEagerBranchDelaySlotRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  const std::vector<std::string> mips1_reorder_flags = {"-O2", "-mips1", "-funsigned-char",
                                                        "-Wa,-O2"};
  const CompilationProfile mips1_reorder_profile{.optimize_level = 2,
                                                 .c_flags = mips1_reorder_flags};
  hooks.ApplyCompilationProfile(mips1_reorder_profile);
  ProductionFillEagerDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  UnconsumedReturnCompProvider unconsumed_provider;
  RightInverseVerifier unconsumed_verifier(&ctx, &hooks, &unconsumed_provider);

  // 1. Constant-immediate opposite arithmetic (`+3` in non-annulled backward
  //    loop branch delay slot compensated by `-3` packed into the fallthrough
  //    return `SEQUENCE` under `-O2 -mips1 -Wa,-O2`): `InvertFillEagerDelaySlots`
  //    unpacks `-3` ahead of `(use (reg/i:SI 2 v0))`, consumes `-3`, restores
  //    `NOTE_INSN_LOOP_BEG` ahead of loop label `B1` and `+3` at loop header
  //    `B1`, merges `(return)` back onto `B2` with no stray label, and passes
  //    `VerifySuffixRightInverse`.
  {
    RtlControlFlowGraph const_comp_cfg;
    const_comp_cfg.pass = RtlPassKind::kDbr;
    const_comp_cfg.rpo_blocks.resize(3);
    const_comp_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (const_int 0))");
    const_comp_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 3)))");
    const_comp_cfg.rpo_blocks[0].successors = {1};
    const_comp_cfg.rpo_blocks[1].has_label = true;
    const_comp_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 4 a0) (minus:SI (reg:SI 4 a0) (reg:SI 2 v0)))");
    const_comp_cfg.rpo_blocks[1].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (gt:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L0) (pc)))) "
        "(insn/s (set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 3))))])");
    const_comp_cfg.rpo_blocks[1].successors = {1, 2};
    const_comp_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    const_comp_cfg.rpo_blocks[2].AddPatternOnly(
        "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
        "(insn (set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int -3))))])");

    const RtlControlFlowGraph lifted =
        InvertFillEagerDelaySlots(const_comp_cfg, mips1_reorder_profile);
    ASSERT_EQ(lifted.rpo_blocks.size(), 3u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[0].instructions, (std::vector<std::string>{
                                                     "(set (reg:SI 2 v0) (const_int 0))",
                                                     "(note NOTE_INSN_LOOP_BEG)",
                                                 }));
    ASSERT_GE(lifted.rpo_blocks[1].instructions.size(), 3u);
    EXPECT_EQ(lifted.rpo_blocks[1].instructions[0],
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 3)))");
    EXPECT_EQ(lifted.rpo_blocks[1].instructions[1],
              "(set (reg:SI 4 a0) (minus:SI (reg:SI 4 a0) (reg:SI 2 v0)))");
    EXPECT_FALSE(lifted.rpo_blocks[2].has_label);
    EXPECT_EQ(lifted.rpo_blocks[2].instructions, (std::vector<std::string>{
                                                     "(note NOTE_INSN_LOOP_END)",
                                                     "(use (reg/i:SI 2 v0))",
                                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                                 }));
    EXPECT_TRUE(lifted.rpo_blocks[2].successors.empty());

    ctx.MaterializeFromCfg(const_comp_cfg);
    Stage0FunctionInput const_stage0;
    const_stage0.machine_words = hooks.RunGasMdAssemble(hooks.RunFinal());
    const_stage0.profile = mips1_reorder_profile;
    ASSERT_FALSE(const_stage0.machine_words.empty());

    const RightInverseResult res =
        verifier.VerifySuffixRightInverse(RtlPassKind::kJump2, const_stage0);
    EXPECT_TRUE(res.matches) << res.diff_detail;
    EXPECT_FALSE(
        unconsumed_verifier.VerifySuffixRightInverse(RtlPassKind::kJump2, const_stage0).matches);
  }

  // 2. Register-operand opposite arithmetic (`plus:SI` in the backward loop
  //    branch delay slot vs `minus:SI` in the fallthrough return `SEQUENCE`,
  //    verified on both synthetic RTL with differing RHS register flags and a
  //    real `cc1` + GAS `-O2 -mips1 -Wa,-O2` compilation of `DoWhileSum`).
  {
    RtlControlFlowGraph reg_comp_cfg;
    reg_comp_cfg.pass = RtlPassKind::kDbr;
    reg_comp_cfg.rpo_blocks.resize(3);
    reg_comp_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (const_int 0))");
    reg_comp_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg/v:SI 5 a1)))");
    reg_comp_cfg.rpo_blocks[0].successors = {1};
    reg_comp_cfg.rpo_blocks[1].has_label = true;
    reg_comp_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 4 a0) (minus:SI (reg:SI 4 a0) (reg:SI 2 v0)))");
    reg_comp_cfg.rpo_blocks[1].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (gt:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L0) (pc)))) "
        "(insn/s (set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg/v:SI 5 a1))))])");
    reg_comp_cfg.rpo_blocks[1].successors = {1, 2};
    reg_comp_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    reg_comp_cfg.rpo_blocks[2].AddPatternOnly(
        "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
        "(insn (set (reg:SI 2 v0) (minus:SI (reg:SI 2 v0) (reg:SI 5 a1))))])");

    const RtlControlFlowGraph lifted =
        InvertFillEagerDelaySlots(reg_comp_cfg, mips1_reorder_profile);
    ASSERT_EQ(lifted.rpo_blocks.size(), 3u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[0].instructions, (std::vector<std::string>{
                                                     "(set (reg:SI 2 v0) (const_int 0))",
                                                     "(note NOTE_INSN_LOOP_BEG)",
                                                 }));
    EXPECT_EQ(lifted.rpo_blocks[1].instructions[0],
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg/v:SI 5 a1)))");
    EXPECT_EQ(lifted.rpo_blocks[1].instructions[1],
              "(set (reg:SI 4 a0) (minus:SI (reg:SI 4 a0) (reg:SI 2 v0)))");
    EXPECT_FALSE(lifted.rpo_blocks[2].has_label);
    EXPECT_EQ(lifted.rpo_blocks[2].instructions, (std::vector<std::string>{
                                                     "(note NOTE_INSN_LOOP_END)",
                                                     "(use (reg/i:SI 2 v0))",
                                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                                 }));
    EXPECT_TRUE(lifted.rpo_blocks[2].successors.empty());

    const auto sum_trace = hooks.TraceForwardCompilation(
        "int DoWhileSum(int n) {\n"
        "  int sum = 0;\n"
        "  do {\n"
        "    sum += n;\n"
        "    n--;\n"
        "  } while (n > 0);\n"
        "  return sum;\n"
        "}\n",
        "DoWhileSum", mips1_reorder_flags, "do_while_sum_return_eager_comp");
    const RtlControlFlowGraph stage0_dbr = InvertFinalAndGasFunction(sum_trace.stage0_input);
    ASSERT_FALSE(stage0_dbr.rpo_blocks.empty());
    const RtlControlFlowGraph sum_lifted =
        InvertFillEagerDelaySlots(stage0_dbr, mips1_reorder_profile);
    EXPECT_EQ(sum_lifted.rpo_blocks.size(), stage0_dbr.rpo_blocks.size())
        << sum_lifted.FormatSummary();
    EXPECT_EQ(sum_lifted.rpo_blocks.back().instructions.back(),
              "(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const RightInverseResult res =
        verifier.VerifySuffixRightInverse(RtlPassKind::kJump2, sum_trace.stage0_input);
    EXPECT_TRUE(res.matches) << res.diff_detail;
    EXPECT_FALSE(
        unconsumed_verifier.VerifySuffixRightInverse(RtlPassKind::kJump2, sum_trace.stage0_input)
            .matches);
  }

  // 3. Guard check: when the preceding branch is annulled (`jump_insn/u`) or
  //    the return delay slot is non-opposite arithmetic (`+1` and `+1`), the
  //    return `SEQUENCE` is NOT unpacked into an extra block.
  {
    const CompilationProfile o2_profile{.optimize_level = 2};
    hooks.ApplyCompilationProfile(o2_profile);
    RtlControlFlowGraph same_sign_cfg;
    same_sign_cfg.pass = RtlPassKind::kDbr;
    same_sign_cfg.rpo_blocks.resize(2);
    same_sign_cfg.rpo_blocks[0].has_label = true;
    same_sign_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))");
    same_sign_cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L0) (pc)))) "
        "(insn (set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (const_int 1))))])");
    same_sign_cfg.rpo_blocks[0].successors = {0, 1};
    same_sign_cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
    same_sign_cfg.rpo_blocks[1].AddPatternOnly(
        "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
        "(insn (set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (const_int 1))))])");

    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(same_sign_cfg, o2_profile);
    ASSERT_EQ(lifted.rpo_blocks.size(), 2u);
    EXPECT_EQ(lifted.rpo_blocks[1].instructions.back(),
              same_sign_cfg.rpo_blocks[1].instructions.back());

    RtlControlFlowGraph annulled_cfg = same_sign_cfg;
    annulled_cfg.rpo_blocks[0].instructions.back() =
        "(sequence [(jump_insn/u (set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L0) (pc)))) "
        "(insn/s (set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (const_int 1))))])";
    annulled_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    annulled_cfg.rpo_blocks[1].instructions.back() =
        "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
        "(insn (set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (const_int -1))))])";
    annulled_cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    const RtlControlFlowGraph lifted_annulled = InvertFillEagerDelaySlots(annulled_cfg, o2_profile);
    ASSERT_EQ(lifted_annulled.rpo_blocks.size(), 2u);
    EXPECT_EQ(lifted_annulled.rpo_blocks[1].instructions.back(),
              annulled_cfg.rpo_blocks[1].instructions.back());
  }
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     RelocatesEagerStolenSlotAcrossCrossJumpedTailButNotCondDiamondMerge) {
  // Mirrors `jump.c:1978, 2371` (`find_cross_jump`, `Pass02`) + backward
  // `sched.c` load-delay scheduling: `B2` contains only `lw $v0, ($a0)`
  // (`dslot == "yes"`, skipped by `fill_slots_from_thread`). In `B2` alone,
  // `[li $a1, 7 ; lw $v0, ($a0)]` has no load consumer so it is achievable in
  // both `sched1` and `sched2`. When `B2` falls through to a labeled shared
  // tail `B3` (`v0 += 1 ; v0 += a1 ; use v0 ; return`) targeted by an
  // unconditional jump from `B1` (bare or `SEQUENCE`-wrapped), `B2 + B3`
  // exposes the load-use stall `lw $v0 -> v0 += 1`, forcing `li $a1, 7` to
  // relocate after `lw $v0, ($a0)`. When `B3` is instead reached by a
  // conditional branch from `B1` (normal diamond merge), `B2` must NOT be
  // extended across `B3`.
  const CompilationProfile o2_g0{.optimize_level = 2,
                                 .c_flags = {"-O2", "-G", "0", "-mips2", "-mcpu=r4000"}};
  const std::string slot_insn = "(set (reg:SI 5 a1) (const_int 7))";
  const std::string load_v0 = "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))";

  auto make_cfg = [&load_v0](int b1_kind) {
    // b1_kind: 0 = bare uncond jump to B3, 1 = SEQUENCE-wrapped uncond jump to B3,
    //          2 = conditional branch to B3 (diamond merge with B4).
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock b0 =
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 6 a2) (mem:SI (symbol_ref:SI (\"g_cond\"))))",
                      "(sequence [(jump_insn/u (set (pc) (if_then_else (ne:SI (reg:SI 6 a2) "
                      "(const_int 0)) (label_ref L2) (pc)))) "
                      "(insn/s (set (reg:SI 5 a1) (const_int 7)))])",
                  },
                  {2, 1});
    RtlBasicBlock b1;
    if (b1_kind == 0) {
      b1 = MakeBlock(1, false,
                     {
                         "(set (reg:SI 5 a1) (const_int 0))",
                         "(set (reg:SI 2 v0) (const_int 2))",
                         "(set (pc) (label_ref L3))",
                     },
                     {3});
    } else if (b1_kind == 1) {
      b1 = MakeBlock(1, false,
                     {
                         "(set (reg:SI 5 a1) (const_int 0))",
                         "(sequence [(jump_insn (set (pc) (label_ref L3))) "
                         "(insn (set (reg:SI 2 v0) (const_int 2)))])",
                     },
                     {3});
    } else {
      b1 = MakeBlock(1, false,
                     {
                         "(set (reg:SI 5 a1) (const_int 0))",
                         "(set (reg:SI 2 v0) (const_int 2))",
                         "(set (pc) (if_then_else (ne:SI (reg:SI 6 a2) (const_int 0)) "
                         "(label_ref L3) (pc)))",
                     },
                     {3, 4});
    }
    RtlBasicBlock b2 = MakeBlock(2, true, {load_v0}, {3});
    RtlBasicBlock b3 =
        MakeBlock(3, true,
                  {
                      "(set (reg:SI 8 t0) (plus:SI (reg:SI 2 v0) (const_int 1))) "
                      "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                      "(set (reg:SI 2 v0) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
                      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
                      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {});
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    if (b1_kind == 2) {
      cfg.rpo_blocks.push_back(MakeBlock(4, false,
                                         {
                                             "(set (reg/i:SI 2 v0) (const_int 0))",
                                             "(use (reg/i:SI 2 v0))",
                                             "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                         },
                                         {}));
    }
    return cfg;
  };

  // Positive 1 & 2: Stage 1 exposes `li $a1, 7` after `lw $v0, ($a0)` as a
  // factored `ChoicePoint` on `B2`, and after Stage 2 un-cross-jumps `B2 + B3`
  // (for both bare and `SEQUENCE`-wrapped unconditional-jump predecessors),
  // Stage 3's `kSched2` replay conflict backtracks Stage 1 to relocate
  // `li $a1, 7` after `lw $v0, ($a0)`.
  const PipelineSolver solver = MakeStages0To6PipelineSolver(o2_g0, RtlPassKind::kGreg);
  for (int b1_kind : {0, 1}) {
    const RtlControlFlowGraph in_cfg = make_cfg(b1_kind);
    std::vector<ChoicePoint> choices;
    (void)InvertFillEagerDelaySlotsWithChoices(in_cfg, o2_g0, {}, 0, &choices);
    ASSERT_EQ(choices.size(), 1u);
    ASSERT_GE(choices[0].num_alternatives, 2u);

    const PipelineSearchResult solved = solver.SolveFromCfg(in_cfg);
    ASSERT_TRUE(solved.ok) << solved.last_conflict.reason;
    EXPECT_GT(solved.stats.backtracks, 0u);
    const RtlControlFlowGraph& lifted = solved.stage_cfgs.at(PipelineStage::kStage1DbrSchedule);
    ASSERT_EQ(lifted.rpo_blocks.size(), 4u) << lifted.FormatSummary();
    ASSERT_EQ(lifted.rpo_blocks[2].instructions.size(), 2u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[2].instructions[0], load_v0) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[2].instructions[1], slot_insn) << lifted.FormatSummary();
  }

  // Negative: conditional-branch diamond merge (`b1_kind == 2`) does not
  // un-cross-jump `B2 + B3`, so Stage 3 succeeds with zero backtracks and
  // keeps `li $a1, 7` at index 0 of `B2`.
  const PipelineSearchResult solved_diamond = solver.SolveFromCfg(make_cfg(2));
  ASSERT_TRUE(solved_diamond.ok) << solved_diamond.last_conflict.reason;
  EXPECT_EQ(solved_diamond.stats.backtracks, 0u);
  const RtlControlFlowGraph& lifted_diamond =
      solved_diamond.stage_cfgs.at(PipelineStage::kStage1DbrSchedule);
  ASSERT_EQ(lifted_diamond.rpo_blocks.size(), 5u) << lifted_diamond.FormatSummary();
  ASSERT_EQ(lifted_diamond.rpo_blocks[2].instructions.size(), 2u) << lifted_diamond.FormatSummary();
  EXPECT_EQ(lifted_diamond.rpo_blocks[2].instructions[0], slot_insn)
      << lifted_diamond.FormatSummary();
  EXPECT_EQ(lifted_diamond.rpo_blocks[2].instructions[1], load_v0)
      << lifted_diamond.FormatSummary();
}

TEST(InvertFillEagerDelaySlotsUnitTest, DoesNotStealFromEndJumpWhenBranchHasCompetingSimpleCand) {
  // Mirrors `reorg.c:4330-4332`: when `B0` already contains a competing
  // `fill_simple_delay_slots` candidate before a non-`in_struct` conditional
  // `SEQUENCE` followed by a bare `B1: j L1`, `B0` could never have reached
  // `fill_eager_delay_slots` unfilled, so `slot` must stay in `B0`. Without a
  // competing candidate, `slot` moves into `B1`'s `j L1` delay slot.
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto make_cfg = [](bool has_competing_cand) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    std::vector<std::string> b0_insns = {
        "(set (reg:SI 8 t0) (and:SI (reg:SI 29 sp) (const_int 16)))",
    };
    if (has_competing_cand) {
      b0_insns.push_back("(set (reg:SI 10 t2) (const_int 24))");
    }
    b0_insns.push_back(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 8 t0) (const_int 0)) "
        "(label_ref L0) (pc)))) (insn (set (reg:SI 9 t1) (ashift:SI (reg:SI 10 t2) "
        "(const_int 3))))])");
    cfg.rpo_blocks = {
        MakeBlock(0, false, std::move(b0_insns), {2, 1}),
        MakeBlock(1, false, {"(set (pc) (label_ref L1))"}, {3}),
        MakeBlock(2, true, {"(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 7)))"}, {3}),
        MakeBlock(3, true,
                  {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    return cfg;
  };

  const RtlControlFlowGraph pos =
      InvertFillEagerDelaySlots(make_cfg(/*has_competing_cand=*/true), o2_mips2);
  EXPECT_NE(pos.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
      << pos.FormatSummary();
  EXPECT_EQ(pos.rpo_blocks[1].instructions.back(), "(set (pc) (label_ref L1))")
      << pos.FormatSummary();

  const RtlControlFlowGraph neg =
      InvertFillEagerDelaySlots(make_cfg(/*has_competing_cand=*/false), o2_mips2);
  EXPECT_EQ(neg.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
      << neg.FormatSummary();
  EXPECT_NE(neg.rpo_blocks[1].instructions.back().find("(sequence"), std::string::npos)
      << neg.FormatSummary();
}

TEST(InvertFillEagerDelaySlotsUnitTest, RejoinsSingleInsnUseBridgeBlockWithFollowingReturn) {
  // Mirrors `reorg.c:3607-3616`: a 1-instruction `(use (reg/i:DF 32 $f0))`
  // bridge block split ahead of `(return)` by `get_label_before` re-merges
  // with `(return)` and redirects incoming edges cleanly.
  const CompilationProfile o1_mips2{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (reg/v:DF 32 $f0) (const_double:DF (cc0) 0 0))",
                    "(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) (label_ref L1) "
                    "(pc)))",
                },
                {3, 1}),
      MakeBlock(1, false, {"(set (reg/v:DF 32 $f0) (reg:DF 44 $f12))"}, {2}),
      MakeBlock(2, true, {"(use (reg/i:DF 32 $f0))"}, {3}),
      MakeBlock(3, true, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
  };

  const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(cfg, o1_mips2);
  ASSERT_EQ(lifted.rpo_blocks.size(), 3u) << lifted.FormatSummary();
  ASSERT_EQ(lifted.rpo_blocks[2].instructions.size(), 2u) << lifted.FormatSummary();
  EXPECT_EQ(lifted.rpo_blocks[2].instructions[0], "(use (reg/i:DF 32 $f0))");
  EXPECT_EQ(lifted.rpo_blocks[2].instructions[1], "(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  EXPECT_EQ(lifted.rpo_blocks[0].successors, std::vector<size_t>({2, 1}));
  EXPECT_EQ(lifted.rpo_blocks[1].successors, std::vector<size_t>({2}));
}

TEST(InvertFillEagerDelaySlotsUnitTest, RejectsMemStoreFallthroughEndJumpSteal) {
  // Mirrors `reorg.c:1746-1750, 2463-2464, 4257`: `other_needed->memory == 1`
  // prevents a non-annulled conditional branch from stealing a `MEM` store
  // from a bare fallthrough unconditional jump.
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
                    "(const_int 0)) (label_ref L0) (pc)))) (insn (set (mem:SI (reg:SI 5 a1)) "
                    "(reg:SI 6 a2)))])",
                },
                {2, 1}),
      MakeBlock(1, false, {"(set (pc) (label_ref L1))"}, {3}),
      MakeBlock(2, true, {"(set (reg/i:SI 2 v0) (const_int 1))"}, {3}),
      MakeBlock(3, true, {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
  };

  const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(cfg, o2_mips2);
  EXPECT_NE(lifted.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
      << lifted.FormatSummary();
  EXPECT_EQ(lifted.rpo_blocks[1].instructions.back(), "(set (pc) (label_ref L1))")
      << lifted.FormatSummary();
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     BarrierFreeLinearTargetScanBlocksFallthroughStealPositiveAndNegative) {
  // Mirrors `reorg.c:2192-2225` (`find_basic_block`), `2349-2376`
  // (`update_live_status`), `2556-2748` (`mark_target_live_regs`), and `3376`
  // (`fill_slots_from_thread`): when `B0` has an annulled `beql` and `B1` has
  // `blez` + delay slot `(set (reg:SI 6 a2) (const_int 0))` jumping to `B4`,
  // - Positive (no `BARRIER` between `B2` and `B4`, and `B3` is a loop carrying
  //   `$6` without `REG_DEAD`): `mark_target_live_regs(B4)` walks linearly from
  //   `B0` through `B2` and `B3`, leaving `$6` live at `B4`, so `reorg` could
  //   not have stolen `move $6, $0` from `B2` -> keep `(sequence ...)` in `B1`.
  // - Negative (with a trailing `BARRIER` on `B3` before `B4`): `find_basic_block`
  //   stops at `B3`'s barrier and reads `basic_block_live_at_start[B4]` where
  //   `$6` is dead, allowing `own_ft_dead_on_target_steal` to return `move $6, $0`
  //   to `B2`.
  const CompilationProfile o1_mips2{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  auto make_cfg = [](bool barrier_before_target) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock b3 = MakeBlock(
        3, true,
        {
            "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))",
            "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 4)))",
            "(set (mem:SI (reg:SI 6 a2)) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
            "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 1)))",
            "(set (reg:SI 2 v0) (lt:SI (reg:SI 3 v1) (reg:SI 5 a1)))",
            "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) "
            "(label_ref L3) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))) "
            "(insn (set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int 4))))])",
        },
        {3, 4});
    if (barrier_before_target) {
      b3.instructions.push_back("(set (pc) (label_ref L4))");
      b3.has_trailing_barrier = true;
    }
    cfg.rpo_blocks = {
        MakeBlock(
            0, false,
            {
                "(set (reg:SI 2 v0) (lt:SI (reg:SI 5 a1) (const_int 100)))",
                "(sequence [(jump_insn/u/s (set (pc) (if_then_else (eq:SI (reg:SI 2 v0) "
                "(const_int 0)) (label_ref L1) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))) "
                "(insn (set (reg:SI 5 a1) (const_int 100)))])",
            },
            {1, 1}),
        MakeBlock(
            1, true,
            {
                "(sequence [(jump_insn (set (pc) (if_then_else (le:SI (reg:SI 5 a1) (const_int 0)) "
                "(label_ref L4) (pc)))) (insn (set (reg:SI 6 a2) (const_int 0)))])",
            },
            {4, 2}),
        MakeBlock(2, false,
                  {
                      "(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (reg:SI 29 sp)))",
                      "(set (reg:SI 3 v1) (const_int 0))",
                  },
                  {3}),
        std::move(b3),
        MakeBlock(4, true,
                  {
                      "(set (reg/i:SI 2 v0) (mem:SI (reg:SI 29 sp)))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    return cfg;
  };

  // Positive: barrier-free loop keeps `$6` live in `mark_target_live_regs(B4)`,
  // so `move $6, $0` remains in `B1`'s delay slot (not stolen into `B2`).
  {
    const RtlControlFlowGraph lifted =
        InvertFillEagerDelaySlots(make_cfg(/*barrier_before_target=*/false), o1_mips2);
    EXPECT_NE(lifted.rpo_blocks[1].instructions.back().find("(sequence"), std::string::npos)
        << lifted.FormatSummary();
    ASSERT_FALSE(lifted.rpo_blocks[2].instructions.empty());
    EXPECT_EQ(lifted.rpo_blocks[2].instructions.front().find("(set (reg:SI 6 a2) (const_int 0))"),
              std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative: a `BARRIER` before `B4` terminates `find_basic_block` at `B4`,
  // where `$6` is dead, allowing `move $6, $0` to be unpacked back into `B2`.
  {
    const RtlControlFlowGraph lifted =
        InvertFillEagerDelaySlots(make_cfg(/*barrier_before_target=*/true), o1_mips2);
    EXPECT_EQ(lifted.rpo_blocks[1].instructions.back().find("(sequence"), std::string::npos)
        << lifted.FormatSummary();
    ASSERT_FALSE(lifted.rpo_blocks[2].instructions.empty());
    EXPECT_NE(lifted.rpo_blocks[2].instructions.front().find("(set (reg:SI 6 a2) (const_int 0))"),
              std::string::npos)
        << lifted.FormatSummary();
  }
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     RewrapsPass2FallthroughEndJumpStealWithInStructAndSplitsUseReturnTargetHop) {
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  // 1. `HasSimpleUncondTargetStealSequence` + `ShouldMarkRewrappedUncondJumpInStruct`
  //    (`reorg.c:1090, 1710-1765, 3633-3742, 4332`): when `B0`'s fallthrough `B1`
  //    is a bare 1-insn unconditional jump `j B3` whose solely-owned target `B3`
  //    starts with a `kJump`-eligible insn, unwinding `B0`'s fallthrough steal
  //    re-wraps `B1` with `insn/s` (`HasSimpleUncondTargetStealSequence == true`).
  //    Negative: when `B3` is also targeted by `B2` (not solely owned by `B1`),
  //    `B1` is re-wrapped without `in_struct` (`HasSimpleUncondTargetStealSequence == false`).
  auto make_pass2_ft_cfg = [](bool target_solely_owned) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))",
                      "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 8 t0) "
                      "(const_int 0)) (label_ref L0) (pc)))) "
                      "(insn (set (reg:SI 8 t0) (const_int 11)))])",
                  },
                  {2, 1}),
        MakeBlock(1, false, {"(set (pc) (label_ref L1))"}, {3}),
        MakeBlock(2, true,
                  {
                      "(set (reg/i:SI 2 v0) (const_int 3))",
                      target_solely_owned ? "(parallel[ (return) (use (reg:SI 31 ra)) ] )"
                                          : "(set (pc) (label_ref L1))",
                  },
                  target_solely_owned ? std::vector<size_t>{} : std::vector<size_t>{3}),
        MakeBlock(3, true,
                  {
                      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 2)))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    cfg.rpo_blocks[2].has_trailing_barrier = true;
    return cfg;
  };
  {
    const RtlControlFlowGraph pos_lifted =
        InvertFillEagerDelaySlots(make_pass2_ft_cfg(/*target_solely_owned=*/true), o2_mips2);
    EXPECT_TRUE(HasSimpleUncondTargetStealSequence(pos_lifted)) << pos_lifted.FormatSummary();
    const RtlControlFlowGraph neg_lifted =
        InvertFillEagerDelaySlots(make_pass2_ft_cfg(/*target_solely_owned=*/false), o2_mips2);
    EXPECT_FALSE(HasSimpleUncondTargetStealSequence(neg_lifted)) << neg_lifted.FormatSummary();
  }

  // 2. `InvertTargetStealCaseT3` (`reorg.c:1678, 3423-3427, 3594-3616, 3884-3899`):
  //    when `B0` (`insn/s`) and sibling `B1` (`SEQUENCE [j B3, ...]`) target
  //    `B3: [(use v0), (return)]` while `B2` falls through to `B3`, emitting
  //    `tramp_blk = [slot]` + `hop_blk = [j B3]` (2 extra blocks, 6 total)
  //    prevents `steal_delay_list_from_target` from skipping `(use v0)` and
  //    splitting `B3`. Negative: when `B3[1]` is a packed `(sequence [return, ...])`,
  //    a single trampoline block (5 total) is emitted instead.
  auto make_use_return_cfg = [](bool packed_return_seq) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 10 t2) (mem:SI (reg:SI 4 a0)))",
                      "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 10 t2) "
                      "(const_int 0)) (label_ref L0) (pc)))) "
                      "(insn/s (set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (const_int 7))) "
                      "(expr_list:REG_UNUSED (reg:SI 10 t2) (nil)))])",
                  },
                  {3, 1}),
        MakeBlock(1, false,
                  {
                      "(sequence [(jump_insn (set (pc) (label_ref L0))) "
                      "(insn (set (reg:SI 10 t2) (const_int 9)) "
                      "(expr_list:REG_UNUSED (reg:SI 10 t2) (nil)))])",
                  },
                  {3}),
        MakeBlock(2, true,
                  {
                      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 1)))",
                  },
                  {3}),
        MakeBlock(3, true,
                  {
                      "(use (reg/i:SI 2 v0))",
                      packed_return_seq
                          ? "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                            "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1))))])"
                          : "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    return cfg;
  };
  {
    const RtlControlFlowGraph pos_lifted =
        InvertFillEagerDelaySlots(make_use_return_cfg(/*packed_return_seq=*/false), o2_mips2);
    ASSERT_EQ(pos_lifted.rpo_blocks.size(), 6u) << pos_lifted.FormatSummary();
    EXPECT_FALSE(pos_lifted.rpo_blocks[4].has_trailing_barrier);
    EXPECT_TRUE(pos_lifted.rpo_blocks[5].has_label);
    EXPECT_TRUE(pos_lifted.rpo_blocks[5].has_trailing_barrier);
    EXPECT_EQ(pos_lifted.rpo_blocks[1].successors, std::vector<size_t>{5u});

    const RtlControlFlowGraph neg_lifted =
        InvertFillEagerDelaySlots(make_use_return_cfg(/*packed_return_seq=*/true), o2_mips2);
    EXPECT_EQ(neg_lifted.rpo_blocks.size(), 5u) << neg_lifted.FormatSummary();
  }
}

TEST(InvertFillEagerDelaySlotsTest,
     StripsSubregOppositeArithCompensationInFallthroughBlockPositiveAndNegative) {
  // Mirrors `reorg.c:3528-3586` (`fill_slots_from_thread`): opposite-arithmetic
  // compensation works on `(subreg:SI (reg/v:DI 22 s6) 1)` destinations just
  // like bare `REG` destinations. Positive: matching `minus:SI` compensation in
  // fallthrough block B2 is stripped. Negative: non-opposite `plus:SI` (or
  // mismatched word `0`) in B2 is NOT stripped.
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };
  auto make_cfg = [](const std::string& ft_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (subreg:SI (reg/v:DI 22 s6) 1) "
                      "(plus:SI (subreg:SI (reg/v:DI 22 s6) 1) (reg/v:SI 5 a1)))",
                  },
                  {1}),
        MakeBlock(1, true,
                  {
                      "(set (reg/v:SI 5 a1) (plus:SI (reg/v:SI 5 a1) (const_int 1)))",
                      "(set (reg/s:SI 2 v0) (lt:SI (reg/v:SI 5 a1) (reg/v:SI 30 $fp)))",
                      "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg/s:SI 2 v0) "
                      "(const_int 0)) (label_ref L0) (pc))) (expr_list:REG_DEAD (reg/s:SI 2 v0) "
                      "(nil))) "
                      "(insn/s (set (subreg:SI (reg/v:DI 22 s6) 1) "
                      "(plus:SI (subreg:SI (reg/v:DI 22 s6) 1) (reg/v:SI 5 a1))))])",
                  },
                  {1, 2}),
        MakeBlock(2, false,
                  {
                      ft_insn,
                      "(note NOTE_INSN_LOOP_END)",
                  },
                  {3}),
        MakeBlock(3, true,
                  {
                      "(set (reg/i:DI 2 v0) (reg/v:DI 22 s6))",
                      "(use (reg/i:DI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    return cfg;
  };

  // Positive: opposite `minus:SI` on matching `(subreg:SI (reg/v:DI 22 s6) 1)` is stripped.
  {
    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(
        make_cfg("(set (subreg:SI (reg/v:DI 22 s6) 1) "
                 "(minus:SI (subreg:SI (reg/v:DI 22 s6) 1) (reg/v:SI 5 a1)))"),
        o2_mips1);
    EXPECT_EQ(lifted.FormatSummary().find("(minus:SI "), std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative: mismatched subreg word (`0` instead of `1`) is NOT stripped.
  {
    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(
        make_cfg("(set (subreg:SI (reg/v:DI 22 s6) 0) "
                 "(minus:SI (subreg:SI (reg/v:DI 22 s6) 0) (reg/v:SI 5 a1)))"),
        o2_mips1);
    EXPECT_NE(lifted.FormatSummary().find("(minus:SI (subreg:SI (reg/v:DI 22 s6) 0)"),
              std::string::npos)
        << lifted.FormatSummary();
  }
}

TEST(InvertFillEagerDelaySlotsTest,
     PairedLoopEndBalancesSynthesizedLoopBegBeforeLabeledAndUnlabeledExit) {
  // Mirrors GCC 2.7.2 `stmt.c:2171, 2342` + `flow.c:434-457, 1396-1454`:
  // every synthesized `(note NOTE_INSN_LOOP_BEG)` must be closed by a matching
  // `(note NOTE_INSN_LOOP_END)` right after the loop tail block so subsequent
  // basic blocks do not inherit leaked `basic_block_loop_depth >= 2`.
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };
  auto count_note = [](const RtlControlFlowGraph& cfg, std::string_view note) {
    int count = 0;
    for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
      for (const std::string& s : blk.instructions) {
        if (s == note) ++count;
      }
    }
    return count;
  };

  // Positive 1: labeled post-loop join block (`B0` skips loop to labeled `B3`).
  // `InvertFillEagerDelaySlots` inserts `(note NOTE_INSN_LOOP_BEG)` before the
  // loop header AND a standalone unlabeled `(note NOTE_INSN_LOOP_END)` block
  // strictly BEFORE the labeled join block so `CODE_LABEL` sits at depth 1.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(
            0, false,
            {
                "(set (reg:SI 16 s0) (const_int 0))",
                "(sequence [(jump_insn (set (pc) (if_then_else (le:SI (reg:SI 5 a1) (const_int 0)) "
                "(label_ref L1) (pc)))) (insn (set (reg:SI 4 a0) (const_int 0)))])",
            },
            {4, 1}),
        MakeBlock(1, false, {"(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 4 a0)))"}, {2}),
        MakeBlock(2, true,
                  {
                      "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
                      "(set (reg:SI 2 v0) (lt:SI (reg:SI 4 a0) (reg:SI 5 a1)))",
                      "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 2 v0) "
                      "(const_int 0)) (label_ref L0) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) "
                      "(nil))) "
                      "(insn/s (set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 4 a0))))])",
                  },
                  {2, 3}),
        MakeBlock(3, false, {"(set (reg:SI 16 s0) (minus:SI (reg:SI 16 s0) (reg:SI 4 a0)))"}, {4}),
        MakeBlock(4, true,
                  {
                      "(set (reg/i:SI 2 v0) (reg:SI 16 s0))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(cfg, o2_mips1);
    EXPECT_EQ(count_note(lifted, "(note NOTE_INSN_LOOP_BEG)"), 1) << lifted.FormatSummary();
    EXPECT_EQ(count_note(lifted, "(note NOTE_INSN_LOOP_END)"), 1) << lifted.FormatSummary();
    // Standalone unlabeled `(note NOTE_INSN_LOOP_END)` precedes the labeled join block.
    ASSERT_GE(lifted.rpo_blocks.size(), 5u) << lifted.FormatSummary();
    const RtlBasicBlock& end_blk = lifted.rpo_blocks[lifted.rpo_blocks.size() - 2];
    const RtlBasicBlock& join_blk = lifted.rpo_blocks.back();
    EXPECT_FALSE(end_blk.has_label) << lifted.FormatSummary();
    EXPECT_EQ(end_blk.instructions, std::vector<std::string>{"(note NOTE_INSN_LOOP_END)"})
        << lifted.FormatSummary();
    EXPECT_TRUE(join_blk.has_label) << lifted.FormatSummary();
    EXPECT_EQ(join_blk.instructions[0], "(set (reg/i:SI 2 v0) (reg:SI 16 s0))")
        << lifted.FormatSummary();
  }

  // Positive 2 (nested loops under reverse block iteration, `flow.c:434-444`):
  // Outer loop (`B2..B6`) contains inner loop (`B3..B5`), both with `-mips1`
  // fallthrough compensation. Reverse iteration synthesizes inner `LOOP_BEG` +
  // `LOOP_END` first, then outer `LOOP_BEG` + `LOOP_END`; the forward depth
  // scan verifies both loops close cleanly so exit block `B7` sits at depth 1.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(
            0, false,
            {
                "(set (reg:SI 16 s0) (const_int 0))",
                "(sequence [(jump_insn (set (pc) (if_then_else (le:SI (reg:SI 5 a1) (const_int 0)) "
                "(label_ref L2) (pc)))) (insn (set (reg:SI 17 s1) (const_int 0)))])",
            },
            {7, 1}),
        MakeBlock(1, false, {"(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 1)))"}, {2}),
        MakeBlock(2, true,
                  {
                      "(set (reg:SI 4 a0) (const_int 0))",
                      "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 3)))",
                  },
                  {3}),
        MakeBlock(3, true,
                  {
                      "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
                      "(set (reg:SI 2 v0) (lt:SI (reg:SI 4 a0) (reg:SI 6 a2)))",
                      "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 2 v0) "
                      "(const_int 0)) (label_ref L1) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) "
                      "(nil))) "
                      "(insn/s (set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 3))))])",
                  },
                  {3, 4}),
        MakeBlock(4, false, {"(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int -3)))"}, {5}),
        MakeBlock(5, false,
                  {
                      "(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (const_int 1)))",
                      "(set (reg:SI 2 v0) (lt:SI (reg:SI 17 s1) (reg:SI 5 a1)))",
                      "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 2 v0) "
                      "(const_int 0)) (label_ref L0) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) "
                      "(nil))) "
                      "(insn/s (set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 1))))])",
                  },
                  {2, 6}),
        MakeBlock(6, false, {"(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int -1)))"}, {7}),
        MakeBlock(7, true,
                  {
                      "(set (reg/i:SI 2 v0) (reg:SI 16 s0))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(cfg, o2_mips1);
    EXPECT_EQ(count_note(lifted, "(note NOTE_INSN_LOOP_BEG)"), 2) << lifted.FormatSummary();
    EXPECT_EQ(count_note(lifted, "(note NOTE_INSN_LOOP_END)"), 2) << lifted.FormatSummary();
    int depth = 1;
    for (const RtlBasicBlock& blk : lifted.rpo_blocks) {
      for (const std::string& s : blk.instructions) {
        if (s == "(note NOTE_INSN_LOOP_BEG)") ++depth;
        if (s == "(note NOTE_INSN_LOOP_END)") --depth;
      }
    }
    EXPECT_EQ(depth, 1) << lifted.FormatSummary();
    // Final block (labeled exit join) must be preceded by standalone `NOTE_INSN_LOOP_END`.
    ASSERT_GE(lifted.rpo_blocks.size(), 2u);
    EXPECT_EQ(lifted.rpo_blocks[lifted.rpo_blocks.size() - 2].instructions,
              std::vector<std::string>{"(note NOTE_INSN_LOOP_END)"})
        << lifted.FormatSummary();
    EXPECT_TRUE(lifted.rpo_blocks.back().has_label) << lifted.FormatSummary();
  }

  // Negative: when `(note NOTE_INSN_LOOP_END)` already closes the loop (e.g.,
  // real `.11.dbr` input), no duplicate `(note NOTE_INSN_LOOP_END)` is emitted.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 16 s0) (const_int 0))",
                      "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 3)))",
                  },
                  {1}),
        MakeBlock(
            1, true,
            {
                "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))",
                "(sequence [(jump_insn (set (pc) (if_then_else (gt:SI (reg:SI 4 a0) (const_int 0)) "
                "(label_ref L0) (pc)))) "
                "(insn/s (set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 3))))])",
            },
            {1, 2}),
        MakeBlock(2, false,
                  {
                      "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int -3)))",
                      "(note NOTE_INSN_LOOP_END)",
                      "(set (reg/i:SI 2 v0) (reg:SI 16 s0))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(cfg, o2_mips1);
    EXPECT_EQ(count_note(lifted, "(note NOTE_INSN_LOOP_BEG)"), 1) << lifted.FormatSummary();
    EXPECT_EQ(count_note(lifted, "(note NOTE_INSN_LOOP_END)"), 1) << lifted.FormatSummary();
  }
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     RestoreSharedJumpTrampolinesAfterUnfilledCondBranchesPositiveAndNegative) {
  // Mirrors `reorg.c:1700-1765, 3335, 3500-3520, 3674-3741, 3884-3899`:
  // two originally unfilled conditional branches (`B0`, `B2`) falling through
  // to identical 1-insn `(sequence [j L_tgt, v0=7])` blocks (`B1`, `B3`) whose
  // slot def `v0` is dead at both branch targets restore a single deduplicated
  // shared trampoline `L_tramp: [sequence [j L_tgt, v0=7]]` (positive). When
  // `v0` is live at a branch's taken target (negative 1) or when the branch
  // originally entered as a filled `SEQUENCE` (negative 2), no trampoline is
  // inserted for that branch.
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto make_cfg = [](bool v0_live_at_b4, bool b0_initially_filled) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {b0_initially_filled
                       ? "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
                         "(const_int 0)) (label_ref L0) (pc)))) "
                         "(insn (set (reg:SI 9 t1) (const_int 1)))])"
                       : "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                         "(label_ref L0) (pc)))"},
                  {4, 1}),
        MakeBlock(1, false,
                  {"(sequence [(jump_insn (set (pc) (label_ref L2))) "
                   "(insn (set (reg:SI 16 s0) (const_int 7)))])"},
                  {6}),
        MakeBlock(2, true,
                  {b0_initially_filled
                       ? "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 5 a1) "
                         "(const_int 0)) (label_ref L1) (pc)))) "
                         "(insn (set (reg:SI 9 t1) (const_int 2)))])"
                       : "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
                         "(label_ref L1) (pc)))"},
                  {5, 3}),
        MakeBlock(3, false,
                  {"(sequence [(jump_insn (set (pc) (label_ref L2))) "
                   "(insn (set (reg:SI 16 s0) (const_int 7)))])"},
                  {6}),
        MakeBlock(4, true,
                  {v0_live_at_b4 ? "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 1)))"
                                 : "(set (reg:SI 16 s0) (const_int 11))",
                   "(set (pc) (label_ref L2))"},
                  {6}),
        MakeBlock(5, true, {"(set (reg:SI 16 s0) (const_int 13))"}, {6}),
        MakeBlock(6, true,
                  {"(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 1)))",
                   "(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    cfg.rpo_blocks[3].has_trailing_barrier = true;
    cfg.rpo_blocks[4].has_trailing_barrier = true;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 16}},
        {1, {}},
        {2, {5}},
        {3, {}},
        {4, v0_live_at_b4 ? absl::flat_hash_set<int>{16} : absl::flat_hash_set<int>{}},
        {5, {}},
        {6, {16}},
    };
    return cfg;
  };

  // Positive: both `B1` and `B3` share ONE restored trampoline block (`7 -> 8`).
  {
    const RtlControlFlowGraph pos = InvertFillEagerDelaySlots(
        make_cfg(/*v0_live_at_b4=*/false, /*b0_initially_filled=*/false), o2_mips2);
    ASSERT_EQ(pos.rpo_blocks.size(), 8u) << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[1].successors, pos.rpo_blocks[3].successors) << pos.FormatSummary();
    ASSERT_EQ(pos.rpo_blocks[1].successors.size(), 1u);
    const size_t tramp_b = pos.rpo_blocks[1].successors[0];
    EXPECT_TRUE(pos.rpo_blocks[tramp_b].has_label) << pos.FormatSummary();
    EXPECT_NE(
        pos.rpo_blocks[tramp_b].instructions.front().find("(set (reg:SI 16 s0) (const_int 7))"),
        std::string::npos)
        << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[1].instructions.front().find("(sequence"), std::string::npos)
        << pos.FormatSummary();
  }

  // Negative 1: `s0` live at `B4` blocks trampoline redirection for `B1` when `B2`
  // is not present in the same group (only `B0` has `s0 = 7` vs `B2` using `s0 = 8`).
  {
    RtlControlFlowGraph neg1_cfg = make_cfg(/*v0_live_at_b4=*/true, /*b0_initially_filled=*/false);
    neg1_cfg.rpo_blocks[3].instructions[0] =
        "(sequence [(jump_insn (set (pc) (label_ref L2))) "
        "(insn (set (reg:SI 16 s0) (const_int 8)))])";
    neg1_cfg.rpo_blocks[3].SyncRtlInsnsFromInstructions();
    const RtlControlFlowGraph neg1 = InvertFillEagerDelaySlots(neg1_cfg, o2_mips2);
    EXPECT_NE(neg1.rpo_blocks[1].instructions.front().find("(sequence"), std::string::npos)
        << neg1.FormatSummary();
  }

  // Negative 2: when both `B0` and `B2` entered with filled `SEQUENCE`s, neither
  // is in `orig_unfilled_cond_branch_ids`, so no shared trampoline is inserted.
  {
    const RtlControlFlowGraph neg2 = InvertFillEagerDelaySlots(
        make_cfg(/*v0_live_at_b4=*/false, /*b0_initially_filled=*/true), o2_mips2);
    EXPECT_EQ(neg2.rpo_blocks.size(), 7u) << neg2.FormatSummary();
    EXPECT_NE(neg2.rpo_blocks[1].instructions.back().find("(sequence"), std::string::npos)
        << neg2.FormatSummary();
  }
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     TransferStrandedRegDeadOnEagerDelaySlotMovePositiveAndNegative) {
  // Mirrors `reorg.c:3310-3460` + `flow.c:2480-2520`: when an eagerly stolen
  // delay-slot insn reading `a0` is restored into its fallthrough block's end
  // jump AFTER an earlier reader `sw a0, 0(t0)` carrying `(REG_DEAD a0)`, the
  // stranded `(REG_DEAD a0)` transfers to the moved slot insn while `(REG_DEAD t0)`
  // stays on `sw` (positive). When the moved slot insn does not read `a0`,
  // `(REG_DEAD a0)` stays on `sw` (negative).
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto make_cfg = [](bool slot_reads_a0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    const std::string slot_expr = slot_reads_a0 ? "(insn (set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) "
                                                  "(reg:SI 6 a2))))"
                                                : "(insn (set (reg:SI 2 v0) (plus:SI (reg:SI 6 a2) "
                                                  "(const_int 5))))";
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {std::string("(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 5 "
                               "a1) (const_int 0)) (label_ref L1) (pc)))) ") +
                   slot_expr + "])"},
                  {2, 1}),
        MakeBlock(1, false,
                  {
                      "(set (mem:SI (reg:SI 8 t0)) (reg:SI 4 a0)) "
                      "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))",
                      "(set (pc) (label_ref L2))",
                  },
                  {3}),
        MakeBlock(2, true, {"(set (reg:SI 2 v0) (const_int 9))"}, {3}),
        MakeBlock(3, true,
                  {
                      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 6, 8}},
        {1, {4, 6, 8}},
        {2, {}},
        {3, {2}},
    };
    return cfg;
  };

  // Positive: `(REG_DEAD a0)` moves from `sw a0, 0(t0)` to `v0 = a0 + a2` while
  // `(REG_DEAD t0)` remains on `sw a0, 0(t0)`.
  {
    const RtlControlFlowGraph pos =
        InvertFillEagerDelaySlots(make_cfg(/*slot_reads_a0=*/true), o2_mips2);
    ASSERT_GE(pos.rpo_blocks[1].instructions.size(), 2u) << pos.FormatSummary();
    const std::string& sw_insn = pos.rpo_blocks[1].instructions[0];
    const std::string& end_seq = pos.rpo_blocks[1].instructions[1];
    EXPECT_NE(sw_insn.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << pos.FormatSummary();
    EXPECT_EQ(sw_insn.find("REG_DEAD (reg:SI 4 a0)"), std::string::npos) << pos.FormatSummary();
    EXPECT_NE(end_seq.find("(plus:SI (reg:SI 4 a0) (reg:SI 6 a2))"), std::string::npos)
        << pos.FormatSummary();
    EXPECT_NE(end_seq.find("REG_DEAD (reg:SI 4 a0)"), std::string::npos) << pos.FormatSummary();
  }

  // Negative: when the moved slot insn reads only `a2`, `(REG_DEAD a0)` stays on `sw`.
  {
    const RtlControlFlowGraph neg =
        InvertFillEagerDelaySlots(make_cfg(/*slot_reads_a0=*/false), o2_mips2);
    ASSERT_GE(neg.rpo_blocks[1].instructions.size(), 2u) << neg.FormatSummary();
    const std::string& sw_insn = neg.rpo_blocks[1].instructions[0];
    const std::string& end_seq = neg.rpo_blocks[1].instructions[1];
    EXPECT_NE(sw_insn.find("REG_DEAD (reg:SI 4 a0)"), std::string::npos) << neg.FormatSummary();
    EXPECT_EQ(end_seq.find("REG_DEAD (reg:SI 4 a0)"), std::string::npos) << neg.FormatSummary();
  }
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     MergedTargetChainStrandedClobberAndUservarFallthroughStealPositiveAndNegative) {
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-Wa,-O2"}};

  // 1. `reorg.c:1805-1844, 3290-3435` (`try_merge_delay_insns` merged target
  //    steal across a dominated fallthrough chain): non-`/s` `B0` slot whose
  //    def is live at `B2` and dead on `B1`'s side exit `B3` unpacks to `B2[0]`
  //    (positive); when live on side exit `B3`, it stays packed (negative).
  auto run_merged_chain = [&](bool dead_on_side_exit) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 6 a2) "
                   "(const_int 0)) (label_ref L1) (pc)))) "
                   "(insn (set (reg:SI 4 a0) (ltu:SI (reg:SI 8 t0) (reg:SI 9 t1))))])"},
                  {2, 1}),
        MakeBlock(1, false,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 7 a3) (const_int 0)) "
                   "(label_ref L2) (pc)))"},
                  {3, 2}),
        MakeBlock(2, true,
                  {"(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
                   "(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
        MakeBlock(3, true,
                  {dead_on_side_exit ? "(set (reg/i:SI 2 v0) (const_int 0))"
                                     : "(set (reg/i:SI 2 v0) (reg:SI 4 a0))",
                   "(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    cfg.rpo_blocks[2].has_trailing_barrier = true;
    cfg.rpo_blocks[3].has_trailing_barrier = true;
    return InvertFillEagerDelaySlots(cfg, o2_mips2);
  };
  {
    const RtlControlFlowGraph pos = run_merged_chain(/*dead_on_side_exit=*/true);
    EXPECT_EQ(pos.rpo_blocks[0].instructions[0].find("(sequence"), std::string::npos)
        << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[2].instructions[0].find("(ltu:SI "), std::string::npos)
        << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg = run_merged_chain(/*dead_on_side_exit=*/false);
    EXPECT_NE(neg.rpo_blocks[0].instructions[0].find("(sequence"), std::string::npos)
        << neg.FormatSummary();
  }

  // 2. `rtl.h:499, 538` (`REG_USERVAR_P` vs `MEM_VOLATILE_P`) +
  //    `reorg.c:3660-3715`: a bare-block conditional branch with a non-`/s`
  //    fallthrough-stolen `sltu` reading `(reg/v:DI ...)` unpacks to `B1[0]`
  //    (positive), whereas a `(mem/v:SI ...)` slot does NOT (negative).
  auto run_uservar_ft = [&](bool volatile_mem_slot) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    const std::string slot =
        volatile_mem_slot ? "(insn (set (reg:SI 2 v0) (mem/v:SI (reg:SI 4 a0))))"
                          : "(insn (set (reg:SI 2 v0) (ltu:SI (subreg:SI (reg/v:DI 24 t8) 1) "
                            "(subreg:SI (reg/v:DI 16 s0) 1))))";
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (subreg:SI (reg/v:DI 16 "
                   "s0) 0) (subreg:SI (reg/v:DI 24 t8) 0)) (label_ref L1) (pc)))) " +
                   slot + "])"},
                  {2, 1}),
        MakeBlock(1, false,
                  {"(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 2 v0) "
                   "(const_int 0)) (label_ref L2) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) "
                   "(nil))) (insn/s (set (reg:SI 2 v0) (const_int 1)))])"},
                  {3, 2}),
        MakeBlock(2, true,
                  {"(set (reg:SI 2 v0) (const_int 9))", "(use (reg/i:SI 2 v0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
        MakeBlock(3, true,
                  {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    cfg.rpo_blocks[2].has_trailing_barrier = true;
    cfg.rpo_blocks[3].has_trailing_barrier = true;
    return InvertFillEagerDelaySlots(cfg, o2_mips1);
  };
  {
    const RtlControlFlowGraph pos = run_uservar_ft(/*volatile_mem_slot=*/false);
    EXPECT_EQ(pos.rpo_blocks[0].instructions[0].find("(sequence"), std::string::npos)
        << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[1].instructions[0].find("(ltu:SI "), std::string::npos)
        << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg = run_uservar_ft(/*volatile_mem_slot=*/true);
    EXPECT_NE(neg.rpo_blocks[0].instructions[0].find("(sequence"), std::string::npos)
        << neg.FormatSummary();
  }

  // 3. `reorg.c:3607-3616`: `TryInvertTargetStealCaseT1` steps `move_start`
  //    back across a stranded `REG_LIBCALL` `(clobber (reg:DI 8 t0))` when
  //    merging `B1` (`[clobber, stolen_slot]`) back into `B2`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
                   "(const_int 0)) (label_ref L1) (pc)))) "
                   "(insn/s (set (subreg:SI (reg:DI 8 t0) 1) (reg:SI 5 a1)))])"},
                  {2, 1}),
        MakeBlock(1, false,
                  {"(clobber (reg:DI 8 t0)) (insn_list:REG_LIBCALL (nil))",
                   "(set (subreg:SI (reg:DI 8 t0) 1) (reg:SI 5 a1))"},
                  {2}),
        MakeBlock(2, true,
                  {"(set (subreg:SI (reg:DI 8 t0) 0) (const_int 0))",
                   "(set (reg/i:DI 2 v0) (reg:DI 8 t0))", "(use (reg/i:DI 2 v0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(cfg, o2_mips2);
    ASSERT_EQ(lifted.rpo_blocks.size(), 2u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[1].instructions[0],
              "(clobber (reg:DI 8 t0)) (insn_list:REG_LIBCALL (nil))")
        << lifted.FormatSummary();
  }
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     InvertsSharedJoinLoopLatchAndGuardsTrampolinesOnMarkerLiveAndFinalUse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionFillEagerDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  hooks.ApplyCompilationProfile(o2_mips2);

  // 1. `TryInvertSharedJoinTargetAndLoopLatchFallthroughSteal`
  //    (`reorg.c:3439-3447, 3594-3617`): when an earlier branch targeting
  //    `join_b` (`B4`) has `insn/s (set a2 1)` and loop backedge `B2` with
  //    non-`/s` `(set a2 1)` falls through zero-active `B3` (`NOTE_INSN_LOOP_END`)
  //    to `B4`, both `B0` and `B2` unpack and `(set a2 1)` restores at `B4[0]`
  //    (positive, replaying bit-identically through live GCC). When `B0`'s
  //    `insn/s` slot differs (`(set a2 2)`), `B2` is NOT unpacked onto `B4`
  //    (negative).
  {
    auto make_join_cfg = [](bool matching_earlier_slot) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;
      cfg.rpo_blocks = {
          MakeBlock(0, false,
                    {matching_earlier_slot
                         ? "(sequence [(jump_insn (set (pc) (if_then_else (le:SI (reg:SI 5 a1) "
                           "(const_int 0)) (label_ref L1) (pc)))) "
                           "(insn/s (set (reg:SI 6 a2) (const_int 1)))])"
                         : "(sequence [(jump_insn (set (pc) (if_then_else (le:SI (reg:SI 5 a1) "
                           "(const_int 0)) (label_ref L1) (pc)))) "
                           "(insn/s (set (reg:SI 6 a2) (const_int 2)))])"},
                    {4, 1}),
          MakeBlock(1, false,
                    {"(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (reg:SI 4 a0)))",
                     "(note NOTE_INSN_LOOP_BEG)"},
                    {2}),
          MakeBlock(2, true,
                    {"(set (reg:SI 2 v0) (mem/s:SI (reg:SI 4 a0)))",
                     "(set (mem/s:SI (reg:SI 4 a0)) (reg:SI 2 v0))",
                     "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 4)))",
                     "(set (reg:SI 2 v0) (lt:SI (reg:SI 4 a0) (reg:SI 5 a1)))",
                     "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 2 v0) "
                     "(const_int 0)) (label_ref L0) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) "
                     "(nil))) (insn (set (reg:SI 6 a2) (const_int 1)))])"},
                    {2, 3}),
          MakeBlock(3, false, {"(note NOTE_INSN_LOOP_END)"}, {4}),
          MakeBlock(4, true,
                    {"(set (reg/i:SI 2 v0) (plus:SI (reg:SI 6 a2) (reg:SI 7 a3)))",
                     "(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                    {}),
      };
      return cfg;
    };
    const RtlControlFlowGraph pos_cfg = make_join_cfg(/*matching_earlier_slot=*/true);
    const RtlControlFlowGraph lifted_pos = InvertFillEagerDelaySlots(pos_cfg, o2_mips2);
    ASSERT_EQ(lifted_pos.rpo_blocks.size(), 5u) << lifted_pos.FormatSummary();
    EXPECT_EQ(lifted_pos.rpo_blocks[0].instructions[0].find("(sequence"), std::string::npos);
    EXPECT_EQ(lifted_pos.rpo_blocks[2].instructions.back().find("(sequence"), std::string::npos);
    EXPECT_EQ(lifted_pos.rpo_blocks[4].instructions[0], "(set (reg:SI 6 a2) (const_int 1))");
    const RightInverseResult res = verifier.VerifyFillEagerDelaySlotsRightInverse(pos_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;

    const RtlControlFlowGraph neg_cfg = make_join_cfg(/*matching_earlier_slot=*/false);
    const RtlControlFlowGraph lifted_neg = InvertFillEagerDelaySlots(neg_cfg, o2_mips2);
    EXPECT_NE(lifted_neg.rpo_blocks[2].instructions.back().find("(sequence"), std::string::npos)
        << lifted_neg.FormatSummary();
  }

  // 2. `RestoreSharedJumpTrampolinesAfterUnfilledCondBranches` respects
  //    `dbr_post_simple_markers` (`reorg.c:2704-2705, 2725-2740`): when `B4`
  //    reaches a `(parallel [(return) (use ra)])` `SEQUENCE` whose slot sets
  //    `$v0`, `$v0` is live at `B4` so no trampoline is inserted for `B1`
  //    (positive); when `B3`'s return slot does not set `$v0` and `$v0` is
  //    dead at `B4`, a shared trampoline IS inserted (negative).
  {
    auto make_tramp_cfg = [](bool ret_slot_sets_v0) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;
      cfg.rpo_blocks = {
          MakeBlock(0, false,
                    {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                     "(label_ref L2) (pc))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))"},
                    {4, 1}),
          MakeBlock(1, false,
                    {"(sequence [(jump_insn (set (pc) (label_ref L1))) "
                     "(insn (set (reg:SI 2 v0) (const_int 1000)))])"},
                    {3}),
          MakeBlock(2, true,
                    {"(set (reg:SI 2 v0) (mem:SI (symbol_ref:SI (\"g_val\"))))",
                     "(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (reg:SI 2 v0)))"},
                    {3}),
          MakeBlock(3, true,
                    {"(set (mem:SI (symbol_ref:SI (\"g_val\"))) (reg:SI 2 v0))",
                     "(set (reg:SI 3 v1) (const_int 1))", "(use (reg/i:SI 2 v0))",
                     ret_slot_sets_v0
                         ? "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                           "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 2 v0))))])"
                         : "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                           "(insn (set (mem:SI (reg:SI 29 sp)) (reg:SI 3 v1)))])"},
                    {}),
          MakeBlock(4, true, {"(set (pc) (label_ref L0))"}, {2}),
      };
      cfg.rpo_blocks[1].has_trailing_barrier = true;
      cfg.rpo_blocks[3].has_trailing_barrier = true;
      cfg.rpo_blocks[4].has_trailing_barrier = true;
      return cfg;
    };
    const RtlControlFlowGraph pos = InvertFillEagerDelaySlots(make_tramp_cfg(true), o2_mips2);
    EXPECT_EQ(pos.rpo_blocks.size(), 5u) << pos.FormatSummary();

    const RtlControlFlowGraph neg = InvertFillEagerDelaySlots(make_tramp_cfg(false), o2_mips2);
    EXPECT_EQ(neg.rpo_blocks.size(), 6u) << neg.FormatSummary();
  }

  // 3. `ShouldPlaceFallthroughTrampBeforeFinalUse` (`reorg.c:3609-3610`): when
  //    the final block is a zero-active `(use v0)` stub and an earlier block
  //    already ends with a barrier (`B1 = [j B2]`), placing the trampoline
  //    after `B1` preserves `B2`'s fallthrough into `B3` and replays bit-
  //    identically through live GCC (positive); without an earlier barrier,
  //    the fallthrough trampoline is placed immediately before the final `(use)`
  //    block (negative).
  {
    RtlControlFlowGraph pos_cfg;
    pos_cfg.pass = RtlPassKind::kDbr;
    pos_cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 2 v0) "
                   "(reg:SI 5 a1)) (label_ref L1) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) "
                   "(nil))) (insn/s (set (reg/i:SI 2 v0) (const_int 0)))])"},
                  {3, 1}),
        MakeBlock(1, false, {"(set (pc) (label_ref L0))"}, {2}),
        MakeBlock(2, true,
                  {"(sequence [(call_insn (parallel[ (call (mem:SI (symbol_ref:SI (\"Helper\"))) "
                   "(const_int 16)) (clobber (reg:SI 31 ra)) ] )) "
                   "(insn (set (mem:SI (reg:SI 3 v1)) (reg:SI 5 a1)))])",
                   "(set (reg/i:SI 2 v0) (const_int 1))"},
                  {3}),
        MakeBlock(3, true, {"(use (reg/i:SI 2 v0))"}, {}),
    };
    pos_cfg.rpo_blocks[1].has_trailing_barrier = true;
    pos_cfg.rpo_blocks[2].SyncRtlInsnsFromInstructions();
    pos_cfg.rpo_blocks[2].rtl_insns[0].has_explicit_call_fusage = true;
    const RtlControlFlowGraph lifted_pos = InvertFillEagerDelaySlots(pos_cfg, o2_mips2);
    ASSERT_EQ(lifted_pos.rpo_blocks.size(), 5u) << lifted_pos.FormatSummary();
    EXPECT_EQ(lifted_pos.rpo_blocks[3].instructions.size(), 2u) << lifted_pos.FormatSummary();
    const RightInverseResult res = verifier.VerifyFillEagerDelaySlotsRightInverse(pos_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;

    RtlControlFlowGraph neg_cfg;
    neg_cfg.pass = RtlPassKind::kDbr;
    neg_cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 2 v0) "
                   "(reg:SI 5 a1)) (label_ref L0) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) "
                   "(nil))) (insn/s (set (reg/i:SI 2 v0) (const_int 0)))])"},
                  {2, 1}),
        MakeBlock(
            1, false,
            {"(set (mem:SI (reg:SI 3 v1)) (reg:SI 5 a1))", "(set (reg/i:SI 2 v0) (const_int 1))"},
            {2}),
        MakeBlock(2, true, {"(use (reg/i:SI 2 v0))"}, {}),
    };
    const RtlControlFlowGraph lifted_neg = InvertFillEagerDelaySlots(neg_cfg, o2_mips2);
    ASSERT_EQ(lifted_neg.rpo_blocks.size(), 4u) << lifted_neg.FormatSummary();
    EXPECT_EQ(lifted_neg.rpo_blocks[2].instructions[0], "(set (reg/i:SI 2 v0) (const_int 0))")
        << lifted_neg.FormatSummary();
  }
}

TEST(InvertFillEagerDelaySlotsTest, GeneralPredicatesOptimizeSkipLoopNotesAndDiSubregT2) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionFillEagerDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  const CompilationProfile o2_mips2{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
  };
  hooks.ApplyCompilationProfile(o2_mips2);

  // 1. `IsOptimizeSkipSequenceBlock` (`reorg.c:1168-1174`) recognizes a bare
  //    unconditional jump fallthrough block reaching the same target (positive)
  //    so it does not unpack a synthetic trampoline, while a non-empty
  //    fallthrough block is unpacked normally (negative).
  {
    auto make_opt_skip_cfg = [](bool bare_ft_jump) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;
      cfg.rpo_blocks = {
          MakeBlock(0, false,
                    {"(sequence [(jump_insn/u (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
                     "(const_int 0)) (label_ref L0) (pc)))) "
                     "(insn/s (set (reg:SI 2 v0) (const_int 1)))])"},
                    {2, 1}),
          MakeBlock(1, false,
                    bare_ft_jump ? std::vector<std::string>{"(set (pc) (label_ref L0))"}
                                 : std::vector<std::string>{"(set (reg:SI 5 a1) (const_int 3))",
                                                            "(set (pc) (label_ref L0))"},
                    {2}),
          MakeBlock(2, true,
                    {"(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1)))",
                     "(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                    {}),
      };
      cfg.rpo_blocks[1].has_trailing_barrier = true;
      return cfg;
    };
    const RtlControlFlowGraph pos = InvertFillEagerDelaySlots(make_opt_skip_cfg(true), o2_mips2);
    EXPECT_EQ(pos.rpo_blocks.size(), 3u) << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[0].instructions[0].find("(sequence"), std::string::npos)
        << pos.FormatSummary();

    const RtlControlFlowGraph neg = InvertFillEagerDelaySlots(make_opt_skip_cfg(false), o2_mips2);
    EXPECT_EQ(neg.rpo_blocks[0].instructions[0].find("(sequence"), std::string::npos)
        << neg.FormatSummary();
  }

  // 2. `TryInvertFallthroughThreadSequence` skips the `b - 1` `SEQUENCE`
  //    `ft_first_reads_slot_def` override when `b - 1` is an `optimize_skip`
  //    `SEQUENCE` (positive: leaves `B1`'s `fill_simple_delay_slots` `SEQUENCE`
  //    packed when `B2[0]` does not read `v0`), while a non-`optimize_skip`
  //    annulled `SEQUENCE` in `b - 1` still triggers the override and unpacks
  //    `B1`'s slot into `B2` (negative).
  {
    auto make_prev_seq_cfg = [](bool prev_is_opt_skip) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;
      cfg.rpo_blocks = {
          MakeBlock(0, false,
                    {prev_is_opt_skip
                         ? "(sequence [(jump_insn/u (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
                           "(const_int 0)) (label_ref L0) (pc)))) "
                           "(insn/s (set (reg:SI 5 a1) (const_int 7)))])"
                         : "(sequence [(jump_insn/u (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
                           "(const_int 0)) (label_ref L2) (pc)))) "
                           "(insn/s (set (reg:SI 5 a1) (const_int 7)))])"},
                    prev_is_opt_skip ? std::vector<size_t>{1, 1} : std::vector<size_t>{4, 1}),
          MakeBlock(1, prev_is_opt_skip,
                    {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 5 a1) "
                     "(const_int 0)) (label_ref L1) (pc)))) "
                     "(insn (set (reg:SI 2 v0) (const_int 10)))])"},
                    {3, 2}),
          MakeBlock(2, false,
                    {"(set (reg:SI 6 a2) (const_int 3))",
                     "(sequence [(jump_insn (set (pc) (label_ref L2))) "
                     "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 6 a2))))])"},
                    {4}),
          MakeBlock(3, true, {"(set (reg/i:SI 2 v0) (const_int 42))"}, {4}),
          MakeBlock(4, true,
                    {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
      };
      cfg.rpo_blocks[2].has_trailing_barrier = true;
      return cfg;
    };
    const RtlControlFlowGraph pos = InvertFillEagerDelaySlots(make_prev_seq_cfg(true), o2_mips2);
    EXPECT_NE(pos.rpo_blocks[1].instructions[0].find("(sequence"), std::string::npos)
        << pos.FormatSummary();

    const RtlControlFlowGraph neg = InvertFillEagerDelaySlots(make_prev_seq_cfg(false), o2_mips2);
    EXPECT_EQ(neg.rpo_blocks[1].instructions[0].find("(sequence"), std::string::npos)
        << neg.FormatSummary();
    EXPECT_EQ(neg.rpo_blocks[2].instructions[0], "(set (reg:SI 2 v0) (const_int 10))")
        << neg.FormatSummary();
  }

  // 3. `TryInvertTargetStealCaseT1` (`reorg.c:1369-1373`): when `pred_blk` ends
  //    with `NOTE_INSN_LOOP_CONT` and `target_b` starts with
  //    `NOTE_INSN_LOOP_VTOP`, keep `NOTE_INSN_LOOP_CONT` ahead of the target
  //    label so `NOTE_INSN_LOOP_VTOP` remains the very first note after the
  //    target label.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false, {"(set (reg:SI 16 s0) (const_int 0))", "(note NOTE_INSN_LOOP_BEG)"},
                  {1}),
        MakeBlock(1, true,
                  {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
                   "(const_int 0)) (label_ref L1) (pc)))) "
                   "(insn/s (set (reg:SI 2 v0) (const_int 1)))])"},
                  {3, 2}),
        MakeBlock(2, false,
                  {"(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 1)))",
                   "(note NOTE_INSN_LOOP_CONT)", "(set (reg:SI 2 v0) (const_int 1))"},
                  {3}),
        MakeBlock(3, true,
                  {"(note NOTE_INSN_LOOP_VTOP)",
                   "(set (reg:SI 3 v1) (lt:SI (reg:SI 16 s0) (reg:SI 5 a1)))",
                   "(set (pc) (if_then_else (ne:SI (reg:SI 3 v1) (const_int 0)) (label_ref L0) "
                   "(pc))) (expr_list:REG_DEAD (reg:SI 3 v1) (nil))"},
                  {1, 4}),
        MakeBlock(4, false,
                  {"(note NOTE_INSN_LOOP_END)", "(use (reg/i:SI 2 v0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(cfg, o2_mips2);
    ASSERT_EQ(lifted.rpo_blocks.size(), 5u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[2].instructions.back(), "(note NOTE_INSN_LOOP_CONT)")
        << lifted.FormatSummary();
    ASSERT_GE(lifted.rpo_blocks[3].instructions.size(), 2u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[3].instructions[0], "(note NOTE_INSN_LOOP_VTOP)")
        << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[3].instructions[1], "(set (reg:SI 2 v0) (const_int 1))")
        << lifted.FormatSummary();
  }

  // 4. `TryInvertTargetStealCaseT2`: restores a post-clobber `DI` subreg slot
  //    immediately before its post-clobber consumer in `target_b` rather than
  //    ahead of `(clobber (reg:DI ...))`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 2 v0) "
                   "(reg:SI 9 t1)) (label_ref L0) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) "
                   "(nil))) (insn/s (set (subreg:SI (reg:DI 2 v0) 0) (const_int 0)))])"},
                  {2, 1}),
        MakeBlock(1, false,
                  {"(sequence [(jump_insn (set (pc) (label_ref L1))) "
                   "(insn (set (reg:SI 10 t2) (const_int 0)))])"},
                  {3}),
        MakeBlock(2, true,
                  {"(set (reg:SI 7 a3) (mem:SI (reg:SI 29 sp)))",
                   "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))",
                   "(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 7 a3))",
                   "(set (reg:DI 10 t2) (xor:DI (reg:DI 10 t2) (reg:DI 2 v0)))"},
                  {3}),
        MakeBlock(3, true,
                  {"(set (reg/i:SI 2 v0) (subreg:SI (reg:DI 10 t2) 0))", "(use (reg/i:SI 2 v0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(cfg, o2_mips2);
    ASSERT_EQ(lifted.rpo_blocks.size(), 4u) << lifted.FormatSummary();
    ASSERT_EQ(lifted.rpo_blocks[2].instructions.size(), 5u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[2].instructions[3],
              "(set (subreg:SI (reg:DI 2 v0) 0) (const_int 0))")
        << lifted.FormatSummary();
    const RightInverseResult res = verifier.VerifyFillEagerDelaySlotsRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST(InvertFillEagerDelaySlotsTest, FallthroughThreadUnpackScansPastNonConflictingIneligibleInsn) {
  // Mirrors `reorg.c:3316-3460` (`fill_slots_from_thread` with `own_thread == 1`):
  // when a conditional branch steals a delay-slot insn from `own_fallthrough`
  // past a leading trapping non-conflicting load (`lw $t1, 0($a2)`),
  // `TryInvertFallthroughThreadSequence` scans past the load to see `B1[1]`
  // reading `$t0` and unpacks `B0`'s slot into `B1` (positive). When `B1[0]`
  // conflicts with the delay slot (`lw $a1, 0($a2)` writes `$a1`, which the
  // slot reads), the scan stops before `B1[1]` and `B0` is NOT unpacked as a
  // fallthrough steal (negative).
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  auto make_cfg = [](bool conflicting_leading_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
                   "(const_int 0)) (label_ref L0) (pc)))) "
                   "(insn (set (reg:SI 8 t0) (plus:SI (reg:SI 5 a1) (const_int 1))))])"},
                  {2, 1}),
        MakeBlock(1, false,
                  {conflicting_leading_insn ? "(set (reg:SI 5 a1) (mem:SI (reg:SI 6 a2)))"
                                            : "(set (reg:SI 9 t1) (mem:SI (reg:SI 6 a2)))",
                   "(sequence [(jump_insn (set (pc) (label_ref L1))) "
                   "(insn (set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1))))])"},
                  {3}),
        MakeBlock(2, true, {"(set (reg:SI 2 v0) (const_int 0))"}, {3}),
        MakeBlock(3, true,
                  {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    return cfg;
  };

  const RtlControlFlowGraph pos =
      InvertFillEagerDelaySlots(make_cfg(/*conflicting_leading_insn=*/false), o2_mips1);
  ASSERT_EQ(pos.rpo_blocks.size(), 4u) << pos.FormatSummary();
  EXPECT_EQ(pos.rpo_blocks[0].instructions.back(),
            "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))")
      << pos.FormatSummary();
  ASSERT_EQ(pos.rpo_blocks[1].instructions.size(), 3u) << pos.FormatSummary();

  const RtlControlFlowGraph neg =
      InvertFillEagerDelaySlots(make_cfg(/*conflicting_leading_insn=*/true), o2_mips1);
  ASSERT_EQ(neg.rpo_blocks.size(), 4u) << neg.FormatSummary();
  EXPECT_NE(neg.rpo_blocks[0].instructions.back().find("(sequence "), std::string::npos)
      << neg.FormatSummary();
  EXPECT_EQ(neg.rpo_blocks[1].instructions.size(), 2u) << neg.FormatSummary();

  // Negative (non-`SET` delay slot `(const_int 0)` `nop`, `mips.md:6441-6447`):
  // `IsUncondTargetStealAfterCond` must guard `pslot->pattern.IsSet()` before
  // inspecting `SetDest()` when a conditional branch carries `(const_int 0)`
  // ahead of a single-insn unconditional jump `SEQUENCE`.
  RtlControlFlowGraph nop_slot_cfg;
  nop_slot_cfg.pass = RtlPassKind::kDbr;
  nop_slot_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
                 "(const_int 0)) (label_ref L0) (pc)))) (insn (const_int 0))])"},
                {2, 1}),
      MakeBlock(1, false,
                {"(sequence [(jump_insn (set (pc) (label_ref L1))) "
                 "(insn (set (reg:SI 2 v0) (const_int 1)))])"},
                {3}),
      MakeBlock(2, true, {"(set (reg:SI 2 v0) (const_int 0))"}, {3}),
      MakeBlock(3, true, {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
  };
  nop_slot_cfg.rpo_blocks[1].has_trailing_barrier = true;
  const RtlControlFlowGraph nop_lifted = InvertFillEagerDelaySlots(nop_slot_cfg, o2_mips1);
  EXPECT_EQ(nop_lifted.rpo_blocks.size(), 4u) << nop_lifted.FormatSummary();
}

TEST(InvertFillEagerDelaySlotsTest, LoopVtopDetectionScansPastIneligibleFallthroughLoad) {
  // Mirrors `reorg.c:1335-1429, 3316-3460` (`mostly_true_jump` +
  // `fill_slots_from_thread`, `own_thread == 1`): when a forward `eq:SI` branch
  // steals from a loop header `B2` and its `own_fallthrough` block `B1` begins
  // with an ineligible load (`lw`) ahead of a non-conflicting eligible `SET`
  // (`$t2`, dead at `B2`), `ComputeLoopVtopNeededForTargetSteal` scans past the
  // load and emits `(note NOTE_INSN_LOOP_VTOP)` at `B2` (positive). When `B1`'s
  // leading load writes `$t2` (conflicting with the subsequent `SET`), `B1` has
  // no competing candidate and NO `NOTE_INSN_LOOP_VTOP` is emitted (negative).
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  auto make_cfg = [](bool conflicting_load) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
                   "(const_int 0)) (label_ref L0) (pc)))) "
                   "(insn/s (set (reg:SI 8 t0) (const_int 1)))])"},
                  {2, 1}),
        MakeBlock(1, false,
                  {conflicting_load ? "(set (reg:SI 10 t2) (mem:SI (reg:SI 5 a1)))"
                                    : "(set (reg:SI 9 t1) (mem:SI (reg:SI 5 a1)))",
                   "(set (reg:SI 10 t2) (plus:SI (reg:SI 6 a2) (const_int 1)))",
                   "(set (reg:SI 2 v0) (plus:SI (reg:SI 9 t1) (reg:SI 10 t2)))",
                   "(set (pc) (label_ref L1))"},
                  {3}),
        MakeBlock(2, true,
                  {"(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0)))",
                   "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))",
                   "(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) "
                   "(pc)))"},
                  {2, 3}),
        MakeBlock(3, true,
                  {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    return cfg;
  };

  const RtlControlFlowGraph pos =
      InvertFillEagerDelaySlots(make_cfg(/*conflicting_load=*/false), o2_mips1);
  ASSERT_EQ(pos.rpo_blocks.size(), 5u) << pos.FormatSummary();
  ASSERT_FALSE(pos.rpo_blocks[2].instructions.empty()) << pos.FormatSummary();
  EXPECT_EQ(pos.rpo_blocks[2].instructions[0], "(note NOTE_INSN_LOOP_VTOP)") << pos.FormatSummary();

  const RtlControlFlowGraph neg =
      InvertFillEagerDelaySlots(make_cfg(/*conflicting_load=*/true), o2_mips1);
  ASSERT_EQ(neg.rpo_blocks.size(), 5u) << neg.FormatSummary();
  EXPECT_EQ(neg.FormatSummary().find("NOTE_INSN_LOOP_VTOP"), std::string::npos)
      << neg.FormatSummary();
}

TEST(InvertFillEagerDelaySlotsTest, MergesUnreferencedTrailingReturnAndChecksAnnulledOptimizeSkip) {
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  // Part 1 (`reorg.c:790-813` `find_end_label`): when a trailing `(return)`
  // block has sole fallthrough predecessor `use_b` containing only
  // `(use ...)`/`(clobber ...)` insns (after jumpers to `(return)` have been
  // un-stolen/redirected), `InvertFillEagerDelaySlots` merges `(return)` back
  // onto `use_b` (positive). If a direct jumper still targets `(return)` or
  // `use_b` contains a real active insn, `(return)` stays separate (negatives).
  {
    RtlControlFlowGraph pos_cfg;
    pos_cfg.pass = RtlPassKind::kDbr;
    pos_cfg.rpo_blocks = {
        MakeBlock(0, false, {"(set (reg/i:SI 2 v0) (const_int 2))"}, {1}),
        MakeBlock(1, true, {"(use (reg:SI 2 v0))"}, {2}),
        MakeBlock(2, true, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    const RtlControlFlowGraph pos = InvertFillEagerDelaySlots(pos_cfg, o2_mips2);
    ASSERT_EQ(pos.rpo_blocks.size(), 2u) << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[1].instructions.size(), 2u) << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[1].instructions[0].find("(use (reg:SI 2 v0))"), std::string::npos)
        << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[1].instructions[1].find("(return)"), std::string::npos)
        << pos.FormatSummary();
  }
  {
    RtlControlFlowGraph neg_jumper_cfg;
    neg_jumper_cfg.pass = RtlPassKind::kDbr;
    neg_jumper_cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) "
                   "(label_ref L1) (pc)))"},
                  {3, 1}),
        MakeBlock(1, false, {"(set (reg/i:SI 2 v0) (const_int 2))"}, {2}),
        MakeBlock(2, true, {"(use (reg:SI 2 v0))"}, {3}),
        MakeBlock(3, true, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    const RtlControlFlowGraph neg_jumper = InvertFillEagerDelaySlots(neg_jumper_cfg, o2_mips2);
    ASSERT_EQ(neg_jumper.rpo_blocks.size(), 4u) << neg_jumper.FormatSummary();
    EXPECT_EQ(neg_jumper.rpo_blocks[3].instructions.size(), 1u) << neg_jumper.FormatSummary();
    EXPECT_NE(neg_jumper.rpo_blocks[3].instructions[0].find("(return)"), std::string::npos)
        << neg_jumper.FormatSummary();
  }
  {
    RtlControlFlowGraph neg_active_cfg;
    neg_active_cfg.pass = RtlPassKind::kDbr;
    neg_active_cfg.rpo_blocks = {
        MakeBlock(0, false, {"(set (reg/i:SI 2 v0) (const_int 2))"}, {1}),
        MakeBlock(1, true, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    const RtlControlFlowGraph neg_active = InvertFillEagerDelaySlots(neg_active_cfg, o2_mips2);
    ASSERT_EQ(neg_active.rpo_blocks.size(), 2u) << neg_active.FormatSummary();
    EXPECT_EQ(neg_active.rpo_blocks[1].instructions.size(), 1u) << neg_active.FormatSummary();
  }

  // Part 2 (`reorg.c:1175-1209` `optimize_skip` + `config/mips/mips.md:125-128`):
  // a non-annulled `jump_insn` + `insn/s` conditional branch whose fallthrough
  // is a bare `j target` must be un-stolen by `InvertFillEagerDelaySlots`
  // (positive), whereas an annulled `jump_insn/u` + `insn/s` is owned by
  // `optimize_skip` and left intact for `InvertFillSimpleDelaySlots` (negative).
  auto make_opt_skip_cfg = [](bool annulled_jump) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(
            0, false,
            {"(set (reg:SI 8 t0) (and:SI (reg:SI 29 sp) (const_int 16)))",
             annulled_jump ? "(sequence [(jump_insn/u (set (pc) (if_then_else (eq:SI (reg:SI 8 t0) "
                             "(const_int 0)) (label_ref L0) (pc)))) "
                             "(insn/s (set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 7))) "
                             "(expr_list:REG_UNUSED (reg:SI 8 t0) (nil)))])"
                           : "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 8 t0) "
                             "(const_int 0)) (label_ref L0) (pc)))) "
                             "(insn/s (set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 7))) "
                             "(expr_list:REG_UNUSED (reg:SI 8 t0) (nil)))])"},
            {2, 1}),
        MakeBlock(1, false, {"(set (pc) (label_ref L0))"}, {2}),
        MakeBlock(2, true, {"(use (reg/i:SI 2 v0))"}, {}),
    };
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    return cfg;
  };
  {
    const RtlControlFlowGraph pos =
        InvertFillEagerDelaySlots(make_opt_skip_cfg(/*annulled_jump=*/false), o2_mips2);
    EXPECT_EQ(pos.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
        << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg =
        InvertFillEagerDelaySlots(make_opt_skip_cfg(/*annulled_jump=*/true), o2_mips2);
    EXPECT_NE(neg.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
        << neg.FormatSummary();
  }

  // Part 3 (`reorg.c:790-795` `find_end_label`): a trailing `(return)` block
  // with `has_trailing_barrier = true` merges back onto a `(note ...)` +
  // `(use ...)` predecessor and propagates `has_trailing_barrier`.
  {
    RtlControlFlowGraph note_use_cfg;
    note_use_cfg.pass = RtlPassKind::kDbr;
    note_use_cfg.rpo_blocks = {
        MakeBlock(0, false, {"(note NOTE_INSN_DELETED)", "(use (reg/i:SI 2 v0))"}, {1}),
        MakeBlock(1, true, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    note_use_cfg.rpo_blocks[1].has_trailing_barrier = true;
    const RtlControlFlowGraph merged = InvertFillEagerDelaySlots(note_use_cfg, o2_mips2);
    ASSERT_EQ(merged.rpo_blocks.size(), 1u) << merged.FormatSummary();
    EXPECT_TRUE(merged.rpo_blocks[0].has_trailing_barrier);
    EXPECT_NE(merged.rpo_blocks[0].instructions.back().find("(return)"), std::string::npos)
        << merged.FormatSummary();
  }
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     GuardsOptimizeSkipInvertsRegCopyReplaceAndClearsRefutedMarkers) {
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // Part 1 (`reorg.c:1143-1213, 2966` `optimize_skip`): under `-mips2`, a
  // non-annulled `beq t0, 0 -> B2` with `t0 += 7` and 1-insn `ft_blk: j B2`
  // cannot be a fallthrough end-jump steal (replays as `bnel`), so it proceeds
  // as target steal (positive). Under `-mips1` (`branch_likely == no`), it
  // rewraps `ft_blk`'s jump (negative).
  RtlControlFlowGraph skip_cfg;
  skip_cfg.pass = RtlPassKind::kDbr;
  skip_cfg.rpo_blocks = {
      MakeBlock(
          0, false,
          {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 8 t0) (const_int 0)) "
           "(label_ref L0) (pc)))) (insn (set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) "
           "(const_int 7))) (expr_list:REG_UNUSED (reg:SI 8 t0) (nil)))])"},
          {2, 1}),
      MakeBlock(1, false, {"(set (pc) (label_ref L0))"}, {2}),
      MakeBlock(2, true, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
  };
  skip_cfg.rpo_blocks[1].has_trailing_barrier = true;
  {
    const RtlControlFlowGraph pos = InvertFillEagerDelaySlots(skip_cfg, o2_mips2);
    EXPECT_EQ(pos.rpo_blocks[1].instructions.back().find("(sequence"), std::string::npos)
        << pos.FormatSummary();
    EXPECT_GE(pos.rpo_blocks.size(), 4u) << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg = InvertFillEagerDelaySlots(skip_cfg, o2_mips1);
    EXPECT_NE(neg.rpo_blocks[1].instructions.back().find("(sequence"), std::string::npos)
        << neg.FormatSummary();
  }

  // Part 2 (`reorg.c:3483-3495` `validate_replace_rtx`): an unfilled branch's
  // owned successor ending in `[v1 = v0 (REG_UNUSED v1); sw v0, 36016($fp)
  // (REG_DEAD v0); j L0]` rewrites `sw v1` (positive). Without an unfilled
  // predecessor branch, it stays unchanged (negative).
  auto make_reg_copy_cfg = [](bool pred_unfilled) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(
            0, true,
            {pred_unfilled ? "(set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) "
                             "(label_ref L1) (pc)))"
                           : "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 2 v0) "
                             "(const_int 0)) (label_ref L1) (pc)))) (insn (set (reg:SI 8 t0) "
                             "(const_int 1)))])"},
            {1, 2}),
        MakeBlock(
            1, true,
            {
                "(set (reg:SI 3 v1) (reg:SI 2 v0)) (expr_list:REG_UNUSED (reg:SI 3 v1) (nil))",
                "(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 36016))) (reg:SI 2 v0)) "
                "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                "(set (pc) (label_ref L0))",
            },
            {0}),
        MakeBlock(2, false, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    return cfg;
  };
  {
    const RtlControlFlowGraph pos =
        InvertFillEagerDelaySlots(make_reg_copy_cfg(/*pred_unfilled=*/true), o2_mips2);
    EXPECT_NE(pos.rpo_blocks[1].instructions[1].find("(reg:SI 3 v1)"), std::string::npos)
        << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[1].instructions[0].find("REG_DEAD (reg:SI 2 v0)"), std::string::npos)
        << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg =
        InvertFillEagerDelaySlots(make_reg_copy_cfg(/*pred_unfilled=*/false), o2_mips2);
    EXPECT_EQ(neg.rpo_blocks[1].instructions[1].find("(reg:SI 3 v1)"), std::string::npos)
        << neg.FormatSummary();
  }

  // Part 3 (`reorg.c:2594-2645, 2704-2705, 3374`): non-annulled `B0` stealing
  // `(set t0 36)` from `B1` with opposite `B2` ending in a breaking `SEQUENCE`
  // `(set t0 36) (REG_UNUSED t0)` clears speculative `t0` (`8`) from
  // `basic_block_live_at_start[2]` while preserving truly-live `$sp` (`29`).
  RtlControlFlowGraph marker_cfg;
  marker_cfg.pass = RtlPassKind::kDbr;
  marker_cfg.rpo_blocks = {
      MakeBlock(
          0, false,
          {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 8 t0) (const_int 0)) "
           "(label_ref L0) (pc))) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))) "
           "(insn (set (reg:SI 8 t0) (const_int 36)))])"},
          {2, 1}),
      MakeBlock(1, false,
                {"(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 5))) "
                 "(expr_list:REG_UNUSED (reg:SI 8 t0) (nil))"},
                {2}),
      MakeBlock(2, true,
                {
                    "(set (reg:SI 9 t1) (reg:SI 29 sp))",
                    "(set (reg:SI 10 t2) (mem:SI (reg:SI 9 t1)))",
                    "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 10 t2) "
                    "(const_int 0)) (label_ref L1) (pc))) (expr_list:REG_DEAD (reg:SI 10 t2) "
                    "(nil))) (insn (set (reg:SI 8 t0) (const_int 36)) "
                    "(expr_list:REG_UNUSED (reg:SI 8 t0) (nil)))])",
                },
                {3, 3}),
      MakeBlock(3, true, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
  };
  const RtlControlFlowGraph cleared = InvertFillEagerDelaySlots(marker_cfg, o2_mips2);
  EXPECT_FALSE(cleared.sideband.basic_block_live_at_start.at(2).contains(8));
  EXPECT_TRUE(cleared.sideband.basic_block_live_at_start.at(2).contains(29));

  // Part 4 (`reorg.c:3483-3495` multi-word `DF` span overlap): rewriting
  // `(set (reg:DF 32 $f0) (reg:DF 36 $f4))` succeeds on an independent `DF`
  // store (positive), but is rejected when `next` touches `$f1` (`33`, second
  // word of `$f0` under O32) (negative).
  auto run_df_copy = [&](bool touches_f1) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, true,
                  {"(set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) "
                   "(label_ref L1) (pc)))"},
                  {1, 2}),
        MakeBlock(
            1, true,
            {
                "(set (reg:DF 32 $f0) (reg:DF 36 $f4)) (expr_list:REG_UNUSED (reg:DF 32 $f0) "
                "(nil))",
                touches_f1
                    ? "(set (mem:DF (plus:SI (reg:SI 30 $fp) (const_int 16))) "
                      "(plus:DF (reg:DF 36 $f4) (subreg:DF (reg:SF 33 $f1) 0)))"
                    : "(set (mem:DF (plus:SI (reg:SI 30 $fp) (const_int 16))) (reg:DF 36 $f4)) "
                      "(expr_list:REG_DEAD (reg:DF 36 $f4) (nil))",
                "(set (pc) (label_ref L0))",
            },
            {0}),
        MakeBlock(2, false, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    return InvertFillEagerDelaySlots(cfg, o2_mips2);
  };
  const RtlControlFlowGraph df_pos = run_df_copy(/*touches_f1=*/false);
  EXPECT_NE(df_pos.rpo_blocks[1].instructions[1].find("(reg:DF 32 $f0)"), std::string::npos)
      << df_pos.FormatSummary();
  const RtlControlFlowGraph df_neg = run_df_copy(/*touches_f1=*/true);
  EXPECT_EQ(df_neg.rpo_blocks[1].instructions[1].find("(reg:DF 32 $f0)"), std::string::npos)
      << df_neg.FormatSummary();
}

TEST(InvertFillEagerDelaySlotsTest,
     FallthroughCallArgStealAndTrailingSequenceSched2PositioningPositiveAndNegative) {
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // 1. M7 (`reorg.c:775, 3316-3460`): when a fallthrough block begins with a
  //    trapping load followed by a `CALL_INSN` `SEQUENCE` consuming `$a1` (`5`),
  //    a stolen `(set (reg:SI 5 a1) (reg:SI 16 s0))` unpacks into `B1` (positive),
  //    whereas a non-argument register `(set (reg:SI 8 t0) (reg:SI 16 s0))`
  //    unread by `B1` stays packed (negative).
  auto make_call_ft_cfg = [](bool slot_sets_call_arg) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(
            0, false,
            {"(set (reg:SI 2 v0) (mem/v:SI (reg:SI 12 t4)))",
             std::string("(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 2 v0) "
                         "(const_int 0)) (label_ref L0) (pc))) (expr_list:REG_DEAD "
                         "(reg:SI 2 v0) (nil))) (insn (set ") +
                 (slot_sets_call_arg ? "(reg:SI 5 a1)" : "(reg:SI 8 t0)") + " (reg:SI 16 s0)))])"},
            {2, 1}),
        MakeBlock(1, false,
                  {"(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 100))))",
                   "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
                   "(symbol_ref:SI (\"callee\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
                   "(insn (set (reg:SI 6 a2) (reg:SI 17 s1)))])",
                   "(set (reg:SI 19 s3) (plus:SI (reg:SI 19 s3) (reg:SI 2 v0)))"},
                  {2}),
        MakeBlock(2, true,
                  {"(set (reg/i:SI 2 v0) (reg:SI 19 s3))", "(use (reg/i:SI 2 v0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    cfg.rpo_blocks[1].rtl_insns[1].has_explicit_call_fusage = true;
    cfg.rpo_blocks[1].rtl_insns[1].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 5)),
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 6)),
    };
    return cfg;
  };
  const RtlControlFlowGraph ft_pos = InvertFillEagerDelaySlots(make_call_ft_cfg(true), o2_mips1);
  EXPECT_EQ(ft_pos.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
      << ft_pos.FormatSummary();
  EXPECT_TRUE(std::any_of(
      ft_pos.rpo_blocks[1].instructions.begin(), ft_pos.rpo_blocks[1].instructions.end(),
      [](const std::string& s) {
        return s.find("(set (reg:SI 5 a1) (reg:SI 16 s0))") != std::string::npos;
      }))
      << ft_pos.FormatSummary();

  const RtlControlFlowGraph ft_neg = InvertFillEagerDelaySlots(make_call_ft_cfg(false), o2_mips1);
  EXPECT_NE(ft_neg.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
      << ft_neg.FormatSummary();

  // 2. M7 (`reorg.c:3316-3342, 3459-3460`): `SelectSchedAchievableEagerStolenPositions`
  //    provisionally unpacks a trailing simple `SEQUENCE` and scans past an insn
  //    conflicting with an earlier skipped store (`sw; lw t1, 0(t1)`) to sink
  //    a stolen slot into its `kSched2`-achievable position (positive), while
  //    stopping when `addu t2, a3, 1` is an independent eligible candidate (negative).
  auto make_skip_cfg = [](bool second_insn_conflicts_with_skipped) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 8 t0) "
                   "(const_int 0)) (label_ref L0) (pc)))) "
                   "(insn (set (reg:SI 8 t0) (const_int 5)))])"},
                  {2, 1}),
        MakeBlock(1, false,
                  {"(set (mem:SI (reg:SI 5 a1)) (reg:SI 9 t1))",
                   second_insn_conflicts_with_skipped
                       ? "(set (reg:SI 9 t1) (mem:SI (reg:SI 9 t1)))"
                       : "(set (reg:SI 10 t2) (plus:SI (reg:SI 7 a3) (const_int 1)))",
                   "(sequence [(jump_insn (set (pc) (label_ref L1))) "
                   "(insn (set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1))))])"},
                  {3}),
        MakeBlock(2, true, {"(set (reg:SI 2 v0) (const_int 0))"}, {3}),
        MakeBlock(3, true,
                  {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    return cfg;
  };
  const RtlControlFlowGraph skip_pos = InvertFillEagerDelaySlots(make_skip_cfg(true), o2_mips1);
  ASSERT_EQ(skip_pos.rpo_blocks[1].instructions.size(), 4u) << skip_pos.FormatSummary();
  EXPECT_EQ(skip_pos.rpo_blocks[1].instructions[2], "(set (reg:SI 8 t0) (const_int 5))")
      << skip_pos.FormatSummary();

  const RtlControlFlowGraph skip_neg = InvertFillEagerDelaySlots(make_skip_cfg(false), o2_mips1);
  ASSERT_EQ(skip_neg.rpo_blocks[1].instructions.size(), 4u) << skip_neg.FormatSummary();
  EXPECT_EQ(skip_neg.rpo_blocks[1].instructions[0], "(set (reg:SI 8 t0) (const_int 5))")
      << skip_neg.FormatSummary();

  // 3. M7 (`reorg.c:717, 3335-3337, 3459-3460`): memory conflict WITHOUT
  //    register overlap (`sw 0($a1), t1` followed by `lw t2, 0($a2)` — zero
  //    shared registers) triggers `PatternsConflictForReorg` so `li t0, 5`
  //    sinks past `lw t2, 0($a2)` (positive), while a volatile `sw/v` conflicts
  //    with `li t0, 5` per `reorg.c:717` and stops sinking (negative).
  auto make_mem_conflict_cfg = [](bool volatile_store) {
    RtlControlFlowGraph mem_cfg;
    mem_cfg.pass = RtlPassKind::kDbr;
    mem_cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 8 t0) "
                   "(const_int 0)) (label_ref L0) (pc)))) "
                   "(insn (set (reg:SI 8 t0) (const_int 5)))])"},
                  {2, 1}),
        MakeBlock(1, false,
                  {volatile_store ? "(set (mem/v:SI (reg:SI 5 a1)) (reg:SI 9 t1))"
                                  : "(set (mem:SI (reg:SI 5 a1)) (reg:SI 9 t1))",
                   "(set (reg:SI 10 t2) (mem:SI (reg:SI 6 a2)))",
                   "(sequence [(jump_insn (set (pc) (label_ref L1))) "
                   "(insn (set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 10 t2))))])"},
                  {3}),
        MakeBlock(2, true, {"(set (reg:SI 2 v0) (const_int 0))"}, {3}),
        MakeBlock(3, true,
                  {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    mem_cfg.rpo_blocks[1].has_trailing_barrier = true;
    return mem_cfg;
  };
  const RtlControlFlowGraph mem_pos =
      InvertFillEagerDelaySlots(make_mem_conflict_cfg(/*volatile_store=*/false), o2_mips1);
  ASSERT_EQ(mem_pos.rpo_blocks[1].instructions.size(), 4u) << mem_pos.FormatSummary();
  EXPECT_EQ(mem_pos.rpo_blocks[1].instructions[2], "(set (reg:SI 8 t0) (const_int 5))")
      << mem_pos.FormatSummary();

  const RtlControlFlowGraph vol_neg =
      InvertFillEagerDelaySlots(make_mem_conflict_cfg(/*volatile_store=*/true), o2_mips1);
  ASSERT_EQ(vol_neg.rpo_blocks[1].instructions.size(), 4u) << vol_neg.FormatSummary();
  EXPECT_EQ(vol_neg.rpo_blocks[1].instructions[0], "(set (reg:SI 8 t0) (const_int 5))")
      << vol_neg.FormatSummary();
}

TEST(InvertFillEagerDelaySlotsTest,
     SolePredTargetReloadStealSplitDiRecombineAndStrandedRegDeadTransfer) {
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile o2_gp64{.optimize_level = 2, .c_flags = {"-O2", "-mips3", "-mgp64"}};

  // 1. `IsSolePredTargetReloadSlotSteal` (`reorg.c:3684-3730`, `reload1.c:3606-3715`,
  //    `global.c:962-988`): conditional branch B0 (no prior active insns, sole pred
  //    of B2, `mostly_true_jump > 0`) holding non-annulled `(set t2 (const_int 7))`
  //    with `$v0` (`2`) free across B0..B2 unpacks as target-steal into B2 (positive);
  //    if B1 also branches to B2 (not sole pred) OR the slot is a reg-to-reg copy,
  //    it does NOT target-steal into B2 (negative).
  auto make_target_reload_cfg = [](bool sole_pred, bool reg_copy_slot) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    const std::string slot = reg_copy_slot ? "(set (reg:SI 10 t2) (reg:SI 16 s0))"
                                           : "(set (reg:SI 10 t2) (const_int 7))";
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 16 s0) "
                   "(const_int 0)) (label_ref L2) (pc)))) (insn " +
                   slot + ")])"},
                  {2, 1}),
        MakeBlock(1, false,
                  {"(set (reg:SI 2 v0) (const_int 1))",
                   sole_pred ? "(set (pc) (label_ref L3))" : "(set (pc) (label_ref L2))"},
                  {sole_pred ? 3u : 2u}),
        MakeBlock(2, true,
                  {"(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (reg:SI 10 t2)))",
                   "(set (reg:SI 2 v0) (reg:SI 17 s1))"},
                  {3}),
        MakeBlock(3, true,
                  {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    return cfg;
  };
  {
    const RtlControlFlowGraph pos = InvertFillEagerDelaySlots(
        make_target_reload_cfg(/*sole_pred=*/true, /*reg_copy_slot=*/false), o2_mips2);
    EXPECT_EQ(pos.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
        << pos.FormatSummary();
    EXPECT_TRUE(
        std::any_of(pos.rpo_blocks[2].instructions.begin(), pos.rpo_blocks[2].instructions.end(),
                    [](const std::string& s) {
                      return s.find("(set (reg:SI 10 t2) (const_int 7))") != std::string::npos;
                    }))
        << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg_multi = InvertFillEagerDelaySlots(
        make_target_reload_cfg(/*sole_pred=*/false, /*reg_copy_slot=*/false), o2_mips2);
    EXPECT_TRUE(std::none_of(
        neg_multi.rpo_blocks[2].instructions.begin(), neg_multi.rpo_blocks[2].instructions.end(),
        [](const std::string& s) {
          return s.find("(set (reg:SI 10 t2) (const_int 7))") != std::string::npos;
        }))
        << neg_multi.FormatSummary();
    const RtlControlFlowGraph neg_copy = InvertFillEagerDelaySlots(
        make_target_reload_cfg(/*sole_pred=*/true, /*reg_copy_slot=*/true), o2_mips2);
    EXPECT_TRUE(std::none_of(
        neg_copy.rpo_blocks[2].instructions.begin(), neg_copy.rpo_blocks[2].instructions.end(),
        [](const std::string& s) {
          return s.find("(set (reg:SI 10 t2) (reg:SI 16 s0))") != std::string::npos;
        }))
        << neg_copy.FormatSummary();
    // Negative 3 (B3): `$a0` read at `B2[0]` AND consumed by a `CALL`'s
    // `call_fusage` at `B2[1]` is ABI-pinned and must NOT target-steal into B2.
    RtlControlFlowGraph call_arg_cfg;
    call_arg_cfg.pass = RtlPassKind::kDbr;
    call_arg_cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 16 s0) "
                   "(const_int 0)) (label_ref L2) (pc)))) "
                   "(insn (set (reg:SI 4 a0) (const_int 7)))])"},
                  {2, 1}),
        MakeBlock(1, false, {"(set (reg:SI 2 v0) (const_int 1))", "(set (pc) (label_ref L3))"},
                  {3}),
        MakeBlock(2, true,
                  {"(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (reg:SI 4 a0)))",
                   "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
                   "(const_int 16))) (clobber (reg:SI 31 ra)) ] )"},
                  {3}),
        MakeBlock(3, true,
                  {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    call_arg_cfg.rpo_blocks[1].has_trailing_barrier = true;
    call_arg_cfg.rpo_blocks[2].rtl_insns[1].has_explicit_call_fusage = true;
    call_arg_cfg.rpo_blocks[2].rtl_insns[1].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
    };
    const RtlControlFlowGraph neg_call_arg = InvertFillEagerDelaySlots(call_arg_cfg, o2_mips2);
    EXPECT_TRUE(std::none_of(neg_call_arg.rpo_blocks[2].instructions.begin(),
                             neg_call_arg.rpo_blocks[2].instructions.end(),
                             [](const std::string& s) {
                               return s.find("(set (reg:SI 4 a0) (const_int 7))") !=
                                      std::string::npos;
                             }))
        << neg_call_arg.FormatSummary();
  }

  // 2. `TryRecombineGp32SplitDiFallthroughSteal` (`reorg.c:3300, 3380`, `mips.md:1781`):
  //    on GP32, a split `not:DI` delay slot `(set v0 (not:SI (subreg:SI (reg:DI s2) 0)))`
  //    recombines with `B1[0]` `(set v1 (not:SI s3))` into `(set (reg:DI 2 v0) (not:DI s2))`
  //    preserving `REG_DEAD` (positive); under `gp64=true`, when only a write
  //    clobbers `(reg:DI 2 v0)` (no `DI` read), or when partner word `s2` stays live,
  //    it respects exact read/liveness guards (negatives).
  auto make_split_di_cfg = []() {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 16 s0) "
                   "(const_int 0)) (label_ref L2) (pc)))) "
                   "(insn (set (reg:SI 2 v0) (not:SI (subreg:SI (reg:DI 18 s2) 0))))])"},
                  {2, 1}),
        MakeBlock(1, false,
                  {"(set (reg:SI 3 v1) (not:SI (reg:SI 19 s3))) "
                   "(expr_list:REG_DEAD (reg:SI 19 s3) (nil))",
                   "(use (reg/i:DI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
        MakeBlock(2, true,
                  {"(set (reg/i:DI 2 v0) (reg:DI 16 s0))", "(use (reg/i:DI 2 v0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    return cfg;
  };
  {
    const RtlControlFlowGraph pos = InvertFillEagerDelaySlots(make_split_di_cfg(), o2_mips2);
    EXPECT_EQ(pos.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
        << pos.FormatSummary();
    ASSERT_FALSE(pos.rpo_blocks[1].instructions.empty());
    // Only `s3` had a `REG_DEAD` note on the split insns (`s2` had none), so B2
    // emits partial `REG_DEAD (reg:SI 19 s3)` unless both words carry `REG_DEAD`.
    EXPECT_EQ(pos.rpo_blocks[1].instructions[0],
              "(set (reg:DI 2 v0) (not:DI (reg:DI 18 s2))) (expr_list:REG_DEAD (reg:SI 19 s3) "
              "(nil))")
        << pos.FormatSummary();
  }
  {
    // Both halves carry `REG_DEAD` and are dead after `B1[0]` -> full `REG_DEAD (reg:DI 18 s2)`.
    RtlControlFlowGraph both_dead_cfg = make_split_di_cfg();
    both_dead_cfg.rpo_blocks[0].instructions[0] =
        "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 16 s0) "
        "(const_int 0)) (label_ref L2) (pc)))) "
        "(insn (set (reg:SI 2 v0) (not:SI (subreg:SI (reg:DI 18 s2) 0))) "
        "(expr_list:REG_DEAD (reg:SI 18 s2) (nil)))])";
    both_dead_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const RtlControlFlowGraph both_pos = InvertFillEagerDelaySlots(both_dead_cfg, o2_mips2);
    EXPECT_EQ(both_pos.rpo_blocks[1].instructions[0],
              "(set (reg:DI 2 v0) (not:DI (reg:DI 18 s2))) (expr_list:REG_DEAD (reg:DI 18 s2) "
              "(nil))")
        << both_pos.FormatSummary();
    // Single-word death with partner word `s2` still read later in `B1` must NOT
    // promote to full `REG_DEAD (reg:DI 18 s2)`.
    RtlControlFlowGraph live_hi_cfg = both_dead_cfg;
    live_hi_cfg.rpo_blocks[1].instructions.insert(
        live_hi_cfg.rpo_blocks[1].instructions.begin() + 1,
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 18 s2) (const_int 1)))");
    live_hi_cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    const RtlControlFlowGraph partial_pos = InvertFillEagerDelaySlots(live_hi_cfg, o2_mips2);
    EXPECT_EQ(partial_pos.rpo_blocks[1].instructions[0],
              "(set (reg:DI 2 v0) (not:DI (reg:DI 18 s2))) (expr_list:REG_DEAD (reg:SI 19 s3) "
              "(nil))")
        << partial_pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg = InvertFillEagerDelaySlots(make_split_di_cfg(), o2_gp64);
    EXPECT_TRUE(
        std::none_of(neg.rpo_blocks[1].instructions.begin(), neg.rpo_blocks[1].instructions.end(),
                     [](const std::string& s) { return s.find("not:DI") != std::string::npos; }))
        << neg.FormatSummary();
    // Negative (B2): plain `SI` split ops whose destination pair is overwritten
    // by `(set (reg:DI 2 v0) ...)` (never read as `DI`) must NOT recombine.
    RtlControlFlowGraph write_only_cfg;
    write_only_cfg.pass = RtlPassKind::kDbr;
    write_only_cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 16 s0) "
                   "(const_int 0)) (label_ref L2) (pc)))) "
                   "(insn (set (reg:SI 2 v0) (not:SI (reg:SI 18 s2))))])"},
                  {2, 1}),
        MakeBlock(
            1, false,
            {"(set (reg:SI 3 v1) (not:SI (reg:SI 19 s3)))", "(set (reg/i:DI 2 v0) (reg:DI 16 s0))",
             "(use (reg/i:DI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
            {}),
        MakeBlock(2, true,
                  {"(set (reg/i:DI 2 v0) (reg:DI 16 s0))", "(use (reg/i:DI 2 v0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    const RtlControlFlowGraph neg_write = InvertFillEagerDelaySlots(write_only_cfg, o2_mips2);
    EXPECT_TRUE(std::none_of(
        neg_write.rpo_blocks[1].instructions.begin(), neg_write.rpo_blocks[1].instructions.end(),
        [](const std::string& s) { return s.find("not:DI") != std::string::npos; }))
        << neg_write.FormatSummary();
  }

  // 3. `TransferStrandedRegDeadToMovedInsn` (`reorg.c:3310-3460`, `flow.c:2504-2554`):
  //    verifies all three overwrite outcomes + negative:
  //    (i) disjoint dest -> full `REG_DEAD (reg:DI 4 a0)` transferred;
  //    (ii) partial-overlap dest `(set (reg:SI 5 a1) ...)` -> partial `REG_DEAD (reg:SI 4 a0)`
  //    only; (iii) full RMW dest -> stripped from branch, NOT attached to `B1[0]`; (iv) negative
  //    (slot does not read `a0`) -> stays on branch.
  auto make_dead_transfer_cfg = [](const std::string& jump_dead, const std::string& slot,
                                   const std::string& b1_use) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(
            0, false,
            {"(sequence [(jump_insn/u (set (pc) (if_then_else (eq:SI (subreg:SI (reg:DI 4 a0) "
             "1) (const_int 0)) (label_ref L2) (pc))) (expr_list:REG_DEAD " +
             jump_dead + " (nil))) (insn " + slot + ")])"},
            {2, 1}),
        MakeBlock(1, false,
                  {b1_use, "(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ])"},
                  {}),
        MakeBlock(2, true,
                  {"(set (reg/i:SI 2 v0) (reg:SI 16 s0))", "(use (reg/i:SI 2 v0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    return cfg;
  };
  {
    // (i) Disjoint dest (`t0`): full `REG_DEAD (reg:DI 4 a0)` transfers verbatim.
    const RtlControlFlowGraph pos_disjoint = InvertFillEagerDelaySlots(
        make_dead_transfer_cfg(
            "(reg:DI 4 a0)",
            "(set (reg:SI 8 t0) (xor:SI (subreg:SI (reg:DI 4 a0) 0) (reg:SI 16 s0)))",
            "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 8 t0) (reg:SI 18 s2)))"),
        o2_mips2);
    EXPECT_EQ(pos_disjoint.rpo_blocks[0].instructions.back().find("REG_DEAD"), std::string::npos)
        << pos_disjoint.FormatSummary();
    EXPECT_NE(pos_disjoint.rpo_blocks[1].instructions[0].find("REG_DEAD (reg:DI 4 a0)"),
              std::string::npos)
        << pos_disjoint.FormatSummary();
  }
  {
    // (ii) Partial-overlap dest (`a1`): only `REG_DEAD (reg:SI 4 a0)` emitted (no `DI`).
    const RtlControlFlowGraph pos_partial = InvertFillEagerDelaySlots(
        make_dead_transfer_cfg(
            "(reg:DI 4 a0)",
            "(set (reg:SI 5 a1) (xor:SI (subreg:SI (reg:DI 4 a0) 0) (reg:SI 16 s0)))",
            "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 5 a1) (reg:SI 18 s2)))"),
        o2_mips2);
    EXPECT_EQ(pos_partial.rpo_blocks[0].instructions.back().find("REG_DEAD"), std::string::npos)
        << pos_partial.FormatSummary();
    EXPECT_NE(pos_partial.rpo_blocks[1].instructions[0].find("REG_DEAD (reg:SI 4 a0)"),
              std::string::npos)
        << pos_partial.FormatSummary();
    EXPECT_EQ(pos_partial.rpo_blocks[1].instructions[0].find("REG_DEAD (reg:DI 4 a0)"),
              std::string::npos)
        << pos_partial.FormatSummary();
  }
  {
    // (iii) Full RMW dest (`a0` for `REG_DEAD (reg:SI 4 a0)`): stripped from branch, NOT on
    // `B1[0]`.
    const RtlControlFlowGraph pos_rmw = InvertFillEagerDelaySlots(
        make_dead_transfer_cfg("(reg:SI 4 a0)",
                               "(set (reg:SI 4 a0) (xor:SI (reg:SI 4 a0) (reg:SI 16 s0)))",
                               "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 4 a0) (reg:SI 18 s2)))"),
        o2_mips2);
    EXPECT_EQ(pos_rmw.rpo_blocks[0].instructions.back().find("REG_DEAD"), std::string::npos)
        << pos_rmw.FormatSummary();
    EXPECT_EQ(pos_rmw.rpo_blocks[1].instructions[0].find("REG_DEAD"), std::string::npos)
        << pos_rmw.FormatSummary();
  }
  {
    // (iv) Negative: slot does not read `a0`, so `REG_DEAD (reg:DI 4 a0)` stays on branch.
    const RtlControlFlowGraph neg = InvertFillEagerDelaySlots(
        make_dead_transfer_cfg("(reg:DI 4 a0)", "(set (reg:SI 5 a1) (const_int 5))",
                               "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 5 a1) (reg:SI 18 s2)))"),
        o2_mips2);
    EXPECT_NE(neg.rpo_blocks[0].instructions.back().find("REG_DEAD (reg:DI 4 a0)"),
              std::string::npos)
        << neg.FormatSummary();
  }
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     UnstealsGp32SplitDiSubregWordFromOwnFallthroughWithClobberAndTrailingSimpleSeq) {
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };

  // Positive (`reorg.c:3316-3388, 3691-3730`): when an empty-prefix conditional
  // branch `B0` carries `(set (subreg:SI (reg:DI 6 a2) 0) (const_int 0))` in
  // its non-annulled delay slot, its taken target `B2` stops
  // `fill_slots_from_thread` immediately (starts with a `CALL_INSN` / jump),
  // and its fallthrough `B1` leads with `(clobber (reg:DI 6 a2))` (skipped by
  // `reorg.c:3330-3331`), writes partner word `(subreg:SI (reg:DI 6 a2) 1)`,
  // consumes `(reg:DI 6 a2)`, and ends with a simple delay-slot `sequence`,
  // `InvertFillEagerDelaySlots` un-steals the word-0 zero-init into `B1`.
  // Negative: when `B1` does NOT write partner word 1 (or when `B0` has a
  // preceding non-note insn), the slot is NOT un-stolen from `B0`.
  auto build_cfg = [](bool ft_defines_partner_word, bool add_b0_prefix_insn,
                      bool read_only_partner_subreg = false) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    std::vector<std::string> b0_insns;
    if (add_b0_prefix_insn) {
      b0_insns.push_back("(set (reg:SI 9 t1) (const_int 3))");
    }
    b0_insns.push_back(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L2) (pc)))) "
        "(insn (set (subreg:SI (reg:DI 6 a2) 0) (const_int 0)))])");
    std::vector<std::string> b1_insns = {
        "(clobber (reg:DI 6 a2)) (insn_list:REG_LIBCALL (nil))",
        "(set (reg:SI 2 v0) (mem:SI (reg:SI 5 a1)))",
    };
    if (ft_defines_partner_word) {
      b1_insns.push_back(
          "(set (subreg:SI (reg:DI 6 a2) 1) (reg:SI 2 v0)) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
      if (read_only_partner_subreg) {
        b1_insns.push_back(
            "(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (subreg:SI (reg:DI 6 a2) 1))) "
            "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
      } else {
        b1_insns.push_back(
            "(set (reg:DI 8 t0) (xor:DI (reg:DI 8 t0) (reg:DI 6 a2))) "
            "(expr_list:REG_DEAD (reg:DI 6 a2) (nil))");
      }
    } else {
      b1_insns.push_back(
          "(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (reg:SI 2 v0))) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    }
    b1_insns.push_back("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:DI 8 t0))");
    b1_insns.push_back(
        "(sequence [(jump_insn (set (pc) (label_ref L3))) "
        "(insn (set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (reg:SI 4 a0))))])");

    cfg.rpo_blocks = {
        MakeBlock(0, false, std::move(b0_insns), {2, 1}),
        MakeBlock(1, false, std::move(b1_insns), {3}),
        MakeBlock(2, true,
                  {
                      "(set (pc) (if_then_else (eq:SI (reg:SI 16 s0) (const_int 0)) "
                      "(label_ref L3) (pc)))",
                  },
                  {3, 3}),
        MakeBlock(3, true,
                  {
                      "(set (reg/i:SI 2 v0) (reg:SI 10 t2))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[2].predecessors = {0};
    cfg.rpo_blocks[3].predecessors = {1, 2};
    return cfg;
  };

  {
    const RtlControlFlowGraph pos = InvertFillEagerDelaySlots(
        build_cfg(/*ft_defines_partner_word=*/true, /*add_b0_prefix_insn=*/false), o2_mips1);
    EXPECT_EQ(pos.rpo_blocks[0].instructions.back().find("(sequence "), std::string::npos)
        << "Expected GP32 split-DI word-0 slot to un-steal from B0:\n"
        << pos.FormatSummary();
    bool found_in_b1 = false;
    for (const std::string& insn : pos.rpo_blocks[1].instructions) {
      if (insn.find("(set (subreg:SI (reg:DI 6 a2) 0) (const_int 0))") != std::string::npos) {
        found_in_b1 = true;
        break;
      }
    }
    EXPECT_TRUE(found_in_b1) << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg_no_partner = InvertFillEagerDelaySlots(
        build_cfg(/*ft_defines_partner_word=*/false, /*add_b0_prefix_insn=*/false), o2_mips1);
    EXPECT_NE(neg_no_partner.rpo_blocks[0].instructions.back().find("(sequence "),
              std::string::npos)
        << neg_no_partner.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg_partner_subreg_only = InvertFillEagerDelaySlots(
        build_cfg(/*ft_defines_partner_word=*/true, /*add_b0_prefix_insn=*/false,
                  /*read_only_partner_subreg=*/true),
        o2_mips1);
    EXPECT_NE(neg_partner_subreg_only.rpo_blocks[0].instructions.back().find("(sequence "),
              std::string::npos)
        << "Reading only partner subreg (word 1) must not un-steal word 0:\n"
        << neg_partner_subreg_only.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg_prefix = InvertFillEagerDelaySlots(
        build_cfg(/*ft_defines_partner_word=*/true, /*add_b0_prefix_insn=*/true), o2_mips1);
    EXPECT_NE(neg_prefix.rpo_blocks[0].instructions.back().find("(sequence "), std::string::npos)
        << neg_prefix.FormatSummary();
  }
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     UnstealsOwnFallthroughSlotBeforeUnfilledTablejumpDispatchPositiveAndNegative) {
  // Mirrors `reorg.c:1700, 3633-3720` + `stmt.c:4991-5051`: when a range-check
  // conditional branch `B0` steals `(set v0 (ashift a0 2))` from its unfilled
  // `tablejump` dispatch fallthrough block `B1` (`!addr_vec_targets.empty()`),
  // `IsOwnFallthroughDeadOnTargetSteal` accepts `B1`'s unfilled tablejump tail
  // and un-steals `ashift` back into `B1` (positive). When `B1` instead ends in
  // an unfilled conditional jump (`addr_vec_targets.empty()`), `B0`'s slot is
  // NOT un-stolen (negative).
  const CompilationProfile mips1_o2{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };
  auto build_cfg = [](bool tablejump_fallthrough) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock b0 = MakeBlock(
        0, false,
        {
            "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 5 a1) (const_int 0)) "
            "(label_ref L3) (pc)))) "
            "(insn (set (reg:SI 2 v0) (ashift:SI (reg:SI 4 a0) (const_int 2))))])",
        },
        {3, 1});
    RtlBasicBlock b1;
    if (tablejump_fallthrough) {
      b1 = MakeBlock(1, false,
                     {
                         "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (symbol_ref:SI (\"L_tbl\"))))",
                         "(set (reg:SI 2 v0) (mem:SI (reg:SI 2 v0)))",
                         "(parallel[ (set (pc) (reg:SI 2 v0)) (use (label_ref L_tbl)) ] ) "
                         "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                     },
                     {2, 3});
      b1.addr_vec_targets = {2, 3};
    } else {
      b1 = MakeBlock(
          1, false,
          {
              "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))",
              "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L2) (pc))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
          },
          {2, 3});
    }
    RtlBasicBlock b2 = MakeBlock(2, true,
                                 {
                                     "(set (reg/i:SI 2 v0) (const_int 11))",
                                     "(use (reg/i:SI 2 v0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    RtlBasicBlock b3 = MakeBlock(3, true,
                                 {
                                     "(set (reg/i:SI 2 v0) (const_int 22))",
                                     "(use (reg/i:SI 2 v0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    return cfg;
  };

  const RtlControlFlowGraph pos =
      InvertFillEagerDelaySlots(build_cfg(/*tablejump_fallthrough=*/true), mips1_o2);
  EXPECT_EQ(pos.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
      << pos.FormatSummary();
  EXPECT_EQ(pos.rpo_blocks[1].instructions.front(),
            "(set (reg:SI 2 v0) (ashift:SI (reg:SI 4 a0) (const_int 2)))")
      << pos.FormatSummary();

  const RtlControlFlowGraph neg =
      InvertFillEagerDelaySlots(build_cfg(/*tablejump_fallthrough=*/false), mips1_o2);
  EXPECT_NE(neg.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
      << neg.FormatSummary();
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     UnstealsGp32BareSiDiHalfOnMostlyFalseFwdBranchPositiveAndNegative) {
  // Mirrors `reorg.c:3316-3388, 3691-3730` + `optabs.c:2485-2510` +
  // `final.c:1933, 2095-2107`: on GP32, a forward `mostly_false_fwd` branch
  // (`eq:CC_FP`) with prior non-candidate insns whose delay slot holds a bare
  // `(set (reg:SI 9 t1) (reg:SI 18 s2))` half of `t0:DI` whose partner half
  // `t0 = s2 >> 31` is defined and `(reg:DI 8 t0)` is consumed in the
  // fallthrough block un-steals `t1 = s2` into fallthrough (positive).
  // Negative 1: if fallthrough consumes only a non-`DImode` subreg of `t1`, do
  // NOT un-steal. Negative 2: if `t1` is live at `cond_target_b`, do NOT un-steal.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto build_cfg = [](bool consume_as_di, bool live_on_target) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock b0 = MakeBlock(
        0, false,
        {
            "(set (reg:CC_FP 67 $fcr31) (gt:CC_FP (reg:DF 52 $f20) (reg:DF 34 $f2)))",
            "(sequence [(jump_insn (set (pc) (if_then_else (eq:CC_FP (reg:CC_FP 67 $fcr31) "
            "(const_int 0)) (label_ref L2) (pc))) (expr_list:REG_DEAD (reg:CC_FP 67 $fcr31) "
            "(nil))) (insn (set (reg:SI 9 t1) (reg:SI 18 s2)))])",
        },
        {2, 1});
    RtlBasicBlock b1 = MakeBlock(
        1, false,
        {
            "(set (reg:SI 8 t0) (ashiftrt:SI (reg:SI 18 s2) (const_int 31)))",
            consume_as_di
                ? "(parallel[ (set (reg:DI 12 t4) (plus:DI (reg:DI 16 s0) (reg:DI 8 t0))) "
                  "(clobber (reg:SI 2 v0)) ] ) (expr_list:REG_DEAD (reg:DI 8 t0) (nil))"
                : "(set (reg:SI 2 v0) (zero_extend:SI (subreg:QI (reg:SI 9 t1) 0)))",
            "(set (reg/i:SI 2 v0) (reg:SI 12 t4))",
            "(use (reg/i:SI 2 v0))",
            "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
        },
        {});
    RtlBasicBlock b2 = MakeBlock(2, true,
                                 {
                                     live_on_target ? "(set (reg/i:SI 2 v0) (reg:SI 9 t1))"
                                                    : "(set (reg/i:SI 2 v0) (const_int 0))",
                                     "(use (reg/i:SI 2 v0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return cfg;
  };

  const RtlControlFlowGraph pos = InvertFillEagerDelaySlots(
      build_cfg(/*consume_as_di=*/true, /*live_on_target=*/false), o2_prof);
  EXPECT_EQ(pos.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
      << pos.FormatSummary();
  EXPECT_EQ(pos.rpo_blocks[1].instructions.front(), "(set (reg:SI 9 t1) (reg:SI 18 s2))")
      << pos.FormatSummary();

  const RtlControlFlowGraph neg_non_di = InvertFillEagerDelaySlots(
      build_cfg(/*consume_as_di=*/false, /*live_on_target=*/false), o2_prof);
  EXPECT_NE(neg_non_di.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
      << neg_non_di.FormatSummary();

  const RtlControlFlowGraph neg_live = InvertFillEagerDelaySlots(
      build_cfg(/*consume_as_di=*/true, /*live_on_target=*/true), o2_prof);
  EXPECT_NE(neg_live.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
      << neg_live.FormatSummary();
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     UnstealsGp32DiHalfInNonExitFallthroughWithLiveOutSuccessorB2) {
  // Mirrors `reorg.c:3316-3388` + `local-alloc.c:1317-1352` +
  // `optabs.c:2485-2526`: when a GP32 bare-`SImode` `DImode` half (`t1 = s2`)
  // is un-stolen into a non-exit fallthrough block `b1` whose `DImode` pair
  // `t0:DI` is live-out into successor `b2 > b1`,
  // `MaybeFoldGp32NoConflictInEagerCand` preserves full-CFG cross-block
  // liveness across `b2 > b1` while relocating `t1 = s2` into `div`'s latency
  // shadow at index 1 identically regardless of `(reg/v:SI ...)` on unrelated
  // block `b2` (zero CFG-wide `/v` toggle).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto build_cfg = [](bool b2_has_user_var) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock b0 = MakeBlock(
        0, false,
        {
            "(set (reg:CC_FP 67 $fcr31) (gt:CC_FP (reg:DF 52 $f20) (reg:DF 34 $f2)))",
            "(sequence [(jump_insn (set (pc) (if_then_else (eq:CC_FP (reg:CC_FP 67 $fcr31) "
            "(const_int 0)) (label_ref L3) (pc))) (expr_list:REG_DEAD (reg:CC_FP 67 $fcr31) "
            "(nil))) (insn (set (reg:SI 9 t1) (reg:SI 18 s2)))])",
        },
        {3, 1});
    RtlBasicBlock b1 =
        MakeBlock(1, false,
                  {
                      "(parallel[ (set (reg:SI 10 t2) (div:SI (reg:SI 6 a2) (reg:SI 8 t0))) "
                      "(set (reg:SI 12 t4) (mod:SI (reg:SI 6 a2) (reg:SI 8 t0))) "
                      "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) "
                      "(clobber (reg:SI 66 hilo)) ] ) "
                      "(expr_list:REG_DEAD (reg:SI 8 t0) "
                      "(expr_list:REG_UNUSED (reg:SI 12 t4) (nil)))",
                      "(set (reg:SI 8 t0) (ashiftrt:SI (reg:SI 18 s2) (const_int 31)))",
                      "(parallel[ (set (reg:DI 14 t6) (plus:DI (reg:DI 16 s0) (reg:DI 8 t0))) "
                      "(clobber (reg:SI 2 v0)) ] )",
                      "(set (reg:SI 11 t3) (plus:SI (reg:SI 10 t2) (const_int 1))) "
                      "(expr_list:REG_DEAD (reg:SI 10 t2) (nil))",
                      "(set (pc) (label_ref L2))",
                  },
                  {2});
    RtlBasicBlock b2 =
        MakeBlock(2, true,
                  {
                      b2_has_user_var ? "(set (mem:DI (reg/v:SI 5 a1)) (reg:DI 8 t0))"
                                      : "(set (mem:DI (reg:SI 5 a1)) (reg:DI 8 t0))",
                      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 11 t3) (reg:SI 14 t6)))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {});
    RtlBasicBlock b3 = MakeBlock(3, true,
                                 {
                                     "(set (reg/i:SI 2 v0) (const_int 0))",
                                     "(use (reg/i:SI 2 v0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    return cfg;
  };

  for (bool b2_has_user_var : {false, true}) {
    const RtlControlFlowGraph lifted =
        InvertFillEagerDelaySlots(build_cfg(b2_has_user_var), o2_prof);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
        << lifted.FormatSummary();
    ASSERT_EQ(lifted.rpo_blocks[1].instructions.size(), 6u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[1].instructions[1], "(set (reg:SI 9 t1) (reg:SI 18 s2))")
        << lifted.FormatSummary();
  }
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     ProvenanceRetainsMergedBlocksAcrossCoalesceEraseAndCaseT3Trampoline) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  // Part 1: Case T1 shared-target merge coalesces input blocks 2 (`pred_b`) and
  // 3 (`target_b`) into output block 2; provenance for output block 2 must
  // retain BOTH `{2, 3}` instead of dropping the erased block's provenance.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int "
                   "0)) (label_ref L0) (pc)))) (insn/s (set (reg:SI 2 v0) (const_int 5)))])"},
                  {3, 1}),
        MakeBlock(
            1, false,
            {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int "
             "0)) (label_ref L1) (pc)))) (insn (set (mem:SI (reg:SI 6 a2)) (const_int 0)))])"},
            {4, 2}),
        MakeBlock(2, false, {"(set (reg:SI 2 v0) (const_int 5))"}, {3}),
        MakeBlock(3, true,
                  {"(set (mem:SI (reg:SI 7 a3)) (reg:SI 2 v0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
        MakeBlock(4, true, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    BlockProvenance prov;
    const RtlControlFlowGraph lifted =
        InvertFillEagerDelaySlotsWithChoices(cfg, o2_prof, {}, 0, nullptr, &prov);
    ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
    ASSERT_EQ(prov.size(), 4u);
    EXPECT_EQ(prov[2], (absl::btree_set<size_t>{2, 3}));
    EXPECT_EQ(prov[3], (absl::btree_set<size_t>{4}));
  }

  // Part 2: Case T3 trampoline insert creates output block 3 from jumper `0`
  // targeting `2`; provenance for output block 3 must retain `{0, 2}` rather
  // than inheriting only an adjacent neighbor.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int "
                   "0)) (label_ref L0) (pc)))) (insn/s (set (reg:SI 2 v0) (const_int 5)))])"},
                  {2, 1}),
        MakeBlock(1, false,
                  {"(set (mem:SI (reg:SI 5 a1)) (const_int 0))",
                   "(set (reg:SI 2 v0) (mem:SI (reg:SI 5 a1)))"},
                  {2}),
        MakeBlock(2, true,
                  {"(set (mem:SI (reg:SI 7 a3)) (reg:SI 2 v0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    BlockProvenance prov;
    const RtlControlFlowGraph lifted =
        InvertFillEagerDelaySlotsWithChoices(cfg, o2_prof, {}, 0, nullptr, &prov);
    ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
    ASSERT_EQ(prov.size(), 4u);
    EXPECT_EQ(prov[3], (absl::btree_set<size_t>{0, 2}));
  }

  // Part 3: Case T2 non-erase target steal moves an annulled delay-slot insn
  // from jumper `0` into sole target `2`; `prov[2]` must retain `{0, 2}` so
  // downstream conflicts in `2` map back to `0` for Stage 0 `/v` CBJ.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(sequence [(jump_insn/u (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
                   "(const_int 0)) (label_ref L0) (pc)))) "
                   "(insn/s (set (reg:SI 2 v0) (mem:SI (reg:SI 5 a1))))])"},
                  {2, 1}),
        MakeBlock(1, false,
                  {"(set (reg/i:SI 2 v0) (const_int 0))", "(use (reg/i:SI 2 v0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
        MakeBlock(2, true,
                  {"(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))",
                   "(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    BlockProvenance prov;
    const RtlControlFlowGraph lifted =
        InvertFillEagerDelaySlotsWithChoices(cfg, o2_prof, {}, 0, nullptr, &prov);
    ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
    ASSERT_EQ(prov.size(), 3u);
    EXPECT_EQ(prov[2], (absl::btree_set<size_t>{0, 2})) << lifted.FormatSummary();
  }

  // Part 4: Fallthrough-thread non-erase move unpacks a delay-slot insn from
  // `0` into its own fallthrough block `1`; `prov[1]` must retain `{0, 1}`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 8 t0) "
                   "(const_int 0)) (label_ref L0) (pc)))) "
                   "(insn (set (reg:SI 8 t0) (const_int 5)))])"},
                  {2, 1}),
        MakeBlock(1, false,
                  {"(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 1)))",
                   "(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
        MakeBlock(2, true,
                  {"(set (reg/i:SI 2 v0) (const_int 0))", "(use (reg/i:SI 2 v0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    BlockProvenance prov;
    const RtlControlFlowGraph lifted =
        InvertFillEagerDelaySlotsWithChoices(cfg, o2_prof, {}, 0, nullptr, &prov);
    ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
    ASSERT_EQ(prov.size(), 3u);
    EXPECT_EQ(prov[1], (absl::btree_set<size_t>{0, 1})) << lifted.FormatSummary();
  }
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     OwnFallthroughFallbackRestoresNotelessStackSpillProducerWhenTargetCannotFill) {
  // Mirrors `reorg.c:3691-3714` (`fill_eager_delay_slots`): when a branch is
  // predicted taken (`mostly_true_jump > 0`, e.g. backward/non-forward or
  // equality-false vs `ne`), `B0` has no backward simple delay-slot candidate,
  // `cond_target_b` (`B2`) cannot fill the delay slot (starts with a call),
  // and `ft_blk` (`B1`) immediately consumes the delay-slot def in a note-less
  // stack spill store, `InvertFillEagerDelaySlots` restores the delay-slot insn
  // to the head of `B1` (positive). When `B2` has an eligible delay-slot insn
  // OR `B1`'s stack store carries `REG_DEAD`, it does NOT move it into `B1`
  // (negative).
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  auto run_case = [&](bool target_has_eligible_insn, bool ft_store_has_reg_dead) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    // Use `ne:SI ... (const_int 0)` forward jump (`mostly_true_jump` = 1) with
    // a preceding 2-word `DImode` move in `B0` so `B0` is non-empty
    // (`b_has_no_prior_insns == false`) and has no backward simple delay-slot
    // candidate (`length == 2` is ineligible for MIPS branch delay slots).
    RtlBasicBlock b0 = MakeBlock(
        0, false,
        {
            "(set (reg:DI 16 s0) (reg:DI 6 a2))",
            "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 5 a1) (const_int 0)) "
            "(label_ref L2) (pc)))) "
            "(insn (set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1))))])",
        },
        {2, 1});
    const std::string ft_store =
        ft_store_has_reg_dead
            ? "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 8 t0)) "
              "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))"
            : "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 8 t0))";
    RtlBasicBlock b1 = MakeBlock(1, false,
                                 {
                                     ft_store,
                                     "(set (reg:SI 9 t1) (const_int 1))",
                                 },
                                 {2});
    b1.predecessors = {0};

    std::vector<std::string> b2_insns;
    if (target_has_eligible_insn) {
      b2_insns.push_back("(set (reg:SI 10 t2) (const_int 5))");
    }
    b2_insns.push_back(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b2_insns.push_back("(use (reg/i:SI 2 v0))");
    b2_insns.push_back("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    RtlBasicBlock b2 = MakeBlock(2, true, std::move(b2_insns), {});
    b2.predecessors = {0, 1};

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return InvertFillEagerDelaySlots(cfg, o1_prof);
  };

  // Positive: target `B2` starts with a call (cannot fill) and `B1[0]` is a
  // note-less stack spill store -> delay slot restored to `B1[0]`.
  {
    const RtlControlFlowGraph pos =
        run_case(/*target_has_eligible_insn=*/false, /*ft_store_has_reg_dead=*/false);
    ASSERT_EQ(pos.rpo_blocks.size(), 3u);
    EXPECT_EQ(pos.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
        << pos.FormatSummary();
    ASSERT_GE(pos.rpo_blocks[1].instructions.size(), 2u);
    EXPECT_EQ(pos.rpo_blocks[1].instructions[0],
              "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))")
        << pos.FormatSummary();
  }

  // Negative 1: target `B2` has an eligible delay-slot insn -> fallback does NOT fire.
  {
    const RtlControlFlowGraph neg_target =
        run_case(/*target_has_eligible_insn=*/true, /*ft_store_has_reg_dead=*/false);
    ASSERT_EQ(neg_target.rpo_blocks.size(), 3u);
    EXPECT_NE(neg_target.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
        << neg_target.FormatSummary();
  }

  // Negative 2: `B1[0]` stack store carries `REG_DEAD` (not a note-less spill store).
  {
    const RtlControlFlowGraph neg_dead =
        run_case(/*target_has_eligible_insn=*/false, /*ft_store_has_reg_dead=*/true);
    ASSERT_EQ(neg_dead.rpo_blocks.size(), 3u);
    EXPECT_NE(neg_dead.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
        << neg_dead.FormatSummary();
  }

  // Positive 2 & Negative 3 (pre-steal fallthrough entry liveness under `-mips1`,
  // where `annul_false` is ineligible): a target insn defining `$4 a0` (in
  // `slot_reads`) IS live at pre-steal `B1` entry so `B2` CANNOT fill non-annulled
  // and fallback restores the slot to `B1[0]` (positive 2); a target insn defining
  // `$8 t0` (in `slot_defs \ slot_reads`) is DEAD at pre-steal `B1` entry so `B2`
  // CAN fill non-annulled and fallback does NOT fire (negative 3).
  const CompilationProfile o1_mips1{.optimize_level = 1, .c_flags = {"-O1", "-mips1"}};
  auto run_pre_steal_case = [&](const std::string& target_first_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock b0 = MakeBlock(
        0, false,
        {
            "(set (reg:DI 16 s0) (reg:DI 6 a2))",
            "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 5 a1) (const_int 0)) "
            "(label_ref L2) (pc)))) "
            "(insn (set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1))))])",
        },
        {2, 1});
    RtlBasicBlock b1 =
        MakeBlock(1, false,
                  {
                      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 8 t0))",
                      "(set (reg:SI 9 t1) (const_int 1))",
                  },
                  {2});
    b1.predecessors = {0};
    RtlBasicBlock b2 =
        MakeBlock(2, true,
                  {
                      target_first_insn,
                      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
                      "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {});
    b2.predecessors = {0, 1};
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return InvertFillEagerDelaySlots(cfg, o1_mips1);
  };
  {
    const RtlControlFlowGraph pos_slot_read =
        run_pre_steal_case("(set (reg:SI 4 a0) (const_int 7))");
    ASSERT_EQ(pos_slot_read.rpo_blocks.size(), 3u);
    EXPECT_EQ(pos_slot_read.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
        << pos_slot_read.FormatSummary();
    EXPECT_EQ(pos_slot_read.rpo_blocks[1].instructions[0],
              "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))")
        << pos_slot_read.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg_slot_def =
        run_pre_steal_case("(set (reg:SI 8 t0) (const_int 7))");
    ASSERT_EQ(neg_slot_def.rpo_blocks.size(), 3u);
    EXPECT_NE(neg_slot_def.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
        << neg_slot_def.FormatSummary();
  }
}

TEST(InvertFillEagerDelaySlotsTest, InvertsTargetLargeIntHiSlotStealPositiveAndNegative) {
  // Mirrors `reorg.c:3470-3600` (`fill_slots_from_thread` eager target steal) +
  // `config/mips/mips.md:3208-3221` (`movsi_internal` `large_int` `lui + ori`
  // split): when a conditional branch with `mostly_true_jump > 0` has no prior
  // simple delay-slot candidate, carries `lui` (`(set (reg:SI r) (const_int hi16))`)
  // in its non-annulled delay slot, `r` is dead on `fallthrough_b`, and sole-pred
  // `cond_target_b`'s first reference to `r` is the matching `ori`
  // (`(set r (ior r lo16))`), `IsTargetLargeIntHiSlotSteal` unpacks `lui` back
  // into `cond_target_b` (positive). When `r` is live on `fallthrough_b`
  // (negative 1) or `cond_target_b` consumes `r` via `plus:SI` rather than `ior:SI`
  // `lo16` (negative 2), the branch stays packed.
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  auto run_case = [&](bool live_on_ft, const std::string& target_consumer) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock b0 = MakeBlock(
        0, false,
        {
            "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) "
            "(label_ref L2) (pc)))) "
            "(insn (set (reg:SI 2 v0) (const_int 131072)))])",
        },
        {2, 1});
    RtlBasicBlock b1 =
        MakeBlock(1, false,
                  {
                      live_on_ft ? "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1)))"
                                 : "(set (reg/i:SI 2 v0) (reg:SI 5 a1))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {});
    b1.predecessors = {0};
    b1.has_trailing_barrier = true;
    RtlBasicBlock b2 = MakeBlock(2, true,
                                 {
                                     "(set (reg:SI 9 t1) (mem:SI (reg:SI 5 a1)))",
                                     target_consumer,
                                     "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 9 t1)))",
                                     "(use (reg/i:SI 2 v0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    b2.predecessors = {0};
    b2.has_trailing_barrier = true;
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return InvertFillEagerDelaySlots(cfg, o2_mips1);
  };

  // Positive: `v0` dead on fallthrough `B1` and `B2[1]` is `ior:SI v0, 4096`.
  {
    const RtlControlFlowGraph pos = run_case(
        /*live_on_ft=*/false, "(set (reg:SI 2 v0) (ior:SI (reg:SI 2 v0) (const_int 4096)))");
    ASSERT_EQ(pos.rpo_blocks.size(), 3u);
    EXPECT_EQ(pos.rpo_blocks[0].instructions[0].find("(sequence"), std::string::npos)
        << pos.FormatSummary();
    ASSERT_GE(pos.rpo_blocks[2].instructions.size(), 2u);
    EXPECT_EQ(pos.rpo_blocks[2].instructions[0], "(set (reg:SI 2 v0) (const_int 131072))")
        << pos.FormatSummary();
  }

  // Negative 1: `v0` live on fallthrough `B1` -> NOT a target-only `lui` steal.
  {
    const RtlControlFlowGraph neg_live = run_case(
        /*live_on_ft=*/true, "(set (reg:SI 2 v0) (ior:SI (reg:SI 2 v0) (const_int 4096)))");
    ASSERT_EQ(neg_live.rpo_blocks.size(), 3u);
    EXPECT_NE(neg_live.rpo_blocks[0].instructions[0].find("(sequence"), std::string::npos)
        << neg_live.FormatSummary();
  }

  // Negative 2: `B2[1]` uses `plus:SI` rather than `ior:SI` `lo16`.
  {
    const RtlControlFlowGraph neg_op = run_case(
        /*live_on_ft=*/false, "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 4096)))");
    ASSERT_EQ(neg_op.rpo_blocks.size(), 3u);
    EXPECT_NE(neg_op.rpo_blocks[0].instructions[0].find("(sequence"), std::string::npos)
        << neg_op.FormatSummary();
  }
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     RecombinesGp32SplitDiAddSubFallthroughStealPreservingFlagsAndGuardsMismatch) {
  const CompilationProfile gp32_o2{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips3", "-mgp32", "-mfp32", "-mcpu=r4000"}};

  auto build_cfg = [](bool is_sub, bool mismatch_carry_reg) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    const std::string op = is_sub ? "minus:SI" : "plus:SI";
    const std::string slot_insn =
        is_sub ? "(insn (set (reg:SI 4 a0) (ltu:SI (reg/v:SI 13 t5) (reg:SI 17 s1))))"
               : "(insn (set (reg:SI 3 v1) (plus:SI (reg/v:SI 13 t5) (reg:SI 17 s1))))";
    const std::string ft_first =
        is_sub ? "(set (reg:SI 3 v1) (minus:SI (reg/v:SI 13 t5) (reg:SI 17 s1)))"
               : "(set (reg:SI 4 a0) (ltu:SI (reg:SI 3 v1) (reg:SI 17 s1)))";
    const std::string carry_use = mismatch_carry_reg ? "(reg:SI 5 a1)" : "(reg:SI 4 a0)";
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 8 t0) (mem:SI (reg:SI 6 a2)))",
                      "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 8 t0) "
                      "(const_int 0)) (label_ref L0) (pc)))) " +
                          slot_insn + "])",
                  },
                  {2, 1}),
        MakeBlock(1, false,
                  {
                      ft_first,
                      "(set (reg:SI 2 v0) (" + op + " (reg/v:SI 12 t4) (reg:SI 16 s0)))",
                      "(set (reg:SI 2 v0) (" + op + " (reg:SI 2 v0) " + carry_use + "))",
                      "(set (mem:DI (reg:SI 7 a3)) (reg:DI 2 v0))",
                      "(set (pc) (label_ref L1))",
                  },
                  {3}),
        MakeBlock(2, true,
                  {
                      "(set (mem:DI (reg:SI 7 a3)) (reg/v:DI 12 t4))",
                  },
                  {3}),
        MakeBlock(3, true,
                  {
                      "(set (reg/i:SI 2 v0) (const_int 0))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    return cfg;
  };

  // Positive 1 (`reorg.c:3300, 3316-3388`, `mips.md:453-480`): GP32 split
  // `adddi3_internal_1` recombines into `plus:DI` and preserves `/v` on `t4`.
  {
    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(
        build_cfg(/*is_sub=*/false, /*mismatch_carry_reg=*/false), gp32_o2);
    ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(
        lifted.rpo_blocks[1].instructions[0].find("(plus:DI (reg/v:DI 12 t4) (reg:DI 16 s0))"),
        std::string::npos)
        << lifted.FormatSummary();
  }

  // Positive 2 (`mips.md:679-704`): GP32 split `subdi3_internal` recombines
  // into `minus:DI` and preserves `/v`.
  {
    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(
        build_cfg(/*is_sub=*/true, /*mismatch_carry_reg=*/false), gp32_o2);
    ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
    EXPECT_NE(
        lifted.rpo_blocks[1].instructions[0].find("(minus:DI (reg/v:DI 12 t4) (reg:DI 16 s0))"),
        std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative: mismatched carry register does NOT recombine into `plus:DI`.
  {
    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(
        build_cfg(/*is_sub=*/false, /*mismatch_carry_reg=*/true), gp32_o2);
    ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
    EXPECT_EQ(lifted.rpo_blocks[1].instructions[0].find("(plus:DI"), std::string::npos)
        << lifted.FormatSummary();
  }
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     Gp32SplitDiAddSubFallthroughStealGuardsAiGt0LiveAtTargetCommutedAddAndAllowsFpTmp) {
  const CompilationProfile gp32_o2{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips3", "-mgp32", "-mfp32", "-mcpu=r4000"}};

  auto build_cfg = [](bool prepend_trapping_mem, const std::string& cond_target_read,
                      const std::string& ltu_rhs, const std::string& tmp_reg,
                      bool frame_pointer_needed) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_pointer_needed = frame_pointer_needed;
    std::vector<std::string> ft_insns;
    if (prepend_trapping_mem) {
      ft_insns.push_back("(set (reg:SI 9 t1) (mem:SI (reg:SI 6 a2)))");
    }
    ft_insns.push_back("(set " + tmp_reg + " (ltu:SI (reg:SI 3 v1) " + ltu_rhs + "))");
    ft_insns.push_back("(set (reg:SI 2 v0) (plus:SI (reg:SI 12 t4) (reg:SI 16 s0)))");
    ft_insns.push_back("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) " + tmp_reg + "))");
    ft_insns.push_back("(set (mem:DI (reg:SI 7 a3)) (reg:DI 2 v0))");
    ft_insns.push_back("(set (pc) (label_ref L1))");
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 8 t0) (mem:SI (reg:SI 6 a2)))",
                      "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 8 t0) "
                      "(const_int 0)) (label_ref L0) (pc)))) "
                      "(insn (set (reg:SI 3 v1) (plus:SI (reg:SI 13 t5) (reg:SI 17 s1))))])",
                  },
                  {2, 1}),
        MakeBlock(1, false, std::move(ft_insns), {3}),
        MakeBlock(2, true, {"(set (mem:SI (reg:SI 7 a3)) " + cond_target_read + ")"}, {3}),
        MakeBlock(3, true,
                  {
                      "(set (reg/i:SI 2 v0) (const_int 0))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    return cfg;
  };

  auto block_has = [](const RtlBasicBlock& blk, absl::string_view needle) {
    return std::any_of(
        blk.instructions.begin(), blk.instructions.end(),
        [needle](const std::string& s) { return s.find(needle) != std::string::npos; });
  };

  // Positive control (`reorg.c:3316-3388`): `ai == 1` past a trapping `mem`
  // load with `{d_hi=$2, d_lo=$3, tmp=$4}` all dead at `cond_target_b`
  // recombines into `plus:DI` at `active[1]`.
  {
    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(
        build_cfg(/*prepend_trapping_mem=*/true, "(reg:SI 12 t4)", "(reg:SI 17 s1)",
                  "(reg:SI 4 a0)", /*frame_pointer_needed=*/false),
        gp32_o2);
    ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
    EXPECT_NE(lifted.rpo_blocks[1].instructions[1].find("(plus:DI (reg:DI 12 t4) (reg:DI 16 s0))"),
              std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative 1 (`reorg.c:595-597, 3375-3380`): when `ai > 0` and `d_hi` (`$2`)
  // is live at `cond_target_b`, the unsplit `PARALLEL` sets `d_hi` and cannot
  // be split by `fill_slots_from_thread`; must NOT recombine.
  {
    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(
        build_cfg(/*prepend_trapping_mem=*/true, "(reg:SI 2 v0)", "(reg:SI 17 s1)", "(reg:SI 4 a0)",
                  /*frame_pointer_needed=*/false),
        gp32_o2);
    ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
    EXPECT_FALSE(block_has(lifted.rpo_blocks[1], "(plus:DI")) << lifted.FormatSummary();
  }

  // Negative 2 (`reorg.c:595-597, 3375-3380`): when `ai > 0` and `tmp` (`$4`)
  // is live at `cond_target_b`, the unsplit `PARALLEL` clobbers `tmp`; must NOT
  // recombine.
  {
    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(
        build_cfg(/*prepend_trapping_mem=*/true, "(reg:SI 4 a0)", "(reg:SI 17 s1)", "(reg:SI 4 a0)",
                  /*frame_pointer_needed=*/false),
        gp32_o2);
    ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
    EXPECT_FALSE(block_has(lifted.rpo_blocks[1], "(plus:DI")) << lifted.FormatSummary();
  }

  // Negative 3 (`config/mips/mips.md:453-480`): commuted `r1_b == s1_hi + 1`
  // (`$13 t5`) mismatch does NOT recombine into `(plus:DI s1_hi s2_hi)`.
  {
    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(
        build_cfg(/*prepend_trapping_mem=*/false, "(reg:SI 12 t4)", "(reg:SI 13 t5)",
                  "(reg:SI 4 a0)", /*frame_pointer_needed=*/false),
        gp32_o2);
    ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
    EXPECT_FALSE(block_has(lifted.rpo_blocks[1], "(plus:DI")) << lifted.FormatSummary();
  }

  // Positive + Negative (`config/mips/mips.h:1186-1193, 1241`): `tmp == $30 fp`
  // is allowed when `!frame_pointer_needed` and rejected when
  // `frame_pointer_needed`.
  {
    const RtlControlFlowGraph pos = InvertFillEagerDelaySlots(
        build_cfg(/*prepend_trapping_mem=*/false, "(reg:SI 12 t4)", "(reg:SI 17 s1)",
                  "(reg:SI 30 fp)", /*frame_pointer_needed=*/false),
        gp32_o2);
    EXPECT_NE(pos.rpo_blocks[1].instructions[0].find("(clobber (reg:SI 30 fp))"), std::string::npos)
        << pos.FormatSummary();
    const RtlControlFlowGraph neg = InvertFillEagerDelaySlots(
        build_cfg(/*prepend_trapping_mem=*/false, "(reg:SI 12 t4)", "(reg:SI 17 s1)",
                  "(reg:SI 30 fp)", /*frame_pointer_needed=*/true),
        gp32_o2);
    EXPECT_FALSE(block_has(neg.rpo_blocks[1], "(plus:DI")) << neg.FormatSummary();
  }
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     RealignsUnpackedEagerNoConflictClobberOnGp32Sched2AndSkipsO1) {
  const CompilationProfile o2_gp32{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile o1_gp32{.optimize_level = 1, .c_flags = {"-O1", "-mips1"}};

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(clobber (reg:DI 18 s2)) (insn_list:REG_LIBCALL (nil))",
                    "(set (reg:SI 6 a2) (plus:SI (reg:SI 29 sp) (const_int 16)))",
                    "(set (reg:SI 8 t0) (mem/u:SI (reg:SI 6 a2)))",
                    "(set (subreg:SI (reg:DI 18 s2) 1) (reg:SI 8 t0)) "
                    "(expr_list:REG_NO_CONFLICT (reg:SI 8 t0) (nil))",
                    "(set (subreg:SI (reg:DI 18 s2) 0) (const_int 0)) "
                    "(expr_list:REG_NO_CONFLICT (reg:SI 8 t0) (nil))",
                    "(set (reg:SI 8 t0) (plus:SI (reg:SI 18 s2) (reg:SI 19 s3)))",
                    "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 8 t0) "
                    "(const_int 0)) (label_ref L0) (pc)))) "
                    "(insn (set (reg:SI 3 v1) (plus:SI (reg:SI 13 t5) (reg:SI 17 s1))))])",
                },
                {2, 1}),
      MakeBlock(1, false,
                {
                    "(set (reg:SI 4 a0) (ltu:SI (reg:SI 3 v1) (reg:SI 17 s1)))",
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 12 t4) (reg:SI 16 s0)))",
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0)))",
                    "(set (mem:DI (reg:SI 7 a3)) (reg:DI 2 v0))",
                    "(set (pc) (label_ref L1))",
                },
                {3}),
      MakeBlock(2, true,
                {
                    "(set (mem:DI (reg:SI 7 a3)) (reg:DI 18 s2))",
                },
                {3}),
      MakeBlock(3, true,
                {
                    "(set (reg/i:SI 2 v0) (const_int 0))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };

  auto find_clobber_idx = [](const RtlBasicBlock& blk) -> size_t {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find("(clobber (reg:DI 18 s2))") != std::string::npos) return i;
    }
    return std::string::npos;
  };

  // Positive (`optabs.c:2487-2523`, `sched.c:2373-2704`): under `-O2` GP32,
  // unpacking B0's final `SEQUENCE` triggers `RealignUnpackedEagerNoConflictClobbers`
  // so `(clobber (reg:DI 18 s2))` realigns from displaced index 0 to index 2.
  const RtlControlFlowGraph lifted_o2 = InvertFillEagerDelaySlots(cfg, o2_gp32);
  ASSERT_EQ(lifted_o2.rpo_blocks.size(), 4u);
  EXPECT_EQ(lifted_o2.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
      << lifted_o2.FormatSummary();
  EXPECT_EQ(find_clobber_idx(lifted_o2.rpo_blocks[0]), 2u) << lifted_o2.FormatSummary();

  // Negative: under `-O1` (`!RunsSched2`), the `CLOBBER` remains at index 0.
  const RtlControlFlowGraph lifted_o1 = InvertFillEagerDelaySlots(cfg, o1_gp32);
  ASSERT_EQ(lifted_o1.rpo_blocks.size(), 4u);
  EXPECT_EQ(find_clobber_idx(lifted_o1.rpo_blocks[0]), 0u) << lifted_o1.FormatSummary();
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     RecombinesGp32SplitDiAtRestoredBlockHeadsAndVerifiesLiveGccRightInverse) {
  const CompilationProfile mips2_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile mips3_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}};

  // Positive 1 (`reorg.c:2104-2111, 3294-3367` + `config/mips/mips.md:453-480, 1781-1790`):
  // B0 (`ne -> B2`) carries a non-annulled, non-`/s` merged target-steal slot
  // holding word 0 of `adddi3_internal_1` (`plus.lo`), while B1 (`eq -> B3`,
  // falling through to B2) cleared B0's `/s` via `redundant_insn` and fell back
  // to stealing word 0 of B3's `one_cmpldi2` (`not.hi`). Recombining both B2
  // (`plus:DI`) and B3 (`not:DI`) kills `$a0/$a1` at B2 so live GCC
  // `fill_eager_delay_slots` replays the exact non-annulled B0 sequence and B1
  // target-steal sequence bit-for-bit.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(sequence [(jump_insn (set (pc) (if_then_else "
                      "(ne:SI (subreg:SI (reg/v:DI 14 t6) 0) (const_int 0)) "
                      "(label_ref L0) (pc)))) "
                      "(insn (set (subreg:SI (reg:DI 4 a0) 1) "
                      "(plus:SI (subreg:SI (reg/v:DI 8 t0) 1) "
                      "(subreg:SI (reg/v:DI 16 s0) 1))))])",
                  },
                  {2, 1}),
        MakeBlock(1, false,
                  {
                      "(sequence [(jump_insn (set (pc) (if_then_else "
                      "(eq:SI (subreg:SI (reg/v:DI 14 t6) 1) (const_int 0)) "
                      "(label_ref L1) (pc))) "
                      "(expr_list:REG_DEAD (reg/v:DI 14 t6) (nil))) "
                      "(insn/s (set (subreg:SI (reg:DI 2 v0) 0) "
                      "(not:SI (subreg:SI (reg/v:DI 22 s6) 0))))])",
                  },
                  {3, 2}),
        MakeBlock(2, true,
                  {
                      "(set (reg:SI 2 v0) (ltu:SI (subreg:SI (reg:DI 4 a0) 1) "
                      "(subreg:SI (reg/v:DI 16 s0) 1)))",
                      "(set (subreg:SI (reg:DI 4 a0) 0) "
                      "(plus:SI (subreg:SI (reg/v:DI 8 t0) 0) "
                      "(subreg:SI (reg/v:DI 16 s0) 0)))",
                      "(set (subreg:SI (reg:DI 4 a0) 0) "
                      "(plus:SI (subreg:SI (reg:DI 4 a0) 0) (reg:SI 2 v0)))",
                      "(set (reg/i:DI 2 v0) (xor:DI (reg:DI 4 a0) (reg/v:DI 22 s6)))",
                      "(set (pc) (label_ref L2))",
                  },
                  {4}),
        MakeBlock(3, true,
                  {
                      "(set (subreg:SI (reg:DI 2 v0) 1) "
                      "(not:SI (subreg:SI (reg/v:DI 22 s6) 1)))",
                  },
                  {4}),
        MakeBlock(4, true,
                  {
                      "(use (reg/i:DI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(cfg, mips2_o2);
    ASSERT_EQ(lifted.rpo_blocks.size(), 5u) << lifted.FormatSummary();
    EXPECT_NE(
        lifted.rpo_blocks[2].instructions[0].find("(plus:DI (reg/v:DI 8 t0) (reg/v:DI 16 s0))"),
        std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[3].instructions[0].find("(not:DI (reg/v:DI 22 s6))"),
              std::string::npos)
        << lifted.FormatSummary();

    GccContext ctx;
    FunctionHooks hooks(&ctx);
    ctx.BeginFunction("recombine_merged_adddi_notdi");
    hooks.ApplyCompilationProfile(mips2_o2);
    regclass_init();
    ProductionFillEagerDelaySlotsProvider provider;
    RightInverseVerifier verifier(&ctx, &hooks, &provider);
    const RightInverseResult res = verifier.VerifyFillEagerDelaySlotsRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                             << lifted.FormatSummary() << "\nactual:\n"
                             << res.actual_summary;

    // Negative (GP64 `-mips3`): `!TARGET_64BIT` splitters do not fire, so
    // `RecombineGp32SplitDiAtRestoredBlockHeads` must NOT fold into `plus:DI`.
    const RtlControlFlowGraph lifted_gp64 = InvertFillEagerDelaySlots(cfg, mips3_o2);
    ASSERT_EQ(lifted_gp64.rpo_blocks.size(), 5u);
    EXPECT_EQ(lifted_gp64.rpo_blocks[2].instructions[0].find("(plus:DI"), std::string::npos)
        << lifted_gp64.FormatSummary();
  }

  // Positive 2 (`reorg.c:2104-2111, 3300` + `config/mips/mips.md:679-704, 1979-1990`):
  // Two consecutive branches B1 (non-`/s` `ltu`) and B2 (`/s` `sub.lo`,
  // redirecting past prefix B4 into B5) steal words 0 and 1 of `subdi3_internal`,
  // while B0 steals word 0 of `xordi3`. Recombining `minus:DI` and `xor:DI`
  // restores exact live-in sets so live GCC replays bit-for-bit.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(sequence [(jump_insn (set (pc) (if_then_else "
                      "(ne:SI (subreg:SI (reg/v:DI 10 t2) 0) (subreg:SI (reg/v:DI 12 t4) 0)) "
                      "(label_ref L2) (pc)))) "
                      "(insn/s (set (subreg:SI (reg:DI 2 v0) 0) "
                      "(xor:SI (subreg:SI (reg/v:DI 10 t2) 0) "
                      "(subreg:SI (reg/v:DI 12 t4) 0))))])",
                  },
                  {6, 1}),
        MakeBlock(1, false,
                  {
                      "(sequence [(jump_insn (set (pc) (if_then_else "
                      "(ne:SI (subreg:SI (reg/v:DI 10 t2) 0) (subreg:SI (reg/v:DI 14 t6) 0)) "
                      "(label_ref L0) (pc)))) "
                      "(insn (set (reg:SI 4 a0) (ltu:SI (subreg:SI (reg/v:DI 10 t2) 1) "
                      "(subreg:SI (reg/v:DI 12 t4) 1))))])",
                  },
                  {4, 2}),
        MakeBlock(2, false,
                  {
                      "(sequence [(jump_insn (set (pc) (if_then_else "
                      "(ne:SI (subreg:SI (reg/v:DI 10 t2) 1) (subreg:SI (reg/v:DI 14 t6) 1)) "
                      "(label_ref L1) (pc)))) "
                      "(insn/s (set (subreg:SI (reg:DI 2 v0) 1) "
                      "(minus:SI (subreg:SI (reg/v:DI 10 t2) 1) "
                      "(subreg:SI (reg/v:DI 12 t4) 1))))])",
                  },
                  {5, 3}),
        MakeBlock(3, false,
                  {
                      "(set (reg/i:DI 2 v0) (and:DI (reg/v:DI 10 t2) (reg/v:DI 12 t4)))",
                      "(set (pc) (label_ref L3))",
                  },
                  {7}),
        MakeBlock(4, true,
                  {
                      "(set (subreg:SI (reg:DI 2 v0) 1) "
                      "(minus:SI (subreg:SI (reg/v:DI 10 t2) 1) "
                      "(subreg:SI (reg/v:DI 12 t4) 1)))",
                  },
                  {5}),
        MakeBlock(5, true,
                  {
                      "(set (subreg:SI (reg:DI 2 v0) 0) "
                      "(minus:SI (subreg:SI (reg/v:DI 10 t2) 0) "
                      "(subreg:SI (reg/v:DI 12 t4) 0)))",
                      "(set (subreg:SI (reg:DI 2 v0) 0) "
                      "(minus:SI (subreg:SI (reg:DI 2 v0) 0) (reg:SI 4 a0)))",
                      "(set (reg/i:DI 2 v0) (ior:DI (reg:DI 2 v0) (reg/v:DI 14 t6)))",
                      "(set (pc) (label_ref L3))",
                  },
                  {7}),
        MakeBlock(6, true,
                  {
                      "(set (subreg:SI (reg:DI 2 v0) 1) "
                      "(xor:SI (subreg:SI (reg/v:DI 10 t2) 1) "
                      "(subreg:SI (reg/v:DI 12 t4) 1)))",
                      "(set (reg/i:DI 2 v0) (ior:DI (reg:DI 2 v0) (reg/v:DI 14 t6)))",
                  },
                  {7}),
        MakeBlock(7, true,
                  {
                      "(use (reg/i:DI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(cfg, mips2_o2);
    ASSERT_EQ(lifted.rpo_blocks.size(), 7u) << lifted.FormatSummary();
    EXPECT_NE(
        lifted.rpo_blocks[4].instructions[0].find("(minus:DI (reg/v:DI 10 t2) (reg/v:DI 12 t4))"),
        std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(
        lifted.rpo_blocks[5].instructions[0].find("(xor:DI (reg/v:DI 10 t2) (reg/v:DI 12 t4))"),
        std::string::npos)
        << lifted.FormatSummary();

    GccContext ctx;
    FunctionHooks hooks(&ctx);
    ctx.BeginFunction("recombine_subdi_xordi");
    hooks.ApplyCompilationProfile(mips2_o2);
    regclass_init();
    ProductionFillEagerDelaySlotsProvider provider;
    RightInverseVerifier verifier(&ctx, &hooks, &provider);
    const RightInverseResult res = verifier.VerifyFillEagerDelaySlotsRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                             << lifted.FormatSummary() << "\nactual:\n"
                             << res.actual_summary;
  }

  // Negative 1: An already-intact leading split `xordi3` (not reconstructed
  // from an eager delay-slot unpack) must NOT be recombined.
  {
    RtlControlFlowGraph intact_cfg;
    intact_cfg.pass = RtlPassKind::kDbr;
    intact_cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (subreg:SI (reg:DI 2 v0) 0) "
                      "(xor:SI (subreg:SI (reg/v:DI 10 t2) 0) "
                      "(subreg:SI (reg/v:DI 12 t4) 0)))",
                      "(set (subreg:SI (reg:DI 2 v0) 1) "
                      "(xor:SI (subreg:SI (reg/v:DI 10 t2) 1) "
                      "(subreg:SI (reg/v:DI 12 t4) 1)))",
                      "(use (reg/i:DI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(intact_cfg, mips2_o2);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions.size(), 4u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[0].find("(xor:DI"), std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative 2 (`optabs.c:2487-2523`): A restored `subreg:SI` pair guarded by
  // `(clobber (reg:DI ...)) (REG_LIBCALL)` and `REG_NO_CONFLICT` notes must NOT
  // be recombined into a plain `DI` op.
  {
    RtlControlFlowGraph nc_cfg;
    nc_cfg.pass = RtlPassKind::kDbr;
    nc_cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(sequence [(jump_insn/u (set (pc) (if_then_else "
                      "(ne:SI (reg:SI 6 a2) (const_int 0)) (label_ref L0) (pc)))) "
                      "(insn/s (set (subreg:SI (reg:DI 2 v0) 0) "
                      "(not:SI (subreg:SI (reg/v:DI 10 t2) 0))) "
                      "(expr_list:REG_NO_CONFLICT (reg/v:DI 10 t2) (nil)))])",
                  },
                  {2, 1}),
        MakeBlock(1, false,
                  {
                      "(set (reg/i:DI 2 v0) (reg/v:DI 12 t4))",
                      "(set (pc) (label_ref L1))",
                  },
                  {3}),
        MakeBlock(2, true,
                  {
                      "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))",
                      "(set (subreg:SI (reg:DI 2 v0) 1) "
                      "(not:SI (subreg:SI (reg/v:DI 10 t2) 1))) "
                      "(expr_list:REG_NO_CONFLICT (reg/v:DI 10 t2) (nil))",
                  },
                  {3}),
        MakeBlock(3, true,
                  {
                      "(use (reg/i:DI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(nc_cfg, mips2_o2);
    ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
    for (const std::string& s : lifted.rpo_blocks[2].instructions) {
      EXPECT_EQ(s.find("(not:DI"), std::string::npos) << lifted.FormatSummary();
    }
  }
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     VerifyFillEagerDelaySlotsRightInverseForwardsCompilationProfile) {
  const CompilationProfile o1_r4000{.optimize_level = 1,
                                    .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile o2_r4000{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // Positive 1 (`-O1 -mips2 -mcpu=r4000`): forwarding the `-O1` profile through
  // `RightInverseVerifier::VerifyFillEagerDelaySlotsRightInverse` prevents
  // `RealignUnpackedEagerNoConflictClobbers` from moving `(use (mem:DI ...))`
  // markers behind loads when `sched2` did not run.
  {
    RtlControlFlowGraph o1_cfg;
    o1_cfg.pass = RtlPassKind::kDbr;
    o1_cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 96))))",
                      "(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 104))))",
                      "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96))))",
                      "(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 104))))",
                      "(set (reg:SI 2 v0) (ltu:SI (reg:SI 9 t1) (reg:SI 10 t2)))",
                      "(sequence [(jump_insn/u (set (pc) (if_then_else "
                      "(ne:SI (reg:SI 2 v0) (const_int 0)) (label_ref L0) (pc))) "
                      "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))) "
                      "(insn/s (set (reg/v:SI 12 t4) (ior:SI (reg/v:SI 12 t4) (const_int 64))))])",
                  },
                  {2, 1}),
        MakeBlock(1, false,
                  {
                      "(set (reg/i:SI 2 v0) (reg/v:SI 12 t4))",
                      "(set (pc) (label_ref L1))",
                  },
                  {3}),
        MakeBlock(2, true,
                  {
                      "(set (reg/i:SI 2 v0) (plus:SI (reg/v:SI 12 t4) (const_int 1)))",
                  },
                  {3}),
        MakeBlock(3, true,
                  {
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    GccContext ctx;
    FunctionHooks hooks(&ctx);
    ctx.BeginFunction("eager_o1_use_mem_order");
    hooks.ApplyCompilationProfile(o1_r4000);
    regclass_init();
    ProductionFillEagerDelaySlotsProvider provider;
    RightInverseVerifier verifier(&ctx, &hooks, &provider);
    const RightInverseResult res = verifier.VerifyFillEagerDelaySlotsRightInverse(o1_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nactual:\n" << res.actual_summary;
  }

  // Positive 2 (`-O2 -mips2 -mcpu=r4000`) + Negative (`-O2 -mips1`):
  // An R4000 `sched2` block places `(clobber (reg:DI 2 v0)) (REG_LIBCALL)` at
  // index 1 after `lw a3, 8(sp)` (achievable with R4000 load latency 3, NOT
  // with R3000 `-mips1` load latency 2). Forwarding `o2_r4000` preserves index
  // 1 and passes live GCC right-inverse; `-O2 -mips1` relocates it to index 0.
  {
    RtlControlFlowGraph r4000_cfg;
    r4000_cfg.pass = RtlPassKind::kDbr;
    r4000_cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(sequence [(jump_insn (set (pc) (if_then_else "
                      "(ne:SI (reg/v:SI 2 v0) (reg:SI 25 t9)) (label_ref L0) (pc))) "
                      "(expr_list:REG_DEAD (reg/v:SI 2 v0) (nil))) "
                      "(insn/s (set (subreg:SI (reg:DI 2 v0) 0) (const_int 0)) "
                      "(expr_list:REG_NO_CONFLICT (reg/v:SI 7 a3) (nil)))])",
                  },
                  {2, 1}),
        MakeBlock(1, false,
                  {
                      "(set (subreg:SI (reg/v:DI 10 t2) 0) "
                      "(xor:SI (subreg:SI (reg/v:DI 10 t2) 0) "
                      "(subreg:SI (reg/v:DI 12 t4) 0)))",
                      "(sequence [(jump_insn (set (pc) (label_ref L1))) "
                      "(insn (set (subreg:SI (reg/v:DI 10 t2) 1) "
                      "(xor:SI (subreg:SI (reg/v:DI 10 t2) 1) "
                      "(subreg:SI (reg/v:DI 12 t4) 1))))])",
                  },
                  {3}),
        MakeBlock(2, true,
                  {
                      "(set (reg/v:SI 7 a3) (mem/s:SI (plus:SI (reg:SI 29 sp) (const_int 8))))",
                      "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))",
                      "(set (reg:SI 5 a1) (mem/s:SI (plus:SI (reg:SI 29 sp) (const_int 12))))",
                      "(set (reg:SI 4 a0) (mem/s:SI (plus:SI (reg:SI 29 sp) (const_int 4))))",
                      "(set (subreg:SI (reg:DI 2 v0) 1) (reg/v:SI 7 a3)) "
                      "(expr_list:REG_NO_CONFLICT (reg/v:SI 7 a3) (nil))",
                      "(parallel[ (set (reg/v:DI 10 t2) (minus:DI (reg/v:DI 10 t2) (reg:DI 2 v0))) "
                      "(clobber (reg:SI 6 a2)) ] ) "
                      "(expr_list:REG_DEAD (reg:DI 2 v0) "
                      "(expr_list:REG_UNUSED (reg:SI 6 a2) (nil)))",
                      "(set (reg:SI 4 a0) (xor:SI (reg:SI 4 a0) (const_int 85))) "
                      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                      "(set (mem/s:SI (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:SI 5 a1)) "
                      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                      "(set (mem/s:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (reg/v:SI 7 a3)) "
                      "(expr_list:REG_DEAD (reg/v:SI 7 a3) (nil))",
                      "(set (mem/s:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 4 a0)) "
                      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                  },
                  {3}),
        MakeBlock(3, true,
                  {
                      "(set (reg/i:DI 2 v0) (reg/v:DI 10 t2))",
                      "(use (reg/i:DI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    auto find_v0_clobber = [](const RtlBasicBlock& blk) -> size_t {
      for (size_t i = 0; i < blk.instructions.size(); ++i) {
        if (blk.instructions[i].find("(clobber (reg:DI 2 v0))") != std::string::npos) return i;
      }
      return std::string::npos;
    };
    const RtlControlFlowGraph lifted_r4000 = InvertFillEagerDelaySlots(r4000_cfg, o2_r4000);
    ASSERT_EQ(lifted_r4000.rpo_blocks.size(), 4u);
    EXPECT_EQ(find_v0_clobber(lifted_r4000.rpo_blocks[2]), 1u) << lifted_r4000.FormatSummary();

    const RtlControlFlowGraph lifted_mips1 = InvertFillEagerDelaySlots(r4000_cfg, o2_mips1);
    ASSERT_EQ(lifted_mips1.rpo_blocks.size(), 4u);
    EXPECT_EQ(find_v0_clobber(lifted_mips1.rpo_blocks[2]), 0u) << lifted_mips1.FormatSummary();

    GccContext ctx;
    FunctionHooks hooks(&ctx);
    ctx.BeginFunction("eager_r4000_clobber_order");
    hooks.ApplyCompilationProfile(o2_r4000);
    regclass_init();
    ProductionFillEagerDelaySlotsProvider provider;
    RightInverseVerifier verifier(&ctx, &hooks, &provider);
    const RightInverseResult res = verifier.VerifyFillEagerDelaySlotsRightInverse(r4000_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                             << lifted_r4000.FormatSummary() << "\nactual:\n"
                             << res.actual_summary;
  }
}

TEST(InvertFillEagerDelaySlotsTest,
     MergedTargetFallthroughChainRespectsCompetingFallthroughAndSlotLegality) {
  // Mirrors `reorg.c:3317-3377, 3660-3730`: `TryInvertMergedTargetFallthroughChain`
  // restores a non-annulled branch delay slot (`$t0 = 1`) back to `target_b`
  // (`B3`) across fallthrough chain `B0 -> B1 -> {B3, B2}` when `B1` has NO
  // competing eager delay candidate (positive), but MUST NOT invert when:
  // (1) `mostly_true_jump <= 0` and `B1` supplies a competing eligible eager
  //     candidate dead at `B3` (negative 1); or
  // (2) `B0`'s non-annulled delay slot defines `$t0` (non-empty `slot_defs`,
  //     live at `B3`) but is ineligible (`length == 2` large-int) or trapping
  //     (load or FP ALU, `reorg.c:3317-3377`; negatives 2a/2b/2c).
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto make_chain_cfg = [](const std::string& b0_slot, const std::string& b1_lead_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(
            0, false,
            {
                "(set (reg:SI 10 t2) (mem:SI (reg:SI 4 a0)))",
                std::string("(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 10 t2) "
                            "(const_int 0)) (label_ref L1) (pc)))) (insn ") +
                    b0_slot + ")])",
            },
            {3, 1}),
        MakeBlock(1, false,
                  {
                      b1_lead_insn,
                      "(set (pc) (if_then_else (ne:SI (reg:SI 5 a1) (const_int 0)) "
                      "(label_ref L1) (pc)))",
                  },
                  {3, 2}),
        MakeBlock(2, false,
                  {
                      "(set (reg/i:SI 2 v0) (reg:SI 9 t1))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
        MakeBlock(3, true,
                  {
                      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 6 a2)))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    return cfg;
  };

  // Positive: `B1` leads with a load (ineligible for delay slot), so `B1` has
  // no competing eager delay candidate -> `B0`'s `$t0 = 1` restores to `B3[0]`.
  {
    const RtlControlFlowGraph pos =
        InvertFillEagerDelaySlots(make_chain_cfg("(set (reg:SI 8 t0) (const_int 1))",
                                                 "(set (reg:SI 9 t1) (mem:SI (reg:SI 7 a3)))"),
                                  o2_mips2);
    ASSERT_EQ(pos.rpo_blocks.size(), 4u) << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[3].instructions[0], "(set (reg:SI 8 t0) (const_int 1))")
        << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[0].instructions.back(),
              "(set (pc) (if_then_else (eq:SI (reg:SI 10 t2) (const_int 0)) "
              "(label_ref L0) (pc)))")
        << pos.FormatSummary();
  }

  // Negative 1: `B1` leads with an eligible ALU insn `(set $t1 7)` dead at `B3`
  // while `mostly_true_jump <= 0` (`B0` branches forward with `eq` to a block
  // that does not fall through from `B1`'s branch, `reorg.c:3660-3730`): GCC
  // would have tried `B1` first, so `B0`'s `$t0 = 1` must NOT restore to `B3`.
  {
    const RtlControlFlowGraph neg_competing = InvertFillEagerDelaySlots(
        make_chain_cfg("(set (reg:SI 8 t0) (const_int 1))", "(set (reg:SI 9 t1) (const_int 7))"),
        o2_mips2);
    ASSERT_EQ(neg_competing.rpo_blocks.size(), 4u) << neg_competing.FormatSummary();
    EXPECT_NE(neg_competing.rpo_blocks[3].instructions[0], "(set (reg:SI 8 t0) (const_int 1))")
        << neg_competing.FormatSummary();
  }

  // Negative 2a: non-trapping `length == 2` large-int `(set $t0 0x12345678)`
  // passes `slot_defs.empty()` (reg 8 is live at `B3`) and fails
  // `!IsEligibleForMipsDelaySlot` -> `$t0` stays uninverted.
  {
    const RtlControlFlowGraph neg_large_int =
        InvertFillEagerDelaySlots(make_chain_cfg("(set (reg:SI 8 t0) (const_int 305419896))",
                                                 "(set (reg:SI 9 t1) (mem:SI (reg:SI 4 a0)))"),
                                  o2_mips2);
    ASSERT_EQ(neg_large_int.rpo_blocks.size(), 4u) << neg_large_int.FormatSummary();
    EXPECT_EQ(neg_large_int.rpo_blocks[3].instructions[0],
              "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 6 a2)))")
        << neg_large_int.FormatSummary();
    EXPECT_NE(neg_large_int.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
        << neg_large_int.FormatSummary();
  }

  // Negative 2b: trapping load `(set $t0 (mem:SI $a3))` passes
  // `slot_defs.empty()` (reg 8 is live at `B3`) and fails slot eligibility /
  // `PatternMayTrapForReorg` -> `$t0` stays uninverted.
  {
    const RtlControlFlowGraph neg_load =
        InvertFillEagerDelaySlots(make_chain_cfg("(set (reg:SI 8 t0) (mem:SI (reg:SI 7 a3)))",
                                                 "(set (reg:SI 9 t1) (mem:SI (reg:SI 4 a0)))"),
                                  o2_mips2);
    ASSERT_EQ(neg_load.rpo_blocks.size(), 4u) << neg_load.FormatSummary();
    EXPECT_EQ(neg_load.rpo_blocks[3].instructions[0],
              "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 6 a2)))")
        << neg_load.FormatSummary();
    EXPECT_NE(neg_load.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
        << neg_load.FormatSummary();
  }

  // Negative 2c: delay-slot-eligible (`length == 1, dslot == no`) yet trapping
  // FP ALU `(set (reg:SF 32 $f0) (plus:SF $f2 $f4))` passes both
  // `slot_defs.empty()` and `IsEligibleForMipsDelaySlot`, exclusively hitting
  // `PatternMayTrapForReorg` (`rtlanal.c:1613-1614`, `reorg.c:3376-3377`) ->
  // `$f0` stays uninverted.
  {
    RtlControlFlowGraph fp_cfg =
        make_chain_cfg("(set (reg:SF 32 $f0) (plus:SF (reg:SF 34 $f2) (reg:SF 36 $f4)))",
                       "(set (reg:SI 9 t1) (mem:SI (reg:SI 4 a0)))");
    fp_cfg.rpo_blocks[3].instructions[0] =
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 38 $f6)))";
    fp_cfg.rpo_blocks[3].instructions[1] = "(use (reg/i:SF 32 $f0))";
    const RtlControlFlowGraph neg_fp = InvertFillEagerDelaySlots(fp_cfg, o2_mips2);
    ASSERT_EQ(neg_fp.rpo_blocks.size(), 4u) << neg_fp.FormatSummary();
    EXPECT_EQ(neg_fp.rpo_blocks[3].instructions[0],
              "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 38 $f6)))")
        << neg_fp.FormatSummary();
    EXPECT_NE(neg_fp.rpo_blocks[0].instructions.back().find("(sequence"), std::string::npos)
        << neg_fp.FormatSummary();
  }
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     DeletedReturnCompensationSlotRestoresStolenReturnUseDeadNoteInAnyBlock) {
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o0_mips2{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  // Non-last block `B1` (`B2` follows!) ends in a `(return)` `SEQUENCE` whose
  // delay slot is opposite-arithmetic compensation for `B0`'s stolen `v0 += 1`.
  // When that compensation slot carries `(REG_DEAD (const_int 0))` at `-O2`,
  // standalone `InvertFillEagerDelaySlots` deletes the slot and restores
  // `(REG_DEAD (reg/i:SI 2 v0))` onto `B1`'s bare `(use (reg/i:SI 2 v0))`
  // (positive). When the slot has no `(const_int 0)` dead note or profile is
  // `-O0`, no `REG_DEAD` note is added (negatives).
  auto build_non_last_return_comp_cfg = [](bool has_const_zero_dead) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    const std::string comp_slot =
        has_const_zero_dead ? "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int -1))) "
                              "(expr_list:REG_DEAD (const_int 0) (nil)))"
                            : "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int -1))))";
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (reg:SI 2 v0) (reg:SI 4 a0))",
                   "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 5 a1) "
                   "(const_int 0)) (label_ref L1) (pc)))) "
                   "(insn/s (set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1))))])"},
                  {2, 1}),
        MakeBlock(1, false,
                  {"(use (reg/i:SI 2 v0))",
                   "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) " +
                       comp_slot + "])"},
                  {}),
        MakeBlock(2, true,
                  {"(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 3)))",
                   "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    cfg.rpo_blocks[2].has_trailing_barrier = true;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}}, {1, {2, 29, 31}}, {2, {2, 29, 31}}};
    for (auto& blk : cfg.rpo_blocks) {
      blk.SyncRtlInsnsFromInstructions();
    }
    return cfg;
  };

  {
    const RtlControlFlowGraph pos = InvertFillEagerDelaySlots(
        build_non_last_return_comp_cfg(/*has_const_zero_dead=*/true), o2_mips2);
    ASSERT_GE(pos.rpo_blocks.size(), 3u) << pos.FormatSummary();
    ASSERT_EQ(pos.rpo_blocks[1].instructions.size(), 2u) << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[1].instructions[0],
              "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))")
        << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[1].instructions[1], "(parallel[ (return) (use (reg:SI 31 ra)) ] )")
        << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg_no_note = InvertFillEagerDelaySlots(
        build_non_last_return_comp_cfg(/*has_const_zero_dead=*/false), o2_mips2);
    ASSERT_GE(neg_no_note.rpo_blocks.size(), 3u) << neg_no_note.FormatSummary();
    EXPECT_EQ(neg_no_note.rpo_blocks[1].instructions[0], "(use (reg/i:SI 2 v0))")
        << neg_no_note.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg_o0 = InvertFillEagerDelaySlots(
        build_non_last_return_comp_cfg(/*has_const_zero_dead=*/true), o0_mips2);
    ASSERT_GE(neg_o0.rpo_blocks.size(), 3u) << neg_o0.FormatSummary();
    EXPECT_EQ(neg_o0.rpo_blocks[1].instructions[0], "(use (reg/i:SI 2 v0))")
        << neg_o0.FormatSummary();
  }
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     PreservesLeadingLoopNoteOnTargetStealCaseT1PositiveAndNegative) {
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto make_cfg = [](bool with_leading_loop_note) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    std::vector<std::string> b2_insns;
    if (with_leading_loop_note) {
      b2_insns.push_back("(note NOTE_INSN_LOOP_BEG)");
    }
    b2_insns.push_back("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 1)))");
    b2_insns.push_back("(use (reg/i:SI 2 v0))");
    b2_insns.push_back("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
                   "(const_int 0)) (label_ref L1) (pc)))) "
                   "(insn/s (set (reg:SI 8 t0) (reg:SI 5 a1)))])"},
                  {2, 1}),
        MakeBlock(1, false, {"(set (reg:SI 8 t0) (reg:SI 5 a1))"}, {2}),
        MakeBlock(2, true, std::move(b2_insns), {}),
    };
    return cfg;
  };

  // Positive: with leading `(note NOTE_INSN_LOOP_BEG)` on `B2`, CaseT1 keeps
  // the loop note at index 0 and restores `(set (reg:SI 8 t0) (reg:SI 5 a1))`
  // immediately after it at index 1.
  {
    const RtlControlFlowGraph pos =
        InvertFillEagerDelaySlots(make_cfg(/*with_leading_loop_note=*/true), o2_mips2);
    ASSERT_EQ(pos.rpo_blocks.size(), 2u) << pos.FormatSummary();
    ASSERT_GE(pos.rpo_blocks[1].instructions.size(), 2u) << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[1].instructions[0], "(note NOTE_INSN_LOOP_BEG)")
        << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[1].instructions[1], "(set (reg:SI 8 t0) (reg:SI 5 a1))")
        << pos.FormatSummary();
  }

  // Contrast/Negative: without a leading note on `B2`, the restored stolen insn
  // lands directly at index 0.
  {
    const RtlControlFlowGraph neg =
        InvertFillEagerDelaySlots(make_cfg(/*with_leading_loop_note=*/false), o2_mips2);
    ASSERT_EQ(neg.rpo_blocks.size(), 2u) << neg.FormatSummary();
    ASSERT_FALSE(neg.rpo_blocks[1].instructions.empty()) << neg.FormatSummary();
    EXPECT_EQ(neg.rpo_blocks[1].instructions[0], "(set (reg:SI 8 t0) (reg:SI 5 a1))")
        << neg.FormatSummary();
  }
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     BlockHasPriorSimpleDelaySlotCandidateUsesPatternsConflictForReorg) {
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto make_cfg = [](bool prior_is_mem_store) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {prior_is_mem_store
                       ? "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 31 ra))"
                       : "(set (reg:SI 8 t0) (const_int 7))",
                   "(set (reg:SI 3 v1) (mem:SI (reg:SI 4 a0)))",
                   "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 3 v1) "
                   "(const_int 0)) (label_ref L2) (pc)))) "
                   "(insn (set (reg:SI 2 v0) (const_int 1)))])"},
                  {2, 1}),
        MakeBlock(1, false, {"(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 5)))"}, {3}),
        MakeBlock(2, true, {"(set (reg:SI 2 v0) (const_int 0))"}, {3}),
        MakeBlock(3, true,
                  {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 29, 31}}, {1, {2, 29, 31}}, {2, {29, 31}}, {3, {2, 29, 31}}};
    for (auto& blk : cfg.rpo_blocks) {
      blk.SyncRtlInsnsFromInstructions();
    }
    return cfg;
  };

  // Positive: `sw $ra, 16($sp)` conflicts with the intervening `lw $v1, 0($a0)`
  // under `PatternsConflictForReorg`, so `B0` has no prior simple delay-slot
  // candidate and `(set $v0 1)` is returned to fallthrough `B1`.
  {
    const RtlControlFlowGraph pos =
        InvertFillEagerDelaySlots(make_cfg(/*prior_is_mem_store=*/true), o2_mips2);
    ASSERT_EQ(pos.rpo_blocks.size(), 4u) << pos.FormatSummary();
    ASSERT_FALSE(pos.rpo_blocks[1].instructions.empty()) << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[1].instructions[0], "(set (reg:SI 2 v0) (const_int 1))")
        << pos.FormatSummary();
  }

  // Negative: an independent prior ALU insn `(set $t0 7)` IS a valid simple
  // delay-slot candidate in `B0`, blocking fallthrough steal into `B1`.
  {
    const RtlControlFlowGraph neg =
        InvertFillEagerDelaySlots(make_cfg(/*prior_is_mem_store=*/false), o2_mips2);
    ASSERT_EQ(neg.rpo_blocks.size(), 4u) << neg.FormatSummary();
    ASSERT_FALSE(neg.rpo_blocks[1].instructions.empty()) << neg.FormatSummary();
    EXPECT_NE(neg.rpo_blocks[1].instructions[0], "(set (reg:SI 2 v0) (const_int 1))")
        << neg.FormatSummary();
  }
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     IsOwnFallthroughDeadOnTargetStealAcceptsConsumerBeforeFilledEndJump) {
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto make_cfg = [](bool ft_reads_slot_before_end_jump) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    std::vector<std::string> b1_insns;
    if (ft_reads_slot_before_end_jump) {
      b1_insns.push_back("(set (reg:SI 8 t0) (plus:SI (reg:SI 2 v0) (const_int 3)))");
    } else {
      b1_insns.push_back("(set (reg:SI 8 t0) (const_int 3))");
    }
    b1_insns.push_back(
        "(sequence [(jump_insn (set (pc) (label_ref L3))) "
        "(insn (set (reg:SI 9 t1) (const_int 9)))])");
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
                   "(const_int 0)) (label_ref L2) (pc)))) "
                   "(insn (set (reg:SI 2 v0) (const_int 1)))])"},
                  {2, 1}),
        MakeBlock(1, false, std::move(b1_insns), {3}),
        MakeBlock(2, true,
                  {"(set (reg:SI 2 v0) (const_int 0))", "(set (reg:SI 8 t0) (const_int 0))",
                   "(set (reg:SI 9 t1) (const_int 0))"},
                  {3}),
        MakeBlock(3, true,
                  {"(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1)))",
                   "(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 29, 31}}, {1, {2, 29, 31}}, {2, {29, 31}}, {3, {8, 9, 29, 31}}};
    for (auto& blk : cfg.rpo_blocks) {
      blk.SyncRtlInsnsFromInstructions();
    }
    return cfg;
  };

  // Positive: `B1` consumes `$v0` strictly before its trailing filled end jump
  // (`ft_consumer_idx + 1 < ft_blk.instructions.size()`), so `(set $v0 1)` is
  // returned to `B1[0]`.
  {
    const RtlControlFlowGraph pos =
        InvertFillEagerDelaySlots(make_cfg(/*ft_reads_slot_before_end_jump=*/true), o2_mips2);
    ASSERT_EQ(pos.rpo_blocks.size(), 4u) << pos.FormatSummary();
    ASSERT_FALSE(pos.rpo_blocks[1].instructions.empty()) << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[1].instructions[0], "(set (reg:SI 2 v0) (const_int 1))")
        << pos.FormatSummary();
  }

  // Negative: when `B1` does not read `$v0` before its filled end jump,
  // `(set $v0 1)` is NOT returned to `B1[0]`.
  {
    const RtlControlFlowGraph neg =
        InvertFillEagerDelaySlots(make_cfg(/*ft_reads_slot_before_end_jump=*/false), o2_mips2);
    ASSERT_EQ(neg.rpo_blocks.size(), 4u) << neg.FormatSummary();
    ASSERT_FALSE(neg.rpo_blocks[1].instructions.empty()) << neg.FormatSummary();
    EXPECT_NE(neg.rpo_blocks[1].instructions[0], "(set (reg:SI 2 v0) (const_int 1))")
        << neg.FormatSummary();
  }
}

TEST(InvertFillEagerDelaySlotsUnitTest,
     PrependLoopVtopAndBegRelocatesExistingLeadingLoopBegWithoutDuplicating) {
  // Mirrors `stmt.c:2171` + `reorg.c:1359-1363` + `flow.c:434-444`: when
  // `hdr_b` already carries a balanced leading `(note NOTE_INSN_LOOP_BEG)`
  // (paired with `(note NOTE_INSN_LOOP_END)` on the exit block), relocating it
  // ahead of `hdr_b`'s `CODE_LABEL` must NOT emit a duplicate `LOOP_BEG` /
  // `LOOP_END` pair that would inflate `basic_block_loop_depth` (positive).
  // Without existing loop notes on `hdr_b`, a single fresh `LOOP_BEG` /
  // `LOOP_END` pair is still emitted (contrast).
  auto run_case = [](bool with_existing_loop_notes) {
    RtlControlFlowGraph loop_cfg;
    loop_cfg.pass = RtlPassKind::kDbr;
    std::vector<std::string> b1_insns;
    if (with_existing_loop_notes) b1_insns.push_back("(note NOTE_INSN_LOOP_BEG)");
    b1_insns.push_back("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))");
    b1_insns.push_back(
        "(sequence [(jump_insn (set (pc) (if_then_else (gt:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L0) (pc)))) "
        "(insn/s (set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 3))))])");
    std::vector<std::string> b2_insns;
    if (with_existing_loop_notes) b2_insns.push_back("(note NOTE_INSN_LOOP_END)");
    b2_insns.push_back("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int -3)))");
    b2_insns.push_back("(use (reg/i:SI 2 v0))");
    b2_insns.push_back("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    loop_cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (reg:SI 2 v0) (const_int 0))",
                   "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 3)))"},
                  {1}),
        MakeBlock(1, true, std::move(b1_insns), {1, 2}),
        MakeBlock(2, false, std::move(b2_insns), {}),
    };
    const RtlControlFlowGraph lifted = InvertFillEagerDelaySlots(loop_cfg);
    int beg_cnt = 0;
    int end_cnt = 0;
    for (const auto& blk : lifted.rpo_blocks) {
      for (const std::string& s : blk.instructions) {
        if (s == "(note NOTE_INSN_LOOP_BEG)") ++beg_cnt;
        if (s == "(note NOTE_INSN_LOOP_END)") ++end_cnt;
      }
    }
    return std::make_tuple(lifted, beg_cnt, end_cnt);
  };

  {
    const auto [pos, beg_cnt, end_cnt] = run_case(/*with_existing_loop_notes=*/true);
    EXPECT_EQ(beg_cnt, 1) << pos.FormatSummary();
    EXPECT_EQ(end_cnt, 1) << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[0].instructions.back(), "(note NOTE_INSN_LOOP_BEG)")
        << pos.FormatSummary();
  }
  {
    const auto [contrast, beg_cnt, end_cnt] = run_case(/*with_existing_loop_notes=*/false);
    EXPECT_EQ(beg_cnt, 1) << contrast.FormatSummary();
    EXPECT_EQ(end_cnt, 1) << contrast.FormatSummary();
    EXPECT_EQ(contrast.rpo_blocks[0].instructions.back(), "(note NOTE_INSN_LOOP_BEG)")
        << contrast.FormatSummary();
  }
}

}  // namespace
}  // namespace rom_nom_nom::lifter
