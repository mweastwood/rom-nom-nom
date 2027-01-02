#include "lifter/invert_fill_simple_delay_slots.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "core/round_trip_test_cases.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/right_inverse_verifier.h"
#include "gcc_harness/shared_corpus_trace_loader.h"
#include "gcc_harness/subfunction_inverse_provider.h"
#include "gtest/gtest.h"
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

class ProductionFillSimpleDelaySlotsProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertFillSimpleDelaySlots(
      const RtlControlFlowGraph& dbr_simple_cfg_x) const override {
    return ::rom_nom_nom::lifter::InvertFillSimpleDelaySlots(dbr_simple_cfg_x);
  }

  RtlControlFlowGraph InvertFillSimpleDelaySlots(const RtlControlFlowGraph& dbr_simple_cfg_x,
                                                 const CompilationProfile& profile) const override {
    return ::rom_nom_nom::lifter::InvertFillSimpleDelaySlots(dbr_simple_cfg_x, profile);
  }
};

class FillSimpleDelaySlotsCorpusTest : public ::testing::TestWithParam<RoundTripTestCase> {
 protected:
  static void SetUpTestSuite() {
    ctx = new GccContext();
    hooks = new FunctionHooks(ctx);
    provider = new ProductionFillSimpleDelaySlotsProvider();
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
  static ProductionFillSimpleDelaySlotsProvider* provider;
  static RightInverseVerifier* verifier;
};

GccContext* FillSimpleDelaySlotsCorpusTest::ctx = nullptr;
FunctionHooks* FillSimpleDelaySlotsCorpusTest::hooks = nullptr;
ProductionFillSimpleDelaySlotsProvider* FillSimpleDelaySlotsCorpusTest::provider = nullptr;
RightInverseVerifier* FillSimpleDelaySlotsCorpusTest::verifier = nullptr;

TEST_P(FillSimpleDelaySlotsCorpusTest, RoundTrip2480Cases) {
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
    if (snap.subfunction_id != SubfunctionId::kFillSimpleDelaySlots) {
      continue;
    }
    found_snapshot = true;
    const RightInverseResult res = verifier->VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << "kFillSimpleDelaySlots boundary mismatch for " << tc.test_name
                             << ": " << res.diff_detail << "\npre_state:\n"
                             << snap.pre_state.FormatSummary() << "\nlifted:\n"
                             << InvertFillSimpleDelaySlots(snap.post_state).FormatSummary()
                             << "\nexpected:\n"
                             << res.expected_summary << "\nactual:\n"
                             << res.actual_summary;
  }
  EXPECT_TRUE(found_snapshot) << "Missing kFillSimpleDelaySlots snapshot for " << tc.test_name;
}

INSTANTIATE_TEST_SUITE_P(SharedRoundTripSuite, FillSimpleDelaySlotsCorpusTest,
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
  blk.SyncRtlInsnsFromInstructions();
  blk.successors = std::move(successors);
  return blk;
}

void EnsureMips2TargetConfigured(FunctionHooks* hooks) {
  RtlControlFlowGraph dummy;
  hooks->ExecuteSubfunctionBoundary(SubfunctionId::kFillSimpleDelaySlots, dummy, {}, 2,
                                    {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"});
}

// Enumerates all single-site `ChoicePoint` alternatives emitted by
// `InvertFillSimpleDelaySlotsWithChoices` (always starting with `alt = 0`).
std::vector<RtlControlFlowGraph> EnumerateSimpleDelaySlotAlternatives(
    const RtlControlFlowGraph& cfg, const CompilationProfile& profile,
    std::vector<ChoicePoint>* out_choices = nullptr) {
  std::vector<ChoicePoint> choices;
  std::vector<RtlControlFlowGraph> results;
  results.push_back(InvertFillSimpleDelaySlotsWithChoices(cfg, profile, {}, 0, &choices));
  if (choices.size() == 1) {
    for (size_t alt = 1; alt < choices[0].num_alternatives; ++alt) {
      StageAssignments asgn;
      asgn[choices[0].choice_id] = alt;
      results.push_back(InvertFillSimpleDelaySlotsWithChoices(cfg, profile, asgn, 0, nullptr));
    }
  }
  if (out_choices != nullptr) {
    *out_choices = std::move(choices);
  }
  return results;
}

TEST(InvertFillSimpleDelaySlotsUnitTest, UnpacksJumpDelaySlotAndVerifiesRightInverse) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int "
                 "0)) (label_ref L0) (pc)))) (insn (set (reg:SI 2 v0) (const_int 7)))])"},
                {2, 1}),
      MakeBlock(1, false,
                {"(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) (insn (set "
                 "(reg:SI 2 v0) (const_int 1)))])"},
                {}),
      MakeBlock(2, true, {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
  };

  const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(cfg);
  EXPECT_EQ(lifted.pass, RtlPassKind::kJump2);
  ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
  ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 2u);
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[0], "(set (reg:SI 2 v0) (const_int 7))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[1],
            "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
  ASSERT_EQ(lifted.rpo_blocks[1].instructions.size(), 2u);
  EXPECT_EQ(lifted.rpo_blocks[1].instructions[0], "(set (reg:SI 2 v0) (const_int 1))");
  EXPECT_EQ(lifted.rpo_blocks[1].instructions[1], "(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  EnsureMips2TargetConfigured(&hooks);
  ProductionFillSimpleDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res = verifier.VerifyFillSimpleDelaySlotsRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST(InvertFillSimpleDelaySlotsUnitTest, UnpacksCallAndJumpDelaySlotsAndVerifiesRightInverse) {
  RtlControlFlowGraph call_cfg;
  call_cfg.pass = RtlPassKind::kDbr;
  call_cfg.rpo_blocks = {
      MakeBlock(
          0, false,
          {"(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI "
           "(\"helper\"))) (const_int 0))) (clobber (reg:SI 31 ra)) ] )) (insn (set (reg:SI 4 "
           "a0) (const_int 42)))])",
           "(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
          {}),
  };
  call_cfg.rpo_blocks[0].rtl_insns[0].has_explicit_call_fusage = true;
  call_cfg.rpo_blocks[0].rtl_insns[0].call_fusage = {
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
  };

  const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(call_cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
  ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 4u);
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[0], "(set (reg:SI 4 a0) (const_int 42))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[1],
            "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"helper\"))) (const_int "
            "0))) (clobber (reg:SI 31 ra)) ] )");

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  EnsureMips2TargetConfigured(&hooks);
  ProductionFillSimpleDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  SubfunctionBoundarySnapshot snap;
  snap.subfunction_id = SubfunctionId::kFillSimpleDelaySlots;
  snap.optimize_level = 2;
  snap.c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"};
  snap.pre_state = lifted;
  snap.post_state = call_cfg;
  const RightInverseResult boundary_res = verifier.VerifySubfunctionBoundaryRightInverse(snap);
  EXPECT_TRUE(boundary_res.matches) << boundary_res.diff_detail;

  // Also verify via `VerifyFillSimpleDelaySlotsRightInverse` on a jump sequence
  // following a call in the same block.
  RtlControlFlowGraph jump_after_call_cfg;
  jump_after_call_cfg.pass = RtlPassKind::kDbr;
  jump_after_call_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"helper\"))) "
                 "(const_int 0))) (clobber (reg:SI 31 ra)) ] )",
                 "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) (insn (set "
                 "(reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1))))])"},
                {}),
  };
  jump_after_call_cfg.rpo_blocks[0].rtl_insns[0].has_explicit_call_fusage = true;
  jump_after_call_cfg.rpo_blocks[0].rtl_insns[0].call_fusage.clear();
  const RightInverseResult jump_res =
      verifier.VerifyFillSimpleDelaySlotsRightInverse(jump_after_call_cfg);
  EXPECT_TRUE(jump_res.matches) << jump_res.diff_detail;
}

TEST(InvertFillSimpleDelaySlotsUnitTest, PreservesSlotRegDeadNotesAndVerifiesRightInverse) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int "
                 "0)) (label_ref L0) (pc)))) (insn (set (reg:SI 2 v0) (reg:SI 5 a1)) "
                 "(expr_list:REG_DEAD (const_int 0) (nil)))])"},
                {2, 1}),
      MakeBlock(1, false, {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
      MakeBlock(2, true, {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
  };

  const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
  ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 2u);
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[0],
            "(set (reg:SI 2 v0) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  EnsureMips2TargetConfigured(&hooks);
  ProductionFillSimpleDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res = verifier.VerifyFillSimpleDelaySlotsRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST(InvertFillSimpleDelaySlotsUnitTest, OptimizeSkipReconstructsFallthroughBlock) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))",
                 "(sequence [(jump_insn/u (set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int "
                 "0)) (label_ref L0) (pc)))) (insn/s (set (reg:SI 2 v0) (const_int 1)))])"},
                {1, 1}),
      MakeBlock(1, true, {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
  };

  const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
  EXPECT_EQ(lifted.rpo_blocks[0].instructions.back(),
            "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
  EXPECT_EQ(lifted.rpo_blocks[0].successors, (std::vector<size_t>{2, 1}));
  ASSERT_EQ(lifted.rpo_blocks[1].instructions.size(), 1u);
  EXPECT_EQ(lifted.rpo_blocks[1].instructions[0], "(set (reg:SI 2 v0) (const_int 1))");
  EXPECT_EQ(lifted.rpo_blocks[1].successors, (std::vector<size_t>{2}));
  EXPECT_TRUE(lifted.rpo_blocks[2].has_label);

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  EnsureMips2TargetConfigured(&hooks);
  ProductionFillSimpleDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res = verifier.VerifyFillSimpleDelaySlotsRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST(InvertFillSimpleDelaySlotsUnitTest, OptimizeSkipOverUnconditionalJumpToSameTarget) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))",
                 "(sequence [(jump_insn/u (set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int "
                 "0)) (label_ref L1) (pc)))) (insn/s (set (reg:SI 2 v0) (const_int 9)))])"},
                {3, 1}),
      MakeBlock(1, false, {"(note NOTE_INSN_LOOP_CONT)", "(set (pc) (label_ref L1))"}, {3}),
      MakeBlock(2, true,
                {"(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) (insn (set "
                 "(reg:SI 2 v0) (const_int 2)))])"},
                {}),
      MakeBlock(3, true, {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
  };

  const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
  EXPECT_EQ(lifted.rpo_blocks[0].instructions.back(),
            "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))");
  ASSERT_EQ(lifted.rpo_blocks[1].instructions.size(), 3u);
  EXPECT_EQ(lifted.rpo_blocks[1].instructions[0], "(note NOTE_INSN_LOOP_CONT)");
  EXPECT_EQ(lifted.rpo_blocks[1].instructions[1], "(set (reg:SI 2 v0) (const_int 9))");
  EXPECT_EQ(lifted.rpo_blocks[1].instructions[2], "(set (pc) (label_ref L1))");

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  EnsureMips2TargetConfigured(&hooks);
  ProductionFillSimpleDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res = verifier.VerifyFillSimpleDelaySlotsRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                           << lifted.FormatSummary() << "\nactual:\n"
                           << res.actual_summary;
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     UnpacksDelaySlotBeforeSkippedMips1MemoryLoadWhenFallthroughPredEndsWithSameSet) {
  // On `-mips1`, memory loads cannot occupy a branch delay slot, so `fill_simple_delay_slots`
  // skips `(set (reg:SI 4 a0) (sign_extend:SI (mem:HI ...)))` and pulls `(set (reg:SI 5 a1)
  // (const_int 0))` from BEFORE the load into `j L0`'s delay slot. When `target_b - 1` (`B1`)
  // falls through to `target_b` (`B2`) and also ends with `(set (reg:SI 5 a1) (const_int 0))`,
  // unpacking `(set (reg:SI 5 a1) (const_int 0))` BEFORE the load in `B0` avoids creating a false
  // cross-jump suffix match with `B1` while re-filling identically under `-mips1` `reorg.c`.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {"(set (reg:SI 4 a0) (sign_extend:SI (mem:HI (plus:SI (reg:SI 4 a0) (const_int "
                 "4)))))",
                 "(sequence [(jump_insn (set (pc) (label_ref L1))) "
                 "(insn (set (reg:SI 5 a1) (const_int 0)))])"},
                {2}),
      MakeBlock(1, true,
                {"(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
                 "(set (reg:SI 5 a1) (const_int 0))"},
                {2}),
      MakeBlock(2, true,
                {"(use (reg/i:SI 2 v0))",
                 "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                 "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))))])"},
                {}),
  };

  const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
  ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 3u);
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[0], "(set (reg:SI 5 a1) (const_int 0))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[1],
            "(set (reg:SI 4 a0) (sign_extend:SI (mem:HI (plus:SI (reg:SI 4 a0) (const_int 4)))))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[2], "(set (pc) (label_ref L1))");

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  RtlControlFlowGraph dummy;
  hooks.ExecuteSubfunctionBoundary(SubfunctionId::kFillSimpleDelaySlots, dummy, {}, 2,
                                   {"-O2", "-mips1", "-Wa,-O2"});
  ProductionFillSimpleDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res = verifier.VerifyFillSimpleDelaySlotsRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                           << lifted.FormatSummary() << "\nactual:\n"
                           << res.actual_summary;
}

TEST(InvertFillSimpleDelaySlotsUnitTest, RejectsInvalidAndMalformedCfgs) {
  // 1. Empty CFG.
  RtlControlFlowGraph empty_cfg;
  EXPECT_TRUE(InvertFillSimpleDelaySlots(empty_cfg).rpo_blocks.empty());

  // 2. Single block with empty instructions.
  RtlControlFlowGraph empty_blk_cfg;
  empty_blk_cfg.rpo_blocks.push_back(MakeBlock(0, false, {}, {}));
  EXPECT_TRUE(InvertFillSimpleDelaySlots(empty_blk_cfg).rpo_blocks.empty());

  // 3. Out-of-bounds successor index.
  RtlControlFlowGraph bad_succ_cfg;
  bad_succ_cfg.rpo_blocks.push_back(
      MakeBlock(0, false, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {5}));
  EXPECT_TRUE(InvertFillSimpleDelaySlots(bad_succ_cfg).rpo_blocks.empty());

  // 4. Out-of-bounds addr_vec_targets index.
  RtlControlFlowGraph bad_addr_vec_cfg;
  RtlBasicBlock bad_addr_blk =
      MakeBlock(0, false, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {});
  bad_addr_blk.addr_vec_targets = {3};
  bad_addr_vec_cfg.rpo_blocks.push_back(bad_addr_blk);
  EXPECT_TRUE(InvertFillSimpleDelaySlots(bad_addr_vec_cfg).rpo_blocks.empty());

  // 5. Unparseable S-expression.
  RtlControlFlowGraph bad_sexpr_cfg;
  bad_sexpr_cfg.rpo_blocks.push_back(MakeBlock(0, false, {"(set (reg:SI 2 v0)"}, {}));
  EXPECT_TRUE(InvertFillSimpleDelaySlots(bad_sexpr_cfg).rpo_blocks.empty());

  // 6. Unknown RTL operator.
  RtlControlFlowGraph unknown_op_cfg;
  unknown_op_cfg.rpo_blocks.push_back(MakeBlock(0, false, {"(not_an_rtl_op (reg:SI 2 v0))"}, {}));
  EXPECT_TRUE(InvertFillSimpleDelaySlots(unknown_op_cfg).rpo_blocks.empty());

  // 7. Malformed sequence with fewer than 2 children.
  RtlControlFlowGraph bad_seq_cfg;
  bad_seq_cfg.rpo_blocks.push_back(MakeBlock(
      0, false, {"(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] ))])"}, {}));
  EXPECT_TRUE(InvertFillSimpleDelaySlots(bad_seq_cfg).rpo_blocks.empty());
}

TEST(InvertFillSimpleDelaySlotsUnitTest, VerifierRejectsCorruptedInverse) {
  class BrokenFillSimpleDelaySlotsProvider final : public SubfunctionInverseProvider {
   public:
    RtlControlFlowGraph InvertFillSimpleDelaySlots(
        const RtlControlFlowGraph& dbr_simple_cfg_x) const override {
      RtlControlFlowGraph corrupted = dbr_simple_cfg_x;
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
                 "0)) (label_ref L0) (pc)))) (insn (set (reg:SI 2 v0) (const_int 7)))])"},
                {2, 1}),
      MakeBlock(
          1, false,
          {"(set (reg:SI 2 v0) (const_int 1))", "(parallel[ (return) (use (reg:SI 31 ra)) ])"}, {}),
      MakeBlock(2, true, {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ])"},
                {}),
  };

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  EnsureMips2TargetConfigured(&hooks);
  BrokenFillSimpleDelaySlotsProvider broken_provider;
  RightInverseVerifier verifier(&ctx, &hooks, &broken_provider);
  const RightInverseResult res = verifier.VerifyFillSimpleDelaySlotsRightInverse(cfg);
  EXPECT_FALSE(res.matches);
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     PreservesVariadicCallerHomeStoresAndFoldsWitnessedHiLoDiMove) {
  // 1. Pre-`$sp`-decrement variadic caller-home `sw $4, 0($sp); sw $5, 4($sp)` stores must remain
  // distinct `SImode` stores (`mips_expand_prologue` `store_args_on_stack`) even when `DImode` is
  // witnessed in the function, whereas a non-div/mod `mflo`/`mfhi` (`64..65 -> 2..3`) move pair is
  // folded into `(set (reg:DI 2 v0) (reg:DI 64 hi))`.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (mem:SI (reg:SI 29 sp)) (reg:SI 4 a0))",
                    "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 5 a1))",
                    "(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 16)))",
                    "(set (reg:SI 64 hi) (reg:SI 4 a0)) "
                    "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                    "(set (reg:SI 65 lo) (reg:SI 5 a1)) "
                    "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                    "(set (reg/i:SI 2 v0) (reg:SI 64 hi))",
                    "(set (reg/i:SI 3 v1) (reg:SI 65 lo))",
                    "(use (reg/i:DI 2 v0))",
                    "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 16)))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };

  const RtlControlFlowGraph out = InvertFillSimpleDelaySlots(cfg);
  ASSERT_EQ(out.rpo_blocks.size(), 1u);
  ASSERT_GE(out.rpo_blocks[0].instructions.size(), 8u);
  EXPECT_EQ(out.rpo_blocks[0].instructions[0], "(set (mem:SI (reg:SI 29 sp)) (reg:SI 4 a0))");
  EXPECT_EQ(out.rpo_blocks[0].instructions[1],
            "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 5 a1))");

  bool saw_folded_hilo_to_v0 = false;
  for (const std::string& pat_str : out.rpo_blocks[0].instructions) {
    auto parsed = ParsePatternAndNotes(pat_str);
    ASSERT_TRUE(parsed.ok());
    if (parsed->pattern.ToGccPrintRtlString() == "(set (reg/i:DI 2 v0) (reg:DI 64 hi))") {
      saw_folded_hilo_to_v0 = true;
    }
  }
  EXPECT_TRUE(saw_folded_hilo_to_v0);
}

TEST(InvertFillSimpleDelaySlotsUnitTest, CoalescesSplitAndMultiBatchMovstrsiBlockMoves) {
  // Stage 0/1 reconstructs split `movstrsi_internal2` (`kind=1`, 16B) + `movstrsi_internal3`
  // (`kind=2`, 16B) and adjacent multi-batch `movstrsi_internal` (`kind=0`, 8B at `+16`) back into
  // a single canonical 24B `movstrsi_internal` `PARALLEL` so `fill_simple_delay_slots` / `final`
  // replays identically.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
  cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
                    "(clobber (reg:SI 8 t0)) (clobber (reg:SI 9 t1)) "
                    "(clobber (reg:SI 10 t2)) (clobber (reg:SI 11 t3)) "
                    "(use (const_int 16)) (use (const_int 4)) (use (const_int 1)) ] )",
                    "(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
                    "(clobber (reg:SI 8 t0)) (clobber (reg:SI 9 t1)) "
                    "(clobber (reg:SI 10 t2)) (clobber (reg:SI 11 t3)) "
                    "(use (const_int 16)) (use (const_int 4)) (use (const_int 2)) ] )",
                    "(parallel[ (set (mem:BLK (plus:SI (reg:SI 4 a0) (const_int 16))) "
                    "(mem:BLK (plus:SI (reg:SI 5 a1) (const_int 16)))) "
                    "(clobber (reg:SI 8 t0)) (clobber (reg:SI 9 t1)) "
                    "(clobber (reg:SI 2 v0)) (clobber (reg:SI 2 v0)) "
                    "(use (const_int 8)) (use (const_int 4)) (use (const_int 0)) ] )",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };

  const CompilationProfile profile{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(cfg, profile);
  ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
  ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 2u) << lifted.FormatSummary();
  const auto merged_pn = ParsePatternAndNotes(lifted.rpo_blocks[0].instructions[0]);
  ASSERT_TRUE(merged_pn.ok()) << merged_pn.status();
  ASSERT_EQ(merged_pn->pattern.op, RtlOp::kParallel);
  ASSERT_EQ(merged_pn->pattern.children.size(), 8u);
  EXPECT_EQ(merged_pn->pattern.children[5].children[0].IntVal(), 24);
  EXPECT_EQ(merged_pn->pattern.children[6].children[0].IntVal(), 4);
  EXPECT_EQ(merged_pn->pattern.children[7].children[0].IntVal(), 0);

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(profile);
  ctx.BeginFunction("harness_func");
  ctx.MaterializeFromCfg(lifted);
  std::string bad_insn;
  EXPECT_TRUE(hooks.ValidateMaterializedInsnsRecognizable(&bad_insn)) << bad_insn;

  // Also verify right-inverse replay on a real `kFillSimpleDelaySlots` post-state (`24B` unsplit
  // `movstrsi_internal` at `-O2 -mips2`).
  const SubfunctionBoundarySnapshot simple_snap = hooks.ExecuteSubfunctionBoundary(
      SubfunctionId::kFillSimpleDelaySlots, lifted, {}, profile.optimize_level, profile.c_flags);
  ProductionFillSimpleDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res = verifier.VerifySubfunctionBoundaryRightInverse(simple_snap);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

class CorruptedFillSimpleDelaySlotsProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertFillSimpleDelaySlots(
      const RtlControlFlowGraph& dbr_simple_cfg_x) const override {
    return Corrupt(dbr_simple_cfg_x);
  }

  RtlControlFlowGraph InvertFillSimpleDelaySlots(
      const RtlControlFlowGraph& dbr_simple_cfg_x,
      const CompilationProfile& /*profile*/) const override {
    return Corrupt(dbr_simple_cfg_x);
  }

 private:
  static RtlControlFlowGraph Corrupt(const RtlControlFlowGraph& cfg) {
    RtlControlFlowGraph out = cfg;
    out.pass = RtlPassKind::kJump2;
    if (!out.rpo_blocks.empty()) {
      out.rpo_blocks[0].instructions = {
          "(set (reg:SI 2 v0) (const_int 777))",
          "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
      };
      out.rpo_blocks[0].successors.clear();
      out.rpo_blocks.resize(1);
      out.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    }
    return out;
  }
};

TEST(InvertFillSimpleDelaySlotsUnitTest,
     DirectRightInverseVerifierAcceptsValidAndRejectsCorrupted) {
  RtlControlFlowGraph pre_cfg;
  pre_cfg.pass = RtlPassKind::kJump2;
  pre_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1)))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };

  const CompilationProfile profile{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  EnsureMips2TargetConfigured(&hooks);
  const SubfunctionBoundarySnapshot simple_snap = hooks.ExecuteSubfunctionBoundary(
      SubfunctionId::kFillSimpleDelaySlots, pre_cfg, {}, profile.optimize_level, profile.c_flags);

  ProductionFillSimpleDelaySlotsProvider good_provider;
  RightInverseVerifier good_verifier(&ctx, &hooks, &good_provider);
  const RightInverseResult good_direct =
      good_verifier.VerifyFillSimpleDelaySlotsRightInverse(simple_snap.post_state);
  EXPECT_TRUE(good_direct.matches) << good_direct.diff_detail;
  const RightInverseResult good_snap =
      good_verifier.VerifySubfunctionBoundaryRightInverse(simple_snap);
  EXPECT_TRUE(good_snap.matches) << good_snap.diff_detail;

  CorruptedFillSimpleDelaySlotsProvider bad_provider;
  RightInverseVerifier bad_verifier(&ctx, &hooks, &bad_provider);
  const RightInverseResult bad_direct =
      bad_verifier.VerifyFillSimpleDelaySlotsRightInverse(simple_snap.post_state);
  EXPECT_FALSE(bad_direct.matches);
  EXPECT_FALSE(bad_direct.diff_detail.empty());
  const RightInverseResult bad_snap =
      bad_verifier.VerifySubfunctionBoundaryRightInverse(simple_snap);
  EXPECT_FALSE(bad_snap.matches);
  EXPECT_FALSE(bad_snap.diff_detail.empty());
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     O1FoldedDelaySlotDiArithNormalizesEarlyclobberAndReturnRmwDeadNotes) {
  // At `-O1 -mips2` (`!RunsSched2()`), when `InvertFillSimpleDelaySlots` unpacks
  // the trailing instruction of a 4-insn `adddi3` out of a `return` `SEQUENCE`
  // and `RecombineReorgSplitIdioms` folds `adddi3`, `NormalizePostReloadHardRegNotes`
  // must:
  //   1. Strip `REG_DEAD (reg:DI 10 t2)` from the Stage-0-folded `"=&d"`
  //      earlyclobber output reload `(set (reg:DI 2 v0) (reg:DI 10 t2))`; and
  //   2. Preserve `REG_DEAD (reg:DI 2 v0)` on the split return-value RMW
  //      `(parallel [(set (reg/i:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 6 a2))) ...])`.
  RtlControlFlowGraph dbr_cfg;
  dbr_cfg.pass = RtlPassKind::kDbr;
  dbr_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
  dbr_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))",
                    "(set (reg:SI 2 v0) (and:SI (reg:SI 2 v0) (const_int 63)))",
                    "(parallel[ (set (reg:DI 10 t2) (ashiftrt:DI (reg:DI 4 a0) (reg:SI 2 v0))) "
                    "(clobber (reg:SI 8 t0)) ] ) (expr_list:REG_DEAD (reg:SI 2 v0) "
                    "(expr_list:REG_UNUSED (reg:SI 8 t0) (nil)))",
                    "(set (reg:DI 2 v0) (reg:DI 10 t2)) (expr_list:REG_DEAD (reg:DI 10 t2) (nil))",
                    "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 7 a3)))",
                    "(set (reg:SI 4 a0) (ltu:SI (reg:SI 3 v1) (reg:SI 7 a3)))",
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 6 a2)))",
                    "(use (reg/i:DI 2 v0))",
                    "(sequence[ (jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                    "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0))) "
                    "(expr_list:REG_DEAD (const_int 0) (nil))) ] )",
                },
                {}),
  };

  const CompilationProfile o1_profile{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(dbr_cfg, o1_profile);
  ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
  ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 7u) << lifted.FormatSummary();
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[3], "(set (reg:DI 2 v0) (reg:DI 10 t2))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[4],
            "(parallel[ (set (reg/i:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 6 a2))) "
            "(clobber (reg:SI 4 a0)) ] ) (expr_list:REG_DEAD (reg:DI 2 v0) "
            "(expr_list:REG_DEAD (reg:DI 6 a2) "
            "(expr_list:REG_UNUSED (reg:SI 4 a0) (nil))))");

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  EnsureMips2TargetConfigured(&hooks);
  const SubfunctionBoundarySnapshot simple_snap =
      hooks.ExecuteSubfunctionBoundary(SubfunctionId::kFillSimpleDelaySlots, lifted, {},
                                       o1_profile.optimize_level, o1_profile.c_flags);
  ProductionFillSimpleDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res = verifier.VerifySubfunctionBoundaryRightInverse(simple_snap);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     O1CallDelaySlotArgSetupHoistsBeforeMultiInsnHigherArgMove) {
  // At `-O1` (`!RunsSched1() && !RunsSched2()`), `expand_call` emits outgoing argument setups in
  // ascending ABI slot order (`$a0`, then 2-insn `DImode` `$a2/$a3`), and `fill_simple_delay_slots`
  // skips the 2-insn `DImode` move (`insn_length > 4`) to pull the 1-insn `$a0` setup into `jal`'s
  // delay slot. Verify `InvertFillSimpleDelaySlots` hoists `$a0` back ahead of `$a2:DI` and
  // satisfies `VerifySubfunctionBoundaryRightInverse`.
  RtlControlFlowGraph dbr_cfg;
  dbr_cfg.pass = RtlPassKind::kDbr;
  dbr_cfg.sideband.basic_block_live_at_start[0] = {16, 18, 19, 29, 31};
  dbr_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (reg:DI 6 a2) (reg:DI 18 s2))",
                    "(sequence[ (call_insn (parallel[ (set (reg:SI 2 v0) "
                    "(call (mem:SI (symbol_ref:SI \"callee\")) (const_int 16))) "
                    "(clobber (reg:SI 31 ra)) ] )) "
                    "(insn (set (reg:SI 4 a0) (reg:SI 16 s0))) ] )",
                    "(set (reg/i:SI 2 v0) (reg:SI 2 v0))",
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };
  dbr_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
  dbr_cfg.rpo_blocks[0].rtl_insns[1].has_explicit_call_fusage = true;
  auto u0 = ParsePatternAndNotes("(use (reg:SI 4 a0))");
  auto u1 = ParsePatternAndNotes("(use (reg:DI 6 a2))");
  ASSERT_TRUE(u0.ok() && u1.ok());
  dbr_cfg.rpo_blocks[0].rtl_insns[1].call_fusage = {u0->pattern, u1->pattern};

  const CompilationProfile o1_profile{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(dbr_cfg, o1_profile);
  ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
  ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 6u) << lifted.FormatSummary();
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[0], "(set (reg:SI 4 a0) (reg:SI 16 s0))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[1], "(set (reg:DI 6 a2) (reg:DI 18 s2))");

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  EnsureMips2TargetConfigured(&hooks);
  const SubfunctionBoundarySnapshot simple_snap =
      hooks.ExecuteSubfunctionBoundary(SubfunctionId::kFillSimpleDelaySlots, lifted, {},
                                       o1_profile.optimize_level, o1_profile.c_flags);
  ProductionFillSimpleDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res = verifier.VerifySubfunctionBoundaryRightInverse(simple_snap);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST(InvertFillSimpleDelaySlotsUnitTest, ConditionalEpilogueDelayUnpackingEligibilityRightInverse) {
  const CompilationProfile o2_profile{.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  // 1. Eligible ALU `epilogue_delay_pattern` before trailing `(use (reg/i:SI 2 v0))`:
  //    `InvertFillSimpleDelaySlots` unpacks it ahead of `(use ...)`, clears
  //    `sideband.epilogue_delay_pattern`, resolves `REG_DEAD (reg:SI 4 a0)`, and satisfies
  //    `VerifySubfunctionBoundaryRightInverse`.
  RtlControlFlowGraph elig_cfg;
  elig_cfg.pass = RtlPassKind::kDbr;
  elig_cfg.sideband.frame_size_bytes = 24;
  elig_cfg.sideband.saved_gpr_regnos = {31};
  elig_cfg.sideband.epilogue_delay_pattern =
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))";
  elig_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -24)))",
                    "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 31 ra))",
                    "(use (reg/i:SI 2 v0))",
                },
                {}),
  };

  const RtlControlFlowGraph lifted_elig = InvertFillSimpleDelaySlots(elig_cfg, o2_profile);
  EXPECT_FALSE(lifted_elig.sideband.epilogue_delay_pattern.has_value());
  ASSERT_EQ(lifted_elig.rpo_blocks.size(), 1u);
  ASSERT_EQ(lifted_elig.rpo_blocks[0].instructions.size(), 4u) << lifted_elig.FormatSummary();
  EXPECT_EQ(lifted_elig.rpo_blocks[0].instructions[2],
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1))) "
            "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  EXPECT_EQ(lifted_elig.rpo_blocks[0].instructions[3], "(use (reg/i:SI 2 v0))");

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  EnsureMips2TargetConfigured(&hooks);
  RtlControlFlowGraph pre_with_ret = lifted_elig;
  pre_with_ret.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  const SubfunctionBoundarySnapshot simple_snap =
      hooks.ExecuteSubfunctionBoundary(SubfunctionId::kFillSimpleDelaySlots, pre_with_ret, {},
                                       o2_profile.optimize_level, o2_profile.c_flags);
  ProductionFillSimpleDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  EXPECT_TRUE(verifier.VerifyFillSimpleDelaySlotsRightInverse(simple_snap.post_state).matches);
  EXPECT_TRUE(verifier.VerifySubfunctionBoundaryRightInverse(simple_snap).matches);

  // 1b. Caller-saved registers listed in `saved_gpr_regnos` (because
  //     `DematerializeToCfg` records `regs_ever_live`) MUST still unpack per
  //     exact GCC `epilogue_reg_mentioned_p` (`config/mips/mips.c:4328-4363`).
  RtlControlFlowGraph caller_saved_ep_cfg = elig_cfg;
  caller_saved_ep_cfg.sideband.saved_gpr_regnos = {2, 7, 31};
  caller_saved_ep_cfg.sideband.epilogue_delay_pattern =
      "(set (reg/i:SI 2 v0) (zero_extend:SI (subreg:QI (reg/v:SI 7 a3) 0)))";
  const RtlControlFlowGraph lifted_caller =
      InvertFillSimpleDelaySlots(caller_saved_ep_cfg, o2_profile);
  EXPECT_FALSE(lifted_caller.sideband.epilogue_delay_pattern.has_value());
  EXPECT_EQ(lifted_caller.rpo_blocks[0].instructions.size(), 4u);

  // 2. Ineligible `MEM`-load, callee-saved GPR/FPR (`$s0`, `$f20`), `$sp`, or
  //    large-frame `MIPS_TEMP1` (`$t4` with `frame_size_bytes >= 32768`) stays
  //    in `sideband.epilogue_delay_pattern` without unpacking.
  RtlControlFlowGraph mem_ep_cfg = elig_cfg;
  mem_ep_cfg.sideband.epilogue_delay_pattern = "(set (reg/i:SI 2 v0) (mem:SI (reg:SI 4 a0)))";
  const RtlControlFlowGraph lifted_mem_ep = InvertFillSimpleDelaySlots(mem_ep_cfg, o2_profile);
  EXPECT_TRUE(lifted_mem_ep.sideband.epilogue_delay_pattern.has_value());
  EXPECT_EQ(lifted_mem_ep.rpo_blocks[0].instructions.size(), 3u);

  RtlControlFlowGraph saved_ep_cfg = elig_cfg;
  saved_ep_cfg.sideband.saved_gpr_regnos = {16, 31};
  saved_ep_cfg.sideband.epilogue_delay_pattern = "(set (reg/i:SI 2 v0) (reg:SI 16 s0))";
  const RtlControlFlowGraph lifted_saved_ep = InvertFillSimpleDelaySlots(saved_ep_cfg, o2_profile);
  EXPECT_TRUE(lifted_saved_ep.sideband.epilogue_delay_pattern.has_value());
  EXPECT_EQ(lifted_saved_ep.rpo_blocks[0].instructions.size(), 3u);

  RtlControlFlowGraph saved_fp_cfg = elig_cfg;
  saved_fp_cfg.sideband.epilogue_delay_pattern = "(set (reg:SF 32 $f0) (reg:SF 52 $f20))";
  EXPECT_TRUE(InvertFillSimpleDelaySlots(saved_fp_cfg, o2_profile)
                  .sideband.epilogue_delay_pattern.has_value());

  RtlControlFlowGraph large_temp_cfg = elig_cfg;
  large_temp_cfg.sideband.frame_size_bytes = 36000;
  large_temp_cfg.sideband.epilogue_delay_pattern = "(set (reg/i:SI 2 v0) (reg:SI 12 t4))";
  EXPECT_TRUE(InvertFillSimpleDelaySlots(large_temp_cfg, o2_profile)
                  .sideband.epilogue_delay_pattern.has_value());
  large_temp_cfg.sideband.frame_size_bytes = 24;
  EXPECT_FALSE(InvertFillSimpleDelaySlots(large_temp_cfg, o2_profile)
                   .sideband.epilogue_delay_pattern.has_value());
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     SelectsSched1AchievableDelaySlotPositionForLoopLatchBranch) {
  // Post-`reorg` loop latch where `v0 += 1` (multi-set across B0 & B1, `birthing_insn_p == false`)
  // occupies `bne t0`'s delay slot, while `t0 = a0 << 1` (single-set, `birthing_insn_p == true`)
  // feeds the branch condition. Under `-O2`, `[t0 = a0 << 1; v0 += 1; bne]` is in `Im(F_sched2)`
  // (fast-path `alt = 0`), while `InvertFillSimpleDelaySlotsWithChoices` exposes
  // `[v0 += 1; t0 = a0 << 1; bne]` in `Im(F_sched1) ∩ Im(F_sched2)` as a legal `ChoicePoint`
  // alternative (which `MakeStages0To6PipelineSolver` selects via Stage 6 backtracking) while
  // preserving exact `reorg.c:2901-2955` right-inverse replay. Under `-fno-schedule-insns`, the
  // baseline `alt = 0` unpack position is preserved untouched.
  RtlControlFlowGraph dbr_cfg;
  dbr_cfg.pass = RtlPassKind::kDbr;
  dbr_cfg.rpo_blocks = {
      MakeBlock(0, false, {"(set (reg:SI 2 v0) (const_int 0))"}, {1}),
      MakeBlock(1, true,
                {
                    "(set (reg:SI 8 t0) (ashift:SI (reg:SI 4 a0) (const_int 1)))",
                    "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 8 t0) "
                    "(const_int 0)) (label_ref L0) (pc)))) "
                    "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1))))])",
                },
                {1, 2}),
      MakeBlock(2, false,
                {
                    "(use (reg/i:SI 2 v0))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {}),
  };

  const CompilationProfile o2_profile{.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  std::vector<ChoicePoint> choices;
  const std::vector<RtlControlFlowGraph> alts =
      EnumerateSimpleDelaySlotAlternatives(dbr_cfg, o2_profile, &choices);
  ASSERT_EQ(choices.size(), 1u);
  ASSERT_GE(alts.size(), 2u);
  const RtlControlFlowGraph* relocated = nullptr;
  for (const RtlControlFlowGraph& alt_cfg : alts) {
    if (alt_cfg.rpo_blocks.size() == 3u && alt_cfg.rpo_blocks[1].instructions.size() == 3u &&
        alt_cfg.rpo_blocks[1].instructions[0] ==
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))" &&
        alt_cfg.rpo_blocks[1].instructions[1] ==
            "(set (reg:SI 8 t0) (ashift:SI (reg:SI 4 a0) (const_int 1)))") {
      relocated = &alt_cfg;
      break;
    }
  }
  ASSERT_NE(relocated, nullptr);

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  EnsureMips2TargetConfigured(&hooks);
  ProductionFillSimpleDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res_o2 = verifier.VerifyFillSimpleDelaySlotsRightInverse(dbr_cfg);
  EXPECT_TRUE(res_o2.matches) << res_o2.diff_detail;
  const SubfunctionBoundarySnapshot reloc_snap = hooks.ExecuteSubfunctionBoundary(
      SubfunctionId::kFillSimpleDelaySlots, *relocated, {}, 2, o2_profile.c_flags);
  EXPECT_TRUE(reloc_snap.post_state.CompareAgainst(dbr_cfg).MatchesExactly())
      << reloc_snap.post_state.CompareAgainst(dbr_cfg).mismatch_detail;

  // End-to-end Stage 1..6 solver backtracks Stage 1 on Stage 6's `kSched1`
  // conflict and selects `[v0 += 1; t0 = a0 << 1; bne]`.
  const PipelineSolver solver = MakeStages0To6PipelineSolver(o2_profile, RtlPassKind::kCombine);
  const PipelineSearchResult solved_o2 = solver.SolveFromCfg(dbr_cfg);
  ASSERT_TRUE(solved_o2.ok) << solved_o2.last_conflict.reason;
  EXPECT_GT(solved_o2.stats.backtracks, 0u);
  const RtlControlFlowGraph& s1_o2 = solved_o2.stage_cfgs.at(PipelineStage::kStage1DbrSchedule);
  ASSERT_EQ(s1_o2.rpo_blocks[1].instructions.size(), 3u);
  EXPECT_EQ(s1_o2.rpo_blocks[1].instructions[0],
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
  EXPECT_EQ(s1_o2.rpo_blocks[1].instructions[1],
            "(set (reg:SI 8 t0) (ashift:SI (reg:SI 4 a0) (const_int 1)))");

  const CompilationProfile no_s1_profile{
      .optimize_level = 2, .c_flags = {"-O2", "-fno-schedule-insns", "-mips2", "-mcpu=r4000"}};
  const PipelineSearchResult solved_no_s1 =
      MakeStages0To6PipelineSolver(no_s1_profile, RtlPassKind::kCombine).SolveFromCfg(dbr_cfg);
  ASSERT_TRUE(solved_no_s1.ok) << solved_no_s1.last_conflict.reason;
  EXPECT_EQ(solved_no_s1.stats.backtracks, 0u);
  const RtlControlFlowGraph& lifted_no_s1 =
      solved_no_s1.stage_cfgs.at(PipelineStage::kStage1DbrSchedule);
  ASSERT_EQ(lifted_no_s1.rpo_blocks.size(), 3u);
  ASSERT_EQ(lifted_no_s1.rpo_blocks[1].instructions.size(), 3u);
  EXPECT_EQ(lifted_no_s1.rpo_blocks[1].instructions[0],
            "(set (reg:SI 8 t0) (ashift:SI (reg:SI 4 a0) (const_int 1)))");
  EXPECT_EQ(lifted_no_s1.rpo_blocks[1].instructions[1],
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     DoesNotMoveDelaySlotBeforeEligibleIndependentInterveningInsn) {
  // Moving `v0 += 1` to index 0 (before `t1 = a1 + 4`) is the only `sched1`-achievable position
  // (both `t1 = a1 + 4` and `t0 = a0 - 2` are single-set, `birthing_insn_p == true`), but
  // crossing `t1 = a1 + 4` would cause `reorg.c:2901-2955` (`fill_simple_delay_slots`) to pick
  // `t1 = a1 + 4` instead of `v0 += 1` into `bgtz t0`'s delay slot. Gate 1
  // (`CanReorgBackwardScanPickSlotAt`) must reject crossing `t1 = a1 + 4`, keeping `v0 += 1`
  // after `t1 = a1 + 4` and preserving exact `reorg.c` right-inverse replay.
  RtlControlFlowGraph dbr_cfg;
  dbr_cfg.pass = RtlPassKind::kDbr;
  dbr_cfg.rpo_blocks = {
      MakeBlock(0, false, {"(set (reg:SI 2 v0) (const_int 0))"}, {1}),
      MakeBlock(1, true,
                {
                    "(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 4)))",
                    "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int -2)))",
                    "(sequence [(jump_insn (set (pc) (if_then_else (gt:SI (reg:SI 8 t0) "
                    "(const_int 0)) (label_ref L0) (pc)))) "
                    "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1))))])",
                },
                {1, 2}),
      MakeBlock(2, false,
                {
                    "(use (reg/i:SI 2 v0))",
                    "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                    "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 9 t1))))])",
                },
                {}),
  };

  const CompilationProfile o2_profile{.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(dbr_cfg, o2_profile);
  ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
  ASSERT_EQ(lifted.rpo_blocks[1].instructions.size(), 4u);
  EXPECT_EQ(lifted.rpo_blocks[1].instructions[0],
            "(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 4)))");
  EXPECT_EQ(lifted.rpo_blocks[1].instructions[1],
            "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int -2)))");
  EXPECT_EQ(lifted.rpo_blocks[1].instructions[2],
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))");

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  EnsureMips2TargetConfigured(&hooks);
  ProductionFillSimpleDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res = verifier.VerifyFillSimpleDelaySlotsRightInverse(dbr_cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     AllowsCrossingSymbolicStoreUnderG0AndG8ButBlocksRegisterIndirectStore) {
  // `config/mips/mips.c:520-596` (`#if 0` at 563-592 in `simple_memory_operand`)
  // and `config/mips/mips.md:3278-3300`: a bare `(mem:SI (symbol_ref ...))`
  // store always matches `m` (`length == 2`, ineligible for `dslot`) under BOTH
  // `-G 0` and `-G 8`, so `reorg.c:fill_simple_delay_slots` skips it and the
  // delay-slot instruction (`v0 += t1`) can unpack ahead of it to match
  // `sched1`. By contrast, a register-indirect store `(mem:SI (reg:SI ...))`
  // matches `R` (`length == 1`, `dslot == "no"`), so Gate 1 blocks moving past it.
  auto make_cfg = [](const std::string& store_insn) {
    RtlControlFlowGraph dbr_cfg;
    dbr_cfg.pass = RtlPassKind::kDbr;
    dbr_cfg.rpo_blocks = {
        MakeBlock(0, false, {"(set (reg:SI 2 v0) (const_int 0))"}, {1}),
        MakeBlock(1, true,
                  {
                      "(set (reg:SI 9 t1) (plus:SI (reg:SI 6 a2) (const_int 3)))",
                      "(set (reg:SI 8 t0) (ashift:SI (reg:SI 4 a0) (const_int 1)))",
                      store_insn,
                      "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 8 t0) "
                      "(const_int 0)) (label_ref L1) (pc)))) "
                      "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 9 t1))) "
                      "(expr_list:REG_DEAD (reg:SI 9 t1) (nil)))])",
                  },
                  {3, 2}),
        MakeBlock(2, false,
                  {
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
        MakeBlock(3, true,
                  {
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    return dbr_cfg;
  };
  const RtlControlFlowGraph sym_cfg =
      make_cfg("(set (mem:SI (symbol_ref:SI (\"g_flag\"))) (reg:SI 8 t0))");
  const RtlControlFlowGraph reg_cfg = make_cfg("(set (mem:SI (reg:SI 5 a1)) (reg:SI 8 t0))");

  const CompilationProfile g0_profile{.optimize_level = 2,
                                      .c_flags = {"-O2", "-G", "0", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile g8_profile{.optimize_level = 2,
                                      .c_flags = {"-O2", "-G", "8", "-mips2", "-mcpu=r4000"}};
  const std::string expected_slot =
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 9 t1))) "
      "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))";
  auto has_relocated_before_store = [&](const RtlControlFlowGraph& cfg,
                                        const CompilationProfile& prof) {
    for (const RtlControlFlowGraph& alt : EnumerateSimpleDelaySlotAlternatives(cfg, prof)) {
      if (alt.rpo_blocks[1].instructions.size() == 5u &&
          alt.rpo_blocks[1].instructions[1] == expected_slot) {
        return true;
      }
    }
    return false;
  };
  EXPECT_TRUE(has_relocated_before_store(sym_cfg, g0_profile));
  EXPECT_TRUE(has_relocated_before_store(sym_cfg, g8_profile));

  // Negative: register-indirect `R` store (`length == 1`) is delay-slot eligible,
  // so Gate 1 keeps `v0 += t1` after it across every `ChoicePoint` alternative.
  EXPECT_FALSE(has_relocated_before_store(reg_cfg, g0_profile));
  for (const RtlControlFlowGraph& alt : EnumerateSimpleDelaySlotAlternatives(reg_cfg, g0_profile)) {
    ASSERT_EQ(alt.rpo_blocks[1].instructions.size(), 5u);
    EXPECT_EQ(alt.rpo_blocks[1].instructions[2], "(set (mem:SI (reg:SI 5 a1)) (reg:SI 8 t0))");
    EXPECT_EQ(alt.rpo_blocks[1].instructions[3], expected_slot);
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest, UnpacksDelaySlotAndInvertsReorgUpdateRegDeadNotes) {
  const CompilationProfile g0_profile{.optimize_level = 2,
                                      .c_flags = {"-O2", "-G", "0", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile g8_profile{.optimize_level = 2,
                                      .c_flags = {"-O2", "-G", "8", "-mips2", "-mcpu=r4000"}};

  // Positive (`-G 0` and `-G 8`): `reorg.c:2283-2306` (`update_reg_dead_notes`) moved
  // `REG_DEAD v1` from the ineligible 2-word symbolic store `g_flag` onto the
  // call delay-slot arg setup (`a0 = v1 + t1`) when pulling it past the store.
  // `InvertFillSimpleDelaySlotsWithChoices` exposes a `ChoicePoint` alternative
  // moving `a0 = v1 + t1` back ahead of `g_flag` and restoring `REG_DEAD v1`
  // onto `g_flag`.
  auto make_cfg = [](const std::string& store_insn) {
    RtlControlFlowGraph dbr_cfg;
    dbr_cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock b0 = MakeBlock(0, false, {"(set (reg:SI 4 a0) (const_int 0))"}, {1});
    RtlBasicBlock b1 =
        MakeBlock(1, true,
                  {
                      "(set (reg:SI 9 t1) (plus:SI (reg:SI 6 a2) (const_int 3))) "
                      "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
                      "(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 5))) "
                      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                      store_insn,
                      "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
                      "(symbol_ref:SI (\"helper\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] "
                      ")) "
                      "(insn (set (reg:SI 4 a0) (plus:SI (reg:SI 3 v1) (reg:SI 9 t1))) "
                      "(expr_list:REG_DEAD (reg:SI 3 v1) "
                      "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))))])",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {});
    auto use_a0 = ParsePatternAndNotes("(use (reg:SI 4 a0))");
    EXPECT_TRUE(use_a0.ok());
    b1.rtl_insns[3].has_explicit_call_fusage = true;
    b1.rtl_insns[3].call_fusage = {std::move(use_a0->pattern)};
    dbr_cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return dbr_cfg;
  };
  const RtlControlFlowGraph sym_cfg =
      make_cfg("(set (mem:SI (symbol_ref:SI (\"g_flag\"))) (reg:SI 3 v1))");
  const RtlControlFlowGraph reg_cfg = make_cfg("(set (mem:SI (reg:SI 7 a3)) (reg:SI 3 v1))");

  for (const CompilationProfile& prof : {g0_profile, g8_profile}) {
    bool found_transferred = false;
    for (const RtlControlFlowGraph& alt : EnumerateSimpleDelaySlotAlternatives(sym_cfg, prof)) {
      if (alt.rpo_blocks[1].instructions.size() == 7u &&
          alt.rpo_blocks[1].instructions[2].find("(set (reg:SI 4 a0)") != std::string::npos &&
          alt.rpo_blocks[1].instructions[2].find("REG_DEAD (reg:SI 3 v1)") == std::string::npos &&
          alt.rpo_blocks[1].instructions[3].find("(mem:SI (symbol_ref:SI (\"g_flag\")))") !=
              std::string::npos &&
          alt.rpo_blocks[1].instructions[3].find("REG_DEAD (reg:SI 3 v1)") != std::string::npos) {
        found_transferred = true;
        break;
      }
    }
    EXPECT_TRUE(found_transferred);
  }

  // Negative: a register-indirect `R` store `(mem:SI (reg:SI 7 a3))` is a 1-word
  // store eligible for the call delay slot (`mips.c:541-542`, `mips.md:3291-3300`),
  // so Gate 1 keeps `a0 = v1 + t1` after the store without transferring `REG_DEAD v1`
  // across every `ChoicePoint` alternative.
  for (const RtlControlFlowGraph& alt : EnumerateSimpleDelaySlotAlternatives(reg_cfg, g0_profile)) {
    ASSERT_EQ(alt.rpo_blocks[1].instructions.size(), 7u);
    EXPECT_NE(alt.rpo_blocks[1].instructions[2].find("(mem:SI (reg:SI 7 a3))"), std::string::npos)
        << alt.FormatSummary();
    EXPECT_EQ(alt.rpo_blocks[1].instructions[2].find("REG_DEAD (reg:SI 3 v1)"), std::string::npos)
        << alt.FormatSummary();
    EXPECT_NE(alt.rpo_blocks[1].instructions[3].find("(set (reg:SI 4 a0)"), std::string::npos)
        << alt.FormatSummary();
    EXPECT_NE(alt.rpo_blocks[1].instructions[3].find("REG_DEAD (reg:SI 3 v1)"), std::string::npos)
        << alt.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     RestoresSched2AchievabilityWhenDefaultUnpackViolatesLoadDelay) {
  const CompilationProfile g0_profile{.optimize_level = 2,
                                      .c_flags = {"-O2", "-G", "0", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile g8_profile{.optimize_level = 2,
                                      .c_flags = {"-O2", "-G", "8", "-mips2", "-mcpu=r4000"}};

  // Default unpack places `a0 = a1 + 3` at index 3 (after `lw v0; v0 += 7; sw g_flag, v0`),
  // which is outside `Im(F_sched2)` because `sched2` always schedules the independent ALU
  // `a0 = a1 + 3` into the 1-cycle load-use delay slot after `lw v0`.
  // Under both `-G 0` and `-G 8`, `sw g_flag, v0` is ineligible (`mips.c:563-592`,
  // `length == 2`) and `v0 += 7` feeds `sw g_flag, v0`, so `reorg.c:2901-2955` uniquely
  // picks `a0 = a1 + 3` from index 1, restoring `IsAchievable(kSched2)`.
  auto make_cfg = [](const std::string& store_insn) {
    RtlControlFlowGraph dbr_cfg;
    dbr_cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock b0 =
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0))) "
                      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                      "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 7)))",
                      store_insn,
                      "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
                      "(symbol_ref:SI (\"helper\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] "
                      ")) "
                      "(insn (set (reg:SI 4 a0) (plus:SI (reg:SI 5 a1) (const_int 3))) "
                      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil)))])",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {});
    auto use_a0 = ParsePatternAndNotes("(use (reg:SI 4 a0))");
    EXPECT_TRUE(use_a0.ok());
    b0.rtl_insns[3].has_explicit_call_fusage = true;
    b0.rtl_insns[3].call_fusage = {std::move(use_a0->pattern)};
    dbr_cfg.rpo_blocks = {std::move(b0)};
    return dbr_cfg;
  };
  const RtlControlFlowGraph sym_cfg = make_cfg(
      "(set (mem:SI (symbol_ref:SI (\"g_flag\"))) (reg:SI 2 v0)) "
      "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
  const RtlControlFlowGraph reg_cfg = make_cfg(
      "(set (mem:SI (reg:SI 6 a2)) (reg:SI 2 v0)) "
      "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");

  // Positive (`-G 0` and `-G 8`): `a0 = a1 + 3` moves to index 1 (between `lw v0` and
  // `v0 += 7`), restoring `Im(F_sched2)`.
  for (const CompilationProfile& prof : {g0_profile, g8_profile}) {
    const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(sym_cfg, prof);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 7u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[1].find("(set (reg:SI 4 a0)"), std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative: a register-indirect `R` store (`length == 1`, `mips.c:541-542`) is
  // eligible for the call delay slot, so Gate 1 (`CanBackwardSimpleDelayScanPickSlotAt`)
  // keeps `a0 = a1 + 3` at index 3.
  const RtlControlFlowGraph lifted_reg = InvertFillSimpleDelaySlots(reg_cfg, g0_profile);
  ASSERT_EQ(lifted_reg.rpo_blocks[0].instructions.size(), 7u);
  EXPECT_NE(lifted_reg.rpo_blocks[0].instructions[1].find("(plus:SI (reg:SI 2 v0) (const_int 7))"),
            std::string::npos)
      << lifted_reg.FormatSummary();
  EXPECT_NE(lifted_reg.rpo_blocks[0].instructions[2].find("(mem:SI (reg:SI 6 a2))"),
            std::string::npos)
      << lifted_reg.FormatSummary();
  EXPECT_NE(lifted_reg.rpo_blocks[0].instructions[3].find("(set (reg:SI 4 a0)"), std::string::npos)
      << lifted_reg.FormatSummary();
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     InvertsJumpTargetStolenDelaySlotsOnlyWhenUniqueAndNotCrossJumped) {
  const CompilationProfile o2_profile{.optimize_level = 2,
                                      .c_flags = {"-O2", "-G", "0", "-mips2", "-mcpu=r4000"}};

  // Build a 4-block diamond (`B0 -> {B1, B2}`, `B1` jumps to `B3` with a delay-slot
  // copy of `S`, `B2` falls through to `B3` ending with `S`, `reorg.c:3674-3697, 3258-3620`).
  auto make_diamond = [](const std::string& b1_prev_insn, const std::string& b2_prev_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock b0 = MakeBlock(0, false,
                                 {
                                     "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                                     "(label_ref L2) (pc)))",
                                 },
                                 {1, 2});
    RtlBasicBlock b1 =
        MakeBlock(1, false,
                  {
                      b1_prev_insn,
                      "(sequence [(jump_insn (set (pc) (label_ref L3))) "
                      "(insn (set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 1))))])",
                  },
                  {3});
    RtlBasicBlock b2 = MakeBlock(2, true,
                                 {
                                     b2_prev_insn,
                                     "(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 1)))",
                                 },
                                 {3});
    RtlBasicBlock b3 = MakeBlock(3, true,
                                 {
                                     "(use (reg/i:SI 2 v0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    return cfg;
  };

  // Positive (`reorg.c:3674-3697, 3258-3620`): B1's preceding insn is an ineligible 2-word
  // `-G 0` symbolic store (`g_left`) distinct from B2's preceding store (`g_right`).
  // `InvertSimpleJumpTargetStolenDelaySlots` restores `v0 = a1 + 1` at the head of
  // B3 and removes the duplicated copies from B1's delay slot and B2's tail.
  const RtlControlFlowGraph pos_lifted = InvertFillSimpleDelaySlots(
      make_diamond("(set (mem:SI (symbol_ref:SI (\"g_left\"))) (reg:SI 6 a2))",
                   "(set (mem:SI (symbol_ref:SI (\"g_right\"))) (reg:SI 6 a2))"),
      o2_profile);
  ASSERT_EQ(pos_lifted.rpo_blocks.size(), 4u);
  EXPECT_EQ(pos_lifted.rpo_blocks[1].instructions.size(), 2u) << pos_lifted.FormatSummary();
  EXPECT_EQ(pos_lifted.rpo_blocks[2].instructions.size(), 1u) << pos_lifted.FormatSummary();
  ASSERT_GE(pos_lifted.rpo_blocks[3].instructions.size(), 3u) << pos_lifted.FormatSummary();
  EXPECT_NE(pos_lifted.rpo_blocks[3].instructions[0].find("(plus:SI (reg:SI 5 a1) (const_int 1))"),
            std::string::npos)
      << pos_lifted.FormatSummary();

  // Negative 1: B1 has an eligible local delay-slot candidate (`t0 = a2 + 3`), so
  // `reorg.c:fill_simple_delay_slots` would not have stolen `v0 = a1 + 1` from B3.
  const RtlControlFlowGraph neg_elig = InvertFillSimpleDelaySlots(
      make_diamond("(set (reg:SI 8 t0) (plus:SI (reg:SI 6 a2) (const_int 3)))",
                   "(set (mem:SI (symbol_ref:SI (\"g_right\"))) (reg:SI 6 a2))"),
      o2_profile);
  EXPECT_EQ(neg_elig.rpo_blocks[3].instructions.size(), 2u) << neg_elig.FormatSummary();
  EXPECT_EQ(neg_elig.rpo_blocks[3].instructions[0].find("(plus:SI (reg:SI 5 a1) (const_int 1))"),
            std::string::npos)
      << neg_elig.FormatSummary();

  // Negative 2 (`toplev.c:3142` `jump_optimize (insns, 1, 1, 0)` cross-jump guard):
  // B1 and B2 share an identical preceding store (`g_same`), so `v0 = a1 + 1` could
  // not have been at the head of B3 before `reorg.c` without `do_cross_jump` also
  // merging `g_same`.
  const RtlControlFlowGraph neg_xjump = InvertFillSimpleDelaySlots(
      make_diamond("(set (mem:SI (symbol_ref:SI (\"g_same\"))) (reg:SI 6 a2))",
                   "(set (mem:SI (symbol_ref:SI (\"g_same\"))) (reg:SI 6 a2))"),
      o2_profile);
  EXPECT_EQ(neg_xjump.rpo_blocks[3].instructions.size(), 2u) << neg_xjump.FormatSummary();
  EXPECT_EQ(neg_xjump.rpo_blocks[3].instructions[0].find("(plus:SI (reg:SI 5 a1) (const_int 1))"),
            std::string::npos)
      << neg_xjump.FormatSummary();
}

TEST(InvertFillSimpleDelaySlotsUnitTest, TreatsFloatFromIntConversionAsDelaySlotIneligible) {
  const CompilationProfile mips1_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-mcpu=r3000"}};

  // `config/mips/mips.md:2595-2660` (`floatsidf2`/`floatsisf2`) emits
  // `mtc1`/`l.s` + `cvt.*` (`length = 3..4 > 1`), so `mips.md:125-138`
  // (`define_delay`) never accepts it in a delay slot. When an unpacked return
  // delay-slot store `s.s $f0, 0($5)` must slide back before `floatsidf2` to
  // restore `kSched1` achievability, `IsIneligibleForMipsDelaySlot` allows the
  // backward slide across `floatsidf2` (`kFloat`), whereas a 1-insn eligible FP
  // op (`float_truncate`) blocks the backward slide ahead of it.
  auto make_cfg = [](const std::string& intervening_fp_op) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock b0 = MakeBlock(
        0, false,
        {
            "(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int 4)))",
            intervening_fp_op,
            "(sequence [(jump_insn (set (pc) (label_ref L1))) "
            "(insn (set (mem:SF (reg:SI 5 a1)) (reg:SF 44 $f12)) "
            "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SF 44 $f12) (nil))))])",
        },
        {1});
    RtlBasicBlock b1 = MakeBlock(1, true,
                                 {
                                     "(use (reg/i:DF 32 $f0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return cfg;
  };

  auto idx_of = [](const std::vector<std::string>& insns, std::string_view needle) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) {
        return static_cast<int>(i);
      }
    }
    return -1;
  };

  // Positive: `floatsidf2` (`(float:DF (reg:SI 7 a3))`) is ineligible for a
  // delay slot, so `InvertFillSimpleDelaySlotsWithChoices` exposes a
  // `ChoicePoint` alternative sliding `s.s $f12, 0($5)` ahead of `floatsidf2`.
  const RtlControlFlowGraph pos_cfg = make_cfg(
      "(set (reg:DF 32 $f0) (float:DF (reg:SI 7 a3))) "
      "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
  bool found_pos_slide = false;
  for (const RtlControlFlowGraph& alt : EnumerateSimpleDelaySlotAlternatives(pos_cfg, mips1_o2)) {
    ASSERT_EQ(alt.rpo_blocks.size(), 2u);
    const auto& pos_insns = alt.rpo_blocks[0].instructions;
    if (idx_of(pos_insns, "(set (mem:SF (reg:SI 5 a1)) (reg:SF 44 $f12))") <
        idx_of(pos_insns, "(float:DF (reg:SI 7 a3))")) {
      found_pos_slide = true;
      break;
    }
  }
  EXPECT_TRUE(found_pos_slide);

  // Negative contrast: `extendsfdf2` (`float_extend:DF`, 1-insn `cvt.d.s`
  // with `length = 1`) IS eligible for the jump delay slot, so Gate 1 refuses
  // to slide `s.s $f12, 0($5)` ahead of it across every alternative.
  const RtlControlFlowGraph neg_cfg = make_cfg(
      "(set (reg:DF 32 $f0) (float_extend:DF (reg:SF 46 $f14))) "
      "(expr_list:REG_DEAD (reg:SF 46 $f14) (nil))");
  for (const RtlControlFlowGraph& alt : EnumerateSimpleDelaySlotAlternatives(neg_cfg, mips1_o2)) {
    ASSERT_EQ(alt.rpo_blocks.size(), 2u);
    const auto& neg_insns = alt.rpo_blocks[0].instructions;
    EXPECT_GT(idx_of(neg_insns, "(set (mem:SF (reg:SI 5 a1)) (reg:SF 44 $f12))"),
              idx_of(neg_insns, "(float_extend:DF (reg:SF 46 $f14))"))
        << alt.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     RecombineReorgSplitIdiomsReattributesSched2NotesOnlyWhenSched2Runs) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};

  // Build a block with (a) a pure-reader store `sw $t0, 0($a2)` that `sched2`
  // hoisted past an earlier consumer `t1 = t0 + 1` carrying `(REG_DEAD t0)`,
  // and (b) a delay-slot-split 32-bit `mulsidi3` (`mult` + `mfhi $v0` + return
  // delay-slot `mflo $v1`) so `RecombineReorgSplitIdioms` triggers
  // `folded_multi_insn == true` and rebuilds liveness. Under `-O2`
  // (`toplev.c:3028-3034, 3105-3118`, `sched.c:2779-3018, 3415-3611`),
  // `RecombineReorgSplitIdioms` must re-run `AttributeSched2PureReaderRegDeadNotes`
  // and transfer `(REG_DEAD t0)` back from `t1 = t0 + 1` onto `sw $t0, 0($a2)`
  // (or restore `sched` note ordering); under `-O1` (`!RunsSched2()`), it must
  // leave pure-liveness notes untouched.
  RtlControlFlowGraph dbr_cfg;
  dbr_cfg.pass = RtlPassKind::kDbr;
  RtlBasicBlock b0 =
      MakeBlock(0, false,
                {
                    "(set (reg:SI 8 t0) (mem:SI (reg:SI 6 a2)))",
                    "(set (reg:SI 9 t1) (mem:SI (reg:SI 7 a3))) "
                    "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))",
                    "(set (mem:SI (plus:SI (reg:SI 6 a2) (const_int 4))) (reg:SI 8 t0))",
                    "(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (reg:SI 8 t0))) "
                    "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
                    "(set (mem:SI (reg:SI 6 a2)) (reg:SI 9 t1)) "
                    "(expr_list:REG_DEAD (reg:SI 6 a2) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))",
                    "(parallel[ (set (reg:SI 64 hi) (truncate:SI (lshiftrt:DI (mult:DI "
                    "(sign_extend:DI (reg:SI 4 a0)) (sign_extend:DI (reg:SI 5 a1))) "
                    "(const_int 32)))) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 hilo)) ] )",
                    "(set (reg:SI 2 v0) (reg:SI 64 hi))",
                    "(use (reg/i:DI 2 v0))",
                    "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                    "(insn (set (reg:SI 3 v1) (reg:SI 65 lo)))])",
                },
                {});
  dbr_cfg.rpo_blocks = {std::move(b0)};

  // Positive (`-O2`): `mulsidi3` folds (`mult:DI` into `reg:DI 64 hi`), AND
  // `CanonicalizeCfgLivenessNoteOrder(/*sched_note_order=*/true)` reorders
  // multi-death notes on `[4]` (`REG_DEAD a2` before `REG_DEAD t1`, matching
  // `sched.c:2779-3018` `attach_deaths` prepending RHS then LHS).
  const RtlControlFlowGraph lifted_o2 = InvertFillSimpleDelaySlots(dbr_cfg, o2_prof);
  ASSERT_EQ(lifted_o2.rpo_blocks.size(), 1u);
  bool folded_o2 = false;
  bool found_store_o2 = false;
  for (const std::string& insn : lifted_o2.rpo_blocks[0].instructions) {
    if (insn.find("(set (reg:DI 64 hi) (mult:DI") != std::string::npos) {
      folded_o2 = true;
    }
    if (insn.find("(set (mem:SI (reg:SI 6 a2)) (reg:SI 9 t1))") != std::string::npos) {
      found_store_o2 = true;
      const size_t pos_t1 = insn.find("REG_DEAD (reg:SI 9 t1)");
      const size_t pos_a2 = insn.find("REG_DEAD (reg:SI 6 a2)");
      ASSERT_NE(pos_t1, std::string::npos) << insn;
      ASSERT_NE(pos_a2, std::string::npos) << insn;
      EXPECT_LT(pos_a2, pos_t1) << insn;
    }
  }
  EXPECT_TRUE(folded_o2) << lifted_o2.FormatSummary();
  EXPECT_TRUE(found_store_o2) << lifted_o2.FormatSummary();

  // Negative (`-O1`): `mulsidi3` still folds, but `!RunsSched1()` keeps flow.c
  // note order (`REG_DEAD t1` before `REG_DEAD a2`) without re-running `sched`
  // note canonicalization.
  const RtlControlFlowGraph lifted_o1 = InvertFillSimpleDelaySlots(dbr_cfg, o1_prof);
  ASSERT_EQ(lifted_o1.rpo_blocks.size(), 1u);
  bool folded_o1 = false;
  bool found_store_o1 = false;
  for (const std::string& insn : lifted_o1.rpo_blocks[0].instructions) {
    if (insn.find("(set (reg:DI 64 hi) (mult:DI") != std::string::npos) {
      folded_o1 = true;
    }
    if (insn.find("(set (mem:SI (reg:SI 6 a2)) (reg:SI 9 t1))") != std::string::npos) {
      found_store_o1 = true;
      const size_t pos_t1 = insn.find("REG_DEAD (reg:SI 9 t1)");
      const size_t pos_a2 = insn.find("REG_DEAD (reg:SI 6 a2)");
      ASSERT_NE(pos_t1, std::string::npos) << insn;
      ASSERT_NE(pos_a2, std::string::npos) << insn;
      EXPECT_LT(pos_t1, pos_a2) << insn;
    }
  }
  EXPECT_TRUE(folded_o1) << lifted_o1.FormatSummary();
  EXPECT_TRUE(found_store_o1) << lifted_o1.FormatSummary();
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     ConditionChainUnpacksCrossJumpedFpConsumerAndCoveredXferSlot) {
  CompilationProfile mips1_prof;
  mips1_prof.optimize_level = 2;
  mips1_prof.c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"};

  CompilationProfile r4k_prof;
  r4k_prof.optimize_level = 2;
  r4k_prof.c_flags = {"-O2", "-mcpu=r4000", "-Wa,-g"};

  // Positive 1 (`-mips1`): `li.s $f2` (`xfer` latency 2) at index 0 is already
  // covered by `addu v1, v0, 17` at index 1, so `add.s $f4, $f0, $f2` steps
  // before the `li v0, 131072 ; sltu v0, v0, a1` condition chain (index 2).
  auto make_join_cfg = [](bool include_li_s, bool include_intervening_addu) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    std::vector<std::string> b3_insns;
    if (include_li_s) {
      b3_insns.push_back("(set (reg:SF 34 $f2) (const_double:SF (cc0) 0 1072693248))");
    }
    if (include_intervening_addu) {
      b3_insns.push_back("(set (reg:SI 3 v1) (plus:SI (reg:SI 2 v0) (const_int 17)))");
    }
    b3_insns.push_back("(set (reg:SI 2 v0) (const_int 131072))");
    b3_insns.push_back("(set (reg:SI 2 v0) (ltu:SI (reg:SI 2 v0) (reg:SI 5 a1)))");
    b3_insns.push_back(
        "(sequence[ "
        "(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) "
        "(label_ref L4) (pc)))) "
        "(insn (set (reg:SF 36 $f4) (plus:SF (reg:SF 32 $f0) (reg:SF 34 $f2))) "
        "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))) ] )");
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (pc) (if_then_else (ge:SI (reg:SI 4 a0) (const_int 0)) "
                   "(label_ref L2) (pc)))"},
                  {2, 1}),
        MakeBlock(1, false,
                  {"(set (reg:SF 32 $f0) (mult:SF (reg:SF 34 $f2) (reg:SF 32 $f0)))",
                   "(set (reg:SI 2 v0) (neg:SI (reg:SI 4 a0)))", "(set (pc) (label_ref L3))"},
                  {3}),
        MakeBlock(2, true,
                  {"(set (reg:SF 32 $f0) (mult:SF (reg:SF 34 $f2) (reg:SF 32 $f0)))",
                   "(set (reg:SI 2 v0) (xor:SI (reg:SI 4 a0) (const_int 1)))"},
                  {3}),
        MakeBlock(3, true, std::move(b3_insns), {5, 4}),
        MakeBlock(4, false, {"(set (reg:SI 2 v0) (const_int 1))", "(set (pc) (label_ref L5))"},
                  {5}),
        MakeBlock(5, true,
                  {"(set (reg:SI 2 v0) (plus:SI (reg:SI 3 v1) (const_int 1)))",
                   "(set (reg/i:SF 32 $f0) (reg:SF 36 $f4))", "(use (reg/i:SF 32 $f0))",
                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 32, 34}}, {1, {4, 5, 32, 34}}, {2, {4, 5, 32, 34}},
        {3, {2, 5, 32, 34}}, {4, {3, 36}},        {5, {3, 36}},
    };
    return cfg;
  };

  {
    const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(
        make_join_cfg(/*include_li_s=*/true, /*include_intervening_addu=*/true), mips1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 6u);
    ASSERT_EQ(lifted.rpo_blocks[3].instructions.size(), 6u);
    EXPECT_NE(lifted.rpo_blocks[3].instructions[2].find("(plus:SF (reg:SF 32 $f0)"),
              std::string::npos)
        << lifted.FormatSummary();
  }

  // Positive 2 (R4000): `IsCrossJumpedFpConsumerDelaySlot` preserves the
  // pre-condition-chain placement (`B3[1]`) instead of letting
  // `SelectSched1AchievableDelaySlotPositions` push `add.s` back to `B3[3]`.
  {
    const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(
        make_join_cfg(/*include_li_s=*/false, /*include_intervening_addu=*/true), r4k_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 6u);
    ASSERT_EQ(lifted.rpo_blocks[3].instructions.size(), 5u);
    EXPECT_NE(lifted.rpo_blocks[3].instructions[1].find("(plus:SF (reg:SF 32 $f0)"),
              std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative: when `li.s $f2` is immediately adjacent to the condition chain
  // (no intervening instruction covering the 2-cycle `xfer` latency), `add.s`
  // must NOT step back immediately next to `li.s $f2`.
  {
    const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(
        make_join_cfg(/*include_li_s=*/true, /*include_intervening_addu=*/false), mips1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 6u);
    ASSERT_EQ(lifted.rpo_blocks[3].instructions.size(), 5u);
    EXPECT_NE(lifted.rpo_blocks[3].instructions[3].find("(plus:SF (reg:SF 32 $f0)"),
              std::string::npos)
        << lifted.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     ReordersO1DelaySlotAheadOfJumpInputReloadAndSkipsConflictingSlot) {
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  auto make_o1_cfg = [](const std::string& slot_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.basic_block_live_at_start = {{1, {2}}, {2, {2}}};
    RtlBasicBlock b0 = MakeBlock(
        0, false,
        {
            "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))",
            "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 8 t0) (const_int 0)) "
            "(label_ref L2) (pc))) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))) "
            "(insn " +
                slot_insn + ")])",
        },
        {1, 2});
    RtlBasicBlock b1 = MakeBlock(1, false,
                                 {
                                     "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))",
                                     "(use (reg/i:SI 2 v0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    RtlBasicBlock b2 = MakeBlock(2, true,
                                 {
                                     "(use (reg/i:SI 2 v0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return cfg;
  };

  // Positive (`reload1.c:6583` + `reorg.c:2901-2955`): at `-O1`, an independent
  // constant load `(set (reg:SI 2 v0) (const_int 7))` unpacked from a conditional
  // jump's delay slot swaps ahead of the jump's stack-slot input reload
  // `(set (reg:SI 8 t0) (mem:SI (+ sp 16)))` so the input reload stays adjacent
  // to the jump.
  {
    const RtlControlFlowGraph lifted =
        InvertFillSimpleDelaySlots(make_o1_cfg("(set (reg:SI 2 v0) (const_int 7))"), o1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 3u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[0].find("(const_int 7)"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[1].find("(mem:SI (plus:SI (reg:SI 29 sp)"),
              std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative: when the delay-slot instruction reads the reloaded register `$8`,
  // swapping ahead of the reload would violate the data dependence, so it stays
  // after the reload.
  {
    const RtlControlFlowGraph lifted =
        InvertFillSimpleDelaySlots(make_o1_cfg("(set (reg:SI 2 v0) (reg:SI 8 t0))"), o1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 3u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[0].find("(mem:SI (plus:SI (reg:SI 29 sp)"),
              std::string::npos)
        << lifted.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     O1ConditionChainDoesNotSplitStackReloadFromComparisonButStopsAtNonStackLoad) {
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  auto make_cfg = [](const std::string& load_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.basic_block_live_at_start = {{1, {3}}, {2, {3}}};
    RtlBasicBlock b0 = MakeBlock(
        0, false,
        {
            load_insn,
            "(set (reg:SI 2 v0) (lt:SI (reg:SI 8 t0) (reg:SI 5 a1))) "
            "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
            "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) "
            "(label_ref L2) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))) "
            "(insn (set (reg:SI 3 v1) (const_int 9)))])",
        },
        {1, 2});
    RtlBasicBlock b1 = MakeBlock(1, false,
                                 {
                                     "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (const_int 1)))",
                                     "(use (reg/i:SI 2 v0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    RtlBasicBlock b2 = MakeBlock(2, true,
                                 {
                                     "(set (reg/i:SI 2 v0) (reg:SI 3 v1))",
                                     "(use (reg/i:SI 2 v0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return cfg;
  };

  // Positive (`-O1`, `!runs_sched2`, `reload1.c:6239`): unpacked delay-slot
  // `(set v1 9)` steps ahead of BOTH `lt:SI` and its adjacent stack-slot input
  // reload `(set t0 (mem:SI (+ sp 16)))` so the reload stays glued to `lt:SI`.
  {
    const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(
        make_cfg("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))"), o1_prof);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 4u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[0].find("(const_int 9)"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[1].find("(mem:SI (plus:SI (reg:SI 29 sp)"),
              std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative 1 (non-stack memory load at `-O1`): stops at `lt:SI`, leaving
  // `(mem:SI (reg:SI 4 a0))` at index 0.
  {
    const RtlControlFlowGraph lifted =
        InvertFillSimpleDelaySlots(make_cfg("(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))"), o1_prof);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 4u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[0].find("(mem:SI (reg:SI 4 a0))"),
              std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[1].find("(const_int 9)"), std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative 2 (`-O2`, `runs_sched2 == true`): stops at `lt:SI` without
  // stepping across the stack load.
  {
    const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(
        make_cfg("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))"), o2_prof);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 4u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[0].find("(mem:SI (plus:SI (reg:SI 29 sp)"),
              std::string::npos)
        << lifted.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     O1CallDelaySlotDoesNotSplitAdjacentFprOutputReloadIntoArgPair) {
  // Mirrors `reload1.c:6237-6246` (`emit_reload_insns`): without `sched2`
  // (`-O1`), an unpacked `a0` call-delay-slot insn must NOT step ahead of an
  // adjacent `DFmode` FPR->GPR output reload `(set (reg:DF 6 a2) (reg:DF 32 $f0))`
  // (which would split it from its producer `plus:DF`), whereas a standalone
  // `DFmode` arg move `(set (reg:DF 6 a2) (reg:DF 52 $f20))` with `REG_DEAD`
  // still reorders to argument order.
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto make_call_cfg = [](bool is_output_reload) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    std::vector<std::string> insns;
    if (is_output_reload) {
      insns = {
          "(set (reg:DF 32 $f0) (plus:DF (reg:DF 36 $f4) (reg:DF 52 $f20))) "
          "(expr_list:REG_DEAD (reg:DF 36 $f4) (nil))",
          "(set (reg:DF 6 a2) (reg:DF 32 $f0))",
          "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
          "(symbol_ref:SI (\"Helper\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
          "(insn (set (reg:SI 4 a0) (reg:SI 16 s0)))])",
          "(use (reg/i:SI 2 v0))",
          "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
      };
    } else {
      insns = {
          "(set (reg:DF 6 a2) (reg:DF 52 $f20)) (expr_list:REG_DEAD (reg:DF 52 $f20) (nil))",
          "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
          "(symbol_ref:SI (\"Helper\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
          "(insn (set (reg:SI 4 a0) (reg:SI 16 s0)))])",
          "(use (reg/i:SI 2 v0))",
          "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
      };
    }
    cfg.rpo_blocks = {MakeBlock(0, false, std::move(insns), {})};
    return cfg;
  };

  {
    const RtlControlFlowGraph pos =
        InvertFillSimpleDelaySlots(make_call_cfg(/*is_output_reload=*/true), o1_prof);
    ASSERT_GE(pos.rpo_blocks[0].instructions.size(), 4u) << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[0].instructions[0].find("(plus:DF "), std::string::npos)
        << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[0].instructions[1].find("(set (reg:DF 6 a2) (reg:DF 32 $f0))"),
              std::string::npos)
        << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[0].instructions[2].find("(set (reg:SI 4 a0) (reg:SI 16 s0))"),
              std::string::npos)
        << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg =
        InvertFillSimpleDelaySlots(make_call_cfg(/*is_output_reload=*/false), o1_prof);
    ASSERT_GE(neg.rpo_blocks[0].instructions.size(), 3u) << neg.FormatSummary();
    EXPECT_NE(neg.rpo_blocks[0].instructions[0].find("(set (reg:SI 4 a0) (reg:SI 16 s0))"),
              std::string::npos)
        << neg.FormatSummary();
    EXPECT_NE(neg.rpo_blocks[0].instructions[1].find("(set (reg:DF 6 a2) (reg:DF 52 $f20))"),
              std::string::npos)
        << neg.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     HoistsDelaySlotSplitDiAddTailBehindLengthGt1InsnsAndSkipsEligibleIntervening) {
  // Mirrors `reorg.c:2901-2955` (`fill_simple_delay_slots`) + `mips.md:453-480`
  // (`adddi3_internal_1`): when `reorg` splits a 4-word big-endian `DImode` add
  // behind a delay-slot-ineligible `length > 1` `xor:DI` insn and moves its 4th
  // word (`addu dH, dH, tmp`) into a `CALL_INSN` delay slot, hoisting the 4th
  // word back behind `xor:DI` lets `RecombineReorgSplitIdioms` fold all 4 words
  // back into the `adddi3_internal_1` `PARALLEL`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto make_cfg = [](bool include_eligible_intervening) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    std::vector<std::string> insns = {
        "(set (reg:SI 5 a1) (plus:SI (reg:SI 21 s5) (reg:SI 19 s3)))",
        "(set (reg:SI 2 v0) (ltu:SI (reg:SI 5 a1) (reg:SI 21 s5)))",
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 20 s4) (reg:SI 18 s2)))",
        "(set (reg:DI 16 s0) (xor:DI (reg:DI 16 s0) (reg:DI 18 s2)))",
    };
    if (include_eligible_intervening) {
      // Single-word independent `length == 1` insn eligible for the call delay
      // slot: `reorg`'s backward scan would have picked this insn before ever
      // splitting `adddi3_internal_1`, so hoisting must NOT cross it.
      insns.push_back("(set (reg:SI 22 s6) (plus:SI (reg:SI 22 s6) (const_int 1)))");
    }
    insns.push_back(
        "(sequence [(call_insn (parallel[ (set (reg:DI 2 v0) (call (mem:SI "
        "(symbol_ref:SI (\"SinkDi\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
        "(insn (set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (reg:SI 2 v0))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil)))])");
    insns.push_back("(use (reg/i:DI 2 v0))");
    insns.push_back("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks = {MakeBlock(0, false, std::move(insns), {})};
    return cfg;
  };

  // Positive: `xor:DI` has `length > 1` (ineligible for delay slot), so the 4th
  // word hoists behind `xor:DI` and folds into the `adddi3_internal_1` PARALLEL.
  {
    const RtlControlFlowGraph pos =
        InvertFillSimpleDelaySlots(make_cfg(/*include_eligible_intervening=*/false), o2_prof);
    ASSERT_EQ(pos.rpo_blocks.size(), 1u);
    EXPECT_NE(pos.rpo_blocks[0].instructions[0].find("(plus:DI (reg:DI 18 s2) (reg:DI 20 s4))"),
              std::string::npos)
        << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[0].instructions[1].find("(xor:DI "), std::string::npos)
        << pos.FormatSummary();
  }

  // Negative: an intervening delay-slot-eligible `length == 1` insn blocks
  // hoisting, so the 3-word prefix is NOT folded into `plus:DI`.
  {
    const RtlControlFlowGraph neg =
        InvertFillSimpleDelaySlots(make_cfg(/*include_eligible_intervening=*/true), o2_prof);
    ASSERT_EQ(neg.rpo_blocks.size(), 1u);
    for (const std::string& insn : neg.rpo_blocks[0].instructions) {
      EXPECT_EQ(insn.find("(plus:DI "), std::string::npos) << neg.FormatSummary();
    }
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest, InvertsForwardScanTrySplitIntoCallDelaySlotRightInverse) {
  // Mirrors `reorg.c:2998-3081` (`fill_simple_delay_slots` forward-scan
  // `try_split(..., 0)` for a `CALL_INSN` when no backward delay-slot candidate
  // exists): GCC splits a post-call callee-saved `movdi` (`mips.md:3050-3059`)
  // or `movsi` `large_int` (`mips.md:3208-3221`), moves piece 0 into the call's
  // delay slot, and leaves piece 1 after the call.
  const CompilationProfile o2_g0{.optimize_level = 2,
                                 .c_flags = {"-O2", "-G", "0", "-mips2", "-mcpu=r4000"}};
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(o2_g0);
  ProductionFillSimpleDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  // 1. Positive (`mips.md:3050-3059` `movdi` forward split): no eligible
  //    backward insn before `call` (`sw g_flag` is ineligible under `-G 0`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (mem:SI (symbol_ref:SI (\"g_flag\"))) (reg:SI 4 a0))",
                      "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
                      "(symbol_ref:SI (\"helper\"))) (const_int 0))) (clobber (reg:SI 31 ra)) ] )) "
                      "(insn (set (subreg:SI (reg:DI 16 s0) 0) (subreg:SI (reg:DI 18 s2) 0)))])",
                      "(set (subreg:SI (reg:DI 16 s0) 1) (subreg:SI (reg:DI 18 s2) 1))",
                      "(set (mem:DI (reg:SI 18 s2)) (reg:DI 16 s0))",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {})};
    cfg.rpo_blocks[0].rtl_insns[1].has_explicit_call_fusage = true;
    cfg.rpo_blocks[0].rtl_insns[1].call_fusage.clear();
    const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(cfg, o2_g0);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    ASSERT_GE(lifted.rpo_blocks[0].instructions.size(), 4u) << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[1].find("(call "), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[2], "(set (reg:DI 16 s0) (reg:DI 18 s2))")
        << lifted.FormatSummary();

    const RightInverseResult res = verifier.VerifyDbrStageRightInverse(cfg, lifted);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                             << lifted.FormatSummary() << "\nactual:\n"
                             << res.actual_summary;
  }

  // 2. Positive (`mips.md:3208-3221` `movsi` `large_int` forward split):
  //    `lui $s0, 0x1234` in the call delay slot + `ori $s0, $s0, 0x5678` after
  //    the call recombine into `(set (reg:SI 16 s0) (const_int 305419896))`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (mem:SI (symbol_ref:SI (\"g_flag\"))) (reg:SI 4 a0))",
                      "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
                      "(symbol_ref:SI (\"helper\"))) (const_int 0))) (clobber (reg:SI 31 ra)) ] )) "
                      "(insn (set (reg:SI 16 s0) (const_int 305397760)))])",
                      "(set (reg:SI 16 s0) (ior:SI (reg:SI 16 s0) (const_int 22136)))",
                      "(use (reg/i:SI 2 v0))",
                      "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                      "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0))))])",
                  },
                  {})};
    cfg.rpo_blocks[0].rtl_insns[1].has_explicit_call_fusage = true;
    cfg.rpo_blocks[0].rtl_insns[1].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
    };
    const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(cfg, o2_g0);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    ASSERT_GE(lifted.rpo_blocks[0].instructions.size(), 4u) << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[1].find("(call "), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[2], "(set (reg:SI 16 s0) (const_int 305419896))")
        << lifted.FormatSummary();

    const RightInverseResult res = verifier.VerifyDbrStageRightInverse(cfg, lifted);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                             << lifted.FormatSummary() << "\nactual:\n"
                             << res.actual_summary;
  }

  // 3. Negative: when an eligible backward candidate (`t0 = 1`) exists before
  //    the call, forward-scan `try_split` cannot have fired, so the delay-slot
  //    `lui` unpacks BEFORE the call rather than recombining after it.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {MakeBlock(
        0, false,
        {
            "(set (reg:SI 8 t0) (const_int 1))",
            "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
            "(symbol_ref:SI (\"helper\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
            "(insn (set (reg:SI 16 s0) (const_int 305397760)))])",
            "(set (reg:SI 16 s0) (ior:SI (reg:SI 16 s0) (const_int 22136)))",
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0)))",
            "(use (reg/i:SI 2 v0))",
            "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
        },
        {})};
    const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(cfg, o2_g0);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[1].find("(const_int 305397760)"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[2].find("(call "), std::string::npos)
        << lifted.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     PreservesSched2PureReaderRegDeadOnZeroFrameLeafReturnDelaySlot) {
  // Mirrors `toplev.c:3117, 3142` (`jump2` trailing `return_internal` on a
  // zero-frame leaf) + `sched.c:3532-3610` (`sched2` never recomputes
  // `REG_DEAD` notes when `reload_completed != 0`) + `reorg.c:2917-2924`:
  // `sched2` schedules `addu v0 = v0 + v1 (REG_DEAD v1)` ahead of the leaf
  // store `sw g_out, v1`, and `reorg` pulls `addu` into `(return)`'s delay
  // slot across `sw g_out, v1` and `(use v0)`.
  const CompilationProfile o2_g8{.optimize_level = 2,
                                 .c_flags = {"-O2", "-G", "8", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o1_g8{.optimize_level = 1,
                                 .c_flags = {"-O1", "-G", "8", "-mips2", "-mcpu=r4000"}};

  RtlControlFlowGraph dbr_cfg;
  dbr_cfg.pass = RtlPassKind::kDbr;
  dbr_cfg.rpo_blocks = {
      MakeBlock(0, false,
                {
                    "(set (reg:SI 2 v0) (mem:SI (symbol_ref:SI (\"g_b\"))))",
                    "(set (reg:SI 3 v1) (mem:SI (symbol_ref:SI (\"g_a\"))))",
                    "(set (mem:SI (symbol_ref:SI (\"g_out\"))) (reg:SI 3 v1))",
                    "(use (reg/i:SI 2 v0))",
                    "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                    "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
                    "(expr_list:REG_DEAD (reg:SI 3 v1) (nil)))])",
                },
                {}),
  };

  // Positive (`-O2`): `InvertFillSimpleDelaySlotsWithChoices` exposes a
  // `ChoicePoint` alternative moving `addu v0 = v0 + v1` ahead of `sw g_out, v1`
  // while preserving `REG_DEAD v1` on `addu` (`sched.c:3532-3610`).
  const std::vector<RtlControlFlowGraph> alts_o2 =
      EnumerateSimpleDelaySlotAlternatives(dbr_cfg, o2_g8);
  const RtlControlFlowGraph* preserved_alt = nullptr;
  for (const RtlControlFlowGraph& alt : alts_o2) {
    if (alt.rpo_blocks[0].instructions.size() == 6u &&
        alt.rpo_blocks[0].instructions[2].find("(plus:SI (reg:SI 2 v0) (reg:SI 3 v1))") !=
            std::string::npos &&
        alt.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 3 v1)") != std::string::npos &&
        alt.rpo_blocks[0].instructions[3].find("(mem:SI (symbol_ref:SI (\"g_out\")))") !=
            std::string::npos &&
        alt.rpo_blocks[0].instructions[3].find("REG_DEAD (reg:SI 3 v1)") == std::string::npos) {
      preserved_alt = &alt;
      break;
    }
  }
  ASSERT_NE(preserved_alt, nullptr);

  // Real GCC `reorg.c:2283-2306` (`update_reg_dead_notes`) turns `REG_DEAD v1`
  // on `addu` into `(REG_DEAD (const_int 0))` when pulling `addu` past
  // `sw g_out, v1`; verify `preserved_alt` replays bit-identically into that
  // exact `.12.dbr` sequence.
  RtlControlFlowGraph expected_dbr = dbr_cfg;
  expected_dbr.rpo_blocks[0].instructions[4] =
      "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
      "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
      "(expr_list:REG_DEAD (const_int 0) (nil)))])";
  expected_dbr.rpo_blocks[0].SyncRtlInsnsFromInstructions();

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(o2_g8);
  ProductionFillSimpleDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const RightInverseResult res = verifier.VerifyDbrStageRightInverse(expected_dbr, *preserved_alt);
  EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n"
                           << preserved_alt->FormatSummary() << "\nactual:\n"
                           << res.actual_summary;

  // Negative (`-O1`, `!RunsSched1 && !RunsSched2`): `alt = 0` keeps `addu`
  // after `sw g_out, v1`, and no `-O1` alternative preserves `sched2`'s
  // pure-reader `REG_DEAD v1` on `addu` ahead of `sw g_out, v1` (any `-O1`
  // relocation transfers `REG_DEAD v1` onto `sw g_out, v1` per
  // `reorg.c:2283-2306`).
  std::vector<ChoicePoint> o1_choices;
  const std::vector<RtlControlFlowGraph> alts_o1 =
      EnumerateSimpleDelaySlotAlternatives(dbr_cfg, o1_g8, &o1_choices);
  for (const RtlControlFlowGraph& alt : alts_o1) {
    const bool keeps_sched2_dead_ahead =
        alt.rpo_blocks[0].instructions.size() == 6u &&
        alt.rpo_blocks[0].instructions[2].find("(plus:SI (reg:SI 2 v0) (reg:SI 3 v1))") !=
            std::string::npos &&
        alt.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 3 v1)") != std::string::npos &&
        alt.rpo_blocks[0].instructions[3].find("(mem:SI (symbol_ref:SI (\"g_out\")))") !=
            std::string::npos &&
        alt.rpo_blocks[0].instructions[3].find("REG_DEAD (reg:SI 3 v1)") == std::string::npos;
    EXPECT_FALSE(keeps_sched2_dead_ahead) << alt.FormatSummary();
  }
  const RtlControlFlowGraph& lifted_o1 = alts_o1[0];
  ASSERT_EQ(lifted_o1.rpo_blocks[0].instructions.size(), 6u) << lifted_o1.FormatSummary();
  EXPECT_NE(lifted_o1.rpo_blocks[0].instructions[2].find("(mem:SI (symbol_ref:SI (\"g_out\")))"),
            std::string::npos)
      << lifted_o1.FormatSummary();
  EXPECT_NE(lifted_o1.rpo_blocks[0].instructions[3].find("(plus:SI (reg:SI 2 v0) (reg:SI 3 v1))"),
            std::string::npos)
      << lifted_o1.FormatSummary();
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     CanonicalPrologueAllowsBlock0InterleavedFpSaveAndCallDelaySlot) {
  // Mirrors `toplev.c:3103` + `config/mips/mips.c:4614-4821`: in block 0,
  // `sched2` schedules `t0 = sp + 16` ahead of the canonical prologue saves
  // `sw $ra, 32($sp)` and `s.s $f20, 24($sp)`, leaving `lw $v0, ($t0)` followed
  // immediately by `v0 += 7` (load-use stall) in the default unpack, while
  // Stage 0 conservatively lists `$a0, $a1, $a2` in `call_fusage`.
  // `IsSched2AchievableWithPredictedB0ArgCopies` must check
  // `IsSched2AchievableWithCanonicalPrologue(seq)` directly first so
  // `$a0 = $a1 + 3` relocates into the load-use slot ahead of `v0 += 7`.
  const CompilationProfile o2_g0{.optimize_level = 2,
                                 .c_flags = {"-O2", "-G", "0", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o1_g0{.optimize_level = 1,
                                 .c_flags = {"-O1", "-G", "0", "-mips2", "-mcpu=r4000"}};

  RtlControlFlowGraph dbr_cfg;
  dbr_cfg.pass = RtlPassKind::kDbr;
  RtlBasicBlock b0 =
      MakeBlock(0, false,
                {
                    "(set (reg/f:SI 29 sp) (plus:SI (reg/f:SI 29 sp) (const_int -40)))",
                    "(set (reg:SI 8 t0) (plus:SI (reg/f:SI 29 sp) (const_int 16)))",
                    "(set (mem:SI (plus:SI (reg/f:SI 29 sp) (const_int 32))) (reg:SI 31 ra))",
                    "(set (mem:SF (plus:SI (reg/f:SI 29 sp) (const_int 24))) (reg:SF 52 $f20))",
                    "(set (reg:SI 2 v0) (mem:SI (reg:SI 8 t0))) "
                    "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
                    "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 7)))",
                    "(set (mem:SI (symbol_ref:SI (\"g_flag\"))) (reg:SI 2 v0)) "
                    "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                    "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
                    "(symbol_ref:SI (\"helper\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
                    "(insn (set (reg:SI 4 a0) (plus:SI (reg:SI 5 a1) (const_int 3))) "
                    "(expr_list:REG_DEAD (reg:SI 5 a1) (nil)))])",
                    "(use (reg/i:SI 2 v0))",
                    "(set (reg:SF 52 $f20) (mem:SF (plus:SI (reg/f:SI 29 sp) (const_int 24))))",
                    "(set (reg:SI 31 ra) (mem:SI (plus:SI (reg/f:SI 29 sp) (const_int 32))))",
                    "(set (reg/f:SI 29 sp) (plus:SI (reg/f:SI 29 sp) (const_int 40)))",
                    "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                },
                {});
  b0.rtl_insns[7].has_explicit_call_fusage = true;
  for (int reg : {4, 5, 6}) {
    b0.rtl_insns[7].call_fusage.push_back(
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, reg)));
  }
  dbr_cfg.rpo_blocks = {std::move(b0)};

  // Positive (`-O2`): `$a0 = $a1 + 3` moves to index 5 (between `lw $v0, ($t0)`
  // and `v0 += 7`), filling the load-use stall via canonical-prologue `sched2`
  // achievability.
  const RtlControlFlowGraph lifted_o2 = InvertFillSimpleDelaySlots(dbr_cfg, o2_g0);
  ASSERT_EQ(lifted_o2.rpo_blocks[0].instructions.size(), 14u) << lifted_o2.FormatSummary();
  EXPECT_NE(lifted_o2.rpo_blocks[0].instructions[5].find("(set (reg:SI 4 a0)"), std::string::npos)
      << lifted_o2.FormatSummary();

  // Negative (`-O1`): stays at index 7 (right before the call).
  const RtlControlFlowGraph lifted_o1 = InvertFillSimpleDelaySlots(dbr_cfg, o1_g0);
  ASSERT_EQ(lifted_o1.rpo_blocks[0].instructions.size(), 14u) << lifted_o1.FormatSummary();
  EXPECT_NE(lifted_o1.rpo_blocks[0].instructions[7].find("(set (reg:SI 4 a0)"), std::string::npos)
      << lifted_o1.FormatSummary();
}

TEST(InvertFillSimpleDelaySlotsUnitTest, WitnessedDeletedB0NoopArgCopyRelocatesAheadOfRaSave) {
  // Mirrors `config/mips/mips.c:4614-4821` + `sched.c:1488` + `jump.c:427-464`:
  // when `[sp+20] = $s1` is hoisted ahead of `sw $ra, 24($sp)` and `$s1 = $a1`
  // (without `REG_DEAD $a1`, `$a1` in `call_fusage`, `$s1` live after the call)
  // sits in the call delay slot, Stage 2 will restore `$a1 = $s1` before the
  // call. `IsSched2AchievableWithPredictedB0ArgCopies` must enforce achievability
  // WITH `$a1 = $s1`, relocating `$s1 = $a1` ahead of `sw $ra, 24($sp)` (index 4).
  // When `sw $ra, 24($sp)` precedes `[sp+20] = $s1` (unwitnessed), bare `seq` is
  // already achievable with `$s1 = $a1` filling `lw $a0`'s load-use slot at index 6.
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-G", "0"}};

  auto make_cfg = [](bool s1_save_before_ra) {
    std::vector<std::string> insns = {
        "(set (reg/f:SI 29 sp) (plus:SI (reg/f:SI 29 sp) (const_int -32)))",
        "(set (mem:SI (plus:SI (reg/f:SI 29 sp) (const_int 16))) (reg:SI 16 s0))",
        "(set (reg:SI 16 s0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
    };
    if (s1_save_before_ra) {
      insns.push_back("(set (mem:SI (plus:SI (reg/f:SI 29 sp) (const_int 20))) (reg:SI 17 s1))");
      insns.push_back("(set (mem:SI (plus:SI (reg/f:SI 29 sp) (const_int 24))) (reg:SI 31 ra))");
    } else {
      insns.push_back("(set (mem:SI (plus:SI (reg/f:SI 29 sp) (const_int 24))) (reg:SI 31 ra))");
      insns.push_back("(set (mem:SI (plus:SI (reg/f:SI 29 sp) (const_int 20))) (reg:SI 17 s1))");
    }
    insns.push_back("(set (reg:SI 4 a0) (mem:SI (reg:SI 16 s0)))");
    insns.push_back(
        "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
        "(symbol_ref:SI (\"helper\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
        "(insn (set (reg:SI 17 s1) (reg:SI 5 a1)))])");
    insns.push_back(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 17 s1))) "
        "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))");
    insns.push_back("(use (reg/i:SI 2 v0))");
    insns.push_back("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg/f:SI 29 sp) (const_int 24))))");
    insns.push_back("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg/f:SI 29 sp) (const_int 20))))");
    insns.push_back("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg/f:SI 29 sp) (const_int 16))))");
    insns.push_back("(set (reg/f:SI 29 sp) (plus:SI (reg/f:SI 29 sp) (const_int 32)))");
    insns.push_back("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock b0 = MakeBlock(0, false, std::move(insns), {});
    b0.rtl_insns[6].has_explicit_call_fusage = true;
    b0.rtl_insns[6].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 5)),
    };
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  // Positive: `[sp+20] = s1` hoisted before `sw $ra, 24($sp)` -> Stage 1
  // exposes a `ChoicePoint` alternative placing `$s1 = $a1` at index 4 (before
  // `sw $ra, 24($sp)`), and `MakeStages0To6PipelineSolver` backtracks Stage 1
  // on Stage 3's `kSched2` conflict (after Stage 2 restores `$a1 = $s1`) to
  // select index 4.
  const RtlControlFlowGraph hoisted_cfg = make_cfg(/*s1_save_before_ra=*/true);
  bool found_before_ra = false;
  for (const RtlControlFlowGraph& alt :
       EnumerateSimpleDelaySlotAlternatives(hoisted_cfg, o2_mips1)) {
    if (alt.rpo_blocks[0].instructions.size() == 15u &&
        alt.rpo_blocks[0].instructions[4] == "(set (reg:SI 17 s1) (reg:SI 5 a1))") {
      found_before_ra = true;
      break;
    }
  }
  EXPECT_TRUE(found_before_ra);
  const PipelineSolver solver = MakeStages0To6PipelineSolver(o2_mips1, RtlPassKind::kGreg);
  const PipelineSearchResult solved_hoisted = solver.SolveFromCfg(hoisted_cfg);
  ASSERT_TRUE(solved_hoisted.ok) << solved_hoisted.last_conflict.reason;
  EXPECT_GT(solved_hoisted.stats.backtracks, 0u);
  const RtlControlFlowGraph& s1_hoisted =
      solved_hoisted.stage_cfgs.at(PipelineStage::kStage1DbrSchedule);
  ASSERT_EQ(s1_hoisted.rpo_blocks[0].instructions.size(), 15u) << s1_hoisted.FormatSummary();
  EXPECT_EQ(s1_hoisted.rpo_blocks[0].instructions[4], "(set (reg:SI 17 s1) (reg:SI 5 a1))")
      << s1_hoisted.FormatSummary();

  // Negative: `sw $ra, 24($sp)` before `[sp+20] = s1` (not hoisted) -> `$s1 = $a1`
  // stays at index 6 (after `lw $a0, ($s0)`) with zero backtracks.
  const RtlControlFlowGraph unhoisted_cfg = make_cfg(/*s1_save_before_ra=*/false);
  const PipelineSearchResult solved_unhoisted = solver.SolveFromCfg(unhoisted_cfg);
  ASSERT_TRUE(solved_unhoisted.ok) << solved_unhoisted.last_conflict.reason;
  EXPECT_EQ(solved_unhoisted.stats.backtracks, 0u);
  const RtlControlFlowGraph& s1_unhoisted =
      solved_unhoisted.stage_cfgs.at(PipelineStage::kStage1DbrSchedule);
  ASSERT_EQ(s1_unhoisted.rpo_blocks[0].instructions.size(), 15u) << s1_unhoisted.FormatSummary();
  EXPECT_EQ(s1_unhoisted.rpo_blocks[0].instructions[6], "(set (reg:SI 17 s1) (reg:SI 5 a1))")
      << s1_unhoisted.FormatSummary();
}

TEST(InvertFillSimpleDelaySlotsUnitTest, HoistsCondBranchSlotBeforeLiveInResetConditionChain) {
  // Mirrors `reorg.c:2704-2705, 2739, 2745-2747`: in `b > 0` when an earlier
  // insn already sets `slot_dst_reg` (`v0`), unpacking the branch delay slot
  // immediately before the conditional jump would pollute `mark_target_live_regs`
  // with `v0`. Both `FindConditionChainInsertPos` and
  // `SelectSchedAchievableDelaySlotPositions` must keep `slot` ahead of the
  // branch-condition chain (including multi-insn `t0 = sp ; t1 = [t0]` chains
  // where `t1` is live in a successor).
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // Case 1: load-use latency between `lw v0, [a0]` and `addu v0, a2, v0` across
  // `andi t0, sp, 16` in `B1` (must stay at index 1, before `andi t0, sp, 16`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false, {"(set (reg:SI 6 a2) (const_int 0))"}, {1}),
        MakeBlock(
            1, true,
            {
                "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) "
                "(nil))",
                "(set (reg:SI 8 t0) (and:SI (reg:SI 29 sp) (const_int 16)))",
                "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 8 t0) (const_int 0)) "
                "(label_ref L1) (pc))) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))) "
                "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 6 a2) (reg:SI 2 v0))) "
                "(expr_list:REG_DEAD (const_int 0) (expr_list:REG_DEAD (const_int 0) (nil))))])",
            },
            {3, 2}),
        MakeBlock(2, false, {"(set (reg:SI 8 t0) (const_int 32))"}, {3}),
        MakeBlock(3, true,
                  {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(cfg, o2_mips2);
    ASSERT_EQ(lifted.rpo_blocks[1].instructions.size(), 4u) << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[1].instructions[1].find("(plus:SI (reg:SI 6 a2) (reg:SI 2 v0))"),
              std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[1].instructions[2].find("(and:SI (reg:SI 29 sp)"),
              std::string::npos)
        << lifted.FormatSummary();
  }

  // Case 2: multi-insn `t0 = sp ; t1 = [t0]` condition chain where `t1` is live
  // in successor `B3` (`t1 = t1 + 7`), with `v0` already set at `B1[0]`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (pc) (if_then_else (gt:SI (reg:SI 6 a2) (const_int 0)) (label_ref L2) "
                   "(pc)))"},
                  {4, 1}),
        MakeBlock(
            1, false,
            {
                "(set (reg:SI 2 v0) (xor:SI (reg:SI 3 v1) (reg:SI 4 a0)))",
                "(set (reg:SI 8 t0) (reg:SI 29 sp))",
                "(set (reg:SI 9 t1) (mem:SI (reg:SI 8 t0)))",
                "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 9 t1) (const_int 0)) "
                "(label_ref L0) (pc)))) (insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) "
                "(const_int -2))))])",
            },
            {3, 2}),
        MakeBlock(2, false, {"(set (reg:SI 9 t1) (const_int 9))", "(set (pc) (label_ref L3))"},
                  {5}),
        MakeBlock(3, true,
                  {"(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (const_int 7)))",
                   "(set (pc) (label_ref L3))"},
                  {5}),
        MakeBlock(4, true, {"(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 4 a0)))"}, {5}),
        MakeBlock(5, true,
                  {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(cfg, o2_mips2);
    ASSERT_EQ(lifted.rpo_blocks[1].instructions.size(), 5u) << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[1].instructions[1].find("(plus:SI (reg:SI 2 v0) (const_int -2))"),
              std::string::npos)
        << lifted.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     HoistsBranchSlotBetweenLargeFrameT5PrologueSavesPositiveAndNegative) {
  // Mirrors `toplev.c:3103`, `config/mips/mips.c:4587-4822, 5022-5053`, and
  // `reorg.c:fill_simple_delay_slots`:
  // - Positive (`sw $16, -24($13)` before `sw $31, -20($13)`): canonical
  //   prologue requires `sw $31` ahead of `sw $16`, which only replays via
  //   `sched2` when `(set (reg:SI 16 s0) (const_int 0))` is hoisted between the
  //   two `$13`-based saves (index 4).
  // - Negative (already canonical `sw $31` before `sw $16`): the slot stays
  //   after the prologue saves (index >= 7).
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto make_cfg = [](bool swapped_gp_saves) {
    const std::string save_a =
        swapped_gp_saves ? "(set (mem:SI (plus:SI (reg:SI 13 t5) (const_int -24))) (reg:SI 16 s0))"
                         : "(set (mem:SI (plus:SI (reg:SI 13 t5) (const_int -20))) (reg:SI 31 ra))";
    const std::string save_b =
        swapped_gp_saves ? "(set (mem:SI (plus:SI (reg:SI 13 t5) (const_int -20))) (reg:SI 31 ra))"
                         : "(set (mem:SI (plus:SI (reg:SI 13 t5) (const_int -24))) (reg:SI 16 s0))";
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(
            0, false,
            {
                "(set (reg:SI 12 t4) (ior:SI (reg:SI 0 $0) (const_int 36040)))",
                "(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (reg:SI 12 t4)))",
                "(set (reg:SI 13 t5) (plus:SI (reg:SI 12 t4) (reg:SI 29 sp))) "
                "(expr_list:REG_DEAD (reg:SI 12 t4) (nil))",
                save_a,
                save_b,
                "(set (mem:DF (plus:SI (reg:SI 13 t5) (const_int -8))) (reg:DF 54 $f22))",
                "(set (mem:DF (plus:SI (reg:SI 13 t5) (const_int -16))) (reg:DF 52 $f20)) "
                "(expr_list:REG_DEAD (reg:SI 13 t5) (nil))",
                "(set (reg:DF 52 $f20) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 36056))))",
                "(set (reg:SI 2 v0) (lt:SI (reg:SI 5 a1) (const_int 9001)))",
                "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) "
                "(label_ref L2) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))) "
                "(insn (set (reg:SI 16 s0) (const_int 0)))])",
            },
            {2, 1}),
        MakeBlock(1, false, {"(set (reg:SI 5 a1) (const_int 9000))"}, {2}),
        MakeBlock(2, true,
                  {
                      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 5 a1)))",
                      "(use (reg/i:SI 2 v0))",
                      "(set (reg:SI 12 t4) (ior:SI (reg:SI 0 $0) (const_int 36040)))",
                      "(set (reg:SI 13 t5) (plus:SI (reg:SI 12 t4) (reg:SI 29 sp)))",
                      "(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 13 t5) (const_int -20))))",
                      "(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 13 t5) (const_int -24))))",
                      "(set (reg:DF 54 $f22) (mem:DF (plus:SI (reg:SI 13 t5) (const_int -8))))",
                      "(set (reg:DF 52 $f20) (mem:DF (plus:SI (reg:SI 13 t5) (const_int -16))))",
                      "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (reg:SI 12 t4)))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    return cfg;
  };

  // Positive: non-canonical `sw $16` before `sw $31` forces `move $16, $0` to
  // index 4 (between `sw $16, -24($13)` and `sw $31, -20($13)`).
  {
    const RtlControlFlowGraph lifted =
        InvertFillSimpleDelaySlots(make_cfg(/*swapped_gp_saves=*/true), o2_mips2);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 11u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[4], "(set (reg:SI 16 s0) (const_int 0))")
        << lifted.FormatSummary();
  }

  // Negative: canonical `sw $31` before `sw $16` keeps `move $16, $0` after
  // all prologue saves (`idx >= 7`).
  {
    const RtlControlFlowGraph lifted =
        InvertFillSimpleDelaySlots(make_cfg(/*swapped_gp_saves=*/false), o2_mips2);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 11u) << lifted.FormatSummary();
    int move_pos = -1;
    for (size_t i = 0; i < lifted.rpo_blocks[0].instructions.size(); ++i) {
      if (lifted.rpo_blocks[0].instructions[i] == "(set (reg:SI 16 s0) (const_int 0))") {
        move_pos = static_cast<int>(i);
        break;
      }
    }
    EXPECT_GE(move_pos, 7) << lifted.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     SinksForwardStolenCallDelaySlotForExcessConstZeroDeadNotesRightInverse) {
  // Mirrors `reorg.c:2282-2306, 2998-3081`: when a `CALL_INSN` has no eligible
  // backward delay-slot candidate and its callee-saved slot `(set s1 (plus s0 1))`
  // carries `REG_DEAD (const_int 0)` while `$s0` is still read after the call,
  // `SinkForwardStolenCallDelaySlotsForDeadNotes` sinks the slot past the post-call
  // reader of `$s0` so `$s0` dies at its true last use and live GCC replay
  // reproduces the exact `SEQUENCE` and `REG_DEAD (const_int 0)` note.
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto make_call_cfg = [](bool has_backward_cand, bool callee_saved_slot) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.saved_gpr_regnos = {16, 17, 31};
    std::vector<std::string> insns;
    if (has_backward_cand) {
      insns.push_back("(set (reg:SI 8 t0) (const_int 5))");
    }
    const std::string slot_dst = callee_saved_slot ? "(reg:SI 17 s1)" : "(reg:SI 9 t1)";
    insns.push_back(
        std::string("(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
                    "(symbol_ref:SI (\"helper\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
                    "(insn (set ") +
        slot_dst +
        " (plus:SI (reg:SI 16 s0) (const_int 1))) "
        "(expr_list:REG_DEAD (const_int 0) (nil)))])");
    insns.push_back("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0)))");
    insns.push_back("(use (reg/i:SI 2 v0))");
    insns.push_back(
        std::string("(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                    "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) ") +
        slot_dst + ")) (expr_list:REG_DEAD (const_int 0) (nil)))])");
    RtlBasicBlock b0 = MakeBlock(0, false, std::move(insns), {});
    const size_t call_idx = has_backward_cand ? 1u : 0u;
    b0.rtl_insns[call_idx].has_explicit_call_fusage = true;
    b0.rtl_insns[call_idx].call_fusage = {};
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  // Positive: forward-stolen callee-saved slot with no backward candidate sinks
  // after the call (past the post-call reader of `$s0`) and satisfies live-GCC
  // right-inverse replay reproducing the exact `SEQUENCE` and `REG_DEAD (const_int 0)`.
  {
    const RtlControlFlowGraph dbr_cfg =
        make_call_cfg(/*has_backward_cand=*/false, /*callee_saved_slot=*/true);
    const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(dbr_cfg, o2_mips2);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 6u) << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[0].find("(call (mem:SI"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[2].find("(set (reg:SI 17 s1)"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 16 s0)"),
              std::string::npos)
        << lifted.FormatSummary();

    GccContext ctx;
    FunctionHooks hooks(&ctx);
    EnsureMips2TargetConfigured(&hooks);
    const SubfunctionBoundarySnapshot simple_snap =
        hooks.ExecuteSubfunctionBoundary(SubfunctionId::kFillSimpleDelaySlots, lifted, {},
                                         o2_mips2.optimize_level, o2_mips2.c_flags);
    ProductionFillSimpleDelaySlotsProvider provider;
    RightInverseVerifier verifier(&ctx, &hooks, &provider);
    const RightInverseResult res = verifier.VerifySubfunctionBoundaryRightInverse(simple_snap);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n" << lifted.FormatSummary();
    EXPECT_TRUE(simple_snap.post_state.CompareAgainst(dbr_cfg).MatchesExactly())
        << simple_snap.post_state.CompareAgainst(dbr_cfg).mismatch_detail << "\nreplayed:\n"
        << simple_snap.post_state.FormatSummary() << "\nexpected:\n"
        << dbr_cfg.FormatSummary();
  }

  // Negative 1: call-clobbered slot (`$t1`) could NOT have been stolen forward
  // across the call (`reorg.c:2998-3081`), so it remains unpacked before the call.
  {
    const RtlControlFlowGraph dbr_cfg =
        make_call_cfg(/*has_backward_cand=*/false, /*callee_saved_slot=*/false);
    const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(dbr_cfg, o2_mips2);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[0].find("(set (reg:SI 9 t1)"), std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative 2: when an eligible backward candidate (`li $t0, 5`) precedes the
  // call, the slot unpacks before the call rather than sinking after it.
  {
    const RtlControlFlowGraph dbr_cfg =
        make_call_cfg(/*has_backward_cand=*/true, /*callee_saved_slot=*/true);
    const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(dbr_cfg, o2_mips2);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[1].find("(set (reg:SI 17 s1)"), std::string::npos)
        << lifted.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsTest,
     HoistsPostCallBranchDelaySlotAheadOfEndOfBlockCallerSaveRestores) {
  // Mirrors `caller-save.c:498-504` + `reorg.c:2901-2955`: when a post-call
  // non-restore delay-slot insn `(set (reg:SI 10 t2) (reg:SI 2 v0))` unpacks
  // after end-of-block caller-save restores (`$a2`, `$t0`, `$t1`) before a
  // trailing `JUMP_INSN`, Stage 1 hoists it ahead of the first end-of-block
  // restore (positive). When the delay-slot insn is itself a caller-save
  // restore (negative), it stays in place after the earlier restores.
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  auto build_cfg = [](bool slot_is_cs_restore) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.basic_block_live_at_start[0] = {4, 6, 8, 9, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {6, 8, 9, 10, 29, 31};
    cfg.sideband.basic_block_live_at_start[2] = {6, 8, 9, 10, 29, 31};
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))) (reg:SI 31 ra))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 6 a2))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 8 t0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence[ "
        "(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"ping\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
        "(insn (set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 9 t1))) ] )");
    if (slot_is_cs_restore) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 10 t2) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 112))))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(sequence[ "
          "(jump_insn (set (pc) (if_then_else (le:SI (reg:SI 12 t4) (const_int 0)) "
          "(label_ref L2) (pc))) "
          "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 112))) (nil))) "
          "(insn (set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))) ] )");
    } else {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 112))))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(sequence[ "
          "(jump_insn (set (pc) (if_then_else (le:SI (reg:SI 12 t4) (const_int 0)) "
          "(label_ref L2) (pc))) "
          "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 112))) (nil))) "
          "(insn (set (reg:SI 10 t2) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))) ] )");
    }
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 10 t2) (reg:SI 6 a2)))");
    cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    cfg.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1)))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))))");
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };
  auto find_idx = [](const RtlBasicBlock& blk, std::string_view sub) -> int {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(sub) != std::string::npos) {
        return static_cast<int>(i);
      }
    }
    return -1;
  };

  {
    const RtlControlFlowGraph lifted =
        InvertFillSimpleDelaySlots(build_cfg(/*slot_is_cs_restore=*/false), o2_mips2);
    ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
    const int mv_pos = find_idx(lifted.rpo_blocks[0], "(set (reg:SI 10 t2) (reg:SI 2 v0))");
    const int cs_pos = find_idx(lifted.rpo_blocks[0], "(set (reg:SI 6 a2) (mem:SI");
    ASSERT_GE(mv_pos, 0);
    ASSERT_GE(cs_pos, 0);
    EXPECT_LT(mv_pos, cs_pos) << lifted.FormatSummary();
  }
  {
    const RtlControlFlowGraph lifted =
        InvertFillSimpleDelaySlots(build_cfg(/*slot_is_cs_restore=*/true), o2_mips2);
    ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
    const int t1_pos = find_idx(lifted.rpo_blocks[0], "(set (reg:SI 9 t1) (mem:SI");
    const int a2_pos = find_idx(lifted.rpo_blocks[0], "(set (reg:SI 6 a2) (mem:SI");
    ASSERT_GE(t1_pos, 0);
    ASSERT_GE(a2_pos, 0);
    EXPECT_GT(t1_pos, a2_pos) << lifted.FormatSummary();
  }
  {
    // Negative (multi-word span): a 2-word `-mfp32` `DFmode` caller-save
    // restore into `$f2:$f3` (`34..35`) followed by an intervening read of word
    // 1 (`35 $f3`) is NOT an untouched end-of-block restore, so the branch
    // delay slot `(set (reg:SI 10 t2) (reg:SI 2 v0))` must NOT hoist ahead of it.
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.basic_block_live_at_start[0] = {4, 34, 35, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {10, 34, 35, 38, 29, 31};
    cfg.sideband.basic_block_live_at_start[2] = {10, 34, 35, 38, 29, 31};
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))) (reg:SI 31 ra))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:DF 34 $f2))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"ping\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:DF 34 $f2) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 32))))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SF 38 $f6) (reg:SF 35 $f3))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 112))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence[ "
        "(jump_insn (set (pc) (if_then_else (le:SI (reg:SI 12 t4) (const_int 0)) "
        "(label_ref L2) (pc))) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 112))) (nil))) "
        "(insn (set (reg:SI 10 t2) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))) ] )");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 10 t2))");
    cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    cfg.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 10 t2))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))))");
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(cfg, o2_mips2);
    ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
    const int mv_pos = find_idx(lifted.rpo_blocks[0], "(set (reg:SI 10 t2) (reg:SI 2 v0))");
    const int df_cs_pos = find_idx(lifted.rpo_blocks[0], "(set (reg:DF 34 $f2) (mem:DF");
    ASSERT_GE(mv_pos, 0);
    ASSERT_GE(df_cs_pos, 0);
    EXPECT_GT(mv_pos, df_cs_pos) << lifted.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsTest,
     RealignsNoConflictClobberForSched2WithoutIdiomRecombinePositiveAndNegative) {
  // Mirrors `optabs.c:2487-2523`, `final.c:1548-1550`, and `sched.c:2373-2704`:
  // when Stage 1 unpacks a `SEQUENCE` in a block without recombining any
  // multi-insn idiom, `-O2` (`RunsSched2() && !gp64`) realigns a displaced
  // invisible `(clobber (reg:DI hr)) (REG_LIBCALL)` into a `sched2`-achievable
  // slot (positive), whereas an untouched block with zero `SEQUENCE`s, `-O1`
  // (`!RunsSched2()`), and `-mips3` (`gp64`) leave the clobber untouched
  // (negatives).
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile o1_mips2{.optimize_level = 1,
                                    .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile o2_mips3{
      .optimize_level = 2, .c_flags = {"-O2", "-mips3", "-mgp64", "-mcpu=r4000", "-Wa,-g"}};

  auto build_cfg = [](bool with_sequence) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.saved_gpr_regnos = {16, 17};
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start[0] = {6, 16, 17, 29, 31};
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 2 v0) (mem/u:SI (reg:SI 6 a2)))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 32)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 16 s0))");
    // Displaced right before `(subreg:SI (reg:DI 10 t2) 1)`, where `sched2`
    // cannot emit the invisible `CLOBBER` (its priority exceeds `sp -= 32`).
    b0.AddPatternOnly("(clobber (reg:DI 10 t2)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 10 t2) 1) (reg:SI 2 v0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 10 t2) 0) (const_int 0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil))");
    if (with_sequence) {
      b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
      b0.AddPatternOnly(
          "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
          "(insn (set (reg/i:DI 2 v0) (reg:DI 10 t2)) "
          "(expr_list:REG_DEAD (reg:DI 10 t2) (nil)))])");
    } else {
      b0.AddPatternOnly(
          "(set (reg/i:DI 2 v0) (reg:DI 10 t2)) "
          "(expr_list:REG_DEAD (reg:DI 10 t2) (nil))");
      b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
      b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    }
    return cfg;
  };
  auto find_clobber_idx = [](const RtlBasicBlock& blk) -> int {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find("(clobber (reg:DI 10 t2))") != std::string::npos) {
        return static_cast<int>(i);
      }
    }
    return -1;
  };

  const RtlControlFlowGraph seq_cfg = build_cfg(/*with_sequence=*/true);
  const int orig_clob_pos = find_clobber_idx(seq_cfg.rpo_blocks[0]);
  ASSERT_EQ(orig_clob_pos, 4);

  // Positive: `-O2 -mips2` realigns the displaced clobber on the unpacked block.
  const RtlControlFlowGraph pos = InvertFillSimpleDelaySlots(seq_cfg, o2_mips2);
  ASSERT_EQ(pos.rpo_blocks.size(), 1u);
  const int pos_clob = find_clobber_idx(pos.rpo_blocks[0]);
  ASSERT_GE(pos_clob, 0);
  EXPECT_NE(pos_clob, orig_clob_pos) << pos.FormatSummary();

  // Negative 1: untouched block with zero `SEQUENCE`s is left untouched.
  const RtlControlFlowGraph untouched =
      InvertFillSimpleDelaySlots(build_cfg(/*with_sequence=*/false), o2_mips2);
  ASSERT_EQ(untouched.rpo_blocks.size(), 1u);
  EXPECT_EQ(find_clobber_idx(untouched.rpo_blocks[0]), orig_clob_pos) << untouched.FormatSummary();

  // Negative 2: `-O1 -mips2` (`!RunsSched2()`) leaves the clobber in place.
  const RtlControlFlowGraph neg_o1 = InvertFillSimpleDelaySlots(seq_cfg, o1_mips2);
  ASSERT_EQ(neg_o1.rpo_blocks.size(), 1u);
  EXPECT_EQ(find_clobber_idx(neg_o1.rpo_blocks[0]), orig_clob_pos) << neg_o1.FormatSummary();

  // Negative 3: `-O2 -mips3 -mgp64` (`gp64`) leaves the clobber in place.
  const RtlControlFlowGraph neg_gp64 = InvertFillSimpleDelaySlots(seq_cfg, o2_mips3);
  ASSERT_EQ(neg_gp64.rpo_blocks.size(), 1u);
  EXPECT_EQ(find_clobber_idx(neg_gp64.rpo_blocks[0]), orig_clob_pos) << neg_gp64.FormatSummary();
}

TEST(InvertFillSimpleDelaySlotsTest, HoistsO1DelaySlotOutputReloadSpillStorePositiveAndNegative) {
  // Mirrors `reload1.c:6475-6494` (`emit_reload_insns`) + `reorg.c:2901-2955`:
  // at `-O1` (no `sched1`/`sched2`), an unpacked conditional-branch delay-slot
  // output-reload spill store (no `REG_DEAD`, writing a proven big-endian
  // `DImode` spill slot subword `sp+28`) is hoisted back immediately after its
  // ALU producer when `reorg.c`'s backward scan re-selects it (positive). When
  // the store carries `REG_DEAD` or its producer is a plain register copy, it
  // must stay right before the branch (negatives).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool store_has_dead, bool copy_producer) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 6, 16, 29, 31}},
        {1, {4, 5, 6, 16, 29, 31}},
        {2, {2, 29, 31}},
    };
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DI 4 a0))");
    b0.AddPatternOnly("(set (reg:DI 16 s0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 1};
    b1.successors = {1, 2};
    b1.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b1.AddPatternOnly(copy_producer ? "(set (reg:SI 8 t0) (reg:SI 5 a1))"
                                    : "(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (const_int 1)))");
    b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int -1)))");
    const std::string store_insn =
        store_has_dead
            ? "(insn (set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 8 t0)) "
              "(expr_list:REG_DEAD (reg:SI 8 t0) (nil)))"
            : "(insn (set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 8 t0)))";
    b1.AddPatternOnly(
        "(sequence[ (jump_insn (set (pc) (if_then_else (ne (reg:SI 6 a2) (const_int 0)) "
        "(label_ref 1) (pc)))) " +
        store_insn + " ] )");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg:DI 2 v0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b2.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return InvertFillSimpleDelaySlots(cfg, o1_prof);
  };

  auto find_idx = [](const RtlBasicBlock& blk, std::string_view needle) -> int {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  // Positive: hoisted immediately after `xor`, ahead of `a2 += -1`.
  const RtlControlFlowGraph pos = run_case(/*store_has_dead=*/false, /*copy_producer=*/false);
  const int pos_xor = find_idx(pos.rpo_blocks[1], "(xor:SI");
  const int pos_st =
      find_idx(pos.rpo_blocks[1], "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 8");
  const int pos_dec = find_idx(pos.rpo_blocks[1], "(const_int -1)");
  ASSERT_GE(pos_xor, 0) << pos.FormatSummary();
  EXPECT_EQ(pos_st, pos_xor + 1) << pos.FormatSummary();
  EXPECT_LT(pos_st, pos_dec) << pos.FormatSummary();

  // Negative 1: store with `REG_DEAD` is NOT hoisted.
  const RtlControlFlowGraph neg_dead = run_case(/*store_has_dead=*/true, /*copy_producer=*/false);
  const int nd_st = find_idx(neg_dead.rpo_blocks[1],
                             "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 8");
  const int nd_dec = find_idx(neg_dead.rpo_blocks[1], "(const_int -1)");
  EXPECT_GT(nd_st, nd_dec) << neg_dead.FormatSummary();

  // Negative 2: copy producer is NOT hoisted.
  const RtlControlFlowGraph neg_copy = run_case(/*store_has_dead=*/false, /*copy_producer=*/true);
  const int nc_st = find_idx(neg_copy.rpo_blocks[1],
                             "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 8");
  const int nc_dec = find_idx(neg_copy.rpo_blocks[1], "(const_int -1)");
  EXPECT_GT(nc_st, nc_dec) << neg_copy.FormatSummary();
}

TEST(InvertFillSimpleDelaySlotsUnitTest, ForwardSplitOneCmplDi2AcrossCallPositiveAndNegative) {
  // Mirrors `config/mips/mips.md:1763-1790` (`one_cmpldi2`) + `reorg.c:3057-3081`:
  // when no eligible backward candidate exists before a `CALL_INSN`, a forward
  // `try_split` `not:SI` pair across the call delay slot recombines into
  // `(set (reg:DI 16 s0) (not:DI (reg:DI 18 s2)))` after the call (positive);
  // when an eligible backward candidate precedes the call, the slot unpacks
  // before the call (negative).
  const CompilationProfile o2_g0{.optimize_level = 2,
                                 .c_flags = {"-O2", "-G", "0", "-mips2", "-mcpu=r4000"}};
  auto make_cfg = [](bool has_backward_cand) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {MakeBlock(
        0, false,
        {
            has_backward_cand ? "(set (reg:SI 8 t0) (const_int 1))"
                              : "(set (mem:SI (symbol_ref:SI (\"g_flag\"))) (reg:SI 4 a0))",
            "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
            "(symbol_ref:SI (\"helper\"))) (const_int 0))) (clobber (reg:SI 31 ra)) ] )) "
            "(insn (set (subreg:SI (reg:DI 16 s0) 0) (not:SI (subreg:SI (reg:DI 18 s2) 0))))])",
            "(set (subreg:SI (reg:DI 16 s0) 1) (not:SI (subreg:SI (reg:DI 18 s2) 1)))",
            "(set (mem:DI (reg:SI 18 s2)) (reg:DI 16 s0))",
            "(use (reg/i:SI 2 v0))",
            "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
        },
        {})};
    cfg.rpo_blocks[0].rtl_insns[1].has_explicit_call_fusage = true;
    cfg.rpo_blocks[0].rtl_insns[1].call_fusage.clear();
    return cfg;
  };

  const RtlControlFlowGraph pos =
      InvertFillSimpleDelaySlots(make_cfg(/*has_backward_cand=*/false), o2_g0);
  ASSERT_GE(pos.rpo_blocks[0].instructions.size(), 4u) << pos.FormatSummary();
  EXPECT_NE(pos.rpo_blocks[0].instructions[1].find("(call "), std::string::npos)
      << pos.FormatSummary();
  EXPECT_EQ(pos.rpo_blocks[0].instructions[2], "(set (reg:DI 16 s0) (not:DI (reg:DI 18 s2)))")
      << pos.FormatSummary();

  const RtlControlFlowGraph neg =
      InvertFillSimpleDelaySlots(make_cfg(/*has_backward_cand=*/true), o2_g0);
  ASSERT_GE(neg.rpo_blocks[0].instructions.size(), 4u) << neg.FormatSummary();
  EXPECT_NE(neg.rpo_blocks[0].instructions[1].find("(not:SI "), std::string::npos)
      << neg.FormatSummary();
  EXPECT_NE(neg.rpo_blocks[0].instructions[2].find("(call "), std::string::npos)
      << neg.FormatSummary();
}

TEST(InvertFillSimpleDelaySlotsUnitTest, FoldGp32DiShiftIdiomInSimpleDelaySlotRespectsUserVarFlag) {
  // Mirrors `config/mips/mips.md:3756-3893, 3983-4118, 4208-4344` +
  // `reorg.c:2901-2955`: GP32 `DI` shift folding gates strictly on LOCAL
  // operand structure—explicit `(subreg:SI (reg/v:DI ...))` or bare non-`/v`
  // `(reg:SI ...)` pairs fold (positives, unaffected by `(reg/v:SI ...)` on an
  // unrelated block), whereas bare `SImode` user variables `(reg/v:SI ...)` on
  // the matched operands themselves stay unfolded (negative).
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto make_cfg = [](int mode, bool unrelated_block_user_var) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    const std::string insn0 =
        (mode == 0)
            ? "(set (subreg:SI (reg/v:DI 16 s0) 1) "
              "(lshiftrt:SI (subreg:SI (reg/v:DI 18 s2) 0) (const_int 4)))"
            : ((mode == 1) ? "(set (reg:SI 17 s1) (lshiftrt:SI (reg:SI 18 s2) (const_int 4)))"
                           : "(set (reg/v:SI 17 s1) (lshiftrt:SI (reg/v:SI 18 s2) (const_int 4)))");
    const std::string insn1 =
        (mode == 0) ? "(sequence [(jump_insn (set (pc) (label_ref L1))) "
                      "(insn (set (subreg:SI (reg/v:DI 16 s0) 0) (const_int 0)))])"
                    : ((mode == 1) ? "(sequence [(jump_insn (set (pc) (label_ref L1))) "
                                     "(insn (set (reg:SI 16 s0) (const_int 0)))])"
                                   : "(sequence [(jump_insn (set (pc) (label_ref L1))) "
                                     "(insn (set (reg/v:SI 16 s0) (const_int 0)))])");
    const std::string unrelated_reg =
        unrelated_block_user_var ? "(reg/v:SI 8 t0)" : "(reg:SI 8 t0)";
    cfg.rpo_blocks = {
        MakeBlock(0, false, {insn0, insn1}, {1}),
        MakeBlock(
            1, true,
            {"(set " + unrelated_reg + " (const_int 1))", "(set (reg/i:DI 2 v0) (reg:DI 16 s0))",
             "(use (reg/i:DI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
            {}),
    };
    return cfg;
  };

  // Positive 1: explicit `(subreg:SI (reg/v:DI ...))` folds.
  const RtlControlFlowGraph pos_subreg =
      InvertFillSimpleDelaySlots(make_cfg(/*mode=*/0, /*unrelated_block_user_var=*/true), o2_mips2);
  EXPECT_NE(pos_subreg.FormatSummary().find("(lshiftrt:DI "), std::string::npos)
      << pos_subreg.FormatSummary();

  // Positive 2: bare non-`/v` `(reg:SI ...)` folds identically whether or not
  // an unrelated block carries `(reg/v:SI ...)` (no CFG-wide `/v` toggle).
  for (bool unrelated_uv : {false, true}) {
    const RtlControlFlowGraph pos_bare =
        InvertFillSimpleDelaySlots(make_cfg(/*mode=*/1, unrelated_uv), o2_mips2);
    EXPECT_NE(pos_bare.FormatSummary().find("(lshiftrt:DI "), std::string::npos)
        << pos_bare.FormatSummary();
  }

  // Negative: bare `(reg/v:SI ...)` on the matched operands stays unfolded.
  const RtlControlFlowGraph neg_local_uv = InvertFillSimpleDelaySlots(
      make_cfg(/*mode=*/2, /*unrelated_block_user_var=*/false), o2_mips2);
  EXPECT_EQ(neg_local_uv.FormatSummary().find("(lshiftrt:DI "), std::string::npos)
      << neg_local_uv.FormatSummary();
}

TEST(InvertFillSimpleDelaySlotsUnitTest, PreservesTrailingEmptyLabeledBlockInUnlabeledDbrCfg) {
  // Mirrors `reorg.c:3772-3780`, `flow.c:627-640`, and
  // `core/rtl_sexpr_utils.cc:967-1073`: an unlabeled canonical `kDbr` CFG
  // preserves `has_label == true` on trailing empty blocks, unreachable
  // post-barrier non-note blocks, and straight-line split blocks (positives),
  // while leaving a conditional-branch fallthrough block and a `NOTE`-only
  // post-barrier block unlabeled (negatives).
  const CompilationProfile o1_mips2{.optimize_level = 1,
                                    .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};
  {
    RtlControlFlowGraph pos_cfg;
    pos_cfg.pass = RtlPassKind::kDbr;
    pos_cfg.rpo_blocks = {
        MakeBlock(0, false, {"(set (pc) (label_ref L2))"}, {3}),
        MakeBlock(1, false, {"(set (reg:SI 11 t3) (plus:SI (reg:SI 11 t3) (const_int 7)))"}, {2}),
        MakeBlock(2, false, {"(use (reg/i:SI 2 v0))"}, {3}),
        MakeBlock(3, false, {}, {}),
    };
    pos_cfg.rpo_blocks[0].has_trailing_barrier = true;
    const RtlControlFlowGraph pos = InvertFillSimpleDelaySlots(pos_cfg, o1_mips2);
    ASSERT_EQ(pos.rpo_blocks.size(), 4u) << pos.FormatSummary();
    EXPECT_TRUE(pos.rpo_blocks[1].has_label) << pos.FormatSummary();
    EXPECT_TRUE(pos.rpo_blocks[2].has_label) << pos.FormatSummary();
    EXPECT_TRUE(pos.rpo_blocks[3].has_label) << pos.FormatSummary();
  }
  {
    RtlControlFlowGraph neg_cfg;
    neg_cfg.pass = RtlPassKind::kDbr;
    neg_cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) "
                   "(pc)))"},
                  {3, 1}),
        MakeBlock(1, false, {"(set (reg/i:SI 2 v0) (const_int 1))", "(set (pc) (label_ref L0))"},
                  {3}),
        MakeBlock(2, false, {"(note NOTE_INSN_LOOP_END)"}, {3}),
        MakeBlock(3, false, {"(use (reg/i:SI 2 v0))"}, {}),
    };
    neg_cfg.rpo_blocks[1].has_trailing_barrier = true;
    const RtlControlFlowGraph neg = InvertFillSimpleDelaySlots(neg_cfg, o1_mips2);
    ASSERT_EQ(neg.rpo_blocks.size(), 4u) << neg.FormatSummary();
    EXPECT_FALSE(neg.rpo_blocks[1].has_label) << neg.FormatSummary();
    EXPECT_FALSE(neg.rpo_blocks[2].has_label) << neg.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     PinsUnusedCondJumpDelaySlotBeforeFirstActiveWhenExcludedFromLiveAtStart) {
  // Mirrors `reorg.c:2594-2645, 2704-2705`: when a breaking conditional jump
  // in `B1` carries `REG_UNUSED $t0` and incoming `basic_block_live_at_start[1]`
  // excludes `$t0` (8), unpack `(set t0 36)` ahead of the first active insn so
  // `update_block` places its marker before `next_active_insn(label)` (positive).
  // When `basic_block_live_at_start[1]` includes `$t0`, unpack at tail (negative).
  const CompilationProfile o3_mips2{.optimize_level = 3,
                                    .c_flags = {"-O3", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](bool t0_live_at_b1) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) "
                   "(pc)))"},
                  {1, 2}),
        MakeBlock(1, true,
                  {
                      "(set (reg:SI 9 t1) (reg:SI 29 sp))",
                      "(set (reg:SI 10 t2) (mem:SI (reg:SI 9 t1)))",
                      "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 10 t2) "
                      "(const_int 0)) (label_ref L1) (pc))) (expr_list:REG_DEAD (reg:SI 10 t2) "
                      "(nil))) (insn (set (reg:SI 8 t0) (const_int 36)) "
                      "(expr_list:REG_UNUSED (reg:SI 8 t0) (nil)))])",
                  },
                  {2, 2}),
        MakeBlock(2, true, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    if (t0_live_at_b1) {
      cfg.sideband.basic_block_live_at_start[1] = {8, 29, 31};
    } else {
      cfg.sideband.basic_block_live_at_start[1] = {29, 31};
    }
    return InvertFillSimpleDelaySlots(cfg, o3_mips2);
  };

  const RtlControlFlowGraph pos = run_case(/*t0_live_at_b1=*/false);
  ASSERT_EQ(pos.rpo_blocks[1].instructions.size(), 4u) << pos.FormatSummary();
  EXPECT_EQ(pos.rpo_blocks[1].instructions[0],
            "(set (reg:SI 8 t0) (const_int 36)) (expr_list:REG_UNUSED (reg:SI 8 t0) (nil))");

  const RtlControlFlowGraph neg = run_case(/*t0_live_at_b1=*/true);
  ASSERT_EQ(neg.rpo_blocks[1].instructions.size(), 4u) << neg.FormatSummary();
  EXPECT_EQ(neg.rpo_blocks[1].instructions[0], "(set (reg:SI 9 t1) (reg:SI 29 sp))");
}

TEST(InvertFillSimpleDelaySlotsUnitTest, PinsUnusedDelaySlotForCallBearerAndMultiWordDfSpan) {
  // Mirrors `reorg.c:2602-2646, 2704-2705`: pinning applies to non-conditional
  // bearers (such as `call_insn`) AND checks the full multi-word `DF` register
  // span (`$f4` = `{36, 37}` under O32).
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false, {"(set (pc) (label_ref L0))"}, {1}),
        MakeBlock(1, true,
                  {
                      "(set (reg:SI 9 t1) (mem:SI (reg:SI 29 sp)))",
                      "(sequence [(call_insn (parallel[ (call (mem:SI (symbol_ref:SI (\"f\"))) "
                      "(const_int 16)) (clobber (reg:SI 31 ra)) ] )) "
                      "(insn (set (reg:SI 8 t0) (const_int 36)) "
                      "(expr_list:REG_UNUSED (reg:SI 8 t0) (nil)))])",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    cfg.sideband.basic_block_live_at_start[1] = {29, 31};
    const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(cfg, o2_mips2);
    ASSERT_EQ(lifted.rpo_blocks[1].instructions.size(), 4u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[1].instructions[0],
              "(set (reg:SI 8 t0) (const_int 36)) (expr_list:REG_UNUSED (reg:SI 8 t0) (nil))");
  }
  auto run_df_case = [&](bool hi_word_live) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false, {"(set (pc) (label_ref L0))"}, {1}),
        MakeBlock(1, true,
                  {
                      "(set (reg:SI 9 t1) (mem:SI (reg:SI 29 sp)))",
                      "(sequence [(jump_insn (set (pc) (label_ref L1))) "
                      "(insn (set (reg:DF 36 $f4) (reg:DF 40 $f8)) "
                      "(expr_list:REG_UNUSED (reg:DF 36 $f4) (nil)))])",
                  },
                  {2}),
        MakeBlock(2, true, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    if (hi_word_live) {
      cfg.sideband.basic_block_live_at_start[1] = {29, 31, 37, 40, 41};
    } else {
      cfg.sideband.basic_block_live_at_start[1] = {29, 31, 40, 41};
    }
    return InvertFillSimpleDelaySlots(cfg, o2_mips2);
  };
  const RtlControlFlowGraph df_pos = run_df_case(/*hi_word_live=*/false);
  ASSERT_EQ(df_pos.rpo_blocks[1].instructions.size(), 3u) << df_pos.FormatSummary();
  EXPECT_NE(df_pos.rpo_blocks[1].instructions[0].find("(reg:DF 36 $f4)"), std::string::npos);

  const RtlControlFlowGraph df_neg = run_df_case(/*hi_word_live=*/true);
  ASSERT_EQ(df_neg.rpo_blocks[1].instructions.size(), 3u) << df_neg.FormatSummary();
  EXPECT_EQ(df_neg.rpo_blocks[1].instructions[0], "(set (reg:SI 9 t1) (mem:SI (reg:SI 29 sp)))");
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     MultiSiteBlockJointDelaySlotSearchResolvesDeadlockAndRespectsGate1) {
  // Mirrors `reorg.c:2901-2955` + `sched.c:2223-2261, 2373-2704`:
  // a single block with two disjoint `CALL_INSN` delay-slot segments deadlocks
  // single-site whole-block `kSched2` probing because fixing one segment leaves
  // the other unachievable; joint per-segment search hoists BOTH slots into
  // their load-delay shadows (positive). Inserting a store reading `$a1` (`5`)
  // before `addu $a0` blocks Gate 1 so the slot cannot hoist past it (negative).
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  auto build_cfg = [](bool block_seg1_gate1) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 31};
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.basic_block_live_at_start[0] = {5, 16, 17, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {5, 16, 17, 29, 31};
    std::vector<std::string> b1_insns = {
        "(set (reg:SI 4 a0) (mem:SI (reg:SI 16 s0)))",
    };
    if (block_seg1_gate1) {
      b1_insns.push_back("(set (mem:SI (reg:SI 17 s1)) (reg:SI 5 a1))");
    }
    b1_insns.push_back("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b1_insns.push_back(
        "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI (reg:SI 4 a0)) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
        "(insn (set (reg:SI 5 a1) (const_int 7)))])");
    b1_insns.push_back("(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 16 s0) (const_int 4))))");
    b1_insns.push_back("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 2)))");
    b1_insns.push_back(
        "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI (reg:SI 4 a0)) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
        "(insn (set (reg:SI 5 a1) (const_int 9)))])");
    b1_insns.push_back("(use (reg/i:SI 2 v0))");
    b1_insns.push_back("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks = {
        MakeBlock(0, false, {"(set (pc) (label_ref L0))"}, {1}),
        MakeBlock(1, true, std::move(b1_insns), {}),
    };
    for (RtlInsn& ri : cfg.rpo_blocks[1].rtl_insns) {
      if (ri.canonical_pattern.find("(call_insn ") != std::string::npos) {
        ri.has_explicit_call_fusage = true;
        ri.call_fusage = {
            RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 5)),
        };
      }
    }
    return cfg;
  };
  auto find_idx = [](const RtlBasicBlock& blk, std::string_view sub) -> int {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(sub) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  // Positive: Stage 1 emits two factored per-site `ChoicePoint`s for the two
  // call delay slots, and `MakeStages0To6PipelineSolver` resolves both via
  // Stage 3 `kSched2` backtracking into their load-delay shadows.
  const RtlControlFlowGraph pos_in = build_cfg(false);
  std::vector<ChoicePoint> pos_choices;
  (void)InvertFillSimpleDelaySlotsWithChoices(pos_in, o2_mips1, {}, 0, &pos_choices);
  ASSERT_EQ(pos_choices.size(), 2u);
  const PipelineSolver solver = MakeStages0To6PipelineSolver(o2_mips1, RtlPassKind::kGreg);
  const PipelineSearchResult solved_pos = solver.SolveFromCfg(pos_in);
  ASSERT_TRUE(solved_pos.ok) << solved_pos.last_conflict.reason;
  EXPECT_GT(solved_pos.stats.backtracks, 0u);
  const RtlControlFlowGraph& pos = solved_pos.stage_cfgs.at(PipelineStage::kStage1DbrSchedule);
  const int pos_a1_7 = find_idx(pos.rpo_blocks[1], "(set (reg:SI 5 a1) (const_int 7))");
  const int pos_add_1 = find_idx(pos.rpo_blocks[1], "(plus:SI (reg:SI 4 a0) (const_int 1))");
  const int pos_a1_9 = find_idx(pos.rpo_blocks[1], "(set (reg:SI 5 a1) (const_int 9))");
  const int pos_add_2 = find_idx(pos.rpo_blocks[1], "(plus:SI (reg:SI 4 a0) (const_int 2))");
  ASSERT_GE(pos_a1_7, 0) << pos.FormatSummary();
  ASSERT_GE(pos_a1_9, 0) << pos.FormatSummary();
  EXPECT_LT(pos_a1_7, pos_add_1) << pos.FormatSummary();
  EXPECT_LT(pos_a1_9, pos_add_2) << pos.FormatSummary();

  // Negative: inserting a store reading `$a1` blocks Gate 1 on site 0 across
  // every alternative so `$a1 = 7` never hoists past `sw $a1, ($s1)`.
  const RtlControlFlowGraph neg_in = build_cfg(true);
  std::vector<ChoicePoint> neg_choices;
  const RtlControlFlowGraph neg_base =
      InvertFillSimpleDelaySlotsWithChoices(neg_in, o2_mips1, {}, 0, &neg_choices);
  auto check_neg_order = [&](const RtlControlFlowGraph& neg) {
    const int neg_a1_7 = find_idx(neg.rpo_blocks[1], "(set (reg:SI 5 a1) (const_int 7))");
    const int neg_sw_a1 =
        find_idx(neg.rpo_blocks[1], "(set (mem:SI (reg:SI 17 s1)) (reg:SI 5 a1))");
    ASSERT_GE(neg_a1_7, 0) << neg.FormatSummary();
    ASSERT_GE(neg_sw_a1, 0) << neg.FormatSummary();
    EXPECT_GT(neg_a1_7, neg_sw_a1) << neg.FormatSummary();
  };
  check_neg_order(neg_base);
  for (const ChoicePoint& cp : neg_choices) {
    for (size_t alt = 1; alt < cp.num_alternatives; ++alt) {
      StageAssignments asgn;
      asgn[cp.choice_id] = alt;
      check_neg_order(InvertFillSimpleDelaySlotsWithChoices(neg_in, o2_mips1, asgn, 0, nullptr));
    }
  }

  // Post-unpack `RealignNoConflictClobbersForSched2` local structural contract:
  // a block actually unpacked by Stage 1 realigns a displaced invisible
  // `(clobber (reg:DI 2 v0)) (REG_LIBCALL)` identically whether or not an
  // unrelated block carries `(reg/v:SI ...)` (zero global `/v` mode toggle),
  // whereas an untouched block with zero `SEQUENCE`s leaves the marker intact.
  auto build_clobber_cfg = [](bool with_sequence, bool unrelated_block_user_var) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 0;
    const std::string b1_r4 = unrelated_block_user_var ? "(reg/v:SI 4 a0)" : "(reg:SI 4 a0)";
    std::vector<std::string> b0_insns = {
        "(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))",
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 1)))",
        "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))",
        "(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 8 t0))",
    };
    if (with_sequence) {
      b0_insns.push_back(
          "(sequence [(jump_insn (set (pc) (label_ref L1))) "
          "(insn (set (subreg:SI (reg:DI 2 v0) 0) (const_int 0)))])");
    } else {
      b0_insns.push_back("(set (subreg:SI (reg:DI 2 v0) 0) (const_int 0))");
      b0_insns.push_back("(set (pc) (label_ref L1))");
    }
    cfg.rpo_blocks = {
        MakeBlock(0, false, b0_insns, {1}),
        MakeBlock(1, true,
                  {"(set (reg:SI 9 t1) (plus:SI " + b1_r4 + " (const_int 1)))",
                   "(use (reg/i:DI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                  {}),
    };
    return cfg;
  };
  for (bool unrelated_uv : {false, true}) {
    const RtlControlFlowGraph unpacked_clob = InvertFillSimpleDelaySlots(
        build_clobber_cfg(/*with_sequence=*/true, unrelated_uv), o2_mips1);
    const int clob_idx = find_idx(unpacked_clob.rpo_blocks[0], "(clobber (reg:DI 2 v0))");
    const int add_idx = find_idx(unpacked_clob.rpo_blocks[0], "(plus:SI (reg:SI 8 t0)");
    ASSERT_GE(clob_idx, 0) << unpacked_clob.FormatSummary();
    EXPECT_LT(clob_idx, add_idx) << unpacked_clob.FormatSummary();
  }

  for (bool unrelated_uv : {false, true}) {
    const RtlControlFlowGraph untouched_clob = InvertFillSimpleDelaySlots(
        build_clobber_cfg(/*with_sequence=*/false, unrelated_uv), o2_mips1);
    const int clob_idx = find_idx(untouched_clob.rpo_blocks[0], "(clobber (reg:DI 2 v0))");
    const int add_idx = find_idx(untouched_clob.rpo_blocks[0], "(plus:SI (reg:SI 8 t0)");
    ASSERT_GE(clob_idx, 0) << untouched_clob.FormatSummary();
    EXPECT_GT(clob_idx, add_idx) << untouched_clob.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest, RecombineReorgSplitIdiomsPreservesSpillMemRegDeadUpgrade) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  // Positive (`reorg.c:3668-3780` + `reload1.c:1918, 2362-2371`): after
  // `InvertRelaxDelaySlots` un-threads a target label and merges a proven
  // spill load `(set s6 (mem:DI [sp+16]))` with its dying consumer
  // `(set v0 (not:DI s6)) (REG_DEAD s6)`, `NormalizePostReloadHardRegNotes`
  // upgrades `(REG_DEAD s6)` to `(REG_DEAD (mem:DI [sp+16]))`, and the
  // `preserved_insns` restoration loop keeps that pure spill-note upgrade.
  // Negative: when the stack load is an incoming stack-arg slot `[sp+88]`
  // (`>= frame_size_bytes = 64`), `(REG_DEAD s6)` is NOT upgraded to a spill mem.
  auto run_case = [&](int load_off) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.sideband.epilogue_delay_pattern = "(set (reg:SI 8 t0) (const_int 0))";
    RtlBasicBlock b0 =
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))",
                      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))) (reg:SI 31 ra))",
                      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))) (reg:SI 30 $fp))",
                      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))) (reg:SI 23 s7))",
                      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) (reg:SI 22 s6))",
                      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 21 s5))",
                      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 20 s4))",
                      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 19 s3))",
                      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 18 s2))",
                      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 17 s1))",
                      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 16 s0))",
                      "(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 4 a0))",
                      "(sequence [(jump_insn (set (pc) (label_ref L1))) "
                      "(insn (set (reg:SI 8 t0) (const_int 0)))])",
                  },
                  {1});
    RtlBasicBlock b1 =
        MakeBlock(1, true,
                  {
                      "(set (reg:DI 22 s6) (mem:DI (plus:SI (reg:SI 29 sp) (const_int " +
                          std::to_string(load_off) + "))))",
                      "(set (reg/i:DI 2 v0) (not:DI (reg:DI 22 s6))) "
                      "(expr_list:REG_DEAD (reg:DI 22 s6) (nil))",
                      "(use (reg/i:DI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {});
    b1.predecessors = {0};
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(cfg, o2_prof);
    return lifted.rpo_blocks[1].instructions[1];
  };

  const std::string pos = run_case(/*load_off=*/16);
  EXPECT_NE(pos.find("REG_DEAD (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16)))"),
            std::string::npos)
      << pos;
  EXPECT_EQ(pos.find("REG_DEAD (reg:DI 22 s6)"), std::string::npos) << pos;

  const std::string neg = run_case(/*load_off=*/104);
  EXPECT_NE(neg.find("REG_DEAD (reg:DI 22 s6)"), std::string::npos) << neg;
  EXPECT_EQ(neg.find("REG_DEAD (mem:DI"), std::string::npos) << neg;
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     RemapsUnpackedDelaySitesAcrossRecombineAndHoistsInvertedSpillStoreConstSlot) {
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };
  auto find_idx = [](const RtlBasicBlock& blk, std::string_view needle) -> int {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  // 1. Positive + Negative (`reorg.c:2800` + `optabs.c:2485-2526`):
  //    when `RecombineReorgSplitIdioms` inserts `(clobber (reg:DI 6 a2))`
  //    ahead of a GP32 `zero_extendsidi2` pair inside a block that also
  //    unpacked a trailing simple delay slot, `unpacked_sites` remapping keeps
  //    `SelectSchedAchievableDelaySlotPositions` active so a displaced slot
  //    (`addu $t2, $t2, $a0` stalled behind a store) still hoists to its
  //    `kSched2`-achievable slot; when the slot is already achievable in place
  //    (negative), it stays immediately before the trailing jump.
  auto run_remap_case = [&](bool independent_slot_stalled_after_store) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    std::vector<std::string> b0_insns = {
        "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))",
        "(set (reg:SI 7 a3) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        "(set (reg:SI 6 a2) (const_int 0))",
        "(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (reg:SI 7 a3)))",
        "(set (reg:SI 3 v1) (ltu:SI (reg:SI 9 t1) (reg:SI 7 a3)))",
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 6 a2)))",
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 3 v1)))",
        independent_slot_stalled_after_store
            ? "(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:DI 8 t0))"
            : "(set (reg:SI 10 t2) (plus:SI (reg:SI 8 t0) (const_int 1)))",
        "(sequence [(jump_insn (set (pc) (label_ref L1))) "
        "(insn (set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (reg:SI 4 a0))))])",
    };
    RtlBasicBlock b0 = MakeBlock(0, false, std::move(b0_insns), {1});
    RtlBasicBlock b1 = MakeBlock(
        1, true,
        {
            "(set (reg/i:SI 2 v0) (reg:SI 10 t2)) (expr_list:REG_DEAD (reg:SI 10 t2) (nil))",
            "(use (reg/i:SI 2 v0))",
            "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
        },
        {});
    b1.predecessors = {0};
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return InvertFillSimpleDelaySlots(cfg, o2_mips1);
  };
  {
    const RtlControlFlowGraph pos = run_remap_case(/*independent_slot_stalled_after_store=*/true);
    const int clob_idx = find_idx(pos.rpo_blocks[0], "(clobber (reg:DI 6 a2))");
    const int add_idx = find_idx(pos.rpo_blocks[0], "(set (reg:SI 10 t2) (plus:SI");
    const int st_idx = find_idx(pos.rpo_blocks[0], "(set (mem:DI (plus:SI (reg:SI 29 sp)");
    ASSERT_GE(clob_idx, 0) << pos.FormatSummary();
    ASSERT_GE(add_idx, 0) << pos.FormatSummary();
    ASSERT_GE(st_idx, 0) << pos.FormatSummary();
    EXPECT_LT(add_idx, st_idx)
        << "Expected unpacked delay-slot site remapping across RecombineReorgSplitIdioms:\n"
        << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg = run_remap_case(/*independent_slot_stalled_after_store=*/false);
    const int clob_idx = find_idx(neg.rpo_blocks[0], "(clobber (reg:DI 6 a2))");
    const int add_idx = find_idx(neg.rpo_blocks[0], "(plus:SI (reg:SI 10 t2) (reg:SI 4 a0))");
    const int jmp_idx = find_idx(neg.rpo_blocks[0], "(label_ref ");
    ASSERT_GE(clob_idx, 0) << neg.FormatSummary();
    ASSERT_GE(add_idx, 0) << neg.FormatSummary();
    ASSERT_GE(jmp_idx, 0) << neg.FormatSummary();
    EXPECT_EQ(add_idx + 1, jmp_idx) << neg.FormatSummary();
  }

  // 1b. Mid-block `CALL` delay-slot remapping across `RecombineReorgSplitIdioms`:
  //     - Tier 1 (unchanged `(slot_idx, head_idx)` while a trailing GP32 split
  //       `zero_extendsidi2` + `adddi3` changes `blk_insns.size()`, `delta != 0`).
  //     - Tier 3 (unique gap-preserving scan when split idioms BOTH before and
  //       after the mid-block `CALL` shift the site by an amount distinct from
  //       both `0` and total `delta`).
  auto run_mid_block_call_remap_case = [&](bool add_prefix_split_idiom) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    std::vector<std::string> b0_insns;
    if (add_prefix_split_idiom) {
      b0_insns.insert(b0_insns.end(),
                      {
                          "(set (reg:SI 14 t6) (mem:SI (reg:SI 16 s0)))",
                          "(set (reg:SI 19 s3) (reg:SI 14 t6)) "
                          "(expr_list:REG_DEAD (reg:SI 14 t6) (nil))",
                          "(set (reg:SI 18 s2) (const_int 0))",
                          "(set (reg:SI 21 s5) (plus:SI (reg:SI 21 s5) (reg:SI 19 s3)))",
                          "(set (reg:SI 15 t7) (ltu:SI (reg:SI 21 s5) (reg:SI 19 s3)))",
                          "(set (reg:SI 20 s4) (plus:SI (reg:SI 20 s4) (reg:SI 18 s2)))",
                          "(set (reg:SI 20 s4) (plus:SI (reg:SI 20 s4) (reg:SI 15 t7)))",
                      });
    }
    const size_t call_seq_idx = b0_insns.size() + 3;
    b0_insns.insert(b0_insns.end(), {
                                        "(set (reg:SI 2 v0) (mem:SI (reg:SI 20 s4)))",
                                        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 7)))",
                                        "(set (mem:SI (symbol_ref:SI (\"g_flag\"))) (reg:SI 2 v0)) "
                                        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                                        "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call "
                                        "(mem:SI (symbol_ref:SI (\"helper\"))) (const_int 16))) "
                                        "(clobber (reg:SI 31 ra)) ] )) "
                                        "(insn (set (reg:SI 4 a0) (plus:SI (reg:SI 20 s4) "
                                        "(const_int 3))))])",
                                        "(set (reg:SI 7 a3) (reg:SI 2 v0)) "
                                        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                                        "(set (reg:SI 6 a2) (const_int 0))",
                                        "(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (reg:SI 7 a3)))",
                                        "(set (reg:SI 3 v1) (ltu:SI (reg:SI 9 t1) (reg:SI 7 a3)))",
                                        "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 6 a2)))",
                                        "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 3 v1)))",
                                        "(set (reg/i:SI 2 v0) (reg:SI 8 t0))",
                                        "(use (reg/i:SI 2 v0))",
                                        "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                    });
    RtlBasicBlock b0 = MakeBlock(0, false, std::move(b0_insns), {});
    auto use_a0 = ParsePatternAndNotes("(use (reg:SI 4 a0))");
    EXPECT_TRUE(use_a0.ok());
    b0.rtl_insns[call_seq_idx].has_explicit_call_fusage = true;
    b0.rtl_insns[call_seq_idx].call_fusage = {std::move(use_a0->pattern)};
    cfg.rpo_blocks = {std::move(b0)};
    return InvertFillSimpleDelaySlots(cfg, o2_mips1);
  };
  for (bool add_prefix : {false, true}) {
    const RtlControlFlowGraph lifted = run_mid_block_call_remap_case(add_prefix);
    const int clob_idx = find_idx(lifted.rpo_blocks[0], "(clobber (reg:DI 6 a2))");
    const int slot_idx =
        find_idx(lifted.rpo_blocks[0], "(set (reg:SI 4 a0) (plus:SI (reg:SI 20 s4)");
    const int add7_idx =
        find_idx(lifted.rpo_blocks[0], "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 7)))");
    ASSERT_GE(clob_idx, 0) << lifted.FormatSummary();
    ASSERT_GE(slot_idx, 0) << lifted.FormatSummary();
    ASSERT_GE(add7_idx, 0) << lifted.FormatSummary();
    EXPECT_LT(slot_idx, add7_idx) << "Expected mid-block CALL delay slot remapping (add_prefix="
                                  << add_prefix << "):\n"
                                  << lifted.FormatSummary();
  }

  // 2. Positive + Negative (`reload1.c:2928-2934` + `sched.c:2385-2429` +
  //    `reorg.c:2800`): when two synthetic `(use (mem:SI [stack_base+off]))`
  //    markers `u1 < u2` have inverted preceding wide spill stores
  //    (`sw $4, 33028(base)` ahead of `sw $13, 33020(base)`) and the unpacked
  //    delay slot sets `$4 = 0`, `FindInvertedSpillStoreSubregUseSlotHoist`
  //    hoists `(set $4 0)` ahead of `u1` for both `$sp` and `$fp` frames;
  //    when the stores are not inverted, the slot sets an unrelated reg, or an
  //    intervening read/write of `$4` or `CALL` appears in `(st2, slot_s)`
  //    (negatives), `(set ... 0)` is NOT forced ahead of `u1`.
  auto run_subreg_use_hoist_case = [&](bool invert_stores, const std::string& slot_dst,
                                       const std::string& intervening_insn = "",
                                       bool use_fp = false) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 33112;
    cfg.sideband.frame_pointer_needed = use_fp;
    const std::string base = use_fp ? "(reg:SI 30 fp)" : "(reg:SI 29 sp)";
    std::vector<std::string> b0_insns = {
        "(set (reg:SI 12 t4) (ior:SI (reg:SI 0 $0) (const_int 33112)))",
        "(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (reg:SI 12 t4)))",
    };
    if (use_fp) {
      b0_insns.push_back("(set (reg:SI 30 fp) (reg:SI 29 sp))");
    }
    b0_insns.insert(
        b0_insns.end(),
        {
            "(set (reg:SI 13 t5) (mem/u:SI (plus:SI (reg:SI 4 a0) (const_int 56))))",
            "(set (reg:SI 4 a0) (mem/u:SI (plus:SI (reg:SI 4 a0) (const_int 60)))) "
            "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
            "(set (reg:SI 12 t4) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
        });
    const std::string st_a0 =
        "(set (mem:SI (plus:SI " + base + " (const_int 33028))) (reg:SI 4 a0))";
    const std::string st_t5 =
        "(set (mem:SI (plus:SI " + base + " (const_int 33020))) (reg:SI 13 t5))";
    if (invert_stores) {
      b0_insns.push_back(st_a0);
      b0_insns.push_back(st_t5);
    } else {
      b0_insns.push_back(st_t5);
      b0_insns.push_back(st_a0);
    }
    b0_insns.push_back("(use (mem:SI (plus:SI " + base + " (const_int 33020))))");
    b0_insns.push_back("(set (reg:QI 14 t6) (mem:QI (plus:SI " + base + " (const_int 33023))))");
    b0_insns.push_back("(set (reg:QI 13 t5) (mem:QI (plus:SI " + base + " (const_int 33031))))");
    b0_insns.push_back("(use (mem:SI (plus:SI " + base + " (const_int 33028))))");
    b0_insns.push_back("(set (mem:QI (plus:SI " + base + " (const_int 16))) (reg:QI 14 t6))");
    b0_insns.push_back("(set (mem:QI (plus:SI " + base + " (const_int 33015))) (reg:QI 13 t5))");
    if (!intervening_insn.empty()) {
      b0_insns.push_back(intervening_insn);
    }
    b0_insns.push_back(
        "(sequence [(jump_insn (set (pc) (if_then_else (le:SI (reg:SI 12 t4) (const_int 0)) "
        "(label_ref L1) (pc)))) (insn (set " +
        slot_dst + " (const_int 0)))])");
    RtlBasicBlock b0 = MakeBlock(0, false, std::move(b0_insns), {2, 1});
    RtlBasicBlock b1 = MakeBlock(1, false,
                                 {
                                     "(set (reg/i:SI 2 v0) " + slot_dst + ")",
                                     "(use (reg/i:SI 2 v0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    b1.predecessors = {0};
    RtlBasicBlock b2 = MakeBlock(2, true,
                                 {
                                     "(set (reg/i:SI 2 v0) (const_int 7))",
                                     "(use (reg/i:SI 2 v0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    b2.predecessors = {0};
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return InvertFillSimpleDelaySlots(cfg, o2_mips1);
  };
  for (bool use_fp : {false, true}) {
    const RtlControlFlowGraph pos =
        run_subreg_use_hoist_case(/*invert_stores=*/true, "(reg:SI 4 a0)", "", use_fp);
    const std::string base = use_fp ? "(reg:SI 30 fp)" : "(reg:SI 29 sp)";
    const int const_idx = find_idx(pos.rpo_blocks[0], "(set (reg:SI 4 a0) (const_int 0))");
    const int use1_idx =
        find_idx(pos.rpo_blocks[0], "(use (mem:SI (plus:SI " + base + " (const_int 33020))))");
    ASSERT_GE(const_idx, 0) << pos.FormatSummary();
    ASSERT_GE(use1_idx, 0) << pos.FormatSummary();
    EXPECT_LT(const_idx, use1_idx) << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg =
        run_subreg_use_hoist_case(/*invert_stores=*/false, "(reg:SI 15 t7)");
    const int const_idx = find_idx(neg.rpo_blocks[0], "(set (reg:SI 15 t7) (const_int 0))");
    const int use1_idx =
        find_idx(neg.rpo_blocks[0], "(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 33020))))");
    ASSERT_GE(const_idx, 0) << neg.FormatSummary();
    ASSERT_GE(use1_idx, 0) << neg.FormatSummary();
    EXPECT_GT(const_idx, use1_idx) << neg.FormatSummary();
  }
  // Negative hazards in `(st2, slot_s)`: intervening `$4` read or `CALL` blocks
  // the hoist so `(set (reg:SI 4 a0) (const_int 0))` stays after `u1`.
  for (const std::string& hazard : {
           std::string("(set (reg:SI 15 t7) (plus:SI (reg:SI 4 a0) (const_int 1)))"),
           std::string("(parallel[ (call (mem:SI (symbol_ref:SI (\"helper\"))) (const_int 16)) "
                       "(clobber (reg:SI 31 ra)) ] )"),
       }) {
    const RtlControlFlowGraph neg_haz =
        run_subreg_use_hoist_case(/*invert_stores=*/true, "(reg:SI 4 a0)", hazard);
    const int const_idx = find_idx(neg_haz.rpo_blocks[0], "(set (reg:SI 4 a0) (const_int 0))");
    const int use1_idx = find_idx(neg_haz.rpo_blocks[0],
                                  "(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 33020))))");
    ASSERT_GE(const_idx, 0) << neg_haz.FormatSummary();
    ASSERT_GE(use1_idx, 0) << neg_haz.FormatSummary();
    EXPECT_GT(const_idx, use1_idx) << "Hazard insn must block hoist:\n" << neg_haz.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsTest,
     ReorderO1JumpDelaySlotsRelocatesParallelOutputReloadSpillStoreWithUnchangingLoads) {
  // Mirrors `reorg.c:316-319, 2901-2955` + `reload1.c:6475-6494`: at `-O1`,
  // when a `PARALLEL` (`divmodsi4`) output-reload spill store (`sw $t3, 20($sp)`)
  // fills a trailing branch delay slot across non-stack non-volatile loads,
  // `ReorderO1JumpDelaySlots` relocates the store right after the `PARALLEL`
  // producer AND persists proven `/u` (`RTX_UNCHANGING_P`) on those loads so
  // forward `reorg` replays the fill (positive). When `$t3` is live-out into a
  // successor (negative 1) or an intervening non-stack store blocks relocation
  // (negative 2), the spill store stays unpacked before the branch without `/u`.
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto find_idx = [](const RtlBasicBlock& blk, std::string_view sub) -> int {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(sub) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };
  auto build_cfg = [&](bool src_live_out, bool intervening_store) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    std::vector<std::string> b0_insns = {
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))",
        "(parallel[ (set (reg:SI 10 t2) (div:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(set (reg:SI 11 t3) (mod:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )",
        "(set (reg:SI 8 t0) (mem:SI (reg:SI 6 a2)))",
        intervening_store ? "(set (mem:SI (plus:SI (reg:SI 6 a2) (const_int 4))) (reg:SI 8 t0))"
                          : "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 6 a2) (const_int 4))))",
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 8 t0) (const_int 0)) "
        "(label_ref L1) (pc)))) "
        "(insn (set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 11 t3)))])",
    };
    RtlBasicBlock b0 = MakeBlock(0, false, std::move(b0_insns), {2, 1});
    RtlBasicBlock b1 =
        MakeBlock(1, false,
                  {
                      src_live_out ? "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 10 t2) (reg:SI 11 t3)))"
                                   : "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 10 t2) (reg:SI 9 t1)))",
                      "(use (reg/i:SI 2 v0))",
                      "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {});
    b1.predecessors = {0};
    RtlBasicBlock b2 =
        MakeBlock(2, true,
                  {
                      "(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))",
                      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 10 t2) (reg:SI 12 t4)))",
                      "(use (reg/i:SI 2 v0))",
                      "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {});
    b2.predecessors = {0};
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return cfg;
  };

  // Positive: relocates `sw $t3, 20($sp)` immediately after `divmodsi4` and
  // persists `/u` on both intervening non-stack loads.
  {
    const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(
        build_cfg(/*src_live_out=*/false, /*intervening_store=*/false), o1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
    const int div_idx = find_idx(lifted.rpo_blocks[0], "(mod:SI ");
    const int spill_idx = find_idx(lifted.rpo_blocks[0], "(const_int 20))) (reg:SI 11 t3)");
    const int ld0_idx = find_idx(lifted.rpo_blocks[0], "(reg:SI 8 t0) (mem");
    ASSERT_GE(div_idx, 0) << lifted.FormatSummary();
    ASSERT_GE(spill_idx, 0) << lifted.FormatSummary();
    ASSERT_GE(ld0_idx, 0) << lifted.FormatSummary();
    EXPECT_EQ(spill_idx, div_idx + 1) << lifted.FormatSummary();
    EXPECT_LT(spill_idx, ld0_idx) << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[static_cast<size_t>(ld0_idx)].find("(mem/u:SI "),
              std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative 1: `$t3` live-out in `B1` blocks relocation and leaves loads without `/u`.
  {
    const RtlControlFlowGraph neg = InvertFillSimpleDelaySlots(
        build_cfg(/*src_live_out=*/true, /*intervening_store=*/false), o1_prof);
    const int spill_idx = find_idx(neg.rpo_blocks[0], "(const_int 20))) (reg:SI 11 t3)");
    const int ld0_idx = find_idx(neg.rpo_blocks[0], "(reg:SI 8 t0) (mem");
    ASSERT_GE(spill_idx, 0) << neg.FormatSummary();
    ASSERT_GE(ld0_idx, 0) << neg.FormatSummary();
    EXPECT_GT(spill_idx, ld0_idx) << neg.FormatSummary();
    EXPECT_EQ(neg.rpo_blocks[0].instructions[static_cast<size_t>(ld0_idx)].find("(mem/u:SI "),
              std::string::npos)
        << neg.FormatSummary();
  }

  // Negative 2: intervening non-stack store blocks relocation and leaves loads without `/u`.
  {
    const RtlControlFlowGraph neg = InvertFillSimpleDelaySlots(
        build_cfg(/*src_live_out=*/false, /*intervening_store=*/true), o1_prof);
    const int spill_idx = find_idx(neg.rpo_blocks[0], "(const_int 20))) (reg:SI 11 t3)");
    const int ld0_idx = find_idx(neg.rpo_blocks[0], "(reg:SI 8 t0) (mem");
    ASSERT_GE(spill_idx, 0) << neg.FormatSummary();
    ASSERT_GE(ld0_idx, 0) << neg.FormatSummary();
    EXPECT_GT(spill_idx, ld0_idx) << neg.FormatSummary();
    EXPECT_EQ(neg.rpo_blocks[0].instructions[static_cast<size_t>(ld0_idx)].find("(mem/u:SI "),
              std::string::npos)
        << neg.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     RestoresGp32NoConflictClobberWithoutMultiInsnFoldPositiveAndNegative) {
  // Mirrors `optabs.c:2485-2526` + `reorg.c:3691-3730`: when an eager fallthrough
  // un-steal reunites a GP32 `SImode` `extendsidi2` pair (`t1 = s2; t0 = s2 >> 31`)
  // in a block that has no multi-insn `adddi3` fold, `InvertFillSimpleDelaySlots`
  // still restores `(clobber (reg:DI 8 t0)) (REG_LIBCALL)` and `(subreg:SI (reg:DI
  // 8 t0) 1/0)` in Stage 1 (positive). Without a `DImode` consumer of `t0:DI`, no
  // `REG_LIBCALL` clobber is inserted (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](bool has_di_consumer) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 9 t1) (reg:SI 18 s2))",
                      "(set (reg:SI 8 t0) (ashiftrt:SI (reg:SI 18 s2) (const_int 31)))",
                      has_di_consumer ? "(set (mem:DI (reg:SI 4 a0)) (reg:DI 8 t0)) "
                                        "(expr_list:REG_DEAD (reg:DI 8 t0) (nil))"
                                      : "(set (mem:SI (reg:SI 4 a0)) (reg:SI 8 t0)) "
                                        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
                      "(use (reg/i:SI 2 v0))",
                      "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                      "(insn (set (reg:SI 3 v1) (const_int 1)))])",
                  },
                  {}),
    };
    return InvertFillSimpleDelaySlots(cfg, o2_prof).FormatSummary();
  };

  const std::string pos = run_case(/*has_di_consumer=*/true);
  EXPECT_NE(pos.find("(clobber (reg:DI 8 t0)) (insn_list:REG_LIBCALL (nil))"), std::string::npos)
      << pos;
  EXPECT_NE(pos.find("(set (subreg:SI (reg:DI 8 t0) 1) (reg:SI 18 s2))"), std::string::npos) << pos;
  EXPECT_NE(pos.find("(set (subreg:SI (reg:DI 8 t0) 0) (ashiftrt:SI (reg:SI 18 s2)"),
            std::string::npos)
      << pos;

  const std::string neg = run_case(/*has_di_consumer=*/false);
  EXPECT_EQ(neg.find("(clobber (reg:DI 8 t0))"), std::string::npos) << neg;
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     TransfersMultiWordRegDeadToWord1ReaderNotPureSetDestOrClobber) {
  // Mirrors `reorg.c:2283-2306` (`update_reg_dead_notes`) +
  // `rtlanal.c:332-383` (`reg_referenced_p`): under `-O1 -fschedule-insns`
  // (`RunsSched1() && !RunsSched2()`), when a call delay-slot insn carrying
  // `(REG_DEAD (reg:DI 20 s4))` (hard regs `20` and `21` on GP32) relocates
  // into `lw t0`'s load-delay slot ahead of word-1 reader `R` followed by `K`:
  // - Positive: `K` also reads word 1 (`(reg:SI 21 s5)`) -> `REG_DEAD (reg:DI
  //   20 s4)` transfers onto `K` (last reader), NOT `R`.
  // - Negative 1: `K` is a pure `SET_DEST` write of `(reg:SI 21 s5)` -> does
  //   NOT reference `s5`; `REG_DEAD (reg:DI 20 s4)` transfers onto `R`, NOT `K`.
  // - Negative 2: `K` only `(clobber (reg:SI 21 s5))` -> does NOT reference
  //   `s5`; `REG_DEAD (reg:DI 20 s4)` transfers onto `R`, NOT `K`.
  const CompilationProfile o1_s1_prof{
      .optimize_level = 1, .c_flags = {"-O1", "-fschedule-insns", "-mips2", "-mcpu=r4000"}};
  auto run_variant = [&](std::string k_insn, std::string call_reg) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.basic_block_live_at_start[0] = {6, 20, 21, 31};
    cfg.rpo_blocks = {
        MakeBlock(
            0, false,
            {
                "(set (reg:SI 8 t0) (mem:SI (reg:SI 6 a2)))",
                "(set (reg:SI 9 t1) (plus:SI (reg:SI 8 t0) (const_int 1))) "
                "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
                "(set (reg:SI 12 t4) (plus:SI (reg:SI 9 t1) (reg:SI 21 s5))) "
                "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))",
                std::move(k_insn),
                "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI " + call_reg +
                    ") (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
                    "(insn (set (reg:SI 4 a0) (plus:SI (reg:SI 20 s4) (const_int 5))) "
                    "(expr_list:REG_DEAD (reg:DI 20 s4) (nil)))])",
                "(use (reg/i:SI 2 v0))",
                "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
            },
            {}),
    };
    return EnumerateSimpleDelaySlotAlternatives(cfg, o1_s1_prof);
  };

  auto find_load_slot_alt =
      [](const std::vector<RtlControlFlowGraph>& alts) -> const RtlControlFlowGraph* {
    for (const RtlControlFlowGraph& alt : alts) {
      if (alt.rpo_blocks[0].instructions.size() == 8u &&
          alt.rpo_blocks[0].instructions[1].find("(reg:SI 4 a0) (plus:SI (reg:SI 20 s4)") !=
              std::string::npos) {
        return &alt;
      }
    }
    return nullptr;
  };

  // Positive: word-1 reader `K` (`instructions[4]`) receives `REG_DEAD (reg:DI 20 s4)`.
  {
    const std::vector<RtlControlFlowGraph> alts = run_variant(
        "(set (reg:SI 25 t9) (plus:SI (reg:SI 12 t4) (reg:SI 21 s5))) "
        "(expr_list:REG_DEAD (reg:SI 12 t4) (nil))",
        "(reg:SI 25 t9)");
    const RtlControlFlowGraph* pos = find_load_slot_alt(alts);
    ASSERT_NE(pos, nullptr);
    EXPECT_EQ(pos->rpo_blocks[0].instructions[1].find("REG_DEAD (reg:DI 20 s4)"), std::string::npos)
        << pos->FormatSummary();
    EXPECT_EQ(pos->rpo_blocks[0].instructions[3].find("REG_DEAD (reg:DI 20 s4)"), std::string::npos)
        << pos->FormatSummary();
    EXPECT_NE(pos->rpo_blocks[0].instructions[4].find("REG_DEAD (reg:DI 20 s4)"), std::string::npos)
        << pos->FormatSummary();
  }

  // Negative 1: pure `SET_DEST` write to `(reg:SI 21 s5)` must NOT receive
  // `REG_DEAD`; `R` (`instructions[3]`) receives it instead.
  {
    const std::vector<RtlControlFlowGraph> alts = run_variant(
        "(set (reg:SI 21 s5) (plus:SI (reg:SI 12 t4) (const_int 7))) "
        "(expr_list:REG_DEAD (reg:SI 12 t4) (nil))",
        "(reg:SI 21 s5)");
    const RtlControlFlowGraph* neg_dst = find_load_slot_alt(alts);
    ASSERT_NE(neg_dst, nullptr);
    EXPECT_EQ(neg_dst->rpo_blocks[0].instructions[1].find("REG_DEAD (reg:DI 20 s4)"),
              std::string::npos)
        << neg_dst->FormatSummary();
    EXPECT_NE(neg_dst->rpo_blocks[0].instructions[3].find("REG_DEAD (reg:DI 20 s4)"),
              std::string::npos)
        << neg_dst->FormatSummary();
    EXPECT_EQ(neg_dst->rpo_blocks[0].instructions[4].find("REG_DEAD (reg:DI 20 s4)"),
              std::string::npos)
        << neg_dst->FormatSummary();
  }

  // Negative 2: `(clobber (reg:SI 21 s5))` must NOT receive `REG_DEAD`; `R`
  // (`instructions[3]`) receives it instead.
  {
    const std::vector<RtlControlFlowGraph> alts = run_variant(
        "(parallel[ (set (reg:SI 25 t9) (plus:SI (reg:SI 12 t4) (const_int 7))) "
        "(clobber (reg:SI 21 s5)) ] ) (expr_list:REG_DEAD (reg:SI 12 t4) (nil))",
        "(reg:SI 25 t9)");
    const RtlControlFlowGraph* neg_clob = find_load_slot_alt(alts);
    ASSERT_NE(neg_clob, nullptr);
    EXPECT_EQ(neg_clob->rpo_blocks[0].instructions[1].find("REG_DEAD (reg:DI 20 s4)"),
              std::string::npos)
        << neg_clob->FormatSummary();
    EXPECT_NE(neg_clob->rpo_blocks[0].instructions[3].find("REG_DEAD (reg:DI 20 s4)"),
              std::string::npos)
        << neg_clob->FormatSummary();
    EXPECT_EQ(neg_clob->rpo_blocks[0].instructions[4].find("REG_DEAD (reg:DI 20 s4)"),
              std::string::npos)
        << neg_clob->FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     ZeroFrameLeafGate4StripsJump2TrailingReturnPositiveAndNegative) {
  // Mirrors `toplev.c:3117, 3142` + `jump.c:289-306, 2065-2082` +
  // `sched.c:2125-2157`: on a zero-frame leaf (`frame_size_bytes == 0`,
  // `!frame_pointer_needed`, `outgoing_args_size == 0`), Gate 3 and Gate 4 both
  // strip `jump2`'s trailing `return_internal` so `InsnCost(lw/u v0, use
  // v0:DI) == 1` (unrecognized `USE`), rejecting `[lw/u t1, lw/u v0, v1]` and
  // relocating `v1 = a2 + 1` into `lw/u t1 -> lw/u v0`'s load-delay slot at
  // index 1 (positive). When `frame_size_bytes != 0`, trailing
  // `return_internal` is NOT stripped, `SCHED_GROUP_P` copies `lw/u v0 ->
  // return_internal` with `InsnCost == 3` (`kLoad`), stalling `lw/u v0` behind
  // `v1 = a2 + 1` so `base` is already `sched2`/`sched1`-achievable and `v1`
  // stays at index 2 (negative).
  const CompilationProfile o2_g0{.optimize_level = 2,
                                 .c_flags = {"-O2", "-G", "0", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](int frame_size_bytes) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = frame_size_bytes;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 9 t1) (mem/u:SI (reg:SI 5 a1)))",
                      "(set (reg:SI 2 v0) (mem/u:SI (reg:SI 9 t1))) "
                      "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))",
                      "(use (reg/i:DI 2 v0))",
                      "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
                      "(insn (set (reg:SI 3 v1) (plus:SI (reg:SI 6 a2) (const_int 1))))])",
                  },
                  {}),
    };
    return InvertFillSimpleDelaySlots(cfg, o2_g0);
  };

  const RtlControlFlowGraph pos = run_case(/*frame_size_bytes=*/0);
  ASSERT_EQ(pos.rpo_blocks[0].instructions.size(), 5u) << pos.FormatSummary();
  EXPECT_NE(pos.rpo_blocks[0].instructions[1].find("(reg:SI 3 v1)"), std::string::npos)
      << pos.FormatSummary();

  const RtlControlFlowGraph neg = run_case(/*frame_size_bytes=*/16);
  ASSERT_EQ(neg.rpo_blocks[0].instructions.size(), 5u) << neg.FormatSummary();
  EXPECT_EQ(neg.rpo_blocks[0].instructions[1].find("(reg:SI 3 v1)"), std::string::npos)
      << neg.FormatSummary();
  EXPECT_NE(neg.rpo_blocks[0].instructions[2].find("(reg:SI 3 v1)"), std::string::npos)
      << neg.FormatSummary();
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     Tier2PrefersStrictPostReloadSafeTransferOverInvertedPureReaderRegDead) {
  // Mirrors `reorg.c:2283-2306` (`update_reg_dead_notes`) + `sched.c:3532-3610`:
  // when a delay-slot pure reader `v1 = s1 + 4 (REG_DEAD s1)` MUST be placed
  // strictly ahead of branch-feeding `t0 = a0 + s1` (stalled behind a load of
  // `a0`, and skipped by `reorg`'s backward scan because `t0` feeds `beq`):
  //   - Positive 1 (direct-`kSched1` `-O2 -mips1` block): `HasInvertedPureReaderRegDeadInBody`
  //     blocks `transfer_pass = 0` from winning at `s1_tier == 1` with an
  //     inverted pure-reader `REG_DEAD`, so `transfer_pass = 1` transfers
  //     `(REG_DEAD s1)` onto `t0`.
  //   - Positive 2 (Tier-2-only `kSched1` `-O2 -mips2 -mcpu=r4000` block via a
  //     folded intra-block spill whose `kSched2` priority disagrees with
  //     `kSched1`): both `transfer_pass` passes resolve at `s1_tier == 2`, and
  //     `tier2_strict_safe` lets strict `transfer_pass = 1` supersede unsafe
  //     `transfer_pass = 0`.
  //   - Negative contrast: when `t0` reads disjoint `s2` instead of `s1`, `v1`
  //     still moves strictly before `t0` (`v1_pos < t0_pos`) but retains
  //     `(REG_DEAD s1)`.
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };
  const CompilationProfile o2_r4000{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"},
  };

  auto run_case = [&](bool t0_reads_s1, bool force_tier2_only) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = force_tier2_only ? 64 : 0;
    cfg.sideband.frame_pointer_needed = false;
    const std::string t0_rhs_reg = t0_reads_s1 ? "(reg:SI 17 s1)" : "(reg:SI 18 s2)";
    std::vector<std::string> body_insns;
    if (force_tier2_only) {
      // On R4000 (`lw` latency 3, reverse `sched.c` scheduler): `v0` backed by
      // `A1..A2 -> A6 (lw) -> sw -> lw -> v0` has `kSched2` priority > `t0`
      // backed by `B1 (lw) -> B2 (lw) -> t0`, so `kSched2` schedules `v0`
      // first in reverse (emitting `t0` before `v0`), and `v1 = s1 + 4` fills
      // the stall before `t0` (`v1_pos < t0_pos`). After folding `sw`/`lw` into
      // `P_24`, `kSched1` sees `v0` priority < `t0` priority, so direct
      // `IsAchievable(kSched1)` is false and `EvaluateDelaySlotSched1Gate`
      // resolves at `s1_tier == 2` for both `transfer_pass = 0` and `1`.
      body_insns.push_back(
          "(set (reg:SI 11 t3) (mem/u:SI (reg:SI 6 a2))) "
          "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
      body_insns.push_back(
          "(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
      body_insns.push_back("(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (const_int 2)))");
      body_insns.push_back("(set (reg:SI 9 t1) (mem/u:SI (reg:SI 9 t1)))");
      body_insns.push_back(
          "(set (reg:SI 4 a0) (mem/u:SI (reg:SI 11 t3))) "
          "(expr_list:REG_DEAD (reg:SI 11 t3) (nil))");
      body_insns.push_back(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 9 t1)) "
          "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
      body_insns.push_back(
          "(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24)))) "
          "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) "
          "(nil))");
      body_insns.push_back("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) " + t0_rhs_reg + ")) " +
                           "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
      body_insns.push_back(
          "(set (reg:SI 2 v0) (plus:SI (reg:SI 10 t2) (const_int 3))) "
          "(expr_list:REG_DEAD (reg:SI 10 t2) (nil))");
      body_insns.push_back(
          "(sequence[(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 8 t0) (reg:SI 2 v0)) "
          "(label_ref L2) (pc))) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))))"
          "(insn (set (reg:SI 3 v1) (plus:SI (reg:SI 17 s1) (const_int 4))) "
          "(expr_list:REG_DEAD (reg:SI 17 s1) (nil)))])");
    } else {
      // On MIPS1 (`lw` latency 2): `a0 = mem/u(a1)` stalls `t0 = a0 + s1` at
      // cycle 1, forcing `v1 = s1 + 4` strictly before `t0` (`v1_pos < t0_pos`).
      body_insns.push_back(
          "(set (reg:SI 4 a0) (mem/u:SI (reg:SI 5 a1))) "
          "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
      body_insns.push_back("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) " + t0_rhs_reg + ")) " +
                           "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
      body_insns.push_back(
          "(sequence[(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 8 t0) (const_int 0)) "
          "(label_ref L1) (pc))) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (nil)))"
          "(insn (set (reg:SI 3 v1) (plus:SI (reg:SI 17 s1) (const_int 4))) "
          "(expr_list:REG_DEAD (reg:SI 17 s1) (nil)))])");
    }

    auto make_ret_block = [&](uint32_t id, bool has_label, const std::string& ret_expr) {
      std::vector<std::string> insns = {
          ret_expr,
          "(use (reg/i:SI 2 v0))",
      };
      if (force_tier2_only) {
        insns.push_back("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))");
      }
      insns.push_back("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      return MakeBlock(id, has_label, std::move(insns), {});
    };

    if (force_tier2_only) {
      cfg.rpo_blocks = {
          MakeBlock(0, false, {"(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))"},
                    {1}),
          MakeBlock(1, true, std::move(body_insns), {2, 3}),
          make_ret_block(
              2, true,
              "(set (reg/i:SI 2 v0) (reg:SI 3 v1)) (expr_list:REG_DEAD (reg:SI 3 v1) (nil))"),
          make_ret_block(3, false,
                         "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (const_int 9))) "
                         "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))"),
      };
      cfg.rpo_blocks[1].predecessors = {0};
      cfg.rpo_blocks[2].predecessors = {1};
      cfg.rpo_blocks[3].predecessors = {1};
      cfg.sideband.basic_block_live_at_start[1] = {5, 6, 17, 29, 31};
      cfg.sideband.basic_block_live_at_start[2] = {3, 29, 31};
      cfg.sideband.basic_block_live_at_start[3] = {3, 29, 31};
    } else {
      cfg.rpo_blocks = {
          MakeBlock(0, false, std::move(body_insns), {1, 2}),
          make_ret_block(
              1, true,
              "(set (reg/i:SI 2 v0) (reg:SI 3 v1)) (expr_list:REG_DEAD (reg:SI 3 v1) (nil))"),
          make_ret_block(2, false,
                         "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (const_int 9))) "
                         "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))"),
      };
      cfg.rpo_blocks[1].predecessors = {0};
      cfg.rpo_blocks[2].predecessors = {0};
      cfg.sideband.basic_block_live_at_start[1] = {3, 29, 31};
      cfg.sideband.basic_block_live_at_start[2] = {3, 29, 31};
    }
    return InvertFillSimpleDelaySlots(cfg, force_tier2_only ? o2_r4000 : o2_mips1);
  };

  auto find_positions = [](const RtlBasicBlock& blk, int* v1_pos, int* t0_pos) {
    *v1_pos = -1;
    *t0_pos = -1;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      const std::string& line = blk.instructions[i];
      if (line.find("(set (reg:SI 3 v1)") != std::string::npos) *v1_pos = static_cast<int>(i);
      if (line.find("(set (reg:SI 8 t0)") != std::string::npos) *t0_pos = static_cast<int>(i);
    }
  };

  // Positive 1: direct-`kSched1` block — `v1` moves strictly before `t0` and
  // transfers `(REG_DEAD s1)` to `t0` (`HasInvertedPureReaderRegDeadInBody`).
  {
    const RtlControlFlowGraph pos1 = run_case(/*t0_reads_s1=*/true, /*force_tier2_only=*/false);
    int v1_pos = -1;
    int t0_pos = -1;
    find_positions(pos1.rpo_blocks[0], &v1_pos, &t0_pos);
    ASSERT_GE(v1_pos, 0) << pos1.FormatSummary();
    ASSERT_GE(t0_pos, 0) << pos1.FormatSummary();
    ASSERT_LT(v1_pos, t0_pos) << pos1.FormatSummary();
    EXPECT_EQ(pos1.rpo_blocks[0].instructions[v1_pos].find("REG_DEAD (reg:SI 17 s1)"),
              std::string::npos)
        << pos1.FormatSummary();
    EXPECT_NE(pos1.rpo_blocks[0].instructions[t0_pos].find("REG_DEAD (reg:SI 17 s1)"),
              std::string::npos)
        << pos1.FormatSummary();
  }

  // Positive 2: Tier-2-only `kSched1` block — `v1` moves strictly before `t0`
  // and `tier2_strict_safe` lets `transfer_pass = 1` supersede unsafe
  // `transfer_pass = 0`, transferring `(REG_DEAD s1)` onto `t0`.
  {
    const RtlControlFlowGraph pos2 = run_case(/*t0_reads_s1=*/true, /*force_tier2_only=*/true);
    int v1_pos = -1;
    int t0_pos = -1;
    find_positions(pos2.rpo_blocks[1], &v1_pos, &t0_pos);
    ASSERT_GE(v1_pos, 0) << pos2.FormatSummary();
    ASSERT_GE(t0_pos, 0) << pos2.FormatSummary();
    ASSERT_LT(v1_pos, t0_pos) << pos2.FormatSummary();
    EXPECT_EQ(pos2.rpo_blocks[1].instructions[v1_pos].find("REG_DEAD (reg:SI 17 s1)"),
              std::string::npos)
        << pos2.FormatSummary();
    EXPECT_NE(pos2.rpo_blocks[1].instructions[t0_pos].find("REG_DEAD (reg:SI 17 s1)"),
              std::string::npos)
        << pos2.FormatSummary();
  }

  // Negative contrast: when `t0` reads disjoint `s2`, `v1` still moves strictly
  // before `t0` (`v1_pos < t0_pos`) but retains `(REG_DEAD s1)`.
  {
    const RtlControlFlowGraph neg = run_case(/*t0_reads_s1=*/false, /*force_tier2_only=*/false);
    int v1_pos = -1;
    int t0_pos = -1;
    find_positions(neg.rpo_blocks[0], &v1_pos, &t0_pos);
    ASSERT_GE(v1_pos, 0) << neg.FormatSummary();
    ASSERT_GE(t0_pos, 0) << neg.FormatSummary();
    ASSERT_LT(v1_pos, t0_pos) << neg.FormatSummary();
    EXPECT_NE(neg.rpo_blocks[0].instructions[v1_pos].find("REG_DEAD (reg:SI 17 s1)"),
              std::string::npos)
        << neg.FormatSummary();
    EXPECT_EQ(neg.rpo_blocks[0].instructions[t0_pos].find("REG_DEAD (reg:SI 17 s1)"),
              std::string::npos)
        << neg.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     HoistsDelaySlotSplitDiAddTailWithSubregDiOperandsPositiveAndNegative) {
  // Mirrors `reorg.c:2901-2955` + `config/mips/mips.md:453-480`: when Stage 0
  // has already upgraded split `adddi3` pieces to `(subreg:SI (reg:DI even) 0/1)`
  // across a delay-slot-ineligible `length > 1` `mem:DI` store, hoisting the
  // delay-slot 4th piece behind `sw:DI` lets `RecombineReorgSplitIdioms` fold
  // all 4 pieces back into `adddi3_internal_1` (positive). A mismatched dest
  // subreg (`reg:DI 8 t0` instead of `reg:DI 10 t2`) must NOT hoist or fold
  // (negative contrast).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto make_cfg = [](bool matching_dest_subreg) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    const std::string slot_dest =
        matching_dest_subreg ? "(subreg:SI (reg:DI 10 t2) 0)" : "(subreg:SI (reg:DI 8 t0) 0)";
    RtlBasicBlock b0 = MakeBlock(
        0, /*has_label=*/false,
        {
            "(set (subreg:SI (reg:DI 10 t2) 1) "
            "(plus:SI (subreg:SI (reg:DI 10 t2) 1) (subreg:SI (reg:DI 6 a2) 1)))",
            "(set (reg:SI 2 v0) (ltu:SI (subreg:SI (reg:DI 10 t2) 1) (subreg:SI (reg:DI 6 a2) 1)))",
            "(set (subreg:SI (reg:DI 10 t2) 0) "
            "(plus:SI (subreg:SI (reg:DI 10 t2) 0) (subreg:SI (reg:DI 6 a2) 0)))",
            "(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:DI 6 a2)) "
            "(expr_list:REG_DEAD (reg:DI 6 a2) (nil))",
            "(sequence [(jump_insn (set (pc) (label_ref L1))) "
            "(insn (set " +
                slot_dest + " (plus:SI " + slot_dest +
                " (reg:SI 2 v0))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))])",
        },
        {1});
    RtlBasicBlock b1 = MakeBlock(1, /*has_label=*/true,
                                 {
                                     "(set (reg/i:DI 2 v0) (reg:DI 10 t2)) "
                                     "(expr_list:REG_DEAD (reg:DI 10 t2) (nil))",
                                     "(use (reg/i:DI 2 v0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    b1.predecessors = {0};
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return cfg;
  };

  // Positive: 4th piece hoists behind `mem:DI` store and folds into `plus:DI`.
  {
    const RtlControlFlowGraph pos =
        InvertFillSimpleDelaySlots(make_cfg(/*matching_dest_subreg=*/true), o2_prof);
    ASSERT_EQ(pos.rpo_blocks.size(), 2u);
    ASSERT_GE(pos.rpo_blocks[0].instructions.size(), 3u) << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[0].instructions[0].find("(plus:DI (reg:DI 10 t2) (reg:DI 6 a2))"),
              std::string::npos)
        << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[0].instructions[1].find("(set (mem:DI "), std::string::npos)
        << pos.FormatSummary();
  }

  // Negative contrast: mismatched dest subreg blocks hoisting and `plus:DI` folding.
  {
    const RtlControlFlowGraph neg =
        InvertFillSimpleDelaySlots(make_cfg(/*matching_dest_subreg=*/false), o2_prof);
    ASSERT_EQ(neg.rpo_blocks.size(), 2u);
    for (const std::string& insn : neg.rpo_blocks[0].instructions) {
      EXPECT_EQ(insn.find("(plus:DI "), std::string::npos) << neg.FormatSummary();
    }
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     FastCountOnlyMatchesFullRankingNumAlternativesAcrossFlushCapEdge) {
  // Mirrors `sched.c:1740` (`pending_lists_length > 32` flush cap): with 34
  // delay-slot-ineligible 2-word symbolic stores before a `mem/u` return delay
  // slot, `PreservesSched2DepOrder` enforces the position-dependent flush-cap
  // edge while `PreservesPostReloadOrderSafety` exempts it. Both `assigned_alt
  // == 0` (`fast_count_only`) and `assigned_alt == 1` (full ranking) must
  // evaluate the exact same Gate-2 predicate and emit identical
  // `num_alternatives`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-G", "0", "-mips2", "-mcpu=r4000"}};
  std::vector<std::string> insns;
  insns.reserve(37);
  for (int i = 0; i < 34; ++i) {
    insns.push_back("(set (mem/s:SI (symbol_ref:SI (\"g_s" + std::to_string(i) +
                    "\"))) (const_int 0))");
  }
  insns.push_back("(use (reg/i:SI 2 v0))");
  insns.push_back(
      "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
      "(insn (set (reg/i:SI 2 v0) (mem/u:SI (reg:SI 4 a0))))])");

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.sideband.is_leaf_function = true;
  cfg.sideband.frame_size_bytes = 0;
  cfg.rpo_blocks = {MakeBlock(0, /*has_label=*/false, std::move(insns), {})};

  std::vector<ChoicePoint> choices_alt0;
  (void)InvertFillSimpleDelaySlotsWithChoices(cfg, o2_prof, {}, 0, &choices_alt0);
  ASSERT_EQ(choices_alt0.size(), 1u);
  ASSERT_GE(choices_alt0[0].num_alternatives, 2u);

  StageAssignments asgn1;
  asgn1[choices_alt0[0].choice_id] = 1;
  std::vector<ChoicePoint> choices_alt1;
  (void)InvertFillSimpleDelaySlotsWithChoices(cfg, o2_prof, asgn1, 0, &choices_alt1);
  ASSERT_EQ(choices_alt1.size(), 1u);
  EXPECT_EQ(choices_alt0[0].num_alternatives, choices_alt1[0].num_alternatives);
}

TEST(InvertFillSimpleDelaySlotsUnitTest, RecombineO1ReorgSplitLargeIntsPositiveAndNegative) {
  // Mirrors `reorg.c:2932, 3118, 3203, 3300, 3380, 3399` (`try_split` on
  // `config/mips/mips.md:3208-3221` + `config/mips/mips.c:416-436` `large_int`)
  // under `-O1` (`RunsDbrSchedule() && !SplitsMultiInsnMovesBeforeDbr()`,
  // `toplev.c:3028, 3105`).
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto run_lift = [](std::vector<std::string> insns, const CompilationProfile& prof) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 0;
    cfg.rpo_blocks = {MakeBlock(0, /*has_label=*/false, std::move(insns), {})};
    return InvertFillSimpleDelaySlots(cfg, prof);
  };

  // Positive 1a: adjacent `lui` + `ori` pair recombines at `hi_idx` and
  // attaches local `REG_EQUIV (const_int 305419896)` for single-def `$t0`
  // (`local-alloc.c:1031-1064` + `reorg.c:3380, 3399`).
  {
    const RtlControlFlowGraph lifted = run_lift(
        {
            "(set (reg:SI 8 t0) (const_int 305397760))",                     // 0x12340000
            "(set (reg:SI 8 t0) (ior:SI (reg:SI 8 t0) (const_int 22136)))",  // 0x5678
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 8 t0)))",
            "(use (reg/i:SI 2 v0))",
            "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
        },
        o1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 4u) << lifted.FormatSummary();
    EXPECT_NE(
        lifted.rpo_blocks[0].instructions[0].find("(set (reg:SI 8 t0) (const_int 305419896))"),
        std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[0].find(
                  "(expr_list:REG_EQUIV (const_int 305419896) (nil))"),
              std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative 1d: multi-def `$t0` (another write to `$t0` elsewhere in the CFG)
  // still recombines the large int at `-O1`, but MUST NOT attach `REG_EQUIV`.
  {
    const RtlControlFlowGraph lifted = run_lift(
        {
            "(set (reg:SI 8 t0) (const_int 305397760))",
            "(set (reg:SI 8 t0) (ior:SI (reg:SI 8 t0) (const_int 22136)))",
            "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (reg:SI 8 t0)))",
            "(set (reg/i:SI 2 v0) (reg:SI 8 t0))",
            "(use (reg/i:SI 2 v0))",
            "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
        },
        o1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 5u) << lifted.FormatSummary();
    EXPECT_NE(
        lifted.rpo_blocks[0].instructions[0].find("(set (reg:SI 8 t0) (const_int 305419896))"),
        std::string::npos)
        << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[0].instructions[0].find("REG_EQUIV"), std::string::npos)
        << lifted.FormatSummary();
  }

  // Positive 1b: backward-scan delay-slot split (`reorg.c:2932`) — `ori` in
  // return delay slot unpacks past unrelated `$t1 = 7` and recombines at `hi_idx`.
  {
    const RtlControlFlowGraph lifted = run_lift(
        {
            "(set (reg:SI 8 t0) (const_int 305397760))",
            "(set (reg:SI 9 t1) (const_int 7))",
            "(use (reg/i:SI 2 v0))",
            "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
            "(insn (set (reg:SI 8 t0) (ior:SI (reg:SI 8 t0) (const_int 22136))))])",
        },
        o1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 4u) << lifted.FormatSummary();
    EXPECT_NE(
        lifted.rpo_blocks[0].instructions[0].find("(set (reg:SI 8 t0) (const_int 305419896))"),
        std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[1].find("(set (reg:SI 9 t1) (const_int 7))"),
              std::string::npos)
        << lifted.FormatSummary();
  }

  // Positive 1c: eager head-of-thread split (`reorg.c:3380, 3399`) — `lui` at
  // block head followed by unrelated `$t1 = 5` and non-slot `ori` recombines at `lo_idx`.
  {
    const RtlControlFlowGraph lifted = run_lift(
        {
            "(set (reg:SI 8 t0) (const_int -2147483648))",  // 0x80000000
            "(set (reg:SI 9 t1) (const_int 5))",
            "(set (reg:SI 8 t0) (ior:SI (reg:SI 8 t0) (const_int 1)))",
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1)))",
            "(use (reg/i:SI 2 v0))",
            "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
        },
        o1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 5u) << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions[0].find("(set (reg:SI 9 t1) (const_int 5))"),
              std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(
        lifted.rpo_blocks[0].instructions[1].find("(set (reg:SI 8 t0) (const_int -2147483647))"),
        std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative 1a: `-O2` (`SplitsMultiInsnMovesBeforeDbr() == true`) must NOT
  // recombine `lui` + `ori` in Stage 1.
  {
    const RtlControlFlowGraph lifted = run_lift(
        {
            "(set (reg:SI 8 t0) (const_int 305397760))",
            "(set (reg:SI 8 t0) (ior:SI (reg:SI 8 t0) (const_int 22136)))",
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 8 t0)))",
            "(use (reg/i:SI 2 v0))",
            "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
        },
        o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions.size(), 5u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.FormatSummary().find("305419896"), std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative 1b: combined constant `-32768` fits in signed 16-bit (`!large_int`,
  // `config/mips/mips.c:429`), so must NOT recombine.
  {
    const RtlControlFlowGraph lifted = run_lift(
        {
            "(set (reg:SI 8 t0) (const_int -65536))",                        // 0xffff0000
            "(set (reg:SI 8 t0) (ior:SI (reg:SI 8 t0) (const_int 32768)))",  // 0x8000 -> -32768
            "(set (reg/i:SI 2 v0) (reg:SI 8 t0))",
            "(use (reg/i:SI 2 v0))",
            "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
        },
        o1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions.size(), 5u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.FormatSummary().find("-32768"), std::string::npos) << lifted.FormatSummary();
  }

  // Negative 1c: intervening read of `$t0` blocks recombination.
  {
    const RtlControlFlowGraph lifted = run_lift(
        {
            "(set (reg:SI 8 t0) (const_int 305397760))",
            "(set (reg:SI 3 v1) (reg:SI 8 t0))",
            "(set (reg:SI 8 t0) (ior:SI (reg:SI 8 t0) (const_int 22136)))",
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 8 t0)))",
            "(use (reg/i:SI 2 v0))",
            "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
        },
        o1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions.size(), 6u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.FormatSummary().find("305419896"), std::string::npos)
        << lifted.FormatSummary();
  }

  // Positive 1d (R3): recombining split large-int `$a0` preserves `REG_LIBCALL`
  // (and does not attach a conflicting store `REG_EQUIV`).
  {
    const RtlControlFlowGraph lifted = run_lift(
        {
            "(set (reg:SI 4 a0) (const_int 305397760)) (insn_list:REG_LIBCALL (nil))",
            "(set (reg:SI 4 a0) (ior:SI (reg:SI 4 a0) (const_int 22136)))",
            "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"__floatsidf\"))) "
            "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
            "(set (reg:SI 8 t0) (reg:SI 2 v0)) (insn_list:REG_RETVAL (nil))",
            "(use (reg/i:SI 2 v0))",
            "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
        },
        o1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 5u) << lifted.FormatSummary();
    EXPECT_NE(
        lifted.rpo_blocks[0].instructions[0].find("(set (reg:SI 4 a0) (const_int 305419896))"),
        std::string::npos)
        << lifted.rpo_blocks[0].instructions[0];
    EXPECT_NE(lifted.rpo_blocks[0].instructions[0].find("insn_list:REG_LIBCALL"), std::string::npos)
        << lifted.rpo_blocks[0].instructions[0];
  }

  // Negative 1d: mid-block non-adjacent non-delay-slot pair must NOT recombine.
  {
    const RtlControlFlowGraph lifted = run_lift(
        {
            "(set (reg:SI 9 t1) (const_int 1))",
            "(set (reg:SI 8 t0) (const_int 305397760))",
            "(set (reg:SI 10 t2) (const_int 2))",
            "(set (reg:SI 8 t0) (ior:SI (reg:SI 8 t0) (const_int 22136)))",
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 10 t2)))",
            "(use (reg/i:SI 2 v0))",
            "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
        },
        o1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions.size(), 7u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.FormatSummary().find("305419896"), std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative 1e (R3): integrated return register `(reg/i:SI 2 v0)` must NOT recombine.
  {
    const RtlControlFlowGraph lifted = run_lift(
        {
            "(set (reg/i:SI 2 v0) (const_int 305397760))",
            "(set (reg/i:SI 2 v0) (ior:SI (reg/i:SI 2 v0) (const_int 22136)))",
            "(use (reg/i:SI 2 v0))",
            "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
        },
        o1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions.size(), 4u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.FormatSummary().find("305419896"), std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative 1f (R3): `ReorderO1JumpDelaySlots` rotating an output-reload spill
  // store back past a mid-block non-adjacent `lui` + `ori` updates
  // `unpacked_sites` so the shifted non-slot `ori` landing on the old `slot_idx`
  // is NOT falsely mistaken for an unpacked delay slot and recombined.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    RtlBasicBlock b0 = MakeBlock(
        0, /*has_label=*/false,
        {
            "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))",
            "(set (reg:SI 12 t4) (plus:SI (reg:SI 4 a0) (const_int 1)))",
            "(set (reg:SI 8 t0) (const_int 305397760))",
            "(set (reg:SI 10 t2) (const_int 2))",
            "(set (reg:SI 8 t0) (ior:SI (reg:SI 8 t0) (const_int 22136)))",
            "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 8 t0) (reg:SI 10 t2)) "
            "(label_ref L1) (pc)))) "
            "(insn (set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 12 t4)))])",
        },
        {2, 1});
    RtlBasicBlock b1 = MakeBlock(1, /*has_label=*/false,
                                 {
                                     "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 10 t2)))",
                                     "(use (reg/i:SI 2 v0))",
                                     "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    b1.predecessors = {0};
    RtlBasicBlock b2 =
        MakeBlock(2, /*has_label=*/true,
                  {
                      "(set (reg:SI 13 t5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))",
                      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 13 t5)))",
                      "(use (reg/i:SI 2 v0))",
                      "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {});
    b2.predecessors = {0};
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    const RtlControlFlowGraph lifted = InvertFillSimpleDelaySlots(cfg, o1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
    // Spill store rotated from idx 5 back to idx 2, shifting non-slot `ori` to idx 5.
    EXPECT_NE(lifted.rpo_blocks[0].instructions[2].find(
                  "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 12 t4))"),
              std::string::npos)
        << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[0].instructions.size(), 7u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.FormatSummary().find("305419896"), std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative 1g (`emit-rtl.c:2006-2075` `try_split` creates fresh insns with
  // empty `REG_NOTES`): an adjacent `lui` + `ori` pair carrying `REG_EQUAL`
  // already existed split prior to `reorg` and must NOT be recombined under `-O1`,
  // whereas the identical pair without `REG_EQUAL` (`Positive 1a` above) IS.
  {
    const RtlControlFlowGraph lifted_lo_eq = run_lift(
        {
            "(set (reg:SI 8 t0) (const_int 305397760))",
            "(set (reg:SI 8 t0) (ior:SI (reg:SI 8 t0) (const_int 22136))) "
            "(expr_list:REG_EQUAL (const_int 305419896) (nil))",
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 8 t0)))",
            "(use (reg/i:SI 2 v0))",
            "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
        },
        o1_prof);
    ASSERT_EQ(lifted_lo_eq.rpo_blocks.size(), 1u);
    EXPECT_EQ(lifted_lo_eq.rpo_blocks[0].instructions.size(), 5u) << lifted_lo_eq.FormatSummary();
    EXPECT_EQ(lifted_lo_eq.rpo_blocks[0].instructions[0],
              "(set (reg:SI 8 t0) (const_int 305397760))");

    const RtlControlFlowGraph lifted_hi_eq = run_lift(
        {
            "(set (reg:SI 8 t0) (const_int 305397760)) "
            "(expr_list:REG_EQUAL (const_int 305397760) (nil))",
            "(set (reg:SI 8 t0) (ior:SI (reg:SI 8 t0) (const_int 22136)))",
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 8 t0)))",
            "(use (reg/i:SI 2 v0))",
            "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
        },
        o1_prof);
    ASSERT_EQ(lifted_hi_eq.rpo_blocks.size(), 1u);
    EXPECT_EQ(lifted_hi_eq.rpo_blocks[0].instructions.size(), 5u) << lifted_hi_eq.FormatSummary();
    EXPECT_NE(lifted_hi_eq.rpo_blocks[0].instructions[0].find("305397760"), std::string::npos)
        << lifted_hi_eq.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     HoistsO1FcmpGprToFprInputReloadAndFloatMemSpillStorePositiveAndNegative) {
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // 1. `FindConditionChainInsertPos` (`reload1.c:6239` + `reorg.c:2901-2955`):
  //    at `-O1` (`!RunsSched2()`), hoisting an unpacked FP-branch delay slot
  //    past `c.lt.s` also crosses its adjacent GPR->FPR input reload
  //    `(set (reg:SF 38 $f6) (reg:SF 16 s0))` (positive); under `-O2`
  //    (`RunsSched2()`), the slot stays after `c.lt.s` (negative).
  auto make_fcmp_cfg = []() {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock b0 = MakeBlock(
        0, false,
        {
            "(set (reg:SF 40 $f8) (reg:SF 22 s6))",
            "(set (reg:SF 38 $f6) (reg:SF 16 s0))",
            "(set (reg:CC_FP 67 $fcr31) (lt:CC_FP (reg:SF 56 $f24) (reg:SF 38 $f6)))",
            "(sequence [(jump_insn (set (pc) (if_then_else (eq:CC_FP (reg:CC_FP 67 $fcr31) "
            "(const_int 0)) (label_ref L1) (pc))) (expr_list:REG_DEAD (reg:CC_FP 67 $fcr31) "
            "(nil))) "
            "(insn (set (reg:SF 54 $f22) (plus:SF (reg:SF 54 $f22) (reg:SF 40 $f8))))])",
        },
        {2, 1});
    RtlBasicBlock b1 =
        MakeBlock(1, false,
                  {
                      "(set (reg/i:SF 32 $f0) (minus:SF (reg:SF 54 $f22) (reg:SF 38 $f6)))",
                      "(use (reg/i:SF 32 $f0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {});
    b1.predecessors = {0};
    RtlBasicBlock b2 = MakeBlock(2, true,
                                 {
                                     "(set (reg/i:SF 32 $f0) (reg:SF 54 $f22))",
                                     "(use (reg/i:SF 32 $f0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    b2.predecessors = {0};
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return cfg;
  };
  {
    const RtlControlFlowGraph pos = InvertFillSimpleDelaySlots(make_fcmp_cfg(), o1_prof);
    ASSERT_GE(pos.rpo_blocks[0].instructions.size(), 4u) << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[0].instructions[1].find("(plus:SF (reg:SF 54 $f22) (reg:SF 40 $f8))"),
              std::string::npos)
        << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[0].instructions[2].find("(set (reg:SF 38 $f6) (reg:SF 16 s0))"),
              std::string::npos)
        << pos.FormatSummary();

    const RtlControlFlowGraph neg = InvertFillSimpleDelaySlots(make_fcmp_cfg(), o2_prof);
    ASSERT_GE(neg.rpo_blocks[0].instructions.size(), 4u) << neg.FormatSummary();
    EXPECT_NE(neg.rpo_blocks[0].instructions[1].find("(set (reg:SF 38 $f6) (reg:SF 16 s0))"),
              std::string::npos)
        << neg.FormatSummary();
  }

  // 2. `ReorderO1JumpDelaySlots` (`reorg.c:316-319, 620-626, 2901-2955`):
  //    hoists an output-reload spill store `s.s $f6, 20($sp)` past a read-only
  //    non-stack `(float:DF (mem:SI (+ a0 4)))` and marks `/u` (positive),
  //    but refuses when the intervening `float` load is `mem/v` (negative).
  auto make_float_spill_cfg = [](bool volatile_float_mem) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 88;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.sideband.saved_fpr_regnos = {52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};
    cfg.sideband.basic_block_live_at_start = {{1, {29}}, {2, {29}}};
    RtlBasicBlock b0 = MakeBlock(
        0, false,
        {
            "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))",
            "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))",
            "(set (reg:SF 38 $f6) (plus:SF (reg:SF 38 $f6) (reg:SF 44 $f12)))",
            volatile_float_mem
                ? "(set (reg:DF 40 $f8) (float:DF (mem/v:SI (plus:SI (reg:SI 4 a0) (const_int "
                  "4)))))"
                : "(set (reg:DF 40 $f8) (float:DF (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4)))))",
            "(sequence [(jump_insn (set (pc) (if_then_else (ge:SI (reg:SI 5 a1) (const_int 0)) "
            "(label_ref L2) (pc)))) "
            "(insn (set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SF 38 $f6)))])",
        },
        {2, 1});
    RtlBasicBlock b1 =
        MakeBlock(1, false,
                  {
                      "(set (reg:SF 38 $f6) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 44))))",
                      "(set (reg/i:SF 32 $f0) (reg:SF 38 $f6))",
                      "(use (reg/i:SF 32 $f0))",
                      "(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))))",
                      "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 88)))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {});
    b1.predecessors = {0};
    RtlBasicBlock b2 =
        MakeBlock(2, true,
                  {
                      "(set (reg:SF 38 $f6) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 44))))",
                      "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 38 $f6) (reg:SF 38 $f6)))",
                      "(use (reg/i:SF 32 $f0))",
                      "(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))))",
                      "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 88)))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {});
    b2.predecessors = {0};
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return cfg;
  };
  {
    const RtlControlFlowGraph pos =
        InvertFillSimpleDelaySlots(make_float_spill_cfg(/*volatile_float_mem=*/false), o1_prof);
    ASSERT_GE(pos.rpo_blocks[0].instructions.size(), 6u) << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[0].instructions[3].find(
                  "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SF 38 $f6))"),
              std::string::npos)
        << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[0].instructions[4].find("(float:DF (mem/u:SI"), std::string::npos)
        << pos.FormatSummary();

    const RtlControlFlowGraph neg =
        InvertFillSimpleDelaySlots(make_float_spill_cfg(/*volatile_float_mem=*/true), o1_prof);
    ASSERT_GE(neg.rpo_blocks[0].instructions.size(), 6u) << neg.FormatSummary();
    EXPECT_NE(neg.rpo_blocks[0].instructions[4].find(
                  "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SF 38 $f6))"),
              std::string::npos)
        << neg.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsTest,
     O1DelaySlotChoicePointAndTargetToSlotRegDeadTransferPositiveAndNegative) {
  // Mirrors `reorg.c:2283-2306` (`update_reg_dead_notes`) and `toplev.c:3152`:
  // at `-O1` (`RunsDbrSchedule()`), `InvertFillSimpleDelaySlotsWithChoices`
  // exposes alternative delay-slot placements and, when moving a slot insn
  // later (`cand_s > slot_s`), transfers `REG_DEAD r` from an intervening insn
  // onto the moved slot insn iff `r` is read by `slot` and not overwritten in
  // `[slot_s + 1 .. cand_s]`. Under `-fno-delayed-branch`, no ChoicePoints are
  // emitted.
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  const CompilationProfile o1_nodbr_prof{.optimize_level = 1,
                                         .c_flags = {"-O1", "-mips2", "-fno-delayed-branch"}};

  auto make_cfg = [](bool overwrite_t1_in_span) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 8, 9, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {10, 29, 31};
    cfg.sideband.basic_block_live_at_start[2] = {10, 29, 31};
    std::vector<std::string> b0_insns = {
        "(set (reg:SI 11 t3) (plus:SI (reg:SI 4 a0) (const_int 1)))",
    };
    if (overwrite_t1_in_span) {
      b0_insns.push_back("(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 7)))");
    }
    b0_insns.push_back(
        "(set (reg:SI 2 v0) (lt:SI (reg:SI 9 t1) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:DI 8 t0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    b0_insns.push_back(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) "
        "(label_ref L2) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))) "
        "(insn (set (reg:SI 10 t2) (plus:SI (reg:SI 9 t1) (const_int 3))))])");
    RtlBasicBlock b0 = MakeBlock(0, false, b0_insns, {2, 1});
    RtlBasicBlock b1 = MakeBlock(1, false,
                                 {
                                     "(set (reg/i:SI 2 v0) (reg:SI 10 t2))",
                                     "(use (reg/i:SI 2 v0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    b1.predecessors = {0};
    RtlBasicBlock b2 = MakeBlock(2, true,
                                 {
                                     "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 10 t2) (const_int 5)))",
                                     "(use (reg/i:SI 2 v0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    b2.predecessors = {0};
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return cfg;
  };

  // Positive (`-O1`, `t1` not overwritten in span): `FindConditionChainInsertPos`
  // hoists `(set t2 (plus t1 3))` ahead of `lt:SI (REG_DEAD (reg:DI 8 t0))`, and
  // `InvertFillSimpleDelaySlotsWithChoices` emits a ChoicePoint whose later
  // placement (`cand_s > slot_s`) moves `slot` back after `lt:SI` and transfers
  // `(REG_DEAD (reg:DI 8 t0))` from `lt:SI` onto `slot` (`reorg.c:2283-2306`).
  {
    const RtlControlFlowGraph input = make_cfg(/*overwrite_t1_in_span=*/false);
    std::vector<ChoicePoint> choices;
    const RtlControlFlowGraph base =
        InvertFillSimpleDelaySlotsWithChoices(input, o1_prof, /*assignments=*/{}, 0, &choices);
    ASSERT_FALSE(choices.empty()) << base.FormatSummary();
    ASSERT_GE(choices[0].num_alternatives, 2u);

    bool observed_transferred_dead = false;
    for (size_t alt = 0; alt < choices[0].num_alternatives; ++alt) {
      StageAssignments asgn;
      asgn[choices[0].choice_id] = alt;
      const RtlControlFlowGraph cand =
          InvertFillSimpleDelaySlotsWithChoices(input, o1_prof, asgn, 0, /*out_choices=*/nullptr);
      ASSERT_EQ(cand.rpo_blocks.size(), 3u);
      const auto& insns = cand.rpo_blocks[0].instructions;
      int cmp_idx = -1;
      int slot_idx = -1;
      for (size_t i = 0; i < insns.size(); ++i) {
        if (insns[i].find("(lt:SI (reg:SI 9 t1)") != std::string::npos) {
          cmp_idx = static_cast<int>(i);
        }
        if (insns[i].find("(set (reg:SI 10 t2) (plus:SI (reg:SI 9 t1) (const_int 3)))") !=
            std::string::npos) {
          slot_idx = static_cast<int>(i);
        }
      }
      if (cmp_idx >= 0 && slot_idx > cmp_idx) {
        EXPECT_NE(insns[static_cast<size_t>(slot_idx)].find("REG_DEAD (reg:DI 8 t0)"),
                  std::string::npos)
            << cand.FormatSummary();
        EXPECT_EQ(insns[static_cast<size_t>(cmp_idx)].find("REG_DEAD (reg:DI 8 t0)"),
                  std::string::npos)
            << cand.FormatSummary();
        observed_transferred_dead = true;
      }
    }
    EXPECT_TRUE(observed_transferred_dead) << base.FormatSummary();
  }

  // Negative 1 (overwritten in span): when `t1` is redefined before `lt:SI`,
  // `(set t2 (plus t1 3))` stays after the overwrite and does not receive
  // `(REG_DEAD (reg:DI 8 t0))` from an overwritten span.
  {
    const RtlControlFlowGraph input = make_cfg(/*overwrite_t1_in_span=*/true);
    std::vector<ChoicePoint> choices;
    const RtlControlFlowGraph base =
        InvertFillSimpleDelaySlotsWithChoices(input, o1_prof, /*assignments=*/{}, 0, &choices);
    for (const std::string& insn : base.rpo_blocks[0].instructions) {
      if (insn.find("(set (reg:SI 10 t2) (plus:SI (reg:SI 9 t1) (const_int 3)))") !=
          std::string::npos) {
        EXPECT_EQ(insn.find("REG_DEAD (reg:DI 8 t0)"), std::string::npos) << base.FormatSummary();
      }
    }
  }

  // Negative 2 (`-O1 -fno-delayed-branch`): `!RunsDbrSchedule()` skips
  // `SelectSchedAchievableDelaySlotPositions`, emitting zero ChoicePoints.
  {
    const RtlControlFlowGraph input = make_cfg(/*overwrite_t1_in_span=*/false);
    std::vector<ChoicePoint> choices;
    const RtlControlFlowGraph nodbr = InvertFillSimpleDelaySlotsWithChoices(
        input, o1_nodbr_prof, /*assignments=*/{}, 0, &choices);
    EXPECT_TRUE(choices.empty()) << nodbr.FormatSummary();
    ASSERT_EQ(nodbr.rpo_blocks[0].instructions.size(), 4u) << nodbr.FormatSummary();
    EXPECT_NE(nodbr.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:DI 8 t0)"), std::string::npos)
        << nodbr.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     O1CallDelaySlotHoistsBackToStrandedStackInputReloadWhenLegal) {
  // Mirrors `reload1.c:6239` (`emit_reload_insns`) + `reorg.c:2901-2955`:
  // under `-O1` (`!RunsSched2()`), when a call delay-slot insn consumes a
  // caller-saved reg loaded from a note-less stack reload earlier in the block
  // and `reorg` could legally pick it right after that stack reload,
  // `ComputeO1CallDelaySlotUnpackPos` hoists the unpacked delay-slot insn back
  // immediately after the stack reload (positive). When an intervening insn
  // conflicts with the delay slot (reads its destination `$4 a0`), it must NOT
  // hoist across the conflict (negative).
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  auto run_case = [&](const std::string& middle_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))",
                      middle_insn,
                      "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
                      "(symbol_ref:SI (\"callee\"))) (const_int 16))) (clobber (reg:SI 31 ra)) "
                      "] )) (insn (set (reg:SI 4 a0) (plus:SI (reg:SI 8 t0) (const_int 1))))])",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    return InvertFillSimpleDelaySlots(cfg, o1_prof);
  };

  // Positive: independent 2-word `DImode` move `(set (reg:DI 16 s0) (reg:DI 6 a2))`
  // is ineligible for a single-insn MIPS call delay slot (`length == 2`), so
  // `reorg`'s backward scan skips it and picks the call-arg setup at index 1
  // right after its stack reload.
  {
    const RtlControlFlowGraph pos = run_case("(set (reg:DI 16 s0) (reg:DI 6 a2))");
    ASSERT_EQ(pos.rpo_blocks.size(), 1u);
    ASSERT_GE(pos.rpo_blocks[0].instructions.size(), 4u) << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[0].instructions[1].find(
                  "(set (reg:SI 4 a0) (plus:SI (reg:SI 8 t0) (const_int 1)))"),
              std::string::npos)
        << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[0].instructions[2].find("(set (reg:DI 16 s0) (reg:DI 6 a2))"),
              std::string::npos)
        << pos.FormatSummary();
  }

  // Positive 2: callee-saved spill reload (`$16 s0`) also hoists when legal.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))",
                      "(set (reg:DI 18 s2) (reg:DI 6 a2))",
                      "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
                      "(symbol_ref:SI (\"callee\"))) (const_int 16))) (clobber (reg:SI 31 ra)) "
                      "] )) (insn (set (reg:SI 4 a0) (plus:SI (reg:SI 16 s0) (const_int 1))))])",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    const RtlControlFlowGraph pos_cs = InvertFillSimpleDelaySlots(cfg, o1_prof);
    ASSERT_EQ(pos_cs.rpo_blocks.size(), 1u);
    ASSERT_GE(pos_cs.rpo_blocks[0].instructions.size(), 4u) << pos_cs.FormatSummary();
    EXPECT_NE(pos_cs.rpo_blocks[0].instructions[1].find(
                  "(set (reg:SI 4 a0) (plus:SI (reg:SI 16 s0) (const_int 1)))"),
              std::string::npos)
        << pos_cs.FormatSummary();
  }

  // Negative 1: middle 2-word move reads `$4 a0` (`reg:DI 4 a0`, conflicts with
  // slot's def of `$4 a0`), so the unpacked call delay slot stays after it at
  // index 2.
  {
    const RtlControlFlowGraph neg = run_case("(set (reg:DI 16 s0) (reg:DI 4 a0))");
    ASSERT_EQ(neg.rpo_blocks.size(), 1u);
    ASSERT_GE(neg.rpo_blocks[0].instructions.size(), 4u) << neg.FormatSummary();
    EXPECT_NE(neg.rpo_blocks[0].instructions[1].find("(set (reg:DI 16 s0) (reg:DI 4 a0))"),
              std::string::npos)
        << neg.FormatSummary();
    EXPECT_NE(neg.rpo_blocks[0].instructions[2].find(
                  "(set (reg:SI 4 a0) (plus:SI (reg:SI 8 t0) (const_int 1)))"),
              std::string::npos)
        << neg.FormatSummary();
  }

  // Negative 2: middle 2-word move writes `(reg:DI 8 t0)` covering `$9 t1`,
  // blocking hoisting of a slot reading `$9 t1` loaded from `sp+24` earlier.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))",
                      "(set (reg:DI 8 t0) (reg:DI 6 a2))",
                      "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
                      "(symbol_ref:SI (\"callee\"))) (const_int 16))) (clobber (reg:SI 31 ra)) "
                      "] )) (insn (set (reg:SI 4 a0) (plus:SI (reg:SI 9 t1) (const_int 1))))])",
                      "(use (reg/i:SI 2 v0))",
                      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                  },
                  {}),
    };
    const RtlControlFlowGraph neg_wide = InvertFillSimpleDelaySlots(cfg, o1_prof);
    ASSERT_EQ(neg_wide.rpo_blocks.size(), 1u);
    ASSERT_GE(neg_wide.rpo_blocks[0].instructions.size(), 4u) << neg_wide.FormatSummary();
    EXPECT_NE(neg_wide.rpo_blocks[0].instructions[2].find(
                  "(set (reg:SI 4 a0) (plus:SI (reg:SI 9 t1) (const_int 1)))"),
              std::string::npos)
        << neg_wide.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     O1ConditionChainDoesNotHoistSlotKillingLowerCallUsedGprBeforeComparison) {
  // Mirrors `jump.c:1224-1295` + `local-alloc.c:2101-2182`: under `-O1`
  // (`!RunsSched2()`), hoisting a delay-slot insn that kills a lower call-used
  // GPR (`$2 v0`) above a pure comparison defining a higher call-used GPR
  // (`$3 v1`) would free `$2` before `$3`'s birth and violate `local_alloc`
  // allocation order. `FindConditionChainInsertPos` keeps the delay slot after
  // `slt $3` (positive). Under `-O2` (`RunsSched2()`), or when `slt` defines
  // `$2 v0` (`d_reg` not `< def_r`), hoisting above `slt` is allowed (negative).
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto run_case = [&](const CompilationProfile& prof, int cmp_dst_reg,
                      const std::string& cmp_dst_name) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    const std::string cmp_reg = absl::StrCat("(reg:SI ", cmp_dst_reg, " ", cmp_dst_name, ")");
    const std::string killed_reg = (cmp_dst_reg == 2) ? "(reg:SI 3 v1)" : "(reg:SI 2 v0)";
    RtlBasicBlock b0 =
        MakeBlock(0, false,
                  {
                      absl::StrCat("(set ", killed_reg, " (plus:SI (reg:SI 4 a0) (const_int 1)))"),
                      absl::StrCat("(set ", cmp_reg, " (lt:SI (reg:SI 8 t0) (reg:SI 6 a2)))"),
                      absl::StrCat("(sequence [(jump_insn (set (pc) (if_then_else (eq:SI ", cmp_reg,
                                   " (const_int 0)) (label_ref L2) (pc)))) "
                                   "(insn (set (reg:SI 24 t8) (and:SI ",
                                   killed_reg, " (reg:SI 5 a1))))])"),
                  },
                  {2, 1});
    RtlBasicBlock b1 = MakeBlock(1, false,
                                 {
                                     "(set (reg/i:SI 2 v0) (reg:SI 24 t8))",
                                     "(use (reg/i:SI 2 v0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    b1.predecessors = {0};
    RtlBasicBlock b2 = MakeBlock(2, true,
                                 {
                                     "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 24 t8) (const_int 1)))",
                                     "(use (reg/i:SI 2 v0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    b2.predecessors = {0};
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return InvertFillSimpleDelaySlots(cfg, prof);
  };

  auto find_order = [](const RtlBasicBlock& b0) -> std::pair<int, int> {
    int cmp_idx = -1;
    int slot_idx = -1;
    for (size_t i = 0; i < b0.instructions.size(); ++i) {
      if (b0.instructions[i].find("(lt:SI (reg:SI 8 t0)") != std::string::npos) {
        cmp_idx = static_cast<int>(i);
      }
      if (b0.instructions[i].find("(set (reg:SI 24 t8) (and:SI") != std::string::npos) {
        slot_idx = static_cast<int>(i);
      }
    }
    return {cmp_idx, slot_idx};
  };

  // Positive (`-O1`, `slt $3` + slot killing `$2 < 3`): `and $24` stays AFTER `slt $3`.
  {
    const RtlControlFlowGraph pos = run_case(o1_prof, /*cmp_dst_reg=*/3, "v1");
    const auto [cmp_idx, slot_idx] = find_order(pos.rpo_blocks[0]);
    EXPECT_GE(cmp_idx, 0) << pos.FormatSummary();
    EXPECT_GT(slot_idx, cmp_idx) << pos.FormatSummary();
  }
  // Positive 2 (`-O1`, live-in `$4 a0` killed by slot + `slt $8` with `4 < 8`):
  // `local-alloc.c:2103-2182` would pick `$4` for `slt`'s pseudo if freed
  // before `slt`, so `and $24` stays AFTER `slt $8`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock b0 =
        MakeBlock(0, false,
                  {
                      "(set (reg:SI 8 t0) (lt:SI (reg:SI 9 t1) (reg:SI 6 a2)))",
                      "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 8 t0) "
                      "(const_int 0)) (label_ref L2) (pc)))) "
                      "(insn (set (reg:SI 24 t8) (and:SI (reg:SI 4 a0) (reg:SI 5 a1))))])",
                  },
                  {2, 1});
    RtlBasicBlock b1 = MakeBlock(1, false,
                                 {
                                     "(set (reg/i:SI 2 v0) (reg:SI 24 t8))",
                                     "(use (reg/i:SI 2 v0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    b1.predecessors = {0};
    RtlBasicBlock b2 = MakeBlock(2, true,
                                 {
                                     "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 24 t8) (const_int 1)))",
                                     "(use (reg/i:SI 2 v0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    b2.predecessors = {0};
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    const RtlControlFlowGraph pos_livein = InvertFillSimpleDelaySlots(cfg, o1_prof);
    int cmp_idx = -1;
    int slot_idx = -1;
    for (size_t i = 0; i < pos_livein.rpo_blocks[0].instructions.size(); ++i) {
      if (pos_livein.rpo_blocks[0].instructions[i].find("(lt:SI (reg:SI 9 t1)") !=
          std::string::npos) {
        cmp_idx = static_cast<int>(i);
      }
      if (pos_livein.rpo_blocks[0].instructions[i].find("(set (reg:SI 24 t8) (and:SI") !=
          std::string::npos) {
        slot_idx = static_cast<int>(i);
      }
    }
    EXPECT_GE(cmp_idx, 0) << pos_livein.FormatSummary();
    EXPECT_GT(slot_idx, cmp_idx) << pos_livein.FormatSummary();
  }
  // Negative 1 (`-O2`, `RunsSched2() == true`): hoists `and $24` BEFORE `slt $3`.
  {
    const RtlControlFlowGraph neg_o2 = run_case(o2_prof, /*cmp_dst_reg=*/3, "v1");
    const auto [cmp_idx, slot_idx] = find_order(neg_o2.rpo_blocks[0]);
    EXPECT_GE(slot_idx, 0) << neg_o2.FormatSummary();
    EXPECT_LT(slot_idx, cmp_idx) << neg_o2.FormatSummary();
  }
  // Negative 2 (`-O1`, `slt $2` + slot killing `$3 > 2`): hoists `and $24` BEFORE `slt $2`.
  {
    const RtlControlFlowGraph neg_higher = run_case(o1_prof, /*cmp_dst_reg=*/2, "v0");
    const auto [cmp_idx, slot_idx] = find_order(neg_higher.rpo_blocks[0]);
    EXPECT_GE(slot_idx, 0) << neg_higher.FormatSummary();
    EXPECT_LT(slot_idx, cmp_idx) << neg_higher.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     RejectsDelaySlotPlacementExposingCrossJumpableTailBeforeUncondJumpPositiveAndNegative) {
  // Mirrors `jump.c:1969-1980, 2371-2534, 3899-4060` (`find_cross_jump` +
  // `rtx_renumbered_equal_p`): placing an unconditional jump's delay slot
  // immediately before `j L2` when `B1` falls through to `L2` with an equal
  // (modulo commutative operands / RTL flags) trailing instruction is outside
  // `Im(jump2)`. Gate 1b rejects that position and hoists the delay slot above
  // the preceding independent instruction (positives); when `B1`'s tail differs
  // or `B1` does not fall through to `L2`, the delay slot remains immediately
  // ahead of `j L2` (negatives).
  const CompilationProfile mips1_o2{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };

  auto run_case = [&](const std::string& b1_tail, bool b1_falls_through,
                      const std::string& b1_slot_insn =
                          "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1)))",
                      const std::string& b3_consumer =
                          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1)))") {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {4, 5, 6, 7, 29, 31};
    cfg.sideband.basic_block_live_at_start[2] = {4, 5, 6, 7, 29, 31};
    cfg.sideband.basic_block_live_at_start[3] = {8, 9, 34, 29, 31};
    cfg.sideband.basic_block_live_at_start[4] = {4, 5, 6, 7, 29, 31};

    RtlBasicBlock b0 = MakeBlock(
        0, false,
        {
            "(set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) (label_ref L2) (pc)))",
        },
        {2, 1});
    RtlBasicBlock b1 =
        MakeBlock(1, false,
                  {
                      "(set (reg:SI 9 t1) (const_int 305419896))",
                      absl::StrCat("(sequence [(jump_insn (set (pc) (label_ref L3))) (insn ",
                                   b1_slot_insn, ")])"),
                  },
                  {3});
    b1.predecessors = {0};

    std::vector<std::string> b2_insns = {
        "(set (pc) (if_then_else (eq:SI (reg:SI 7 a3) (const_int 0)) (label_ref L4) (pc)))",
        "(set (reg:SI 9 t1) (const_int 3))",
        b1_tail,
    };
    if (!b1_falls_through) {
      b2_insns.push_back("(set (reg/i:SI 2 v0) (reg:SI 8 t0))");
      b2_insns.push_back("(use (reg/i:SI 2 v0))");
      b2_insns.push_back("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    }
    RtlBasicBlock b2 =
        MakeBlock(2, true, std::move(b2_insns),
                  b1_falls_through ? std::vector<size_t>{4, 3} : std::vector<size_t>{4});
    b2.predecessors = {0};

    RtlBasicBlock b3 = MakeBlock(3, true,
                                 {
                                     b3_consumer,
                                     "(use (reg/i:SI 2 v0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {});
    b3.predecessors = b1_falls_through ? std::vector<size_t>{1, 2, 4} : std::vector<size_t>{1, 4};

    // Third predecessor `B4 -> B3` sets `$t0` differently so `B1`'s delay slot
    // cannot be misattributed as target-stolen from `B3`.
    RtlBasicBlock b4 = MakeBlock(4, true,
                                 {
                                     "(set (reg:SI 8 t0) (const_int 1))",
                                     "(set (reg:SI 9 t1) (const_int 2))",
                                     "(set (pc) (label_ref L3))",
                                 },
                                 {3});
    b4.predecessors = {2};

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3), std::move(b4)};
    return InvertFillSimpleDelaySlots(cfg, mips1_o2);
  };

  auto find_b1_positions = [](const RtlBasicBlock& b1,
                              std::string_view slot_needle =
                                  "(set (reg:SI 8 t0) (plus:SI") -> std::pair<int, int> {
    int slot_pos = -1;
    int li_pos = -1;
    for (size_t i = 0; i < b1.instructions.size(); ++i) {
      if (b1.instructions[i].find(slot_needle) != std::string::npos) {
        slot_pos = static_cast<int>(i);
      }
      if (b1.instructions[i].find("(set (reg:SI 9 t1) (const_int 305419896))") !=
          std::string::npos) {
        li_pos = static_cast<int>(i);
      }
    }
    return {slot_pos, li_pos};
  };

  // Positive 1 (exact matching tail): hoists `(set $t0 (plus $a0 $a1))` ahead
  // of `(set $t1 305419896)` so it does not expose a cross-jumpable tail before `j L3`.
  {
    const RtlControlFlowGraph pos =
        run_case("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1)))",
                 /*b1_falls_through=*/true);
    const auto [slot_pos, li_pos] = find_b1_positions(pos.rpo_blocks[1]);
    ASSERT_GE(slot_pos, 0) << pos.FormatSummary();
    ASSERT_GE(li_pos, 0) << pos.FormatSummary();
    EXPECT_LT(slot_pos, li_pos) << pos.FormatSummary();
  }
  // Positive 2 (commutative `plus:SI` + flag-insensitive + subreg-0 matching in
  // `PatternsEqualForCrossJump`): still hoists `(set $t0 (plus $a0 $a1))` ahead of `$t1`.
  {
    const RtlControlFlowGraph pos_comm =
        run_case("(set (subreg:SI (reg/v:DI 8) 0) (plus:SI (reg:SI 5 a1) (reg:SI 4 a0)))",
                 /*b1_falls_through=*/true);
    const auto [slot_pos, li_pos] = find_b1_positions(pos_comm.rpo_blocks[1]);
    ASSERT_GE(slot_pos, 0) << pos_comm.FormatSummary();
    ASSERT_GE(li_pos, 0) << pos_comm.FormatSummary();
    EXPECT_LT(slot_pos, li_pos) << pos_comm.FormatSummary();
  }
  // Positive 3 (`(const_double:SF (cc0) 0 0)` matches itself without failing on
  // `CONST_DOUBLE_MEM`'s `(cc0)` per `jump.c:3906` + `varasm.c:2000-2003, 2065`):
  // hoists `(set $f2 (const_double:SF (cc0) 0 0))` ahead of `$t1`.
  {
    const std::string cd_insn = "(set (reg:SF 34 $f2) (const_double:SF (cc0) 0 0))";
    const RtlControlFlowGraph pos_cd =
        run_case(cd_insn, /*b1_falls_through=*/true, cd_insn,
                 "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 34 $f2) (reg:SF 34 $f2)))");
    const auto [slot_pos, li_pos] = find_b1_positions(pos_cd.rpo_blocks[1], "const_double:SF");
    ASSERT_GE(slot_pos, 0) << pos_cd.FormatSummary();
    ASSERT_GE(li_pos, 0) << pos_cd.FormatSummary();
    EXPECT_LT(slot_pos, li_pos) << pos_cd.FormatSummary();
  }
  // Negative 1 (non-matching tail in fallthrough predecessor `B2`): delay slot
  // remains immediately before `j L3` (after `(set $t1 305419896)`).
  {
    const RtlControlFlowGraph neg_diff =
        run_case("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (reg:SI 7 a3)))",
                 /*b1_falls_through=*/true);
    const auto [slot_pos, li_pos] = find_b1_positions(neg_diff.rpo_blocks[1]);
    ASSERT_GE(slot_pos, 0) << neg_diff.FormatSummary();
    ASSERT_GE(li_pos, 0) << neg_diff.FormatSummary();
    EXPECT_GT(slot_pos, li_pos) << neg_diff.FormatSummary();
  }
  // Negative 2 (`B2` ends with `(return)` and does not fall through to `B3`):
  // delay slot remains immediately before `j L3` (after `(set $t1 305419896)`).
  {
    const RtlControlFlowGraph neg_nofall =
        run_case("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1)))",
                 /*b1_falls_through=*/false);
    const auto [slot_pos, li_pos] = find_b1_positions(neg_nofall.rpo_blocks[1]);
    ASSERT_GE(slot_pos, 0) << neg_nofall.FormatSummary();
    ASSERT_GE(li_pos, 0) << neg_nofall.FormatSummary();
    EXPECT_GT(slot_pos, li_pos) << neg_nofall.FormatSummary();
  }
  // Negative 3 (distinct numeric `(label_ref 3)` vs `(label_ref 4)`): must NOT
  // falsely compare equal, so delay slot remains immediately before `j L3`.
  {
    const RtlControlFlowGraph neg_lref = run_case(
        "(set (reg:SI 8 t0) (lo_sum:SI (reg:SI 4 a0) (label_ref 4)))", /*b1_falls_through=*/true,
        "(set (reg:SI 8 t0) (lo_sum:SI (reg:SI 4 a0) (label_ref 3)))");
    const auto [slot_pos, li_pos] = find_b1_positions(neg_lref.rpo_blocks[1], "lo_sum:SI");
    ASSERT_GE(slot_pos, 0) << neg_lref.FormatSummary();
    ASSERT_GE(li_pos, 0) << neg_lref.FormatSummary();
    EXPECT_GT(slot_pos, li_pos) << neg_lref.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     PreservesDeadMemCombineUseAnchorOnFoldedIdiomsAndUnpackPos) {
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // Positive: `B0` triggers `folded_bare_si_multi_insn == true` via `high` +
  // `lo_sum`, while `B1` has a dead-mem combine `USE` anchor immediately before
  // a filled branch. `InvertFillSimpleDelaySlots` must preserve `(REG_DEAD
  // (mem ...))` on the combine `USE` anchor AND unpack the delay slot AFTER it
  // (not before it).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.basic_block_live_at_start = {{0, {4, 29, 31}}, {1, {4, 29, 31}}, {2, {8, 29, 31}}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 9 t1) (high:SI (symbol_ref:SI (\"g_sym\"))))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (lo_sum:SI (reg:SI 9 t1) (symbol_ref:SI (\"g_sym\"))))");
    b0.AddPatternOnly("(set (mem:SI (reg:SI 9 t1)) (reg:SI 4 a0))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly(
        "(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12)))) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (nil))");
    b1.AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L2) (pc)))) (insn (set (reg:SI 8 t0) (const_int 1)))])");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 8 t0))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    const RtlControlFlowGraph out = InvertFillSimpleDelaySlots(cfg, o2_mips2);
    ASSERT_EQ(out.rpo_blocks.size(), 3u) << out.FormatSummary();
    ASSERT_EQ(out.rpo_blocks[1].instructions.size(), 3u) << out.FormatSummary();
    EXPECT_EQ(out.rpo_blocks[1].instructions[0],
              "(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12)))) "
              "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (nil))")
        << out.FormatSummary();
    EXPECT_NE(out.rpo_blocks[1].instructions[1].find("(set (reg:SI 8 t0) (const_int 1))"),
              std::string::npos)
        << out.FormatSummary();
  }

  // Negative/Contrast: an epilogue `(use (reg/i:SI 2 v0))` before a filled
  // return still has the delay slot unpacked BEFORE the epilogue `USE`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.basic_block_live_at_start = {{0, {4, 29, 31}}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly(
        "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
        "(insn (set (reg:SI 8 t0) (const_int 1)))])");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    const RtlControlFlowGraph out = InvertFillSimpleDelaySlots(cfg, o2_mips2);
    ASSERT_EQ(out.rpo_blocks.size(), 1u) << out.FormatSummary();
    ASSERT_GE(out.rpo_blocks[0].instructions.size(), 4u) << out.FormatSummary();
    EXPECT_NE(out.rpo_blocks[0].instructions[1].find("(set (reg:SI 8 t0) (const_int 1))"),
              std::string::npos)
        << out.FormatSummary();
    EXPECT_NE(out.rpo_blocks[0].instructions[2].find("(use (reg/i:SI 2 v0))"), std::string::npos)
        << out.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsUnitTest,
     FindConditionChainInsertPosHoistsAcrossLiveInResetShiftPositiveAndNegative) {
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto run_case = [&](bool prior_def_slot_dst) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}}, {1, {4, 5, 29, 31}}, {2, {9, 29, 31}}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 9 t1) (reg:SI 4 a0))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    if (prior_def_slot_dst) {
      b1.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 4 a0) (const_int 3)))");
    }
    b1.AddPatternOnly("(set (reg:SI 8 t0) (lshiftrt:SI (reg:SI 5 a1) (const_int 16)))");
    b1.AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 8 t0) (const_int 0)) "
        "(label_ref L2) (pc)))) (insn (set (reg:SI 9 t1) (const_int 0)))])");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 9 t1))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return InvertFillSimpleDelaySlots(cfg, o2_mips2);
  };

  auto find_positions = [](const RtlBasicBlock& blk) -> std::pair<int, int> {
    int slot_pos = -1;
    int shift_pos = -1;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find("(set (reg:SI 9 t1) (const_int 0))") != std::string::npos) {
        slot_pos = static_cast<int>(i);
      }
      if (blk.instructions[i].find("(lshiftrt:SI") != std::string::npos) {
        shift_pos = static_cast<int>(i);
      }
    }
    return {slot_pos, shift_pos};
  };

  // Positive: `b > 0` with prior def of `$t1` hoists `(set $t1 0)` ahead of
  // the condition-chain `lshiftrt:SI` insn.
  {
    const RtlControlFlowGraph pos = run_case(/*prior_def_slot_dst=*/true);
    const auto [slot_pos, shift_pos] = find_positions(pos.rpo_blocks[1]);
    ASSERT_GE(slot_pos, 0) << pos.FormatSummary();
    ASSERT_GE(shift_pos, 0) << pos.FormatSummary();
    EXPECT_LT(slot_pos, shift_pos) << pos.FormatSummary();
  }

  // Negative: without a prior def of `$t1` in `B1`, `(set $t1 0)` is NOT
  // hoisted ahead of the `lshiftrt:SI` insn.
  {
    const RtlControlFlowGraph neg = run_case(/*prior_def_slot_dst=*/false);
    const auto [slot_pos, shift_pos] = find_positions(neg.rpo_blocks[1]);
    ASSERT_GE(slot_pos, 0) << neg.FormatSummary();
    ASSERT_GE(shift_pos, 0) << neg.FormatSummary();
    EXPECT_GT(slot_pos, shift_pos) << neg.FormatSummary();
  }
}

TEST(InvertFillSimpleDelaySlotsTest,
     RefoldDelaySlotSplitAdddi3RestoresDownstreamDiSubregComparePositiveAndNegative) {
  // Mirrors `final.c:1928-1946, 2095-2107` (`alter_subreg`) +
  // `reorg.c:2950-3250` (`fill_simple_delay_slots`): once unfilling a jump
  // delay slot re-folds a split `!gp64` `adddi3` back into `(set (reg:DI 8 t0)
  // (plus:DI ...))`, re-running `RestoreAlterSubregNarrowingOperandsOnCfg`
  // recovers `(subreg:SI (reg:DI 8 t0) 0)` on a downstream `DImode` compare
  // (positive), whereas a competing `SImode` def on another path suppresses
  // wrapping (negative).
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](bool competing_si_def) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 6, 7, 29, 31}},
        {1, {4, 5, 6, 7, 8, 9, 29, 31}},
        {2, {4, 5, 6, 7, 8, 9, 29, 31}},
        {3, {6, 7, 8, 9, 29, 31}},
        {4, {2, 29, 31}},
    };

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {2, 1};
    b0.AddPatternOnly("(set (reg:DI 8 t0) (reg:DI 4 a0))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
    b0.SyncRtlInsnsFromInstructions();

    // B1: delay-slot-split `adddi3` writing `$8:$9` (`t0:t1`).
    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {3};
    b1.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (reg:SI 7 a3)))");
    b1.AddPatternOnly("(set (reg:SI 10 t2) (ltu:SI (reg:SI 9 t1) (reg:SI 7 a3)))");
    b1.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 6 a2)))");
    b1.AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (label_ref L3))) "
        "(insn (set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 10 t2))))])");
    b1.SyncRtlInsnsFromInstructions();

    // B2: optional competing plain `SImode` write to `$8 t0`.
    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.successors = {3};
    if (competing_si_def) {
      b2.AddPatternOnly("(set (reg:SI 8 t0) (const_int 7))");
    } else {
      b2.AddPatternOnly("(set (reg:DI 8 t0) (reg:DI 6 a2))");
    }
    b2.SyncRtlInsnsFromInstructions();

    // B3: downstream compare testing bare `(reg:SI 8 t0)`.
    RtlBasicBlock b3;
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {1, 2};
    b3.successors = {4};
    b3.AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 8 t0) (subreg:SI (reg:DI 6 a2) 0)) "
        "(label_ref L4) (pc)))");
    if (competing_si_def) {
      b3.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 8 t0))");
    } else {
      b3.AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 8 t0))");
    }
    b3.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b4;
    b4.id = 4;
    b4.has_label = true;
    b4.predecessors = {3};
    if (competing_si_def) {
      b4.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 8 t0))");
      b4.AddPatternOnly("(use (reg/i:SI 2 v0))");
    } else {
      b4.AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 8 t0))");
      b4.AddPatternOnly("(use (reg/i:DI 2 v0))");
    }
    b4.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b4.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3), std::move(b4)};
    return InvertFillSimpleDelaySlots(cfg, o2_mips2);
  };

  const RtlControlFlowGraph pos = run_case(/*competing_si_def=*/false);
  ASSERT_GE(pos.rpo_blocks.size(), 4u);
  EXPECT_NE(pos.rpo_blocks[3].instructions[0].find("(subreg:SI (reg:DI 8 t0) 0)"),
            std::string::npos)
      << pos.FormatSummary();

  const RtlControlFlowGraph neg = run_case(/*competing_si_def=*/true);
  ASSERT_GE(neg.rpo_blocks.size(), 4u);
  EXPECT_EQ(neg.rpo_blocks[3].instructions[0].find("(subreg:SI (reg:DI 8 t0) 0)"),
            std::string::npos)
      << neg.FormatSummary();
}

}  // namespace
}  // namespace rom_nom_nom::lifter
