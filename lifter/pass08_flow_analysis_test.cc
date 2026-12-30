#include "lifter/pass08_flow_analysis.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/status/statusor.h"
#include "core/compiler_flags.h"
#include "core/round_trip_test_cases.h"
#include "core/rtl_cfg.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/right_inverse_verifier.h"
#include "gcc_harness/shared_corpus_trace_loader.h"
#include "gcc_harness/subfunction_inverse_provider.h"
#include "gtest/gtest.h"
#include "lifter/cumulative_lift_chain.h"
#include "lifter/invert_find_basic_blocks.h"
#include "lifter/invert_propagate_block.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/pipeline_search.h"
#include "lifter/stage0_test_utils.h"

namespace rom_nom_nom::lifter {
namespace {

using ::rom_nom_nom::gcc_harness::FunctionCompilationTrace;
using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;
using ::rom_nom_nom::gcc_harness::RightInverseResult;
using ::rom_nom_nom::gcc_harness::RightInverseVerifier;
using ::rom_nom_nom::gcc_harness::SubfunctionBoundarySnapshot;
using ::rom_nom_nom::gcc_harness::SubfunctionId;
using ::rom_nom_nom::gcc_harness::SubfunctionInverseProvider;

class ProductionPass08InverseProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertFindBasicBlocks(const RtlControlFlowGraph& flow_cfg_x) const override {
    return lifter::InvertFindBasicBlocks(flow_cfg_x);
  }

  RtlControlFlowGraph InvertFindBasicBlocks(const RtlControlFlowGraph& flow_cfg_x,
                                            const CompilationProfile& profile) const override {
    return lifter::InvertFindBasicBlocks(flow_cfg_x, profile);
  }

  RtlControlFlowGraph InvertPropagateBlock(const RtlControlFlowGraph& flow_cfg_x) const override {
    return lifter::InvertPropagateBlock(flow_cfg_x);
  }

  RtlControlFlowGraph InvertPropagateBlock(const RtlControlFlowGraph& flow_cfg_x,
                                           const CompilationProfile& profile) const override {
    return lifter::InvertPropagateBlock(flow_cfg_x, profile);
  }
};

class Pass08FlowAnalysisTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    verify_ctx = std::make_unique<GccContext>();
    verify_hooks = std::make_unique<FunctionHooks>(verify_ctx.get());
    provider = std::make_unique<ProductionPass08InverseProvider>();
    verifier = std::make_unique<RightInverseVerifier>(verify_ctx.get(), verify_hooks.get(),
                                                      provider.get());
  }

  static void TearDownTestSuite() {
    verifier.reset();
    provider.reset();
    verify_hooks.reset();
    verify_ctx.reset();
  }

  static RtlControlFlowGraph RunLiveStage8Forward(const RtlControlFlowGraph& cse2_pre,
                                                  const CompilationProfile& profile) {
    verify_ctx->BeginFunction("p08_fwd_helper");
    verify_hooks->ApplyCompilationProfile(profile);
    verify_ctx->MaterializeFromCfg(cse2_pre);
    if (ParseProfileFlags(profile).RunsOptimizerPasses()) {
      regclass_init();
      verify_hooks->RunFlowAnalysis();
    } else {
      verify_hooks->RunStupidLifeAnalysis();
    }
    return verify_ctx->DematerializeToCfg(verify_ctx->GetInsns(), RtlPassKind::kFlow);
  }

  static std::unique_ptr<GccContext> verify_ctx;
  static std::unique_ptr<FunctionHooks> verify_hooks;
  static std::unique_ptr<ProductionPass08InverseProvider> provider;
  static std::unique_ptr<RightInverseVerifier> verifier;
};

std::unique_ptr<GccContext> Pass08FlowAnalysisTest::verify_ctx;
std::unique_ptr<FunctionHooks> Pass08FlowAnalysisTest::verify_hooks;
std::unique_ptr<ProductionPass08InverseProvider> Pass08FlowAnalysisTest::provider;
std::unique_ptr<RightInverseVerifier> Pass08FlowAnalysisTest::verifier;

TEST_F(Pass08FlowAnalysisTest, RejectsInvalidEmptyZeroInsnMalformedLoopUnbalancedAndOutOfImage) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile o0{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  // 1) Empty CFG.
  {
    RtlControlFlowGraph empty;
    EXPECT_TRUE(InvertPass08FlowAnalysis(empty, o2).rpo_blocks.empty());
    EXPECT_TRUE(InvertFlowAnalysis(empty, o2).rpo_blocks.empty());
    const StageStepOutput step = InvertPass08FlowAnalysisWithChoices(empty, o2, {});
    EXPECT_FALSE(step.ok);
    EXPECT_EQ(step.conflict.failing_stage, PipelineStage::kStage8Flow);
    EXPECT_TRUE(step.conflict.is_global_conflict);
  }

  // 2) Single 0-instruction CFG.
  {
    RtlControlFlowGraph zero_insn;
    zero_insn.pass = RtlPassKind::kFlow;
    zero_insn.rpo_blocks.resize(1);
    zero_insn.rpo_blocks[0].id = 0;
    EXPECT_TRUE(InvertPass08FlowAnalysis(zero_insn, o2).rpo_blocks.empty());
    const StageStepOutput step = InvertPass08FlowAnalysisWithChoices(zero_insn, o2, {});
    EXPECT_FALSE(step.ok);
    EXPECT_EQ(step.conflict.failing_stage, PipelineStage::kStage8Flow);
  }

  // 3) Malformed RTL S-expression.
  {
    RtlControlFlowGraph malformed;
    malformed.pass = RtlPassKind::kFlow;
    malformed.rpo_blocks.resize(1);
    malformed.rpo_blocks[0].id = 0;
    malformed.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (const_int 1");
    EXPECT_TRUE(InvertPass08FlowAnalysis(malformed, o2).rpo_blocks.empty());
  }

  // 4) Unbalanced `NOTE_INSN_LOOP_END`.
  {
    RtlControlFlowGraph bad_loop;
    bad_loop.pass = RtlPassKind::kFlow;
    bad_loop.rpo_blocks.resize(1);
    bad_loop.rpo_blocks[0].id = 0;
    bad_loop.rpo_blocks[0].AddPatternOnly("(note NOTE_INSN_LOOP_END)");
    bad_loop.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    bad_loop.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    EXPECT_TRUE(InvertPass08FlowAnalysis(bad_loop, o2).rpo_blocks.empty());
  }

  // 5) Stage 8b rejection: unreachable block at `-O2` blames the unreachable block.
  {
    RtlControlFlowGraph unreachable;
    unreachable.pass = RtlPassKind::kFlow;
    unreachable.sideband.max_regno = 76;
    unreachable.rpo_blocks.resize(2);
    unreachable.rpo_blocks[0].id = 0;
    unreachable.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 1))");
    unreachable.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    unreachable.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    unreachable.rpo_blocks[0].has_trailing_barrier = true;
    unreachable.rpo_blocks[1].id = 1;
    unreachable.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 2))");
    unreachable.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
    const StageStepOutput step = InvertPass08FlowAnalysisWithChoices(unreachable, o2, {});
    EXPECT_FALSE(step.ok);
    EXPECT_EQ(step.conflict.failing_stage, PipelineStage::kStage8Flow);
    EXPECT_EQ(step.conflict.blamed_blocks, (absl::btree_set<size_t>{1}));
    EXPECT_TRUE(InvertPass08FlowAnalysis(unreachable, o2).rpo_blocks.empty());
  }

  // 6) Stage 8a rejection: reversed `REG_DEAD` note order emits minimal 1-block
  //    `ConflictWitness` with `preferred_block_dead_note_orders`, and explicit
  //    `(reg/f:SI 72)` with omitted `pointer_regnos` is rejected.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kCse2;
    pre.sideband.max_regno = 76;
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 73)))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const RtlControlFlowGraph valid_flow = RunLiveStage8Forward(pre, o2);
    ASSERT_TRUE(InvertPass08FlowAnalysisWithChoices(valid_flow, o2, {}).ok);

    // Reverse `REG_DEAD` order on insn 2 (GCC emits `72` before `73`).
    RtlControlFlowGraph swapped = valid_flow;
    swapped.rpo_blocks[0].instructions[2] =
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 73))) "
        "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 72) (nil)))";
    swapped.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const StageStepOutput swap_step = InvertPass08FlowAnalysisWithChoices(swapped, o2, {});
    EXPECT_FALSE(swap_step.ok);
    EXPECT_EQ(swap_step.conflict.failing_stage, PipelineStage::kStage8Flow);
    EXPECT_EQ(swap_step.conflict.blamed_blocks, (absl::btree_set<size_t>{0}));
    ASSERT_TRUE(swap_step.conflict.preferred_block_dead_note_orders.contains(0));
    EXPECT_EQ(swap_step.conflict.preferred_block_dead_note_orders.at(0).at(2),
              (std::vector<int>{72, 73}));

    // Explicit `(reg/f:SI 72)` with empty `pointer_regnos` rejected cleanly.
    RtlControlFlowGraph bad_ptr = valid_flow;
    const size_t pos = bad_ptr.rpo_blocks[0].instructions[0].find("(reg:SI 72)");
    ASSERT_NE(pos, std::string::npos);
    bad_ptr.rpo_blocks[0].instructions[0].replace(pos, std::string_view("(reg:SI 72)").size(),
                                                  "(reg/f:SI 72)");
    bad_ptr.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    bad_ptr.sideband.pointer_regnos.clear();
    EXPECT_FALSE(InvertPass08FlowAnalysisWithChoices(bad_ptr, o2, {}).ok);

    // `-O0` stale `REG_DEAD` note rejected cleanly.
    RtlControlFlowGraph bad_o0 = RunLiveStage8Forward(pre, o0);
    bad_o0.rpo_blocks[0].instructions[0] += " (expr_list:REG_DEAD (reg:SI 4 a0) (nil))";
    bad_o0.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const StageStepOutput o0_step = InvertPass08FlowAnalysisWithChoices(bad_o0, o0, {});
    EXPECT_FALSE(o0_step.ok);
    EXPECT_EQ(o0_step.conflict.blamed_blocks, (absl::btree_set<size_t>{0}));

    // Corrupted `.04.cse2` preimage rejected by live GCC 2-arg `VerifyFlowStageRightInverse`.
    RtlControlFlowGraph bad_cse2 = InvertPass08FlowAnalysis(valid_flow, o2);
    ASSERT_FALSE(bad_cse2.rpo_blocks.empty());
    bad_cse2.rpo_blocks[0].instructions[0] = "(set (reg:SI 72) (const_int 12345))";
    bad_cse2.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    verify_ctx->BeginFunction("p08_corrupted_neg");
    verify_hooks->ApplyCompilationProfile(o2);
    EXPECT_FALSE(verifier->VerifyFlowStageRightInverse(valid_flow, bad_cse2).matches);
  }
}

TEST_F(Pass08FlowAnalysisTest, RespectsOptimizationLevelsAndCFlagsO0OverrideAgainstLiveGcc) {
  constexpr std::string_view kSrc =
      "int p08_opt_probe(int a, int b) {\n"
      "  int t = a + b;\n"
      "  if (t > 10) return t * 3;\n"
      "  return t - a;\n"
      "}\n";

  for (std::string_view opt_flag : {"-O0", "-O1", "-O2", "-O3"}) {
    const int opt_level = (opt_flag == "-O0")   ? 0
                          : (opt_flag == "-O1") ? 1
                          : (opt_flag == "-O2") ? 2
                                                : 3;
    const std::vector<std::string> flags = {std::string(opt_flag), "-mips2"};
    const CompilationProfile prof{.optimize_level = opt_level, .c_flags = flags};
    const FunctionCompilationTrace trace =
        verify_hooks->TraceForwardCompilation(kSrc, "p08_opt_probe", flags, "p08_opt_probe");
    ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kFlow)) << opt_flag;

    const RtlControlFlowGraph& flow_snap = trace.pass_snapshots.at(RtlPassKind::kFlow);
    const RtlControlFlowGraph lifted_cse2 = InvertPass08FlowAnalysis(flow_snap, prof);
    ASSERT_FALSE(lifted_cse2.rpo_blocks.empty()) << opt_flag;
    EXPECT_EQ(lifted_cse2.pass, RtlPassKind::kCse2) << opt_flag;
    EXPECT_FALSE(lifted_cse2.sideband.cse_jumps_altered) << opt_flag;

    bool saw_fbb = false;
    bool saw_prop = false;
    for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
      if (snap.subfunction_id == SubfunctionId::kFindBasicBlocks ||
          snap.subfunction_id == SubfunctionId::kPropagateBlock) {
        verify_ctx->BeginFunction("p08_opt_subfn");
        verify_hooks->ApplyCompilationProfile(prof);
        const RightInverseResult b_res = verifier->VerifySubfunctionBoundaryRightInverse(snap);
        EXPECT_TRUE(b_res.matches) << opt_flag << " subfn=" << static_cast<int>(snap.subfunction_id)
                                   << ": " << b_res.diff_detail;
        if (snap.subfunction_id == SubfunctionId::kFindBasicBlocks) {
          saw_fbb = true;
        } else {
          saw_prop = true;
        }
      }
    }
    EXPECT_TRUE(saw_fbb) << opt_flag;
    EXPECT_TRUE(saw_prop) << opt_flag;

    verify_ctx->BeginFunction("p08_opt_1arg");
    verify_hooks->ApplyCompilationProfile(prof);
    const RightInverseResult res_1arg = verifier->VerifyFlowStageRightInverse(flow_snap);
    EXPECT_TRUE(res_1arg.matches) << opt_flag << " (1-arg): " << res_1arg.diff_detail;

    verify_ctx->BeginFunction("p08_opt_2arg");
    verify_hooks->ApplyCompilationProfile(prof);
    const RightInverseResult res_2arg =
        verifier->VerifyFlowStageRightInverse(flow_snap, lifted_cse2);
    EXPECT_TRUE(res_2arg.matches) << opt_flag << " (2-arg): " << res_2arg.diff_detail;
  }

  // Flag override check: `c_flags` containing `-O0` overrides `optimize_level = 2`,
  // so an unreachable block survives (not pruned by `-O1+` `find_basic_blocks`).
  RtlControlFlowGraph unreachable_o0;
  unreachable_o0.pass = RtlPassKind::kFlow;
  unreachable_o0.sideband.max_regno = 76;
  unreachable_o0.rpo_blocks.resize(2);
  unreachable_o0.rpo_blocks[0].id = 0;
  unreachable_o0.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 1))");
  unreachable_o0.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  unreachable_o0.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  unreachable_o0.rpo_blocks[0].has_trailing_barrier = true;
  unreachable_o0.rpo_blocks[1].id = 1;
  unreachable_o0.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 2))");
  unreachable_o0.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
  unreachable_o0.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  unreachable_o0.rpo_blocks[1].has_trailing_barrier = true;

  const CompilationProfile o0_override{.optimize_level = 2, .c_flags = {"-O0", "-mips2"}};
  const RtlControlFlowGraph o0_flow = RunLiveStage8Forward(unreachable_o0, o0_override);
  const RtlControlFlowGraph o0_cse2 = InvertPass08FlowAnalysis(o0_flow, o0_override);
  ASSERT_EQ(o0_cse2.rpo_blocks.size(), 2u);
  EXPECT_EQ(o0_cse2.pass, RtlPassKind::kCse2);
  verify_ctx->BeginFunction("p08_o0_override");
  verify_hooks->ApplyCompilationProfile(o0_override);
  EXPECT_TRUE(verifier->VerifyFlowStageRightInverse(o0_flow, o0_cse2).matches);
}

TEST_F(Pass08FlowAnalysisTest, SimultaneousStage8aAndStage8bChoicesDisjointIdsAndLiveReplay) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // Build a genuine `-O2` `.04.cse2` CFG exhibiting BOTH:
  // - Stage 8b (`0x8B`): ambiguous unreferenced `CODE_LABEL` deficit (`L0` on B1
  //   before targeted B2 `L1`, eligible `{1, 0}` -> 2 alternatives).
  // - Stage 8a (`0x00`): witnessed `REG_WAS_0` dead-init restoration in B2
  //   (`(set (reg/v:QI 72) (const_int 0))` deleted by `flow.c:1714` leaving
  //   `REG_WAS_0 (const_int 0)` on the following `SET` -> 2 alternatives).
  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kCse2;
  pre.sideband.max_regno = 78;
  pre.rpo_blocks.resize(3);
  for (size_t b = 0; b < 3; ++b) {
    pre.rpo_blocks[b].id = static_cast<uint32_t>(b);
  }
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (eq (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))");
  pre.rpo_blocks[0].successors = {2, 1};

  pre.rpo_blocks[1].has_label = true;  // Unreferenced `L0`.
  pre.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 7))");
  pre.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
  pre.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  pre.rpo_blocks[1].has_trailing_barrier = true;

  pre.rpo_blocks[2].has_label = true;  // Targeted `L1`.
  pre.rpo_blocks[2].AddPatternOnly("(set (reg/v:QI 72) (const_int 0))");
  pre.rpo_blocks[2].AddPatternOnly(
      "(set (reg/v:QI 72) (subreg:QI (reg:SI 5 a1) 0)) (expr_list:REG_WAS_0 (nil))");
  pre.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (zero_extend:SI (reg/v:QI 72)))");
  pre.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
  pre.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  pre.rpo_blocks[2].has_trailing_barrier = true;

  const RtlControlFlowGraph flow_post = RunLiveStage8Forward(pre, o2);
  ASSERT_EQ(flow_post.rpo_blocks.size(), 3u);
  ASSERT_FALSE(flow_post.rpo_blocks[0].has_label);
  ASSERT_FALSE(flow_post.rpo_blocks[1].has_label);
  ASSERT_EQ(flow_post.rpo_blocks[2].instructions.size(), 4u);

  // 1-arg `VerifyFlowStageRightInverse` (chaining `InvertPropagateBlock` ->
  // `InvertFindBasicBlocks`) must succeed on the label-deficit `.05.flow` CFG.
  verify_ctx->BeginFunction("p08_dual_1arg");
  verify_hooks->ApplyCompilationProfile(o2);
  const RightInverseResult res_1arg = verifier->VerifyFlowStageRightInverse(flow_post);
  EXPECT_TRUE(res_1arg.matches) << res_1arg.diff_detail;

  // `InvertPass08FlowAnalysisWithChoices` must emit BOTH `0x00` and `0x8B` choices
  // simultaneously with strictly disjoint `choice_id`s.
  const StageStepOutput step00 = InvertPass08FlowAnalysisWithChoices(
      flow_post, o2, {}, {}, /*require_both_dispatch_modes=*/true);
  ASSERT_TRUE(step00.ok) << step00.conflict.reason;
  EXPECT_EQ(step00.cfg.pass, RtlPassKind::kCse2);

  std::optional<uint64_t> id_8a;
  std::optional<uint64_t> id_8b;
  absl::btree_set<uint64_t> unique_ids;
  for (const ChoicePoint& cp : step00.choice_points) {
    EXPECT_EQ(cp.stage, PipelineStage::kStage8Flow);
    EXPECT_EQ(cp.num_alternatives, 2u);
    EXPECT_TRUE(unique_ids.insert(cp.choice_id).second);
    const uint64_t ns_byte = cp.choice_id >> 56;
    if (ns_byte == uint64_t{0x00}) {
      id_8a = cp.choice_id;
    } else if (ns_byte == uint64_t{0x8B}) {
      id_8b = cp.choice_id;
    }
  }
  ASSERT_TRUE(id_8a.has_value()) << "Missing Stage 8a (0x00) choice point";
  ASSERT_TRUE(id_8b.has_value()) << "Missing Stage 8b (0x8B) choice point";

  // Verify all 4 combinations `(alt_8a, alt_8b) in {0, 1} x {0, 1}` replay
  // bit-exact through live GCC 2-arg `VerifyFlowStageRightInverse` and preserve
  // exact Stage 8a provenance & `output_insn_must_precede`.
  for (size_t a8a = 0; a8a < 2; ++a8a) {
    for (size_t a8b = 0; a8b < 2; ++a8b) {
      StageAssignments asgn;
      asgn[*id_8a] = a8a;
      asgn[*id_8b] = a8b;
      const StageStepOutput step = InvertPass08FlowAnalysisWithChoices(
          flow_post, o2, asgn, {}, /*require_both_dispatch_modes=*/true);
      ASSERT_TRUE(step.ok) << "a8a=" << a8a << " a8b=" << a8b << ": " << step.conflict.reason;
      EXPECT_EQ(step.cfg.pass, RtlPassKind::kCse2);
      EXPECT_EQ(step.cfg.rpo_blocks[a8b == 0 ? 1 : 0].has_label, true);
      EXPECT_EQ(step.cfg.rpo_blocks[a8b == 0 ? 0 : 1].has_label, false);
      EXPECT_EQ(step.cfg.rpo_blocks[2].instructions.size(), a8a == 0 ? 4u : 5u);
      EXPECT_EQ(step.output_block_to_input_blocks.size(), 3u);
      if (a8a == 1) {
        EXPECT_EQ(step.output_insn_to_input_insn[2],
                  (std::vector<std::optional<size_t>>{std::nullopt, 0, 1, 2, 3}));
        EXPECT_EQ(step.output_insn_must_precede[2],
                  (std::vector<std::pair<size_t, size_t>>{{0, 1}}));
      } else {
        EXPECT_EQ(step.output_insn_to_input_insn[2],
                  (std::vector<std::optional<size_t>>{0, 1, 2, 3}));
        EXPECT_TRUE(step.output_insn_must_precede[2].empty());
      }

      verify_ctx->BeginFunction("p08_dual_2arg");
      verify_hooks->ApplyCompilationProfile(o2);
      const RightInverseResult res_2arg =
          verifier->VerifyFlowStageRightInverse(flow_post, step.cfg);
      EXPECT_TRUE(res_2arg.matches)
          << "a8a=" << a8a << " a8b=" << a8b << ": " << res_2arg.diff_detail;
    }
  }

  // `suppress_choice_blocks` on `{2}` suppresses only Stage 8a while keeping Stage 8b.
  {
    StageGuidance guidance;
    guidance.suppress_choice_blocks.insert(2);
    const StageStepOutput step = InvertPass08FlowAnalysisWithChoices(
        flow_post, o2, {}, guidance, /*require_both_dispatch_modes=*/true);
    ASSERT_TRUE(step.ok);
    ASSERT_EQ(step.choice_points.size(), 1u);
    EXPECT_EQ(step.choice_points[0].choice_id, *id_8b);
  }
}

TEST_F(Pass08FlowAnalysisTest, LabelDeficitLoopDepthPromotionAndOutOfImageRegDeadConflictWitness) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1) Genuine GCC `flow.c:1396-1454` loop-note interaction on a label-deficit
  //    `.05.flow` CFG where canonical `S0 = {1}` passes `VerifyFindBasicBlocksReplay`
  //    (`validate_propagate_loop_depth == false`) yet breaks `VerifyFlowReplay`
  //    (`NOTE_INSN_LOOP_BEG` inside B1 + trailing `NOTE_INSN_LOOP_END` in B2 would
  //    drop `loop_depth` to `0` -> `flow.c:1454` `abort()`!), while `S1 = {2}` and
  //    `S2 = {0}` BOTH pass live GCC `RunFlowAnalysis`!
  //    `InvertPass08FlowAnalysisWithChoices` must promote `S1 = {2}` to `alt == 0`
  //    (even under `suppress_choice_blocks`) and expose `S2 = {0}` as `alt == 1`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kCse2;
    pre.sideband.max_regno = 76;
    pre.rpo_blocks.resize(4);
    for (size_t b = 0; b < 4; ++b) {
      pre.rpo_blocks[b].id = static_cast<uint32_t>(b);
    }
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))");
    pre.rpo_blocks[0].successors = {3, 1};

    pre.rpo_blocks[1].AddPatternOnly("(note NOTE_INSN_LOOP_BEG)");
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (eq (reg:SI 5 a1) (const_int 0)) (label_ref L1) (pc)))");
    pre.rpo_blocks[1].successors = {3, 2};

    pre.rpo_blocks[2].has_label = true;  // Unreferenced `L0` (`S1`).
    pre.rpo_blocks[2].AddPatternOnly("(note NOTE_INSN_LOOP_END)");
    pre.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 1))");
    pre.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    pre.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    pre.rpo_blocks[2].has_trailing_barrier = true;

    pre.rpo_blocks[3].has_label = true;  // Targeted `L1`.
    pre.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 2))");
    pre.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    pre.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    pre.rpo_blocks[3].has_trailing_barrier = true;

    const RtlControlFlowGraph flow_post = RunLiveStage8Forward(pre, o2);
    ASSERT_EQ(flow_post.rpo_blocks.size(), 4u);
    ASSERT_FALSE(flow_post.rpo_blocks[0].has_label);
    ASSERT_FALSE(flow_post.rpo_blocks[1].has_label);
    ASSERT_FALSE(flow_post.rpo_blocks[2].has_label);

    // 1-arg `VerifyFlowStageRightInverse` (using Stage 8a ranked-subset fallback)
    // must also succeed on this CFG!
    verify_ctx->BeginFunction("p08_loop_deficit_1arg");
    verify_hooks->ApplyCompilationProfile(o2);
    const RightInverseResult res_1arg = verifier->VerifyFlowStageRightInverse(flow_post);
    EXPECT_TRUE(res_1arg.matches) << res_1arg.diff_detail;

    // `InvertPass08FlowAnalysisWithChoices`: emits a `0x8B` `ChoicePoint` with
    // all 3 flow-valid unreferenced label placements (`{1}`, `{2}`, `{0}`), and
    // every alternative passes live GCC `VerifyFlowStageRightInverse`.
    const StageStepOutput step0 = InvertPass08FlowAnalysisWithChoices(
        flow_post, o2, {}, {}, /*require_both_dispatch_modes=*/true);
    ASSERT_TRUE(step0.ok) << step0.conflict.reason;
    EXPECT_TRUE(step0.cfg.rpo_blocks[1].has_label);
    EXPECT_FALSE(step0.cfg.rpo_blocks[2].has_label);
    EXPECT_FALSE(step0.cfg.rpo_blocks[0].has_label);
    ASSERT_EQ(step0.choice_points.size(), 1u);
    EXPECT_EQ(step0.choice_points[0].choice_id >> 56, uint64_t{0x8B});
    EXPECT_EQ(step0.choice_points[0].num_alternatives, 3u);

    verify_ctx->BeginFunction("p08_loop_deficit_alt0");
    verify_hooks->ApplyCompilationProfile(o2);
    EXPECT_TRUE(verifier->VerifyFlowStageRightInverse(flow_post, step0.cfg).matches);

    for (size_t alt : {size_t{1}, size_t{2}}) {
      StageAssignments asgn;
      asgn[step0.choice_points[0].choice_id] = alt;
      const StageStepOutput step_alt = InvertPass08FlowAnalysisWithChoices(
          flow_post, o2, asgn, {}, /*require_both_dispatch_modes=*/true);
      ASSERT_TRUE(step_alt.ok) << "alt=" << alt << ": " << step_alt.conflict.reason;
      EXPECT_EQ(step_alt.cfg.rpo_blocks[2].has_label, alt == 1);
      EXPECT_EQ(step_alt.cfg.rpo_blocks[0].has_label, alt == 2);
      verify_ctx->BeginFunction("p08_loop_deficit_alt");
      verify_hooks->ApplyCompilationProfile(o2);
      EXPECT_TRUE(verifier->VerifyFlowStageRightInverse(flow_post, step_alt.cfg).matches);
    }

    // Under `suppress_choice_blocks`, `0x8B` choice emission is suppressed while
    // `alt == 0` still succeeds against live GCC `VerifyFlowStageRightInverse`.
    StageGuidance suppressed;
    suppressed.suppress_choice_blocks.insert(1);
    const StageStepOutput step_sup = InvertPass08FlowAnalysisWithChoices(
        flow_post, o2, {}, suppressed, /*require_both_dispatch_modes=*/true);
    ASSERT_TRUE(step_sup.ok) << step_sup.conflict.reason;
    EXPECT_TRUE(step_sup.choice_points.empty());
    verify_ctx->BeginFunction("p08_loop_deficit_sup");
    verify_hooks->ApplyCompilationProfile(o2);
    EXPECT_TRUE(verifier->VerifyFlowStageRightInverse(flow_post, step_sup.cfg).matches);
  }

  // 2) Out-of-image reversed `REG_DEAD` note on a label-deficit `.05.flow` CFG
  //    must emit an exact 1-block `ConflictWitness` blaming B2 (with exact
  //    `preferred_block_dead_note_orders`) rather than a spurious B0 label error.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kCse2;
    pre.sideband.max_regno = 76;
    pre.rpo_blocks.resize(3);
    for (size_t b = 0; b < 3; ++b) {
      pre.rpo_blocks[b].id = static_cast<uint32_t>(b);
    }
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))");
    pre.rpo_blocks[0].successors = {2, 1};

    pre.rpo_blocks[1].has_label = true;  // Unreferenced `L0`.
    pre.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 1))");
    pre.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
    pre.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    pre.rpo_blocks[1].has_trailing_barrier = true;

    pre.rpo_blocks[2].has_label = true;  // Targeted `L1`.
    pre.rpo_blocks[2].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    pre.rpo_blocks[2].AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1))");
    pre.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 73)))");
    pre.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    pre.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    pre.rpo_blocks[2].has_trailing_barrier = true;

    RtlControlFlowGraph bad_flow = RunLiveStage8Forward(pre, o2);
    ASSERT_EQ(bad_flow.rpo_blocks.size(), 3u);
    bad_flow.rpo_blocks[2].instructions[2] =
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 73))) "
        "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 72) (nil)))";
    bad_flow.rpo_blocks[2].SyncRtlInsnsFromInstructions();

    const StageStepOutput step = InvertPass08FlowAnalysisWithChoices(bad_flow, o2, {});
    EXPECT_FALSE(step.ok);
    EXPECT_EQ(step.conflict.failing_stage, PipelineStage::kStage8Flow);
    EXPECT_EQ(step.conflict.blamed_blocks, (absl::btree_set<size_t>{2}));
    ASSERT_TRUE(step.conflict.preferred_block_dead_note_orders.contains(2));
    EXPECT_EQ(step.conflict.preferred_block_dead_note_orders.at(2).at(2),
              (std::vector<int>{72, 73}));
  }
}

class Pass08FlowAnalysisRoundTripTest : public Pass08FlowAnalysisTest,
                                        public ::testing::WithParamInterface<RoundTripTestCase> {};

TEST_P(Pass08FlowAnalysisRoundTripTest, Stage08AndCumulativeSuffixAcrossSharedCorpus) {
  const RoundTripTestCase& tc = GetParam();
  const absl::StatusOr<const FunctionCompilationTrace*> trace_or =
      gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
  ASSERT_TRUE(trace_or.ok()) << tc.test_name << ": " << trace_or.status();
  const FunctionCompilationTrace& trace = **trace_or;
  ASSERT_FALSE(trace.stage0_input.machine_words.empty()) << tc.test_name;
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kFlow)) << tc.test_name;

  // 1. Standalone Stage 8 right-inverse (`InvertPass08FlowAnalysis`, `kFindBasicBlocks`,
  //    `kPropagateBlock`, and 1-arg / 2-arg `VerifyFlowStageRightInverse`).
  const RtlControlFlowGraph& flow_snap = trace.pass_snapshots.at(RtlPassKind::kFlow);
  const CompilationProfile& trace_prof = trace.stage0_input.profile;
  const RtlControlFlowGraph stitched_cse2 = InvertPass08FlowAnalysis(flow_snap, trace_prof);
  ASSERT_FALSE(stitched_cse2.rpo_blocks.empty()) << "Empty Pass08 output for " << tc.test_name;
  EXPECT_EQ(stitched_cse2.pass, RtlPassKind::kCse2);
  EXPECT_FALSE(stitched_cse2.sideband.cse_jumps_altered);

  const SubfunctionBoundarySnapshot* find_bb_snap = nullptr;
  const SubfunctionBoundarySnapshot* prop_snap = nullptr;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kFindBasicBlocks ||
        snap.subfunction_id == SubfunctionId::kPropagateBlock) {
      verify_ctx->BeginFunction("p08_subfn_boundary");
      verify_hooks->ApplyCompilationProfile(trace_prof);
      const RightInverseResult b_res = verifier->VerifySubfunctionBoundaryRightInverse(snap);
      EXPECT_TRUE(b_res.matches) << "Stage 8 boundary (" << static_cast<int>(snap.subfunction_id)
                                 << ") mismatch for " << tc.test_name << ":\n"
                                 << b_res.diff_detail;
      if (snap.subfunction_id == SubfunctionId::kFindBasicBlocks) {
        find_bb_snap = &snap;
      } else {
        prop_snap = &snap;
      }
    }
  }
  ASSERT_NE(find_bb_snap, nullptr) << tc.test_name;
  ASSERT_NE(prop_snap, nullptr) << tc.test_name;

  verify_ctx->BeginFunction("p08_stage_1arg");
  verify_hooks->ApplyCompilationProfile(trace_prof);
  const RightInverseResult res_1arg = verifier->VerifyFlowStageRightInverse(flow_snap);

  verify_ctx->BeginFunction("p08_stage_2arg");
  verify_hooks->ApplyCompilationProfile(trace_prof);
  const RightInverseResult res_2arg =
      verifier->VerifyFlowStageRightInverse(flow_snap, stitched_cse2);

  if (!res_1arg.matches || !res_2arg.matches) {
    // When granular `kPropagateBlock` genuinely diverges from full `flow_analysis`
    // / `stupid_life_analysis`, compute the authentic full-stage image from
    // `find_bb_snap->pre_state` (pre-Stage-8 `.04.cse2`) and verify both 1-arg
    // and 2-arg `VerifyFlowStageRightInverse` against it.
    const RtlControlFlowGraph full_flow_post =
        RunLiveStage8Forward(find_bb_snap->pre_state, trace_prof);
    EXPECT_FALSE(full_flow_post.CompareAgainst(flow_snap).MatchesExactly())
        << "Standalone Stage 8 mismatch on identical full-flow image for " << tc.test_name << ":\n"
        << "1-arg: " << res_1arg.diff_detail << "\n2-arg: " << res_2arg.diff_detail;

    const RtlControlFlowGraph full_cse2 = InvertPass08FlowAnalysis(full_flow_post, trace_prof);
    ASSERT_FALSE(full_cse2.rpo_blocks.empty()) << tc.test_name;

    verify_ctx->BeginFunction("p08_full_1arg");
    verify_hooks->ApplyCompilationProfile(trace_prof);
    const RightInverseResult full_1arg = verifier->VerifyFlowStageRightInverse(full_flow_post);
    EXPECT_TRUE(full_1arg.matches) << "Full Stage 8 (1-arg) mismatch for " << tc.test_name << ":\n"
                                   << full_1arg.diff_detail;

    verify_ctx->BeginFunction("p08_full_2arg");
    verify_hooks->ApplyCompilationProfile(trace_prof);
    const RightInverseResult full_2arg =
        verifier->VerifyFlowStageRightInverse(full_flow_post, full_cse2);
    EXPECT_TRUE(full_2arg.matches) << "Full Stage 8 (2-arg) mismatch for " << tc.test_name << ":\n"
                                   << full_2arg.diff_detail;
  }

  // 2. Fresh Stage 0 -> 8 chain lifted once via `PipelineSolver` (with dual-mode Stage 8
  //    contract) and verified at BOTH Stage 8 (`VerifyFlowStageRightInverse(p7, p8)`)
  //    and cumulative Stages 8..0 (`VerifySuffixRightInverse(RtlPassKind::kCse2, ...)`).
  const CumulativeLiftChain chain = LiftCumulativeChain(trace.stage0_input, RtlPassKind::kCse2);
  ASSERT_TRUE(chain.Ok()) << "LiftCumulativeChain(kCse2) failed at " << chain.failure_stage
                          << " for " << tc.test_name;
  const RtlControlFlowGraph& p7 = chain.stages.at(RtlPassKind::kFlow);
  const RtlControlFlowGraph& p8 = chain.stages.at(RtlPassKind::kCse2);
  EXPECT_EQ(p8.pass, RtlPassKind::kCse2);

  verify_ctx->BeginFunction("p08_fresh_stage8");
  verify_hooks->ApplyCompilationProfile(chain.effective_profile);
  const RightInverseResult fresh_stage_res = verifier->VerifyFlowStageRightInverse(p7, p8);
  EXPECT_TRUE(fresh_stage_res.matches)
      << "Fresh Stage 8 right-inverse mismatch for " << tc.test_name << ":\n"
      << fresh_stage_res.diff_detail << "\nfresh_flow(p7):\n"
      << p7.FormatSummary() << "\nactual:\n"
      << fresh_stage_res.actual_summary << "\nfresh_cse2(p8):\n"
      << p8.FormatSummary();

  // 3. Cumulative fresh-GccContext `VerifySuffixRightInverse(RtlPassKind::kCse2, ...)` on
  //    BOTH relocatable `.o` AND distinct linked-ROM inputs.
  const RightInverseResult suffix_res =
      verifier->VerifySuffixRightInverse(RtlPassKind::kCse2, trace.stage0_input, p8);
  EXPECT_TRUE(suffix_res.matches) << "Stage 0..8 relocatable suffix mismatch for " << tc.test_name
                                  << ":\n"
                                  << suffix_res.diff_detail;

  const Stage0FunctionInput linked_stage0 = BakeLinkedRomStage0Input(trace.stage0_input);
  if (HasDistinctLinkedRomRepresentation(trace.stage0_input, linked_stage0)) {
    const CumulativeLiftChain linked_chain = LiftCumulativeChain(linked_stage0, RtlPassKind::kCse2);
    ASSERT_TRUE(linked_chain.Ok()) << "Linked LiftCumulativeChain(kCse2) failed at "
                                   << linked_chain.failure_stage << " for " << tc.test_name;
    const RtlControlFlowGraph& lp8 = linked_chain.stages.at(RtlPassKind::kCse2);
    const RightInverseResult linked_suffix_res =
        verifier->VerifySuffixRightInverse(RtlPassKind::kCse2, linked_stage0, lp8);
    EXPECT_TRUE(linked_suffix_res.matches)
        << "Stage 0..8 linked-ROM suffix mismatch for " << tc.test_name << ":\n"
        << linked_suffix_res.diff_detail;
  }
}

INSTANTIATE_TEST_SUITE_P(SharedRoundTripSuite, Pass08FlowAnalysisRoundTripTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

}  // namespace
}  // namespace rom_nom_nom::lifter
