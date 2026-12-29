#include "lifter/invert_find_basic_blocks.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "core/round_trip_test_cases.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/right_inverse_verifier.h"
#include "gcc_harness/shared_corpus_trace_loader.h"
#include "gcc_harness/subfunction_inverse_provider.h"
#include "gtest/gtest.h"
#include "lifter/flow_model.h"
#include "lifter/pipeline_search.h"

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

class ProductionFindBasicBlocksProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertFindBasicBlocks(const RtlControlFlowGraph& x) const override {
    return lifter::InvertFindBasicBlocks(x);
  }

  RtlControlFlowGraph InvertFindBasicBlocks(const RtlControlFlowGraph& x,
                                            const CompilationProfile& profile) const override {
    return lifter::InvertFindBasicBlocks(x, profile);
  }
};

class FixedCfgFindBasicBlocksProvider final : public SubfunctionInverseProvider {
 public:
  explicit FixedCfgFindBasicBlocksProvider(RtlControlFlowGraph pre_cfg)
      : pre_cfg_(std::move(pre_cfg)) {}

  RtlControlFlowGraph InvertFindBasicBlocks(const RtlControlFlowGraph& /*x*/) const override {
    return pre_cfg_;
  }

  RtlControlFlowGraph InvertFindBasicBlocks(const RtlControlFlowGraph& /*x*/,
                                            const CompilationProfile& /*profile*/) const override {
    return pre_cfg_;
  }

 private:
  RtlControlFlowGraph pre_cfg_;
};

class InvertFindBasicBlocksTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    ctx = new GccContext();
    hooks = new FunctionHooks(ctx);
    provider = new ProductionFindBasicBlocksProvider();
    verifier = new RightInverseVerifier(ctx, hooks, provider);
  }

  static void TearDownTestSuite() {
    delete verifier;
    delete provider;
    delete hooks;
    delete ctx;
    verifier = nullptr;
    provider = nullptr;
    hooks = nullptr;
    ctx = nullptr;
  }

  static RtlControlFlowGraph RunLiveGccFindBasicBlocks(const RtlControlFlowGraph& pre_cfg,
                                                       const CompilationProfile& profile) {
    ctx->BeginFunction("invert_find_bb_test_fn");
    hooks->ApplyCompilationProfile(profile);
    rtx_def* head = ctx->MaterializeFromCfg(pre_cfg);
    if (head != nullptr && profile.optimize_level > 0) {
      hooks->RunFindBasicBlocks(head, nullptr);
    }
    return ctx->DematerializeToCfg(ctx->GetInsns(), RtlPassKind::kFlow);
  }

  static void ExpectFullSidebandAndAddrVecEqual(const RtlControlFlowGraph& actual,
                                                const RtlControlFlowGraph& expected,
                                                std::string_view label) {
    EXPECT_EQ(actual.sideband.max_regno, expected.sideband.max_regno) << label << " max_regno";
    EXPECT_EQ(actual.sideband.pointer_regnos, expected.sideband.pointer_regnos)
        << label << " pointer_regnos";
    EXPECT_EQ(actual.sideband.basic_block_live_at_start,
              expected.sideband.basic_block_live_at_start)
        << label << " basic_block_live_at_start";
    EXPECT_EQ(actual.sideband.reg_n_refs, expected.sideband.reg_n_refs) << label << " reg_n_refs";
    EXPECT_EQ(actual.sideband.reg_n_sets, expected.sideband.reg_n_sets) << label << " reg_n_sets";
    EXPECT_EQ(actual.sideband.reg_n_deaths, expected.sideband.reg_n_deaths)
        << label << " reg_n_deaths";
    EXPECT_EQ(actual.sideband.reg_live_length, expected.sideband.reg_live_length)
        << label << " reg_live_length";
    EXPECT_EQ(actual.sideband.reg_n_calls_crossed, expected.sideband.reg_n_calls_crossed)
        << label << " reg_n_calls_crossed";
    EXPECT_EQ(actual.sideband.reg_renumber, expected.sideband.reg_renumber)
        << label << " reg_renumber";
    EXPECT_EQ(actual.sideband.saved_gpr_regnos, expected.sideband.saved_gpr_regnos)
        << label << " saved_gpr_regnos";
    EXPECT_EQ(actual.sideband.saved_fpr_regnos, expected.sideband.saved_fpr_regnos)
        << label << " saved_fpr_regnos";
    EXPECT_EQ(actual.sideband.cse_jumps_altered, expected.sideband.cse_jumps_altered)
        << label << " cse_jumps_altered";
    ASSERT_EQ(actual.rpo_blocks.size(), expected.rpo_blocks.size()) << label << " block_count";
    for (size_t b = 0; b < actual.rpo_blocks.size(); ++b) {
      EXPECT_EQ(actual.rpo_blocks[b].addr_vec_targets, expected.rpo_blocks[b].addr_vec_targets)
          << label << " B" << b << " addr_vec_targets";
    }
  }

  static void VerifyCandidatePreAgainstPost(const RtlControlFlowGraph& cand_pre,
                                            const RtlControlFlowGraph& post_x,
                                            const CompilationProfile& profile,
                                            std::string_view label) {
    FixedCfgFindBasicBlocksProvider fixed_provider(cand_pre);
    RightInverseVerifier fixed_verifier(ctx, hooks, &fixed_provider);

    SubfunctionBoundarySnapshot snap;
    snap.subfunction_id = SubfunctionId::kFindBasicBlocks;
    snap.optimize_level = profile.optimize_level;
    snap.c_flags = profile.c_flags;
    snap.gp_symbol_sizes = profile.gp_symbol_sizes;
    snap.post_state = post_x;
    const RightInverseResult boundary_res =
        fixed_verifier.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(boundary_res.matches) << label << " [boundary]: " << boundary_res.diff_detail;

    hooks->ApplyCompilationProfile(profile);
    const RightInverseResult direct_res = fixed_verifier.VerifyFindBasicBlocksRightInverse(post_x);
    EXPECT_TRUE(direct_res.matches) << label << " [direct]: " << direct_res.diff_detail;

    const RtlControlFlowGraph replayed = RunLiveGccFindBasicBlocks(cand_pre, profile);
    ExpectFullSidebandAndAddrVecEqual(replayed, post_x, label);
  }

  static void ExpectRightInverseFromPreCfg(const RtlControlFlowGraph& pre_cfg,
                                           const CompilationProfile& profile,
                                           std::string_view label) {
    const SubfunctionBoundarySnapshot fwd_snap = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kFindBasicBlocks, pre_cfg, {}, profile.optimize_level, profile.c_flags,
        profile.gp_symbol_sizes);
    const RightInverseResult boundary_res =
        verifier->VerifySubfunctionBoundaryRightInverse(fwd_snap);
    EXPECT_TRUE(boundary_res.matches) << label << " [boundary]: " << boundary_res.diff_detail;

    hooks->ApplyCompilationProfile(profile);
    const RightInverseResult direct_res =
        verifier->VerifyFindBasicBlocksRightInverse(fwd_snap.post_state);
    EXPECT_TRUE(direct_res.matches) << label << " [direct]: " << direct_res.diff_detail;

    const RtlControlFlowGraph lifted_pre =
        lifter::InvertFindBasicBlocks(fwd_snap.post_state, profile);
    ASSERT_FALSE(lifted_pre.rpo_blocks.empty()) << label << " lifted empty";
    EXPECT_EQ(lifted_pre.pass, RtlPassKind::kCse2) << label;
    const RtlControlFlowGraph replayed = RunLiveGccFindBasicBlocks(lifted_pre, profile);
    ExpectFullSidebandAndAddrVecEqual(replayed, fwd_snap.post_state, label);
  }

  static GccContext* ctx;
  static FunctionHooks* hooks;
  static ProductionFindBasicBlocksProvider* provider;
  static RightInverseVerifier* verifier;
};

GccContext* InvertFindBasicBlocksTest::ctx = nullptr;
FunctionHooks* InvertFindBasicBlocksTest::hooks = nullptr;
ProductionFindBasicBlocksProvider* InvertFindBasicBlocksTest::provider = nullptr;
RightInverseVerifier* InvertFindBasicBlocksTest::verifier = nullptr;

// =============================================================================
// 1. Input Validation Negative Tests
// =============================================================================

TEST_F(InvertFindBasicBlocksTest, RejectsEmptyZeroInsnBadEdgesMalformedRtlAndUnbalancedLoops) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto expect_rejected_global = [&](const RtlControlFlowGraph& bad, std::string_view label) {
    EXPECT_FALSE(InvertFindBasicBlocksCfg(bad, o2).ok()) << label;
    EXPECT_TRUE(InvertFindBasicBlocks(bad, o2).rpo_blocks.empty()) << label;
    const StageStepOutput step = InvertFindBasicBlocksWithChoices(bad, o2, {});
    EXPECT_FALSE(step.ok) << label;
    EXPECT_EQ(step.conflict.failing_stage, PipelineStage::kStage8Flow) << label;
    EXPECT_TRUE(step.conflict.is_global_conflict) << label;
  };

  // 1. Empty CFG.
  expect_rejected_global(RtlControlFlowGraph{}, "empty_cfg");

  // 2. 0-total-insn CFG.
  {
    RtlControlFlowGraph zero_insn;
    zero_insn.pass = RtlPassKind::kFlow;
    zero_insn.rpo_blocks.resize(1);
    expect_rejected_global(zero_insn, "zero_insn_cfg");
  }

  // 3. Out-of-range successor.
  {
    RtlControlFlowGraph bad_succ;
    bad_succ.pass = RtlPassKind::kFlow;
    bad_succ.rpo_blocks.resize(1);
    bad_succ.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    bad_succ.rpo_blocks[0].successors = {5};
    expect_rejected_global(bad_succ, "oob_successor");
  }

  // 4. Out-of-range `addr_vec_targets`.
  {
    RtlControlFlowGraph bad_av;
    bad_av.pass = RtlPassKind::kFlow;
    bad_av.rpo_blocks.resize(1);
    bad_av.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (pc) (reg:SI 72)) (use (label_ref L0)) (clobber (reg:SI 1 at)) ] )");
    bad_av.rpo_blocks[0].addr_vec_targets = {3};
    expect_rejected_global(bad_av, "oob_addr_vec_target");
  }

  // 5. Malformed RTL S-expression.
  {
    RtlControlFlowGraph malformed;
    malformed.pass = RtlPassKind::kFlow;
    malformed.rpo_blocks.resize(1);
    malformed.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72");
    expect_rejected_global(malformed, "malformed_sexpr");
  }

  // 6. Unknown RTL opcode.
  {
    RtlControlFlowGraph unknown_op;
    unknown_op.pass = RtlPassKind::kFlow;
    unknown_op.rpo_blocks.resize(1);
    unknown_op.rpo_blocks[0].AddPatternOnly("(totally_bogus_op:SI (reg:SI 72))");
    expect_rejected_global(unknown_op, "unknown_rtl_op");
  }

  // 7. Invalid `REG_NOTE` kind.
  {
    RtlControlFlowGraph bad_note;
    bad_note.pass = RtlPassKind::kFlow;
    bad_note.rpo_blocks.resize(1);
    bad_note.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:SI (reg:SI 4 a0) (nil))");
    expect_rejected_global(bad_note, "invalid_reg_note_kind");
  }

  // 8. Non-final jump inside a basic block.
  {
    RtlControlFlowGraph non_final_jmp;
    non_final_jmp.pass = RtlPassKind::kFlow;
    non_final_jmp.rpo_blocks.resize(2);
    non_final_jmp.rpo_blocks[0].id = 0;
    non_final_jmp.rpo_blocks[0].AddPatternOnly("(set (pc) (label_ref L0))");
    non_final_jmp.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (const_int 1))");
    non_final_jmp.rpo_blocks[0].successors = {1};
    non_final_jmp.rpo_blocks[1].id = 1;
    non_final_jmp.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    expect_rejected_global(non_final_jmp, "non_final_jump");
  }

  // 9. Unbalanced `NOTE_INSN_LOOP_END`.
  {
    RtlControlFlowGraph bad_loop;
    bad_loop.pass = RtlPassKind::kFlow;
    bad_loop.rpo_blocks.resize(1);
    bad_loop.rpo_blocks[0].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
    bad_loop.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    bad_loop.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    expect_rejected_global(bad_loop, "unbalanced_loop_end");
  }
}

// =============================================================================
// 2. Positive Synthetic Tests (All Asserting Live `RightInverseVerifier` Pass)
// =============================================================================

TEST_F(InvertFindBasicBlocksTest, DiamondLoopTablejumpJumpTargetAndRegLabelAndO0Survival) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile o0{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  // 1. Multi-block diamond with loop notes (`NOTE_INSN_LOOP_BEG`/`CONT`/`END`).
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kCse2;
    pre.sideband.max_regno = 76;
    pre.rpo_blocks.resize(4);
    for (size_t b = 0; b < 4; ++b) {
      pre.rpo_blocks[b].id = static_cast<uint32_t>(b);
    }
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    pre.rpo_blocks[0].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
    pre.rpo_blocks[0].successors = {1};

    pre.rpo_blocks[1].has_label = true;
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (le (reg:SI 72) (const_int 0)) (label_ref L1) (pc)))");
    pre.rpo_blocks[1].successors = {3, 2};

    pre.rpo_blocks[2].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int -1)))");
    pre.rpo_blocks[2].AddLoopNote(RtlLoopNoteKind::kLoopCont);
    pre.rpo_blocks[2].AddPatternOnly("(set (pc) (label_ref L0))");
    pre.rpo_blocks[2].successors = {1};
    pre.rpo_blocks[2].has_trailing_barrier = true;

    pre.rpo_blocks[3].has_label = true;
    pre.rpo_blocks[3].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
    pre.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72))");
    pre.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    pre.rpo_blocks[3].has_trailing_barrier = true;

    ExpectRightInverseFromPreCfg(pre, o2, "diamond_loop_o2");
    ExpectRightInverseFromPreCfg(pre, o0, "diamond_loop_o0");
  }

  // 2. Block that is BOTH a jump target (`kBlockHead`) AND ends with a tablejump
  //    (`kTableJumpAfterBlock`), exercising distinct `AnchorSlot` keys!
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kCse2;
    pre.sideband.max_regno = 76;
    pre.rpo_blocks.resize(4);
    for (size_t b = 0; b < 4; ++b) {
      pre.rpo_blocks[b].id = static_cast<uint32_t>(b);
    }
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
    pre.rpo_blocks[0].successors = {1, 1};

    pre.rpo_blocks[1].has_label = true;
    pre.rpo_blocks[1].AddPatternOnly(
        "(parallel[ (set (pc) (reg:SI 4 a0)) (use (label_ref L1)) (clobber (reg:SI 1 at)) ] )");
    pre.rpo_blocks[1].addr_vec_targets = {2, 3, 2};
    pre.rpo_blocks[1].successors = {2, 3};
    pre.rpo_blocks[1].has_trailing_barrier = true;

    pre.rpo_blocks[2].has_label = true;
    pre.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 10))");
    pre.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    pre.rpo_blocks[2].has_trailing_barrier = true;

    pre.rpo_blocks[3].has_label = true;
    pre.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 20))");
    pre.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    pre.rpo_blocks[3].has_trailing_barrier = true;

    ExpectRightInverseFromPreCfg(pre, o2, "jump_target_and_tablejump_o2");
  }

  // 3. `REG_LABEL`-protected block + computed jump + direct `simplejump` `b -> b + 1`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kCse2;
    pre.sideband.max_regno = 76;
    pre.rpo_blocks.resize(3);
    for (size_t b = 0; b < 3; ++b) {
      pre.rpo_blocks[b].id = static_cast<uint32_t>(b);
    }
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 72) (label_ref L1)) (expr_list:REG_LABEL (code_label L1) (nil))");
    pre.rpo_blocks[0].AddPatternOnly("(set (pc) (label_ref L0))");
    pre.rpo_blocks[0].successors = {1};
    pre.rpo_blocks[0].has_trailing_barrier = true;

    pre.rpo_blocks[1].has_label = true;
    pre.rpo_blocks[1].AddPatternOnly("(set (pc) (reg:SI 72))");
    pre.rpo_blocks[1].has_trailing_barrier = true;

    pre.rpo_blocks[2].has_label = true;
    pre.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 7))");
    pre.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    pre.rpo_blocks[2].has_trailing_barrier = true;

    ExpectRightInverseFromPreCfg(pre, o2, "reg_label_computed_and_direct_jump_o2");
  }

  // 4. Empty labeled block & `-O0` unreachable-block survival.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kCse2;
    pre.sideband.max_regno = 76;
    pre.rpo_blocks.resize(3);
    for (size_t b = 0; b < 3; ++b) {
      pre.rpo_blocks[b].id = static_cast<uint32_t>(b);
    }
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
    pre.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    pre.rpo_blocks[0].has_trailing_barrier = true;

    pre.rpo_blocks[1].AddPatternOnly("(set (reg:SI 72) (const_int 99))");
    pre.rpo_blocks[1].successors = {2};

    pre.rpo_blocks[2].has_label = true;
    // Empty trailing labeled block at `-O0`.

    ExpectRightInverseFromPreCfg(pre, o0, "o0_unreachable_and_empty_labeled_block");
  }
}

TEST_F(InvertFindBasicBlocksTest, RecoversUnreferencedLabelDeficitInInitialAndTablejumpSegments) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1. Initial segment `[0, first_anchor)` where B0 carried an unreferenced `CODE_LABEL`
  //    (unique eligible block `u == 0` when B1 is already labeled as `L1`!).
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kCse2;
    pre.sideband.max_regno = 76;
    pre.rpo_blocks.resize(2);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].has_label = true;
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))");
    pre.rpo_blocks[0].successors = {1, 1};

    pre.rpo_blocks[1].id = 1;
    pre.rpo_blocks[1].has_label = true;
    pre.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 1))");
    pre.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    pre.rpo_blocks[1].has_trailing_barrier = true;

    // Forward pass strips `has_label` on B0 in `post_state`, leaving `(label_ref L1)` on B0!
    const RtlControlFlowGraph post = RunLiveGccFindBasicBlocks(pre, o2);
    ASSERT_FALSE(post.rpo_blocks[0].has_label);
    EXPECT_NE(post.rpo_blocks[0].instructions[0].find("label_ref L1"), std::string::npos);

    ExpectRightInverseFromPreCfg(pre, o2, "initial_segment_b0_unreferenced_label");
    const StageStepOutput step = InvertFindBasicBlocksWithChoices(post, o2, {});
    ASSERT_TRUE(step.ok) << step.conflict.reason;
    EXPECT_TRUE(
        step.choice_points.empty());  // Unique placement (`eligible == {0}`, `deficit == 1`).
    EXPECT_TRUE(step.cfg.rpo_blocks[0].has_label);
  }

  // 2. Tablejump segment with `u == cur_b` eligibility (`cur_slot == kTableJumpAfterBlock`):
  //    B0 itself has an unreferenced `CODE_LABEL` (`L0`), so its tablejump label is `L1`!
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kCse2;
    pre.sideband.max_regno = 76;
    pre.rpo_blocks.resize(3);
    for (size_t b = 0; b < 3; ++b) {
      pre.rpo_blocks[b].id = static_cast<uint32_t>(b);
    }
    pre.rpo_blocks[0].has_label = true;
    pre.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (pc) (reg:SI 4 a0)) (use (label_ref L1)) (clobber (reg:SI 1 at)) ] )");
    pre.rpo_blocks[0].addr_vec_targets = {1, 2};
    pre.rpo_blocks[0].successors = {1, 2};
    pre.rpo_blocks[0].has_trailing_barrier = true;

    pre.rpo_blocks[1].has_label = true;
    pre.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 1))");
    pre.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    pre.rpo_blocks[1].has_trailing_barrier = true;

    pre.rpo_blocks[2].has_label = true;
    pre.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 2))");
    pre.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    pre.rpo_blocks[2].has_trailing_barrier = true;

    const RtlControlFlowGraph post = RunLiveGccFindBasicBlocks(pre, o2);
    EXPECT_NE(post.rpo_blocks[0].instructions[0].find("label_ref L1"), std::string::npos);

    ExpectRightInverseFromPreCfg(pre, o2, "tablejump_cur_b_unreferenced_label");
    const StageStepOutput step = InvertFindBasicBlocksWithChoices(post, o2, {});
    ASSERT_TRUE(step.ok) << step.conflict.reason;
    EXPECT_TRUE(step.choice_points.empty());
    EXPECT_TRUE(step.cfg.rpo_blocks[0].has_label);
  }
}

// =============================================================================
// 3. Negative Out-of-Image Tests & Minimal `ConflictWitness` Verification
// =============================================================================

TEST_F(InvertFindBasicBlocksTest, RejectsOutOfImageInputsWithMinimalConflictWitness) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1. Unreachable block present at `-O2` -> minimal 1-block conflict blaming `{1}`.
  {
    RtlControlFlowGraph bad;
    bad.pass = RtlPassKind::kFlow;
    bad.sideband.max_regno = 76;
    bad.rpo_blocks.resize(2);
    bad.rpo_blocks[0].id = 0;
    bad.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
    bad.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    bad.rpo_blocks[0].has_trailing_barrier = true;
    bad.rpo_blocks[1].id = 1;
    bad.rpo_blocks[1].AddPatternOnly("(set (reg:SI 72) (const_int 99))");
    bad.rpo_blocks[1].has_trailing_barrier = true;

    EXPECT_FALSE(InvertFindBasicBlocksCfg(bad, o2).ok());
    const StageStepOutput step = InvertFindBasicBlocksWithChoices(bad, o2, {});
    EXPECT_FALSE(step.ok);
    EXPECT_EQ(step.conflict.failing_stage, PipelineStage::kStage8Flow);
    EXPECT_FALSE(step.conflict.is_global_conflict);
    EXPECT_EQ(step.conflict.blamed_blocks, (absl::btree_set<size_t>{1}));
  }

  // 2. Redundant `simplejump_p` around interior unreachable block B1 -> blames `{1}` (NOT tail
  // B2!).
  {
    RtlControlFlowGraph bad;
    bad.pass = RtlPassKind::kFlow;
    bad.sideband.max_regno = 76;
    bad.rpo_blocks.resize(3);
    for (size_t b = 0; b < 3; ++b) {
      bad.rpo_blocks[b].id = static_cast<uint32_t>(b);
      bad.rpo_blocks[b].has_trailing_barrier = true;
    }
    bad.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    bad.rpo_blocks[0].AddPatternOnly("(set (pc) (label_ref L0))");
    bad.rpo_blocks[0].successors = {2};
    bad.rpo_blocks[1].AddPatternOnly("(set (reg:SI 73) (const_int 42))");
    bad.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72))");
    bad.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const StageStepOutput step = InvertFindBasicBlocksWithChoices(bad, o2, {});
    EXPECT_FALSE(step.ok);
    EXPECT_FALSE(step.conflict.is_global_conflict);
    EXPECT_EQ(step.conflict.blamed_blocks, (absl::btree_set<size_t>{1}));
  }

  // 3. Unsolvable label deficit (`label_ref L99` with only 2 blocks).
  {
    RtlControlFlowGraph bad;
    bad.pass = RtlPassKind::kFlow;
    bad.sideband.max_regno = 76;
    bad.rpo_blocks.resize(2);
    bad.rpo_blocks[0].id = 0;
    bad.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq (reg:SI 4 a0) (const_int 0)) (label_ref L99) (pc)))");
    bad.rpo_blocks[0].successors = {1, 1};
    bad.rpo_blocks[1].id = 1;
    bad.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    bad.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    bad.rpo_blocks[1].has_trailing_barrier = true;

    const StageStepOutput step = InvertFindBasicBlocksWithChoices(bad, o2, {});
    EXPECT_FALSE(step.ok);
    EXPECT_FALSE(step.conflict.is_global_conflict);
    EXPECT_EQ(step.conflict.blamed_blocks, (absl::btree_set<size_t>{0}));
  }

  // 4. Conflicting anchor observations (B0 jumps to B2 as `L0`, B1 jumps to B2 as `L1`).
  {
    RtlControlFlowGraph bad;
    bad.pass = RtlPassKind::kFlow;
    bad.sideband.max_regno = 76;
    bad.rpo_blocks.resize(3);
    for (size_t b = 0; b < 3; ++b) {
      bad.rpo_blocks[b].id = static_cast<uint32_t>(b);
    }
    bad.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
    bad.rpo_blocks[0].successors = {2, 1};
    bad.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L1))");
    bad.rpo_blocks[1].successors = {2};
    bad.rpo_blocks[1].has_trailing_barrier = true;
    bad.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    bad.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    bad.rpo_blocks[2].has_trailing_barrier = true;

    const StageStepOutput step = InvertFindBasicBlocksWithChoices(bad, o2, {});
    EXPECT_FALSE(step.ok);
    EXPECT_FALSE(step.conflict.is_global_conflict);
    EXPECT_EQ(step.conflict.blamed_blocks, (absl::btree_set<size_t>{1}));
  }

  // 5. Global mismatch (`pointer_regnos = {68}` virtual reg: blocks match, `pointer_regnos` fails).
  {
    RtlControlFlowGraph bad;
    bad.pass = RtlPassKind::kFlow;
    bad.sideband.max_regno = 76;
    bad.sideband.pointer_regnos = {68};
    bad.rpo_blocks.resize(1);
    bad.rpo_blocks[0].id = 0;
    bad.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
    bad.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    bad.rpo_blocks[0].has_trailing_barrier = true;

    const StageStepOutput step = InvertFindBasicBlocksWithChoices(bad, o2, {});
    EXPECT_FALSE(step.ok);
    EXPECT_EQ(step.conflict.failing_stage, PipelineStage::kStage8Flow);
    EXPECT_TRUE(step.conflict.is_global_conflict);
    EXPECT_EQ(step.conflict.blamed_blocks, (absl::btree_set<size_t>{0}));
  }
}

// =============================================================================
// 4. ChoicePoint (`kPlaceUnreferencedBlockLabel`) & Multi-Segment Tests
// =============================================================================

TEST_F(InvertFindBasicBlocksTest, AmbiguousLabelDeficitChoicePointScopeSuppressionAndMultiSegment) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // Build a genuine two-segment post-`find_basic_blocks` CFG where EACH segment has
  // `deficit == 1` and `eligible.size() == 2`:
  // - Segment 1 before B2 (`L1`): B0 (cond jump to B2) and B1 (post-cond-jump fallthrough)
  //   are both eligible (`{0, 1}`), while B1 actually held an unreferenced `CODE_LABEL`
  //   (e.g. left behind after an unreachable block jumping to B1 was deleted).
  // - Segment 2 before B5 (`L3`): B3 (cond jump to B5) and B4 (post-cond-jump fallthrough)
  //   are both eligible (`{3, 4}`), while B4 actually held an unreferenced `CODE_LABEL`.
  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kCse2;
  pre.sideband.max_regno = 76;
  pre.rpo_blocks.resize(6);
  for (size_t b = 0; b < 6; ++b) {
    pre.rpo_blocks[b].id = static_cast<uint32_t>(b);
  }
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (eq (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))");
  pre.rpo_blocks[0].successors = {2, 1};

  pre.rpo_blocks[1].has_label = true;  // Unreferenced `CODE_LABEL` (`L0`).
  pre.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 1))");
  pre.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  pre.rpo_blocks[1].has_trailing_barrier = true;

  pre.rpo_blocks[2].has_label = true;  // Targeted by B0 (`L1`).
  pre.rpo_blocks[2].AddPatternOnly(
      "(set (pc) (if_then_else (eq (reg:SI 5 a1) (const_int 0)) (label_ref L3) (pc)))");
  pre.rpo_blocks[2].successors = {5, 3};

  pre.rpo_blocks[3].AddPatternOnly(
      "(set (pc) (if_then_else (lt (reg:SI 5 a1) (const_int 0)) (label_ref L3) (pc)))");
  pre.rpo_blocks[3].successors = {5, 4};

  pre.rpo_blocks[4].has_label = true;  // Unreferenced `CODE_LABEL` (`L2`).
  pre.rpo_blocks[4].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 2))");
  pre.rpo_blocks[4].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  pre.rpo_blocks[4].has_trailing_barrier = true;

  pre.rpo_blocks[5].has_label = true;  // Targeted by B2 & B3 (`L3`).
  pre.rpo_blocks[5].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 3))");
  pre.rpo_blocks[5].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  pre.rpo_blocks[5].has_trailing_barrier = true;

  const RtlControlFlowGraph post = RunLiveGccFindBasicBlocks(pre, o2);
  ASSERT_EQ(post.rpo_blocks.size(), 6u);

  // 1. `alt == 0` default exposes TWO segment-scoped `0x8B`-namespaced choices!
  const StageStepOutput step0 = InvertFindBasicBlocksWithChoices(post, o2, {});
  ASSERT_TRUE(step0.ok) << step0.conflict.reason;
  ASSERT_EQ(step0.choice_points.size(), 2u);

  const ChoicePoint& cp0 = step0.choice_points[0];
  const ChoicePoint& cp1 = step0.choice_points[1];
  EXPECT_EQ(cp0.stage, PipelineStage::kStage8Flow);
  EXPECT_EQ(cp1.stage, PipelineStage::kStage8Flow);
  EXPECT_EQ(cp0.choice_id >> 56, uint64_t{0x8B});
  EXPECT_EQ(cp1.choice_id >> 56, uint64_t{0x8B});
  EXPECT_NE(cp0.choice_id, cp1.choice_id);
  EXPECT_EQ(cp0.num_alternatives, 2u);
  EXPECT_EQ(cp1.num_alternatives, 2u);
  // Widened contiguous scopes: `[0, 1]` and `[2, 4]` (includes `min_u - 1 = 2`!).
  EXPECT_EQ(cp0.scope.block_indices, (absl::btree_set<size_t>{0, 1}));
  EXPECT_EQ(cp1.scope.block_indices, (absl::btree_set<size_t>{2, 3, 4}));

  // 2. Verify all 4 combinations `(alt0, alt1) in {0, 1} x {0, 1}` replay 100% identically
  //    through live GCC `VerifySubfunctionBoundaryRightInverse` &
  //    `VerifyFindBasicBlocksRightInverse` AND yield distinct `has_label` placements!
  for (size_t a0 = 0; a0 < 2; ++a0) {
    for (size_t a1 = 0; a1 < 2; ++a1) {
      StageAssignments asgn;
      asgn[cp0.choice_id] = a0;
      asgn[cp1.choice_id] = a1;
      const StageStepOutput step = InvertFindBasicBlocksWithChoices(post, o2, asgn);
      ASSERT_TRUE(step.ok) << "a0=" << a0 << " a1=" << a1 << ": " << step.conflict.reason;
      EXPECT_EQ(step.cfg.rpo_blocks[a0 == 0 ? 1 : 0].has_label, true);
      EXPECT_EQ(step.cfg.rpo_blocks[a0 == 0 ? 0 : 1].has_label, false);
      EXPECT_EQ(step.cfg.rpo_blocks[a1 == 0 ? 3 : 4].has_label, true);
      EXPECT_EQ(step.cfg.rpo_blocks[a1 == 0 ? 4 : 3].has_label, false);
      VerifyCandidatePreAgainstPost(step.cfg, post, o2, absl::StrCat("multi_seg_a", a0, "_b", a1));
    }
  }

  // 3. Out-of-range assignment clamps deterministically to `num_alternatives - 1`.
  {
    StageAssignments clamped;
    clamped[cp0.choice_id] = 99;
    const StageStepOutput step_clamped = InvertFindBasicBlocksWithChoices(post, o2, clamped);
    ASSERT_TRUE(step_clamped.ok);
    EXPECT_TRUE(step_clamped.cfg.rpo_blocks[0].has_label);
    EXPECT_FALSE(step_clamped.cfg.rpo_blocks[1].has_label);
  }

  // 4. `StageGuidance::suppress_choice_blocks` checked against widened `scope.block_indices`
  //    (suppressing block `2` suppresses `cp1` even though `2` is `min_u - 1` not in `eligible`!).
  {
    StageGuidance guidance;
    guidance.suppress_choice_blocks.insert(2);
    const StageStepOutput suppressed = InvertFindBasicBlocksWithChoices(post, o2, {}, guidance);
    ASSERT_TRUE(suppressed.ok);
    ASSERT_EQ(suppressed.choice_points.size(), 1u);
    EXPECT_EQ(suppressed.choice_points[0].choice_id, cp0.choice_id);
  }
}

// =============================================================================
// 5. Full Shared Corpus Right-Inverse Verification (4,928 Cases, 32 Shards)
// =============================================================================

class InvertFindBasicBlocksRoundTripTest : public InvertFindBasicBlocksTest,
                                           public ::testing::WithParamInterface<RoundTripTestCase> {
};

TEST_P(InvertFindBasicBlocksRoundTripTest, FullSharedCorpusRightInverseAndChoices) {
  const RoundTripTestCase& tc = GetParam();
  const absl::StatusOr<const FunctionCompilationTrace*> cached_trace =
      gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
  ASSERT_TRUE(cached_trace.ok()) << tc.test_name << ": " << cached_trace.status();
  const FunctionCompilationTrace& trace = **cached_trace;
  const CompilationProfile& profile = trace.stage0_input.profile;

  const SubfunctionBoundarySnapshot* fbb_snap = nullptr;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kFindBasicBlocks) {
      fbb_snap = &snap;
      break;
    }
  }
  ASSERT_NE(fbb_snap, nullptr) << tc.test_name;

  // 1. Boundary right-inverse verification (`VerifySubfunctionBoundaryRightInverse`).
  const RightInverseResult boundary_res =
      verifier->VerifySubfunctionBoundaryRightInverse(*fbb_snap);
  EXPECT_TRUE(boundary_res.matches) << tc.test_name << " [boundary]: " << boundary_res.diff_detail;

  // 2. Direct right-inverse verification (`VerifyFindBasicBlocksRightInverse`).
  hooks->ApplyCompilationProfile(profile);
  const RightInverseResult direct_res =
      verifier->VerifyFindBasicBlocksRightInverse(fbb_snap->post_state);
  EXPECT_TRUE(direct_res.matches) << tc.test_name << " [direct]: " << direct_res.diff_detail;

  // 3. Choice-aware Stage 8b entry point + full 12-field sideband & `addr_vec_targets` parity.
  const StageStepOutput step0 = InvertFindBasicBlocksWithChoices(fbb_snap->post_state, profile, {});
  ASSERT_TRUE(step0.ok) << tc.test_name << " [with_choices]: " << step0.conflict.reason;
  EXPECT_EQ(step0.cfg.pass, RtlPassKind::kCse2) << tc.test_name;
  const RtlControlFlowGraph replayed = RunLiveGccFindBasicBlocks(step0.cfg, profile);
  ExpectFullSidebandAndAddrVecEqual(replayed, fbb_snap->post_state, tc.test_name);

  // 4. Live GCC replay of any exposed `alt >= 1` choice point.
  for (const ChoicePoint& cp : step0.choice_points) {
    for (size_t alt = 1; alt < cp.num_alternatives; ++alt) {
      StageAssignments asgn;
      asgn[cp.choice_id] = alt;
      const StageStepOutput step_alt =
          InvertFindBasicBlocksWithChoices(fbb_snap->post_state, profile, asgn);
      ASSERT_TRUE(step_alt.ok) << tc.test_name << " alt=" << alt << ": "
                               << step_alt.conflict.reason;
      VerifyCandidatePreAgainstPost(step_alt.cfg, fbb_snap->post_state, profile,
                                    absl::StrCat(tc.test_name, "_alt", alt));
    }
  }
}

INSTANTIATE_TEST_SUITE_P(AllRoundTripCases, InvertFindBasicBlocksRoundTripTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

}  // namespace
}  // namespace rom_nom_nom::lifter
