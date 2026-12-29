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

extern "C" {
void GRegclassInit(void) asm("regclass_init");
}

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

  // 6. Huge unsigned `L<k>` tokens (`2^63` and `2^64 - 1`) followed by `L1` must reject cleanly
  //    with overflow-free unsigned arithmetic (no signed overflow UB or spurious wraparound).
  for (const std::string_view huge_lbl : {"L9223372036854775808", "L18446744073709551615"}) {
    RtlControlFlowGraph bad;
    bad.pass = RtlPassKind::kFlow;
    bad.sideband.max_regno = 76;
    bad.rpo_blocks.resize(3);
    for (size_t b = 0; b < 3; ++b) {
      bad.rpo_blocks[b].id = static_cast<uint32_t>(b);
    }
    bad.rpo_blocks[0].AddPatternOnly(
        absl::StrCat("(set (pc) (if_then_else (eq (reg:SI 4 a0) (const_int 0)) (label_ref ",
                     huge_lbl, ") (pc)))"));
    bad.rpo_blocks[0].successors = {1, 1};
    bad.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (eq (reg:SI 5 a1) (const_int 0)) (label_ref L1) (pc)))");
    bad.rpo_blocks[1].successors = {2, 2};
    bad.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    bad.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    bad.rpo_blocks[2].has_trailing_barrier = true;

    EXPECT_FALSE(InvertFindBasicBlocksCfg(bad, o2).ok()) << huge_lbl;
    const StageStepOutput step = InvertFindBasicBlocksWithChoices(bad, o2, {});
    EXPECT_FALSE(step.ok) << huge_lbl;
    EXPECT_EQ(step.conflict.failing_stage, PipelineStage::kStage8Flow) << huge_lbl;
    EXPECT_FALSE(step.conflict.is_global_conflict) << huge_lbl;
    EXPECT_EQ(step.conflict.blamed_blocks, (absl::btree_set<size_t>{0})) << huge_lbl;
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

TEST_F(InvertFindBasicBlocksTest,
       CandidateAcceptFnPromotesValidSubsetUnderSuppressionAndMultiSegment) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // Reuse a 6-block two-segment CFG where seg0 has eligible_ranked `[1, 0]` and
  // seg1 has eligible_ranked `[3, 4]`.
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
  pre.rpo_blocks[1].has_label = true;
  pre.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 1))");
  pre.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  pre.rpo_blocks[1].has_trailing_barrier = true;
  pre.rpo_blocks[2].has_label = true;
  pre.rpo_blocks[2].AddPatternOnly(
      "(set (pc) (if_then_else (eq (reg:SI 5 a1) (const_int 0)) (label_ref L3) (pc)))");
  pre.rpo_blocks[2].successors = {5, 3};
  pre.rpo_blocks[3].AddPatternOnly(
      "(set (pc) (if_then_else (lt (reg:SI 5 a1) (const_int 0)) (label_ref L3) (pc)))");
  pre.rpo_blocks[3].successors = {5, 4};
  pre.rpo_blocks[4].has_label = true;
  pre.rpo_blocks[4].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 2))");
  pre.rpo_blocks[4].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  pre.rpo_blocks[4].has_trailing_barrier = true;
  pre.rpo_blocks[5].has_label = true;
  pre.rpo_blocks[5].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 3))");
  pre.rpo_blocks[5].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  pre.rpo_blocks[5].has_trailing_barrier = true;

  const RtlControlFlowGraph post = RunLiveGccFindBasicBlocks(pre, o2);
  ASSERT_EQ(post.rpo_blocks.size(), 6u);

  // 1) Reject seg0's canonical `S0 = {1}` via `candidate_accept_fn` while suppressing
  //    seg0 via `suppress_choice_blocks`: `S1 = {0}` MUST still be promoted to `alt == 0`
  //    BEFORE checking `suppressed || size() < 2`, AND seg1's trials MUST see `B0.has_label`
  //    (proving accumulated `cand_pre` seeding rather than stale `base_pre`)!
  {
    StageGuidance guidance;
    guidance.suppress_choice_blocks.insert(0);
    bool saw_seg1_with_promoted_seg0 = false;
    auto accept_fn = [&](const RtlControlFlowGraph& cand) -> bool {
      if (cand.rpo_blocks[1].has_label) {
        return false;  // Reject seg0's S0 = {1}.
      }
      if (cand.rpo_blocks[0].has_label && cand.rpo_blocks[4].has_label) {
        saw_seg1_with_promoted_seg0 = true;
      }
      return true;
    };
    const StageStepOutput step =
        InvertFindBasicBlocksWithChoices(post, o2, {}, guidance, accept_fn);
    ASSERT_TRUE(step.ok) << step.conflict.reason;
    EXPECT_TRUE(saw_seg1_with_promoted_seg0);
    EXPECT_TRUE(step.cfg.rpo_blocks[0].has_label);
    EXPECT_FALSE(step.cfg.rpo_blocks[1].has_label);
    // Only seg1 emits a `ChoicePoint` (seg0 had 1 accepted subset & was suppressed).
    ASSERT_EQ(step.choice_points.size(), 1u);
    EXPECT_EQ(step.choice_points[0].scope.block_indices, (absl::btree_set<size_t>{2, 3, 4}));
    VerifyCandidatePreAgainstPost(step.cfg, post, o2, "accept_fn_promote_suppressed");

    // Activating seg1 `alt == 1` preserves seg0's promoted `B0` label!
    StageAssignments asgn;
    asgn[step.choice_points[0].choice_id] = 1;
    const StageStepOutput step_alt1 =
        InvertFindBasicBlocksWithChoices(post, o2, asgn, guidance, accept_fn);
    ASSERT_TRUE(step_alt1.ok) << step_alt1.conflict.reason;
    EXPECT_TRUE(step_alt1.cfg.rpo_blocks[0].has_label);
    EXPECT_FALSE(step_alt1.cfg.rpo_blocks[1].has_label);
    EXPECT_TRUE(step_alt1.cfg.rpo_blocks[4].has_label);
    EXPECT_FALSE(step_alt1.cfg.rpo_blocks[3].has_label);
    VerifyCandidatePreAgainstPost(step_alt1.cfg, post, o2, "accept_fn_seg1_alt1");
  }

  // 2) Single segment with 3 eligible blocks (`{1, 2, 0}` before B3 `L1`) where
  //    `candidate_accept_fn` rejects `S0 = {1}` and accepts `S1 = {2}` and `S2 = {0}`:
  //    `alt == 0` picks `S1 = {2}`, `alt == 1` clears `S1` and picks `S2 = {0}` cleanly!
  {
    RtlControlFlowGraph pre3;
    pre3.pass = RtlPassKind::kCse2;
    pre3.sideband.max_regno = 76;
    pre3.rpo_blocks.resize(4);
    for (size_t b = 0; b < 4; ++b) {
      pre3.rpo_blocks[b].id = static_cast<uint32_t>(b);
    }
    pre3.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))");
    pre3.rpo_blocks[0].successors = {3, 1};
    pre3.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (eq (reg:SI 5 a1) (const_int 0)) (label_ref L1) (pc)))");
    pre3.rpo_blocks[1].successors = {3, 2};
    pre3.rpo_blocks[2].has_label = true;  // Unreferenced `L0`.
    pre3.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 1))");
    pre3.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    pre3.rpo_blocks[2].has_trailing_barrier = true;
    pre3.rpo_blocks[3].has_label = true;  // Targeted `L1`.
    pre3.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 2))");
    pre3.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    pre3.rpo_blocks[3].has_trailing_barrier = true;

    const RtlControlFlowGraph post3 = RunLiveGccFindBasicBlocks(pre3, o2);
    ASSERT_EQ(post3.rpo_blocks.size(), 4u);

    auto reject_b1 = [](const RtlControlFlowGraph& cand) { return !cand.rpo_blocks[1].has_label; };
    const StageStepOutput step0 = InvertFindBasicBlocksWithChoices(post3, o2, {}, {}, reject_b1);
    ASSERT_TRUE(step0.ok) << step0.conflict.reason;
    ASSERT_EQ(step0.choice_points.size(), 1u);
    EXPECT_EQ(step0.choice_points[0].num_alternatives, 2u);
    EXPECT_FALSE(step0.cfg.rpo_blocks[1].has_label);
    EXPECT_TRUE(step0.cfg.rpo_blocks[2].has_label);
    EXPECT_FALSE(step0.cfg.rpo_blocks[0].has_label);
    VerifyCandidatePreAgainstPost(step0.cfg, post3, o2, "three_elig_alt0_s1");

    StageAssignments asgn;
    asgn[step0.choice_points[0].choice_id] = 1;
    const StageStepOutput step1 = InvertFindBasicBlocksWithChoices(post3, o2, asgn, {}, reject_b1);
    ASSERT_TRUE(step1.ok) << step1.conflict.reason;
    EXPECT_FALSE(step1.cfg.rpo_blocks[1].has_label);
    EXPECT_FALSE(step1.cfg.rpo_blocks[2].has_label);
    EXPECT_TRUE(step1.cfg.rpo_blocks[0].has_label);
    VerifyCandidatePreAgainstPost(step1.cfg, post3, o2, "three_elig_alt1_s2");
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

// =============================================================================
// 6. Held-Out Blind Corpus Verification (Checkpoint F3 — 18 Functions x 7 = 126)
// =============================================================================

void AppendBlindFbbF3Category1(std::vector<RoundTripTestCase>* out) {
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFbbF3DeadBlocksAfterReturn",
      .function_name = "BlindFbbF3DeadBlocksAfterReturn",
      .original_c = R"(
extern s32 Bf3s41AuditLog(s32 code, s32 val);

s32 BlindFbbF3DeadBlocksAfterReturn(s32 x, s32 y, s32 mode, s32 *out_val) {
    s32 acc;
    s32 p;
    s32 q;
    s32 dead_ctr;
    acc = x * 3 + y;
    if (mode < 0) {
        acc = Bf3s41AuditLog(1, acc);
        if (out_val != 0) {
            *out_val = acc;
        }
        return acc - 1;
        acc = acc + 99;
        if (y > 4) {
            acc = Bf3s41AuditLog(90, acc + y);
        } else {
            acc = acc ^ 0x55;
        }
        acc = acc * 2;
    }
    p = x + 11;
    q = x + 11;
    if (p != q) {
        if ((y & 1) != 0) {
            acc = Bf3s41AuditLog(91, p);
        } else {
            acc = acc + q * 5;
        }
        acc = acc - 13;
    }
    if (mode == 0) {
        acc = acc + Bf3s41AuditLog(2, y);
        goto lbl_finish;
    } else {
        acc = acc ^ Bf3s41AuditLog(3, x);
        goto lbl_finish;
    }
    dead_ctr = mode + 5;
lbl_dead_cycle:
    if (dead_ctr > 0) {
        acc = acc + dead_ctr * 7;
        dead_ctr = dead_ctr - 1;
        goto lbl_dead_cycle;
    }
    acc = Bf3s41AuditLog(92, acc);
lbl_finish:
    if (out_val != 0) {
        *out_val = acc;
    }
    return acc;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFbbF3DeadTailsAfterBreakContinue",
      .function_name = "BlindFbbF3DeadTailsAfterBreakContinue",
      .original_c = R"(
struct Bf3s41Packet {
    s32 tag;
    s32 payload;
    u32 flags;
};

extern s32 Bf3s41PacketCheck(const struct Bf3s41Packet *pkt, s32 seq);

s32 BlindFbbF3DeadTailsAfterBreakContinue(const struct Bf3s41Packet *pkts, s32 count, s32 limit) {
    s32 i;
    s32 acc;
    s32 u;
    s32 v;
    s32 dead_n;
    acc = 0;
    if (pkts == 0 || count <= 0) {
        return -1;
        acc = limit * 4;
        if (acc > 0) {
            acc = acc - 7;
        } else {
            acc = acc + 7;
        }
        return acc;
    }
    if (count > 64) {
        count = 64;
    }
    for (i = 0; i < count; i++) {
        s32 checked;
        checked = Bf3s41PacketCheck(&pkts[i], i);
        if ((pkts[i].flags & 1u) != 0u) {
            acc = acc + checked;
            continue;
            acc = acc - 101;
            if (checked > 10) {
                acc = acc ^ pkts[i].payload;
            } else {
                acc = acc + pkts[i].tag;
            }
            checked = checked + 1;
        }
        if (pkts[i].tag < 0) {
            acc = acc - pkts[i].payload;
            break;
            acc = acc + Bf3s41PacketCheck(&pkts[i], 999);
            if ((pkts[i].flags & 4u) != 0u) {
                acc = acc * 3;
            } else {
                acc = acc - 5;
            }
        }
        if (pkts[i].tag == 77) {
            return acc + checked;
            acc = acc ^ 0x1234;
            if (limit > 0) {
                acc = acc + limit;
            }
        }
        acc = acc + pkts[i].payload + checked;
        if (acc > limit) {
            acc = acc - (limit >> 1);
            goto lbl_after_loop;
        }
    }
    u = acc + 7;
    v = acc + 7;
    if (u != v) {
        if ((limit & 2) != 0) {
            acc = acc + u * 3;
        } else {
            acc = acc - v * 2;
        }
    }
    goto lbl_after_loop;
    dead_n = count;
lbl_dead_spin:
    if (dead_n > 0) {
        acc = (acc ^ dead_n) + 19;
        dead_n = dead_n - 1;
        goto lbl_dead_spin;
    }
    acc = acc + 404;
lbl_after_loop:
    if ((acc & 1) != 0) {
        acc = acc + limit;
    } else {
        acc = acc - (limit & 15);
    }
    return acc;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFbbF3RedundantJumpBridgeChain",
      .function_name = "BlindFbbF3RedundantJumpBridgeChain",
      .original_c = R"(
struct Bf3s41Frame {
    s32 header;
    s32 body;
    s32 crc;
    u32 flags;
};

extern s32 Bf3s41StageHook(s32 stage, s32 acc, u32 flags);

s32 BlindFbbF3RedundantJumpBridgeChain(struct Bf3s41Frame *fr, s32 steps, s32 seed) {
    s32 acc;
    s32 i;
    s32 p;
    s32 q;
    s32 dead_k;
    s64 sum64;
    if (fr == 0) {
        return -2;
    }
    acc = fr->header ^ seed;
    sum64 = (s64)fr->body + (s64)seed;
    if ((fr->flags & 1u) != 0u) {
        acc = Bf3s41StageHook(1, acc + fr->body, fr->flags);
        goto lbl_stage2;
    } else {
        acc = Bf3s41StageHook(1, acc - fr->crc, fr->flags ^ 1u);
        goto lbl_stage2;
    }
    dead_k = steps;
lbl_dead_bridge1:
    if (dead_k > 0) {
        acc = acc + dead_k * 3;
        dead_k = dead_k - 1;
        goto lbl_dead_bridge1;
    }
    acc = Bf3s41StageHook(91, acc, 0u);
lbl_stage2:
    sum64 = sum64 + ((s64)acc << 2);
    p = seed + 23;
    q = seed + 23;
    if (p == q) {
        acc = acc + Bf3s41StageHook(2, (s32)(sum64 & 0xffff), fr->flags);
        goto lbl_stage3;
    }
    if (fr->crc != 0) {
        acc = acc ^ fr->crc;
    } else {
        acc = acc + 511;
    }
    dead_k = 4;
lbl_dead_bridge2:
    if (dead_k > 0) {
        sum64 = sum64 + (s64)dead_k;
        dead_k = dead_k - 1;
        goto lbl_dead_bridge2;
    }
lbl_stage3:
    if (steps > 16) {
        steps = 16;
    }
    for (i = 0; i < steps; i++) {
        acc = acc + ((fr->body >> (i & 7)) ^ i);
        sum64 = sum64 + (s64)acc;
        if ((acc & 31) == 17) {
            fr->crc = acc;
            break;
            acc = Bf3s41StageHook(93, acc, fr->flags);
            if (i > 3) {
                sum64 = sum64 - 77;
            }
        }
    }
    goto lbl_epilogue;
    fr->header = acc ^ 0x7f;
    if (fr->body < 0) {
        return -9;
        acc = acc + 1234;
    }
lbl_epilogue:
    fr->crc = (s32)(sum64 ^ (s64)acc);
    return fr->crc + Bf3s41StageHook(4, acc, fr->flags);
}
)",
  });
}

void AppendBlindFbbF3Category2(std::vector<RoundTripTestCase>* out) {
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFbbF3UnreachableIfZeroNestedLoops",
      .function_name = "BlindFbbF3UnreachableIfZeroNestedLoops",
      .original_c = R"(
extern s32 Bf3s41MixRow(s32 row, s32 sum);

s32 BlindFbbF3UnreachableIfZeroNestedLoops(s32 *buf, s32 rows, s32 cols, s32 seed) {
    s32 r;
    s32 c;
    s32 total;
    s32 p;
    s32 q;
    total = seed;
    if (buf == 0 || rows <= 0 || cols <= 0) {
        return seed ^ 0x33;
    }
    if (rows > 8) {
        rows = 8;
    }
    if (cols > 8) {
        cols = 8;
    }
    for (r = 0; r < rows; r++) {
        s32 row_sum;
        row_sum = 0;
        c = 0;
        while (c < cols) {
            s32 val;
            val = buf[r * cols + c] + (r ^ c);
            row_sum = row_sum + val;
            buf[r * cols + c] = row_sum;
            c = c + 1;
        }
        total = total + Bf3s41MixRow(r, row_sum);
    }
    if (0) {
        r = 0;
        while (r < rows) {
            for (c = 0; c < cols; c++) {
                total = total + buf[r * cols + c] * 3;
                if ((total & 7) == 5) {
                    break;
                }
            }
            r = r + 1;
        }
    }
    p = seed + 17;
    q = seed + 17;
    if (p != q) {
        r = rows;
        do {
            for (c = 0; c < cols; c++) {
                total = (total ^ c) + p;
                if (c == 3) {
                    continue;
                }
                total = Bf3s41MixRow(r, total);
            }
            r = r - 1;
        } while (r > 0);
    }
    for (r = 0; r < rows; r++) {
        total = total ^ buf[r * cols];
    }
    return total;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFbbF3DeadLabeledLoopAfterReturn",
      .function_name = "BlindFbbF3DeadLabeledLoopAfterReturn",
      .original_c = R"(
extern s32 Bf3s41SampleEval(s32 idx, f32 gain);

s32 BlindFbbF3DeadLabeledLoopAfterReturn(const s32 *samples, s32 n, f32 gain, s32 mode) {
    s32 i;
    s32 j;
    s32 acc;
    s32 dead_i;
    f32 energy;
    acc = 0;
    energy = gain;
    if (samples == 0 || n <= 0) {
        return -1;
        dead_i = 4;
        do {
            s32 inner;
lbl_dead_body:
            for (inner = 0; inner < 5; inner++) {
                acc = acc + inner * 3;
            }
            dead_i = dead_i - 1;
            if (dead_i > 2) {
                goto lbl_dead_body;
            }
        } while (dead_i > 0);
        return acc;
    }
    if (n > 32) {
        n = 32;
    }
    for (i = 0; i < n; i++) {
        j = 0;
        while (j < 4) {
            s32 s;
            s = samples[i] + j;
            energy = energy + (f32)s * 0.25f;
            if ((s & 3) == 1) {
                acc = acc + Bf3s41SampleEval(i, energy);
                j = j + 1;
                continue;
                acc = acc - 500;
                for (dead_i = 0; dead_i < 3; dead_i++) {
                    acc = acc ^ dead_i;
                }
            }
            if ((s & 7) == 6) {
                acc = acc ^ s;
                break;
                energy = energy * 2.0f;
                acc = acc + 777;
            }
            acc = acc + s;
            j = j + 1;
        }
    }
    if (mode > 0) {
        acc = acc + (s32)energy;
        goto lbl_post_dead;
    } else {
        acc = acc - (s32)energy;
        goto lbl_post_dead;
    }
    dead_i = n;
lbl_dead_while:
    while (dead_i > 0) {
        s32 k;
        for (k = 0; k < 4; k++) {
            acc = acc + Bf3s41SampleEval(dead_i + k, energy);
        }
        dead_i = dead_i - 1;
        if (dead_i == 2) {
            goto lbl_dead_while;
        }
    }
lbl_post_dead:
    return acc + Bf3s41SampleEval(n, energy);
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFbbF3LiveLoopUnreachableTails",
      .function_name = "BlindFbbF3LiveLoopUnreachableTails",
      .original_c = R"(
struct Bf3s41GridStats {
    s32 active_cells;
    s32 max_val;
    f32 energy;
    u32 checksum;
};

extern s32 Bf3s41CellWeight(s32 r, s32 c, s32 v);

s32 BlindFbbF3LiveLoopUnreachableTails(const s32 *grid, s32 rows, s32 cols, struct Bf3s41GridStats *st) {
    s32 r;
    s32 c;
    s32 pass;
    s32 active;
    s32 max_v;
    u32 csum;
    f32 energy;
    if (grid == 0 || st == 0 || rows <= 0 || cols <= 0) {
        return -1;
    }
    if (rows > 8) {
        rows = 8;
    }
    if (cols > 8) {
        cols = 8;
    }
    active = 0;
    max_v = -32768;
    csum = 0x13579bdfu;
    energy = 0.5f;
    for (r = 0; r < rows; r++) {
        s32 a;
        s32 b;
        c = 0;
        while (c < cols) {
            s32 val;
            val = grid[r * cols + c];
            if (val < -10000) {
                st->active_cells = active;
                st->max_val = max_v;
                st->energy = energy;
                st->checksum = csum;
                return -2;
                pass = 0;
                do {
                    csum = csum ^ (u32)(pass * 17);
                    pass = pass + 1;
                } while (pass < 6);
            }
            pass = 0;
            do {
                s32 w;
                w = Bf3s41CellWeight(r, c, val + pass);
                if (w > max_v) {
                    max_v = w;
                }
                energy = energy + (f32)(w & 255) * 0.125f;
                csum = (csum << 3) ^ (csum >> 5) ^ (u32)w;
                if ((w & 15) == 0) {
                    active = active + 1;
                    break;
                    csum = csum + 99u;
                    energy = energy - 1.0f;
                }
                if ((w & 3) == 2) {
                    pass = pass + 1;
                    continue;
                    {
                        s32 dk;
                        dk = 3;
lbl_dead_inner_tail:
                        if (dk > 0) {
                            csum = csum ^ (u32)dk;
                            dk = dk - 1;
                            goto lbl_dead_inner_tail;
                        }
                        for (dk = 0; dk < 4; dk++) {
                            active = active + dk;
                        }
                    }
                }
                active = active + (w & 1);
                pass = pass + 1;
            } while (pass < 3);
            c = c + 1;
        }
        a = r + 3;
        b = r + 3;
        if (a != b) {
            s32 dc;
            dc = cols;
            while (dc > 0) {
                csum = csum + (u32)Bf3s41CellWeight(r, dc, a);
                dc = dc - 1;
            }
        }
    }
    st->active_cells = active;
    st->max_val = max_v;
    st->energy = energy;
    st->checksum = csum;
    return active + max_v + (s32)energy;
}
)",
  });
}

void AppendBlindFbbF3Category3(std::vector<RoundTripTestCase>* out) {
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFbbF3LoopLabeledDenseSwitch",
      .function_name = "BlindFbbF3LoopLabeledDenseSwitch",
      .original_c = R"(
extern s32 Bf3s41OpHelper(s32 op, s32 a, s32 b);

s32 BlindFbbF3LoopLabeledDenseSwitch(const u8 *ops, s32 len, s32 init_a, s32 init_b) {
    s32 i;
    s32 a;
    s32 b;
    s32 op;
    s32 retries;
    a = init_a;
    b = init_b;
    retries = 0;
    if (ops == 0 || len <= 0) {
        return a ^ b;
    }
    if (len > 48) {
        len = 48;
    }
    i = 0;
    while (i < len) {
        op = (s32)(ops[i] & 15u);
        if ((a & 31) == 3) {
            op = (op + 1) & 15;
            goto lbl_sw_hdr;
        }
        b = b + i;
lbl_sw_hdr:
        switch (op) {
            case 0:
                a = a + b + 1;
                break;
            case 1:
                a = a - b;
                break;
                a = a + 777;
                b = b ^ 0x11;
            case 2:
                a = a ^ (b << 1);
            case 3:
                b = b + (a & 255);
                break;
            case 4:
                a = Bf3s41OpHelper(4, a, b);
                break;
            case 5:
                b = Bf3s41OpHelper(5, b, a);
                break;
                if (a > 0) {
                    b = b - 19;
                } else {
                    b = b + 19;
                }
            case 6:
                a = (a >> 1) + b;
                break;
            case 7:
                a = a + 13;
            case 8:
                b = b ^ (a + 7);
                break;
            case 9:
                if (retries < 3) {
                    retries = retries + 1;
                    op = (op + retries) & 15;
                    goto lbl_sw_hdr;
                }
                a = a + retries;
                break;
            case 10:
                b = b * 3;
            case 11:
                a = a ^ b;
                break;
            case 12:
                if ((b & 63) == 42) {
                    return a + b;
                    a = Bf3s41OpHelper(99, a, b);
                    if (b < 0) {
                        a = a - 3;
                    }
                }
                a = a + 29;
                break;
            case 13:
                a = Bf3s41OpHelper(13, a ^ i, b + i);
                break;
            default:
                b = b + 1;
                a = a ^ 0x5a;
                break;
        }
        i = i + 1;
    }
    return a + b;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFbbF3UnreachableInnerSwitchTable",
      .function_name = "BlindFbbF3UnreachableInnerSwitchTable",
      .original_c = R"(
extern s32 Bf3s41RouteEvent(s32 kind, s32 a, s32 b);

s32 BlindFbbF3UnreachableInnerSwitchTable(const u8 *events, s32 count, s32 key) {
    s32 i;
    s32 acc;
    s32 state;
    acc = key;
    state = 0;
    if (events == 0 || count <= 0) {
        return key;
    }
    if (count > 40) {
        count = 40;
    }
    for (i = 0; i < count; i++) {
        s32 ev;
        s32 sub;
        ev = (s32)(events[i] % 12u);
        sub = (s32)((events[i] >> 2) % 10u);
        switch (ev) {
            case 0:
                acc = acc + state + 5;
                state = (state + 1) & 7;
                break;
            case 1:
                acc = acc ^ 0x3c;
            case 2:
                state = state + 2;
                acc = acc + state;
                break;
            case 3:
                acc = Bf3s41RouteEvent(3, acc, state);
                break;
                acc = acc - 999;
            case 4:
                acc = acc + Bf3s41RouteEvent(4, state, i);
                goto lbl_skip_dead_sw;
                switch (sub) {
                    case 0: acc = acc + 10; break;
                    case 1: acc = acc + 20; break;
                    case 2: acc = acc + 30; break;
                    case 3: acc = acc + 40; break;
                    case 4:
                    {
                        s32 dk;
                        dk = 4;
lbl_dead_case_loop:
                        if (dk > 0) {
                            acc = acc ^ dk;
                            dk = dk - 1;
                            goto lbl_dead_case_loop;
                        }
                    }
                    break;
                    case 5: acc = acc - 50; break;
                    case 6: acc = acc - 60; break;
                    case 7: acc = acc ^ 70; break;
                    case 8: acc = acc ^ 80; break;
                    case 9: acc = Bf3s41RouteEvent(99, acc, sub); break;
                    default: acc = acc + 1; break;
                }
lbl_skip_dead_sw:
                state = state ^ 3;
                break;
            case 5:
                acc = (acc << 1) - state;
                break;
            case 6:
                acc = acc + (i * 7);
                break;
            case 7:
                state = Bf3s41RouteEvent(7, acc, i) & 15;
                break;
            case 8:
            {
                s32 p;
                s32 q;
                p = key + 9;
                q = key + 9;
                if (p != q) {
                    switch (sub) {
                        case 0: acc = acc + 101; break;
                        case 1: acc = acc + 102; break;
                        case 2: acc = acc + 103; break;
                        case 3: acc = acc + 104; break;
                        case 4: acc = acc + 105; break;
                        case 5: acc = acc + 106; break;
                        case 6: acc = acc + 107; break;
                        case 7: acc = acc + 108; break;
                        case 8: acc = acc + 109; break;
                        case 9: acc = Bf3s41RouteEvent(98, acc, p); break;
                        default: acc = acc - 1; break;
                    }
                }
                acc = acc + state * 3;
                break;
            }
            case 9:
                acc = acc - (state << 2);
                break;
            case 10:
                acc = Bf3s41RouteEvent(10, acc, key);
                break;
            case 11:
                state = (state + acc) & 31;
                break;
            default:
                acc = acc ^ key;
                break;
        }
    }
    return acc + state;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFbbF3DualDenseSwitchDecoder",
      .function_name = "BlindFbbF3DualDenseSwitchDecoder",
      .original_c = R"(
struct Bf3s41Decoder {
    s32 acc;
    s32 mode;
    s64 total;
    f32 scale;
    u32 err_mask;
};

extern s32 Bf3s41DecodeAux(s32 op, s32 arg);

s32 BlindFbbF3DualDenseSwitchDecoder(struct Bf3s41Decoder *dec, const u8 *stream, s32 n) {
    s32 i;
    s32 op;
    s32 retry_cnt;
    s32 dead_m;
    if (dec == 0 || stream == 0 || n <= 0) {
        return -1;
    }
    if (n > 48) {
        n = 48;
    }
    retry_cnt = 0;
    for (i = 0; i < n; i++) {
        op = (s32)(stream[i] & 15u);
lbl_redecode:
        switch (op) {
            case 0:
                dec->acc = dec->acc + 3;
                break;
            case 1:
                dec->acc = dec->acc - 5;
                dec->mode = (dec->mode + 1) % 11;
                break;
                if (dec->acc < 0) {
                    dec->err_mask = dec->err_mask | 0x80u;
                }
            case 2:
                dec->total = dec->total + (s64)dec->acc;
                break;
            case 3:
                dec->scale = dec->scale + 0.5f;
                break;
            case 4:
            case 5:
                dec->acc = Bf3s41DecodeAux(op, dec->acc + i);
                break;
            case 6:
                dec->acc = dec->acc ^ 0x1f;
            case 7:
                dec->total = dec->total + (s64)(dec->acc * 2);
                break;
            case 8:
                dec->mode = (dec->mode + 3) % 11;
                continue;
                dec->acc = dec->acc + 444;
                if (dec->mode > 5) {
                    dec->mode = 0;
                }
            case 9:
                dec->scale = dec->scale * 0.75f + 1.0f;
                break;
            case 10:
                dec->err_mask = dec->err_mask | (u32)(1u << (i & 7));
                break;
            case 11:
                dec->acc = dec->acc + (s32)(dec->total & 255);
                break;
            case 12:
                dec->acc = Bf3s41DecodeAux(12, dec->mode);
                break;
            case 13:
                dec->total = dec->total - (s64)(i + 1);
                break;
            case 14:
                if (retry_cnt < 2) {
                    retry_cnt = retry_cnt + 1;
                    op = (op + 3 + retry_cnt) & 15;
                    goto lbl_redecode;
                }
                dec->acc = dec->acc + retry_cnt;
                break;
            case 15:
                dec->acc = dec->acc ^ (s32)dec->scale;
                break;
            default:
                dec->err_mask = dec->err_mask | 1u;
                break;
        }
    }
    goto lbl_post_pass;
    dead_m = 3;
lbl_dead_post:
    if (dead_m > 0) {
        dec->acc = dec->acc + dead_m * 11;
        dead_m = dead_m - 1;
        goto lbl_dead_post;
    }
lbl_post_pass:
    switch (dec->mode < 0 ? 0 : (dec->mode % 11)) {
        case 0: dec->acc = dec->acc + 11; break;
        case 1: dec->acc = dec->acc + 22; break;
        case 2: dec->acc = dec->acc - 33; break;
        case 3: dec->total = dec->total + 100; break;
        case 4: dec->scale = dec->scale + 2.0f; break;
        case 5: dec->acc = Bf3s41DecodeAux(55, dec->acc); break;
        case 6: dec->err_mask = dec->err_mask ^ 0xaa00u; break;
        case 7: dec->acc = dec->acc ^ (s32)(dec->total & 0xfff); break;
        case 8: dec->total = dec->total << 1; break;
        case 9: dec->acc = dec->acc + (s32)dec->scale; break;
        case 10: dec->acc = Bf3s41DecodeAux(60, (s32)dec->err_mask); break;
        default: dec->acc = dec->acc + 1; break;
    }
    return dec->acc + (s32)(dec->total & 0xffff);
}
)",
  });
}

void AppendBlindFbbF3Category4(std::vector<RoundTripTestCase>* out) {
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFbbF3ComputedGotoSmallDispatch",
      .function_name = "BlindFbbF3ComputedGotoSmallDispatch",
      .original_c = R"(
extern s32 Bf3s41SmallTrap(s32 state, s32 op);

s32 BlindFbbF3ComputedGotoSmallDispatch(const u8 *ops, s32 count, s32 seed) {
    static void * const bf3s41_small_tbl[3] = {
        &&lbl_add,
        &&lbl_xor,
        &&lbl_mul
    };
    void *exit_target;
    s32 i;
    s32 acc;
    s32 op;
    acc = seed;
    i = 0;
    exit_target = &&lbl_halt;
    if (ops == 0 || count <= 0) {
        goto *exit_target;
    }
    if (count > 32) {
        count = 32;
    }
    if ((seed & 1) != 0) {
        exit_target = &&lbl_trap;
    }
lbl_next:
    if (i >= count) {
        goto *exit_target;
    }
    op = (s32)(ops[i] % 3u);
    i = i + 1;
    goto *bf3s41_small_tbl[op];
lbl_add:
    acc = acc + i * 5 + 3;
    goto lbl_next;
lbl_xor:
    acc = (acc ^ (i * 11)) + 1;
    goto lbl_next;
lbl_mul:
    acc = (acc & 0x7fff) * 3 - i;
    goto lbl_next;
lbl_trap:
    acc = Bf3s41SmallTrap(acc, i);
lbl_halt:
    return acc;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFbbF3ComputedGotoVmInterpreter",
      .function_name = "BlindFbbF3ComputedGotoVmInterpreter",
      .original_c = R"(
struct Bf3s41VmState {
    s32 regs[8];
    s64 wide_acc;
    f32 f_acc;
    f64 d_acc;
    u32 flags;
    s32 pc;
};

extern s32 Bf3s41VmSyscall(struct Bf3s41VmState *vm, s32 op, s32 arg);

s32 BlindFbbF3ComputedGotoVmInterpreter(struct Bf3s41VmState *vm, const u8 *code, s32 code_len, s32 budget) {
    static void * const bf3s41_vm_tbl[6] = {
        &&lbl_op_load,
        &&lbl_op_alu,
        &&lbl_op_fpu,
        &&lbl_op_wide,
        &&lbl_op_call,
        &&lbl_op_halt
    };
    s32 op;
    s32 r_idx;
    if (vm == 0 || code == 0 || code_len <= 0) {
        return -1;
    }
    if (budget > 64) {
        budget = 64;
    }
    if (budget <= 0) {
        goto lbl_op_halt;
    }
    if (vm->pc < 0 || vm->pc >= code_len) {
        vm->pc = 0;
    }
    op = (s32)(code[vm->pc] % 6u);
    goto *bf3s41_vm_tbl[op];
lbl_op_load:
    r_idx = (vm->pc + (s32)code[vm->pc]) & 7;
    vm->regs[r_idx] = vm->regs[r_idx] + (s32)code[vm->pc] + 7;
    vm->flags = vm->flags ^ (u32)(1u << r_idx);
    vm->pc = vm->pc + 1;
    budget = budget - 1;
    if (budget <= 0 || vm->pc >= code_len) {
        goto lbl_op_halt;
    }
    op = (s32)(code[vm->pc] % 6u);
    goto *bf3s41_vm_tbl[op];
    vm->regs[0] = vm->regs[0] + 12345;
lbl_op_alu:
    r_idx = vm->pc & 7;
    vm->regs[r_idx] = (vm->regs[r_idx] ^ vm->regs[(r_idx + 1) & 7]) + 13;
    vm->pc = vm->pc + 1;
    budget = budget - 1;
    if (budget <= 0 || vm->pc >= code_len) {
        goto lbl_op_halt;
    }
    op = (s32)(code[vm->pc] % 6u);
    goto *bf3s41_vm_tbl[op];
lbl_op_fpu:
    r_idx = vm->pc & 7;
    vm->f_acc = vm->f_acc + (f32)(vm->regs[r_idx] & 255) * 0.5f;
    vm->d_acc = vm->d_acc + (f64)vm->f_acc * 0.25;
    vm->pc = vm->pc + 1;
    budget = budget - 1;
    if (budget <= 0 || vm->pc >= code_len) {
        goto lbl_op_halt;
    }
    op = (s32)(code[vm->pc] % 6u);
    goto *bf3s41_vm_tbl[op];
lbl_op_wide:
    r_idx = vm->pc & 7;
    vm->wide_acc = vm->wide_acc + ((s64)vm->regs[r_idx] << 3) - (s64)budget;
    vm->flags = vm->flags | 0x100u;
    vm->pc = vm->pc + 1;
    budget = budget - 1;
    if (budget <= 0 || vm->pc >= code_len) {
        goto lbl_op_halt;
    }
    op = (s32)(code[vm->pc] % 6u);
    goto *bf3s41_vm_tbl[op];
lbl_op_call:
    r_idx = vm->pc & 7;
    vm->regs[r_idx] = Bf3s41VmSyscall(vm, (s32)code[vm->pc], vm->regs[r_idx]);
    vm->pc = vm->pc + 1;
    budget = budget - 1;
    if (budget <= 0 || vm->pc >= code_len) {
        goto lbl_op_halt;
    }
    op = (s32)(code[vm->pc] % 6u);
    goto *bf3s41_vm_tbl[op];
lbl_op_halt:
    return vm->regs[0] + (s32)(vm->wide_acc & 0xffff) + (s32)vm->d_acc;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFbbF3RegLabelFallthroughDispatch",
      .function_name = "BlindFbbF3RegLabelFallthroughDispatch",
      .original_c = R"(
extern s32 Bf3s41TraceStep(s32 tag, s32 val);

s32 BlindFbbF3RegLabelFallthroughDispatch(s32 mode, s32 count, s32 seed) {
    void *next_target;
    void *slot_targets[2];
    s32 acc;
    s32 iter;
    s32 sel;
    acc = seed;
    iter = 0;
    if (count > 24) {
        count = 24;
    }
    slot_targets[0] = &&lbl_only_b;
    slot_targets[1] = &&lbl_only_c;
    if ((mode & 3) == 0) {
        next_target = &&lbl_only_a;
    } else if ((mode & 3) == 1) {
        next_target = &&lbl_only_b;
    } else if ((mode & 3) == 2) {
        next_target = &&lbl_only_c;
    } else {
        next_target = &&lbl_only_d;
    }
    if (count <= 0) {
        goto lbl_finish;
    }
    goto *next_target;
lbl_only_a:
    acc = Bf3s41TraceStep(1, acc + iter);
    iter = iter + 1;
    if (iter < count) {
        sel = (acc + mode) & 1;
        goto *slot_targets[sel];
    }
    goto lbl_finish;
lbl_only_b:
    acc = acc ^ (iter * 13 + 7);
    iter = iter + 1;
lbl_fall_join:
    acc = Bf3s41TraceStep(2, acc);
    if (iter < count) {
        if ((acc & 2) != 0) {
            next_target = &&lbl_only_c;
        } else {
            next_target = &&lbl_only_d;
        }
        goto *next_target;
    }
    goto lbl_finish;
lbl_only_c:
    acc = acc + 19;
    iter = iter + 1;
    if ((acc & 4) != 0) {
        acc = acc - 5;
    } else {
        acc = acc + 11;
    }
lbl_only_d:
    acc = Bf3s41TraceStep(4, acc ^ mode);
    iter = iter + 1;
    if (iter < count) {
        slot_targets[0] = &&lbl_only_a;
        slot_targets[1] = &&lbl_only_b;
        goto *slot_targets[iter & 1];
    }
lbl_finish:
    return acc + iter;
}
)",
  });
}

void AppendBlindFbbF3Category5(std::vector<RoundTripTestCase>* out) {
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFbbF3IrreducibleTwoEntryLoop",
      .function_name = "BlindFbbF3IrreducibleTwoEntryLoop",
      .original_c = R"(
extern s32 Bf3s41FoldPair(s32 a, s32 b);

s32 BlindFbbF3IrreducibleTwoEntryLoop(s32 a, s32 b, s32 n, s32 entry_sel) {
    s32 acc;
    s32 steps;
    acc = a ^ b;
    steps = n;
    if (steps > 32) {
        steps = 32;
    }
    if (steps <= 0) {
        goto lbl_shared_exit;
    }
    if ((entry_sel & 1) != 0) {
        goto lbl_entry_b;
    }
lbl_entry_a:
    acc = Bf3s41FoldPair(acc, a + steps);
    a = a + 3;
lbl_entry_b:
    acc = acc ^ (b + steps * 2);
    b = b - 1;
    steps = steps - 1;
    if (steps > 0) {
        if ((acc & 3) == 0) {
            goto lbl_entry_a;
        }
        if ((acc & 3) == 1) {
            goto lbl_entry_b;
        }
    }
lbl_unused_mid:
    if ((entry_sel & 2) != 0) {
        s32 inner_steps;
        inner_steps = 6;
        if ((acc & 4) != 0) {
            goto lbl_inner_y;
        }
lbl_inner_x:
        acc = acc + Bf3s41FoldPair(a, inner_steps);
lbl_inner_y:
        acc = acc ^ (inner_steps * 9);
        inner_steps = inner_steps - 1;
        if (inner_steps > 0) {
            goto lbl_inner_x;
        }
        goto lbl_shared_exit;
    }
lbl_consec_a:
lbl_consec_b:
    acc = acc + a - b;
lbl_shared_exit:
    return acc + Bf3s41FoldPair(a, b);
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFbbF3GotoRetryCleanupLadder",
      .function_name = "BlindFbbF3GotoRetryCleanupLadder",
      .original_c = R"(
extern s32 Bf3s41Acquire(s32 kind, s32 id);
extern void Bf3s41Release(s32 kind, s32 handle);
extern s32 Bf3s41ProcessRes(s32 h0, s32 h1, s32 h2, s32 h3);

s32 BlindFbbF3GotoRetryCleanupLadder(s32 id, s32 flags, s32 max_retries) {
    s32 h0;
    s32 h1;
    s32 h2;
    s32 h3;
    s32 retries;
    s32 rc;
    h0 = -1;
    h1 = -1;
    h2 = -1;
    h3 = -1;
    retries = 0;
    rc = 0;
    if (max_retries > 4) {
        max_retries = 4;
    }
lbl_unused_top:
lbl_retry:
    h0 = Bf3s41Acquire(0, id + retries);
    if (h0 < 0) {
        rc = -10;
        goto lbl_err_a;
    }
lbl_empty_a: ;
    h1 = Bf3s41Acquire(1, h0 ^ flags);
    if (h1 < 0) {
        rc = -11;
        goto lbl_cleanup_0;
    }
    h2 = Bf3s41Acquire(2, h1 + id);
    if (h2 < 0) {
        rc = -12;
        goto lbl_cleanup_1;
    }
lbl_unused_retry:
    h3 = Bf3s41Acquire(3, h2 ^ retries);
    if (h3 < 0) {
        rc = -13;
        goto lbl_cleanup_2;
    }
lbl_empty_b: ;
    rc = Bf3s41ProcessRes(h0, h1, h2, h3);
    if (rc == -99 && retries < max_retries) {
        Bf3s41Release(3, h3);
        Bf3s41Release(2, h2);
        Bf3s41Release(1, h1);
        Bf3s41Release(0, h0);
        h0 = -1;
        h1 = -1;
        h2 = -1;
        h3 = -1;
        retries = retries + 1;
        goto lbl_retry;
    }
    if (rc < 0) {
        goto lbl_drop_all_1;
    }
    if (rc == 0 && (flags & 8) != 0) {
        rc = 1;
        goto lbl_drop_all_2;
    }
    rc = rc + (flags & 7);
lbl_drop_all_1:
lbl_drop_all_2:
    Bf3s41Release(3, h3);
lbl_cleanup_2:
    Bf3s41Release(2, h2);
lbl_cleanup_1:
    Bf3s41Release(1, h1);
lbl_cleanup_0:
    Bf3s41Release(0, h0);
lbl_err_a:
lbl_err_b:
    if (rc < 0) {
        rc = rc - retries;
    }
lbl_unused_exit:
    return rc;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFbbF3CrossJumpedDiamondChain",
      .function_name = "BlindFbbF3CrossJumpedDiamondChain",
      .original_c = R"(
extern s32 Bf3s41Combine(s32 x, s32 y, s32 z);

s32 BlindFbbF3CrossJumpedDiamondChain(s32 x, s32 y, s32 z, s32 mask) {
    s32 acc;
    s32 st_budget;
    acc = x;
    st_budget = 10;
    if ((mask & 1) != 0) {
        goto lbl_st_alt;
    }
lbl_st_init:
    acc = acc + y;
    if (acc < 0) {
        goto lbl_err_tail;
    }
lbl_st_scan:
    acc = Bf3s41Combine(acc, y, st_budget);
    st_budget = st_budget - 1;
    if (st_budget <= 0) {
        goto lbl_st_done;
    }
    if ((acc & 3) == 1) {
        goto lbl_st_fix;
    }
lbl_st_alt:
    acc = acc ^ (z + st_budget);
    st_budget = st_budget - 1;
    if (st_budget > 0 && (acc & 1) != 0) {
        goto lbl_st_scan;
    }
    goto lbl_st_done;
lbl_st_fix:
    acc = acc + 17;
    if ((acc & 7) == 0) {
        goto lbl_err_tail;
    }
    goto lbl_st_alt;
lbl_st_done:
    if ((mask & 2) != 0) {
        acc = acc + 5;
        acc = Bf3s41Combine(acc, x, 1);
    } else {
        acc = acc - 5;
        acc = Bf3s41Combine(acc, x, 1);
    }
    if ((mask & 4) != 0) {
        acc = acc ^ 0x22;
        y = y + 3;
        acc = Bf3s41Combine(acc, y, 2);
    } else {
        acc = acc + 0x22;
        y = y + 3;
        acc = Bf3s41Combine(acc, y, 2);
    }
lbl_orphan_mid:
    if ((mask & 8) != 0) {
        if (acc == 0) {
            goto lbl_err_tail;
        }
        acc = acc + z;
    } else {
        if (acc == 0) {
            goto lbl_err_tail;
        }
        acc = acc - z;
    }
    if ((mask & 16) != 0) {
        acc = Bf3s41Combine(acc + 1, y, z);
    } else {
        acc = Bf3s41Combine(acc + 1, y, z);
    }
lbl_join_1:
lbl_join_2:
    if ((mask & 32) != 0) {
        acc = acc + 9;
        z = z ^ 7;
    } else {
        acc = acc - 9;
        z = z ^ 7;
    }
    if ((mask & 64) != 0) {
        return acc + z;
    } else {
        return acc - z;
    }
lbl_err_tail:
    return Bf3s41Combine(-1, acc, mask);
}
)",
  });
}

void AppendBlindFbbF3Category6a(std::vector<RoundTripTestCase>* out) {
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFbbF3LargeFrameSwitchVolatileKernel",
      .function_name = "BlindFbbF3LargeFrameSwitchVolatileKernel",
      .original_c = R"(
struct Bf3s41IoCtx {
    volatile u32 *mmio;
    s32 (*hook6)(s32, s32, s32, s32, s32, s32);
    s64 accum64;
    f32 gain;
    f64 bias;
    char tag;
};

extern s32 Bf3s41DirectSeven(s32 a0, s32 a1, s32 a2, s32 a3, s32 a4, s32 a5, s32 a6);
static volatile u32 bf3s41_k1_status = 0;

s32 BlindFbbF3LargeFrameSwitchVolatileKernel(struct Bf3s41IoCtx *ctx, const u8 *ops, s32 n, s32 seed) {
    u8 work_buf[36864];
    volatile s32 fence_val;
    s32 i;
    s32 j;
    s32 acc;
    s32 retries;
    s32 op;
    s32 ch_val;
    s32 p;
    s32 q;
    u64 mix64;
    f32 fsum;
    f64 dsum;
    if (ctx == 0 || ops == 0 || n <= 0) {
        return -1;
    }
    if (n > 24) {
        n = 24;
    }
    for (i = 0; i < 64; i++) {
        work_buf[i] = (u8)((seed + i) & 255);
        work_buf[33000 + i] = (u8)((seed ^ (i * 3)) & 255);
    }
    fence_val = seed;
    acc = seed;
    retries = 0;
    mix64 = (u64)(u32)seed;
    fsum = ctx->gain;
    dsum = ctx->bias;
    ch_val = (s32)ctx->tag;
    if (ch_val < 0) {
        acc = acc - ch_val;
    } else {
        acc = acc + ch_val;
    }
lbl_k1_unused_a:
    for (i = 0; i < n; i++) {
        op = (s32)(ops[i] % 12u);
        j = 0;
        while (j < 2) {
            s32 lo_idx;
            s32 hi_idx;
            lo_idx = (i + j) & 63;
            hi_idx = 33000 + ((i * 2 + j) & 63);
            acc = acc + (s32)work_buf[lo_idx] - (s32)work_buf[hi_idx];
            work_buf[lo_idx] = (u8)(acc & 255);
            j = j + 1;
        }
lbl_k1_sw:
        switch (op) {
            case 0:
                if (ctx->mmio != 0) {
                    u32 reg_v;
                    reg_v = *ctx->mmio;
                    *ctx->mmio = reg_v ^ (u32)acc;
                    acc = acc + (s32)(reg_v & 0xffu);
                }
                break;
            case 1:
                bf3s41_k1_status = bf3s41_k1_status + 1u;
                fence_val = fence_val + acc;
                break;
                acc = acc + 9999;
            case 2:
                mix64 = mix64 + ((u64)(u32)acc << 4);
            case 3:
                ctx->accum64 = ctx->accum64 + (s64)mix64;
                break;
            case 4:
                fsum = fsum + (f32)(acc & 511) * 0.25f;
                dsum = dsum + (f64)fsum * 0.5;
                break;
            case 5:
                acc = Bf3s41DirectSeven(acc, i, op, seed, (s32)work_buf[i & 63], (s32)work_buf[33000 + (i & 63)], fence_val);
                break;
            case 6:
                if (ctx->hook6 != 0) {
                    acc = ctx->hook6(acc, i, seed, op, (s32)fsum, fence_val);
                }
                break;
            case 7:
                if (retries < 2) {
                    retries = retries + 1;
                    op = (op + retries) % 12;
                    goto lbl_k1_sw;
                }
                acc = acc ^ retries;
                break;
            case 8:
                work_buf[33000 + (i & 63)] = (u8)((acc ^ i) & 255);
                break;
            case 9:
                if (acc == -77777) {
                    goto lbl_k1_err;
                }
                acc = acc + (s32)(bf3s41_k1_status & 63u);
                break;
            case 10:
                mix64 = mix64 ^ ((u64)(u32)work_buf[33000 + (i & 63)] << 8);
                break;
            case 11:
                acc = acc + (s32)dsum;
                break;
            default:
                acc = acc ^ 0x44;
                break;
        }
    }
    p = seed + 31;
    q = seed + 31;
    if (p != q) {
        s32 dead_i;
        for (dead_i = 0; dead_i < 8; dead_i++) {
            acc = acc + (s32)work_buf[33000 + dead_i];
        }
    }
    goto lbl_k1_done;
    acc = acc - 555;
lbl_k1_unused_b:
lbl_k1_err:
    bf3s41_k1_status = bf3s41_k1_status | 0x8000u;
    acc = acc - 100;
lbl_k1_done:
    ctx->gain = fsum;
    ctx->bias = dsum;
    return acc + (s32)(ctx->accum64 & 0xffff) + fence_val;
}
)",
  });
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFbbF3AllocaIrreducibleVmKernel",
      .function_name = "BlindFbbF3AllocaIrreducibleVmKernel",
      .original_c = R"(
struct Bf3s41DynCtx {
    volatile s16 *port;
    f32 (*fp_cb6)(s32, s32, s32, s32, f32, f32);
    s32 limit;
    u32 mask;
};

extern s64 Bf3s41WideSeven(s32 a0, s32 a1, s32 a2, s32 a3, s32 a4, s32 a5, s64 a6);
extern volatile u32 bf3s41_k2_gp_reg;

s32 BlindFbbF3AllocaIrreducibleVmKernel(struct Bf3s41DynCtx *ctx, const u8 *prog, s32 n, s32 seed) {
    static void * const bf3s41_k2_tbl[4] = {
        &&lbl_k2_d0,
        &&lbl_k2_d1,
        &&lbl_k2_d2,
        &&lbl_k2_d3
    };
    void *dyn_next;
    s32 *dyn_buf;
    s32 dyn_mask;
    s32 dyn_len;
    s32 i;
    s32 step;
    s32 acc;
    s32 retries;
    s32 dead_c;
    s64 wide;
    f32 fval;
    f64 dval;
    if (ctx == 0 || prog == 0 || n <= 0) {
        return -1;
    }
    dyn_mask = ((n & 1) != 0) ? 15 : 7;
    dyn_len = dyn_mask + 1;
    dyn_buf = (s32 *)__builtin_alloca((u32)(dyn_len * 4));
    for (i = 0; i < dyn_len; i++) {
        dyn_buf[i] = seed + i * 5;
    }
    acc = seed;
    wide = (s64)seed;
    fval = 1.25f;
    dval = 0.5;
    retries = 0;
    if (n > 20) {
        n = 20;
    }
lbl_k2_retry:
    for (i = 0; i < n; i++) {
        s32 op;
        step = 0;
        op = (s32)(prog[i] % 10u);
        do {
            s32 slot;
            slot = (i + step) & dyn_mask;
            switch (op) {
                case 0:
                    dyn_buf[slot] = dyn_buf[slot] + acc;
                    break;
                case 1:
                    if (ctx->port != 0) {
                        acc = acc + (s32)(*ctx->port);
                        *ctx->port = (s16)(acc & 0x7fff);
                    }
                    break;
                case 2:
                    wide = Bf3s41WideSeven(acc, i, step, dyn_buf[slot], ctx->limit, (s32)ctx->mask, wide);
                    acc = acc + (s32)(wide & 0xffff);
                    break;
                case 3:
                    if (ctx->fp_cb6 != 0) {
                        fval = ctx->fp_cb6(acc, i, step, dyn_buf[slot], fval, (f32)dval);
                        dval = dval + (f64)fval * 0.125;
                    }
                    break;
                case 4:
                    bf3s41_k2_gp_reg = bf3s41_k2_gp_reg ^ (u32)dyn_buf[slot];
                    acc = acc + (s32)(bf3s41_k2_gp_reg & 255u);
                    break;
                case 5:
                    acc = acc ^ (dyn_buf[slot] >> 1);
                    break;
                    acc = acc + 4321;
                case 6:
                    wide = wide + ((s64)acc << 2) - (s64)slot;
                    break;
                case 7:
                    fval = fval * 0.5f + (f32)(slot + 1);
                    break;
                case 8:
                    acc = acc - dyn_buf[slot];
                    break;
                case 9:
                    if (acc > ctx->limit && retries < 2) {
                        retries = retries + 1;
                        acc = acc >> 1;
                        goto lbl_k2_retry;
                    }
                    acc = acc + 7;
                    break;
                default:
                    acc = acc ^ 1;
                    break;
            }
            if ((acc & 31) == 19) {
                break;
                acc = acc - 888;
            }
            step = step + 1;
        } while (step < 2);
    }
    step = 4;
    if ((seed & 1) != 0) {
        goto lbl_k2_irr_b;
    }
lbl_k2_irr_a:
    acc = acc + dyn_buf[step & dyn_mask];
lbl_k2_irr_b:
    acc = acc ^ (step * 7);
    step = step - 1;
    if (step > 0 && (acc & 1) != 0) {
        goto lbl_k2_irr_a;
    }
lbl_k2_unused_1:
    dyn_next = &&lbl_k2_regonly;
    if ((ctx->mask & 1u) != 0u) {
        goto *dyn_next;
    }
    goto *bf3s41_k2_tbl[(u32)acc & 3u];
lbl_k2_d0:
    acc = acc + 11;
    goto lbl_k2_join;
lbl_k2_d1:
    acc = acc - 13;
    goto lbl_k2_join;
lbl_k2_d2:
    wide = wide + 29;
    goto lbl_k2_join;
lbl_k2_d3:
    fval = fval + 2.0f;
    goto lbl_k2_join;
lbl_k2_regonly:
    acc = acc ^ 0x555;
lbl_k2_join:
    goto lbl_k2_exit;
    dead_c = 5;
lbl_k2_dead_cyc:
    if (dead_c > 0) {
        acc = acc + dead_c;
        dead_c = dead_c - 1;
        goto lbl_k2_dead_cyc;
    }
lbl_k2_unused_2:
lbl_k2_exit:
    return acc + (s32)(wide & 0xffff) + (s32)fval + (s32)dval;
}
)",
  });
}

void AppendBlindFbbF3Category6b(std::vector<RoundTripTestCase>* out) {
  out->push_back(RoundTripTestCase{
      .test_name = "BlindFbbF3HybridLargeFramePipeKernel",
      .function_name = "BlindFbbF3HybridLargeFramePipeKernel",
      .original_c = R"(
struct Bf3s41PipeCtx {
    volatile u32 *ctrl;
    s32 (*emit7)(s32, s32, s32, s32, s32, s32, s32);
    const char *flags_str;
    s32 len;
    f32 rate;
    f64 offset;
};

extern s32 Bf3s41CommitEight(s32 a0, s32 a1, s32 a2, s32 a3, s32 a4, s32 a5, s32 a6, s32 a7);
static volatile u32 bf3s41_k3_epoch = 0;
extern u32 bf3s41_k3_small_cfg;

s32 BlindFbbF3HybridLargeFramePipeKernel(struct Bf3s41PipeCtx *ctx, const u8 *cmds, s32 count, s32 seed) {
    s32 ring_buf[8704];
    void *sub_pc;
    s32 i;
    s32 k;
    s32 acc;
    s32 op;
    s32 retries;
    s32 dead_n;
    s32 p;
    s32 q;
    s64 acc64;
    f32 f_acc;
    f64 d_acc;
    if (ctx == 0 || cmds == 0 || count <= 0) {
        return -1;
    }
    if (count > 24) {
        count = 24;
    }
    for (i = 0; i < 32; i++) {
        ring_buf[i] = seed + i;
        ring_buf[8400 + i] = seed ^ (i * 7);
    }
    acc = seed;
    acc64 = (s64)seed;
    f_acc = ctx->rate;
    d_acc = ctx->offset;
    retries = 0;
    if (ctx->flags_str != 0 && ctx->len > 0) {
        s32 flen;
        flen = ctx->len;
        if (flen > 16) {
            flen = 16;
        }
        for (i = 0; i < flen; i++) {
            s32 ch;
            ch = (s32)ctx->flags_str[i];
            if (ch < 0) {
                acc = acc - ch;
            } else {
                acc = acc + ch;
            }
        }
    }
lbl_k3_orphan_a:
    for (i = 0; i < count; i++) {
        op = (s32)(cmds[i] % 14u);
        k = 0;
        while (k < 2) {
            s32 hi;
            hi = 8400 + ((i + k) & 31);
            ring_buf[i & 31] = ring_buf[i & 31] + ring_buf[hi];
            acc = acc ^ ring_buf[i & 31];
            k = k + 1;
        }
lbl_k3_sw_hdr:
        switch (op) {
            case 0:
                acc = acc + ring_buf[i & 31];
                break;
            case 1:
                acc = acc - ring_buf[8400 + (i & 31)];
                break;
                acc = acc + 6543;
            case 2:
                bf3s41_k3_epoch = bf3s41_k3_epoch + 1u;
            case 3:
                acc = acc + (s32)(bf3s41_k3_small_cfg & 255u);
                break;
            case 4:
                if (ctx->ctrl != 0) {
                    u32 cv;
                    cv = *ctx->ctrl;
                    *ctx->ctrl = cv + (u32)acc;
                    acc = acc ^ (s32)cv;
                }
                break;
            case 5:
                acc64 = acc64 + ((s64)acc << 3) + (s64)ring_buf[8400 + (i & 31)];
                break;
            case 6:
                f_acc = f_acc + (f32)(acc & 127) * 0.5f;
                d_acc = d_acc + (f64)f_acc * 0.25;
                break;
            case 7:
                acc = Bf3s41CommitEight(acc, i, op, seed, ring_buf[i & 31], ring_buf[8400 + (i & 31)], (s32)bf3s41_k3_epoch, (s32)bf3s41_k3_small_cfg);
                break;
            case 8:
                if (ctx->emit7 != 0) {
                    acc = ctx->emit7(acc, i, op, ring_buf[i & 31], ring_buf[8400 + (i & 31)], (s32)f_acc, seed);
                }
                break;
            case 9:
                if (retries < 2) {
                    retries = retries + 1;
                    op = (op + retries + 1) % 14;
                    goto lbl_k3_sw_hdr;
                }
                acc = acc + retries * 5;
                break;
            case 10:
                ring_buf[8400 + (i & 31)] = acc ^ i;
                break;
            case 11:
                acc64 = acc64 - (s64)(i * 19);
                break;
            case 12:
                if (acc == -12345) {
                    goto lbl_k3_fail;
                }
                acc = acc + 37;
                break;
            case 13:
                acc = acc + (s32)d_acc;
                break;
            default:
                acc = acc ^ 0x99;
                break;
        }
    }
    k = 4;
    if ((seed & 2) != 0) {
        goto lbl_k3_irr_2;
    }
lbl_k3_irr_1:
    acc = acc + ring_buf[k & 31];
lbl_k3_irr_2:
    acc = acc ^ ring_buf[8400 + (k & 31)];
    k = k - 1;
    if (k > 0 && (acc & 3) != 0) {
        goto lbl_k3_irr_1;
    }
    if ((acc & 3) == 0) {
        sub_pc = &&lbl_k3_sub_a;
    } else if ((acc & 3) == 1) {
        sub_pc = &&lbl_k3_sub_b;
    } else if ((acc & 3) == 2) {
        sub_pc = &&lbl_k3_sub_c;
    } else {
        sub_pc = &&lbl_k3_sub_d;
    }
    goto *sub_pc;
lbl_k3_sub_a:
    acc = acc + 101;
    goto lbl_k3_after_sub;
lbl_k3_sub_b:
    acc = acc ^ 202;
lbl_k3_sub_fall:
    acc = acc + (s32)(bf3s41_k3_small_cfg & 15u);
    goto lbl_k3_after_sub;
lbl_k3_sub_c:
    acc64 = acc64 + 303;
lbl_k3_sub_d:
    f_acc = f_acc + 1.5f;
lbl_k3_after_sub:
    p = seed + 41;
    q = seed + 41;
    if (p != q) {
        s32 dl;
        for (dl = 0; dl < 6; dl++) {
            acc = acc + ring_buf[dl];
        }
    }
    goto lbl_k3_done;
    dead_n = 3;
lbl_k3_dead_bridge:
    if (dead_n > 0) {
        acc = acc ^ dead_n;
        dead_n = dead_n - 1;
        goto lbl_k3_dead_bridge;
    }
lbl_k3_orphan_b:
lbl_k3_fail:
lbl_k3_fail_alias:
    acc = acc - 999;
lbl_k3_done:
    ctx->rate = f_acc;
    ctx->offset = d_acc;
    return acc + (s32)(acc64 & 0xffff) + (s32)bf3s41_k3_epoch;
}
)",
  });
}

const std::vector<RoundTripTestCase>& GetBlindHeldOutFbbF3Cases() {
  static const auto* const k_expanded_cases = []() {
    std::vector<RoundTripTestCase> base_cases;
    base_cases.reserve(18);
    AppendBlindFbbF3Category1(&base_cases);
    AppendBlindFbbF3Category2(&base_cases);
    AppendBlindFbbF3Category3(&base_cases);
    AppendBlindFbbF3Category4(&base_cases);
    AppendBlindFbbF3Category5(&base_cases);
    AppendBlindFbbF3Category6a(&base_cases);
    AppendBlindFbbF3Category6b(&base_cases);
    const auto& profiles = GetRoundTripCompilerFlagProfiles();
    auto* expanded = new std::vector<RoundTripTestCase>();
    expanded->reserve(base_cases.size() * profiles.size());
    for (const RoundTripTestCase& base_case : base_cases) {
      for (const RoundTripCompilerFlagProfile& profile : profiles) {
        RoundTripTestCase tc = base_case;
        tc.test_name = absl::StrCat(base_case.test_name, "_", profile.suffix);
        tc.options.c_flags = profile.c_flags;
        expanded->push_back(std::move(tc));
      }
    }
    return expanded;
  }();
  return *k_expanded_cases;
}

class InvertFindBasicBlocksBlindHeldOutF3Test
    : public InvertFindBasicBlocksTest,
      public ::testing::WithParamInterface<RoundTripTestCase> {
 protected:
  // Traces live KMC GCC 2.7.2 compilation from C89/GNU89 source through every RTL
  // subfunction boundary up to and including Stage 8 `SubfunctionId::kFindBasicBlocks`,
  // capturing both `pre_state` and `post_state`.
  static SubfunctionBoundarySnapshot TraceUpToFindBasicBlocks(const RoundTripTestCase& tc) {
    static constexpr std::string_view kBaseTypesPreamble = R"(
typedef signed char s8;
typedef unsigned char u8;
typedef signed short s16;
typedef unsigned short u16;
typedef signed int s32;
typedef unsigned int u32;
typedef signed long long s64;
typedef unsigned long long u64;
typedef float f32;
typedef double f64;
typedef struct { u8 b[4]; } UnalignedWord;
typedef struct { u8 b[6]; } UnalignedBlock6;
typedef struct { u8 b[8]; } UnalignedBlock8;
typedef struct { u8 b[12]; } UnalignedBlock12;
typedef struct { u8 b[16]; } UnalignedBlock16;
)";
    std::string full_source = absl::StrCat(kBaseTypesPreamble, "\n");
    if (!tc.options.extra_types_header.empty()) {
      absl::StrAppend(&full_source, tc.options.extra_types_header, "\n");
    }
    absl::StrAppend(&full_source, tc.original_c);

    ctx->BeginFunction("harness_init");
    hooks->ApplyCompilationProfile({2, tc.options.c_flags, {}});
    GRegclassInit();

    RtlControlFlowGraph current_cfg =
        hooks->CompileCSourceToInitialRtlCfg(full_source, tc.function_name, tc.options.c_flags);
    SubfunctionBoundarySnapshot fbb_snap;
    for (SubfunctionId sub_id : gcc_harness::AllSubfunctionIds()) {
      if (sub_id == SubfunctionId::kInstantiateVirtualRegs) {
        continue;
      }
      SubfunctionBoundarySnapshot snap =
          hooks->ExecuteSubfunctionBoundary(sub_id, current_cfg, {}, 2, tc.options.c_flags, {});
      current_cfg = snap.post_state;
      if (sub_id == SubfunctionId::kFindBasicBlocks) {
        fbb_snap = std::move(snap);
        break;
      }
    }
    return fbb_snap;
  }
};

TEST_P(InvertFindBasicBlocksBlindHeldOutF3Test, BlindHeldOutF3ForwardParityAndRightInverse) {
  const RoundTripTestCase& tc = GetParam();
  const SubfunctionBoundarySnapshot fbb_snap = TraceUpToFindBasicBlocks(tc);
  const CompilationProfile profile{
      .optimize_level = fbb_snap.optimize_level,
      .c_flags = fbb_snap.c_flags,
      .gp_symbol_sizes = fbb_snap.gp_symbol_sizes,
  };
  ASSERT_EQ(fbb_snap.subfunction_id, SubfunctionId::kFindBasicBlocks)
      << tc.test_name << " missing kFindBasicBlocks snapshot";
  ASSERT_FALSE(fbb_snap.pre_state.rpo_blocks.empty())
      << tc.test_name << " empty pre_state (cc1 compile failure?)";
  ASSERT_FALSE(fbb_snap.post_state.rpo_blocks.empty()) << tc.test_name << " empty post_state";

  // (A) Forward parity: `VerifyFindBasicBlocksReplay` against both `fbb_snap.post_state`
  //     and live `RunFindBasicBlocks()`.
  const flow_model::FindBasicBlocksReplayResult fwd_snap =
      flow_model::VerifyFindBasicBlocksReplay(fbb_snap.pre_state, fbb_snap.post_state, profile);
  EXPECT_TRUE(fwd_snap.exact_rtl_match)
      << tc.test_name << " [fwd snap RTL]: " << fwd_snap.first_diff_detail;
  EXPECT_TRUE(fwd_snap.exact_sideband_match)
      << tc.test_name << " [fwd snap sideband]: " << fwd_snap.sideband_diff_detail;

  const RtlControlFlowGraph live_post = RunLiveGccFindBasicBlocks(fbb_snap.pre_state, profile);
  ASSERT_FALSE(live_post.rpo_blocks.empty()) << tc.test_name << " empty live_post";
  const flow_model::FindBasicBlocksReplayResult fwd_live =
      flow_model::VerifyFindBasicBlocksReplay(fbb_snap.pre_state, live_post, profile);
  EXPECT_TRUE(fwd_live.exact_rtl_match)
      << tc.test_name << " [fwd live RTL]: " << fwd_live.first_diff_detail;
  EXPECT_TRUE(fwd_live.exact_sideband_match)
      << tc.test_name << " [fwd live sideband]: " << fwd_live.sideband_diff_detail;
  const RtlCfgPassComparison live_vs_snap = live_post.CompareAgainst(fbb_snap.post_state);
  EXPECT_TRUE(live_vs_snap.MatchesExactly())
      << tc.test_name << " [live vs snap]: " << live_vs_snap.mismatch_detail;
  ExpectFullSidebandAndAddrVecEqual(live_post, fbb_snap.post_state,
                                    absl::StrCat(tc.test_name, " [live vs snap]"));

  // (B) Right-inverse parity: BOTH `VerifySubfunctionBoundaryRightInverse` AND
  //     `VerifyFindBasicBlocksRightInverse` + exact 12-field sideband & `addr_vec_targets`.
  const RightInverseResult boundary_res = verifier->VerifySubfunctionBoundaryRightInverse(fbb_snap);
  EXPECT_TRUE(boundary_res.matches)
      << tc.test_name << " [ri boundary]: " << boundary_res.diff_detail;

  hooks->ApplyCompilationProfile(profile);
  const RightInverseResult direct_res =
      verifier->VerifyFindBasicBlocksRightInverse(fbb_snap.post_state);
  EXPECT_TRUE(direct_res.matches) << tc.test_name << " [ri direct]: " << direct_res.diff_detail;

  // (C) Choice points (`InvertFindBasicBlocksWithChoices`), identity provenance,
  //     and live GCC replay of EVERY exposed `alt >= 1` choice point.
  const StageStepOutput step0 = InvertFindBasicBlocksWithChoices(fbb_snap.post_state, profile, {});
  EXPECT_TRUE(step0.ok) << tc.test_name << " [with_choices]: " << step0.conflict.reason;
  if (step0.ok) {
    EXPECT_EQ(step0.cfg.pass, RtlPassKind::kCse2) << tc.test_name;
    ASSERT_EQ(step0.output_block_to_input_blocks.size(), fbb_snap.post_state.rpo_blocks.size())
        << tc.test_name << " provenance size";
    for (size_t b = 0; b < fbb_snap.post_state.rpo_blocks.size(); ++b) {
      EXPECT_EQ(step0.output_block_to_input_blocks[b], (absl::btree_set<size_t>{b}))
          << tc.test_name << " provenance B" << b;
    }
    const RtlControlFlowGraph replayed = RunLiveGccFindBasicBlocks(step0.cfg, profile);
    ExpectFullSidebandAndAddrVecEqual(replayed, fbb_snap.post_state,
                                      absl::StrCat(tc.test_name, " [ri sideband]"));

    for (const ChoicePoint& cp : step0.choice_points) {
      EXPECT_EQ(cp.stage, PipelineStage::kStage8Flow) << tc.test_name;
      EXPECT_EQ(cp.choice_id >> 56, uint64_t{0x8B}) << tc.test_name;
      EXPECT_GE(cp.num_alternatives, 2u) << tc.test_name;
      for (size_t alt = 1; alt < cp.num_alternatives; ++alt) {
        StageAssignments asgn;
        asgn[cp.choice_id] = alt;
        const StageStepOutput step_alt =
            InvertFindBasicBlocksWithChoices(fbb_snap.post_state, profile, asgn);
        ASSERT_TRUE(step_alt.ok) << tc.test_name << " alt=" << alt << ": "
                                 << step_alt.conflict.reason;
        VerifyCandidatePreAgainstPost(step_alt.cfg, fbb_snap.post_state, profile,
                                      absl::StrCat(tc.test_name, "_alt", alt));
      }
    }
  }

  // (D) Record exact blind exercise metrics.
  int addr_vec_blocks = 0;
  int reg_label_insns = 0;
  int loop_note_count = 0;
  for (const RtlBasicBlock& blk : fbb_snap.pre_state.rpo_blocks) {
    if (!blk.addr_vec_targets.empty()) {
      ++addr_vec_blocks;
    }
    for (const std::string& insn_str : blk.instructions) {
      if (ParseRtlLoopNoteKind(insn_str).has_value()) {
        ++loop_note_count;
        continue;
      }
      auto parsed = ParsePatternAndNotes(insn_str);
      if (parsed.ok()) {
        for (const RtlRegNote& note : parsed->reg_notes) {
          if (note.kind == RtlMachineMode::kRegLabel) {
            ++reg_label_insns;
            break;
          }
        }
      }
    }
  }
  int total_choice_alts = 0;
  for (const ChoicePoint& cp : step0.choice_points) {
    total_choice_alts += static_cast<int>(cp.num_alternatives);
  }

  RecordProperty("opt_level", profile.optimize_level);
  RecordProperty("pre_blocks", static_cast<int>(fbb_snap.pre_state.rpo_blocks.size()));
  RecordProperty("post_blocks", static_cast<int>(fbb_snap.post_state.rpo_blocks.size()));
  RecordProperty("pruned_unreachable_blocks",
                 static_cast<int>(fwd_snap.pruned_unreachable_blocks.size()));
  RecordProperty("deleted_redundant_jumps",
                 static_cast<int>(fwd_snap.deleted_redundant_jumps.size()));
  RecordProperty("choice_points", static_cast<int>(step0.choice_points.size()));
  RecordProperty("choice_alternatives_total", total_choice_alts);
  RecordProperty("addr_vec_blocks", addr_vec_blocks);
  RecordProperty("reg_label_insns", reg_label_insns);
  RecordProperty("loop_note_count", loop_note_count);
}

INSTANTIATE_TEST_SUITE_P(BlindFbbF3HeldOut18, InvertFindBasicBlocksBlindHeldOutF3Test,
                         ::testing::ValuesIn(GetBlindHeldOutFbbF3Cases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

}  // namespace
}  // namespace rom_nom_nom::lifter
