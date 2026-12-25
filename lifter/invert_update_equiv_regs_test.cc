#include "lifter/invert_update_equiv_regs.h"

#include <string>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "core/round_trip_test_cases.h"
#include "core/rtl_cfg.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/right_inverse_verifier.h"
#include "gcc_harness/shared_corpus_trace_loader.h"
#include "gcc_harness/subfunction_inverse_provider.h"
#include "gtest/gtest.h"
#include "lifter/invert_block_alloc.h"
#include "lifter/pass00_final_and_gas.h"
#include "lifter/pass01_dbr_schedule.h"
#include "lifter/pass02_jump2_cross_jump.h"
#include "lifter/pass03_sched2_post_reload.h"
#include "lifter/pass04_greg_reload.h"

namespace rom_nom_nom::lifter {
namespace {

using ::rom_nom_nom::gcc_harness::FunctionCompilationTrace;
using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;
using ::rom_nom_nom::gcc_harness::RightInverseResult;
using ::rom_nom_nom::gcc_harness::RightInverseVerifier;
using ::rom_nom_nom::gcc_harness::SubfunctionBoundarySnapshot;
using ::rom_nom_nom::gcc_harness::SubfunctionId;

// Inverse provider that ONLY wires `InvertUpdateEquivRegs`, leaving all other
// 25 subfunction methods as empty stubs (`SubfunctionInverseProvider` defaults).
class UpdateEquivRegsOnlyInverseProvider final : public gcc_harness::SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertUpdateEquivRegs(const RtlControlFlowGraph& x) const override {
    absl::StatusOr<RtlControlFlowGraph> res = ::rom_nom_nom::lifter::InvertUpdateEquivRegs(x);
    return res.ok() ? *res : RtlControlFlowGraph{};
  }
  RtlControlFlowGraph InvertUpdateEquivRegs(const RtlControlFlowGraph& x,
                                            const CompilationProfile& profile) const override {
    absl::StatusOr<RtlControlFlowGraph> res =
        ::rom_nom_nom::lifter::InvertUpdateEquivRegs(x, profile);
    return res.ok() ? *res : RtlControlFlowGraph{};
  }
};

// Corrupted inverse provider for negative right-inverse verification testing:
// corrupts the first instruction so replaying `kUpdateEquivRegs` fails to match.
class CorruptedUpdateEquivRegsInverseProvider final
    : public gcc_harness::SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertUpdateEquivRegs(const RtlControlFlowGraph& x,
                                            const CompilationProfile& profile) const override {
    absl::StatusOr<RtlControlFlowGraph> res =
        ::rom_nom_nom::lifter::InvertUpdateEquivRegs(x, profile);
    if (!res.ok() || res->rpo_blocks.empty() || res->rpo_blocks[0].instructions.empty()) {
      return RtlControlFlowGraph{};
    }
    res->rpo_blocks[0].instructions[0] = "(set (reg/i:SI 2 v0) (const_int 999))";
    res->rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return *res;
  }
  using SubfunctionInverseProvider::InvertUpdateEquivRegs;
};

class InvertUpdateEquivRegsTest : public ::testing::Test {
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

  static GccContext* ctx;
  static FunctionHooks* hooks;
};

GccContext* InvertUpdateEquivRegsTest::ctx = nullptr;
FunctionHooks* InvertUpdateEquivRegsTest::hooks = nullptr;

// =============================================================================
// Positive Synthetic Right-Inverse Tests
// =============================================================================

TEST_F(InvertUpdateEquivRegsTest, DemotesConstantEquivAndStripsLoadEquivAndHalvesLiveLengths) {
  UpdateEquivRegsOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  ctx->BeginFunction("harness_func");
  hooks->ApplyCompilationProfile({.optimize_level = 2, .c_flags = {"-O2"}});

  RtlControlFlowGraph pre_cfg;
  pre_cfg.pass = RtlPassKind::kSched;
  pre_cfg.rpo_blocks.resize(1);
  pre_cfg.rpo_blocks[0].id = 0;
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 72) (const_int 17)) (expr_list:REG_EQUAL (const_int 17) (nil))");
  pre_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (mem:SI (reg:SI 4 a0)))");
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 73))) "
      "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 73) (nil)))");
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(use (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  pre_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  pre_cfg.sideband.reg_n_sets[72] = 1;
  pre_cfg.sideband.reg_n_sets[73] = 1;
  pre_cfg.sideband.reg_live_length[72] = 3;
  pre_cfg.sideband.reg_live_length[73] = 2;

  const SubfunctionBoundarySnapshot snap =
      hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, pre_cfg);
  ASSERT_EQ(snap.post_state.BlockCount(), 1u);
  EXPECT_EQ(snap.post_state.sideband.reg_live_length.at(72), 6);
  EXPECT_EQ(snap.post_state.sideband.reg_live_length.at(73), 4);

  absl::StatusOr<RtlControlFlowGraph> lifted = InvertUpdateEquivRegs(snap.post_state);
  ASSERT_TRUE(lifted.ok()) << lifted.status();
  EXPECT_EQ(lifted->pass, RtlPassKind::kSched);
  EXPECT_EQ(lifted->sideband.reg_live_length.at(72), 3);
  EXPECT_EQ(lifted->sideband.reg_live_length.at(73), 2);
  EXPECT_EQ(lifted->rpo_blocks[0].instructions[0],
            "(set (reg:SI 72) (const_int 17)) "
            "(expr_list:REG_EQUAL (const_int 17) (nil))");
  EXPECT_EQ(lifted->rpo_blocks[0].instructions[1], "(set (reg:SI 73) (mem:SI (reg:SI 4 a0)))");

  const RightInverseResult res = verifier.VerifyUpdateEquivRegsRightInverse(snap.post_state);
  EXPECT_TRUE(res.matches) << res.diff_detail;

  const RightInverseResult snap_res = verifier.VerifySubfunctionBoundaryRightInverse(snap);
  EXPECT_TRUE(snap_res.matches) << snap_res.diff_detail;
}

TEST_F(InvertUpdateEquivRegsTest,
       StripsStoreDerivedMemEquivAndLoadEquivAcrossNonAliasingStackStore) {
  UpdateEquivRegsOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  ctx->BeginFunction("harness_func");
  hooks->ApplyCompilationProfile({.optimize_level = 2, .c_flags = {"-O2"}});

  RtlControlFlowGraph pre_cfg;
  pre_cfg.pass = RtlPassKind::kSched;
  pre_cfg.rpo_blocks.resize(1);
  pre_cfg.rpo_blocks[0].id = 0;
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 30 fp) (const_int -8))))");
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 30 fp) (const_int -16))) (reg:SI 72)) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))");
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (const_int 5))) "
      "(expr_list:REG_DEAD (reg:SI 73) (nil))");
  pre_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  pre_cfg.sideband.reg_n_sets[72] = 1;
  pre_cfg.sideband.reg_n_sets[73] = 1;
  pre_cfg.sideband.reg_live_length[72] = 3;
  pre_cfg.sideband.reg_live_length[73] = 3;

  const SubfunctionBoundarySnapshot snap =
      hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, pre_cfg);
  ASSERT_EQ(snap.post_state.BlockCount(), 1u);
  EXPECT_EQ(snap.post_state.sideband.reg_live_length.at(72), 3);
  EXPECT_EQ(snap.post_state.sideband.reg_live_length.at(73), 6);

  absl::StatusOr<RtlControlFlowGraph> lifted = InvertUpdateEquivRegs(snap.post_state);
  ASSERT_TRUE(lifted.ok()) << lifted.status();
  EXPECT_EQ(lifted->sideband.reg_live_length.at(72), 3);
  EXPECT_EQ(lifted->sideband.reg_live_length.at(73), 3);
  EXPECT_EQ(lifted->rpo_blocks[0].instructions[1],
            "(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int -8))))");

  const RightInverseResult res = verifier.VerifyUpdateEquivRegsRightInverse(snap.post_state);
  EXPECT_TRUE(res.matches) << res.diff_detail;

  const RightInverseResult snap_res = verifier.VerifySubfunctionBoundaryRightInverse(snap);
  EXPECT_TRUE(snap_res.matches) << snap_res.diff_detail;
}

TEST_F(InvertUpdateEquivRegsTest,
       StripsBothUnchangingLoadEquivAndSubsequentStoreEquivHalvingLiveLengthOnce) {
  UpdateEquivRegsOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  ctx->BeginFunction("harness_func");
  hooks->ApplyCompilationProfile({.optimize_level = 2, .c_flags = {"-O2"}});

  RtlControlFlowGraph pre_cfg;
  pre_cfg.pass = RtlPassKind::kSched;
  pre_cfg.rpo_blocks.resize(1);
  pre_cfg.rpo_blocks[0].id = 0;
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 75) (mem/s/u:SF (plus:SI (reg/v:SI 73) (const_int 8))))");
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SF 75)) "
      "(expr_list:REG_DEAD (reg:SF 75) (nil))");
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(use (reg/v:SI 73)) (expr_list:REG_DEAD (reg/v:SI 73) (nil))");
  pre_cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
  pre_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  pre_cfg.sideband.reg_n_sets[73] = 1;
  pre_cfg.sideband.reg_n_sets[75] = 1;
  pre_cfg.sideband.reg_live_length[73] = 3;
  pre_cfg.sideband.reg_live_length[75] = 2;

  const SubfunctionBoundarySnapshot snap =
      hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, pre_cfg);
  ASSERT_EQ(snap.post_state.BlockCount(), 1u);
  EXPECT_EQ(snap.post_state.sideband.reg_live_length.at(75), 4);

  absl::StatusOr<RtlControlFlowGraph> lifted = InvertUpdateEquivRegs(snap.post_state);
  ASSERT_TRUE(lifted.ok()) << lifted.status();
  EXPECT_EQ(lifted->sideband.reg_live_length.at(75), 2);
  EXPECT_EQ(lifted->rpo_blocks[0].instructions[0],
            "(set (reg:SF 75) (mem/s/u:SF (plus:SI (reg/v:SI 73) (const_int 8))))");

  const RightInverseResult res = verifier.VerifyUpdateEquivRegsRightInverse(snap.post_state);
  EXPECT_TRUE(res.matches) << res.diff_detail;

  const RightInverseResult snap_res = verifier.VerifySubfunctionBoundaryRightInverse(snap);
  EXPECT_TRUE(snap_res.matches) << snap_res.diff_detail;
}

TEST_F(InvertUpdateEquivRegsTest, RestoresDeletedCrossBlockConstantAndStackParamEquivInitInsns) {
  UpdateEquivRegsOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  ctx->BeginFunction("harness_func");
  hooks->ApplyCompilationProfile({.optimize_level = 2, .c_flags = {"-O2"}});

  // Case 1: Cross-block constant equivalence (`reg_equiv_init_insn[72]` deleted in block 0,
  // substituted into block 2).
  RtlControlFlowGraph const_pre_cfg;
  const_pre_cfg.pass = RtlPassKind::kSched;
  const_pre_cfg.rpo_blocks.resize(3);
  const_pre_cfg.rpo_blocks[0].id = 0;
  const_pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 72) (const_int 23)) (expr_list:REG_EQUAL (const_int 23) (nil))");
  const_pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
  const_pre_cfg.rpo_blocks[0].successors = {2, 1};

  const_pre_cfg.rpo_blocks[1].id = 1;
  const_pre_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int 1)))");
  const_pre_cfg.rpo_blocks[1].successors = {2};

  const_pre_cfg.rpo_blocks[2].id = 2;
  const_pre_cfg.rpo_blocks[2].has_label = true;
  const_pre_cfg.rpo_blocks[2].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 5 a1) (reg:SI 72))) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))");
  const_pre_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");

  const SubfunctionBoundarySnapshot const_flow =
      hooks->ExecuteSubfunctionBoundary(SubfunctionId::kPropagateBlock, const_pre_cfg);
  const SubfunctionBoundarySnapshot const_snap =
      hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, const_flow.post_state);
  // Verify `update_equiv_regs` genuinely deleted the `equiv_insn` in block 0!
  ASSERT_EQ(const_snap.post_state.rpo_blocks[0].instructions.size(), 1u);
  EXPECT_EQ(const_snap.post_state.sideband.reg_n_sets.at(72), 1);
  EXPECT_FALSE(const_snap.post_state.sideband.reg_n_refs.contains(72));

  absl::StatusOr<RtlControlFlowGraph> lifted_const = InvertUpdateEquivRegs(const_snap.post_state);
  ASSERT_TRUE(lifted_const.ok()) << lifted_const.status();
  EXPECT_EQ(lifted_const->rpo_blocks[0].instructions.size(), 2u);
  EXPECT_EQ(lifted_const->sideband.reg_n_refs.at(72), 2);
  EXPECT_EQ(lifted_const->sideband.reg_n_deaths.at(72), 1);

  EXPECT_TRUE(verifier.VerifyUpdateEquivRegsRightInverse(const_snap.post_state).matches);
  EXPECT_TRUE(verifier.VerifySubfunctionBoundaryRightInverse(const_snap).matches);

  // Case 2: Cross-block incoming stack-parameter `MEM` equivalence (`assign_parms`)
  // where deleting `equiv_insn` in block 0 collapses block 0 into labeled block 1!
  RtlControlFlowGraph mem_pre_cfg;
  mem_pre_cfg.pass = RtlPassKind::kSched;
  mem_pre_cfg.rpo_blocks.resize(3);
  mem_pre_cfg.rpo_blocks[0].id = 0;
  mem_pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/v:SI 72) (mem:SI (plus:SI (reg:SI 0) (const_int 16)))) "
      "(expr_list:REG_EQUIV (mem:SI (plus:SI (reg:SI 0) (const_int 16))) (nil))");
  mem_pre_cfg.rpo_blocks[0].successors = {1};

  mem_pre_cfg.rpo_blocks[1].id = 1;
  mem_pre_cfg.rpo_blocks[1].has_label = true;
  mem_pre_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))");
  mem_pre_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (pc) (if_then_else (gt:SI (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))");
  mem_pre_cfg.rpo_blocks[1].successors = {1, 2};

  mem_pre_cfg.rpo_blocks[2].id = 2;
  mem_pre_cfg.rpo_blocks[2].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (reg/v:SI 72)) (expr_list:REG_DEAD (reg/v:SI 72) (nil))");
  mem_pre_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");

  const SubfunctionBoundarySnapshot mem_flow =
      hooks->ExecuteSubfunctionBoundary(SubfunctionId::kPropagateBlock, mem_pre_cfg);
  const SubfunctionBoundarySnapshot mem_snap =
      hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, mem_flow.post_state);
  ASSERT_EQ(mem_snap.post_state.BlockCount(), 2u);
  EXPECT_TRUE(mem_snap.post_state.sideband.basic_block_live_at_start.at(0).contains(72));

  absl::StatusOr<RtlControlFlowGraph> lifted_mem = InvertUpdateEquivRegs(mem_snap.post_state);
  ASSERT_TRUE(lifted_mem.ok()) << lifted_mem.status();
  EXPECT_EQ(lifted_mem->BlockCount(), 3u);
  EXPECT_EQ(lifted_mem->sideband.reg_n_refs.at(72), 2);
  EXPECT_EQ(lifted_mem->sideband.reg_n_deaths.at(72), 1);
  // Prepending entry block 0 must shift `(label_ref L0)` -> `(label_ref L1)`
  // inside both `block_asts` and `blk.instructions`.
  EXPECT_NE(lifted_mem->rpo_blocks[1].instructions[1].find("(label_ref L1)"), std::string::npos)
      << lifted_mem->rpo_blocks[1].instructions[1];
  EXPECT_EQ(lifted_mem->rpo_blocks[1].instructions[1].find("(label_ref L0)"), std::string::npos)
      << lifted_mem->rpo_blocks[1].instructions[1];
  // Negative check: when no entry block is prepended (Case 1), the jump target
  // label token in block 0 remains identical to `const_snap.post_state`.
  EXPECT_NE(const_snap.post_state.rpo_blocks[0].instructions[0].find("(label_ref L0)"),
            std::string::npos);
  EXPECT_NE(lifted_const->rpo_blocks[0].instructions[1].find("(label_ref L0)"), std::string::npos)
      << lifted_const->rpo_blocks[0].instructions[1];

  const RightInverseResult mem_res =
      verifier.VerifyUpdateEquivRegsRightInverse(mem_snap.post_state);
  EXPECT_TRUE(mem_res.matches) << mem_res.diff_detail;
  const RightInverseResult mem_snap_res = verifier.VerifySubfunctionBoundaryRightInverse(mem_snap);
  EXPECT_TRUE(mem_snap_res.matches) << mem_snap_res.diff_detail;
}

TEST_F(InvertUpdateEquivRegsTest, PrependEntryBasicBlockShiftsJumpAndRegLabelNotes) {
  // Synthetic post-state where deleted pseudo `72` is live at entry of block 0,
  // triggering `PrependEntryBasicBlock`. Verify `(label_ref L0)`, `(label_ref L1)`,
  // and `REG_LABEL (code_label L0)` all shift by +1, whereas without live-at-entry
  // they remain unshifted.
  RtlControlFlowGraph post_cfg;
  post_cfg.pass = RtlPassKind::kLreg;
  post_cfg.rpo_blocks.resize(2);
  post_cfg.rpo_blocks[0].id = 0;
  post_cfg.rpo_blocks[0].has_label = true;
  post_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1))) "
      "(expr_list:REG_LABEL (code_label L0) (nil))");
  post_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (gt:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
  post_cfg.rpo_blocks[0].successors = {0, 1};

  post_cfg.rpo_blocks[1].id = 1;
  post_cfg.rpo_blocks[1].has_label = true;
  post_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (mem:SI (plus:SI (reg:SI 0) (const_int 16))))");
  post_cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
  post_cfg.sideband.reg_n_sets[72] = 1;
  post_cfg.sideband.basic_block_live_at_start[0] = {72};
  post_cfg.sideband.basic_block_live_at_start[1] = {72};

  absl::StatusOr<RtlControlFlowGraph> shifted = InvertUpdateEquivRegs(post_cfg);
  ASSERT_TRUE(shifted.ok()) << shifted.status();
  ASSERT_EQ(shifted->BlockCount(), 3u);
  EXPECT_NE(shifted->rpo_blocks[1].instructions[0].find("(code_label L1)"), std::string::npos)
      << shifted->rpo_blocks[1].instructions[0];
  EXPECT_NE(shifted->rpo_blocks[1].instructions[1].find("(label_ref L1)"), std::string::npos)
      << shifted->rpo_blocks[1].instructions[1];
  EXPECT_EQ(shifted->rpo_blocks[1].instructions[1].find("(label_ref L0)"), std::string::npos)
      << shifted->rpo_blocks[1].instructions[1];

  // Negative: remove deleted pseudo `72` so no entry block is prepended -> labels stay `L0`.
  RtlControlFlowGraph no_prepend_cfg = post_cfg;
  no_prepend_cfg.sideband.reg_n_sets.clear();
  no_prepend_cfg.sideband.basic_block_live_at_start.clear();
  absl::StatusOr<RtlControlFlowGraph> unshifted = InvertUpdateEquivRegs(no_prepend_cfg);
  ASSERT_TRUE(unshifted.ok()) << unshifted.status();
  ASSERT_EQ(unshifted->BlockCount(), 2u);
  EXPECT_NE(unshifted->rpo_blocks[0].instructions[0].find("(code_label L0)"), std::string::npos)
      << unshifted->rpo_blocks[0].instructions[0];
  EXPECT_NE(unshifted->rpo_blocks[0].instructions[1].find("(label_ref L0)"), std::string::npos)
      << unshifted->rpo_blocks[0].instructions[1];
}

TEST_F(InvertUpdateEquivRegsTest, ReversesMultiInsnOptimizeRegCopy1AndOptimizeRegCopy2) {
  UpdateEquivRegsOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  ctx->BeginFunction("harness_func");
  hooks->ApplyCompilationProfile({.optimize_level = 2, .c_flags = {"-O2"}});

  // 1. Multi-insn `optimize_reg_copy_1` with an intervening unrelated instruction.
  RtlControlFlowGraph copy1_pre;
  copy1_pre.pass = RtlPassKind::kSched;
  copy1_pre.rpo_blocks.resize(1);
  copy1_pre.rpo_blocks[0].id = 0;
  copy1_pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
  copy1_pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 72))");
  copy1_pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (plus:SI (reg:SI 5 a1) (const_int 9)))");
  copy1_pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 72) (reg:SI 74)))");
  copy1_pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 75) (reg:SI 73)))");
  copy1_pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  const SubfunctionBoundarySnapshot copy1_flow =
      hooks->ExecuteSubfunctionBoundary(SubfunctionId::kPropagateBlock, copy1_pre);
  const SubfunctionBoundarySnapshot copy1_snap =
      hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, copy1_flow.post_state);
  absl::StatusOr<RtlControlFlowGraph> copy1_lifted = InvertUpdateEquivRegs(copy1_snap.post_state);
  ASSERT_TRUE(copy1_lifted.ok()) << copy1_lifted.status();
  EXPECT_EQ(copy1_lifted->rpo_blocks[0].instructions[1], "(set (reg:SI 73) (reg:SI 72))");
  EXPECT_TRUE(verifier.VerifyUpdateEquivRegsRightInverse(copy1_snap.post_state).matches);
  EXPECT_TRUE(verifier.VerifySubfunctionBoundaryRightInverse(copy1_snap).matches);

  // 2. `optimize_reg_copy_2`: `(set 73 72) (REG_DEAD 72) ; (set 73 (plus 73 3)) ;
  //    (set 72 73) (REG_DEAD 73)` collapsed into `(set 72 72) ... (set 72 72)`.
  RtlControlFlowGraph copy2_pre;
  copy2_pre.pass = RtlPassKind::kSched;
  copy2_pre.rpo_blocks.resize(1);
  copy2_pre.rpo_blocks[0].id = 0;
  copy2_pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
  copy2_pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 72))");
  copy2_pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int 3)))");
  copy2_pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 73))");
  copy2_pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72))");
  copy2_pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  const SubfunctionBoundarySnapshot copy2_flow =
      hooks->ExecuteSubfunctionBoundary(SubfunctionId::kPropagateBlock, copy2_pre);
  const SubfunctionBoundarySnapshot copy2_snap =
      hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, copy2_flow.post_state);
  EXPECT_EQ(copy2_snap.post_state.rpo_blocks[0].instructions[1], "(set (reg:SI 72) (reg:SI 72))");
  EXPECT_EQ(copy2_snap.post_state.rpo_blocks[0].instructions[3], "(set (reg:SI 72) (reg:SI 72))");

  absl::StatusOr<RtlControlFlowGraph> copy2_lifted = InvertUpdateEquivRegs(copy2_snap.post_state);
  ASSERT_TRUE(copy2_lifted.ok()) << copy2_lifted.status();
  EXPECT_NE(copy2_lifted->rpo_blocks[0].instructions[1], "(set (reg:SI 72) (reg:SI 72))");
  EXPECT_TRUE(verifier.VerifyUpdateEquivRegsRightInverse(copy2_snap.post_state).matches);
  EXPECT_TRUE(verifier.VerifySubfunctionBoundaryRightInverse(copy2_snap).matches);
}

TEST_F(InvertUpdateEquivRegsTest, ReversesHardRegCopy1MultiInsnSpanDestDeathAndClampingAtTwo) {
  UpdateEquivRegsOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  ctx->BeginFunction("harness_func");
  hooks->ApplyCompilationProfile({.optimize_level = 2, .c_flags = {"-O2"}});

  // Case 1: Hard-reg `sregno` (`$a0`, `!SMALL_REGISTER_CLASSES`, `local-alloc.c:712-715`)
  // with a multi-insn span `q in (insn, p]` (`local-alloc.c:755-790`).
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (plus:SI (reg:SI 4 a0) (reg:SI 73)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 74) (reg:SI 72)))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const SubfunctionBoundarySnapshot flow =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kPropagateBlock, pre);
    const SubfunctionBoundarySnapshot snap =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, flow.post_state);
    // Confirm GCC replaced `$a0` -> `72` in BOTH insns 1 and 2 and moved `REG_DEAD a0` to insn 0.
    EXPECT_NE(snap.post_state.rpo_blocks[0].instructions[0].find("REG_DEAD"), std::string::npos);
    EXPECT_EQ(snap.post_state.rpo_blocks[0].instructions[1].find("reg:SI 4"), std::string::npos);
    EXPECT_EQ(snap.post_state.rpo_blocks[0].instructions[2].find("reg:SI 4"), std::string::npos);

    absl::StatusOr<RtlControlFlowGraph> lifted = InvertUpdateEquivRegs(snap.post_state);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    // Both insns in the span `(0, 2]` must revert to `$a0` and `REG_DEAD a0` moves to insn 2.
    EXPECT_EQ(lifted->rpo_blocks[0].instructions[0].find("REG_DEAD"), std::string::npos)
        << lifted->rpo_blocks[0].instructions[0];
    EXPECT_NE(lifted->rpo_blocks[0].instructions[1].find("reg:SI 4"), std::string::npos)
        << lifted->rpo_blocks[0].instructions[1];
    EXPECT_NE(lifted->rpo_blocks[0].instructions[2].find("reg:SI 4"), std::string::npos)
        << lifted->rpo_blocks[0].instructions[2];
    EXPECT_NE(lifted->rpo_blocks[0].instructions[2].find("REG_DEAD"), std::string::npos)
        << lifted->rpo_blocks[0].instructions[2];

    const RightInverseResult res = verifier.VerifyUpdateEquivRegsRightInverse(snap.post_state);
    EXPECT_TRUE(res.matches) << res.diff_detail;
    const RightInverseResult snap_res = verifier.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(snap_res.matches) << snap_res.diff_detail;
  }

  // Case 2 (Negative guard): Hard-reg `$a0` across a `CALL_INSN` cannot be
  // propagated by `optimize_reg_copy_1` (`rtlanal.c:454-465` makes `reg_set_p(hard_reg, call)`
  // true at `local-alloc.c:732`). Verify `InvertUpdateEquivRegs` leaves it untouched.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(parallel [(call (mem:QI (symbol_ref:SI \"ext_fn\")) (const_int 0)) "
        "(clobber (reg:SI 31 ra))])");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 1)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 72)))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const SubfunctionBoundarySnapshot flow =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kPropagateBlock, pre);
    const SubfunctionBoundarySnapshot snap =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, flow.post_state);

    absl::StatusOr<RtlControlFlowGraph> lifted = InvertUpdateEquivRegs(snap.post_state);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_NE(lifted->rpo_blocks[0].instructions[0].find("REG_DEAD"), std::string::npos)
        << lifted->rpo_blocks[0].instructions[0];
    EXPECT_NE(lifted->rpo_blocks[0].instructions[2].find("(reg:SI 72)"), std::string::npos)
        << lifted->rpo_blocks[0].instructions[2];
    const RightInverseResult res = verifier.VerifyUpdateEquivRegsRightInverse(snap.post_state);
    EXPECT_TRUE(res.matches) << res.diff_detail;
    const RightInverseResult snap_res = verifier.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(snap_res.matches) << snap_res.diff_detail;
  }

  // Case 3: Pseudo copy-1 across a `CALL_INSN` with `dest_death` relocation
  // (`local-alloc.c:810-813, 831-832, 842-846`) and multi-insn span `(insn, p]`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 3)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 72))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (plus:SI (reg:SI 73) (const_int 5)))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(parallel [(call (mem:QI (symbol_ref:SI \"ext_fn\")) (const_int 0)) "
        "(clobber (reg:SI 31 ra))])");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 72) (const_int 9)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 76) (plus:SI (reg:SI 72) (reg:SI 75)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 76) (reg:SI 74)))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const SubfunctionBoundarySnapshot flow =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kPropagateBlock, pre);
    const SubfunctionBoundarySnapshot snap =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, flow.post_state);
    // Verify GCC moved `REG_DEAD 73` from insn 2 to insn 5, incremented
    // `reg_live_length[73]` by `d_length=3` and `reg_n_calls_crossed[73]` by `d_n_calls=1`,
    // and decremented `reg_n_calls_crossed[72]` by `n_calls=1`.
    ASSERT_EQ(snap.post_state.sideband.reg_n_calls_crossed.at(73), 1);
    ASSERT_EQ(snap.post_state.sideband.reg_live_length.at(73),
              flow.post_state.sideband.reg_live_length.at(73) + 3);
    EXPECT_EQ(snap.post_state.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 73)"),
              std::string::npos);
    EXPECT_NE(snap.post_state.rpo_blocks[0].instructions[5].find("REG_DEAD (reg:SI 73)"),
              std::string::npos);

    absl::StatusOr<RtlControlFlowGraph> lifted = InvertUpdateEquivRegs(snap.post_state);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_NE(lifted->rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 73)"), std::string::npos)
        << lifted->rpo_blocks[0].instructions[2];
    EXPECT_NE(lifted->rpo_blocks[0].instructions[4].find("(reg:SI 72)"), std::string::npos)
        << lifted->rpo_blocks[0].instructions[4];
    EXPECT_NE(lifted->rpo_blocks[0].instructions[5].find("REG_DEAD (reg:SI 72)"), std::string::npos)
        << lifted->rpo_blocks[0].instructions[5];
    EXPECT_EQ(lifted->sideband.reg_live_length.at(73),
              flow.post_state.sideband.reg_live_length.at(73));
    EXPECT_EQ(lifted->sideband.reg_n_calls_crossed.at(73), 0);
    EXPECT_EQ(lifted->sideband.reg_n_calls_crossed.at(72), 1);

    const RightInverseResult res = verifier.VerifyUpdateEquivRegsRightInverse(snap.post_state);
    EXPECT_TRUE(res.matches) << res.diff_detail;
    const RightInverseResult snap_res = verifier.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(snap_res.matches) << snap_res.diff_detail;
  }

  // Case 4: Clamping at `2` (`local-alloc.c:824-825`) — positive (`== 2`) vs
  // non-vacuous negative guard (`== 1`, impossible output of `optimize_reg_copy_1`).
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 72))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (plus:SI (reg:SI 72) (const_int 2)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 74) (reg:SI 73)))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const SubfunctionBoundarySnapshot flow =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kPropagateBlock, pre);
    const SubfunctionBoundarySnapshot snap =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, flow.post_state);

    // Positive (`reg_live_length[72] == 2`): reverses and replays back to `2`.
    RtlControlFlowGraph clamped_post = snap.post_state;
    clamped_post.sideband.reg_live_length[72] = 2;
    absl::StatusOr<RtlControlFlowGraph> lifted_clamped = InvertUpdateEquivRegs(clamped_post);
    ASSERT_TRUE(lifted_clamped.ok()) << lifted_clamped.status();
    EXPECT_GT(lifted_clamped->sideband.reg_live_length.at(72), 2);
    EXPECT_NE(lifted_clamped->rpo_blocks[0].instructions[2].find("(reg:SI 72)"), std::string::npos)
        << lifted_clamped->rpo_blocks[0].instructions[2];
    const RightInverseResult clamped_res = verifier.VerifyUpdateEquivRegsRightInverse(clamped_post);
    EXPECT_TRUE(clamped_res.matches) << clamped_res.diff_detail;

    // Negative (`reg_live_length[72] == 1 < 2`): MUST NOT reverse (reversing would
    // cause forward `local-alloc.c:824-825` to clamp `reg_live_length[72]` to `2 != 1`).
    RtlControlFlowGraph unclamped_post = snap.post_state;
    unclamped_post.sideband.reg_live_length[72] = 1;
    absl::StatusOr<RtlControlFlowGraph> lifted_unclamped = InvertUpdateEquivRegs(unclamped_post);
    ASSERT_TRUE(lifted_unclamped.ok()) << lifted_unclamped.status();
    EXPECT_EQ(lifted_unclamped->sideband.reg_live_length.at(72), 1);
    EXPECT_NE(lifted_unclamped->rpo_blocks[0].instructions[1].find("REG_DEAD"), std::string::npos);
    const RightInverseResult unclamped_res =
        verifier.VerifyUpdateEquivRegsRightInverse(unclamped_post);
    EXPECT_TRUE(unclamped_res.matches) << unclamped_res.diff_detail;
  }

  // Case 5 (causal pass ordering: `local-alloc.c:990-1000, 1004-1007, 1049-1055`):
  // Hard-reg entry copy `(set 72 a0)` feeds a later load+store pair whose load
  // carries BOTH a Rule B `REG_EQUIV (mem/s:SI (reg:SI 73))` and a Rule A
  // `REG_EQUIV (mem:SI (reg:SI 72))` referencing `72`. Stripping Rule A/B notes
  // BEFORE `ReverseOptimizeRegCopy1` rewrites `72 -> a0` ensures both notes are
  // cleanly stripped and re-synthesized identically by forward GCC.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (mem:SI (reg:SI 72)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (mem/s:SI (reg:SI 73)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 72)) (reg:SI 74))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const SubfunctionBoundarySnapshot flow_snap =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kPropagateBlock, pre);
    const SubfunctionBoundarySnapshot snap =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, flow_snap.post_state);
    ASSERT_NE(snap.post_state.rpo_blocks[0].instructions[2].find("REG_EQUIV (mem:SI (reg:SI 72))"),
              std::string::npos)
        << snap.post_state.rpo_blocks[0].instructions[2];
    ASSERT_NE(
        snap.post_state.rpo_blocks[0].instructions[2].find("REG_EQUIV (mem/s:SI (reg:SI 73))"),
        std::string::npos)
        << snap.post_state.rpo_blocks[0].instructions[2];

    absl::StatusOr<RtlControlFlowGraph> lifted = InvertUpdateEquivRegs(snap.post_state);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(lifted->rpo_blocks[0].instructions[2].find("REG_EQUIV"), std::string::npos)
        << lifted->rpo_blocks[0].instructions[2];
    const RightInverseResult res = verifier.VerifyUpdateEquivRegsRightInverse(snap.post_state);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertUpdateEquivRegsTest, HalvesLiveLengthForInvariantPlusFramePointerRegEquiv) {
  UpdateEquivRegsOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  ctx->BeginFunction("harness_func");
  hooks->ApplyCompilationProfile({.optimize_level = 2, .c_flags = {"-O2"}});

  // Positive (`local-alloc.c:1049, 1058-1064`): pre-existing invariant
  // `REG_EQUIV (plus:SI (reg:SI 30 fp) (const_int -16))` is NOT a constant and NOT
  // a `MEM`, yet GCC still doubles `reg_live_length[72]`.
  RtlControlFlowGraph pre_cfg;
  pre_cfg.pass = RtlPassKind::kSched;
  pre_cfg.rpo_blocks.resize(1);
  pre_cfg.rpo_blocks[0].id = 0;
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 72) (plus:SI (reg:SI 30 fp) (const_int -16))) "
      "(expr_list:REG_EQUIV (plus:SI (reg:SI 30 fp) (const_int -16)) (nil))");
  // Negative control 1: pseudo `73` has no `REG_EQUIV` note -> not doubled / not halved.
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 7))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  // Negative control 2: pseudo `74` has `REG_EQUIV` + `reg_live_length == -1`
  // (`setjmp` sentinel, `local-alloc.c:1058`) -> not doubled / not halved.
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 74) (plus:SI (reg:SI 30 fp) (const_int -24))) "
      "(expr_list:REG_EQUIV (plus:SI (reg:SI 30 fp) (const_int -24)) (nil))");
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 75) (plus:SI (reg:SI 72) (reg:SI 73))) "
      "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 73) (nil)))");
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 75) (reg:SI 74))) "
      "(expr_list:REG_DEAD (reg:SI 75) (expr_list:REG_DEAD (reg:SI 74) (nil)))");
  pre_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  const SubfunctionBoundarySnapshot flow_snap =
      hooks->ExecuteSubfunctionBoundary(SubfunctionId::kPropagateBlock, pre_cfg);
  RtlControlFlowGraph equiv_pre = flow_snap.post_state;
  equiv_pre.sideband.reg_live_length[72] = 4;
  equiv_pre.sideband.reg_live_length[73] = 3;
  equiv_pre.sideband.reg_live_length[74] = -1;

  const SubfunctionBoundarySnapshot snap =
      hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, equiv_pre);
  ASSERT_EQ(snap.post_state.sideband.reg_live_length.at(72), 8);
  ASSERT_EQ(snap.post_state.sideband.reg_live_length.at(73), 3);
  ASSERT_EQ(snap.post_state.sideband.reg_live_length.at(74), -1);

  absl::StatusOr<RtlControlFlowGraph> lifted = InvertUpdateEquivRegs(snap.post_state);
  ASSERT_TRUE(lifted.ok()) << lifted.status();
  EXPECT_EQ(lifted->sideband.reg_live_length.at(72), 4);
  EXPECT_EQ(lifted->sideband.reg_live_length.at(73), 3);
  EXPECT_EQ(lifted->sideband.reg_live_length.at(74), -1);
  EXPECT_NE(lifted->rpo_blocks[0].instructions[0].find("REG_EQUIV"), std::string::npos)
      << lifted->rpo_blocks[0].instructions[0];

  const RightInverseResult res = verifier.VerifyUpdateEquivRegsRightInverse(snap.post_state);
  EXPECT_TRUE(res.matches) << res.diff_detail;
  const RightInverseResult snap_res = verifier.VerifySubfunctionBoundaryRightInverse(snap);
  EXPECT_TRUE(snap_res.matches) << snap_res.diff_detail;
}

TEST_F(InvertUpdateEquivRegsTest, RestoresDeletedEquivOnlyWhenDominatedPathInvariantAndMipsLegal) {
  UpdateEquivRegsOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  ctx->BeginFunction("harness_func");
  hooks->ApplyCompilationProfile({.optimize_level = 2, .c_flags = {"-O2"}});

  // Positive + alias rejection: block 0 dominates block 2 via block 1. Block 1
  // stores to `(mem:SI (plus:SI (reg:SI 30 fp) (const_int -8)))`, invalidating
  // that `MEM` along `b0 -> b1 -> b2` (`validate_equiv_mem` / `sched_model::TrueDependence`),
  // so restoring deleted pseudo `72` must skip the aliased stack load and select
  // the legal constant `(const_int 29)` instead.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.rpo_blocks.resize(3);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 72) (const_int 29)) (expr_list:REG_EQUAL (const_int 29) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
    pre.rpo_blocks[0].successors = {2, 1};

    pre.rpo_blocks[1].id = 1;
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 30 fp) (const_int -8))) (reg:SI 5 a1))");
    pre.rpo_blocks[1].successors = {2};

    pre.rpo_blocks[2].id = 2;
    pre.rpo_blocks[2].has_label = true;
    pre.rpo_blocks[2].AddPatternOnly(
        "(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 30 fp) (const_int -8))))");
    pre.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 72)))");
    pre.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const SubfunctionBoundarySnapshot flow =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kPropagateBlock, pre);
    const SubfunctionBoundarySnapshot snap =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, flow.post_state);
    ASSERT_EQ(snap.post_state.rpo_blocks[0].instructions.size(), 1u);

    absl::StatusOr<RtlControlFlowGraph> lifted = InvertUpdateEquivRegs(snap.post_state);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    ASSERT_EQ(lifted->rpo_blocks[0].instructions.size(), 2u);
    EXPECT_NE(lifted->rpo_blocks[0].instructions[0].find("(const_int 29)"), std::string::npos)
        << lifted->rpo_blocks[0].instructions[0];
    EXPECT_EQ(lifted->rpo_blocks[0].instructions[0].find("(mem:SI"), std::string::npos)
        << lifted->rpo_blocks[0].instructions[0];
    const RightInverseResult res = verifier.VerifyUpdateEquivRegsRightInverse(snap.post_state);
    EXPECT_TRUE(res.matches) << res.diff_detail;
    const RightInverseResult snap_res = verifier.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(snap_res.matches) << snap_res.diff_detail;
  }

  // Negative dominance guard: `b1` does NOT dominate `b2` (since `b0 -> b2` bypasses `b1`),
  // and `72` is ONLY live at start of `b2` (NOT `b1`, so `b0` and `b1` both enter `live_blocks`
  // with `b0` dominating `b2` while `b1` does not). When `b0` is in a loop (`loop_depth == 2`)
  // and only non-dominating `b1` has `loop_depth == 1`, `RestoreDeletedEquivInitInsns` MUST NOT
  // hoist `72` into non-dominating `b1`.
  {
    RtlControlFlowGraph post;
    post.pass = RtlPassKind::kLreg;
    post.rpo_blocks.resize(3);
    post.rpo_blocks[0].id = 0;
    post.rpo_blocks[0].AddPatternOnly("(note NOTE_INSN_LOOP_BEG)");
    post.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
    post.rpo_blocks[0].successors = {2, 1};

    post.rpo_blocks[1].id = 1;
    post.rpo_blocks[1].AddPatternOnly("(note NOTE_INSN_LOOP_END)");
    post.rpo_blocks[1].AddPatternOnly("(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int 1)))");
    post.rpo_blocks[1].successors = {2};

    post.rpo_blocks[2].id = 2;
    post.rpo_blocks[2].has_label = true;
    post.rpo_blocks[2].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 13)))");
    post.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");

    post.sideband.reg_n_sets[72] = 1;
    post.sideband.basic_block_live_at_start[2] = {72};

    absl::StatusOr<RtlControlFlowGraph> lifted = InvertUpdateEquivRegs(post);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    // Non-dominating `b1` must NOT receive a restored definition of `72`.
    EXPECT_EQ(lifted->rpo_blocks[1].instructions.size(), 2u);
    EXPECT_EQ(lifted->rpo_blocks[0].instructions.size(), 2u);
  }
}

// =============================================================================
// Negative Input & Verification Tests
// =============================================================================

TEST_F(InvertUpdateEquivRegsTest, RejectsEmptyCfg) {
  RtlControlFlowGraph empty_cfg;
  absl::StatusOr<RtlControlFlowGraph> res = InvertUpdateEquivRegs(empty_cfg);
  EXPECT_FALSE(res.ok());
  EXPECT_EQ(res.status().code(), absl::StatusCode::kInvalidArgument);
}

TEST_F(InvertUpdateEquivRegsTest, RejectsMalformedSexprAndUnknownRtlOp) {
  RtlControlFlowGraph bad_sexpr;
  bad_sexpr.rpo_blocks.resize(1);
  bad_sexpr.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0)");
  EXPECT_FALSE(InvertUpdateEquivRegs(bad_sexpr).ok());

  RtlControlFlowGraph unknown_op;
  unknown_op.rpo_blocks.resize(1);
  unknown_op.rpo_blocks[0].AddPatternOnly("(bogus_rtl_op (reg:SI 72))");
  EXPECT_FALSE(InvertUpdateEquivRegs(unknown_op).ok());
}

TEST_F(InvertUpdateEquivRegsTest, RejectsOutOfBoundsSuccessorsAndAddrVecTargets) {
  RtlControlFlowGraph bad_succ;
  bad_succ.rpo_blocks.resize(1);
  bad_succ.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (const_int 0))");
  bad_succ.rpo_blocks[0].successors = {3};
  EXPECT_FALSE(InvertUpdateEquivRegs(bad_succ).ok());

  RtlControlFlowGraph bad_addr_vec;
  bad_addr_vec.rpo_blocks.resize(1);
  bad_addr_vec.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (const_int 0))");
  bad_addr_vec.rpo_blocks[0].addr_vec_targets = {2};
  EXPECT_FALSE(InvertUpdateEquivRegs(bad_addr_vec).ok());
}

TEST_F(InvertUpdateEquivRegsTest, RejectsInvalidSidebandRegisterAndBlockNumbers) {
  RtlControlFlowGraph base;
  base.rpo_blocks.resize(1);
  base.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");

  RtlControlFlowGraph bad_renum_key = base;
  bad_renum_key.sideband.reg_renumber[2] = 4;
  EXPECT_FALSE(InvertUpdateEquivRegs(bad_renum_key).ok());

  RtlControlFlowGraph bad_fcr31_key = base;
  bad_fcr31_key.sideband.reg_renumber[kMipsStatusRegnum] = 2;
  EXPECT_FALSE(InvertUpdateEquivRegs(bad_fcr31_key).ok());

  RtlControlFlowGraph bad_renum_val = base;
  bad_renum_val.sideband.reg_renumber[72] = 75;
  EXPECT_FALSE(InvertUpdateEquivRegs(bad_renum_val).ok());

  RtlControlFlowGraph bad_live = base;
  bad_live.sideband.reg_live_length[-1] = 2;
  EXPECT_FALSE(InvertUpdateEquivRegs(bad_live).ok());

  RtlControlFlowGraph bad_live_bb = base;
  bad_live_bb.sideband.basic_block_live_at_start[-1] = {72};
  EXPECT_FALSE(InvertUpdateEquivRegs(bad_live_bb).ok());
}

TEST_F(InvertUpdateEquivRegsTest, CorruptedInverseIsRejectedByRightInverseVerifier) {
  CorruptedUpdateEquivRegsInverseProvider bad_provider;
  RightInverseVerifier bad_verifier(ctx, hooks, &bad_provider);
  ctx->BeginFunction("harness_func");
  hooks->ApplyCompilationProfile({.optimize_level = 2, .c_flags = {"-O2"}});

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kLreg;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 72) (const_int 17)) (expr_list:REG_EQUIV (const_int 17) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  const RightInverseResult res = bad_verifier.VerifyUpdateEquivRegsRightInverse(cfg);
  EXPECT_FALSE(res.matches);
}

TEST_F(InvertUpdateEquivRegsTest, ReverseOptimizeRegCopy1RespectsValidateEquivMemBarrier) {
  // Regression for `local-alloc.c:559-603, 700-857` + `sched.c:421-438`:
  // When `r75` has a Rule-B `REG_EQUIV (mem "__in")` stripped in Pass 2 and
  // `(set (reg:SI 85) (symbol_ref:SI ("__other")))` lacks a `REG_EQUAL`/
  // `REG_EQUIV` note, `init_alias_analysis` (`sched.c:421-438`) leaves
  // `reg_known_value[85] == (reg:SI 85)`, so `(set (mem:DI (reg:SI 85)) ...)`
  // may alias `"__in"`. `ReverseOptimizeRegCopy1` must stop BEFORE the aliasing
  // pointer store so `validate_equiv_mem` still attaches `REG_EQUIV` on re-run.
  const CompilationProfile o2_profile = {.optimize_level = 2, .c_flags = {"-O2"}};
  RtlControlFlowGraph pre_cfg;
  pre_cfg.pass = RtlPassKind::kSched;
  pre_cfg.rpo_blocks.resize(1);
  pre_cfg.rpo_blocks[0].id = 0;
  pre_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 75) (mem:SI (symbol_ref:SI (\"__in\"))))");
  pre_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 76) (reg:SI 75))");
  pre_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 77) (plus:SI (reg:SI 75) (const_int 3)))");
  pre_cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"__o1\"))) (reg:SI 77))");
  pre_cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"__o2\"))) (reg:SI 75))");
  pre_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 85) (symbol_ref:SI (\"__di_dst\")))");
  pre_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DI 89) (mem:DI (reg:SI 85)))");
  pre_cfg.rpo_blocks[0].AddPatternOnly("(set (mem:DI (reg:SI 85)) (reg:DI 89))");
  pre_cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"__o3\"))) (reg:SI 76))");

  ctx->BeginFunction("copy1_equiv_mem_barrier_fwd");
  hooks->ApplyCompilationProfile(o2_profile);
  regclass_init();
  const SubfunctionBoundarySnapshot snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kUpdateEquivRegs, pre_cfg, {}, o2_profile.optimize_level, o2_profile.c_flags);
  ASSERT_FALSE(snap.post_state.rpo_blocks.empty());
  EXPECT_NE(snap.post_state.rpo_blocks[0].instructions[0].find("REG_EQUIV"), std::string::npos);

  ctx->BeginFunction("copy1_equiv_mem_barrier_verify");
  hooks->ApplyCompilationProfile(o2_profile);
  regclass_init();
  UpdateEquivRegsOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  const RightInverseResult res = verifier.VerifyUpdateEquivRegsRightInverse(snap.post_state);
  EXPECT_TRUE(res.matches) << res.diff_detail;

  // Contrast check: verify `InvertUpdateEquivRegs` kept `(reg:SI 76)` on the
  // post-store `o3` store rather than moving `REG_DEAD r75` past `(mem:DI r85)`.
  absl::StatusOr<RtlControlFlowGraph> lifted = InvertUpdateEquivRegs(snap.post_state, o2_profile);
  ASSERT_TRUE(lifted.ok()) << lifted.status();
  EXPECT_NE(lifted->rpo_blocks[0].instructions.back().find("(reg:SI 76)"), std::string::npos);
}

TEST_F(InvertUpdateEquivRegsTest, CrossClassSecondFloatArgOptimizeRegCopy1RightInverse) {
  // Migrated from retired Stage 4 `RestoreCrossClassCallArgEquivReads`:
  // cross-class `SFmode` GPR incoming call-arg equivalence propagation is owned
  // by Stage 5 `local-alloc.c:700-857` (`optimize_reg_copy_1`) rather than Stage 4.
  const std::vector<std::string> flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"};
  const CompilationProfile prof = {.optimize_level = 2, .c_flags = flags};
  ctx->BeginFunction("cross_cls_stage5_fwd");
  hooks->ApplyCompilationProfile(prof);
  regclass_init();

  const FunctionCompilationTrace trace = hooks->TraceForwardCompilation(
      "float CrossClassSecondFloatArg(int tag, float x, float* out) {\n"
      "  float y = x + 2.0f;\n"
      "  if (tag > 0) *out = x;\n"
      "  return y;\n"
      "}\n",
      "CrossClassSecondFloatArg", flags);

  UpdateEquivRegsOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  int verified = 0;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id != SubfunctionId::kUpdateEquivRegs) {
      continue;
    }
    ctx->BeginFunction("cross_cls_stage5_verify");
    hooks->ApplyCompilationProfile(prof);
    regclass_init();
    const RightInverseResult boundary_res = verifier.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(boundary_res.matches) << boundary_res.diff_detail;
    const RightInverseResult direct_res =
        verifier.VerifyUpdateEquivRegsRightInverse(snap.post_state);
    EXPECT_TRUE(direct_res.matches) << direct_res.diff_detail;
    ++verified;
  }
  EXPECT_GT(verified, 0);

  // Fresh Stage 0..4 -> `InvertBlockAlloc` -> Stage 5 right-inverse check.
  const RtlControlFlowGraph p0 = InvertFinalAndGasFunction(trace.stage0_input);
  ASSERT_FALSE(p0.rpo_blocks.empty());
  const RtlControlFlowGraph p1 = InvertPass01DbrSchedule(p0, trace.stage0_input.profile);
  const RtlControlFlowGraph p2 = InvertPass02Jump2CrossJump(p1, trace.stage0_input.profile);
  const RtlControlFlowGraph p3 = InvertPass03Sched2PostReload(p2, trace.stage0_input.profile);
  const RtlControlFlowGraph p4 = InvertPass04GregReload(p3, trace.stage0_input.profile);
  absl::StatusOr<RtlControlFlowGraph> pre_block = InvertBlockAlloc(p4, trace.stage0_input.profile);
  ASSERT_TRUE(pre_block.ok()) << pre_block.status();
  ctx->BeginFunction("cross_cls_stage5_fresh");
  hooks->ApplyCompilationProfile(trace.stage0_input.profile);
  regclass_init();
  const RightInverseResult fresh_res = verifier.VerifyUpdateEquivRegsRightInverse(*pre_block);
  EXPECT_TRUE(fresh_res.matches) << fresh_res.diff_detail;
}

TEST_F(InvertUpdateEquivRegsTest,
       ReverseOptimizeRegCopy1PreservesSched1AchievabilityAndAttachDeathsNoteOrder) {
  UpdateEquivRegsOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  const CompilationProfile o2_prof = {.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile nosched_prof = {
      .optimize_level = 2, .c_flags = {"-O2", "-fno-schedule-insns", "-mips2", "-mcpu=r4000"}};

  // 1. `sched1` achievability guard (`local-alloc.c:700-857`, `toplev.c:3028`):
  //    `(set r73 $v0) (REG_DEAD $v0); (set (mem "gHandle") r73); (set $a0 r73)`
  //    is a valid `.07.sched` block, whereas reversing `r73 -> $v0` destroys the
  //    RAW edge `[2] -> [3]` so `sched1` hoists the store above `(set r73 $v0)`.
  //    At `-O2` (`RunsSched1() == true`), `ReverseOptimizeRegCopy1` must keep `r73`;
  //    at `-O2 -fno-schedule-insns`, it reverses cleanly.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 5 a1))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"AllocFn\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 2 v0))");
    pre.rpo_blocks[0].AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"gHandle\"))) (reg:SI 73))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 73))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 5 a1) (reg:SI 72))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"InitFn\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    ctx->BeginFunction("copy1_sched1_guard_fwd");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot flow = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kPropagateBlock, pre, {}, o2_prof.optimize_level, o2_prof.c_flags);
    const SubfunctionBoundarySnapshot equiv =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, flow.post_state, {},
                                          o2_prof.optimize_level, o2_prof.c_flags);

    absl::StatusOr<RtlControlFlowGraph> lifted_o2 =
        InvertUpdateEquivRegs(equiv.post_state, o2_prof);
    ASSERT_TRUE(lifted_o2.ok()) << lifted_o2.status();
    // At `-O2`, `[2]` retains `REG_DEAD v0` and `[3]` keeps `(reg:SI 73)` so `sched1` preserves
    // order.
    EXPECT_NE(lifted_o2->rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 2 v0)"),
              std::string::npos)
        << lifted_o2->FormatSummary();
    EXPECT_NE(lifted_o2->rpo_blocks[0].instructions[3].find("(reg:SI 73)"), std::string::npos)
        << lifted_o2->FormatSummary();
    const RightInverseResult o2_equiv_res =
        verifier.VerifyUpdateEquivRegsRightInverse(equiv.post_state);
    EXPECT_TRUE(o2_equiv_res.matches) << o2_equiv_res.diff_detail;

    // Verify `*lifted_o2` stays in `Image(sched1)` under live GCC `kScheduleBlockSched1`.
    ctx->BeginFunction("copy1_sched1_guard_sched");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot sched_replay =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kScheduleBlockSched1, *lifted_o2, {},
                                          o2_prof.optimize_level, o2_prof.c_flags);
    EXPECT_EQ(sched_replay.post_state.rpo_blocks[0].instructions,
              lifted_o2->rpo_blocks[0].instructions);

    // Contrast at `-O2 -fno-schedule-insns`: `RunsSched1() == false`, so copy-1 reverses cleanly.
    absl::StatusOr<RtlControlFlowGraph> lifted_nosched =
        InvertUpdateEquivRegs(equiv.post_state, nosched_prof);
    ASSERT_TRUE(lifted_nosched.ok()) << lifted_nosched.status();
    EXPECT_EQ(lifted_nosched->rpo_blocks[0].instructions[2].find("REG_DEAD"), std::string::npos)
        << lifted_nosched->FormatSummary();
    EXPECT_NE(lifted_nosched->rpo_blocks[0].instructions[3].find("(reg:SI 2 v0)"),
              std::string::npos)
        << lifted_nosched->FormatSummary();
    EXPECT_NE(lifted_nosched->rpo_blocks[0].instructions[4].find("REG_DEAD (reg:SI 2 v0)"),
              std::string::npos)
        << lifted_nosched->FormatSummary();
    ctx->BeginFunction("copy1_sched1_guard_nosched");
    hooks->ApplyCompilationProfile(nosched_prof);
    regclass_init();
    const RightInverseResult nosched_res =
        verifier.VerifyUpdateEquivRegsRightInverse(equiv.post_state);
    EXPECT_TRUE(nosched_res.matches) << nosched_res.diff_detail;
  }

  // 2. Exact `sched.c:2770-2772, 2779-3018` (`attach_deaths_insn` / `create_reg_dead_note`)
  //    `REG_DEAD` note order:
  //    (a) On `(set (mem:SI (plus:SI (reg:SI 72) 4)) (reg:SI 2 v0))`, `REG_DEAD r72`
  //        (`SET_DEST` address) precedes `REG_DEAD v0` (`SET_SRC`).
  //    (b) On `(parallel[ (set r76 (mult a0 a1)) (clobber scratch)x3 ])`,
  //        `REG_DEAD a0` precedes `REG_DEAD a1`, and BOTH precede `REG_UNUSED scratch`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 76) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (scratch:SI)) (clobber (scratch:SI)) (clobber (scratch:SI)) ] )");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 4 a0) (ashift:SI (reg:SI 76) (const_int 3)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 5 a1) (reg:SI 72))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 72) (const_int 4))) (reg:SI 76))");
    {
      RtlInsn call_insn;
      call_insn.canonical_pattern =
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"SinkFn\"))) (const_int 16)) "
          "(clobber (reg:SI 31 ra)) ] )";
      call_insn.has_explicit_call_fusage = true;
      RtlExpr u_a0;
      u_a0.op = RtlOp::kUse;
      u_a0.children.push_back(RtlExpr::MakeReg(RtlMachineMode::kSi, 4));
      RtlExpr u_a1;
      u_a1.op = RtlOp::kUse;
      u_a1.children.push_back(RtlExpr::MakeReg(RtlMachineMode::kSi, 5));
      call_insn.call_fusage = {std::move(u_a0), std::move(u_a1)};
      pre.rpo_blocks[0].AddInsn(std::move(call_insn));
    }
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    // `pre` is constructed without running `sched1`, so exercise `attach_deaths` note
    // ordering under `nosched_prof` (`-O2 -fno-schedule-insns`, matching the real
    // `flow` -> `update_equiv_regs` boundary without `sched1`).
    ctx->BeginFunction("copy1_note_order_fwd");
    hooks->ApplyCompilationProfile(nosched_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot flow = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kPropagateBlock, pre, {}, nosched_prof.optimize_level, nosched_prof.c_flags);
    const SubfunctionBoundarySnapshot equiv =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, flow.post_state, {},
                                          nosched_prof.optimize_level, nosched_prof.c_flags);

    absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertUpdateEquivRegs(equiv.post_state, nosched_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();

    // Check `PARALLEL` multiply note order: `REG_DEAD a0` < `REG_DEAD a1` < `REG_UNUSED`.
    const std::string& mul_insn = lifted->rpo_blocks[0].instructions[2];
    const size_t pos_a0 = mul_insn.find("REG_DEAD (reg:SI 4 a0)");
    const size_t pos_a1 = mul_insn.find("REG_DEAD (reg:SI 5 a1)");
    const size_t pos_unused = mul_insn.find("REG_UNUSED");
    ASSERT_NE(pos_a0, std::string::npos) << mul_insn;
    ASSERT_NE(pos_a1, std::string::npos) << mul_insn;
    ASSERT_NE(pos_unused, std::string::npos) << mul_insn;
    EXPECT_LT(pos_a0, pos_a1) << mul_insn;
    EXPECT_LT(pos_a1, pos_unused) << mul_insn;

    // Check store note order: `REG_DEAD r72` (`SET_DEST`) < `REG_DEAD r76` (`SET_SRC`).
    const std::string& store_insn = lifted->rpo_blocks[0].instructions[5];
    const size_t pos_72 = store_insn.find("REG_DEAD (reg:SI 72)");
    const size_t pos_76 = store_insn.find("REG_DEAD (reg:SI 76)");
    ASSERT_NE(pos_72, std::string::npos) << store_insn;
    ASSERT_NE(pos_76, std::string::npos) << store_insn;
    EXPECT_LT(pos_72, pos_76) << store_insn;

    ctx->BeginFunction("copy1_note_order_verify");
    hooks->ApplyCompilationProfile(nosched_prof);
    regclass_init();
    const RightInverseResult res = verifier.VerifyUpdateEquivRegsRightInverse(equiv.post_state);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

// =============================================================================
// 4,172-Case Parameterized Round-Trip Verification Suite (Standalone + Fresh)
// =============================================================================

class InvertUpdateEquivRegsRoundTripTest : public InvertUpdateEquivRegsTest,
                                           public ::testing::WithParamInterface<RoundTripTestCase> {
};

TEST_P(InvertUpdateEquivRegsRoundTripTest, StandaloneAndFreshStage0To5AcrossAll4172Cases) {
  const RoundTripTestCase& tc = GetParam();
  const absl::StatusOr<const FunctionCompilationTrace*> cached_trace =
      gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
  ASSERT_TRUE(cached_trace.ok()) << tc.test_name << ": " << cached_trace.status();
  const FunctionCompilationTrace& trace = **cached_trace;
  ASSERT_FALSE(trace.stage0_input.machine_words.empty()) << tc.test_name;

  ctx->BeginFunction("harness_func");
  hooks->ApplyCompilationProfile(trace.stage0_input.profile);
  regclass_init();

  UpdateEquivRegsOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);

  int verified_count = 0;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id != SubfunctionId::kUpdateEquivRegs) {
      continue;
    }
    const RightInverseResult snap_res = verifier.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(snap_res.matches) << "Snapshot verification failed for " << tc.test_name << ": "
                                  << snap_res.diff_detail;
    ++verified_count;
  }
  EXPECT_GT(verified_count, 0) << "No kUpdateEquivRegs snapshot captured for " << tc.test_name;

  // Fresh cumulative Stage 0..4 -> `InvertBlockAlloc` -> `VerifyUpdateEquivRegsRightInverse`:
  const RtlControlFlowGraph p0 = InvertFinalAndGasFunction(trace.stage0_input);
  ASSERT_FALSE(p0.rpo_blocks.empty()) << tc.test_name;
  const RtlControlFlowGraph p1 = InvertPass01DbrSchedule(p0, trace.stage0_input.profile);
  ASSERT_FALSE(p1.rpo_blocks.empty()) << tc.test_name;
  const RtlControlFlowGraph p2 = InvertPass02Jump2CrossJump(p1, trace.stage0_input.profile);
  ASSERT_FALSE(p2.rpo_blocks.empty()) << tc.test_name;
  const RtlControlFlowGraph p3 = InvertPass03Sched2PostReload(p2, trace.stage0_input.profile);
  ASSERT_FALSE(p3.rpo_blocks.empty()) << tc.test_name;
  const RtlControlFlowGraph p4 = InvertPass04GregReload(p3, trace.stage0_input.profile);
  ASSERT_FALSE(p4.rpo_blocks.empty()) << tc.test_name;
  absl::StatusOr<RtlControlFlowGraph> pre_block = InvertBlockAlloc(p4, trace.stage0_input.profile);
  ASSERT_TRUE(pre_block.ok()) << tc.test_name << ": " << pre_block.status();

  ctx->BeginFunction("harness_fresh_update_equiv");
  hooks->ApplyCompilationProfile(trace.stage0_input.profile);
  regclass_init();
  const RightInverseResult fresh_res = verifier.VerifyUpdateEquivRegsRightInverse(*pre_block);
  EXPECT_TRUE(fresh_res.matches) << "Fresh kUpdateEquivRegs right-inverse failed for "
                                 << tc.test_name << ":\n"
                                 << fresh_res.diff_detail;
}

TEST_F(InvertUpdateEquivRegsTest, ConstDoubleEquivTinyVsNonTiny) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};
  UpdateEquivRegsOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);

  // Positive: non-tiny `CONST_DOUBLE` (`0.5f`) is NOT in `const_tiny_rtx[0..2]`
  // (`emit-rtl.c:3339-3360`, `rtlanal.c:963-964`, `local-alloc.c:1079-1082`),
  // so `InvertUpdateEquivRegs` must NOT fold it into a `mult:SF` consumer and
  // must pass `VerifyUpdateEquivRegsRightInverse`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SF 72) (mem:SF (reg:SI 4 a0)))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 73) (const_double:SF (const_int 0) 0 1071644672))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SF 74) (mult:SF (reg:SF 72) (reg:SF 73)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SF 32 $f0) (reg:SF 74))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SF 32 $f0))");

    ctx->BeginFunction("const_double_nontiny_fwd");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot flow = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kPropagateBlock, pre, {}, o2_prof.optimize_level, o2_prof.c_flags);
    const SubfunctionBoundarySnapshot equiv =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, flow.post_state, {},
                                          o2_prof.optimize_level, o2_prof.c_flags);

    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertUpdateEquivRegs(equiv.post_state, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(lifted->rpo_blocks[0].instructions[2].find("const_double"), std::string::npos)
        << lifted->FormatSummary();

    ctx->BeginFunction("const_double_nontiny_verify");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const RightInverseResult res = verifier.VerifyUpdateEquivRegsRightInverse(equiv.post_state);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative (tiny `0.0f` = `const_tiny_rtx[0]`): `update_equiv_regs` IS
  // allowed to handle `const_tiny_rtx` constants, and `InvertUpdateEquivRegs`
  // round-trips cleanly.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SF 72) (const_double:SF (cc0) 0 0))");
    pre.rpo_blocks[0].AddPatternOnly("(set (mem:SF (reg:SI 4 a0)) (reg:SF 72))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SF 32 $f0) (const_double:SF (cc0) 0 0))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SF 32 $f0))");

    ctx->BeginFunction("const_double_tiny_fwd");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot flow = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kPropagateBlock, pre, {}, o2_prof.optimize_level, o2_prof.c_flags);
    const SubfunctionBoundarySnapshot equiv =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, flow.post_state, {},
                                          o2_prof.optimize_level, o2_prof.c_flags);

    ctx->BeginFunction("const_double_tiny_verify");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const RightInverseResult res = verifier.VerifyUpdateEquivRegsRightInverse(equiv.post_state);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertUpdateEquivRegsTest, ReverseOptimizeRegCopy2SkipsCopy1OnRestoredClosingCopy) {
  // Mirrors `local-alloc.c:874-936, 1004-1016` (`optimize_reg_copy_2` vs
  // `optimize_reg_copy_1`): when `ReverseOptimizeRegCopy2` restores the opening
  // and closing `(set dst src)` copies of a `copy_2` window, `ReverseOptimizeRegCopy1`
  // must NOT mutate the restored closing copy's `REG_DEAD` note or forward
  // `update_equiv_regs` will fail to re-apply `optimize_reg_copy_2`.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  UpdateEquivRegsOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);

  // Positive: construct a 2-copy window that triggers `optimize_reg_copy_2` in
  // real GCC 2.7.2 (`r72 <- r77`, `r73 <- r72 + r74`, `r77 <- r72 (REG_DEAD r72)`,
  // `r75 <- r77 + r76 (REG_DEAD r77)`), run `kPropagateBlock` + `kUpdateEquivRegs`,
  // and verify `InvertUpdateEquivRegs` restores the exact round-trip inverse.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 77) (mem:SI (reg:SI 4 a0)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (mem:SI (reg:SI 5 a1)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 76) (mem:SI (reg:SI 6 a2)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 77))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 72) (reg:SI 74)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 77) (reg:SI 72))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 77) (reg:SI 76)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 75)))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    ctx->BeginFunction("reg_copy_2_fwd");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot flow = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kPropagateBlock, pre, {}, o2_prof.optimize_level, o2_prof.c_flags);
    const SubfunctionBoundarySnapshot equiv =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, flow.post_state, {},
                                          o2_prof.optimize_level, o2_prof.c_flags);

    // Confirm GCC 2.7.2 actually fired `optimize_reg_copy_2` (collapsed both copies to no-ops).
    int noop_copy_count = 0;
    for (const std::string& insn : equiv.post_state.rpo_blocks[0].instructions) {
      if (insn.find("(set (reg:SI 77) (reg:SI 77))") != std::string::npos) {
        ++noop_copy_count;
      }
    }
    ASSERT_EQ(noop_copy_count, 2) << equiv.post_state.FormatSummary();

    ctx->BeginFunction("reg_copy_2_verify");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const RightInverseResult res = verifier.VerifyUpdateEquivRegsRightInverse(equiv.post_state);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative: an ordinary single-copy `optimize_reg_copy_1` sequence (no
  // `copy_2` no-op pair) is still reversed by `ReverseOptimizeRegCopy1` and
  // passes `VerifyUpdateEquivRegsRightInverse`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (mem:SI (reg:SI 4 a0)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 72))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (plus:SI (reg:SI 72) (const_int 5)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 74)))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    ctx->BeginFunction("reg_copy_1_neg_fwd");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot flow = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kPropagateBlock, pre, {}, o2_prof.optimize_level, o2_prof.c_flags);
    const SubfunctionBoundarySnapshot equiv =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, flow.post_state, {},
                                          o2_prof.optimize_level, o2_prof.c_flags);

    ctx->BeginFunction("reg_copy_1_neg_verify");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const RightInverseResult res = verifier.VerifyUpdateEquivRegsRightInverse(equiv.post_state);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertUpdateEquivRegsTest, Copy1ReversalPreventsSpuriousMemEquivUnderSched1) {
  // Mirrors `local-alloc.c:559-603, 984-1007, 1019-1055`: when forward
  // `optimize_reg_copy_1` pulled `REG_DEAD sregno` backward onto a copy before
  // an invalidating store/call, leaving `REG_DEAD sregno` on the copy would
  // cause forward `update_equiv_regs` Pass 1 to spuriously attach `REG_EQUIV (MEM)`
  // on replay. `ReverseOptimizeRegCopy1` must reverse such copies even when the
  // block is not `sched1`-achievable under `-O2`.
  const CompilationProfile o2_prof = {.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  UpdateEquivRegsOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);

  // 1. Positive (Arm 1 load-equiv + `dest_death` in `TryReverseCopy1DestDeath`):
  //    Non-`sched1`-ordered block where `r75` loads from `MEM`, copies to `r76`,
  //    crosses a clobbering store to the same `MEM`, and dies at `r78 = r75 + r77`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    // Deliberately non-`sched1`-ordered prefix: independent ALU before loads.
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 6 a2) (const_int 1)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (mem:SI (symbol_ref:SI (\"__test_a\"))))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 75) (mem:SI (symbol_ref:SI (\"__test_in\"))))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 76) (reg:SI 75))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 77) (plus:SI (reg:SI 76) (reg:SI 73)))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"__test_in\"))) (reg:SI 4 a0))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 78) (plus:SI (reg:SI 75) (reg:SI 77)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 78) (reg:SI 72)))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    ctx->BeginFunction("spurious_mem_equiv_arm1_dd_fwd");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot flow = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kPropagateBlock, pre, {}, o2_prof.optimize_level, o2_prof.c_flags);
    const SubfunctionBoundarySnapshot equiv =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, flow.post_state, {},
                                          o2_prof.optimize_level, o2_prof.c_flags);

    // Forward `update_equiv_regs` did NOT attach `REG_EQUIV` to `r75`'s load and
    // pulled `REG_DEAD r75` onto the copy `(set r76 r75)` with `dest_death` at `[6]`.
    ASSERT_EQ(equiv.post_state.rpo_blocks[0].instructions[2].find("REG_EQUIV"), std::string::npos)
        << equiv.post_state.FormatSummary();
    ASSERT_NE(equiv.post_state.rpo_blocks[0].instructions[3].find("REG_DEAD (reg:SI 75)"),
              std::string::npos)
        << equiv.post_state.FormatSummary();
    ASSERT_NE(equiv.post_state.rpo_blocks[0].instructions[6].find("REG_DEAD (reg:SI 76)"),
              std::string::npos)
        << equiv.post_state.FormatSummary();

    // Confirm block is genuinely non-`sched1`-achievable under `-O2`.
    ctx->BeginFunction("spurious_mem_equiv_arm1_dd_sched_check");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot sched_check =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kScheduleBlockSched1, equiv.post_state, {},
                                          o2_prof.optimize_level, o2_prof.c_flags);
    ASSERT_NE(sched_check.post_state.rpo_blocks[0].instructions,
              equiv.post_state.rpo_blocks[0].instructions);

    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertUpdateEquivRegs(equiv.post_state, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(lifted->rpo_blocks[0].instructions[3].find("REG_DEAD (reg:SI 75)"), std::string::npos)
        << lifted->FormatSummary();
    EXPECT_NE(lifted->rpo_blocks[0].instructions[6].find("REG_DEAD (reg:SI 75)"), std::string::npos)
        << lifted->FormatSummary();

    ctx->BeginFunction("spurious_mem_equiv_arm1_dd_verify");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const RightInverseResult res = verifier.VerifyUpdateEquivRegsRightInverse(equiv.post_state);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 2. Positive (Arm 1 load-equiv + non-`dest_death` in `TryReverseCopy1NonDestDeath`):
  //    3-block CFG where `r75` is block-local to block 0 while `r76` is live out
  //    into blocks 1/2 (`dest_dead_idx < 0` on every step in block 0).
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.rpo_blocks.resize(3);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].successors = {2, 1};
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 6 a2) (const_int 1)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (mem:SI (symbol_ref:SI (\"__test_a\"))))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 75) (mem:SI (symbol_ref:SI (\"__test_in\"))))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 76) (reg:SI 75))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"__test_in\"))) (reg:SI 4 a0))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 77) (plus:SI (reg:SI 75) (reg:SI 73)))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 72) (const_int 0)) (label_ref L2) (pc)))");

    pre.rpo_blocks[1].id = 1;
    pre.rpo_blocks[1].successors = {2};
    pre.rpo_blocks[1].AddPatternOnly("(set (reg:SI 77) (plus:SI (reg:SI 77) (const_int 3)))");

    pre.rpo_blocks[2].id = 2;
    pre.rpo_blocks[2].has_label = true;
    pre.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 76) (reg:SI 77)))");
    pre.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");

    ctx->BeginFunction("spurious_mem_equiv_arm1_nondd_fwd");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot flow = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kPropagateBlock, pre, {}, o2_prof.optimize_level, o2_prof.c_flags);
    const SubfunctionBoundarySnapshot equiv =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, flow.post_state, {},
                                          o2_prof.optimize_level, o2_prof.c_flags);

    ASSERT_EQ(equiv.post_state.BlockCount(), 3u) << equiv.post_state.FormatSummary();
    ASSERT_EQ(equiv.post_state.rpo_blocks[0].instructions[2].find("REG_EQUIV"), std::string::npos)
        << equiv.post_state.FormatSummary();
    ASSERT_NE(equiv.post_state.rpo_blocks[0].instructions[3].find("REG_DEAD (reg:SI 75)"),
              std::string::npos)
        << equiv.post_state.FormatSummary();
    ASSERT_EQ(equiv.post_state.rpo_blocks[0].instructions[5].find("REG_DEAD (reg:SI 76)"),
              std::string::npos)
        << equiv.post_state.FormatSummary();

    ctx->BeginFunction("spurious_mem_equiv_arm1_nondd_sched_check");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot sched_check =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kScheduleBlockSched1, equiv.post_state, {},
                                          o2_prof.optimize_level, o2_prof.c_flags);
    ASSERT_NE(sched_check.post_state.rpo_blocks[0].instructions,
              equiv.post_state.rpo_blocks[0].instructions);

    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertUpdateEquivRegs(equiv.post_state, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(lifted->rpo_blocks[0].instructions[3].find("REG_DEAD (reg:SI 75)"), std::string::npos)
        << lifted->FormatSummary();
    EXPECT_NE(lifted->rpo_blocks[0].instructions[5].find("REG_DEAD (reg:SI 75)"), std::string::npos)
        << lifted->FormatSummary();

    ctx->BeginFunction("spurious_mem_equiv_arm1_nondd_verify");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const RightInverseResult res = verifier.VerifyUpdateEquivRegsRightInverse(equiv.post_state);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 3. Positive (`CALL_INSN` invalidation, `local-alloc.c:583-585, 1051-1055`):
  //    Non-`sched1`-ordered block where `r75` loads from `MEM`, copies to `r76`,
  //    crosses a non-const `CALL_INSN` (invalidating `validate_equiv_mem`), and
  //    dies after the call (`n_calls > 0`, updating `reg_n_calls_crossed`).
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 6 a2) (const_int 1)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (mem:SI (symbol_ref:SI (\"__test_a\"))))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 75) (mem:SI (symbol_ref:SI (\"__test_in\"))))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 76) (reg:SI 75))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 77) (plus:SI (reg:SI 76) (reg:SI 73)))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"SideEffectFn\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 78) (plus:SI (reg:SI 75) (reg:SI 77)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 78) (reg:SI 72)))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    ctx->BeginFunction("spurious_mem_equiv_call_fwd");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot flow = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kPropagateBlock, pre, {}, o2_prof.optimize_level, o2_prof.c_flags);
    const SubfunctionBoundarySnapshot equiv =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, flow.post_state, {},
                                          o2_prof.optimize_level, o2_prof.c_flags);

    ASSERT_EQ(equiv.post_state.rpo_blocks[0].instructions[2].find("REG_EQUIV"), std::string::npos)
        << equiv.post_state.FormatSummary();
    ASSERT_NE(equiv.post_state.rpo_blocks[0].instructions[3].find("REG_DEAD (reg:SI 75)"),
              std::string::npos)
        << equiv.post_state.FormatSummary();

    ctx->BeginFunction("spurious_mem_equiv_call_sched_check");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot sched_check =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kScheduleBlockSched1, equiv.post_state, {},
                                          o2_prof.optimize_level, o2_prof.c_flags);
    ASSERT_NE(sched_check.post_state.rpo_blocks[0].instructions,
              equiv.post_state.rpo_blocks[0].instructions);

    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertUpdateEquivRegs(equiv.post_state, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(lifted->rpo_blocks[0].instructions[3].find("REG_DEAD (reg:SI 75)"), std::string::npos)
        << lifted->FormatSummary();
    EXPECT_NE(lifted->rpo_blocks[0].instructions[6].find("REG_DEAD (reg:SI 75)"), std::string::npos)
        << lifted->FormatSummary();

    ctx->BeginFunction("spurious_mem_equiv_call_verify");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const RightInverseResult res = verifier.VerifyUpdateEquivRegsRightInverse(equiv.post_state);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 4. Negative contrast:
  //    (a) Legitimate `REG_EQUIV (MEM)` already present on `r75`'s load (no
  //        clobber before death, stripped into `stripped_mem_equivs` in Pass 2)
  //        is preserved through round-trip verification.
  //    (b) ALU init stored to `MEM` before `copy_idx` (`local-alloc.c:575-590,
  //        990-1000`): `validate_equiv_mem` fails at the store itself before
  //        reaching `copy_idx`, so `CandidatePreservesSched1Achievability` is
  //        NOT bypassed on a non-`sched1`-achievable block and round-trip passes.
  //    (c) Pure ALU init without `MEM` on a non-`sched1`-achievable block does
  //        NOT bypass `CandidatePreservesSched1Achievability` and passes.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 6 a2) (const_int 1)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (mem:SI (symbol_ref:SI (\"__test_a\"))))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 75) (mem:SI (symbol_ref:SI (\"__test_in\"))))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 76) (reg:SI 75))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 77) (plus:SI (reg:SI 76) (reg:SI 73)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 78) (plus:SI (reg:SI 75) (reg:SI 77)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 78) (reg:SI 72)))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    ctx->BeginFunction("spurious_mem_equiv_legit_fwd");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot flow = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kPropagateBlock, pre, {}, o2_prof.optimize_level, o2_prof.c_flags);
    const SubfunctionBoundarySnapshot equiv =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, flow.post_state, {},
                                          o2_prof.optimize_level, o2_prof.c_flags);

    // Forward `update_equiv_regs` legitimately attached `REG_EQUIV (MEM)` here.
    ASSERT_NE(equiv.post_state.rpo_blocks[0].instructions[2].find("REG_EQUIV"), std::string::npos)
        << equiv.post_state.FormatSummary();
    ASSERT_NE(equiv.post_state.rpo_blocks[0].instructions[3].find("REG_DEAD (reg:SI 75)"),
              std::string::npos)
        << equiv.post_state.FormatSummary();

    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertUpdateEquivRegs(equiv.post_state, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_NE(lifted->rpo_blocks[0].instructions[3].find("REG_DEAD (reg:SI 75)"), std::string::npos)
        << lifted->FormatSummary();

    ctx->BeginFunction("spurious_mem_equiv_legit_verify");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const RightInverseResult res = verifier.VerifyUpdateEquivRegsRightInverse(equiv.post_state);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 6 a2) (const_int 1)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (mem:SI (symbol_ref:SI (\"__test_a\"))))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 4 a0) (const_int 7)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"__test_out\"))) (reg:SI 75))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 76) (reg:SI 75))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 77) (plus:SI (reg:SI 76) (reg:SI 73)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 5 a1)) (reg:SI 4 a0))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 78) (plus:SI (reg:SI 75) (reg:SI 77)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 78) (reg:SI 72)))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    ctx->BeginFunction("spurious_mem_equiv_store_neg_fwd");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot flow = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kPropagateBlock, pre, {}, o2_prof.optimize_level, o2_prof.c_flags);
    const SubfunctionBoundarySnapshot equiv =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, flow.post_state, {},
                                          o2_prof.optimize_level, o2_prof.c_flags);

    ASSERT_EQ(equiv.post_state.rpo_blocks[0].instructions[2].find("REG_EQUIV"), std::string::npos)
        << equiv.post_state.FormatSummary();
    ASSERT_NE(equiv.post_state.rpo_blocks[0].instructions[4].find("REG_DEAD (reg:SI 75)"),
              std::string::npos)
        << equiv.post_state.FormatSummary();

    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertUpdateEquivRegs(equiv.post_state, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_NE(lifted->rpo_blocks[0].instructions[4].find("REG_DEAD (reg:SI 75)"), std::string::npos)
        << lifted->FormatSummary();

    ctx->BeginFunction("spurious_mem_equiv_store_neg_verify");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const RightInverseResult res = verifier.VerifyUpdateEquivRegsRightInverse(equiv.post_state);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 6 a2) (const_int 1)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (mem:SI (symbol_ref:SI (\"__test_a\"))))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 4 a0) (const_int 7)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 76) (reg:SI 75))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 77) (plus:SI (reg:SI 76) (reg:SI 73)))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"__test_out\"))) (reg:SI 5 a1))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 78) (plus:SI (reg:SI 75) (reg:SI 77)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 78) (reg:SI 72)))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    ctx->BeginFunction("spurious_mem_equiv_alu_neg_fwd");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot flow = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kPropagateBlock, pre, {}, o2_prof.optimize_level, o2_prof.c_flags);
    const SubfunctionBoundarySnapshot equiv =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, flow.post_state, {},
                                          o2_prof.optimize_level, o2_prof.c_flags);

    ASSERT_NE(equiv.post_state.rpo_blocks[0].instructions[3].find("REG_DEAD (reg:SI 75)"),
              std::string::npos)
        << equiv.post_state.FormatSummary();

    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertUpdateEquivRegs(equiv.post_state, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    // Without any `MEM` equiv hazard, `CandidatePreservesSched1Achievability`
    // is NOT bypassed on this non-`sched1`-achievable block.
    EXPECT_NE(lifted->rpo_blocks[0].instructions[3].find("REG_DEAD (reg:SI 75)"), std::string::npos)
        << lifted->FormatSummary();

    ctx->BeginFunction("spurious_mem_equiv_alu_neg_verify");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const RightInverseResult res = verifier.VerifyUpdateEquivRegsRightInverse(equiv.post_state);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 5. Positive (Tier 1 preference: `sched1`-achievable `NonDestDeath` span
  //    must be chosen over a non-`sched1`-achievable `DestDeath` span even when
  //    `cur_has_spurious_mem_equiv == true`):
  //    Under backwards `sched1`, `after` (`r76 = 42`, priority 2 via `DEP_ANTI`
  //    to `q_dest` at priority 2) has a `DEP_ANTI` edge to `p_later` (`r79 = r76 + r81`,
  //    priority 3 via 2-load chain `r80 -> r81`) under `NonDestDeath`, keeping
  //    `p_later -> store_a` before `after -> v0` (`IsAchievable == true`).
  //    Reversing via `DestDeath` rewrites `p_later` from `r76 -> r75`, deleting
  //    the `DEP_ANTI` edge `after -> p_later` so `store_a` (priority 3) strictly
  //    beats `v0` (priority 2) at cycle 0 of backwards scheduling and moves
  //    `p_later -> store_a` after `after -> v0` (`IsAchievable == false`).
  //    Tier 1 rejects `DestDeath` and recovers `k` via `NonDestDeath`,
  //    preserving BOTH `Image(sched1)` and Stage 5 replay.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 80) (mem/u:SI (reg:SI 5 a1)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 81) (mem/u:SI (reg:SI 80)))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 75) (mem:SI (plus:SI (reg:SI 30 fp) (const_int -8))))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 76) (reg:SI 75))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 30 fp) (const_int -8))) (reg:SI 76))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 30 fp) (const_int -6))) (reg:SI 75))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 79) (plus:SI (reg:SI 76) (reg:SI 81)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"__out_a\"))) (reg:SI 79))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 76) (const_int 42))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 76))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    ctx->BeginFunction("spurious_mem_equiv_tier1_nondd_fwd");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot flow = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kPropagateBlock, pre, {}, o2_prof.optimize_level, o2_prof.c_flags);
    const SubfunctionBoundarySnapshot sched =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kScheduleBlockSched1, flow.post_state, {},
                                          o2_prof.optimize_level, o2_prof.c_flags);
    const SubfunctionBoundarySnapshot equiv =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, sched.post_state, {},
                                          o2_prof.optimize_level, o2_prof.c_flags);

    // Confirm `equiv.post_state` has no `REG_EQUIV` on `r75`'s load, `REG_DEAD r75`
    // pulled onto the copy before `clobber`, `k` (`fp-6` store) after `clobber`,
    // and `REG_DEAD r76` at index 0 of `p_later` (`r79`).
    const auto& post_insns = equiv.post_state.rpo_blocks[0].instructions;
    int copy_idx = -1;
    int clobber_idx = -1;
    int k_idx = -1;
    int p_later_idx = -1;
    for (int i = 0; i < static_cast<int>(post_insns.size()); ++i) {
      if (post_insns[i].find("(set (reg:SI 75) (mem:SI") != std::string::npos) {
        ASSERT_EQ(post_insns[i].find("REG_EQUIV"), std::string::npos)
            << equiv.post_state.FormatSummary();
      }
      if (post_insns[i].find("(set (reg:SI 76) (reg:SI 75))") != std::string::npos) {
        copy_idx = i;
      }
      if (post_insns[i].find("(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int -8)))") !=
          std::string::npos) {
        clobber_idx = i;
      }
      if (post_insns[i].find("(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int -6)))") !=
          std::string::npos) {
        k_idx = i;
      }
      if (post_insns[i].find("(set (reg:SI 79)") != std::string::npos) {
        p_later_idx = i;
      }
    }
    ASSERT_GE(copy_idx, 0) << equiv.post_state.FormatSummary();
    ASSERT_GT(clobber_idx, copy_idx) << equiv.post_state.FormatSummary();
    ASSERT_GT(k_idx, clobber_idx) << equiv.post_state.FormatSummary();
    ASSERT_GT(p_later_idx, k_idx) << equiv.post_state.FormatSummary();
    ASSERT_NE(post_insns[copy_idx].find("REG_DEAD (reg:SI 75)"), std::string::npos)
        << equiv.post_state.FormatSummary();
    ASSERT_NE(post_insns[p_later_idx].find("(expr_list:REG_DEAD (reg:SI 76)"), std::string::npos)
        << equiv.post_state.FormatSummary();

    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertUpdateEquivRegs(equiv.post_state, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    // Tier 1 must recover `NonDestDeath` (`REG_DEAD r75` on `k`, keeping
    // `REG_DEAD r76` on `p_later`), preserving `Image(sched1)`!
    EXPECT_EQ(lifted->rpo_blocks[0].instructions[copy_idx].find("REG_DEAD (reg:SI 75)"),
              std::string::npos)
        << lifted->FormatSummary();
    EXPECT_NE(lifted->rpo_blocks[0].instructions[k_idx].find("REG_DEAD (reg:SI 75)"),
              std::string::npos)
        << lifted->FormatSummary();
    EXPECT_NE(lifted->rpo_blocks[0].instructions[p_later_idx].find("REG_DEAD (reg:SI 76)"),
              std::string::npos)
        << lifted->FormatSummary();

    // Verify `*lifted` remains strictly in `Image(sched1)`.
    ctx->BeginFunction("spurious_mem_equiv_tier1_nondd_sched_verify");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot sched_replay = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kScheduleBlockSched1, *lifted, {}, o2_prof.optimize_level, o2_prof.c_flags);
    EXPECT_EQ(sched_replay.post_state.rpo_blocks[0].instructions,
              lifted->rpo_blocks[0].instructions);

    ctx->BeginFunction("spurious_mem_equiv_tier1_nondd_verify");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const RightInverseResult res = verifier.VerifyUpdateEquivRegsRightInverse(equiv.post_state);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertUpdateEquivRegsTest, InvertUpdateEquivRegsWithChoicesCopy1Alternatives) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-fno-schedule-insns"}};

  auto run_update_equiv_forward = [&](const RtlControlFlowGraph& in_cfg) {
    ctx->BeginFunction("copy1_choice_probe");
    hooks->ApplyCompilationProfile(o2_prof);
    return hooks
        ->ExecuteSubfunctionBoundary(SubfunctionId::kUpdateEquivRegs, in_cfg, {},
                                     o2_prof.optimize_level, o2_prof.c_flags)
        .post_state;
  };

  // Positive: `pre_cfg` has two independent `optimize_reg_copy_1` sites
  // (`r72 = a0; r73 = a0 + 1 (REG_DEAD a0); r76 = r72 + r73` and
  //  `r74 = a1; r75 = a1 + 2 (REG_DEAD a1); r77 = r74 + r75`).
  // After forward `update_equiv_regs`, `optimize_reg_copy_1` pulls `REG_DEAD`
  // onto both copies and substitutes `r72`/`r74`. All 4 alternatives
  // (`alt == 0` reverse both, `alt == 1` skip all, `alt == 2`/`3` skip one site)
  // must emit the identical invariant 4-alternative `ChoicePoint` and replay
  // identically under GCC `update_equiv_regs`.
  {
    RtlControlFlowGraph pre_cfg;
    pre_cfg.pass = RtlPassKind::kSched;
    pre_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    pre_cfg.sideband.reg_n_sets = {{72, 1}, {73, 1}, {74, 1}, {75, 1}, {76, 1}, {77, 1}};
    pre_cfg.sideband.reg_n_refs = {{72, 2}, {73, 2}, {74, 2}, {75, 2}, {76, 2}, {77, 2}};
    pre_cfg.sideband.reg_n_deaths = {{72, 1}, {73, 1}, {74, 1}, {75, 1}, {76, 1}, {77, 1}};
    pre_cfg.sideband.reg_live_length = {{72, 4}, {73, 3}, {74, 4}, {75, 3}, {76, 2}, {77, 2}};
    pre_cfg.sideband.max_regno = 78;
    pre_cfg.rpo_blocks.resize(1);
    auto& b0 = pre_cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    b0.AddPatternOnly(
        "(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 74) (reg:SI 5 a1))");
    b0.AddPatternOnly(
        "(set (reg:SI 75) (plus:SI (reg:SI 5 a1) (const_int 2))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 76) (plus:SI (reg:SI 72) (reg:SI 73))) "
        "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 73) (nil)))");
    b0.AddPatternOnly(
        "(set (reg:SI 77) (plus:SI (reg:SI 74) (reg:SI 75))) "
        "(expr_list:REG_DEAD (reg:SI 74) (expr_list:REG_DEAD (reg:SI 75) (nil)))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 76) (reg:SI 77))) "
        "(expr_list:REG_DEAD (reg:SI 76) (expr_list:REG_DEAD (reg:SI 77) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();

    const RtlControlFlowGraph canonical_post = run_update_equiv_forward(pre_cfg);
    ASSERT_NE(canonical_post.rpo_blocks[0].instructions[0].find("REG_DEAD (reg:SI 4 a0)"),
              std::string::npos)
        << canonical_post.FormatSummary();
    ASSERT_NE(canonical_post.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 5 a1)"),
              std::string::npos)
        << canonical_post.FormatSummary();

    std::vector<ChoicePoint> choices0;
    const absl::StatusOr<RtlControlFlowGraph> alt0 =
        InvertUpdateEquivRegsWithChoices(canonical_post, o2_prof, {}, &choices0);
    ASSERT_TRUE(alt0.ok()) << alt0.status();
    ASSERT_EQ(choices0.size(), 1u);
    EXPECT_EQ(choices0[0].stage, PipelineStage::kStage5LregLocalAlloc);
    EXPECT_EQ(choices0[0].debug_label, "stage5_copy1_b0");
    EXPECT_EQ(choices0[0].scope.block_indices, (absl::btree_set<size_t>{0}));
    EXPECT_EQ(choices0[0].num_alternatives, 4u);
    // `alt == 0` reverses both copy sites (`REG_DEAD a0`/`a1` moved off copies).
    EXPECT_EQ(alt0->rpo_blocks[0].instructions[0].find("REG_DEAD"), std::string::npos);
    EXPECT_EQ(alt0->rpo_blocks[0].instructions[2].find("REG_DEAD"), std::string::npos);

    // `alt == 1` skips all non-forced copy sites while preserving `ChoicePoint`
    // cardinality invariance.
    StageAssignments asgn1;
    asgn1[choices0[0].choice_id] = 1;
    std::vector<ChoicePoint> choices1;
    const absl::StatusOr<RtlControlFlowGraph> alt1 =
        InvertUpdateEquivRegsWithChoices(canonical_post, o2_prof, asgn1, &choices1);
    ASSERT_TRUE(alt1.ok()) << alt1.status();
    ASSERT_EQ(choices1.size(), 1u);
    EXPECT_EQ(choices1[0].choice_id, choices0[0].choice_id);
    EXPECT_EQ(choices1[0].num_alternatives, 4u);
    EXPECT_NE(alt1->rpo_blocks[0].instructions[0].find("REG_DEAD (reg:SI 4 a0)"),
              std::string::npos);
    EXPECT_NE(alt1->rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 5 a1)"),
              std::string::npos);

    // `alt == 2` and `alt == 3` each skip exactly one copy site (reverse-scan
    // order: site 0 is insn 2 `a1`, site 1 is insn 0 `a0`).
    StageAssignments asgn2;
    asgn2[choices0[0].choice_id] = 2;
    const absl::StatusOr<RtlControlFlowGraph> alt2 =
        InvertUpdateEquivRegsWithChoices(canonical_post, o2_prof, asgn2, nullptr);
    ASSERT_TRUE(alt2.ok()) << alt2.status();
    EXPECT_EQ(alt2->rpo_blocks[0].instructions[0].find("REG_DEAD"), std::string::npos);
    EXPECT_NE(alt2->rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 5 a1)"),
              std::string::npos);

    StageAssignments asgn3;
    asgn3[choices0[0].choice_id] = 3;
    const absl::StatusOr<RtlControlFlowGraph> alt3 =
        InvertUpdateEquivRegsWithChoices(canonical_post, o2_prof, asgn3, nullptr);
    ASSERT_TRUE(alt3.ok()) << alt3.status();
    EXPECT_NE(alt3->rpo_blocks[0].instructions[0].find("REG_DEAD (reg:SI 4 a0)"),
              std::string::npos);
    EXPECT_EQ(alt3->rpo_blocks[0].instructions[2].find("REG_DEAD"), std::string::npos);

    // Every alternative must be an exact `update_equiv_regs` right-inverse.
    for (const RtlControlFlowGraph* cand : {&*alt0, &*alt1, &*alt2, &*alt3}) {
      const RtlControlFlowGraph replayed = run_update_equiv_forward(*cand);
      const RtlCfgPassComparison cmp = replayed.CompareAgainst(canonical_post);
      EXPECT_TRUE(cmp.MatchesExactly()) << cmp.mismatch_detail;
    }
  }

  // Negative: a copy forced by `cur_has_spurious_mem_equiv` (leaving `REG_DEAD r72`
  // on `(set r73 r72)` before an aliasing store would spuriously attach
  // `REG_EQUIV (mem ...)` onto `r72`) must NOT be emitted as a skippable
  // `stage5_copy1` choice and must still be reversed when `alt == 1` is forced.
  {
    RtlControlFlowGraph pre_cfg;
    pre_cfg.pass = RtlPassKind::kSched;
    pre_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31};
    pre_cfg.sideband.reg_n_sets = {{72, 1}, {73, 1}, {74, 1}};
    pre_cfg.sideband.reg_n_refs = {{72, 3}, {73, 2}, {74, 2}};
    pre_cfg.sideband.reg_n_deaths = {{72, 1}, {73, 1}, {74, 1}};
    pre_cfg.sideband.reg_live_length = {{72, 3}, {73, 2}, {74, 2}};
    pre_cfg.sideband.max_regno = 75;
    pre_cfg.rpo_blocks.resize(1);
    auto& b0 = pre_cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (mem:SI (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:SI 73) (reg:SI 72))");
    b0.AddPatternOnly(
        "(set (mem:SI (reg:SI 5 a1)) (reg:SI 6 a2)) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))");
    b0.AddPatternOnly(
        "(set (reg:SI 74) (plus:SI (reg:SI 72) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 74))) "
        "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 74) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();

    const RtlControlFlowGraph post = run_update_equiv_forward(pre_cfg);
    // `optimize_reg_copy_1` pulled `REG_DEAD r72` onto insn 1, while insn 0 has
    // NO `REG_EQUIV (mem)` because the aliasing store at insn 2 intervened.
    ASSERT_EQ(post.rpo_blocks[0].instructions[0].find("REG_EQUIV"), std::string::npos);
    ASSERT_NE(post.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:SI 72)"), std::string::npos);

    std::vector<ChoicePoint> choices;
    const absl::StatusOr<RtlControlFlowGraph> lifted =
        InvertUpdateEquivRegsWithChoices(post, o2_prof, {}, &choices);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_TRUE(choices.empty());
    EXPECT_EQ(lifted->rpo_blocks[0].instructions[1].find("REG_DEAD (reg:SI 72)"),
              std::string::npos);
    const RtlControlFlowGraph replayed = run_update_equiv_forward(*lifted);
    const RtlCfgPassComparison cmp = replayed.CompareAgainst(post);
    EXPECT_TRUE(cmp.MatchesExactly()) << cmp.mismatch_detail;
  }
}

TEST_F(InvertUpdateEquivRegsTest, ImplicitCallArgLivenessAndSched1RejectedCopy1Alternatives) {
  const CompilationProfile o2_nosched{.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips1", "-fno-schedule-insns"}};
  const CompilationProfile o2_sched{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // 1. `ImplicitCallUsesReg` (`calls.c:1994-2050`):
  //    Positive: `(set (reg:DF 6 a2) (reg:DF 75)) (REG_DEAD r75)` followed by
  //    `(set (reg:DF 76) (plus:DF (reg:DF 76) (reg:DF 6 a2)))` and a
  //    `(call (mem ...) (const_int 16))` with no explicit `call_fusage` keeps
  //    `a2:DF` live across the `plus:DF` (via implicit call arg use), enabling
  //    `NonDestDeath` reversal of `a2 -> r75` at insn 1.
  //    Negative: with `arg_bytes == 0` (`const_int 0`), `a2` is NOT implicitly
  //    used by the call, so `IsRegLiveAfterInsnInBlock(..., 6, kDf)` is false
  //    and `NonDestDeath` does NOT fire.
  auto make_call_arg_cfg = [](int arg_bytes, bool explicit_empty_fusage) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched;
    cfg.sideband.basic_block_live_at_start[0] = {29, 31, 75, 76};
    cfg.sideband.reg_n_sets = {{75, 1}, {76, 2}};
    cfg.sideband.reg_n_refs = {{75, 2}, {76, 3}};
    cfg.sideband.reg_n_deaths = {{75, 1}, {76, 1}};
    cfg.sideband.reg_live_length = {{75, 4}, {76, 6}};
    cfg.sideband.max_regno = 80;
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DF 6 a2) (reg:DF 75)) (expr_list:REG_DEAD (reg:DF 75) (nil))");
    b0.AddPatternOnly("(set (reg:DF 76) (plus:DF (reg:DF 76) (reg:DF 6 a2)))");
    b0.AddPatternOnly(absl::StrCat(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int ",
        arg_bytes, "))) (clobber (reg:SI 31 ra)) ] )"));
    b0.AddPatternOnly(
        "(set (mem:DF (reg:SI 2 v0)) (reg:DF 76)) (expr_list:REG_DEAD (reg:DF 76) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    if (explicit_empty_fusage) {
      b0.rtl_insns[2].has_explicit_call_fusage = true;
      b0.rtl_insns[2].call_fusage.clear();
    }
    return cfg;
  };

  {
    const RtlControlFlowGraph pos_in =
        make_call_arg_cfg(/*arg_bytes=*/16, /*explicit_empty_fusage=*/false);
    const absl::StatusOr<RtlControlFlowGraph> pos_out =
        InvertUpdateEquivRegsWithChoices(pos_in, o2_nosched, {}, nullptr);
    ASSERT_TRUE(pos_out.ok()) << pos_out.status();
    EXPECT_EQ(pos_out->rpo_blocks[0].instructions[0].find("REG_DEAD"), std::string::npos)
        << pos_out->FormatSummary();
    EXPECT_NE(pos_out->rpo_blocks[0].instructions[1].find("REG_DEAD (reg:DF 75)"),
              std::string::npos)
        << pos_out->FormatSummary();
  }
  {
    const RtlControlFlowGraph neg_zero_bytes =
        make_call_arg_cfg(/*arg_bytes=*/0, /*explicit_empty_fusage=*/false);
    const absl::StatusOr<RtlControlFlowGraph> neg_out =
        InvertUpdateEquivRegsWithChoices(neg_zero_bytes, o2_nosched, {}, nullptr);
    ASSERT_TRUE(neg_out.ok()) << neg_out.status();
    EXPECT_NE(neg_out->rpo_blocks[0].instructions[0].find("REG_DEAD (reg:DF 75)"),
              std::string::npos)
        << neg_out->FormatSummary();
  }
  {
    const RtlControlFlowGraph neg_explicit_fusage =
        make_call_arg_cfg(/*arg_bytes=*/16, /*explicit_empty_fusage=*/true);
    const absl::StatusOr<RtlControlFlowGraph> neg_out =
        InvertUpdateEquivRegsWithChoices(neg_explicit_fusage, o2_nosched, {}, nullptr);
    ASSERT_TRUE(neg_out.ok()) << neg_out.status();
    EXPECT_NE(neg_out->rpo_blocks[0].instructions[0].find("REG_DEAD (reg:DF 75)"),
              std::string::npos)
        << neg_out->FormatSummary();
  }

  // 1b. O32 2-float call (`mips.c:2881-2882` `bias = 1` puts 2nd `SF` in `$f14` = 46):
  //     Positive: `arg_bytes == 8` treats `$f14` as implicitly read, reversing `$f14 -> r75`.
  //     Negative: `arg_bytes == 4` (single `SF` in `$f12`) does NOT treat `$f14` as read.
  auto make_fp14_call_arg_cfg = [](int arg_bytes) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched;
    cfg.sideband.basic_block_live_at_start[0] = {29, 31, 75, 76};
    cfg.sideband.reg_n_sets = {{75, 1}, {76, 2}};
    cfg.sideband.reg_n_refs = {{75, 2}, {76, 3}};
    cfg.sideband.reg_n_deaths = {{75, 1}, {76, 1}};
    cfg.sideband.reg_live_length = {{75, 4}, {76, 6}};
    cfg.sideband.max_regno = 80;
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SF 46 $f14) (reg:SF 75)) (expr_list:REG_DEAD (reg:SF 75) (nil))");
    b0.AddPatternOnly("(set (reg:SF 76) (plus:SF (reg:SF 76) (reg:SF 46 $f14)))");
    b0.AddPatternOnly(absl::StrCat(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee_ff\"))) (const_int ",
        arg_bytes, "))) (clobber (reg:SI 31 ra)) ] )"));
    b0.AddPatternOnly(
        "(set (mem:SF (reg:SI 2 v0)) (reg:SF 76)) (expr_list:REG_DEAD (reg:SF 76) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    return cfg;
  };
  {
    const absl::StatusOr<RtlControlFlowGraph> pos_ff = InvertUpdateEquivRegsWithChoices(
        make_fp14_call_arg_cfg(/*arg_bytes=*/8), o2_nosched, {}, nullptr);
    ASSERT_TRUE(pos_ff.ok()) << pos_ff.status();
    EXPECT_EQ(pos_ff->rpo_blocks[0].instructions[0].find("REG_DEAD"), std::string::npos)
        << pos_ff->FormatSummary();
    EXPECT_NE(pos_ff->rpo_blocks[0].instructions[1].find("REG_DEAD (reg:SF 75)"), std::string::npos)
        << pos_ff->FormatSummary();

    const absl::StatusOr<RtlControlFlowGraph> neg_f1 = InvertUpdateEquivRegsWithChoices(
        make_fp14_call_arg_cfg(/*arg_bytes=*/4), o2_nosched, {}, nullptr);
    ASSERT_TRUE(neg_f1.ok()) << neg_f1.status();
    EXPECT_NE(neg_f1->rpo_blocks[0].instructions[0].find("REG_DEAD (reg:SF 75)"), std::string::npos)
        << neg_f1->FormatSummary();
  }

  // 1c. 64-bit ABI (`-mips3 -mabi=64`, `config/mips/abi64.h:84-102`): 5th GP arg
  //     `$8` (`t0`, offset 32) is implicitly read when `arg_bytes == 40` (positive)
  //     and NOT read when `arg_bytes == 32` or under O32 (negatives).
  {
    const CompilationProfile abi64_nosched{
        .optimize_level = 2, .c_flags = {"-O2", "-mips3", "-mabi=64", "-fno-schedule-insns"}};
    auto make_gp8_cfg = [](int arg_bytes) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kSched;
      cfg.sideband.basic_block_live_at_start[0] = {29, 31, 75, 76};
      cfg.sideband.reg_n_sets = {{75, 1}, {76, 2}};
      cfg.sideband.reg_n_refs = {{75, 2}, {76, 3}};
      cfg.sideband.reg_n_deaths = {{75, 1}, {76, 1}};
      cfg.sideband.reg_live_length = {{75, 4}, {76, 6}};
      cfg.sideband.max_regno = 80;
      cfg.rpo_blocks.resize(1);
      auto& b0 = cfg.rpo_blocks[0];
      b0.id = 0;
      b0.AddPatternOnly("(set (reg:DI 8 t0) (reg:DI 75)) (expr_list:REG_DEAD (reg:DI 75) (nil))");
      b0.AddPatternOnly("(set (reg:DI 76) (plus:DI (reg:DI 76) (reg:DI 8 t0)))");
      b0.AddPatternOnly(
          absl::StrCat("(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI "
                       "(\"callee_64\"))) (const_int ",
                       arg_bytes, "))) (clobber (reg:SI 31 ra)) ] )"));
      b0.AddPatternOnly(
          "(set (mem:DI (reg:SI 2 v0)) (reg:DI 76)) (expr_list:REG_DEAD (reg:DI 76) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (nil)))");
      b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
      b0.SyncRtlInsnsFromInstructions();
      return cfg;
    };
    const absl::StatusOr<RtlControlFlowGraph> pos64 =
        InvertUpdateEquivRegsWithChoices(make_gp8_cfg(40), abi64_nosched, {}, nullptr);
    ASSERT_TRUE(pos64.ok()) << pos64.status();
    EXPECT_EQ(pos64->rpo_blocks[0].instructions[0].find("REG_DEAD"), std::string::npos)
        << pos64->FormatSummary();
    EXPECT_NE(pos64->rpo_blocks[0].instructions[1].find("REG_DEAD (reg:DI 75)"), std::string::npos)
        << pos64->FormatSummary();

    const absl::StatusOr<RtlControlFlowGraph> neg64 =
        InvertUpdateEquivRegsWithChoices(make_gp8_cfg(32), abi64_nosched, {}, nullptr);
    ASSERT_TRUE(neg64.ok()) << neg64.status();
    EXPECT_NE(neg64->rpo_blocks[0].instructions[0].find("REG_DEAD (reg:DI 75)"), std::string::npos)
        << neg64->FormatSummary();
  }

  // 2. `sched1`-rejected `copy1` choice alternative (`local-alloc.c:755-839`):
  //    Under `-O2` (`runs_sched1 = true`), reversing `(set a2 r75) (REG_DEAD r75)`
  //    into `(set r76 (plus r76 a2))` breaks `kSched1` achievability on the
  //    current `[copy, plus, call]` order (since `kSched1` prioritizes `plus`
  //    ahead of `copy`). `alt = 0` must keep the copy un-reversed to preserve
  //    `kSched1` achievability while advertising a `stage5_copy1_b0` force
  //    alternative whose `alt = 1` reverses the copy so Stage 6 can guide
  //    upstream instruction order.
  {
    const RtlControlFlowGraph sched_in =
        make_call_arg_cfg(/*arg_bytes=*/16, /*explicit_empty_fusage=*/false);
    std::vector<ChoicePoint> choices;
    const absl::StatusOr<RtlControlFlowGraph> alt0 =
        InvertUpdateEquivRegsWithChoices(sched_in, o2_sched, {}, &choices);
    ASSERT_TRUE(alt0.ok()) << alt0.status();
    EXPECT_NE(alt0->rpo_blocks[0].instructions[0].find("REG_DEAD (reg:DF 75)"), std::string::npos)
        << alt0->FormatSummary();
    ASSERT_EQ(choices.size(), 1u);
    EXPECT_EQ(choices[0].debug_label, "stage5_copy1_b0");
    EXPECT_EQ(choices[0].num_alternatives, 2u);

    StageAssignments asgn1;
    asgn1[choices[0].choice_id] = 1;
    std::vector<ChoicePoint> choices1;
    const absl::StatusOr<RtlControlFlowGraph> alt1 =
        InvertUpdateEquivRegsWithChoices(sched_in, o2_sched, asgn1, &choices1);
    ASSERT_TRUE(alt1.ok()) << alt1.status();
    ASSERT_EQ(choices1.size(), 1u);
    EXPECT_EQ(choices1[0].num_alternatives, 2u);
    EXPECT_EQ(alt1->rpo_blocks[0].instructions[0].find("REG_DEAD"), std::string::npos)
        << alt1->FormatSummary();
    EXPECT_NE(alt1->rpo_blocks[0].instructions[1].find("REG_DEAD (reg:DF 75)"), std::string::npos)
        << alt1->FormatSummary();
  }
}

INSTANTIATE_TEST_SUITE_P(AllRoundTripCases, InvertUpdateEquivRegsRoundTripTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

}  // namespace
}  // namespace rom_nom_nom::lifter
