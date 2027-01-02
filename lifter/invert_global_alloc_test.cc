#include "lifter/invert_global_alloc.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "core/round_trip_test_cases.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/right_inverse_verifier.h"
#include "gcc_harness/shared_corpus_trace_loader.h"
#include "gcc_harness/subfunction_inverse_provider.h"
#include "gtest/gtest.h"
#include "lifter/cumulative_lift_chain.h"
#include "lifter/invert_alter_reg.h"
#include "lifter/invert_reload.h"
#include "lifter/pass00_final_and_gas.h"
#include "lifter/pass01_dbr_schedule.h"
#include "lifter/pass02_jump2_cross_jump.h"
#include "lifter/pass03_sched2_post_reload.h"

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

class GlobalAllocOnlyInverseProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertGlobalAlloc(const RtlControlFlowGraph& greg_cfg) const override {
    absl::StatusOr<RtlControlFlowGraph> res = ::rom_nom_nom::lifter::InvertGlobalAlloc(greg_cfg);
    return res.ok() ? *res : RtlControlFlowGraph{};
  }

  RtlControlFlowGraph InvertGlobalAlloc(const RtlControlFlowGraph& greg_cfg,
                                        const CompilationProfile& profile) const override {
    absl::StatusOr<RtlControlFlowGraph> res =
        ::rom_nom_nom::lifter::InvertGlobalAlloc(greg_cfg, profile);
    return res.ok() ? *res : RtlControlFlowGraph{};
  }
};

class CorruptedGlobalAllocInverseProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertGlobalAlloc(const RtlControlFlowGraph& greg_cfg) const override {
    RtlControlFlowGraph corrupted = greg_cfg;
    corrupted.pass = RtlPassKind::kLreg;
    corrupted.sideband.reg_renumber[72] = 15;
    if (!corrupted.rpo_blocks.empty()) {
      corrupted.rpo_blocks[0].instructions.clear();
      corrupted.rpo_blocks[0].instructions.push_back("(set (reg:SI 2 v0) (const_int 999999))");
      corrupted.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    }
    return corrupted;
  }
  using SubfunctionInverseProvider::InvertGlobalAlloc;
};

class InvertGlobalAllocTest : public ::testing::Test {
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

GccContext* InvertGlobalAllocTest::ctx = nullptr;
FunctionHooks* InvertGlobalAllocTest::hooks = nullptr;

// Positive synthetic test 1: Upward-exposed single-block `global_alloc` pseudo recovery
// without relying on incoming oracle liveness sidebands.
TEST_F(InvertGlobalAllocTest, ReversesIsolatedSingleBlockGlobalAllocation) {
  ctx->BeginFunction("isolated_fn");
  const CompilationProfile o2_profile{.optimize_level = 2, .c_flags = {"-O2"}};
  hooks->ApplyCompilationProfile(o2_profile);

  RtlControlFlowGraph lreg_pre;
  lreg_pre.pass = RtlPassKind::kLreg;
  lreg_pre.rpo_blocks.resize(1);
  lreg_pre.rpo_blocks[0].id = 0;
  lreg_pre.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 4 a0))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  lreg_pre.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (ashift:SI (reg:SI 72) (const_int 2))) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))");
  lreg_pre.rpo_blocks[0].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  const SubfunctionBoundarySnapshot snap =
      hooks->ExecuteSubfunctionBoundary(SubfunctionId::kGlobalAlloc, lreg_pre);
  ASSERT_EQ(snap.post_state.pass, RtlPassKind::kGreg);
  ASSERT_TRUE(snap.post_state.sideband.reg_renumber.contains(72));

  absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(snap.post_state, o2_profile);
  ASSERT_TRUE(lifted.ok()) << lifted.status();
  EXPECT_EQ(lifted->pass, RtlPassKind::kLreg);
  EXPECT_TRUE(lifted->sideband.reg_renumber.empty());
  EXPECT_TRUE(lifted->sideband.basic_block_live_at_start[0].contains(72));
  EXPECT_GE(lifted->sideband.max_regno, 73);

  GlobalAllocOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  RightInverseResult vres = verifier.VerifyGlobalAllocRightInverse(snap.post_state);
  EXPECT_TRUE(vres.matches) << vres.diff_detail;
}

// Positive synthetic test 2: Multi-block CFG partitioning global vs. block-local pseudos.
TEST_F(InvertGlobalAllocTest, PartitionsMultiBlockGlobalPseudoFromBlockLocalPseudo) {
  ctx->BeginFunction("partition_fn");
  const CompilationProfile o2_profile{.optimize_level = 2, .c_flags = {"-O2"}};
  hooks->ApplyCompilationProfile(o2_profile);

  RtlControlFlowGraph lreg_pre;
  lreg_pre.pass = RtlPassKind::kLreg;
  lreg_pre.sideband.max_regno = 74;
  // Pseudo 72 is local to block 0 and pre-assigned by `local-alloc` to `$3` (`v1`).
  // Pseudo 73 spans blocks 0, 1, and 2 and is left unassigned for `global_alloc`.
  lreg_pre.sideband.reg_renumber[72] = 3;

  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.instructions = {
      "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
      "(set (reg:SI 73) (ashift:SI (reg:SI 72) (const_int 2))) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))",
      "(set (pc) (if_then_else (gt:SI (reg:SI 5 a1) (const_int 0)) (label_ref L0) (pc))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
  };
  bb0.successors = {1, 2};
  bb0.SyncRtlInsnsFromInstructions();

  RtlBasicBlock bb1;
  bb1.id = 1;
  bb1.instructions = {
      "(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int 10)))",
  };
  bb1.successors = {2};
  bb1.SyncRtlInsnsFromInstructions();

  RtlBasicBlock bb2;
  bb2.id = 2;
  bb2.has_label = true;
  bb2.instructions = {
      "(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))",
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))",
  };
  bb2.successors = {};
  bb2.SyncRtlInsnsFromInstructions();

  lreg_pre.rpo_blocks = {bb0, bb1, bb2};

  const SubfunctionBoundarySnapshot snap =
      hooks->ExecuteSubfunctionBoundary(SubfunctionId::kGlobalAlloc, lreg_pre);
  ASSERT_TRUE(snap.post_state.sideband.reg_renumber.contains(72));
  ASSERT_TRUE(snap.post_state.sideband.reg_renumber.contains(73));

  absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(snap.post_state, o2_profile);
  ASSERT_TRUE(lifted.ok()) << lifted.status();
  EXPECT_EQ(lifted->pass, RtlPassKind::kLreg);
  // Local pseudo 72 remains assigned; multi-block pseudo 73 is stripped.
  EXPECT_TRUE(lifted->sideband.reg_renumber.contains(72));
  EXPECT_EQ(lifted->sideband.reg_renumber.at(72), 3);
  EXPECT_FALSE(lifted->sideband.reg_renumber.contains(73));

  GlobalAllocOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  RightInverseResult vres = verifier.VerifyGlobalAllocRightInverse(snap.post_state);
  EXPECT_TRUE(vres.matches) << vres.diff_detail;
}

// Positive synthetic test 3: Single-block pseudo live at block start (`basic_block_live_at_start`)
// or with non-unit `reg_n_deaths` is identified as global and stripped purely via RTL liveness.
TEST_F(InvertGlobalAllocTest, StripsSingleBlockPseudoLiveAtBlockStartOrWithMultipleDeaths) {
  ctx->BeginFunction("strip_sb_fn");
  const CompilationProfile o2_profile{.optimize_level = 2, .c_flags = {"-O2"}};
  hooks->ApplyCompilationProfile(o2_profile);

  RtlControlFlowGraph lreg_pre;
  lreg_pre.pass = RtlPassKind::kLreg;
  lreg_pre.sideband.max_regno = 75;
  lreg_pre.sideband.reg_renumber[72] = 3;  // Block-local pseudo in block 0.

  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.instructions = {
      "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 3))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
      "(set (reg:SI 74) (plus:SI (reg:SI 72) (reg:SI 5 a1))) "
      "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))",
      "(set (reg:SI 73) (ashift:SI (reg:SI 74) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:SI 74) (nil))",
      "(set (reg:SI 74) (plus:SI (reg:SI 73) (const_int 5)))",
      "(set (reg:SI 73) (plus:SI (reg:SI 73) (reg:SI 74))) "
      "(expr_list:REG_DEAD (reg:SI 74) (nil))",
  };
  bb0.successors = {1};
  bb0.SyncRtlInsnsFromInstructions();

  RtlBasicBlock bb1;
  bb1.id = 1;
  bb1.has_label = true;
  bb1.instructions = {
      "(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))",
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))",
  };
  bb1.successors = {};
  bb1.SyncRtlInsnsFromInstructions();

  lreg_pre.rpo_blocks = {bb0, bb1};

  const SubfunctionBoundarySnapshot snap =
      hooks->ExecuteSubfunctionBoundary(SubfunctionId::kGlobalAlloc, lreg_pre);
  ASSERT_TRUE(snap.post_state.sideband.reg_renumber.contains(72));
  ASSERT_TRUE(snap.post_state.sideband.reg_renumber.contains(73));
  ASSERT_TRUE(snap.post_state.sideband.reg_renumber.contains(74));

  RtlControlFlowGraph stripped = snap.post_state;
  stripped.sideband.basic_block_live_at_start.clear();
  stripped.sideband.reg_n_deaths.clear();
  stripped.sideband.reg_n_refs.clear();
  stripped.sideband.reg_n_sets.clear();
  stripped.sideband.reg_live_length.clear();
  stripped.sideband.reg_n_calls_crossed.clear();

  absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(stripped, o2_profile);
  ASSERT_TRUE(lifted.ok()) << lifted.status();
  EXPECT_EQ(lifted->pass, RtlPassKind::kLreg);
  EXPECT_TRUE(lifted->sideband.reg_renumber.contains(72));
  EXPECT_FALSE(lifted->sideband.reg_renumber.contains(73));
  EXPECT_FALSE(lifted->sideband.reg_renumber.contains(74));

  GlobalAllocOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  RightInverseResult direct_res = verifier.VerifyGlobalAllocRightInverse(stripped);
  EXPECT_TRUE(direct_res.matches) << direct_res.diff_detail;
}

// Positive synthetic test 4: Call-crossing callee-saved GPR and FPR global allocation.
TEST_F(InvertGlobalAllocTest, ReversesCallCrossingCalleeSavedAndFloatingPointGlobalAlloc) {
  FunctionCompilationTrace trace = hooks->TraceForwardCompilation(
      "double ext_fn(double x);\n"
      "double compute(double a, int n) {\n"
      "  int i;\n"
      "  double acc = a;\n"
      "  for (i = 0; i < n; ++i) {\n"
      "    acc += ext_fn(acc);\n"
      "  }\n"
      "  return acc;\n"
      "}\n",
      "compute", {"-O2"});

  GlobalAllocOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  bool found_global_alloc = false;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kGlobalAlloc) {
      found_global_alloc = true;
      absl::StatusOr<RtlControlFlowGraph> lifted =
          InvertGlobalAlloc(snap.post_state, trace.stage0_input.profile);
      ASSERT_TRUE(lifted.ok()) << lifted.status();
      EXPECT_EQ(lifted->pass, RtlPassKind::kLreg);
      EXPECT_LT(lifted->sideband.reg_renumber.size(), snap.post_state.sideband.reg_renumber.size());

      RightInverseResult boundary_res = verifier.VerifySubfunctionBoundaryRightInverse(snap);
      EXPECT_TRUE(boundary_res.matches) << boundary_res.diff_detail;

      RightInverseResult direct_res = verifier.VerifyGlobalAllocRightInverse(snap.post_state);
      EXPECT_TRUE(direct_res.matches) << direct_res.diff_detail;
    }
  }
  EXPECT_TRUE(found_global_alloc);
}

// Positive synthetic test 5: `-O0` `stupid_life_analysis` global allocation boundary
// WITHOUT relying on `reg_n_deaths[0]` in incoming sidebands.
TEST_F(InvertGlobalAllocTest, ReversesStupidLifeAnalysisAtO0WithoutSidebandSentinel) {
  FunctionCompilationTrace trace = hooks->TraceForwardCompilation(
      "int sum_range(int a, int b) {\n"
      "  register int total = 0;\n"
      "  register int i;\n"
      "  for (i = a; i < b; ++i) {\n"
      "    total += i;\n"
      "  }\n"
      "  return total;\n"
      "}\n",
      "sum_range", {"-O0"});

  GlobalAllocOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  bool found_global_alloc = false;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kGlobalAlloc) {
      found_global_alloc = true;
      RtlControlFlowGraph stripped = snap.post_state;
      stripped.sideband.basic_block_live_at_start.clear();
      stripped.sideband.reg_n_deaths.clear();
      stripped.sideband.reg_n_refs.clear();
      stripped.sideband.reg_n_sets.clear();
      stripped.sideband.reg_live_length.clear();
      stripped.sideband.reg_n_calls_crossed.clear();
      ASSERT_FALSE(stripped.sideband.reg_n_deaths.contains(0));

      absl::StatusOr<RtlControlFlowGraph> lifted =
          InvertGlobalAlloc(stripped, trace.stage0_input.profile);
      ASSERT_TRUE(lifted.ok()) << lifted.status();
      EXPECT_EQ(lifted->pass, RtlPassKind::kLreg);
      EXPECT_FALSE(lifted->sideband.reg_renumber.empty());
      for (const auto& [regno, hr] : lifted->sideband.reg_renumber) {
        EXPECT_GE(regno, 72);
        EXPECT_GE(hr, 0);
        EXPECT_LT(hr, 68);
      }

      RightInverseResult boundary_res = verifier.VerifySubfunctionBoundaryRightInverse(snap);
      EXPECT_TRUE(boundary_res.matches) << boundary_res.diff_detail;

      hooks->ApplyCompilationProfile(trace.stage0_input.profile);
      RightInverseResult stripped_res = verifier.VerifyGlobalAllocRightInverse(stripped);
      EXPECT_TRUE(stripped_res.matches) << stripped_res.diff_detail;
    }
  }
  EXPECT_TRUE(found_global_alloc);
}

// Positive synthetic test 6: Preserves Step 34 zero-occurrence phantom `alter_reg` pseudos
// (`reg_n_refs = 2, reg_n_sets = 0`) unchanged across `InvertGlobalAlloc` while still
// satisfying `VerifyGlobalAllocRightInverse`.
TEST_F(InvertGlobalAllocTest, PreservesZeroOccurrencePhantomAlterRegPseudos) {
  ctx->BeginFunction("phantom_fn");
  const CompilationProfile o2_profile{.optimize_level = 2, .c_flags = {"-O2"}};
  hooks->ApplyCompilationProfile(o2_profile);

  RtlControlFlowGraph lreg_pre;
  lreg_pre.pass = RtlPassKind::kLreg;
  lreg_pre.sideband.max_regno = 75;
  lreg_pre.sideband.reg_renumber[72] = 3;
  // Pseudo 74 is a zero-occurrence `combine`-eliminated phantom temporary (`reg_n_refs = 2`,
  // `reg_n_deaths = 1`, `reg_live_length = 2`, `reg_n_sets` absent, `reg_renumber` absent).
  lreg_pre.sideband.reg_n_refs[74] = 2;
  lreg_pre.sideband.reg_n_deaths[74] = 1;
  lreg_pre.sideband.reg_live_length[74] = 2;

  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.instructions = {
      "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
      "(set (reg:SI 73) (ashift:SI (reg:SI 72) (const_int 2))) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))",
  };
  bb0.successors = {1};
  bb0.SyncRtlInsnsFromInstructions();

  RtlBasicBlock bb1;
  bb1.id = 1;
  bb1.has_label = true;
  bb1.instructions = {
      "(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))",
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))",
  };
  bb1.successors = {};
  bb1.SyncRtlInsnsFromInstructions();

  lreg_pre.rpo_blocks = {bb0, bb1};

  const SubfunctionBoundarySnapshot snap =
      hooks->ExecuteSubfunctionBoundary(SubfunctionId::kGlobalAlloc, lreg_pre);
  ASSERT_TRUE(snap.post_state.sideband.reg_renumber.contains(72));
  ASSERT_TRUE(snap.post_state.sideband.reg_renumber.contains(73));
  ASSERT_FALSE(snap.post_state.sideband.reg_renumber.contains(74));

  RtlControlFlowGraph greg_in = snap.post_state;
  greg_in.sideband.basic_block_live_at_start.clear();
  greg_in.sideband.reg_n_refs.clear();
  greg_in.sideband.reg_n_sets.clear();
  greg_in.sideband.reg_n_deaths.clear();
  greg_in.sideband.reg_live_length.clear();
  greg_in.sideband.reg_n_calls_crossed.clear();
  greg_in.sideband.reg_n_refs[74] = 2;
  greg_in.sideband.reg_n_deaths[74] = 1;
  greg_in.sideband.reg_live_length[74] = 2;

  absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(greg_in, o2_profile);
  ASSERT_TRUE(lifted.ok()) << lifted.status();
  EXPECT_EQ(lifted->sideband.reg_n_refs[74], 2);
  EXPECT_EQ(lifted->sideband.reg_n_deaths[74], 1);
  EXPECT_EQ(lifted->sideband.reg_live_length[74], 2);
  EXPECT_FALSE(lifted->sideband.reg_n_sets.contains(74));
  EXPECT_FALSE(lifted->sideband.reg_renumber.contains(74));
  EXPECT_GE(lifted->sideband.max_regno, 75);
  EXPECT_TRUE(lifted->sideband.reg_renumber.contains(72));
  EXPECT_FALSE(lifted->sideband.reg_renumber.contains(73));

  GlobalAllocOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  RightInverseResult vres = verifier.VerifyGlobalAllocRightInverse(greg_in);
  EXPECT_TRUE(vres.matches) << vres.diff_detail;
}

// Negative test 1: Rejects empty CFG.
TEST_F(InvertGlobalAllocTest, RejectsEmptyCfg) {
  RtlControlFlowGraph empty_cfg;
  EXPECT_FALSE(InvertGlobalAlloc(empty_cfg).ok());
}

// Negative test 2: Rejects malformed S-expression instruction.
TEST_F(InvertGlobalAllocTest, RejectsMalformedSexprInstruction) {
  RtlControlFlowGraph bad_cfg;
  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.instructions = {"(set (reg:SI 72) (plus:SI (reg:SI 4 a0)"};
  bad_cfg.rpo_blocks.push_back(bb0);

  EXPECT_FALSE(InvertGlobalAlloc(bad_cfg).ok());
}

// Negative test 3: Rejects out-of-bounds successor or addr_vec_targets edge.
TEST_F(InvertGlobalAllocTest, RejectsOutOfBoundsCfgEdges) {
  RtlControlFlowGraph bad_succ_cfg;
  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.instructions = {"(set (reg:SI 2 v0) (const_int 0))"};
  bb0.successors = {3};
  bad_succ_cfg.rpo_blocks.push_back(bb0);
  EXPECT_FALSE(InvertGlobalAlloc(bad_succ_cfg).ok());

  RtlControlFlowGraph bad_target_cfg;
  RtlBasicBlock bb_tbl;
  bb_tbl.id = 0;
  bb_tbl.instructions = {"(set (reg:SI 2 v0) (const_int 0))"};
  bb_tbl.addr_vec_targets = {2};
  bad_target_cfg.rpo_blocks.push_back(bb_tbl);
  EXPECT_FALSE(InvertGlobalAlloc(bad_target_cfg).ok());
}

// Negative test 4: Rejects invalid register numbers in instructions and sideband tables.
TEST_F(InvertGlobalAllocTest, RejectsInvalidRegistersAndSidebandEntries) {
  RtlControlFlowGraph neg_insn_reg_cfg;
  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.instructions = {"(set (reg:SI -1) (const_int 0))"};
  neg_insn_reg_cfg.rpo_blocks.push_back(bb0);
  EXPECT_FALSE(InvertGlobalAlloc(neg_insn_reg_cfg).ok());

  RtlBasicBlock valid_bb;
  valid_bb.id = 0;
  valid_bb.instructions = {"(set (reg:SI 2 v0) (const_int 0))"};

  RtlControlFlowGraph bad_renumber_key_cfg;
  bad_renumber_key_cfg.rpo_blocks.push_back(valid_bb);
  bad_renumber_key_cfg.sideband.reg_renumber[12] = 2;  // Hard reg key (< 68).
  EXPECT_FALSE(InvertGlobalAlloc(bad_renumber_key_cfg).ok());

  RtlControlFlowGraph fcr31_renumber_key_cfg;
  fcr31_renumber_key_cfg.rpo_blocks.push_back(valid_bb);
  fcr31_renumber_key_cfg.sideband.reg_renumber[67] = 2;  // $fcr31 (67) is a hard reg (< 68).
  EXPECT_FALSE(InvertGlobalAlloc(fcr31_renumber_key_cfg).ok());

  RtlControlFlowGraph bad_renumber_val_cfg;
  bad_renumber_val_cfg.rpo_blocks.push_back(valid_bb);
  bad_renumber_val_cfg.sideband.reg_renumber[72] = 80;  // Target not a hard reg (>= 68).
  EXPECT_FALSE(InvertGlobalAlloc(bad_renumber_val_cfg).ok());

  RtlControlFlowGraph bad_live_bb_cfg;
  bad_live_bb_cfg.rpo_blocks.push_back(valid_bb);
  bad_live_bb_cfg.sideband.basic_block_live_at_start[-1] = {72};  // Negative block index.
  EXPECT_FALSE(InvertGlobalAlloc(bad_live_bb_cfg).ok());

  RtlControlFlowGraph bad_saved_gpr_cfg;
  bad_saved_gpr_cfg.rpo_blocks.push_back(valid_bb);
  bad_saved_gpr_cfg.sideband.saved_gpr_regnos = {40};  // Not a GPR (>= 32).
  EXPECT_FALSE(InvertGlobalAlloc(bad_saved_gpr_cfg).ok());

  RtlControlFlowGraph bad_saved_fpr_cfg;
  bad_saved_fpr_cfg.rpo_blocks.push_back(valid_bb);
  bad_saved_fpr_cfg.sideband.saved_fpr_regnos = {16};  // Not an FPR (< 32).
  EXPECT_FALSE(InvertGlobalAlloc(bad_saved_fpr_cfg).ok());
}

// Negative test 5: Verifies that `VerifyGlobalAllocRightInverse` rejects a corrupted provider.
TEST_F(InvertGlobalAllocTest, VerifierRejectsCorruptedInverseProvider) {
  RtlControlFlowGraph greg_cfg;
  greg_cfg.pass = RtlPassKind::kGreg;
  greg_cfg.sideband.max_regno = 73;
  greg_cfg.sideband.reg_renumber[72] = 2;

  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.instructions = {
      "(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 4 a0)))",
      "(set (reg/i:SI 2 v0) (ashift:SI (reg:SI 72) (const_int 2)))",
      "(use (reg/i:SI 2 v0))",
  };
  bb0.SyncRtlInsnsFromInstructions();
  greg_cfg.rpo_blocks.push_back(bb0);

  CorruptedGlobalAllocInverseProvider bad_provider;
  RightInverseVerifier verifier(ctx, hooks, &bad_provider);
  RightInverseResult vres = verifier.VerifyGlobalAllocRightInverse(greg_cfg);
  EXPECT_FALSE(vres.matches);
}

TEST_F(InvertGlobalAllocTest, RestoresBlockAllocatedMdRegsPseudoSpilledByReloadInGlobalAlloc) {
  FunctionCompilationTrace trace = hooks->TraceForwardCompilation(
      "long long mul64_pair(int a, int b, int c, int d) {\n"
      "  long long p0 = (long long)a * (long long)b;\n"
      "  long long p1 = (long long)c * (long long)d;\n"
      "  return p0 * p1 + p0;\n"
      "}\n",
      "mul64_pair", {"-O2", "-mips2", "-mcpu=r4000"});

  GlobalAllocOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  bool found_global_alloc = false;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kGlobalAlloc) {
      found_global_alloc = true;
      RightInverseResult vres = verifier.VerifySubfunctionBoundaryRightInverse(snap);
      EXPECT_TRUE(vres.matches) << vres.diff_detail;
    }
  }
  EXPECT_TRUE(found_global_alloc);
}

TEST_F(InvertGlobalAllocTest, ExcludesSingleRegMdClassHighpartPseudoFromLocalAllocRenumber) {
  ctx->BeginFunction("single_md_highpart_fn");
  const CompilationProfile o2_profile{.optimize_level = 2, .c_flags = {"-O2"}};
  hooks->ApplyCompilationProfile(o2_profile);

  RtlControlFlowGraph greg_cfg;
  greg_cfg.pass = RtlPassKind::kGreg;
  greg_cfg.sideband.max_regno = 76;
  greg_cfg.sideband.reg_renumber[72] = 2;
  greg_cfg.sideband.reg_renumber[73] = 3;
  greg_cfg.sideband.reg_renumber[74] = 4;
  greg_cfg.sideband.reg_renumber[75] = 64;

  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.instructions = {
      "(parallel[ (set (reg:SI 72) (truncate:SI (lshiftrt:DI (mult:DI (sign_extend:DI (reg:SI 4 "
      "a0)) (sign_extend:DI (reg:SI 5 a1))) (const_int 32)))) (clobber (reg:SI 65 lo)) (clobber "
      "(scratch:SI)) ] ) (expr_list:REG_DEAD (reg:SI 5 a1) "
      "(expr_list:REG_UNUSED (reg:SI 65 lo) (nil)))",
      "(parallel[ (set (reg:SI 75) (truncate:SI (lshiftrt:DI (mult:DI (sign_extend:DI (reg:SI "
      "4 a0)) (sign_extend:DI (reg:SI 4 a0))) (const_int 32)))) (clobber (reg:SI 65 lo)) (clobber "
      "(scratch:SI)) ] ) (expr_list:REG_DEAD (reg:SI 4 a0) "
      "(expr_list:REG_UNUSED (reg:SI 65 lo) (nil)))",
      "(set (reg:SI 74) (ashiftrt:SI (reg:SI 75) (const_int 3))) "
      "(expr_list:REG_DEAD (reg:SI 75) (nil))",
      "(set (reg:SI 73) (ashiftrt:SI (reg:SI 72) (const_int 5))) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))",
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 74))) "
      "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 74) (nil)))",
      "(use (reg/i:SI 2 v0))",
  };
  bb0.SyncRtlInsnsFromInstructions();
  greg_cfg.rpo_blocks.push_back(bb0);

  absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(greg_cfg, o2_profile);
  ASSERT_TRUE(lifted.ok()) << lifted.status();
  // Pseudos 72 and 75 have preferred class `HI_REG` (`CLASS_LIKELY_SPILLED_P == 1`)
  // and only 1 GR read, so `local_alloc` skips both and `global_alloc` + `reload`
  // (`spill_hard_reg(64)` / `retry_global_alloc`) assigns them via `alt_class == GR_REGS`.
  EXPECT_FALSE(lifted->sideband.reg_renumber.contains(72));
  EXPECT_FALSE(lifted->sideband.reg_renumber.contains(75));
  EXPECT_EQ(lifted->sideband.reg_renumber.at(73), 3);
  EXPECT_EQ(lifted->sideband.reg_renumber.at(74), 4);

  GlobalAllocOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  RightInverseResult vres = verifier.VerifyGlobalAllocRightInverse(greg_cfg);
  EXPECT_TRUE(vres.matches) << vres.diff_detail;
}

TEST_F(InvertGlobalAllocTest, ReconcilesConflictingGlobalPseudoPrioritiesAgainstTargetHardRegs) {
  ctx->BeginFunction("reconcile_prio_fn");
  const CompilationProfile o2_profile{.optimize_level = 2, .c_flags = {"-O2"}};
  hooks->ApplyCompilationProfile(o2_profile);

  // Construct a two-block loop where fresh pseudos 72 (`i`, higher natural ref
  // weight) and 73 (`sum`, lower natural ref weight) were allocated `$3` and
  // `$2` respectively, requiring `InvertGlobalAlloc` to reconcile their
  // `allocno_compare` priority order so `global_alloc` assigns `73 -> $2`
  // before `72 -> $3`.
  RtlControlFlowGraph greg_cfg;
  greg_cfg.pass = RtlPassKind::kGreg;
  greg_cfg.sideband.max_regno = 75;
  greg_cfg.sideband.reg_renumber[72] = 3;
  greg_cfg.sideband.reg_renumber[73] = 2;
  greg_cfg.sideband.reg_renumber[74] = 5;

  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.successors = {1};
  bb0.instructions = {
      "(set (reg:SI 72) (const_int 0))",
      "(set (reg:SI 73) (const_int 0))",
  };
  bb0.SyncRtlInsnsFromInstructions();

  RtlBasicBlock bb1;
  bb1.id = 1;
  bb1.has_label = true;
  bb1.successors = {1, 2};
  bb1.instructions = {
      "(set (reg:SI 73) (plus:SI (reg:SI 73) (reg:SI 72)))",
      "(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int 1)))",
      "(set (reg:SI 74) (lt:SI (reg:SI 72) (reg:SI 4 a0)))",
      "(set (pc) (if_then_else (ne:SI (reg:SI 74) (const_int 0)) (label_ref L0) (pc))) "
      "(expr_list:REG_DEAD (reg:SI 74) (nil))",
  };
  bb1.SyncRtlInsnsFromInstructions();

  RtlBasicBlock bb2;
  bb2.id = 2;
  bb2.instructions = {
      "(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))",
      "(use (reg/i:SI 2 v0))",
  };
  bb2.SyncRtlInsnsFromInstructions();

  greg_cfg.rpo_blocks = {bb0, bb1, bb2};
  ctx->MaterializeFromCfg(greg_cfg);
  greg_cfg = ctx->DematerializeToCfg(ctx->GetInsns(), RtlPassKind::kGreg);
  greg_cfg.sideband.reg_renumber[72] = 3;
  greg_cfg.sideband.reg_renumber[73] = 2;
  greg_cfg.sideband.reg_renumber[74] = 5;

  GlobalAllocOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  RightInverseResult vres = verifier.VerifyGlobalAllocRightInverse(greg_cfg);
  EXPECT_TRUE(vres.matches) << vres.diff_detail;
}

CompilationProfile EffectiveStage0Profile(const Stage0FunctionInput& input_x) {
  CompilationProfile effective_profile = input_x.profile;
  if (input_x.base_vram != 0 && input_x.relocations.empty()) {
    for (const auto& [vram, sym] : input_x.vram_to_symbol) {
      if (sym.empty()) {
        continue;
      }
      const auto sz_it = input_x.vram_to_symbol_size.find(vram);
      if (sz_it != input_x.vram_to_symbol_size.end() && sz_it->second > 0) {
        effective_profile.gp_symbol_sizes.try_emplace(sym, sz_it->second);
      }
    }
  }
  return effective_profile;
}

std::string CompareStage0ReplayResult(const Stage0FunctionInput& expected,
                                      const Stage0FunctionInput& actual,
                                      const std::string& combined_asm) {
  if (actual.machine_words != expected.machine_words) {
    std::string word_diffs;
    const size_t min_len = std::min(actual.machine_words.size(), expected.machine_words.size());
    for (size_t i = 0; i < min_len; ++i) {
      if (actual.machine_words[i] != expected.machine_words[i]) {
        absl::StrAppendFormat(&word_diffs, "  word[%zu]: got 0x%08x != expected 0x%08x\n", i,
                              actual.machine_words[i], expected.machine_words[i]);
      }
    }
    return absl::StrFormat(
        "Machine words mismatch: got %zu words != expected %zu words\n%sasm:\n%s",
        actual.machine_words.size(), expected.machine_words.size(), word_diffs, combined_asm);
  }
  if (expected.base_vram != 0 && expected.relocations.empty()) {
    return "";
  }
  if (actual.jump_tables.size() != expected.jump_tables.size()) {
    return absl::StrFormat("Jump-table count got %zu != expected %zu\nasm:\n%s",
                           actual.jump_tables.size(), expected.jump_tables.size(), combined_asm);
  }
  for (size_t i = 0; i < expected.jump_tables.size(); ++i) {
    if (actual.jump_tables[i].target_word_indices != expected.jump_tables[i].target_word_indices) {
      return absl::StrFormat("Jump table %zu target_word_indices mismatch\nasm:\n%s", i,
                             combined_asm);
    }
  }
  if (actual.constant_pool.size() != expected.constant_pool.size()) {
    return absl::StrFormat("Constant-pool count got %zu != expected %zu\nasm:\n%s",
                           actual.constant_pool.size(), expected.constant_pool.size(),
                           combined_asm);
  }
  if (actual.relocations.size() != expected.relocations.size()) {
    return absl::StrFormat("Relocation count got %zu != expected %zu\nasm:\n%s",
                           actual.relocations.size(), expected.relocations.size(), combined_asm);
  }
  for (size_t i = 0; i < expected.relocations.size(); ++i) {
    const Stage0Relocation& exp_r = expected.relocations[i];
    const Stage0Relocation& act_r = actual.relocations[i];
    if (act_r.word_index != exp_r.word_index || act_r.kind != exp_r.kind ||
        act_r.addend != exp_r.addend) {
      return absl::StrFormat("Relocation %zu mismatch\nasm:\n%s", i, combined_asm);
    }
  }
  return "";
}

TEST_F(InvertGlobalAllocTest, HighPressureMixedGprFprSpillToFpAndLocalEvictionDensityGuard) {
  // Exercises `-mcpu=r4000` (`MEMORY_MOVE_COST == 4`, `alt_class = ALL_REGS`, `$fp = 30` fallback
  // and `global.c` local-eviction density guard) vs default R3000 (`MEMORY_MOVE_COST == 6`,
  // `alt_class = NO_REGS`) when both callee-saved GPRs (`$s0..$s7`, `$fp`) and callee-saved FPRs
  // (`$f20..$f30`) are saturated across calls.
  constexpr const char* kMixedSrc =
      "extern float MixAxis(int tag, float a, float b);\n"
      "float MixedBankSaturation(const int* ids, const float* vals) {\n"
      "  int g0 = ids[0] + 1, g1 = ids[1] + 2, g2 = ids[2] + 3, g3 = ids[3] + 4;\n"
      "  int g4 = ids[4] ^ 5, g5 = ids[5] ^ 6, g6 = ids[6] ^ 7, g7 = ids[7] ^ 8;\n"
      "  int g8 = ids[8] - 9, g9 = ids[9] - 10, g10 = ids[10] + 11, g11 = ids[11] + 12;\n"
      "  float f0 = vals[0] + 1.0f, f1 = vals[1] - 1.0f, f2 = vals[2] * 2.0f, f3 = vals[3] * "
      "0.5f;\n"
      "  float f4 = vals[4] + f0, f5 = vals[5] + f1, f6 = vals[6] + f2, f7 = vals[7] + f3;\n"
      "  float c0 = MixAxis(g0 + g11, f0, f7);\n"
      "  float c1 = MixAxis(g1 + g10, c0 + f1, f6);\n"
      "  int sum = (g0 ^ g6) + (g1 ^ g7) + (g2 ^ g8) + (g3 ^ g9) + (g4 ^ g10) + (g5 ^ g11);\n"
      "  return c0 + c1 + (f2 * f5) + (f3 * f4) + (float)sum;\n"
      "}\n";
  GlobalAllocOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  for (const std::vector<std::string>& flags :
       {std::vector<std::string>{"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
        std::vector<std::string>{"-O2", "-mips1", "-Wa,-O2"}}) {
    ctx->BeginFunction("harness_init");
    hooks->ApplyCompilationProfile({2, flags, {}});
    regclass_init();
    const FunctionCompilationTrace trace =
        hooks->TraceForwardCompilation(kMixedSrc, "MixedBankSaturation", flags);
    bool found_global = false;
    for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
      if (snap.subfunction_id == SubfunctionId::kGlobalAlloc) {
        found_global = true;
        const RightInverseResult vres = verifier.VerifySubfunctionBoundaryRightInverse(snap);
        EXPECT_TRUE(vres.matches) << vres.diff_detail;
      }
    }
    EXPECT_TRUE(found_global);

    // Also verify fresh `InvertAlterReg -> InvertReload` satisfies the full
    // `RightInverseVerifier::VerifyGlobalAllocRightInverse` contract (`CompareAgainst`
    // + `sideband.reg_renumber`).
    ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kGreg));
    const RtlControlFlowGraph pre_alter =
        InvertAlterReg(trace.pass_snapshots.at(RtlPassKind::kGreg), trace.stage0_input.profile, 72);
    ASSERT_FALSE(pre_alter.rpo_blocks.empty());
    const absl::StatusOr<RtlControlFlowGraph> pre_reload =
        InvertReload(pre_alter, trace.stage0_input.profile);
    ASSERT_TRUE(pre_reload.ok()) << pre_reload.status();

    hooks->ApplyCompilationProfile(trace.stage0_input.profile);
    const RightInverseResult fresh_vres = verifier.VerifyGlobalAllocRightInverse(*pre_reload);
    EXPECT_TRUE(fresh_vres.matches) << fresh_vres.diff_detail;
  }
}

TEST_F(InvertGlobalAllocTest,
       FramePointerStackStoreDoesNotPolluteRegsEverLiveAndPreservesSavedRegs) {
  // Verifies two pre-`reload` invariants in `InvertGlobalAlloc`:
  // 1. A stack-frame store `(set (mem:SI (plus:SI (reg:SI 30 fp) (const_int 16))) ...)` must NOT
  //    count `$fp` (`30`) as a `note_stores` register write (`regs_ever_live[30] == 0`), so `$fp`
  //    is available only after `s0..s7` rather than jumping ahead as an "already-live" callee-saved
  //    register.
  // 2. Per GCC 2.7.2 (`global.c:353-360, 580` vs `reload1.c:483-506, 2426-2450`),
  //    `global_alloc()` prior to calling `reload()` never modifies `regs_ever_live`, so
  //    `InvertGlobalAlloc` preserves `saved_gpr_regnos` / `saved_fpr_regnos` unchanged (all
  //    `mark_home_live` pruning lives atomically in `InvertReload`).
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  ctx->BeginFunction("harness_init");
  hooks->ApplyCompilationProfile(o2_prof);
  regclass_init();

  RtlControlFlowGraph greg_cfg;
  greg_cfg.pass = RtlPassKind::kGreg;
  greg_cfg.sideband.frame_pointer_needed = false;
  greg_cfg.sideband.outgoing_args_size = 24;
  greg_cfg.sideband.saved_gpr_regnos = {31};  // Clean pre-`reload` `regs_ever_live`.
  greg_cfg.sideband.saved_fpr_regnos = {52, 53};
  greg_cfg.sideband.max_regno = 73;
  greg_cfg.sideband.reg_renumber[72] = 16;  // First call-crossing global pseudo -> `$s0` (`16`),
                                            // NOT `$fp` (`30`)!

  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.successors = {1};
  bb0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  bb0.AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 30 fp) (const_int 16))) (reg:SI 5 a1)) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  RtlInsn call_insn;
  call_insn.canonical_pattern =
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Callee\"))) (const_int 24))) "
      "(clobber (reg:SI 31 ra)) ] )";
  call_insn.has_explicit_call_fusage = true;
  bb0.AddInsn(std::move(call_insn));
  greg_cfg.rpo_blocks.push_back(std::move(bb0));

  RtlBasicBlock bb1;
  bb1.id = 1;
  bb1.has_label = true;
  bb1.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 72))) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))");
  bb1.AddPatternOnly("(use (reg/i:SI 2 v0))");
  greg_cfg.rpo_blocks.push_back(std::move(bb1));

  ctx->MaterializeFromCfg(greg_cfg);
  RtlControlFlowGraph canonical_greg = ctx->DematerializeToCfg(ctx->GetInsns(), RtlPassKind::kGreg);
  canonical_greg.sideband = greg_cfg.sideband;

  absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(canonical_greg, o2_prof);
  ASSERT_TRUE(lifted.ok()) << lifted.status();
  EXPECT_FALSE(lifted->sideband.reg_renumber.contains(72));
  EXPECT_EQ(lifted->sideband.saved_gpr_regnos, std::vector<int>({31}));
  EXPECT_EQ(lifted->sideband.saved_fpr_regnos, std::vector<int>({52, 53}));

  SubfunctionBoundarySnapshot snap;
  snap.subfunction_id = SubfunctionId::kGlobalAlloc;
  snap.optimize_level = 2;
  snap.c_flags = o2_prof.c_flags;
  snap.post_state = canonical_greg;
  GlobalAllocOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  const RightInverseResult vres = verifier.VerifySubfunctionBoundaryRightInverse(snap);
  EXPECT_TRUE(vres.matches) << vres.diff_detail;
}

TEST_F(InvertGlobalAllocTest,
       O0Mulsidi3SpillAndObeyRegdeclsScopeSatisfiesFreshGlobalAllocRightInverse) {
  // At `-O0`, `InvertReload` folds `mulsidi3` top-of-frame stack spills and compacts killed
  // reload pseudos so `stupid_life_analysis` never assigns `MD_REGS` (`64`) to an unreferenced
  // pseudo hole `< max_regno`. Verify fresh `Pass00..InvertGlobalAlloc` satisfies full
  // `VerifyGlobalAllocRightInverse` (`CompareAgainst` + exact `sideband.reg_renumber`).
  const std::vector<std::string> o0_flags = {"-O0", "-mips2", "-mcpu=r4000", "-Wa,-g"};
  ctx->BeginFunction("harness_init");
  hooks->ApplyCompilationProfile({0, o0_flags, {}});
  regclass_init();
  const FunctionCompilationTrace trace = hooks->TraceForwardCompilation(
      "long long Mul64WithLocalScope(long long a, long long b, int sel) {\n"
      "  long long prod = a * b;\n"
      "  if (sel > 0) {\n"
      "    int bias = sel + 3;\n"
      "    prod += bias;\n"
      "  }\n"
      "  return prod;\n"
      "}\n",
      "Mul64WithLocalScope", o0_flags);

  const CompilationProfile effective_profile = EffectiveStage0Profile(trace.stage0_input);
  const RtlControlFlowGraph y0 = InvertFinalAndGasFunction(trace.stage0_input);
  ASSERT_FALSE(y0.rpo_blocks.empty());
  const RtlControlFlowGraph y1 = InvertPass01DbrSchedule(y0, effective_profile);
  const RtlControlFlowGraph y2 = InvertPass02Jump2CrossJump(y1, effective_profile);
  const RtlControlFlowGraph fresh_greg = InvertPass03Sched2PostReload(y2, effective_profile);
  const RtlControlFlowGraph lifted_pre_alter = InvertAlterReg(fresh_greg, effective_profile, 72);
  const absl::StatusOr<RtlControlFlowGraph> lifted_pre_reload =
      InvertReload(lifted_pre_alter, effective_profile);
  ASSERT_TRUE(lifted_pre_reload.ok()) << lifted_pre_reload.status();

  const absl::StatusOr<RtlControlFlowGraph> lifted_lreg =
      InvertGlobalAlloc(*lifted_pre_reload, effective_profile);
  ASSERT_TRUE(lifted_lreg.ok()) << lifted_lreg.status();
  EXPECT_FALSE(lifted_lreg->sideband.reg_renumber.empty());
  for (const auto& [regno, hr] : lifted_lreg->sideband.reg_renumber) {
    EXPECT_GE(regno, 72);
    EXPECT_GE(hr, 0);
  }
  EXPECT_EQ(lifted_lreg->rpo_blocks.size(), lifted_pre_reload->rpo_blocks.size());
  EXPECT_EQ(lifted_lreg->sideband.frame_size_bytes, lifted_pre_reload->sideband.frame_size_bytes);

  GlobalAllocOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  hooks->ApplyCompilationProfile(effective_profile);
  const RightInverseResult vres = verifier.VerifyGlobalAllocRightInverse(*lifted_pre_reload);
  EXPECT_TRUE(vres.matches) << vres.diff_detail;
}

TEST_F(InvertGlobalAllocTest,
       EnforceBlockAllocQuantityAtomicityAndLocalPriorityReconcileRightInverse) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips1"}, {}};
  ctx->BeginFunction("harness_init");
  hooks->ApplyCompilationProfile(o2_prof);
  regclass_init();

  // 1. `EnforceBlockAllocQuantityAtomicity`: single-block local copy `r73 <- r72` with
  //    `REG_DEAD (reg:SI 72)` ties `r72` and `r73` into one `local_alloc` quantity (`offset == 0`).
  //    If `greg_cfg` carries a non-atomic assignment (`r72 -> 2`, `r73 -> 3`), `InvertGlobalAlloc`
  //    erases both `72` and `73` from `sideband.reg_renumber` so `global_alloc` / `local_alloc`
  //    atomicity is never violated.
  RtlControlFlowGraph non_atomic_cfg;
  non_atomic_cfg.pass = RtlPassKind::kGreg;
  non_atomic_cfg.sideband.max_regno = 74;
  non_atomic_cfg.sideband.reg_renumber = {{72, 2}, {73, 3}};
  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.AddPatternOnly(
      "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  bb0.AddPatternOnly("(set (reg:SI 73) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
  bb0.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (const_int 2))) "
      "(expr_list:REG_DEAD (reg:SI 73) (nil))");
  bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
  non_atomic_cfg.rpo_blocks.push_back(std::move(bb0));

  absl::StatusOr<RtlControlFlowGraph> lifted_non_atomic =
      InvertGlobalAlloc(non_atomic_cfg, o2_prof);
  ASSERT_TRUE(lifted_non_atomic.ok()) << lifted_non_atomic.status();
  EXPECT_FALSE(lifted_non_atomic->sideband.reg_renumber.contains(72));
  EXPECT_FALSE(lifted_non_atomic->sideband.reg_renumber.contains(73));

  // 2. `ReconcileLocalBlockAllocPriorities`: two overlapping single-block local pseudos (`72` and
  //    `73`) where `73` has target hard reg `$2` (`v0`) and `72` has target hard reg `$3` (`v1`)
  //    even though `72` has an equal/shorter raw span. `ReconcileLocalBlockAllocPriorities` adjusts
  //    `reg_n_refs` so `block_alloc` + `global_alloc` reproduces `{72: 3, 73: 2}` and passes
  //    `VerifyGlobalAllocRightInverse`!
  RtlControlFlowGraph local_pri_cfg;
  local_pri_cfg.pass = RtlPassKind::kGreg;
  local_pri_cfg.sideband.max_regno = 74;
  local_pri_cfg.sideband.reg_renumber = {{72, 3}, {73, 2}};
  RtlBasicBlock pri_bb;
  pri_bb.id = 0;
  pri_bb.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 5)))");
  pri_bb.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 7)))");
  pri_bb.AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 6 a2) (const_int 4))) (reg:SI 72)) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))");
  pri_bb.AddPatternOnly(
      "(set (mem:SI (reg:SI 6 a2)) (reg:SI 73)) "
      "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))");
  pri_bb.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (reg:SI 4 a0)) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  pri_bb.AddPatternOnly("(use (reg/i:SI 2 v0))");
  local_pri_cfg.rpo_blocks.push_back(std::move(pri_bb));

  ctx->MaterializeFromCfg(local_pri_cfg);
  RtlControlFlowGraph canon_pri = ctx->DematerializeToCfg(ctx->GetInsns(), RtlPassKind::kGreg);
  canon_pri.sideband = local_pri_cfg.sideband;

  absl::StatusOr<RtlControlFlowGraph> lifted_pri = InvertGlobalAlloc(canon_pri, o2_prof);
  ASSERT_TRUE(lifted_pri.ok()) << lifted_pri.status();
  EXPECT_GT(lifted_pri->sideband.reg_n_refs[73], lifted_pri->sideband.reg_n_refs[72]);

  GlobalAllocOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  const RightInverseResult ga_res = verifier.VerifyGlobalAllocRightInverse(canon_pri);
  EXPECT_TRUE(ga_res.matches) << ga_res.diff_detail;

  // Verify clearing local `reg_renumber` and replaying `kBlockAlloc -> kGlobalAlloc` reproduces
  // `{72: 3, 73: 2}`!
  RtlControlFlowGraph pre_ba = *lifted_pri;
  pre_ba.sideband.reg_renumber.clear();
  const SubfunctionBoundarySnapshot ba_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kBlockAlloc, pre_ba, {}, o2_prof.optimize_level, o2_prof.c_flags);
  const SubfunctionBoundarySnapshot ga_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kGlobalAlloc, ba_snap.post_state, {}, o2_prof.optimize_level, o2_prof.c_flags);
  EXPECT_EQ(ga_snap.post_state.sideband.reg_renumber.at(72), 3);
  EXPECT_EQ(ga_snap.post_state.sideband.reg_renumber.at(73), 2);
  EXPECT_TRUE(verifier.VerifySubfunctionBoundaryRightInverse(ga_snap).matches);
}

TEST_F(InvertGlobalAllocTest, Sched1LockedLiveLengthPreservesAllocnoOrderAcrossSched1WriteBack) {
  // Mirrors `sched.c:4911-4966` and `global.c:760, 1078-1095`: when `-O2`
  // (`flag_schedule_insns`) runs, `schedule_insns` overwrites positive
  // `reg_live_length[r]` with `sched_reg_live_length[r]` while preserving
  // `reg_n_refs[r]`. Verify `InvertGlobalAlloc` reconciles inverted global
  // allocno priorities strictly via `reg_n_refs` (preserving `reg_live_length`)
  // so genuine GCC `sched1 -> local_alloc -> global_alloc` reproduces target
  // `reg_renumber` for both non-call-crossing and call-crossing callee-saved
  // allocnos.
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  ctx->BeginFunction("harness_init");
  hooks->ApplyCompilationProfile(o2_prof);
  regclass_init();

  // Case 1: Two non-call-crossing loop-carried pseudos (`72`, `73`) with equal
  // natural `(reg_n_refs, reg_live_length)` where target assignment puts `73`
  // ahead of `72` (`73 -> $3`, `72 -> $5`).
  RtlControlFlowGraph loop_cfg;
  loop_cfg.pass = RtlPassKind::kGreg;
  loop_cfg.sideband.max_regno = 75;
  loop_cfg.sideband.reg_renumber = {{72, 5}, {73, 3}, {74, 2}};

  RtlBasicBlock lb0;
  lb0.id = 0;
  lb0.successors = {2, 1};
  lb0.AddPatternOnly("(set (reg:SI 72) (const_int 0))");
  lb0.AddPatternOnly("(set (reg:SI 73) (const_int 0))");
  lb0.AddPatternOnly(
      "(set (pc) (if_then_else (le:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
  loop_cfg.rpo_blocks.push_back(std::move(lb0));

  RtlBasicBlock lb1;
  lb1.id = 1;
  lb1.has_label = true;
  lb1.successors = {1, 2};
  lb1.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int 1)))");
  lb1.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int 2)))");
  lb1.AddPatternOnly("(set (reg:SI 74) (lt:SI (reg:SI 72) (reg:SI 4 a0)))");
  lb1.AddPatternOnly(
      "(set (pc) (if_then_else (ne:SI (reg:SI 74) (const_int 0)) (label_ref L1) (pc))) "
      "(expr_list:REG_DEAD (reg:SI 74) (nil))");
  loop_cfg.rpo_blocks.push_back(std::move(lb1));

  RtlBasicBlock lb2;
  lb2.id = 2;
  lb2.has_label = true;
  lb2.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))");
  lb2.AddPatternOnly("(use (reg/i:SI 2 v0))");
  loop_cfg.rpo_blocks.push_back(std::move(lb2));

  absl::StatusOr<RtlControlFlowGraph> lifted_loop = InvertGlobalAlloc(loop_cfg, o2_prof);
  ASSERT_TRUE(lifted_loop.ok()) << lifted_loop.status();
  ASSERT_TRUE(lifted_loop->sideband.reg_live_length.contains(72));
  ASSERT_TRUE(lifted_loop->sideband.reg_live_length.contains(73));
  // Both pseudos have identical `sched_reg_live_length` (7); locked-length
  // reconciliation must preserve `reg_live_length[72] == reg_live_length[73]`
  // and separate priorities via `reg_n_refs`.
  EXPECT_EQ(lifted_loop->sideband.reg_live_length.at(72),
            lifted_loop->sideband.reg_live_length.at(73));
  EXPECT_GT(lifted_loop->sideband.reg_n_refs.at(73), lifted_loop->sideband.reg_n_refs.at(72));

  // Replay through genuine GCC `sched1 -> local_alloc -> global_alloc` and
  // confirm `sched1` write-back preserves `{72: 5, 73: 3}`.
  RtlControlFlowGraph pre_sched = *lifted_loop;
  pre_sched.sideband.reg_renumber.clear();
  pre_sched.pass = RtlPassKind::kCombine;
  const SubfunctionBoundarySnapshot s1_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kScheduleBlockSched1, pre_sched, {}, o2_prof.optimize_level, o2_prof.c_flags);
  const SubfunctionBoundarySnapshot ba_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kBlockAlloc, s1_snap.post_state, {}, o2_prof.optimize_level, o2_prof.c_flags);
  const SubfunctionBoundarySnapshot ga_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kGlobalAlloc, ba_snap.post_state, {}, o2_prof.optimize_level, o2_prof.c_flags);
  ASSERT_TRUE(ga_snap.post_state.sideband.reg_renumber.contains(72));
  ASSERT_TRUE(ga_snap.post_state.sideband.reg_renumber.contains(73));
  EXPECT_EQ(ga_snap.post_state.sideband.reg_renumber.at(72), 5);
  EXPECT_EQ(ga_snap.post_state.sideband.reg_renumber.at(73), 3);

  // Case 2: Two call-crossing callee-saved pseudos (`72 -> $17`, `73 -> $16`)
  // where `72` naturally has `reg_n_refs > 4 * calls_crossed` and `73` has
  // `reg_n_refs <= 4 * calls_crossed`. Per `global.c:1078-1095`, callee-saved
  // targets in `pref_class` never reach `CALLER_SAVE_PROFITABLE`, so
  // `InvertGlobalAlloc` must keep `reg_live_length` locked and raise
  // `reg_n_refs[73]` (or lower `reg_n_refs[72]`) across `4 * calls_crossed`.
  RtlControlFlowGraph call_cfg;
  call_cfg.pass = RtlPassKind::kGreg;
  call_cfg.sideband.outgoing_args_size = 16;
  call_cfg.sideband.saved_gpr_regnos = {16, 17, 31};
  call_cfg.sideband.max_regno = 74;
  call_cfg.sideband.reg_renumber = {{72, 17}, {73, 16}};

  RtlBasicBlock cb0;
  cb0.id = 0;
  cb0.successors = {1};
  cb0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  cb0.AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  cb0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int 1)))");
  cb0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int 2)))");
  RtlInsn call_ins;
  call_ins.canonical_pattern =
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Sink\"))) (const_int 16))) "
      "(clobber (reg:SI 31 ra)) ] )";
  call_ins.has_explicit_call_fusage = true;
  cb0.AddInsn(std::move(call_ins));
  call_cfg.rpo_blocks.push_back(std::move(cb0));

  RtlBasicBlock cb1;
  cb1.id = 1;
  cb1.has_label = true;
  cb1.AddPatternOnly(
      "(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 73))) "
      "(expr_list:REG_DEAD (reg:SI 73) (nil))");
  cb1.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 72))) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))");
  cb1.AddPatternOnly("(use (reg/i:SI 2 v0))");
  call_cfg.rpo_blocks.push_back(std::move(cb1));

  absl::StatusOr<RtlControlFlowGraph> lifted_call = InvertGlobalAlloc(call_cfg, o2_prof);
  ASSERT_TRUE(lifted_call.ok()) << lifted_call.status();
  RtlControlFlowGraph pre_call_sched = *lifted_call;
  pre_call_sched.sideband.reg_renumber.clear();
  pre_call_sched.pass = RtlPassKind::kCombine;
  const SubfunctionBoundarySnapshot cs_s1 =
      hooks->ExecuteSubfunctionBoundary(SubfunctionId::kScheduleBlockSched1, pre_call_sched, {},
                                        o2_prof.optimize_level, o2_prof.c_flags);
  EXPECT_EQ(cs_s1.post_state.sideband.reg_live_length.at(72),
            lifted_call->sideband.reg_live_length.at(72));
  EXPECT_EQ(cs_s1.post_state.sideband.reg_live_length.at(73),
            lifted_call->sideband.reg_live_length.at(73));
  const SubfunctionBoundarySnapshot cs_ba = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kBlockAlloc, cs_s1.post_state, {}, o2_prof.optimize_level, o2_prof.c_flags);
  const SubfunctionBoundarySnapshot cs_ga = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kGlobalAlloc, cs_ba.post_state, {}, o2_prof.optimize_level, o2_prof.c_flags);
  ASSERT_TRUE(cs_ga.post_state.sideband.reg_renumber.contains(72));
  ASSERT_TRUE(cs_ga.post_state.sideband.reg_renumber.contains(73));
  EXPECT_EQ(cs_ga.post_state.sideband.reg_renumber.at(72), 17);
  EXPECT_EQ(cs_ga.post_state.sideband.reg_renumber.at(73), 16);
}

TEST_F(InvertGlobalAllocTest, Sched1PhantomAllocnoUnlockedLengthPreservesCfgAllocnoLockedLengths) {
  // Mirrors `sched.c:4915-4947` + `global.c:1115-1156`: a zero-occurrence
  // spilled phantom pseudo (`75`) is never touched by `sched_reg_live_length`,
  // so keeping its `reg_live_length` unlocked lets it satisfy tight density
  // caps without forcing real CFG allocnos (`72`, `73`) to fall back to
  // unlocked lengths across `sched1`.
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  ctx->BeginFunction("harness_init");
  hooks->ApplyCompilationProfile(o2_prof);
  regclass_init();

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.sideband.max_regno = 76;
  cfg.sideband.reg_renumber = {{72, 5}, {73, 3}, {74, 2}, {75, -1}};
  // Zero-occurrence spilled phantom `75` with short length `3` (density > 0.33
  // if locked, colliding with a tight density cap) alongside real CFG pseudos
  // `72` and `73` whose natural priority order must swap (`73 -> $3`, `72 -> $5`).
  cfg.sideband.reg_n_refs[75] = 2;
  cfg.sideband.reg_n_sets[75] = 0;
  cfg.sideband.reg_n_deaths[75] = 0;
  cfg.sideband.reg_live_length[75] = 3;

  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.successors = {2, 1};
  bb0.AddPatternOnly("(set (reg:SI 72) (const_int 0))");
  bb0.AddPatternOnly("(set (reg:SI 73) (const_int 0))");
  bb0.AddPatternOnly(
      "(set (pc) (if_then_else (le:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
  cfg.rpo_blocks.push_back(std::move(bb0));

  RtlBasicBlock bb1;
  bb1.id = 1;
  bb1.has_label = true;
  bb1.successors = {1, 2};
  bb1.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int 1)))");
  bb1.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int 2)))");
  bb1.AddPatternOnly("(set (reg:SI 74) (lt:SI (reg:SI 72) (reg:SI 4 a0)))");
  bb1.AddPatternOnly(
      "(set (pc) (if_then_else (ne:SI (reg:SI 74) (const_int 0)) (label_ref L1) (pc))) "
      "(expr_list:REG_DEAD (reg:SI 74) (nil))");
  cfg.rpo_blocks.push_back(std::move(bb1));

  RtlBasicBlock bb2;
  bb2.id = 2;
  bb2.has_label = true;
  bb2.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))");
  bb2.AddPatternOnly("(use (reg/i:SI 2 v0))");
  cfg.rpo_blocks.push_back(std::move(bb2));

  absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(cfg, o2_prof);
  ASSERT_TRUE(lifted.ok()) << lifted.status();
  ASSERT_TRUE(lifted->sideband.reg_live_length.contains(72));
  ASSERT_TRUE(lifted->sideband.reg_live_length.contains(73));
  // Real CFG allocnos keep their exact locked `sched_reg_live_length` and
  // separate priority strictly via `reg_n_refs`.
  EXPECT_EQ(lifted->sideband.reg_live_length.at(72), lifted->sideband.reg_live_length.at(73));
  EXPECT_GT(lifted->sideband.reg_n_refs.at(73), lifted->sideband.reg_n_refs.at(72));

  RtlControlFlowGraph pre_sched = *lifted;
  pre_sched.sideband.reg_renumber.clear();
  pre_sched.pass = RtlPassKind::kCombine;
  const SubfunctionBoundarySnapshot s1_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kScheduleBlockSched1, pre_sched, {}, o2_prof.optimize_level, o2_prof.c_flags);
  EXPECT_EQ(s1_snap.post_state.sideband.reg_live_length.at(72),
            lifted->sideband.reg_live_length.at(72));
  EXPECT_EQ(s1_snap.post_state.sideband.reg_live_length.at(73),
            lifted->sideband.reg_live_length.at(73));
  const SubfunctionBoundarySnapshot ba_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kBlockAlloc, s1_snap.post_state, {}, o2_prof.optimize_level, o2_prof.c_flags);
  const SubfunctionBoundarySnapshot ga_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kGlobalAlloc, ba_snap.post_state, {}, o2_prof.optimize_level, o2_prof.c_flags);
  EXPECT_EQ(ga_snap.post_state.sideband.reg_renumber.at(72), 5);
  EXPECT_EQ(ga_snap.post_state.sideband.reg_renumber.at(73), 3);
}

TEST_F(InvertGlobalAllocTest, BlockAllocModelTiesOperandZeroNotSecondSetInDivModParallel) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};

  // Negative (`REG_UNUSED` on operand 0 `div` dest): `local-alloc.c:1240` ties
  // `recog_operand[0]`, NOT the second `SET` (`mod`, operand 3). Thus `r73`
  // (`renum = 3`, dying in `divmodsi4`) must NOT be combined with `r74`
  // (`renum = 14`, operand 3), so `r72`/`r73`/`r74` stay local in `reg_renumber`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 72) (and:SI (reg:SI 4 a0) (const_int 127))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 3))) "
                "(expr_list:REG_DEAD (reg:SI 72) (nil))",
                "(parallel[ (set (reg:SI 1 at) (div:SI (reg:SI 5 a1) (reg:SI 73))) "
                "(set (reg:SI 74) (mod:SI (reg:SI 5 a1) (reg:SI 73))) "
                "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
                "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SI 73) "
                "(expr_list:REG_UNUSED (reg:SI 1 at) (expr_list:REG_UNUSED (reg:SI 66 accum) "
                "(expr_list:REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED (reg:SI 65 lo) "
                "(nil)))))))",
                "(set (reg/i:SI 2 v0) (reg:SI 74)) (expr_list:REG_DEAD (reg:SI 74) (nil))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    cfg.sideband.max_regno = 75;
    cfg.sideband.reg_renumber = {{72, 3}, {73, 3}, {74, 14}};
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    ASSERT_TRUE(lifted->sideband.reg_renumber.contains(72));
    ASSERT_TRUE(lifted->sideband.reg_renumber.contains(73));
    ASSERT_TRUE(lifted->sideband.reg_renumber.contains(74));
    EXPECT_EQ(lifted->sideband.reg_renumber.at(72), 3);
    EXPECT_EQ(lifted->sideband.reg_renumber.at(73), 3);
    EXPECT_EQ(lifted->sideband.reg_renumber.at(74), 14);
  }

  // Positive (live pseudo on operand 0 `div` dest): `local-alloc.c:1240` DOES
  // combine dead input `r73` (`renum = 3`) with operand 0 `r74` (`renum = 14`),
  // so quantity atomicity detects the incompatible hard regs and erases the
  // quantity from `reg_renumber`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.rpo_blocks.push_back(RtlBasicBlock{
        .id = 0,
        .instructions =
            {
                "(set (reg:SI 72) (and:SI (reg:SI 4 a0) (const_int 127))) "
                "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 3))) "
                "(expr_list:REG_DEAD (reg:SI 72) (nil))",
                "(parallel[ (set (reg:SI 74) (div:SI (reg:SI 73) (reg:SI 5 a1))) "
                "(set (reg:SI 1 at) (mod:SI (reg:SI 73) (reg:SI 5 a1))) "
                "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
                "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SI 73) "
                "(expr_list:REG_UNUSED (reg:SI 1 at) (expr_list:REG_UNUSED (reg:SI 66 accum) "
                "(expr_list:REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED (reg:SI 65 lo) "
                "(nil)))))))",
                "(set (reg/i:SI 2 v0) (reg:SI 74)) (expr_list:REG_DEAD (reg:SI 74) (nil))",
                "(use (reg/i:SI 2 v0))",
            },
    });
    cfg.sideband.max_regno = 75;
    cfg.sideband.reg_renumber = {{72, 3}, {73, 3}, {74, 14}};
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(cfg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_FALSE(lifted->sideband.reg_renumber.contains(72));
    EXPECT_FALSE(lifted->sideband.reg_renumber.contains(73));
    EXPECT_FALSE(lifted->sideband.reg_renumber.contains(74));
  }
}

TEST_F(InvertGlobalAllocTest, LocalAllocMdClobberIgnoresAccumOnlyWideningMultButHonorsHardHiLo) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};

  // Mirrors `local-alloc.c:1381` (`note_stores`) + `config/mips/mips.md:963-1024`:
  // a pseudo-destination widening `mult:DI` (`mulsidi3`/`umulsidi3`) only
  // clobbers `(reg:SI 66 accum)`, NOT hard regs `64 hi`/`65 lo`. Therefore:
  // - Positive: a spilled single-block widening `mult:DI` (`r79`,
  //   `reg_renumber[79] == -1`) whose live range spans a second pseudo-dest
  //   widening `mult:DI` (`r80`, `renum = 4`) is restored to `reg_renumber[79] = 64`
  //   (`hi`) by `InvertGlobalAlloc` (since `local_alloc` sees `hi`/`lo` free).
  // - Negative: when an explicit `(clobber (reg:SI 64 hi))` intervenes across
  //   `r79`'s live range, `local_alloc` marks `hi` live, so `r79` is NOT
  //   restored to `64`.
  auto build_cfg = [](bool explicit_hi_clobber) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    std::vector<std::string> insns = {
        "(parallel[ (set (reg:DI 79) (mult:DI (sign_extend:DI (reg:SI 4 a0)) "
        "(sign_extend:DI (reg:SI 5 a1)))) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 66 accum) (nil))",
    };
    if (explicit_hi_clobber) {
      insns.push_back(
          "(parallel[ (set (reg:SI 80) (div:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
          "(set (reg:SI 1 at) (mod:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
          "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) "
          "(expr_list:REG_UNUSED (reg:SI 1 at) (expr_list:REG_UNUSED (reg:SI 66 accum) "
          "(expr_list:REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED (reg:SI 65 lo) "
          "(nil)))))))");
      insns.push_back(
          "(parallel[ (set (reg/i:DI 2 v0) (plus:DI (reg:DI 79) (sign_extend:DI (reg:SI 80)))) "
          "(clobber (reg:SI 81)) ] ) "
          "(expr_list:REG_DEAD (reg:DI 79) (expr_list:REG_DEAD (reg:SI 80) "
          "(expr_list:REG_UNUSED (reg:SI 81) (nil))))");
    } else {
      insns.push_back(
          "(parallel[ (set (reg:DI 80) (mult:DI (zero_extend:DI (reg:SI 4 a0)) "
          "(zero_extend:DI (reg:SI 5 a1)))) (clobber (reg:SI 66 accum)) ] ) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) "
          "(expr_list:REG_UNUSED (reg:SI 66 accum) (nil))))");
      insns.push_back(
          "(parallel[ (set (reg/i:DI 2 v0) (plus:DI (reg:DI 79) (reg:DI 80))) "
          "(clobber (reg:SI 81)) ] ) "
          "(expr_list:REG_DEAD (reg:DI 79) (expr_list:REG_DEAD (reg:DI 80) "
          "(expr_list:REG_UNUSED (reg:SI 81) (nil))))");
    }
    insns.push_back("(use (reg/i:DI 2 v0))");
    cfg.rpo_blocks.push_back(RtlBasicBlock{.id = 0, .instructions = std::move(insns)});
    cfg.sideband.max_regno = 82;
    cfg.sideband.reg_renumber = {{80, 4}, {81, 6}};
    return cfg;
  };

  {
    const absl::StatusOr<RtlControlFlowGraph> pos =
        InvertGlobalAlloc(build_cfg(/*explicit_hi_clobber=*/false), o2_prof);
    ASSERT_TRUE(pos.ok()) << pos.status();
    ASSERT_TRUE(pos->sideband.reg_renumber.contains(79));
    EXPECT_EQ(pos->sideband.reg_renumber.at(79), 64);
  }
  {
    const absl::StatusOr<RtlControlFlowGraph> neg =
        InvertGlobalAlloc(build_cfg(/*explicit_hi_clobber=*/true), o2_prof);
    ASSERT_TRUE(neg.ok()) << neg.status();
    const bool assigned_hi =
        neg->sideband.reg_renumber.contains(79) && neg->sideband.reg_renumber.at(79) == 64;
    EXPECT_FALSE(assigned_hi);
  }
}

TEST_F(InvertGlobalAllocTest, PreservesReloadHardRegUseOrderAcrossPhasesOnlyWhenClassExhausted) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};

  // Mirrors `reload1.c:3606-3712` (`order_regs_for_reload`, `hard_reg_use_compare`):
  // When local `block_alloc` reconciliation bumps local `r90` (`$f0`, originally
  // 2 refs) above global `r72` (`$f20`, originally 3 refs),
  // `PreserveReloadHardRegUseOrderAcrossPhases` uniformly scales global
  // `FP_REGS` `reg_n_refs` iff `FP_REGS` has `< 2` unused even hard registers
  // (positive), and leaves global `reg_n_refs` unscaled when `>= 2` even FPRs
  // are unused (negative).
  auto build_cfg = [](bool exhaust_fp_class) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    std::vector<std::string> b0_insns = {
        "(set (reg:SF 72) (mem:SF (reg:SI 4 a0)))",
    };
    absl::flat_hash_map<int, int> renum = {{72, 52}};
    int next_p = 73;
    if (exhaust_fp_class) {
      // Occupy all remaining even FPRs (`$f4..$f18`, `$f22..$f30`) in B0 so
      // `free_fp == 0 < 2` (`$f0` and `$f2` are occupied by `r90`/`r91` in B1),
      // without changing `r72`'s own reference count (`3`).
      for (int hr : {36, 38, 40, 42, 44, 46, 48, 50, 54, 56, 58, 60, 62}) {
        const int p = next_p++;
        const int off = (p - 72) * 4;
        b0_insns.push_back("(set (reg:SF " + std::to_string(p) +
                           ") (mem:SF (plus:SI (reg:SI 4 a0) (const_int " + std::to_string(off) +
                           "))))");
        b0_insns.push_back("(set (mem:SF (plus:SI (reg:SI 5 a1) (const_int " + std::to_string(off) +
                           "))) (reg:SF " + std::to_string(p) + ")) (expr_list:REG_DEAD (reg:SF " +
                           std::to_string(p) + ") (nil))");
        renum[p] = hr;
      }
    }
    b0_insns.push_back(
        "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L1) (pc)))");

    // In B1, `r90` (span 5, target `$f0=32`) and `r91` (span 2, target `$f2=34`)
    // overlap; because `r91` has shorter span, `local_alloc` would give `$f0` to
    // `r91` unless `ReconcileSingleBlockLocalPriorities` bumps `r90`'s `n_refs`
    // above `r91` (and above global `r72`'s natural `orig_refs == 3`).
    std::vector<std::string> b1_insns = {
        "(set (reg:SF 90) (mem:SF (reg:SI 4 a0)))",
        "(set (reg:SF 91) (mem:SF (plus:SI (reg:SI 4 a0) (const_int 4))))",
        "(set (reg:SF 92) (plus:SF (reg:SF 72) (reg:SF 91))) "
        "(expr_list:REG_DEAD (reg:SF 91) (nil))",
        "(set (reg:SF 92) (plus:SF (reg:SF 92) (reg:SF 72))) "
        "(expr_list:REG_DEAD (reg:SF 72) (nil))",
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 92) (reg:SF 90))) "
        "(expr_list:REG_DEAD (reg:SF 92) (expr_list:REG_DEAD (reg:SF 90) (nil)))",
        "(use (reg/i:SF 32 $f0))",
    };
    renum[90] = 32;
    renum[91] = 34;
    renum[92] = 36;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.instructions = std::move(b0_insns);
    b0.successors = {1};
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.instructions = std::move(b1_insns);
    cfg.rpo_blocks.push_back(std::move(b0));
    cfg.rpo_blocks.push_back(std::move(b1));
    cfg.sideband.max_regno = 93;
    cfg.sideband.reg_renumber = std::move(renum);
    return cfg;
  };

  // Positive: `FP_REGS` exhausted (`free_fp == 0 < 2`). `r90` (`$f0`) is bumped
  // above `r91`, and global `r72` (`$f20`, originally 3 refs > 2) is scaled so
  // `refs[72] > refs[90]`.
  const absl::StatusOr<RtlControlFlowGraph> pos =
      InvertGlobalAlloc(build_cfg(/*exhaust_fp_class=*/true), o2_prof);
  ASSERT_TRUE(pos.ok()) << pos.status();
  ASSERT_TRUE(pos->sideband.reg_n_refs.contains(72));
  ASSERT_TRUE(pos->sideband.reg_n_refs.contains(90));
  EXPECT_GT(pos->sideband.reg_n_refs.at(90), 2);
  EXPECT_GT(pos->sideband.reg_n_refs.at(72), pos->sideband.reg_n_refs.at(90));

  // Negative: `FP_REGS` NOT exhausted (`free_fp >= 2`). Even when `r90` (`$f0`)
  // is bumped above `r91`, global `r72` (`$f20`) stays at its natural ref count
  // (`3`) without uniform class scaling.
  const absl::StatusOr<RtlControlFlowGraph> neg =
      InvertGlobalAlloc(build_cfg(/*exhaust_fp_class=*/false), o2_prof);
  ASSERT_TRUE(neg.ok()) << neg.status();
  ASSERT_TRUE(neg->sideband.reg_n_refs.contains(72));
  ASSERT_TRUE(neg->sideband.reg_n_refs.contains(90));
  EXPECT_GT(neg->sideband.reg_n_refs.at(90), 2);
  EXPECT_EQ(neg->sideband.reg_n_refs.at(72), 3);
  EXPECT_GT(pos->sideband.reg_n_refs.at(72), neg->sideband.reg_n_refs.at(72));
}

TEST_F(InvertGlobalAllocTest,
       ErasesPreferencePoisoningLocalPseudoOnlyWhenReducingGlobalMismatches) {
  const CompilationProfile o1_prof{1, {"-O1", "-mips2", "-Wa,-g"}, {}};
  // Mirrors `global.c:1535-1605` (`set_preference`): global pseudo `r72`
  // (`exp = $2 v0`) is copied from local pseudo `r73` (`$5 a1`). If `r73` stays
  // pre-allocated to `$5 a1` in `reg_renumber`, `set_preference` biases `r72`
  // toward `$5 a1` instead of `$2 v0`.
  // Positive (`r72` wants `$2` while `r73` holds `$5`): `InvertGlobalAlloc`
  // erases `r73` from `reg_renumber` so `global_alloc` allocates `r72` to `$2`
  // and `r73` to `$5` cleanly without mismatch.
  // Negative (`r72` wants `$5`, matching `r73` = `$5`): zero mismatches exist,
  // so `r73` retains its pre-allocated `reg_renumber[73] == 5`.
  auto build_cfg = [](int r72_target_hr) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 75;
    cfg.sideband.reg_renumber = {{72, r72_target_hr}, {73, 5}};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.instructions = {
        "(set (reg:SI 2 v0) (const_int 10))",
        "(set (reg:SI 3 v1) (const_int 20))",
        "(set (reg:SI 4 a0) (const_int 30))",
        "(set (reg:SI 73) (plus:SI (reg:SI 16 s0) (const_int 4)))",
        "(set (mem:SI (reg:SI 16 s0)) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        "(set (mem:SI (plus:SI (reg:SI 16 s0) (const_int 4))) (reg:SI 3 v1)) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
        "(set (mem:SI (plus:SI (reg:SI 16 s0) (const_int 8))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 72) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))",
        "(set (pc) (if_then_else (eq:SI (reg:SI 16 s0) (const_int 0)) (label_ref L1) (pc)))",
    };
    b0.successors = {2, 1};
    RtlBasicBlock b1;
    b1.id = 1;
    b1.instructions = {
        "(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int 1)))",
    };
    b1.successors = {2};
    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.instructions = {
        "(set (mem:SI (reg:SI 16 s0)) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))",
        "(set (reg/i:SI 2 v0) (const_int 0))",
        "(use (reg/i:SI 2 v0))",
    };
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return cfg;
  };

  {
    const RtlControlFlowGraph cfg = build_cfg(/*r72_target_hr=*/2);
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(cfg, o1_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_FALSE(lifted->sideband.reg_renumber.contains(73))
        << "Expected preference-poisoning local r73 ($5) to be erased for global r72 ($2)";
    EXPECT_FALSE(lifted->sideband.reg_renumber.contains(72));
  }
  {
    const RtlControlFlowGraph cfg = build_cfg(/*r72_target_hr=*/5);
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(cfg, o1_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    ASSERT_TRUE(lifted->sideband.reg_renumber.contains(73));
    EXPECT_EQ(lifted->sideband.reg_renumber.at(73), 5)
        << "Expected aligned local r73 ($5) to be preserved when global r72 also wants $5";
  }
}

TEST_F(InvertGlobalAllocTest,
       LocalBlockAllocModelHandlesPseudoSubregBirthNoConflictCombineAndCase3Order) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // 1. `local-alloc.c:1317-1352, 1958-1985` + `rtlanal.c:note_stores`:
  //    `(set (subreg:SI (reg:DI 74) 1) ...)` must NOT offset pseudo 74 to 75,
  //    and `(clobber (reg:DI 73)) (REG_LIBCALL)` + `(REG_NO_CONFLICT 72)` +
  //    `(set (reg:DI 73) (reg:DI 73)) (REG_RETVAL) (REG_EQUAL (sign_extend:DI 72))`
  //    combines 72 and 73 into one quantity without corrupting `reg_n_refs[75]`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 76;
    cfg.sideband.reg_renumber = {{72, 16}, {73, 16}, {74, 18}, {75, 20}};
    cfg.sideband.reg_n_refs = {{72, 3}, {73, 4}, {74, 5}, {75, 2}};
    cfg.sideband.reg_n_sets = {{72, 1}, {73, 3}, {74, 3}, {75, 1}};
    cfg.sideband.reg_n_deaths = {{72, 1}, {73, 1}, {74, 1}, {75, 1}};
    cfg.sideband.reg_n_calls_crossed = {{72, 1}, {73, 0}, {74, 1}, {75, 2}};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 75) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
        "(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"FnA\"))) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] )",
        "(clobber (reg:DI 73)) (insn_list:REG_LIBCALL (nil))",
        "(set (subreg:SI (reg:DI 73) 1) (reg:SI 72)) (expr_list:REG_NO_CONFLICT (reg:SI 72) (nil))",
        "(set (subreg:SI (reg:DI 73) 0) (ashiftrt:SI (reg:SI 72) (const_int 31))) "
        "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_NO_CONFLICT (reg:SI 72) (nil)))",
        "(set (reg:DI 73) (reg:DI 73)) "
        "(insn_list:REG_RETVAL (expr_list:REG_EQUAL (sign_extend:DI (reg:SI 72)) (nil)))",
        "(clobber (reg:DI 74)) (insn_list:REG_LIBCALL (nil))",
        "(set (subreg:SI (reg:DI 74) 1) (reg:SI 2 v0))",
        "(set (subreg:SI (reg:DI 74) 0) (ashiftrt:SI (reg:SI 2 v0) (const_int 31))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        "(set (reg:SI 4 a0) (reg:SI 75)) (expr_list:REG_DEAD (reg:SI 75) (nil))",
        "(set (reg:DI 6 a2) (reg:DI 73)) (expr_list:REG_DEAD (reg:DI 73) (nil))",
        "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"FnB\"))) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] )",
        "(set (reg/i:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI 74))) "
        "(expr_list:REG_DEAD (reg:DI 74) (nil))",
        "(use (reg/i:DI 2 v0))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    const absl::StatusOr<RtlControlFlowGraph> pre_global = InvertGlobalAlloc(cfg, o2_prof);
    ASSERT_TRUE(pre_global.ok()) << pre_global.status();
    EXPECT_EQ(pre_global->sideband.reg_renumber.at(72), 16);
    EXPECT_EQ(pre_global->sideband.reg_renumber.at(73), 16);
    EXPECT_EQ(pre_global->sideband.reg_renumber.at(74), 18);
    EXPECT_EQ(pre_global->sideband.reg_renumber.at(75), 20);
    EXPECT_LE(pre_global->sideband.reg_n_refs.at(75), pre_global->sideband.reg_n_refs.at(74));
  }

  // 2. `local-alloc.c:1491-1505` (`case 3:`): with 3 local quantities in a block
  //    where `q2` (`r76`) is Pass-1 settled on `4 a0`, `q1` (`r74, r75 -> 2 v0`)
  //    only beats `q0` (`r72, r73 -> 3 v1`) when `pri(q2) > pri(q1) > pri(q0)`;
  //    `ReconcileSingleBlockLocalPriorities` must raise `reg_n_refs[76]` so `q2`
  //    breaks the double-swap of `case 3:` -> `case 2:`.
  {
    const CompilationProfile mips1_prof{.optimize_level = 2,
                                        .c_flags = {"-O2", "-mips1", "-Wa,-O2"}};
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 80;
    cfg.sideband.reg_renumber = {{72, 5}, {73, 3}, {74, 3}, {75, 2},
                                 {76, 2}, {77, 2}, {78, 8}, {79, 4}};
    cfg.sideband.reg_n_refs = {{72, 4}, {73, 2}, {74, 2}, {75, 2},
                               {76, 2}, {77, 2}, {78, 3}, {79, 2}};
    cfg.sideband.reg_n_sets = {{72, 1}, {73, 1}, {74, 1}, {75, 1},
                               {76, 1}, {77, 1}, {78, 1}, {79, 1}};
    cfg.sideband.reg_n_deaths = {{72, 1}, {73, 1}, {74, 1}, {75, 1},
                                 {76, 1}, {77, 1}, {78, 1}, {79, 1}};
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 72) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
        "(set (reg:SI 73) (ashift:SI (reg:SI 4 a0) (const_int 1)))",
        "(set (reg:SI 74) (plus:SI (reg:SI 73) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))",
        "(set (reg:SI 75) (ashift:SI (reg:SI 72) (const_int 3)))",
        "(set (reg:SI 76) (minus:SI (reg:SI 75) (reg:SI 72))) "
        "(expr_list:REG_DEAD (reg:SI 75) (nil))",
        "(set (reg:SI 77) (plus:SI (reg:SI 76) (reg:SI 74))) "
        "(expr_list:REG_DEAD (reg:SI 76) (expr_list:REG_DEAD (reg:SI 74) (nil)))",
        "(set (reg:SI 78) (ashift:SI (reg:SI 77) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 77) (nil))",
        "(set (reg:SI 79) (lt:SI (reg:SI 4 a0) (const_int 6))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (pc) (if_then_else (ne:SI (reg:SI 79) (const_int 0)) (label_ref L1) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 79) (nil))",
    };
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].successors = {};
    cfg.rpo_blocks[1].instructions = {
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 78) (reg:SI 72))) "
        "(expr_list:REG_DEAD (reg:SI 78) (expr_list:REG_DEAD (reg:SI 72) (nil)))",
        "(use (reg/i:SI 2 v0))",
    };
    for (auto& blk : cfg.rpo_blocks) {
      blk.SyncRtlInsnsFromInstructions();
    }

    const absl::StatusOr<RtlControlFlowGraph> pre_global = InvertGlobalAlloc(cfg, mips1_prof);
    ASSERT_TRUE(pre_global.ok()) << pre_global.status();
    EXPECT_GT(pre_global->sideband.reg_n_refs.at(79), 2);
  }
}

class InvertGlobalAllocCorpusTest : public InvertGlobalAllocTest,
                                    public ::testing::WithParamInterface<RoundTripTestCase> {};

void VerifyFreshCumulativeCompositionAndReplay(GccContext* ctx, FunctionHooks* hooks,
                                               const RightInverseVerifier& verifier,
                                               const RoundTripTestCase& tc,
                                               const Stage0FunctionInput& stage0_input) {
  // Fresh cumulative composition (`Pass00 -> Pass01 -> Pass02 -> Pass03 -> InvertAlterReg ->
  // InvertReload -> InvertGlobalAlloc`):
  // 1. Unconditionally verify `VerifyGlobalAllocRightInverse(*lifted_pre_reload_or)`
  // (`CompareAgainst`
  //    + `sideband.reg_renumber`) across all 4,172 corpus cases (`-O0` and `-O1..3`).
  // 2. Verify fresh-context forward replay from `kGlobalAlloc` through `Stage0` bit-exact machine
  //    words, relocations, jump tables, and constant pools.
  const CumulativeLiftChain chain = LiftCumulativeChain(stage0_input, RtlPassKind::kLreg);
  ASSERT_TRUE(chain.stages.contains(RtlPassKind::kGreg))
      << "Empty Pass03 .09.greg CFG on " << tc.test_name;
  const CompilationProfile& effective_profile = chain.effective_profile;
  const RtlControlFlowGraph& fresh_greg = chain.stages.at(RtlPassKind::kGreg);
  ASSERT_FALSE(fresh_greg.rpo_blocks.empty()) << "Empty Pass03 .09.greg CFG on " << tc.test_name;

  const RtlControlFlowGraph lifted_pre_alter = InvertAlterReg(fresh_greg, effective_profile, 72);
  ASSERT_FALSE(lifted_pre_alter.rpo_blocks.empty()) << tc.test_name;
  const absl::StatusOr<RtlControlFlowGraph> lifted_pre_reload_or =
      InvertReload(lifted_pre_alter, effective_profile);
  ASSERT_TRUE(lifted_pre_reload_or.ok())
      << "Fresh InvertReload failed on " << tc.test_name << ": " << lifted_pre_reload_or.status();
  const absl::StatusOr<RtlControlFlowGraph> lifted_lreg_or =
      InvertGlobalAlloc(*lifted_pre_reload_or, effective_profile);
  ASSERT_TRUE(lifted_lreg_or.ok())
      << "Fresh InvertGlobalAlloc failed on " << tc.test_name << ": " << lifted_lreg_or.status();
  const RtlControlFlowGraph& lifted_lreg = *lifted_lreg_or;
  ASSERT_FALSE(lifted_lreg.rpo_blocks.empty()) << tc.test_name;
  EXPECT_EQ(lifted_lreg.pass, RtlPassKind::kLreg) << tc.test_name;

  for (const auto& [pseudo, hard] : lifted_lreg.sideband.reg_renumber) {
    EXPECT_GE(pseudo, kMipsFirstPseudoRegister) << tc.test_name;
    EXPECT_GE(hard, 0) << tc.test_name;
    EXPECT_LT(hard, kMipsFirstPseudoRegister) << tc.test_name;
  }

  ctx->BeginFunction("harness_func");
  hooks->ApplyCompilationProfile(effective_profile);
  regclass_init();
  ctx->MaterializeFromCfg(lifted_lreg);
  {
    std::string bad_insn;
    ASSERT_TRUE(hooks->ValidateMaterializedInsnsRecognizable(&bad_insn))
        << "Unrecognizable fresh lifted_lreg insn on " << tc.test_name << ": " << bad_insn;
  }

  hooks->ApplyCompilationProfile(effective_profile);
  const RightInverseResult fresh_ga_res =
      verifier.VerifyGlobalAllocRightInverse(*lifted_pre_reload_or);
  EXPECT_TRUE(fresh_ga_res.matches) << "Fresh VerifyGlobalAllocRightInverse failed on "
                                    << tc.test_name << ": " << fresh_ga_res.diff_detail;

  constexpr SubfunctionId kReplaySubs[] = {
      SubfunctionId::kGlobalAlloc,
      SubfunctionId::kReload,
      SubfunctionId::kAlterReg,
      SubfunctionId::kScheduleBlockSched2,
      SubfunctionId::kDoCrossJump,
      SubfunctionId::kFillSimpleDelaySlots,
      SubfunctionId::kFillEagerDelaySlots,
      SubfunctionId::kRelaxDelaySlots,
      SubfunctionId::kMakeReturnInsns,
  };
  RtlControlFlowGraph current_cfg = lifted_lreg;
  for (SubfunctionId sub : kReplaySubs) {
    if (sub == SubfunctionId::kGlobalAlloc) {
      regclass_init();
    }
    current_cfg = hooks
                      ->ExecuteSubfunctionBoundary(
                          sub, current_cfg, {}, effective_profile.optimize_level,
                          effective_profile.c_flags, effective_profile.gp_symbol_sizes)
                      .post_state;
  }

  hooks->ApplyCompilationProfile(effective_profile);
  ctx->MaterializeFromCfg(current_cfg);
  {
    std::string bad_insn;
    ASSERT_TRUE(hooks->ValidateMaterializedInsnsRecognizable(&bad_insn))
        << "Unrecognizable post-replay RTL insn on " << tc.test_name << ": " << bad_insn;
  }
  const std::string combined_asm = hooks->RunFinal();
  const Stage0FunctionInput actual_stage0 = hooks->RunGasMdAssembleWithMetadata(combined_asm);
  const std::string stage0_diff =
      CompareStage0ReplayResult(stage0_input, actual_stage0, combined_asm);
  EXPECT_TRUE(stage0_diff.empty())
      << "Fresh Pass00..InvertGlobalAlloc -> forward Stage0 replay mismatch on " << tc.test_name
      << ":\n"
      << stage0_diff;
}

TEST_P(InvertGlobalAllocCorpusTest, RoundTripAll4172CasesAndOracleFreeSidebandStripped) {
  const RoundTripTestCase& tc = GetParam();
  const absl::StatusOr<const FunctionCompilationTrace*> cached_trace =
      gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
  ASSERT_TRUE(cached_trace.ok()) << tc.test_name << ": " << cached_trace.status();
  const FunctionCompilationTrace& trace = **cached_trace;

  ctx->BeginFunction("harness_func");
  hooks->ApplyCompilationProfile(trace.stage0_input.profile);
  regclass_init();

  GlobalAllocOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);

  bool found = false;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kGlobalAlloc) {
      found = true;
      RightInverseResult vres = verifier.VerifySubfunctionBoundaryRightInverse(snap);
      EXPECT_TRUE(vres.matches) << "Failed on " << tc.test_name << ": " << vres.diff_detail;

      // Oracle-free sideband-stripped verification: strip all pre-existing
      // compiler liveness maps (preserving only zero-occurrence phantom pseudos
      // if any exist) and verify `InvertGlobalAlloc` + `kGlobalAlloc` replay
      // still matches bit-for-bit.
      RtlControlFlowGraph stripped = snap.post_state;
      RtlSidebandState clean_sb = stripped.sideband;
      clean_sb.basic_block_live_at_start.clear();
      clean_sb.reg_n_refs.clear();
      clean_sb.reg_n_sets.clear();
      clean_sb.reg_n_deaths.clear();
      clean_sb.reg_live_length.clear();
      clean_sb.reg_n_calls_crossed.clear();
      for (const auto& [r, refs] : snap.post_state.sideband.reg_n_refs) {
        if (r < kMipsFirstPseudoRegister || refs <= 0) {
          continue;
        }
        if (auto ren_it = snap.post_state.sideband.reg_renumber.find(r);
            ren_it != snap.post_state.sideband.reg_renumber.end() && ren_it->second >= 0) {
          continue;
        }
        if (auto set_it = snap.post_state.sideband.reg_n_sets.find(r);
            set_it != snap.post_state.sideband.reg_n_sets.end() && set_it->second != 0) {
          continue;
        }
        clean_sb.reg_n_refs[r] = refs;
        if (auto d_it = snap.post_state.sideband.reg_n_deaths.find(r);
            d_it != snap.post_state.sideband.reg_n_deaths.end()) {
          clean_sb.reg_n_deaths[r] = d_it->second;
        }
        if (auto l_it = snap.post_state.sideband.reg_live_length.find(r);
            l_it != snap.post_state.sideband.reg_live_length.end()) {
          clean_sb.reg_live_length[r] = l_it->second;
        }
      }
      stripped.sideband = clean_sb;

      CompilationProfile snap_profile = trace.stage0_input.profile;
      snap_profile.optimize_level = snap.optimize_level;
      absl::StatusOr<RtlControlFlowGraph> lifted_stripped =
          InvertGlobalAlloc(stripped, snap_profile);
      ASSERT_TRUE(lifted_stripped.ok()) << tc.test_name << ": " << lifted_stripped.status();
      hooks->ApplyCompilationProfile(snap_profile);
      regclass_init();
      const SubfunctionBoundarySnapshot replayed =
          hooks->ExecuteSubfunctionBoundary(snap, *lifted_stripped);
      const RtlCfgPassComparison cmp = replayed.post_state.CompareAgainst(snap.post_state);
      EXPECT_TRUE(cmp.MatchesExactly())
          << "Stripped CFG mismatch on " << tc.test_name << ": " << cmp.mismatch_detail;
      EXPECT_EQ(replayed.post_state.sideband.reg_renumber, snap.post_state.sideband.reg_renumber)
          << "Stripped reg_renumber mismatch on " << tc.test_name;
    }
  }
  EXPECT_TRUE(found) << "Missing kGlobalAlloc snapshot in " << tc.test_name;

  VerifyFreshCumulativeCompositionAndReplay(ctx, hooks, verifier, tc, trace.stage0_input);
}

TEST_F(InvertGlobalAllocTest, SuppressedSingleSetRegEquivEvictionAndDirectPrefSourceRightInverse) {
  // 1. Regression for `global.c:386, 432-449, 614-775, 1141-1150`: high-pressure
  //    8-arg stack-parameter function (`REG_EQUIV (MEM)` pseudos across call +
  //    branch) compiled at `-O2 -mips2 -mcpu=r4000` must round-trip cleanly
  //    through `InvertAlterReg -> InvertReload -> InvertGlobalAlloc` AND
  //    standalone `VerifyGlobalAllocRightInverse` even when single-set
  //    `REG_EQUIV (MEM)` pseudos were evicted by `find_reg` local-alloc eviction
  //    and spurious `REG_EQUIV` global allocnos must be suppressed first.
  const std::string equiv_src =
      "extern int ExtEq(int x);\n"
      "int StackArgsEquivEvict(int a, int b, int c, int d, int e, int f, int g, int h) {\n"
      "  int t0 = a + 1, t1 = b + 2, t2 = c + 3, t3 = d + 4;\n"
      "  int t4 = a ^ b, t5 = c ^ d, t6 = a - c, t7 = b - d;\n"
      "  int r = ExtEq(t0 + t1);\n"
      "  if (r > 0) {\n"
      "    return r + t0 + t1 + t2 + t3 + t4 + t5 + t6 + t7 + e + f + g + h;\n"
      "  }\n"
      "  return t0 - t7 + e * 3 + f * 5 + g * 7 + h;\n"
      "}\n";
  const std::vector<std::string> o2_flags = {"-O2", "-mips2", "-mcpu=r4000"};
  ctx->BeginFunction("harness_equiv_evict");
  hooks->ApplyCompilationProfile({2, o2_flags, {}});
  regclass_init();
  const FunctionCompilationTrace equiv_trace =
      hooks->TraceForwardCompilation(equiv_src, "StackArgsEquivEvict", o2_flags);
  ASSERT_TRUE(equiv_trace.pass_snapshots.contains(RtlPassKind::kGreg));

  GlobalAllocOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  const CompilationProfile& prof = equiv_trace.stage0_input.profile;

  const RtlControlFlowGraph pre_alter =
      InvertAlterReg(equiv_trace.pass_snapshots.at(RtlPassKind::kGreg), prof, 72);
  ASSERT_FALSE(pre_alter.rpo_blocks.empty());
  const absl::StatusOr<RtlControlFlowGraph> pre_reload = InvertReload(pre_alter, prof);
  ASSERT_TRUE(pre_reload.ok()) << pre_reload.status();
  hooks->ApplyCompilationProfile(prof);
  regclass_init();
  const RightInverseResult equiv_res = verifier.VerifyGlobalAllocRightInverse(*pre_reload);
  EXPECT_TRUE(equiv_res.matches) << equiv_res.diff_detail;

  // 2. Regression for `global.c:834-872, 1535-1605` (`prune_preferences` +
  //    `set_preference`) & `reload1.c:1577-1584` global-vs-global
  //    `hard_reg_n_uses` tie-break preservation: clearing local `reg_renumber`
  //    on a high-pressure multi-block loop with call-used preference anchors
  //    must still pass `VerifyGlobalAllocRightInverse` after `InvertGlobalAlloc`.
  const std::string pref_src =
      "extern int ExtMix(int x, int y);\n"
      "int PrefAnchorAndUseOrder(const int* p, int n) {\n"
      "  int s0 = p[0], s1 = p[1], s2 = p[2], s3 = p[3];\n"
      "  int s4 = p[4], s5 = p[5], s6 = p[6], s7 = p[7];\n"
      "  int s8 = p[8], s9 = p[9], s10 = p[10], i;\n"
      "  for (i = 0; i < n; ++i) {\n"
      "    int v = p[i];\n"
      "    int r = ExtMix(s0 + v, s1 ^ i);\n"
      "    s2 += r; s3 ^= s2; s4 += s3; s5 -= s4;\n"
      "    s6 ^= s5; s7 += s6; s8 -= s7; s9 ^= s8; s10 += s9;\n"
      "  }\n"
      "  return s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8 + s9 + s10;\n"
      "}\n";
  const FunctionCompilationTrace pref_trace =
      hooks->TraceForwardCompilation(pref_src, "PrefAnchorAndUseOrder", o2_flags);
  bool found_global = false;
  for (const SubfunctionBoundarySnapshot& snap : pref_trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kGlobalAlloc) {
      found_global = true;
      RtlControlFlowGraph unren = snap.pre_state;
      unren.sideband.reg_renumber.clear();
      hooks->ApplyCompilationProfile(pref_trace.stage0_input.profile);
      regclass_init();
      const SubfunctionBoundarySnapshot fwd =
          hooks->ExecuteSubfunctionBoundary(SubfunctionId::kGlobalAlloc, unren, {}, 2, o2_flags);
      const RightInverseResult vres = verifier.VerifyGlobalAllocRightInverse(fwd.post_state);
      EXPECT_TRUE(vres.matches) << vres.diff_detail;
    }
  }
  EXPECT_TRUE(found_global);
}

TEST_F(InvertGlobalAllocTest, RegEquivPriorityReconciliationPreservesEvenLiveLength) {
  // Mirrors `local-alloc.c:1049-1064` (`update_equiv_regs`): any single-set
  // `REG_EQUIV` pseudo has its positive `reg_live_length` doubled (`*= 2`), so
  // `ReconcileGlobalAllocPriorities` must pick an even positive `reg_live_length`
  // (`>= 2`) rather than an odd value (e.g. `17`) that would truncate under
  // `InvertUpdateEquivRegs` (`/= 2`) -> `update_equiv_regs` (`*= 2`).
  const CompilationProfile o1_prof{1, {"-O1", "-mips2", "-mcpu=r4000"}, {}};
  RtlControlFlowGraph greg;
  greg.pass = RtlPassKind::kGreg;
  greg.sideband.max_regno = 74;
  // Both `r72` and `r73` live across B0 -> {B1, B2} with no hard-reg
  // preferences; `r73` (`allocno 1`) is defined before `r72` (`allocno 0`), so
  // natural `REG_EQUIV`-doubled live lengths are `len(r73) = 10` (`pri = 300`)
  // and `len(r72) = 8` (`pri = 375`). Because `allocno 0 < 1`, placing `r73`
  // ahead of `r72` (`r73 -> $2, r72 -> $3`) requires `pri(r72) < 300`, i.e.,
  // `len(r72) > 10`. Without even-length enforcement,
  // `FindBestRefsAndLengthInPriorityRange` chooses odd `len = 11` for `r72`,
  // which truncates to `10` under `InvertUpdateEquivRegs` (`/ 2`) ->
  // `update_equiv_regs` (`* 2`) and flips `allocno_compare` back to `r72` first.
  greg.sideband.frame_pointer_needed = true;
  greg.sideband.frame_size_bytes = 32;
  greg.sideband.reg_renumber = {{72, 3}, {73, 2}};
  greg.sideband.reg_n_refs = {{72, 3}, {73, 3}};
  greg.sideband.reg_live_length = {{72, 8}, {73, 10}};
  greg.sideband.reg_n_sets = {{72, 1}, {73, 1}};
  greg.sideband.reg_n_deaths = {{72, 2}, {73, 2}};
  greg.sideband.basic_block_live_at_start[0] = {5};
  greg.sideband.basic_block_live_at_start[1] = {72, 73};
  greg.sideband.basic_block_live_at_start[2] = {72, 73};

  RtlBasicBlock b0;
  b0.id = 0;
  b0.instructions = {
      "(set (reg:SI 73) (mem/u:SI (plus:SI (reg:SI 30 fp) (const_int 20)))) "
      "(expr_list:REG_EQUIV (mem/u:SI (plus:SI (reg:SI 30 fp) (const_int 20))) (nil))",
      "(set (reg:SI 72) (mem/u:SI (plus:SI (reg:SI 30 fp) (const_int 16)))) "
      "(expr_list:REG_EQUIV (mem/u:SI (plus:SI (reg:SI 30 fp) (const_int 16))) (nil))",
      "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L2) (pc))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
  };
  b0.SyncRtlInsnsFromInstructions();
  b0.successors = {1, 2};
  RtlBasicBlock b1;
  b1.id = 1;
  b1.instructions = {
      "(set (mem:SI (plus:SI (reg:SI 30 fp) (const_int 0))) (reg:SI 72)) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))",
      "(set (mem:SI (plus:SI (reg:SI 30 fp) (const_int 4))) (reg:SI 73)) "
      "(expr_list:REG_DEAD (reg:SI 73) (nil))",
      "(set (pc) (label_ref L3))",
  };
  b1.SyncRtlInsnsFromInstructions();
  b1.successors = {3};
  RtlBasicBlock b2;
  b2.id = 2;
  b2.has_label = true;
  b2.instructions = {
      "(set (mem:SI (plus:SI (reg:SI 30 fp) (const_int 8))) (reg:SI 73)) "
      "(expr_list:REG_DEAD (reg:SI 73) (nil))",
      "(set (mem:SI (plus:SI (reg:SI 30 fp) (const_int 12))) (reg:SI 72)) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))",
  };
  b2.SyncRtlInsnsFromInstructions();
  b2.successors = {3};
  RtlBasicBlock b3;
  b3.id = 3;
  b3.has_label = true;
  b3.instructions = {"(set (reg/i:SI 2 v0) (const_int 0))", "(use (reg/i:SI 2 v0))"};
  b3.SyncRtlInsnsFromInstructions();
  greg.rpo_blocks.push_back(std::move(b0));
  greg.rpo_blocks.push_back(std::move(b1));
  greg.rpo_blocks.push_back(std::move(b2));
  greg.rpo_blocks.push_back(std::move(b3));

  const absl::StatusOr<RtlControlFlowGraph> lreg = InvertGlobalAlloc(greg, o1_prof);
  ASSERT_TRUE(lreg.ok()) << lreg.status();
  ASSERT_TRUE(lreg->sideband.reg_live_length.contains(72));
  ASSERT_TRUE(lreg->sideband.reg_live_length.contains(73));
  EXPECT_GT(lreg->sideband.reg_live_length.at(72), lreg->sideband.reg_live_length.at(73));
  EXPECT_EQ(lreg->sideband.reg_live_length.at(72) % 2, 0);
  EXPECT_GE(lreg->sideband.reg_live_length.at(73), 2);
  EXPECT_EQ(lreg->sideband.reg_live_length.at(73) % 2, 0);

  GlobalAllocOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);
  ctx->BeginFunction("harness_equiv_even_len");
  hooks->ApplyCompilationProfile(o1_prof);
  regclass_init();
  const RightInverseResult res = verifier.VerifyGlobalAllocRightInverse(greg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST_F(InvertGlobalAllocTest,
       O0StupidTieBreakRemapsPointerRegnosSpillSlotsAndPreservesCallRegNotes) {
  const CompilationProfile o0_prof{0, {"-O0", "-mips2", "-mcpu=r4000"}, {}};

  // Positive: `r72` (target `$s1 = 17`) and `r73` (target `$s0 = 16`) have
  // identical `(reg_where_dead - reg_where_born == 3, reg_n_refs == 2)` across
  // a `CALL_INSN` (`stupid.c:287-306` `stupid_reg_compare` tie). `InvertGlobalAlloc`
  // alpha-renames `72 <-> 73`, remaps `sideband.pointer_regnos` and
  // `sideband.spill_slots`, and preserves/rewrites `REG_NOTES` on the top-level
  // `CALL_INSN`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 74;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.reg_renumber = {{72, 17}, {73, 16}};
    cfg.sideband.pointer_regnos = {72};
    cfg.sideband.spill_slots = {RtlSpillSlotInfo{
        .frame_offset = 16,
        .byte_size = 4,
        .recovered_pseudo_regno = 72,
        .mode = RtlMachineMode::kSi,
    }};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (mem:SI (symbol_ref:SI (\"g_ptr\"))))");
    b0.AddPatternOnly("(set (reg:SI 73) (mem:SI (symbol_ref:SI (\"g_val\"))))");
    RtlInsn call_insn;
    call_insn.canonical_pattern =
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ExtVoid\"))) (const_int 0)) "
        "(clobber (reg:SI 31 ra)) ] ) (expr_list:REG_EQUAL (reg:SI 72) (nil))";
    call_insn.has_explicit_call_fusage = true;
    b0.AddInsn(std::move(call_insn));
    b0.AddPatternOnly("(set (mem:SI (reg:SI 72)) (const_int 0))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_out\"))) (reg:SI 73))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(b0));

    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(cfg, o0_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(lifted->sideband.reg_renumber.at(72), 16);
    EXPECT_EQ(lifted->sideband.reg_renumber.at(73), 17);
    EXPECT_EQ(lifted->sideband.pointer_regnos, (std::vector<int>{73}));
    ASSERT_EQ(lifted->sideband.spill_slots.size(), 1u);
    EXPECT_EQ(lifted->sideband.spill_slots[0].recovered_pseudo_regno, 73);

    const absl::StatusOr<RtlPatternAndNotes> call_pn =
        ParsePatternAndNotes(lifted->rpo_blocks[0].instructions[2]);
    ASSERT_TRUE(call_pn.ok()) << call_pn.status();
    ASSERT_EQ(call_pn->reg_notes.size(), 1u);
    EXPECT_EQ(call_pn->reg_notes[0].kind, RtlMachineMode::kRegEqual);
    ASSERT_TRUE(call_pn->reg_notes[0].datum.IsPseudoReg());
    EXPECT_EQ(call_pn->reg_notes[0].datum.RegNo(), 73);

    ctx->BeginFunction("verify_o0_tie_remap");
    hooks->ApplyCompilationProfile(o0_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot replayed = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *lifted, {}, o0_prof.optimize_level, o0_prof.c_flags);
    EXPECT_EQ(replayed.post_state.sideband.reg_renumber, lifted->sideband.reg_renumber);
  }

  // Negative: when `r73` (`$s0 = 16`) strictly outlives `r72` (`$s1 = 17`),
  // `stupid_reg_compare` already reproduces `{72 -> 17, 73 -> 16}` without
  // tie-breaking, so `InvertGlobalAlloc` must NOT alpha-rename pseudos or
  // perturb `sideband.pointer_regnos`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 74;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.reg_renumber = {{72, 17}, {73, 16}};
    cfg.sideband.pointer_regnos = {72};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 73) (mem:SI (symbol_ref:SI (\"g_val\"))))");
    b0.AddPatternOnly("(set (reg:SI 72) (mem:SI (symbol_ref:SI (\"g_ptr\"))))");
    RtlInsn call_insn;
    call_insn.canonical_pattern =
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ExtVoid\"))) (const_int 0)) "
        "(clobber (reg:SI 31 ra)) ] )";
    call_insn.has_explicit_call_fusage = true;
    b0.AddInsn(std::move(call_insn));
    b0.AddPatternOnly("(set (mem:SI (reg:SI 72)) (const_int 0))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_out\"))) (reg:SI 73))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(b0));

    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(cfg, o0_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(lifted->sideband.reg_renumber.at(72), 17);
    EXPECT_EQ(lifted->sideband.reg_renumber.at(73), 16);
    EXPECT_EQ(lifted->sideband.pointer_regnos, (std::vector<int>{72}));
  }
}

TEST_F(InvertGlobalAllocTest,
       PreserveReloadHardRegUseOrderLocksCfgRegLiveLengthUnderSched1AndUsesWholeFuncLocalUses) {
  const CompilationProfile o2_sched1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
  };
  const CompilationProfile o2_no_sched1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-fno-schedule-insns", "-mips2", "-mcpu=r4000", "-Wa,-g"},
  };
  auto ctx = std::make_unique<gcc_harness::GccContext>();
  auto hooks = std::make_unique<gcc_harness::FunctionHooks>(ctx.get());

  // 1. Exhausted `FP_REGS` (`$f0..$f30` all occupied) where global `r73`
  //    (`$f12 = 44`, longer `sched_reg_live_length`) and global `r74`
  //    (`$f18 = 50`, shorter `sched_reg_live_length`) tie on natural `reg_n_refs`.
  //    `ReconcileGlobalAllocPriorities` raises `r73`'s `reg_n_refs` above `r74`'s
  //    while keeping `reg_live_length` locked to `sched_reg_live_length`
  //    (`sched.c:4915-4947`). `PreserveReloadHardRegUseOrderAcrossPhases` must
  //    NOT scale `r74`'s `reg_live_length` when `runs_sched1 == true`, so
  //    `kScheduleBlockSched1 -> kGlobalAlloc` reproduces `{73 -> 44, 74 -> 50}`.
  auto build_exhausted_fp_cfg = []() {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 93;
    // Occupy all 16 even DF FPRs (`$f0..$f30`):
    // - `r73..r82`: 10 cross-block global DF pseudos on `$f12..$f30` (`44..62`).
    //   `r73` (`$f12=44`) is defined first and dies last (longest live range);
    //   `r74` (`$f18=50`) is defined last in B0 and dies first in B2 (shorter live range).
    // - `r85+r92` (`$f0=32`), `r86` (`$f2=34`), `r87` (`$f4=36`), `r88` (`$f6=38`),
    //   `r89` (`$f8=40`), `r90` (`$f10=42`): 6 simultaneously-live local DF
    //   quantities in B1 saturating `$f0..$f10`.
    cfg.sideband.reg_renumber = {
        {73, 44}, {74, 50}, {75, 46}, {76, 48}, {77, 52}, {78, 54}, {79, 56}, {80, 58}, {81, 60},
        {82, 62}, {85, 32}, {92, 32}, {86, 34}, {87, 36}, {88, 38}, {89, 40}, {90, 42},
    };
    cfg.sideband.reg_n_refs = {
        {73, 4}, {74, 4}, {75, 4}, {76, 4}, {77, 4}, {78, 4}, {79, 4}, {80, 4}, {81, 4},
        {82, 4}, {85, 8}, {92, 2}, {86, 2}, {87, 2}, {88, 2}, {89, 2}, {90, 2},
    };
    cfg.rpo_blocks.resize(3);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:DF 73) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 0))))");
    b0.AddPatternOnly("(set (reg:DF 75) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 8))))");
    b0.AddPatternOnly("(set (reg:DF 76) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 16))))");
    b0.AddPatternOnly("(set (reg:DF 77) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 24))))");
    b0.AddPatternOnly("(set (reg:DF 78) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 32))))");
    b0.AddPatternOnly("(set (reg:DF 79) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 40))))");
    b0.AddPatternOnly("(set (reg:DF 80) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 48))))");
    b0.AddPatternOnly("(set (reg:DF 81) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 56))))");
    b0.AddPatternOnly("(set (reg:DF 82) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 64))))");
    b0.AddPatternOnly("(set (reg:DF 74) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 72))))");

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 1};
    b1.successors = {1, 2};
    b1.AddPatternOnly("(set (reg:DF 85) (mem:DF (reg:SI 4 a0)))");
    b1.AddPatternOnly("(set (reg:DF 86) (mult:DF (reg:DF 85) (reg:DF 80)))");
    b1.AddPatternOnly("(set (reg:DF 87) (mult:DF (reg:DF 85) (reg:DF 74)))");
    b1.AddPatternOnly("(set (reg:DF 88) (mult:DF (reg:DF 85) (reg:DF 75)))");
    b1.AddPatternOnly("(set (reg:DF 89) (mult:DF (reg:DF 85) (reg:DF 76)))");
    b1.AddPatternOnly("(set (reg:DF 90) (mult:DF (reg:DF 85) (reg:DF 77)))");
    b1.AddPatternOnly(
        "(set (reg:DF 92) (mult:DF (reg:DF 85) (reg:DF 78))) "
        "(expr_list:REG_DEAD (reg:DF 85) (nil))");
    b1.AddPatternOnly(
        "(set (reg:DF 73) (plus:DF (reg:DF 73) (reg:DF 86))) "
        "(expr_list:REG_DEAD (reg:DF 86) (nil))");
    b1.AddPatternOnly(
        "(set (reg:DF 75) (plus:DF (reg:DF 75) (reg:DF 87))) "
        "(expr_list:REG_DEAD (reg:DF 87) (nil))");
    b1.AddPatternOnly(
        "(set (reg:DF 76) (plus:DF (reg:DF 76) (reg:DF 88))) "
        "(expr_list:REG_DEAD (reg:DF 88) (nil))");
    b1.AddPatternOnly(
        "(set (reg:DF 77) (plus:DF (reg:DF 77) (reg:DF 89))) "
        "(expr_list:REG_DEAD (reg:DF 89) (nil))");
    b1.AddPatternOnly(
        "(set (reg:DF 78) (plus:DF (reg:DF 78) (reg:DF 90))) "
        "(expr_list:REG_DEAD (reg:DF 90) (nil))");
    b1.AddPatternOnly(
        "(set (reg:DF 79) (plus:DF (reg:DF 79) (reg:DF 92))) "
        "(expr_list:REG_DEAD (reg:DF 92) (nil))");
    b1.AddPatternOnly("(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int -1)))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (gt:SI (reg:SI 5 a1) (const_int 0)) (label_ref L1) (pc)))");

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.predecessors = {1};
    b2.AddPatternOnly(
        "(set (reg:DF 91) (plus:DF (reg:DF 74) (reg:DF 74))) "
        "(expr_list:REG_DEAD (reg:DF 74) (nil))");
    b2.AddPatternOnly(
        "(set (reg:DF 91) (plus:DF (reg:DF 91) (reg:DF 75))) "
        "(expr_list:REG_DEAD (reg:DF 75) (nil))");
    b2.AddPatternOnly(
        "(set (reg:DF 91) (plus:DF (reg:DF 91) (reg:DF 76))) "
        "(expr_list:REG_DEAD (reg:DF 76) (nil))");
    b2.AddPatternOnly(
        "(set (reg:DF 91) (plus:DF (reg:DF 91) (reg:DF 77))) "
        "(expr_list:REG_DEAD (reg:DF 77) (nil))");
    b2.AddPatternOnly(
        "(set (reg:DF 91) (plus:DF (reg:DF 91) (reg:DF 78))) "
        "(expr_list:REG_DEAD (reg:DF 78) (nil))");
    b2.AddPatternOnly(
        "(set (reg:DF 91) (plus:DF (reg:DF 91) (reg:DF 79))) "
        "(expr_list:REG_DEAD (reg:DF 79) (nil))");
    b2.AddPatternOnly(
        "(set (reg:DF 91) (plus:DF (reg:DF 91) (reg:DF 80))) "
        "(expr_list:REG_DEAD (reg:DF 80) (nil))");
    b2.AddPatternOnly(
        "(set (reg:DF 91) (plus:DF (reg:DF 91) (reg:DF 81))) "
        "(expr_list:REG_DEAD (reg:DF 81) (nil))");
    b2.AddPatternOnly(
        "(set (reg:DF 91) (plus:DF (reg:DF 91) (reg:DF 82))) "
        "(expr_list:REG_DEAD (reg:DF 82) (nil))");
    b2.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 91) (reg:DF 73))) "
        "(expr_list:REG_DEAD (reg:DF 91) (expr_list:REG_DEAD (reg:DF 73) (nil)))");
    b2.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    cfg.sideband.reg_renumber[91] = 32;
    cfg.sideband.reg_n_refs[91] = 18;
    return cfg;
  };

  // Positive (`-O2`, `runs_sched1 == true`): `r74` keeps its exact
  // `sched_reg_live_length` (never scaled up to mask a reload bump), so
  // replaying `kScheduleBlockSched1 -> kGlobalAlloc` (with local allocations
  // preserved) reproduces `{73 -> 44, 74 -> 50}`.
  {
    const RtlControlFlowGraph greg = build_exhausted_fp_cfg();
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(greg, o2_sched1);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    ctx->BeginFunction("verify_sched1_locked_len_pos");
    hooks->ApplyCompilationProfile(o2_sched1);
    regclass_init();
    const SubfunctionBoundarySnapshot after_sched1 =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kScheduleBlockSched1, *lifted, {},
                                          o2_sched1.optimize_level, o2_sched1.c_flags);
    // `r74`'s lifted `reg_live_length` must match `sched1`'s computed `sched_reg_live_length`.
    ASSERT_TRUE(lifted->sideband.reg_live_length.contains(74));
    ASSERT_TRUE(after_sched1.post_state.sideband.reg_live_length.contains(74));
    EXPECT_EQ(lifted->sideband.reg_live_length.at(74),
              after_sched1.post_state.sideband.reg_live_length.at(74));
    // Re-apply `lifted`'s local allocations on top of `sched1`'s recomputed
    // `reg_live_length` and replay `kGlobalAlloc`.
    RtlControlFlowGraph pre_global = after_sched1.post_state;
    pre_global.sideband.reg_renumber = lifted->sideband.reg_renumber;
    const SubfunctionBoundarySnapshot after_global = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, pre_global, {}, o2_sched1.optimize_level, o2_sched1.c_flags);
    EXPECT_EQ(after_global.post_state.sideband.reg_renumber.at(73), 44);
    EXPECT_EQ(after_global.post_state.sideband.reg_renumber.at(74), 50);
  }

  // Negative (`-O2 -fno-schedule-insns`, `runs_sched1 == false`): without
  // `sched1`, `kGlobalAlloc` replay still reproduces `{73 -> 44, 74 -> 50}`
  // while `PreserveReloadHardRegUseOrderAcrossPhases` is allowed to preserve
  // `hard_reg_n_uses[50] >= hard_reg_n_uses[44]` via scaled `reg_live_length`.
  {
    const RtlControlFlowGraph greg = build_exhausted_fp_cfg();
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(greg, o2_no_sched1);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    ctx->BeginFunction("verify_no_sched1_neg");
    hooks->ApplyCompilationProfile(o2_no_sched1);
    regclass_init();
    const SubfunctionBoundarySnapshot after_global =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kGlobalAlloc, *lifted, {},
                                          o2_no_sched1.optimize_level, o2_no_sched1.c_flags);
    EXPECT_EQ(after_global.post_state.sideband.reg_renumber.at(73), 44);
    EXPECT_EQ(after_global.post_state.sideband.reg_renumber.at(74), 50);
    EXPECT_GE(lifted->sideband.reg_n_refs.at(74), lifted->sideband.reg_n_refs.at(73));
  }
}

TEST_F(InvertGlobalAllocTest,
       ReconcileLocalBlockAllocPrioritiesUsesWholeFunctionHardRegUsesForReloadOrder) {
  const CompilationProfile mips1_o2{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-mcpu=r3000", "-Wa,-O2"},
  };
  auto ctx = std::make_unique<gcc_harness::GccContext>();
  auto hooks = std::make_unique<gcc_harness::FunctionHooks>(ctx.get());

  // Exhausted `FP_REGS` with active reload spill demand (`r95` spilled,
  // `reg_renumber` absent -> `strict_reload_order[0] == true`).
  // In B1:
  // - `r85` (`$f0 = 32`, refs 8, long live range),
  // - `r86` (`$f10 = 42`, refs 4 via 2-member qty with `r92`, span 9),
  // - `r87` (`$f2 = 34`, refs 2, span 5 — needs bump above `r88`),
  // - `r88` (`$f4 = 36`, refs 2, shorter span 3 — lowest-use reload spill reg),
  // - `r89` (`$f6 = 38`, refs 2, span 5 — needs bump above `r86+r92`),
  // - `r90` (`$f8 = 40`, refs 2, span 5 — needs bump above `r86+r92`).
  // When `include_b2_f2_uses == true`, B2 also allocates `r93` (`$f2 = 34`, refs 4)
  // and `r94` (`$f2 = 34`, refs 2) so whole-function `hard_reg_n_uses[$f2]` (`10`)
  // already exceeds `hard_reg_n_uses[$f10]` (`4`) per `reload1.c:3628-3638`.
  auto build_cfg = [](bool include_b2_f2_uses) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 96;
    cfg.sideband.reg_renumber = {
        {73, 44}, {74, 46}, {75, 48}, {76, 50}, {77, 52}, {78, 54}, {79, 56}, {80, 58}, {81, 60},
        {82, 62}, {85, 32}, {86, 42}, {92, 42}, {87, 34}, {88, 36}, {89, 38}, {90, 40}, {91, 34},
    };
    cfg.sideband.reg_n_refs = {
        {73, 4}, {74, 4}, {75, 4}, {76, 4}, {77, 4}, {78, 4}, {79, 4}, {80, 4}, {81, 4}, {82, 4},
        {85, 8}, {86, 2}, {92, 2}, {87, 2}, {88, 2}, {89, 2}, {90, 2}, {91, 2}, {95, 2},
    };
    if (include_b2_f2_uses) {
      cfg.sideband.reg_renumber[93] = 34;
      cfg.sideband.reg_renumber[94] = 34;
      cfg.sideband.reg_n_refs[93] = 4;
      cfg.sideband.reg_n_refs[94] = 2;
    }
    cfg.rpo_blocks.resize(3);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:DF 73) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 0))))");
    b0.AddPatternOnly("(set (reg:DF 74) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 8))))");
    b0.AddPatternOnly("(set (reg:DF 75) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 16))))");
    b0.AddPatternOnly("(set (reg:DF 76) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 24))))");
    b0.AddPatternOnly("(set (reg:DF 77) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 32))))");
    b0.AddPatternOnly("(set (reg:DF 78) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 40))))");
    b0.AddPatternOnly("(set (reg:DF 79) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 48))))");
    b0.AddPatternOnly("(set (reg:DF 80) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 56))))");
    b0.AddPatternOnly("(set (reg:DF 81) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 64))))");
    b0.AddPatternOnly("(set (reg:DF 82) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 72))))");
    b0.AddPatternOnly("(set (reg:DF 95) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 80))))");

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 1};
    b1.successors = {1, 2};
    b1.AddPatternOnly("(set (reg:DF 85) (mem:DF (reg:SI 4 a0)))");
    b1.AddPatternOnly("(set (reg:DF 86) (mult:DF (reg:DF 85) (reg:DF 80)))");
    b1.AddPatternOnly("(set (reg:DF 87) (mult:DF (reg:DF 85) (reg:DF 74)))");
    b1.AddPatternOnly("(set (reg:DF 88) (mult:DF (reg:DF 85) (reg:DF 75)))");
    b1.AddPatternOnly("(set (reg:DF 89) (mult:DF (reg:DF 85) (reg:DF 76)))");
    b1.AddPatternOnly("(set (reg:DF 90) (mult:DF (reg:DF 85) (reg:DF 77)))");
    b1.AddPatternOnly(
        "(set (reg:DF 79) (minus:DF (reg:DF 79) (reg:DF 88))) "
        "(expr_list:REG_DEAD (reg:DF 88) (nil))");
    b1.AddPatternOnly(
        "(set (reg:DF 78) (plus:DF (reg:DF 78) (reg:DF 87))) "
        "(expr_list:REG_DEAD (reg:DF 87) (nil))");
    b1.AddPatternOnly(
        "(set (reg:DF 91) (mult:DF (reg:DF 85) (reg:DF 82))) "
        "(expr_list:REG_DEAD (reg:DF 85) (nil))");
    b1.AddPatternOnly(
        "(set (reg:DF 80) (plus:DF (reg:DF 80) (reg:DF 89))) "
        "(expr_list:REG_DEAD (reg:DF 89) (nil))");
    b1.AddPatternOnly(
        "(set (reg:DF 81) (minus:DF (reg:DF 81) (reg:DF 90))) "
        "(expr_list:REG_DEAD (reg:DF 90) (nil))");
    b1.AddPatternOnly(
        "(set (reg:DF 92) (plus:DF (reg:DF 86) (reg:DF 74))) "
        "(expr_list:REG_DEAD (reg:DF 86) (nil))");
    b1.AddPatternOnly(
        "(set (reg:DF 82) (plus:DF (reg:DF 82) (reg:DF 91))) "
        "(expr_list:REG_DEAD (reg:DF 91) (nil))");
    b1.AddPatternOnly(
        "(set (mem:DF (reg:SI 6 a2)) (reg:DF 92)) "
        "(expr_list:REG_DEAD (reg:DF 92) (nil))");
    b1.AddPatternOnly("(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int -1)))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (gt:SI (reg:SI 5 a1) (const_int 0)) (label_ref L1) (pc)))");

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.predecessors = {1};
    if (include_b2_f2_uses) {
      b2.AddPatternOnly("(set (reg:DF 93) (plus:DF (reg:DF 73) (reg:DF 74)))");
      b2.AddPatternOnly(
          "(set (reg:DF 94) (plus:DF (reg:DF 93) (reg:DF 75))) "
          "(expr_list:REG_DEAD (reg:DF 93) (nil))");
      b2.AddPatternOnly(
          "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 94) (reg:DF 95))) "
          "(expr_list:REG_DEAD (reg:DF 94) (expr_list:REG_DEAD (reg:DF 95) (nil)))");
    } else {
      b2.AddPatternOnly(
          "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 73) (reg:DF 95))) "
          "(expr_list:REG_DEAD (reg:DF 73) (expr_list:REG_DEAD (reg:DF 95) (nil)))");
    }
    b2.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg/i:DF 32 $f0) (reg:DF 76))) "
        "(expr_list:REG_DEAD (reg:DF 76) (nil))");
    b2.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg/i:DF 32 $f0) (reg:DF 77))) "
        "(expr_list:REG_DEAD (reg:DF 77) (nil))");
    b2.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg/i:DF 32 $f0) (reg:DF 78))) "
        "(expr_list:REG_DEAD (reg:DF 78) (nil))");
    b2.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg/i:DF 32 $f0) (reg:DF 79))) "
        "(expr_list:REG_DEAD (reg:DF 79) (nil))");
    b2.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg/i:DF 32 $f0) (reg:DF 80))) "
        "(expr_list:REG_DEAD (reg:DF 80) (nil))");
    b2.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg/i:DF 32 $f0) (reg:DF 81))) "
        "(expr_list:REG_DEAD (reg:DF 81) (nil))");
    b2.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg/i:DF 32 $f0) (reg:DF 82))) "
        "(expr_list:REG_DEAD (reg:DF 82) (nil))");
    b2.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    return cfg;
  };

  // Positive: with B2 contributing `+6` baseline uses on `$f2` (`34`),
  // `RestoreLocalReloadHardRegUseOrder` sees whole-function `orig_uses[$f2] > orig_uses[$f10]`
  // and accepts B1's reconciled local priorities, so real GCC `kBlockAlloc` reproduces
  // `{85 -> 32, 87 -> 34, 88 -> 36, 89 -> 38, 90 -> 40, 86 -> 42, 92 -> 42}`!
  {
    const RtlControlFlowGraph greg = build_cfg(/*include_b2_f2_uses=*/true);
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(greg, mips1_o2);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    RtlControlFlowGraph pre_block = *lifted;
    pre_block.sideband.reg_renumber.clear();
    ctx->BeginFunction("verify_whole_func_local_uses_pos");
    hooks->ApplyCompilationProfile(mips1_o2);
    regclass_init();
    const SubfunctionBoundarySnapshot after_ba = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kBlockAlloc, pre_block, {}, mips1_o2.optimize_level, mips1_o2.c_flags);
    EXPECT_EQ(after_ba.post_state.sideband.reg_renumber.at(85), 32);
    EXPECT_EQ(after_ba.post_state.sideband.reg_renumber.at(87), 34);
    EXPECT_EQ(after_ba.post_state.sideband.reg_renumber.at(88), 36);
    EXPECT_EQ(after_ba.post_state.sideband.reg_renumber.at(89), 38);
    EXPECT_EQ(after_ba.post_state.sideband.reg_renumber.at(90), 40);
    EXPECT_EQ(after_ba.post_state.sideband.reg_renumber.at(86), 42);
    EXPECT_EQ(after_ba.post_state.sideband.reg_renumber.at(92), 42);
  }

  // Negative: without B2's extra uses on `$f2`, `$f2` (`34`) and `$f10` (`42`)
  // are genuinely tied at `4` whole-function uses, so `RestoreLocalReloadHardRegUseOrder`
  // enforces strict `reload1.c:3628-3638` order and refuses to invert `$f2 > $f10`.
  {
    const RtlControlFlowGraph greg = build_cfg(/*include_b2_f2_uses=*/false);
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(greg, mips1_o2);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const int f2_uses = lifted->sideband.reg_n_refs.at(87) + lifted->sideband.reg_n_refs.at(91);
    const int f10_uses = lifted->sideband.reg_n_refs.at(86) + lifted->sideband.reg_n_refs.at(92);
    EXPECT_LE(f2_uses, f10_uses);
  }
}

TEST_F(InvertGlobalAllocTest,
       PreserveReloadHardRegUseOrderFallsBackOnlyForLowestUseZeroFreeStrictClass) {
  const CompilationProfile o2_sched1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
  };
  auto ctx = std::make_unique<gcc_harness::GccContext>();
  auto hooks = std::make_unique<gcc_harness::FunctionHooks>(ctx.get());

  // Exhausted `FP_REGS` (`free_fp == 0`) with active FP reload spill demand (`r95` spilled,
  // `strict_reload_order[0] == true`, `zero_free_strict_classes[0] == true`):
  // - `r73` (lower `orig_uses`, shorter live range) is on `hr_lo` and gets bumped by
  //   `ReconcileGlobalAllocPriorities` above `r74` on `hr_hi = $f18 (50)` (higher `orig_uses`).
  // - Positive (`bump_lowest_use == true`): `hr_lo = $f12 (44)` has the strictly lowest
  //   `orig_uses` in `FP_REGS` (`lo_idx < 2`), so under `runs_sched1`,
  //   `PreserveReloadHardRegUseOrderAcrossPhases` falls back to proportional `reg_live_length`
  //   scaling on `r74` to keep `hard_reg_n_uses[50] >= hard_reg_n_uses[44]` while preserving
  //   real GCC `kGlobalAlloc` assignment `{73 -> 44, 74 -> 50}`.
  // - Negative (`bump_lowest_use == false`): `$f0 (32)` sits strictly below `hr_lo = $f12 (44)`
  //   (`lo_idx >= 2`), so `PreserveReloadHardRegUseOrderAcrossPhases` leaves `r74`'s CFG
  //   `reg_live_length` untouched for `sched1`, and `kScheduleBlockSched1 -> kGlobalAlloc`
  //   reproduces `{73 -> 44, 74 -> 50}` with exact `sched_reg_live_length`.
  auto build_zero_free_strict_fp_cfg = [](bool bump_lowest_use, bool two_spilled_df_in_one_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = two_spilled_df_in_one_insn ? 16 : 8;
    cfg.sideband.max_regno = two_spilled_df_in_one_insn ? 97 : 96;
    cfg.sideband.reg_renumber = {
        {73, 44}, {74, 50}, {75, 46}, {76, 48}, {77, 52}, {78, 54}, {79, 56}, {80, 58}, {81, 60},
        {82, 62}, {85, 32}, {92, 32}, {86, 34}, {87, 36}, {88, 38}, {89, 40}, {90, 42}, {91, 32},
    };
    cfg.rpo_blocks.resize(3);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:DF 73) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 0))))");
    b0.AddPatternOnly("(set (reg:DF 75) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 8))))");
    b0.AddPatternOnly("(set (reg:DF 76) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 16))))");
    b0.AddPatternOnly("(set (reg:DF 77) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 24))))");
    b0.AddPatternOnly("(set (reg:DF 78) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 32))))");
    b0.AddPatternOnly("(set (reg:DF 79) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 40))))");
    b0.AddPatternOnly("(set (reg:DF 80) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 48))))");
    b0.AddPatternOnly("(set (reg:DF 81) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 56))))");
    b0.AddPatternOnly("(set (reg:DF 82) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 64))))");
    b0.AddPatternOnly("(set (reg:DF 95) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 72))))");
    if (two_spilled_df_in_one_insn) {
      b0.AddPatternOnly("(set (reg:DF 96) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 136))))");
    }
    b0.AddPatternOnly("(set (reg:DF 74) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 80))))");

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 1};
    b1.successors = {1, 2};
    b1.AddPatternOnly("(set (reg:DF 85) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 88))))");
    b1.AddPatternOnly("(set (reg:DF 86) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 96))))");
    b1.AddPatternOnly("(set (reg:DF 87) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 104))))");
    b1.AddPatternOnly("(set (reg:DF 88) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 112))))");
    b1.AddPatternOnly("(set (reg:DF 89) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 120))))");
    b1.AddPatternOnly("(set (reg:DF 90) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 128))))");
    b1.AddPatternOnly(
        "(set (reg:DF 92) (plus:DF (reg:DF 85) (reg:DF 85))) "
        "(expr_list:REG_DEAD (reg:DF 85) (nil))");
    if (bump_lowest_use) {
      b1.AddPatternOnly("(set (reg:DF 86) (plus:DF (reg:DF 86) (reg:DF 86)))");
    }
    b1.AddPatternOnly("(set (reg:DF 87) (plus:DF (reg:DF 87) (reg:DF 87)))");
    b1.AddPatternOnly("(set (reg:DF 88) (plus:DF (reg:DF 88) (reg:DF 88)))");
    b1.AddPatternOnly("(set (reg:DF 89) (plus:DF (reg:DF 89) (reg:DF 89)))");
    b1.AddPatternOnly("(set (reg:DF 90) (plus:DF (reg:DF 90) (reg:DF 90)))");
    b1.AddPatternOnly(
        "(set (reg:DF 74) (plus:DF (reg:DF 74) (reg:DF 86))) "
        "(expr_list:REG_DEAD (reg:DF 86) (nil))");
    b1.AddPatternOnly(
        "(set (reg:DF 75) (plus:DF (reg:DF 75) (reg:DF 87))) "
        "(expr_list:REG_DEAD (reg:DF 87) (nil))");
    b1.AddPatternOnly(
        "(set (reg:DF 76) (plus:DF (reg:DF 76) (reg:DF 88))) "
        "(expr_list:REG_DEAD (reg:DF 88) (nil))");
    b1.AddPatternOnly(
        "(set (reg:DF 77) (plus:DF (reg:DF 77) (reg:DF 89))) "
        "(expr_list:REG_DEAD (reg:DF 89) (nil))");
    b1.AddPatternOnly(
        "(set (reg:DF 78) (plus:DF (reg:DF 78) (reg:DF 90))) "
        "(expr_list:REG_DEAD (reg:DF 90) (nil))");
    b1.AddPatternOnly(
        "(set (reg:DF 79) (plus:DF (reg:DF 79) (reg:DF 92))) "
        "(expr_list:REG_DEAD (reg:DF 92) (nil))");
    b1.AddPatternOnly("(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int -1)))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (gt:SI (reg:SI 5 a1) (const_int 0)) (label_ref L1) (pc)))");

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.predecessors = {1};
    b2.AddPatternOnly(
        "(set (reg:DF 91) (plus:DF (reg:DF 74) (reg:DF 74))) "
        "(expr_list:REG_DEAD (reg:DF 74) (nil))");
    b2.AddPatternOnly(
        "(set (reg:DF 91) (plus:DF (reg:DF 91) (reg:DF 75))) "
        "(expr_list:REG_DEAD (reg:DF 75) (nil))");
    b2.AddPatternOnly(
        "(set (reg:DF 91) (plus:DF (reg:DF 91) (reg:DF 76))) "
        "(expr_list:REG_DEAD (reg:DF 76) (nil))");
    b2.AddPatternOnly(
        "(set (reg:DF 91) (plus:DF (reg:DF 91) (reg:DF 77))) "
        "(expr_list:REG_DEAD (reg:DF 77) (nil))");
    b2.AddPatternOnly(
        "(set (reg:DF 91) (plus:DF (reg:DF 91) (reg:DF 78))) "
        "(expr_list:REG_DEAD (reg:DF 78) (nil))");
    b2.AddPatternOnly(
        "(set (reg:DF 91) (plus:DF (reg:DF 91) (reg:DF 79))) "
        "(expr_list:REG_DEAD (reg:DF 79) (nil))");
    b2.AddPatternOnly("(set (reg:DF 91) (plus:DF (reg:DF 91) (reg:DF 80)))");
    b2.AddPatternOnly(
        "(set (reg:DF 91) (plus:DF (reg:DF 91) (reg:DF 80))) "
        "(expr_list:REG_DEAD (reg:DF 80) (nil))");
    b2.AddPatternOnly("(set (reg:DF 91) (plus:DF (reg:DF 91) (reg:DF 81)))");
    b2.AddPatternOnly(
        "(set (reg:DF 91) (plus:DF (reg:DF 91) (reg:DF 81))) "
        "(expr_list:REG_DEAD (reg:DF 81) (nil))");
    b2.AddPatternOnly("(set (reg:DF 91) (plus:DF (reg:DF 91) (reg:DF 82)))");
    b2.AddPatternOnly(
        "(set (reg:DF 91) (plus:DF (reg:DF 91) (reg:DF 82))) "
        "(expr_list:REG_DEAD (reg:DF 82) (nil))");
    if (two_spilled_df_in_one_insn) {
      // Single insn consuming TWO distinct spilled `DF` pseudos (`r95`, `r96`)
      // drives `max_spill_hard_regs[0] = 4` (`reload1.c:1270-1410`).
      b2.AddPatternOnly(
          "(set (reg:DF 95) (plus:DF (reg:DF 95) (reg:DF 96))) "
          "(expr_list:REG_DEAD (reg:DF 96) (nil))");
    }
    b2.AddPatternOnly(
        "(set (reg:DF 91) (plus:DF (reg:DF 91) (reg:DF 95))) "
        "(expr_list:REG_DEAD (reg:DF 95) (nil))");
    b2.AddPatternOnly("(set (reg:DF 91) (plus:DF (reg:DF 91) (reg:DF 73)))");
    b2.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 91) (reg:DF 73))) "
        "(expr_list:REG_DEAD (reg:DF 91) (expr_list:REG_DEAD (reg:DF 73) (nil)))");
    b2.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    return cfg;
  };

  const CompilationProfile o2_no_sched1{.optimize_level = 2,
                                        .c_flags = {"-O2", "-fno-schedule-insns"}};

  // Positive 1 (`lo_idx == 0 < max_spill_hard_regs[0] == 2` with 1 spilled `DF`
  // pseudo):
  // - Under `-O2 -fno-schedule-insns` (`!runs_sched1`), `BumpInvertedGlobalReloadPairs`
  //   scales `r74`'s `reg_live_length` so `hard_reg_n_uses[50] >= hard_reg_n_uses[44]`
  //   and `kGlobalAlloc` preserves `{73 -> 44, 74 -> 50}`.
  // - Under `-O2` (`runs_sched1`, `sched.c:4915-4947`), `BumpInvertedGlobalReloadPairs`
  //   NEVER falls back to scaling positive CFG `reg_live_length[74]` regardless of
  //   whether `report_out` is null or non-null, so BOTH calls return bit-identical
  //   `reg_n_refs`/`reg_live_length` and survive real GCC
  //   `kScheduleBlockSched1 -> kGlobalAlloc` with `{73 -> 44, 74 -> 50}`.
  {
    const RtlControlFlowGraph greg = build_zero_free_strict_fp_cfg(
        /*bump_lowest_use=*/true, /*two_spilled_df_in_one_insn=*/false);
    const absl::StatusOr<RtlControlFlowGraph> lifted_no_s1 = InvertGlobalAlloc(greg, o2_no_sched1);
    ASSERT_TRUE(lifted_no_s1.ok()) << lifted_no_s1.status();
    EXPECT_GE(lifted_no_s1->sideband.reg_n_refs.at(74), lifted_no_s1->sideband.reg_n_refs.at(73));
    ctx->BeginFunction("verify_zero_free_lowest_use_pos");
    hooks->ApplyCompilationProfile(o2_no_sched1);
    regclass_init();
    const SubfunctionBoundarySnapshot after_global =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kGlobalAlloc, *lifted_no_s1, {},
                                          o2_no_sched1.optimize_level, o2_no_sched1.c_flags);
    EXPECT_EQ(after_global.post_state.sideband.reg_renumber.at(73), 44);
    EXPECT_EQ(after_global.post_state.sideband.reg_renumber.at(74), 50);

    const absl::StatusOr<RtlControlFlowGraph> lifted_s1 = InvertGlobalAlloc(greg, o2_sched1);
    ASSERT_TRUE(lifted_s1.ok()) << lifted_s1.status();
    GlobalAllocReplayReport rep;
    const absl::StatusOr<RtlControlFlowGraph> lifted_s1_rep =
        InvertGlobalAlloc(greg, o2_sched1, &rep);
    ASSERT_TRUE(lifted_s1_rep.ok()) << lifted_s1_rep.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    EXPECT_EQ(lifted_s1->sideband.reg_n_refs, lifted_s1_rep->sideband.reg_n_refs);
    EXPECT_EQ(lifted_s1->sideband.reg_live_length, lifted_s1_rep->sideband.reg_live_length);
    EXPECT_LT(lifted_s1->sideband.reg_live_length.at(74),
              lifted_no_s1->sideband.reg_live_length.at(74));
    ctx->BeginFunction("verify_zero_free_lowest_use_sched1_exact");
    hooks->ApplyCompilationProfile(o2_sched1);
    regclass_init();
    const SubfunctionBoundarySnapshot after_sched1 =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kScheduleBlockSched1, *lifted_s1, {},
                                          o2_sched1.optimize_level, o2_sched1.c_flags);
    const SubfunctionBoundarySnapshot after_sched1_global =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kGlobalAlloc, after_sched1.post_state, {},
                                          o2_sched1.optimize_level, o2_sched1.c_flags);
    EXPECT_EQ(after_sched1_global.post_state.sideband.reg_renumber.at(73), 44);
    EXPECT_EQ(after_sched1_global.post_state.sideband.reg_renumber.at(74), 50);
  }

  // Negative (`lo_idx == 2 >= max_spill_hard_regs[0] == 2`, `$f2` sits strictly
  // below `$f12`): fallback is skipped, `r74` retains exact `sched_reg_live_length`,
  // and `kScheduleBlockSched1 -> kGlobalAlloc` reproduces `{73 -> 44, 74 -> 50}`.
  {
    const RtlControlFlowGraph greg = build_zero_free_strict_fp_cfg(
        /*bump_lowest_use=*/false, /*two_spilled_df_in_one_insn=*/false);
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(greg, o2_sched1);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    ctx->BeginFunction("verify_zero_free_non_lowest_neg");
    hooks->ApplyCompilationProfile(o2_sched1);
    regclass_init();
    const SubfunctionBoundarySnapshot after_sched1 =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kScheduleBlockSched1, *lifted, {},
                                          o2_sched1.optimize_level, o2_sched1.c_flags);
    EXPECT_EQ(lifted->sideband.reg_live_length.at(74),
              after_sched1.post_state.sideband.reg_live_length.at(74));
    RtlControlFlowGraph pre_global = after_sched1.post_state;
    pre_global.sideband.reg_renumber = lifted->sideband.reg_renumber;
    const SubfunctionBoundarySnapshot after_global = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, pre_global, {}, o2_sched1.optimize_level, o2_sched1.c_flags);
    EXPECT_EQ(after_global.post_state.sideband.reg_renumber.at(73), 44);
    EXPECT_EQ(after_global.post_state.sideband.reg_renumber.at(74), 50);
  }

  // Positive 2 (2 spilled `DF` pseudos `r95` + `r96` in a single insn raise
  // `max_spill_hard_regs[0]` from `2` to `4`):
  // - Under `-O2 -fno-schedule-insns`, scaling `r74` preserves `uses[50] >= uses[44]`.
  // - Under `-O2` (`runs_sched1`), `reg_live_length[74]` stays strictly locked
  //   (identical with or without `report_out`) and survives real GCC
  //   `kScheduleBlockSched1 -> kGlobalAlloc` with `{73 -> 44, 74 -> 50}`.
  {
    const RtlControlFlowGraph greg = build_zero_free_strict_fp_cfg(
        /*bump_lowest_use=*/false, /*two_spilled_df_in_one_insn=*/true);
    const absl::StatusOr<RtlControlFlowGraph> lifted_no_s1 = InvertGlobalAlloc(greg, o2_no_sched1);
    ASSERT_TRUE(lifted_no_s1.ok()) << lifted_no_s1.status();
    EXPECT_GE(lifted_no_s1->sideband.reg_n_refs.at(74), lifted_no_s1->sideband.reg_n_refs.at(73));
    ctx->BeginFunction("verify_zero_free_two_spilled_df_prop");
    hooks->ApplyCompilationProfile(o2_no_sched1);
    regclass_init();
    const SubfunctionBoundarySnapshot after_global =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kGlobalAlloc, *lifted_no_s1, {},
                                          o2_no_sched1.optimize_level, o2_no_sched1.c_flags);
    EXPECT_EQ(after_global.post_state.sideband.reg_renumber.at(73), 44);
    EXPECT_EQ(after_global.post_state.sideband.reg_renumber.at(74), 50);

    const absl::StatusOr<RtlControlFlowGraph> lifted_s1 = InvertGlobalAlloc(greg, o2_sched1);
    ASSERT_TRUE(lifted_s1.ok()) << lifted_s1.status();
    GlobalAllocReplayReport rep;
    const absl::StatusOr<RtlControlFlowGraph> lifted_s1_rep =
        InvertGlobalAlloc(greg, o2_sched1, &rep);
    ASSERT_TRUE(lifted_s1_rep.ok()) << lifted_s1_rep.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    EXPECT_EQ(lifted_s1->sideband.reg_n_refs, lifted_s1_rep->sideband.reg_n_refs);
    EXPECT_EQ(lifted_s1->sideband.reg_live_length, lifted_s1_rep->sideband.reg_live_length);
    EXPECT_LT(lifted_s1->sideband.reg_live_length.at(74),
              lifted_no_s1->sideband.reg_live_length.at(74));
    ctx->BeginFunction("verify_zero_free_two_spilled_df_sched1_exact");
    hooks->ApplyCompilationProfile(o2_sched1);
    regclass_init();
    const SubfunctionBoundarySnapshot after_sched1 =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kScheduleBlockSched1, *lifted_s1, {},
                                          o2_sched1.optimize_level, o2_sched1.c_flags);
    const SubfunctionBoundarySnapshot after_sched1_global =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kGlobalAlloc, after_sched1.post_state, {},
                                          o2_sched1.optimize_level, o2_sched1.c_flags);
    EXPECT_EQ(after_sched1_global.post_state.sideband.reg_renumber.at(73), 44);
    EXPECT_EQ(after_sched1_global.post_state.sideband.reg_renumber.at(74), 50);
  }
}

TEST_F(InvertGlobalAllocTest, EvictionAvoidsPreferencePoisoning) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};

  // Construct a single-block high-pressure GPR CFG with two spilled long-lived
  // pseudos (`r73` unpaired, `r74` `set_preference`-paired with allocated
  // `r75 -> 2`) plus an allocated global evictor `r90 -> 18` so eviction must
  // choose `r73` rather than `r74` on `18` to avoid preference poisoning.
  auto build_cfg = [](bool pair_r74_with_r75) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 30, 31};
    RtlBasicBlock bb0;
    bb0.id = 0;
    // Occupy callee-saved `16..23` except `18` and caller-saved `2, 7..15, 24..25`
    // via live globals so `r90 -> 18` must evict a local resident on `18`.
    bb0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    bb0.AddPatternOnly("(set (reg:SI 73) (mem:SI (reg:SI 72)))");  // spilled, clean
    bb0.AddPatternOnly("(set (reg:SI 75) (mem:SI (plus:SI (reg:SI 72) (const_int 4))))");
    if (pair_r74_with_r75) {
      // `r74 = plus(r75, 12)` makes `r74` a `set_preference` partner of `r75 -> 4`.
      bb0.AddPatternOnly(
          "(set (reg:SI 74) (plus:SI (reg:SI 75) (const_int 12))) "
          "(expr_list:REG_DEAD (reg:SI 75) (nil))");
    } else {
      bb0.AddPatternOnly("(set (reg:SI 74) (mem:SI (plus:SI (reg:SI 72) (const_int 8))))");
      bb0.AddPatternOnly(
          "(set (mem:SI (symbol_ref:SI (\"g_sink\"))) (reg:SI 75)) "
          "(expr_list:REG_DEAD (reg:SI 75) (nil))");
    }
    const std::vector<int> pinned_hrs = {16, 17, 19, 20, 21, 22};
    int next_p = 80;
    for (size_t i = 0; i < pinned_hrs.size(); ++i) {
      bb0.AddPatternOnly("(set (reg:SI " + std::to_string(next_p + static_cast<int>(i)) +
                         ") (mem:SI (symbol_ref:SI (\"g_p" + std::to_string(i) + "\"))))");
    }
    bb0.AddPatternOnly("(set (reg:SI 90) (mem:SI (symbol_ref:SI (\"g_evict\"))))");
    bb0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ExtFn\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    for (size_t i = 0; i < pinned_hrs.size(); ++i) {
      const std::string p_str = std::to_string(next_p + static_cast<int>(i));
      bb0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_o" + std::to_string(i) +
                         "\"))) (reg:SI " + p_str + ")) (expr_list:REG_DEAD (reg:SI " + p_str +
                         ") (nil))");
    }
    bb0.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_oe\"))) (reg:SI 90)) "
        "(expr_list:REG_DEAD (reg:SI 90) (nil))");
    bb0.AddPatternOnly(
        "(set (reg:SI 91) (plus:SI (reg:SI 73) (reg:SI 74))) "
        "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 74) (nil)))");
    bb0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 91) (reg:SI 72))) "
        "(expr_list:REG_DEAD (reg:SI 91) (expr_list:REG_DEAD (reg:SI 72) (nil)))");
    bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(bb0));
    cfg.sideband.max_regno = 92;
    cfg.sideband.reg_renumber[72] = 23;
    cfg.sideband.reg_renumber[75] = 2;
    cfg.sideband.reg_renumber[90] = 18;
    cfg.sideband.reg_renumber[91] = 2;
    for (size_t i = 0; i < pinned_hrs.size(); ++i) {
      cfg.sideband.reg_renumber[next_p + static_cast<int>(i)] = pinned_hrs[i];
    }
    return cfg;
  };

  for (bool pair_r74_with_r75 : {true, false}) {
    const RtlControlFlowGraph greg = build_cfg(pair_r74_with_r75);
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(greg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    if (pair_r74_with_r75) {
      // Positive: `r74` (preference partner of `r75 -> 2`) must NOT be placed
      // on `18` so `r75` keeps `2` instead of being poisoned to `18`.
      const auto it74 = lifted->sideband.reg_renumber.find(74);
      EXPECT_TRUE(it74 == lifted->sideband.reg_renumber.end() || it74->second != 18)
          << "r74 poisoned r75 -> 2";
    }
    ctx->BeginFunction(pair_r74_with_r75 ? "evict_no_poison_pos" : "evict_no_poison_neg");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot after_global = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *lifted, {}, o2_prof.optimize_level, o2_prof.c_flags);
    EXPECT_EQ(after_global.post_state.sideband.reg_renumber.at(75), 2);
    EXPECT_EQ(after_global.post_state.sideband.reg_renumber.at(90), 18);
  }
}

TEST_F(InvertGlobalAllocTest, PiggybackSpilledOnEvictedRegs) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};

  // 4-block CFG (`B0 -> B1 -> B2 -> B3`):
  // - Phase 1 (`B0 -> B1 -> B2`): multi-block `r80..r85` pin `{16, 17, 19..22}`,
  //   `r90` (`target = 23`) crosses `Call 1` (`B0 -> B1`), and `r98`
  //   (`target = 18`) crosses `Call 1b` (`B1 -> B2`) after `r90` dies;
  //   single-block spilled `r73` spans both calls in `B1`. Because `18`
  //   precedes `23` in `REG_ALLOC_ORDER`, `r90` steals `18` until `r98 -> 18`
  //   evicts `r73` on `18` (`evicted_hrs = {18}`).
  // - Phase 2 (`B2 -> B3`, disjoint from `r73` and `r98`): multi-block `r96`
  //   (`target = 2`) dies at the start of `B3`, followed by single-block spilled
  //   `r95` (`target = -1`, crossing 0 calls) which escapes onto targeted `2`
  //   (`$v0`) where no evictor conflicts with `r95`.
  // Positive (`poison_r95 = false`): `TryPiggybackSpilledOnEvictedRegs`
  // piggybacks `r95` onto already-evicted `18` (`global.c:388, 1141-1150`) so
  // live GCC `global_alloc` evicts `r95` to `-1` alongside `r73`.
  // Negative (`poison_r95 = true`): `r95` is `set_preference`-paired with
  // `r96 -> 2`, so piggybacking onto `18` is skipped to avoid poisoning `r96`.
  auto build_cfg = [](bool poison_r95) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 30, 31};
    cfg.sideband.basic_block_live_at_start[1] = {29, 30, 31, 80, 81, 82, 83, 84, 85, 90};
    cfg.sideband.basic_block_live_at_start[2] = {29, 30, 31, 80, 81, 82, 83, 84, 85, 86, 98};
    cfg.sideband.basic_block_live_at_start[3] = {29, 30, 31, 80, 81, 82, 83, 84, 85, 96};
    const std::vector<int> pinned_hrs = {16, 17, 19, 20, 21, 22};

    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.successors = {1};
    for (size_t i = 0; i < pinned_hrs.size(); ++i) {
      bb0.AddPatternOnly("(set (reg:SI " + std::to_string(80 + static_cast<int>(i)) +
                         ") (mem:SI (symbol_ref:SI (\"g_pin" + std::to_string(i) + "\"))))");
    }
    bb0.AddPatternOnly("(set (reg:SI 90) (mem:SI (symbol_ref:SI (\"g_e0\"))))");
    bb0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock bb1;
    bb1.id = 1;
    bb1.has_label = true;
    bb1.predecessors = {0};
    bb1.successors = {2};
    bb1.AddPatternOnly("(set (reg:SI 73) (mem:SI (symbol_ref:SI (\"g_s1\"))))");
    bb1.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ExtFn1\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    bb1.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_o0\"))) (reg:SI 90)) "
        "(expr_list:REG_DEAD (reg:SI 90) (nil))");
    // Pin `23` across `Call 1b` via `r86 -> 23` so ALL callee-saved regs other
    // than `18` are busy across `r98`, forcing `r98 -> 18` to evict `r73` on `18`.
    bb1.AddPatternOnly("(set (reg:SI 86) (mem:SI (symbol_ref:SI (\"g_pin6\"))))");
    bb1.AddPatternOnly("(set (reg:SI 98) (mem:SI (symbol_ref:SI (\"g_e1\"))))");
    bb1.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ExtFn1b\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    bb1.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_os1\"))) (reg:SI 73)) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    bb1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock bb2;
    bb2.id = 2;
    bb2.has_label = true;
    bb2.predecessors = {1};
    bb2.successors = {3};
    bb2.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_po6\"))) (reg:SI 86)) "
        "(expr_list:REG_DEAD (reg:SI 86) (nil))");
    bb2.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_o1\"))) (reg:SI 98)) "
        "(expr_list:REG_DEAD (reg:SI 98) (nil))");
    bb2.AddPatternOnly("(set (reg:SI 96) (mem:SI (symbol_ref:SI (\"g_pref\"))))");
    bb2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock bb3;
    bb3.id = 3;
    bb3.has_label = true;
    bb3.predecessors = {2};
    if (poison_r95) {
      bb3.AddPatternOnly(
          "(set (reg:SI 95) (plus:SI (reg:SI 96) (const_int 5))) "
          "(expr_list:REG_DEAD (reg:SI 96) (nil))");
    } else {
      bb3.AddPatternOnly(
          "(set (mem:SI (symbol_ref:SI (\"g_opref\"))) (reg:SI 96)) "
          "(expr_list:REG_DEAD (reg:SI 96) (nil))");
      bb3.AddPatternOnly("(set (reg:SI 95) (mem:SI (symbol_ref:SI (\"g_s2\"))))");
    }
    bb3.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_os2\"))) (reg:SI 95)) "
        "(expr_list:REG_DEAD (reg:SI 95) (nil))");
    for (size_t i = 0; i < pinned_hrs.size(); ++i) {
      const std::string p_str = std::to_string(80 + static_cast<int>(i));
      bb3.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_po" + std::to_string(i) +
                         "\"))) (reg:SI " + p_str + ")) (expr_list:REG_DEAD (reg:SI " + p_str +
                         ") (nil))");
    }
    bb3.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    bb3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    bb3.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks.push_back(std::move(bb0));
    cfg.rpo_blocks.push_back(std::move(bb1));
    cfg.rpo_blocks.push_back(std::move(bb2));
    cfg.rpo_blocks.push_back(std::move(bb3));
    cfg.sideband.max_regno = 99;
    cfg.sideband.reg_renumber[86] = 23;
    cfg.sideband.reg_renumber[90] = 23;
    cfg.sideband.reg_renumber[96] = 2;
    cfg.sideband.reg_renumber[98] = 18;
    for (size_t i = 0; i < pinned_hrs.size(); ++i) {
      cfg.sideband.reg_renumber[80 + static_cast<int>(i)] = pinned_hrs[i];
    }
    return cfg;
  };

  for (bool poison_r95 : {false, true}) {
    const RtlControlFlowGraph greg = build_cfg(poison_r95);
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(greg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const auto it95 = lifted->sideband.reg_renumber.find(95);
    std::string ren_dbg;
    for (const auto& [k, v] : lifted->sideband.reg_renumber) {
      ren_dbg += " " + std::to_string(k) + "->" + std::to_string(v);
    }
    if (!poison_r95) {
      // Positive: `r95` piggybacked onto already-evicted `18`.
      ASSERT_NE(it95, lifted->sideband.reg_renumber.end()) << "renumber:" << ren_dbg;
      EXPECT_EQ(it95->second, 18) << "renumber:" << ren_dbg;
    } else {
      // Negative: `r95` skipped piggybacking onto `18` to avoid poisoning `r96 -> 2`.
      EXPECT_TRUE(it95 == lifted->sideband.reg_renumber.end() || it95->second != 18)
          << "r95 poisoned r96 -> 2; renumber:" << ren_dbg;
    }
    ctx->BeginFunction(poison_r95 ? "piggyback_evicted_neg" : "piggyback_evicted_pos");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot after_global = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *lifted, {}, o2_prof.optimize_level, o2_prof.c_flags);
    EXPECT_EQ(after_global.post_state.sideband.reg_renumber.at(90), 23);
    EXPECT_EQ(after_global.post_state.sideband.reg_renumber.at(96), 2);
    EXPECT_EQ(after_global.post_state.sideband.reg_renumber.at(98), 18);
    if (!poison_r95) {
      const auto post95 = after_global.post_state.sideband.reg_renumber.find(95);
      EXPECT_TRUE(post95 == after_global.post_state.sideband.reg_renumber.end() ||
                  post95->second < 0)
          << "r95 was not evicted to -1";
    }
  }
}

TEST_F(InvertGlobalAllocTest, PiggybackSpilledEscapingOntoUntargetedHardReg) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};

  // Mirrors `global.c:388, 1141-1150`: same evicted-`18` setup as
  // `PiggybackSpilledOnEvictedRegs`, except `r95` (`target = -1`) escapes onto
  // `$v1` (`3`), which is neither in `target_reg_renumber` nor in
  // `eliminable_regset`, while `r96` targets `$v0` (`2`).
  // Positive (`poison_r95 = false`): `r95` piggybacks onto already-evicted `18`
  // so live GCC `kGlobalAlloc` evicts `r95` to `-1`.
  // Negative (`poison_r95 = true`): `r95` is `set_preference`-paired with
  // `r96 -> 2`, so piggybacking onto `18` is skipped to protect `r96 -> 2`.
  auto build_cfg = [](bool poison_r95) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 30, 31};
    cfg.sideband.basic_block_live_at_start[1] = {29, 30, 31, 80, 81, 82, 83, 84, 85, 90};
    cfg.sideband.basic_block_live_at_start[2] = {29, 30, 31, 80, 81, 82, 83, 84, 85, 86, 98};
    cfg.sideband.basic_block_live_at_start[3] = {29, 30, 31, 80, 81, 82, 83, 84, 85, 96};
    const std::vector<int> pinned_hrs = {16, 17, 19, 20, 21, 22};

    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.successors = {1};
    for (size_t i = 0; i < pinned_hrs.size(); ++i) {
      bb0.AddPatternOnly("(set (reg:SI " + std::to_string(80 + static_cast<int>(i)) +
                         ") (mem:SI (symbol_ref:SI (\"g_upin" + std::to_string(i) + "\"))))");
    }
    bb0.AddPatternOnly("(set (reg:SI 90) (mem:SI (symbol_ref:SI (\"g_ue0\"))))");
    bb0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock bb1;
    bb1.id = 1;
    bb1.has_label = true;
    bb1.predecessors = {0};
    bb1.successors = {2};
    bb1.AddPatternOnly("(set (reg:SI 73) (mem:SI (symbol_ref:SI (\"g_us1\"))))");
    bb1.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ExtFn1\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    bb1.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_uo0\"))) (reg:SI 90)) "
        "(expr_list:REG_DEAD (reg:SI 90) (nil))");
    bb1.AddPatternOnly("(set (reg:SI 86) (mem:SI (symbol_ref:SI (\"g_upin6\"))))");
    bb1.AddPatternOnly("(set (reg:SI 98) (mem:SI (symbol_ref:SI (\"g_ue1\"))))");
    bb1.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ExtFn1b\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    bb1.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_uos1\"))) (reg:SI 73)) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    bb1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock bb2;
    bb2.id = 2;
    bb2.has_label = true;
    bb2.predecessors = {1};
    bb2.successors = {3};
    bb2.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_upo6\"))) (reg:SI 86)) "
        "(expr_list:REG_DEAD (reg:SI 86) (nil))");
    bb2.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_uo1\"))) (reg:SI 98)) "
        "(expr_list:REG_DEAD (reg:SI 98) (nil))");
    bb2.AddPatternOnly("(set (reg:SI 96) (mem:SI (symbol_ref:SI (\"g_upref\"))))");
    bb2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock bb3;
    bb3.id = 3;
    bb3.has_label = true;
    bb3.predecessors = {2};
    if (poison_r95) {
      bb3.AddPatternOnly(
          "(set (reg:SI 95) (plus:SI (reg:SI 96) (const_int 5))) "
          "(expr_list:REG_DEAD (reg:SI 96) (nil))");
      bb3.AddPatternOnly(
          "(set (mem:SI (symbol_ref:SI (\"g_uos2\"))) (reg:SI 95)) "
          "(expr_list:REG_DEAD (reg:SI 95) (nil))");
      bb3.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    } else {
      bb3.AddPatternOnly(
          "(set (mem:SI (symbol_ref:SI (\"g_uopref\"))) (reg:SI 96)) "
          "(expr_list:REG_DEAD (reg:SI 96) (nil))");
      // Hold `$v0` (`2`) live across `r95` so unallocated `r95` escapes onto
      // untargeted `$v1` (`3`) rather than any `target_reg_renumber` register.
      bb3.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
      bb3.AddPatternOnly("(set (reg:SI 95) (mem:SI (symbol_ref:SI (\"g_us2\"))))");
      bb3.AddPatternOnly(
          "(set (mem:SI (symbol_ref:SI (\"g_uos2\"))) (reg:SI 95)) "
          "(expr_list:REG_DEAD (reg:SI 95) (nil))");
    }
    for (size_t i = 0; i < pinned_hrs.size(); ++i) {
      const std::string p_str = std::to_string(80 + static_cast<int>(i));
      bb3.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_upo" + std::to_string(i) +
                         "\"))) (reg:SI " + p_str + ")) (expr_list:REG_DEAD (reg:SI " + p_str +
                         ") (nil))");
    }
    bb3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    bb3.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks.push_back(std::move(bb0));
    cfg.rpo_blocks.push_back(std::move(bb1));
    cfg.rpo_blocks.push_back(std::move(bb2));
    cfg.rpo_blocks.push_back(std::move(bb3));
    cfg.sideband.max_regno = 99;
    cfg.sideband.reg_renumber[86] = 23;
    cfg.sideband.reg_renumber[90] = 23;
    cfg.sideband.reg_renumber[96] = 2;
    cfg.sideband.reg_renumber[98] = 18;
    for (size_t i = 0; i < pinned_hrs.size(); ++i) {
      cfg.sideband.reg_renumber[80 + static_cast<int>(i)] = pinned_hrs[i];
    }
    return cfg;
  };

  for (bool poison_r95 : {false, true}) {
    const RtlControlFlowGraph greg = build_cfg(poison_r95);
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(greg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const auto it95 = lifted->sideband.reg_renumber.find(95);
    if (!poison_r95) {
      ASSERT_NE(it95, lifted->sideband.reg_renumber.end());
      EXPECT_EQ(it95->second, 18);
    } else {
      EXPECT_TRUE(it95 == lifted->sideband.reg_renumber.end() || it95->second != 18);
    }
    ctx->BeginFunction(poison_r95 ? "piggyback_untargeted_neg" : "piggyback_untargeted_pos");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot after_global = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *lifted, {}, o2_prof.optimize_level, o2_prof.c_flags);
    EXPECT_EQ(after_global.post_state.sideband.reg_renumber.at(90), 23);
    EXPECT_EQ(after_global.post_state.sideband.reg_renumber.at(96), 2);
    EXPECT_EQ(after_global.post_state.sideband.reg_renumber.at(98), 18);
    if (!poison_r95) {
      const auto post95 = after_global.post_state.sideband.reg_renumber.find(95);
      EXPECT_TRUE(post95 == after_global.post_state.sideband.reg_renumber.end() ||
                  post95->second < 0)
          << "r95 escaped onto untargeted hard reg instead of spilling";
    }
  }
}

TEST_F(InvertGlobalAllocTest, RebalancesEvictedLocalResidentsAcrossEvictedHardRegs) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};

  // Mirrors `global.c:388, 614-775, 1102-1183`: a 2-block CFG (`B0 -> B1`)
  // where `r81 -> 7` and `r83 -> r83_target` (`8` vs `3`) cross `B0 -> B1`
  // (forcing them to be global allocnos), while `B1` contains two evicted hard
  // registers (`3` and `23`, evicted by `r161 -> 3` and `r155 -> 23` across two
  // saturated GPR cliques with spilled `r199, r200`) and two candidate evicted
  // residents: long-lived `r73` (spanning `r81, r83` and both cliques) and
  // shorter `r93` (born after `r83` dies).
  // Positive (`r83_target = 8`): greedy descending eviction places longer `r73`
  // on `23` and `r93` on `3`, leaving `r83` unblocked on `3`; rebalancing swaps
  // `r73` onto `3` and `r93` onto `23` so live GCC `kGlobalAlloc` matches every
  // target (`r81 -> 7, r83 -> 8, r155 -> 23, r161 -> 3` and all spilled `-1`).
  // Negative (`r83_target = 3`): when `r83` targets `3`, `r73` must NOT be
  // placed on `3`, and live GCC `kGlobalAlloc` assigns `r83 -> 3`.
  auto build_cfg = [](int r83_target) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 30, 31};
    cfg.sideband.basic_block_live_at_start[1] = {4, 5, 6, 29, 30, 31, 72, 81, 83};

    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.successors = {1};
    bb0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    bb0.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 72) (const_int 1)))");
    bb0.AddPatternOnly("(set (reg:SI 5 a1) (plus:SI (reg:SI 72) (const_int 2)))");
    bb0.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 72) (const_int 3)))");
    bb0.AddPatternOnly("(set (reg:SI 81) (mem:SI (plus:SI (reg:SI 72) (const_int 12))))");
    bb0.AddPatternOnly("(set (reg:SI 83) (mem:SI (plus:SI (reg:SI 72) (const_int 16))))");
    bb0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock bb1;
    bb1.id = 1;
    bb1.has_label = true;
    bb1.predecessors = {0};
    // Single-block (`local-alloc.c:470-478`) long-lived `r73` born at start of `B1`
    // before `r81`/`r83` die, spanning `r81`, `r83`, and both cliques.
    bb1.AddPatternOnly("(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 72) (const_int 20))))");
    bb1.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_o81\"))) (reg:SI 81)) "
        "(expr_list:REG_DEAD (reg:SI 81) (nil))");
    bb1.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_o83\"))) (reg:SI 83)) "
        "(expr_list:REG_DEAD (reg:SI 83) (nil))");
    // Shorter spilled `r93` starts AFTER `r83` dies, overlapping only the cliques.
    bb1.AddPatternOnly("(set (reg:SI 93) (mem:SI (plus:SI (reg:SI 72) (const_int 36))))");

    const std::vector<int> clique_hrs = {7,  8,  9,  10, 11, 12, 13, 14, 15,
                                         16, 17, 18, 19, 20, 21, 22, 24, 25};
    for (size_t i = 0; i < clique_hrs.size(); ++i) {
      bb1.AddPatternOnly("(set (reg:SI " + std::to_string(100 + static_cast<int>(i)) +
                         ") (mem:SI (symbol_ref:SI (\"g_c1_" + std::to_string(i) + "\"))))");
    }
    bb1.AddPatternOnly("(set (reg:SI 155) (mem:SI (symbol_ref:SI (\"g_e23\"))))");
    bb1.AddPatternOnly("(set (reg:SI 161) (mem:SI (symbol_ref:SI (\"g_e3\"))))");
    for (size_t i = 0; i < clique_hrs.size(); ++i) {
      const std::string p = std::to_string(100 + static_cast<int>(i));
      bb1.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_oc1_" + std::to_string(i) +
                         "\"))) (reg:SI " + p + ")) (expr_list:REG_DEAD (reg:SI " + p + ") (nil))");
    }
    bb1.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_oe23\"))) (reg:SI 155)) "
        "(expr_list:REG_DEAD (reg:SI 155) (nil))");
    bb1.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_oe3\"))) (reg:SI 161)) "
        "(expr_list:REG_DEAD (reg:SI 161) (nil))");

    for (size_t i = 0; i < clique_hrs.size(); ++i) {
      bb1.AddPatternOnly("(set (reg:SI " + std::to_string(120 + static_cast<int>(i)) +
                         ") (mem:SI (symbol_ref:SI (\"g_c2_" + std::to_string(i) + "\"))))");
    }
    bb1.AddPatternOnly("(set (reg:SI 199) (mem:SI (symbol_ref:SI (\"g_sp1\"))))");
    bb1.AddPatternOnly("(set (reg:SI 200) (mem:SI (symbol_ref:SI (\"g_sp2\"))))");
    for (size_t i = 0; i < clique_hrs.size(); ++i) {
      const std::string p = std::to_string(120 + static_cast<int>(i));
      bb1.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_oc2_" + std::to_string(i) +
                         "\"))) (reg:SI " + p + ")) (expr_list:REG_DEAD (reg:SI " + p + ") (nil))");
    }
    bb1.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_osp1\"))) (reg:SI 199)) "
        "(expr_list:REG_DEAD (reg:SI 199) (nil))");
    bb1.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_osp2\"))) (reg:SI 200)) "
        "(expr_list:REG_DEAD (reg:SI 200) (nil))");

    bb1.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_o73\"))) (reg:SI 73)) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    bb1.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_o93\"))) (reg:SI 93)) "
        "(expr_list:REG_DEAD (reg:SI 93) (nil))");
    bb1.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_o72\"))) (reg:SI 72)) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    bb1.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    bb1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    bb1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    bb1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks.push_back(std::move(bb0));
    cfg.rpo_blocks.push_back(std::move(bb1));
    cfg.sideband.max_regno = 201;
    cfg.sideband.reg_renumber[72] = 2;
    cfg.sideband.reg_renumber[81] = 7;
    cfg.sideband.reg_renumber[83] = r83_target;
    cfg.sideband.reg_renumber[155] = 23;
    cfg.sideband.reg_renumber[161] = 3;
    for (size_t i = 0; i < clique_hrs.size(); ++i) {
      cfg.sideband.reg_renumber[100 + static_cast<int>(i)] = clique_hrs[i];
      cfg.sideband.reg_renumber[120 + static_cast<int>(i)] = clique_hrs[i];
    }
    return cfg;
  };

  for (int r83_target : {8, 3}) {
    const RtlControlFlowGraph greg = build_cfg(r83_target);
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(greg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    if (r83_target == 8) {
      // Positive: `r73` must reside on `3` so it blocks `3` for `r83 -> 8`.
      ASSERT_TRUE(lifted->sideband.reg_renumber.contains(73));
      EXPECT_EQ(lifted->sideband.reg_renumber.at(73), 3);
    } else {
      // Negative: `r73` must NOT block `3` when `r83` targets `3`.
      const auto it73 = lifted->sideband.reg_renumber.find(73);
      EXPECT_TRUE(it73 == lifted->sideband.reg_renumber.end() || it73->second != 3);
    }
    ctx->BeginFunction(r83_target == 8 ? "rebalance_evicted_pos" : "rebalance_evicted_neg");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot after_global = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *lifted, {}, o2_prof.optimize_level, o2_prof.c_flags);
    EXPECT_EQ(after_global.post_state.sideband.reg_renumber.at(81), 7);
    EXPECT_EQ(after_global.post_state.sideband.reg_renumber.at(83), r83_target);
    EXPECT_EQ(after_global.post_state.sideband.reg_renumber.at(155), 23);
    EXPECT_EQ(after_global.post_state.sideband.reg_renumber.at(161), 3);
    for (int sp : {73, 93, 199, 200}) {
      const auto it = after_global.post_state.sideband.reg_renumber.find(sp);
      EXPECT_TRUE(it == after_global.post_state.sideband.reg_renumber.end() || it->second < 0)
          << "spilled pseudo r" << sp << " unexpectedly allocated";
    }
  }
}

TEST_F(InvertGlobalAllocTest, LargeMultiMismatchAllocnoGraphPreservesBudgetForTieredSeedClimb) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};

  // Mirrors `global.c:308-326, 353-355, 546, 562-571, 586-608`: 3-block CFG
  // (`B0 -> B1 -> B2`) with 46 cross-block global allocnos (`> 32` active
  // allocnos, > 4 initial mismatches) in two cliques (`r80..r102` live across
  // `B0 -> B1`, `r103..r125` live across `B1 -> B2`). Each clique saturates all
  // 21 general GPRs in GCC's `find_reg` Pass-0/Pass-1 order (`2, 3, 7..15, 24,
  // 25` call-used first, then `16..23` callee-saved) plus `$fp = 30` when
  // `!frame_pointer_needed`, leaving 1 spilled pseudo (`-1`).
  // Positive (`fp_needed = false`): targets invert allocno order so the last
  // pseudo in each clique targets `$fp = 30` while index 0 spills to `-1`,
  // verifying `SearchBestGlobalAllocOrder` preserves budget to climb to exact
  // 0-mismatch convergence under live GCC.
  // Negative (`fp_needed = true`): `$fp = 30` is blocked by
  // `no_global_alloc_regs` (`global.c:308-326`), so live GCC leaves `30`
  // unassigned and reproduces all 46 targets.
  auto build_y_prime = [](bool fp_needed) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.sideband.frame_pointer_needed = fp_needed;
    constexpr int kCliqueSize = 23;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 30, 31};
    cfg.sideband.basic_block_live_at_start[1] = {4, 5, 6, 29, 30, 31};
    cfg.sideband.basic_block_live_at_start[2] = {4, 5, 6, 29, 30, 31};
    for (int i = 0; i < kCliqueSize; ++i) {
      cfg.sideband.basic_block_live_at_start[1].insert(80 + i);
      cfg.sideband.basic_block_live_at_start[2].insert(80 + kCliqueSize + i);
    }

    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.successors = {1};
    for (int i = 0; i < kCliqueSize; ++i) {
      bb0.AddPatternOnly("(set (reg:SI " + std::to_string(80 + i) +
                         ") (mem:SI (symbol_ref:SI (\"g_lg0_" + std::to_string(i) + "\"))))");
    }
    bb0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock bb1;
    bb1.id = 1;
    bb1.has_label = true;
    bb1.predecessors = {0};
    bb1.successors = {2};
    for (int i = 0; i < kCliqueSize; ++i) {
      const std::string p = std::to_string(80 + i);
      bb1.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_lgo0_" + std::to_string(i) +
                         "\"))) (reg:SI " + p + ")) (expr_list:REG_DEAD (reg:SI " + p + ") (nil))");
    }
    for (int i = 0; i < kCliqueSize; ++i) {
      bb1.AddPatternOnly("(set (reg:SI " + std::to_string(80 + kCliqueSize + i) +
                         ") (mem:SI (symbol_ref:SI (\"g_lg1_" + std::to_string(i) + "\"))))");
    }
    bb1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock bb2;
    bb2.id = 2;
    bb2.has_label = true;
    bb2.predecessors = {1};
    for (int i = 0; i < kCliqueSize; ++i) {
      const std::string p = std::to_string(80 + kCliqueSize + i);
      bb2.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_lgo1_" + std::to_string(i) +
                         "\"))) (reg:SI " + p + ")) (expr_list:REG_DEAD (reg:SI " + p + ") (nil))");
    }
    // Consume `$a0..$a2` (`4, 5, 6`) in `bb2` so liveness keeps `{4, 5, 6}`
    // occupied across both cliques.
    bb2.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    bb2.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    bb2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    bb2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks.push_back(std::move(bb0));
    cfg.rpo_blocks.push_back(std::move(bb1));
    cfg.rpo_blocks.push_back(std::move(bb2));
    cfg.sideband.max_regno = 80 + 2 * kCliqueSize;

    // Assign strictly ascending `reg_n_refs` (reversed vs allocno order) so
    // live GCC `global_alloc` allocates higher-numbered pseudos first (putting
    // `$fp = 30` on `r81` / `r104` and spilling `r80` / `r103` when
    // `!fp_needed`), creating > 40 initial mismatches against default liveness.
    for (int clique = 0; clique < 2; ++clique) {
      const int base_p = 80 + clique * kCliqueSize;
      for (int i = 0; i < kCliqueSize; ++i) {
        const int p = base_p + i;
        cfg.sideband.reg_n_refs[p] = 2 + i * 2;
        cfg.sideband.reg_n_sets[p] = 1;
        cfg.sideband.reg_n_deaths[p] = 1;
        cfg.sideband.reg_live_length[p] = 25;
        cfg.sideband.reg_n_calls_crossed[p] = 0;
      }
    }
    return cfg;
  };

  for (bool fp_needed : {false, true}) {
    const RtlControlFlowGraph y_prime = build_y_prime(fp_needed);
    ctx->BeginFunction(fp_needed ? "large_tiered_climb_fwd_fp_needed"
                                 : "large_tiered_climb_fwd_fp_alloc");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot fwd = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, y_prime, {}, o2_prof.optimize_level, o2_prof.c_flags);
    const RtlControlFlowGraph& greg = fwd.post_state;
    if (!fp_needed) {
      // Sanity check: `$fp = 30` was actually allocated in the positive case.
      bool any_fp = false;
      for (const auto& [p, hr] : greg.sideband.reg_renumber) {
        if (p >= 80 && hr == 30) {
          any_fp = true;
        }
      }
      ASSERT_TRUE(any_fp) << "expected live GCC to allocate $fp (30) when !fp_needed";
    }

    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(greg, o2_prof);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    ctx->BeginFunction(fp_needed ? "large_tiered_climb_fp_needed_neg"
                                 : "large_tiered_climb_fp_alloc_pos");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot after_global = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *lifted, {}, o2_prof.optimize_level, o2_prof.c_flags);
    for (int p = 80; p < greg.sideband.max_regno; ++p) {
      const auto exp_it = greg.sideband.reg_renumber.find(p);
      const int exp_hr = (exp_it != greg.sideband.reg_renumber.end()) ? exp_it->second : -1;
      const auto got_it = after_global.post_state.sideband.reg_renumber.find(p);
      const int got_hr =
          (got_it != after_global.post_state.sideband.reg_renumber.end()) ? got_it->second : -1;
      EXPECT_EQ(got_hr, exp_hr) << "fp_needed=" << fp_needed << " pseudo r" << p;
      if (fp_needed) {
        EXPECT_NE(got_hr, 30) << "pseudo r" << p << " illegally allocated to $fp";
      }
    }
  }
}

TEST_F(InvertGlobalAllocTest, Pass0TieredSeedPrioritizesBaseUsedRegsBeforeFreshCalleeSaved) {
  // Mirrors `global.c:353-355, 951-962`: `seed_tiered_pass0_regno` schedules
  // non-call-crossing targets inside `base_regs_used_so_far` (e.g. `$t8/$t9 =
  // 24, 25`) ahead of fresh callee-saved targets (`16..23`) so Pass 0 claims
  // `{24, 25}` before Pass 1 opens callee-saved registers and adds them to
  // `regs_used_so_far`. Positive (`target_t8_t9 = true`): live GCC reproduces
  // exact `{24, 25}` assignments on non-call-crossing pseudos and `{16..23}` on
  // call-crossing pseudos. Negative (`target_t8_t9 = false`): when all pseudos
  // cross a call, call-used `{24, 25}` are forbidden without caller-save
  // profitability and live GCC assigns only callee-saved `{16..23}` (or spills).
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};
  auto build_y_prime = [](bool non_call_crossing_pair) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 30, 31};
    cfg.sideband.basic_block_live_at_start[1] = {4, 5, 6, 7, 29, 30, 31};
    for (int p = 80; p < 100; ++p) cfg.sideband.basic_block_live_at_start[1].insert(p);

    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.successors = {1};
    for (int p = 80; p < (non_call_crossing_pair ? 88 : 90); ++p) {
      bb0.AddPatternOnly("(set (reg:SI " + std::to_string(p) + ") (mem:SI (symbol_ref:SI (\"g_p0_" +
                         std::to_string(p) + "\"))))");
    }
    bb0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ext_fn\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    if (non_call_crossing_pair) {
      bb0.AddPatternOnly("(set (reg:SI 88) (mem:SI (symbol_ref:SI (\"g_p0_88\"))))");
      bb0.AddPatternOnly("(set (reg:SI 89) (mem:SI (symbol_ref:SI (\"g_p0_89\"))))");
    }
    for (int p = 90; p < 100; ++p) {
      bb0.AddPatternOnly("(set (reg:SI " + std::to_string(p) + ") (mem:SI (symbol_ref:SI (\"g_p0_" +
                         std::to_string(p) + "\"))))");
    }
    bb0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock bb1;
    bb1.id = 1;
    bb1.has_label = true;
    bb1.predecessors = {0};
    for (int p = 80; p < 100; ++p) {
      const std::string ps = std::to_string(p);
      bb1.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_p0o_" + ps + "\"))) (reg:SI " + ps +
                         ")) (expr_list:REG_DEAD (reg:SI " + ps + ") (nil))");
    }
    bb1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    bb1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    bb1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 7 a3))) "
        "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
    bb1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    bb1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(bb0), std::move(bb1)};
    cfg.sideband.max_regno = 100;
    for (int i = 0; i < 8; ++i) {
      cfg.sideband.reg_renumber[80 + i] = 16 + i;
      cfg.sideband.reg_n_refs[80 + i] = 2;
      cfg.sideband.reg_n_calls_crossed[80 + i] = 1;
    }
    constexpr int kLowCallUsed[10] = {2, 3, 8, 9, 10, 11, 12, 13, 14, 15};
    for (int i = 0; i < 10; ++i) {
      cfg.sideband.reg_renumber[90 + i] = kLowCallUsed[i];
      cfg.sideband.reg_n_refs[90 + i] = 4;
      cfg.sideband.reg_n_calls_crossed[90 + i] = 0;
    }
    cfg.sideband.reg_renumber[88] = non_call_crossing_pair ? 24 : -1;
    cfg.sideband.reg_renumber[89] = non_call_crossing_pair ? 25 : -1;
    cfg.sideband.reg_n_refs[88] = 2;
    cfg.sideband.reg_n_refs[89] = 2;
    cfg.sideband.reg_n_calls_crossed[88] = non_call_crossing_pair ? 0 : 1;
    cfg.sideband.reg_n_calls_crossed[89] = non_call_crossing_pair ? 0 : 1;
    return cfg;
  };

  for (bool non_call_crossing_pair : {true, false}) {
    const RtlControlFlowGraph y_prime = build_y_prime(non_call_crossing_pair);
    const absl::StatusOr<RtlControlFlowGraph> x_hat = InvertGlobalAlloc(y_prime, o2_prof);
    ASSERT_TRUE(x_hat.ok()) << x_hat.status();
    ctx->BeginFunction(non_call_crossing_pair ? "pass0_tiered_seed_pos" : "pass0_tiered_seed_neg");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot fwd = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *x_hat, {}, o2_prof.optimize_level, o2_prof.c_flags);
    for (int p = 80; p < 100; ++p) {
      const int want = y_prime.sideband.reg_renumber.at(p);
      const auto it = fwd.post_state.sideband.reg_renumber.find(p);
      const int got = (it != fwd.post_state.sideband.reg_renumber.end()) ? it->second : -1;
      EXPECT_EQ(got, want) << "non_call_crossing_pair=" << non_call_crossing_pair << " p=r" << p;
    }
  }
}

TEST_F(InvertGlobalAllocTest, Sched1LockedLiveLengthRelaxesSingleBlockRefsWhenLocalAllocInvariant) {
  // Mirrors `sched.c:4915-4947` (`sched_reg_live_length` overwrites positive
  // CFG `reg_live_length` when `sched1` runs) and `local-alloc.c:1435-1565`
  // (`block_alloc`):
  // - Positive (`all_callee_saved_taken = true`): all 8 callee-saved regs
  //   `$16..$23` are claimed by high-priority single-block locals (`r72..r79`).
  //   Three remaining single-block call-crossing pseudos `r92` (`-1`, shortest),
  //   `r91` (`-1`, medium), and `r90` (`$fp`, longest) enter `global_alloc` with
  //   `refs = 3`. Moving `r90` ahead of both `r92` and `r91` is a single move,
  //   so `RealizeGlobalAllocOrder` keeps `reg_live_length[90]` locked and raises
  //   `reg_n_refs[90] > 3`, keeping `local_alloc` invariant and reproducing
  //   `$fp`/`-1`/`-1` in real GCC `kBlockAlloc` + `kGlobalAlloc`.
  // - Negative (`all_callee_saved_taken = false`): `r79` is replaced by a
  //   `refs = 3` local `r93 -> $23` whose span is just shorter than `r92/r91/r90`.
  //   Raising `reg_n_refs[90]` to `4` would steal `$23` from `r93` in
  //   `local_alloc`, so `PreservesLocalBlockAllocForModifiedRefs` rejects the
  //   bump on `r90` (`reg_n_refs[90]` stays `3`), and real GCC `kBlockAlloc` +
  //   `kGlobalAlloc` still preserve `r93 -> $23`, `r90 -> $fp`, `r91/r92 -> -1`.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto build_cfg = [&](bool all_callee_saved_taken) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};

    RtlBasicBlock bb0;
    bb0.id = 0;

    // Single-block call-crossing pseudos ordered longest-to-shortest:
    // `r90` (`$fp`) > `r91` (`-1`) > `r92` (`-1`) > `r93` (`$23`, negative only).
    bb0.AddPatternOnly("(set (reg:SI 90) (mem:SI (symbol_ref:SI (\"g_s1_90\"))))");
    bb0.AddPatternOnly("(set (reg:SI 91) (mem:SI (symbol_ref:SI (\"g_s1_91\"))))");
    bb0.AddPatternOnly("(set (reg:SI 92) (mem:SI (symbol_ref:SI (\"g_s1_92\"))))");
    if (!all_callee_saved_taken) {
      bb0.AddPatternOnly("(set (reg:SI 93) (mem:SI (symbol_ref:SI (\"g_s1_93\"))))");
    }
    const int n_high_locals = all_callee_saved_taken ? 8 : 7;
    for (int i = 0; i < n_high_locals; ++i) {
      const std::string ps = std::to_string(72 + i);
      bb0.AddPatternOnly("(set (reg:SI " + ps + ") (mem:SI (symbol_ref:SI (\"g_s1_" + ps +
                         "\"))))");
      for (int u = 0; u < 3; ++u) {
        bb0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_s1u" + std::to_string(u) + "_" + ps +
                           "\"))) (reg:SI " + ps + "))");
      }
    }
    bb0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ext_fn1\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    bb0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_s1m_90\"))) (reg:SI 90))");
    bb0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_s1m_91\"))) (reg:SI 91))");
    bb0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_s1m_92\"))) (reg:SI 92))");
    if (!all_callee_saved_taken) {
      bb0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_s1m_93\"))) (reg:SI 93))");
    }
    for (int i = 0; i < n_high_locals; ++i) {
      const std::string ps = std::to_string(72 + i);
      for (int u = 0; u < 3; ++u) {
        bb0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_s1m" + std::to_string(u) + "_" + ps +
                           "\"))) (reg:SI " + ps + "))");
      }
    }
    bb0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ext_fn2\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    for (int i = 0; i < n_high_locals; ++i) {
      const std::string ps = std::to_string(72 + i);
      bb0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_s1d_" + ps + "\"))) (reg:SI " + ps +
                         ")) (expr_list:REG_DEAD (reg:SI " + ps + ") (nil))");
    }
    if (!all_callee_saved_taken) {
      bb0.AddPatternOnly(
          "(set (mem:SI (symbol_ref:SI (\"g_s1d_93\"))) (reg:SI 93)) "
          "(expr_list:REG_DEAD (reg:SI 93) (nil))");
    }
    bb0.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_s1d_92\"))) (reg:SI 92)) "
        "(expr_list:REG_DEAD (reg:SI 92) (nil))");
    bb0.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_s1d_91\"))) (reg:SI 91)) "
        "(expr_list:REG_DEAD (reg:SI 91) (nil))");
    bb0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 90) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 90) (nil))");
    bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    bb0.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(bb0)};
    cfg.sideband.max_regno = 94;
    // Assign `$16..$23` (or `$16..$22`) in natural descending-priority order
    // (shortest-span `r79`/`r78` -> `$16`, ..., longest-span `r72` -> `$23`/`$22`).
    for (int i = 0; i < n_high_locals; ++i) {
      cfg.sideband.reg_renumber[72 + i] = 16 + (n_high_locals - 1 - i);
    }
    if (!all_callee_saved_taken) {
      cfg.sideband.reg_renumber[93] = 23;
    }
    cfg.sideband.reg_renumber[90] = 30;
    cfg.sideband.reg_renumber[91] = -1;
    cfg.sideband.reg_renumber[92] = -1;
    return cfg;
  };

  // Positive: under `-O2` (`runs_sched1 == true`), `reg_live_length[90]` stays
  // locked at its natural `sched1` span while `reg_n_refs[90]` rises strictly
  // above `3`, and real GCC `kBlockAlloc` + `kGlobalAlloc` reproduce `$fp`/`-1`.
  {
    const RtlControlFlowGraph y_prime = build_cfg(/*all_callee_saved_taken=*/true);
    const absl::StatusOr<RtlControlFlowGraph> x_hat = InvertGlobalAlloc(y_prime, o2_prof);
    ASSERT_TRUE(x_hat.ok()) << x_hat.status();
    EXPECT_GT(x_hat->sideband.reg_live_length.at(90), x_hat->sideband.reg_live_length.at(91))
        << x_hat->FormatSummary();
    EXPECT_GT(x_hat->sideband.reg_live_length.at(91), x_hat->sideband.reg_live_length.at(92))
        << x_hat->FormatSummary();
    EXPECT_GT(x_hat->sideband.reg_n_refs.at(90), 3) << x_hat->FormatSummary();

    ctx->BeginFunction("sched1_locked_len_pos");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    RtlControlFlowGraph pre_lreg = *x_hat;
    pre_lreg.sideband.reg_renumber.clear();
    const SubfunctionBoundarySnapshot ba = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kBlockAlloc, pre_lreg, {}, o2_prof.optimize_level, o2_prof.c_flags);
    EXPECT_EQ(ba.post_state.sideband.reg_renumber, x_hat->sideband.reg_renumber);
    const SubfunctionBoundarySnapshot ga = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, ba.post_state, {}, o2_prof.optimize_level, o2_prof.c_flags);
    EXPECT_EQ(ga.post_state.sideband.reg_renumber.at(90), 30);
    EXPECT_FALSE(ga.post_state.sideband.reg_renumber.contains(91) &&
                 ga.post_state.sideband.reg_renumber.at(91) >= 0);
    EXPECT_FALSE(ga.post_state.sideband.reg_renumber.contains(92) &&
                 ga.post_state.sideband.reg_renumber.at(92) >= 0);
  }

  // Negative: raising `reg_n_refs[90]` would steal `$23` from `r93` in
  // `local_alloc`, so `PreservesLocalBlockAllocForModifiedRefs` rejects the
  // `reg_n_refs[90]` bump and real GCC `kBlockAlloc` + `kGlobalAlloc` preserve
  // `r93 -> $23`, `r90 -> $fp`, and `r91/r92 -> -1`.
  {
    const RtlControlFlowGraph y_prime = build_cfg(/*all_callee_saved_taken=*/false);
    const absl::StatusOr<RtlControlFlowGraph> x_hat = InvertGlobalAlloc(y_prime, o2_prof);
    ASSERT_TRUE(x_hat.ok()) << x_hat.status();
    EXPECT_EQ(x_hat->sideband.reg_n_refs.at(90), 3);

    ctx->BeginFunction("sched1_locked_len_neg");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    RtlControlFlowGraph pre_lreg = *x_hat;
    pre_lreg.sideband.reg_renumber.clear();
    const SubfunctionBoundarySnapshot ba = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kBlockAlloc, pre_lreg, {}, o2_prof.optimize_level, o2_prof.c_flags);
    EXPECT_EQ(ba.post_state.sideband.reg_renumber.at(93), 23);
    EXPECT_FALSE(ba.post_state.sideband.reg_renumber.contains(90) &&
                 ba.post_state.sideband.reg_renumber.at(90) >= 0);
    const SubfunctionBoundarySnapshot ga = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, ba.post_state, {}, o2_prof.optimize_level, o2_prof.c_flags);
    EXPECT_EQ(ga.post_state.sideband.reg_renumber.at(93), 23);
    EXPECT_EQ(ga.post_state.sideband.reg_renumber.at(90), 30);
    EXPECT_FALSE(ga.post_state.sideband.reg_renumber.contains(91) &&
                 ga.post_state.sideband.reg_renumber.at(91) >= 0);
    EXPECT_FALSE(ga.post_state.sideband.reg_renumber.contains(92) &&
                 ga.post_state.sideband.reg_renumber.at(92) >= 0);
  }
}

TEST_F(InvertGlobalAllocTest, CollateralLocalEvictionSpillsNonConflictingResident) {
  CompilationProfile o1_prof;
  o1_prof.optimize_level = 1;
  o1_prof.c_flags = {"-O1", "-G0", "-mips2"};

  // Build a single-block CFG with a call-crossing callee-saved demand:
  // `r72..r78` occupy `$16..$22` across a call, `r79` (evictor `g_reg`, `$23`)
  // conflicts with spilled call-crossing `r80` (`s_blocker`, `-1`), and
  // short-lived `r81` (`s_collateral`) does NOT conflict with `r80` or the call
  // yet is evicted to `-1` when `collateral_spilled == true` (vs allocated when
  // `collateral_spilled == false`).
  auto build_cfg = [&](bool collateral_spilled) {
    RtlControlFlowGraph cfg;
    cfg.sideband.frame_pointer_needed = true;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(
        "(set (reg:SI 81) (plus:SI (reg:SI 4 a0) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_coll_early\"))) (reg:SI 81)) "
        "(expr_list:REG_DEAD (reg:SI 81) (nil))");
    for (int i = 0; i < 9; ++i) {
      const std::string ps = std::to_string(72 + i);
      b0.AddPatternOnly("(set (reg:SI " + ps + ") (mem:SI (symbol_ref:SI (\"g_in_" + ps + "\"))))");
    }
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ext_coll\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    for (int i = 0; i < 8; ++i) {
      const std::string ps = std::to_string(72 + i);
      b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_out_" + ps + "\"))) (reg:SI " + ps +
                        ")) (expr_list:REG_DEAD (reg:SI " + ps + ") (nil))");
    }
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 80) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 80) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    cfg.sideband.max_regno = 82;
    for (int i = 0; i < 8; ++i) {
      cfg.sideband.reg_renumber[72 + i] = 16 + i;
    }
    cfg.sideband.reg_renumber[80] = -1;
    cfg.sideband.reg_renumber[81] = collateral_spilled ? -1 : 2;
    return cfg;
  };

  // Positive: `r81` (`target_hr == -1`) does not conflict with `r80` (`-1`),
  // so `TrySeedCollateralLocalEviction` seeds `{r80, r81}` onto an evictor's
  // hard reg so real GCC `kGlobalAlloc` spills both `r80` and `r81` (`-1`).
  {
    const RtlControlFlowGraph y_prime = build_cfg(/*collateral_spilled=*/true);
    const absl::StatusOr<RtlControlFlowGraph> x_hat = InvertGlobalAlloc(y_prime, o1_prof);
    ASSERT_TRUE(x_hat.ok()) << x_hat.status();
    ctx->BeginFunction("collateral_evict_pos");
    hooks->ApplyCompilationProfile(o1_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot ga = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *x_hat, {}, o1_prof.optimize_level, o1_prof.c_flags);
    EXPECT_FALSE(ga.post_state.sideband.reg_renumber.contains(80) &&
                 ga.post_state.sideband.reg_renumber.at(80) >= 0);
    EXPECT_FALSE(ga.post_state.sideband.reg_renumber.contains(81) &&
                 ga.post_state.sideband.reg_renumber.at(81) >= 0);
  }

  // Negative: when `r81` targets allocated `2 v0`, real GCC `kGlobalAlloc`
  // keeps `r81 -> 2` while still spilling `r80 -> -1`.
  {
    const RtlControlFlowGraph y_prime = build_cfg(/*collateral_spilled=*/false);
    const absl::StatusOr<RtlControlFlowGraph> x_hat = InvertGlobalAlloc(y_prime, o1_prof);
    ASSERT_TRUE(x_hat.ok()) << x_hat.status();
    ctx->BeginFunction("collateral_evict_neg");
    hooks->ApplyCompilationProfile(o1_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot ga = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *x_hat, {}, o1_prof.optimize_level, o1_prof.c_flags);
    EXPECT_FALSE(ga.post_state.sideband.reg_renumber.contains(80) &&
                 ga.post_state.sideband.reg_renumber.at(80) >= 0);
    ASSERT_TRUE(ga.post_state.sideband.reg_renumber.contains(81));
    EXPECT_EQ(ga.post_state.sideband.reg_renumber.at(81), 2);
  }
}

TEST_F(InvertGlobalAllocTest, EvictionNeverRestoresSurvivingLocalAnchorOntoEvictedHardReg) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};
  // Build a pressure CFG where 8 callee-saved GPRs (`16..23`) plus `30 $fp` are
  // occupied across a call, a spilled pseudo `r82` (`target_hr == -1`) forces
  // local-alloc eviction on `17 s1`, and a single-block surviving local `r83`
  // (`target_hr == 17`) reads `r73` (`target_hr == 17`, a `set_preference`
  // partner!). `RestoreEvictedLocalPreferenceAnchors` MUST NOT put `r83` back
  // onto evicted `17 s1` (`global.c:1141-1150`), or `kGlobalAlloc` would kill
  // `r83` to `-1`.
  auto run_case = [&](bool spill_r82) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 84;

    RtlBasicBlock b0;
    b0.id = 0;
    for (int i = 0; i < 9; ++i) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (mem:SI (symbol_ref:SI (\"g_v%d\"))))", 72 + i, i));
    }
    b0.AddPatternOnly("(set (reg:SI 82) (mem:SI (symbol_ref:SI (\"g_sp\"))))");
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ExtFn\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    // `r83` (`target_hr == 17`) is a single-block `set_preference` partner of
    // `r73` (`target_hr == 17`), born where `r73` dies.
    b0.AddPatternOnly(
        "(set (reg:SI 83) (plus:SI (reg:SI 73) (reg:SI 82))) "
        "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 82) (nil)))");
    b0.AddPatternOnly(
        "(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 83))) "
        "(expr_list:REG_DEAD (reg:SI 83) (nil))");
    for (int i = 2; i < 9; ++i) {
      b0.AddPatternOnly(absl::StrFormat(
          "(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI %d))) (expr_list:REG_DEAD (reg:SI %d) "
          "(nil))",
          72 + i, 72 + i));
    }
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    const std::array<int, 9> hrs = {16, 17, 18, 19, 20, 21, 22, 23, 30};
    for (int i = 0; i < 9; ++i) {
      cfg.sideband.reg_renumber[72 + i] = hrs[i];
    }
    cfg.sideband.reg_renumber[82] = spill_r82 ? -1 : 2;
    cfg.sideband.reg_renumber[83] = 17;
    return cfg;
  };

  // Positive: even when `r82` is spilled (`-1`), `r83` survives `kGlobalAlloc`
  // in `17 s1` (never collaterally evicted onto `-1`).
  {
    const RtlControlFlowGraph y_prime = run_case(/*spill_r82=*/true);
    const absl::StatusOr<RtlControlFlowGraph> x_hat = InvertGlobalAlloc(y_prime, o2_prof);
    ASSERT_TRUE(x_hat.ok()) << x_hat.status();
    ctx->BeginFunction("evict_anchor_pos");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot ga = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *x_hat, {}, o2_prof.optimize_level, o2_prof.c_flags);
    EXPECT_FALSE(ga.post_state.sideband.reg_renumber.contains(82) &&
                 ga.post_state.sideband.reg_renumber.at(82) >= 0);
    ASSERT_TRUE(ga.post_state.sideband.reg_renumber.contains(83));
    EXPECT_EQ(ga.post_state.sideband.reg_renumber.at(83), 17);
  }

  // Negative: when `r82` targets allocated `2 v0` (no eviction needed), `r82`
  // stays allocated in `2 v0` and `r83` stays in `17 s1`.
  {
    const RtlControlFlowGraph y_prime = run_case(/*spill_r82=*/false);
    const absl::StatusOr<RtlControlFlowGraph> x_hat = InvertGlobalAlloc(y_prime, o2_prof);
    ASSERT_TRUE(x_hat.ok()) << x_hat.status();
    ctx->BeginFunction("evict_anchor_neg");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot ga = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *x_hat, {}, o2_prof.optimize_level, o2_prof.c_flags);
    ASSERT_TRUE(ga.post_state.sideband.reg_renumber.contains(82));
    EXPECT_EQ(ga.post_state.sideband.reg_renumber.at(82), 2);
    ASSERT_TRUE(ga.post_state.sideband.reg_renumber.contains(83));
    EXPECT_EQ(ga.post_state.sideband.reg_renumber.at(83), 17);
  }
}

TEST_F(InvertGlobalAllocTest,
       PreserveReloadOrderExcludesExplicitBadSpillRegsAndDeterministicSetPrefSeed) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};
  // Exhaust all call-used GPRs (`2..15, 24..25`) via explicit hard regs
  // (`reload1.c:3651-3662` `bad_spill_regs`), and occupy callee-saved GPRs
  // `16..23` with global allocnos (`r72..r79`, plus spilled `r80`). Verify that
  // `PreserveReloadHardRegUseOrderAcrossPhases` excludes explicit `7 a3`/`8 t0`
  // from `ordered_hrs` so real GCC `kGlobalAlloc` + `kReload` preserves the
  // target callee-saved spill order (`19 s3` over `21 s5`) deterministically.
  auto build_cfg = [&](bool make_s3_min_uses) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 82;

    RtlBasicBlock b0;
    b0.id = 0;
    for (int hr : {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25}) {
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (const_int %d))", hr, hr));
      b0.AddPatternOnly(absl::StrFormat(
          "(set (mem:SI (symbol_ref:SI (\"g_e%d\"))) (reg:SI %d)) (expr_list:REG_DEAD (reg:SI %d) "
          "(nil))",
          hr, hr, hr));
    }
    for (int i = 0; i < 8; ++i) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (mem:SI (symbol_ref:SI (\"g_c%d\"))))", 72 + i, i));
    }
    b0.AddPatternOnly("(set (reg:SI 80) (mem:SI (symbol_ref:SI (\"g_spill\"))))");
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ExtFn\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    // Give non-target callee-saved regs (`16, 17, 18, 20, 22, 23`) extra uses
    // so `19 s3` (`r75`) and `21 s5` (`r77`) are the top-2 reload spill
    // candidates (`lo_idx == 0, 1`), and give the heavier of `{r75, r77}` one
    // extra reference.
    for (int r : {72, 73, 74, 76, 78, 79}) {
      for (int rep = 0; rep < 3; ++rep) {
        b0.AddPatternOnly(absl::StrFormat(
            "(set (mem:SI (symbol_ref:SI (\"g_u%d_%d\"))) (reg:SI %d))", r, rep, r));
      }
    }
    const int heavy_reg = make_s3_min_uses ? 77 : 75;
    b0.AddPatternOnly(
        absl::StrFormat("(set (mem:SI (symbol_ref:SI (\"g_extra\"))) (reg:SI %d))", heavy_reg));
    b0.AddPatternOnly(
        "(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI 80))) "
        "(expr_list:REG_DEAD (reg:SI 80) (nil))");
    for (int i = 1; i < 8; ++i) {
      b0.AddPatternOnly(absl::StrFormat(
          "(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI %d))) (expr_list:REG_DEAD (reg:SI %d) "
          "(nil))",
          72 + i, 72 + i));
    }
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    for (int i = 0; i < 8; ++i) {
      cfg.sideband.reg_renumber[72 + i] = 16 + i;
    }
    cfg.sideband.reg_renumber[80] = -1;
    return cfg;
  };

  for (bool s3_min : {true, false}) {
    const RtlControlFlowGraph y_prime = build_cfg(s3_min);
    const absl::StatusOr<RtlControlFlowGraph> x_hat = InvertGlobalAlloc(y_prime, o2_prof);
    ASSERT_TRUE(x_hat.ok()) << x_hat.status();
    const int s3_refs = x_hat->sideband.reg_n_refs.at(75);
    const int s5_refs = x_hat->sideband.reg_n_refs.at(77);
    if (s3_min) {
      EXPECT_LT(std::make_pair(s3_refs, 19), std::make_pair(s5_refs, 21));
    } else {
      EXPECT_LT(std::make_pair(s5_refs, 21), std::make_pair(s3_refs, 19));
    }
    ctx->BeginFunction(s3_min ? "reload_ord_s3" : "reload_ord_s5");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot ga = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *x_hat, {}, o2_prof.optimize_level, o2_prof.c_flags);
    ASSERT_TRUE(ga.post_state.sideband.reg_renumber.contains(75));
    ASSERT_TRUE(ga.post_state.sideband.reg_renumber.contains(77));
    EXPECT_EQ(ga.post_state.sideband.reg_renumber.at(75), 19);
    EXPECT_EQ(ga.post_state.sideband.reg_renumber.at(77), 21);
  }
}

TEST_F(InvertGlobalAllocTest, SuppressSpuriousSingleSetRegEquivFixpointAndSpillSlotDemand) {
  CompilationProfile o2_prof;
  o2_prof.optimize_level = 2;
  o2_prof.c_flags = {"-O2", "-mips1"};

  // Positive + negative for `SuppressSpuriousSingleSetRegEquivAllocnos`
  // fixpoint: two cascading unallocated multi-block `REG_EQUIV (const_int)`
  // pseudos (`80`, `81`) sharing a single free callee-saved `DI` pair (`s6:s7`)
  // must BOTH be marked `reg_live_length == -1`, while an allocated `REG_EQUIV`
  // pseudo (`82` on `s4:s5`) must retain a positive `reg_live_length`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 0;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.max_regno = 85;
    cfg.sideband.reg_renumber[72] = 16;  // s0:s1
    cfg.sideband.reg_renumber[73] = 18;  // s2:s3
    cfg.sideband.reg_renumber[82] = 20;  // s4:s5 (allocated REG_EQUIV)
    cfg.sideband.reg_renumber[80] = -1;  // explicit -1 unallocated REG_EQUIV
    cfg.sideband.reg_renumber[81] = -1;  // explicit -1 unallocated REG_EQUIV

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:DI 72) (reg:DI 4 a0))");
    b0.AddPatternOnly("(set (reg:DI 73) (reg:DI 6 a2))");
    b0.AddPatternOnly("(set (reg:DI 80) (const_int 1)) (expr_list:REG_EQUIV (const_int 1) (nil))");
    b0.AddPatternOnly(
        "(set (reg:DI 81) (const_int 2147483647)) (expr_list:REG_EQUIV (const_int 2147483647) "
        "(nil))");
    b0.AddPatternOnly("(set (reg:DI 82) (const_int 7)) (expr_list:REG_EQUIV (const_int 7) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ext_fn\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b1.AddPatternOnly("(set (reg:DI 72) (ior:DI (reg:DI 72) (reg:DI 80)))");
    b1.AddPatternOnly("(set (reg:DI 73) (xor:DI (reg:DI 73) (reg:DI 81)))");
    b1.AddPatternOnly("(set (reg:DI 72) (ior:DI (reg:DI 72) (reg:DI 82)))");
    b1.AddPatternOnly("(set (reg/i:DI 2 v0) (xor:DI (reg:DI 72) (reg:DI 73)))");
    b1.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    const absl::StatusOr<RtlControlFlowGraph> out = InvertGlobalAlloc(cfg, o2_prof);
    ASSERT_TRUE(out.ok()) << out.status();
    ASSERT_TRUE(out->sideband.reg_live_length.contains(80));
    ASSERT_TRUE(out->sideband.reg_live_length.contains(81));
    ASSERT_TRUE(out->sideband.reg_live_length.contains(82));
    EXPECT_EQ(out->sideband.reg_live_length.at(80), -1);
    EXPECT_EQ(out->sideband.reg_live_length.at(81), -1);
    EXPECT_GT(out->sideband.reg_live_length.at(82), 0);
  }

  // Positive for `ComputeReloadSpillDemand` via `sideband.spill_slots`: even
  // when every pseudo in `reg_renumber` has `hr >= 0` (e.g. a spilled single-MD
  // pseudo restored to `65 lo`), `sideband.spill_slots` still triggers strict
  // GR reload-use-order preservation (`s3` stays strictly below `s5`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 0;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 82;
    for (int i = 0; i < 8; ++i) {
      cfg.sideband.reg_renumber[72 + i] = 16 + i;
    }
    cfg.sideband.reg_renumber[80] = 65;  // restored MD spill pseudo
    cfg.sideband.spill_slots.push_back(RtlSpillSlotInfo{
        .frame_offset = 0,
        .byte_size = 4,
        .recovered_pseudo_regno = 80,
        .mode = RtlMachineMode::kSi,
    });
    RtlBasicBlock b0;
    b0.id = 0;
    for (int i = 0; i < 8; ++i) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (mem:SI (symbol_ref:SI (\"g%d\"))))", 72 + i, i));
    }
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 80) (mult:SI (reg:SI 72) (reg:SI 73))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ext_fn\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    for (int r : {72, 73, 74, 76, 77, 78, 79}) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (mem:SI (symbol_ref:SI (\"s%d\"))) (reg:SI %d))", r, r));
    }
    for (int i = 1; i < 8; ++i) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI 72) (plus:SI (reg:SI 72) (reg:SI %d)))", 72 + i));
    }
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 80)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    const absl::StatusOr<RtlControlFlowGraph> out = InvertGlobalAlloc(cfg, o2_prof);
    ASSERT_TRUE(out.ok()) << out.status();
    EXPECT_LT(std::make_pair(out->sideband.reg_n_refs.at(75), 19),
              std::make_pair(out->sideband.reg_n_refs.at(77), 21));
  }
}

TEST_F(InvertGlobalAllocTest,
       PreservesZeroOccurrenceCallUsedPhantomAndBumpsInvertedLocalReloadReg) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips1"}, {}};

  // Part 1 (`regclass.c:931-975`, `global.c:353-443`): zero-occurrence
  // pre-assigned `call_used_regs` phantoms (e.g., `64 hi`) keep their
  // `reg_renumber` entry, while zero-occurrence callee-saved phantoms (`16 s0`)
  // are still erased.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 80;
    cfg.sideband.reg_renumber[72] = 17;  // s1 (real pseudo)
    cfg.sideband.reg_renumber[77] = 64;  // hi (zero-occurrence call-used phantom)
    cfg.sideband.reg_renumber[78] = 16;  // s0 (zero-occurrence callee-saved phantom)

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};

    const absl::StatusOr<RtlControlFlowGraph> out = InvertGlobalAlloc(cfg, o2_prof);
    ASSERT_TRUE(out.ok()) << out.status();
    ASSERT_TRUE(out->sideband.reg_renumber.contains(77)) << out->FormatSummary();
    EXPECT_EQ(out->sideband.reg_renumber.at(77), 64) << out->FormatSummary();
    EXPECT_FALSE(out->sideband.reg_renumber.contains(78)) << out->FormatSummary();
  }

  // Part 2 (`reload1.c:3606-3712`, `local-alloc.c:1579-1617`): when global
  // priority reconciliation in an exhausted GR bank raises a global-only hard
  // reg (`$s0 = 16`) above a local-only hard reg (`$a1 = 5`),
  // `BumpInvertedLocalReloadRegs` raises `$a1`'s local `reg_n_refs` above `$s0`
  // while leaving `reg_live_length` untouched; when the GR bank is NOT
  // exhausted (`free_gr >= 4`), `$a1` stays at its natural ref count (`6`).
  auto run_post_global_bump_case = [&](bool exhausted_with_spill) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = exhausted_with_spill ? 8 : 0;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = true;

    // 72: global across b0->b1 on $16 s0 (2 refs -> bumped >=11 to beat 73 on $17).
    // 73: global across b0->b1 on $17 s1 (10 refs, overlaps 72 across call).
    // 75: local in b1 on $5 a1 (6 refs -> inverted below $16>=11, raised by
    //     BumpInvertedLocalReloadRegs to >=12 with reg_live_length untouched).
    cfg.sideband.reg_renumber[72] = 16;
    cfg.sideband.reg_renumber[73] = 17;
    cfg.sideband.reg_renumber[75] = 5;
    int next_p = 76;
    std::vector<int> fillers;
    for (int hr = 2; hr <= 25; ++hr) {
      if (hr == 2 || hr == 3 || hr == 4 || hr == 5 || hr == 16 || hr == 17) continue;
      if (!exhausted_with_spill && hr >= 18 && hr <= 21) continue;
      cfg.sideband.reg_renumber[next_p] = hr;
      fillers.push_back(next_p++);
    }
    const int spilled_p = next_p++;
    if (exhausted_with_spill) {
      cfg.sideband.reg_renumber[spilled_p] = -1;
      cfg.sideband.spill_slots.push_back(RtlSpillSlotInfo{
          .frame_offset = 0,
          .byte_size = 4,
          .recovered_pseudo_regno = spilled_p,
          .mode = RtlMachineMode::kSi,
      });
    }
    cfg.sideband.max_regno = next_p + 1;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    for (int fp : fillers) {
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 4 a0))", fp));
      for (int j = 0; j < 10; ++j) {
        b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int %d)))",
                                          fp, fp, j + 1));
      }
    }
    if (exhausted_with_spill) {
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 4 a0))", spilled_p));
    }
    b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 2)))");
    for (int k = 0; k < 4; ++k) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int %d)))", k + 3));
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ext_fn\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b1.AddPatternOnly("(set (reg:SI 2 v0) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
    b1.AddPatternOnly(
        "(set (reg:SI 3 v1) (plus:SI (reg:SI 73) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    int acc = 0;
    for (int fp : fillers) {
      if (acc == 0) {
        acc = fp;
      } else {
        b1.AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))", acc, acc, fp));
      }
    }
    if (!exhausted_with_spill) {
      for (int k = 0; k < 4; ++k) {
        b1.AddPatternOnly(
            absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 1)))", acc, acc));
      }
    }
    b1.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))", acc,
                                      acc, exhausted_with_spill ? spilled_p : fillers[0]));
    b1.AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 4 a0) (const_int 5)))");
    for (int j = 0; j < 4; ++j) {
      b1.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI 75)))", acc, acc));
    }
    b1.AddPatternOnly(
        absl::StrFormat("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI %d)))", acc));
    b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1)))");
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 75))) "
        "(expr_list:REG_DEAD (reg:SI 75) (nil))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return InvertGlobalAlloc(cfg, o2_prof);
  };

  const absl::StatusOr<RtlControlFlowGraph> pos =
      run_post_global_bump_case(/*exhausted_with_spill=*/true);
  const absl::StatusOr<RtlControlFlowGraph> neg =
      run_post_global_bump_case(/*exhausted_with_spill=*/false);
  ASSERT_TRUE(pos.ok()) << pos.status();
  ASSERT_TRUE(neg.ok()) << neg.status();
  EXPECT_GT(pos->sideband.reg_n_refs.at(72), 6)
      << "expected global priority reconciliation to bump global pseudo 72 ($s0)";
  EXPECT_LT(std::make_pair(pos->sideband.reg_n_refs.at(72), 16),
            std::make_pair(pos->sideband.reg_n_refs.at(75), 5))
      << "expected BumpInvertedLocalReloadRegs to restore ($s0, 16) < ($a1, 5)";
  EXPECT_EQ(pos->sideband.reg_live_length.at(75), neg->sideband.reg_live_length.at(75))
      << "expected BumpInvertedLocalReloadRegs to keep reg_live_length untouched";
  EXPECT_EQ(neg->sideband.reg_n_refs.at(75), 6);
}

TEST_F(InvertGlobalAllocTest, BumpInvertedLocalReloadRegsRollbackMultiWordAndCrossBank) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips1"}, {}};

  // Case 1 (multi-word sibling guard + partial-failure rollback):
  // Global 72 ($s0=16, 4 refs) is bumped to >=12 by global priority
  // reconciliation against 73 ($s1=17, 10 refs), inverting two local-only hard
  // regs in exhausted `GR_REGS`:
  //   - `$5` (`p_a1`, 6 refs in `b1`)
  //   - `$6` (`p_di` is `DImode` on `$6/$7` with 4 refs; sibling `$7` has
  //     `orig_uses[7] = 4 < orig_uses[6] = 8` when `p_s6` adds 4 single-word
  //     refs on `$6`, or `orig_uses[6] = 6` when `p_di` is split across `$6/$7`
  //     with an extra 2-ref `p_extra` on `$6` in `b0`!).
  // When `has_single_word_on_6 == true`, `BumpInvertedLocalReloadRegs` rejects
  // `p_di` (protecting lower-rank sibling `$7`) and bumps `p_s6` instead
  // (leaving `p_di`'s refs unchanged at 4 while raising `$5` and `$6` > `$16`).
  // When `has_single_word_on_6 == false` (the extra 2-ref pseudo on `$6` is
  // multi-block so only `p_di` is a local candidate on `$6`), `$6` cannot be
  // resolved locally without violating `$7`'s rank, so `BumpInvertedLocalReloadRegs`
  // rolls back `$5`'s earlier bump cleanly instead of leaving partial edits.
  auto run_multiword_and_rollback = [&](bool has_local_single_word_on_6) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = true;

    cfg.sideband.reg_renumber[72] = 16;  // global $s0 (4 refs -> bumped >=12)
    cfg.sideband.reg_renumber[73] = 17;  // global $s1 (10 refs)
    cfg.sideband.reg_renumber[75] = 5;   // local $a1 (6 refs in b1)
    cfg.sideband.reg_renumber[76] = 6;   // DImode local $a2/$a3 (4 refs in b1 -> hr 6,7)
    cfg.sideband.reg_renumber[77] = 6;   // extra 4 refs on $a2 (local in b0 if true, else global)
    int next_p = 78;
    std::vector<int> fillers;
    for (int hr = 2; hr <= 25; ++hr) {
      if (hr == 2 || hr == 3 || hr == 4 || hr == 5 || hr == 6 || hr == 7 || hr == 16 || hr == 17) {
        continue;
      }
      cfg.sideband.reg_renumber[next_p] = hr;
      fillers.push_back(next_p++);
    }
    const int spilled_p = next_p++;
    cfg.sideband.reg_renumber[spilled_p] = -1;
    cfg.sideband.spill_slots.push_back(RtlSpillSlotInfo{
        .frame_offset = 0,
        .byte_size = 4,
        .recovered_pseudo_regno = spilled_p,
        .mode = RtlMachineMode::kSi,
    });
    cfg.sideband.max_regno = next_p + 1;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    for (int fp : fillers) {
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 4 a0))", fp));
      for (int j = 0; j < 12; ++j) {
        b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int %d)))",
                                          fp, fp, j + 1));
      }
    }
    b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 4 a0))", spilled_p));
    b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int 2)))");
    b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 3)))");
    for (int k = 0; k < 4; ++k) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int %d)))", k + 4));
    }
    b0.AddPatternOnly("(set (reg:SI 2 v0) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 3 v1) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 5 a1) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 77) (plus:SI (reg:SI 4 a0) (const_int 9)))");
    b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI 77)))",
                                      fillers[0], fillers[0]));
    b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI 77)))",
                                      fillers[0], fillers[0]));
    if (has_local_single_word_on_6) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI 77))) "
                          "(expr_list:REG_DEAD (reg:SI 77) (nil))",
                          fillers[0], fillers[0]));
    }
    b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI 2 v0)))",
                                      fillers[0], fillers[0]));
    b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI 3 v1)))",
                                      fillers[0], fillers[0]));
    b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI 5 a1)))",
                                      fillers[0], fillers[0]));
    b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI 4 a0)))",
                                      fillers[0], fillers[0]));
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    if (!has_local_single_word_on_6) {
      b1.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI 77))) "
                          "(expr_list:REG_DEAD (reg:SI 77) (nil))",
                          fillers[0], fillers[0]));
    }
    b1.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ext_fn\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b1.AddPatternOnly("(set (reg:SI 2 v0) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
    b1.AddPatternOnly(
        "(set (reg:SI 3 v1) (plus:SI (reg:SI 73) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    int acc = fillers[0];
    for (size_t fi = 1; fi < fillers.size(); ++fi) {
      b1.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))", acc,
                                        acc, fillers[fi]));
    }
    b1.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))", acc,
                                      acc, spilled_p));
    b1.AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 4 a0) (const_int 5)))");
    b1.AddPatternOnly("(set (reg:DI 76) (sign_extend:DI (reg:SI 4 a0)))");
    for (int j = 0; j < 2; ++j) {
      b1.AddPatternOnly(absl::StrFormat(
          "(set (reg:SI %d) (plus:SI (reg:SI %d) (subreg:SI (reg:DI 76) 1)))", acc, acc));
    }
    b1.AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (subreg:SI (reg:DI 76) 1))) "
                        "(expr_list:REG_DEAD (reg:DI 76) (nil))",
                        acc, acc));
    for (int j = 0; j < 4; ++j) {
      b1.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI 75)))", acc, acc));
    }
    b1.AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI 4 a0)))", acc, acc));
    b1.AddPatternOnly(
        absl::StrFormat("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI %d)))", acc));
    b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1)))");
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 75))) "
        "(expr_list:REG_DEAD (reg:SI 75) (nil))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return InvertGlobalAlloc(cfg, o2_prof);
  };

  // Multi-word sibling guard positive: `p_di` (76 on `$6/$7`) is NOT bumped
  // (protecting `$7`'s lower rank `4 < 8`), while single-word `77` on `$6` and
  // `75` on `$5` are bumped above bumped global `72` (`$16`).
  {
    const absl::StatusOr<RtlControlFlowGraph> out =
        run_multiword_and_rollback(/*has_local_single_word_on_6=*/true);
    ASSERT_TRUE(out.ok()) << out.status();
    EXPECT_GT(out->sideband.reg_n_refs.at(72), 6);
    EXPECT_EQ(out->sideband.reg_n_refs.at(76), 4)
        << "DImode local 76 ($6/$7) must not be bumped when sibling $7 has lower orig rank";
    EXPECT_GT(out->sideband.reg_n_refs.at(77) + out->sideband.reg_n_refs.at(76),
              out->sideband.reg_n_refs.at(72));
    EXPECT_GT(out->sideband.reg_n_refs.at(75), out->sideband.reg_n_refs.at(72));
  }

  // Partial-failure rollback: when `77` is multi-block (not local), `$6` has no
  // safe local candidate (`76` rejected by sibling guard), so `76` stays at 4
  // and `BumpInvertedLocalReloadRegs` rolls back `$5` instead of partially
  // mutating `75` ahead of `try_local_scale`.
  {
    const absl::StatusOr<RtlControlFlowGraph> out =
        run_multiword_and_rollback(/*has_local_single_word_on_6=*/false);
    ASSERT_TRUE(out.ok()) << out.status();
    EXPECT_GT(out->sideband.reg_n_refs.at(72), 6);
    // `try_local_scale` fallback (if successful) scales `75` cleanly by integer
    // factor without double-scaling an already-bumped `75` (`75` is a multiple
    // of 6 or unchanged at 6, never `6 + delta` scaled again).
    const int r75 = out->sideband.reg_n_refs.at(75);
    EXPECT_EQ(r75 % 6, 0) << "unexpected double-scaled or partially-mutated r75=" << r75;
  }

  // Case 2 (cross-bank cascade guard): when mode-1 priority cascade in `b1`
  // encounters an FP local `p_fp` (`$f2 = 34`, `SFmode`) positioned ahead of
  // inverted GR local `75` (`$5`) in `block_alloc` order, cascading `p_fp` is
  // allowed when `FP_REGS` is NOT exhausted and blocked when `FP_REGS` IS
  // exhausted (all even FPRs `32..62` occupied).
  auto run_cross_bank_cascade = [&](bool exhaust_fp_bank) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = true;

    cfg.sideband.reg_renumber[72] = 16;  // global $s0 (2 refs -> bumped >=11)
    cfg.sideband.reg_renumber[73] = 17;  // global $s1 (10 refs)
    cfg.sideband.reg_renumber[75] = 5;   // local GR $a1 (6 refs in b1)
    cfg.sideband.reg_renumber[76] = 6;   // local GR $a2 (7 refs, overlaps 75 so 75 stays below 76)
    cfg.sideband.reg_renumber[77] = 34;  // local FP $f2 (7 refs, ahead of 75 in b1 qty order)
    int next_p = 78;
    std::vector<int> gr_fillers;
    for (int hr = 2; hr <= 25; ++hr) {
      if (hr == 2 || hr == 3 || hr == 4 || hr == 5 || hr == 6 || hr == 16 || hr == 17) continue;
      cfg.sideband.reg_renumber[next_p] = hr;
      gr_fillers.push_back(next_p++);
    }
    std::vector<int> fp_fillers;
    if (exhaust_fp_bank) {
      for (int hr = 32; hr <= 62; hr += 2) {
        if (hr == 34 || hr == 44) continue;
        cfg.sideband.reg_renumber[next_p] = hr;
        fp_fillers.push_back(next_p++);
      }
    }
    const int spilled_p = next_p++;
    cfg.sideband.reg_renumber[spilled_p] = -1;
    cfg.sideband.spill_slots.push_back(RtlSpillSlotInfo{
        .frame_offset = 0,
        .byte_size = 4,
        .recovered_pseudo_regno = spilled_p,
        .mode = RtlMachineMode::kSi,
    });
    cfg.sideband.max_regno = next_p + 1;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    for (int fp : gr_fillers) {
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 4 a0))", fp));
      for (int j = 0; j < 12; ++j) {
        b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int %d)))",
                                          fp, fp, j + 1));
      }
    }
    for (int fp : fp_fillers) {
      b0.AddPatternOnly(absl::StrFormat("(set (reg:SF %d) (reg:SF 44 $f12))", fp));
      for (int j = 0; j < 12; ++j) {
        b0.AddPatternOnly(
            absl::StrFormat("(set (reg:SF %d) (plus:SF (reg:SF %d) (reg:SF 44 $f12)))", fp, fp));
      }
    }
    b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 4 a0))", spilled_p));
    b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 2)))");
    for (int k = 0; k < 4; ++k) {
      b0.AddPatternOnly(
          absl::StrFormat("(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int %d)))", k + 3));
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ext_fn\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b1.AddPatternOnly("(set (reg:SI 2 v0) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
    b1.AddPatternOnly(
        "(set (reg:SI 3 v1) (plus:SI (reg:SI 73) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    int acc = gr_fillers[0];
    for (size_t fi = 1; fi < gr_fillers.size(); ++fi) {
      b1.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))", acc,
                                        acc, gr_fillers[fi]));
    }
    b1.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))", acc,
                                      acc, spilled_p));
    // Place `75` (`$5`, 6 refs), `76` (`$6`, 7 refs, longer span so `75` > `76`),
    // and `77` (`$f2`, 7 refs, shorter span so `77` precedes `75` in `ord`).
    b1.AddPatternOnly("(set (reg:SF 32 $f0) (reg:SF 44 $f12))");
    b1.AddPatternOnly("(set (reg:SI 76) (plus:SI (reg:SI 4 a0) (const_int 2)))");
    b1.AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 4 a0) (const_int 5)))");
    b1.AddPatternOnly("(set (reg:SF 77) (plus:SF (reg:SF 44 $f12) (reg:SF 32 $f0)))");
    for (int j = 0; j < 5; ++j) {
      b1.AddPatternOnly("(set (reg:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 77)))");
    }
    b1.AddPatternOnly(
        "(set (reg:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 77))) "
        "(expr_list:REG_DEAD (reg:SF 77) (nil))");
    for (int j = 0; j < 4; ++j) {
      b1.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI 75)))", acc, acc));
    }
    b1.AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI 75))) "
                        "(expr_list:REG_DEAD (reg:SI 75) (nil))",
                        acc, acc));
    for (int j = 0; j < 5; ++j) {
      b1.AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI 76)))", acc, acc));
    }
    b1.AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI 76))) "
                        "(expr_list:REG_DEAD (reg:SI 76) (nil))",
                        acc, acc));
    for (int fp : fp_fillers) {
      b1.AddPatternOnly(
          absl::StrFormat("(set (reg:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF %d)))", fp));
    }
    b1.AddPatternOnly("(set (mem:SF (symbol_ref:SI (\"g_f\"))) (reg:SF 32 $f0))");
    b1.AddPatternOnly(
        absl::StrFormat("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI %d)))", acc));
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return InvertGlobalAlloc(cfg, o2_prof);
  };

  {
    const absl::StatusOr<RtlControlFlowGraph> unex =
        run_cross_bank_cascade(/*exhaust_fp_bank=*/false);
    const absl::StatusOr<RtlControlFlowGraph> exh =
        run_cross_bank_cascade(/*exhaust_fp_bank=*/true);
    ASSERT_TRUE(unex.ok()) << unex.status();
    ASSERT_TRUE(exh.ok()) << exh.status();
    EXPECT_GT(unex->sideband.reg_n_refs.at(75), unex->sideband.reg_n_refs.at(72));
    // When FP_REGS is exhausted, FP local `77` ($f2) must NOT be mutated by a
    // GR_REGS mode-1 cascade.
    EXPECT_EQ(exh->sideband.reg_n_refs.at(77), 7);
  }
}

TEST_F(InvertGlobalAllocTest, RejectsMultiBlockAndMultiDeathPseudosAsLocalAllocResidents) {
  // Mirrors `local-alloc.c:470-478` (`reg_basic_block[i] >= 0 && reg_n_deaths[i] == 1`)
  // and `global.c:1141-1150`:
  // - Negative 1: multi-block pseudo `r72` (`$s0 = 16`, live across `B0 -> B1`)
  //   is NOT eligible as a `local-alloc` resident and must NEVER remain in
  //   pre-`global_alloc` `reg_renumber`.
  // - Negative 2: single-block pseudo `r73` (`$s1 = 17`) with `reg_n_deaths == 2`
  //   is NOT eligible as a `local-alloc` resident and must NEVER remain in
  //   pre-`global_alloc` `reg_renumber`.
  // - Positive: single-block pseudo `r74` (`$t0 = 8`) with `reg_n_deaths == 1`
  //   (not live at any block start) IS eligible and stays in pre-`global_alloc`
  //   `reg_renumber`, while real GCC `kGlobalAlloc` reproduces all targets.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-Wa,-g"}};
  auto ctx = std::make_unique<gcc_harness::GccContext>();
  auto hooks = std::make_unique<gcc_harness::FunctionHooks>(ctx.get());

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.sideband.is_leaf_function = false;
  cfg.sideband.frame_size_bytes = 24;
  cfg.sideband.outgoing_args_size = 16;
  cfg.sideband.frame_pointer_needed = false;
  cfg.sideband.saved_gpr_regnos = {16, 17, 31};
  cfg.sideband.reg_renumber = {{72, 16}, {73, 17}, {74, 8}};
  cfg.sideband.reg_n_refs = {{72, 2}, {73, 4}, {74, 2}};
  cfg.sideband.reg_n_deaths = {{72, 1}, {73, 2}, {74, 1}};
  cfg.sideband.reg_live_length = {{72, 6}, {73, 6}, {74, 2}};
  cfg.sideband.reg_n_calls_crossed = {{72, 1}, {73, 1}, {74, 0}};
  cfg.sideband.max_regno = 75;

  RtlBasicBlock b0;
  b0.id = 0;
  b0.successors = {1};
  b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
  b0.SyncRtlInsnsFromInstructions();

  RtlBasicBlock b1;
  b1.id = 1;
  b1.has_label = true;
  b1.predecessors = {0};
  // `r73` is single-block in `B1` but dies twice (`reg_n_deaths == 2`).
  b1.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 5 a1) (const_int 2)))");
  b1.AddPatternOnly(
      "(set (reg:SI 74) (plus:SI (reg:SI 73) (const_int 3))) "
      "(expr_list:REG_DEAD (reg:SI 73) (nil))");
  b1.AddPatternOnly(
      "(set (reg:SI 73) (plus:SI (reg:SI 74) (const_int 4))) "
      "(expr_list:REG_DEAD (reg:SI 74) (nil))");
  b1.AddPatternOnly(
      "(parallel[ (call (mem:SI (symbol_ref:SI (\"ext_fn\"))) (const_int 16)) "
      "(clobber (reg:SI 31 ra)) ] )");
  b1.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 73))) "
      "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 73) (nil)))");
  b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
  b1.SyncRtlInsnsFromInstructions();

  cfg.rpo_blocks = {std::move(b0), std::move(b1)};

  const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(cfg, o2_prof);
  ASSERT_TRUE(lifted.ok()) << lifted.status();
  EXPECT_FALSE(lifted->sideband.reg_renumber.contains(72)) << lifted->FormatSummary();
  EXPECT_FALSE(lifted->sideband.reg_renumber.contains(73)) << lifted->FormatSummary();
  ASSERT_TRUE(lifted->sideband.reg_renumber.contains(74)) << lifted->FormatSummary();
  EXPECT_EQ(lifted->sideband.reg_renumber.at(74), 8);

  ctx->BeginFunction("verify_eligible_local_resident");
  hooks->ApplyCompilationProfile(o2_prof);
  regclass_init();
  const SubfunctionBoundarySnapshot after_ga = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kGlobalAlloc, *lifted, {}, o2_prof.optimize_level, o2_prof.c_flags);
  EXPECT_EQ(after_ga.post_state.sideband.reg_renumber.at(72), 16);
  EXPECT_EQ(after_ga.post_state.sideband.reg_renumber.at(73), 17);
  EXPECT_EQ(after_ga.post_state.sideband.reg_renumber.at(74), 8);
}

TEST_F(InvertGlobalAllocTest, CanonicalizeAllocatedPseudoBirthOrderRespectsSpilledHardRegOrder) {
  // Mirrors `emit-rtl.c:515-518`, `global.c:586-608`, and `reload1.c:657-658, 3463-3508`:
  // - `r86` (`DImode`, `$s0/$s1 = 16..17` under `-mips2`, `$s0 = 16` under `-mgp64`)
  //   is born first in `B0`.
  // - `r84` (`SImode`, `$s0 = 16`) is born second in `B1`.
  // - `r82` (`SImode`, Pass-1 unallocated spill — absent from `reg_renumber`) sits
  //   between `r84` and `r80` and must stay untouched at `82`.
  // - `r80` (`SImode`, `$s1 = 17`) is born last in `B1`.
  //
  // 1. Positive (no Pass-2 spill conflict): `CanonicalizeAllocatedPseudoBirthOrder`
  //    renumbers `(86, 84, 80) -> (80, 84, 86)` across insns, `REG_DEAD` notes,
  //    and sideband maps while keeping Pass-1 unallocated `r82` at `82`, and
  //    live GCC `kGlobalAlloc` on the canonicalized CFG matches all targets.
  // 2. Negative 1 (direct Pass-2 `spill_slots` inversion): `r84` and `r80` both in
  //    `spill_slots` would invert `80 < 84` to `86 > 84` -> rejected, CFG untouched.
  // 3. Negative 2 (multi-word `HardRegnoNregs` spilled-hard-reg overlap under `-mips2`):
  //    ONLY `r80` (`$s1 = 17`) is in `spill_slots`, while `r86` (`DImode` on
  //    `$s0/$s1 = 16..17`, NOT in `spill_slots`) overlaps `$s1 (17)` on its second
  //    word -> rejected, CFG untouched.
  // 4. Positive 2 (`-mips3 -mgp64` control on the exact Negative 2 CFG): `DImode`
  //    on `$s0` occupies only 1 word (`{16}`, disjoint from spilled `$17`) -> accepted!
  const CompilationProfile mips2_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-Wa,-g"}};
  const CompilationProfile gp64_o2{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips3", "-mgp64", "-mfp32", "-Wa,-g"}};
  auto ctx = std::make_unique<gcc_harness::GccContext>();
  auto hooks = std::make_unique<gcc_harness::FunctionHooks>(ctx.get());

  auto build_cfg = [](bool spill_r80, bool spill_r84) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.saved_gpr_regnos = {16, 17, 30, 31};
    // `r82` is intentionally omitted from `reg_renumber` (Pass-1 unallocated spill).
    cfg.sideband.reg_renumber = {{86, 16}, {84, 16}, {80, 17}};
    cfg.sideband.spill_slots.push_back(
        {.frame_offset = 16, .byte_size = 4, .recovered_pseudo_regno = 82});
    if (spill_r80) {
      cfg.sideband.spill_slots.push_back(
          {.frame_offset = 20, .byte_size = 4, .recovered_pseudo_regno = 80});
    }
    if (spill_r84) {
      cfg.sideband.spill_slots.push_back(
          {.frame_offset = 24, .byte_size = 4, .recovered_pseudo_regno = 84});
    }
    cfg.sideband.max_regno = 87;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:DI 86) (mem:DI (symbol_ref:SI (\"g_di_in\"))))");
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ext_fn0\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly(
        "(set (mem:DI (symbol_ref:SI (\"g_di_out\"))) (reg:DI 86)) "
        "(expr_list:REG_DEAD (reg:DI 86) (nil))");
    b1.AddPatternOnly("(set (reg:SI 84) (mem:SI (symbol_ref:SI (\"g_u_in\"))))");
    b1.AddPatternOnly("(set (reg:SI 82) (mem:SI (symbol_ref:SI (\"g_p1_in\"))))");
    b1.AddPatternOnly("(set (reg:SI 80) (mem:SI (symbol_ref:SI (\"g_v_in\"))))");
    b1.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ext_fn1\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_u_out\"))) (reg:SI 84)) "
        "(expr_list:REG_DEAD (reg:SI 84) (nil))");
    b2.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_p1_out\"))) (reg:SI 82)) "
        "(expr_list:REG_DEAD (reg:SI 82) (nil))");
    b2.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_v_out\"))) (reg:SI 80)) "
        "(expr_list:REG_DEAD (reg:SI 80) (nil))");
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return cfg;
  };

  // 1. Positive: renames `(86, 84, 80) -> (80, 84, 86)`, preserves Pass-1 `r82`,
  //    and live GCC `kGlobalAlloc` matches all allocated targets.
  {
    RtlControlFlowGraph cfg = build_cfg(/*spill_r80=*/false, /*spill_r84=*/false);
    EXPECT_TRUE(detail::CanonicalizeAllocatedPseudoBirthOrder(mips2_o2, &cfg));
    EXPECT_NE(cfg.rpo_blocks[0].instructions[0].find("(reg:DI 80)"), std::string::npos);
    EXPECT_NE(cfg.rpo_blocks[1].instructions[0].find("REG_DEAD (reg:DI 80)"), std::string::npos);
    EXPECT_NE(cfg.rpo_blocks[1].instructions[1].find("(reg:SI 84)"), std::string::npos);
    EXPECT_NE(cfg.rpo_blocks[1].instructions[2].find("(reg:SI 82)"), std::string::npos);
    EXPECT_NE(cfg.rpo_blocks[1].instructions[3].find("(reg:SI 86)"), std::string::npos);
    EXPECT_EQ(cfg.sideband.reg_renumber.at(80), 16);
    EXPECT_EQ(cfg.sideband.reg_renumber.at(84), 16);
    EXPECT_EQ(cfg.sideband.reg_renumber.at(86), 17);
    EXPECT_FALSE(cfg.sideband.reg_renumber.contains(82));
    EXPECT_EQ(cfg.sideband.spill_slots[0].recovered_pseudo_regno, 82);

    // Confirm inverted tie-break on `(r84 -> 16, r86 -> 17)` resolves cleanly
    // through `InvertGlobalAlloc` + live GCC `kGlobalAlloc`.
    cfg.sideband.reg_renumber[82] = 18;
    cfg.sideband.saved_gpr_regnos.push_back(18);
    cfg.sideband.spill_slots.clear();
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(cfg, mips2_o2);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    ctx->BeginFunction("verify_birth_order_pos");
    hooks->ApplyCompilationProfile(mips2_o2);
    regclass_init();
    const SubfunctionBoundarySnapshot after_ga = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *lifted, {}, mips2_o2.optimize_level, mips2_o2.c_flags);
    EXPECT_EQ(after_ga.post_state.sideband.reg_renumber.at(80), 16);
    EXPECT_EQ(after_ga.post_state.sideband.reg_renumber.at(84), 16);
    EXPECT_EQ(after_ga.post_state.sideband.reg_renumber.at(86), 17);
  }

  // 2. Negative 1: direct Pass-2 `spill_slots` inversion (`r80` and `r84`).
  {
    const RtlControlFlowGraph orig = build_cfg(/*spill_r80=*/true, /*spill_r84=*/true);
    RtlControlFlowGraph cfg = orig;
    EXPECT_FALSE(detail::CanonicalizeAllocatedPseudoBirthOrder(mips2_o2, &cfg));
    EXPECT_EQ(cfg.rpo_blocks[0].instructions, orig.rpo_blocks[0].instructions);
    EXPECT_EQ(cfg.rpo_blocks[1].instructions, orig.rpo_blocks[1].instructions);
    EXPECT_EQ(cfg.sideband.reg_renumber, orig.sideband.reg_renumber);
  }

  // 3. Negative 2: `-mips2` multi-word `HardRegnoNregs` overlap — ONLY `r80`
  //    (`$s1 = 17`) is in `spill_slots`, yet `r86` (`DImode` `$s0/$s1 = 16..17`,
  //    NOT in `spill_slots`) overlaps `$17` on word 2 and blocks renaming.
  {
    const RtlControlFlowGraph orig = build_cfg(/*spill_r80=*/true, /*spill_r84=*/false);
    RtlControlFlowGraph cfg = orig;
    EXPECT_FALSE(detail::CanonicalizeAllocatedPseudoBirthOrder(mips2_o2, &cfg));
    EXPECT_EQ(cfg.rpo_blocks[0].instructions, orig.rpo_blocks[0].instructions);
    EXPECT_EQ(cfg.sideband.reg_renumber, orig.sideband.reg_renumber);
  }

  // 4. Positive 2: under `-mips3 -mgp64`, `DImode` on `$s0` is 1 word (`{16}`),
  //    disjoint from spilled `$s1 (17)`, so the exact same CFG renames cleanly.
  {
    RtlControlFlowGraph cfg = build_cfg(/*spill_r80=*/true, /*spill_r84=*/false);
    EXPECT_TRUE(detail::CanonicalizeAllocatedPseudoBirthOrder(gp64_o2, &cfg));
    EXPECT_NE(cfg.rpo_blocks[0].instructions[0].find("(reg:DI 80)"), std::string::npos);
    EXPECT_EQ(cfg.sideband.reg_renumber.at(80), 16);
    EXPECT_EQ(cfg.sideband.reg_renumber.at(84), 16);
    EXPECT_EQ(cfg.sideband.reg_renumber.at(86), 17);
    EXPECT_EQ(cfg.sideband.spill_slots[1].recovered_pseudo_regno, 86);
  }
}

TEST_F(InvertGlobalAllocTest, RealizeGlobalAllocOrderLoweringOnlyLockedLengthUnderSched1) {
  // Mirrors `sched.c:4915-4947` + `global.c:586-608` (`allocno_compare`): under
  // `-O2` (`runs_sched1`), `sched1` overwrites `reg_live_length[regno]` for
  // single-block locals while preserving `reg_n_refs[regno]`. When raising a
  // locked single-block allocno `u` (`r80 -> $fp = 30`) would violate
  // `local_alloc` in `u`'s block, `RealizeGlobalAllocOrder` uses the
  // lowering-only locked-length `reg_n_refs` fallback to lower competing
  // higher-initially-ranked allocno `v` (`r90`) without mutating `u`'s
  // `reg_live_length`, so `kScheduleBlockSched1 -> kGlobalAlloc` reproduces both
  // targets (positive). When `v` has `REG_EQUIV` and `reg_n_refs[v] == 3`,
  // lowering must NOT drop `reg_n_refs[v]` to `<= 2` (negative).
  const CompilationProfile o2_sched1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
  };
  auto ctx = std::make_unique<gcc_harness::GccContext>();
  auto hooks = std::make_unique<gcc_harness::FunctionHooks>(ctx.get());

  auto build_cfg = [](bool v_has_reg_equiv) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    // Saturate all 8 `$s0..$s7 (16..23)` across `B0 -> B1 (loop) -> B2` so
    // loop-depth weighting pins `r72..r79 -> 16..23`, leaving only `$fp (30)`
    // for the single-block call-crossing contest in `B0` between `r80 -> 30`
    // (`2` refs) and `r90 -> -1` (`5` refs, or `3` refs with `REG_EQUIV`).
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {6, 29, 31, 80, 90};
    cfg.sideband.basic_block_live_at_start[2] = {6, 29, 31};
    cfg.sideband.basic_block_live_at_start[3] = {29, 31};
    for (int i = 0; i < 8; ++i) {
      cfg.sideband.reg_renumber[72 + i] = 16 + i;
      cfg.sideband.basic_block_live_at_start[1].insert(72 + i);
      cfg.sideband.basic_block_live_at_start[2].insert(72 + i);
      cfg.sideband.basic_block_live_at_start[3].insert(72 + i);
    }
    cfg.sideband.reg_renumber[80] = 30;  // multi-block winner -> `$fp (30)`
    cfg.sideband.reg_renumber[81] = 2;   // single-block local before call (`$v0`)
    cfg.sideband.max_regno = 91;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 80) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1)))");
    if (v_has_reg_equiv) {
      b0.AddPatternOnly(
          "(set (reg:SI 90) (mem:SI (symbol_ref:SI (\"g_eq\")))) "
          "(expr_list:REG_EQUIV (mem:SI (symbol_ref:SI (\"g_eq\"))) (nil))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 90) (mem:SI (symbol_ref:SI (\"g_v\"))))");
    }
    b0.AddPatternOnly("(set (reg:SI 81) (plus:SI (reg:SI 80) (reg:SI 90)))");
    if (!v_has_reg_equiv) {
      b0.AddPatternOnly("(set (reg:SI 81) (plus:SI (reg:SI 81) (reg:SI 90)))");
      b0.AddPatternOnly("(set (reg:SI 81) (xor:SI (reg:SI 81) (reg:SI 90)))");
    }
    b0.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_o81\"))) (reg:SI 81)) "
        "(expr_list:REG_DEAD (reg:SI 81) (nil))");
    for (int i = 0; i < 8; ++i) {
      b0.AddPatternOnly("(set (reg:SI " + std::to_string(72 + i) +
                        ") (mem:SI (symbol_ref:SI (\"g_cs" + std::to_string(i) + "\"))))");
    }
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ExtCall\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ExtCall2\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ExtCall3\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_o80\"))) (reg:SI 80)) "
        "(expr_list:REG_DEAD (reg:SI 80) (nil))");
    b1.AddPatternOnly(
        "(set (mem:SI (reg:SI 90)) (const_int 0)) "
        "(expr_list:REG_DEAD (reg:SI 90) (nil))");
    b1.AddPatternOnly("(note NOTE_INSN_LOOP_BEG)");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1, 2};
    b2.successors = {2, 3};
    for (int i = 0; i < 8; ++i) {
      const std::string ps = std::to_string(72 + i);
      b2.AddPatternOnly("(set (reg:SI " + ps + ") (plus:SI (reg:SI " + ps + ") (const_int 1)))");
      b2.AddPatternOnly("(set (reg:SI " + ps + ") (xor:SI (reg:SI " + ps + ") (const_int 3)))");
    }
    b2.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int -1)))");
    b2.AddPatternOnly(
        "(set (pc) (if_then_else (gt:SI (reg:SI 6 a2) (const_int 0)) (label_ref L2) (pc)))");
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b3;
    b3.id = 3;
    b3.predecessors = {2};
    b3.AddPatternOnly("(note NOTE_INSN_LOOP_END)");
    b3.AddPatternOnly("(set (reg:SI 2 v0) (const_int 0))");
    for (int i = 0; i < 8; ++i) {
      const std::string ps = std::to_string(72 + i);
      b3.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI " + ps +
                        "))) (expr_list:REG_DEAD (reg:SI " + ps + ") (nil))");
    }
    b3.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 2 v0))");
    b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b3.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2), std::move(b3)};
    return cfg;
  };

  // Positive: `r80 -> 30` wins `$fp` over `r90` (spilled `-1`) while `kSched1`
  // -> `kGlobalAlloc` preserves `r80 -> 30` and `r90 -> -1` without mutating
  // `r80`'s `sched_reg_live_length`.
  {
    RtlControlFlowGraph greg = build_cfg(/*v_has_reg_equiv=*/false);
    ctx->BeginFunction("verify_lowering_only_sched1_prep");
    hooks->ApplyCompilationProfile(o2_sched1);
    regclass_init();
    const SubfunctionBoundarySnapshot pre_s1 = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kScheduleBlockSched1, greg, {}, o2_sched1.optimize_level, o2_sched1.c_flags);
    RtlControlFlowGraph greg_s1 = pre_s1.post_state;
    greg_s1.pass = RtlPassKind::kGreg;
    greg_s1.sideband.frame_pointer_needed = false;
    greg_s1.sideband.saved_gpr_regnos = greg.sideband.saved_gpr_regnos;
    greg_s1.sideband.reg_renumber = greg.sideband.reg_renumber;
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(greg_s1, o2_sched1);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    ctx->BeginFunction("verify_lowering_only_sched1_pos");
    hooks->ApplyCompilationProfile(o2_sched1);
    regclass_init();
    const SubfunctionBoundarySnapshot after_sched1 =
        hooks->ExecuteSubfunctionBoundary(SubfunctionId::kScheduleBlockSched1, *lifted, {},
                                          o2_sched1.optimize_level, o2_sched1.c_flags);
    EXPECT_EQ(lifted->sideband.reg_live_length.at(80),
              after_sched1.post_state.sideband.reg_live_length.at(80));
    RtlControlFlowGraph pre_ga = after_sched1.post_state;
    pre_ga.sideband.frame_pointer_needed = false;
    pre_ga.sideband.reg_renumber = lifted->sideband.reg_renumber;
    const SubfunctionBoundarySnapshot after_ga = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, pre_ga, {}, o2_sched1.optimize_level, o2_sched1.c_flags);
    ASSERT_TRUE(after_ga.post_state.sideband.reg_renumber.contains(80))
        << "n_refs[80]=" << lifted->sideband.reg_n_refs.at(80)
        << " n_refs[90]=" << lifted->sideband.reg_n_refs.at(90)
        << " len[80]=" << after_sched1.post_state.sideband.reg_live_length.at(80)
        << " len[90]=" << after_sched1.post_state.sideband.reg_live_length.at(90);
    EXPECT_EQ(after_ga.post_state.sideband.reg_renumber.at(80), 30);
    const auto it90 = after_ga.post_state.sideband.reg_renumber.find(90);
    EXPECT_TRUE(it90 == after_ga.post_state.sideband.reg_renumber.end() || it90->second < 0);
  }

  // Negative: when `r90` carries `REG_EQUIV` with `raw_refs == 3`, lowering must
  // NEVER drop `reg_n_refs[90]` to `<= 2` (crossing `reload1.c:reg_equiv_init`).
  {
    const RtlControlFlowGraph greg = build_cfg(/*v_has_reg_equiv=*/true);
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(greg, o2_sched1);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    ASSERT_TRUE(lifted->sideband.reg_n_refs.contains(90));
    EXPECT_GT(lifted->sideband.reg_n_refs.at(90), 2);
  }
}

TEST_F(InvertGlobalAllocTest, MultiSetRegEquivNotDoubledAndMdOnlyScratchExcludedFromSpillNeed) {
  // Part 1 (`local-alloc.c:1019-1022, 1049-1064` `update_equiv_regs`): only
  // single-set pseudos (`reg_n_sets[regno] == 1`) with `REG_EQUIV` have their
  // `reg_live_length` doubled; a multi-set pseudo (`reg_n_sets[regno] == 2`)
  // carrying `REG_EQUIV` on one set is NOT doubled, so odd live length stays
  // odd while single-set `REG_EQUIV` stays even.
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  auto run_equiv_sets = [&](bool multi_set) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 31};
    cfg.sideband.reg_renumber[72] = 16;
    cfg.sideband.max_regno = 73;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly(
        "(set (reg:SI 72) (mem:SI (symbol_ref:SI (\"g_eq\")))) "
        "(expr_list:REG_EQUIV (mem:SI (symbol_ref:SI (\"g_eq\"))) (nil))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 72) (const_int 1)))");
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ExtFn\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    if (multi_set) {
      b1.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int 2)))");
    }
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    // Seed an odd `reg_live_length[72] = 5`: single-set `REG_EQUIV` must round
    // up to even (`6`), while multi-set `REG_EQUIV` preserves odd (`5`).
    cfg.sideband.reg_live_length[72] = 5;
    cfg.sideband.reg_n_sets[72] = multi_set ? 2 : 1;
    return InvertGlobalAlloc(cfg, o2_mips1);
  };

  const auto single_set_res = run_equiv_sets(/*multi_set=*/false);
  ASSERT_TRUE(single_set_res.ok()) << single_set_res.status();
  ASSERT_TRUE(single_set_res->sideband.reg_live_length.contains(72));
  EXPECT_EQ(single_set_res->sideband.reg_live_length.at(72) % 2, 0)
      << "single-set REG_EQUIV live length=" << single_set_res->sideband.reg_live_length.at(72);

  const auto multi_set_res = run_equiv_sets(/*multi_set=*/true);
  ASSERT_TRUE(multi_set_res.ok()) << multi_set_res.status();
  ASSERT_TRUE(multi_set_res->sideband.reg_live_length.contains(72));
  EXPECT_EQ(multi_set_res->sideband.reg_live_length.at(72) % 2, 1)
      << "multi-set REG_EQUIV live length=" << multi_set_res->sideband.reg_live_length.at(72);

  // Part 2 (`config/mips/mips.md:834-1482, 986-1148` + `sched.c:4946-4947` +
  // `reload1.c:3606-3712`): direct targeted positive + negative tests for
  // (a) `ComputeMaxReloadSpillHardRegs` `MD_REGS`-only scratch exclusion
  //     (`smulsi3_highpart` `PARALLEL` scratches vs non-MD `GR_REGS` scratch),
  // (b) `BumpInvertedGlobalReloadPairs` Tier 2 locked-length re-reconciliation
  //     under `-O2` `RunsSched1()` (positive: re-reconciles `p75`/`p76` with
  //     every positive CFG `reg_live_length` locked and strict spill prefix
  //     un-inverted; negative: rolls back to Tier 3 live-length scaling when
  //     re-reconciliation would re-invert the strict prefix).
  {
    enum class ScratchKind { kMdOnlyHighpart, kGrScratch };
    auto build_strict_prefix_cfg = [](ScratchKind scratch_kind, bool force_prefix_reinversion) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kGreg;
      cfg.sideband.frame_size_bytes = 8;
      cfg.sideband.outgoing_args_size = 16;
      cfg.sideband.frame_pointer_needed = true;
      cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};

      // 6 call-crossing callee-saved globals on `$s0..$s5` (`16..21`):
      //   p72 ($s0=16, 4 refs, len=3 -> prio 2666, never bumped, lo_idx=0)
      //   p73 ($s1=17, 6 refs, len=21 -> raised to 14, prio 2000, lo_idx=1)
      //   p74 ($s2=18, 22 refs, len=45 -> prio 1955; or 10 refs when force_prefix_reinversion)
      //   p76 ($s3=19, 10 refs, len=48 -> natural prio 625)
      //   p75 ($s4=20, 7 refs, len=26 -> natural prio 538; bumped to 14 -> prio 1615)
      //   p77 ($s5=21, 7 refs, len=28 -> natural prio 500; bumped to 14 -> prio 1500,
      //        which prevents lowering `p75` below `p76` (`875`) during Tier 2
      //        `retry_reconcile`, forcing `p76` up to `20` (`prio 1666 < 1955`)
      //        with EVERY positive CFG `reg_live_length` preserved locked!).
      cfg.sideband.reg_renumber[72] = 16;
      cfg.sideband.reg_renumber[73] = 17;
      cfg.sideband.reg_renumber[74] = 18;
      cfg.sideband.reg_renumber[76] = 19;
      cfg.sideband.reg_renumber[75] = 20;
      cfg.sideband.reg_renumber[77] = 21;

      const int spilled_p = 79;
      cfg.sideband.reg_renumber[spilled_p] = -1;
      cfg.sideband.spill_slots.push_back(RtlSpillSlotInfo{
          .frame_offset = 0,
          .byte_size = 4,
          .recovered_pseudo_regno = spilled_p,
          .mode = RtlMachineMode::kSi,
      });

      int next_p = 80;
      std::vector<int> fillers;
      for (int hr = 5; hr <= 25; ++hr) {
        if (hr >= 16 && hr <= 21) continue;
        cfg.sideband.reg_renumber[next_p] = hr;
        fillers.push_back(next_p++);
      }
      // Separate low-priority call-crossing globals on `$s6..$s7` (`22..23`)
      // born after the high-ref single-block fillers die, so `22..23` are
      // occupied across `B0 -> B1` with `prio ~ 33 << p77` while keeping
      // `orig_uses[22..23] >= 32`.
      std::vector<int> cs_fillers;
      for (int hr : {22, 23}) {
        cfg.sideband.reg_renumber[next_p] = hr;
        cs_fillers.push_back(next_p++);
      }
      cfg.sideband.max_regno = next_p + 1;

      RtlBasicBlock b0;
      b0.id = 0;
      b0.successors = {1};
      b0.AddPatternOnly("(set (reg:SI 2 v0) (reg:SI 4 a0))");
      b0.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 4 a0) (const_int 1)))");
      b0.AddPatternOnly("(set (reg:SI 79) (reg:SI 4 a0))");
      if (scratch_kind == ScratchKind::kMdOnlyHighpart) {
        b0.AddPatternOnly(
            "(parallel[ (set (reg:SI 2 v0) (truncate:SI (lshiftrt:DI "
            "(mult:DI (sign_extend:DI (reg:SI 4 a0)) (sign_extend:DI (reg:SI 3 v1))) "
            "(const_int 32)))) (clobber (scratch:SI)) (clobber (scratch:SI)) ] )");
      } else {
        b0.AddPatternOnly(
            "(parallel[ (set (reg:SI 2 v0) (ffs:SI (reg:SI 4 a0))) "
            "(clobber (scratch:SI)) (clobber (scratch:SI)) ] )");
      }

      // Single-block fillers exhaust `GR_REGS` (`free_gr == 0`) with high refs
      // BEFORE `p72..p76` are born so fillers never inflate their lengths.
      for (int fp : fillers) {
        b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 4 a0))", fp));
        for (int j = 0; j < 15; ++j) {
          b0.AddPatternOnly(absl::StrFormat(
              "(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int %d)))", fp, fp, j + 1));
        }
        b0.AddPatternOnly(
            absl::StrFormat("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI %d))) "
                            "(expr_list:REG_DEAD (reg:SI %d) (nil))",
                            fp, fp));
      }
      for (int fp : cs_fillers) {
        b0.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 4 a0))", fp));
      }

      // In `force_prefix_reinversion` mode, birth `p73` ($s1=17, 6 refs) BEFORE
      // `p74` ($s2=18, 10 refs) so `live_length[73] > live_length[74]`: beating
      // `p74` requires `refs[73] > refs[74]`, so Tier 2 re-reconciliation
      // re-inverts `$s1 > $s2` and rolls back to Tier 3 live-length scaling.
      if (force_prefix_reinversion) {
        b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 5)))");
        for (int k = 0; k < 4; ++k) {
          b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 73)))");
        }
      }

      // Birth `p74` ($s2=18, 20 refs, `len ~ 48`, `prio ~ 1666`) and `p76`
      // ($s3=19, 10 refs, `len ~ 44`, `prio ~ 681`) early, then `p77` ($s5=21,
      // 7 refs, `len ~ 27`, `prio ~ 518`), `p75` ($s4=20, 7 refs, `len ~ 26`,
      // `prio ~ 538`), `p73` ($s1=17, 6 refs, `len ~ 24`, `prio ~ 500` -> lowest,
      // raised to 14 `prio ~ 1750`), and `p72` ($s0=16, 4 refs, `len = 3`,
      // `prio = 2666`, never bumped).
      // Tier 2 bumps `p75`/`p77`->14 (`1615`/`1555`) and `retry_reconcile` raises
      // `p76`->18 (`1636 < 1666`), preserving EVERY locked `reg_live_length`!
      b0.AddPatternOnly("(set (reg:SI 74) (plus:SI (reg:SI 4 a0) (const_int 2)))");
      const int p74_b0_adds = force_prefix_reinversion ? 4 : 9;
      for (int k = 0; k < p74_b0_adds; ++k) {
        b0.AddPatternOnly(
            absl::StrFormat("(set (reg:SI 74) (plus:SI (reg:SI 74) (const_int %d)))", k + 1));
      }
      for (int k = p74_b0_adds; k < 9; ++k) {
        b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
      }
      // Birth `p76` ($s3=19, 10 refs, `len ~ 44`).
      b0.AddPatternOnly("(set (reg:SI 76) (plus:SI (reg:SI 4 a0) (const_int 3)))");
      for (int k = 0; k < 4; ++k) {
        b0.AddPatternOnly(
            absl::StrFormat("(set (reg:SI 76) (plus:SI (reg:SI 76) (const_int %d)))", k + 1));
      }
      for (int k = 0; k < 10; ++k) {
        b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
      }
      // Birth `p77` ($s5=21, 7 refs, `len ~ 27`), then `p75` ($s4=20, 7 refs, `len ~ 26`).
      b0.AddPatternOnly("(set (reg:SI 77) (plus:SI (reg:SI 4 a0) (const_int 7)))");
      b0.AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 4 a0) (const_int 4)))");
      for (int k = 0; k < 5; ++k) {
        b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 77)))");
      }
      for (int k = 0; k < 5; ++k) {
        b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 75)))");
      }
      if (!force_prefix_reinversion) {
        // Birth `p73` ($s1=17, 6 refs, `len ~ 24`): lowest priority (`500`),
        // raised to `14` (`prio 1750 > p74`'s 1666, `< p72`'s 2666).
        b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 5)))");
        for (int k = 0; k < 4; ++k) {
          b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 73)))");
        }
      } else {
        for (int k = 0; k < 5; ++k) {
          b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
        }
      }
      for (int k = 0; k < 8; ++k) {
        b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
      }
      // Birth `p72` ($s0=16, 4 refs, `len = 3`) at tail of `B0` (`prio = 2666`).
      b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 6)))");
      b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int 1)))");
      b0.SyncRtlInsnsFromInstructions();

      RtlBasicBlock b1;
      b1.id = 1;
      b1.has_label = true;
      b1.predecessors = {0};
      b1.AddPatternOnly(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"ExtFn\"))) (const_int 16)) "
          "(clobber (reg:SI 31 ra)) ] )");
      b1.AddPatternOnly(
          "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 72))) "
          "(expr_list:REG_DEAD (reg:SI 72) (nil))");
      b1.AddPatternOnly(
          "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 75))) "
          "(expr_list:REG_DEAD (reg:SI 75) (nil))");
      b1.AddPatternOnly(
          "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 77))) "
          "(expr_list:REG_DEAD (reg:SI 77) (nil))");
      for (int k = 0; k < 7; ++k) {
        b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
      }
      b1.AddPatternOnly(
          "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 73))) "
          "(expr_list:REG_DEAD (reg:SI 73) (nil))");
      b1.AddPatternOnly(
          "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 76))) "
          "(expr_list:REG_DEAD (reg:SI 76) (nil))");
      b1.AddPatternOnly(
          "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 74))) "
          "(expr_list:REG_DEAD (reg:SI 74) (nil))");
      for (int fp : cs_fillers) {
        b1.AddPatternOnly(
            absl::StrFormat("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI %d))) "
                            "(expr_list:REG_DEAD (reg:SI %d) (nil))",
                            fp, fp));
      }
      b1.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 79))) "
          "(expr_list:REG_DEAD (reg:SI 79) (nil))");
      b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
      b1.SyncRtlInsnsFromInstructions();

      cfg.rpo_blocks = {std::move(b0), std::move(b1)};
      return cfg;
    };

    // (a) `MD_REGS`-only scratch (`smulsi3_highpart`): `max_spill_hard_regs[1] == 1`,
    // so `lo_idx == 1` (`$s1`) is outside the strict prefix -> `p75` stays unbumped
    // at 7 refs and every positive CFG `reg_live_length` stays locked.
    const RtlControlFlowGraph md_cfg =
        build_strict_prefix_cfg(ScratchKind::kMdOnlyHighpart, /*force_prefix_reinversion=*/false);
    const absl::StatusOr<RtlControlFlowGraph> md_lifted = InvertGlobalAlloc(md_cfg, o2_mips1);
    ASSERT_TRUE(md_lifted.ok()) << md_lifted.status();

    // (b) Non-MD `GR_REGS` scratch (`max_spill_hard_regs[1] == 2`): `lo_idx == 1`
    // (`$s1`) enters the strict prefix; Tier 1 fails (`p75` steals `$s3`), and
    // Tier 2 locked-length re-reconciliation succeeds, raising BOTH `p75` and
    // `p76` with strict prefix un-inverted (`refs[73] <= refs[75] <= refs[76]`)
    // while keeping EVERY positive CFG `reg_live_length` locked!
    const RtlControlFlowGraph gr_cfg =
        build_strict_prefix_cfg(ScratchKind::kGrScratch, /*force_prefix_reinversion=*/false);
    const absl::StatusOr<RtlControlFlowGraph> gr_lifted = InvertGlobalAlloc(gr_cfg, o2_mips1);
    ASSERT_TRUE(gr_lifted.ok()) << gr_lifted.status();
    EXPECT_EQ(md_lifted->sideband.reg_n_refs.at(75), 7);
    EXPECT_GT(gr_lifted->sideband.reg_n_refs.at(75), 7);
    EXPECT_GE(gr_lifted->sideband.reg_n_refs.at(75), gr_lifted->sideband.reg_n_refs.at(73));
    EXPECT_GT(gr_lifted->sideband.reg_n_refs.at(76), 10);
    for (int p : {72, 73, 74, 75, 76, 77}) {
      EXPECT_EQ(gr_lifted->sideband.reg_live_length.at(p),
                md_lifted->sideband.reg_live_length.at(p))
          << "Tier 2 must preserve locked reg_live_length for p=" << p
          << " (gr_refs=" << gr_lifted->sideband.reg_n_refs.at(p)
          << " md_refs=" << md_lifted->sideband.reg_n_refs.at(p) << ")";
    }

    // (c) Negative contrast (`force_prefix_reinversion = true`): bumping `p74`
    // (`$s2`, 10 refs) forces `retry_reconcile` to bump `p73` (`$s1`) above `$s2`,
    // re-inverting the strict prefix -> under `-O2 -mips1` (`runs_sched1`,
    // `sched.c:4915-4947`), Tier 2 rolls back and `BumpInvertedGlobalReloadPairs`
    // MUST NOT scale positive CFG `reg_live_length[74]` (identically for both
    // `report_out == nullptr` and `&rep`), whereas under `-O2 -mips1
    // -fno-schedule-insns` (`!runs_sched1`), `reg_live_length[74]` scales cleanly.
    const RtlControlFlowGraph rb_cfg =
        build_strict_prefix_cfg(ScratchKind::kGrScratch, /*force_prefix_reinversion=*/true);
    const absl::StatusOr<RtlControlFlowGraph> rb_lifted = InvertGlobalAlloc(rb_cfg, o2_mips1);
    ASSERT_TRUE(rb_lifted.ok()) << rb_lifted.status();
    GlobalAllocReplayReport rb_rep;
    const absl::StatusOr<RtlControlFlowGraph> rb_lifted_rep =
        InvertGlobalAlloc(rb_cfg, o2_mips1, &rb_rep);
    ASSERT_TRUE(rb_lifted_rep.ok()) << rb_lifted_rep.status();
    EXPECT_EQ(rb_rep.primary_mismatches, 0);
    EXPECT_EQ(rb_lifted->sideband.reg_n_refs, rb_lifted_rep->sideband.reg_n_refs);
    EXPECT_EQ(rb_lifted->sideband.reg_live_length, rb_lifted_rep->sideband.reg_live_length);
    EXPECT_GT(rb_lifted->sideband.reg_n_refs.at(74), 10);
    EXPECT_EQ(rb_lifted->sideband.reg_live_length.at(74),
              md_lifted->sideband.reg_live_length.at(74));

    const CompilationProfile o2_mips1_no_s1{.optimize_level = 2,
                                            .c_flags = {"-O2", "-mips1", "-fno-schedule-insns"}};
    const absl::StatusOr<RtlControlFlowGraph> rb_lifted_no_s1 =
        InvertGlobalAlloc(rb_cfg, o2_mips1_no_s1);
    ASSERT_TRUE(rb_lifted_no_s1.ok()) << rb_lifted_no_s1.status();
    EXPECT_NE(rb_lifted_no_s1->sideband.reg_live_length.at(74),
              md_lifted->sideband.reg_live_length.at(74));

    auto ctx = std::make_unique<gcc_harness::GccContext>();
    auto hooks = std::make_unique<gcc_harness::FunctionHooks>(ctx.get());
    for (const auto& [name, lifted, prof] :
         std::vector<std::tuple<const char*, const RtlControlFlowGraph*, CompilationProfile>>{
             {"md_only_scratch", &*md_lifted, o2_mips1},
             {"gr_scratch_tier2_pos", &*gr_lifted, o2_mips1},
             {"gr_scratch_tier2_rollback", &*rb_lifted, o2_mips1},
             {"gr_scratch_no_sched1_scale", &*rb_lifted_no_s1, o2_mips1_no_s1}}) {
      ctx->BeginFunction(name);
      hooks->ApplyCompilationProfile(prof);
      regclass_init();
      const SubfunctionBoundarySnapshot snap = hooks->ExecuteSubfunctionBoundary(
          SubfunctionId::kGlobalAlloc, *lifted, {}, prof.optimize_level, prof.c_flags);
      EXPECT_EQ(snap.post_state.sideband.reg_renumber.at(72), 16) << name;
      EXPECT_EQ(snap.post_state.sideband.reg_renumber.at(73), 17) << name;
      EXPECT_EQ(snap.post_state.sideband.reg_renumber.at(74), 18) << name;
      EXPECT_EQ(snap.post_state.sideband.reg_renumber.at(76), 19) << name;
      EXPECT_EQ(snap.post_state.sideband.reg_renumber.at(75), 20) << name;
      EXPECT_EQ(snap.post_state.sideband.reg_renumber.at(77), 21) << name;
    }
  }
}

TEST_F(InvertGlobalAllocTest, ZeroMismatchDominancePrefCasesAndRequireExactZeroParity) {
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};

  // 2-block `kGreg` CFG exercising `HasZeroMismatchLowerRegDominance` with
  // `pref_has_hr == true` (`global.c:960-1071`, Case P2):
  //   - `p73` is born from `$5 a1` while `$4 a0` is still live -> `p73` has
  //     `copy_pref = {$5}` and conflicts with `$4`.
  //   - `p72` is born from `$4 a0` (after `$5` dies) and copied to `$5 a1` in
  //     `b1` (after `p73` dies) -> `p72` has `copy_pref = {$4, $5}` and
  //     conflicts with `{p73, $2}` (neither `$4` nor `$5`).
  auto build_pref_cfg = [](int p72_target, int p73_target) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 75;
    cfg.sideband.reg_renumber = {{72, p72_target}, {73, p73_target}};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 72))) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    b1.AddPatternOnly("(set (reg:SI 5 a1) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return cfg;
  };

  // Positive: `(p72 -> $4, p73 -> $5)` is achievable with 0 mismatches;
  // `HasZeroMismatchLowerRegDominance` must NOT falsely prune it, and live GCC
  // `kGlobalAlloc` reproduces both hard-reg assignments bit-for-bit.
  {
    const RtlControlFlowGraph cfg = build_pref_cfg(/*p72_target=*/4, /*p73_target=*/5);
    GlobalAllocReplayReport rep;
    const absl::StatusOr<RtlControlFlowGraph> with_rep = InvertGlobalAlloc(cfg, o2_mips1, &rep);
    ASSERT_TRUE(with_rep.ok()) << with_rep.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    EXPECT_EQ(rep.secondary_mismatches, 0);

    auto ctx = std::make_unique<gcc_harness::GccContext>();
    auto hooks = std::make_unique<gcc_harness::FunctionHooks>(ctx.get());
    ctx->BeginFunction("pref_dom_pos");
    hooks->ApplyCompilationProfile(o2_mips1);
    regclass_init();
    const SubfunctionBoundarySnapshot snap = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *with_rep, {}, o2_mips1.optimize_level, o2_mips1.c_flags);
    EXPECT_EQ(snap.post_state.sideband.reg_renumber.at(72), 4);
    EXPECT_EQ(snap.post_state.sideband.reg_renumber.at(73), 5);
  }

  // Negative (provably unavoidable dominance with `pref_has_hr == true` Case P2):
  // `p72` targets `$5` (in `copy_pref`), while `$4 < $5` is also in `p72`'s
  // `copy_pref` and never taken by `p73` (which conflicts with `$4`). Under
  // `global.c:960-1071`, `p72` always selects `$4`, so `(5, 3)` has
  // `primary_mismatches > 0` and live GCC assigns `p72 -> 4`.
  {
    const RtlControlFlowGraph cfg = build_pref_cfg(/*p72_target=*/5, /*p73_target=*/3);
    GlobalAllocReplayReport rep;
    const absl::StatusOr<RtlControlFlowGraph> with_rep = InvertGlobalAlloc(cfg, o2_mips1, &rep);
    ASSERT_TRUE(with_rep.ok()) << with_rep.status();
    EXPECT_GT(rep.primary_mismatches, 0);

    const absl::StatusOr<RtlControlFlowGraph> no_rep = InvertGlobalAlloc(cfg, o2_mips1, nullptr);
    ASSERT_TRUE(no_rep.ok()) << no_rep.status();
    auto ctx = std::make_unique<gcc_harness::GccContext>();
    auto hooks = std::make_unique<gcc_harness::FunctionHooks>(ctx.get());
    ctx->BeginFunction("pref_dom_neg");
    hooks->ApplyCompilationProfile(o2_mips1);
    regclass_init();
    const SubfunctionBoundarySnapshot snap = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *with_rep, {}, o2_mips1.optimize_level, o2_mips1.c_flags);
    EXPECT_EQ(snap.post_state.sideband.reg_renumber.at(72), 4);
  }
}

TEST_F(InvertGlobalAllocTest,
       SpilledConflictingAllocnoAbsorbsLowerRegWithoutFalsePrimaryDominance) {
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-Wa,-O2"},
  };

  // Regression for Bug 4A (`HasZeroMismatchLowerRegDominance`, `global.c:904-1120`):
  // `p72` targets `$3 (v1)` with `$2 (v0)` free and no hard-reg preference.
  // - Positive (`include_spilled_blocker == true`): conflicting spilled allocno
  //   `p73` (`target_hr == -1`) can legally absorb `$2 (v0)` before `p72` runs,
  //   achieving `(primary=0, secondary=1)` rather than `primary >= 1`.
  //   `HasZeroMismatchLowerRegDominance` must NOT falsely prune it.
  // - Negative (`include_spilled_blocker == false`): with `p73` absent, `$2` is
  //   guaranteed free for `p72`, so `primary_mismatches > 0` and live GCC assigns
  //   `p72 -> 2`.
  auto build_cfg = [](bool include_spilled_blocker) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = include_spilled_blocker ? 74 : 73;
    cfg.sideband.reg_renumber = {{72, 3}};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 72) (mem:SI (symbol_ref:SI (\"g_a\"))))");
    if (include_spilled_blocker) {
      b0.AddPatternOnly("(set (reg:SI 73) (mem:SI (symbol_ref:SI (\"g_b\"))))");
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_out_a\"))) (reg:SI 72)) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    if (include_spilled_blocker) {
      b1.AddPatternOnly(
          "(set (mem:SI (symbol_ref:SI (\"g_out_b\"))) (reg:SI 73)) "
          "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    }
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return cfg;
  };

  {
    const RtlControlFlowGraph cfg = build_cfg(/*include_spilled_blocker=*/true);
    GlobalAllocReplayReport rep;
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(cfg, o2_mips1, &rep);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(rep.primary_mismatches, 0);

    auto ctx = std::make_unique<gcc_harness::GccContext>();
    auto hooks = std::make_unique<gcc_harness::FunctionHooks>(ctx.get());
    ctx->BeginFunction("spilled_blocker_pos");
    hooks->ApplyCompilationProfile(o2_mips1);
    regclass_init();
    const SubfunctionBoundarySnapshot snap = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *lifted, {}, o2_mips1.optimize_level, o2_mips1.c_flags);
    EXPECT_EQ(snap.post_state.sideband.reg_renumber.at(72), 3);
  }
  {
    const RtlControlFlowGraph cfg = build_cfg(/*include_spilled_blocker=*/false);
    GlobalAllocReplayReport rep;
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(cfg, o2_mips1, &rep);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_GT(rep.primary_mismatches, 0);

    auto ctx = std::make_unique<gcc_harness::GccContext>();
    auto hooks = std::make_unique<gcc_harness::FunctionHooks>(ctx.get());
    ctx->BeginFunction("spilled_blocker_neg");
    hooks->ApplyCompilationProfile(o2_mips1);
    regclass_init();
    const SubfunctionBoundarySnapshot snap = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *lifted, {}, o2_mips1.optimize_level, o2_mips1.c_flags);
    EXPECT_EQ(snap.post_state.sideband.reg_renumber.at(72), 2);
  }
}

TEST_F(InvertGlobalAllocTest, PartitionChangeEvictionPreferenceRescuesLowerRegDominance) {
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-Wa,-O2"},
  };

  // Regression for Bug 4B (`allow_partition_changes == true`,
  // `ReconstructLocalAllocEvictions` + `global.c:808` `set_preference`):
  // - `p74..p81` are call-crossing multi-block globals `{B0, B1}` occupying
  //   every callee-saved GPR `$16..$23` (`p74 -> $16`, `p75..p81 -> $17..$23`).
  // - `p73` is a single-block spilled pseudo in `B1` (`target_hr == -1`), live
  //   across the call alongside `p74..p81`.
  // - After `p74..p81` die in `B1`, `(set (reg:SI 72) (reg:SI 73))` births
  //   multi-block global `p72` (`{B1, B2}`, `target_hr == 23`), which does NOT
  //   conflict with `$2 (v0)` or `p73` or `p81`.
  // - Positive (`copy_from_evicted == true`): pre-eviction, `p72` has no
  //   hard-reg preference for `$23` while `$2` is free; post-eviction,
  //   `ReconstructLocalAllocEvictions` places `p73` in `local_reg_renumber[73]
  //   = 23` (evicted by `p81` in descending `global.c:1107` order), which
  //   injects `copy_pref = {$23}` onto `p72` and lets `p72` reach `$23` with 0
  //   primary mismatches. Under `allow_partition_changes == true`,
  //   `HasZeroMismatchLowerRegDominance` must use `PartitionInvariantPrefSummary`
  //   and NOT falsely reject this CFG.
  // - Negative (`copy_from_evicted == false`): when `p72` is loaded from memory
  //   instead of copied from `p73`, no eviction preference can reach `$23`, so
  //   `$2` still dominates `p72` (`primary_mismatches > 0`, live GCC assigns
  //   `p72 -> 2`).
  auto build_cfg = [](bool copy_from_evicted) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.max_regno = 82;
    cfg.sideband.reg_renumber = {
        {72, 23}, {74, 16}, {75, 17}, {76, 18}, {77, 19}, {78, 20}, {79, 21}, {80, 22}, {81, 23},
    };

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    for (int i = 0; i < 8; ++i) {
      b0.AddPatternOnly(absl::StrCat(
          "(set (reg:SI ", 74 + i, ") (mem:SI (plus:SI (reg:SI 4 a0) (const_int ", i * 4, "))))"));
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly(
        "(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 99))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b1.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_fn\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    for (int i = 0; i < 8; ++i) {
      b1.AddPatternOnly(absl::StrCat("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int ", 16 + i * 4,
                                     "))) (reg:SI ", 74 + i, ")) (expr_list:REG_DEAD (reg:SI ",
                                     74 + i, ") (nil))"));
    }
    if (copy_from_evicted) {
      b1.AddPatternOnly("(set (reg:SI 72) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))");
    } else {
      b1.AddPatternOnly(
          "(set (mem:SI (symbol_ref:SI (\"g_sink_73\"))) (reg:SI 73)) "
          "(expr_list:REG_DEAD (reg:SI 73) (nil))");
      b1.AddPatternOnly("(set (reg:SI 72) (mem:SI (symbol_ref:SI (\"g_in_72\"))))");
    }
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_out_72\"))) (reg:SI 72)) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return cfg;
  };

  {
    const RtlControlFlowGraph cfg = build_cfg(/*copy_from_evicted=*/true);
    GlobalAllocReplayReport rep;
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(cfg, o2_mips1, &rep);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    EXPECT_EQ(rep.secondary_mismatches, 0);

    auto ctx = std::make_unique<gcc_harness::GccContext>();
    auto hooks = std::make_unique<gcc_harness::FunctionHooks>(ctx.get());
    ctx->BeginFunction("eviction_pref_rescue_pos");
    hooks->ApplyCompilationProfile(o2_mips1);
    regclass_init();
    const SubfunctionBoundarySnapshot snap = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *lifted, {}, o2_mips1.optimize_level, o2_mips1.c_flags);
    EXPECT_EQ(snap.post_state.sideband.reg_renumber.at(72), 23);
    EXPECT_EQ(snap.post_state.sideband.reg_renumber.at(81), 23);
    EXPECT_FALSE(snap.post_state.sideband.reg_renumber.contains(73));
  }
  {
    const RtlControlFlowGraph cfg = build_cfg(/*copy_from_evicted=*/false);
    GlobalAllocReplayReport rep;
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(cfg, o2_mips1, &rep);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_GT(rep.primary_mismatches, 0);

    auto ctx = std::make_unique<gcc_harness::GccContext>();
    auto hooks = std::make_unique<gcc_harness::FunctionHooks>(ctx.get());
    ctx->BeginFunction("eviction_pref_rescue_neg");
    hooks->ApplyCompilationProfile(o2_mips1);
    regclass_init();
    const SubfunctionBoundarySnapshot snap = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *lifted, {}, o2_mips1.optimize_level, o2_mips1.c_flags);
    EXPECT_EQ(snap.post_state.sideband.reg_renumber.at(72), 2);
  }
}

TEST_F(InvertGlobalAllocTest, MultiWordSpilledAndPostSuppressionPartitionChangesSoundness) {
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-mfp32", "-Wa,-O2"},
  };

  // Regression for Bug F3-5b-2(b):
  // - Two single-set `REG_EQUIV (MEM)` single-block spilled pseudos `p73, p83`
  //   (non-call-crossing in `B1`, so `L9054` genuinely suppresses both to
  //   `reg_live_length == -1` -> `m.suppressed_negative_live_pseudos`), plus
  //   two multi-block spilled pseudos `p84, p85` live across a second call in
  //   `B2` (disjoint from `p80 -> $22, p81 -> $23` so no priority order blocks
  //   them without local eviction on `$22, $23`):
  //   - Positive (`copy_from_spilled == true`): `p74..p79` hold `$16..$21`
  //     across both calls, `p80, p81` hold `$22, $23` across Call 1, and
  //     `p84, p85` steal `$22, $23` across Call 2 until
  //     `TryJointMultiRegLocalEviction` resurrects the suppressed
  //     `REG_EQUIV (MEM)` pseudos `p73 -> $22, p83 -> $23` (which block
  //     `p84, p85` and are evicted by `p80 -> $22, p81 -> $23`). Because
  //     `p72 -> $22, p82 -> $23` (`{B1, B2}`) copy from `p73, p83`, `set_preference`
  //     (`global.c:1535-1605`) warms `$22, $23` for `p72, p82`. Both
  //     `BuildPartitionInvariantPrefSummary` (`suppressed_negative_live_pseudos`)
  //     and `RefineLocalVsGlobalPartition` (evaluating unavoidable mismatches on
  //     pre-suppression `clean_pre_reconcile_cfg`) must avoid falsely pruning
  //     this CFG, so `InvertGlobalAlloc` reaches `0` primary mismatches and live
  //     GCC `kGlobalAlloc` assigns `p72 -> 22, p82 -> 23, p80 -> 22, p81 -> 23`
  //     and spills `p73, p83, p84, p85`.
  //   - Negative (`copy_from_spilled == false`): when `p72, p82` load from memory
  //     instead of copying `p73, p83`, `$2/$3` dominate `p72/p82`
  //     (`primary_mismatches > 0`, live GCC assigns `p72 -> 2, p82 -> 3`).
  auto build_cfg = [](bool copy_from_spilled) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.max_regno = 86;
    cfg.sideband.reg_renumber = {
        {72, 22}, {82, 23}, {74, 16}, {75, 17}, {76, 18},
        {77, 19}, {78, 20}, {79, 21}, {80, 22}, {81, 23},
    };

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    for (int i = 0; i < 8; ++i) {
      b0.AddPatternOnly(absl::StrCat(
          "(set (reg:SI ", 74 + i, ") (mem:SI (plus:SI (reg:SI 4 a0) (const_int ", i * 4, "))))"));
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_fn1\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    // Give `p74..p79` extra uses in `B1` so they outrank `p80, p81` and occupy `$16..$21`.
    for (int rep_i = 0; rep_i < 2; ++rep_i) {
      for (int i = 0; i < 6; ++i) {
        b1.AddPatternOnly(absl::StrCat("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int ",
                                       64 + rep_i * 24 + i * 4, "))) (reg:SI ", 74 + i, "))"));
      }
    }
    // Define non-call-crossing single-set `REG_EQUIV (MEM)` pseudos `p73, p83`
    // while `p80, p81` are still live so `p73, p83` conflict with `p80, p81`.
    b1.AddPatternOnly(
        "(set (reg:SI 73) (plus:SI (reg:SI 29 sp) (const_int 96))) "
        "(expr_list:REG_EQUIV (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 48))) (nil))");
    b1.AddPatternOnly(
        "(set (reg:SI 83) (plus:SI (reg:SI 29 sp) (const_int 100))) "
        "(expr_list:REG_EQUIV (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 52))) (nil))");
    // `p80, p81` die BEFORE `p84, p85` are defined (disjoint from `p84, p85`).
    b1.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 80)) "
        "(expr_list:REG_DEAD (reg:SI 80) (nil))");
    b1.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 81)) "
        "(expr_list:REG_DEAD (reg:SI 81) (nil))");
    // Define multi-block spilled `p84, p85` while `p73, p83` are still live so
    // `p73, p83` conflict with `p84, p85` too.
    b1.AddPatternOnly("(set (reg:SI 84) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    b1.AddPatternOnly("(set (reg:SI 85) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    if (copy_from_spilled) {
      b1.AddPatternOnly("(set (reg:SI 72) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))");
      b1.AddPatternOnly("(set (reg:SI 82) (reg:SI 83)) (expr_list:REG_DEAD (reg:SI 83) (nil))");
    } else {
      b1.AddPatternOnly(
          "(set (mem:SI (symbol_ref:SI (\"g_sink_73\"))) (reg:SI 73)) "
          "(expr_list:REG_DEAD (reg:SI 73) (nil))");
      b1.AddPatternOnly(
          "(set (mem:SI (symbol_ref:SI (\"g_sink_83\"))) (reg:SI 83)) "
          "(expr_list:REG_DEAD (reg:SI 83) (nil))");
      b1.AddPatternOnly("(set (reg:SI 72) (mem:SI (symbol_ref:SI (\"g_in_72\"))))");
      b1.AddPatternOnly("(set (reg:SI 82) (mem:SI (symbol_ref:SI (\"g_in_82\"))))");
    }
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_out_72\"))) (reg:SI 72)) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    b2.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_out_82\"))) (reg:SI 82)) "
        "(expr_list:REG_DEAD (reg:SI 82) (nil))");
    // Second call crossed by `p74..p79` and `p84, p85` (not by `p72, p82`).
    b2.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_fn2\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    for (int i = 0; i < 6; ++i) {
      b2.AddPatternOnly(absl::StrCat("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int ", 16 + i * 4,
                                     "))) (reg:SI ", 74 + i, ")) (expr_list:REG_DEAD (reg:SI ",
                                     74 + i, ") (nil))"));
    }
    b2.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 84)) "
        "(expr_list:REG_DEAD (reg:SI 84) (nil))");
    b2.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 85)) "
        "(expr_list:REG_DEAD (reg:SI 85) (nil))");
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return cfg;
  };

  {
    const RtlControlFlowGraph cfg = build_cfg(/*copy_from_spilled=*/true);
    GlobalAllocReplayReport rep;
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(cfg, o2_mips1, &rep);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    EXPECT_EQ(rep.secondary_mismatches, 0);

    auto ctx = std::make_unique<gcc_harness::GccContext>();
    auto hooks = std::make_unique<gcc_harness::FunctionHooks>(ctx.get());
    ctx->BeginFunction("equiv_spilled_partition_pos");
    hooks->ApplyCompilationProfile(o2_mips1);
    regclass_init();
    const SubfunctionBoundarySnapshot snap = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *lifted, {}, o2_mips1.optimize_level, o2_mips1.c_flags);
    EXPECT_EQ(snap.post_state.sideband.reg_renumber.at(72), 22);
    EXPECT_EQ(snap.post_state.sideband.reg_renumber.at(82), 23);
    EXPECT_EQ(snap.post_state.sideband.reg_renumber.at(80), 22);
    EXPECT_EQ(snap.post_state.sideband.reg_renumber.at(81), 23);
    EXPECT_FALSE(snap.post_state.sideband.reg_renumber.contains(73));
    EXPECT_FALSE(snap.post_state.sideband.reg_renumber.contains(83));
    EXPECT_FALSE(snap.post_state.sideband.reg_renumber.contains(84));
    EXPECT_FALSE(snap.post_state.sideband.reg_renumber.contains(85));
  }
  {
    const RtlControlFlowGraph cfg = build_cfg(/*copy_from_spilled=*/false);
    GlobalAllocReplayReport rep;
    const absl::StatusOr<RtlControlFlowGraph> lifted = InvertGlobalAlloc(cfg, o2_mips1, &rep);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_GT(rep.primary_mismatches, 0);

    auto ctx = std::make_unique<gcc_harness::GccContext>();
    auto hooks = std::make_unique<gcc_harness::FunctionHooks>(ctx.get());
    ctx->BeginFunction("equiv_spilled_partition_neg");
    hooks->ApplyCompilationProfile(o2_mips1);
    regclass_init();
    const SubfunctionBoundarySnapshot snap = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *lifted, {}, o2_mips1.optimize_level, o2_mips1.c_flags);
    EXPECT_EQ(snap.post_state.sideband.reg_renumber.at(72), 2);
    EXPECT_EQ(snap.post_state.sideband.reg_renumber.at(82), 3);
  }
}

TEST(InvertGlobalAllocUnitTest, PreservesPerPseudoUpstreamCombineStaleRefFloors) {
  // Mirrors `combine.c:55-58` (`reg_n_refs` not decremented when `combine`
  // folds an expression to fewer insns): `InheritCombineStaleRefFloors`
  // preserves per-pseudo upstream `base_greg_cfg.sideband.reg_n_refs[p]` floors
  // above static liveness refs for allocated pseudos, even if an unrelated
  // allocated pseudo has a lower upstream ref count due to loop-depth weighting
  // (positive). When `base_greg_cfg.sideband.reg_n_refs` is empty (stripped) or
  // `p` is unallocated, static `reg_n_refs` is used (negative).
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  auto make_cfg = [&]() {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 31};
    cfg.sideband.max_regno = 74;
    cfg.sideband.reg_renumber[72] = 16;
    cfg.sideband.reg_renumber[73] = 17;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 73))) "
        "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 73) (nil)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return cfg;
  };

  // Positive 1: upstream stale-ref floor `reg_n_refs[72] = 5` (static = 2) is preserved.
  {
    RtlControlFlowGraph cfg = make_cfg();
    cfg.sideband.reg_n_refs[72] = 5;
    cfg.sideband.reg_n_refs[73] = 2;
    GlobalAllocReplayReport rep;
    const auto lifted = InvertGlobalAlloc(cfg, o1_prof, &rep);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    EXPECT_GE(lifted->sideband.reg_n_refs.at(72), 5);
  }

  // Positive 2: an unrelated allocated pseudo with lower upstream `reg_n_refs`
  // (`73 -> 1 < static 2`) does NOT drop `72`'s valid stale-ref floor (`5`).
  {
    RtlControlFlowGraph cfg = make_cfg();
    cfg.sideband.reg_n_refs[72] = 5;
    cfg.sideband.reg_n_refs[73] = 1;
    GlobalAllocReplayReport rep;
    const auto lifted = InvertGlobalAlloc(cfg, o1_prof, &rep);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    EXPECT_GE(lifted->sideband.reg_n_refs.at(72), 5);
    EXPECT_EQ(lifted->sideband.reg_n_refs.at(73), 2);
  }

  // Negative: sideband-stripped (`reg_n_refs` empty) computes exact static 2.
  {
    RtlControlFlowGraph cfg = make_cfg();
    GlobalAllocReplayReport rep;
    const auto lifted = InvertGlobalAlloc(cfg, o1_prof, &rep);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    EXPECT_EQ(lifted->sideband.reg_n_refs.at(72), 2);
  }
}

TEST(InvertGlobalAllocUnitTest, SeedUnavoidableLocalAllocEvictionPreservesExactGlobalAllocation) {
  // Mirrors `local-alloc.c:1520-1565` + `global.c:1102-1157`: when a single-block
  // call-crossing local pseudo `p73` is spilled in `.greg` (`reg_renumber` omits
  // `p73`) only because `local_alloc` initially placed `p73` in `$16 s0` (with
  // `$17..$23` and `$30` occupied by 8 higher-priority call-crossing globals
  // `p74..p81`) and `global_alloc` later evicted `p73` to place a conflicting
  // multi-block call-crossing global `p72` in `$16 s0`,
  // `SeedUnavoidableLocalAllocEvictions` seeds `p73 -> $16` in the `.lreg`
  // output so live GCC `global_alloc` reproduces `p72 -> $16` and
  // `p73 -> spilled` with zero mismatches (positive). When `p73` does NOT
  // conflict with `p72`, `p73` stays un-evicted (`$16`) in `.lreg` (negative).
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  auto build_cfg = [&](bool p73_spilled_by_p72) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.sideband.max_regno = 81;
    cfg.sideband.reg_renumber[72] = 16;
    for (int i = 0; i < 7; ++i) {
      cfg.sideband.reg_renumber[74 + i] = 17 + i;
    }
    if (!p73_spilled_by_p72) {
      cfg.sideband.reg_renumber[73] = 16;
    }

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    // 7 higher-priority multi-block call-crossing globals occupying `$17..$23`.
    for (int i = 0; i < 7; ++i) {
      b0.AddPatternOnly(absl::StrCat("(set (reg:SI ", 74 + i,
                                     ") (mem:SI (plus:SI (reg:SI 29 sp) (const_int ", 16 + i * 4,
                                     "))))"));
      b0.AddPatternOnly(absl::StrCat("(set (reg:SI ", 74 + i, ") (plus:SI (reg:SI ", 74 + i,
                                     ") (const_int 1)))"));
    }
    if (p73_spilled_by_p72) {
      // `p72` (global, `$16`) conflicts with `p73` (local across call in `B0`),
      // and has higher refs so `global_alloc` evicts `p73` from `$16`.
      b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
      b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int 2)))");
      b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 5 a1) (const_int 3)))");
      b0.AddPatternOnly(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee0\"))) (const_int 16)) "
          "(clobber (reg:SI 31 ra)) ] )");
      b0.AddPatternOnly(
          "(set (mem:SI (symbol_ref:SI (\"g_sink73\"))) (reg:SI 73)) "
          "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    } else {
      // `p73` dies before `p72` is born -> disjoint, both share `$16`.
      b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 5 a1) (const_int 3)))");
      b0.AddPatternOnly(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee0\"))) (const_int 16)) "
          "(clobber (reg:SI 31 ra)) ] )");
      b0.AddPatternOnly(
          "(set (mem:SI (symbol_ref:SI (\"g_sink73\"))) (reg:SI 73)) "
          "(expr_list:REG_DEAD (reg:SI 73) (nil))");
      b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee1\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    for (int i = 0; i < 7; ++i) {
      b1.AddPatternOnly(absl::StrCat("(set (mem:SI (symbol_ref:SI (\"g_o", i, "\"))) (reg:SI ",
                                     74 + i, ")) (expr_list:REG_DEAD (reg:SI ", 74 + i,
                                     ") (nil))"));
    }
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return cfg;
  };

  {
    const RtlControlFlowGraph cfg = build_cfg(/*p73_spilled_by_p72=*/true);
    GlobalAllocReplayReport rep;
    const auto lifted = InvertGlobalAlloc(cfg, o1_prof, &rep);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    EXPECT_EQ(rep.secondary_mismatches, 0);

    auto ctx = std::make_unique<gcc_harness::GccContext>();
    auto hooks = std::make_unique<gcc_harness::FunctionHooks>(ctx.get());
    ctx->BeginFunction("seed_unavoidable_local_eviction_pos");
    hooks->ApplyCompilationProfile(o1_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot snap = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *lifted, {}, o1_prof.optimize_level, o1_prof.c_flags);
    EXPECT_EQ(snap.post_state.sideband.reg_renumber.at(72), 16);
    EXPECT_FALSE(snap.post_state.sideband.reg_renumber.contains(73));
  }
  {
    const RtlControlFlowGraph cfg = build_cfg(/*p73_spilled_by_p72=*/false);
    GlobalAllocReplayReport rep;
    const auto lifted = InvertGlobalAlloc(cfg, o1_prof, &rep);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    EXPECT_EQ(lifted->sideband.reg_renumber.at(73), 16);
  }
}

TEST_F(InvertGlobalAllocTest, RestoreSched1StaleCallsCrossedForMultiBlockSpilledPseudo) {
  // Mirrors `sched.c:4949-4964` (`schedule_insns`), `global.c:922-927`, and
  // `global.c:1083-1095` (`CALLER_SAVE_PROFITABLE`): when `sched1` sinks a
  // multi-block global pseudo's def past a `CALL_INSN` in the same basic block,
  // `sched.c:4962-4964` refuses to zero `reg_n_calls_crossed[p]` because
  // `reg_basic_block[p] == REG_BLOCK_GLOBAL`. With all callee-saved FPRs
  // (`$f20..$f30`) occupied and call-used `$f10` free, `InvertGlobalAlloc`
  // restores `reg_n_calls_crossed[p] >= 1` so real GCC `kGlobalAlloc` spills `p`,
  // while refusing to fabricate `reg_n_calls_crossed` when no block referencing
  // `p` contains a `CALL_INSN`.
  const CompilationProfile o2_mips1{2, {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}, {}};

  auto build_cfg = [](bool include_call_before_def, bool def_is_nonreadonly_mem,
                      bool const_call = false, bool def_is_volatile = false) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = !include_call_before_def;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 80;
    // Occupy all 6 callee-saved even FPRs (`$f20..$f30` = `52..62`) with multi-block
    // `DF` pseudos `72..77` live across `B0 -> B1`, leaving call-used `$f10` (`42`)
    // free. Target pseudo `78` (`SF`) is unallocated (`-1`, absent from `reg_renumber`).
    cfg.sideband.reg_renumber = {
        {72, 52}, {73, 54}, {74, 56}, {75, 58}, {76, 60}, {77, 62},
    };
    cfg.rpo_blocks.resize(2);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:DF 72) (mem:DF (plus:SI (reg:SI 4 a0) (const_int 0))))");
    b0.AddPatternOnly("(set (reg:DF 73) (mem:DF (plus:SI (reg:SI 4 a0) (const_int 8))))");
    b0.AddPatternOnly("(set (reg:DF 74) (mem:DF (plus:SI (reg:SI 4 a0) (const_int 16))))");
    b0.AddPatternOnly("(set (reg:DF 75) (mem:DF (plus:SI (reg:SI 4 a0) (const_int 24))))");
    b0.AddPatternOnly("(set (reg:DF 76) (mem:DF (plus:SI (reg:SI 4 a0) (const_int 32))))");
    b0.AddPatternOnly("(set (reg:DF 77) (mem:DF (plus:SI (reg:SI 4 a0) (const_int 40))))");
    if (include_call_before_def) {
      RtlInsn call_insn;
      call_insn.canonical_pattern =
          const_call
              ? "(parallel/u[ (call (mem:SI (symbol_ref:SI (\"PureBarrier\"))) (const_int 0)) "
                "(clobber (reg:SI 31 ra)) ] )"
              : "(parallel[ (call (mem:SI (symbol_ref:SI (\"ExtBarrier\"))) (const_int 0)) "
                "(clobber (reg:SI 31 ra)) ] )";
      call_insn.has_explicit_call_fusage = true;
      b0.AddInsn(std::move(call_insn));
    }
    // `r78` is defined AFTER the call in `B0` (modeling `sched1` sinking its def)
    // and consumed in `B1` (making `r78` multi-block `REG_BLOCK_GLOBAL` with 0
    // post-`sched1` calls crossed). Only a pure-register (or readonly) def can
    // cross a non-const call under `sched.c:2251-2257`, and volatile barriers
    // cannot cross even a `const` (`/u`) call (`sched.c:4949-4964`).
    b0.AddPatternOnly(
        def_is_volatile ? "(set (reg:SF 78) (mem/v:SF (plus:SI (reg:SI 4 a0) (const_int 48))))"
                        : (def_is_nonreadonly_mem
                               ? "(set (reg:SF 78) (mem:SF (plus:SI (reg:SI 4 a0) (const_int 48))))"
                               : "(set (reg:SF 78) (abs:SF (reg:SF 44 $f12)))"));
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 5 a1) (const_int 0))) (reg:DF 72))");
    b1.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 5 a1) (const_int 8))) (reg:DF 73))");
    b1.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 5 a1) (const_int 16))) (reg:DF 74))");
    b1.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 5 a1) (const_int 24))) (reg:DF 75))");
    b1.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 5 a1) (const_int 32))) (reg:DF 76))");
    b1.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 5 a1) (const_int 40))) (reg:DF 77))");
    b1.AddPatternOnly("(set (reg/i:SF 32 $f0) (reg:SF 78))");
    b1.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b1.SyncRtlInsnsFromInstructions();

    return cfg;
  };

  // Positive: `B0` has a call before `r78`'s pure `abs:SF` def ->
  // `InvertGlobalAlloc` restores `reg_n_calls_crossed[78] >= 1` and live GCC
  // `kGlobalAlloc` spills `r78`.
  {
    const RtlControlFlowGraph cfg =
        build_cfg(/*include_call_before_def=*/true, /*def_is_nonreadonly_mem=*/false);
    GlobalAllocReplayReport rep;
    const auto lifted = InvertGlobalAlloc(cfg, o2_mips1, &rep);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    EXPECT_EQ(rep.secondary_mismatches, 0);
    ASSERT_TRUE(lifted->sideband.reg_n_calls_crossed.contains(78));
    EXPECT_GE(lifted->sideband.reg_n_calls_crossed.at(78), 1);

    auto ctx = std::make_unique<gcc_harness::GccContext>();
    auto hooks = std::make_unique<gcc_harness::FunctionHooks>(ctx.get());
    ctx->BeginFunction("restore_sched1_stale_calls_crossed_pos");
    hooks->ApplyCompilationProfile(o2_mips1);
    regclass_init();
    const SubfunctionBoundarySnapshot snap = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *lifted, {}, o2_mips1.optimize_level, o2_mips1.c_flags);
    EXPECT_FALSE(snap.post_state.sideband.reg_renumber.contains(78))
        << snap.post_state.FormatSummary();
  }

  // Negative 1: no `CALL_INSN` in any block referencing `r78` ->
  // `InvertGlobalAlloc` must NOT fabricate stale `reg_n_calls_crossed[78] > 0`.
  {
    const RtlControlFlowGraph cfg =
        build_cfg(/*include_call_before_def=*/false, /*def_is_nonreadonly_mem=*/false);
    const auto lifted = InvertGlobalAlloc(cfg, o2_mips1);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const auto it = lifted->sideband.reg_n_calls_crossed.find(78);
    EXPECT_TRUE(it == lifted->sideband.reg_n_calls_crossed.end() || it->second == 0);
  }

  // Negative 2 (`sched.c:2251-2257`): non-readonly `MEM` load after a non-const
  // call cannot have been sunk across the call by `sched1` -> must NOT fabricate
  // stale `reg_n_calls_crossed[78] > 0`.
  {
    const RtlControlFlowGraph cfg =
        build_cfg(/*include_call_before_def=*/true, /*def_is_nonreadonly_mem=*/true);
    const auto lifted = InvertGlobalAlloc(cfg, o2_mips1);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const auto it = lifted->sideband.reg_n_calls_crossed.find(78);
    EXPECT_TRUE(it == lifted->sideband.reg_n_calls_crossed.end() || it->second == 0);
  }

  // Negative 3 (`sched.c:2251-2257, 4949-4964`): volatile `MEM` load after even
  // a `const` (`/u`) call is a non-memory scheduling barrier that `sched1`
  // cannot reorder across ANY call -> must NOT fabricate stale
  // `reg_n_calls_crossed[78] > 0`.
  {
    const RtlControlFlowGraph cfg = build_cfg(
        /*include_call_before_def=*/true, /*def_is_nonreadonly_mem=*/false,
        /*const_call=*/true, /*def_is_volatile=*/true);
    const auto lifted = InvertGlobalAlloc(cfg, o2_mips1);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const auto it = lifted->sideband.reg_n_calls_crossed.find(78);
    EXPECT_TRUE(it == lifted->sideband.reg_n_calls_crossed.end() || it->second == 0);
  }
}

TEST_F(InvertGlobalAllocTest, EnforceSpillSlotReloadHardRegOrderBumpsCompetingPairOnlyWhenSpilled) {
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  auto build_cfg = [&](bool include_spill_slot_on_p73) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_size_bytes = 48;
    cfg.sideband.max_regno = 75;
    // Pseudo `72` (`DImode`) lives in `$s2:$s3` (`18, 19`) with fewer static
    // refs than spilled `DImode` pseudo `73` in `$s4:$s5` (`20, 21`). Both
    // cross a call across two blocks so both are global allocnos.
    cfg.sideband.reg_renumber = {{72, 18}, {73, 20}, {74, 16}};
    if (include_spill_slot_on_p73) {
      cfg.sideband.spill_slots = {RtlSpillSlotInfo{
          .frame_offset = 16,
          .byte_size = 8,
          .recovered_pseudo_regno = 73,
          .mode = RtlMachineMode::kDi,
      }};
    }

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    // Give `73` (`$s4:$s5`, 20..21) a much longer live range than `72` (`$s2:$s3`,
    // 18..19) so `global_alloc` already orders `72` ahead of `73` with `refs[72] <
    // refs[73]` when `spill_slots` is empty; only `EnforceSpillSlotReloadHardRegOrder`
    // bumps `refs[72] > refs[73]` when `spill_slots` marks `73` as spilled.
    b0.AddPatternOnly("(set (reg:DI 73) (mem:DI (reg:SI 5 a1)))");
    b0.AddPatternOnly("(set (reg:SI 74) (reg:SI 6 a2))");
    b0.AddPatternOnly("(set (mem:DI (reg:SI 74)) (reg:DI 73))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 74) (const_int 8))) (reg:DI 73))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 74) (const_int 16))) (reg:DI 73))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 74) (const_int 24))) (reg:DI 73))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 74) (const_int 32))) (reg:DI 73))");
    b0.AddPatternOnly("(set (reg:DI 72) (mem:DI (reg:SI 4 a0)))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"ext_fn\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 74) (const_int 40))) (reg:DI 72))");
    b1.AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 73)) (expr_list:REG_DEAD (reg:DI 73) (nil))");
    b1.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return cfg;
  };

  // Positive: when `spill_slots` marks `73` (`$s4:$s5`, 20..21) as spilled,
  // `EnforceSpillSlotReloadHardRegOrder` (`reload1.c:1629-1742, 3445-3508`)
  // bumps competing non-spilled `DImode` pair owner `72` (`$s2:$s3`, 18..19)
  // so `reg_n_refs[72] > reg_n_refs[73]`, while keeping single-word `$s0` (`74`)
  // unchanged because `(16, 17)` is not a clean spilled-pair competitor.
  {
    const RtlControlFlowGraph pos_cfg = build_cfg(/*include_spill_slot_on_p73=*/true);
    const auto lifted = InvertGlobalAlloc(pos_cfg, o2_mips1);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    ASSERT_TRUE(lifted->sideband.reg_n_refs.contains(72));
    ASSERT_TRUE(lifted->sideband.reg_n_refs.contains(73));
    EXPECT_GT(lifted->sideband.reg_n_refs.at(72), lifted->sideband.reg_n_refs.at(73))
        << lifted->FormatSummary();
  }

  // Negative/contrast: with empty `spill_slots`, `EnforceSpillSlotReloadHardRegOrder`
  // does not fire and `reg_n_refs[72]` stays below `reg_n_refs[73]`.
  {
    const RtlControlFlowGraph neg_cfg = build_cfg(/*include_spill_slot_on_p73=*/false);
    const auto lifted = InvertGlobalAlloc(neg_cfg, o2_mips1);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    ASSERT_TRUE(lifted->sideband.reg_n_refs.contains(72));
    ASSERT_TRUE(lifted->sideband.reg_n_refs.contains(73));
    EXPECT_LT(lifted->sideband.reg_n_refs.at(72), lifted->sideband.reg_n_refs.at(73))
        << lifted->FormatSummary();
  }
}

TEST_F(InvertGlobalAllocTest, RestoreMonotoneAllocnoOrderPreservesLockedCfgLiveLengthUnderSched1) {
  // Mirrors `sched.c:4946-4947` + `global.c:586-608` + `reload1.c:3628-3638`:
  // under `-O2` (`flag_schedule_insns`), when GPRs are exhausted with a spilled
  // pseudo (`97`) and `ReconcileGlobalAllocPriorities` raises the strictly
  // lowest-use global reg `hr_lo = $s2` (`88`, `lo_idx == 0 < max_spill_hard_regs[1]`)
  // above `orig_uses[$s4]` (`90`), `BumpInvertedGlobalReloadPairs` bumps `90`
  // past `pri(89)` (`$s3`), and `RestoreMonotoneAllocnoOrderWithLockedLength`
  // restores allocno order solely by raising `reg_n_refs[89]` while keeping
  // every positive CFG `reg_live_length` strictly locked.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto build_cfg = [&](bool include_spill_slot) {
    // 25 non-fixed GPRs: 2..25 and 30 (`frame_pointer_needed = false`).
    static constexpr int kAllGprs[25] = {2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14,
                                         15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 30};
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 256;
    cfg.sideband.max_regno = include_spill_slot ? 98 : 97;
    // Map pseudos 72..96 onto all 25 non-fixed GPRs (`88 -> $s2(18)`,
    // `89 -> $s3(19)`, `90 -> $s4(20)`). Only `pos_cfg` includes unallocated
    // spilled pseudo `97` so `neg_cfg` has `reload_spill_demand[1] == false`.
    for (int i = 0; i < 25; ++i) {
      cfg.sideband.reg_renumber[72 + i] = kAllGprs[i];
    }
    if (include_spill_slot) {
      cfg.sideband.spill_slots = {RtlSpillSlotInfo{
          .frame_offset = 24,
          .byte_size = 4,
          .recovered_pseudo_regno = 97,
          .mode = RtlMachineMode::kSi,
      }};
    }

    // All 25 global pseudos (`72..96`) are live across B0 -> B1 -> B2 (full
    // clique). Exact static refs and CFG live lengths:
    //  - `88 -> $s2(18)`: `orig_uses = 3` (strictly lowest -> `lo_idx == 0`),
    //    `len ~= 59`; `ReconcileGlobalAllocPriorities` must raise `88` `3 -> 5`
    //    to exceed `pri(89)`.
    //  - `90 -> $s4(20)`: `orig_uses = 4`, `len ~= 65`; starts below `pri(89)`,
    //    then `BumpInvertedGlobalReloadPairs` raises `90` `4 -> 5`, overtaking
    //    `pri(89)` while staying below `pri(88)`.
    //  - `89 -> $s3(19)`: `orig_uses = 12`, `len ~= 253`; NOT inverted directly,
    //    but overtaken by bumped `90`, forcing
    //    `RestoreMonotoneAllocnoOrderWithLockedLength` to raise `89` `12 -> 13`
    //    with locked CFG `reg_live_length`.
    //  - `72..87 -> 2..17`: `orig_uses = 12`, `len ~= 175` (high priority).
    //  - `91..96 -> 21..25, 30`: `orig_uses = 6`, `len ~= 285` (low priority,
    //    never inverted against bumped `88 = 5`).
    auto add_spacers = [](RtlBasicBlock* blk, int count) {
      for (int s = 0; s < count; ++s) {
        blk->AddPatternOnly(
            "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 200))) (const_int 0))");
      }
    };

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    for (int i = 19; i < 25; ++i) {
      b0.AddPatternOnly(absl::StrCat("(set (reg:SI ", 72 + i, ") (const_int ", i + 1, "))"));
    }
    for (int rep = 0; rep < 2; ++rep) {
      for (int i = 19; i < 25; ++i) {
        const int p = 72 + i;
        b0.AddPatternOnly(absl::StrCat("(set (reg:SI ", p, ") (plus:SI (reg:SI ", p,
                                       ") (const_int ", rep + 1, ")))"));
      }
    }
    b0.AddPatternOnly("(set (reg:SI 89) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    for (int rep = 0; rep < 5; ++rep) {
      b0.AddPatternOnly(
          absl::StrCat("(set (reg:SI 89) (plus:SI (reg:SI 89) (const_int ", rep + 1, ")))"));
    }
    add_spacers(&b0, 68);
    for (int i = 0; i < 16; ++i) {
      b0.AddPatternOnly(absl::StrCat("(set (reg:SI ", 72 + i, ") (const_int ", i + 1, "))"));
    }
    for (int rep = 0; rep < 5; ++rep) {
      for (int i = 0; i < 16; ++i) {
        const int p = 72 + i;
        b0.AddPatternOnly(absl::StrCat("(set (reg:SI ", p, ") (plus:SI (reg:SI ", p,
                                       ") (const_int ", rep + 1, ")))"));
      }
    }
    b0.AddPatternOnly("(set (reg:SI 90) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    add_spacers(&b0, 3);
    b0.AddPatternOnly("(set (reg:SI 88) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    if (include_spill_slot) {
      b0.AddPatternOnly("(set (reg:SI 97) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    } else {
      add_spacers(&b0, 1);
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 204))) (reg:SI 88))");
    b1.AddPatternOnly("(set (reg:SI 90) (plus:SI (reg:SI 90) (const_int 1)))");
    add_spacers(&b1, 54);
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    if (include_spill_slot) {
      b2.AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 97)) "
          "(expr_list:REG_DEAD (reg:SI 97) (nil))");
    } else {
      add_spacers(&b2, 1);
    }
    b2.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 88)) "
        "(expr_list:REG_DEAD (reg:SI 88) (nil))");
    add_spacers(&b2, 3);
    b2.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 90)) "
        "(expr_list:REG_DEAD (reg:SI 90) (nil))");
    for (int i = 0; i < 16; ++i) {
      const int p = 72 + i;
      b2.AddPatternOnly(absl::StrCat("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int ", 40 + 4 * i,
                                     "))) (reg:SI ", p, ")) (expr_list:REG_DEAD (reg:SI ", p,
                                     ") (nil))"));
    }
    for (int i = 19; i < 25; ++i) {
      const int p = 72 + i;
      b2.AddPatternOnly(absl::StrCat("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int ",
                                     104 + 4 * (i - 19), "))) (reg:SI ", p,
                                     ")) (expr_list:REG_DEAD (reg:SI ", p, ") (nil))"));
    }
    b2.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (reg:SI 89)) "
        "(expr_list:REG_DEAD (reg:SI 89) (nil))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return cfg;
  };

  GlobalAllocOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);

  const RtlControlFlowGraph neg_cfg = build_cfg(/*include_spill_slot=*/false);
  const auto neg_lifted = InvertGlobalAlloc(neg_cfg, o2_prof);
  ASSERT_TRUE(neg_lifted.ok()) << neg_lifted.status();

  const RtlControlFlowGraph pos_cfg = build_cfg(/*include_spill_slot=*/true);
  const auto pos_lifted = InvertGlobalAlloc(pos_cfg, o2_prof);
  ASSERT_TRUE(pos_lifted.ok()) << pos_lifted.status();

  // Positive (non-vacuous): with spilled pseudo `97` present under `-O2`,
  // `BumpInvertedGlobalReloadPairs` MUST bump `90` (`$s4`) above `neg_lifted`,
  // AND `RestoreMonotoneAllocnoOrderWithLockedLength` MUST raise `89` (`$s3`)
  // above `neg_lifted` while keeping every positive CFG `reg_live_length`
  // strictly locked (no `ScaleLiveLengthToPreservePriority` drift).
  ASSERT_TRUE(pos_lifted->sideband.reg_n_refs.contains(90));
  ASSERT_TRUE(neg_lifted->sideband.reg_n_refs.contains(90));
  ASSERT_TRUE(pos_lifted->sideband.reg_n_refs.contains(89));
  ASSERT_TRUE(neg_lifted->sideband.reg_n_refs.contains(89));
  EXPECT_GT(pos_lifted->sideband.reg_n_refs.at(90), neg_lifted->sideband.reg_n_refs.at(90));
  EXPECT_GT(pos_lifted->sideband.reg_n_refs.at(89), neg_lifted->sideband.reg_n_refs.at(89));
  for (int p : {88, 89, 90}) {
    ASSERT_TRUE(pos_lifted->sideband.reg_live_length.contains(p));
    ASSERT_TRUE(neg_lifted->sideband.reg_live_length.contains(p));
    EXPECT_EQ(pos_lifted->sideband.reg_live_length.at(p),
              neg_lifted->sideband.reg_live_length.at(p))
        << "Pseudo " << p << " live_length was scaled under -O2";
  }
  ctx->BeginFunction("restore_monotone_locked_len_pos");
  hooks->ApplyCompilationProfile(o2_prof);
  regclass_init();
  const RightInverseResult pos_res = verifier.VerifyGlobalAllocRightInverse(pos_cfg);
  EXPECT_TRUE(pos_res.matches) << pos_res.diff_detail;

  // Negative/contrast: without spilled pseudo `97` (`reload_spill_demand[1] == false`),
  // neither `90` nor `89` is bumped and `InvertGlobalAlloc` still replays cleanly.
  ctx->BeginFunction("restore_monotone_locked_len_neg");
  hooks->ApplyCompilationProfile(o2_prof);
  regclass_init();
  const RightInverseResult neg_res = verifier.VerifyGlobalAllocRightInverse(neg_cfg);
  EXPECT_TRUE(neg_res.matches) << neg_res.diff_detail;
}

TEST_F(InvertGlobalAllocTest, VerifyGlobalAllocPostReloadReplayDetectsMismatchPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  RtlControlFlowGraph lreg_cfg;
  lreg_cfg.pass = RtlPassKind::kLreg;
  lreg_cfg.sideband.max_regno = 76;
  lreg_cfg.sideband.reg_n_refs = {{72, 6}, {73, 2}};
  lreg_cfg.sideband.reg_n_sets = {{72, 3}, {73, 1}};
  lreg_cfg.sideband.reg_n_deaths = {{72, 1}, {73, 1}};
  lreg_cfg.sideband.reg_live_length = {{72, 5}, {73, 5}};
  lreg_cfg.sideband.reg_n_calls_crossed = {{72, 0}, {73, 0}};
  RtlBasicBlock b0;
  b0.id = 0;
  b0.successors = {1};
  b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
  b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 5 a1) (const_int 2)))");
  b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int 3)))");
  b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int 5)))");
  b0.SyncRtlInsnsFromInstructions();

  RtlBasicBlock b1;
  b1.id = 1;
  b1.has_label = true;
  b1.predecessors = {0};
  b1.AddPatternOnly(
      "(set (mem:SI (reg:SI 29 sp)) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
  b1.AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 73)) "
      "(expr_list:REG_DEAD (reg:SI 73) (nil))");
  // Keep `$4` and `$5` live past B0 so neither `r72` nor `r73` gets a `$4`/`$5` preference.
  b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1)))");
  b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
  b1.SyncRtlInsnsFromInstructions();
  lreg_cfg.rpo_blocks = {std::move(b0), std::move(b1)};

  // Positive: swapped post-reload target (`r72 -> $3, r73 -> $2`) disagrees
  // with deterministic `global_alloc` (`r72 -> $4`, `r73 -> $5`), so
  // `VerifyGlobalAllocPostReloadReplay` records both mismatch sites.
  {
    RtlControlFlowGraph bad_target = lreg_cfg;
    bad_target.pass = RtlPassKind::kGreg;
    bad_target.sideband.reg_renumber = {{72, 3}, {73, 2}};
    GlobalAllocReplayReport report;
    VerifyGlobalAllocPostReloadReplay(lreg_cfg, bad_target, o2_prof, &report);
    EXPECT_EQ(report.primary_mismatches, 2);
    EXPECT_TRUE(report.from_post_reload_replay);
    EXPECT_TRUE(report.mismatched_blocks.contains(0));
    EXPECT_TRUE(report.mismatched_blocks.contains(1));
    ASSERT_EQ(report.mismatch_sites.size(), 2u);
    EXPECT_EQ(report.mismatch_sites[0].regno, 72);
    EXPECT_EQ(report.mismatch_sites[0].target_hr, 3);
    EXPECT_EQ(report.mismatch_sites[0].sim_hr, 4);
    EXPECT_EQ(report.mismatch_sites[1].regno, 73);
    EXPECT_EQ(report.mismatch_sites[1].target_hr, 2);
    EXPECT_EQ(report.mismatch_sites[1].sim_hr, 5);

    // Filtered `checked_pseudos = {72}` reports only `r72`'s mismatch site.
    const absl::btree_set<int> only_72 = {72};
    GlobalAllocReplayReport filtered_report;
    VerifyGlobalAllocPostReloadReplay(lreg_cfg, bad_target, o2_prof, &filtered_report, &only_72);
    EXPECT_EQ(filtered_report.primary_mismatches, 1);
    EXPECT_TRUE(filtered_report.from_post_reload_replay);
    ASSERT_EQ(filtered_report.mismatch_sites.size(), 1u);
    EXPECT_EQ(filtered_report.mismatch_sites[0].regno, 72);
  }

  // Negative 1: matching post-reload target (`r72 -> $4, r73 -> $5`) reports 0
  // mismatches and empty `mismatch_sites`; when `checked_pseudos = {72}` and
  // `r72 -> $4` matches, an unrelated mismatch on `r73` is ignored.
  {
    RtlControlFlowGraph good_target = lreg_cfg;
    good_target.pass = RtlPassKind::kGreg;
    good_target.sideband.reg_renumber = {{72, 4}, {73, 5}};
    GlobalAllocReplayReport report;
    VerifyGlobalAllocPostReloadReplay(lreg_cfg, good_target, o2_prof, &report);
    EXPECT_EQ(report.primary_mismatches, 0);
    EXPECT_FALSE(report.from_post_reload_replay);
    EXPECT_TRUE(report.mismatched_blocks.empty());
    EXPECT_TRUE(report.mismatch_sites.empty());

    RtlControlFlowGraph unrelated_bad = good_target;
    unrelated_bad.sideband.reg_renumber[73] = 2;
    const absl::btree_set<int> only_72 = {72};
    GlobalAllocReplayReport filtered_ok;
    VerifyGlobalAllocPostReloadReplay(lreg_cfg, unrelated_bad, o2_prof, &filtered_ok, &only_72);
    EXPECT_EQ(filtered_ok.primary_mismatches, 0);
    EXPECT_FALSE(filtered_ok.from_post_reload_replay);
    EXPECT_TRUE(filtered_ok.mismatch_sites.empty());
  }

  // Negative 2: `-O0` (`opt_level == 0`) returns early without flagging mismatches.
  {
    RtlControlFlowGraph bad_target = lreg_cfg;
    bad_target.pass = RtlPassKind::kGreg;
    bad_target.sideband.reg_renumber = {{72, 3}, {73, 2}};
    GlobalAllocReplayReport report;
    VerifyGlobalAllocPostReloadReplay(lreg_cfg, bad_target, o0_prof, &report);
    EXPECT_EQ(report.primary_mismatches, 0);
    EXPECT_TRUE(report.mismatch_sites.empty());
  }
}

TEST_F(InvertGlobalAllocTest,
       EnforceSpillSlotReloadOrderPrefersMultiBlockOwnerAndGuardsLocalBlockAlloc) {
  // Mirrors `reload1.c:3606-3725` (`order_regs_for_reload`) and
  // `local-alloc.c:1254-1315` (`block_alloc` / `qty_compare_1`):
  // 1. Positive: when a spilled hard register `$17` (`p74`, recorded in
  //    `sideband.spill_slots`) has more initial uses than a kept hard register
  //    `$16`, and `$16` is shared between a multi-block global pseudo `p72`
  //    (referenced in `B0` and `B1`) and a disjoint single-block global pseudo
  //    `p73` (referenced only in `B0`), `EnforceSpillSlotReloadHardRegOrder`
  //    prefers the multi-block owner `p72` (`is_single_blk == 0`) over `p73`
  //    (`is_single_blk == 1`), raising `$16`'s total uses above `$17` without
  //    inflating `p73`'s `reg_n_refs`.
  // 2. Negative: when `$16` is owned only by a single-block global pseudo `p73`
  //    in `B0` alongside a `local_alloc`-allocated pseudo `p75` (`$2`) and a
  //    competing local pseudo `p76` (`$3`), and bumping `p73`'s `reg_n_refs`
  //    under locked `-O2` `reg_live_length` would invert `SimulateLocalBlockAlloc`
  //    in `B0` (`base_hr != cand_hr`), `preserves_all_local_block_allocs`
  //    rejects and rolls back the unsafe single-block `reg_n_refs` bump.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  // Positive: multi-block `p72` on `$16` is bumped instead of single-block `p73` on `$16`.
  {
    RtlControlFlowGraph greg_cfg;
    greg_cfg.pass = RtlPassKind::kGreg;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    // Single-block multi-death global `p73` on `$16` (2 deaths in B0 -> global).
    b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly(
        "(set (mem:SI (reg:SI 5 a1)) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))");
    b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 2)))");
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int 4))) (reg:SI 73)) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    // Multi-block global `p72` on `$16` (born in B0, dies in B1) and spilled
    // multi-block global `p74` on `$17` with 6 uses (`uses[$17] > uses[$16]`).
    b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 10)))");
    b0.AddPatternOnly("(set (reg:SI 74) (plus:SI (reg:SI 6 a2) (const_int 20)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int 8))) (reg:SI 74))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int 12))) (reg:SI 74))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int 16))) (reg:SI 74))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int 20))) (reg:SI 74))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 74))) "
        "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 74) (nil)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    greg_cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    greg_cfg.sideband.reg_renumber = {{72, 16}, {73, 16}, {74, 17}};
    greg_cfg.sideband.spill_slots.push_back(
        RtlSpillSlotInfo{.frame_offset = 16, .byte_size = 4, .recovered_pseudo_regno = 74});

    absl::StatusOr<RtlControlFlowGraph> lreg = InvertGlobalAlloc(greg_cfg, o2_prof);
    ASSERT_TRUE(lreg.ok()) << lreg.status();
    const int refs_72 = lreg->sideband.reg_n_refs.at(72);
    const int refs_73 = lreg->sideband.reg_n_refs.at(73);
    const int refs_74 = lreg->sideband.reg_n_refs.at(74);
    // `p73` stays at its natural 4 refs in B0 while multi-block `p72` absorbs
    // the reload-order bump so `uses[$16] = refs_72 + refs_73 > uses[$17] = refs_74`.
    EXPECT_EQ(refs_73, 4);
    EXPECT_GT(refs_72 + refs_73, refs_74);
  }

  // Negative: when `$16` (`p73`, single-block global in `B0` because `combine_regs`
  // ties `p73` on `$16` with `p76` on `$8`, `cand_base != base_hr` at
  // `invert_global_alloc.cc:3931`) has fewer uses than spilled `$17` (`p74` in
  // `B1 -> B2`), and bumping `p73` under locked `reg_live_length` (`sched.c:4946`)
  // would make `q = {p73, p76}` outrank overlapping `local_alloc` pseudo `p75`
  // (`$16`) in `SimulateLocalBlockAlloc(B0)` (`base_hr != cand_hr`),
  // `preserves_all_local_block_allocs` rejects and rolls back the bump.
  {
    RtlControlFlowGraph greg_cfg;
    greg_cfg.pass = RtlPassKind::kGreg;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    // Clobber `$17..$23, $30` across the call, and clobber `$2..$15, $24..$25`
    // across `p75`/`p76` after the call so `$16` is the SOLE free GPR for both
    // `q = {p73, p76}` and `p75` in `SimulateLocalBlockAlloc(B0)`!
    for (int hr : {17, 18, 19, 20, 21, 22, 23, 30}) {
      b0.AddPatternOnly("(clobber (reg:SI " + std::to_string(hr) + "))");
    }
    b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    for (int pad = 0; pad < 10; ++pad) {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int " +
                        std::to_string(32 + 4 * pad) + "))) (reg:SI 6 a2))");
    }
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    // `combine_regs` ties `p73` (`$16`) into `p76` (`$8`), so `q = {73, 76}` is
    // erased from `reg_renumber` (`global_alloc`) while remaining in
    // `SimulateLocalBlockAlloc(B0)`.
    b0.AddPatternOnly(
        "(set (reg:SI 76) (plus:SI (reg:SI 73) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    // Local `p75` (`$16`) overlaps `p76` (hence overlaps `q = {73, 76}`!).
    b0.AddPatternOnly("(set (reg:SI 75) (const_int 5))");
    for (int hr : {2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 24, 25}) {
      b0.AddPatternOnly("(clobber (reg:SI " + std::to_string(hr) + "))");
    }
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int 4))) (reg:SI 75))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int 8))) (reg:SI 75))");
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int 12))) (reg:SI 75)) "
        "(expr_list:REG_DEAD (reg:SI 75) (nil))");
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int 16))) (reg:SI 76)) "
        "(expr_list:REG_DEAD (reg:SI 76) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    // `p74` lives across `B1 -> B2` on `$17` (spilled, 12 refs, `live_length = 60`).
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly("(set (reg:SI 74) (const_int 9))");
    for (int u = 0; u < 10; ++u) {
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int " +
                        std::to_string(120 + 4 * u) + "))) (reg:SI 74))");
    }
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 74)) (expr_list:REG_DEAD (reg:SI 74) (nil))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    greg_cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    greg_cfg.sideband.reg_renumber = {{73, 16}, {74, 17}, {75, 16}, {76, 8}};
    // Lock positive `sched1` `reg_live_length` (`sched.c:4946`).
    greg_cfg.sideband.reg_live_length = {{73, 16}, {74, 60}, {75, 4}, {76, 8}};
    greg_cfg.sideband.spill_slots.push_back(
        RtlSpillSlotInfo{.frame_offset = 16, .byte_size = 4, .recovered_pseudo_regno = 74});

    absl::StatusOr<RtlControlFlowGraph> lreg = InvertGlobalAlloc(greg_cfg, o2_prof);
    ASSERT_TRUE(lreg.ok()) << lreg.status();
    ASSERT_TRUE(lreg->sideband.reg_renumber.contains(75));
    EXPECT_EQ(lreg->sideband.reg_renumber.at(75), 16);
    EXPECT_FALSE(lreg->sideband.reg_renumber.contains(73));
    EXPECT_FALSE(lreg->sideband.reg_renumber.contains(76));
    // `uses[$16] = refs(73) + refs(75)` stays below `uses[$17] = refs(74)`
    // because bumping `73` would flip `q = {73, 76}` ahead of `75` in
    // `SimulateLocalBlockAlloc(B0)`.
    EXPECT_LT(lreg->sideband.reg_n_refs.at(73) + lreg->sideband.reg_n_refs.at(75),
              lreg->sideband.reg_n_refs.at(74));
  }
}

// Mirrors `sched.c:4915-4947`, `global.c:594-601`, and `reload1.c:3606-3712`:
// under `-O2` (`runs_sched1 = true`), when a low-`n_refs` `FloorLog2(n_refs)`
// cliff blocks locked-length monotone order restoration in
// `EnforceSpillSlotReloadHardRegOrder`, uniform power-of-2 `reg_n_refs` scaling
// (Tier-2b) resolves the spill-order inversion without mutating locked positive
// `reg_live_length` entries; when no spill inversion exists, refs are untouched;
// and when `len(kept) < len(spilled)` leaves no locked-length solution, Tier-3
// live-length scaling still enforces the spill reload order.
TEST_F(InvertGlobalAllocTest, EnforceSpillSlotReloadOrderUsesPowerOfTwoRefScaleAndPreservesTier3) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto make_three_pseudo_cfg = [&](bool with_spill_slots) {
    RtlControlFlowGraph greg_cfg;
    greg_cfg.pass = RtlPassKind::kGreg;
    greg_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31};
    greg_cfg.sideband.basic_block_live_at_start[1] = {5, 6, 29, 31, 73, 75};
    greg_cfg.sideband.basic_block_live_at_start[2] = {5, 6, 29, 31, 74, 75};

    // B0: defines `p75` (`$17`, kept) and `p73` (`$16`, spilled), then calls.
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    // B1: `p73` dies before `p74` (`$16`, spilled) is born, so `p73` and `p74`
    // share `$16` (`uses[$16] = 2 + 2 = 4`) while both conflict with `p75`
    // (`$17`, `uses[$17] = 3`).
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int 4))) (reg:SI 73)) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int 8))) (reg:SI 75))");
    b1.AddPatternOnly("(set (reg:SI 74) (plus:SI (reg:SI 6 a2) (const_int 3)))");
    b1.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee2\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    // B2: `p74` and `p75` die.
    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int 12))) (reg:SI 74)) "
        "(expr_list:REG_DEAD (reg:SI 74) (nil))");
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 75)) (expr_list:REG_DEAD (reg:SI 75) (nil))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    greg_cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    greg_cfg.sideband.reg_renumber = {{73, 16}, {74, 16}, {75, 17}};
    if (with_spill_slots) {
      greg_cfg.sideband.spill_slots.push_back(
          RtlSpillSlotInfo{.frame_offset = 16, .byte_size = 4, .recovered_pseudo_regno = 73});
      greg_cfg.sideband.spill_slots.push_back(
          RtlSpillSlotInfo{.frame_offset = 20, .byte_size = 4, .recovered_pseudo_regno = 74});
    }
    return greg_cfg;
  };

  // Negative 1 (baseline without `spill_slots`): `reg_n_refs` stays unscaled
  // (`{73: 2, 74: 2, 75: 3}`) and natural CFG `sched_reg_live_length` is
  // `{73: 3, 74: 3, 75: 9}` (`prio(73)=prio(74)=1*2*1000/3=666`,
  // `prio(75)=1*3*1000/9=333`).
  const absl::StatusOr<RtlControlFlowGraph> baseline =
      InvertGlobalAlloc(make_three_pseudo_cfg(/*with_spill_slots=*/false), o2_prof);
  ASSERT_TRUE(baseline.ok()) << baseline.status();
  EXPECT_EQ(baseline->sideband.reg_n_refs.at(73), 2);
  EXPECT_EQ(baseline->sideband.reg_n_refs.at(74), 2);
  EXPECT_EQ(baseline->sideband.reg_n_refs.at(75), 3);
  ASSERT_EQ(baseline->sideband.reg_live_length.at(73), 3);
  ASSERT_EQ(baseline->sideband.reg_live_length.at(74), 3);
  ASSERT_EQ(baseline->sideband.reg_live_length.at(75), 9);

  // Positive: with `$16` spilled (`73`, `74`), bumping `75: 3->4` at
  // `ref_scale=1` hits the `FloorLog2` cliff (`2*4*1000/9=888 > 666`), whereas
  // Tier-2b (`ref_scale=2`) gives `prio(73)=prio(74)=2*4*1000/3=2666` vs
  // `prio(75)=3*8*1000/9=2666` (tie broken by allocno index), enforcing
  // `uses[$17] >= uses[$16]` while leaving every locked CFG `reg_live_length`
  // untouched.
  {
    const absl::StatusOr<RtlControlFlowGraph> lreg =
        InvertGlobalAlloc(make_three_pseudo_cfg(/*with_spill_slots=*/true), o2_prof);
    ASSERT_TRUE(lreg.ok()) << lreg.status();
    EXPECT_EQ(lreg->sideband.reg_live_length.at(73), baseline->sideband.reg_live_length.at(73));
    EXPECT_EQ(lreg->sideband.reg_live_length.at(74), baseline->sideband.reg_live_length.at(74));
    EXPECT_EQ(lreg->sideband.reg_live_length.at(75), baseline->sideband.reg_live_length.at(75));
    EXPECT_EQ(lreg->sideband.reg_n_refs.at(73), 4);
    EXPECT_EQ(lreg->sideband.reg_n_refs.at(74), 4);
    EXPECT_EQ(lreg->sideband.reg_n_refs.at(75), 8);
    EXPECT_GE(lreg->sideband.reg_n_refs.at(75),
              lreg->sideband.reg_n_refs.at(73) + lreg->sideband.reg_n_refs.at(74));
  }

  // Negative 2 (Tier-3 fallback): when `len(kept) < len(spilled)` (`5 < 6`)
  // and `p73` (`$16`, spilled, `refs=4`) must outrank `p75` (`$17`, kept,
  // `refs=2`), NO locked-length `ref_scale` satisfies `uses[$17] >= uses[$16]`
  // with `prio(73) > prio(75)`. Tier-3 live-length scaling must still succeed.
  {
    auto make_tier3_cfg = [&](bool with_spill_slots) {
      RtlControlFlowGraph greg_cfg;
      greg_cfg.pass = RtlPassKind::kGreg;
      greg_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
      greg_cfg.sideband.basic_block_live_at_start[1] = {5, 29, 31, 73, 75};

      RtlBasicBlock b0;
      b0.id = 0;
      b0.successors = {1};
      b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 1)))");
      b0.AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 5 a1) (const_int 2)))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int 4))) (reg:SI 73))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int 8))) (reg:SI 73))");
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
      b0.SyncRtlInsnsFromInstructions();

      RtlBasicBlock b1;
      b1.id = 1;
      b1.has_label = true;
      b1.predecessors = {0};
      b1.AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int 16))) (reg:SI 75)) "
          "(expr_list:REG_DEAD (reg:SI 75) (nil))");
      b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73)) (expr_list:REG_DEAD (reg:SI 73) (nil))");
      b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
      b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      b1.SyncRtlInsnsFromInstructions();

      greg_cfg.rpo_blocks = {std::move(b0), std::move(b1)};
      greg_cfg.sideband.reg_renumber = {{73, 16}, {75, 17}};
      if (with_spill_slots) {
        greg_cfg.sideband.spill_slots.push_back(
            RtlSpillSlotInfo{.frame_offset = 16, .byte_size = 4, .recovered_pseudo_regno = 73});
      }
      return greg_cfg;
    };

    const absl::StatusOr<RtlControlFlowGraph> base_t3 =
        InvertGlobalAlloc(make_tier3_cfg(/*with_spill_slots=*/false), o2_prof);
    ASSERT_TRUE(base_t3.ok()) << base_t3.status();
    ASSERT_LT(base_t3->sideband.reg_live_length.at(75), base_t3->sideband.reg_live_length.at(73));

    const absl::StatusOr<RtlControlFlowGraph> lreg =
        InvertGlobalAlloc(make_tier3_cfg(/*with_spill_slots=*/true), o2_prof);
    ASSERT_TRUE(lreg.ok()) << lreg.status();
    EXPECT_GE(lreg->sideband.reg_n_refs.at(75), lreg->sideband.reg_n_refs.at(73));
    EXPECT_GT(lreg->sideband.reg_live_length.at(75), base_t3->sideband.reg_live_length.at(75));
  }
}

TEST_F(InvertGlobalAllocTest, CoalesceO0DisjointSameHardRegPseudosPositiveAndNegative) {
  // Mirrors `stupid.c:114-239, 287-306, 353-396` (`stupid_reg_compare` /
  // `stupid_find_reg`): at `-O0`, when two disjoint pseudos `r72` and `r74` on
  // `$2 v0` each have shorter live length than an overlapping pseudo `r73` on
  // `$3 v1`, `stupid_reg_compare` allocates `r73` first and steals `$2 v0`.
  // `CoalesceO0DisjointSameHardRegPseudos` coalesces `r72` and `r74` across a
  // `$2`-free gap so the united pseudo outranks `r73`, while refusing to
  // coalesce when a `CALL_INSN` clobbers call-used `$2 v0` inside the gap.
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};
  auto run_case = [&](bool call_in_gap) {
    RtlControlFlowGraph greg_cfg;
    greg_cfg.pass = RtlPassKind::kGreg;
    greg_cfg.sideband.frame_pointer_needed = true;
    greg_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 30, 31};
    greg_cfg.sideband.reg_renumber = {{72, 2}, {73, 3}, {74, 2}};

    RtlBasicBlock b0;
    b0.id = 0;
    // `r72` (`$2`, len 2) overlaps start of `r73` (`$3`, len 6); `r74` (`$2`,
    // len 2) overlaps end of `r73` (`$3`).
    b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"s_72\"))) (reg:SI 72))");
    if (call_in_gap) {
      b0.AddPatternOnly(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"gap_fn\"))) (const_int 16)) "
          "(clobber (reg:SI 31 ra)) ] )");
    } else {
      b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"pad_0\"))) (const_int 0))");
    }
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"pad_1\"))) (const_int 1))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"pad_2\"))) (const_int 2))");
    b0.AddPatternOnly("(set (reg:SI 74) (plus:SI (reg:SI 4 a0) (const_int 3)))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"s_73\"))) (reg:SI 73))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"s_74\"))) (reg:SI 74))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    greg_cfg.rpo_blocks.push_back(std::move(b0));
    return InvertGlobalAlloc(greg_cfg, o0_prof);
  };

  auto mentions_pseudo = [](const RtlControlFlowGraph& cfg, int regno) {
    for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
      for (const std::string& insn : blk.instructions) {
        if (auto pn = ParsePatternAndNotes(insn); pn.ok() && pn->pattern.ContainsReg(regno)) {
          return true;
        }
      }
    }
    return false;
  };

  // Positive: gap is `$2 v0`-free, so `CoalesceO0DisjointSameHardRegPseudos`
  // merges `r74` into `r72` (`r74` no longer appears in the CFG).
  const auto pos = run_case(/*call_in_gap=*/false);
  ASSERT_TRUE(pos.ok()) << pos.status();
  EXPECT_TRUE(mentions_pseudo(*pos, 72)) << pos->FormatSummary();
  EXPECT_FALSE(mentions_pseudo(*pos, 74)) << pos->FormatSummary();

  // Negative 1: `CALL_INSN` inside the gap clobbers call-used `$2 v0`, so
  // `gap_clear` is false and `r72` and `r74` remain distinct pseudos.
  const auto neg = run_case(/*call_in_gap=*/true);
  ASSERT_TRUE(neg.ok()) << neg.status();
  EXPECT_TRUE(mentions_pseudo(*neg, 72)) << neg->FormatSummary();
  EXPECT_TRUE(mentions_pseudo(*neg, 74)) << neg->FormatSummary();

  // Negative 2 (cardinality-only drop rejection): both `r72` and `r74` target
  // `$3 v1` while `$2 v0` is free across both and the gap. Merging `r74 -> r72`
  // would collapse 2 mismatches into 1 still-mismatching `r72` (`$2 != $3`), so
  // `CoalesceO0DisjointSameHardRegPseudos` must refuse the merge.
  {
    RtlControlFlowGraph card_cfg;
    card_cfg.pass = RtlPassKind::kGreg;
    card_cfg.sideband.frame_pointer_needed = true;
    card_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 30, 31};
    card_cfg.sideband.reg_renumber = {{72, 3}, {74, 3}};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"c_72\"))) (reg:SI 72))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"c_pad\"))) (const_int 0))");
    b0.AddPatternOnly("(set (reg:SI 74) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"c_74\"))) (reg:SI 74))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    card_cfg.rpo_blocks.push_back(std::move(b0));

    const auto neg_card = InvertGlobalAlloc(card_cfg, o0_prof);
    ASSERT_TRUE(neg_card.ok()) << neg_card.status();
    EXPECT_TRUE(mentions_pseudo(*neg_card, 72)) << neg_card->FormatSummary();
    EXPECT_TRUE(mentions_pseudo(*neg_card, 74)) << neg_card->FormatSummary();
  }
}

TEST_F(InvertGlobalAllocTest, ErasePreferencePoisoningMultiSourceGroupPositiveAndNegative) {
  // Mirrors `global.c:781-824, 1573-1618` (`set_preference`): when TWO local
  // pseudos (`r72` in B0 and `r73` in B1) both assigned `$3 v1` each feed the
  // same mismatching global `r75` (target `$2 v0`), erasing either local alone
  // leaves the other setting `hard_reg_preferences[r75] |= {$3}`. Atomic
  // multi-source `(a, hr_loc)` group erasure in `ErasePreferencePoisoningLocalPseudos`
  // erases both `{r72, r73}` so `r75` recovers `$2 v0`, whereas when `r75`'s
  // target is already `$3 v1` (`0` mismatches), both locals stay allocated.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  auto run_case = [&](int r75_target_hr) {
    RtlControlFlowGraph greg_cfg;
    greg_cfg.pass = RtlPassKind::kGreg;
    greg_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    greg_cfg.sideband.basic_block_live_at_start[1] = {4, 5, 29, 31, 75};
    greg_cfg.sideband.reg_renumber = {
        {72, 3}, {73, 3}, {75, r75_target_hr}, {76, 2}, {77, 2},
    };

    // B0: local `r76` (`$2 v0`, 4 refs) shields local `r72` (`$3 v1`, 2 refs);
    // `r72` dies defining global `r75` (seeding `pref[75] |= {$3}`).
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 76) (mem:SI (symbol_ref:SI (\"s0_v0\"))))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"s0_v0_1\"))) (reg:SI 76))");
    b0.AddPatternOnly("(set (reg:SI 72) (mem:SI (symbol_ref:SI (\"s0_v1\"))))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"s0_v0_2\"))) (reg:SI 76))");
    b0.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"s0_v0_3\"))) (reg:SI 76)) "
        "(expr_list:REG_DEAD (reg:SI 76) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 75) (plus:SI (reg:SI 72) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    // B1: global `r75` dies defining local `r73` (`$3 v1`, 2 refs, also seeding
    // `pref[75] |= {$3}`), shielded by local `r77` (`$2 v0`, 4 refs).
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(set (reg:SI 73) (plus:SI (reg:SI 75) (const_int 2))) "
        "(expr_list:REG_DEAD (reg:SI 75) (nil))");
    b1.AddPatternOnly("(set (reg:SI 77) (mem:SI (symbol_ref:SI (\"s1_v0\"))))");
    b1.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"s1_v0_1\"))) (reg:SI 77))");
    b1.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"s1_v0_2\"))) (reg:SI 77))");
    b1.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"s1_v1_out\"))) (reg:SI 73)) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 77)) (expr_list:REG_DEAD (reg:SI 77) (nil))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    greg_cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return InvertGlobalAlloc(greg_cfg, o2_prof);
  };

  // Positive: `r75` targets `$2 v0`, poisoned by BOTH `r72` (`$3`) and `r73`
  // (`$3`); multi-source group erasure atomically hands both `{r72, r73}` to
  // `global_alloc` (`!reg_renumber.contains(72)` && `!reg_renumber.contains(73)`).
  const auto pos = run_case(/*r75_target_hr=*/2);
  ASSERT_TRUE(pos.ok()) << pos.status();
  EXPECT_FALSE(pos->sideband.reg_renumber.contains(72)) << pos->FormatSummary();
  EXPECT_FALSE(pos->sideband.reg_renumber.contains(73)) << pos->FormatSummary();

  // Negative: `r75` already targets `$3 v1` (`0` mismatches), so neither `r72`
  // nor `r73` is erased from pre-`global_alloc` `reg_renumber`.
  const auto neg = run_case(/*r75_target_hr=*/3);
  ASSERT_TRUE(neg.ok()) << neg.status();
  EXPECT_TRUE(neg->sideband.reg_renumber.contains(72)) << neg->FormatSummary();
  EXPECT_TRUE(neg->sideband.reg_renumber.contains(73)) << neg->FormatSummary();
}

TEST_F(InvertGlobalAllocTest, ErasePreferencePoisoningAllFeedersPairedPositiveAndNegative) {
  // Mirrors `global.c:781-824, 1005-1071, 1573-1618` (`expand_preferences` /
  // `find_reg` / `set_preference`): global `r75` (`target_hr = $2 v0`) has BOTH
  // a poisoning copy feeder (`r72` on `$3 v1` in B1, setting
  // `copy_pref[r75] |= {$3}`) AND a same-target non-copy feeder (`r73` on
  // `$2 v0` in B2, setting `pref[r75] |= {$2}`). Lower-priority global `r78`
  // (`target_hr = $2 v0`, `copy_pref[r78] = {$2}`) overlaps `r72` in B1 (putting
  // `$2` in `regs_someone_prefers[r72]`) but dies before `r75` is born:
  // - Initial: `copy_pref[r75] = {$3}` beats `pref[r75] = {$2}` (`r75 -> $3`,
  //   1 mismatch; `r78` does not conflict with `r75`, so no global order fixes
  //   `r75`).
  // - Erasing `r72` alone leaves `r73` seeding `pref[r75] |= {$2}`, which
  //   `expand_preferences` propagates onto `r72`, making `r72` override
  //   `regs_someone_prefers` and steal `$2` from `r78` (`1 -> 2` mismatches,
  //   rejected).
  // - Atomic paired all-feeders erasure (`allocnos_with_poisoning_feeder` +
  //   `allocnos_with_same_target_feeder`) erases `{r72, r73}` together: `r72`
  //   now avoids `regs_someone_prefers = {$2}` and takes `$3`, while `r78`,
  //   `r75`, and `r73` all take `$2` (`1 -> 0` mismatches).
  // Negative: without poisoning feeder `r72` (`candidates_by_group.empty()`),
  // same-target local `r73` stays locally allocated.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  auto run_case = [&](bool include_poisoning_feeder) {
    RtlControlFlowGraph greg_cfg;
    greg_cfg.pass = RtlPassKind::kGreg;
    greg_cfg.sideband.basic_block_live_at_start[0] = {2, 4, 29, 31};
    greg_cfg.sideband.basic_block_live_at_start[1] = {4, 29, 31, 78};
    greg_cfg.sideband.basic_block_live_at_start[2] = {4, 29, 31, 75};
    greg_cfg.sideband.reg_renumber = {
        {73, 2},
        {75, 2},
        {78, 2},
    };
    if (include_poisoning_feeder) {
      greg_cfg.sideband.reg_renumber[72] = 3;
    }

    // B0: defines global `r78` (`$2 v0`) via copy from hard `$2 v0`
    // (`copy_pref[r78] = {$2}`) with padded live length so `r78` has lower
    // priority than single-block `r72`.
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 78) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"pad0\"))) (const_int 0))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"pad1\"))) (const_int 1))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"pad2\"))) (const_int 2))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"pad3\"))) (const_int 3))");
    b0.SyncRtlInsnsFromInstructions();

    // B1: when `include_poisoning_feeder` is true, high-density local `r72`
    // (`$3 v1`) overlaps `r78` (which dies before `r75` is born) and dies in a
    // copy `(set r75 r72) (REG_DEAD r72)`.
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    if (include_poisoning_feeder) {
      b1.AddPatternOnly("(set (reg:SI 72) (mem:SI (symbol_ref:SI (\"p_init\"))))");
      b1.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"p_use1\"))) (reg:SI 72))");
      b1.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"p_use2\"))) (reg:SI 72))");
      b1.AddPatternOnly(
          "(set (mem:SI (symbol_ref:SI (\"g78_sink\"))) (reg:SI 78)) "
          "(expr_list:REG_DEAD (reg:SI 78) (nil))");
      b1.AddPatternOnly("(set (reg:SI 75) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
    } else {
      b1.AddPatternOnly(
          "(set (mem:SI (symbol_ref:SI (\"g78_sink\"))) (reg:SI 78)) "
          "(expr_list:REG_DEAD (reg:SI 78) (nil))");
      b1.AddPatternOnly("(set (reg:SI 75) (mem:SI (symbol_ref:SI (\"p_init\"))))");
    }
    b1.SyncRtlInsnsFromInstructions();

    // B2: global `r75` (`$2 v0`) dies defining same-target local `r73`
    // (`$2 v0`), seeding non-copy `pref[r75] |= {$2}`.
    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly(
        "(set (reg:SI 73) (plus:SI (reg:SI 75) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 75) (nil))");
    b2.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"r73_sink\"))) (reg:SI 73)) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    greg_cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return InvertGlobalAlloc(greg_cfg, o2_prof);
  };

  // Positive: atomic all-feeders erasure hands both `{r72, r73}` to
  // `global_alloc` (`!reg_renumber.contains(72)` && `!reg_renumber.contains(73)`).
  const auto pos = run_case(/*include_poisoning_feeder=*/true);
  ASSERT_TRUE(pos.ok()) << pos.status();
  EXPECT_FALSE(pos->sideband.reg_renumber.contains(72)) << pos->FormatSummary();
  EXPECT_FALSE(pos->sideband.reg_renumber.contains(73)) << pos->FormatSummary();

  // Negative: without poisoning feeder `r72` (`candidates_by_group.empty()`),
  // same-target local `r73` remains locally allocated.
  const auto neg = run_case(/*include_poisoning_feeder=*/false);
  ASSERT_TRUE(neg.ok()) << neg.status();
  EXPECT_TRUE(neg->sideband.reg_renumber.contains(73)) << neg->FormatSummary();
}

TEST_F(InvertGlobalAllocTest, Sched1StaleCallsCrossedPreservedAcrossPartitionSearchPositiveAndNeg) {
  // Mirrors `sched.c:4949-4964`: when `RestoreSched1StaleCallsCrossed` restores
  // a stale pre-`sched1` `reg_n_calls_crossed >= 1` on a multi-block
  // callee-saved FPR (`r72` -> `$f20 = 52`) whose non-mem dying use precedes a
  // `CALL_INSN` in B1, propagating `reg_n_calls_crossed` into
  // `clean_pre_reconcile_cfg` before `RefineLocalVsGlobalPartition` allows
  // partition search to resolve an independent GPR mismatch (`r73` -> `$3`
  // transitively poisoning `r75` via `r76`) without losing `r72`'s restored
  // call-crossing count. When B1 contains no `CALL_INSN` (negative), no stale
  // `reg_n_calls_crossed` is fabricated.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  auto build_cfg = [](bool has_call_in_b1) {
    RtlControlFlowGraph greg_cfg;
    greg_cfg.pass = RtlPassKind::kGreg;
    greg_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31, 44};
    // FPR: `r72` (`$f20 = 52`, callee-saved, multi-block B0..B1; non-mem dying
    // ALU consumer sits before the call in B1 after `sched1`).
    // GPR: local `r73` (`$3 v1`, shielded by local `r74` on `$2 v0`) feeds
    // global `r76` (`$3 v1`, which ALREADY matches `$3`, so 1-hop
    // `ErasePreferencePoisoningLocalPseudos` leaves `r73` untouched!). `r76`
    // then dies defining global `r75` (`$2 v0`), so `expand_preferences`
    // propagates `r73`'s `$3` preference transitively onto `r75` (poisoning
    // `r75` -> `$3`) until `RefineLocalVsGlobalPartition` erases `r73`.
    // Global `r77` (`$2 v0`, high priority, conflicts with `r76` but dies before
    // `r75` is born) guarantees `r76` still gets `$3 v1` once `r73` is erased.
    greg_cfg.sideband.basic_block_live_at_start[1] = {4, 5, 29, 31, 44, 72, 76, 77};
    greg_cfg.sideband.basic_block_live_at_start[2] = {4, 5, 29, 31, 44, 72, 75};
    greg_cfg.sideband.reg_renumber = {
        {72, 52}, {73, 3}, {74, 2}, {75, 2}, {76, 3}, {77, 2},
    };

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SF 72) (plus:SF (reg:SF 44 $f12) (reg:SF 44 $f12)))");
    b0.AddPatternOnly("(set (reg:SI 74) (mem:SI (symbol_ref:SI (\"g_s0\"))))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_s0_1\"))) (reg:SI 74))");
    b0.AddPatternOnly("(set (reg:SI 73) (mem:SI (symbol_ref:SI (\"g_loc\"))))");
    b0.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_s0_2\"))) (reg:SI 74)) "
        "(expr_list:REG_DEAD (reg:SI 74) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 76) (plus:SI (reg:SI 73) (const_int 5))) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    b0.AddPatternOnly("(set (reg:SI 77) (mem:SI (symbol_ref:SI (\"g_v0\"))))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_v0_1\"))) (reg:SI 77))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_v0_2\"))) (reg:SI 77))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_v0_3\"))) (reg:SI 77))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g77_out\"))) (reg:SI 77)) "
        "(expr_list:REG_DEAD (reg:SI 77) (nil))");
    b1.AddPatternOnly(
        "(set (reg:SI 75) (plus:SI (reg:SI 76) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 76) (nil))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g75_out\"))) (reg:SI 75)) "
        "(expr_list:REG_DEAD (reg:SI 75) (nil))");
    // Non-memory dying use of `r72` (`!InsnTouchesNonReadonlyMem`), eligible to
    // have crossed the subsequent `CALL_INSN` before `sched1`.
    b2.AddPatternOnly(
        "(set (reg:SF 46 $f14) (plus:SF (reg:SF 72) (reg:SF 44 $f12))) "
        "(expr_list:REG_DEAD (reg:SF 72) (expr_list:REG_DEAD (reg:SF 44 $f12) (nil)))");
    if (has_call_in_b1) {
      b2.AddPatternOnly(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"after_sched\"))) (const_int 16)) "
          "(clobber (reg:SI 31 ra)) ] )");
    }
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    greg_cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    return greg_cfg;
  };

  // Positive (`has_call_in_b1 = true`): `RestoreSched1StaleCallsCrossed` sets
  // `reg_n_calls_crossed[72] >= 1` AND propagates it into
  // `clean_pre_reconcile_cfg`, so `RefineLocalVsGlobalPartition` fixes the GPR
  // bank (`!reg_renumber.contains(73)`) while preserving `reg_n_calls_crossed[72] >= 1`.
  const auto pos = InvertGlobalAlloc(build_cfg(/*has_call_in_b1=*/true), o2_prof);
  ASSERT_TRUE(pos.ok()) << pos.status();
  ASSERT_TRUE(pos->sideband.reg_n_calls_crossed.contains(72)) << pos->FormatSummary();
  EXPECT_GE(pos->sideband.reg_n_calls_crossed.at(72), 1) << pos->FormatSummary();
  EXPECT_FALSE(pos->sideband.reg_renumber.contains(73)) << pos->FormatSummary();

  // Negative (`has_call_in_b1 = false`): without a `CALL_INSN` in B1, `r72` is
  // ineligible for stale `sched1` call-crossing restoration, so
  // `reg_n_calls_crossed[72]` stays `0`.
  const auto neg = InvertGlobalAlloc(build_cfg(/*has_call_in_b1=*/false), o2_prof);
  ASSERT_TRUE(neg.ok()) << neg.status();
  const int neg_cc =
      neg->sideband.reg_n_calls_crossed.contains(72) ? neg->sideband.reg_n_calls_crossed.at(72) : 0;
  EXPECT_EQ(neg_cc, 0) << neg->FormatSummary();
}

TEST_F(InvertGlobalAllocTest, TryLowerBumpedSpilledHardRegOwnersPositiveAndNegative) {
  // Mirrors `reload1.c:3594-3638` (`order_regs_for_reload`) and
  // `global.c:594-608` (`allocno_compare`): when `ReconcileGlobalAllocPriorities`
  // bumps a global owner `r74` on a proven spill hard reg (`$2 v0`) above its
  // natural `orig_reg_n_refs` (`2`), inverting `uses[$2] > uses[$17]` against
  // a kept hard reg `$17 s1` whose sole owner is a lower-priority call-crossing
  // local `r75` (`3` refs, blocked from bumping above overlapping call-crossing
  // `q = {r73, r76}` on `$16 s0` by `preserves_all_local_block_allocs`),
  // `TryLowerBumpedSpilledHardRegOwners` lowers `r74` back to `orig_reg_n_refs`
  // (scaling `reg_live_length` proportionally to preserve global priority),
  // restoring `(2, 2) < (3, 17)` without perturbing B0's local allocation.
  // Without a spill slot on `$2 v0` (negative 1), `r74` stays bumped; when
  // `r74`'s natural `orig_reg_n_refs` already exceeds `uses[$17]` (negative 2),
  // `TryLowerBumpedSpilledHardRegOwners` refuses to fabricate refs below
  // `orig_reg_n_refs`.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  auto build_cfg = [&](bool with_spill_slot_on_r74, bool high_natural_refs_r74) {
    RtlControlFlowGraph greg_cfg;
    greg_cfg.pass = RtlPassKind::kGreg;
    // Callee-saved `$20 s4` (base pointer) and `$21 s5` (pad value) survive
    // all calls; neither `$3 v1` (`r74`) nor `$17 s1` (`r75`) is explicitly
    // mentioned, so neither enters `bad_spill`.
    greg_cfg.sideband.basic_block_live_at_start[0] = {20, 21, 29, 31};
    greg_cfg.sideband.basic_block_live_at_start[1] = {20, 21, 29, 31};
    greg_cfg.sideband.basic_block_live_at_start[2] = {20, 21, 29, 31, 74, 77, 78, 79};

    // B0: `combine_regs` ties call-crossing `r73` (`$16 s0`, 9 refs, 3 calls)
    // into `r76` (`$2 v0`, 3 refs), so `q = {73, 76}` (12 refs across a long
    // span) is erased from `lreg` `reg_renumber` yet still wins `$16 s0` ahead
    // of overlapping call-crossing local `r75` (`$17 s1`, 3 refs across a
    // shorter span) in `SimulateLocalBlockAlloc(B0)`. Bumping `r75` (`3 -> 8`)
    // flips `r75` onto `$16 s0` and fails `preserves_all_local_block_allocs()`
    // at every `ref_scale` (`1, 2, 4, 8, 16`).
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 73) (const_int 1))");
    for (int u = 0; u < 7; ++u) {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int " +
                        std::to_string(4 + 4 * u) + "))) (reg:SI 73))");
    }
    for (int pad = 0; pad < 10; ++pad) {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int " +
                        std::to_string(40 + 4 * pad) + "))) (reg:SI 21 s5))");
    }
    b0.AddPatternOnly("(set (reg:SI 75) (const_int 2))");
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee1\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee2\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee3\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 84))) (reg:SI 75))");
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 88))) (reg:SI 75)) "
        "(expr_list:REG_DEAD (reg:SI 75) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 76) (plus:SI (reg:SI 73) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 92))) (reg:SI 76))");
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 96))) (reg:SI 76)) "
        "(expr_list:REG_DEAD (reg:SI 76) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    // B1 -> B2 (no calls): four mutually conflicting globals form a K4 clique
    // competing for ascending MIPS call-used slots `$2/$3/$4/$5`:
    //   `r79` (`$2 v0`, 16 refs, len ~16, prio ~4000)
    //   `r77` (`$4 a0`,  5 refs, len ~21, prio ~476)
    //   `r78` (`$5 a1`,  4 refs, len ~25, prio ~320)
    //   `r74` (`$3 v1`, spilled, `orig_refs=2`, len ~37, prio ~54)
    // Only single-element promotion of `r74` into `[prio(77), prio(79)]` achieves
    // 0 mismatches, so `ReconcileGlobalAllocPriorities` bumps `r74` (`2 -> 8`)
    // with locked `-O2` `sched1` live length, inverting `uses[$3] = 8` against
    // kept local `$17 s1` (`uses[$17] = 3`)!
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly("(set (reg:SI 74) (const_int 9))");
    for (int pad = 0; pad < 10; ++pad) {
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int " +
                        std::to_string(100 + 4 * pad) + "))) (reg:SI 21 s5))");
    }
    b1.AddPatternOnly("(set (reg:SI 78) (const_int 13))");
    for (int u = 0; u < 2; ++u) {
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int " +
                        std::to_string(140 + 4 * u) + "))) (reg:SI 78))");
    }
    b1.AddPatternOnly("(set (reg:SI 77) (const_int 11))");
    for (int u = 0; u < 3; ++u) {
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int " +
                        std::to_string(152 + 4 * u) + "))) (reg:SI 77))");
    }
    b1.AddPatternOnly("(set (reg:SI 79) (const_int 7))");
    for (int u = 0; u < 14; ++u) {
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int " +
                        std::to_string(240 + 4 * u) + "))) (reg:SI 79))");
    }
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 184))) (reg:SI 79)) "
        "(expr_list:REG_DEAD (reg:SI 79) (nil))");
    b2.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 180))) (reg:SI 77)) "
        "(expr_list:REG_DEAD (reg:SI 77) (nil))");
    b2.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 188))) (reg:SI 78)) "
        "(expr_list:REG_DEAD (reg:SI 78) (nil))");
    if (high_natural_refs_r74) {
      for (int u = 0; u < 6; ++u) {
        b2.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int " +
                          std::to_string(200 + 4 * u) + "))) (reg:SI 74))");
      }
    }
    b2.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 196))) (reg:SI 74)) "
        "(expr_list:REG_DEAD (reg:SI 74) (nil))");
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    greg_cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    greg_cfg.sideband.reg_renumber = {
        {73, 16}, {74, 3}, {75, 17}, {76, 2}, {77, 4}, {78, 5}, {79, 2},
    };
    if (with_spill_slot_on_r74) {
      greg_cfg.sideband.spill_slots.push_back(
          RtlSpillSlotInfo{.frame_offset = 16, .byte_size = 4, .recovered_pseudo_regno = 74});
    }
    return greg_cfg;
  };

  // Negative 1 (baseline without spill slot): `ReconcileGlobalAllocPriorities`
  // bumps `r74` above `uses[$17] = 3`, and without a spill slot on `$3 v1` it
  // stays bumped.
  GlobalAllocReplayReport base_rep;
  const auto baseline = InvertGlobalAlloc(build_cfg(/*with_spill_slot_on_r74=*/false,
                                                    /*high_natural_refs_r74=*/false),
                                          o2_prof, &base_rep);
  ASSERT_TRUE(baseline.ok()) << baseline.status();
  EXPECT_EQ(base_rep.primary_mismatches, 0);
  EXPECT_GT(baseline->sideband.reg_n_refs.at(74), baseline->sideband.reg_n_refs.at(75))
      << baseline->FormatSummary();

  // Positive: with `$3 v1` spilled, B0's locked local block alloc prevents
  // bumping `r75` (`$17 s1`) above `q = {r73, r76}` (`$16 s0`), so
  // `TryLowerBumpedSpilledHardRegOwners` lowers `r74` back to its natural
  // `orig_reg_n_refs == 2` (scaling `reg_live_length[74]` down proportionally
  // to preserve `prio(74) >= prio(77)`), restoring `(2, 3) < (3, 17)` while
  // preserving `r75 -> $17`.
  GlobalAllocReplayReport pos_rep;
  const auto pos = InvertGlobalAlloc(build_cfg(/*with_spill_slot_on_r74=*/true,
                                               /*high_natural_refs_r74=*/false),
                                     o2_prof, &pos_rep);
  ASSERT_TRUE(pos.ok()) << pos.status();
  EXPECT_EQ(pos_rep.primary_mismatches, 0);
  ASSERT_TRUE(pos->sideband.reg_renumber.contains(75));
  EXPECT_EQ(pos->sideband.reg_renumber.at(75), 17);
  EXPECT_EQ(pos->sideband.reg_n_refs.at(74), 2) << pos->FormatSummary();
  EXPECT_LE(pos->sideband.reg_n_refs.at(74), pos->sideband.reg_n_refs.at(75))
      << pos->FormatSummary();
  EXPECT_LT(pos->sideband.reg_live_length.at(74), baseline->sideband.reg_live_length.at(74));

  // Negative 2: when `r74`'s natural `orig_reg_n_refs == 8` already exceeds
  // `uses[$17] = 3`, `TryLowerBumpedSpilledHardRegOwners` refuses to fabricate
  // refs below `orig_reg_n_refs` (`reg_n_refs[74] >= 8`).
  const auto neg2 = InvertGlobalAlloc(build_cfg(/*with_spill_slot_on_r74=*/true,
                                                /*high_natural_refs_r74=*/true),
                                      o2_prof);
  ASSERT_TRUE(neg2.ok()) << neg2.status();
  EXPECT_GE(neg2->sideband.reg_n_refs.at(74), 8) << neg2->FormatSummary();
}

TEST_F(InvertGlobalAllocTest, RealizeGlobalAllocOrderPrefersNonDecreasingRefsPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  hooks->ApplyCompilationProfile(o2_prof);
  GlobalAllocOnlyInverseProvider provider;
  RightInverseVerifier verifier(ctx, hooks, &provider);

  // Two interfering call-crossing global allocnos `r73` (target `$17 s1`, higher
  // natural `reg_n_refs`) and `r74` (target `$16 s0`, lower natural `reg_n_refs`).
  // Because `flow.c` establishes a hard lower bound `reg_n_refs >= sum(loop_depth)`,
  // `RealizeGlobalAllocOrder` must raise `r74` upward rather than lowering `r73`
  // below its natural `orig_reg_n_refs` (positive), while still succeeding when
  // `r74`'s upward ref range is bounded by `CALLER_SAVE_PROFITABLE` (negative).
  auto build_cfg = [](bool r74_spilled_caller_save_capped) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.max_regno = 85;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 31};
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {73, 74, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 73) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 74) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"u0\"))) (reg:SI 73))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"u1\"))) (reg:SI 73))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"u2\"))) (reg:SI 73))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"u3\"))) (reg:SI 73))");
    if (r74_spilled_caller_save_capped) {
      for (int k = 0; k < 6; ++k) {
        const int p = 75 + k;
        cfg.sideband.basic_block_live_at_start[1].insert(p);
        b0.AddPatternOnly("(set (reg:SI " + std::to_string(p) + ") (mem:SI (symbol_ref:SI (\"cs_" +
                          std::to_string(k) + "\"))))");
        cfg.sideband.reg_renumber[p] = 18 + k;
      }
      b0.AddPatternOnly("(set (reg:SI 81) (mem:SI (symbol_ref:SI (\"cs_extra\"))))");
      cfg.sideband.basic_block_live_at_start[1].insert(81);
      cfg.sideband.reg_renumber[81] = 17;
    }
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    b0.rtl_insns.back().has_explicit_call_fusage = true;

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"out73\"))) (reg:SI 73)) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 74) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 74) (nil))");
    if (r74_spilled_caller_save_capped) {
      for (int k = 0; k < 6; ++k) {
        const int p = 75 + k;
        b1.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"out_" + std::to_string(k) +
                          "\"))) (reg:SI " + std::to_string(p) + ")) (expr_list:REG_DEAD (reg:SI " +
                          std::to_string(p) + ") (nil))");
      }
      b1.AddPatternOnly(
          "(set (mem:SI (symbol_ref:SI (\"out_extra\"))) (reg:SI 81)) "
          "(expr_list:REG_DEAD (reg:SI 81) (nil))");
    }
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    if (r74_spilled_caller_save_capped) {
      cfg.sideband.reg_renumber[73] = 16;
      // Leave `r74` unallocated (all callee-saved `s0..s7` occupied, and
      // `CALLER_SAVE_PROFITABLE` rejects caller-save when `refs <= 4 * calls`).
    } else {
      cfg.sideband.reg_renumber = {{73, 17}, {74, 16}};
    }
    return cfg;
  };

  // Positive: `r73` keeps `reg_n_refs >= 6` (natural flow count) while `r74`
  // rises upward above `r73` so `$16 s0` is allocated to `r74` first.
  {
    const RtlControlFlowGraph greg = build_cfg(/*r74_spilled_caller_save_capped=*/false);
    GlobalAllocReplayReport rep;
    const auto lreg = InvertGlobalAlloc(greg, o2_prof, &rep);
    ASSERT_TRUE(lreg.ok()) << lreg.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    EXPECT_GE(lreg->sideband.reg_n_refs.at(73), 6) << lreg->FormatSummary();
    EXPECT_GE(lreg->sideband.reg_n_refs.at(74), lreg->sideband.reg_n_refs.at(73))
        << lreg->FormatSummary();
    ctx->BeginFunction("upward_refs_pos");
    hooks->ApplyCompilationProfile(o2_prof);
    const RightInverseResult res = verifier.VerifyGlobalAllocRightInverse(greg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative: when `r74` is unallocated and call-crossing (`CALLER_SAVE_PROFITABLE`
  // caps `r74` refs at `<= 4`), `InvertGlobalAlloc` still achieves 0 mismatches
  // and passes live GCC `global_alloc`.
  {
    const RtlControlFlowGraph greg = build_cfg(/*r74_spilled_caller_save_capped=*/true);
    GlobalAllocReplayReport rep;
    const auto lreg = InvertGlobalAlloc(greg, o2_prof, &rep);
    ASSERT_TRUE(lreg.ok()) << lreg.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    EXPECT_LE(lreg->sideband.reg_n_refs.at(74), 4) << lreg->FormatSummary();
    ctx->BeginFunction("upward_refs_neg_cs_cap");
    hooks->ApplyCompilationProfile(o2_prof);
    const RightInverseResult res = verifier.VerifyGlobalAllocRightInverse(greg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertGlobalAllocTest,
       PseudoRegisterNumberingPermutationResolvesEqualPriorityTiesPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  hooks->ApplyCompilationProfile(o2_prof);

  // Two interfering call-crossing global allocnos `r73` (target `$17 s1`) and
  // `r74` (target `$16 s0`) with identical flow-computed `reg_n_refs == 2` and
  // `reg_live_length == 3` (`pri(73) == pri(74)`). `global.c:allocno_compare`
  // breaks equal-priority ties by ascending `regno` (`return *v1 - *v2`).
  auto build_tie_cfg = [](bool add_pass1_unalloc_and_pass2_spill) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 77;
    cfg.sideband.saved_gpr_regnos = {16, 17, 31};
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {73, 74, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 73) (mem:SI (symbol_ref:SI (\"in73\"))))");
    b0.AddPatternOnly("(set (reg:SI 74) (mem:SI (symbol_ref:SI (\"in74\"))))");
    if (add_pass1_unalloc_and_pass2_spill) {
      b0.AddPatternOnly("(set (reg:SI 75) (mem:SI (symbol_ref:SI (\"in75\"))))");
      cfg.sideband.basic_block_live_at_start[1].insert(75);
    }
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    b0.rtl_insns.back().has_explicit_call_fusage = true;

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"out73\"))) (reg:SI 73)) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    b1.AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"out74\"))) (reg:SI 74)) "
        "(expr_list:REG_DEAD (reg:SI 74) (nil))");
    if (add_pass1_unalloc_and_pass2_spill) {
      b1.AddPatternOnly(
          "(set (mem:SI (symbol_ref:SI (\"out75\"))) (reg:SI 75)) "
          "(expr_list:REG_DEAD (reg:SI 75) (nil))");
    }
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    cfg.sideband.reg_renumber = {{73, 17}, {74, 16}};
    if (add_pass1_unalloc_and_pass2_spill) {
      // `r75` is Pass-1 unallocated (not in `reg_renumber`); `r73` and `r74`
      // both overlap Pass-2 `spill_hard_reg` slots so their relative ascending
      // order `r73 < r74` MUST NOT be inverted.
      cfg.sideband.spill_slots.push_back(
          RtlSpillSlotInfo{.frame_offset = 16, .byte_size = 4, .recovered_pseudo_regno = 73});
      cfg.sideband.spill_slots.push_back(
          RtlSpillSlotInfo{.frame_offset = 20, .byte_size = 4, .recovered_pseudo_regno = 74});
    }
    return cfg;
  };

  // Positive 1: with default `allow_pseudo_renumbering = false`, original
  // pseudo numbers are preserved and `r74` must be bumped above `r73`.
  {
    const RtlControlFlowGraph greg = build_tie_cfg(/*add_pass1_unalloc_and_pass2_spill=*/false);
    GlobalAllocReplayReport rep;
    absl::btree_map<int, int> remap;
    const auto lreg =
        InvertGlobalAlloc(greg, o2_prof, &rep, /*allow_pseudo_renumbering=*/false, &remap);
    ASSERT_TRUE(lreg.ok()) << lreg.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    EXPECT_TRUE(remap.empty());
    EXPECT_GT(lreg->sideband.reg_n_refs.at(74), lreg->sideband.reg_n_refs.at(73))
        << lreg->FormatSummary();
  }

  // Positive 2: with `allow_pseudo_renumbering = true`, `InvertGlobalAlloc`
  // swaps `74 -> 73, 73 -> 74` with ZERO synthetic `reg_n_refs` or
  // `reg_live_length` edits, and live GCC `global_alloc` reproduces the exact
  // remapped hard registers EVEN AFTER fresh `ReconstructRtlLiveness` (Stage 8).
  {
    const RtlControlFlowGraph greg = build_tie_cfg(/*add_pass1_unalloc_and_pass2_spill=*/false);
    GlobalAllocReplayReport rep;
    absl::btree_map<int, int> remap;
    const auto lreg =
        InvertGlobalAlloc(greg, o2_prof, &rep, /*allow_pseudo_renumbering=*/true, &remap);
    ASSERT_TRUE(lreg.ok()) << lreg.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    ASSERT_EQ(remap.size(), 2u);
    EXPECT_EQ(remap.at(74), 73);
    EXPECT_EQ(remap.at(73), 74);
    EXPECT_EQ(lreg->sideband.reg_n_refs.at(73), 2) << lreg->FormatSummary();
    EXPECT_EQ(lreg->sideband.reg_n_refs.at(74), 2) << lreg->FormatSummary();
    EXPECT_EQ(lreg->sideband.reg_live_length.at(73), lreg->sideband.reg_live_length.at(74))
        << lreg->FormatSummary();

    // Verify live GCC `global_alloc` reproduces the exact remapped hard
    // registers with the unmodified flow-authentic `reg_n_refs` & `live_length`.
    RtlControlFlowGraph expected_greg = greg;
    ASSERT_TRUE(RemapPseudoRegistersInCfg(remap, &expected_greg));
    ctx->BeginFunction("piece3_tie_break_live_gcc");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot snap = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *lreg, {}, o2_prof.optimize_level, o2_prof.c_flags,
        o2_prof.gp_symbol_sizes);
    EXPECT_EQ(snap.post_state.sideband.reg_renumber, expected_greg.sideband.reg_renumber);
  }

  // Negative 1: `RemapPseudoRegistersInCfg` preserves `(note NOTE_INSN_LOOP_*)`
  // verbatim while remapping pseudo regs in instructions, notes, and sidebands.
  {
    RtlControlFlowGraph cfg = build_tie_cfg(/*add_pass1_unalloc_and_pass2_spill=*/false);
    cfg.rpo_blocks[1].instructions.insert(cfg.rpo_blocks[1].instructions.begin(),
                                          "(note NOTE_INSN_LOOP_BEG)");
    cfg.rpo_blocks[1].instructions.push_back("(note NOTE_INSN_LOOP_END)");
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    ASSERT_TRUE(RemapPseudoRegistersInCfg({{73, 74}, {74, 73}}, &cfg));
    EXPECT_EQ(cfg.rpo_blocks[1].instructions.front(), "(note NOTE_INSN_LOOP_BEG)");
    EXPECT_EQ(cfg.rpo_blocks[1].instructions.back(), "(note NOTE_INSN_LOOP_END)");
    EXPECT_EQ(cfg.sideband.reg_renumber.at(73), 16);
    EXPECT_EQ(cfg.sideband.reg_renumber.at(74), 17);
  }

  // Negative 2: Pass-1 unallocated spilled pseudo (`r75`) is never remapped,
  // and Pass-2 `spill_hard_reg`-overlapping pseudos (`r73 < r74`) refuse any
  // permutation that would invert their ascending order.
  {
    const RtlControlFlowGraph greg = build_tie_cfg(/*add_pass1_unalloc_and_pass2_spill=*/true);
    GlobalAllocReplayReport rep;
    absl::btree_map<int, int> remap;
    const auto lreg =
        InvertGlobalAlloc(greg, o2_prof, &rep, /*allow_pseudo_renumbering=*/true, &remap);
    ASSERT_TRUE(lreg.ok()) << lreg.status();
    EXPECT_FALSE(remap.contains(75));
    const int new_73 = remap.contains(73) ? remap.at(73) : 73;
    const int new_74 = remap.contains(74) ? remap.at(74) : 74;
    EXPECT_LT(new_73, new_74);
  }

  // Negative 3: pseudos listed in `sideband.pointer_regnos` are never permuted,
  // preserving `sideband.pointer_regnos` bit-for-bit on `.09.greg` snapshots.
  {
    RtlControlFlowGraph greg = build_tie_cfg(/*add_pass1_unalloc_and_pass2_spill=*/false);
    greg.sideband.pointer_regnos = {73};
    GlobalAllocReplayReport rep;
    absl::btree_map<int, int> remap;
    const auto lreg =
        InvertGlobalAlloc(greg, o2_prof, &rep, /*allow_pseudo_renumbering=*/true, &remap);
    ASSERT_TRUE(lreg.ok()) << lreg.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    EXPECT_FALSE(remap.contains(73));
    EXPECT_EQ(lreg->sideband.pointer_regnos, std::vector<int>({73}));
  }
}

TEST_F(InvertGlobalAllocTest, PreferredOrderRegnoInversionReducesSyntheticRefInflation) {
  // Mirrors `global.c:605-607` (`allocno_compare` regno tie-breaker): when two
  // conflicting call-crossing allocnos have unequal clean priorities
  // (`r72 -> $s1 = 17` with `refs = 2, len = 4` -> `pri = 5000` vs
  // `r73 -> $s0 = 16` with `refs = 2, len = 6` -> `pri = 3333`), renumbering
  // `r73 -> 72, r72 -> 73` lets the earlier-preferred allocno win the tie at
  // `pri = 5000` (`refs = 3`, L1 delta `1`) instead of requiring strict
  // `pri > 5000` (`refs = 4`, L1 delta `2`).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto build_cfg = [](int r72_hr, int r73_hr, bool r73_longer) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 31};
    cfg.sideband.max_regno = 76;
    cfg.sideband.reg_renumber = {{72, r72_hr}, {73, r73_hr}};
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {72, 73, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    if (r73_longer) {
      b0.instructions = {
          "(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
          "(set (reg:SI 8 t0) (plus:SI (reg:SI 6 a2) (const_int 3))) "
          "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
          "(set (reg:SI 72) (plus:SI (reg:SI 5 a1) (const_int 2))) "
          "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
          "(set (mem:SI (reg:SI 7 a3)) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
      };
    } else {
      b0.instructions = {
          "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
          "(set (reg:SI 8 t0) (plus:SI (reg:SI 6 a2) (const_int 3))) "
          "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
          "(set (reg:SI 73) (plus:SI (reg:SI 5 a1) (const_int 2))) "
          "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
          "(set (mem:SI (reg:SI 7 a3)) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
      };
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.instructions = {
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 73))) "
        "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 73) (nil)))",
        "(use (reg/i:SI 2 v0))",
    };
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return cfg;
  };

  // Positive: `r73` (longer live length, lower clean priority, target `$s0 = 16`)
  // has higher regno than `r72` (shorter live length, target `$s1 = 17`).
  // With `allow_pseudo_renumbering = true`, swapping `73 <-> 72` strictly reduces
  // `reg_n_refs` inflation (`4 -> 3`) while preserving 0 live-GCC mismatches.
  {
    const RtlControlFlowGraph greg = build_cfg(/*r72_hr=*/17, /*r73_hr=*/16, /*r73_longer=*/true);
    GlobalAllocReplayReport rep_no_renum;
    const auto lreg_no_renum =
        InvertGlobalAlloc(greg, o2_prof, &rep_no_renum, /*allow_pseudo_renumbering=*/false);
    ASSERT_TRUE(lreg_no_renum.ok()) << lreg_no_renum.status();
    EXPECT_EQ(rep_no_renum.primary_mismatches, 0);

    GlobalAllocReplayReport rep_renum;
    absl::btree_map<int, int> remap;
    const auto lreg_renum =
        InvertGlobalAlloc(greg, o2_prof, &rep_renum, /*allow_pseudo_renumbering=*/true, &remap);
    ASSERT_TRUE(lreg_renum.ok()) << lreg_renum.status();
    EXPECT_EQ(rep_renum.primary_mismatches, 0);
    ASSERT_EQ(remap.at(73), 72);
    ASSERT_EQ(remap.at(72), 73);
    EXPECT_LT(lreg_renum->sideband.reg_n_refs.at(72), lreg_no_renum->sideband.reg_n_refs.at(73));

    RtlControlFlowGraph expected_greg = greg;
    ASSERT_TRUE(RemapPseudoRegistersInCfg(remap, &expected_greg));
    ctx->BeginFunction("preferred_order_regno_inversion_live_gcc");
    hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const SubfunctionBoundarySnapshot snap = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kGlobalAlloc, *lreg_renum, {}, o2_prof.optimize_level, o2_prof.c_flags,
        o2_prof.gp_symbol_sizes);
    EXPECT_EQ(snap.post_state.sideband.reg_renumber, expected_greg.sideband.reg_renumber);
  }

  // Negative: when the longer-lived `$s0 = 16` allocno already has the lower
  // pseudo number (`r72 -> 16`, `r73 -> 17`), there is no preferred-order regno
  // inversion and `InvertGlobalAlloc` emits an empty remap.
  {
    const RtlControlFlowGraph greg = build_cfg(/*r72_hr=*/16, /*r73_hr=*/17, /*r73_longer=*/false);
    GlobalAllocReplayReport rep;
    absl::btree_map<int, int> remap;
    const auto lreg =
        InvertGlobalAlloc(greg, o2_prof, &rep, /*allow_pseudo_renumbering=*/true, &remap);
    ASSERT_TRUE(lreg.ok()) << lreg.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    EXPECT_TRUE(remap.empty());
  }
}

TEST_F(InvertGlobalAllocTest, AuthenticGlobalMismatchedPseudosPositiveAndNegative) {
  // Mirrors `flow.c:1679-1770` + `global.c:586-608`: when `InvertGlobalAlloc`
  // satisfies `greg` only by synthetically inflating `reg_n_refs` on a longer-
  // lived allocno (`r73 -> $s0 = 16` beating shorter `r72 -> $s1 = 17`),
  // `authentic_global_mismatched_pseudos` records the mismatched pseudos under
  // authentic pre-reconcile liveness (positive), while an already-authentic
  // assignment leaves `authentic_global_mismatched_pseudos` empty (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto build_cfg = [](int r72_hr, int r73_hr) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 74;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 31};
    cfg.sideband.reg_renumber[72] = r72_hr;
    cfg.sideband.reg_renumber[73] = r73_hr;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {29, 31, 72, 73};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.instructions = {
        "(set (reg:SI 73) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
        "(set (reg:SI 2 v0) (const_int 1))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 2)))",
        "(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 4 a0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
    };
    b0.SyncRtlInsnsFromInstructions();
    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.instructions = {
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 73))) "
        "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 73) (nil)))",
        "(use (reg/i:SI 2 v0))",
    };
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return cfg;
  };

  // Positive: longer-lived `r73` assigned `$s0` (16) requires synthetic ref
  // inflation, so `authentic_global_mismatched_pseudos`, `mismatch_sites`,
  // `mismatched_blocks`, and `inflated_global_pseudos` are populated.
  {
    GlobalAllocReplayReport rep;
    const auto lreg = InvertGlobalAlloc(build_cfg(/*r72_hr=*/17, /*r73_hr=*/16), o2_prof, &rep,
                                        /*allow_pseudo_renumbering=*/false);
    ASSERT_TRUE(lreg.ok()) << lreg.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    EXPECT_TRUE(rep.authentic_global_mismatched_pseudos.contains(73));
    EXPECT_FALSE(rep.authentic_global_mismatch_sites.empty());
    EXPECT_TRUE(rep.authentic_global_mismatched_blocks.contains(0));
    EXPECT_TRUE(rep.authentic_global_mismatched_blocks.contains(1));
    EXPECT_FALSE(rep.inflated_global_pseudos.empty());
  }
  // Negative: shorter-lived `r72` naturally wins `$s0` (16) authentically -> empty.
  {
    GlobalAllocReplayReport rep;
    const auto lreg = InvertGlobalAlloc(build_cfg(/*r72_hr=*/16, /*r73_hr=*/17), o2_prof, &rep,
                                        /*allow_pseudo_renumbering=*/false);
    ASSERT_TRUE(lreg.ok()) << lreg.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    EXPECT_TRUE(rep.authentic_global_mismatched_pseudos.empty());
    EXPECT_TRUE(rep.authentic_global_mismatch_sites.empty());
    EXPECT_TRUE(rep.authentic_global_mismatched_blocks.empty());
    EXPECT_TRUE(rep.inflated_global_pseudos.empty());
  }

  // Positive + Negative (`flow.c:1679-1686`, `global.c:364-398` at `-O1`):
  // when `!runs_sched1`, `ReconcileGlobalAllocPriorities` reconciles `r73`
  // (`$s0`) ahead of `r72` (`$s1`) by mutating `reg_live_length` without
  // inflating `reg_n_refs`, and `PopulateAuthenticGlobalMismatchReport` still
  // reports the live-length-mutated pseudo in `inflated_global_pseudos`
  // (positive), while the authentic assignment leaves it empty (negative).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  {
    GlobalAllocReplayReport rep;
    const auto lreg = InvertGlobalAlloc(build_cfg(/*r72_hr=*/17, /*r73_hr=*/16), o1_prof, &rep,
                                        /*allow_pseudo_renumbering=*/false);
    ASSERT_TRUE(lreg.ok()) << lreg.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    EXPECT_EQ(lreg->sideband.reg_n_refs.at(72), 2);
    EXPECT_EQ(lreg->sideband.reg_n_refs.at(73), 2);
    EXPECT_TRUE(rep.authentic_global_mismatched_pseudos.contains(73));
    EXPECT_FALSE(rep.inflated_global_pseudos.empty());
  }
  {
    GlobalAllocReplayReport rep;
    const auto lreg = InvertGlobalAlloc(build_cfg(/*r72_hr=*/16, /*r73_hr=*/17), o1_prof, &rep,
                                        /*allow_pseudo_renumbering=*/false);
    ASSERT_TRUE(lreg.ok()) << lreg.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    EXPECT_TRUE(rep.authentic_global_mismatched_pseudos.empty());
    EXPECT_TRUE(rep.inflated_global_pseudos.empty());
  }
}

TEST_F(InvertGlobalAllocTest,
       TryLowerBumpedSpilledHardRegOwnersDensityFallbackPositiveAndNegative) {
  // Mirrors `reload1.c:3594-3638` (`order_regs_for_reload`) +
  // `global.c:594-608, 1115-1156`: when `r74` (`$3 v1`, spilled, `orig_refs = 2`,
  // `len = 9`) is bumped to `cur_refs = 4` (`pri = 888`) to beat `r77` (`$4 a0`,
  // `3` refs, `len = 8`, `pri = 375`) while staying below `r79` (`$2 v0`, `5`
  // refs, `len = 11`, `pri = 909`), Pass 0 (`preserve_density = false`) scales
  // `r74`'s length to `2` (`pri = 1000 > 909`), jumping above `r79` and failing
  // `VerifyOrRollbackGlobalAllocRefs`. Pass 1 (`preserve_density = true`) sets
  // `new_len = ceil(2 * 9 / 4) = 5` (`pri = 400`, `375 < 400 < 909`), lowering
  // `uses[$3]` `4 -> 2 < uses[$17] = 3` cleanly (positive). When `r77` has
  // higher priority (`len = 6`, `pri = 500 > 400`), both passes fail and roll
  // back (negative).
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  auto build_cfg = [&](bool high_r77_prio) {
    RtlControlFlowGraph greg_cfg;
    greg_cfg.pass = RtlPassKind::kGreg;
    greg_cfg.sideband.basic_block_live_at_start[0] = {20, 21, 29, 31};
    greg_cfg.sideband.basic_block_live_at_start[1] = {20, 21, 29, 31};
    greg_cfg.sideband.basic_block_live_at_start[2] = {20, 21, 29, 31, 74, 77, 78, 79};

    // B0: locked local-alloc setup (`q = {73, 76}` on `$16 s0`, `r75` on
    // `$17 s1` with `3` refs) blocking upward bump of `$17 s1`.
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 73) (const_int 1))");
    for (int u = 0; u < 7; ++u) {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int " +
                        std::to_string(4 + 4 * u) + "))) (reg:SI 73))");
    }
    for (int pad = 0; pad < 10; ++pad) {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int " +
                        std::to_string(40 + 4 * pad) + "))) (reg:SI 21 s5))");
    }
    b0.AddPatternOnly("(set (reg:SI 75) (const_int 2))");
    for (int c = 1; c <= 3; ++c) {
      b0.AddPatternOnly("(parallel[ (call (mem:SI (symbol_ref:SI (\"callee" + std::to_string(c) +
                        "\"))) (const_int 16)) (clobber (reg:SI 31 ra)) ] )");
    }
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 84))) (reg:SI 75))");
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 88))) (reg:SI 75)) "
        "(expr_list:REG_DEAD (reg:SI 75) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 76) (plus:SI (reg:SI 73) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 92))) (reg:SI 76))");
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 96))) (reg:SI 76)) "
        "(expr_list:REG_DEAD (reg:SI 76) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    // B1 -> B2: K4 clique `{79, 74, 77, 78}` with exact live lengths
    // `r79: 5 refs / len 11 (pri 909)`, `r74: 2 refs / len 9 (orig 222,
    // bumped 4->888, pass0 2/2=1000>909, pass1 2/5=400)`,
    // `r77: 3 refs / len 8 (pri 375)` vs `len 6 (pri 500)`,
    // `r78: 2 refs / len 11 (pri 181)`.
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly("(set (reg:SI 79) (const_int 7))");   // idx 0
    b1.AddPatternOnly("(set (reg:SI 78) (const_int 13))");  // idx 1
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 100))) (reg:SI 79))");  // 2
    b1.AddPatternOnly("(set (reg:SI 74) (const_int 9))");  // idx 3
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 108))) (reg:SI 79))");  // 4
    if (!high_r77_prio) {
      b1.AddPatternOnly("(set (reg:SI 77) (const_int 11))");  // idx 5
    } else {
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 104))) (reg:SI 21 s5))");
    }
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 116))) (reg:SI 79))");  // 6
    if (high_r77_prio) {
      b1.AddPatternOnly("(set (reg:SI 77) (const_int 11))");  // idx 7
    } else {
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 112))) (reg:SI 21 s5))");
    }
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 120))) (reg:SI 77))");  // 8
    b1.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 124))) (reg:SI 21 s5))");  // 9
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 128))) (reg:SI 79)) "
        "(expr_list:REG_DEAD (reg:SI 79) (nil))");  // idx 10 -> len(79) = 11
    b2.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 132))) (reg:SI 74)) "
        "(expr_list:REG_DEAD (reg:SI 74) (nil))");  // idx 11 -> len(74) = 10/9
    b2.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 136))) (reg:SI 77)) "
        "(expr_list:REG_DEAD (reg:SI 77) (nil))");  // idx 12 -> len(77) = 8/6
    b2.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 20 s4) (const_int 140))) (reg:SI 78)) "
        "(expr_list:REG_DEAD (reg:SI 78) (nil))");  // idx 13 -> len(78) = 12
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    greg_cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    greg_cfg.sideband.reg_renumber = {
        {73, 16}, {74, 3}, {75, 17}, {76, 2}, {77, 4}, {78, 5}, {79, 2},
    };
    greg_cfg.sideband.spill_slots.push_back(
        RtlSpillSlotInfo{.frame_offset = 16, .byte_size = 4, .recovered_pseudo_regno = 74});
    return greg_cfg;
  };

  // Positive: Pass 0 (`preserve_density = false`) jumps above `r79` (`pri 1000
  // > 909`) and fails; Pass 1 (`preserve_density = true`) sets `len = 5`
  // (`pri = 400`, `375 < 400 < 909`) and lowers `r74` back to `2` refs!
  {
    GlobalAllocReplayReport rep;
    const auto lreg = InvertGlobalAlloc(build_cfg(/*high_r77_prio=*/false), o2_prof, &rep);
    ASSERT_TRUE(lreg.ok()) << lreg.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    EXPECT_EQ(lreg->sideband.reg_n_refs.at(74), 2);
    EXPECT_LT(lreg->sideband.reg_n_refs.at(74), lreg->sideband.reg_n_refs.at(75));
    // Verify Pass 1 (density-preserving `len >= 5`) rather than Pass 0 (`len == 2`) succeeded.
    EXPECT_GE(lreg->sideband.reg_live_length.at(74), 5);
  }

  // Negative: when `r77` has higher priority (`pri = 500 > 400`), Pass 0 fails
  // against `r79` AND Pass 1 fails against `r77`, so lowering rolls back.
  {
    GlobalAllocReplayReport rep;
    const auto lreg = InvertGlobalAlloc(build_cfg(/*high_r77_prio=*/true), o2_prof, &rep);
    ASSERT_TRUE(lreg.ok()) << lreg.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
    EXPECT_GT(lreg->sideband.reg_n_refs.at(74), 2);
  }
}

TEST_F(InvertGlobalAllocTest, SpilledUseOnlyCombineAnchorPreservesSidebandPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto build_cfg = [](bool mark_r90_spilled) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 91;
    cfg.sideband.frame_size_bytes = 0;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.reg_renumber[72] = 4;
    if (mark_r90_spilled) {
      cfg.sideband.spill_slots.push_back(
          RtlSpillSlotInfo{.frame_offset = 4, .byte_size = 4, .recovered_pseudo_regno = 90});
    }
    cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {4, 29, 31, 72};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.instructions = {"(set (reg:SI 72) (reg:SI 4 a0))"};
    b0.SyncRtlInsnsFromInstructions();
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.instructions = {
        "(use (reg:SI 90)) (expr_list:REG_DEAD (reg:SI 90) (nil))",
        "(set (reg/i:SI 2 v0) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))",
        "(use (reg/i:SI 2 v0))",
    };
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return cfg;
  };
  // Positive: spilled `USE`-only anchor retains `reg_n_refs=2, reg_n_sets=1,
  // reg_live_length=-1` and stays cleared from `basic_block_live_at_start`.
  {
    const auto lreg = InvertGlobalAlloc(build_cfg(/*mark_r90_spilled=*/true), o2_prof, nullptr,
                                        /*allow_pseudo_renumbering=*/false);
    ASSERT_TRUE(lreg.ok()) << lreg.status();
    ASSERT_TRUE(lreg->sideband.reg_n_refs.contains(90));
    EXPECT_EQ(lreg->sideband.reg_n_refs.at(90), 2);
    ASSERT_TRUE(lreg->sideband.reg_n_sets.contains(90));
    EXPECT_EQ(lreg->sideband.reg_n_sets.at(90), 1);
    ASSERT_TRUE(lreg->sideband.reg_live_length.contains(90));
    EXPECT_EQ(lreg->sideband.reg_live_length.at(90), -1);
    for (const auto& [_, live_set] : lreg->sideband.basic_block_live_at_start) {
      EXPECT_FALSE(live_set.contains(90));
    }
  }
  // Negative: non-spilled `USE`-only pseudo has its sideband cleared.
  {
    const auto lreg = InvertGlobalAlloc(build_cfg(/*mark_r90_spilled=*/false), o2_prof, nullptr,
                                        /*allow_pseudo_renumbering=*/false);
    ASSERT_TRUE(lreg.ok()) << lreg.status();
    EXPECT_FALSE(lreg->sideband.reg_n_refs.contains(90));
  }
}

TEST_F(InvertGlobalAllocTest, SpilledCallCrossingCallerSaveParityReportsMinimalDominatedSite) {
  // Mirrors `global.c:1078-1095` (`CALLER_SAVE_PROFITABLE`) +
  // `HasZeroMismatchLowerRegDominance`: a spilled call-crossing pseudo `r73`
  // (`target_hr = -1`, `calls_crossed = 1`, `n_refs = 2 <= 4`) cannot become
  // caller-saved to absorb a strictly lower free register (`$4 a0`) dominating
  // `r72` (`target_hr = 10 $t2`). Stage 4 reports the minimal 1-pseudo dominated
  // site `r72 (target=10, sim=4)` rather than unreconciled noise.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-G", "0", "-Wa,-O2"}};
  auto build_cfg = [](bool r73_profitable) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.max_regno = 74;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.saved_gpr_regnos = {16, 30, 31};
    // `r72` targets `$10 t2` while `$4 a0` dies before `r72` and `r73` are born.
    cfg.sideband.reg_renumber[72] = 10;
    // `r73` is spilled (`target_hr = -1`), crosses 1 call, conflicts with `r72`.
    cfg.sideband.spill_slots.push_back(
        RtlSpillSlotInfo{.frame_offset = 16, .byte_size = 4, .recovered_pseudo_regno = 73});
    // Hard regs `$2, $3, $5..$9` stay live across `r72`, and callee-saved
    // `$16..$23, $30` stay live across `r73`, leaving only `$4 a0` free below
    // `$10 t2` across both `r72` and `r73`.
    cfg.sideband.basic_block_live_at_start[0] = {2,  3,  4,  5,  6,  7,  8,  9,  16, 17,
                                                 18, 19, 20, 21, 22, 23, 29, 30, 31};
    cfg.sideband.basic_block_live_at_start[1] = {2,  3,  5,  6,  7,  8,  9,  11, 16, 17, 18,
                                                 19, 20, 21, 22, 23, 29, 30, 31, 72, 73};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.instructions = {
        "(set (reg:SI 11 t3) (plus:SI (reg:SI 4 a0) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))))",
        "(set (reg:SI 72) (const_int 0))",
    };
    if (r73_profitable) {
      b0.instructions.push_back("(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int 1)))");
      b0.instructions.push_back("(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int 2)))");
      b0.instructions.push_back("(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int 3)))");
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.instructions = {
        "(set (reg:SI 11 t3) (plus:SI (reg:SI 11 t3) (reg:SI 2 v0))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        "(set (reg:SI 11 t3) (plus:SI (reg:SI 11 t3) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
        "(set (reg:SI 11 t3) (plus:SI (reg:SI 11 t3) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
        "(set (reg:SI 11 t3) (plus:SI (reg:SI 11 t3) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
        "(set (reg:SI 11 t3) (plus:SI (reg:SI 11 t3) (reg:SI 7 a3))) "
        "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))",
        "(set (reg:SI 11 t3) (plus:SI (reg:SI 11 t3) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
        "(set (reg:SI 11 t3) (plus:SI (reg:SI 11 t3) (reg:SI 9 t1))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))",
        "(set (reg:SI 11 t3) (plus:SI (reg:SI 11 t3) (reg:SI 72))) "
        "(expr_list:REG_DEAD (reg:SI 72) (nil))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 11 t3)) "
        "(expr_list:REG_DEAD (reg:SI 11 t3) (nil))",
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 0))) (clobber (reg:SI 31 ra)) ] )",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 73))) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 17 s1))) "
        "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 18 s2))) "
        "(expr_list:REG_DEAD (reg:SI 18 s2) (nil))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 19 s3))) "
        "(expr_list:REG_DEAD (reg:SI 19 s3) (nil))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 20 s4))) "
        "(expr_list:REG_DEAD (reg:SI 20 s4) (nil))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 21 s5))) "
        "(expr_list:REG_DEAD (reg:SI 21 s5) (nil))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 22 s6))) "
        "(expr_list:REG_DEAD (reg:SI 22 s6) (nil))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 23 s7))) "
        "(expr_list:REG_DEAD (reg:SI 23 s7) (nil))",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 30 fp))) "
        "(expr_list:REG_DEAD (reg:SI 30 fp) (nil))",
        "(use (reg/i:SI 2 v0))",
    };
    b1.SyncRtlInsnsFromInstructions();
    b1.rtl_insns[9].has_explicit_call_fusage = true;
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return cfg;
  };

  // Positive: non-profitable spilled `r73` (`n_refs = 2 <= 4`) cannot absorb
  // `$4 a0`, so `r72` is reported as the sole dominated mismatch `(10, 4)`.
  {
    GlobalAllocReplayReport rep;
    const auto lreg = InvertGlobalAlloc(build_cfg(/*r73_profitable=*/false), o2_prof, &rep,
                                        /*allow_pseudo_renumbering=*/false);
    ASSERT_TRUE(lreg.ok()) << lreg.status();
    EXPECT_EQ(rep.primary_mismatches, 1);
    ASSERT_EQ(rep.mismatch_sites.size(), 1u);
    EXPECT_EQ(rep.mismatch_sites[0].regno, 72);
    EXPECT_EQ(rep.mismatch_sites[0].target_hr, 10);
    EXPECT_EQ(rep.mismatch_sites[0].sim_hr, 4);
  }
  // Contrast: when `r73` IS `CALLER_SAVE_PROFITABLE` (`n_refs = 8 > 4 * 1`),
  // `r73` can legally absorb `$4 a0` so `r72` is NOT unavoidably dominated.
  {
    GlobalAllocReplayReport rep;
    const auto lreg = InvertGlobalAlloc(build_cfg(/*r73_profitable=*/true), o2_prof, &rep,
                                        /*allow_pseudo_renumbering=*/false);
    ASSERT_TRUE(lreg.ok()) << lreg.status();
    EXPECT_EQ(rep.primary_mismatches, 0);
  }
}

INSTANTIATE_TEST_SUITE_P(AllCases, InvertGlobalAllocCorpusTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

}  // namespace
}  // namespace rom_nom_nom::lifter
