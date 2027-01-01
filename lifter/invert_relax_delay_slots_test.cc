#include "lifter/invert_relax_delay_slots.h"

#include <cstddef>
#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "core/round_trip_test_cases.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/right_inverse_verifier.h"
#include "gcc_harness/shared_corpus_trace_loader.h"
#include "gcc_harness/subfunction_inverse_provider.h"
#include "gtest/gtest.h"
#include "lifter/pass01_dbr_schedule.h"

namespace rom_nom_nom::lifter {
namespace {

using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;
using ::rom_nom_nom::gcc_harness::RightInverseResult;
using ::rom_nom_nom::gcc_harness::RightInverseVerifier;
using ::rom_nom_nom::gcc_harness::SubfunctionBoundarySnapshot;
using ::rom_nom_nom::gcc_harness::SubfunctionId;
using ::rom_nom_nom::gcc_harness::SubfunctionInverseProvider;

// Subclasses `SubfunctionInverseProvider` directly so that
// `RightInverseVerifier` exercises only the production `lifter/`
// implementation of `InvertRelaxDelaySlots` (and Stage 1 composition).
class ProductionRelaxDelaySlotsProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertRelaxDelaySlots(
      const RtlControlFlowGraph& dbr_relaxed_cfg_x) const override {
    return ::rom_nom_nom::lifter::InvertRelaxDelaySlots(dbr_relaxed_cfg_x);
  }

  RtlControlFlowGraph InvertDbrSchedule(const RtlControlFlowGraph& dbr_cfg_x) const override {
    return ::rom_nom_nom::lifter::InvertPass01DbrSchedule(dbr_cfg_x);
  }

  RtlControlFlowGraph InvertDbrSchedule(const RtlControlFlowGraph& dbr_cfg_x,
                                        const CompilationProfile& profile) const override {
    return ::rom_nom_nom::lifter::InvertPass01DbrSchedule(dbr_cfg_x, profile);
  }
};

// Adversarial inverse provider that strips `insn/s` (`INSN_FROM_TARGET_P`)
// without inverting the branch so `RightInverseVerifier` rejects it.
class StrippedInStructRelaxDelaySlotsProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertRelaxDelaySlots(
      const RtlControlFlowGraph& dbr_relaxed_cfg_x) const override {
    RtlControlFlowGraph bad = ::rom_nom_nom::lifter::InvertRelaxDelaySlots(dbr_relaxed_cfg_x);
    if (!bad.rpo_blocks.empty() && !bad.rpo_blocks[0].instructions.empty()) {
      std::string& s = bad.rpo_blocks[0].instructions.back();
      const size_t pos = s.find("(insn/s ");
      if (pos != std::string::npos) {
        s.replace(pos, 8, "(insn ");
        bad.rpo_blocks[0].SyncRtlInsnsFromInstructions();
      }
    }
    return bad;
  }
};

// Deliberately broken inverse provider for negative verification tests.
class WrongRelaxDelaySlotsProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertRelaxDelaySlots(
      const RtlControlFlowGraph& dbr_relaxed_cfg_x) const override {
    RtlControlFlowGraph bad = dbr_relaxed_cfg_x;
    if (!bad.rpo_blocks.empty()) {
      bad.rpo_blocks[0].instructions = {
          "(set (reg/i:SI 2 v0) (const_int 999))",
          "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
      };
      bad.rpo_blocks[0].successors.clear();
    }
    return bad;
  }
};

// Subcase I.2 (`reorg.c:3787-3818`): Bare conditional branch inverted around a
// bare unconditional jump.
TEST(InvertRelaxDelaySlotsTest, BareConditionalBranchInvertedAroundUnconditionalJumpRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  RtlControlFlowGraph relaxed_cfg;
  relaxed_cfg.pass = RtlPassKind::kDbr;
  relaxed_cfg.rpo_blocks.resize(3);
  relaxed_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) "
      "(label_ref L0) (pc)))");
  relaxed_cfg.rpo_blocks[0].successors = {2, 1};
  relaxed_cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 10))");
  relaxed_cfg.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  relaxed_cfg.rpo_blocks[2].has_label = true;
  relaxed_cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 20))");
  relaxed_cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(relaxed_cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
  EXPECT_TRUE(absl::StrContains(lifted.rpo_blocks[0].instructions[0], "(eq:SI"));
  EXPECT_EQ(lifted.rpo_blocks[0].successors, (std::vector<size_t>{2, 1}));
  EXPECT_EQ(lifted.rpo_blocks[1].instructions,
            std::vector<std::string>{"(set (pc) (label_ref L1))"});
  EXPECT_EQ(lifted.rpo_blocks[1].successors, std::vector<size_t>{3});

  const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(relaxed_cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

// Subcase I.2 (`reorg.c:3787-3818`): Bare conditional branch preceded by
// setup instructions in the same block inverted around a bare unconditional
// jump.
TEST(InvertRelaxDelaySlotsTest,
     BareConditionalBranchWithSetupInvertedAroundUnconditionalJumpRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  RtlControlFlowGraph relaxed_cfg;
  relaxed_cfg.pass = RtlPassKind::kDbr;
  relaxed_cfg.rpo_blocks.resize(3);
  relaxed_cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
  relaxed_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
      "(label_ref L0) (pc)))");
  relaxed_cfg.rpo_blocks[0].successors = {2, 1};
  relaxed_cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 1))");
  relaxed_cfg.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  relaxed_cfg.rpo_blocks[2].has_label = true;
  relaxed_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
  relaxed_cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(relaxed_cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
  EXPECT_TRUE(absl::StrContains(lifted.rpo_blocks[0].instructions.back(), "(ne:SI"));
  EXPECT_EQ(lifted.rpo_blocks[0].successors, (std::vector<size_t>{2, 1}));
  EXPECT_EQ(lifted.rpo_blocks[1].instructions,
            std::vector<std::string>{"(set (pc) (label_ref L1))"});
  EXPECT_EQ(lifted.rpo_blocks[1].successors, std::vector<size_t>{3});

  const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(relaxed_cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

// Subcase I.3 (`reorg.c:3829-3851`): Bare conditional jump followed by a bare
// unconditional jump where `mostly_true_jump > 0` on the other target caused
// `relax_delay_slots` to invert the conditional jump and swap targets.
TEST(InvertRelaxDelaySlotsTest,
     BareMostlyTrueConditionalBranchSwappedWithUnconditionalJumpRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  // In PRE (`lifted`), B1 (`L0`) has the backward conditional jump
  // `(ne:SI $2 0)` to B1 (`L0`, `mostly_true_jump > 0`), and B2 has the bare
  // forward jump to B4 (`L2`). `relax_delay_slots` (`reorg.c:3834`) inverts B1
  // to `(eq:SI $2 0)` targeting B4 (`L2`) and redirects B2 to B1 (`L0`),
  // producing `relaxed_cfg`.
  RtlControlFlowGraph relaxed_cfg;
  relaxed_cfg.pass = RtlPassKind::kDbr;
  relaxed_cfg.sideband.saved_gpr_regnos = {31};
  relaxed_cfg.rpo_blocks.resize(5);
  relaxed_cfg.rpo_blocks[0].AddPatternOnly(
      "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
      "(const_int 0)) (label_ref L1) (pc)))) "
      "(insn (set (reg:SI 2 v0) (reg:SI 4 a0)))])");
  relaxed_cfg.rpo_blocks[0].successors = {3, 1};
  relaxed_cfg.rpo_blocks[1].has_label = true;
  relaxed_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int -1)))");
  relaxed_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) "
      "(label_ref L2) (pc)))");
  relaxed_cfg.rpo_blocks[1].successors = {4, 2};
  relaxed_cfg.rpo_blocks[2].AddPatternOnly("(set (pc) (label_ref L0))");
  relaxed_cfg.rpo_blocks[2].successors = {1};
  relaxed_cfg.rpo_blocks[3].has_label = true;
  relaxed_cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int -1))");
  relaxed_cfg.rpo_blocks[3].successors = {4};
  relaxed_cfg.rpo_blocks[4].has_label = true;
  relaxed_cfg.rpo_blocks[4].AddPatternOnly("(use (reg/i:SI 2 v0))");
  relaxed_cfg.rpo_blocks[4].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(relaxed_cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 5u);
  EXPECT_TRUE(absl::StrContains(lifted.rpo_blocks[1].instructions.back(), "(ne:SI"));
  EXPECT_EQ(lifted.rpo_blocks[1].successors, (std::vector<size_t>{1, 2}));
  EXPECT_EQ(lifted.rpo_blocks[2].successors, std::vector<size_t>{4});

  const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(relaxed_cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

// Subcase I.1 (`reorg.c:3775`): Bare unconditional jump to `b + 1` after a
// `div`/`mod` parallel instruction restored.
TEST(InvertRelaxDelaySlotsTest, BareUnconditionalJumpAfterDivModParallelRestoredRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  RtlControlFlowGraph relaxed_cfg;
  relaxed_cfg.pass = RtlPassKind::kDbr;
  relaxed_cfg.sideband.saved_gpr_regnos = {31};
  relaxed_cfg.rpo_blocks.resize(3);
  relaxed_cfg.rpo_blocks[0].AddPatternOnly(
      "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 5 a1) "
      "(const_int 0)) (label_ref L0) (pc)))) "
      "(insn/s (set (reg:SI 2 v0) (const_int 0)))])");
  relaxed_cfg.rpo_blocks[0].successors = {2, 1};
  relaxed_cfg.rpo_blocks[1].AddPatternOnly(
      "(parallel[ (set (reg:SI 2 v0) (div:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
      "(set (reg:SI 3 v1) (mod:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
      "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) "
      "(clobber (reg:SI 66 accum)) ] )");
  relaxed_cfg.rpo_blocks[1].successors = {2};
  relaxed_cfg.rpo_blocks[2].has_label = true;
  relaxed_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
  relaxed_cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(relaxed_cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
  ASSERT_EQ(lifted.rpo_blocks[1].instructions.size(), 2u);
  EXPECT_EQ(lifted.rpo_blocks[1].instructions.back(), "(set (pc) (label_ref L0))");

  const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(relaxed_cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

// Subcase II.6 (`reorg.c:3993-4034`): Non-annulled `SEQUENCE` conditional
// branch inverted around a bare unconditional jump to the shared return
// epilogue block, flipping `insn/s` back to `insn`.
TEST(InvertRelaxDelaySlotsTest,
     NonAnnulledSequenceConditionalBranchInvertedAroundUnconditionalJumpRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  RtlControlFlowGraph relaxed_cfg;
  relaxed_cfg.pass = RtlPassKind::kDbr;
  relaxed_cfg.sideband.saved_gpr_regnos = {31};
  relaxed_cfg.rpo_blocks.resize(3);
  relaxed_cfg.rpo_blocks[0].AddPatternOnly(
      "(sequence [(jump_insn (set (pc) (if_then_else (gt:SI (reg/v:SI 4 a0) "
      "(const_int 0)) (label_ref L0) (pc)))) "
      "(insn/s (set (reg/i:SI 2 v0) (const_int 1)))])");
  relaxed_cfg.rpo_blocks[0].successors = {2, 1};
  relaxed_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (ashiftrt:SI (reg/v:SI 4 a0) (const_int 31))) "
      "(expr_list:REG_DEAD (reg/v:SI 4 a0) (nil))");
  relaxed_cfg.rpo_blocks[1].successors = {2};
  relaxed_cfg.rpo_blocks[2].has_label = true;
  relaxed_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
  relaxed_cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(relaxed_cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[0],
            "(sequence [(jump_insn (set (pc) (if_then_else (le:SI (reg/v:SI 4 a0) "
            "(const_int 0)) (label_ref L0) (pc)))) "
            "(insn (set (reg/i:SI 2 v0) (const_int 1)))])");
  EXPECT_EQ(lifted.rpo_blocks[0].successors, (std::vector<size_t>{2, 1}));
  EXPECT_EQ(lifted.rpo_blocks[1].instructions,
            std::vector<std::string>{"(set (pc) (label_ref L1))"});
  EXPECT_EQ(lifted.rpo_blocks[1].successors, std::vector<size_t>{3});

  const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(relaxed_cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

// Subcase II.6 (`reorg.c:3993-4034`): Non-annulled `SEQUENCE` conditional
// branch inverted around a bare unconditional jump to the trailing empty
// `end_of_function_label` block.
TEST(InvertRelaxDelaySlotsTest,
     NonAnnulledSequenceConditionalBranchInvertedAroundReturnRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  RtlControlFlowGraph relaxed_cfg;
  relaxed_cfg.pass = RtlPassKind::kDbr;
  relaxed_cfg.sideband.saved_gpr_regnos = {31};
  relaxed_cfg.rpo_blocks.resize(3);
  relaxed_cfg.rpo_blocks[0].AddPatternOnly(
      "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
      "(const_int 0)) (label_ref L0) (pc)))) "
      "(insn/s (set (reg/i:SI 2 v0) (const_int 0)))])");
  relaxed_cfg.rpo_blocks[0].successors = {2, 1};
  relaxed_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
  relaxed_cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
  relaxed_cfg.rpo_blocks[1].successors = {2};
  relaxed_cfg.rpo_blocks[2].has_label = true;

  const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(relaxed_cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[0],
            "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 4 a0) "
            "(const_int 0)) (label_ref L0) (pc)))) "
            "(insn (set (reg/i:SI 2 v0) (const_int 0)))])");
  EXPECT_EQ(lifted.rpo_blocks[0].successors, (std::vector<size_t>{2, 1}));
  EXPECT_EQ(lifted.rpo_blocks[1].instructions,
            std::vector<std::string>{"(set (pc) (label_ref L1))"});
  EXPECT_EQ(lifted.rpo_blocks[1].successors, std::vector<size_t>{3});
  EXPECT_TRUE(lifted.rpo_blocks[2].has_label);
  EXPECT_TRUE(lifted.rpo_blocks[3].has_label);
  EXPECT_TRUE(lifted.rpo_blocks[3].instructions.empty());

  const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(relaxed_cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

// Subcase II.5 (`reorg.c:3939-3973`): Non-annulled `SEQUENCE` unconditional
// jump to the immediately following block `b + 1` unwrapped by
// `delete_scheduled_jump`.
TEST(InvertRelaxDelaySlotsTest,
     NonAnnulledSequenceUnconditionalJumpToNextBlockUnwrappedRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  // Case A: Preceded by another unconditional `SEQUENCE` jump to `b + 1`.
  {
    RtlControlFlowGraph relaxed_cfg;
    relaxed_cfg.pass = RtlPassKind::kDbr;
    relaxed_cfg.rpo_blocks.resize(4);
    relaxed_cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
        "(const_int 0)) (label_ref L0) (pc)))) "
        "(insn (set (reg:SI 2 v0) (const_int 1)))])");
    relaxed_cfg.rpo_blocks[0].successors = {2, 1};
    relaxed_cfg.rpo_blocks[1].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (label_ref L1))) "
        "(insn (set (reg/i:SI 2 v0) (const_int 20)))])");
    relaxed_cfg.rpo_blocks[1].successors = {3};
    relaxed_cfg.rpo_blocks[2].has_label = true;
    relaxed_cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 30))");
    relaxed_cfg.rpo_blocks[2].successors = {3};
    relaxed_cfg.rpo_blocks[3].has_label = true;
    relaxed_cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    relaxed_cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(relaxed_cfg);
    ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
    EXPECT_EQ(lifted.rpo_blocks[2].instructions[0],
              "(sequence [(jump_insn (set (pc) (label_ref L1))) "
              "(insn (set (reg/i:SI 2 v0) (const_int 30)))])");

    const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(relaxed_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Case B: Diamond fallthrough arm with `REG_DEAD (const_int 0)`.
  {
    RtlControlFlowGraph relaxed_cfg;
    relaxed_cfg.pass = RtlPassKind::kDbr;
    relaxed_cfg.rpo_blocks.resize(3);
    relaxed_cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 2 v0) "
        "(const_int 0)) (pc) (label_ref L0)))) "
        "(insn/s (set (reg/v:SI 2 v0) (minus:SI (reg/v:SI 4 a0) (reg/v:SI 5 a1))) "
        "(expr_list:REG_DEAD (const_int 0) (nil)))])");
    relaxed_cfg.rpo_blocks[0].successors = {2, 1};
    relaxed_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg/v:SI 2 v0) (plus:SI (reg/v:SI 4 a0) (reg/v:SI 5 a1))) "
        "(expr_list:REG_DEAD (const_int 0) (nil))");
    relaxed_cfg.rpo_blocks[1].successors = {2};
    relaxed_cfg.rpo_blocks[2].has_label = true;
    relaxed_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    relaxed_cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(relaxed_cfg);
    ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
    EXPECT_EQ(lifted.rpo_blocks[1].instructions[0],
              "(sequence [(jump_insn (set (pc) (label_ref L0))) "
              "(insn (set (reg/v:SI 2 v0) (plus:SI (reg/v:SI 4 a0) (reg/v:SI 5 a1))) "
              "(expr_list:REG_DEAD (const_int 0) (nil)))])");

    const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(relaxed_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

// Subcase II.7 (`reorg.c:4038-4040` & `1866-1884`): `try_merge_delay_insns`
// merging a duplicate delay slot from a fallthrough `SEQUENCE` conditional jump,
// covering both killed-on-fallthrough (`jump_insn`) and live-on-fallthrough
// (`jump_insn/u`) CFGs with empty `basic_block_live_at_start`.
TEST(InvertRelaxDelaySlotsTest, TryMergeDelayInsnsFallthroughSequenceBranchMergedRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  // 1. Killed on fallthrough (`B2` overwrites `v0` before reading it):
  //    `B0` and `B1` both recover non-annulled `jump_insn`.
  {
    RtlControlFlowGraph killed_cfg;
    killed_cfg.pass = RtlPassKind::kDbr;
    killed_cfg.rpo_blocks.resize(4);
    killed_cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (lt:SI (reg:SI 4 a0) "
        "(const_int 0)) (label_ref L0) (pc)))) "
        "(insn (set (reg:SI 2 v0) (const_int -1)))])");
    killed_cfg.rpo_blocks[0].successors = {3, 1};
    killed_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L0) (pc)))");
    killed_cfg.rpo_blocks[1].successors = {3, 2};
    killed_cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
    killed_cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    killed_cfg.rpo_blocks[3].has_label = true;
    killed_cfg.rpo_blocks[3].AddPatternOnly("(use (reg:SI 2 v0))");
    killed_cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    ASSERT_TRUE(killed_cfg.sideband.basic_block_live_at_start.empty());

    const RtlControlFlowGraph lifted_killed = InvertRelaxDelaySlots(killed_cfg);
    ASSERT_EQ(lifted_killed.rpo_blocks.size(), 4u);
    EXPECT_EQ(lifted_killed.rpo_blocks[0].instructions[0],
              "(sequence [(jump_insn (set (pc) (if_then_else (lt:SI (reg:SI 4 a0) "
              "(const_int 0)) (label_ref L0) (pc)))) "
              "(insn/s (set (reg:SI 2 v0) (const_int -1)))])");
    EXPECT_EQ(lifted_killed.rpo_blocks[1].instructions[0],
              "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
              "(const_int 0)) (label_ref L0) (pc)))) "
              "(insn/s (set (reg:SI 2 v0) (const_int -1)))])");

    const RightInverseResult res_killed = verifier.VerifyRelaxDelaySlotsRightInverse(killed_cfg);
    EXPECT_TRUE(res_killed.matches) << res_killed.diff_detail;
  }

  // 2. Live on fallthrough (`B0` initializes `v0` and `B2` reads `v0`):
  //    `B0` recovers annulled `jump_insn/u` while `B1` recovers `jump_insn`,
  //    and `relax_delay_slots` (`try_merge_delay_insns`) clears `/u` on `B0`
  //    while merging `B1`'s duplicate delay slot.
  {
    RtlControlFlowGraph live_cfg;
    live_cfg.pass = RtlPassKind::kDbr;
    live_cfg.rpo_blocks.resize(4);
    live_cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 5 a1))");
    live_cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (lt:SI (reg:SI 4 a0) "
        "(const_int 0)) (label_ref L0) (pc)))) "
        "(insn (set (reg/i:SI 2 v0) (const_int -1)))])");
    live_cfg.rpo_blocks[0].successors = {3, 1};
    live_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L0) (pc)))");
    live_cfg.rpo_blocks[1].successors = {3, 2};
    live_cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (const_int 1)))");
    live_cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    live_cfg.rpo_blocks[3].has_label = true;
    live_cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    live_cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    ASSERT_TRUE(live_cfg.sideband.basic_block_live_at_start.empty());

    const RtlControlFlowGraph lifted_live = InvertRelaxDelaySlots(live_cfg);
    ASSERT_EQ(lifted_live.rpo_blocks.size(), 4u);
    EXPECT_EQ(lifted_live.rpo_blocks[0].instructions[1],
              "(sequence [(jump_insn/u (set (pc) (if_then_else (lt:SI (reg:SI 4 a0) "
              "(const_int 0)) (label_ref L0) (pc)))) "
              "(insn/s (set (reg/i:SI 2 v0) (const_int -1)))])");
    EXPECT_EQ(lifted_live.rpo_blocks[1].instructions[0],
              "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
              "(const_int 0)) (label_ref L0) (pc)))) "
              "(insn/s (set (reg/i:SI 2 v0) (const_int -1)))])");

    const RightInverseResult res_live = verifier.VerifyRelaxDelaySlotsRightInverse(live_cfg);
    EXPECT_TRUE(res_live.matches) << res_live.diff_detail;
  }
}

// Subcase II.7 (`reorg.c:4041-4043` & `1866-1884`): `try_merge_delay_insns`
// merging a duplicate delay slot from the target block's `SEQUENCE` conditional
// jump when `own_thread_p` holds.
TEST(InvertRelaxDelaySlotsTest, TryMergeDelayInsnsTargetSequenceBranchMergedRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  RtlControlFlowGraph relaxed_cfg;
  relaxed_cfg.pass = RtlPassKind::kDbr;
  relaxed_cfg.rpo_blocks.resize(5);
  relaxed_cfg.rpo_blocks[0].AddPatternOnly(
      "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 4 a0) "
      "(const_int 0)) (label_ref L0) (pc)))) "
      "(insn (set (reg/i:SI 2 v0) (const_int 1)))])");
  relaxed_cfg.rpo_blocks[0].successors = {2, 1};
  relaxed_cfg.rpo_blocks[1].AddPatternOnly(
      "(sequence [(jump_insn (set (pc) (label_ref L1))) "
      "(insn (set (reg:SI 3 v1) (const_int 10)))])");
  relaxed_cfg.rpo_blocks[1].successors = {4};
  relaxed_cfg.rpo_blocks[2].has_label = true;
  relaxed_cfg.rpo_blocks[2].AddPatternOnly(
      "(set (pc) (if_then_else (lt:SI (reg:SI 4 a0) (const_int 0)) "
      "(label_ref L1) (pc)))");
  relaxed_cfg.rpo_blocks[2].successors = {4, 3};
  relaxed_cfg.rpo_blocks[3].AddPatternOnly("(set (reg:SI 3 v1) (const_int 20))");
  relaxed_cfg.rpo_blocks[3].successors = {4};
  relaxed_cfg.rpo_blocks[4].has_label = true;
  relaxed_cfg.rpo_blocks[4].AddPatternOnly("(use (reg/i:SI 2 v0))");
  relaxed_cfg.rpo_blocks[4].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(relaxed_cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 5u);
  EXPECT_EQ(lifted.rpo_blocks[2].instructions[0],
            "(sequence [(jump_insn (set (pc) (if_then_else (lt:SI (reg:SI 4 a0) "
            "(const_int 0)) (label_ref L1) (pc)))) "
            "(insn (set (reg/i:SI 2 v0) (const_int 1)))])");

  const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(relaxed_cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

// Subcase II.7 (`reorg.c:4038-4040` & `1816-1853`): `try_merge_delay_insns`
// merging a normal instruction in the fallthrough block with an annulled
// `/u` + `/s` (or `/s`) delay slot in `b`.
TEST(InvertRelaxDelaySlotsTest, TryMergeDelayInsnsFallthroughInstructionMergedRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  RtlControlFlowGraph relaxed_cfg;
  relaxed_cfg.pass = RtlPassKind::kDbr;
  relaxed_cfg.sideband.saved_gpr_regnos = {31};
  relaxed_cfg.rpo_blocks.resize(3);
  relaxed_cfg.rpo_blocks[0].AddPatternOnly(
      "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 2 v0) "
      "(const_int 0)) (label_ref L0) (pc)))) "
      "(insn (set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int 1))))])");
  relaxed_cfg.rpo_blocks[0].successors = {2, 1};
  relaxed_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 7 a3) (plus:SI (reg:SI 7 a3) (const_int 1)))");
  relaxed_cfg.rpo_blocks[1].AddPatternOnly("(note NOTE_INSN_LOOP_CONT)");
  relaxed_cfg.rpo_blocks[1].successors = {2};
  relaxed_cfg.rpo_blocks[2].has_label = true;
  relaxed_cfg.rpo_blocks[2].AddPatternOnly("(use (reg:SI 6 a2))");
  relaxed_cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(relaxed_cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[0],
            "(sequence [(jump_insn/u (set (pc) (if_then_else (ne:SI (reg:SI 2 v0) "
            "(const_int 0)) (label_ref L0) (pc)))) "
            "(insn/s (set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int 1))))])");
  ASSERT_EQ(lifted.rpo_blocks[1].instructions.size(), 3u);
  EXPECT_EQ(lifted.rpo_blocks[1].instructions.back(),
            "(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int 1)))");

  const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(relaxed_cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

// Subcase II.2 (`reorg.c:3768-3782` & `3883-3898`, `follow_jumps`): Jump
// threading through a trampoline block.
TEST(InvertRelaxDelaySlotsTest, FollowJumpsThroughOrphanedLabeledTrampolineBlockRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  RtlControlFlowGraph relaxed_cfg;
  relaxed_cfg.pass = RtlPassKind::kDbr;
  relaxed_cfg.rpo_blocks.resize(5);
  relaxed_cfg.rpo_blocks[0].AddPatternOnly(
      "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
      "(const_int 0)) (label_ref L1) (pc)))) "
      "(insn (set (reg:SI 2 v0) (const_int 1)))])");
  relaxed_cfg.rpo_blocks[0].successors = {4, 1};
  relaxed_cfg.rpo_blocks[1].AddPatternOnly(
      "(sequence [(jump_insn/u (set (pc) (if_then_else (eq:SI (reg:SI 5 a1) "
      "(const_int 0)) (label_ref L0) (pc)))) "
      "(insn/s (set (reg:SI 3 v1) (const_int 2)))])");
  relaxed_cfg.rpo_blocks[1].successors = {3, 2};
  // Block 2 (`L0` in pre-image) is the trampoline jumping over Block 3 (`L0` in
  // post-image) to Block 4 (`L1` in post-image).
  relaxed_cfg.rpo_blocks[2].AddPatternOnly("(set (pc) (label_ref L1))");
  relaxed_cfg.rpo_blocks[2].successors = {4};
  relaxed_cfg.rpo_blocks[3].has_label = true;
  relaxed_cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 3))");
  relaxed_cfg.rpo_blocks[3].successors = {4};
  relaxed_cfg.rpo_blocks[4].has_label = true;
  relaxed_cfg.rpo_blocks[4].AddPatternOnly("(use (reg/i:SI 2 v0))");
  relaxed_cfg.rpo_blocks[4].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(relaxed_cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 5u);
  EXPECT_EQ(lifted.rpo_blocks[0].successors, (std::vector<size_t>{2, 1}));
  EXPECT_TRUE(lifted.rpo_blocks[2].has_label);
  EXPECT_TRUE(absl::StrContains(lifted.rpo_blocks[0].instructions[0], "(label_ref L0)"));

  const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(relaxed_cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

// Subcase II.3 (`reorg.c:3902-3914`, `redundant_insn(trial, insn, 0)`): Target
// block redundant instruction re-vectoring.
TEST(InvertRelaxDelaySlotsTest, RedundantTargetInstructionReVectoringRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  RtlControlFlowGraph relaxed_cfg;
  relaxed_cfg.pass = RtlPassKind::kDbr;
  relaxed_cfg.rpo_blocks.resize(5);
  relaxed_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (const_int 42))");
  relaxed_cfg.rpo_blocks[0].AddPatternOnly(
      "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
      "(const_int 0)) (label_ref L1) (pc)))) "
      "(insn (set (reg:SI 2 v0) (const_int 1)))])");
  relaxed_cfg.rpo_blocks[0].successors = {4, 1};
  // Block 1 also jumps to Block 3 (`L0`), but modifies `$3` in its delay slot
  // so `(set (reg:SI 3 v1) (const_int 42))` is not redundant along Block 1.
  relaxed_cfg.rpo_blocks[1].AddPatternOnly(
      "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 5 a1) "
      "(const_int 0)) (label_ref L0) (pc)))) "
      "(insn (set (reg:SI 3 v1) (const_int 99)))])");
  relaxed_cfg.rpo_blocks[1].successors = {3, 2};
  relaxed_cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
  relaxed_cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  // Block 3 (`L0`) has the redundant `(set (reg:SI 3 v1) (const_int 42))`
  // falling through to Block 4 (`L1`), which `relax_delay_slots` skipped over
  // for Block 0.
  relaxed_cfg.rpo_blocks[3].has_label = true;
  relaxed_cfg.rpo_blocks[3].AddPatternOnly("(set (reg:SI 3 v1) (const_int 42))");
  relaxed_cfg.rpo_blocks[3].successors = {4};
  relaxed_cfg.rpo_blocks[4].has_label = true;
  relaxed_cfg.rpo_blocks[4].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 3 v1))");
  relaxed_cfg.rpo_blocks[4].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(relaxed_cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 4u);
  EXPECT_EQ(lifted.rpo_blocks[0].successors, (std::vector<size_t>{3, 1}));
  EXPECT_TRUE(absl::StrContains(lifted.rpo_blocks[0].instructions[1], "(label_ref L0)"));

  const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(relaxed_cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST(InvertRelaxDelaySlotsTest, AlreadyUnrelaxedCfgPreservedRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].AddPatternOnly(
      "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
      "(insn (set (reg/i:SI 2 v0) (reg:SI 4 a0)))])");

  const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(cfg);
  ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
  EXPECT_EQ(lifted.FormatSummary(), cfg.FormatSummary());

  const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST(InvertRelaxDelaySlotsTest, RejectsEmptyAndMalformedControlFlowGraphsAndBadInverses) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  // 1. Empty `rpo_blocks`:
  RtlControlFlowGraph empty_cfg;
  EXPECT_TRUE(InvertRelaxDelaySlots(empty_cfg).rpo_blocks.empty());

  // 2. Single block with zero instructions:
  RtlControlFlowGraph empty_block_cfg;
  empty_block_cfg.pass = RtlPassKind::kDbr;
  empty_block_cfg.rpo_blocks.resize(1);
  EXPECT_TRUE(InvertRelaxDelaySlots(empty_block_cfg).rpo_blocks.empty());
  EXPECT_FALSE(verifier.VerifyRelaxDelaySlotsRightInverse(empty_block_cfg).matches);

  // 3. Non-terminal empty block in a multi-block CFG:
  {
    RtlControlFlowGraph mid_empty_cfg;
    mid_empty_cfg.pass = RtlPassKind::kDbr;
    mid_empty_cfg.rpo_blocks.resize(2);
    mid_empty_cfg.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    EXPECT_TRUE(InvertRelaxDelaySlots(mid_empty_cfg).rpo_blocks.empty());
  }

  // 4. Unbalanced / malformed RTL pattern strings, including synthetic bare `(return)`:
  for (const std::string& bad_pat : std::vector<std::string>{
           "",
           "   ",
           "not_an_sexpr",
           "(unknown_op (const_int 1))",
           "(set (reg:SI 2 v0) (const_int 1)",
           "(set (reg:SI 2 v0) (const_int 1)))",
           "(return)",
           "(sequence [(jump_insn (return)) (insn (const_int 0))])",
           "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] ))])",
           "(sequence (jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) (insn (const_int "
           "0)))",
           "(set (reg:SI 2 v0) (const_int 1)) trailing_garbage",
       }) {
    RtlControlFlowGraph bad_cfg;
    bad_cfg.pass = RtlPassKind::kDbr;
    bad_cfg.rpo_blocks.resize(1);
    bad_cfg.rpo_blocks[0].instructions.push_back(bad_pat);
    EXPECT_TRUE(InvertRelaxDelaySlots(bad_cfg).rpo_blocks.empty()) << "bad_pat: " << bad_pat;
    EXPECT_FALSE(verifier.VerifyRelaxDelaySlotsRightInverse(bad_cfg).matches)
        << "bad_pat: " << bad_pat;
  }

  // 5. Out-of-range successor index:
  {
    RtlControlFlowGraph bad_succ_cfg;
    bad_succ_cfg.pass = RtlPassKind::kDbr;
    bad_succ_cfg.rpo_blocks.resize(1);
    bad_succ_cfg.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    bad_succ_cfg.rpo_blocks[0].successors = {5};
    EXPECT_TRUE(InvertRelaxDelaySlots(bad_succ_cfg).rpo_blocks.empty());
    EXPECT_FALSE(verifier.VerifyRelaxDelaySlotsRightInverse(bad_succ_cfg).matches);
  }

  // 6. Out-of-range `addr_vec_targets` index:
  {
    RtlControlFlowGraph bad_addr_vec_cfg;
    bad_addr_vec_cfg.pass = RtlPassKind::kDbr;
    bad_addr_vec_cfg.rpo_blocks.resize(1);
    bad_addr_vec_cfg.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    bad_addr_vec_cfg.rpo_blocks[0].addr_vec_targets = {3};
    EXPECT_TRUE(InvertRelaxDelaySlots(bad_addr_vec_cfg).rpo_blocks.empty());
    EXPECT_FALSE(verifier.VerifyRelaxDelaySlotsRightInverse(bad_addr_vec_cfg).matches);
  }

  // 7. Corrupted `SubfunctionBoundarySnapshot` fails
  //    `VerifySubfunctionBoundaryRightInverse`:
  {
    SubfunctionBoundarySnapshot bad_snap;
    bad_snap.subfunction_id = SubfunctionId::kRelaxDelaySlots;
    bad_snap.optimize_level = 2;
    bad_snap.post_state.pass = RtlPassKind::kDbr;
    bad_snap.post_state.rpo_blocks.resize(1);
    bad_snap.post_state.rpo_blocks[0].instructions.push_back("(unbalanced (const_int 0)");
    EXPECT_FALSE(verifier.VerifySubfunctionBoundaryRightInverse(bad_snap).matches);
  }

  // 8. Wrong inverse provider is rejected by both
  //    `VerifyRelaxDelaySlotsRightInverse` and
  //    `VerifySubfunctionBoundaryRightInverse`:
  {
    WrongRelaxDelaySlotsProvider wrong_provider;
    RightInverseVerifier wrong_verifier(&ctx, &hooks, &wrong_provider);

    RtlControlFlowGraph valid_cfg;
    valid_cfg.pass = RtlPassKind::kDbr;
    valid_cfg.rpo_blocks.resize(3);
    valid_cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (gt:SI (reg:SI 4 a0) "
        "(const_int 0)) (label_ref L0) (pc)))) "
        "(insn/s (set (reg/i:SI 2 v0) (const_int 1)))])");
    valid_cfg.rpo_blocks[0].successors = {2, 1};
    valid_cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    valid_cfg.rpo_blocks[1].successors = {2};
    valid_cfg.rpo_blocks[2].has_label = true;
    valid_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    valid_cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    EXPECT_FALSE(wrong_verifier.VerifyRelaxDelaySlotsRightInverse(valid_cfg).matches);

    SubfunctionBoundarySnapshot snap;
    snap.subfunction_id = SubfunctionId::kRelaxDelaySlots;
    snap.optimize_level = 2;
    snap.post_state = valid_cfg;
    EXPECT_FALSE(wrong_verifier.VerifySubfunctionBoundaryRightInverse(snap).matches);
  }
}

TEST(InvertRelaxDelaySlotsTest, FallthroughSequenceStopsTryMergeDelayInsnsSearch) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}});
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  // `B0` ends with a non-annulled conditional `SEQUENCE` incrementing `$17`,
  // while fallthrough `B1` contains a filled `call_insn` `SEQUENCE` followed by
  // `(note NOTE_INSN_LOOP_CONT)` and falls through to `B2`. Because `reorg.c`
  // `stop_search_p(trial, 1)` stops at any `SEQUENCE` (`B1`'s filled call),
  // `try_merge_delay_insns` could NOT have deleted a trailing `$17` increment
  // past that `SEQUENCE` in `B1`.
  RtlControlFlowGraph post_cfg;
  post_cfg.pass = RtlPassKind::kDbr;
  post_cfg.sideband.saved_gpr_regnos = {17, 31};
  post_cfg.rpo_blocks.resize(3);
  post_cfg.rpo_blocks[0].id = 0;
  post_cfg.rpo_blocks[0].AddPatternOnly(
      "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
      "(label_ref L0) (pc)))) "
      "(insn (set (reg/v:SI 17 s1) (plus:SI (reg/v:SI 17 s1) (const_int 1))))])");
  post_cfg.rpo_blocks[0].successors = {2, 1};

  post_cfg.rpo_blocks[1].id = 1;
  post_cfg.rpo_blocks[1].AddPatternOnly(
      "(sequence [(call_insn (parallel[ (call (mem:SI (symbol_ref:SI (\"sink_fn\"))) "
      "(const_int 16)) (clobber (reg:SI 31 ra)) ] )) "
      "(insn (set (reg:SI 4 a0) (const_int 1)))])");
  post_cfg.rpo_blocks[1].rtl_insns[0].has_explicit_call_fusage = true;
  post_cfg.rpo_blocks[1].rtl_insns[0].call_fusage = {
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
  };
  post_cfg.rpo_blocks[1].AddPatternOnly("(note NOTE_INSN_LOOP_CONT)");
  post_cfg.rpo_blocks[1].successors = {2};

  post_cfg.rpo_blocks[2].id = 2;
  post_cfg.rpo_blocks[2].has_label = true;
  post_cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg/v:SI 17 s1))");
  post_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
  post_cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  EXPECT_EQ(InvertRelaxDelaySlots(post_cfg).rpo_blocks[1].instructions.size(), 2u);
  EXPECT_TRUE(verifier.VerifyRelaxDelaySlotsRightInverse(post_cfg).matches);
}

TEST(InvertRelaxDelaySlotsTest, NoteOnlyLoopContBridgeAndSharedReturnSlotSuppressionRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}});
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  // 1. `ft_has_note_only_bridge`: `B0` jumps into loop test `B3`, while `B1` ends with a
  // non-annulled `SEQUENCE` (`jump_insn` + `insn/s`) around note-only `B2` (`NOTE_INSN_LOOP_CONT`)
  // falling through to `B3` (even when `B3.has_label` was cleared in snapshot normalization).
  // `InvertRelaxDelaySlots` inverts `B1`'s branch around a new jump block and passes
  // `VerifyRelaxDelaySlotsRightInverse`.
  {
    RtlControlFlowGraph loop_cont_cfg;
    loop_cont_cfg.pass = RtlPassKind::kDbr;
    loop_cont_cfg.rpo_blocks.resize(6);
    loop_cont_cfg.rpo_blocks[0].id = 0;
    loop_cont_cfg.rpo_blocks[0].AddPatternOnly("(set (pc) (label_ref L0))");
    loop_cont_cfg.rpo_blocks[0].successors = {3};

    loop_cont_cfg.rpo_blocks[1].id = 1;
    loop_cont_cfg.rpo_blocks[1].has_label = true;
    loop_cont_cfg.rpo_blocks[1].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L1) (pc)))) (insn/s (set (reg/i:SI 2 v0) (const_int -1)))])");
    loop_cont_cfg.rpo_blocks[1].successors = {5, 2};

    loop_cont_cfg.rpo_blocks[2].id = 2;
    loop_cont_cfg.rpo_blocks[2].AddPatternOnly("(note NOTE_INSN_LOOP_CONT)");
    loop_cont_cfg.rpo_blocks[2].successors = {3};

    loop_cont_cfg.rpo_blocks[3].id = 3;
    loop_cont_cfg.rpo_blocks[3].has_label = false;
    loop_cont_cfg.rpo_blocks[3].AddPatternOnly("(note NOTE_INSN_LOOP_VTOP)");
    loop_cont_cfg.rpo_blocks[3].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (gt:SI (reg:SI 5 a1) (const_int 0)) "
        "(label_ref L0) (pc)))) (insn (set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int "
        "-1))))])");
    loop_cont_cfg.rpo_blocks[3].successors = {1, 4};

    loop_cont_cfg.rpo_blocks[4].id = 4;
    loop_cont_cfg.rpo_blocks[4].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    loop_cont_cfg.rpo_blocks[4].successors = {5};

    loop_cont_cfg.rpo_blocks[5].id = 5;
    loop_cont_cfg.rpo_blocks[5].has_label = true;
    loop_cont_cfg.rpo_blocks[5].AddPatternOnly("(use (reg/i:SI 2 v0))");
    loop_cont_cfg.rpo_blocks[5].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(loop_cont_cfg);
    ASSERT_EQ(lifted.rpo_blocks.size(), 7u);
    EXPECT_EQ(lifted.rpo_blocks[1].successors, (std::vector<size_t>{4, 2}));
    RtlControlFlowGraph canonical_post = loop_cont_cfg;
    canonical_post.rpo_blocks[3].has_label = true;
    canonical_post.rpo_blocks[0].instructions[0] = "(set (pc) (label_ref L1))";
    canonical_post.rpo_blocks[1].instructions[0] =
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L2) (pc)))) (insn/s (set (reg/i:SI 2 v0) (const_int -1)))])";
    const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(canonical_post);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 2. Shared-epilogue `(use v0)` + `return`: `B3` (`v0 = 0` -> `B5: (use v0)`, followed by `B4:
  // gt -> B5` with `v0 = 2`) was NOT inverted because `B1` (`v0 = 0` -> `B6: return`) shares the
  // same stolen `v0 = 0` slot, whereas `B4` (`v0 = 2` -> `B5: (use v0)`, followed by `B5_ft` with
  // `REG_DEAD` reg note) WAS inverted by `relax_delay_slots`!
  {
    RtlControlFlowGraph shared_cfg;
    shared_cfg.pass = RtlPassKind::kDbr;
    shared_cfg.rpo_blocks.resize(7);
    shared_cfg.rpo_blocks[0].id = 0;
    shared_cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn/u (set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
        "(label_ref L2) (pc)))) (insn/s (set (reg/i:SI 2 v0) (const_int 0)))])");
    shared_cfg.rpo_blocks[0].successors = {6, 1};

    shared_cfg.rpo_blocks[1].id = 1;
    shared_cfg.rpo_blocks[1].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (label_ref L2))) "
        "(insn (set (reg/i:SI 2 v0) (const_int -1)))])");
    shared_cfg.rpo_blocks[1].successors = {6};

    shared_cfg.rpo_blocks[2].id = 2;
    shared_cfg.rpo_blocks[2].has_label = true;
    shared_cfg.rpo_blocks[2].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) "
        "(label_ref L1) (pc)))) (insn/s (set (reg/i:SI 2 v0) (const_int 0)))])");
    shared_cfg.rpo_blocks[2].successors = {5, 3};

    shared_cfg.rpo_blocks[3].id = 3;
    shared_cfg.rpo_blocks[3].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (gt:SI (reg:SI 7 a3) (const_int 0)) "
        "(label_ref L1) (pc)))) (insn/s (set (reg/i:SI 2 v0) (const_int 2)))])");
    shared_cfg.rpo_blocks[3].successors = {5, 4};

    shared_cfg.rpo_blocks[4].id = 4;
    shared_cfg.rpo_blocks[4].AddPatternOnly("(set (reg:SI 8 t0) (const_int 31))");
    shared_cfg.rpo_blocks[4].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (ashiftrt:SI (reg:SI 7 a3) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (const_int 0) (nil))");
    shared_cfg.rpo_blocks[4].successors = {5};

    shared_cfg.rpo_blocks[5].id = 5;
    shared_cfg.rpo_blocks[5].has_label = true;
    shared_cfg.rpo_blocks[5].AddPatternOnly("(use (reg/i:SI 2 v0))");
    shared_cfg.rpo_blocks[5].successors = {6};

    shared_cfg.rpo_blocks[6].id = 6;
    shared_cfg.rpo_blocks[6].has_label = true;
    shared_cfg.rpo_blocks[6].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(shared_cfg);
    // `B2` (`v0 = 0`) stayed un-inverted (`eq`), while `B3` (`v0 = 2`) un-inverted (`gt` -> `le`)!
    ASSERT_EQ(lifted.rpo_blocks.size(), 8u);
    EXPECT_TRUE(absl::StrContains(lifted.rpo_blocks[2].instructions[0], "(eq:SI "));
    EXPECT_TRUE(absl::StrContains(lifted.rpo_blocks[3].instructions[0], "(le:SI "));

    const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(shared_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;

    // When `B4` retains an intact `REG_DEAD (reg:SI 8 t0)` note (`B4` never ended with `j L_use`),
    // `B2` could not have stolen `v0 = 0` from a fallthrough block before `B5` and MUST also be
    // un-inverted (`eq` -> `ne`) by `InvertRelaxDelaySlots`.
    shared_cfg.rpo_blocks[4].instructions[1] =
        "(set (reg/i:SI 2 v0) (ashiftrt:SI (reg:SI 7 a3) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))";
    const RtlControlFlowGraph lifted_reg_dead = InvertRelaxDelaySlots(shared_cfg);
    ASSERT_EQ(lifted_reg_dead.rpo_blocks.size(), 9u);
    EXPECT_TRUE(absl::StrContains(lifted_reg_dead.rpo_blocks[2].instructions[0], "(ne:SI "));
    const RightInverseResult res_reg_dead = verifier.VerifyRelaxDelaySlotsRightInverse(shared_cfg);
    EXPECT_TRUE(res_reg_dead.matches) << res_reg_dead.diff_detail;
  }

  // 3. Multi-instruction predecessor `B2` before a shared `(use ...)` bridge (`B0 -> B4: return`
  //    and `B1 -> B3: (use v0)` sharing `insn/s (set (reg/i:SI 2 v0) (const_int 0))`):
  //    `InvertRelaxDelaySlots` re-wraps `B2`'s trailing instruction into an unconditional
  //    `SEQUENCE` jump to `B3` (matching `reorg.c:3940-3973` Subcase II.5) and satisfies
  //    `VerifyRelaxDelaySlotsRightInverse` directly.
  {
    RtlControlFlowGraph bridge_cfg;
    bridge_cfg.pass = RtlPassKind::kDbr;
    bridge_cfg.rpo_blocks.resize(5);
    bridge_cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 6 a2))");
    bridge_cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn/u (set (pc) (if_then_else (ne:SI (reg/i:SI 2 v0) "
        "(reg:SI 4 a0)) (label_ref L1) (pc)))) "
        "(insn/s (set (reg/i:SI 2 v0) (const_int 0)))])");
    bridge_cfg.rpo_blocks[0].successors = {4, 1};
    bridge_cfg.rpo_blocks[1].AddPatternOnly(
        "(sequence [(jump_insn/u (set (pc) (if_then_else (ne:SI (reg:SI 5 a1) "
        "(const_int 0)) (label_ref L0) (pc)))) "
        "(insn/s (set (reg/i:SI 2 v0) (const_int 0)))])");
    bridge_cfg.rpo_blocks[1].successors = {3, 2};
    bridge_cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 8 t0) (const_int 1))");
    bridge_cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 8 t0)))");
    bridge_cfg.rpo_blocks[2].successors = {3};
    bridge_cfg.rpo_blocks[3].has_label = true;
    bridge_cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    bridge_cfg.rpo_blocks[3].successors = {4};
    bridge_cfg.rpo_blocks[4].has_label = true;
    bridge_cfg.rpo_blocks[4].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const RtlControlFlowGraph lifted_bridge = InvertRelaxDelaySlots(bridge_cfg);
    ASSERT_EQ(lifted_bridge.rpo_blocks.size(), 5u);
    EXPECT_EQ(lifted_bridge.rpo_blocks[2].instructions.back(),
              "(sequence [(jump_insn (set (pc) (label_ref L0))) "
              "(insn (set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 8 t0))))])");
    const RightInverseResult res_bridge = verifier.VerifyRelaxDelaySlotsRightInverse(bridge_cfg);
    EXPECT_TRUE(res_bridge.matches) << res_bridge.diff_detail;
  }
}

TEST(InvertRelaxDelaySlotsTest,
     PredOfTargetEndingWithSameSlotSuppressesFalseBranchInversionRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}});
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  StrippedInStructRelaxDelaySlotsProvider stripped_provider;
  RightInverseVerifier stripped_verifier(&ctx, &hooks, &stripped_provider);

  // 1. Shared-epilogue `(use v0)` + `return` (`target_is_shared_epilogue_jump`
  //    suppression): `B0` has `insn/s (set v0 (and s2 255))` jumping to `B2`,
  //    while `B1` (`pred_of_target`) updates `s2` first (`!= slot`, so
  //    `pred_of_target_starts_with_same_slot` is false) and ends with the exact
  //    same `(set v0 (and s2 255))` (`pred_of_target_ends_with_same_slot` is
  //    true). `InvertRelaxDelaySlots` must keep `B0` un-inverted (`eq` +
  //    `insn/s`, 3 blocks) rather than synthesizing a Subcase II.6 trampoline.
  {
    RtlControlFlowGraph shared_tail_cfg;
    shared_tail_cfg.pass = RtlPassKind::kDbr;
    shared_tail_cfg.sideband.saved_gpr_regnos = {18, 31};
    shared_tail_cfg.rpo_blocks.resize(3);
    shared_tail_cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 18 s2) (const_int 0)) "
        "(label_ref L0) (pc)))) "
        "(insn/s (set (reg/i:SI 2 v0) (and:SI (reg:SI 18 s2) (const_int 255))))])");
    shared_tail_cfg.rpo_blocks[0].successors = {2, 1};
    shared_tail_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 18 s2) (plus:SI (reg:SI 18 s2) (const_int 1)))");
    shared_tail_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (and:SI (reg:SI 18 s2) (const_int 255)))");
    shared_tail_cfg.rpo_blocks[1].successors = {2};
    shared_tail_cfg.rpo_blocks[2].has_label = true;
    shared_tail_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    shared_tail_cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(shared_tail_cfg);
    ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
    EXPECT_TRUE(absl::StrContains(lifted.rpo_blocks[0].instructions[0], "(eq:SI "));
    EXPECT_TRUE(absl::StrContains(lifted.rpo_blocks[0].instructions[0], "(insn/s "));

    const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(shared_tail_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
    EXPECT_FALSE(stripped_verifier.VerifyRelaxDelaySlotsRightInverse(shared_tail_cfg).matches);

    // Contrast: when `B1` ends with a DIFFERENT instruction (`v0 = 1`),
    // `pred_of_target_ends_with_same_slot` is false and `InvertRelaxDelaySlots`
    // DOES perform Subcase II.6 inversion (`eq` -> `ne`, 4 blocks).
    RtlControlFlowGraph diff_tail_cfg = shared_tail_cfg;
    diff_tail_cfg.rpo_blocks[1].instructions[1] = "(set (reg/i:SI 2 v0) (const_int 1))";
    diff_tail_cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    const RtlControlFlowGraph lifted_diff = InvertRelaxDelaySlots(diff_tail_cfg);
    ASSERT_EQ(lifted_diff.rpo_blocks.size(), 4u);
    EXPECT_TRUE(absl::StrContains(lifted_diff.rpo_blocks[0].instructions[0], "(ne:SI "));
    EXPECT_TRUE(verifier.VerifyRelaxDelaySlotsRightInverse(diff_tail_cfg).matches);
  }

  // 2. Trailing empty `end_of_function_label` (`target_is_trailing_empty_return_label`
  //    suppression): `find_last_real_active` skips trailing `(use ...)` in `B1`
  //    and matches `(set v0 (and s2 255))` before empty `B2`.
  {
    RtlControlFlowGraph empty_end_cfg;
    empty_end_cfg.pass = RtlPassKind::kDbr;
    empty_end_cfg.sideband.frame_size_bytes = 24;
    empty_end_cfg.sideband.saved_gpr_regnos = {18, 31};
    empty_end_cfg.rpo_blocks.resize(3);
    empty_end_cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 18 s2) (const_int 0)) "
        "(label_ref L0) (pc)))) "
        "(insn/s (set (reg/i:SI 2 v0) (and:SI (reg:SI 18 s2) (const_int 255))))])");
    empty_end_cfg.rpo_blocks[0].successors = {2, 1};
    empty_end_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 18 s2) (plus:SI (reg:SI 18 s2) (const_int 1)))");
    empty_end_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (and:SI (reg:SI 18 s2) (const_int 255)))");
    empty_end_cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
    empty_end_cfg.rpo_blocks[1].successors = {2};
    empty_end_cfg.rpo_blocks[2].has_label = true;

    const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(empty_end_cfg);
    ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
    EXPECT_TRUE(absl::StrContains(lifted.rpo_blocks[0].instructions[0], "(eq:SI "));
    EXPECT_TRUE(absl::StrContains(lifted.rpo_blocks[0].instructions[0], "(insn/s "));

    const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(empty_end_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
    EXPECT_FALSE(stripped_verifier.VerifyRelaxDelaySlotsRightInverse(empty_end_cfg).matches);
  }

  // 3. Lookback across an unlabeled `(use ...)` `pred_of_target` (`B3`) to
  //    `pred2 = target_b - 2` (`B2`, `target_b - 2 != b`) ending with the same
  //    slot instruction before empty `end_of_function_label` (`B4`).
  {
    RtlControlFlowGraph lookback_cfg;
    lookback_cfg.pass = RtlPassKind::kDbr;
    lookback_cfg.sideband.frame_size_bytes = 24;
    lookback_cfg.sideband.saved_gpr_regnos = {18, 31};
    lookback_cfg.rpo_blocks.resize(5);
    lookback_cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 18 s2) (const_int 0)) "
        "(label_ref L1) (pc)))) "
        "(insn/s (set (reg/i:SI 2 v0) (and:SI (reg:SI 18 s2) (const_int 255))))])");
    lookback_cfg.rpo_blocks[0].successors = {4, 1};
    lookback_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 18 s2) (plus:SI (reg:SI 18 s2) (const_int 1)))");
    lookback_cfg.rpo_blocks[1].successors = {2};
    lookback_cfg.rpo_blocks[2].has_label = true;
    lookback_cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:SI 18 s2) (plus:SI (reg:SI 18 s2) (const_int 2)))");
    lookback_cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (and:SI (reg:SI 18 s2) (const_int 255)))");
    lookback_cfg.rpo_blocks[2].successors = {3};
    lookback_cfg.rpo_blocks[3].has_label = false;
    lookback_cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    lookback_cfg.rpo_blocks[3].successors = {4};
    lookback_cfg.rpo_blocks[4].has_label = true;

    const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(lookback_cfg);
    ASSERT_EQ(lifted.rpo_blocks.size(), 5u);
    EXPECT_TRUE(absl::StrContains(lifted.rpo_blocks[0].instructions[0], "(eq:SI "));
    EXPECT_TRUE(absl::StrContains(lifted.rpo_blocks[0].instructions[0], "(insn/s "));

    RtlControlFlowGraph diff_lookback_cfg = lookback_cfg;
    diff_lookback_cfg.rpo_blocks[2].instructions[1] = "(set (reg/i:SI 2 v0) (const_int 1))";
    diff_lookback_cfg.rpo_blocks[2].SyncRtlInsnsFromInstructions();
    const RtlControlFlowGraph lifted_diff = InvertRelaxDelaySlots(diff_lookback_cfg);
    ASSERT_EQ(lifted_diff.rpo_blocks.size(), 6u);
    EXPECT_TRUE(absl::StrContains(lifted_diff.rpo_blocks[0].instructions[0], "(ne:SI "));
  }
}

TEST(InvertRelaxDelaySlotsTest,
     Flavour4bSlotKilledSrcRegGuardAndConstantTargetRedundantRestoreRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}});
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  // 1. Flavour 4b `slot_kills_any_reg` guard: `B0` sets `$8` (`t0 = 5`) and ends with an
  //    unconditional `SEQUENCE` jumping to single-insn conditional-branch block `B2`
  //    (`own_thread_p`) with delay slot `(set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int
  //    1)))`, where `$8` is dead at both `B1` and `B2` (`reorg.c:1802-1803`).
  //    `InvertRelaxDelaySlots` must NOT pull `B2`'s conditional jump into `B0`.
  {
    RtlControlFlowGraph flavour4b_guard_cfg;
    flavour4b_guard_cfg.pass = RtlPassKind::kDbr;
    flavour4b_guard_cfg.rpo_blocks.resize(5);
    flavour4b_guard_cfg.rpo_blocks[0].id = 0;
    flavour4b_guard_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (const_int 5))");
    flavour4b_guard_cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (label_ref L1))) "
        "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 1))))])");
    flavour4b_guard_cfg.rpo_blocks[0].successors = {2};

    flavour4b_guard_cfg.rpo_blocks[1].id = 1;
    flavour4b_guard_cfg.rpo_blocks[1].has_label = true;
    flavour4b_guard_cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 9))");
    flavour4b_guard_cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L2))");
    flavour4b_guard_cfg.rpo_blocks[1].successors = {4};

    flavour4b_guard_cfg.rpo_blocks[2].id = 2;
    flavour4b_guard_cfg.rpo_blocks[2].has_label = true;
    flavour4b_guard_cfg.rpo_blocks[2].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
    flavour4b_guard_cfg.rpo_blocks[2].successors = {1, 3};

    flavour4b_guard_cfg.rpo_blocks[3].id = 3;
    flavour4b_guard_cfg.rpo_blocks[3].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (const_int 2)))");
    flavour4b_guard_cfg.rpo_blocks[3].successors = {4};

    flavour4b_guard_cfg.rpo_blocks[4].id = 4;
    flavour4b_guard_cfg.rpo_blocks[4].has_label = true;
    flavour4b_guard_cfg.rpo_blocks[4].AddPatternOnly("(use (reg/i:SI 2 v0))");
    flavour4b_guard_cfg.rpo_blocks[4].AddPatternOnly(
        "(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(flavour4b_guard_cfg);
    ASSERT_EQ(lifted.rpo_blocks.size(), 5u);
    EXPECT_EQ(lifted.rpo_blocks[0].successors, std::vector<size_t>{2u});
    const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(flavour4b_guard_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 2. `RestoreRelaxedTargetBlockRedundantInsns`: `B0` sets `(set (reg:SI 3 v1) (const_int 7))`,
  //    consumes `$3` in a memory store, and conditionally jumps over single-pred fallthrough `B1`
  //    (ending in `(set (reg:SI 3 v1) (const_int 7))`) to `B2` reading `$3`.
  //    `InvertRelaxDelaySlots` restores `(set (reg:SI 3 v1) (const_int 7))` at the start of `B2`
  //    and attaches `REG_DEAD` on `$3`'s consumer in `B0`.
  {
    RtlControlFlowGraph redundant_tgt_cfg;
    redundant_tgt_cfg.pass = RtlPassKind::kDbr;
    redundant_tgt_cfg.rpo_blocks.resize(3);
    redundant_tgt_cfg.rpo_blocks[0].id = 0;
    redundant_tgt_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (const_int 7))");
    redundant_tgt_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (reg:SI 4 a0)) (reg:SI 3 v1)) (expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    redundant_tgt_cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
        "(label_ref L0) (pc)))) (insn (set (reg:SI 8 t0) (const_int 1)))])");
    redundant_tgt_cfg.rpo_blocks[0].successors = {2, 1};

    redundant_tgt_cfg.rpo_blocks[1].id = 1;
    redundant_tgt_cfg.rpo_blocks[1].AddPatternOnly("(set (mem:SI (reg:SI 6 a2)) (reg:SI 8 t0))");
    redundant_tgt_cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 3 v1) (const_int 7))");
    redundant_tgt_cfg.rpo_blocks[1].successors = {2};

    redundant_tgt_cfg.rpo_blocks[2].id = 2;
    redundant_tgt_cfg.rpo_blocks[2].has_label = true;
    redundant_tgt_cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 7 a3)))");
    redundant_tgt_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    redundant_tgt_cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(
        redundant_tgt_cfg,
        CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}});
    ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
    EXPECT_EQ(lifted.rpo_blocks[2].instructions.front(), "(set (reg:SI 3 v1) (const_int 7))");
    EXPECT_TRUE(absl::StrContains(lifted.rpo_blocks[0].instructions[1], "REG_DEAD (reg:SI 3 v1)"));

    const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(redundant_tgt_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST(InvertRelaxDelaySlotsTest, ProfileRunsDbrScheduleGatesInversion) {
  RtlControlFlowGraph relaxed_cfg;
  relaxed_cfg.pass = RtlPassKind::kDbr;
  relaxed_cfg.rpo_blocks.resize(3);
  relaxed_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) "
      "(label_ref L0) (pc)))");
  relaxed_cfg.rpo_blocks[0].successors = {2, 1};
  relaxed_cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 10))");
  relaxed_cfg.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  relaxed_cfg.rpo_blocks[2].has_label = true;
  relaxed_cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 20))");
  relaxed_cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  const CompilationProfile o0_profile{.optimize_level = 0, .c_flags = {"-O0"}};
  const CompilationProfile no_dbr_profile{.optimize_level = 2,
                                          .c_flags = {"-O2", "-fno-delayed-branch"}};
  const CompilationProfile o2_profile{.optimize_level = 2, .c_flags = {"-O2", "-fdelayed-branch"}};

  const RtlControlFlowGraph lifted_o0 = InvertRelaxDelaySlots(relaxed_cfg, o0_profile);
  EXPECT_EQ(lifted_o0.rpo_blocks.size(), 3u);
  EXPECT_TRUE(lifted_o0.CompareAgainst(relaxed_cfg).MatchesExactly());

  const RtlControlFlowGraph lifted_no_dbr = InvertRelaxDelaySlots(relaxed_cfg, no_dbr_profile);
  EXPECT_EQ(lifted_no_dbr.rpo_blocks.size(), 3u);
  EXPECT_TRUE(lifted_no_dbr.CompareAgainst(relaxed_cfg).MatchesExactly());

  const RtlControlFlowGraph lifted_o2 = InvertRelaxDelaySlots(relaxed_cfg, o2_profile);
  ASSERT_EQ(lifted_o2.rpo_blocks.size(), 4u);
  EXPECT_TRUE(absl::StrContains(lifted_o2.rpo_blocks[0].instructions[0], "(eq:SI"));
}

// Closes the `reorg.c:3791-3818` forward-only coverage gap: bare conditional
// branch inverted around a bare unconditional jump where `target_label` had
// `LABEL_NUSES == 0` and was deleted inside a CFG that contains `SEQUENCE`
// wrappers in other blocks (`cfg_has_any_sequence == true`).
TEST(InvertRelaxDelaySlotsTest,
     BareBranchAroundJumpWithDeletedTargetLabelInSequenceCfgRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  {
    RtlControlFlowGraph dummy;
    hooks.ExecuteSubfunctionBoundary(SubfunctionId::kFillSimpleDelaySlots, dummy, {}, 2,
                                     o2_mips2.c_flags);
  }
  // `PrepareReorgState` (called by `VerifyRelaxDelaySlotsRightInverse` in prior
  // tests) populates GCC's global `unfilled_slots_obstack` without freeing it,
  // whereas `dbr_schedule` (`reorg.c:4218-4238`) appends when
  // `unfilled_firstobj != 0`. Re-initialize it empty with a 0-delay-slot CFG.
  {
    RtlControlFlowGraph noop_cfg;
    noop_cfg.pass = RtlPassKind::kDbr;
    noop_cfg.rpo_blocks.resize(1);
    noop_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (const_int 0))");
    ctx.MaterializeFromCfg(noop_cfg);
    hooks.RunMakeReturnInsns();
  }
  hooks.ApplyCompilationProfile(o2_mips2);
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  // Positive: `B0` contains a filled `SEQUENCE`, while `B1` ends with a bare
  // conditional branch over unlabeled single-pred `B2` (starting with an
  // unfillable `parallel` `div`/`mod`) targeting `B3` (`(use v0)` + `(return)`,
  // unfillable for a bare trampoline `j L_ret`). Both full `VerifyDbrStageRightInverse`
  // and `VerifyRelaxDelaySlotsRightInverse` verify bit-for-bit right-inversion.
  {
    RtlControlFlowGraph seq_cfg;
    seq_cfg.pass = RtlPassKind::kDbr;
    seq_cfg.rpo_blocks.resize(4);
    seq_cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) "
        "(label_ref L0) (pc)))) (insn (set (reg/i:SI 2 v0) (const_int 1)))])");
    seq_cfg.rpo_blocks[0].successors = {3, 1};
    seq_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))");
    seq_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
    seq_cfg.rpo_blocks[1].successors = {3, 2};
    seq_cfg.rpo_blocks[2].AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (div:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(set (reg:SI 3 v1) (mod:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) "
        "(clobber (reg:SI 66 accum)) ] )");
    seq_cfg.rpo_blocks[2].successors = {3};
    seq_cfg.rpo_blocks[3].has_label = true;
    seq_cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    seq_cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(seq_cfg, o2_mips2);
    ASSERT_EQ(lifted.rpo_blocks.size(), 5u) << lifted.FormatSummary();
    EXPECT_TRUE(absl::StrContains(lifted.rpo_blocks[1].instructions.back(), "(ne:SI"));
    EXPECT_EQ(lifted.rpo_blocks[1].successors, (std::vector<size_t>{3, 2}));
    EXPECT_EQ(lifted.rpo_blocks[2].instructions,
              std::vector<std::string>{"(set (pc) (label_ref L1))"});
    EXPECT_EQ(lifted.rpo_blocks[2].successors, std::vector<size_t>{4});
    EXPECT_TRUE(lifted.rpo_blocks[3].has_label);

    const RightInverseResult dbr_res = verifier.VerifyDbrStageRightInverse(seq_cfg);
    EXPECT_TRUE(dbr_res.matches) << dbr_res.diff_detail;

    const RightInverseResult relax_res = verifier.VerifyRelaxDelaySlotsRightInverse(seq_cfg);
    EXPECT_TRUE(relax_res.matches) << relax_res.diff_detail;
  }

  // Negative: when fallthrough `B2` starts with a delay-slot-fillable
  // instruction (`v1 = 5`), `fill_eager_delay_slots` would have filled a
  // branch targeting `B2`, so `InvertRelaxDelaySlots` must NOT spuriously
  // insert a trampoline.
  {
    RtlControlFlowGraph fillable_ft_cfg;
    fillable_ft_cfg.pass = RtlPassKind::kDbr;
    fillable_ft_cfg.rpo_blocks.resize(4);
    fillable_ft_cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) "
        "(label_ref L0) (pc)))) (insn (set (reg/i:SI 2 v0) (const_int 1)))])");
    fillable_ft_cfg.rpo_blocks[0].successors = {3, 1};
    fillable_ft_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))");
    fillable_ft_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
    fillable_ft_cfg.rpo_blocks[1].successors = {3, 2};
    fillable_ft_cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 3 v1) (const_int 5))");
    fillable_ft_cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 3 v1)))");
    fillable_ft_cfg.rpo_blocks[2].successors = {3};
    fillable_ft_cfg.rpo_blocks[3].has_label = true;
    fillable_ft_cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    fillable_ft_cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const RtlControlFlowGraph lifted_neg = InvertRelaxDelaySlots(fillable_ft_cfg, o2_mips2);
    ASSERT_EQ(lifted_neg.rpo_blocks.size(), 4u) << lifted_neg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(lifted_neg.rpo_blocks[1].instructions.back(), "(eq:SI"));

    const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(fillable_ft_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST(InvertRelaxDelaySlotsTest, Pass4MostlyTrueSwapIsIdempotentOnAsymmetricBranch) {
  RtlControlFlowGraph relaxed_cfg;
  relaxed_cfg.pass = RtlPassKind::kDbr;
  relaxed_cfg.sideband.saved_gpr_regnos = {31};
  relaxed_cfg.rpo_blocks.resize(5);
  relaxed_cfg.rpo_blocks[0].AddPatternOnly(
      "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
      "(const_int 0)) (label_ref L1) (pc)))) "
      "(insn (set (reg:SI 2 v0) (reg:SI 4 a0)))])");
  relaxed_cfg.rpo_blocks[0].successors = {3, 1};
  relaxed_cfg.rpo_blocks[1].has_label = true;
  relaxed_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int -1)))");
  relaxed_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) "
      "(label_ref L2) (pc)))");
  relaxed_cfg.rpo_blocks[1].successors = {4, 2};
  relaxed_cfg.rpo_blocks[2].AddPatternOnly("(set (pc) (label_ref L0))");
  relaxed_cfg.rpo_blocks[2].successors = {1};
  relaxed_cfg.rpo_blocks[3].has_label = true;
  relaxed_cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int -1))");
  relaxed_cfg.rpo_blocks[3].successors = {4};
  relaxed_cfg.rpo_blocks[4].has_label = true;
  relaxed_cfg.rpo_blocks[4].AddPatternOnly("(use (reg/i:SI 2 v0))");
  relaxed_cfg.rpo_blocks[4].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  const RtlControlFlowGraph once = InvertRelaxDelaySlots(relaxed_cfg);
  ASSERT_EQ(once.rpo_blocks.size(), 5u);
  EXPECT_TRUE(absl::StrContains(once.rpo_blocks[1].instructions.back(), "(ne:SI"));

  const RtlControlFlowGraph twice = InvertRelaxDelaySlots(once);
  EXPECT_TRUE(twice.CompareAgainst(once).MatchesExactly()) << "once:\n"
                                                           << once.FormatSummary() << "\ntwice:\n"
                                                           << twice.FormatSummary();
}

TEST(InvertRelaxDelaySlotsTest, RewrapsUsePrecededTrailingSetBeforeEmptyEndLabel) {
  // Mirrors `reorg.c:3940-3974`: `(use (reg/i:SI 2 v0)) ; (set (reg/i:SI 2 v0)
  // (const_int 1))` before an empty trailing `end_of_function_label` block
  // (even when `DematerializeToCfg(..., kDbr)` leaves `has_label == false`)
  // must re-wrap `(set v0 1)` into a `(jump L0)` `SEQUENCE`; without `(use v0)`
  // or `(REG_DEAD (const_int 0))`, it stays unwrapped.
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto make_cfg = [](bool has_use_before_set) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(2);
    if (has_use_before_set) {
      cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    }
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 1))");
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[1].has_label = false;
    return cfg;
  };

  const RtlControlFlowGraph pos =
      InvertRelaxDelaySlots(make_cfg(/*has_use_before_set=*/true), o2_mips2);
  ASSERT_EQ(pos.rpo_blocks.size(), 2u);
  EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[0].instructions.back(), "(sequence [(jump_insn"))
      << pos.FormatSummary();
  EXPECT_TRUE(pos.rpo_blocks[1].has_label);

  const RtlControlFlowGraph neg =
      InvertRelaxDelaySlots(make_cfg(/*has_use_before_set=*/false), o2_mips2);
  ASSERT_EQ(neg.rpo_blocks.size(), 2u);
  EXPECT_FALSE(absl::StrContains(neg.rpo_blocks[0].instructions.back(), "(sequence"))
      << neg.FormatSummary();
}

TEST(InvertRelaxDelaySlotsTest, InvertsNonAnnulledInsnSWithCompetingSimpleCandOrLiveBridgeFt) {
  // Mirrors `reorg.c:3320, 3375-3377, 3994-4035, 4330-4332`:
  // (1) non-annulled `insn/s` with an earlier competing `fill_simple_delay_slots`
  //     candidate in `B0` and non-supplying `target_b` (`load`) inverts around
  //     a bare `j target_b` trampoline;
  // (2) backward loop back-edge `target_b == b` with a `NOTE_INSN_LOOP_END`
  //     bridge to an exit block reading `s2` inverts around `j B2`;
  // (3) when `target_b` can supply a delay slot, does not invert.
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto make_competing_cfg = [](const std::string& b2_first_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (and:SI (reg:SI 29 sp) (const_int 16)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 10 t2) (const_int 24))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 8 t0) (const_int 0)) "
        "(label_ref L0) (pc)))) (insn/s (set (reg:SI 9 t1) (ashift:SI (reg:SI 10 t2) "
        "(const_int 3))))])");
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 7)))");
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].AddPatternOnly(b2_first_insn);
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };

  {
    const RtlControlFlowGraph pos = InvertRelaxDelaySlots(
        make_competing_cfg("(set (reg/i:SI 2 v0) (mem:SI (reg:SI 4 a0)))"), o2_mips2);
    ASSERT_EQ(pos.rpo_blocks.size(), 4u) << pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[0].instructions.back(), "(eq:SI"))
        << pos.FormatSummary();
    EXPECT_FALSE(absl::StrContains(pos.rpo_blocks[0].instructions.back(), "insn/s"))
        << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[1].successors, std::vector<size_t>({3}));
  }
  {
    const RtlControlFlowGraph neg =
        InvertRelaxDelaySlots(make_competing_cfg("(set (reg/i:SI 2 v0) (const_int 5))"), o2_mips2);
    ASSERT_EQ(neg.rpo_blocks.size(), 3u) << neg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(neg.rpo_blocks[0].instructions.back(), "insn/s"))
        << neg.FormatSummary();
  }

  // Backward loop back-edge (`target_b == b`) across `NOTE_INSN_LOOP_END`.
  RtlControlFlowGraph loop_cfg;
  loop_cfg.pass = RtlPassKind::kDbr;
  loop_cfg.rpo_blocks.resize(4);
  loop_cfg.rpo_blocks[0].AddPatternOnly("(note NOTE_INSN_LOOP_BEG)");
  loop_cfg.rpo_blocks[0].successors = {1};
  loop_cfg.rpo_blocks[1].has_label = true;
  loop_cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 4 a0) (mem:SI (reg:SI 17 s1)))");
  loop_cfg.rpo_blocks[1].AddPatternOnly(
      "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
      "(symbol_ref:SI (\"step\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
      "(insn (set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int -1))))])");
  loop_cfg.rpo_blocks[1].AddPatternOnly(
      "(sequence [(jump_insn (set (pc) (if_then_else (gt:SI (reg:SI 16 s0) (const_int 0)) "
      "(label_ref L0) (pc)))) (insn/s (set (reg:SI 18 s2) (plus:SI (reg:SI 18 s2) "
      "(reg:SI 2 v0))))])");
  loop_cfg.rpo_blocks[1].successors = {1, 2};
  loop_cfg.rpo_blocks[2].AddPatternOnly("(note NOTE_INSN_LOOP_END)");
  loop_cfg.rpo_blocks[2].successors = {3};
  loop_cfg.rpo_blocks[3].has_label = true;
  loop_cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 18 s2))");
  loop_cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
  const RtlControlFlowGraph loop_inv = InvertRelaxDelaySlots(loop_cfg, o2_mips2);
  ASSERT_EQ(loop_inv.rpo_blocks.size(), 5u) << loop_inv.FormatSummary();
  EXPECT_TRUE(absl::StrContains(loop_inv.rpo_blocks[1].instructions.back(), "(le:SI"))
      << loop_inv.FormatSummary();
  EXPECT_FALSE(absl::StrContains(loop_inv.rpo_blocks[1].instructions.back(), "insn/s"))
      << loop_inv.FormatSummary();
  EXPECT_EQ(loop_inv.rpo_blocks[2].successors, std::vector<size_t>({1}));
}

TEST(InvertRelaxDelaySlotsTest, RestoresTargetRedundantHeadInsnWhenDelaySlotHasRegUnused) {
  // Mirrors `reorg.c:3903-3915`: single-pred `target_b` reading `t4` while `b`'s
  // delay slot carries `(REG_UNUSED t4)` restores `(set t4 40)` at `target_b[0]`.
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto make_cfg = [](bool slot_has_reg_unused) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(4);
    cfg.rpo_blocks[0].AddPatternOnly(
        slot_has_reg_unused
            ? "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
              "(label_ref L0) (pc)))) (insn (set (reg:SI 12 t4) (const_int 40)) "
              "(expr_list:REG_UNUSED (reg:SI 12 t4) (nil)))])"
            : "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
              "(label_ref L0) (pc)))) (insn (set (reg:SI 12 t4) (const_int 40)))])");
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 2 v0) (const_int 1))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L1))");
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:SI 12 t4) (plus:SI (reg:SI 12 t4) (const_int 3))) "
        "(expr_list:REG_UNUSED (reg:SI 12 t4) (nil))");
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 2 v0) (const_int 2))");
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };

  const RtlControlFlowGraph pos =
      InvertRelaxDelaySlots(make_cfg(/*slot_has_reg_unused=*/true), o2_mips2);
  ASSERT_EQ(pos.rpo_blocks[2].instructions.size(), 3u) << pos.FormatSummary();
  EXPECT_EQ(pos.rpo_blocks[2].instructions[0], "(set (reg:SI 12 t4) (const_int 40))");

  const RtlControlFlowGraph neg =
      InvertRelaxDelaySlots(make_cfg(/*slot_has_reg_unused=*/false), o2_mips2);
  EXPECT_EQ(neg.rpo_blocks[2].instructions.size(), 2u) << neg.FormatSummary();
}

TEST(InvertRelaxDelaySlotsTest, SplitsDeadLabelMergedPrefixBeforeFallthroughStolenCondBranch) {
  // Mirrors `reorg.c:3940-3974, 4330-4332`: a competing simple-delay prefix
  // ahead of a fallthrough-stolen conditional `SEQUENCE` splits off with a
  // `(jump L_next)` `SEQUENCE` barrier; without a competing candidate, no split.
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto make_cfg = [](bool has_competing_prefix) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(3);
    if (has_competing_prefix) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 8 t0) (and:SI (reg:SI 29 sp) (const_int 16)))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 7))) "
          "(expr_list:REG_UNUSED (reg:SI 8 t0) (nil))");
    } else {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))");
    }
    cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (reg:SI 5 a1)) "
        "(label_ref L0) (pc)))) (insn (set (reg:SI 2 v0) (minus:SI (reg:SI 4 a0) (reg:SI 5 "
        "a1))))])");
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };

  const RtlControlFlowGraph pos =
      InvertRelaxDelaySlots(make_cfg(/*has_competing_prefix=*/true), o2_mips2);
  ASSERT_EQ(pos.rpo_blocks.size(), 4u) << pos.FormatSummary();
  EXPECT_TRUE(pos.rpo_blocks[1].has_label);
  EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[0].instructions.back(), "(sequence [(jump_insn"))
      << pos.FormatSummary();

  const RtlControlFlowGraph neg =
      InvertRelaxDelaySlots(make_cfg(/*has_competing_prefix=*/false), o2_mips2);
  EXPECT_EQ(neg.rpo_blocks.size(), 3u) << neg.FormatSummary();
}

TEST(InvertRelaxDelaySlotsTest, BareInvertedCondJumpPreservesUnlabeledFallthroughCarryThrough) {
  // Mirrors `reorg.c:2545-2628`: `B0` defines `$f0` before a bare conditional
  // jump, and unlabeled `B1` ends in an annulled `jump_insn/u` + `insn/s`
  // writing `$f0` while `$f0` is dead at `B2`. `InvertRelaxDelaySlots` must not
  // insert a `CODE_LABEL` on `B1` by inverting `B0`.
  const CompilationProfile o1_mips2{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks.resize(4);
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg/v:DF 32 $f0) (const_double:DF (cc0) 0 0))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
  cfg.rpo_blocks[0].successors = {3, 1};
  cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:CC_FP 67 $fcr31) (ge:CC_FP (reg:DF 44 $f12) (reg:DF 46 $f14)))");
  cfg.rpo_blocks[1].AddPatternOnly(
      "(sequence [(jump_insn/u (set (pc) (if_then_else (eq:CC_FP (reg:CC_FP 67 $fcr31) "
      "(const_int 0)) (label_ref L0) (pc)))) (insn/s (set (reg/v:DF 32 $f0) (reg:DF 46 $f14)))])");
  cfg.rpo_blocks[1].successors = {3, 2};
  cfg.rpo_blocks[2].AddPatternOnly("(set (reg/v:DF 32 $f0) (reg:DF 44 $f12))");
  cfg.rpo_blocks[2].successors = {3};
  cfg.rpo_blocks[3].has_label = true;
  cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:DF 32 $f0))");
  cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(cfg, o1_mips2);
  ASSERT_EQ(lifted.rpo_blocks.size(), 4u) << lifted.FormatSummary();
  EXPECT_FALSE(lifted.rpo_blocks[1].has_label) << lifted.FormatSummary();
  EXPECT_TRUE(absl::StrContains(lifted.rpo_blocks[0].instructions.back(), "(ne:SI"))
      << lifted.FormatSummary();
}

TEST(InvertRelaxDelaySlotsTest, Flavour4cAppendedConstZeroSlotNotRewrappedAsJumpToNext) {
  // Mirrors `reorg.c:1817-1854` + `reorg.c:3940-3974`: when Pass 2 (Flavour 4c)
  // restores `B0`'s non-`in_struct` delay slot (which carries `(REG_DEAD
  // (const_int 0))` from `reorg.c:918-920`) onto `B1`, `RewrapUnpackedUncondJumpToNext`
  // must NOT misinterpret that restored instruction as an unpacked `(jump L0)`
  // delay slot; whereas an already-present `(REG_DEAD (const_int 0))` tail on
  // `B1` without Flavour 4c IS re-wrapped.
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  RtlControlFlowGraph fl4c_cfg;
  fl4c_cfg.pass = RtlPassKind::kDbr;
  fl4c_cfg.rpo_blocks.resize(4);
  fl4c_cfg.rpo_blocks[0].AddPatternOnly(
      "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) "
      "(label_ref L0) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))) "
      "(insn (set (reg:SI 2 v0) (and:SI (reg:SI 4 a0) (const_int 2))) "
      "(expr_list:REG_DEAD (const_int 0) (nil)))])");
  fl4c_cfg.rpo_blocks[0].successors = {2, 1};
  fl4c_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (mem:HI (reg:SI 6 a2)) (subreg:HI (reg:SI 5 a1) 0)) "
      "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
  fl4c_cfg.rpo_blocks[1].successors = {2};
  fl4c_cfg.rpo_blocks[2].has_label = true;
  fl4c_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
  fl4c_cfg.rpo_blocks[2].successors = {3};
  fl4c_cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  const RtlControlFlowGraph lifted_fl4c = InvertRelaxDelaySlots(fl4c_cfg, o2_mips1);
  ASSERT_EQ(lifted_fl4c.rpo_blocks.size(), 4u) << lifted_fl4c.FormatSummary();
  ASSERT_EQ(lifted_fl4c.rpo_blocks[1].instructions.size(), 2u) << lifted_fl4c.FormatSummary();
  EXPECT_FALSE(absl::StrContains(lifted_fl4c.rpo_blocks[1].instructions.back(), "(sequence "))
      << lifted_fl4c.FormatSummary();

  RtlControlFlowGraph unpacked_cfg;
  unpacked_cfg.pass = RtlPassKind::kDbr;
  unpacked_cfg.rpo_blocks.resize(4);
  unpacked_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
  unpacked_cfg.rpo_blocks[0].successors = {2, 1};
  unpacked_cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 8 t0) (const_int 3))");
  unpacked_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (reg:SI 8 t0))) "
      "(expr_list:REG_DEAD (const_int 0) (nil))");
  unpacked_cfg.rpo_blocks[1].successors = {2};
  unpacked_cfg.rpo_blocks[2].has_label = true;
  unpacked_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
  unpacked_cfg.rpo_blocks[2].successors = {3};
  unpacked_cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  const RtlControlFlowGraph lifted_unpacked = InvertRelaxDelaySlots(unpacked_cfg, o2_mips1);
  ASSERT_EQ(lifted_unpacked.rpo_blocks.size(), 4u) << lifted_unpacked.FormatSummary();
  EXPECT_TRUE(
      absl::StrContains(lifted_unpacked.rpo_blocks[1].instructions.back(), "(sequence [(jump_insn"))
      << lifted_unpacked.FormatSummary();
}

TEST(InvertRelaxDelaySlotsTest, TrailingEmptyBlockPreservesHasLabelState) {
  auto make_cfg = [](bool trailing_has_label) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks[0].has_trailing_barrier = true;
    cfg.rpo_blocks[1].has_label = trailing_has_label;
    return cfg;
  };

  const CompilationProfile o0{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  const RtlControlFlowGraph labeled_o0 = InvertRelaxDelaySlots(make_cfg(true), o0);
  ASSERT_EQ(labeled_o0.rpo_blocks.size(), 2u);
  EXPECT_TRUE(labeled_o0.rpo_blocks.back().has_label);

  const RtlControlFlowGraph unlabeled_o0 = InvertRelaxDelaySlots(make_cfg(false), o0);
  ASSERT_EQ(unlabeled_o0.rpo_blocks.size(), 2u);
  EXPECT_FALSE(unlabeled_o0.rpo_blocks.back().has_label);

  const RtlControlFlowGraph labeled_o2 = InvertRelaxDelaySlots(make_cfg(true), o2);
  ASSERT_EQ(labeled_o2.rpo_blocks.size(), 2u);
  EXPECT_TRUE(labeled_o2.rpo_blocks.back().has_label);

  const RtlControlFlowGraph unlabeled_o2 = InvertRelaxDelaySlots(make_cfg(false), o2);
  ASSERT_EQ(unlabeled_o2.rpo_blocks.size(), 2u);
  EXPECT_FALSE(unlabeled_o2.rpo_blocks.back().has_label);

  // Canonical `BuildCanonicalCfgFromRtlDump` `kDbr` CFG (`core/rtl_sexpr_utils.cc:1071`)
  // where `reorg.c:3772-3780` deleted the jump to `find_end_label ()`, leaving
  // `B0` falling through into trailing empty `B1` with `has_label == false`.
  RtlControlFlowGraph ft_cfg;
  ft_cfg.pass = RtlPassKind::kDbr;
  ft_cfg.rpo_blocks.resize(2);
  ft_cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
  ft_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  ft_cfg.rpo_blocks[0].successors = {1};
  const RtlControlFlowGraph ft_out = InvertRelaxDelaySlots(ft_cfg, o2);
  ASSERT_EQ(ft_out.rpo_blocks.size(), 2u);
  EXPECT_TRUE(ft_out.rpo_blocks.back().has_label);
}

TEST(InvertRelaxDelaySlotsTest,
     SplitsRelaxedZeroDeadMidBlockAndUnfilledSimpleJumpAndGuardsOppositeArithRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  hooks.ApplyCompilationProfile(o2_mips2);
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  // 1. `SplitMergedMidBlockRelaxedZeroDeadJumpToNext` (`reorg.c:3940-3974`):
  //    a non-trailing `kJump`-eligible insn carrying `REG_DEAD (const_int 0)` is
  //    split into `(sequence [j L_next, slot])` + `L_next: rest` and replays
  //    bit-identically through live GCC `relax_delay_slots`. Negative: without
  //    `REG_DEAD (const_int 0)`, the block is NOT split.
  {
    auto make_mid_cfg = [](bool with_zero_dead) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;
      cfg.rpo_blocks.resize(3);
      cfg.rpo_blocks[0].AddPatternOnly(
          "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
          "(label_ref L0) (pc)))) (insn (set (reg:SI 8 t0) (const_int 1)))])");
      cfg.rpo_blocks[0].successors = {2, 1};
      cfg.rpo_blocks[1].AddPatternOnly(
          with_zero_dead ? "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1))) "
                           "(expr_list:REG_DEAD (const_int 0) (nil))"
                         : "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
      cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
      cfg.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      cfg.rpo_blocks[1].has_trailing_barrier = true;
      cfg.rpo_blocks[2].has_label = true;
      cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 8 t0))");
      cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
      cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      cfg.rpo_blocks[2].has_trailing_barrier = true;
      return cfg;
    };
    const RtlControlFlowGraph pos_cfg = make_mid_cfg(/*with_zero_dead=*/true);
    const RtlControlFlowGraph lifted_pos = InvertRelaxDelaySlots(pos_cfg, o2_mips2);
    ASSERT_EQ(lifted_pos.rpo_blocks.size(), 4u) << lifted_pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(lifted_pos.rpo_blocks[1].instructions[0], "(sequence ["));
    EXPECT_TRUE(lifted_pos.rpo_blocks[1].has_trailing_barrier);
    EXPECT_TRUE(lifted_pos.rpo_blocks[2].has_label);
    EXPECT_TRUE(lifted_pos.rpo_blocks[2].has_trailing_barrier);
    const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(pos_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;

    // Also verify `post_blk.has_trailing_barrier` inherits `false` when the
    // original block had no trailing barrier while `blk` still gets `true`.
    RtlControlFlowGraph no_barrier_mid_cfg = pos_cfg;
    no_barrier_mid_cfg.rpo_blocks[1].has_trailing_barrier = false;
    const RtlControlFlowGraph lifted_no_barrier =
        InvertRelaxDelaySlots(no_barrier_mid_cfg, o2_mips2);
    ASSERT_EQ(lifted_no_barrier.rpo_blocks.size(), 4u) << lifted_no_barrier.FormatSummary();
    EXPECT_TRUE(lifted_no_barrier.rpo_blocks[1].has_trailing_barrier);
    EXPECT_FALSE(lifted_no_barrier.rpo_blocks[2].has_trailing_barrier);

    const RtlControlFlowGraph neg_cfg = make_mid_cfg(/*with_zero_dead=*/false);
    EXPECT_EQ(InvertRelaxDelaySlots(neg_cfg, o2_mips2).rpo_blocks.size(), 3u);
  }

  // 2. `SplitMergedDeadLabelBeforeUnfilledSimpleJump` (`reorg.c:3884-3899, 4330-4333`):
  //    an unfilled `simplejump` preceded by an eligible backward candidate with a
  //    sibling unconditional `SEQUENCE` targeting the same non-adjacent block
  //    splits out the labeled trampoline jump (`blk.has_trailing_barrier = false`,
  //    `tramp_blk.has_trailing_barrier = true`) and replays through live GCC.
  //    Negative: without the sibling `SEQUENCE` to the same target, no split.
  {
    auto make_unfilled_jmp_cfg = [](bool has_sibling_seq) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;
      cfg.rpo_blocks.resize(5);
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
      cfg.rpo_blocks[0].successors = {2, 1};
      cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 5))");
      cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L2))");
      cfg.rpo_blocks[1].has_trailing_barrier = true;
      cfg.rpo_blocks[1].successors = {4};
      cfg.rpo_blocks[2].has_label = true;
      if (has_sibling_seq) {
        cfg.rpo_blocks[2].AddPatternOnly(
            "(sequence [(jump_insn (set (pc) (label_ref L2))) "
            "(insn (set (reg/i:SI 2 v0) (const_int 9)))])");
        cfg.rpo_blocks[2].has_trailing_barrier = true;
        cfg.rpo_blocks[2].successors = {4};
      } else {
        cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 9))");
        cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
        cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      }
      cfg.rpo_blocks[3].has_label = true;
      cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 3))");
      cfg.rpo_blocks[3].successors = {4};
      cfg.rpo_blocks[4].has_label = true;
      cfg.rpo_blocks[4].AddPatternOnly("(use (reg/i:SI 2 v0))");
      cfg.rpo_blocks[4].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      return cfg;
    };
    const RtlControlFlowGraph pos_cfg = make_unfilled_jmp_cfg(/*has_sibling_seq=*/true);
    const RtlControlFlowGraph lifted_pos = InvertRelaxDelaySlots(pos_cfg, o2_mips2);
    ASSERT_EQ(lifted_pos.rpo_blocks.size(), 6u) << lifted_pos.FormatSummary();
    EXPECT_FALSE(lifted_pos.rpo_blocks[1].has_trailing_barrier);
    EXPECT_TRUE(lifted_pos.rpo_blocks[2].has_label);
    EXPECT_TRUE(lifted_pos.rpo_blocks[2].has_trailing_barrier);
    const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(pos_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;

    const RtlControlFlowGraph neg_cfg = make_unfilled_jmp_cfg(/*has_sibling_seq=*/false);
    EXPECT_EQ(InvertRelaxDelaySlots(neg_cfg, o2_mips2).rpo_blocks.size(), 5u);
  }

  // 3. `SplitMergedDeadLabelBeforeFallthroughStolenCondBranch` (`reorg.c:3528-3586,
  //    3940-3974`): splits an eligible prefix before a target-stolen `insn/s`
  //    conditional branch whose slot conflicts with the branch, EXCEPT when
  //    `blk[0]` is an opposite-arithmetic compensation insn `(set v0 (+ v0 1))`
  //    emitted for `b - 1`'s `insn/s` `(set v0 (+ v0 -1))`.
  {
    auto make_comp_cfg = [](bool opposite_arith_comp) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;
      cfg.rpo_blocks.resize(4);
      cfg.rpo_blocks[0].has_label = true;
      cfg.rpo_blocks[0].AddPatternOnly(
          "(sequence [(jump_insn (set (pc) (if_then_else (gt:SI (reg:SI 2 v0) (const_int 0)) "
          "(label_ref L0) (pc)))) "
          "(insn/s (set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int -1))))])");
      cfg.rpo_blocks[0].successors = {0, 1};
      cfg.rpo_blocks[1].AddPatternOnly(
          opposite_arith_comp ? "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))"
                              : "(set (reg:SI 11 t3) (const_int 5))");
      cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (reg:SI 4 a0)))");
      cfg.rpo_blocks[1].AddPatternOnly(
          "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 9 t1) (const_int 0)) "
          "(label_ref L1) (pc)))) "
          "(insn/s (set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (const_int 7))) "
          "(expr_list:REG_UNUSED (reg:SI 9 t1) (nil)))])");
      cfg.rpo_blocks[1].successors = {3, 2};
      cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 9))");
      cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
      cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      cfg.rpo_blocks[3].has_label = true;
      cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
      cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      return cfg;
    };
    const RtlControlFlowGraph split_lifted =
        InvertRelaxDelaySlots(make_comp_cfg(/*opposite_arith_comp=*/false), o2_mips2);
    ASSERT_EQ(split_lifted.rpo_blocks.size(), 5u) << split_lifted.FormatSummary();
    EXPECT_TRUE(split_lifted.rpo_blocks[1].has_trailing_barrier);
    EXPECT_TRUE(split_lifted.rpo_blocks[2].has_label);
    EXPECT_FALSE(split_lifted.rpo_blocks[2].has_trailing_barrier);
    // Also verify `post_blk` preserves `has_trailing_barrier == true` when set
    // on the original block before splitting.
    RtlControlFlowGraph barrier_comp_cfg = make_comp_cfg(/*opposite_arith_comp=*/false);
    barrier_comp_cfg.rpo_blocks[1].has_trailing_barrier = true;
    const RtlControlFlowGraph barrier_split = InvertRelaxDelaySlots(barrier_comp_cfg, o2_mips2);
    ASSERT_EQ(barrier_split.rpo_blocks.size(), 5u) << barrier_split.FormatSummary();
    EXPECT_TRUE(barrier_split.rpo_blocks[1].has_trailing_barrier);
    EXPECT_TRUE(barrier_split.rpo_blocks[2].has_trailing_barrier);
    const RtlControlFlowGraph no_split_lifted =
        InvertRelaxDelaySlots(make_comp_cfg(/*opposite_arith_comp=*/true), o2_mips2);
    EXPECT_EQ(no_split_lifted.rpo_blocks.size(), 4u) << no_split_lifted.FormatSummary();
  }

  // 4. `IsFallthroughFirstActiveRedundantInPredecessor` (`reorg.c:3903-3915`):
  //    when `B0` already computes `(set t0 42)` unmodified before a conditional
  //    `insn/s` branch and `B1` begins with the identical `(set t0 42)`, `B0` is
  //    NOT falsely inverted around `B1`; contrast when `B1[0]` differs (`(set t0 7)`).
  {
    auto make_redundant_ft_cfg = [](bool ft_matches_b0) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;
      cfg.rpo_blocks.resize(3);
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (const_int 42))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
          "(label_ref L0) (pc)))) "
          "(insn/s (set (reg/i:SI 2 v0) (const_int 1)))])");
      cfg.rpo_blocks[0].successors = {2, 1};
      cfg.rpo_blocks[1].AddPatternOnly(ft_matches_b0 ? "(set (reg:SI 8 t0) (const_int 42))"
                                                     : "(set (reg:SI 8 t0) (const_int 7))");
      cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 8 t0))");
      cfg.rpo_blocks[1].successors = {2};
      cfg.rpo_blocks[2].has_label = true;
      cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
      cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      return cfg;
    };
    const RtlControlFlowGraph no_inv =
        InvertRelaxDelaySlots(make_redundant_ft_cfg(/*ft_matches_b0=*/true), o2_mips2);
    EXPECT_EQ(no_inv.rpo_blocks.size(), 3u) << no_inv.FormatSummary();
    EXPECT_TRUE(absl::StrContains(no_inv.rpo_blocks[0].instructions.back(), "(eq:SI "));
    const RtlControlFlowGraph did_inv =
        InvertRelaxDelaySlots(make_redundant_ft_cfg(/*ft_matches_b0=*/false), o2_mips2);
    EXPECT_EQ(did_inv.rpo_blocks.size(), 4u) << did_inv.FormatSummary();
    EXPECT_TRUE(absl::StrContains(did_inv.rpo_blocks[0].instructions.back(), "(ne:SI "));
  }
}

TEST(InvertRelaxDelaySlotsTest,
     StealFromFallthroughVictimSkipsDeadLabelTrampolineSplitPositiveAndNegative) {
  // Mirrors `reorg.c:1700-1765, 3335-3388, 3500-3520, 3884-3899`:
  // when `B0`'s non-annulled `SEQUENCE` conditional branch could have stolen its
  // delay-slot insn from fallthrough `B1` (leaving `B1`'s trailing `j L1`
  // unfilled after an intermediate insn live at `B0`'s taken target),
  // `SplitMergedDeadLabelBeforeUnfilledSimpleJump` must NOT misclassify `B1` as
  // a dead-label trampoline (positive). When `B0`'s slot defines a register
  // live at `B0`'s taken target (`B2`), `B0` could not have stolen it from `B1`,
  // so `B1`'s trailing `j L1` IS split into a labeled trampoline (negative).
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto make_cfg = [](bool slot_dead_at_taken_target) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(4);
    cfg.rpo_blocks[0].AddPatternOnly(
        slot_dead_at_taken_target
            ? "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
              "(label_ref L0) (pc)))) "
              "(insn (set (reg:SI 16 s0) (plus:SI (reg:SI 5 a1) (const_int 7))))])"
            : "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
              "(label_ref L0) (pc)))) "
              "(insn (set (reg:SI 10 t2) (plus:SI (reg:SI 5 a1) (const_int 7))))])");
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 6 a2) (const_int 1)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L1))");
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 9 t1) (reg:SI 10 t2)))");
    cfg.rpo_blocks[2].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (label_ref L1))) "
        "(insn (set (reg:SI 2 v0) (const_int 9)))])");
    cfg.rpo_blocks[2].has_trailing_barrier = true;
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 2 v0)))");
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 6, 9, 10}},
        {1, {6, 16}},
        {2, {9, 10}},
        {3, {2, 16}},
    };
    return cfg;
  };

  const RtlControlFlowGraph pos =
      InvertRelaxDelaySlots(make_cfg(/*slot_dead_at_taken_target=*/true), o2_mips2);
  EXPECT_EQ(pos.rpo_blocks.size(), 4u) << pos.FormatSummary();
  EXPECT_EQ(pos.rpo_blocks[1].instructions.size(), 2u) << pos.FormatSummary();

  const RtlControlFlowGraph neg =
      InvertRelaxDelaySlots(make_cfg(/*slot_dead_at_taken_target=*/false), o2_mips2);
  ASSERT_EQ(neg.rpo_blocks.size(), 5u) << neg.FormatSummary();
  EXPECT_TRUE(neg.rpo_blocks[2].has_label) << neg.FormatSummary();
  EXPECT_EQ(neg.rpo_blocks[1].successors, std::vector<size_t>({2})) << neg.FormatSummary();
  EXPECT_EQ(neg.rpo_blocks[3].successors, std::vector<size_t>({2})) << neg.FormatSummary();
}

TEST(InvertRelaxDelaySlotsTest, Flavour4cRequiresTargetCallToBeFilledSequencePositiveAndNegative) {
  // Mirrors `reorg.c:2901-2955, 4330-4333`: Flavour 4c restores `B0`'s
  // non-`in_struct` slot onto `B1` only when `target_b` starts with a filled
  // `(sequence [(call_insn ...)])` matching `B1`'s callee (positive), not an
  // unfilled bare `call_insn` (negative).
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto make_cfg = [](bool target_is_filled_seq) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(4);
    cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L0) (pc)))) (insn (set (reg:SI 16 s0) (const_int 7)))])");
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[1].AddPatternOnly(
        "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
        "(symbol_ref:SI (\"helper\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
        "(insn (set (reg:SI 4 a0) (const_int 1)))])");
    cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L1))");
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[2].has_label = true;
    if (target_is_filled_seq) {
      cfg.rpo_blocks[2].AddPatternOnly(
          "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
          "(symbol_ref:SI (\"helper\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
          "(insn (set (reg:SI 4 a0) (const_int 2)))])");
    } else {
      cfg.rpo_blocks[2].AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"helper\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    }
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0)))");
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };

  const RtlControlFlowGraph pos =
      InvertRelaxDelaySlots(make_cfg(/*target_is_filled_seq=*/true), o2_mips2);
  ASSERT_EQ(pos.rpo_blocks.size(), 4u) << pos.FormatSummary();
  EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[0].instructions.back(), "insn/s"))
      << pos.FormatSummary();
  EXPECT_EQ(pos.rpo_blocks[1].instructions.front(), "(set (reg:SI 16 s0) (const_int 7))")
      << pos.FormatSummary();

  const RtlControlFlowGraph neg =
      InvertRelaxDelaySlots(make_cfg(/*target_is_filled_seq=*/false), o2_mips2);
  ASSERT_EQ(neg.rpo_blocks.size(), 4u) << neg.FormatSummary();
  EXPECT_FALSE(absl::StrContains(neg.rpo_blocks[0].instructions.back(), "insn/s"))
      << neg.FormatSummary();
  EXPECT_NE(neg.rpo_blocks[1].instructions.front(), "(set (reg:SI 16 s0) (const_int 7))")
      << neg.FormatSummary();
}

TEST(InvertRelaxDelaySlotsTest,
     RestoresDeletedJumpToNextAfterSeqBranchAroundSameTargetJumpAndGuardsTryMerge) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  const CompilationProfile o1_mips2{.optimize_level = 1,
                                    .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  // 1. `RestoreDeletedJumpToNextAfterSeqBranchAroundSameTargetJump`
  //    (`reorg.c:3765-3783, 3884-3899, 3994-4035`): a non-annulled conditional
  //    `SEQUENCE` targeting `B2` with unlabeled `B1 = [j B2]` restores a
  //    labeled jump-to-next separating `B1` from `B2` and replays bit-exactly
  //    through live GCC `relax_delay_slots` (positive); an annulled `jump_insn/u`
  //    is immune to `reorg.c:3994` and does NOT insert a block (negative).
  {
    auto make_same_tgt_cfg = [](bool annulled) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;
      cfg.rpo_blocks.resize(3);
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 8 t0) (and:SI (reg:SI 29 sp) (const_int 16)))");
      cfg.rpo_blocks[0].AddPatternOnly(
          annulled ? "(sequence [(jump_insn/u (set (pc) (if_then_else (eq:SI (reg:SI 8 t0) "
                     "(const_int 0)) (label_ref L0) (pc)))) "
                     "(insn/s (set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 7))) "
                     "(expr_list:REG_UNUSED (reg:SI 8 t0) (nil)))])"
                   : "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 8 t0) "
                     "(const_int 0)) (label_ref L0) (pc)))) "
                     "(insn/s (set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 7))) "
                     "(expr_list:REG_UNUSED (reg:SI 8 t0) (nil)))])");
      cfg.rpo_blocks[0].successors = {2, 1};
      cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L0))");
      cfg.rpo_blocks[1].has_trailing_barrier = true;
      cfg.rpo_blocks[1].successors = {2};
      cfg.rpo_blocks[2].has_label = true;
      return cfg;
    };
    hooks.ApplyCompilationProfile(o1_mips2);
    const RtlControlFlowGraph pos_cfg = make_same_tgt_cfg(/*annulled=*/false);
    const RtlControlFlowGraph lifted_pos = InvertRelaxDelaySlots(pos_cfg, o1_mips2);
    ASSERT_EQ(lifted_pos.rpo_blocks.size(), 4u) << lifted_pos.FormatSummary();
    EXPECT_TRUE(lifted_pos.rpo_blocks[2].has_label);
    EXPECT_EQ(lifted_pos.rpo_blocks[2].instructions.size(), 1u);
    const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(pos_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;

    const RtlControlFlowGraph neg_cfg = make_same_tgt_cfg(/*annulled=*/true);
    EXPECT_EQ(InvertRelaxDelaySlots(neg_cfg, o1_mips2).rpo_blocks.size(), 3u);
  }

  // 2. Flavour 4a guard (`reorg.c:2901-2955, 4330-4333`): when `B0`'s slot is
  //    dead on `B1`'s fallthrough (`B2`) and `B0` has a backward simple
  //    candidate (or `target_b` starts with an unfilled call accepting `slot`),
  //    Flavour 4a must NOT promote `B0`/`B1` to `insn/s`.
  {
    auto make_4a_cfg = [](bool has_prior_simple_cand, bool target_starts_with_unfilled_call) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;
      cfg.rpo_blocks.resize(4);
      if (has_prior_simple_cand) {
        cfg.rpo_blocks[0].AddPatternOnly(
            "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 31 ra))");
      }
      cfg.rpo_blocks[0].AddPatternOnly(
          "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 16 s0) (const_int 0)) "
          "(label_ref L0) (pc)))) (insn (set (reg:SI 10 t2) (reg:SI 29 sp)))])");
      cfg.rpo_blocks[0].successors = {3, 1};
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (pc) (if_then_else (ne:SI (reg:SI 17 s1) (const_int 0)) (label_ref L0) (pc)))");
      cfg.rpo_blocks[1].successors = {3, 2};
      cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
      cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
      cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      cfg.rpo_blocks[3].has_label = true;
      if (target_starts_with_unfilled_call) {
        cfg.rpo_blocks[3].AddPatternOnly(
            "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Helper\"))) "
            "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
      } else {
        cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (mem:SI (reg:SI 10 t2)))");
      }
      cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
      cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      return cfg;
    };
    const RtlControlFlowGraph blocked_prior =
        InvertRelaxDelaySlots(make_4a_cfg(/*has_prior_simple_cand=*/true, false), o2_mips2);
    EXPECT_FALSE(absl::StrContains(blocked_prior.rpo_blocks[0].instructions.back(), "insn/s"))
        << blocked_prior.FormatSummary();
    const RtlControlFlowGraph blocked_call = InvertRelaxDelaySlots(
        make_4a_cfg(false, /*target_starts_with_unfilled_call=*/true), o2_mips2);
    EXPECT_FALSE(absl::StrContains(blocked_call.rpo_blocks[0].instructions.back(), "insn/s"))
        << blocked_call.FormatSummary();
    const RtlControlFlowGraph allowed = InvertRelaxDelaySlots(make_4a_cfg(false, false), o2_mips2);
    EXPECT_TRUE(absl::StrContains(allowed.rpo_blocks[0].instructions.back(), "insn/s"))
        << allowed.FormatSummary();
  }

  // 3. Flavour 4c `optimize_skip` guard (`reorg.c:1143-1213, 2960-2970`):
  //    when `B1` holds a single `kAnnulFalse`-eligible insn plus a loop note,
  //    Flavour 4c must NOT trigger under `-mips2` (where `optimize_skip` would
  //    have filled `B0` first), whereas under `-mips1` (`!ANNUL_IFFALSE_SLOTS`)
  //    Flavour 4c still restores `jump_insn/u` + `insn/s`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) "
        "(label_ref L0) (pc)))) (insn (set (reg:SI 8 t0) (const_int 5)))])");
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 7 a3) (reg:SI 6 a2))");
    cfg.rpo_blocks[1].AddPatternOnly("(note NOTE_INSN_LOOP_CONT)");
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 7 a3) (reg:SI 8 t0)))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const RtlControlFlowGraph mips2_res = InvertRelaxDelaySlots(cfg, o2_mips2);
    EXPECT_FALSE(absl::StrContains(mips2_res.rpo_blocks[0].instructions.back(), "insn/s"))
        << mips2_res.FormatSummary();
    EXPECT_EQ(mips2_res.rpo_blocks[1].instructions.size(), 2u);

    const RtlControlFlowGraph mips1_res = InvertRelaxDelaySlots(cfg, o2_mips1);
    EXPECT_TRUE(absl::StrContains(mips1_res.rpo_blocks[0].instructions.back(), "insn/s"))
        << mips1_res.FormatSummary();
    EXPECT_EQ(mips1_res.rpo_blocks[1].instructions.size(), 3u);
  }

  // 4. `SplitMergedDeadLabelBeforeFallthroughStolenCondBranch` on non-annulled
  //    `insn/s` (`reorg.c:3940-3974, 4330-4332`): splits an eligible prefix
  //    before a non-annulled `insn/s` conditional branch and replays through
  //    live GCC (positive), while skipping `optimize_skip` same-succ branches
  //    (negative).
  {
    auto make_split_cfg = [](bool same_succ) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;
      cfg.rpo_blocks.resize(3);
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 8 t0) (and:SI (reg:SI 29 sp) (const_int 16)))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 7))) "
          "(expr_list:REG_UNUSED (reg:SI 8 t0) (nil))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(sequence [(jump_insn (set (pc) (if_then_else (le:SI (reg:SI 5 a1) (const_int 0)) "
          "(label_ref L0) (pc)))) (insn/s (set (reg:SI 6 a2) (const_int 1)))])");
      cfg.rpo_blocks[0].successors =
          same_succ ? std::vector<size_t>{1, 1} : std::vector<size_t>{2, 1};
      cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (reg:SI 4 a0)))");
      cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 6 a2) (const_int 2))");
      cfg.rpo_blocks[1].successors = {2};
      cfg.rpo_blocks[2].has_label = true;
      cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 6 a2))");
      cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
      cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      return cfg;
    };
    hooks.ApplyCompilationProfile(o2_mips2);
    const RtlControlFlowGraph pos_cfg = make_split_cfg(/*same_succ=*/false);
    const RtlControlFlowGraph lifted_pos = InvertRelaxDelaySlots(pos_cfg, o2_mips2);
    ASSERT_EQ(lifted_pos.rpo_blocks.size(), 4u) << lifted_pos.FormatSummary();
    EXPECT_TRUE(lifted_pos.rpo_blocks[1].has_label);
    const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(pos_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;

    const RtlControlFlowGraph neg_cfg = make_split_cfg(/*same_succ=*/true);
    EXPECT_EQ(InvertRelaxDelaySlots(neg_cfg, o2_mips2).rpo_blocks.size(), 3u);
  }

  // 5. Index alignment of `flavour_4a_restored_blocks` across interior
  //    insertion by `RestoreDeletedJumpToNextAfterSeqBranchAroundSameTargetJump`:
  //    when `B0..B1` inserts a deleted jump-to-next at `ins_pos = 2` ahead of a
  //    downstream Flavour 4c restored block (`B2 -> {B4, B3}; B3 -> B4` shifted
  //    to `B3 -> {B5, B4}; B4 -> B5`), `flavour_4a_restored_blocks[3]` must stay
  //    aligned so `RewrapUnpackedUncondJumpToNext` leaves `B4`'s restored
  //    jump-to-next unwrapped and replays bit-exactly through live GCC.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(5);
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (and:SI (reg:SI 29 sp) (const_int 16)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 8 t0) (const_int 0)) "
        "(label_ref L0) (pc)))) "
        "(insn/s (set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 7))) "
        "(expr_list:REG_UNUSED (reg:SI 8 t0) (nil)))])");
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L0))");
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) "
        "(label_ref L1) (pc)))) (insn (set (reg:SI 8 t0) (const_int 5)))])");
    cfg.rpo_blocks[2].successors = {4, 3};
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg:SI 7 a3) (reg:SI 6 a2))");
    cfg.rpo_blocks[3].AddPatternOnly("(note NOTE_INSN_LOOP_CONT)");
    cfg.rpo_blocks[3].successors = {4};
    cfg.rpo_blocks[4].has_label = true;
    cfg.rpo_blocks[4].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 7 a3) (reg:SI 8 t0)))");
    cfg.rpo_blocks[4].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[4].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    hooks.ApplyCompilationProfile(o2_mips1);
    const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(cfg, o2_mips1);
    ASSERT_EQ(lifted.rpo_blocks.size(), 6u) << lifted.FormatSummary();
    EXPECT_TRUE(absl::StrContains(lifted.rpo_blocks[3].instructions.back(), "insn/s"))
        << lifted.FormatSummary();
    ASSERT_EQ(lifted.rpo_blocks[4].instructions.size(), 3u) << lifted.FormatSummary();
    EXPECT_FALSE(absl::StrContains(lifted.rpo_blocks[4].instructions.back(), "(sequence"))
        << lifted.FormatSummary();
    const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST(InvertRelaxDelaySlotsTest, GeneralPredicatesRedundantTargetFlavour4bAnd4cDiSubreg) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  const CompilationProfile o2_mips2{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
  };
  hooks.ApplyCompilationProfile(o2_mips2);

  // 1. `RestoreRelaxedTargetBlockRedundantInsns` (`reorg.c:3376, 3903-3915`):
  //    when a non-annulled `!in_struct` conditional branch reads `cand_dst` in
  //    its condition and both fallthrough and sole-pred `target_b` read
  //    `cand_dst` (so `slot` has no `REG_UNUSED`), restore `slot` at the head
  //    of `target_b` while preserving `(REG_DEAD (const_int 0))` (positive);
  //    skip when `slot` is `insn/s` (target-stolen) or dead on fallthrough
  //    (negative).
  {
    auto make_both_read_cfg = [](bool slot_in_struct, bool ft_defines_v0_first) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;
      cfg.rpo_blocks.resize(4);
      cfg.rpo_blocks[0].AddPatternOnly(
          slot_in_struct
              ? "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (reg:SI 9 t1)) "
                "(label_ref L0) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))) "
                "(insn/s (set (reg:SI 2 v0) (plus:SI (reg:SI 6 a2) (const_int 7))) "
                "(expr_list:REG_DEAD (const_int 0) (nil)))])"
              : "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (reg:SI 9 t1)) "
                "(label_ref L0) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))) "
                "(insn (set (reg:SI 2 v0) (plus:SI (reg:SI 6 a2) (const_int 7))) "
                "(expr_list:REG_DEAD (const_int 0) (nil)))])");
      cfg.rpo_blocks[0].successors = {2, 1};
      cfg.rpo_blocks[1].AddPatternOnly(
          ft_defines_v0_first ? "(set (reg:SI 2 v0) (const_int 1))"
                              : "(set (reg:SI 6 a2) (and:SI (reg:SI 2 v0) (reg:SI 7 a3)))");
      cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L1))");
      cfg.rpo_blocks[1].has_trailing_barrier = true;
      cfg.rpo_blocks[1].successors = {3};
      cfg.rpo_blocks[2].has_label = true;
      cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 6 a2) (and:SI (reg:SI 2 v0) (reg:SI 7 a3)))");
      cfg.rpo_blocks[2].successors = {3};
      cfg.rpo_blocks[3].has_label = true;
      cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 6 a2))");
      cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
      cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      return cfg;
    };
    const RtlControlFlowGraph pos_cfg =
        make_both_read_cfg(/*slot_in_struct=*/false, /*ft_defines_v0_first=*/false);
    const RtlControlFlowGraph lifted_pos = InvertRelaxDelaySlots(pos_cfg, o2_mips2);
    ASSERT_EQ(lifted_pos.rpo_blocks[2].instructions.size(), 2u) << lifted_pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(lifted_pos.rpo_blocks[2].instructions[0],
                                  "(set (reg:SI 2 v0) (plus:SI (reg:SI 6 a2) (const_int 7)))"))
        << lifted_pos.FormatSummary();
    EXPECT_TRUE(
        absl::StrContains(lifted_pos.rpo_blocks[2].instructions[0], "REG_DEAD (const_int 0)"))
        << lifted_pos.FormatSummary();
    const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(pos_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;

    const RtlControlFlowGraph neg_in_struct = InvertRelaxDelaySlots(
        make_both_read_cfg(/*slot_in_struct=*/true, /*ft_defines_v0_first=*/false), o2_mips2);
    EXPECT_EQ(neg_in_struct.rpo_blocks[2].instructions.size(), 1u) << neg_in_struct.FormatSummary();

    const RtlControlFlowGraph neg_ft_dead = InvertRelaxDelaySlots(
        make_both_read_cfg(/*slot_in_struct=*/false, /*ft_defines_v0_first=*/true), o2_mips2);
    EXPECT_EQ(neg_ft_dead.rpo_blocks[2].instructions.size(), 1u) << neg_ft_dead.FormatSummary();

    // Positive with leading `(note NOTE_INSN_LOOP_BEG)` in `target_b`:
    // `RestoreRelaxedTargetBlockRedundantInsns` inserts at the first non-`NOTE`
    // position (index 1), and `SplitMergedMidBlockRelaxedZeroDeadJumpToNext`
    // must recognize that first non-`NOTE` insn and NOT spuriously split `B2`.
    RtlControlFlowGraph note_head_cfg =
        make_both_read_cfg(/*slot_in_struct=*/false, /*ft_defines_v0_first=*/false);
    note_head_cfg.rpo_blocks[2].instructions.insert(
        note_head_cfg.rpo_blocks[2].instructions.begin(), "(note NOTE_INSN_LOOP_BEG)");
    note_head_cfg.rpo_blocks[2].SyncRtlInsnsFromInstructions();
    const RtlControlFlowGraph lifted_note_head = InvertRelaxDelaySlots(note_head_cfg, o2_mips2);
    ASSERT_EQ(lifted_note_head.rpo_blocks.size(), 4u) << lifted_note_head.FormatSummary();
    ASSERT_EQ(lifted_note_head.rpo_blocks[2].instructions.size(), 3u)
        << lifted_note_head.FormatSummary();
    EXPECT_EQ(lifted_note_head.rpo_blocks[2].instructions[0], "(note NOTE_INSN_LOOP_BEG)");
    EXPECT_TRUE(absl::StrContains(lifted_note_head.rpo_blocks[2].instructions[1],
                                  "(set (reg:SI 2 v0) (plus:SI (reg:SI 6 a2) (const_int 7)))"))
        << lifted_note_head.FormatSummary();
    const RightInverseResult note_res = verifier.VerifyRelaxDelaySlotsRightInverse(note_head_cfg);
    EXPECT_TRUE(note_res.matches) << note_res.diff_detail;
  }

  // 2. Flavour 4b (`InvertRelaxUncondAndMergedDelaySlots`): must require
  //    `slot` to have memory effects or define a register live after `target_b`
  //    so a dead register-only fallthrough slot never wraps `target_b`
  //    (negative), while a live-after-target slot still wraps `target_b`
  //    (positive).
  {
    auto make_flavour_4b_cfg = [](bool v0_live_after_target) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;
      cfg.rpo_blocks.resize(5);
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (lt:SI (reg:SI 4 a0) (const_int -18)))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) "
          "(label_ref L0) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))) "
          "(insn (set (reg:SI 2 v0) (const_int -22)))])");
      cfg.rpo_blocks[0].successors = {2, 1};
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1)))");
      cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L2))");
      cfg.rpo_blocks[1].has_trailing_barrier = true;
      cfg.rpo_blocks[1].successors = {4};
      cfg.rpo_blocks[2].has_label = true;
      cfg.rpo_blocks[2].AddPatternOnly(
          "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))");
      cfg.rpo_blocks[2].successors = {4, 3};
      cfg.rpo_blocks[3].AddPatternOnly(
          v0_live_after_target ? "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))"
                               : "(set (reg/i:SI 2 v0) (const_int 99))");
      cfg.rpo_blocks[3].successors = {4};
      cfg.rpo_blocks[4].has_label = true;
      if (!v0_live_after_target) {
        cfg.rpo_blocks[4].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 7))");
      }
      cfg.rpo_blocks[4].AddPatternOnly("(use (reg/i:SI 2 v0))");
      cfg.rpo_blocks[4].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      return cfg;
    };
    const RtlControlFlowGraph neg =
        InvertRelaxDelaySlots(make_flavour_4b_cfg(/*v0_live_after_target=*/false), o2_mips2);
    EXPECT_FALSE(absl::StrContains(neg.rpo_blocks[2].instructions[0], "(sequence"))
        << neg.FormatSummary();

    const RtlControlFlowGraph pos =
        InvertRelaxDelaySlots(make_flavour_4b_cfg(/*v0_live_after_target=*/true), o2_mips2);
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[2].instructions[0], "(sequence"))
        << pos.FormatSummary();
  }

  // 3. Flavour 4c (`TryRestoreTryMergeDelayInsnDiSubreg`, `reorg.c:1817-1854,
  //    4041`): when `try_merge_delay_insns` deleted a post-clobber `DI` subreg
  //    set from fallthrough `B1` and cleared `in_struct` on `B0`'s slot,
  //    restore `insn/s` on `B0` and re-insert the subreg set right before
  //    `B1`'s consumer (positive); skip when `target_b` already sets that word
  //    (negative).
  {
    auto make_di_merge_cfg = [](bool target_already_sets_hi) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kDbr;
      cfg.rpo_blocks.resize(4);
      cfg.rpo_blocks[0].AddPatternOnly(
          "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (reg:SI 9 t1)) "
          "(label_ref L0) (pc))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))) "
          "(insn (set (subreg:SI (reg:DI 2 v0) 0) (const_int 0)))])");
      cfg.rpo_blocks[0].successors = {2, 1};
      cfg.rpo_blocks[1].AddPatternOnly("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))");
      cfg.rpo_blocks[1].AddPatternOnly("(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 4 a0))");
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg:DI 10 t2) (xor:DI (reg:DI 10 t2) (reg:DI 2 v0)))");
      cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L1))");
      cfg.rpo_blocks[1].has_trailing_barrier = true;
      cfg.rpo_blocks[1].successors = {3};
      cfg.rpo_blocks[2].has_label = true;
      cfg.rpo_blocks[2].AddPatternOnly("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))");
      cfg.rpo_blocks[2].AddPatternOnly("(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 7 a3))");
      if (target_already_sets_hi) {
        cfg.rpo_blocks[2].AddPatternOnly("(set (subreg:SI (reg:DI 2 v0) 0) (const_int 0))");
      }
      cfg.rpo_blocks[2].AddPatternOnly(
          "(set (reg:DI 10 t2) (xor:DI (reg:DI 10 t2) (reg:DI 2 v0)))");
      cfg.rpo_blocks[2].successors = {3};
      cfg.rpo_blocks[3].has_label = true;
      cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 10 t2))");
      cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:DI 2 v0))");
      cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      return cfg;
    };
    const RtlControlFlowGraph pos_cfg = make_di_merge_cfg(/*target_already_sets_hi=*/false);
    const RtlControlFlowGraph lifted_pos = InvertRelaxDelaySlots(pos_cfg, o2_mips2);
    EXPECT_TRUE(absl::StrContains(lifted_pos.rpo_blocks[0].instructions[0], "insn/s"))
        << lifted_pos.FormatSummary();
    ASSERT_EQ(lifted_pos.rpo_blocks[1].instructions.size(), 5u) << lifted_pos.FormatSummary();
    EXPECT_EQ(lifted_pos.rpo_blocks[1].instructions[2],
              "(set (subreg:SI (reg:DI 2 v0) 0) (const_int 0))")
        << lifted_pos.FormatSummary();
    const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(pos_cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;

    const RtlControlFlowGraph neg =
        InvertRelaxDelaySlots(make_di_merge_cfg(/*target_already_sets_hi=*/true), o2_mips2);
    EXPECT_FALSE(absl::StrContains(neg.rpo_blocks[0].instructions[0], "insn/s"))
        << neg.FormatSummary();
    EXPECT_EQ(neg.rpo_blocks[1].instructions.size(), 4u) << neg.FormatSummary();
  }
}

TEST(InvertRelaxDelaySlotsTest, UseMemBarrierExcludedAndNonOrphanedRedundantTargetRestored) {
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o1_mips1{.optimize_level = 1, .c_flags = {"-O1", "-mips1"}};

  // Part 1 (`function.c:5398`, `stmt.c:2532`): `BlockStartsWithUseInsn` matches
  // epilogue `(use (reg ...))` blocks, NOT mid-function `alloca`
  // `(use (mem ...))` barriers. Under `RewrapUnpackedUncondJumpToNext` Subcase
  // 1a (`B1` unconditional `SEQUENCE` jump to `B3`, 1-insn `B2` falling through
  // to `B3`), `B2` is rewrapped into `(sequence [(jump_insn ...) ...])` ONLY
  // when `B3` starts with `(use (reg ...))` (positive) and stays bare when `B3`
  // starts with `(use (mem ...))` (negative).
  auto make_use_cfg = [](bool use_mem_barrier) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(4);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[1].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (label_ref L1))) "
        "(insn (set (reg:SI 2 v0) (const_int 1)))])");
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0};
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 2 v0) (const_int 7))");
    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors = {1, 2};
    if (use_mem_barrier) {
      cfg.rpo_blocks[3].AddPatternOnly("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))");
      cfg.rpo_blocks[3].AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
      cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    } else {
      cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    }
    cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };
  {
    const RtlControlFlowGraph neg_mem =
        InvertRelaxDelaySlots(make_use_cfg(/*use_mem_barrier=*/true), o2_mips2);
    ASSERT_EQ(neg_mem.rpo_blocks.size(), 4u) << neg_mem.FormatSummary();
    EXPECT_EQ(neg_mem.rpo_blocks[2].instructions.back(), "(set (reg:SI 2 v0) (const_int 7))")
        << neg_mem.FormatSummary();
  }
  {
    const RtlControlFlowGraph pos_reg =
        InvertRelaxDelaySlots(make_use_cfg(/*use_mem_barrier=*/false), o2_mips2);
    ASSERT_EQ(pos_reg.rpo_blocks.size(), 4u) << pos_reg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos_reg.rpo_blocks[2].instructions.back(),
                                  "(sequence [(jump_insn (set (pc) (label_ref L1)))"))
        << pos_reg.FormatSummary();
  }

  // Part 2 (`reorg.c:2042-2044, 2050-2135`, `RestoreRedundantInsnOrphanedTargetBlocks`):
  // when a non-orphaned 1-insn `shared_b` (`B2`, still reached from `B4`)
  // matches `B0`'s non-`in_struct` delay slot and an unlabeled straight-line
  // block `B1` (`B0 -> B1 -> B3`) jumps to `after_b` (`B3`) without clobbering
  // `B2`, `B0`'s slot recovers `insn/s` and `B1` re-vectors back to `B2`
  // (positive). If `B1` clobbers `B2`'s register (`$t0`), performs an indirect
  // call, or stores to memory while `B2` accesses memory, `B0` and `B1` remain
  // unchanged (negatives).
  auto make_shared_redundant_cfg = [](const std::string& shared_insn, const std::string& b1_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(5);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {3, 1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L1) (pc)))) (insn " +
        shared_insn + ")])");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[1].AddPatternOnly(b1_insn);
    cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L1))");
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {4};
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[2].AddPatternOnly(shared_insn);
    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors = {0, 1, 2};
    cfg.rpo_blocks[3].successors = {4};
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1)))");
    cfg.rpo_blocks[4].id = 4;
    cfg.rpo_blocks[4].predecessors = {3};
    cfg.rpo_blocks[4].successors = {2};
    cfg.rpo_blocks[4].AddPatternOnly("(set (pc) (label_ref L0))");
    return cfg;
  };
  {
    const RtlControlFlowGraph pos =
        InvertRelaxDelaySlots(make_shared_redundant_cfg("(set (reg:SI 8 t0) (const_int 9))",
                                                        "(set (reg:SI 9 t1) (const_int 3))"),
                              o1_mips1);
    ASSERT_EQ(pos.rpo_blocks.size(), 5u) << pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[0].instructions.back(), "(insn/s "))
        << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[1].successors, (std::vector<size_t>{2})) << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg_reg =
        InvertRelaxDelaySlots(make_shared_redundant_cfg("(set (reg:SI 8 t0) (const_int 9))",
                                                        "(set (reg:SI 8 t0) (const_int 3))"),
                              o1_mips1);
    ASSERT_EQ(neg_reg.rpo_blocks.size(), 5u) << neg_reg.FormatSummary();
    EXPECT_FALSE(absl::StrContains(neg_reg.rpo_blocks[0].instructions.back(), "(insn/s "))
        << neg_reg.FormatSummary();
    EXPECT_EQ(neg_reg.rpo_blocks[1].successors, (std::vector<size_t>{3}))
        << neg_reg.FormatSummary();
  }
  {
    // Negative (`reorg.c:2080, 2135`): intervening indirect call in `B1`.
    const RtlControlFlowGraph neg_icall = InvertRelaxDelaySlots(
        make_shared_redundant_cfg(
            "(set (reg:SI 16 s0) (const_int 9))",
            "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (reg:SI 25 t9)) (const_int 16))) "
            "(clobber (reg:SI 31 ra)) ] )"),
        o1_mips1);
    ASSERT_EQ(neg_icall.rpo_blocks.size(), 5u) << neg_icall.FormatSummary();
    EXPECT_FALSE(absl::StrContains(neg_icall.rpo_blocks[0].instructions.back(), "(insn/s "))
        << neg_icall.FormatSummary();
    EXPECT_EQ(neg_icall.rpo_blocks[1].successors, (std::vector<size_t>{3}))
        << neg_icall.FormatSummary();
  }
  {
    // Negative (`reorg.c:2042-2044, 2117, 2135`): intervening memory store in
    // `B1` when `B2` accesses memory.
    const RtlControlFlowGraph neg_mem = InvertRelaxDelaySlots(
        make_shared_redundant_cfg("(set (mem:SI (reg:SI 4 a0)) (reg:SI 5 a1))",
                                  "(set (mem:SI (reg:SI 6 a2)) (reg:SI 7 a3))"),
        o1_mips1);
    ASSERT_EQ(neg_mem.rpo_blocks.size(), 5u) << neg_mem.FormatSummary();
    EXPECT_FALSE(absl::StrContains(neg_mem.rpo_blocks[0].instructions.back(), "(insn/s "))
        << neg_mem.FormatSummary();
    EXPECT_EQ(neg_mem.rpo_blocks[1].successors, (std::vector<size_t>{3}))
        << neg_mem.FormatSummary();
  }
}

TEST(InvertRelaxDelaySlotsTest, UninvertsMostlyTrueBareCondUncondSwapWithSurvivingJumpToNext) {
  // Mirrors `reorg.c:3769-3783, 3830-3852`: when `relax_delay_slots` threads a
  // bare jump `B1` past a deleted hop trampoline `j T1` and then swaps `B0`
  // (`mostly_true_jump > 0`) with `B1`, `B1` survives as a bare jump-to-next
  // targeting `B2`. `InvertMostlyTrueBareCondUncondSwap` must restore the hop
  // trampoline at `B2` and un-invert `B0` when `candidate_b_last` is
  // `mostly_true_jump > 0` (`eq` -> `ne`, positive), and leave `B0`/`B1`
  // untouched when `candidate_b_last` is `mostly_true_jump <= 0` (`ne` -> `eq`,
  // negative).
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);
  const CompilationProfile o1_mips1{.optimize_level = 1,
                                    .c_flags = {"-O1", "-mips1", "-mcpu=r3000"}};
  hooks.ApplyCompilationProfile(o1_mips1);

  auto make_cfg = [](bool b0_is_eq) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(4);
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (reg:SI 4 a0)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        b0_is_eq
            ? "(set (pc) (if_then_else (eq:SI (reg:SI 3 v1) (const_int 0)) (label_ref L1) (pc)))"
            : "(set (pc) (if_then_else (ne:SI (reg:SI 3 v1) (const_int 0)) (label_ref L1) (pc)))");
    cfg.rpo_blocks[0].successors = {3, 1};
    cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L0))");
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[2].AddPatternOnly(
        "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
        "(insn (set (reg/i:SI 2 v0) (const_int 1)))])");
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[3].AddPatternOnly(
        "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
        "(insn (set (reg/i:SI 2 v0) (const_int 0)))])");
    return cfg;
  };

  const RtlControlFlowGraph pos_cfg = make_cfg(/*b0_is_eq=*/true);
  const RtlControlFlowGraph lifted_pos = InvertRelaxDelaySlots(pos_cfg, o1_mips1);
  ASSERT_EQ(lifted_pos.rpo_blocks.size(), 5u) << lifted_pos.FormatSummary();
  EXPECT_TRUE(absl::StrContains(lifted_pos.rpo_blocks[0].instructions.back(), "(ne:SI "))
      << lifted_pos.FormatSummary();
  EXPECT_EQ(lifted_pos.rpo_blocks[1].successors, (std::vector<size_t>{2}))
      << lifted_pos.FormatSummary();
  EXPECT_EQ(lifted_pos.rpo_blocks[2].successors, (std::vector<size_t>{4}))
      << lifted_pos.FormatSummary();
  const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(pos_cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;

  const RtlControlFlowGraph neg = InvertRelaxDelaySlots(make_cfg(/*b0_is_eq=*/false), o1_mips1);
  EXPECT_EQ(neg.rpo_blocks.size(), 4u) << neg.FormatSummary();
}

class RelaxDelaySlotsCorpusTest : public ::testing::TestWithParam<RoundTripTestCase> {
 protected:
  static void SetUpTestSuite() {
    ctx = new GccContext();
    hooks = new FunctionHooks(ctx);
    provider = new ProductionRelaxDelaySlotsProvider();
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
  static ProductionRelaxDelaySlotsProvider* provider;
  static RightInverseVerifier* verifier;
};

GccContext* RelaxDelaySlotsCorpusTest::ctx = nullptr;
FunctionHooks* RelaxDelaySlotsCorpusTest::hooks = nullptr;
ProductionRelaxDelaySlotsProvider* RelaxDelaySlotsCorpusTest::provider = nullptr;
RightInverseVerifier* RelaxDelaySlotsCorpusTest::verifier = nullptr;

TEST_P(RelaxDelaySlotsCorpusTest, RoundTrip2480Cases) {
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
    if (snap.subfunction_id != SubfunctionId::kRelaxDelaySlots) {
      continue;
    }
    found_snapshot = true;
    const RightInverseResult res = verifier->VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << "kRelaxDelaySlots boundary mismatch for " << tc.test_name << ": "
                             << res.diff_detail << "\nexpected:\n"
                             << res.expected_summary << "\nactual:\n"
                             << res.actual_summary;
  }
  EXPECT_TRUE(found_snapshot) << "Missing kRelaxDelaySlots snapshot for " << tc.test_name;
}

TEST(InvertRelaxDelaySlotsUnitTest, SplitsPass2UseSkipSimpleJumpAndRestoresDeletedRedundantSlots) {
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o1_mips1{.optimize_level = 1,
                                    .c_flags = {"-O1", "-mips1", "-mcpu=r3000"}};

  // Part 1 (`reorg.c:3765-3783, 3884-3899, 4330-4333`): Pass-2 non-`/s` simple
  // jump `SEQUENCE` (`B2 -> B4` past `(use v0)`-only `B3`) with earlier sibling
  // non-`/s` `SEQUENCE` (`B1 -> B3`) splits into slot + labeled trampoline
  // targeting `B3` (positive). An `insn/s` slot or non-use `B3` stays unsplit
  // (negatives).
  auto make_pass2_use_skip = [](bool b2_in_struct, bool b3_non_use) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(5);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    cfg.rpo_blocks[1].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (label_ref L1))) "
        "(insn (set (reg:SI 9 t1) (const_int 9)))])");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].successors = {4};
    cfg.rpo_blocks[2].has_trailing_barrier = true;
    cfg.rpo_blocks[2].AddPatternOnly(
        b2_in_struct ? "(sequence [(jump_insn (set (pc) (label_ref L2))) "
                       "(insn/s (set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (const_int 7))))])"
                     : "(sequence [(jump_insn (set (pc) (label_ref L2))) "
                       "(insn (set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (const_int 7))))])");
    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].successors = {4};
    cfg.rpo_blocks[3].AddPatternOnly(b3_non_use ? "(set (reg/i:SI 2 v0) (const_int 1))"
                                                : "(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[4].id = 4;
    cfg.rpo_blocks[4].has_label = true;
    cfg.rpo_blocks[4].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };
  {
    const RtlControlFlowGraph pos = InvertRelaxDelaySlots(
        make_pass2_use_skip(/*b2_in_struct=*/false, /*b3_non_use=*/false), o2_mips2);
    ASSERT_EQ(pos.rpo_blocks.size(), 6u) << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[1].successors, std::vector<size_t>({3}));
    EXPECT_EQ(pos.rpo_blocks[2].successors, std::vector<size_t>({3}));
    EXPECT_EQ(pos.rpo_blocks[3].successors, std::vector<size_t>({4}));
  }
  {
    EXPECT_EQ(InvertRelaxDelaySlots(
                  make_pass2_use_skip(/*b2_in_struct=*/true, /*b3_non_use=*/false), o2_mips2)
                  .rpo_blocks.size(),
              5u);
    EXPECT_EQ(InvertRelaxDelaySlots(
                  make_pass2_use_skip(/*b2_in_struct=*/false, /*b3_non_use=*/true), o2_mips2)
                  .rpo_blocks.size(),
              5u);
  }

  // Part 2 (`reorg.c:2050-2135, 3349-3368, 3865-3870`): Subcase B re-wraps
  // unfilled `B1` with `(set t2 53)` and restores deleted `(set t2 53)` into
  // owned fallthrough `B2` (positive), while leaving `B1` unfilled when `B2` is
  // NOT `own_fallthrough` (`B2.has_label == true`, shared with `B0`, negative).
  auto make_subcase_b = [](bool b2_shared_with_b0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    if (b2_shared_with_b0) {
      cfg.rpo_blocks.resize(4);
      cfg.rpo_blocks[0].id = 0;
      cfg.rpo_blocks[0].successors = {2, 1};
      cfg.rpo_blocks[0].AddPatternOnly(
          "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
          "(label_ref L0) (pc)))) (insn (set (reg:SI 10 t2) (const_int 53)))])");
      cfg.rpo_blocks[1].id = 1;
      cfg.rpo_blocks[1].successors = {3, 2};
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (pc) (if_then_else (le:SI (reg:SI 5 a1) (const_int 0)) (label_ref L1) (pc)))");
      cfg.rpo_blocks[2].id = 2;
      cfg.rpo_blocks[2].has_label = true;
      cfg.rpo_blocks[2].successors = {3};
      cfg.rpo_blocks[2].AddPatternOnly(
          "(set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (const_int 3)))");
      cfg.rpo_blocks[3].id = 3;
      cfg.rpo_blocks[3].has_label = true;
      cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      return cfg;
    }
    cfg.rpo_blocks.resize(5);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {4, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (mem/s:SI (reg/v:SI 4 a0)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) "
        "(label_ref L0) (pc)))) (insn (set (reg:SI 10 t2) (const_int 53)))])");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].successors = {4, 2};
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 2 v0) (mem/s:SI (plus:SI (reg/v:SI 4 a0) (const_int 4))))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (le:SI (reg:SI 2 v0) (const_int 0)) (label_ref L0) (pc)))");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (const_int 3)))");
    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].successors = {4};
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg:SI 10 t2) (const_int 53))");
    cfg.rpo_blocks[4].id = 4;
    cfg.rpo_blocks[4].has_label = true;
    cfg.rpo_blocks[4].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };
  {
    const RtlControlFlowGraph pos =
        InvertRelaxDelaySlots(make_subcase_b(/*b2_shared_with_b0=*/false), o2_mips2);
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[1].instructions.back(), "(sequence ["))
        << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[2].instructions[0], "(set (reg:SI 10 t2) (const_int 53))")
        << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg =
        InvertRelaxDelaySlots(make_subcase_b(/*b2_shared_with_b0=*/true), o1_mips1);
    EXPECT_FALSE(absl::StrContains(neg.rpo_blocks[1].instructions.back(), "(sequence ["))
        << neg.FormatSummary();
    EXPECT_EQ(neg.rpo_blocks[2].instructions.size(), 1u) << neg.FormatSummary();
  }

  // Part 3 (`reorg.c:3865, 3994-4035` Subcase A): Pass-2 un-inversion witness
  // under `-mips2` un-inverts `B0` around a trampoline and restores `(set t2 30)`
  // at `B3`/`B4`; under `-mips1` (`branch_likely == no`) it does not trigger.
  RtlControlFlowGraph subcase_a;
  subcase_a.pass = RtlPassKind::kDbr;
  subcase_a.rpo_blocks.resize(6);
  subcase_a.rpo_blocks[0].id = 0;
  subcase_a.rpo_blocks[0].successors = {3, 1};
  subcase_a.rpo_blocks[0].AddPatternOnly(
      "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) "
      "(label_ref L0) (pc)))) (insn (set (reg:SI 10 t2) (const_int 30)))])");
  subcase_a.rpo_blocks[1].id = 1;
  subcase_a.rpo_blocks[1].successors = {4, 2};
  subcase_a.rpo_blocks[1].AddPatternOnly(
      "(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (reg:SI 8 t0)) (label_ref L1) (pc)))");
  subcase_a.rpo_blocks[2].id = 2;
  subcase_a.rpo_blocks[2].successors = {5, 3};
  subcase_a.rpo_blocks[2].AddPatternOnly(
      "(sequence [(jump_insn/u (set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
      "(label_ref L2) (pc)))) (insn/s (set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) "
      "(const_int 3))))])");
  subcase_a.rpo_blocks[3].id = 3;
  subcase_a.rpo_blocks[3].has_label = true;
  subcase_a.rpo_blocks[3].successors = {5};
  subcase_a.rpo_blocks[3].has_trailing_barrier = true;
  subcase_a.rpo_blocks[3].AddPatternOnly(
      "(set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (const_int 3)))");
  subcase_a.rpo_blocks[3].AddPatternOnly("(set (pc) (label_ref L2))");
  subcase_a.rpo_blocks[4].id = 4;
  subcase_a.rpo_blocks[4].has_label = true;
  subcase_a.rpo_blocks[4].successors = {5};
  subcase_a.rpo_blocks[4].AddPatternOnly(
      "(set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (const_int 3)))");
  subcase_a.rpo_blocks[5].id = 5;
  subcase_a.rpo_blocks[5].has_label = true;
  subcase_a.rpo_blocks[5].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  const RtlControlFlowGraph pos_a = InvertRelaxDelaySlots(subcase_a, o2_mips2);
  ASSERT_EQ(pos_a.rpo_blocks.size(), 7u) << pos_a.FormatSummary();
  EXPECT_EQ(pos_a.rpo_blocks[4].instructions[0], "(set (reg:SI 10 t2) (const_int 30))")
      << pos_a.FormatSummary();
  EXPECT_EQ(pos_a.rpo_blocks[5].instructions[0], "(set (reg:SI 10 t2) (const_int 30))")
      << pos_a.FormatSummary();
  const RtlControlFlowGraph neg_a = InvertRelaxDelaySlots(subcase_a, o1_mips1);
  EXPECT_EQ(neg_a.rpo_blocks.size(), 6u) << neg_a.FormatSummary();
}

TEST(InvertRelaxDelaySlotsTest, RestoresRedundantDeletedSlotsGeneralCasesAndOwnershipGuards) {
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  // 1. Subcase A general `b1_ft` (`b1_ft + 1 != b0_tgt`, `b1_ft` reads `t2`):
  //    when `b1_ft` is owned (`!has_label`), un-inverts `B0` and restores
  //    `(set t2 30)` at `b0_tgt`, `b1_tgt`, and before `b1_ft`'s read (positive).
  //    When `b1_ft` or `b0_tgt` has an external predecessor, leaves CFG unchanged (negatives).
  auto make_gen_subcase_a = [](bool ext_pred_on_b0_tgt, bool ext_pred_on_b1_ft) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(7);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {ext_pred_on_b0_tgt ? 5u : (ext_pred_on_b1_ft ? 3u : 6u), 1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) "
        "(label_ref L0) (pc)))) (insn (set (reg:SI 9 t1) (const_int 1)))])");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].successors = {5, 2};
    cfg.rpo_blocks[1].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) "
        "(label_ref L1) (pc)))) (insn (set (reg:SI 10 t2) (const_int 30)))])");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].successors = {4, 3};
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (reg:SI 8 t0)) (label_ref L2) (pc)))");
    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = ext_pred_on_b1_ft;
    cfg.rpo_blocks[3].successors = {6};
    cfg.rpo_blocks[3].has_trailing_barrier = true;
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (const_int 1)))");
    cfg.rpo_blocks[3].AddPatternOnly("(set (pc) (label_ref L3))");
    cfg.rpo_blocks[4].id = 4;
    cfg.rpo_blocks[4].has_label = true;
    cfg.rpo_blocks[4].successors = {6};
    cfg.rpo_blocks[4].has_trailing_barrier = true;
    cfg.rpo_blocks[4].AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (const_int 2)))");
    cfg.rpo_blocks[4].AddPatternOnly("(set (pc) (label_ref L3))");
    cfg.rpo_blocks[5].id = 5;
    cfg.rpo_blocks[5].has_label = true;
    cfg.rpo_blocks[5].successors = {6};
    cfg.rpo_blocks[5].AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (const_int 3)))");
    cfg.rpo_blocks[6].id = 6;
    cfg.rpo_blocks[6].has_label = true;
    cfg.rpo_blocks[6].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };
  {
    const RtlControlFlowGraph pos = InvertRelaxDelaySlots(
        make_gen_subcase_a(/*ext_pred_on_b0_tgt=*/false, /*ext_pred_on_b1_ft=*/false), o2_mips2);
    ASSERT_EQ(pos.rpo_blocks.size(), 8u) << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[4].instructions[0], "(set (reg:SI 10 t2) (const_int 30))")
        << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[5].instructions[0], "(set (reg:SI 10 t2) (const_int 30))")
        << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[6].instructions[0], "(set (reg:SI 10 t2) (const_int 30))")
        << pos.FormatSummary();
  }
  EXPECT_EQ(
      InvertRelaxDelaySlots(
          make_gen_subcase_a(/*ext_pred_on_b0_tgt=*/true, /*ext_pred_on_b1_ft=*/false), o2_mips2)
          .rpo_blocks.size(),
      7u);
  EXPECT_EQ(
      InvertRelaxDelaySlots(
          make_gen_subcase_a(/*ext_pred_on_b0_tgt=*/false, /*ext_pred_on_b1_ft=*/true), o2_mips2)
          .rpo_blocks.size(),
      7u);

  // 2. Subcase B predecessor ownership (`preds[b1_ft] <= {b0, b1}`): when an
  //    external predecessor also jumps to `b1_ft == b0_tgt`, do NOT unwrap `b0`
  //    or prepend `(set t2 53)` to `b1_ft`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(6);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {3, 1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) (label_ref L0) (pc)))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].successors = {3, 2};
    cfg.rpo_blocks[1].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L0) (pc)))) (insn (set (reg:SI 10 t2) (const_int 53)))])");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].successors = {4, 3};
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (pc) (if_then_else (le:SI (reg:SI 5 a1) (const_int 0)) (label_ref L1) (pc)))");
    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].successors = {5};
    cfg.rpo_blocks[3].has_trailing_barrier = true;
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (const_int 3)))");
    cfg.rpo_blocks[3].AddPatternOnly("(set (pc) (label_ref L2))");
    cfg.rpo_blocks[4].id = 4;
    cfg.rpo_blocks[4].has_label = true;
    cfg.rpo_blocks[4].successors = {5};
    cfg.rpo_blocks[4].AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (const_int 4)))");
    cfg.rpo_blocks[5].id = 5;
    cfg.rpo_blocks[5].has_label = true;
    cfg.rpo_blocks[5].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    const RtlControlFlowGraph res = InvertRelaxDelaySlots(cfg, o2_mips2);
    EXPECT_TRUE(absl::StrContains(res.rpo_blocks[1].instructions.back(), "(sequence ["))
        << res.FormatSummary();
    EXPECT_EQ(res.rpo_blocks[3].instructions.size(), 2u) << res.FormatSummary();
  }

  // 3. Standalone earlier `INSN` `b0` (`reorg.c:2131-2132`) + unfilled simple
  //    unconditional jump `b1` (`reorg.c:3865`): `B0` sets `t2 = 53` standalone
  //    before a bare branch, and unlabeled `B1` ends in an unfilled simple
  //    unconditional jump to shared `B3` starting with `t2 = 53` -> re-wraps `B1`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(5);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 10 t2) (const_int 53))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L1))");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[2].has_trailing_barrier = true;
    cfg.rpo_blocks[2].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (label_ref L1))) "
        "(insn (set (reg:SI 9 t1) (const_int 7)))])");
    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].successors = {4};
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg:SI 10 t2) (const_int 53))");
    cfg.rpo_blocks[4].id = 4;
    cfg.rpo_blocks[4].has_label = true;
    cfg.rpo_blocks[4].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    const RtlControlFlowGraph res = InvertRelaxDelaySlots(cfg, o2_mips2);
    EXPECT_TRUE(absl::StrContains(res.rpo_blocks[1].instructions.back(), "(sequence ["))
        << res.FormatSummary();
    EXPECT_TRUE(absl::StrContains(res.rpo_blocks[1].instructions.back(),
                                  "(set (reg:SI 10 t2) (const_int 53))"))
        << res.FormatSummary();
  }
}

TEST(InvertRelaxDelaySlotsTest, RestoreRedundantTargetInsnUncondSeqNonVolatileMemAndCoalesce) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ProductionRelaxDelaySlotsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  auto build_cfg = [](bool volatile_mem, bool clobber_mem_in_src) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(6);
    // B0 branches in a SEQUENCE to L0 (B2) or falls through to B1.
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L0) (pc)))) (insn (set (reg:SI 9 t1) (const_int 0)))])");
    // B1 performs the same non-volatile MEM load as B4, then unconditionally
    // jumps in a SEQUENCE to L2 (B5), skipping B4 (L1).
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].successors = {5};
    cfg.rpo_blocks[1].has_trailing_barrier = true;
    const std::string mem_load =
        volatile_mem ? "(set (reg:SI 10 t2) (mem/v:SI (plus:SI (reg:SI 29 sp) (const_int 16))))"
                     : "(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))";
    cfg.rpo_blocks[1].AddPatternOnly(mem_load);
    if (clobber_mem_in_src) {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 4 a0))");
    }
    cfg.rpo_blocks[1].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (label_ref L2))) "
        "(insn (set (reg:SI 8 t0) (const_int 1)))])");
    // B2 (L0) branches to L1 (B4) so L1 stays referenced, or falls through to B3.
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].successors = {4, 3};
    cfg.rpo_blocks[2].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 5 a1) (const_int 0)) "
        "(label_ref L1) (pc)))) (insn (set (reg:SI 8 t0) (const_int 2)))])");
    // B3 returns early.
    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 8 t0))");
    cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    // B4 (L1) starts with a NOTE + redundant MEM load and falls through to B5 (L2).
    cfg.rpo_blocks[4].id = 4;
    cfg.rpo_blocks[4].has_label = true;
    cfg.rpo_blocks[4].successors = {5};
    cfg.rpo_blocks[4].AddPatternOnly("(note NOTE_INSN_LOOP_END)");
    cfg.rpo_blocks[4].AddPatternOnly(mem_load);
    // B5 (L2) has only B1 and B4 as predecessors; once B1 is re-vectored to B4,
    // B5's label becomes dead and coalesces into B4 (`jump.c:243`, `reorg.c:3912`).
    cfg.rpo_blocks[5].id = 5;
    cfg.rpo_blocks[5].has_label = true;
    cfg.rpo_blocks[5].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 10 t2) (reg:SI 8 t0)))");
    cfg.rpo_blocks[5].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };

  // Positive: non-volatile MEM load with unconditional-jump SEQUENCE redirects
  // B1 -> B4 (L1), coalesces dead-label B5 into B4 (6 -> 5 blocks), and passes
  // the real GCC `relax_delay_slots` right-inverse check.
  {
    const RtlControlFlowGraph cfg = build_cfg(/*volatile_mem=*/false, /*clobber_mem_in_src=*/false);
    const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(cfg);
    ASSERT_EQ(lifted.rpo_blocks.size(), 5u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[1].successors, (std::vector<size_t>{4})) << lifted.FormatSummary();
    EXPECT_TRUE(absl::StrContains(lifted.rpo_blocks[1].instructions.back(), "(label_ref L1)"))
        << lifted.FormatSummary();
    const RightInverseResult res = verifier.VerifyRelaxDelaySlotsRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
  // Negative 1: volatile MEM load in B4 must NOT be treated as redundant.
  {
    const RtlControlFlowGraph cfg = build_cfg(/*volatile_mem=*/true, /*clobber_mem_in_src=*/false);
    const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(cfg);
    ASSERT_EQ(lifted.rpo_blocks.size(), 6u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[1].successors, (std::vector<size_t>{5})) << lifted.FormatSummary();
  }
  // Negative 2: intervening store in B1 clobbers MEM before the jump.
  {
    const RtlControlFlowGraph cfg = build_cfg(/*volatile_mem=*/false, /*clobber_mem_in_src=*/true);
    const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(cfg);
    ASSERT_EQ(lifted.rpo_blocks.size(), 6u) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[1].successors, (std::vector<size_t>{5})) << lifted.FormatSummary();
  }
  // Negative 3: unlabeled entry block B0 (`preds[0].empty()`) falling through
  // to labeled B1 must NOT be misclassified as an orphaned candidate block or
  // coalesced with B1 when a back-edge SEQUENCE jumps to B1.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(4);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].has_label = false;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 10 t2) (const_int 42))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].successors = {3, 2};
    cfg.rpo_blocks[1].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L1) (pc)))) (insn (set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) "
        "(const_int -1))))])");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].successors = {1};
    cfg.rpo_blocks[2].has_trailing_barrier = true;
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 10 t2) (const_int 42))");
    cfg.rpo_blocks[2].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (label_ref L0))) "
        "(insn (set (reg:SI 8 t0) (const_int 1)))])");
    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 10 t2))");
    cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    const RtlControlFlowGraph lifted = InvertRelaxDelaySlots(cfg);
    ASSERT_EQ(lifted.rpo_blocks.size(), 4u) << lifted.FormatSummary();
    EXPECT_FALSE(lifted.rpo_blocks[0].has_label) << lifted.FormatSummary();
    EXPECT_EQ(lifted.rpo_blocks[2].successors, (std::vector<size_t>{1})) << lifted.FormatSummary();
  }
}

TEST(InvertRelaxDelaySlotsTest,
     RestoresRedundantSkippedStackLoadSuffixAndOwnThreadFpReloadPositiveAndNegative) {
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // 1. `RestoreRedundantSkippedTargetSuffix` (`reorg.c:2053, 3349-3370, 3903-3915`):
  //    when `B0` loads `[sp+100]` into `$11 t3` and jumps over unlabeled `B1`
  //    to `B2` while `B1` ends with the redundant load `(set (reg:SI 11 t3)
  //    (mem:SI (+ sp 100)))`, moves that suffix back to head of `B2` (positive).
  //    When `B1` loads a different offset `[sp+104]` (negative), `B2` is untouched.
  auto make_suffix_cfg = [](int64_t tail_off) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 100))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int 1)))");
    cfg.rpo_blocks[1].AddPatternOnly(absl::StrCat(
        "(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int ", tail_off, "))))"));
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0, 1};
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 5 a1) (reg:SI 11 t3)))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };
  {
    const RtlControlFlowGraph pos = InvertRelaxDelaySlots(make_suffix_cfg(100), o1_prof);
    ASSERT_EQ(pos.rpo_blocks.size(), 3u) << pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[2].instructions[0], "(const_int 100)"))
        << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[1].instructions.size(), 1u) << pos.FormatSummary();

    const RtlControlFlowGraph neg = InvertRelaxDelaySlots(make_suffix_cfg(104), o1_prof);
    ASSERT_EQ(neg.rpo_blocks.size(), 3u) << neg.FormatSummary();
    EXPECT_FALSE(absl::StrContains(neg.rpo_blocks[2].instructions[0], "(const_int 104)"))
        << neg.FormatSummary();
  }

  // 1b. `RestoreRedundantSkippedTargetSuffix` leading-`NOTE` + multi-word
  //     `DFmode` span check: inserts restored load AFTER a leading `NOTE` in
  //     `tgt_blk` keeping `rtl_insns` aligned (positive), and stops before an
  //     earlier `SFmode` `$f7` load overlapped by a later `DFmode` `$f6/$f7`
  //     load in the same suffix (negative).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 39 $f7) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 100))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:DF 38 $f6) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 96))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int 1)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SF 39 $f7) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 100))))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:DF 38 $f6) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 96))))");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0, 1};
    cfg.rpo_blocks[2].AddPatternOnly("(note NOTE_INSN_LOOP_CONT)");
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 38 $f6)))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:DF 32 $f0))");
    cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const RtlControlFlowGraph res = InvertRelaxDelaySlots(cfg, o1_prof);
    ASSERT_EQ(res.rpo_blocks.size(), 3u) << res.FormatSummary();
    ASSERT_GE(res.rpo_blocks[2].instructions.size(), 5u) << res.FormatSummary();
    EXPECT_EQ(res.rpo_blocks[2].rtl_insns.size(), res.rpo_blocks[2].instructions.size());
    EXPECT_TRUE(absl::StrContains(res.rpo_blocks[2].instructions[0], "NOTE_INSN_LOOP_CONT"))
        << res.FormatSummary();
    EXPECT_TRUE(absl::StrContains(res.rpo_blocks[2].instructions[1], "(reg:DF 38 $f6)"))
        << res.FormatSummary();
    // Overlapped `(reg:SF 39 $f7)` load must NOT be moved alongside `(reg:DF 38 $f6)`.
    EXPECT_EQ(res.rpo_blocks[1].instructions.size(), 2u) << res.FormatSummary();
    EXPECT_TRUE(absl::StrContains(res.rpo_blocks[1].instructions[1], "(reg:SF 39 $f7)"))
        << res.FormatSummary();
  }

  // 2. `RestoreDeletedOwnThreadRedundantFpReloadAtTarget` (`reorg.c:3901-3915`
  //    + `reload1.c:3445-3508`): restores a deleted cross-bank GPR->FPR reload
  //    `(set (reg:SF 38 $f6) (reg:SF 16 s0))` at single-pred `target_b` (positive),
  //    but refuses when `target_b` has `>= 2` predecessors (negative).
  auto make_fp_target_cfg = [](bool extra_pred_to_target) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SF 38 $f6) (reg:SF 17 s1))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 54 $f22) (plus:SF (reg:SF 54 $f22) (reg:SF 38 $f6)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SF 38 $f6) (reg:SF 16 s0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:CC_FP 67 $fcr31) (lt:CC_FP (reg:SF 52 $f20) (reg:SF 38 $f6)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:CC_FP (reg:CC_FP 67 $fcr31) "
        "(const_int 0)) (label_ref L2) (pc))) (expr_list:REG_DEAD (reg:CC_FP 67 $fcr31) (nil))) "
        "(insn (set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 1))))])");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    if (extra_pred_to_target) {
      cfg.rpo_blocks[1].successors = {2};
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg:SF 52 $f20) (plus:SF (reg:SF 52 $f20) (reg:SF 38 $f6)))");
      cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L2))");
    } else {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg/i:SF 32 $f0) (minus:SF (reg:SF 52 $f20) (reg:SF 38 $f6))) "
          "(expr_list:REG_DEAD (reg:SF 38 $f6) (nil))");
      cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SF 32 $f0))");
      cfg.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    }
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors =
        extra_pred_to_target ? std::vector<size_t>{0, 1} : std::vector<size_t>{0};
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 52 $f20) (reg:SF 38 $f6))) "
        "(expr_list:REG_DEAD (reg:SF 38 $f6) (nil))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SF 32 $f0))");
    cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };
  {
    const RtlControlFlowGraph pos = InvertRelaxDelaySlots(make_fp_target_cfg(false), o1_prof);
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[2].instructions[0],
                                  "(set (reg:SF 38 $f6) (reg:SF 16 s0))"))
        << pos.FormatSummary();
    const RtlControlFlowGraph neg = InvertRelaxDelaySlots(make_fp_target_cfg(true), o1_prof);
    EXPECT_FALSE(absl::StrContains(neg.rpo_blocks[2].instructions[0],
                                   "(set (reg:SF 38 $f6) (reg:SF 16 s0))"))
        << neg.FormatSummary();
  }
}

TEST(InvertRelaxDelaySlotsTest, RetractedSkippedTargetSpillLoadWithUseMarkerNormalizesDeadNotes) {
  // Mirrors `reorg.c:3903-3915` + `reload1.c:2362-2371, 2928-2934`:
  // when `RestoreRedundantSkippedTargetSuffix` retracts a `(use (mem:DI sp+96))`
  // + `(set (reg:SI 9 t1) (mem:SI sp+96))` pair back to the head of `target_b`,
  // `NormalizeRetractedSpillLoadDeadNotes` strips stale `(REG_DEAD t1)` on the
  // consumer in `target_b` when `[sp+96]` remains live after it, upgrades it to
  // `(REG_DEAD (mem:DI sp+96))` when `[sp+96]` dies there, and leaves
  // `(REG_DEAD t1)` untouched when no `(use (mem ...))` marker is present.
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};

  auto make_cfg = [](bool with_use_marker, bool read_slot_again_in_b2) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 80;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 104))))");
    if (with_use_marker) {
      cfg.rpo_blocks[0].AddPatternOnly("(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 96))))");
    }
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 8 t0) (reg:SI 9 t1)) (label_ref L2) (pc)))");

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 2 v0) (const_int 1))");
    if (with_use_marker) {
      cfg.rpo_blocks[1].AddPatternOnly("(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 96))))");
    }
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96))))");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0, 1};
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 9 t1))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    if (read_slot_again_in_b2) {
      cfg.rpo_blocks[2].AddPatternOnly(
          "(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 100))))");
      cfg.rpo_blocks[2].AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1)))");
    }
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };

  // Positive 1 (live slot): `(use (mem:DI sp+96))` + `lw t1, 96(sp)` retract to
  // `B2[0..1]`, and stale `(REG_DEAD t1)` on `B2`'s consumer is stripped because
  // `sp+100` (inside `[96..104)`) is read later in `B2`.
  {
    const RtlControlFlowGraph live_res = InvertRelaxDelaySlots(
        make_cfg(/*with_use_marker=*/true, /*read_slot_again_in_b2=*/true), o1_prof);
    ASSERT_GE(live_res.rpo_blocks[2].instructions.size(), 3u) << live_res.FormatSummary();
    EXPECT_TRUE(absl::StrContains(live_res.rpo_blocks[2].instructions[0], "(use (mem:DI"))
        << live_res.FormatSummary();
    EXPECT_TRUE(absl::StrContains(live_res.rpo_blocks[2].instructions[1], "(set (reg:SI 9 t1)"))
        << live_res.FormatSummary();
    EXPECT_FALSE(absl::StrContains(live_res.rpo_blocks[2].instructions[2], "REG_DEAD"))
        << live_res.FormatSummary();
  }

  // Positive 2 (dying slot): without a later read of `[96..104)`, `(REG_DEAD t1)`
  // upgrades to `(REG_DEAD (mem:DI (plus:SI (reg:SI 29 sp) (const_int 96))))`.
  {
    const RtlControlFlowGraph dead_res = InvertRelaxDelaySlots(
        make_cfg(/*with_use_marker=*/true, /*read_slot_again_in_b2=*/false), o1_prof);
    ASSERT_GE(dead_res.rpo_blocks[2].instructions.size(), 3u) << dead_res.FormatSummary();
    EXPECT_TRUE(absl::StrContains(dead_res.rpo_blocks[2].instructions[2],
                                  "REG_DEAD (mem:DI (plus:SI (reg:SI 29 sp) (const_int 96)))"))
        << dead_res.FormatSummary();
    EXPECT_FALSE(absl::StrContains(dead_res.rpo_blocks[2].instructions[2], "REG_DEAD (reg:SI 9"))
        << dead_res.FormatSummary();
  }

  // Negative (no `(use (mem ...))` marker): non-spill retracted load keeps its
  // original `(REG_DEAD (reg:SI 9 t1))`.
  {
    const RtlControlFlowGraph neg = InvertRelaxDelaySlots(
        make_cfg(/*with_use_marker=*/false, /*read_slot_again_in_b2=*/false), o1_prof);
    bool found_consumer = false;
    for (const std::string& insn : neg.rpo_blocks[2].instructions) {
      if (absl::StrContains(insn, "(plus:SI (reg:SI 2 v0) (reg:SI 9 t1))")) {
        found_consumer = true;
        EXPECT_TRUE(absl::StrContains(insn, "REG_DEAD (reg:SI 9 t1)")) << neg.FormatSummary();
      }
    }
    EXPECT_TRUE(found_consumer) << neg.FormatSummary();
  }
}

TEST(InvertRelaxDelaySlotsTest,
     RetractedSpillLoadNormalizationHandlesDiSubregOverwriteDedupAndSequenceSlot) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};

  // 1. Multi-word `DImode` load + `SUBREG` overwrite stops the forward scan
  //    (negative): `(set (subreg:SI (reg:DI 8 t0) 1) (reg:SI 4 a0))` overwrites
  //    word 1 of `8:9`, so a later `(REG_DEAD (reg:DI 8 t0))` is NOT upgraded.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 80;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 96))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 96))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 2 v0) (const_int 1))");
    cfg.rpo_blocks[1].AddPatternOnly("(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 96))))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 96))))");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0, 1};
    cfg.rpo_blocks[2].AddPatternOnly("(set (subreg:SI (reg:DI 8 t0) 1) (reg:SI 4 a0))");
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg/i:DI 2 v0) (reg:DI 8 t0)) (expr_list:REG_DEAD (reg:DI 8 t0) (nil))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:DI 2 v0))");
    cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const RtlControlFlowGraph res = InvertRelaxDelaySlots(cfg, o1_prof);
    bool found_ret_copy = false;
    for (const std::string& insn : res.rpo_blocks[2].instructions) {
      if (absl::StrContains(insn, "(set (reg/i:DI 2 v0) (reg:DI 8 t0))")) {
        found_ret_copy = true;
        EXPECT_TRUE(absl::StrContains(insn, "REG_DEAD (reg:DI 8 t0)")) << res.FormatSummary();
        EXPECT_FALSE(absl::StrContains(insn, "REG_DEAD (mem:DI")) << res.FormatSummary();
      }
    }
    EXPECT_TRUE(found_ret_copy) << res.FormatSummary();
  }

  // 2. Duplicate `REG_DEAD (mem ...)` deduplication + `SEQUENCE` delay slot
  //    (`children[1]`): when the consumer already carries `(REG_DEAD (mem:DI sp+96))`
  //    alongside `(REG_DEAD (reg:SI 9 t1))`, `(REG_DEAD t1)` is erased without
  //    duplicating `(mem:DI sp+96)`; and when the consumer sits in `children[1]`
  //    of `(sequence [(jump_insn ...) (insn ...)])`, `children[1]` is normalized.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 80;
    cfg.rpo_blocks.resize(4);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 96))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 2 v0) (const_int 1))");
    cfg.rpo_blocks[1].AddPatternOnly("(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 96))))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96))))");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0, 1};
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[2].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (label_ref L3))) "
        "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 9 t1))) "
        "(expr_list:REG_DEAD (mem:DI (plus:SI (reg:SI 29 sp) (const_int 96))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))))])");
    cfg.rpo_blocks[2].has_trailing_barrier = true;

    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors = {2};
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const RtlControlFlowGraph res = InvertRelaxDelaySlots(cfg, o1_prof);
    const std::string& seq_insn = res.rpo_blocks[2].instructions.back();
    EXPECT_FALSE(absl::StrContains(seq_insn, "REG_DEAD (reg:SI 9 t1)")) << res.FormatSummary();
    const std::string mem_dead = "REG_DEAD (mem:DI (plus:SI (reg:SI 29 sp) (const_int 96)))";
    const size_t first_pos = seq_insn.find(mem_dead);
    ASSERT_NE(first_pos, std::string::npos) << res.FormatSummary();
    EXPECT_EQ(seq_insn.find(mem_dead, first_pos + 1), std::string::npos) << res.FormatSummary();
  }
}

TEST(InvertRelaxDelaySlotsTest,
     BareCondJumpInversionSuppressedWhenFallthroughMoveConsumedPredRegDead) {
  // Mirrors `jump.c:427-463` (`remove_death` backward scan stopping at
  // `CODE_LABEL`) + `reorg.c:3788-3819`: when unlabeled `fallthrough_b` (`B1`)
  // has a reg-to-reg move `(set (reg:DF 56 $f24) (reg:DF 32 $f0))` and `B0` has
  // a provably dying non-reload read of `$f24` missing `(REG_DEAD $f24)`
  // (positive), `B1` must have been unlabeled during `jump2`, so
  // `RestoreBareInvertedCondJumpAroundUncondJump` must NOT insert a trampoline
  // or label `B1`. When `B0` retains `(REG_DEAD $f24)` (negative 1) or `B1`
  // has no move setting `$f24` (negative 2), inversion still fires.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto make_cfg = [](bool pred_has_f24_dead, bool ft_has_mov_f24) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(3);

    // B0: add.d $f12, $f0, $f24 ; sqrt.d $f24, $f12 ; c.eq.d $f24, $f24 ; bc1t L2
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly(
        pred_has_f24_dead
            ? "(set (reg:DF 44 $f12) (plus:DF (reg:DF 32 $f0) (reg:DF 56 $f24))) "
              "(expr_list:REG_DEAD (reg:DF 32 $f0) (expr_list:REG_DEAD (reg:DF 56 $f24) (nil)))"
            : "(set (reg:DF 44 $f12) (plus:DF (reg:DF 32 $f0) (reg:DF 56 $f24))) "
              "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DF 56 $f24) (sqrt:DF (reg:DF 44 $f12)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:CC_FP 67 $fcr31) (eq:CC_FP (reg:DF 56 $f24) (reg:DF 56 $f24)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (ne:CC_FP (reg:CC_FP 67 $fcr31) (const_int 0)) "
        "(label_ref L2) (pc))) (expr_list:REG_DEAD (reg:CC_FP 67 $fcr31) (nil))");

    // B1 (unlabeled): jal sqrt ; [mov.d $f24, $f0]
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = false;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[1].AddPatternOnly(
        "(parallel[ (set (reg:DF 32 $f0) (call (mem:SI (symbol_ref:SI (\"sqrt\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    if (ft_has_mov_f24) {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg:DF 56 $f24) (reg:DF 32 $f0)) (expr_list:REG_DEAD (reg:DF 32 $f0) (nil))");
    }

    // B2 (L2): starts with length-2 `l.d` (ineligible for delay slot) + a
    // `SEQUENCE` return so `cfg_has_any_sequence == true`.
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0, 1};
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:DF 46 $f14) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:DF 32 $f0))");
    cfg.rpo_blocks[2].AddPatternOnly(
        "(sequence[ (jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
        "(insn (set (reg:DF 32 $f0) (plus:DF (reg:DF 56 $f24) (reg:DF 46 $f14)))) ] )");
    return cfg;
  };

  // Positive: missing `(REG_DEAD $f24)` in B0 + `mov.d $f24, $f0` in B1
  // suppresses trampoline synthesis and leaves B1 unlabeled.
  {
    const RtlControlFlowGraph pos = InvertRelaxDelaySlots(
        make_cfg(/*pred_has_f24_dead=*/false, /*ft_has_mov_f24=*/true), o2_prof);
    ASSERT_EQ(pos.rpo_blocks.size(), 3u) << pos.FormatSummary();
    EXPECT_FALSE(pos.rpo_blocks[1].has_label) << pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[0].instructions.back(), "(ne:CC_FP"))
        << pos.FormatSummary();
  }

  // Negative 1: B0 still carries `(REG_DEAD $f24)`, so B1's move could NOT have
  // scanned across an unlabeled boundary -> inversion still fires.
  {
    const RtlControlFlowGraph neg_dead = InvertRelaxDelaySlots(
        make_cfg(/*pred_has_f24_dead=*/true, /*ft_has_mov_f24=*/true), o2_prof);
    ASSERT_EQ(neg_dead.rpo_blocks.size(), 4u) << neg_dead.FormatSummary();
    EXPECT_TRUE(absl::StrContains(neg_dead.rpo_blocks[0].instructions.back(), "(eq:CC_FP"))
        << neg_dead.FormatSummary();
  }

  // Negative 2: B1 has no move writing `$f24` -> inversion still fires.
  {
    const RtlControlFlowGraph neg_no_mv = InvertRelaxDelaySlots(
        make_cfg(/*pred_has_f24_dead=*/false, /*ft_has_mov_f24=*/false), o2_prof);
    ASSERT_EQ(neg_no_mv.rpo_blocks.size(), 4u) << neg_no_mv.FormatSummary();
    EXPECT_TRUE(absl::StrContains(neg_no_mv.rpo_blocks[0].instructions.back(), "(eq:CC_FP"))
        << neg_no_mv.FormatSummary();
  }

  // Negative 3 (`jump.c:455`, `rtlanal.c:1229-1249`): `B1` has a `DFmode` move
  // setting `$f24` (`56`), while `B0` only has a dying `SFmode` read of `$f25`
  // (`57`, upper word `dreg + 1` != base `dreg = 56`). `find_regno_note(...,
  // REG_DEAD, 56)` never matches `(REG_DEAD (reg:SF 57 $f25))`, so inversion
  // MUST still fire and MUST NOT falsely suppress.
  {
    RtlControlFlowGraph cfg = make_cfg(/*pred_has_f24_dead=*/false, /*ft_has_mov_f24=*/true);
    cfg.rpo_blocks[0].instructions[0] =
        "(set (reg:SF 44 $f12) (plus:SF (reg:SF 32 $f0) (reg:SF 57 $f25))) "
        "(expr_list:REG_DEAD (reg:SF 32 $f0) (expr_list:REG_DEAD (reg:SF 57 $f25) (nil)))";
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const RtlControlFlowGraph neg_hi_word = InvertRelaxDelaySlots(cfg, o2_prof);
    ASSERT_EQ(neg_hi_word.rpo_blocks.size(), 4u) << neg_hi_word.FormatSummary();
    EXPECT_TRUE(absl::StrContains(neg_hi_word.rpo_blocks[0].instructions.back(), "(eq:CC_FP"))
        << neg_hi_word.FormatSummary();
  }

  // Negative 4: `B0` defines `$f24` via a reload load carrying an address
  // `REG_DEAD` note or via an output-reloaded spill-reg ALU def stored to a
  // stack spill slot (both reload defs never get `REG_DEAD` on consumers) ->
  // inversion MUST still fire.
  {
    RtlControlFlowGraph cfg_addr_dead =
        make_cfg(/*pred_has_f24_dead=*/false, /*ft_has_mov_f24=*/true);
    cfg_addr_dead.rpo_blocks[0].instructions.insert(
        cfg_addr_dead.rpo_blocks[0].instructions.begin(),
        "(set (reg:DF 56 $f24) (mem:DF (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    cfg_addr_dead.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const RtlControlFlowGraph res_addr = InvertRelaxDelaySlots(cfg_addr_dead, o2_prof);
    ASSERT_EQ(res_addr.rpo_blocks.size(), 4u) << res_addr.FormatSummary();
    EXPECT_TRUE(absl::StrContains(res_addr.rpo_blocks[0].instructions.back(), "(eq:CC_FP"))
        << res_addr.FormatSummary();

    RtlControlFlowGraph cfg_out_reload =
        make_cfg(/*pred_has_f24_dead=*/false, /*ft_has_mov_f24=*/true);
    cfg_out_reload.rpo_blocks[0].instructions[0] =
        "(set (reg:DF 56 $f24) (plus:DF (reg:DF 32 $f0) (reg:DF 46 $f14)))";
    cfg_out_reload.rpo_blocks[0].instructions.insert(
        cfg_out_reload.rpo_blocks[0].instructions.begin() + 1,
        "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:DF 56 $f24))");
    cfg_out_reload.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const RtlControlFlowGraph res_out = InvertRelaxDelaySlots(cfg_out_reload, o2_prof);
    ASSERT_EQ(res_out.rpo_blocks.size(), 4u) << res_out.FormatSummary();
    EXPECT_TRUE(absl::StrContains(res_out.rpo_blocks[0].instructions.back(), "(eq:CC_FP"))
        << res_out.FormatSummary();

    // `$30 ($fp)` counts as a stack spill slot ONLY when `frame_pointer_needed`
    // is true (`reload1.c:1513-1519`, `config/mips/mips.h:1296, 1734-1737`):
    // when `!frame_pointer_needed`, `$30` is an allocatable GPR, so storing
    // `$f24` via `$30` without `REG_DEAD` still suppresses inversion.
    RtlControlFlowGraph cfg_fp_slot =
        make_cfg(/*pred_has_f24_dead=*/false, /*ft_has_mov_f24=*/true);
    cfg_fp_slot.rpo_blocks[0].instructions[0] =
        "(set (reg:DF 56 $f24) (plus:DF (reg:DF 32 $f0) (reg:DF 46 $f14)))";
    cfg_fp_slot.rpo_blocks[0].instructions.insert(
        cfg_fp_slot.rpo_blocks[0].instructions.begin() + 1,
        "(set (mem:DF (plus:SI (reg:SI 30 $fp) (const_int 40))) (reg:DF 56 $f24))");
    cfg_fp_slot.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    cfg_fp_slot.sideband.frame_pointer_needed = false;
    const RtlControlFlowGraph res_alloc_r30 = InvertRelaxDelaySlots(cfg_fp_slot, o2_prof);
    ASSERT_EQ(res_alloc_r30.rpo_blocks.size(), 3u) << res_alloc_r30.FormatSummary();
    EXPECT_TRUE(absl::StrContains(res_alloc_r30.rpo_blocks[0].instructions.back(), "(ne:CC_FP"))
        << res_alloc_r30.FormatSummary();

    cfg_fp_slot.sideband.frame_pointer_needed = true;
    const RtlControlFlowGraph res_fixed_fp = InvertRelaxDelaySlots(cfg_fp_slot, o2_prof);
    ASSERT_EQ(res_fixed_fp.rpo_blocks.size(), 4u) << res_fixed_fp.FormatSummary();
    EXPECT_TRUE(absl::StrContains(res_fixed_fp.rpo_blocks[0].instructions.back(), "(eq:CC_FP"))
        << res_fixed_fp.FormatSummary();
  }
}

TEST(InvertRelaxDelaySlotsTest,
     BranchAroundUncondJumpHandlesUseOnlyFallthroughBridgePositiveAndNegative) {
  // Mirrors `reorg.c:3994-4035` + `emit-rtl.c:1854-1871` (`next_active_insn`
  // skips `USE`/`CLOBBER` insns ahead of a deleted bare `j target_b`):
  // - Positive: an unlabeled single-pred `USE`-only fallthrough bridge block
  //   `B1` ahead of labeled `B2` appends `(set (pc) (label_ref L...))` in-place
  //   inside `B1` (keeping `(use ...)` live before the restored jump) while
  //   inverting `B0`'s conditional branch to target `B2`.
  // - Negative 1: when `B1` is labeled (`has_label == true`), `kUseOnly` bridge
  //   handling does not apply and `B0` stays uninverted.
  // - Negative 2: when `B1` contains an active non-`USE` instruction whose
  //   output clobbers the slot def, `B0` does not treat `B1` as a `kUseOnly`
  //   bridge.
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto make_use_bridge_cfg = [](bool b1_has_label, bool b1_has_real_set) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(4);
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (and:SI (reg:SI 4 a0) (const_int 1)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 10 t2) (const_int 24))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 8 t0) (const_int 0)) "
        "(label_ref L1) (pc)))) "
        "(insn/s (set (reg:SI 9 t1) (ashift:SI (reg:SI 10 t2) (const_int 3))))])");
    cfg.rpo_blocks[0].successors = {3, 1};

    cfg.rpo_blocks[1].has_label = b1_has_label;
    cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
    if (b1_has_real_set) {
      cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 9 t1) (const_int 99))");
    }
    cfg.rpo_blocks[1].successors = {2};

    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 9 t1) (const_int 1)))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (mem:SI (reg:SI 5 a1)))");
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };

  // Positive: unlabeled `USE`-only bridge `B1` receives `j B3` in-place while
  // keeping `(use (reg/i:SI 2 v0))` ahead of it, and `B0` inverts to `eq:SI`.
  {
    const RtlControlFlowGraph pos = InvertRelaxDelaySlots(
        make_use_bridge_cfg(/*b1_has_label=*/false, /*b1_has_real_set=*/false), o2_mips2);
    ASSERT_EQ(pos.rpo_blocks.size(), 4u) << pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[0].instructions.back(), "(eq:SI"))
        << pos.FormatSummary();
    EXPECT_FALSE(absl::StrContains(pos.rpo_blocks[0].instructions.back(), "insn/s"))
        << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[0].successors, std::vector<size_t>({2, 1}));
    ASSERT_EQ(pos.rpo_blocks[1].instructions.size(), 2u) << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[1].instructions[0], "(use (reg/i:SI 2 v0))");
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[1].instructions[1], "(set (pc) (label_ref"))
        << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[1].successors, std::vector<size_t>({3}));
  }

  // Negative 1: labeled `B1` is NOT a `kUseOnly` fallthrough bridge.
  {
    const RtlControlFlowGraph neg_lbl = InvertRelaxDelaySlots(
        make_use_bridge_cfg(/*b1_has_label=*/true, /*b1_has_real_set=*/false), o2_mips2);
    ASSERT_EQ(neg_lbl.rpo_blocks.size(), 4u) << neg_lbl.FormatSummary();
    EXPECT_TRUE(absl::StrContains(neg_lbl.rpo_blocks[0].instructions.back(), "(ne:SI"))
        << neg_lbl.FormatSummary();
    EXPECT_EQ(neg_lbl.rpo_blocks[1].instructions.size(), 1u) << neg_lbl.FormatSummary();
  }

  // Negative 2: `B1` containing a real `(set (reg:SI 9 t1) ...)` is NOT a
  // `kUseOnly` bridge (inserts a separate trampoline block `B1` rather than
  // appending `j` in-place into the `(use ...)` block).
  {
    const RtlControlFlowGraph neg_real = InvertRelaxDelaySlots(
        make_use_bridge_cfg(/*b1_has_label=*/false, /*b1_has_real_set=*/true), o2_mips2);
    ASSERT_EQ(neg_real.rpo_blocks.size(), 5u) << neg_real.FormatSummary();
    EXPECT_EQ(neg_real.rpo_blocks[2].instructions.size(), 2u) << neg_real.FormatSummary();
    EXPECT_EQ(neg_real.rpo_blocks[2].instructions[0], "(use (reg/i:SI 2 v0))");
    EXPECT_EQ(neg_real.rpo_blocks[2].instructions[1], "(set (reg:SI 9 t1) (const_int 99))");
  }
}

TEST(InvertRelaxDelaySlotsTest, LeadingLoopNoteIgnoredWhenCountingSingleInsnFallthroughBlock) {
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto make_cfg = [](bool add_second_real_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].AddPatternOnly(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L1) (pc)))) (insn/s (set (reg:SI 2 v0) (const_int 1)))])");
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[1].AddPatternOnly("(note NOTE_INSN_LOOP_END)");
    if (add_second_real_insn) {
      cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 8 t0) (const_int 3))");
    }
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 2 v0) (const_int 2))");
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };

  // Positive: `B1` has leading `(note NOTE_INSN_LOOP_END)` plus 1 real insn
  // (`CountNonNoteInsns == 1`), so Subcase 1b wraps the real insn into a
  // jump-to-next `SEQUENCE` while keeping `(note NOTE_INSN_LOOP_END)` at index 0.
  {
    const RtlControlFlowGraph pos =
        InvertRelaxDelaySlots(make_cfg(/*add_second_real_insn=*/false), o2_mips2);
    ASSERT_EQ(pos.rpo_blocks.size(), 3u) << pos.FormatSummary();
    ASSERT_EQ(pos.rpo_blocks[1].instructions.size(), 2u) << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[1].instructions[0], "(note NOTE_INSN_LOOP_END)")
        << pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[1].instructions[1], "(sequence ["))
        << pos.FormatSummary();
  }

  // Negative: adding a second real insn makes `CountNonNoteInsns == 2`, so
  // `B1` is NOT wrapped into a single-insn fallthrough `SEQUENCE`.
  {
    const RtlControlFlowGraph neg =
        InvertRelaxDelaySlots(make_cfg(/*add_second_real_insn=*/true), o2_mips2);
    ASSERT_EQ(neg.rpo_blocks.size(), 3u) << neg.FormatSummary();
    EXPECT_EQ(neg.rpo_blocks[1].instructions[0], "(note NOTE_INSN_LOOP_END)")
        << neg.FormatSummary();
    EXPECT_FALSE(absl::StrContains(neg.rpo_blocks[1].instructions.back(), "(sequence ["))
        << neg.FormatSummary();
  }
}

TEST(InvertRelaxDelaySlotsTest,
     FallthroughMoveConsumedPredRegDeadMultiBlockRunPositiveAndNegative) {
  // Mirrors `jump.c:453-458` + `reorg.c:3788-3819`: a plain reg-to-reg move
  // `(set (reg:SI 16 s0) (reg:SI 5 a1))` in a later unlabeled block `B3` in the
  // fallthrough run consumes `(REG_DEAD (reg:SI 16 s0))` from a predecessor
  // block `B0` in the `CODE_LABEL`-free predecessor run (`B0..B1`) when `$s0`
  // is dead at `B0` exit (`dead_at_pb_exit`). That proves `B2` (fallthrough of
  // `B1`) had no `CODE_LABEL` during `jump2`, preventing false inversion of
  // `B1`. Breaking the run with a `CODE_LABEL` on `B3` OR keeping `$s0` live
  // out of `B0` removes the proof and allows inversion.
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  auto make_cfg = [](bool label_on_b3, bool keep_s0_live_out_of_b0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(5);

    // B0: defines `$s0`, consumes `$s0` WITHOUT `REG_DEAD` (stripped by B3's
    // move), and conditionally branches to B4 or falls through to B1.
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 6 a2)) (reg:SI 16 s0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L4) (pc)))");
    cfg.rpo_blocks[0].successors = {4, 1};

    // B1 (unlabeled, same CODE_LABEL-free pred run as B0): bare conditional
    // jump to labeled B4 whose fallthrough B2 starts with a call (cannot fill
    // B1's branch delay slot) so `full_stage_witness` holds.
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = false;
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 5 a1) (const_int 0)) (label_ref L4) (pc)))");
    cfg.rpo_blocks[1].successors = {4, 2};

    // B2 (unlabeled fallthrough of B1): starts with a call (unusable as delay
    // slot) and falls through to B3. In `keep_s0_live_out_of_b0`, reads
    // callee-saved `$s0` after the call so `$s0` is live out of B0.
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = false;
    cfg.rpo_blocks[2].AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    if (keep_s0_live_out_of_b0) {
      cfg.rpo_blocks[2].AddPatternOnly("(set (mem:SI (reg:SI 6 a2)) (reg:SI 16 s0))");
    }
    cfg.rpo_blocks[2].successors = {3};

    // B3 (immediately after B2; unlabeled in positive, labeled in negative 1):
    // contains the plain reg-to-reg move `(set (reg:SI 16 s0) (reg:SI 5 a1))`.
    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = label_on_b3;
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 5 a1))");
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 16 s0))");
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    // B4 (labeled target of B0 and B1): starts with length-2 `l.d` (ineligible
    // for delay slot under `-mips1`) + filled return `SEQUENCE` so
    // `cfg_has_any_sequence == true` and `B4` cannot supply a delay slot.
    cfg.rpo_blocks[4].id = 4;
    cfg.rpo_blocks[4].has_label = true;
    cfg.rpo_blocks[4].AddPatternOnly(
        "(set (reg:DF 46 $f14) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))))");
    cfg.rpo_blocks[4].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[4].AddPatternOnly(
        "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
        "(insn (set (reg/i:SI 2 v0) (const_int 0)))])");
    for (auto& blk : cfg.rpo_blocks) {
      blk.SyncRtlInsnsFromInstructions();
    }
    return cfg;
  };

  // Positive: multi-block unlabeled runs `B0..B1` and `B2..B3` prove `B2` was
  // unlabeled during `jump2`, so `B1` is NOT inverted (stays `(ne:SI ...)`).
  {
    const RtlControlFlowGraph pos = InvertRelaxDelaySlots(
        make_cfg(/*label_on_b3=*/false, /*keep_s0_live_out_of_b0=*/false), o2_mips1);
    ASSERT_GE(pos.rpo_blocks.size(), 2u) << pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[1].instructions.back(), "(ne:SI"))
        << pos.FormatSummary();
  }

  // Negative 1: `B3.has_label = true` breaks the `CODE_LABEL`-free run so
  // `B3`'s move cannot reach `B0`; `B1` IS inverted to `(eq:SI ...)`.
  {
    const RtlControlFlowGraph neg_lbl = InvertRelaxDelaySlots(
        make_cfg(/*label_on_b3=*/true, /*keep_s0_live_out_of_b0=*/false), o2_mips1);
    ASSERT_GE(neg_lbl.rpo_blocks.size(), 2u) << neg_lbl.FormatSummary();
    EXPECT_TRUE(absl::StrContains(neg_lbl.rpo_blocks[1].instructions.back(), "(eq:SI"))
        << neg_lbl.FormatSummary();
  }

  // Negative 2: `$s0` live out of `B0` (read in `B2`) fails `dead_at_pb_exit`,
  // so `B0` was never missing `REG_DEAD` and `B1` IS inverted to `(eq:SI ...)`.
  {
    const RtlControlFlowGraph neg_live = InvertRelaxDelaySlots(
        make_cfg(/*label_on_b3=*/false, /*keep_s0_live_out_of_b0=*/true), o2_mips1);
    ASSERT_GE(neg_live.rpo_blocks.size(), 2u) << neg_live.FormatSummary();
    EXPECT_TRUE(absl::StrContains(neg_live.rpo_blocks[1].instructions.back(), "(eq:SI"))
        << neg_live.FormatSummary();
  }
}

INSTANTIATE_TEST_SUITE_P(SharedRoundTripSuite, RelaxDelaySlotsCorpusTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

}  // namespace
}  // namespace rom_nom_nom::lifter
