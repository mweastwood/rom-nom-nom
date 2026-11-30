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
  ASSERT_EQ(lifted.rpo_blocks.size(), 5u);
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

INSTANTIATE_TEST_SUITE_P(SharedRoundTripSuite, RelaxDelaySlotsCorpusTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

}  // namespace
}  // namespace rom_nom_nom::lifter
