#include "lifter/post_reload_noop_moves.h"

#include <string>
#include <utility>
#include <vector>

#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gtest/gtest.h"

namespace rom_nom_nom::lifter {
namespace {

using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;
using ::rom_nom_nom::gcc_harness::SubfunctionBoundarySnapshot;
using ::rom_nom_nom::gcc_harness::SubfunctionId;

RtlControlFlowGraph BuildLoopArgPreferencePostPassCfg() {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kJump2;
  cfg.sideband.is_leaf_function = true;
  cfg.sideband.basic_block_live_at_start = {
      {0, {4, 29, 31}}, {1, {3, 4, 29, 31}}, {2, {3, 4, 29, 31}}};
  cfg.rpo_blocks.resize(3);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (const_int 0))");
  cfg.rpo_blocks[0].successors = {1};

  cfg.rpo_blocks[1].id = 1;
  cfg.rpo_blocks[1].has_label = true;
  cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 1)))");
  cfg.rpo_blocks[1].AddPatternOnly(
      "(set (pc) (if_then_else (ne:SI (reg:SI 3 v1) (reg:SI 4 a0)) (label_ref L0) (pc)))");
  cfg.rpo_blocks[1].predecessors = {0, 1};
  cfg.rpo_blocks[1].successors = {1, 2};

  cfg.rpo_blocks[2].id = 2;
  cfg.rpo_blocks[2].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 3 v1))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))");
  cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
  cfg.rpo_blocks[2].predecessors = {1};
  return cfg;
}

TEST(PostReloadNoopMovesTest, SeparatesO2AndO1Jump2StageRestorationAndMatchesForwardPass) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-Wa,-g"}, {}};
  const CompilationProfile o1_prof{1, {"-O1", "-mips2", "-Wa,-g"}, {}};
  const std::string expected_arg_noop_move =
      "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))";

  // 1. Under `-O2` (`RunsSched2() == true`), `B0` has a trailing active `(set $3 0)` instruction,
  //    so the leading `(set $4 $4)` self-move is non-block-end: `RestoreJump2DeletedNoopMoves` must
  //    leave `B0` untouched (Stage 3 `RestoreSched2DeletedNoopMoves` owns non-block-end `-O2`).
  RtlControlFlowGraph o2_cfg = BuildLoopArgPreferencePostPassCfg();
  RestoreJump2DeletedNoopMoves(&o2_cfg, o2_prof);
  EXPECT_EQ(o2_cfg.rpo_blocks[0].instructions.size(), 1u);

  // 2. Under `-O1` (`RunsSched2() == false`), `sched2` never ran, so `RestoreJump2DeletedNoopMoves`
  //    must restore `(set $4 $4)` directly at the `jump2` boundary (idempotently), and GCC `jump2`
  //    deletes it.
  RtlControlFlowGraph o1_cfg = BuildLoopArgPreferencePostPassCfg();
  RestoreJump2DeletedNoopMoves(&o1_cfg, o1_prof);
  ASSERT_EQ(o1_cfg.rpo_blocks[0].instructions.size(), 2u);
  EXPECT_EQ(o1_cfg.rpo_blocks[0].instructions[0], expected_arg_noop_move);
  RestoreJump2DeletedNoopMoves(&o1_cfg, o1_prof);
  EXPECT_EQ(o1_cfg.rpo_blocks[0].instructions.size(), 2u);

  const SubfunctionBoundarySnapshot jump2_snap = hooks.ExecuteSubfunctionBoundary(
      SubfunctionId::kDoCrossJump, o1_cfg, {}, o1_prof.optimize_level, o1_prof.c_flags,
      o1_prof.gp_symbol_sizes);
  EXPECT_EQ(jump2_snap.post_state.rpo_blocks[0].instructions.size(), 1u);
}

TEST(PostReloadNoopMovesTest, PredictsMutatedLoopArgSelfMoveCaseGAndGuardedAgainstHigherLocalReg) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  const CompilationProfile no_s1_prof{
      2, {"-O2", "-fno-schedule-insns", "-mips2", "-mcpu=r4000"}, {}};

  // 1. Positive Case G (`function.c:3629-3641` + `sched.c:2469-2480`): multi-block loop where
  //    `$4 a0` is RMW-mutated (`a0 += 4`) while the only block-local register in `B1` is
  //    `$2 v0` (lower in natural allocation order than `$4 a0`).
  RtlControlFlowGraph safe_cfg;
  safe_cfg.pass = RtlPassKind::kJump2;
  safe_cfg.sideband.is_leaf_function = true;
  safe_cfg.sideband.basic_block_live_at_start = {
      {0, {4, 5, 29, 31}}, {1, {3, 4, 5, 29, 31}}, {2, {3, 29, 31}}};
  safe_cfg.rpo_blocks.resize(3);
  safe_cfg.rpo_blocks[0].id = 0;
  safe_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (const_int 0))");
  safe_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (le:SI (reg:SI 5 a1) (const_int 0)) (label_ref L1) (pc)))");
  safe_cfg.rpo_blocks[0].successors = {2, 1};

  safe_cfg.rpo_blocks[1].id = 1;
  safe_cfg.rpo_blocks[1].has_label = true;
  safe_cfg.rpo_blocks[1].predecessors = {0, 1};
  safe_cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))");
  safe_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 4)))");
  safe_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 2 v0))) "
      "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
  safe_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int -1)))");
  safe_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (pc) (if_then_else (gt:SI (reg:SI 5 a1) (const_int 0)) (label_ref L0) (pc)))");
  safe_cfg.rpo_blocks[1].successors = {1, 2};

  safe_cfg.rpo_blocks[2].id = 2;
  safe_cfg.rpo_blocks[2].has_label = true;
  safe_cfg.rpo_blocks[2].predecessors = {0, 1};
  safe_cfg.rpo_blocks[2].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (reg:SI 3 v1)) (expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
  safe_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");

  EXPECT_EQ(PredictRestoredEntryArgSelfMoveRegs(safe_cfg, o2_prof), (std::vector<int>{4, 5}));
  EXPECT_TRUE(PredictRestoredEntryArgSelfMoveRegs(safe_cfg, no_s1_prof).empty());

  // 2. Negative `local-alloc.c:2158-2182` guard: a block-local pseudo in `B1` uses `$8 t0`
  //    (higher in natural allocation order than `$4 a0` / `$5 a1`) while `$4 a0` and `$5 a1`
  //    are live, so Case G must NOT predict entry self-moves.
  RtlControlFlowGraph guarded_cfg = safe_cfg;
  guarded_cfg.rpo_blocks[1].instructions[0] = "(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))";
  guarded_cfg.rpo_blocks[1].instructions[2] =
      "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 8 t0))) "
      "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))";
  guarded_cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();
  EXPECT_TRUE(PredictRestoredEntryArgSelfMoveRegs(guarded_cfg, o2_prof).empty());
}

TEST(PostReloadNoopMovesTest, O1CaseESingleBlockDiPairSelfMoveOmitsSelfDeadNote) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kJump2;
  cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 29, 31}}};
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 8 t0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
      "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (reg:SI 4 a0)) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  RtlControlFlowGraph restored = cfg;
  RestoreJump2DeletedNoopMoves(&restored, o1_prof);
  ASSERT_EQ(restored.rpo_blocks[0].instructions.size(), cfg.rpo_blocks[0].instructions.size() + 1);
  EXPECT_EQ(restored.rpo_blocks[0].instructions[0], "(set (reg:DI 4 a0) (reg:DI 4 a0))");

  RtlControlFlowGraph restored_twice = restored;
  RestoreJump2DeletedNoopMoves(&restored_twice, o1_prof);
  EXPECT_EQ(restored_twice.rpo_blocks[0].instructions, restored.rpo_blocks[0].instructions);
}

TEST(PostReloadNoopMovesTest, O1RestoresDeletedNoopEarlyReturnValueMovesBeforeConditionalJump) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips1", "-Wa,-O2"}};

  auto make_early_ret_cfg = [](bool other_reads_ret_hr, bool jump_reads_ret_hr) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    if (jump_reads_ret_hr) {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))");
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 2 v0) (const_int 1)))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L2) (pc)))");
      cfg.rpo_blocks[1].id = 1;
      cfg.rpo_blocks[1].successors = {2};
      cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 3 v1))");
      cfg.rpo_blocks[2].id = 2;
      cfg.rpo_blocks[2].has_label = true;
      cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
      cfg.sideband.basic_block_live_at_start = {{0, {4}}, {1, {3}}, {2, {2}}};
    } else {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SF 32 $f0) (mem:SF (reg:SI 4 a0)))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:CC_FP 67 $fcr31) (eq:CC_FP (reg:SF 32 $f0) (reg:SF 44 $f12)))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (pc) (if_then_else (eq:CC_FP (reg:CC_FP 67 $fcr31) (const_int 0)) "
          "(label_ref L2) (pc)))");
      cfg.rpo_blocks[1].id = 1;
      cfg.rpo_blocks[1].successors = {2};
      if (other_reads_ret_hr) {
        cfg.rpo_blocks[1].AddPatternOnly(
            "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 44 $f12)))");
        cfg.sideband.basic_block_live_at_start = {{0, {4, 44}}, {1, {32, 44}}, {2, {32}}};
      } else {
        cfg.rpo_blocks[1].AddPatternOnly(
            "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))");
        cfg.sideband.basic_block_live_at_start = {{0, {4, 44, 46}}, {1, {44, 46}}, {2, {32}}};
      }
      cfg.rpo_blocks[2].id = 2;
      cfg.rpo_blocks[2].has_label = true;
      cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SF 32 $f0))");
    }
    return cfg;
  };

  {
    RtlControlFlowGraph cfg =
        make_early_ret_cfg(/*other_reads_ret_hr=*/false, /*jump_reads_ret_hr=*/false);
    RestoreJump2DeletedNoopMoves(&cfg, o1_prof);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 4u) << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[2],
              "(set (reg/i:SF 32 $f0) (reg:SF 32 $f0)) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil))");
    const std::vector<std::string> once = cfg.rpo_blocks[0].instructions;
    RestoreJump2DeletedNoopMoves(&cfg, o1_prof);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions, once);
  }
  {
    RtlControlFlowGraph cfg =
        make_early_ret_cfg(/*other_reads_ret_hr=*/true, /*jump_reads_ret_hr=*/false);
    const std::vector<std::string> orig = cfg.rpo_blocks[0].instructions;
    RestoreJump2DeletedNoopMoves(&cfg, o1_prof);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions, orig);
  }
  {
    RtlControlFlowGraph cfg =
        make_early_ret_cfg(/*other_reads_ret_hr=*/false, /*jump_reads_ret_hr=*/true);
    const std::vector<std::string> orig = cfg.rpo_blocks[0].instructions;
    RestoreJump2DeletedNoopMoves(&cfg, o1_prof);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions, orig);
  }
}

TEST(PostReloadNoopMovesTest, RestoresO1ZeroExtendDiNoConflictRetvalNoopMove) {
  // Mirrors `jump.c:delete_noop_moves` + `optabs.c:2485-2526`: at `-O1`
  // (`!RunsSched2()`), `RestoreJump2DeletedNoopMoves` restores the deleted
  // `(set (reg:DI dh) (reg:DI dh)) (REG_RETVAL) (REG_EQUAL (zero_extend:DI src))`
  // after `(clobber (reg:DI dh)) (REG_LIBCALL)`, `(set (subreg dh 1) src)`,
  // `(set (subreg dh 0) (const_int 0))`, but does NOT fire for non-zero high word.
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2", "-Wa,-g"}};
  auto make_cfg = [](const std::string& hi_rhs) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))",
        "(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil)))",
        "(set (subreg:SI (reg:DI 2 v0) 0) " + hi_rhs +
            ") (expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil))",
        "(use (reg/i:DI 2 v0))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };

  {
    RtlControlFlowGraph pos = make_cfg("(const_int 0)");
    RestoreJump2DeletedNoopMoves(&pos, o1_prof);
    ASSERT_EQ(pos.rpo_blocks[0].instructions.size(), 5u) << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[0].instructions[3].find("REG_RETVAL"), std::string::npos)
        << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[0].instructions[3].find("(zero_extend:DI (reg:SI 2 v0))"),
              std::string::npos)
        << pos.FormatSummary();
  }
  {
    RtlControlFlowGraph neg = make_cfg("(const_int 1)");
    RestoreJump2DeletedNoopMoves(&neg, o1_prof);
    EXPECT_EQ(neg.rpo_blocks[0].instructions.size(), 4u) << neg.FormatSummary();
  }
}

TEST(PostReloadNoopMovesTest, O1CaseBSequentialLoopPreheaderArgCopyPositiveAndNegative) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2", "-Wa,-g"}};

  auto make_case_b_cfg = [](bool arg_live_after_loop) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}},    {1, {4, 5, 8, 29, 31}}, {2, {4, 5, 8, 29, 31}},
        {3, {4, 5, 8, 29, 31}}, {4, {2, 29, 31}},
    };
    if (arg_live_after_loop) {
      cfg.sideband.basic_block_live_at_start[4].insert(4);
    }
    cfg.rpo_blocks.resize(5);

    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (const_int 0))");
    cfg.rpo_blocks[0].successors = {1};

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0, 1};
    cfg.rpo_blocks[1].successors = {1, 2};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 1)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (lt:SI (reg:SI 8 t0) (reg:SI 5 a1)) (label_ref L0) (pc)))");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].predecessors = {1};
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 3 v1) (const_int 0))");

    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors = {2, 3};
    cfg.rpo_blocks[3].successors = {3, 4};
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 4)))");
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    cfg.rpo_blocks[3].AddPatternOnly(
        "(set (pc) (if_then_else (lt:SI (reg:SI 4 a0) (reg:SI 8 t0)) (label_ref L1) (pc)))");

    cfg.rpo_blocks[4].id = 4;
    cfg.rpo_blocks[4].predecessors = {3};
    cfg.rpo_blocks[4].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 2 v0))");
    cfg.rpo_blocks[4].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  {
    RtlControlFlowGraph cfg = make_case_b_cfg(/*arg_live_after_loop=*/false);
    RestoreJump2DeletedNoopMoves(&cfg, o1_prof);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 2u) << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[0],
              "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    ASSERT_EQ(cfg.rpo_blocks[2].instructions.size(), 2u) << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[2].instructions[0],
              "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  }
  {
    RtlControlFlowGraph cfg = make_case_b_cfg(/*arg_live_after_loop=*/true);
    RestoreJump2DeletedNoopMoves(&cfg, o1_prof);
    EXPECT_EQ(cfg.rpo_blocks[2].instructions.size(), 1u) << cfg.FormatSummary();
  }
}

TEST(PostReloadNoopMovesTest, O1CaseCMultiBlockLocalAllocArgSuggPositiveAndNegative) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2", "-Wa,-g"}};

  auto make_case_c_cfg = [](bool insert_call_before_dst_death) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.is_leaf_function = !insert_call_before_dst_death;
    cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 29, 31}}, {1, {4, 29, 31}}, {2, {29, 31}}};
    cfg.rpo_blocks.resize(3);

    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L1) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 7))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    if (insert_call_before_dst_death) {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 0)) "
          "(clobber (reg:SI 31 ra)) ] )");
    }
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_out\"))) (reg:SI 8 t0)) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0, 1};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  {
    RtlControlFlowGraph cfg = make_case_c_cfg(/*insert_call_before_dst_death=*/false);
    RestoreJump2DeletedNoopMoves(&cfg, o1_prof);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 2u) << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[0],
              "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  }
  {
    RtlControlFlowGraph cfg = make_case_c_cfg(/*insert_call_before_dst_death=*/true);
    RestoreJump2DeletedNoopMoves(&cfg, o1_prof);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions.size(), 1u) << cfg.FormatSummary();
  }
}

TEST(PostReloadNoopMovesTest, O1CaseDSingleBlockEntryCopySuggPositiveAndNegative) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2", "-Wa,-g"}};

  auto make_case_d_cfg = [](bool use_higher_early_reg) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {{0, {4, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    const std::string early = use_higher_early_reg ? "(reg:SI 8 t0)" : "(reg:SI 2 v0)";
    const std::string early_i = use_higher_early_reg ? "(reg/i:SI 8 t0)" : "(reg/i:SI 2 v0)";
    cfg.rpo_blocks[0].AddPatternOnly("(set " + early + " (plus:SI (reg:SI 4 a0) (const_int 1)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 4)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set " + early_i + " (plus:SI " + early +
                                     " (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  {
    RtlControlFlowGraph cfg = make_case_d_cfg(/*use_higher_early_reg=*/false);
    RestoreJump2DeletedNoopMoves(&cfg, o1_prof);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 5u) << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[0],
              "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  }
  {
    RtlControlFlowGraph cfg = make_case_d_cfg(/*use_higher_early_reg=*/true);
    RestoreJump2DeletedNoopMoves(&cfg, o1_prof);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions.size(), 4u) << cfg.FormatSummary();
  }
}

TEST(PostReloadNoopMovesTest, O1CaseFSingleBlockEntryFirstInsnMovstrsiPositiveAndNegative) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2", "-Wa,-g"}};

  auto make_case_f_cfg = [](bool read_arg_after_movstrsi) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
        "(clobber (reg:SI 8 t0)) (clobber (reg:SI 9 t1)) (clobber (reg:SI 10 t2)) "
        "(clobber (reg:SI 11 t3)) (use (const_int 16)) (use (const_int 4)) (use (const_int 0)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    if (read_arg_after_movstrsi) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg/i:SI 2 v0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    } else {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    }
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  {
    RtlControlFlowGraph cfg = make_case_f_cfg(/*read_arg_after_movstrsi=*/true);
    RestoreJump2DeletedNoopMoves(&cfg, o1_prof);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 4u) << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[0],
              "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  }
  {
    RtlControlFlowGraph cfg = make_case_f_cfg(/*read_arg_after_movstrsi=*/false);
    RestoreJump2DeletedNoopMoves(&cfg, o1_prof);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions.size(), 3u) << cfg.FormatSummary();
  }
}

TEST(PostReloadNoopMovesTest, O1RestoresDeletedNoopSharedReturnMovePositiveAndNegative) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2", "-Wa,-g"}};

  auto make_shared_ret_cfg = [](bool pred_already_integrated) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}}, {1, {3, 4, 29, 31}}, {2, {3, 5, 29, 31}}, {3, {2, 29, 31}}};
    cfg.rpo_blocks.resize(4);

    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (const_int 10))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))");

    const std::string ret_dst = pred_already_integrated ? "(reg/i:SI 2 v0)" : "(reg:SI 2 v0)";
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[1].AddPatternOnly("(set " + ret_dst + " (plus:SI (reg:SI 3 v1) (reg:SI 4 a0)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L2))");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0};
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[2].AddPatternOnly("(set " + ret_dst + " (plus:SI (reg:SI 3 v1) (reg:SI 5 a1)))");

    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors = {1, 2};
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  {
    RtlControlFlowGraph cfg = make_shared_ret_cfg(/*pred_already_integrated=*/false);
    RestoreJump2DeletedNoopMoves(&cfg, o1_prof);
    ASSERT_EQ(cfg.rpo_blocks[3].instructions.size(), 2u) << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[3].instructions[0],
              "(set (reg/i:SI 2 v0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
  }
  {
    RtlControlFlowGraph cfg = make_shared_ret_cfg(/*pred_already_integrated=*/true);
    RestoreJump2DeletedNoopMoves(&cfg, o1_prof);
    EXPECT_EQ(cfg.rpo_blocks[3].instructions.size(), 1u) << cfg.FormatSummary();
  }
}

}  // namespace
}  // namespace rom_nom_nom::lifter
