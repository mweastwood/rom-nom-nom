#include "lifter/post_reload_noop_move_model.h"

#include <string>
#include <vector>

#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gtest/gtest.h"

namespace rom_nom_nom::lifter::post_reload_noop_model {
namespace {

TEST(PostReloadNoopMoveModelTest, SharedReturnWitnessUsesGlobalAllocModelForSiAndDf) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  // 1. Positive SI: multi-block `$3 v1` does not conflict with `$2 v0`; under
  //    H0 (direct hard-reg `$2 v0` writes), `global_alloc_model` assigns `$3`
  //    to `$2`, refuting H0 and proving a deleted shared-return self-move.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}}, {1, {3, 4, 29, 31}}, {2, {3, 5, 29, 31}}, {3, {2, 29, 31}}};
    cfg.rpo_blocks.resize(4);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (const_int 10))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 4 a0)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L2))");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0};
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 5 a1)))");
    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors = {1, 2};
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");

    EXPECT_TRUE(RequiresSharedReturnNoopMove(cfg, o2_prof, 2, RtlMachineMode::kSi));
    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PostSchedule);
    ASSERT_EQ(cfg.rpo_blocks[3].instructions.size(), 2u);
    EXPECT_EQ(cfg.rpo_blocks[3].instructions[0],
              "(set (reg/i:SI 2 v0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
  }

  // 2. Negative SI: `$3 v1` conflicts with `$2 v0` in `B0` -> `global_alloc_model`
  //    already assigns `$3` to `$3`, so H0 is NOT refuted.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}}, {1, {2, 3, 4, 29, 31}}, {2, {2, 3, 5, 29, 31}}, {3, {2, 29, 31}}};
    cfg.rpo_blocks.resize(4);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (const_int 1))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (const_int 10))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 2 v0)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L2))");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0};
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 5 a1)))");
    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors = {1, 2};
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");

    EXPECT_FALSE(RequiresSharedReturnNoopMove(cfg, o2_prof, 2, RtlMachineMode::kSi));
    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PostSchedule);
    EXPECT_EQ(cfg.rpo_blocks[3].instructions.size(), 1u);
  }

  // 3. Positive DF: multi-block `$f2` (`34`) skips free `$f0` (`32`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.rpo_blocks.resize(4);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DF 34 $f2) (mem:DF (reg:SI 4 a0)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L1) (pc)))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:DF 32 $f0) (plus:DF (reg:DF 34 $f2) (reg:DF 34 $f2)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L2))");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0};
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg:DF 32 $f0) (neg:DF (reg:DF 34 $f2)))");
    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors = {1, 2};
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:DF 32 $f0))");

    EXPECT_TRUE(RequiresSharedReturnNoopMove(cfg, o2_prof, 32, RtlMachineMode::kDf));
  }
}

TEST(PostReloadNoopMoveModelTest, EarlyReturnMoveVerifiedViaLocalAllocModel) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  auto make_cfg = [](bool live_in_other, bool jump_reads_ret) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SF 32 $f0) (mem:SF (reg:SI 4 a0)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:CC_FP 67 $fcr31) (eq:CC_FP (reg:SF 32 $f0) (reg:SF 44 $f12)))");
    if (jump_reads_ret) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (pc) (if_then_else (eq:SF (reg:SF 32 $f0) (reg:SF 44 $f12)) (label_ref L2) (pc)))");
    } else {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (pc) (if_then_else (eq:CC_FP (reg:CC_FP 67 $fcr31) (const_int 0)) "
          "(label_ref L2) (pc)))");
    }
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].successors = {2};
    if (live_in_other) {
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
    return cfg;
  };

  {
    RtlControlFlowGraph cfg = make_cfg(/*live_in_other=*/false, /*jump_reads_ret=*/false);
    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PostSchedule);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 4u);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[2],
              "(set (reg/i:SF 32 $f0) (reg:SF 32 $f0)) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil))");
  }
  {
    RtlControlFlowGraph cfg = make_cfg(/*live_in_other=*/true, /*jump_reads_ret=*/false);
    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PostSchedule);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions.size(), 3u);
  }
  {
    RtlControlFlowGraph cfg = make_cfg(/*live_in_other=*/false, /*jump_reads_ret=*/true);
    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PostSchedule);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions.size(), 3u);
  }
}

TEST(PostReloadNoopMoveModelTest, MultiBlockLocalAllocStealGuardAndGlobalLoopPreferences) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1. Multi-block `local_alloc_model` `phys_sugg` steal guard: without entry
  //    self-move, `local_alloc` assigns local `$8` to dying hard-reg `$4 a0`.
  //    With an intervening call, `calls_crossed == 1` prevents `$4` allocation.
  auto make_steal_cfg = [](bool with_call) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = !with_call;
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
    if (with_call) {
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
  EXPECT_EQ(PredictRestoredEntryArgSelfMoveRegs(make_steal_cfg(false), o2_prof),
            (std::vector<int>{4}));
  EXPECT_TRUE(PredictRestoredEntryArgSelfMoveRegs(make_steal_cfg(true), o2_prof).empty());

  // 2. Global `expand_preferences` preheader split (`global.c:781-824`) +
  //    `CONFLICTP` rejection when `a0` stays live past loop 2 + `MachineModel`
  //    multi-cycle load gating between `kSched2PostSchedule` and `kSched2PreSchedule`.
  auto make_preheader_split_cfg = [](bool multicycle_preheader, bool arg_live_after_loop) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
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
    cfg.rpo_blocks[2].AddPatternOnly(multicycle_preheader
                                         ? "(set (reg:SI 3 v1) (mem:SI (reg:SI 5 a1)))"
                                         : "(set (reg:SI 3 v1) (const_int 0))");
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
    RtlControlFlowGraph cfg = make_preheader_split_cfg(false, false);
    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PostSchedule);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 2u);
    ASSERT_EQ(cfg.rpo_blocks[2].instructions.size(), 2u);
    EXPECT_EQ(cfg.rpo_blocks[2].instructions[0],
              "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  }
  {
    // Multi-cycle load blocks `kSched2PostSchedule` but allows `kSched2PreSchedule`.
    RtlControlFlowGraph post_cfg = make_preheader_split_cfg(true, false);
    RestoreDeletedNoopMoves(&post_cfg, o2_prof, DeletionStage::kSched2PostSchedule);
    EXPECT_EQ(post_cfg.rpo_blocks[2].instructions.size(), 1u);

    RtlControlFlowGraph pre_cfg = make_preheader_split_cfg(true, false);
    RestoreDeletedNoopMoves(&pre_cfg, o2_prof, DeletionStage::kSched2PreSchedule);
    EXPECT_EQ(pre_cfg.rpo_blocks[2].instructions.size(), 2u);
  }
  {
    // `CONFLICTP(p_arg, p_iv)` blocks split when `a0` is live after loop 2.
    RtlControlFlowGraph cfg = make_preheader_split_cfg(false, true);
    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PostSchedule);
    EXPECT_EQ(cfg.rpo_blocks[2].instructions.size(), 1u);
  }
}

TEST(PostReloadNoopMoveModelTest, SingleBlockLocalAllocCasesAndSched1MutatedArgGuard) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile no_s1_prof{.optimize_level = 2,
                                      .c_flags = {"-O2", "-fno-schedule-insns", "-mips2"}};

  // 1. Single-block mutated entry arg (`local_alloc_model` verifies `p_arg -> $4`
  //    and valid return `p_early -> $2`, while rejecting non-return higher `$8`).
  auto make_sb_mut_cfg = [](bool higher_non_ret) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {{0, {4, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    const std::string r = higher_non_ret ? "(reg:SI 8 t0)" : "(reg:SI 2 v0)";
    const std::string ri = higher_non_ret ? "(reg/i:SI 8 t0)" : "(reg/i:SI 2 v0)";
    cfg.rpo_blocks[0].AddPatternOnly("(set " + r + " (plus:SI (reg:SI 4 a0) (const_int 1)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 4)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set " + ri + " (plus:SI " + r +
                                     " (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };
  EXPECT_EQ(PredictRestoredEntryArgSelfMoveRegs(make_sb_mut_cfg(false), o2_prof),
            (std::vector<int>{4}));
  EXPECT_TRUE(PredictRestoredEntryArgSelfMoveRegs(make_sb_mut_cfg(true), o2_prof).empty());

  // 2. Single-block `DImode` subword pair (`!gp64`) omits `REG_DEAD`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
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
    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PostSchedule);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 6u);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[0], "(set (reg:DI 4 a0) (reg:DI 4 a0))");

    // Negative: if the high-word death insn also reads `dst_hr` (`$4 a0`) as an
    // RMW input, `dst_hr` is not freshly born at `death_i0`, so no `DImode`
    // entry self-move is fabricated.
    RtlControlFlowGraph neg_di;
    neg_di.pass = RtlPassKind::kSched2;
    neg_di.sideband.basic_block_live_at_start = {{0, {4, 5, 29, 31}}};
    neg_di.rpo_blocks.resize(1);
    neg_di.rpo_blocks[0].id = 0;
    neg_di.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    neg_di.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    neg_di.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    RestoreDeletedNoopMoves(&neg_di, o2_prof, DeletionStage::kSched2PostSchedule);
    EXPECT_EQ(neg_di.rpo_blocks[0].instructions.size(), 3u);
  }

  // 3. Single-block first-insn `match_scratch` (`movstrsi_internal`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
        "(clobber (reg:SI 8 t0)) (clobber (reg:SI 9 t1)) (clobber (reg:SI 10 t2)) "
        "(clobber (reg:SI 11 t3)) (use (const_int 16)) (use (const_int 4)) (use (const_int 0)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    EXPECT_EQ(PredictRestoredEntryArgSelfMoveRegs(cfg, o2_prof), (std::vector<int>{4}));

    RtlControlFlowGraph neg_cfg = cfg;
    neg_cfg.rpo_blocks[0].instructions[1] = "(set (reg/i:SI 2 v0) (const_int 0))";
    neg_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    EXPECT_TRUE(PredictRestoredEntryArgSelfMoveRegs(neg_cfg, o2_prof).empty());

    // MD-only `mulsi3_internal` (`HI`/`LO`/`HILO`, non-earlyclobber) must NOT
    // trigger `GR_REGS` earlyclobber `match_scratch` entry self-move recovery.
    RtlControlFlowGraph mul_cfg;
    mul_cfg.pass = RtlPassKind::kSched2;
    mul_cfg.sideband.is_leaf_function = true;
    mul_cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 29, 31}}};
    mul_cfg.rpo_blocks.resize(1);
    mul_cfg.rpo_blocks[0].id = 0;
    mul_cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 hilo)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    mul_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    mul_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    EXPECT_TRUE(PredictRestoredEntryArgSelfMoveRegs(mul_cfg, o2_prof).empty());
  }

  // 4. `sched1` RMW-mutated multi-block arg guarded by `local_alloc_model`.
  auto make_rmw_loop = [](bool higher_local_reg) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}}, {1, {3, 4, 5, 29, 31}}, {2, {3, 29, 31}}};
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (const_int 0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (le:SI (reg:SI 5 a1) (const_int 0)) (label_ref L1) (pc)))");
    const std::string lr = higher_local_reg ? "(reg:SI 8 t0)" : "(reg:SI 2 v0)";
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0, 1};
    cfg.rpo_blocks[1].successors = {1, 2};
    cfg.rpo_blocks[1].AddPatternOnly("(set " + lr + " (mem:SI (reg:SI 4 a0)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 4)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) " + lr +
                                     ")) (expr_list:REG_DEAD " + lr + " (nil))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int -1)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (gt:SI (reg:SI 5 a1) (const_int 0)) (label_ref L0) (pc)))");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0, 1};
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (reg:SI 3 v1)) (expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };
  EXPECT_EQ(PredictRestoredEntryArgSelfMoveRegs(make_rmw_loop(false), o2_prof),
            (std::vector<int>{4, 5}));
  EXPECT_TRUE(PredictRestoredEntryArgSelfMoveRegs(make_rmw_loop(false), no_s1_prof).empty());
  EXPECT_TRUE(PredictRestoredEntryArgSelfMoveRegs(make_rmw_loop(true), o2_prof).empty());
}

TEST(PostReloadNoopMoveModelTest, PreScheduleCallReturnUsesMachineModelLatencyAndJump2StageGate) {
  const CompilationProfile r3000_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile r4000_prof{.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};

  // 1. `MachineModel` 2-cycle (`r3000`) vs 3-cycle (`r4000`) feeding load
  //    placement for post-call return self-move (`kSched2PreSchedule`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.basic_block_live_at_start = {{0, {16, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"helper\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 16 s0)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 8 t0) (nil)))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    RtlControlFlowGraph r3000_out = cfg;
    RestoreDeletedNoopMoves(&r3000_out, r3000_prof, DeletionStage::kSched2PreSchedule);
    ASSERT_EQ(r3000_out.rpo_blocks[0].instructions.size(), 5u);
    EXPECT_EQ(r3000_out.rpo_blocks[0].instructions[2],
              "(set (reg:SI 2 v0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");

    RtlControlFlowGraph r4000_out = cfg;
    RestoreDeletedNoopMoves(&r4000_out, r4000_prof, DeletionStage::kSched2PreSchedule);
    ASSERT_EQ(r4000_out.rpo_blocks[0].instructions.size(), 5u);
    EXPECT_EQ(r4000_out.rpo_blocks[0].instructions[1],
              "(set (reg:SI 2 v0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
  }

  // 2. `DeletionStage::kJump2`: under `-O1` (`!RunsSched2()`), restores
  //    non-block-end loop arg self-move; under `-O2` (`RunsSched2()`), leaves
  //    non-block-end self-moves for `kSched2PostSchedule` (`sched.c:4806-4807`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 29, 31}}, {1, {3, 4, 29, 31}}, {2, {3, 4, 29, 31}}};
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (const_int 0))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0, 1};
    cfg.rpo_blocks[1].successors = {1, 2};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 1)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 3 v1) (reg:SI 4 a0)) (label_ref L0) (pc)))");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].predecessors = {1};
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");

    RtlControlFlowGraph o2_jump2 = cfg;
    RestoreDeletedNoopMoves(&o2_jump2, r4000_prof, DeletionStage::kJump2);
    EXPECT_EQ(o2_jump2.rpo_blocks[0].instructions.size(), 1u);

    RtlControlFlowGraph o1_jump2 = cfg;
    RestoreDeletedNoopMoves(&o1_jump2, o1_prof, DeletionStage::kJump2);
    ASSERT_EQ(o1_jump2.rpo_blocks[0].instructions.size(), 2u);
    EXPECT_EQ(o1_jump2.rpo_blocks[0].instructions[0],
              "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  }
}

TEST(PostReloadNoopMoveModelTest,
     CoLiveMultiBlockStealGuardPreheaderReadAndTwoHopSharedReturnBridge) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  // 1. Multi-block `local_alloc_model` steal guard with co-live multi-block
  //    dying operand (`$3 v1 < $5 a1`), earlier single-block local web +
  //    integrated return death `(set (reg/i:SI 2 v0) (mem:SI (reg:SI 2 v0)))`,
  //    and multi-block live-out destination (`$3 v1`) written on `death_j`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}}, {1, {3, 4, 5, 29, 31}}, {2, {2, 29, 31}}};
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (reg:SI 4 a0)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 3 v1) (const_int 0)) (label_ref L1) (pc)))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {2};
    // Both multi-block `$3 v1` and entry arg `$5 a1` die here; lifting `$3 v1`
    // to a multi-block pseudo lets `local_alloc_model` see `$5 a1` stealing `$2`.
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 2 v0) (minus:SI (reg:SI 3 v1) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (mem:SI (reg:SI 2 v0)))");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0, 1};
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");

    // In `(plus 2 4)`, `local-alloc.c:1294-1299` combines `p_loc` with the first
    // dying local pseudo (`2`) before scanning `4`, so only `5` steals `2`;
    // reversing to `(plus 4 2)` makes `4` emit `phys_sugg` before combining.
    EXPECT_EQ(PredictRestoredEntryArgSelfMoveRegs(cfg, o2_prof), (std::vector<int>{5}));

    cfg.rpo_blocks[1].instructions[1] =
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 2 v0))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))";
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    EXPECT_EQ(PredictRestoredEntryArgSelfMoveRegs(cfg, o2_prof), (std::vector<int>{4, 5}));
  }

  // 2. Preheader split where the preheader block `*pre_b` itself reads `arg_hr`
  //    after the restored `(set p_iv p_arg)` copy (must use `p_iv`, avoiding
  //    false `ConflictP(a_arg, a_iv)`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}},    {1, {4, 5, 8, 29, 31}}, {2, {4, 5, 8, 29, 31}},
        {3, {4, 5, 8, 29, 31}}, {4, {2, 29, 31}},
    };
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
    // Preheader reads `$4 a0` directly to compute loop bound `$5 a1`.
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors = {2, 3};
    cfg.rpo_blocks[3].successors = {3, 4};
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 4)))");
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    cfg.rpo_blocks[3].AddPatternOnly(
        "(set (pc) (if_then_else (lt:SI (reg:SI 4 a0) (reg:SI 5 a1)) (label_ref L1) (pc)))");
    cfg.rpo_blocks[4].id = 4;
    cfg.rpo_blocks[4].predecessors = {3};
    cfg.rpo_blocks[4].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 2 v0))");
    cfg.rpo_blocks[4].AddPatternOnly("(use (reg/i:SI 2 v0))");

    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PostSchedule);
    ASSERT_EQ(cfg.rpo_blocks[2].instructions.size(), 2u);
    EXPECT_EQ(cfg.rpo_blocks[2].instructions[0],
              "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  }

  // 3. Joint multi-web `global_alloc_model` two-hop `expand_preferences` bridge
  //    (`global.c:781-824`): both `$3 v1` (`p0`, copy-pref `$6 a2`) and `$6 a2`
  //    (`p1`, higher priority) conflict with `$2 v0`; only when shared-return
  //    pseudo `p_ret` exists does `p0 -> p_ret -> p1` propagate `$6 a2` into
  //    `p1`, explaining observed `p0=$3, p1=$6` over H0's `p0=$6, p1=$3`.
  auto make_bridge_cfg = [](bool swapped_obs_regs) {
    const std::string r0 = swapped_obs_regs ? "(reg:SI 3 v1)" : "(reg:SI 6 a2)";
    const std::string r1 = swapped_obs_regs ? "(reg:SI 6 a2)" : "(reg:SI 3 v1)";
    const int hr0 = swapped_obs_regs ? 3 : 6;
    const int hr1 = swapped_obs_regs ? 6 : 3;
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 6, 29, 31}},     {1, {4, 5, hr0, 29, 31}}, {2, {4, 5, hr0, 29, 31}},
        {3, {5, hr0, hr1, 29, 31}}, {4, {hr0, hr1, 29, 31}},  {5, {hr1, 29, 31}},
        {6, {2, 29, 31}},
    };
    cfg.rpo_blocks.resize(7);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(set " + r0 +
                                     " (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (ltu:SI (reg:SI 4 a0) (const_int 2)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L1) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[1].AddPatternOnly("(set " + r1 + " (plus:SI " + r0 + " (const_int 10)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set " + r1 + " (xor:SI " + r1 + " (const_int 5)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L2))");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0};
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[2].AddPatternOnly("(set " + r1 + " (plus:SI " + r0 + " (const_int -7)))");
    cfg.rpo_blocks[2].AddPatternOnly("(set " + r1 + " (xor:SI " + r1 + " (const_int 3)))");
    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors = {1, 2};
    cfg.rpo_blocks[3].successors = {5, 4};
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg:SI 2 v0) (ltu:SI (reg:SI 5 a1) (const_int 2)))");
    cfg.rpo_blocks[3].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L4) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    cfg.rpo_blocks[4].id = 4;
    cfg.rpo_blocks[4].predecessors = {3};
    cfg.rpo_blocks[4].successors = {6};
    cfg.rpo_blocks[4].AddPatternOnly("(set (reg:SI 2 v0) (ashift:SI " + r1 +
                                     " (const_int 1))) (expr_list:REG_DEAD " + r1 + " (nil))");
    cfg.rpo_blocks[4].AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) " + r0 +
                                     ")) (expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD " +
                                     r0 + " (nil)))");
    cfg.rpo_blocks[4].AddPatternOnly("(set (pc) (label_ref L5))");
    cfg.rpo_blocks[5].id = 5;
    cfg.rpo_blocks[5].has_label = true;
    cfg.rpo_blocks[5].predecessors = {3};
    cfg.rpo_blocks[5].successors = {6};
    cfg.rpo_blocks[5].AddPatternOnly("(set (reg:SI 2 v0) (and:SI " + r1 +
                                     " (const_int 4095))) (expr_list:REG_DEAD " + r1 + " (nil))");
    cfg.rpo_blocks[6].id = 6;
    cfg.rpo_blocks[6].has_label = true;
    cfg.rpo_blocks[6].predecessors = {4, 5};
    cfg.rpo_blocks[6].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };
  EXPECT_TRUE(RequiresSharedReturnNoopMove(make_bridge_cfg(/*swapped_obs_regs=*/true), o2_prof, 2,
                                           RtlMachineMode::kSi));
  EXPECT_FALSE(RequiresSharedReturnNoopMove(make_bridge_cfg(/*swapped_obs_regs=*/false), o2_prof, 2,
                                            RtlMachineMode::kSi));
}

TEST(PostReloadNoopMoveModelTest, EntryPreheaderInsertionRenumbersBlockIdsAndPredecessors) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // Positive: when `B0` is itself a loop header (`B0 -> {0, 1}`) and a
  // downstream block has `addr_vec_targets` (`B1 -> addr_vec {2}`), restoring
  // an entry arg self-move into a newly inserted entry preheader at index 0
  // MUST renumber `id == b` and preserve BOTH `successors` and
  // `addr_vec_targets` predecessors via `BuildPredecessors`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}},
        {1, {4, 5, 29, 31}},
        {2, {4, 5, 29, 31}},
    };
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].has_label = true;
    cfg.rpo_blocks[0].predecessors = {0};
    cfg.rpo_blocks[0].successors = {0, 1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 2 v0) (mem/v:SI (plus:SI (reg:SI 4 a0) (const_int 16))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 2 v0) (and:SI (reg:SI 2 v0) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) (label_ref L0) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].addr_vec_targets = {2};
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 3 v1) (and:SI (reg:SI 5 a1) (const_int 16777215))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (mem/v:SI (reg:SI 4 a0)) (reg:SI 3 v1)) (expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    cfg.rpo_blocks[1].AddPatternOnly("(parallel[ (set (pc) (reg:SI 2 v0)) (use (label_ref L2)) ])");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {1};
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (mem/v:SI (plus:SI (reg:SI 4 a0) (const_int 16)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");

    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kJump2);
    ASSERT_EQ(cfg.rpo_blocks.size(), 4u) << cfg.FormatSummary();
    for (size_t b = 0; b < cfg.rpo_blocks.size(); ++b) {
      EXPECT_EQ(cfg.rpo_blocks[b].id, static_cast<uint32_t>(b)) << cfg.FormatSummary();
    }
    EXPECT_EQ(cfg.rpo_blocks[0].successors, (std::vector<size_t>{1}));
    EXPECT_EQ(cfg.rpo_blocks[1].predecessors, (std::vector<size_t>{0, 1}));
    EXPECT_EQ(cfg.rpo_blocks[2].predecessors, (std::vector<size_t>{1}));
    EXPECT_EQ(cfg.rpo_blocks[2].addr_vec_targets, (std::vector<size_t>{3}));
    EXPECT_EQ(cfg.rpo_blocks[3].predecessors, (std::vector<size_t>{2}));
  }

  // Negative: when `B0` is NOT a loop header (no back-edge to `B0`), no new
  // preheader block is inserted and block count stays 2 with `id == b`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}},
        {1, {4, 5, 29, 31}},
    };
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");

    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kJump2);
    ASSERT_EQ(cfg.rpo_blocks.size(), 2u);
    for (size_t b = 0; b < cfg.rpo_blocks.size(); ++b) {
      EXPECT_EQ(cfg.rpo_blocks[b].id, static_cast<uint32_t>(b));
    }
  }
}

TEST(PostReloadNoopMoveModelTest, PreScheduleCallReturnNoopMoveIsIdempotentForNoteFreeV0SelfMove) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  auto make_call_cfg = [](bool include_existing_v0_self_move) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.basic_block_live_at_start = {{0, {4, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ])");
    if (include_existing_v0_self_move) {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (reg:SI 2 v0))");
    }
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  // Positive: missing `$v0` self-move is restored once after the call.
  {
    RtlControlFlowGraph cfg = make_call_cfg(/*include_existing_v0_self_move=*/false);
    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PreSchedule);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 4u) << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[1],
              "(set (reg:SI 2 v0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
  }

  // Negative / idempotency: when a note-free `(set (reg:SI 2 v0) (reg:SI 2 v0))`
  // is already present at `call_i + 1`, no duplicate self-move is inserted.
  {
    RtlControlFlowGraph cfg = make_call_cfg(/*include_existing_v0_self_move=*/true);
    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PreSchedule);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 4u) << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[1], "(set (reg:SI 2 v0) (reg:SI 2 v0))");
  }
}

TEST(PostReloadNoopMoveModelTest, LargeFramePrologueSetupIsSkippedForMutatedEntryArgSelfMove) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  auto build_cfg = [](bool mutate_a0_in_loop, bool include_large_frame_prologue) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = include_large_frame_prologue ? 36064 : 0;
    cfg.sideband.saved_fpr_regnos =
        include_large_frame_prologue ? std::vector<int>{52} : std::vector<int>{};
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}},
        {1, {4, 5, 29, 31, 44, 45}},
        {2, {29, 31, 44, 45}},
    };
    if (!include_large_frame_prologue) {
      cfg.sideband.basic_block_live_at_start[1].insert(12);
    }
    cfg.rpo_blocks.resize(3);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    if (include_large_frame_prologue) {
      b0.AddPatternOnly("(set (reg:SI 12 t4) (ior:SI (reg:SI 0 $0) (const_int 36064)))");
      b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (reg:SI 12 t4)))");
      b0.AddPatternOnly(
          "(set (reg:SI 13 t5) (plus:SI (reg:SI 12 t4) (reg:SI 29 sp))) "
          "(expr_list:REG_DEAD (reg:SI 12 t4) (nil))");
      b0.AddPatternOnly(
          "(set (mem:DF (plus:SI (reg:SI 13 t5) (const_int -48))) (reg:DF 52 $f20)) "
          "(expr_list:REG_DEAD (reg:SI 13 t5) (nil))");
    } else {
      // Non-prologue user `ori $12, $0, 36064` without `subu $sp, $sp, $12`,
      // live into `B1`.
      b0.AddPatternOnly("(set (reg:SI 12 t4) (ior:SI (reg:SI 0 $0) (const_int 36064)))");
    }
    b0.AddPatternOnly("(set (reg:DF 44 $f12) (mem/u:DF (reg:SI 4 a0)))");

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 1};
    b1.successors = {1, 2};
    b1.AddPatternOnly("(set (reg:DF 32 $f0) (mem:DF (reg:SI 4 a0)))");
    b1.AddPatternOnly(
        "(set (reg:DF 44 $f12) (plus:DF (reg:DF 44 $f12) (reg:DF 32 $f0))) "
        "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))");
    if (mutate_a0_in_loop) {
      b1.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 8)))");
    }
    b1.AddPatternOnly(include_large_frame_prologue
                          ? "(set (reg:SI 2 v0) (lt:SI (reg:SI 3 v1) (reg:SI 5 a1)))"
                          : "(set (reg:SI 2 v0) (lt:SI (reg:SI 12 t4) (reg:SI 5 a1)))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) (label_ref L1) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.predecessors = {1};
    b2.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (reg:DF 44 $f12)) (expr_list:REG_DEAD (reg:DF 44 $f12) (nil))");
    b2.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    return cfg;
  };

  // Positive (`config/mips/mips.c:4614-4821, 5022-5053`): with a large-frame
  // `ori $12; subu $sp, $sp, $12; addu $13, $12, $sp; s.d $f20, -48($13)`
  // prologue and loop-mutated `$a0`, `$a0` is predicted and its self-move is
  // inserted strictly AFTER the prologue save (index 4), not before `$12`.
  {
    RtlControlFlowGraph pos =
        build_cfg(/*mutate_a0_in_loop=*/true, /*include_large_frame_prologue=*/true);
    const std::vector<int> predicted = PredictRestoredEntryArgSelfMoveRegs(pos, o2_prof);
    EXPECT_NE(std::find(predicted.begin(), predicted.end(), 4), predicted.end());
    RestoreDeletedNoopMoves(&pos, o2_prof, DeletionStage::kSched2PreSchedule);
    ASSERT_GE(pos.rpo_blocks[0].instructions.size(), 6u) << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[0].instructions[4],
              "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))")
        << pos.FormatSummary();
  }

  // Negative 1: when `$a0` is NOT mutated in the loop, no `$a0` self-move is
  // predicted or inserted.
  {
    RtlControlFlowGraph neg_unmutated =
        build_cfg(/*mutate_a0_in_loop=*/false, /*include_large_frame_prologue=*/true);
    const std::vector<int> predicted = PredictRestoredEntryArgSelfMoveRegs(neg_unmutated, o2_prof);
    EXPECT_EQ(std::find(predicted.begin(), predicted.end(), 4), predicted.end());
    const size_t before_n = neg_unmutated.rpo_blocks[0].instructions.size();
    RestoreDeletedNoopMoves(&neg_unmutated, o2_prof, DeletionStage::kSched2PreSchedule);
    EXPECT_EQ(neg_unmutated.rpo_blocks[0].instructions.size(), before_n);
  }

  // Negative 2: a user `(set $12 (ior $0 36064))` WITHOUT a matching
  // `subu $sp, $sp, $12` is NOT treated as a large-frame prologue, so the
  // restored `$a0` self-move goes at index 0 (ahead of the user `$12` insn).
  {
    RtlControlFlowGraph neg_user_t4 =
        build_cfg(/*mutate_a0_in_loop=*/true, /*include_large_frame_prologue=*/false);
    RestoreDeletedNoopMoves(&neg_user_t4, o2_prof, DeletionStage::kSched2PreSchedule);
    ASSERT_GE(neg_user_t4.rpo_blocks[0].instructions.size(), 3u) << neg_user_t4.FormatSummary();
    EXPECT_EQ(neg_user_t4.rpo_blocks[0].instructions[0],
              "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))")
        << neg_user_t4.FormatSummary();
  }
}

TEST(PostReloadNoopMoveModelTest,
     BodyStackStoresAndMutatedCalleeSavedStoresAreNotClassifiedAsPrologue) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  auto build_small_frame_cfg = [](bool use_minus_sp, const std::string& store_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 8, 16, 29, 31}},
        {1, {4, 5, 29, 31}},
        {2, {29, 31}},
    };
    cfg.rpo_blocks.resize(3);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly(use_minus_sp
                          ? "(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 32)))"
                          : "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
    b0.AddPatternOnly(store_insn);
    b0.AddPatternOnly("(set (reg:SI 2 v0) (mem/u:SI (reg:SI 4 a0)))");

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0, 1};
    b1.successors = {1, 2};
    b1.AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (reg:SI 4 a0)))");
    b1.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 4)))");
    b1.AddPatternOnly("(set (reg:SI 2 v0) (lt:SI (reg:SI 3 v1) (reg:SI 5 a1)))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) (label_ref L1) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  // Positive (`config/mips/mips.c:5037-5041`, `mips.md:602-621`): small-frame
  // `(minus sp +32)` followed by a genuine callee-saved store `(mem [sp+24]) = $s0`
  // classifies both insns as prologue, inserting the restored `$a0` self-move at index 2.
  {
    RtlControlFlowGraph cfg = build_small_frame_cfg(
        /*use_minus_sp=*/true,
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 16 s0))");
    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PreSchedule);
    ASSERT_GE(cfg.rpo_blocks[0].instructions.size(), 4u) << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[2],
              "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))")
        << cfg.FormatSummary();
  }

  // Negative 1: post-`sp`-dec body stack store of caller-saved `$a0` (`4`) or `$t0` (`8`)
  // is NOT a callee-saved prologue save; `FindEntryBodyInsertPos` must NOT skip past it
  // (restored `$a0` self-move is inserted at index 1, immediately after `sp -= 32`).
  for (const std::string& body_store : {
           std::string("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 4 a0))"),
           std::string("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 8 t0))"),
           std::string("(set (mem/v:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 16 s0))"),
       }) {
    RtlControlFlowGraph cfg = build_small_frame_cfg(/*use_minus_sp=*/false, body_store);
    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PreSchedule);
    ASSERT_GE(cfg.rpo_blocks[0].instructions.size(), 4u) << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[1],
              "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))")
        << "Failed for body store: " << body_store << "\n"
        << cfg.FormatSummary();
  }

  // Negative 2: a callee-saved `$s0` store AFTER a `PARALLEL` clobber of `$s0`
  // is a body store (not prologue), so the restored `$a0` self-move lands at index 1.
  {
    RtlControlFlowGraph cfg = build_small_frame_cfg(
        /*use_minus_sp=*/false,
        "(parallel[ (set (reg:SI 3 v1) (const_int 1)) (clobber (reg:SI 16 s0)) ] )");
    cfg.rpo_blocks[0].instructions.insert(
        cfg.rpo_blocks[0].instructions.begin() + 2,
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 16 s0))");
    cfg.rpo_blocks[0].rtl_insns.clear();
    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PreSchedule);
    ASSERT_GE(cfg.rpo_blocks[0].instructions.size(), 5u) << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[1],
              "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))")
        << cfg.FormatSummary();
  }
}

TEST(PostReloadNoopMoveModelTest,
     SingleBlockFirstInsnMatchScratchRestoresArgSelfMoveDespitePostDeathWrite) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-G", "0", "-mips2"}};

  auto build_cfg = [](bool write_a0_before_death) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 6, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly(
        "(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
        "(clobber (reg:SI 2 v0)) (clobber (reg:SI 3 v1)) "
        "(clobber (reg:SI 8 t0)) (clobber (reg:SI 9 t1)) "
        "(use (const_int 10)) (use (const_int 2)) (use (const_int 0)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) "
        "(expr_list:REG_UNUSED (reg:SI 2 v0) (expr_list:REG_UNUSED (reg:SI 3 v1) "
        "(expr_list:REG_UNUSED (reg:SI 8 t0) (expr_list:REG_UNUSED (reg:SI 9 t1) (nil))))))");
    if (write_a0_before_death) {
      b0.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 8)))");
    }
    b0.AddPatternOnly(
        "(set (reg:SI 2 v0) (zero_extend:SI (mem:QI (reg:SI 4 a0)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    // Unrelated write to `$a0` AFTER `$a0`'s entry web already died (`written_in_b0 == true`,
    // `written_in_web == false`).
    b0.AddPatternOnly(
        "(set (reg:SI 4 a0) (zero_extend:SI (mem:QI (reg:SI 6 a2)))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  // Positive (`local-alloc.c:1412-1417`): post-death reuse of `$a0` sets
  // `written_in_b0` while leaving `written_in_web == false`, so
  // `PlanArgSelfMoveRestores` still restores `(set $a0 $a0)` before the
  // first-insn `movstrsi_internal`.
  {
    RtlControlFlowGraph pos = build_cfg(/*write_a0_before_death=*/false);
    RestoreDeletedNoopMoves(&pos, o2_prof, DeletionStage::kSched2PreSchedule);
    ASSERT_GE(pos.rpo_blocks[0].instructions.size(), 6u) << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[0].instructions[0],
              "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))")
        << pos.FormatSummary();
  }

  // Negative: when `$a0` IS mutated inside its own entry web (`written_in_web
  // == true`), the unmodified first-insn `match_scratch` path must NOT trigger.
  {
    RtlControlFlowGraph neg = build_cfg(/*write_a0_before_death=*/true);
    RestoreDeletedNoopMoves(&neg, o2_prof, DeletionStage::kSched2PreSchedule);
    EXPECT_EQ(neg.rpo_blocks[0].instructions.size(), 6u) << neg.FormatSummary();
    EXPECT_NE(neg.rpo_blocks[0].instructions[0],
              "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))")
        << neg.FormatSummary();
  }
}

TEST(PostReloadNoopMoveModelTest,
     RestoreNoConflictZeroExtendPreservesSubwordSrcModePositiveAndNegative) {
  // Mirrors `optabs.c:2429-2526`: when a `NO_CONFLICT` `zero_extend:DI` block
  // reads a `QImode` (or `HImode`) source register, `RestoreNoConflictSignExtendNoopMoves`
  // must preserve `src_mode` on the restored `(REG_EQUAL (zero_extend:DI (reg:QI r)))`
  // note (positive), whereas an unsupported `SFmode` `REG_NO_CONFLICT` datum
  // must NOT synthesize a bogus extend `REG_RETVAL` noop move (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](const std::string& nc_reg, const std::string& lo_src) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {{0, {10, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(clobber (reg:DI 6 a2)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 6 a2) 1) " + lo_src +
                      ") (expr_list:REG_NO_CONFLICT " + nc_reg + " (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 6 a2) 0) (const_int 0)) "
        "(expr_list:REG_NO_CONFLICT " +
        nc_reg + " (nil))");
    b0.AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 6 a2))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PreSchedule);
    return cfg.FormatSummary();
  };

  const std::string pos = run_case("(reg:QI 7 a3)", "(zero_extend:SI (reg:QI 7 a3))");
  EXPECT_NE(pos.find("(expr_list:REG_EQUAL (zero_extend:DI (reg:QI 7 a3))"), std::string::npos)
      << pos;

  const std::string neg = run_case("(reg:SF 32 $f0)", "(reg:SI 7 a3)");
  EXPECT_EQ(neg.find("REG_RETVAL"), std::string::npos) << neg;
}

TEST(PostReloadNoopMoveModelTest,
     RestoreNoConflictSignExtendDoesNotStealLaterSameDestLibcallPositiveAndNegative) {
  // Mirrors `optabs.c:2485-2525` (`emit_no_conflict_block`): when multiple
  // `(clobber (reg:DI dh)) (REG_LIBCALL)` blocks target the same `dh`, an
  // earlier disjoint block must stop at the next `(clobber (reg:DI dh))` or
  // non-self-overlapping subreg write and never steal a later self-overlapping
  // block's writes or emit duplicate `REG_RETVAL` self-moves (positive), while
  // a single self-overlapping block still restores its one `REG_RETVAL` (negative).
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  auto count_sub = [](const std::string& s, const std::string& needle) {
    size_t count = 0;
    size_t pos = 0;
    while ((pos = s.find(needle, pos)) != std::string::npos) {
      ++count;
      pos += needle.size();
    }
    return count;
  };
  auto run_case = [&](bool include_preceding_disjoint) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {{0, {8, 9, 10, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    if (include_preceding_disjoint) {
      b0.AddPatternOnly("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))");
      b0.AddPatternOnly(
          "(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 8 t0)) "
          "(expr_list:REG_NO_CONFLICT (reg:SI 8 t0) (nil))");
      b0.AddPatternOnly(
          "(set (subreg:SI (reg:DI 2 v0) 0) (ashiftrt:SI (reg:SI 8 t0) (const_int 31))) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_NO_CONFLICT (reg:SI 8 t0) (nil)))");
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DI 10 t2) (plus:DI (reg:DI 10 t2) (reg:DI 2 v0))) "
          "(clobber (reg:SI 4 a0)) ] ) "
          "(expr_list:REG_DEAD (reg:DI 2 v0) (expr_list:REG_UNUSED (reg:SI 4 a0) (nil)))");
      b0.AddPatternOnly(
          "(set (reg:SI 2 v0) (reg:SI 9 t1)) (expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    }
    b0.AddPatternOnly("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 2 v0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 2 v0) 0) (ashiftrt:SI (reg:SI 2 v0) (const_int 31))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil)))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg/i:DI 2 v0) (plus:DI (reg:DI 10 t2) (reg:DI 2 v0))) "
        "(clobber (reg:SI 4 a0)) ] ) "
        "(expr_list:REG_DEAD (reg:DI 10 t2) (expr_list:REG_UNUSED (reg:SI 4 a0) (nil)))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    RestoreDeletedNoopMoves(&cfg, o1_prof, DeletionStage::kJump2);
    return cfg.FormatSummary();
  };

  const std::string pos = run_case(/*include_preceding_disjoint=*/true);
  EXPECT_EQ(count_sub(pos, "REG_RETVAL"), 1u) << pos;
  EXPECT_EQ(count_sub(pos, "(set (reg:DI 2 v0) (reg:DI 2 v0))"), 1u) << pos;

  const std::string neg = run_case(/*include_preceding_disjoint=*/false);
  EXPECT_EQ(count_sub(neg, "REG_RETVAL"), 1u) << neg;
  EXPECT_EQ(count_sub(neg, "(set (reg:DI 2 v0) (reg:DI 2 v0))"), 1u) << neg;
}

TEST(PostReloadNoopMoveModelTest, CallerSavedEntryArgSelfMoveRestorePositiveAndNegative) {
  // Mirrors `function.c:3803-3835`, `caller-save.c:261-340, 349-509`, and
  // `sched.c:4803-4821`: a live-in B0 ABI argument `$6 a2` saved to `[sp+24]`
  // before a call without prior redefinition and restored to `$6 a2` after the
  // call restores `(set (reg:SI 6 a2) (reg:SI 6 a2)) (REG_DEAD (reg:SI 6 a2))`
  // under `kSched2PreSchedule` (positive), while a spill-slot `REG_DEAD (mem)`
  // note, `-fno-caller-saves`, or prior redefinition suppresses it (negative).
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile no_cs_prof{.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips1", "-fno-caller-saves"}};

  auto run_case = [&](const CompilationProfile& prof, bool with_mem_dead_note,
                      bool redef_before_save) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start = {{0, {4, 6, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    if (redef_before_save) {
      b0.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    }
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem/u:SI (reg:SI 6 a2)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 6 a2))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly(
        with_mem_dead_note
            ? "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (mem:SI (reg:SI 6 a2)))) "
              "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (nil))"
            : "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (mem:SI (reg:SI 6 a2)))) "
              "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    RestoreDeletedNoopMoves(&cfg, prof, DeletionStage::kSched2PreSchedule);
    return cfg.rpo_blocks[0].instructions.front();
  };

  // Positive: live-in caller-saved `$6 a2` restores entry self-move at `B0[0]`.
  EXPECT_EQ(run_case(o2_prof, /*with_mem_dead_note=*/false, /*redef_before_save=*/false),
            "(set (reg:SI 6 a2) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
  // Negative 1: spill slot with `(REG_DEAD (mem [sp+24]))` does NOT restore.
  EXPECT_EQ(run_case(o2_prof, /*with_mem_dead_note=*/true, /*redef_before_save=*/false)
                .find("(set (reg:SI 6 a2) (reg:SI 6 a2))"),
            std::string::npos);
  // Negative 2: `-fno-caller-saves` does NOT restore.
  EXPECT_EQ(run_case(no_cs_prof, /*with_mem_dead_note=*/false, /*redef_before_save=*/false)
                .find("(set (reg:SI 6 a2) (reg:SI 6 a2))"),
            std::string::npos);
  // Negative 3: `$6 a2` redefined before the save does NOT restore.
  EXPECT_EQ(run_case(o2_prof, /*with_mem_dead_note=*/false, /*redef_before_save=*/true)
                .find("(set (reg:SI 6 a2) (reg:SI 6 a2))"),
            std::string::npos);

  // Negative 4: cross-block `(REG_DEAD (mem:SI [sp+24]))` in `B1` (not `B0`)
  // still identifies `[sp+24]` as a spill slot and suppresses self-move restore.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start = {{0, {4, 6, 29, 31}}, {1, {2, 29, 31}}};
    cfg.rpo_blocks.resize(2);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem/u:SI (reg:SI 6 a2)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 6 a2))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (mem:SI (reg:SI 6 a2)))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) "
        "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (nil))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();

    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PreSchedule);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions.front().find("(set (reg:SI 6 a2) (reg:SI 6 a2))"),
              std::string::npos)
        << cfg.FormatSummary();
  }
}

TEST(PostReloadNoopMoveModelTest, RestorePreScheduleCallReturnNoopMoveForHigherBankCopyChain) {
  // Mirrors `calls.c:2031-2039, 2114`, `config/mips/mips.h:1881-1884, 1915-1917`,
  // `local-alloc.c:1266-1300, 1798-1835, 2145-2195`, and `sched.c:4803-4821`:
  // a post-call dying-input direct-register RMW chain on `$v0`/`$f0`
  // (optionally preceded by a non-killing pure read) that ends in a dying copy
  // to a MIPS outgoing ABI call-arg register (`$a0-$a3` / `$f12,$f14`) feeding
  // a downstream `CALL_INSN` must restore the deleted
  // `(set (reg:M ret_hr) (reg:M ret_hr)) (REG_DEAD ret_hr)` self-move before
  // the first use (idempotently), and must NOT restore for non-call-arg copy
  // targets, missing downstream `CALL_INSN`, interfering `dst_hr` when
  // single-use, `MEM` RHS RMWs, or missing `REG_DEAD`.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto make_use_expr = [](RtlMachineMode mode, int regno) {
    RtlExpr u;
    u.op = RtlOp::kUse;
    u.children.push_back(RtlExpr::MakeReg(mode, regno));
    return u;
  };

  auto run_gpr_case = [&](const std::string& copy_dst_expr, bool include_pure_read,
                          const std::string& rmw_insn, bool read_a0_between_k_and_k2,
                          bool include_downstream_call, int fusage_arg_reg,
                          bool run_twice) -> std::vector<std::string> {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.basic_block_live_at_start = {{0, {4, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    if (include_pure_read) {
      b0.AddPatternOnly("(set (reg:SI 8 t0) (and:SI (reg:SI 2 v0) (const_int 4095)))");
    }
    b0.AddPatternOnly(rmw_insn);
    if (read_a0_between_k_and_k2) {
      b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    }
    b0.AddPatternOnly("(set " + copy_dst_expr +
                      " (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    size_t sink_call_idx = 0;
    if (include_downstream_call) {
      sink_call_idx = b0.instructions.size();
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"sink\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    }
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    if (include_downstream_call && fusage_arg_reg >= 0) {
      b0.rtl_insns[sink_call_idx].has_explicit_call_fusage = true;
      b0.rtl_insns[sink_call_idx].call_fusage.push_back(
          make_use_expr(RtlMachineMode::kSi, fusage_arg_reg));
    }
    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PreSchedule);
    if (run_twice) {
      RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PreSchedule);
    }
    return cfg.rpo_blocks[0].instructions;
  };

  const std::string dying_add_rmw =
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
      "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))";

  // Positive 1 (GPR `$v0` -> pure read -> dying RMW -> `$a0` -> downstream call
  // with `$a0` in `call_fusage`), plus idempotence on repeated invocation.
  const std::vector<std::string> pos_gpr =
      run_gpr_case("(reg:SI 4 a0)", /*include_pure_read=*/true, dying_add_rmw,
                   /*read_a0_between_k_and_k2=*/false, /*include_downstream_call=*/true,
                   /*fusage_arg_reg=*/4, /*run_twice=*/true);
  ASSERT_EQ(pos_gpr.size(), 7u);
  EXPECT_EQ(pos_gpr[1],
            "(set (reg:SI 2 v0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");

  // Negative 1a: non-call-arg GPR copy destination (`$s0 = 16`).
  const std::vector<std::string> neg_non_arg_gpr =
      run_gpr_case("(reg:SI 16 s0)", /*include_pure_read=*/true, dying_add_rmw,
                   /*read_a0_between_k_and_k2=*/false, /*include_downstream_call=*/true,
                   /*fusage_arg_reg=*/4, /*run_twice=*/false);
  EXPECT_EQ(neg_non_arg_gpr.size(), 6u);

  // Negative 2: `$a0` copy with NO downstream `CALL_INSN`, and downstream
  // `CALL_INSN` whose `call_fusage` does not use `$a0`.
  const std::vector<std::string> neg_no_call =
      run_gpr_case("(reg:SI 4 a0)", /*include_pure_read=*/true, dying_add_rmw,
                   /*read_a0_between_k_and_k2=*/false, /*include_downstream_call=*/false,
                   /*fusage_arg_reg=*/-1, /*run_twice=*/false);
  EXPECT_EQ(neg_no_call.size(), 5u);
  const std::vector<std::string> neg_wrong_fusage =
      run_gpr_case("(reg:SI 4 a0)", /*include_pure_read=*/true, dying_add_rmw,
                   /*read_a0_between_k_and_k2=*/false, /*include_downstream_call=*/true,
                   /*fusage_arg_reg=*/5, /*run_twice=*/false);
  EXPECT_EQ(neg_wrong_fusage.size(), 6u);

  // Negative 3: single-use `$v0` (`!saw_non_killing_other_read`) where `$a0`
  // is live/read between `k` and `k2` interferes with `dst_hr = $a0`.
  const std::vector<std::string> neg_interfering_a0 =
      run_gpr_case("(reg:SI 4 a0)", /*include_pure_read=*/false, dying_add_rmw,
                   /*read_a0_between_k_and_k2=*/true, /*include_downstream_call=*/true,
                   /*fusage_arg_reg=*/4, /*run_twice=*/false);
  EXPECT_EQ(neg_interfering_a0.size(), 6u);

  // Negative 4: `MEM` RHS on RMW (`(set (reg:SI 2 v0) (mem:SI (reg:SI 2 v0)))`).
  const std::vector<std::string> neg_mem_rhs =
      run_gpr_case("(reg:SI 4 a0)", /*include_pure_read=*/true,
                   "(set (reg:SI 2 v0) (mem:SI (reg:SI 2 v0))) "
                   "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                   /*read_a0_between_k_and_k2=*/false, /*include_downstream_call=*/true,
                   /*fusage_arg_reg=*/4, /*run_twice=*/false);
  EXPECT_EQ(neg_mem_rhs.size(), 6u);

  // Negative 5: RMW lacks `(REG_DEAD (reg:SI 2 v0))`.
  const std::vector<std::string> neg_no_dead =
      run_gpr_case("(reg:SI 4 a0)", /*include_pure_read=*/true,
                   "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1)))",
                   /*read_a0_between_k_and_k2=*/false, /*include_downstream_call=*/true,
                   /*fusage_arg_reg=*/4, /*run_twice=*/false);
  EXPECT_EQ(neg_no_dead.size(), 6u);

  // Positive 2 & Negative 1b (FPR `$f0` -> dying RMW -> `$f12` feeding
  // downstream `CALL_INSN` vs non-call-arg `$f2`).
  auto run_fpr_case = [&](const std::string& copy_dst_expr) -> std::vector<std::string> {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.basic_block_live_at_start = {{0, {46, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"fcallee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly(
        "(set (reg:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 46 $f14))) "
        "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))");
    b0.AddPatternOnly("(set " + copy_dst_expr +
                      " (reg:SF 32 $f0)) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil))");
    const size_t sink_call_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"fsink\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b0.SyncRtlInsnsFromInstructions();
    b0.rtl_insns[sink_call_idx].has_explicit_call_fusage = true;
    b0.rtl_insns[sink_call_idx].call_fusage.push_back(make_use_expr(RtlMachineMode::kSf, 44));
    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PreSchedule);
    return cfg.rpo_blocks[0].instructions;
  };
  const std::vector<std::string> pos_fpr = run_fpr_case("(reg:SF 44 $f12)");
  ASSERT_EQ(pos_fpr.size(), 6u);
  EXPECT_EQ(pos_fpr[1],
            "(set (reg:SF 32 $f0) (reg:SF 32 $f0)) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil))");
  const std::vector<std::string> neg_non_arg_fpr = run_fpr_case("(reg:SF 34 $f2)");
  EXPECT_EQ(neg_non_arg_fpr.size(), 5u);
}

TEST(PostReloadNoopMoveModelTest, PreScheduleCallReturnNoopMoveAttachesRegRetvalOnlyForLibcalls) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  auto make_use_expr = [](RtlMachineMode mode, int regno) {
    return RtlExpr::MakeUnary(RtlOp::kUse, RtlMachineMode::kNone, RtlExpr::MakeReg(mode, regno));
  };

  auto run_call_case = [&](const std::string& callee_sym) -> std::vector<std::string> {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"" +
                      callee_sym + "\"))) (const_int 0))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    const size_t sink_call_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"sink\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    b0.rtl_insns[sink_call_idx].has_explicit_call_fusage = true;
    b0.rtl_insns[sink_call_idx].call_fusage.push_back(make_use_expr(RtlMachineMode::kSi, 4));
    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PreSchedule);
    return cfg.rpo_blocks[0].instructions;
  };

  // Positive: genuine `optabs.c` libcalls (`optabs.c:3923-3983, 4103-4297`)
  // attach `(insn_list:REG_RETVAL (nil))` onto the restored post-call return
  // self-move alongside `(expr_list:REG_DEAD ...)`.
  for (const char* libcall_sym : {"__udivsi3", "ffs"}) {
    const std::vector<std::string> pos = run_call_case(libcall_sym);
    ASSERT_EQ(pos.size(), 6u) << libcall_sym;
    EXPECT_EQ(pos[1],
              "(set (reg:SI 2 v0) (reg:SI 2 v0)) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (insn_list:REG_RETVAL (nil)))")
        << libcall_sym;
  }

  // Positive (`DImode` `__divdi3` and `DFmode` `__floatdidf`):
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 6, 7, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"__divdi3\"))) "
        "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly(
        "(set (reg:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 6 a2))) "
        "(expr_list:REG_DEAD (reg:DI 2 v0) (nil))");
    b0.AddPatternOnly("(set (reg:DI 4 a0) (reg:DI 2 v0)) (expr_list:REG_DEAD (reg:DI 2 v0) (nil))");
    const size_t sink_call_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"sink\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    b0.rtl_insns[sink_call_idx].has_explicit_call_fusage = true;
    b0.rtl_insns[sink_call_idx].call_fusage.push_back(make_use_expr(RtlMachineMode::kDi, 4));
    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PreSchedule);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 6u);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[1],
              "(set (reg:DI 2 v0) (reg:DI 2 v0)) "
              "(expr_list:REG_DEAD (reg:DI 2 v0) (insn_list:REG_RETVAL (nil)))");
  }
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 46, 47, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DF 32 $f0) (call (mem:SI (symbol_ref:SI (\"__floatdidf\"))) "
        "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly(
        "(set (reg:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 46 $f14))) "
        "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))");
    b0.AddPatternOnly(
        "(set (reg:DF 44 $f12) (reg:DF 32 $f0)) (expr_list:REG_DEAD (reg:DF 32 $f0) (nil))");
    const size_t sink_call_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DF 32 $f0) (call (mem:SI (symbol_ref:SI (\"fsink\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b0.SyncRtlInsnsFromInstructions();
    b0.rtl_insns[sink_call_idx].has_explicit_call_fusage = true;
    b0.rtl_insns[sink_call_idx].call_fusage.push_back(make_use_expr(RtlMachineMode::kDf, 44));
    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PreSchedule);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 6u);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[1],
              "(set (reg:DF 32 $f0) (reg:DF 32 $f0)) "
              "(expr_list:REG_DEAD (reg:DF 32 $f0) (insn_list:REG_RETVAL (nil)))");
  }

  // Negative: retail-style `__*` symbols (`__osDisableInt`, `__osGetSR`),
  // regular user callees (`helper_div`), and standard libc `memcpy` restore the
  // same return self-move WITHOUT `REG_RETVAL`.
  for (const char* non_libcall_sym : {"__osDisableInt", "__osGetSR", "helper_div", "memcpy"}) {
    const std::vector<std::string> neg = run_call_case(non_libcall_sym);
    ASSERT_EQ(neg.size(), 6u) << non_libcall_sym;
    EXPECT_EQ(neg[1], "(set (reg:SI 2 v0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))")
        << non_libcall_sym;
  }
}

TEST(PostReloadNoopMoveModelTest,
     Jump2NonSched2RestoresInterBlockCallArgNoopMoveUsingRtlInsnFusage) {
  // Mirrors `jump.c:3097-3130` (`delete_noop_moves`) + `calls.c:1900-1980`:
  // under `-O1` (`!RunsSched2()`), `DeletionStage::kJump2` invokes
  // `RestorePreScheduleCallArgNoopMoves` when a call-arg register (`$4 a0`) was
  // defined and read in a predecessor block `B0`, flows live-in into `B1`, and
  // is consumed by a `CALL_INSN` whose `call_fusage` is stored on
  // `blk.rtl_insns[i]` (positive). Under `-O2` (`RunsSched2() == true`) at
  // `kJump2`, or when `$4 a0` was defined in `B0` without an intermediate read
  // before the call, no self-move is inserted (negative).
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto make_use_expr = [](RtlMachineMode mode, int regno) {
    return RtlExpr::MakeUnary(RtlOp::kUse, RtlMachineMode::kNone, RtlExpr::MakeReg(mode, regno));
  };
  auto run_case = [&](const CompilationProfile& prof, bool read_a0_in_b0,
                      DeletionStage stage = DeletionStage::kJump2) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.basic_block_live_at_start = {
        {0, {16, 29, 31}},
        {1, {4, 16, 29, 31}},
    };
    cfg.rpo_blocks.resize(2);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 16 s0) (const_int 4)))");
    if (read_a0_in_b0) {
      b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))");
      b0.AddPatternOnly(
          "(set (mem:SI (symbol_ref:SI (\"sink_var\"))) (reg:SI 8 t0)) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    }
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    const size_t call_idx = b1.instructions.size();
    b1.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();
    b1.rtl_insns[call_idx].has_explicit_call_fusage = true;
    b1.rtl_insns[call_idx].call_fusage.push_back(make_use_expr(RtlMachineMode::kSi, 4));

    RestoreDeletedNoopMoves(&cfg, prof, stage);
    return cfg.rpo_blocks[1].instructions;
  };

  // Positive (`-O1`, `read_a0_in_b0 = true`): restores `(set (reg:SI 4 a0) (reg:SI 4 a0))`.
  const std::vector<std::string> pos = run_case(o1_prof, /*read_a0_in_b0=*/true);
  ASSERT_EQ(pos.size(), 3u);
  EXPECT_EQ(pos[0], "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");

  // Negative 1 (`-O2`, `RunsSched2() == true`): neither `kJump2` nor
  // `kSched2PreSchedule` inserts an inter-block GPR self-move without an
  // in-block read (FPR inter-block restoration is covered separately below).
  const std::vector<std::string> neg_o2 = run_case(o2_prof, /*read_a0_in_b0=*/true);
  EXPECT_EQ(neg_o2.size(), 2u);
  const std::vector<std::string> neg_o2_pre_s2 =
      run_case(o2_prof, /*read_a0_in_b0=*/true, DeletionStage::kSched2PreSchedule);
  EXPECT_EQ(neg_o2_pre_s2.size(), 2u);

  // Negative 2 (`-O1`, `$4 a0` never read before call): no self-move inserted.
  const std::vector<std::string> neg_unread = run_case(o1_prof, /*read_a0_in_b0=*/false);
  EXPECT_EQ(neg_unread.size(), 2u);
}

TEST(PostReloadNoopMoveModelTest,
     RestoreCallReturnNoopMoveAtO1Jump2AndRejectDiPairWhenEarlyArgConflicts) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1. `-O1` `DeletionStage::kJump2` restores pre-schedule call-return noop
  //    self-moves (`RestorePreScheduleCallReturnNoopMoves`), whereas `-O2`
  //    `kJump2` leaves restoration to `kSched2PreSchedule`.
  {
    auto run_o1_call_ret = [&](const CompilationProfile& prof) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kJump2;
      cfg.sideband.is_leaf_function = false;
      cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 6, 7, 29, 31}}};
      cfg.rpo_blocks.resize(1);
      auto& b0 = cfg.rpo_blocks[0];
      b0.id = 0;
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"__divdi3\"))) "
          "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
      b0.AddPatternOnly(
          "(set (reg:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 6 a2))) "
          "(expr_list:REG_DEAD (reg:DI 2 v0) (nil))");
      b0.AddPatternOnly(
          "(set (reg:DI 4 a0) (reg:DI 2 v0)) (expr_list:REG_DEAD (reg:DI 2 v0) (nil))");
      const size_t sink_call_idx = b0.instructions.size();
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"sink\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
      b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
      b0.SyncRtlInsnsFromInstructions();
      b0.rtl_insns[sink_call_idx].has_explicit_call_fusage = true;
      b0.rtl_insns[sink_call_idx].call_fusage.push_back(RtlExpr::MakeUnary(
          RtlOp::kUse, RtlMachineMode::kNone, RtlExpr::MakeReg(RtlMachineMode::kDi, 4)));
      RestoreDeletedNoopMoves(&cfg, prof, DeletionStage::kJump2);
      return cfg.rpo_blocks[0].instructions;
    };
    const std::vector<std::string> o1_pos = run_o1_call_ret(o1_prof);
    ASSERT_EQ(o1_pos.size(), 6u);
    EXPECT_EQ(o1_pos[1],
              "(set (reg:DI 2 v0) (reg:DI 2 v0)) "
              "(expr_list:REG_DEAD (reg:DI 2 v0) (insn_list:REG_RETVAL (nil)))");
    const std::vector<std::string> o2_neg = run_o1_call_ret(o2_prof);
    EXPECT_EQ(o2_neg.size(), 5u);
  }

  // 2. `VerifySingleBlockDiPairSubwordArgSelfMove` (`local-alloc.c:1435-1565`):
  //    rejects fabricating `(set (reg:DI 4 a0) (reg:DI 4 a0))` when `w_early`
  //    (`$5 a1`) is overwritten strictly before `dst_hr` (`$8 t0`) dies
  //    (negative), while accepting when `$5 a1` is untouched during `$8 t0`'s
  //    live range (positive).
  {
    auto run_di_conflict_case = [&](bool overwrite_a1_during_t0) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kSched2;
      cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 29, 31}}};
      cfg.rpo_blocks.resize(1);
      auto& b0 = cfg.rpo_blocks[0];
      b0.id = 0;
      b0.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))");
      b0.AddPatternOnly(
          "(set (reg:SI 8 t0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
      b0.AddPatternOnly(
          "(set (mem:SI (reg:SI 4 a0)) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
      if (overwrite_a1_during_t0) {
        b0.AddPatternOnly("(set (reg:SI 5 a1) (const_int 9))");
        b0.AddPatternOnly(
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 5 a1))) "
            "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
      } else {
        b0.AddPatternOnly(
            "(set (reg/i:SI 2 v0) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
      }
      b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
      b0.SyncRtlInsnsFromInstructions();
      RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PostSchedule);
      return cfg.rpo_blocks[0].instructions;
    };
    const std::vector<std::string> pos = run_di_conflict_case(/*overwrite_a1_during_t0=*/false);
    ASSERT_FALSE(pos.empty());
    EXPECT_EQ(pos[0], "(set (reg:DI 4 a0) (reg:DI 4 a0))");
    const std::vector<std::string> neg = run_di_conflict_case(/*overwrite_a1_during_t0=*/true);
    ASSERT_FALSE(neg.empty());
    EXPECT_NE(neg[0], "(set (reg:DI 4 a0) (reg:DI 4 a0))");
  }

  // 3. `VerifySingleBlockDiPairSubwordArgSelfMove`: rejects immediately
  //    clobbered `dst_hr` (`dst_end <= *death_i0`, e.g. `(clobber (reg:DI t0))`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))");
    b0.AddPatternOnly(
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    b0.AddPatternOnly("(clobber (reg:DI 8 t0)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly(
        "(set (mem:SI (reg:SI 4 a0)) (const_int 0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PostSchedule);
    ASSERT_FALSE(cfg.rpo_blocks[0].instructions.empty());
    EXPECT_NE(cfg.rpo_blocks[0].instructions[0], "(set (reg:DI 4 a0) (reg:DI 4 a0))");
  }
}

TEST(PostReloadNoopMoveModelTest,
     RestoreDeletedNoopMovesSingleConditionalWriteArgCombineGuardPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  auto run_case = [&](const CompilationProfile& prof, bool non_const_override,
                      bool second_cond_write, bool call_before_use) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = !call_before_use;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}}, {1, {5, 29, 31}}, {2, {4, 29, 31}}};
    cfg.rpo_blocks.resize(3);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {2, 1};
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (gt:SI (reg:SI 4 a0) (const_int 0)) (label_ref L2) (pc)))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly(non_const_override ? "(set (reg:SI 4 a0) (reg:SI 5 a1))"
                                         : "(set (reg:SI 4 a0) (const_int 0))");
    if (second_cond_write) {
      b1.AddPatternOnly("(set (reg:SI 4 a0) (const_int 1))");
    }
    b1.SyncRtlInsnsFromInstructions();

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0, 1};
    if (call_before_use) {
      b2.AddPatternOnly(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"barrier\"))) (const_int 16)) "
          "(clobber (reg:SI 31 ra)) ] )");
    }
    b2.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 7))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    RestoreDeletedNoopMoves(&cfg, prof, DeletionStage::kSched2PreSchedule);
    return cfg.rpo_blocks[0].instructions;
  };

  // Positive: single non-B0 conditional constant override of `$a0` feeding a
  // later read restores `(set (reg:SI 4 a0) (reg:SI 4 a0))` at B0[0].
  {
    const std::vector<std::string> pos =
        run_case(o2_prof, /*non_const=*/false, /*second_write=*/false, /*call=*/false);
    ASSERT_FALSE(pos.empty());
    EXPECT_NE(pos[0].find("(set (reg:SI 4 a0) (reg:SI 4 a0))"), std::string::npos) << pos[0];
  }

  // Negatives: non-constant override, two writes, intervening call, or -O0.
  {
    const std::vector<std::string> neg_nonconst =
        run_case(o2_prof, /*non_const=*/true, /*second_write=*/false, /*call=*/false);
    EXPECT_EQ(neg_nonconst[0].find("(set (reg:SI 4 a0) (reg:SI 4 a0))"), std::string::npos);

    const std::vector<std::string> neg_two =
        run_case(o2_prof, /*non_const=*/false, /*second_write=*/true, /*call=*/false);
    EXPECT_EQ(neg_two[0].find("(set (reg:SI 4 a0) (reg:SI 4 a0))"), std::string::npos);

    const std::vector<std::string> neg_call =
        run_case(o2_prof, /*non_const=*/false, /*second_write=*/false, /*call=*/true);
    EXPECT_EQ(neg_call[0].find("(set (reg:SI 4 a0) (reg:SI 4 a0))"), std::string::npos);

    const std::vector<std::string> neg_o0 =
        run_case(o0_prof, /*non_const=*/false, /*second_write=*/false, /*call=*/false);
    EXPECT_EQ(neg_o0[0].find("(set (reg:SI 4 a0) (reg:SI 4 a0))"), std::string::npos);
  }
}

TEST(PostReloadNoopMoveModelTest,
     RestorePreScheduleCallArgNoopMovesSingleBlockB0PassthroughPositiveAndNegative) {
  // Mirrors `function.c:assign_parms` + `calls.c:479` + `combine.c` +
  // `sched.c:4803-4821`: an unmodified incoming argument `$a0` passed directly
  // to the first call in a single-block (`n == 1`) `B0` restores
  // `(set (reg:SI 4 a0) (reg:SI 4 a0))` without `REG_DEAD` before the call
  // (positive). If `$a0` is read before the call, or on a second call after a
  // prior call, no B0 passthrough self-move is inserted (negatives).
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto run_b0_call = [&](bool read_a0_before_call, bool second_call_only) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    if (read_a0_before_call) {
      b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    }
    if (second_call_only) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"first_fn\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    }
    const size_t target_call_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"helper\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    if (second_call_only) {
      b0.rtl_insns[0].has_explicit_call_fusage = true;
      b0.rtl_insns[0].call_fusage = {RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 5))};
    }
    b0.rtl_insns[target_call_idx].has_explicit_call_fusage = true;
    b0.rtl_insns[target_call_idx].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4))};
    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PreSchedule);
    return cfg.rpo_blocks[0].instructions;
  };

  // Positive: unmodified `$a0` at first call in `n == 1` `B0`.
  {
    const std::vector<std::string> pos =
        run_b0_call(/*read_a0_before_call=*/false, /*second_call_only=*/false);
    ASSERT_GE(pos.size(), 3u);
    EXPECT_EQ(pos[0], "(set (reg:SI 4 a0) (reg:SI 4 a0))");
  }
  // Negative 1: `$a0` read before first call suppresses B0 passthrough self-move.
  {
    const std::vector<std::string> neg_read =
        run_b0_call(/*read_a0_before_call=*/true, /*second_call_only=*/false);
    for (const std::string& insn : neg_read) {
      EXPECT_NE(insn, "(set (reg:SI 4 a0) (reg:SI 4 a0))") << insn;
    }
  }
  // Negative 2: second call after an earlier call suppresses B0 passthrough self-move.
  {
    const std::vector<std::string> neg_second =
        run_b0_call(/*read_a0_before_call=*/false, /*second_call_only=*/true);
    for (const std::string& insn : neg_second) {
      EXPECT_NE(insn, "(set (reg:SI 4 a0) (reg:SI 4 a0))") << insn;
    }
  }
  // Multi-word `DFmode`/`DImode` span check in `b == 0`: an unmodified incoming
  // `DImode` pair `$a0/$a1` (`4..5`) or `DFmode` pair `$f12/$f13` (`44..45`)
  // restores its self-move, whereas writing/reading the upper word (`$a1` or
  // `$f13`) or omitting the upper word from `live_at_start` suppresses it.
  auto run_b0_multiword_call = [&](int hr, RtlMachineMode mode, bool upper_live_in,
                                   const std::string& pre_call_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    absl::flat_hash_set<int> live0 = {hr, 29, 31};
    if (upper_live_in) {
      live0.insert(hr + 1);
    }
    cfg.sideband.basic_block_live_at_start = {{0, std::move(live0)}};
    cfg.rpo_blocks.resize(1);
    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    if (!pre_call_insn.empty()) {
      b0.AddPatternOnly(pre_call_insn);
    }
    const size_t target_call_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"helper\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    b0.rtl_insns[target_call_idx].has_explicit_call_fusage = true;
    b0.rtl_insns[target_call_idx].call_fusage = {RtlExpr::MakeUse(RtlExpr::MakeReg(mode, hr))};
    RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PreSchedule);
    return cfg.rpo_blocks[0].instructions;
  };
  {
    const std::vector<std::string> di_pos =
        run_b0_multiword_call(4, RtlMachineMode::kDi, /*upper_live_in=*/true, "");
    ASSERT_GE(di_pos.size(), 3u);
    EXPECT_EQ(di_pos[0], "(set (reg:DI 4 a0) (reg:DI 4 a0))");
    const std::vector<std::string> di_clobber_hi = run_b0_multiword_call(
        4, RtlMachineMode::kDi, /*upper_live_in=*/true, "(set (reg:SI 5 a1) (const_int 7))");
    EXPECT_EQ(di_clobber_hi.size(), 3u);
    EXPECT_NE(di_clobber_hi[0], "(set (reg:DI 4 a0) (reg:DI 4 a0))");
    const std::vector<std::string> di_read_hi =
        run_b0_multiword_call(4, RtlMachineMode::kDi, /*upper_live_in=*/true,
                              "(set (reg:SI 8 t0) (plus:SI (reg:SI 5 a1) (const_int 1)))");
    EXPECT_EQ(di_read_hi.size(), 3u);
    EXPECT_NE(di_read_hi[0], "(set (reg:DI 4 a0) (reg:DI 4 a0))");
    const std::vector<std::string> di_not_live_hi =
        run_b0_multiword_call(4, RtlMachineMode::kDi, /*upper_live_in=*/false, "");
    EXPECT_EQ(di_not_live_hi.size(), 2u);
    const std::vector<std::string> df_pos =
        run_b0_multiword_call(44, RtlMachineMode::kDf, /*upper_live_in=*/true, "");
    ASSERT_GE(df_pos.size(), 3u);
    EXPECT_EQ(df_pos[0], "(set (reg:DF 44 $f12) (reg:DF 44 $f12))");
    const std::vector<std::string> df_clobber_hi = run_b0_multiword_call(
        44, RtlMachineMode::kDf, /*upper_live_in=*/true, "(set (reg:SI 45 $f13) (const_int 0))");
    EXPECT_EQ(df_clobber_hi.size(), 3u);
    EXPECT_NE(df_clobber_hi[0], "(set (reg:DF 44 $f12) (reg:DF 44 $f12))");
  }
  // Caller-save store placement (`caller-save.c:436-463`): restored call-arg
  // self-moves are inserted AHEAD of contiguous immediately-preceding
  // caller-save stack stores of disjoint call-clobbered registers (positive),
  // whereas a store carrying `(REG_DEAD ...)` on its source is NOT crossed
  // (negative).
  {
    auto run_caller_save_order = [&](bool store_has_reg_dead) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kSched2;
      cfg.sideband.basic_block_live_at_start = {{0, {44, 45, 42, 29, 31}},
                                                {1, {44, 45, 42, 29, 31}}};
      cfg.rpo_blocks.resize(2);
      auto& b0 = cfg.rpo_blocks[0];
      b0.id = 0;
      b0.successors = {1};
      b0.AddPatternOnly("(set (reg:DF 44 $f12) (mem:DF (reg:SI 4 a0)))");
      b0.AddPatternOnly("(set (reg:DF 34 $f2) (plus:DF (reg:DF 44 $f12) (reg:DF 44 $f12)))");
      b0.SyncRtlInsnsFromInstructions();

      auto& b1 = cfg.rpo_blocks[1];
      b1.id = 1;
      b1.has_label = true;
      b1.predecessors = {0};
      b1.AddPatternOnly(
          store_has_reg_dead
              ? "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SF 42 $f10)) "
                "(expr_list:REG_DEAD (reg:SF 42 $f10) (nil))"
              : "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SF 42 $f10))");
      b1.AddPatternOnly(
          "(parallel[ (set (reg:DF 32 $f0) (call (mem:SI (symbol_ref:SI (\"sqrt\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
      b1.AddPatternOnly("(set (reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 48))))");
      b1.AddPatternOnly("(use (reg/i:DF 32 $f0))");
      b1.SyncRtlInsnsFromInstructions();
      b1.rtl_insns[1].has_explicit_call_fusage = true;
      b1.rtl_insns[1].call_fusage = {RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kDf, 44))};
      RestoreDeletedNoopMoves(&cfg, o2_prof, DeletionStage::kSched2PreSchedule);
      return cfg.rpo_blocks[1].instructions;
    };
    const std::vector<std::string> pos = run_caller_save_order(/*store_has_reg_dead=*/false);
    ASSERT_EQ(pos.size(), 5u);
    EXPECT_EQ(
        pos[0],
        "(set (reg:DF 44 $f12) (reg:DF 44 $f12)) (expr_list:REG_DEAD (reg:DF 44 $f12) (nil))");
    EXPECT_EQ(pos[1], "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SF 42 $f10))");

    const std::vector<std::string> neg = run_caller_save_order(/*store_has_reg_dead=*/true);
    ASSERT_EQ(neg.size(), 5u);
    EXPECT_NE(neg[0].find("REG_DEAD (reg:SF 42 $f10)"), std::string::npos);
    EXPECT_EQ(
        neg[1],
        "(set (reg:DF 44 $f12) (reg:DF 44 $f12)) (expr_list:REG_DEAD (reg:DF 44 $f12) (nil))");
  }
}

}  // namespace
}  // namespace rom_nom_nom::lifter::post_reload_noop_model
