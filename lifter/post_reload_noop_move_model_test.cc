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

}  // namespace
}  // namespace rom_nom_nom::lifter::post_reload_noop_model
