#include "lifter/reorg_model.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gtest/gtest.h"
#include "lifter/rtl_cfg_utils.h"

namespace rom_nom_nom::lifter {
namespace {

RtlExpr MustParse(std::string_view sexpr) {
  auto parsed = ParsePatternAndNotes(sexpr);
  EXPECT_TRUE(parsed.ok()) << sexpr;
  return parsed.ok() ? parsed->pattern : RtlExpr::MakeNil();
}

RtlBasicBlock MakeBlock(uint32_t id, bool has_label, std::vector<std::string> insns,
                        std::vector<size_t> succs = {}, bool has_trailing_barrier = false) {
  RtlBasicBlock blk;
  blk.id = id;
  blk.has_label = has_label;
  blk.instructions = std::move(insns);
  blk.successors = std::move(succs);
  blk.has_trailing_barrier = has_trailing_barrier;
  return blk;
}

TEST(ReorgModelTest, MipsDelaySlotEligibilityAcrossIsaKindsAndAnnulModes) {
  const RtlExpr add_si = MustParse("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))");

  // MIPS1 vs MIPS2 annul modes (`mips.md:125-138`):
  // - kNormal: eligible for branch, jump, non-abicalls call; ineligible for abicalls call.
  // - kAnnulTrue: always `(nil)` on MIPS.
  // - kAnnulFalse: eligible ONLY for MIPS2+ branches (`branch_likely == "yes"`).
  EXPECT_TRUE(IsEligibleForMipsDelaySlot(
      add_si, MipsDelaySlotOptions{.mips_isa = 1,
                                   .kind = MipsDelaySlotKind::kBranch,
                                   .annul_mode = MipsDelaySlotAnnulMode::kNormal}));
  EXPECT_TRUE(IsEligibleForMipsDelaySlot(
      add_si, MipsDelaySlotOptions{.mips_isa = 1,
                                   .kind = MipsDelaySlotKind::kJump,
                                   .annul_mode = MipsDelaySlotAnnulMode::kNormal}));
  EXPECT_TRUE(IsEligibleForMipsDelaySlot(
      add_si, MipsDelaySlotOptions{.mips_isa = 1,
                                   .abicalls = false,
                                   .kind = MipsDelaySlotKind::kCall,
                                   .annul_mode = MipsDelaySlotAnnulMode::kNormal}));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(
      add_si, MipsDelaySlotOptions{.mips_isa = 1,
                                   .abicalls = true,
                                   .kind = MipsDelaySlotKind::kCall,
                                   .annul_mode = MipsDelaySlotAnnulMode::kNormal}));

  EXPECT_FALSE(IsEligibleForMipsDelaySlot(
      add_si, MipsDelaySlotOptions{.mips_isa = 2,
                                   .kind = MipsDelaySlotKind::kBranch,
                                   .annul_mode = MipsDelaySlotAnnulMode::kAnnulTrue}));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(
      add_si, MipsDelaySlotOptions{.mips_isa = 1,
                                   .kind = MipsDelaySlotKind::kBranch,
                                   .annul_mode = MipsDelaySlotAnnulMode::kAnnulFalse}));
  EXPECT_TRUE(IsEligibleForMipsDelaySlot(
      add_si, MipsDelaySlotOptions{.mips_isa = 2,
                                   .kind = MipsDelaySlotKind::kBranch,
                                   .annul_mode = MipsDelaySlotAnnulMode::kAnnulFalse}));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(
      add_si, MipsDelaySlotOptions{.mips_isa = 2,
                                   .kind = MipsDelaySlotKind::kJump,
                                   .annul_mode = MipsDelaySlotAnnulMode::kAnnulFalse}));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(
      add_si, MipsDelaySlotOptions{.mips_isa = 2,
                                   .kind = MipsDelaySlotKind::kCall,
                                   .annul_mode = MipsDelaySlotAnnulMode::kAnnulFalse}));
}

TEST(ReorgModelTest, MipsDelaySlotEligibilityPositiveAndNegativePatterns) {
  const MipsDelaySlotOptions mips1_o32{.gp64 = false, .fp64 = false, .mips_isa = 1};
  const MipsDelaySlotOptions mips3_64{.gp64 = true, .fp64 = true, .mips_isa = 2};

  // Positive 1-insn `dslot == no && length == 1` patterns.
  EXPECT_TRUE(
      IsEligibleForMipsDelaySlot(MustParse("(set (reg:SI 2 v0) (const_int 65535))"), mips1_o32));
  EXPECT_TRUE(
      IsEligibleForMipsDelaySlot(MustParse("(set (reg:SI 2 v0) (const_int 65536))"), mips1_o32));
  EXPECT_TRUE(IsEligibleForMipsDelaySlot(
      MustParse("(set (reg:SI 2 v0) (high:SI (symbol_ref:SI (\"g_var\"))))"), mips1_o32));
  EXPECT_TRUE(IsEligibleForMipsDelaySlot(
      MustParse("(set (reg:SI 2 v0) (lo_sum:SI (reg:SI 2 v0) (symbol_ref:SI (\"g_var\"))))"),
      mips1_o32));
  EXPECT_TRUE(IsEligibleForMipsDelaySlot(
      MustParse("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 4 a0))"),
      mips1_o32));
  EXPECT_TRUE(IsEligibleForMipsDelaySlot(
      MustParse("(set (reg:SF 32 $f0) (float_truncate:SF (reg:DF 34 $f2)))"), mips1_o32));
  EXPECT_TRUE(IsEligibleForMipsDelaySlot(
      MustParse("(set (reg:SI 2 v0) (le:SI (reg:SI 4 a0) (const_int 10)))"), mips1_o32));

  // `config/mips/mips.c:563-592` (`#if 0` in `simple_memory_operand`) and
  // `config/mips/mips.md:3290-3300`: symbolic stores are never `length == 1`
  // delay-slot eligible in GCC 2.7.2, even under `-G 8`.
  const RtlExpr sym_store = MustParse("(set (mem:SI (symbol_ref:SI (\"g_sdata\"))) (reg:SI 4 a0))");
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(sym_store, mips1_o32));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(
      sym_store,
      MakeMipsDelaySlotOptions(
          CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-G", "8"}},
          MipsDelaySlotKind::kCall)));

  // Negative cases: loads (`dslot == yes`), HI/LO/FPSW, xfer, multi-insn templates,
  // calls, branches, parallels, unspecs, 2-word immediates, DI/DF on 32-bit.
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(
      MustParse("(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))"),
      mips1_o32));
  EXPECT_FALSE(
      IsEligibleForMipsDelaySlot(MustParse("(set (reg:SI 2 v0) (reg:SI 65 lo))"), mips1_o32));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(
      MustParse("(set (reg:CC 67 $fcc0) (lt:CC (reg:SF 32 $f0) (reg:SF 34 $f2)))"), mips1_o32));
  EXPECT_FALSE(
      IsEligibleForMipsDelaySlot(MustParse("(set (reg:SI 2 v0) (reg:SF 32 $f0))"), mips1_o32));
  EXPECT_FALSE(
      IsEligibleForMipsDelaySlot(MustParse("(set (reg:SF 32 $f0) (reg:SI 2 v0))"), mips1_o32));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(
      MustParse("(set (reg:DF 32 $f0) (float:DF (reg:SI 4 a0)))"), mips1_o32));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(MustParse("(set (reg:SI 2 v0) (const_int 305419896))"),
                                          mips1_o32));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(
      MustParse("(set (reg:SI 2 v0) (symbol_ref:SI (\"g_var\")))"), mips1_o32));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(
      MustParse("(set (reg:SI 2 v0) (ge:SI (reg:SI 4 a0) (reg:SI 5 a1)))"), mips1_o32));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(MustParse("(parallel[ (return) (use (reg:SI 31 ra)) ] )"),
                                          mips1_o32));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(
      MustParse("(call (mem:QI (symbol_ref:SI (\"foo\"))) (const_int 16))"), mips1_o32));
  EXPECT_FALSE(
      IsEligibleForMipsDelaySlot(MustParse("(unspec_volatile [(const_int 0)] 0)"), mips1_o32));

  // `DImode` / `DFmode` store eligibility respects `gp64` / `fp64`
  // (`config/mips/mips.md:3037-3072, 3497-3525`, `insn-attrtab.c:74-146`).
  const MipsDelaySlotOptions mips3_fp64_only{.gp64 = false, .fp64 = true, .mips_isa = 3};
  const RtlExpr di_move = MustParse("(set (reg:DI 2 v0) (reg:DI 4 a0))");
  const RtlExpr df_store = MustParse("(set (mem:DF (reg:SI 4 a0)) (reg:DF 32 $f0))");
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(di_move, mips1_o32));
  EXPECT_TRUE(IsEligibleForMipsDelaySlot(di_move, mips3_64));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(df_store, mips1_o32));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(df_store, mips3_64));
  EXPECT_TRUE(IsEligibleForMipsDelaySlot(df_store, mips3_fp64_only));
}

TEST(ReorgModelTest, MostlyTrueJumpScoreMatchesReorgHeuristics) {
  // Condition heuristics (`reorg.c:1401-1429`):
  const RtlExpr beq_reg =
      MustParse("(set (pc) (if_then_else (eq (reg:SI 4 a0) (reg:SI 5 a1)) (label_ref L1) (pc)))");
  const RtlExpr bne_reg =
      MustParse("(set (pc) (if_then_else (ne (reg:SI 4 a0) (reg:SI 5 a1)) (label_ref L1) (pc)))");
  const RtlExpr bltz =
      MustParse("(set (pc) (if_then_else (lt (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))");
  const RtlExpr bgez =
      MustParse("(set (pc) (if_then_else (ge (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))");
  const RtlExpr blt_reg =
      MustParse("(set (pc) (if_then_else (lt (reg:SI 4 a0) (reg:SI 5 a1)) (label_ref L1) (pc)))");
  const RtlExpr flipped_eq =
      MustParse("(set (pc) (if_then_else (eq (reg:SI 4 a0) (const_int 0)) (pc) (label_ref L1)))");

  // `EQ` -> 0 even on backward branch; `NE` -> 1 even on forward branch.
  EXPECT_EQ(MostlyTrueJumpScore(beq_reg, /*block_b=*/3, /*target_b=*/1), 0);
  EXPECT_EQ(MostlyTrueJumpScore(bne_reg, /*block_b=*/1, /*target_b=*/3), 1);
  // Flipped `(if_then_else (eq ...) (pc) (label_ref))` reverses to `NE` -> 1.
  EXPECT_EQ(MostlyTrueJumpScore(flipped_eq, /*block_b=*/1, /*target_b=*/3), 1);
  // Signed vs 0: `LT 0` -> 0, `GE 0` -> 1.
  EXPECT_EQ(MostlyTrueJumpScore(bltz, /*block_b=*/3, /*target_b=*/1), 0);
  EXPECT_EQ(MostlyTrueJumpScore(bgez, /*block_b=*/1, /*target_b=*/3), 1);
  // Non-zero `LT` falls through to backward (1) vs forward (0).
  EXPECT_EQ(MostlyTrueJumpScore(blt_reg, /*block_b=*/3, /*target_b=*/1), 1);
  EXPECT_EQ(MostlyTrueJumpScore(blt_reg, /*block_b=*/1, /*target_b=*/3), 0);

  // CFG-aware loop notes (`reorg.c:1359-1373`):
  // `NOTE_INSN_LOOP_BEG` before target -> 2; `NOTE_INSN_LOOP_VTOP` at target -> 1.
  RtlControlFlowGraph loop_cfg;
  loop_cfg.rpo_blocks = {
      MakeBlock(0, false, {"(note NOTE_INSN_LOOP_BEG)"}, {1}),
      MakeBlock(1, true, {"(set (reg:SI 2 v0) (const_int 0))", beq_reg.ToGccPrintRtlString()},
                {1, 2}),
      MakeBlock(2, true,
                {"(note NOTE_INSN_LOOP_VTOP)", "(set (reg:SI 3 v1) (const_int 1))",
                 "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
  };
  EXPECT_EQ(MostlyTrueJumpScore(loop_cfg, /*block_b=*/1, beq_reg, /*target_b=*/1), 2);
  EXPECT_EQ(MostlyTrueJumpScore(loop_cfg, /*block_b=*/1, beq_reg, /*target_b=*/2), 1);

  // `reorg.c:1344-1351` (`LABEL_OUTSIDE_LOOP_P`, `(label_ref/s ...)`): returns
  // `-1` on either `if_then_else` arm before loop notes, `rare_destination`, or
  // `NE` condition heuristics.
  const RtlExpr bne_loop_exit =
      MustParse("(set (pc) (if_then_else (ne (reg:SI 4 a0) (reg:SI 5 a1)) (label_ref/s L1) (pc)))");
  const RtlExpr beq_flipped_exit =
      MustParse("(set (pc) (if_then_else (eq (reg:SI 4 a0) (const_int 0)) (pc) (label_ref/s L1)))");
  EXPECT_EQ(MostlyTrueJumpScore(bne_loop_exit, /*block_b=*/1, /*target_b=*/3), -1);
  EXPECT_EQ(MostlyTrueJumpScore(beq_flipped_exit, /*block_b=*/1, /*target_b=*/3), -1);
  EXPECT_EQ(MostlyTrueJumpScore(loop_cfg, /*block_b=*/1, bne_loop_exit, /*target_b=*/1), -1);
  EXPECT_EQ(MostlyTrueJumpScore(loop_cfg, /*block_b=*/1, bne_loop_exit, /*target_b=*/2), -1);

  // `reorg.c:1444-1448` + `jump.c:2983`: bare `(return)` scores 1, while MIPS
  // `return_internal` `PARALLEL` is not unwrapped by `condjump_in_parallel_p`
  // and returns 0.
  EXPECT_EQ(MostlyTrueJumpScore(MustParse("(return)"), /*block_b=*/1, /*target_b=*/3), 1);
  EXPECT_EQ(MostlyTrueJumpScore(MustParse("(parallel[ (return) (use (reg:SI 31 ra)) ] )"),
                                /*block_b=*/1, /*target_b=*/3),
            0);

  // CFG-aware `rare_destination` (`reorg.c:1300-1325, 1379-1391`):
  // 1. Non-simple epilogue falling off end of function (`successors = {}`, no
  //    `return_internal`) -> `rare_fallthrough = 1` vs `rare_dest = 0` => 1.
  RtlControlFlowGraph falloff_cfg;
  falloff_cfg.rpo_blocks = {
      MakeBlock(0, false, {beq_reg.ToGccPrintRtlString()}, {2, 1}),
      MakeBlock(1, false, {"(use (reg/i:SI 2 v0))"}, {}),
      MakeBlock(2, true, {"(set (reg:SI 2 v0) (const_int 1))", "(set (pc) (label_ref L1))"}, {3}),
      MakeBlock(3, true, {"(set (reg:SI 2 v0) (const_int 2))"}, {}),
  };
  EXPECT_EQ(MostlyTrueJumpScore(falloff_cfg, /*block_b=*/0, beq_reg, /*target_b=*/2), 1);

  // 2. Post-call noreturn barrier (`has_trailing_barrier = true`, `successors = {}`)
  //    -> `rare_fallthrough = 2` (`reorg.c:1304-1309`) vs `rare_dest = 0` => 2.
  RtlControlFlowGraph barrier_cfg = falloff_cfg;
  barrier_cfg.rpo_blocks[1].instructions = {
      "(call (mem:QI (symbol_ref:SI (\"abort\"))) (const_int 0))"};
  barrier_cfg.rpo_blocks[1].has_trailing_barrier = true;
  EXPECT_EQ(MostlyTrueJumpScore(barrier_cfg, /*block_b=*/0, beq_reg, /*target_b=*/2), 2);

  // 3. Negative case: MIPS `return_internal` `PARALLEL` fallthrough
  //    (`config/mips/mips.md:5934-5941`) -> `rare_fallthrough = 0`
  //    (`reorg.c:1311, 1317`), so diff is 0 and `EQ` scores 0.
  RtlControlFlowGraph mips_ret_cfg = falloff_cfg;
  mips_ret_cfg.rpo_blocks[1].instructions = {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"};
  EXPECT_EQ(MostlyTrueJumpScore(mips_ret_cfg, /*block_b=*/0, beq_reg, /*target_b=*/2), 0);
}

TEST(ReorgModelTest, PatternMayTrapForReorgMatchesRtlanalMayTrapP) {
  // Non-trapping patterns: integer ALU, FP register move, stack/symbol MEM.
  EXPECT_FALSE(PatternMayTrapForReorg(
      MustParse("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 4)))")));
  EXPECT_FALSE(PatternMayTrapForReorg(MustParse("(set (reg:SF 32 $f0) (reg:SF 34 $f2))")));
  EXPECT_FALSE(PatternMayTrapForReorg(
      MustParse("(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))")));
  EXPECT_FALSE(PatternMayTrapForReorg(
      MustParse("(set (reg:SI 2 v0) (mem:SI (symbol_ref:SI (\"g_val\"))))")));

  // Trapping patterns: general pointer MEM, div/mod, FP arithmetic, unspec_volatile.
  EXPECT_TRUE(PatternMayTrapForReorg(MustParse("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))")));
  EXPECT_TRUE(PatternMayTrapForReorg(
      MustParse("(set (reg:SI 2 v0) (div:SI (reg:SI 4 a0) (reg:SI 5 a1)))")));
  EXPECT_TRUE(PatternMayTrapForReorg(
      MustParse("(set (reg:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 34 $f2)))")));
  EXPECT_TRUE(PatternMayTrapForReorg(MustParse("(set (reg:DF 32 $f0) (sqrt:DF (reg:DF 34 $f2)))")));
  EXPECT_TRUE(PatternMayTrapForReorg(MustParse("(unspec_volatile [(const_int 0)] 0)")));
}

TEST(ReorgModelTest, RegDeadConstZeroAndUseClobberBlockHelpers) {
  auto zero_dead = ParsePatternAndNotes(
      "(set (reg:SI 2 v0) (reg:SI 4 a0)) (expr_list:REG_DEAD (const_int 0) (nil))");
  ASSERT_TRUE(zero_dead.ok());
  EXPECT_TRUE(HasRegDeadConstZeroNote(*zero_dead));

  auto reg_dead = ParsePatternAndNotes(
      "(set (reg:SI 2 v0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  ASSERT_TRUE(reg_dead.ok());
  EXPECT_FALSE(HasRegDeadConstZeroNote(*reg_dead));

  const RtlBasicBlock use_only =
      MakeBlock(0, false, {"(note NOTE_INSN_LOOP_END)", "(use (reg/i:SI 2 v0))"});
  EXPECT_TRUE(BlockHasOnlyUseOrClobberInsns(use_only, /*skip_notes=*/true));
  EXPECT_FALSE(BlockHasOnlyUseOrClobberInsns(use_only, /*skip_notes=*/false));
  EXPECT_TRUE(BlockStartsWithUseOrClobberInsn(use_only));

  const RtlBasicBlock mixed =
      MakeBlock(1, false, {"(use (reg/i:SI 2 v0))", "(set (reg:SI 3 v1) (const_int 1))"});
  EXPECT_FALSE(BlockHasOnlyUseOrClobberInsns(mixed));
  EXPECT_TRUE(BlockStartsWithUseOrClobberInsn(mixed));

  const RtlBasicBlock empty = MakeBlock(2, false, {});
  EXPECT_FALSE(BlockHasOnlyUseOrClobberInsns(empty));
  EXPECT_FALSE(BlockStartsWithUseOrClobberInsn(empty));
}

TEST(ReorgModelTest, RunsDbrScheduleAndMakeMipsDelaySlotOptionsFollowProfileFlags) {
  EXPECT_FALSE(RunsDbrSchedule(CompilationProfile{.optimize_level = 0}));
  EXPECT_TRUE(RunsDbrSchedule(CompilationProfile{.optimize_level = 1}));
  EXPECT_TRUE(RunsDbrSchedule(CompilationProfile{.optimize_level = 2}));
  EXPECT_FALSE(
      RunsDbrSchedule(CompilationProfile{.optimize_level = 2, .c_flags = {"-fno-delayed-branch"}}));
  EXPECT_TRUE(
      RunsDbrSchedule(CompilationProfile{.optimize_level = 0, .c_flags = {"-O1", "-mips1"}}));
  EXPECT_FALSE(RunsDbrSchedule(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O0", "-fdelayed-branch"}}));

  const MipsDelaySlotOptions mips1_sdata = MakeMipsDelaySlotOptions(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-G", "8"}},
      MipsDelaySlotKind::kJump);
  EXPECT_EQ(mips1_sdata.mips_isa, 1);
  EXPECT_FALSE(mips1_sdata.abicalls);
  EXPECT_EQ(mips1_sdata.kind, MipsDelaySlotKind::kJump);

  const MipsDelaySlotOptions abicalls_64 = MakeMipsDelaySlotOptions(
      CompilationProfile{.optimize_level = 2,
                         .c_flags = {"-O2", "-mips2", "-mabicalls", "-mgp64", "-mfp64"}},
      MipsDelaySlotKind::kCall);
  EXPECT_EQ(abicalls_64.mips_isa, 2);
  EXPECT_TRUE(abicalls_64.abicalls);
  EXPECT_TRUE(abicalls_64.gp64);
  EXPECT_TRUE(abicalls_64.fp64);
}

TEST(ReorgModelTest, CanonicalLabelTokenAndFindSharedUseBridgeTarget) {
  RtlControlFlowGraph bridge_cfg;
  bridge_cfg.rpo_blocks = {
      MakeBlock(
          0, false,
          {"(set (reg/i:SI 2 v0) (reg:SI 6 a2))",
           "(sequence [(jump_insn/u (set (pc) (if_then_else (ne:SI (reg/i:SI 2 v0) (reg:SI 4 a0)) "
           "(label_ref L1) (pc)))) (insn/s (set (reg/i:SI 2 v0) (const_int 0)))])"},
          {4, 1}),
      MakeBlock(1, false,
                {"(sequence [(jump_insn/u (set (pc) (if_then_else (ne:SI (reg:SI 5 a1) "
                 "(const_int 0)) (label_ref L0) (pc)))) "
                 "(insn/s (set (reg/i:SI 2 v0) (const_int 0)))])"},
                {3, 2}),
      MakeBlock(2, false,
                {"(set (reg:SI 8 t0) (const_int 1))",
                 "(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 8 t0)))"},
                {3}),
      MakeBlock(3, true, {"(use (reg/i:SI 2 v0))"}, {4}),
      MakeBlock(4, true, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
  };
  EXPECT_EQ(CanonicalLabelTokenForBlock(bridge_cfg, 3), "L0");
  EXPECT_EQ(CanonicalLabelTokenForBlock(bridge_cfg, 4), "L1");

  const auto preds = BuildPredecessors(bridge_cfg);
  EXPECT_EQ(FindSharedUseBridgeTarget(bridge_cfg, preds, /*pred_b=*/2), 3u);
  EXPECT_EQ(FindSharedUseBridgeTarget(bridge_cfg, preds, /*pred_b=*/0), std::nullopt);

  // Negative: differing stolen delay-slot patterns across bridge must not match.
  RtlControlFlowGraph mismatched_slot_cfg = bridge_cfg;
  mismatched_slot_cfg.rpo_blocks[0].instructions[1] =
      "(sequence [(jump_insn/u (set (pc) (if_then_else (ne:SI (reg/i:SI 2 v0) (reg:SI 4 a0)) "
      "(label_ref L1) (pc)))) (insn/s (set (reg/i:SI 2 v0) (const_int 1)))])";
  EXPECT_EQ(FindSharedUseBridgeTarget(mismatched_slot_cfg, preds, /*pred_b=*/2), std::nullopt);

  // Negative: bridge containing an active instruction (not USE/CLOBBER-only) must not match.
  RtlControlFlowGraph active_bridge_cfg = bridge_cfg;
  active_bridge_cfg.rpo_blocks[3].instructions.push_back("(set (reg:SI 3 v1) (const_int 9))");
  EXPECT_EQ(FindSharedUseBridgeTarget(active_bridge_cfg, preds, /*pred_b=*/2), std::nullopt);
}

TEST(ReorgModelTest, StopSearchAndBackwardAndThreadDelaySlotFillability) {
  EXPECT_TRUE(IsReorgStopSearchPattern(MustParse("(set (pc) (label_ref L0))")));
  EXPECT_TRUE(IsReorgStopSearchPattern(MustParse("(barrier)")));
  EXPECT_TRUE(
      IsReorgStopSearchPattern(MustParse("(sequence [(jump_insn (set (pc) (label_ref L0))) "
                                         "(insn (set (reg:SI 2 v0) (const_int 1)))])")));
  EXPECT_FALSE(IsReorgStopSearchPattern(
      MustParse("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))")));

  const MipsDelaySlotOptions mips1_branch = MakeMipsDelaySlotOptions(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}},
      MipsDelaySlotKind::kBranch);
  const MipsDelaySlotOptions mips2_branch = MakeMipsDelaySlotOptions(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}},
      MipsDelaySlotKind::kBranch);
  const MipsDelaySlotOptions mips1_jump = MakeMipsDelaySlotOptions(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}},
      MipsDelaySlotKind::kJump);

  const RtlExpr beq_a0 = MustParse(
      "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");

  // Backward scan: independent set before branch is fillable; dependent set or load-only is not.
  const RtlBasicBlock fillable_blk = MakeBlock(
      0, false, {"(set (reg:SI 2 v0) (const_int 1))", beq_a0.ToGccPrintRtlString()}, {2, 1});
  EXPECT_TRUE(HasBackwardSimpleDelaySlotCandidate(fillable_blk, beq_a0, mips1_branch));

  const RtlBasicBlock dep_blk = MakeBlock(
      0, false,
      {"(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))", beq_a0.ToGccPrintRtlString()},
      {2, 1});
  EXPECT_FALSE(HasBackwardSimpleDelaySlotCandidate(dep_blk, beq_a0, mips1_branch));

  const RtlBasicBlock load_blk = MakeBlock(
      0, false, {"(set (reg:SI 2 v0) (mem:SI (reg:SI 5 a1)))", beq_a0.ToGccPrintRtlString()},
      {2, 1});
  EXPECT_FALSE(HasBackwardSimpleDelaySlotCandidate(load_blk, beq_a0, mips1_branch));

  // Thread scan: own target starting with load + independent eligible store:
  // - Jump can steal the store (`kJump`, `own_thread == true`).
  // - MIPS1 non-annulled branch cannot steal a memory store (`allow_annul_false == false`).
  // - MIPS2 branch with `allow_annul_false == true` can annul-steal the store.
  RtlControlFlowGraph thread_cfg;
  thread_cfg.rpo_blocks = {
      dep_blk,
      MakeBlock(1, false,
                {"(set (reg:SI 6 a2) (mem:SI (reg:SI 5 a1)))",
                 "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
      MakeBlock(2, true,
                {"(set (reg:SI 7 a3) (mem:SI (reg:SI 5 a1)))",
                 "(set (mem:SI (reg:SI 6 a2)) (reg:SI 2 v0))",
                 "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                {}),
  };
  const auto preds = BuildPredecessors(thread_cfg);
  EXPECT_FALSE(CanThreadSupplyDelaySlot(thread_cfg, preds, /*start_b=*/1, /*jumper_b=*/0,
                                        mips1_branch, /*allow_annul_false=*/true));
  // In block 2, the store conflicts with the earlier load via memory-write-after-read,
  // so neither jump nor branch can hoist it past the load.
  EXPECT_FALSE(
      CanThreadSupplyDelaySlot(thread_cfg, preds, /*start_b=*/2, /*jumper_b=*/0, mips1_jump));

  // When block 2 starts directly with a memory store, jump and MIPS2 annulled branch can steal it,
  // while MIPS1 non-annulled branch cannot.
  thread_cfg.rpo_blocks[2].instructions.erase(thread_cfg.rpo_blocks[2].instructions.begin());
  EXPECT_TRUE(
      CanThreadSupplyDelaySlot(thread_cfg, preds, /*start_b=*/2, /*jumper_b=*/0, mips1_jump));
  EXPECT_FALSE(CanThreadSupplyDelaySlot(thread_cfg, preds, /*start_b=*/2, /*jumper_b=*/0,
                                        mips1_branch, /*allow_annul_false=*/false));
  EXPECT_TRUE(CanThreadSupplyDelaySlot(thread_cfg, preds, /*start_b=*/2, /*jumper_b=*/0,
                                       mips2_branch, /*allow_annul_false=*/true));

  // `HasAnyUnfilledTrivialSimpleDelaySlot`: true while block 2's store sits unfilled
  // before `return`, false once block 2's `return` is packed, and true again once
  // block 0 gets an independent set before its unfilled branch.
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  EXPECT_TRUE(HasAnyUnfilledTrivialSimpleDelaySlot(thread_cfg, o2_mips1));
  thread_cfg.rpo_blocks[2].instructions = {
      "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
      "(insn (set (mem:SI (reg:SI 6 a2)) (reg:SI 2 v0)))])"};
  EXPECT_FALSE(HasAnyUnfilledTrivialSimpleDelaySlot(thread_cfg, o2_mips1));
  // A forward target (`cur_b > jumper_b`) with a leading non-`in_struct`
  // `SEQUENCE` had its slot insn sitting first in `.11.jump2`, whereas a
  // backward target (`cur_b <= jumper_b`) or an `in_struct` eager `SEQUENCE`
  // stops the search.
  EXPECT_TRUE(
      CanThreadSupplyDelaySlot(thread_cfg, preds, /*start_b=*/2, /*jumper_b=*/0, mips1_jump));
  EXPECT_FALSE(
      CanThreadSupplyDelaySlot(thread_cfg, preds, /*start_b=*/2, /*jumper_b=*/2, mips1_jump));
  thread_cfg.rpo_blocks[2].instructions = {
      "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
      "(label_ref L0) (pc)))) (insn/s (set (reg:SI 2 v0) (const_int 1)))])"};
  EXPECT_FALSE(
      CanThreadSupplyDelaySlot(thread_cfg, preds, /*start_b=*/2, /*jumper_b=*/0, mips1_jump));

  // `reg/v` (`REG_USERVAR_P`, `rtl.h:499`) is NOT volatile memory: an
  // independent `zero_extend` touching `reg/v` after a load in an owned thread
  // is still fillable, whereas a volatile memory load (`mem/v`, `rtl.h:538`)
  // blocks hoisting past it.
  thread_cfg.rpo_blocks[1].instructions = {
      "(set (reg/v:SI 3 v1) (mem/s:SI (plus:SI (reg/v:SI 4 a0) (const_int 4))))",
      "(set (reg:SI 2 v0) (zero_extend:SI (reg/v:HI 6 a2)))",
      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
  };
  EXPECT_TRUE(CanThreadSupplyDelaySlot(thread_cfg, preds, /*start_b=*/1, /*jumper_b=*/0,
                                       mips2_branch, /*allow_annul_false=*/true));
  thread_cfg.rpo_blocks[1].instructions[0] =
      "(set (reg/v:SI 3 v1) (mem/v:SI (plus:SI (reg/v:SI 4 a0) (const_int 4))))";
  EXPECT_FALSE(CanThreadSupplyDelaySlot(thread_cfg, preds, /*start_b=*/1, /*jumper_b=*/0,
                                        mips2_branch, /*allow_annul_false=*/true));

  thread_cfg.rpo_blocks[0] = fillable_blk;
  EXPECT_TRUE(HasAnyUnfilledTrivialSimpleDelaySlot(thread_cfg, o2_mips1));

  // Interior `CALL_INSN` (`reorg.c:348-353, 582-597, 2901-2955, 4330`):
  //   - Argument setup, non-volatile stack store (`sw`), and write to `CALL`'s
  //     `SET_DEST` (`v0`) before a direct `jal` are trivially fillable (`true`)
  //     because `include_delayed_effects = 0` ignores `(call (mem ...))` memory
  //     and `SET_DEST` of `CALL`.
  //   - Load (`dslot = yes`), volatile store (`mem/v`), `$ra` clobber conflict,
  //     and write to an indirect `jalr`'s target register (`v0`) are not (`false`).
  RtlControlFlowGraph call_cfg;
  call_cfg.rpo_blocks.resize(2);
  call_cfg.rpo_blocks[0].instructions = {
      "(set (reg:SI 4 a0) (reg/v:SI 17 s1))",
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16))) "
      "(clobber (reg:SI 31 ra)) ] )",
      "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L0) (pc)))",
  };
  call_cfg.rpo_blocks[0].successors = {1, 1};
  call_cfg.rpo_blocks[1].has_label = true;
  call_cfg.rpo_blocks[1].instructions = {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"};
  EXPECT_TRUE(HasAnyUnfilledTrivialSimpleDelaySlot(call_cfg, o2_mips1));

  // Positive: non-volatile stack store (`sw $t0, 16($sp)`) before direct `jal`.
  call_cfg.rpo_blocks[0].instructions[0] =
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 8 t0))";
  EXPECT_TRUE(HasAnyUnfilledTrivialSimpleDelaySlot(call_cfg, o2_mips1));

  // Positive: write to `CALL`'s `SET_DEST` (`$v0`) before direct `jal` (`reorg.c:587-590`).
  call_cfg.rpo_blocks[0].instructions[0] = "(set (reg:SI 2 v0) (reg/v:SI 17 s1))";
  EXPECT_TRUE(HasAnyUnfilledTrivialSimpleDelaySlot(call_cfg, o2_mips1));

  // Negative: load (`dslot = yes`) is ineligible for delay slot.
  call_cfg.rpo_blocks[0].instructions[0] = "(set (reg:SI 4 a0) (mem:SI (reg/v:SI 17 s1)))";
  EXPECT_FALSE(HasAnyUnfilledTrivialSimpleDelaySlot(call_cfg, o2_mips1));

  // Negative: volatile store (`mem/v`) conflicts with `CALL` bearer.
  call_cfg.rpo_blocks[0].instructions[0] =
      "(set (mem/v:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 8 t0))";
  EXPECT_FALSE(HasAnyUnfilledTrivialSimpleDelaySlot(call_cfg, o2_mips1));

  // Negative: explicit `(clobber (reg:SI 31 ra))` conflicts with trial reading/writing `$ra`.
  call_cfg.rpo_blocks[0].instructions[0] = "(set (reg:SI 4 a0) (reg:SI 31 ra))";
  EXPECT_FALSE(HasAnyUnfilledTrivialSimpleDelaySlot(call_cfg, o2_mips1));

  // Negative: write to indirect `jalr` target register (`$v0`) conflicts via `reorg.c:351`.
  call_cfg.rpo_blocks[0].instructions[0] = "(set (reg:SI 2 v0) (reg/v:SI 17 s1))";
  call_cfg.rpo_blocks[0].instructions[1] =
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (reg:SI 2 v0)) (const_int 16))) "
      "(clobber (reg:SI 31 ra)) ] )";
  EXPECT_FALSE(HasAnyUnfilledTrivialSimpleDelaySlot(call_cfg, o2_mips1));
}

TEST(ReorgModelTest, CanBackwardSimpleDelayScanPickSlotAtModelsUniquenessAndSdataAndNotes) {
  const CompilationProfile o2_g0{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-G", "0"}};
  const CompilationProfile o2_g8{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-G", "8"}};
  const MipsDelaySlotOptions branch_g0 =
      MakeMipsDelaySlotOptions(o2_g0, MipsDelaySlotKind::kBranch);
  const MipsDelaySlotOptions branch_g8 =
      MakeMipsDelaySlotOptions(o2_g8, MipsDelaySlotKind::kBranch);

  const auto slot_pn = ParsePatternAndNotes("(set (reg:SI 16 s0) (const_int 1))");
  ASSERT_TRUE(slot_pn.ok());
  const auto branch_pn = ParsePatternAndNotes(
      "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L0) (pc)))");
  ASSERT_TRUE(branch_pn.ok());

  // Intervening compare feeds the branch (`v0`), so `reorg.c:2901-2955` skips it
  // and selects `slot_pn` from index 0.
  const std::vector<std::string> skipped_cmp_blk = {
      "(set (reg:SI 2 v0) (lt:SI (reg:SI 4 a0) (const_int 10)))",
      "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L0) (pc)))",
  };
  EXPECT_TRUE(CanBackwardSimpleDelayScanPickSlotAt(skipped_cmp_blk, 0, 1, *slot_pn,
                                                   branch_pn->pattern, branch_g0));

  // Intervening independent ALU insn would be picked ahead of `slot_pn`.
  const std::vector<std::string> competing_alu_blk = {
      "(set (reg:SI 8 t0) (const_int 42))",
      "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L0) (pc)))",
  };
  EXPECT_FALSE(CanBackwardSimpleDelayScanPickSlotAt(competing_alu_blk, 0, 1, *slot_pn,
                                                    branch_pn->pattern, branch_g0));

  // `config/mips/mips.c:520-596` (`#if 0` at 563-592): symbolic stores are
  // always `length == 2` (`dslot`-ineligible) even under `-G 8`, whereas a
  // simple register-indirect store (`R`, `length == 1`) is delay-slot eligible
  // and blocks scanning past it.
  const std::vector<std::string> sym_store_blk = {
      "(set (mem:SI (symbol_ref:SI (\"g_flag\"))) (reg:SI 8 t0))",
      "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L0) (pc)))",
  };
  EXPECT_TRUE(CanBackwardSimpleDelayScanPickSlotAt(sym_store_blk, 0, 1, *slot_pn,
                                                   branch_pn->pattern, branch_g0));
  EXPECT_TRUE(CanBackwardSimpleDelayScanPickSlotAt(sym_store_blk, 0, 1, *slot_pn,
                                                   branch_pn->pattern, branch_g8));
  const std::vector<std::string> reg_store_blk = {
      "(set (mem:SI (reg:SI 9 t1)) (reg:SI 8 t0))",
      "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L0) (pc)))",
  };
  EXPECT_FALSE(CanBackwardSimpleDelayScanPickSlotAt(reg_store_blk, 0, 1, *slot_pn,
                                                    branch_pn->pattern, branch_g0));

  // Intervening pure reader carrying `REG_DEAD` on a register read by `slot_pn`
  // (`reorg.c:2283-2306`): rejected unless `allow_update_reg_dead_notes == true`.
  const auto slot_reads_a0 = ParsePatternAndNotes("(set (reg:SI 16 s0) (reg:SI 4 a0))");
  ASSERT_TRUE(slot_reads_a0.ok());
  const std::vector<std::string> dead_note_blk = {
      "(set (reg:SI 2 v0) (lt:SI (reg:SI 4 a0) (const_int 10))) (expr_list:REG_DEAD (reg:SI 4 a0) "
      "(nil))",
      "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L0) (pc)))",
  };
  EXPECT_FALSE(CanBackwardSimpleDelayScanPickSlotAt(dead_note_blk, 0, 1, *slot_reads_a0,
                                                    branch_pn->pattern, branch_g0,
                                                    /*allow_update_reg_dead_notes=*/false));
  EXPECT_TRUE(CanBackwardSimpleDelayScanPickSlotAt(dead_note_blk, 0, 1, *slot_reads_a0,
                                                   branch_pn->pattern, branch_g0,
                                                   /*allow_update_reg_dead_notes=*/true));

  // Intervening `USE`/`CLOBBER` is skipped before resource-conflict checks
  // (`reorg.c:2917-2918`), whereas a real insn reading `$s0` conflicts.
  const std::vector<std::string> use_clobber_blk = {
      "(use (reg/i:SI 16 s0))",
      "(clobber (reg:SI 16 s0))",
      "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L0) (pc)))",
  };
  EXPECT_TRUE(CanBackwardSimpleDelayScanPickSlotAt(use_clobber_blk, 0, 2, *slot_pn,
                                                   branch_pn->pattern, branch_g0));
  const std::vector<std::string> real_reader_blk = {
      "(set (reg:SI 9 t1) (plus:SI (reg:SI 16 s0) (const_int 1)))",
      "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L0) (pc)))",
  };
  EXPECT_FALSE(CanBackwardSimpleDelayScanPickSlotAt(real_reader_blk, 0, 1, *slot_pn,
                                                    branch_pn->pattern, branch_g0));

  // `slot_pn` carrying `REG_DEAD` on a register also read by an intervening
  // ineligible pure reader (`reorg.c:2922-2924`, `sched.c:3532-3610`):
  // rejected when `allow_update_reg_dead_notes == false`, accepted when `true`.
  const auto slot_dead_v1 = ParsePatternAndNotes(
      "(set (reg:SI 16 s0) (plus:SI (reg:SI 3 v1) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
  ASSERT_TRUE(slot_dead_v1.ok());
  const std::vector<std::string> pure_store_v1_blk = {
      "(set (mem:SI (symbol_ref:SI (\"g_flag\"))) (reg:SI 3 v1))",
      "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L0) (pc)))",
  };
  EXPECT_FALSE(CanBackwardSimpleDelayScanPickSlotAt(pure_store_v1_blk, 0, 1, *slot_dead_v1,
                                                    branch_pn->pattern, branch_g0,
                                                    /*allow_update_reg_dead_notes=*/false));
  EXPECT_TRUE(CanBackwardSimpleDelayScanPickSlotAt(pure_store_v1_blk, 0, 1, *slot_dead_v1,
                                                   branch_pn->pattern, branch_g0,
                                                   /*allow_update_reg_dead_notes=*/true));
}

bool TopLevelInsnHasRegNote(std::string_view insn_text, RtlMachineMode kind, int regno) {
  auto parsed = ParsePatternAndNotes(insn_text);
  if (!parsed.ok()) {
    return false;
  }
  for (const RtlRegNote& n : parsed->reg_notes) {
    if (n.kind == kind && n.datum.IsReg() && !n.datum.IsArgPointerReg() &&
        n.datum.RegNo() == regno) {
      return true;
    }
  }
  return false;
}

RtlBasicBlock MakeConstZeroTestBlock(uint32_t id, bool has_label, std::vector<std::string> insns,
                                     std::vector<size_t> succs) {
  RtlBasicBlock blk;
  blk.id = id;
  blk.has_label = has_label;
  blk.instructions = std::move(insns);
  blk.successors = std::move(succs);
  blk.SyncRtlInsnsFromInstructions();
  return blk;
}

TEST(ReorgModelTest, ResolvePostReloadConstZeroRegDeadNotesBasicAndMdAndLiveRangeDedup) {
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  // 1. Basic resolution with `sideband.reg_renumber` populated (`reorg.c:918-920`).
  {
    RtlControlFlowGraph unpacked_jump2;
    unpacked_jump2.pass = RtlPassKind::kJump2;
    unpacked_jump2.sideband.reg_renumber = {{72, 3}};
    unpacked_jump2.rpo_blocks = {
        MakeConstZeroTestBlock(0, false,
                               {
                                   "(set (reg:SI 3 v1) (plus:SI (reg:SI 4 a0) (const_int 1))) "
                                   "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                                   "(set (reg/i:SI 2 v0) (reg:SI 3 v1)) "
                                   "(expr_list:REG_DEAD (const_int 0) (nil))",
                                   "(use (reg/i:SI 2 v0))",
                                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                               },
                               {}),
    };
    ResolvePostReloadConstZeroRegDeadNotes(&unpacked_jump2);
    EXPECT_TRUE(TopLevelInsnHasRegNote(unpacked_jump2.rpo_blocks[0].instructions[1],
                                       RtlMachineMode::kRegDead, 3));
  }

  // 2. Single-MD vs multi-MD block proxy attribution (`hi`/`lo`).
  {
    RtlControlFlowGraph single_md_cfg;
    single_md_cfg.pass = RtlPassKind::kDbr;
    single_md_cfg.rpo_blocks = {
        MakeConstZeroTestBlock(
            0, false,
            {
                "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 hilo)) ] )",
                "(set (reg:SI 3 v1) (reg:SI 65 lo))",
                "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 6 a2))) "
                "(expr_list:REG_DEAD (const_int 0) (nil))",
                "(use (reg/i:SI 2 v0))",
            },
            {}),
    };
    ResolvePostReloadConstZeroRegDeadNotes(&single_md_cfg, o2_mips1);
    EXPECT_TRUE(TopLevelInsnHasRegNote(single_md_cfg.rpo_blocks[0].instructions[2],
                                       RtlMachineMode::kRegDead, 65));
    EXPECT_FALSE(TopLevelInsnHasRegNote(single_md_cfg.rpo_blocks[0].instructions[2],
                                        RtlMachineMode::kRegDead, 3));

    RtlControlFlowGraph multi_md_cfg;
    multi_md_cfg.pass = RtlPassKind::kDbr;
    multi_md_cfg.rpo_blocks = {
        MakeConstZeroTestBlock(
            0, false,
            {
                "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
                "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 hilo)) ] )",
                "(set (reg:SI 3 v1) (reg:SI 65 lo))",
                "(set (reg:SI 7 a3) (plus:SI (reg:SI 3 v1) (reg:SI 6 a2))) "
                "(expr_list:REG_DEAD (const_int 0) (nil))",
                "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 7 a3) (reg:SI 4 a0))) "
                "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 hilo)) ] )",
                "(set (reg/i:SI 2 v0) (reg:SI 65 lo))",
                "(use (reg/i:SI 2 v0))",
            },
            {}),
    };
    ResolvePostReloadConstZeroRegDeadNotes(&multi_md_cfg, o2_mips1);
    EXPECT_TRUE(TopLevelInsnHasRegNote(multi_md_cfg.rpo_blocks[0].instructions[2],
                                       RtlMachineMode::kRegDead, 3));
    EXPECT_FALSE(TopLevelInsnHasRegNote(multi_md_cfg.rpo_blocks[0].instructions[2],
                                        RtlMachineMode::kRegDead, 65));
  }

  // 3. Earlier attributed death in the same live range (`flow.c:2510-2554`) vs redefinition.
  {
    RtlControlFlowGraph dedup_cfg;
    dedup_cfg.pass = RtlPassKind::kSched2;
    dedup_cfg.rpo_blocks = {
        MakeConstZeroTestBlock(0, false,
                               {
                                   "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1))) "
                                   "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                                   "(set (mem:SI (reg:SI 5 a1)) (reg:SI 4 a0)) "
                                   "(expr_list:REG_DEAD (const_int 0) (nil))",
                                   "(use (reg/i:SI 2 v0))",
                                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                               },
                               {}),
    };
    ResolvePostReloadConstZeroRegDeadNotes(&dedup_cfg, o2_mips2);
    EXPECT_TRUE(TopLevelInsnHasRegNote(dedup_cfg.rpo_blocks[0].instructions[1],
                                       RtlMachineMode::kRegDead, 5))
        << dedup_cfg.rpo_blocks[0].instructions[1];
    EXPECT_FALSE(TopLevelInsnHasRegNote(dedup_cfg.rpo_blocks[0].instructions[1],
                                        RtlMachineMode::kRegDead, 4))
        << dedup_cfg.rpo_blocks[0].instructions[1];

    RtlControlFlowGraph redef_cfg;
    redef_cfg.pass = RtlPassKind::kSched2;
    redef_cfg.rpo_blocks = {
        MakeConstZeroTestBlock(0, false,
                               {
                                   "(set (reg:SI 3 v1) (plus:SI (reg:SI 4 a0) (const_int 1))) "
                                   "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                                   "(set (reg:SI 4 a0) (plus:SI (reg:SI 3 v1) (const_int 2))) "
                                   "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                                   "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 3))) "
                                   "(expr_list:REG_DEAD (const_int 0) (nil))",
                                   "(use (reg/i:SI 2 v0))",
                                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                               },
                               {}),
    };
    ResolvePostReloadConstZeroRegDeadNotes(&redef_cfg, o2_mips2);
    EXPECT_TRUE(TopLevelInsnHasRegNote(redef_cfg.rpo_blocks[0].instructions[2],
                                       RtlMachineMode::kRegDead, 4))
        << redef_cfg.rpo_blocks[0].instructions[2];
  }
}

TEST(ReorgModelTest, ResolvePostReloadConstZeroRegDeadNotesCrossBankFprDfSpanAndJump2Move) {
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // 1. Live vs dead cross-bank `"f"` FPR input reload (`reload1.c:5640-6679`).
  {
    RtlControlFlowGraph unpacked;
    unpacked.pass = RtlPassKind::kSched2;
    unpacked.rpo_blocks = {
        MakeConstZeroTestBlock(
            0, false,
            {
                "(set (reg:SF 62 $f30) (mem/u:SF (reg:SI 4 a0)))",
                "(set (reg:SF 16 s0) (mem/u:SF (reg:SI 5 a1)))",
                "(set (reg:SF 40 $f8) (reg:SF 16 s0))",
                "(set (reg:SF 62 $f30) (plus:SF (reg:SF 62 $f30) (reg:SF 40 $f8))) "
                "(expr_list:REG_DEAD (const_int 0) (nil))",
                "(set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
                "(const_int 16)))",
                "(set (mem:SF (reg:SI 4 a0)) (reg:SF 16 s0))",
                "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 62 $f30)))",
                "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
            },
            {}),
    };
    ResolvePostReloadConstZeroRegDeadNotes(&unpacked, o2_mips1);
    EXPECT_TRUE(TopLevelInsnHasRegNote(unpacked.rpo_blocks[0].instructions[3],
                                       RtlMachineMode::kRegDead, 62))
        << unpacked.rpo_blocks[0].instructions[3];
    EXPECT_FALSE(TopLevelInsnHasRegNote(unpacked.rpo_blocks[0].instructions[3],
                                        RtlMachineMode::kRegDead, 40))
        << unpacked.rpo_blocks[0].instructions[3];
  }
  {
    RtlControlFlowGraph unpacked;
    unpacked.pass = RtlPassKind::kSched2;
    unpacked.rpo_blocks = {
        MakeConstZeroTestBlock(
            0, false,
            {
                "(set (reg:SF 62 $f30) (mem/u:SF (reg:SI 4 a0)))",
                "(set (reg:SF 16 s0) (mem/u:SF (reg:SI 5 a1)))",
                "(set (reg:SF 40 $f8) (reg:SF 16 s0))",
                "(set (reg:SF 62 $f30) (plus:SF (reg:SF 62 $f30) (reg:SF 40 $f8))) "
                "(expr_list:REG_DEAD (const_int 0) (nil))",
                "(set (reg/i:SF 32 $f0) (reg:SF 62 $f30))",
                "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
            },
            {}),
    };
    ResolvePostReloadConstZeroRegDeadNotes(&unpacked, o2_mips1);
    EXPECT_TRUE(TopLevelInsnHasRegNote(unpacked.rpo_blocks[0].instructions[3],
                                       RtlMachineMode::kRegDead, 16))
        << unpacked.rpo_blocks[0].instructions[3];
  }

  // 2. Multi-word `DFmode` earlier death covers both `$f0` and `$f1` (`33`).
  {
    RtlControlFlowGraph unpacked_df;
    unpacked_df.pass = RtlPassKind::kSched2;
    unpacked_df.rpo_blocks = {
        MakeConstZeroTestBlock(
            0, false,
            {
                "(set (reg:DF 54 $f22) (mem/u:DF (reg:SI 5 a1)))",
                "(set (reg:DF 32 $f0) (mem/u:DF (plus:SI (reg:SI 5 a1) (const_int 8))))",
                "(set (reg:DF 6 a2) (reg:DF 32 $f0)) "
                "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))",
                "(set (reg:DF 54 $f22) (plus:DF (reg:DF 54 $f22) (reg:DF 32 $f0))) "
                "(expr_list:REG_DEAD (const_int 0) (nil))",
                "(set (reg:DF 54 $f22) (mult:DF (reg:DF 54 $f22) (reg:DF 52 $f20)))",
                "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 54 $f22)))",
            },
            {}),
    };
    ResolvePostReloadConstZeroRegDeadNotes(&unpacked_df, o2_mips1);
    EXPECT_FALSE(TopLevelInsnHasRegNote(unpacked_df.rpo_blocks[0].instructions[3],
                                        RtlMachineMode::kRegDead, 33))
        << unpacked_df.rpo_blocks[0].instructions[3];
  }

  // 3. `jump.c:452-458` consumed death in same `CODE_LABEL`-free run vs label barrier.
  {
    auto make_unpacked_jump2 = [](bool b1_has_label) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kJump2;
      cfg.rpo_blocks = {
          MakeConstZeroTestBlock(
              0, false,
              {
                  "(set (reg:SF 36 $f4) (reg:SF 7 a3))",
                  "(set (reg:SF 32 $f0) (minus:SF (reg:SF 32 $f0) (reg:SF 36 $f4))) "
                  "(expr_list:REG_DEAD (const_int 0) (nil))",
                  "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
                  "(label_ref L0) (pc)))",
              },
              {2, 1}),
          MakeConstZeroTestBlock(
              1, b1_has_label,
              {
                  "(set (reg:SF 7 a3) (reg:SF 34 $f2))",
                  "(set (reg:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 34 $f2)))",
              },
              {2}),
          MakeConstZeroTestBlock(2, true,
                                 {
                                     "(use (reg/i:SF 32 $f0))",
                                     "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                                 },
                                 {}),
      };
      return cfg;
    };
    RtlControlFlowGraph pos = make_unpacked_jump2(/*b1_has_label=*/false);
    ResolvePostReloadConstZeroRegDeadNotes(&pos, o2_mips1);
    EXPECT_TRUE(
        TopLevelInsnHasRegNote(pos.rpo_blocks[0].instructions[1], RtlMachineMode::kRegDead, 32))
        << pos.rpo_blocks[0].instructions[1];
    EXPECT_FALSE(
        TopLevelInsnHasRegNote(pos.rpo_blocks[0].instructions[1], RtlMachineMode::kRegDead, 7))
        << pos.rpo_blocks[0].instructions[1];

    RtlControlFlowGraph neg = make_unpacked_jump2(/*b1_has_label=*/true);
    ResolvePostReloadConstZeroRegDeadNotes(&neg, o2_mips1);
    EXPECT_TRUE(
        TopLevelInsnHasRegNote(neg.rpo_blocks[0].instructions[1], RtlMachineMode::kRegDead, 7))
        << neg.rpo_blocks[0].instructions[1];
  }
}

TEST(ReorgModelTest, ResolvePostReloadConstZeroRegDeadNotesSpillSlotUpgradeAndLiveStrip) {
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto make_spill_cfg = [](bool reload_slot_again_later) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 0;
    // Exhaust all callee-saved GPRs ($16..$23, $30) so `ClassifyPostReloadFrameSlots`
    // classifies the 8-byte-bucket big-endian slot `[sp+20]` as a proven reload spill slot.
    std::vector<std::string> insns = {
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 16 s0))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 17 s1))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 18 s2))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 19 s3))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 20 s4))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 21 s5))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 22 s6))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 23 s7))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 30 $fp))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0))",
        "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (const_int 0) (nil))",
    };
    if (reload_slot_again_later) {
      insns.push_back("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
      insns.push_back("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 9 t1)))");
    }
    insns.push_back("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1)))");
    insns.push_back("(use (reg/i:SI 2 v0))");
    insns.push_back("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks = {MakeConstZeroTestBlock(0, false, std::move(insns), {})};
    return cfg;
  };

  // Positive: spill slot dies at the consumer -> `(REG_DEAD (const_int 0))` upgrades to
  // `(REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))`.
  {
    RtlControlFlowGraph pos = make_spill_cfg(/*reload_slot_again_later=*/false);
    ResolvePostReloadConstZeroRegDeadNotes(&pos, o2_mips2);
    const auto parsed = ParsePatternAndNotes(pos.rpo_blocks[0].instructions[12]);
    ASSERT_TRUE(parsed.ok()) << parsed.status();
    bool saw_mem_dead = false;
    for (const RtlRegNote& note : parsed->reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.IsMem()) {
        saw_mem_dead = true;
      }
    }
    EXPECT_TRUE(saw_mem_dead) << pos.rpo_blocks[0].instructions[12];
    EXPECT_FALSE(
        TopLevelInsnHasRegNote(pos.rpo_blocks[0].instructions[12], RtlMachineMode::kRegDead, 8))
        << pos.rpo_blocks[0].instructions[12];
  }

  // Negative: spill slot is reloaded later -> scratch `REG_DEAD` is stripped rather than upgraded.
  {
    RtlControlFlowGraph neg = make_spill_cfg(/*reload_slot_again_later=*/true);
    ResolvePostReloadConstZeroRegDeadNotes(&neg, o2_mips2);
    const auto parsed = ParsePatternAndNotes(neg.rpo_blocks[0].instructions[12]);
    ASSERT_TRUE(parsed.ok()) << parsed.status();
    bool saw_any_dead = false;
    for (const RtlRegNote& note : parsed->reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead) {
        saw_any_dead = true;
      }
    }
    EXPECT_FALSE(saw_any_dead) << neg.rpo_blocks[0].instructions[12];
  }
}

TEST(ReorgModelTest, ResolvePostReloadConstZeroRegDeadNotesPreservesEvenDfFprBaseRegs) {
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kJump2;
  cfg.rpo_blocks = {
      MakeConstZeroTestBlock(
          0, false,
          {
              "(set (reg:DF 34 $f2) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16)))) "
              "(expr_list:REG_EQUIV (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))) (nil))",
              "(set (reg:DF 32 $f0) (reg:DF 6 a2)) (expr_list:REG_DEAD (reg:DF 6 a2) (nil))",
              "(set (pc) (if_then_else (gt:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc))) "
              "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
          },
          {2, 1}),
      MakeConstZeroTestBlock(
          1, false,
          {
              "(set (reg/i:DF 32 $f0) (minus:DF (reg:DF 32 $f0) (reg:DF 34 $f2))) "
              "(expr_list:REG_DEAD (reg:DF 34 $f2) (expr_list:REG_DEAD (const_int 0) (nil)))",
              "(set (pc) (label_ref L1))",
          },
          {3}),
      MakeConstZeroTestBlock(
          2, true,
          {
              "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 34 $f2))) "
              "(expr_list:REG_DEAD (const_int 0) (expr_list:REG_DEAD (const_int 0) (nil)))",
          },
          {3}),
      MakeConstZeroTestBlock(3, true,
                             {
                                 "(use (reg/i:DF 32 $f0))",
                                 "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                             },
                             {}),
  };
  ResolvePostReloadConstZeroRegDeadNotes(&cfg, o2_mips1);
  // B1 already has REG_DEAD $f2 (34); the second (const_int 0) must resolve to
  // self-RMW $f0 (32), never odd high half $f1 (33).
  EXPECT_TRUE(
      TopLevelInsnHasRegNote(cfg.rpo_blocks[1].instructions[0], RtlMachineMode::kRegDead, 32))
      << cfg.rpo_blocks[1].instructions[0];
  EXPECT_FALSE(
      TopLevelInsnHasRegNote(cfg.rpo_blocks[1].instructions[0], RtlMachineMode::kRegDead, 33))
      << cfg.rpo_blocks[1].instructions[0];
  // B2 has two (const_int 0) notes; they must resolve to $f2 (34) and $f0 (32),
  // never odd halves $f1 (33) / $f3 (35).
  EXPECT_TRUE(
      TopLevelInsnHasRegNote(cfg.rpo_blocks[2].instructions[0], RtlMachineMode::kRegDead, 32))
      << cfg.rpo_blocks[2].instructions[0];
  EXPECT_TRUE(
      TopLevelInsnHasRegNote(cfg.rpo_blocks[2].instructions[0], RtlMachineMode::kRegDead, 34))
      << cfg.rpo_blocks[2].instructions[0];
  EXPECT_FALSE(
      TopLevelInsnHasRegNote(cfg.rpo_blocks[2].instructions[0], RtlMachineMode::kRegDead, 33))
      << cfg.rpo_blocks[2].instructions[0];
  EXPECT_FALSE(
      TopLevelInsnHasRegNote(cfg.rpo_blocks[2].instructions[0], RtlMachineMode::kRegDead, 35))
      << cfg.rpo_blocks[2].instructions[0];
}

TEST(ReorgModelTest, ResolvePostReloadConstZeroRegDeadNotesPreservesLiveAcrossRegLibcallClobber) {
  // Mirrors `optabs.c:2429-2526` (`emit_no_conflict_block`): a post-reload
  // `(clobber (reg:DI 16 s0)) (insn_list:REG_LIBCALL (nil))` before
  // `REG_NO_CONFLICT` subreg writes reading `$s0` must NOT kill `$s0` in
  // liveness, so `(REG_DEAD (const_int 0))` on `a1 = s0 + a1` resolves to
  // self-RMW `a1` (5) rather than still-live `s0` (16).
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kJump2;
  cfg.rpo_blocks = {
      MakeConstZeroTestBlock(
          0, false,
          {
              "(set (reg:SI 16 s0) (reg:SI 2 v0))",
              "(set (reg:SI 5 a1) (plus:SI (reg:SI 16 s0) (reg:SI 5 a1))) "
              "(expr_list:REG_DEAD (const_int 0) (nil))",
              "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (reg:SI 3 v1)) (const_int 16))) "
              "(clobber (reg:SI 31 ra)) ] )",
              "(clobber (reg:DI 16 s0)) (insn_list:REG_LIBCALL (nil))",
              "(set (subreg:SI (reg:DI 16 s0) 1) (reg:SI 16 s0)) "
              "(expr_list:REG_NO_CONFLICT (reg:SI 16 s0) (nil))",
              "(set (subreg:SI (reg:DI 16 s0) 0) (ashiftrt:SI (reg:SI 16 s0) (const_int 31))) "
              "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_NO_CONFLICT (reg:SI 16 s0) "
              "(nil)))",
              "(set (reg/i:DI 2 v0) (reg:DI 16 s0))",
              "(use (reg/i:DI 2 v0))",
          },
          {}),
  };
  ResolvePostReloadConstZeroRegDeadNotes(&cfg, o2_mips2);
  EXPECT_TRUE(
      TopLevelInsnHasRegNote(cfg.rpo_blocks[0].instructions[1], RtlMachineMode::kRegDead, 5))
      << cfg.rpo_blocks[0].instructions[1];
  EXPECT_FALSE(
      TopLevelInsnHasRegNote(cfg.rpo_blocks[0].instructions[1], RtlMachineMode::kRegDead, 16))
      << cfg.rpo_blocks[0].instructions[1];
}

TEST(ReorgModelTest, MakeMipsDelaySlotOptionsDefaultsToMips1) {
  // Mirrors `config/mips/mips.c:3160-3183` and `config/mips/mips.md:102-128`:
  // without an explicit `-mips2`/`-mips3`/`-mips4` flag, `mips_isa` defaults
  // to 1 (`branch_likely == no`), rejecting `kAnnulFalse` slots; with `-mips2`,
  // `branch_likely == yes` enables `kAnnulFalse`.
  const CompilationProfile default_o2{.optimize_level = 2, .c_flags = {"-O2"}};
  const CompilationProfile mips2_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  const MipsDelaySlotOptions def_annul = MakeMipsDelaySlotOptions(
      default_o2, MipsDelaySlotKind::kBranch, MipsDelaySlotAnnulMode::kAnnulFalse);
  const MipsDelaySlotOptions mips2_annul = MakeMipsDelaySlotOptions(
      mips2_o2, MipsDelaySlotKind::kBranch, MipsDelaySlotAnnulMode::kAnnulFalse);
  EXPECT_EQ(def_annul.mips_isa, 1);
  EXPECT_EQ(mips2_annul.mips_isa, 2);

  auto add_pat = ParsePatternAndNotes("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
  ASSERT_TRUE(add_pat.ok());
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(add_pat->pattern, def_annul));
  EXPECT_TRUE(IsEligibleForMipsDelaySlot(add_pat->pattern, mips2_annul));
}

TEST(ReorgModelTest, EligibleMipsParallelMulHighpartAndDivmod) {
  // Mirrors `config/mips/mips.md:848-881, 963-998, 1285-1308`:
  // single-instruction `mult`/`multu` parallels (`mulsi3_internal`,
  // `mulsidi3_internal`, `smulsi3_highpart`) have `dslot=no, length=1` and are
  // eligible for delay slots, whereas `mulsi3_r4000` (writes GPR + clobbers
  // `lo`) and `divmodsi4` (multi-insn) are ineligible.
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const MipsDelaySlotOptions branch_opts =
      MakeMipsDelaySlotOptions(o2_mips2, MipsDelaySlotKind::kBranch);

  const char* const eligible_parallels[] = {
      "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
      "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )",
      "(parallel[ (set (reg:DI 64 hi) (mult:DI (sign_extend:DI (reg:SI 4 a0)) "
      "(sign_extend:DI (reg:SI 5 a1)))) (clobber (reg:SI 66 accum)) ] )",
      "(parallel[ (set (reg:SI 64 hi) (truncate:SI (lshiftrt:DI (mult:DI "
      "(sign_extend:DI (reg:SI 4 a0)) (sign_extend:DI (reg:SI 5 a1))) (const_int 32)))) "
      "(clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )",
  };
  for (const char* s : eligible_parallels) {
    auto p = ParsePatternAndNotes(s);
    ASSERT_TRUE(p.ok()) << s;
    EXPECT_TRUE(IsEligibleForMipsDelaySlot(p->pattern, branch_opts)) << s;
  }

  const char* const ineligible_parallels[] = {
      "(parallel[ (set (reg:SI 2 v0) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
      "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )",
      "(parallel[ (set (reg:SI 2 v0) (div:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
      "(set (reg:SI 3 v1) (mod:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
      "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )",
  };
  for (const char* s : ineligible_parallels) {
    auto p = ParsePatternAndNotes(s);
    ASSERT_TRUE(p.ok()) << s;
    EXPECT_FALSE(IsEligibleForMipsDelaySlot(p->pattern, branch_opts)) << s;
  }
}

TEST(ReorgModelTest, CanThreadSupplyDelaySlotRejectsForwardCallAndCondJumpSequences) {
  // Mirrors `reorg.c:1624-1627, 3500-3512, 4330-4332`: `CanThreadSupplyDelaySlot`
  // must reject forward `CALL_INSN` and conditional `JUMP_INSN` `SEQUENCE`s,
  // while accepting a forward unconditional `JUMP_INSN` `SEQUENCE` with an
  // eligible non-`in_struct` slot.
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const MipsDelaySlotOptions jump_opts =
      MakeMipsDelaySlotOptions(o2_mips2, MipsDelaySlotKind::kJump);

  auto make_cfg = [](const std::string& target_seq, std::vector<size_t> target_succs) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeConstZeroTestBlock(
            0, false,
            {"(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))"},
            {2, 1}),
        MakeConstZeroTestBlock(1, false, {"(set (reg:SI 2 v0) (const_int 1))"}, {2}),
        MakeConstZeroTestBlock(2, true, {target_seq}, std::move(target_succs)),
        MakeConstZeroTestBlock(3, true, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    return cfg;
  };

  {
    const RtlControlFlowGraph call_cfg = make_cfg(
        "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
        "(symbol_ref:SI (\"helper\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
        "(insn (set (reg:SI 4 a0) (const_int 1)))])",
        {3});
    const auto preds = BuildPredecessors(call_cfg);
    EXPECT_FALSE(
        CanThreadSupplyDelaySlot(call_cfg, preds, /*start_b=*/2, /*jumper_b=*/0, jump_opts));
  }
  {
    const RtlControlFlowGraph cond_cfg = make_cfg(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
        "(label_ref L1) (pc)))) (insn (set (reg:SI 9 t1) (const_int 31)))])",
        {3, 3});
    const auto preds = BuildPredecessors(cond_cfg);
    EXPECT_FALSE(
        CanThreadSupplyDelaySlot(cond_cfg, preds, /*start_b=*/2, /*jumper_b=*/0, jump_opts));
  }
  {
    const RtlControlFlowGraph uncond_cfg = make_cfg(
        "(sequence [(jump_insn (set (pc) (label_ref L1))) "
        "(insn (set (reg:SI 9 t1) (const_int 31)))])",
        {3});
    const auto preds = BuildPredecessors(uncond_cfg);
    EXPECT_TRUE(
        CanThreadSupplyDelaySlot(uncond_cfg, preds, /*start_b=*/2, /*jumper_b=*/0, jump_opts));
  }
}

TEST(ReorgModelTest, CanThreadSupplyDelaySlotModelsTrySplitForMovdiAndLargeInt) {
  // Mirrors `reorg.c:3300, 3380` + `emit-rtl.c:2006-2075` + `config/mips/mips.md:3050-3059,
  // 3208-3221`: 32-bit GPR-to-GPR `movdi` and `large_int` `movsi` split into
  // 1-insn `SImode` moves/`lui` whose first instruction is delay-slot eligible,
  // whereas a 32-bit `DI` memory load has no `define_split` and remains ineligible.
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const MipsDelaySlotOptions jump_opts =
      MakeMipsDelaySlotOptions(o2_mips1, MipsDelaySlotKind::kJump);

  auto make_cfg = [](const std::string& target_first_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeConstZeroTestBlock(
            0, false,
            {"(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))"},
            {2, 1}),
        MakeConstZeroTestBlock(1, false, {"(set (reg:SI 2 v0) (const_int 1))"}, {2}),
        MakeConstZeroTestBlock(2, true, {target_first_insn}, {3}),
        MakeConstZeroTestBlock(3, false, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    return cfg;
  };

  {
    const RtlControlFlowGraph movdi_cfg = make_cfg("(set (reg:DI 10 t2) (reg:DI 8 t0))");
    const auto preds = BuildPredecessors(movdi_cfg);
    EXPECT_TRUE(
        CanThreadSupplyDelaySlot(movdi_cfg, preds, /*start_b=*/2, /*jumper_b=*/0, jump_opts));
  }
  {
    const RtlControlFlowGraph large_int_cfg = make_cfg("(set (reg:SI 2 v0) (const_int 305419896))");
    const auto preds = BuildPredecessors(large_int_cfg);
    EXPECT_TRUE(
        CanThreadSupplyDelaySlot(large_int_cfg, preds, /*start_b=*/2, /*jumper_b=*/0, jump_opts));
  }
  {
    const RtlControlFlowGraph di_load_cfg = make_cfg("(set (reg:DI 10 t2) (mem:DI (reg:SI 4 a0)))");
    const auto preds = BuildPredecessors(di_load_cfg);
    EXPECT_FALSE(
        CanThreadSupplyDelaySlot(di_load_cfg, preds, /*start_b=*/2, /*jumper_b=*/0, jump_opts));
  }
}

TEST(ReorgModelTest, MarkSelfLoopSpinWaitLoadsVolatileMarksPollingLoopOnlyWhenInvariant) {
  // Mirrors `reorg.c:3349-3368` (`fill_slots_from_thread` calling
  // `redundant_insn`): a pure self-loop polling load gets `mem/v` (positive),
  // whereas modifying the address register or storing memory inside the loop
  // leaves the load non-volatile (negatives).
  auto make_loop = [](std::vector<std::string> body_insns) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeConstZeroTestBlock(0, true, std::move(body_insns), {0, 1}),
        MakeConstZeroTestBlock(1, false, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    return cfg;
  };

  RtlControlFlowGraph pos = make_loop({
      "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))",
      "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L0) (pc)))",
  });
  MarkSelfLoopSpinWaitLoadsVolatile(&pos);
  EXPECT_EQ(pos.rpo_blocks[0].instructions[0], "(set (reg:SI 2 v0) (mem/v:SI (reg:SI 4 a0)))");

  RtlControlFlowGraph neg_addr_mod = make_loop({
      "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))",
      "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 4)))",
      "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L0) (pc)))",
  });
  MarkSelfLoopSpinWaitLoadsVolatile(&neg_addr_mod);
  EXPECT_EQ(neg_addr_mod.rpo_blocks[0].instructions[0],
            "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))");

  RtlControlFlowGraph neg_store = make_loop({
      "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))",
      "(set (mem:SI (reg:SI 5 a1)) (reg:SI 2 v0))",
      "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L0) (pc)))",
  });
  MarkSelfLoopSpinWaitLoadsVolatile(&neg_store);
  EXPECT_EQ(neg_store.rpo_blocks[0].instructions[0], "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))");
}

TEST(ReorgModelTest, RecoverStage0TargetStealInStructFlagsCoversI1I2AndTryMergeGuard) {
  using RegMask = unsigned __int128;
  auto slot_is_in_struct = [](const std::string& insn_str) -> bool {
    auto parsed = ParsePatternAndNotes(insn_str);
    return parsed.ok() && parsed->pattern.op == RtlOp::kSequence &&
           parsed->pattern.children.size() == 2 && parsed->pattern.children[1].flags.in_struct;
  };

  // 1. (I1) Branch condition reads `$4` defined by delay slot; `$4` is dead on
  //    fallthrough and live on taken target -> marks `/s` (`in_struct`).
  RtlControlFlowGraph i1_cfg;
  i1_cfg.pass = RtlPassKind::kDbr;
  i1_cfg.rpo_blocks = {
      MakeConstZeroTestBlock(
          0, false,
          {"(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) "
           "(label_ref L0) (pc)))) (insn (set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int "
           "1))))])"},
          {2, 1}),
      MakeConstZeroTestBlock(1, false, {"(set (reg:SI 2 v0) (const_int 0))"}, {3}),
      MakeConstZeroTestBlock(2, true, {"(set (reg:SI 2 v0) (reg:SI 4 a0))"}, {3}),
      MakeConstZeroTestBlock(3, true, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
  };
  const std::vector<RegMask> i1_live_in = {RegMask{1} << 4, 0, RegMask{1} << 4, RegMask{1} << 2};
  const std::vector<RegMask> i1_exit_live = {0, 0, 0, RegMask{1} << 2};
  const std::vector<size_t> i1_marked =
      RecoverStage0TargetStealInStructFlags(&i1_cfg, i1_live_in, i1_exit_live, false, false);
  EXPECT_EQ(i1_marked, std::vector<size_t>({0}));
  EXPECT_TRUE(slot_is_in_struct(i1_cfg.rpo_blocks[0].instructions[0]));

  // 2. (I2) Opposite-arithmetic compensation (`$5 += 4` in slot, `$5 -= 4` at
  //    head of single-pred unlabeled fallthrough `b + 1`, `reorg.c:3525-3586`).
  RtlControlFlowGraph i2_cfg;
  i2_cfg.pass = RtlPassKind::kDbr;
  i2_cfg.rpo_blocks = {
      MakeConstZeroTestBlock(
          0, false,
          {"(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) "
           "(label_ref L0) (pc)))) (insn (set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int "
           "4))))])"},
          {2, 1}),
      MakeConstZeroTestBlock(1, false,
                             {"(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int -4)))",
                              "(set (reg:SI 2 v0) (reg:SI 5 a1))"},
                             {3}),
      MakeConstZeroTestBlock(2, true, {"(set (reg:SI 2 v0) (reg:SI 5 a1))"}, {3}),
      MakeConstZeroTestBlock(3, true, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
  };
  const std::vector<RegMask> i2_live_in = {
      (RegMask{1} << 4) | (RegMask{1} << 5),
      RegMask{1} << 5,
      RegMask{1} << 5,
      RegMask{1} << 2,
  };
  const std::vector<size_t> i2_marked =
      RecoverStage0TargetStealInStructFlags(&i2_cfg, i2_live_in, i1_exit_live, false, false);
  EXPECT_EQ(i2_marked, std::vector<size_t>({0}));
  EXPECT_TRUE(slot_is_in_struct(i2_cfg.rpo_blocks[0].instructions[0]));

  // 3. (I3 `reorg.c:1796-1848, 4039-4041`): matching standalone `ft_b[0]` only
  //    witnesses `/s` when `ft_b` has `> 1` predecessors (`try_merge_delay_insns`
  //    would have merged and cleared `/s` on an own-thread fallthrough).
  auto make_i3_cfg = [](bool shared_ft) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeConstZeroTestBlock(
            0, false,
            {"(set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) (label_ref L1) (pc)))"},
            shared_ft ? std::vector<size_t>{2, 1} : std::vector<size_t>{3, 1}),
        MakeConstZeroTestBlock(
            1, false,
            {"(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) "
             "(label_ref L2) (pc)))) (insn (set (reg:SI 2 v0) (const_int 7)))])"},
            {3, 2}),
        MakeConstZeroTestBlock(2, shared_ft, {"(set (reg:SI 2 v0) (const_int 7))"}, {4}),
        MakeConstZeroTestBlock(3, true, {"(set (reg:SI 3 v1) (reg:SI 2 v0))"}, {4}),
        MakeConstZeroTestBlock(4, true, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    return cfg;
  };
  const std::vector<RegMask> i3_live_in = {
      (RegMask{1} << 4) | (RegMask{1} << 6), RegMask{1} << 4, 0, RegMask{1} << 2, RegMask{1} << 2,
  };
  const std::vector<RegMask> i3_exit_live = {0, 0, 0, 0, RegMask{1} << 2};
  RtlControlFlowGraph own_ft = make_i3_cfg(/*shared_ft=*/false);
  EXPECT_TRUE(RecoverStage0TargetStealInStructFlags(&own_ft, i3_live_in, i3_exit_live, false, false)
                  .empty());
  EXPECT_FALSE(slot_is_in_struct(own_ft.rpo_blocks[1].instructions[0]));

  RtlControlFlowGraph shared_ft = make_i3_cfg(/*shared_ft=*/true);
  EXPECT_EQ(
      RecoverStage0TargetStealInStructFlags(&shared_ft, i3_live_in, i3_exit_live, false, false),
      std::vector<size_t>({1}));
  EXPECT_TRUE(slot_is_in_struct(shared_ft.rpo_blocks[1].instructions[0]));

  // 4. (`rtl.h:499, 538` / `reorg_model.cc:37-40`): `/v` on `symbol_ref/v`
  //    denotes `-G 8` small-data (`SYMBOL_REF_FLAG`), NOT volatility; target-
  //    steal recovery must allow `(set (reg:SI 4) (symbol_ref/v:SI "g_sdata"))`
  //    while rejecting `(unspec_volatile ...)` in a delay slot.
  auto make_sdata_slot_cfg = [](const std::string& slot_pat) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeConstZeroTestBlock(
            0, false,
            {std::string("(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 4 a0) "
                         "(const_int 0)) (label_ref L0) (pc)))) (insn ") +
             slot_pat + ")])"},
            {2, 1}),
        MakeConstZeroTestBlock(1, false, {"(set (reg:SI 2 v0) (const_int 0))"}, {3}),
        MakeConstZeroTestBlock(2, true, {"(set (reg:SI 2 v0) (reg:SI 4 a0))"}, {3}),
        MakeConstZeroTestBlock(3, true, {"(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };
    return cfg;
  };
  const std::vector<RegMask> sdata_live_in = {RegMask{1} << 4, 0, RegMask{1} << 4, RegMask{1} << 2};
  const std::vector<RegMask> sdata_exit_live = {0, 0, 0, RegMask{1} << 2};

  RtlControlFlowGraph sdata_cfg =
      make_sdata_slot_cfg("(set (reg:SI 4 a0) (high:SI (symbol_ref/v:SI (\"g_sdata\"))))");
  EXPECT_EQ(RecoverStage0TargetStealInStructFlags(&sdata_cfg, sdata_live_in, sdata_exit_live, false,
                                                  false),
            std::vector<size_t>({0}));
  EXPECT_TRUE(slot_is_in_struct(sdata_cfg.rpo_blocks[0].instructions[0]));

  RtlControlFlowGraph unspec_vol_cfg =
      make_sdata_slot_cfg("(set (reg:SI 4 a0) (unspec_volatile:SI[ (const_int 0) ] 1))");
  EXPECT_TRUE(RecoverStage0TargetStealInStructFlags(&unspec_vol_cfg, sdata_live_in, sdata_exit_live,
                                                    false, false)
                  .empty());
  EXPECT_FALSE(slot_is_in_struct(unspec_vol_cfg.rpo_blocks[0].instructions[0]));
}

TEST(ReorgModelTest, ExcessConstZeroDeadNoteScanStopsAtCallAndJumpSequenceBarriers) {
  // Mirrors `reorg.c:2282-2306` (`update_reg_dead_notes`): `B0[0]` carries an
  // excess `(REG_DEAD (const_int 0))` while `$s0` (`16`) remains live into the
  // later consumer `B0[2]`. When an intervening `CALL_INSN` (plain or
  // `SEQUENCE`) or `jump_insn` `SEQUENCE` sits at `B0[1]`, the excess-note scan
  // must stop at `B0[1]` and must NOT attach `REG_DEAD (reg:SI 16 s0)` onto
  // `B0[2]`. By contrast, when `B0[1]` is a plain non-control-transfer ALU
  // instruction, the scan reaches `B0[2]` and restores `REG_DEAD (reg:SI 16 s0)`.
  auto run_with_mid_insn = [](const std::string& mid_insn, bool mid_is_call) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.saved_gpr_regnos = {16, 17, 31};
    RtlBasicBlock b0 =
        MakeConstZeroTestBlock(0, false,
                               {
                                   "(set (reg:SI 17 s1) (plus:SI (reg:SI 16 s0) (const_int 1))) "
                                   "(expr_list:REG_DEAD (const_int 0) (nil))",
                                   mid_insn,
                                   "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1)))",
                                   "(use (reg/i:SI 2 v0))",
                                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                               },
                               {});
    if (mid_is_call) {
      b0.rtl_insns[1].has_explicit_call_fusage = true;
      b0.rtl_insns[1].call_fusage = {};
    }
    cfg.rpo_blocks = {std::move(b0)};
    ResolvePostReloadConstZeroRegDeadNotes(&cfg);
    return cfg;
  };

  // Positive 1: intervening plain `CALL_INSN` stops excess-note scan before `B0[2]`.
  {
    const RtlControlFlowGraph cfg = run_with_mid_insn(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"helper\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )",
        /*mid_is_call=*/true);
    EXPECT_FALSE(
        TopLevelInsnHasRegNote(cfg.rpo_blocks[0].instructions[2], RtlMachineMode::kRegDead, 16))
        << cfg.FormatSummary();
  }

  // Positive 2: intervening `call_insn` `SEQUENCE` stops excess-note scan before `B0[2]`.
  {
    const RtlControlFlowGraph cfg = run_with_mid_insn(
        "(sequence [(call_insn (parallel[ (call (mem:SI (symbol_ref:SI (\"helper\"))) "
        "(const_int 16)) (clobber (reg:SI 31 ra)) ] )) "
        "(insn (set (reg:SI 8 t0) (const_int 1)))])",
        /*mid_is_call=*/true);
    EXPECT_FALSE(
        TopLevelInsnHasRegNote(cfg.rpo_blocks[0].instructions[2], RtlMachineMode::kRegDead, 16))
        << cfg.FormatSummary();
  }

  // Positive 3: intervening `jump_insn` `SEQUENCE` stops excess-note scan before `B0[2]`.
  {
    const RtlControlFlowGraph cfg = run_with_mid_insn(
        "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L0) (pc)))) (insn (set (reg:SI 8 t0) (const_int 1)))])",
        /*mid_is_call=*/false);
    EXPECT_FALSE(
        TopLevelInsnHasRegNote(cfg.rpo_blocks[0].instructions[2], RtlMachineMode::kRegDead, 16))
        << cfg.FormatSummary();
  }

  // Negative (control): plain non-control-transfer ALU instruction at `B0[1]`
  // allows the excess-note scan to restore `REG_DEAD (reg:SI 16 s0)` onto `B0[2]`.
  {
    const RtlControlFlowGraph cfg =
        run_with_mid_insn("(set (reg:SI 8 t0) (const_int 1))", /*mid_is_call=*/false);
    EXPECT_TRUE(
        TopLevelInsnHasRegNote(cfg.rpo_blocks[0].instructions[2], RtlMachineMode::kRegDead, 16))
        << cfg.FormatSummary();
  }
}

TEST(ReorgModelTest, NopInsnEligibleAndCallSequenceRareDestinationWalksPastCall) {
  // Part 1 (`config/mips/mips.md:79-82, 125-138, 6441-6447`): `(const_int 0)`
  // (`nop`) has `dslot=no, length=1` and is eligible for normal delay slots
  // (and `kAnnulFalse` on MIPS2+ branches), but rejected for `kAnnulTrue`,
  // `kAnnulFalse` on `-mips1`, and `-mabicalls` calls.
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile mips2_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile mips2_abi{.optimize_level = 2,
                                     .c_flags = {"-O2", "-mips2", "-mabicalls"}};
  auto nop_pat = ParsePatternAndNotes("(const_int 0)");
  ASSERT_TRUE(nop_pat.ok());
  EXPECT_TRUE(IsEligibleForMipsDelaySlot(
      nop_pat->pattern, MakeMipsDelaySlotOptions(mips1_o2, MipsDelaySlotKind::kBranch)));
  EXPECT_TRUE(IsEligibleForMipsDelaySlot(
      nop_pat->pattern, MakeMipsDelaySlotOptions(mips2_o2, MipsDelaySlotKind::kBranch,
                                                 MipsDelaySlotAnnulMode::kAnnulFalse)));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(
      nop_pat->pattern, MakeMipsDelaySlotOptions(mips1_o2, MipsDelaySlotKind::kBranch,
                                                 MipsDelaySlotAnnulMode::kAnnulFalse)));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(
      nop_pat->pattern, MakeMipsDelaySlotOptions(mips2_o2, MipsDelaySlotKind::kBranch,
                                                 MipsDelaySlotAnnulMode::kAnnulTrue)));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(
      nop_pat->pattern, MakeMipsDelaySlotOptions(mips2_abi, MipsDelaySlotKind::kCall)));

  // Part 2 (`reorg.c:914, 923, 1295-1318`): `emit_delay_sequence` links the
  // last sub-insn of a `CALL_INSN` `SEQUENCE` to `NEXT_INSN(seq_insn)`, so
  // `rare_destination` walks past the call sequence in the unlabeled
  // fallthrough block `B1`. When followed by a labeled block `B2`,
  // `rare_fallthrough == 0` (leaving an `EQ` branch at score `0`); when
  // followed directly by bare `(return)`, `rare_fallthrough == 1` (`1 - 0 = 1`).
  auto make_call_seq_cfg = [](bool fallthrough_returns_directly) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeConstZeroTestBlock(
            0, false,
            {"(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))"},
            {2, 1}),
        MakeConstZeroTestBlock(
            1, false,
            fallthrough_returns_directly
                ? std::vector<std::string>{
                      "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
                      "(symbol_ref:SI (\"helper\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
                      "(insn (set (reg:SI 4 a0) (const_int 1)))])",
                      "(return)",
                  }
                : std::vector<std::string>{
                      "(sequence [(call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI "
                      "(symbol_ref:SI (\"helper\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
                      "(insn (set (reg:SI 4 a0) (const_int 1)))])",
                  },
            fallthrough_returns_directly ? std::vector<size_t>{} : std::vector<size_t>{2}),
        MakeConstZeroTestBlock(2, true, {"(set (reg:SI 2 v0) (const_int 1))", "(return)"}, {}),
    };
    return cfg;
  };
  auto eq_jump = ParsePatternAndNotes(
      "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
  ASSERT_TRUE(eq_jump.ok());
  EXPECT_EQ(MostlyTrueJumpScore(make_call_seq_cfg(/*fallthrough_returns_directly=*/false), 0,
                                eq_jump->pattern, 2),
            0);
  EXPECT_EQ(MostlyTrueJumpScore(make_call_seq_cfg(/*fallthrough_returns_directly=*/true), 0,
                                eq_jump->pattern, 2),
            1);
}

TEST(ReorgModelTest, RecoverStage0TargetStealInStructFlagsDetectsGp32SplitDiBitwisePair) {
  // Mirrors `reorg.c:3300, 3380` (`try_split`) + `config/mips/mips.md:1781,
  // 1824, 1876, 1934, 1979, 3050, 3789, 3862, 4015, 4087, 4241, 4313, 453,
  // 519, 679, 743`: on GP32, a conditional branch block (single- or multi-insn
  // without a competing backward simple candidate) whose delay slot executes
  // sub-insn #0 of a `DI`/`DF` `define_split` paired with sub-insn #1 at
  // `target_b[0]` (or inside `target_b[0]`'s non-annulled, non-`/s` `SEQUENCE`
  // delay slot) recovers `insn/s` even when `ft_b` also defines the slot reg.
  // Mismatched ops or unrelated reg+`const_int` pairs MUST NOT recover `insn/s`.
  auto make_cfg = [](const std::vector<std::string>& b0_prefix, const std::string& slot_insn,
                     const std::string& target_first_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    std::vector<std::string> b0_insns = b0_prefix;
    b0_insns.push_back(
        "(sequence [(jump_insn (set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) "
        "(label_ref L0) (pc)))) (insn " +
        slot_insn + ")])");
    cfg.rpo_blocks = {
        MakeConstZeroTestBlock(0, false, std::move(b0_insns), {2, 1}),
        MakeConstZeroTestBlock(1, false,
                               {"(set (reg:SI 16 s0) (const_int 0))",
                                "(set (reg:SI 17 s1) (const_int 0))", "(set (pc) (label_ref L1))"},
                               {3}),
        MakeConstZeroTestBlock(2, true, {target_first_insn}, {3}),
        MakeConstZeroTestBlock(3, true,
                               {"(set (reg/i:DI 2 v0) (reg:DI 16 s0))", "(use (reg/i:DI 2 v0))",
                                "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                               {}),
    };
    return cfg;
  };
  using RegMask = unsigned __int128;
  const std::vector<RegMask> hi_live_in = {
      (RegMask{1} << 4) | (RegMask{1} << 5) | (RegMask{1} << 18) | (RegMask{1} << 19) |
          (RegMask{1} << 20) | (RegMask{1} << 21),
      (RegMask{1} << 29),
      (RegMask{1} << 16) | (RegMask{1} << 19) | (RegMask{1} << 21),
      (RegMask{1} << 16) | (RegMask{1} << 17),
  };
  const std::vector<RegMask> lo_live_in = {
      (RegMask{1} << 4) | (RegMask{1} << 5) | (RegMask{1} << 18) | (RegMask{1} << 19) |
          (RegMask{1} << 20) | (RegMask{1} << 21),
      (RegMask{1} << 29),
      (RegMask{1} << 17) | (RegMask{1} << 18) | (RegMask{1} << 20),
      (RegMask{1} << 16) | (RegMask{1} << 17),
  };
  const std::vector<RegMask> exit_live(4, 0);

  // Positive: multi-insn block `b` (ineligible load before branch) + `nordi3`.
  {
    RtlControlFlowGraph pos =
        make_cfg({"(set (reg:SI 4 a0) (mem:SI (reg:SI 5 a1)))"},
                 "(set (reg:SI 16 s0) (not:SI (ior:SI (reg:SI 18 s2) (reg:SI 20 s4))))",
                 "(set (reg:SI 17 s1) (not:SI (ior:SI (reg:SI 19 s3) (reg:SI 21 s5))))");
    const std::vector<size_t> marked = RecoverStage0TargetStealInStructFlags(
        &pos, hi_live_in, exit_live, /*gp64=*/false, /*fp64=*/false);
    EXPECT_EQ(marked, (std::vector<size_t>{0}));
    EXPECT_NE(pos.rpo_blocks[0].instructions.back().find("(insn/s "), std::string::npos)
        << pos.rpo_blocks[0].instructions.back();
  }
  // Positive: low-word-first sibling GP32 split (`lshrdi3_internal2`, `mips.md:4241`).
  {
    RtlControlFlowGraph pos_lo =
        make_cfg({}, "(set (reg:SI 17 s1) (lshiftrt:SI (reg:SI 18 s2) (const_int 4)))",
                 "(set (reg:SI 16 s0) (const_int 0))");
    const std::vector<size_t> marked = RecoverStage0TargetStealInStructFlags(
        &pos_lo, lo_live_in, exit_live, /*gp64=*/false, /*fp64=*/false);
    EXPECT_EQ(marked, (std::vector<size_t>{0}));
    EXPECT_NE(pos_lo.rpo_blocks[0].instructions.back().find("(insn/s "), std::string::npos)
        << pos_lo.rpo_blocks[0].instructions.back();
  }
  // Positive: `movdi_internal` (`mips.md:3050`) with sub-insn #1 inside
  // `target_b[0]`'s non-annulled, non-`/s` jump `SEQUENCE` delay slot.
  {
    RtlControlFlowGraph pos_seq = make_cfg({}, "(set (reg:SI 16 s0) (reg:SI 18 s2))",
                                           "(sequence [(jump_insn (set (pc) (label_ref L1))) "
                                           "(insn (set (reg:SI 17 s1) (reg:SI 19 s3)))])");
    const std::vector<size_t> marked = RecoverStage0TargetStealInStructFlags(
        &pos_seq, hi_live_in, exit_live, /*gp64=*/false, /*fp64=*/false);
    EXPECT_EQ(marked, (std::vector<size_t>{0}));
    EXPECT_NE(pos_seq.rpo_blocks[0].instructions.back().find("(insn/s "), std::string::npos)
        << pos_seq.rpo_blocks[0].instructions.back();
  }
  // Positive: low-word-first 4-insn `adddi3_internal_1` (`mips.md:453`).
  {
    RtlControlFlowGraph pos_add =
        make_cfg({}, "(set (reg:SI 17 s1) (plus:SI (reg:SI 19 s3) (reg:SI 21 s5)))",
                 "(set (reg:SI 8 t0) (ltu:SI (reg:SI 17 s1) (reg:SI 21 s5)))");
    const std::vector<size_t> marked = RecoverStage0TargetStealInStructFlags(
        &pos_add, lo_live_in, exit_live, /*gp64=*/false, /*fp64=*/false);
    EXPECT_EQ(marked, (std::vector<size_t>{0}));
  }
  // Negative: mismatched bitwise op (`xor` vs `and`).
  {
    RtlControlFlowGraph neg_op =
        make_cfg({}, "(set (reg:SI 16 s0) (xor:SI (reg:SI 18 s2) (reg:SI 20 s4)))",
                 "(set (reg:SI 17 s1) (and:SI (reg:SI 19 s3) (reg:SI 21 s5)))");
    const std::vector<size_t> marked = RecoverStage0TargetStealInStructFlags(
        &neg_op, hi_live_in, exit_live, /*gp64=*/false, /*fp64=*/false);
    EXPECT_TRUE(marked.empty());
  }
  // Negative: unrelated reg + `const_int` bitwise pair (`mips.md:1781-1990`
  // GP32 `define_split`s require `register_operand` / `GP_REG_P`).
  {
    RtlControlFlowGraph neg_imm =
        make_cfg({}, "(set (reg:SI 16 s0) (xor:SI (reg:SI 18 s2) (const_int 1)))",
                 "(set (reg:SI 17 s1) (xor:SI (reg:SI 19 s3) (const_int 2)))");
    const std::vector<size_t> marked = RecoverStage0TargetStealInStructFlags(
        &neg_imm, hi_live_in, exit_live, /*gp64=*/false, /*fp64=*/false);
    EXPECT_TRUE(marked.empty());
  }
}

TEST(ReorgModelTest, PatternsConflictForReorgUnchangingMemoryPositiveAndNegative) {
  // Mirrors `reorg.c:313-324, 541, 620-626, 712-732` (`mark_referenced_resources`,
  // `mark_set_resources`, `resource_conflicts_p`): `MEM/u` (`RTX_UNCHANGING_P`)
  // tracks `unch_memory` independently from non-`/u` `memory`, so a non-`/u`
  // store does not conflict with a `MEM/u` load unless another resource hazard
  // (shared register, volatility, or `/u` store) exists.
  const RtlExpr unch_load = MustParse("(set (reg:SI 8 t0) (mem/u:SI (reg:SI 4 a0)))");
  const RtlExpr unch_load2 = MustParse("(set (reg:SI 10 t2) (mem/u:SI (reg:SI 5 a1)))");
  const RtlExpr plain_load = MustParse("(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))");
  const RtlExpr vol_unch_load = MustParse("(set (reg:SI 8 t0) (mem/u/v:SI (reg:SI 4 a0)))");
  const RtlExpr plain_store =
      MustParse("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 9 t1))");
  const RtlExpr unch_store =
      MustParse("(set (mem/u:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 9 t1))");
  const RtlExpr reg_hazard_store =
      MustParse("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 8 t0))");

  // Positive: `MEM/u` load vs non-`/u` store (both orders) and disjoint `MEM/u` loads.
  EXPECT_FALSE(PatternsConflictForReorg(unch_load, plain_store));
  EXPECT_FALSE(PatternsConflictForReorg(plain_store, unch_load));
  EXPECT_FALSE(PatternsConflictForReorg(unch_load, unch_load2));

  // Negative: plain load vs plain store, `MEM/u` load vs `MEM/u` store,
  // volatile `MEM/u/v` load vs plain store, and register hazard (`$t0`).
  EXPECT_TRUE(PatternsConflictForReorg(plain_load, plain_store));
  EXPECT_TRUE(PatternsConflictForReorg(plain_store, plain_load));
  EXPECT_TRUE(PatternsConflictForReorg(unch_load, unch_store));
  EXPECT_TRUE(PatternsConflictForReorg(vol_unch_load, plain_store));
  EXPECT_TRUE(PatternsConflictForReorg(unch_load, reg_hazard_store));
}

TEST(ReorgModelTest, RecoverStage0TargetStealInStructDiamondSelfRmwPositiveAndNegative) {
  // Mirrors `reorg.c:3508-3586, 3989-4035` (`fill_eager_delay_slots` /
  // `relax_delay_slots`): in a `b -> ft_b -> target_b` (`target_b == b + 2`)
  // diamond where `b`'s non-annulled conditional delay slot is a self-RMW on
  // `hr`, `ft_b` overwrites `hr` with a distinct pattern without reading it,
  // and `b`'s prior def of `hr` was a same-bank reg copy, `slot` was stolen
  // from `target_b` and must receive `in_struct = 1` (`/s`) (positive). Reading
  // `hr` in `ft_b` (negative 1), a non-copy prior def of `hr` in `b` (negative
  // 2), or an identical pattern in `ft_b` (negative 3) must NOT mark `/s`.
  using RegMask = unsigned __int128;
  auto make_cfg = [](const std::string& prior_def, const std::string& ft_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks = {
        MakeConstZeroTestBlock(
            0, false,
            {prior_def, "(set (reg:SI 5 a1) (mem:SI (reg:SI 17 s1)))",
             "(sequence[ "
             "(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) "
             "(label_ref L2) (pc)))) "
             "(insn (set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (const_int 1)))) ] )"},
            {2, 1}),
        MakeConstZeroTestBlock(1, false, {ft_insn}, {2}),
        MakeConstZeroTestBlock(2, true,
                               {"(set (reg/i:SI 2 v0) (reg:SI 17 s1))", "(use (reg/i:SI 2 v0))",
                                "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                               {}),
    };
    return cfg;
  };
  const std::vector<RegMask> live_in_no_ft_read = {
      (RegMask{1} << 4) | (RegMask{1} << 5) | (RegMask{1} << 16),
      (RegMask{1} << 16),
      (RegMask{1} << 17),
  };
  const std::vector<RegMask> live_in_ft_reads = {
      (RegMask{1} << 4) | (RegMask{1} << 5) | (RegMask{1} << 16),
      (RegMask{1} << 16) | (RegMask{1} << 17),
      (RegMask{1} << 17),
  };
  const std::vector<RegMask> exit_live(3, 0);

  // Positive: same-bank copy prior def + `ft_b` overwrites `$s1` with distinct
  // pattern without reading `$s1`.
  {
    RtlControlFlowGraph pos =
        make_cfg("(set (reg:SI 17 s1) (reg:SI 16 s0))",
                 "(set (reg:SI 17 s1) (plus:SI (reg:SI 16 s0) (const_int 4)))");
    const std::vector<size_t> marked = RecoverStage0TargetStealInStructFlags(
        &pos, live_in_no_ft_read, exit_live, /*gp64=*/false, /*fp64=*/false);
    EXPECT_EQ(marked, (std::vector<size_t>{0}));
    EXPECT_NE(pos.rpo_blocks[0].instructions.back().find("(insn/s "), std::string::npos)
        << pos.rpo_blocks[0].instructions.back();
  }
  // Negative 1: `ft_b` reads `$s1` before overwriting it.
  {
    RtlControlFlowGraph neg_read =
        make_cfg("(set (reg:SI 17 s1) (reg:SI 16 s0))",
                 "(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (const_int 4)))");
    const std::vector<size_t> marked = RecoverStage0TargetStealInStructFlags(
        &neg_read, live_in_ft_reads, exit_live, /*gp64=*/false, /*fp64=*/false);
    EXPECT_TRUE(marked.empty());
  }
  // Negative 2: prior def of `$s1` in `b` is a memory load, not a same-bank copy.
  {
    RtlControlFlowGraph neg_non_copy =
        make_cfg("(set (reg:SI 17 s1) (mem:SI (reg:SI 4 a0)))",
                 "(set (reg:SI 17 s1) (plus:SI (reg:SI 16 s0) (const_int 4)))");
    const std::vector<size_t> marked = RecoverStage0TargetStealInStructFlags(
        &neg_non_copy, live_in_no_ft_read, exit_live, /*gp64=*/false, /*fp64=*/false);
    EXPECT_TRUE(marked.empty());
  }
  // Negative 3: `ft_b` overwrites `$s1` with the identical pattern as the slot.
  {
    RtlControlFlowGraph neg_same_pat =
        make_cfg("(set (reg:SI 17 s1) (reg:SI 16 s0))",
                 "(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (const_int 1)))");
    const std::vector<size_t> marked = RecoverStage0TargetStealInStructFlags(
        &neg_same_pat, live_in_ft_reads, exit_live, /*gp64=*/false, /*fp64=*/false);
    EXPECT_TRUE(marked.empty());
  }
}

TEST(ReorgModelTest, BackwardSimpleDelayScanModelsVerbatimVolatileOverwrite) {
  // Mirrors `reorg.c:320, 625` (`mark_referenced_resources` and
  // `mark_set_resources` execute `res->volatil = MEM_VOLATILE_P (x);`,
  // assignment rather than `|=`) and `reorg.c:2903-2954`
  // (`fill_simple_delay_slots` backward scan): scanning backward past a
  // volatile store/load sets `set.volatil` / `needed.volatil = 1`, blocking
  // earlier insns from filling the delay slot (negatives), whereas an even
  // earlier non-volatile store/load overwrites that flag back to `0`,
  // allowing an independent register-only insn before it to fill the slot
  // (positives).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const MipsDelaySlotOptions branch_opts =
      MakeMipsDelaySlotOptions(o2_prof, MipsDelaySlotKind::kBranch);
  const auto slot_pn = ParsePatternAndNotes("(set (reg:SI 10 t2) (const_int 0))");
  const auto branch_pn = ParsePatternAndNotes(
      "(set (pc) (if_then_else (le:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
  ASSERT_TRUE(slot_pn.ok() && branch_pn.ok());

  // Positive 1 (`set.volatil` overwritten to 0 by non-volatile symbolic store):
  // the symbolic store (`length == 2`) cannot fill the delay slot itself, yet
  // clears `set.volatil` (`reorg.c:625`), letting `slot_pn` (`t2 = 0`) fill it.
  const std::vector<std::string> set_overwrite_sym_without_slot = {
      "(set (mem:SI (symbol_ref:SI (\"g_nonvol\"))) (reg:SI 8 t0))",
      "(set (mem/v:SI (plus:SI (reg:SI 16 s0) (const_int 4))) (reg:SI 8 t0))",
      "(set (pc) (if_then_else (le:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))",
  };
  EXPECT_TRUE(CanBackwardSimpleDelayScanPickSlotAt(set_overwrite_sym_without_slot, /*cand_idx=*/0,
                                                   /*head_idx=*/2, *slot_pn, branch_pn->pattern,
                                                   branch_opts));
  // And in full block form, `HasBackwardSimpleDelaySlotCandidateBefore` sees
  // `slot_pn` at index 0 as a backward candidate.
  const RtlBasicBlock set_overwrite_full = MakeConstZeroTestBlock(
      0, false,
      {
          "(set (reg:SI 10 t2) (const_int 0))",
          "(set (mem:SI (symbol_ref:SI (\"g_nonvol\"))) (reg:SI 8 t0))",
          "(set (mem/v:SI (plus:SI (reg:SI 16 s0) (const_int 4))) (reg:SI 8 t0))",
          "(set (pc) (if_then_else (le:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))",
      },
      {});
  EXPECT_TRUE(HasBackwardSimpleDelaySlotCandidateBefore(set_overwrite_full, /*bearer_idx=*/3,
                                                        branch_pn->pattern, branch_opts));

  // Negative 1: without the non-volatile store clearing `set.volatil`,
  // `set.volatil` remains 1 across the volatile store and blocks `slot_pn`.
  const std::vector<std::string> set_vol_only_without_slot = {
      "(set (mem/v:SI (plus:SI (reg:SI 16 s0) (const_int 4))) (reg:SI 8 t0))",
      "(set (pc) (if_then_else (le:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))",
  };
  EXPECT_FALSE(CanBackwardSimpleDelayScanPickSlotAt(set_vol_only_without_slot, /*cand_idx=*/0,
                                                    /*head_idx=*/1, *slot_pn, branch_pn->pattern,
                                                    branch_opts));
  const RtlBasicBlock set_vol_only_full = MakeConstZeroTestBlock(
      0, false,
      {
          "(set (reg:SI 10 t2) (const_int 0))",
          "(set (mem/v:SI (plus:SI (reg:SI 16 s0) (const_int 4))) (reg:SI 8 t0))",
          "(set (pc) (if_then_else (le:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))",
      },
      {});
  EXPECT_FALSE(HasBackwardSimpleDelaySlotCandidateBefore(set_vol_only_full, /*bearer_idx=*/2,
                                                         branch_pn->pattern, branch_opts));

  // Positive 2 (`needed.volatil` overwritten to 0 by non-volatile load,
  // `reorg.c:320`): intervening symbolic non-volatile load clears
  // `needed.volatil` set by the volatile load.
  const std::vector<std::string> ref_overwrite_without_slot = {
      "(set (reg:SI 8 t0) (mem:SI (symbol_ref:SI (\"g_nonvol\"))))",
      "(set (reg:SI 9 t1) (mem/v:SI (plus:SI (reg:SI 16 s0) (const_int 4))))",
      "(set (pc) (if_then_else (le:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))",
  };
  EXPECT_TRUE(CanBackwardSimpleDelayScanPickSlotAt(ref_overwrite_without_slot, /*cand_idx=*/0,
                                                   /*head_idx=*/2, *slot_pn, branch_pn->pattern,
                                                   branch_opts));

  // Negative 2: without the non-volatile load clearing `needed.volatil`,
  // `needed.volatil` stays 1 and blocks `slot_pn`.
  const std::vector<std::string> ref_vol_only_without_slot = {
      "(set (reg:SI 9 t1) (mem/v:SI (plus:SI (reg:SI 16 s0) (const_int 4))))",
      "(set (pc) (if_then_else (le:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))",
  };
  EXPECT_FALSE(CanBackwardSimpleDelayScanPickSlotAt(ref_vol_only_without_slot, /*cand_idx=*/0,
                                                    /*head_idx=*/1, *slot_pn, branch_pn->pattern,
                                                    branch_opts));
}

TEST(ReorgModelTest, IsEligibleForMipsDelaySlotConstDoubleZeroPositiveAndNegative) {
  // Mirrors `config/mips/mips.h:683-685, 1534-1536` (`CC1_SPEC`,
  // `CONST_DOUBLE_OK_FOR_LETTER_P(V, 'G')` == `CONST0_RTX`) and
  // `config/mips/mips.md:3449-3525` (`movsf_internal1/2`,
  // `movdf_internal1/1a/2`, `insn-attrtab.c:74-146, 3544-3680`):
  // - `CONST0_RTX(SFmode)` to `simple_memory_operand` (`R`) or GPR (`*d`) has
  //   `length="1"` (`sw $0,...` / `move $d,$0`) -> eligible;
  // - `DFmode` stores (`CONST0_RTX(DFmode)` or register) to `R` have
  //   `length="1"` ONLY under `movdf_internal1a` (`fp64 && !gp64`,
  //   `-mips3 -mgp32 -mfp64`);
  // - Non-zero `const_double`, `-0.0`, FPR dest (`xfer`, `dslot="yes"`),
  //   symbolic `mem`, `DFmode` stores under `!fp64` or `gp64 && fp64`
  //   (`movdf_internal1` has `length="2"`), and `DFmode` to GPR (`length="2"`)
  //   are all ineligible.
  const CompilationProfile mips2_fp32{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile mips3_fp64_only{.optimize_level = 2,
                                           .c_flags = {"-O2", "-mips3", "-mgp32", "-mfp64"}};
  const CompilationProfile mips3_gp64_fp64{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}};
  const CompilationProfile mips3_single_float{.optimize_level = 2,
                                              .c_flags = {"-O2", "-mips3", "-msingle-float"}};
  const MipsDelaySlotOptions opts_fp32 =
      MakeMipsDelaySlotOptions(mips2_fp32, MipsDelaySlotKind::kBranch);
  const MipsDelaySlotOptions opts_fp64_only =
      MakeMipsDelaySlotOptions(mips3_fp64_only, MipsDelaySlotKind::kBranch);
  const MipsDelaySlotOptions opts_gp64_fp64 =
      MakeMipsDelaySlotOptions(mips3_gp64_fp64, MipsDelaySlotKind::kBranch);
  const MipsDelaySlotOptions opts_single_float =
      MakeMipsDelaySlotOptions(mips3_single_float, MipsDelaySlotKind::kBranch);
  ASSERT_TRUE(!opts_fp32.gp64 && !opts_fp32.fp64);
  ASSERT_TRUE(opts_fp64_only.fp64 && !opts_fp64_only.gp64);
  ASSERT_TRUE(opts_gp64_fp64.fp64 && opts_gp64_fp64.gp64);
  ASSERT_TRUE(opts_single_float.gp64 && !opts_single_float.fp64);

  auto parse_pat = [](std::string_view text) -> RtlExpr {
    auto p = ParsePatternAndNotes(text);
    EXPECT_TRUE(p.ok()) << text;
    return p.ok() ? p->pattern : RtlExpr{};
  };

  // Positives:
  const RtlExpr sf_zero_to_mem = parse_pat(
      "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 16))) (const_double:SF (cc0) 0 0))");
  const RtlExpr sf_zero_to_gpr = parse_pat("(set (reg:SF 8 t0) (const_double:SF (cc0) 0 0))");
  const RtlExpr df_zero_to_mem = parse_pat(
      "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))) (const_double:DF (cc0) 0 0))");
  const RtlExpr df_fpr_to_mem =
      parse_pat("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DF 32 $f0))");

  EXPECT_TRUE(IsEligibleForMipsDelaySlot(sf_zero_to_mem, opts_fp32));
  EXPECT_TRUE(IsEligibleForMipsDelaySlot(sf_zero_to_mem, opts_fp64_only));
  EXPECT_TRUE(IsEligibleForMipsDelaySlot(sf_zero_to_mem, opts_gp64_fp64));
  EXPECT_TRUE(IsEligibleForMipsDelaySlot(sf_zero_to_gpr, opts_fp32));
  EXPECT_TRUE(IsEligibleForMipsDelaySlot(df_zero_to_mem, opts_fp64_only));
  EXPECT_TRUE(IsEligibleForMipsDelaySlot(df_fpr_to_mem, opts_fp64_only));

  // Negatives:
  const RtlExpr sf_nonzero_to_mem =
      parse_pat("(set (mem:SF (reg:SI 4 a0)) (const_double:SF (cc0) 0 1072693248))");
  const RtlExpr sf_negzero_to_mem =
      parse_pat("(set (mem:SF (reg:SI 4 a0)) (const_double:SF (cc0) 0 -2147483648))");
  const RtlExpr sf_zero_to_fpr = parse_pat("(set (reg:SF 32 $f0) (const_double:SF (cc0) 0 0))");
  const RtlExpr sf_zero_to_sym_mem =
      parse_pat("(set (mem:SF (symbol_ref:SI (\"g_f\"))) (const_double:SF (cc0) 0 0))");
  const RtlExpr df_zero_to_gpr = parse_pat("(set (reg:DF 4 a0) (const_double:DF (cc0) 0 0))");
  const RtlExpr df_gpr_to_gpr = parse_pat("(set (reg:DF 4 a0) (reg:DF 6 a2))");

  EXPECT_FALSE(IsEligibleForMipsDelaySlot(sf_nonzero_to_mem, opts_fp32));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(sf_negzero_to_mem, opts_fp32));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(sf_zero_to_fpr, opts_fp32));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(sf_zero_to_sym_mem, opts_fp32));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(df_zero_to_mem, opts_fp32));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(df_zero_to_mem, opts_gp64_fp64));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(df_fpr_to_mem, opts_fp32));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(df_fpr_to_mem, opts_gp64_fp64));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(df_zero_to_gpr, opts_fp64_only));
  EXPECT_FALSE(IsEligibleForMipsDelaySlot(df_gpr_to_gpr, opts_gp64_fp64));
}

TEST(ReorgModelTest, StolenReturnUseConstZeroRestorationRespectsInterveningSetAndOptLevel) {
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile o0_mips2{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  auto run_case = [](const std::string& mid_insn, const CompilationProfile& prof) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    RtlBasicBlock b0 =
        MakeConstZeroTestBlock(0, false,
                               {
                                   "(set (reg:SI 8 t0) (plus:SI (reg:SI 2 v0) (const_int 1))) "
                                   "(expr_list:REG_DEAD (const_int 0) (nil))",
                                   mid_insn,
                                   "(use (reg/i:SI 2 v0))",
                                   "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
                               },
                               {});
    cfg.rpo_blocks = {std::move(b0)};
    ResolvePostReloadConstZeroRegDeadNotes(&cfg, prof);
    return cfg;
  };

  // Positive: unrelated intervening insn allows restoring `(REG_DEAD (reg/i:SI 2 v0))`.
  {
    const RtlControlFlowGraph pos = run_case("(set (reg:SI 9 t1) (const_int 4))", o2_mips2);
    EXPECT_TRUE(
        TopLevelInsnHasRegNote(pos.rpo_blocks[0].instructions[2], RtlMachineMode::kRegDead, 2))
        << pos.FormatSummary();
  }

  // Negative 1 (`reorg.c:2291`): intervening `SET` of `$v0` blocks stealing/restoration
  // onto the later `(use (reg/i:SI 2 v0))`.
  {
    const RtlControlFlowGraph neg_redef =
        run_case("(set (reg/i:SI 2 v0) (const_int 42))", o2_mips2);
    EXPECT_FALSE(TopLevelInsnHasRegNote(neg_redef.rpo_blocks[0].instructions[2],
                                        RtlMachineMode::kRegDead, 2))
        << neg_redef.FormatSummary();
  }

  // Negative 2: `-O0` skips const-zero return-`USE` restoration completely.
  {
    const RtlControlFlowGraph neg_o0 = run_case("(set (reg:SI 9 t1) (const_int 4))", o0_mips2);
    EXPECT_FALSE(
        TopLevelInsnHasRegNote(neg_o0.rpo_blocks[0].instructions[2], RtlMachineMode::kRegDead, 2))
        << neg_o0.FormatSummary();
  }
}

TEST(ReorgModelTest, ResolveConstZeroDeadOrderO1VsO2AndShieldedJump2MovePositiveAndNegative) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1. `SortCandidatesInReadOrder` (`flow.c:2589-2603` vs `sched.c:2978-2986`):
  //    under `-O1` (`!RunsSched1()`), a store with two dying operands orders
  //    `SET_SRC` (`$a1`) before `SET_DEST` address (`$a0`), whereas `-O2`
  //    (`RunsSched1()`) orders `SET_DEST` (`$a0`) before `SET_SRC` (`$a1`).
  {
    auto run_order_case = [&](const CompilationProfile& prof) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kJump2;
      cfg.sideband.is_leaf_function = true;
      cfg.rpo_blocks = {MakeConstZeroTestBlock(
          0, false,
          {
              "(set (mem:SI (reg:SI 4 a0)) (reg:SI 5 a1)) "
              "(expr_list:REG_DEAD (const_int 0) (expr_list:REG_DEAD (const_int 0) (nil)))",
              "(set (reg/i:SI 2 v0) (const_int 0))",
              "(use (reg/i:SI 2 v0))",
          },
          {})};
      ResolvePostReloadConstZeroRegDeadNotes(&cfg, prof);
      return cfg.rpo_blocks[0].instructions[0];
    };
    EXPECT_EQ(run_order_case(o1_prof),
              "(set (mem:SI (reg:SI 4 a0)) (reg:SI 5 a1)) "
              "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))");
    EXPECT_EQ(run_order_case(o2_prof),
              "(set (mem:SI (reg:SI 4 a0)) (reg:SI 5 a1)) "
              "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
  }

  // 2. `IsConstZeroDeadConsumedByLaterJump2Move` (`jump.c:452-458`): when a
  //    single `(REG_DEAD (const_int 0))` remains on a 2-dying-reg store reading
  //    `$a1` and `$a2`, an unshielded later `(set $a1 $v0)` marks `$a1`
  //    jump2-consumed, whereas `$a2` redefined and killed by an intervening pure
  //    dying read before `(set $a2 $s4)` is shielded and selected (positive).
  //    Without that intervening dying read, both are jump2-consumed and the
  //    fallback picks `$a1` first (negative).
  {
    auto run_shield_case = [&](bool shield_a2_with_dying_read) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kJump2;
      cfg.sideband.is_leaf_function = true;
      RtlBasicBlock b0 = MakeConstZeroTestBlock(
          0, true,
          {
              "(set (reg:SI 5 a1) (plus:SI (reg:SI 16 s0) (const_int 4)))",
              "(set (reg:SI 6 a2) (plus:SI (reg:SI 17 s1) (const_int 8)))",
              "(set (mem:HI (plus:SI (reg:SI 5 a1) (const_int 16))) (subreg:HI (reg:SI 6 a2) 0)) "
              "(expr_list:REG_DEAD (const_int 0) (nil))",
              "(set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) (label_ref L0) (pc)))",
          },
          {0, 1});
      std::vector<std::string> b1_insns = {
          "(set (reg:SI 5 a1) (reg:SI 2 v0))",
          "(set (reg:SI 6 a2) (ashiftrt:SI (reg:SI 2 v0) (const_int 31)))",
      };
      if (shield_a2_with_dying_read) {
        b1_insns.push_back("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 6 a2)))");
      }
      b1_insns.push_back("(set (reg:SI 6 a2) (reg:SI 20 s4))");
      b1_insns.push_back("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 5 a1) (reg:SI 6 a2)))");
      b1_insns.push_back("(use (reg/i:SI 2 v0))");
      RtlBasicBlock b1 = MakeConstZeroTestBlock(1, false, std::move(b1_insns), {});
      cfg.rpo_blocks = {std::move(b0), std::move(b1)};
      ResolvePostReloadConstZeroRegDeadNotes(&cfg, o2_prof);
      return cfg.rpo_blocks[0].instructions[2];
    };
    EXPECT_NE(run_shield_case(/*shield_a2_with_dying_read=*/true).find("REG_DEAD (reg:SI 6 a2)"),
              std::string::npos);
    EXPECT_NE(run_shield_case(/*shield_a2_with_dying_read=*/false).find("REG_DEAD (reg:SI 5 a1)"),
              std::string::npos);
  }
}

TEST(ReorgModelTest, RepairPostStage1ChangedLivenessDeadNotesPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  // Positive 1: cross-block restored delay-slot insn in `post_cfg` receives
  // missing `(REG_DEAD (reg:SI 8 t0))`, and a stale `REG_DEAD (reg:SI 9 t1)`
  // on a register newly made live-out by Stage 1 is stripped.
  {
    RtlControlFlowGraph pre_cfg;
    pre_cfg.pass = RtlPassKind::kDbr;
    pre_cfg.sideband.is_leaf_function = true;
    pre_cfg.rpo_blocks = {
        MakeConstZeroTestBlock(
            0, false,
            {
                "(set (reg:SI 8 t0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(set (reg:SI 9 t1) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                "(set (mem:SI (reg:SI 29 sp)) (reg:SI 9 t1)) "
                "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))",
                "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 8 t0) (const_int 0)) "
                "(label_ref L0) (pc)))) (insn (set (reg:SI 2 v0) (const_int 1)))])",
            },
            {2, 1}),
        MakeConstZeroTestBlock(1, false,
                               {"(set (reg/i:SI 2 v0) (const_int 0))", "(use (reg/i:SI 2 v0))",
                                "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                               {}),
        MakeConstZeroTestBlock(
            2, true, {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
    };

    RtlControlFlowGraph post_cfg;
    post_cfg.pass = RtlPassKind::kJump2;
    post_cfg.sideband.is_leaf_function = true;
    post_cfg.rpo_blocks = {
        MakeConstZeroTestBlock(
            0, false,
            {
                "(set (reg:SI 8 t0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                "(set (reg:SI 9 t1) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                "(set (mem:SI (reg:SI 29 sp)) (reg:SI 9 t1)) "
                "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))",
                "(set (pc) (if_then_else (eq:SI (reg:SI 8 t0) (const_int 0)) (label_ref L0) (pc)))",
            },
            {2, 1}),
        MakeConstZeroTestBlock(1, false,
                               {"(set (reg/i:SI 2 v0) (const_int 0))", "(use (reg/i:SI 2 v0))",
                                "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                               {}),
        MakeConstZeroTestBlock(
            2, true,
            {"(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1)))", "(use (reg/i:SI 2 v0))",
             "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
            {}),
    };
    const BlockProvenance prov = {{0}, {1}, {2}};
    RepairPostStage1ChangedLivenessDeadNotes(pre_cfg, o2_prof, prov, &post_cfg);
    // Stale `REG_DEAD (reg:SI 9 t1)` stripped in B0 because B2 now reads `$t1`.
    EXPECT_EQ(post_cfg.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 9 t1)"),
              std::string::npos)
        << post_cfg.rpo_blocks[0].instructions[2];
    // Restored insn in B2 receives missing `REG_DEAD` for `$t0` and `$t1`.
    EXPECT_NE(post_cfg.rpo_blocks[2].instructions[0].find("REG_DEAD (reg:SI 8 t0)"),
              std::string::npos)
        << post_cfg.rpo_blocks[2].instructions[0];
    EXPECT_NE(post_cfg.rpo_blocks[2].instructions[0].find("REG_DEAD (reg:SI 9 t1)"),
              std::string::npos)
        << post_cfg.rpo_blocks[2].instructions[0];

    // Negative 1: `-O0` (including `c_flags` `-O0` overriding `optimize_level = 2`)
    // leaves `post_cfg` untouched.
    for (const CompilationProfile& no_opt :
         {o0_prof, CompilationProfile{.optimize_level = 2, .c_flags = {"-O0", "-mips2"}}}) {
      RtlControlFlowGraph o0_post = post_cfg;
      o0_post.rpo_blocks[2].instructions[0] =
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1)))";
      o0_post.rpo_blocks[2].SyncRtlInsnsFromInstructions();
      RepairPostStage1ChangedLivenessDeadNotes(pre_cfg, no_opt, prov, &o0_post);
      EXPECT_EQ(o0_post.rpo_blocks[2].instructions[0].find("REG_DEAD"), std::string::npos);
    }
  }

  // Positive 2 & Negative 4: `prev_block_end_scratch` resets across a
  // non-fallthrough boundary (unconditional jump / trailing barrier) even when
  // the next block lacks `has_label`, while still propagating across an actual
  // label-free fallthrough edge.
  {
    auto run_scratch_carry_case = [&](bool prev_falls_through) {
      RtlControlFlowGraph pre_cfg;
      pre_cfg.pass = RtlPassKind::kDbr;
      pre_cfg.sideband.is_leaf_function = true;
      RtlBasicBlock pre_b0 =
          prev_falls_through
              ? MakeConstZeroTestBlock(
                    0, false,
                    {"(set (reg:SI 8 t0) (mem:SI (reg:SI 29 sp)))",
                     "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
                     "(const_int 0)) (label_ref L1) (pc)))) "
                     "(insn (set (reg:SI 2 v0) (const_int 1)))])"},
                    {2, 1})
              : MakeConstZeroTestBlock(0, false,
                                       {"(set (reg:SI 8 t0) (mem:SI (reg:SI 29 sp)))",
                                        "(sequence [(jump_insn (set (pc) (label_ref L1))) "
                                        "(insn (set (reg:SI 2 v0) (const_int 1)))])"},
                                       {2});
      pre_b0.has_trailing_barrier = !prev_falls_through;
      pre_cfg.rpo_blocks = {
          std::move(pre_b0),
          MakeConstZeroTestBlock(
              1, false, {"(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
              {}),
          MakeConstZeroTestBlock(2, true,
                                 {"(set (reg/i:SI 2 v0) (const_int 0))", "(use (reg/i:SI 2 v0))",
                                  "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                                 {}),
      };

      RtlControlFlowGraph post_cfg;
      post_cfg.pass = RtlPassKind::kJump2;
      post_cfg.sideband.is_leaf_function = true;
      RtlBasicBlock post_b0 =
          prev_falls_through
              ? MakeConstZeroTestBlock(
                    0, false,
                    {"(set (reg:SI 8 t0) (mem:SI (reg:SI 29 sp)))",
                     "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
                     "(label_ref L1) (pc)))"},
                    {2, 1})
              : MakeConstZeroTestBlock(
                    0, false,
                    {"(set (reg:SI 8 t0) (mem:SI (reg:SI 29 sp)))", "(set (pc) (label_ref L1))"},
                    {2});
      post_b0.has_trailing_barrier = !prev_falls_through;
      post_cfg.rpo_blocks = {
          std::move(post_b0),
          MakeConstZeroTestBlock(
              1, false,
              {"(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 1)))",
               "(use (reg/i:SI 2 v0))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
              {}),
          MakeConstZeroTestBlock(2, true,
                                 {"(set (reg/i:SI 2 v0) (const_int 0))", "(use (reg/i:SI 2 v0))",
                                  "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                                 {}),
      };
      const BlockProvenance prov = {{0}, {1}, {2}};
      RepairPostStage1ChangedLivenessDeadNotes(pre_cfg, o2_prof, prov, &post_cfg);
      return post_cfg.rpo_blocks[1].instructions[0];
    };
    EXPECT_NE(run_scratch_carry_case(/*prev_falls_through=*/false).find("REG_DEAD (reg:SI 8 t0)"),
              std::string::npos);
    EXPECT_EQ(run_scratch_carry_case(/*prev_falls_through=*/true).find("REG_DEAD (reg:SI 8 t0)"),
              std::string::npos);
  }

  // Negative 2: a same-block `SEQUENCE` slot whose read register `$6 a2` was
  // ALREADY dead after the slot in `pre_cfg` is NOT modified when unpacked.
  {
    RtlControlFlowGraph pre_cfg;
    pre_cfg.pass = RtlPassKind::kDbr;
    pre_cfg.sideband.is_leaf_function = true;
    pre_cfg.rpo_blocks = {
        MakeConstZeroTestBlock(
            0, false,
            {"(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
             "(insn (set (reg/i:SI 2 v0) (reg:SI 6 a2)))])"},
            {}),
    };
    RtlControlFlowGraph post_cfg;
    post_cfg.pass = RtlPassKind::kJump2;
    post_cfg.sideband.is_leaf_function = true;
    post_cfg.rpo_blocks = {
        MakeConstZeroTestBlock(
            0, false,
            {"(set (reg/i:SI 2 v0) (reg:SI 6 a2))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
            {}),
    };
    const BlockProvenance prov = {{0}};
    RepairPostStage1ChangedLivenessDeadNotes(pre_cfg, o2_prof, prov, &post_cfg);
    EXPECT_EQ(post_cfg.rpo_blocks[0].instructions[0], "(set (reg/i:SI 2 v0) (reg:SI 6 a2))");
  }

  // Negative 3: GP32 `movdi` refolded from `(subreg:SI (reg:DI ...) 0|1)`
  // halves, `const_double` spill-init stores, and an already-bare branch
  // inverted by `relax_delay_slots` never get fabricated `REG_DEAD`.
  {
    RtlControlFlowGraph pre_cfg;
    pre_cfg.pass = RtlPassKind::kDbr;
    pre_cfg.sideband.is_leaf_function = true;
    pre_cfg.rpo_blocks = {
        MakeConstZeroTestBlock(
            0, false,
            {"(set (reg:DI 24 t8) (const_double (const_int 0) 19 1))",
             "(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:DI 24 t8))",
             "(set (subreg:SI (reg/v:DI 6 a2) 0) (subreg:SI (reg:DI 18 s2) 0))",
             "(sequence [(jump_insn (set (pc) (label_ref L1))) "
             "(insn (set (subreg:SI (reg/v:DI 6 a2) 1) (subreg:SI (reg:DI 18 s2) 1)))])"},
            {1}),
        MakeConstZeroTestBlock(
            1, true,
            {"(set (reg:SI 25 t9) (const_int 1))",
             "(set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (reg:SI 25 t9)) (label_ref L2) (pc))) "
             "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))"},
            {2, 3}),
        MakeConstZeroTestBlock(
            2, true, {"(use (reg/i:DI 6 a2))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
        MakeConstZeroTestBlock(3, false,
                               {"(set (reg:SI 24 t8) (const_int 1))", "(use (reg/i:DI 6 a2))",
                                "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                               {}),
    };
    RtlControlFlowGraph post_cfg;
    post_cfg.pass = RtlPassKind::kJump2;
    post_cfg.sideband.is_leaf_function = true;
    post_cfg.rpo_blocks = {
        MakeConstZeroTestBlock(
            0, false,
            {"(set (reg:DI 24 t8) (const_double (const_int 0) 19 1))",
             "(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:DI 24 t8))",
             "(set (reg:DI 6 a2) (reg:DI 18 s2))", "(set (pc) (label_ref L1))"},
            {1}),
        MakeConstZeroTestBlock(
            1, true,
            {"(set (reg:SI 25 t9) (const_int 1))",
             "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (reg:SI 25 t9)) (label_ref L3) (pc))) "
             "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))"},
            {3, 2}),
        MakeConstZeroTestBlock(
            2, true, {"(use (reg/i:DI 6 a2))", "(parallel[ (return) (use (reg:SI 31 ra)) ] )"}, {}),
        MakeConstZeroTestBlock(3, true,
                               {"(set (reg:SI 24 t8) (const_int 1))", "(use (reg/i:DI 6 a2))",
                                "(parallel[ (return) (use (reg:SI 31 ra)) ] )"},
                               {}),
    };
    const BlockProvenance prov = {{0}, {1}, {2}, {3}};
    RepairPostStage1ChangedLivenessDeadNotes(pre_cfg, o2_prof, prov, &post_cfg);
    EXPECT_EQ(post_cfg.rpo_blocks[0].instructions[1].find("REG_DEAD"), std::string::npos)
        << post_cfg.rpo_blocks[0].instructions[1];
    EXPECT_EQ(post_cfg.rpo_blocks[0].instructions[2].find("REG_DEAD"), std::string::npos)
        << post_cfg.rpo_blocks[0].instructions[2];
    EXPECT_EQ(post_cfg.rpo_blocks[1].instructions[1].find("REG_DEAD (reg:SI 25 t9)"),
              std::string::npos)
        << post_cfg.rpo_blocks[1].instructions[1];
  }
}

}  // namespace
}  // namespace rom_nom_nom::lifter
