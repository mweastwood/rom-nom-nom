#include "lifter/sched_post_reload_bounds.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gtest/gtest.h"
#include "lifter/rtl_liveness.h"
#include "lifter/sched_model.h"

namespace rom_nom_nom::lifter::sched_model {
namespace {

Insn MakeInsn(std::string_view sexpr, int luid, Insn::Kind kind = Insn::Kind::kInsn,
              std::vector<std::string_view> call_fusage_strs = {}, bool setjmp_follows = false,
              std::vector<RtlLoopNoteKind> leading_loop_notes = {}) {
  Insn insn;
  auto parsed = ParsePatternAndNotes(sexpr);
  EXPECT_TRUE(parsed.ok()) << sexpr;
  if (parsed.ok()) {
    insn.pn = std::move(*parsed);
  }
  for (std::string_view fu : call_fusage_strs) {
    auto fe = RtlExpr::Parse(fu);
    EXPECT_TRUE(fe.ok()) << fu;
    if (fe.ok()) {
      insn.pn.has_explicit_call_fusage = true;
      insn.pn.call_fusage.push_back(std::move(*fe));
    }
  }
  insn.luid = luid;
  insn.kind = kind;
  insn.setjmp_follows = setjmp_follows;
  insn.leading_loop_notes = std::move(leading_loop_notes);
  return insn;
}

CompilationProfile MakeO2Mips2Profile() {
  return CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
}

std::vector<Insn> ParseBlockInsns(const std::vector<std::string>& patterns, size_t block_idx = 0) {
  RtlBasicBlock blk;
  blk.id = static_cast<uint32_t>(block_idx);
  blk.instructions = patterns;
  blk.SyncRtlInsnsFromInstructions();
  ParsedSchedRegion region = ParseBlockForSchedModel(blk, block_idx, Phase::kSched2);
  EXPECT_TRUE(region.valid);
  return region.sched_block;
}

TEST(SchedPostReloadBoundsTest, FindPostReloadBodyBoundsSmallFrameAndFramelessLeaf) {
  // Small frame with leading struct-arg shift, sp decrement, callee-save stores,
  // body insns, epilogue restores, sp increment, and return.
  const std::vector<Insn> b0 = ParseBlockInsns({
      "(set (reg:SI 4 a0) (ashiftrt:SI (reg:SI 4 a0) (const_int 16)))",
      "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 31 ra))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 16 s0))",
      "(set (reg:SI 16 s0) (reg:SI 4 a0))",
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 1)))",
      "(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))",
      "(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))",
      "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 32)))",
      "(use (reg/i:SI 2 v0))",
      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
  });
  const PostReloadBodyBounds bounds = FindPostReloadBodyBounds(b0, /*block_idx=*/0);
  EXPECT_EQ(bounds.prologue_end, 4);
  EXPECT_EQ(bounds.epilogue_begin, 6);

  // Frameless leaf: trailing `(use (reg/i ...))` stays inside body while
  // `(return)` is excluded.
  const std::vector<Insn> leaf = ParseBlockInsns({
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 3)))",
      "(use (reg/i:SI 2 v0))",
      "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
  });
  const PostReloadBodyBounds leaf_bounds = FindPostReloadBodyBounds(leaf, /*block_idx=*/0);
  EXPECT_EQ(leaf_bounds.prologue_end, 0);
  EXPECT_EQ(leaf_bounds.epilogue_begin, 2);
}

TEST(SchedPostReloadBoundsTest, AnalyzeBlock0ProloguePlanDetectsInterleavedSavesAndCanonicalOrder) {
  const MachineModel mm = MachineModel::FromProfile(MakeO2Mips2Profile());
  // `sched2` interleaved `(set (reg:SI 8 t0) ...)` before `(sw $ra)` and reversed
  // `$s0` ahead of `$ra`.
  const std::vector<Insn> b0 = ParseBlockInsns({
      "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 16 s0))",
      "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 31 ra))",
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 2)))",
  });
  const PostReloadBodyBounds bounds = FindPostReloadBodyBounds(b0, /*block_idx=*/0);
  EXPECT_EQ(bounds.prologue_end, 2);
  EXPECT_EQ(bounds.epilogue_begin, 5);

  const Block0ProloguePlan plan = AnalyzeBlock0ProloguePlan(b0, bounds, mm);
  EXPECT_EQ(plan.frame_size, 32);
  EXPECT_EQ(plan.callee_saved_area_offset, 20);
  EXPECT_EQ(plan.prologue_indices, (absl::btree_set<int>{0, 1, 3}));
  EXPECT_EQ(plan.canonical_save_order, (std::vector<int>{3, 1}));
  EXPECT_EQ(plan.canonical_order, (std::vector<int>{0, 3, 1}));
  EXPECT_TRUE(plan.saved_callee_saved_regs.contains(16));
  EXPECT_TRUE(plan.saved_callee_saved_regs.contains(31));

  const absl::btree_set<int> interleaved =
      FindInterleavedPrologueSaveBodyIndices(b0, bounds, /*block_idx=*/0, mm);
  EXPECT_EQ(interleaved, (absl::btree_set<int>{1}));
}

TEST(SchedPostReloadBoundsTest, IsSched2AchievableWithCanonicalPrologueChecksOrder) {
  const CompilationProfile profile = MakeO2Mips2Profile();
  const MachineModel mm = MachineModel::FromProfile(profile);
  const RegFacts facts_s2 = RegFacts::FromCfg(RtlControlFlowGraph{}, profile, Phase::kSched2);
  const absl::btree_set<int> live_end = {16, 29};

  // Start from canonical pre-`sched2` block-0 prologue `[sp -= 32, sw $ra,
  // sw $s0, s0 = a0 + 1]` and forward-schedule under `Phase::kSched2`.
  const std::vector<Insn> pre_b0 = ParseBlockInsns({
      "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 31 ra))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 16 s0))",
      "(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
  });
  const DepGraph g_s2 = Analyze(pre_b0, facts_s2, mm, Phase::kSched2);
  const ScheduleResult sr = Schedule(pre_b0, g_s2, facts_s2, mm, Phase::kSched2, live_end);
  ASSERT_EQ(sr.order.size(), pre_b0.size());
  std::vector<Insn> sched2_b0;
  sched2_b0.reserve(pre_b0.size());
  for (size_t i = 0; i < sr.order.size(); ++i) {
    Insn insn = pre_b0[static_cast<size_t>(sr.order[i])];
    insn.luid = static_cast<int>(i);
    sched2_b0.push_back(std::move(insn));
  }
  EXPECT_TRUE(
      IsSched2AchievableWithCanonicalPrologue(sched2_b0, /*block_idx=*/0, facts_s2, mm, live_end));

  // If `s0 = a0 + 1` is forced ahead of `sw $s0` (violating canonical prologue
  // before body), it is rejected.
  const std::vector<Insn> non_canonical_b0 = ParseBlockInsns({
      "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 31 ra))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 16 s0))",
      "(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
  });
  EXPECT_FALSE(IsSched2AchievableWithCanonicalPrologue(non_canonical_b0, /*block_idx=*/0, facts_s2,
                                                       mm, live_end));
}

TEST(SchedPostReloadBoundsTest, ReloadContiguityAndMdOutputReloadDetection) {
  const MachineModel mm = MachineModel::FromProfile(MakeO2Mips2Profile());
  const std::vector<Insn> seq = ParseBlockInsns({
      "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
      "(clobber (reg:SI 64 hi)) ] )",
      "(set (reg:SI 2 v0) (reg:SI 65 lo))",
      "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))",
      "(set (reg:SI 9 t1) (plus:SI (reg:SI 8 t0) (reg:SI 2 v0)))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 9 t1))",
  });
  EXPECT_TRUE(IsAdjacentMdOutputReloadPair(seq[0], seq[1]));
  EXPECT_FALSE(IsAdjacentMdOutputReloadPair(seq[1], seq[2]));

  PostReloadStackBounds spill_bounds;
  spill_bounds.valid = true;
  spill_bounds.frame_size = 32;
  spill_bounds.starting_frame_offset = 16;
  spill_bounds.min_valid_reload_spill_offset = 16;
  spill_bounds.has_stack_slot_access_info = true;
  spill_bounds.stack_slot_load_offsets = {16};
  spill_bounds.stack_slot_store_offsets = {16};

  EXPECT_TRUE(IsAdjacentReloadContiguityPair(seq[2], seq[3], mm, spill_bounds));
  EXPECT_TRUE(IsAdjacentReloadContiguityPair(seq[3], seq[4], mm, spill_bounds));
  EXPECT_FALSE(IsAdjacentReloadContiguityPair(seq[1], seq[2], mm, spill_bounds));

  // Caller-save slots are excluded from output-spill contiguity.
  PostReloadStackBounds cs_bounds = spill_bounds;
  cs_bounds.caller_save_slot_offsets = {16};
  EXPECT_FALSE(IsAdjacentReloadContiguityPair(seq[3], seq[4], mm, cs_bounds));
}

TEST(SchedPostReloadBoundsTest, PreservesSched2OrderSafetyGatesDepsContiguityAndRegDead) {
  const CompilationProfile profile = MakeO2Mips2Profile();
  const MachineModel mm = MachineModel::FromProfile(profile);
  const RegFacts facts_s2 = RegFacts::FromCfg(RtlControlFlowGraph{}, profile, Phase::kSched2);

  // Two independent pure-ALU instructions may swap safely; dependent ones may not.
  const std::vector<Insn> seq = ParseBlockInsns(
      {
          "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
          "(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 2)))",
          "(set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1)))",
      },
      /*block_idx=*/1);
  EXPECT_TRUE(PreservesSched2OrderSafety(seq, {1, 0, 2}, /*prologue_end=*/0, /*epilogue_begin=*/3,
                                         /*live_at_end_s2=*/{2}, facts_s2, mm));
  // Violates true dependence (0 -> 2).
  EXPECT_FALSE(PreservesSched2OrderSafety(seq, {2, 0, 1}, /*prologue_end=*/0, /*epilogue_begin=*/3,
                                          /*live_at_end_s2=*/{2}, facts_s2, mm));

  // Swapping a pure reader after a `REG_DEAD` reader is rejected unless transfer is allowed.
  const std::vector<Insn> dead_seq = ParseBlockInsns(
      {
          "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
          "(set (reg:SI 9 t1) (plus:SI (reg:SI 4 a0) (const_int 2))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
      },
      /*block_idx=*/1);
  EXPECT_FALSE(PreservesSched2OrderSafety(dead_seq, {1, 0}, 0, 2, {8, 9}, facts_s2, mm,
                                          /*allow_pure_reader_reg_dead_transfer=*/false));
  EXPECT_TRUE(PreservesSched2OrderSafety(dead_seq, {1, 0}, 0, 2, {8, 9}, facts_s2, mm,
                                         /*allow_pure_reader_reg_dead_transfer=*/true));
}

TEST(SchedPostReloadBoundsTest, InvertedPureReaderRegDeadDetectionAndSeed) {
  const CompilationProfile profile = MakeO2Mips2Profile();
  const MachineModel mm = MachineModel::FromProfile(profile);
  const RegFacts facts_s2 = RegFacts::FromCfg(RtlControlFlowGraph{}, profile, Phase::kSched2);

  const std::vector<Insn> inverted = ParseBlockInsns(
      {
          "(set (reg:SI 9 t1) (plus:SI (reg:SI 4 a0) (const_int 2))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
          "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
      },
      /*block_idx=*/1);
  EXPECT_TRUE(HasInvertedPureReaderRegDeadInBody(inverted, 0, 2, mm));
  const std::optional<std::vector<int>> seed =
      BuildInvertedRegDeadSeedOrderInBase(inverted, 0, 2, facts_s2, mm);
  ASSERT_TRUE(seed.has_value());
  EXPECT_EQ(*seed, (std::vector<int>{1, 0}));

  const std::vector<Insn> clean = ParseBlockInsns(
      {
          "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
          "(set (reg:SI 9 t1) (plus:SI (reg:SI 4 a0) (const_int 2))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
      },
      /*block_idx=*/1);
  EXPECT_FALSE(HasInvertedPureReaderRegDeadInBody(clean, 0, 2, mm));
  EXPECT_FALSE(BuildInvertedRegDeadSeedOrderInBase(clean, 0, 2, facts_s2, mm).has_value());
}

TEST(SchedPostReloadBoundsTest, ComputePostReloadStackBoundsRecoversFrameAndSlots) {
  const MachineModel mm = MachineModel::FromProfile(MakeO2Mips2Profile());
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kSched2;
  RtlBasicBlock b0;
  b0.id = 0;
  b0.instructions = {
      "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 31 ra))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 4 a0))",
      "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))",
  };
  b0.SyncRtlInsnsFromInstructions();
  cfg.rpo_blocks.push_back(std::move(b0));

  const PostReloadStackBounds bounds = ComputePostReloadStackBounds(cfg, mm);
  EXPECT_TRUE(bounds.valid);
  EXPECT_FALSE(bounds.frame_pointer_needed);
  EXPECT_EQ(bounds.frame_size, 32);
  EXPECT_EQ(bounds.callee_saved_area_offset, 28);
  EXPECT_TRUE(bounds.saved_callee_saved_regs.contains(31));
  EXPECT_TRUE(bounds.stack_slot_store_offsets.contains(16));
  EXPECT_TRUE(bounds.stack_slot_load_offsets.contains(16));
}

TEST(SchedPostReloadBoundsTest, CollectSchedReplayMismatchedBlocksChecksPatternsAndRegDead) {
  auto make_cfg = [](const std::vector<std::vector<std::string>>& blks) {
    RtlControlFlowGraph cfg;
    for (size_t b = 0; b < blks.size(); ++b) {
      RtlBasicBlock blk;
      blk.id = static_cast<uint32_t>(b);
      blk.instructions = blks[b];
      blk.SyncRtlInsnsFromInstructions();
      cfg.rpo_blocks.push_back(std::move(blk));
    }
    return cfg;
  };

  const RtlControlFlowGraph exp = make_cfg({
      {"(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1))) "
       "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))"},
      {"(set (reg:SI 8 t0) (const_int 7))"},
  });
  const RtlControlFlowGraph act_no_dead = make_cfg({
      {"(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))"},
      {"(set (reg:SI 8 t0) (const_int 7))"},
  });

  // Without `check_reg_dead_on_non_jump` (`kSched2`), missing `REG_DEAD` matches.
  EXPECT_TRUE(CollectSchedReplayMismatchedBlocks(act_no_dead, exp,
                                                 /*check_reg_dead_on_non_jump=*/false)
                  .empty());
  // With `check_reg_dead_on_non_jump` (`kSched1`), unconfirmed `REG_DEAD` flags block 0.
  EXPECT_EQ(CollectSchedReplayMismatchedBlocks(act_no_dead, exp,
                                               /*check_reg_dead_on_non_jump=*/true),
            (absl::btree_set<size_t>{0}));
}

TEST(SchedPostReloadBoundsTest, PreservesSched2OrderSafetyPureReaderRegDeadRestorationAndGuards) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);
  const RegFacts empty_facts;

  // (a) Pure-reader stale `REG_DEAD` restoration (`sched.c:3415-3611`):
  //     insn 1 (`v0 = [a0+ids]`, carrying `REG_DEAD a0`) precedes insn 2
  //     (`[a0+states] = a1`) and insn 3 (`[a0+timers] = 0`). Moving insn 1
  //     after insn 3 (`{0, 2, 3, 1, 4}`) restores `REG_DEAD a0` to the true
  //     last reader of `a0` -> allowed even with `allow_transfer = false`.
  std::vector<Insn> stale_block = {
      MakeInsn("(set (reg:SI 4 a0) (ashift:SI (reg:SI 4 a0) (const_int 2))) "
               "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
               0),
      MakeInsn("(set (reg/i:SI 2 v0) (mem/s:SI (plus:SI (reg:SI 4 a0) "
               "(symbol_ref:SI (\"g_ids\"))))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
               1),
      MakeInsn("(set (mem/s:SI (plus:SI (reg:SI 4 a0) (symbol_ref:SI (\"g_states\")))) "
               "(reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
               2),
      MakeInsn("(set (mem/s:SI (plus:SI (reg:SI 4 a0) (symbol_ref:SI (\"g_timers\")))) "
               "(const_int 0))",
               3),
      MakeInsn("(use (reg/i:SI 2 v0))", 4),
  };
  EXPECT_TRUE(PreservesSched2OrderSafety(stale_block, /*cand_in_base=*/{0, 2, 3, 1, 4},
                                         /*prologue_end=*/0, /*epilogue_begin=*/5,
                                         /*live_at_end_s2=*/{}, empty_facts, mm,
                                         /*allow_pure_reader_reg_dead_transfer=*/false));
  // Moving insn 1 only past insn 2 (leaving reader insn 3 after insn 1) must
  // still be rejected when `allow_pure_reader_reg_dead_transfer == false`.
  EXPECT_FALSE(PreservesSched2OrderSafety(stale_block, /*cand_in_base=*/{0, 2, 1, 3, 4},
                                          /*prologue_end=*/0, /*epilogue_begin=*/5,
                                          /*live_at_end_s2=*/{}, empty_facts, mm,
                                          /*allow_pure_reader_reg_dead_transfer=*/false));

  // (b) Reverse direction (Stage 0 default `REG_DEAD a0` on insn 3): rejected
  //     with `allow = false`, accepted with `allow = true` for Stage 0 transfer.
  std::vector<Insn> default_dead_block = stale_block;
  default_dead_block[1] = MakeInsn(
      "(set (reg/i:SI 2 v0) (mem/s:SI (plus:SI (reg:SI 4 a0) "
      "(symbol_ref:SI (\"g_ids\")))))",
      1);
  default_dead_block[3] = MakeInsn(
      "(set (mem/s:SI (plus:SI (reg:SI 4 a0) (symbol_ref:SI (\"g_timers\")))) "
      "(const_int 0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
      3);
  EXPECT_FALSE(PreservesSched2OrderSafety(
      default_dead_block, /*cand_in_base=*/{0, 2, 3, 1, 4}, /*prologue_end=*/0,
      /*epilogue_begin=*/5, /*live_at_end_s2=*/{}, empty_facts, mm,
      /*allow_pure_reader_reg_dead_transfer=*/false));
  EXPECT_TRUE(PreservesSched2OrderSafety(
      default_dead_block, /*cand_in_base=*/{0, 2, 3, 1, 4}, /*prologue_end=*/0,
      /*epilogue_begin=*/5, /*live_at_end_s2=*/{}, empty_facts, mm,
      /*allow_pure_reader_reg_dead_transfer=*/true));

  // (c) Negative guard: dying-input RMW (`i` defines `a0` with `REG_DEAD a0`)
  //     must NEVER flip past a reader of `a0`, even with `allow = true`.
  std::vector<Insn> rmw_block = {
      MakeInsn("(set (reg:SI 6 a2) (plus:SI (reg:SI 4 a0) (const_int 1)))", 0),
      MakeInsn("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 4))) "
               "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
               1),
      MakeInsn("(use (reg/i:SI 2 v0))", 2),
  };
  EXPECT_FALSE(PreservesSched2OrderSafety(rmw_block, /*cand_in_base=*/{1, 0, 2}, /*prologue_end=*/0,
                                          /*epilogue_begin=*/3,
                                          /*live_at_end_s2=*/{}, empty_facts, mm,
                                          /*allow_pure_reader_reg_dead_transfer=*/true));
}

TEST(SchedPostReloadBoundsTest,
     PreservesSched2OrderSafetyUsesPostReloadStackBoundsForPreReloadStackAliasing) {
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const MachineModel mm = MachineModel::FromProfile(prof);
  const RegFacts empty_facts;

  // Layout of a non-FP frame (`frame_size = 64`, `starting_frame_offset = 24`):
  //   - `$sp + 16`, `$sp + 20`: outgoing call arguments (`< 24`, pre-reload `$sp`);
  //   - `$sp + 32`: local stack buffer (`>= 24`, pre-reload `$fp`).
  const PostReloadStackBounds layout{
      .valid = true,
      .frame_pointer_needed = false,
      .starting_frame_offset = 24,
      .frame_size = 64,
  };

  // Positive (no false aliasing): disjoint outgoing-argument `$sp` slots
  // (`$sp+16` vs `$sp+20`) share base `$sp` pre-reload (`sched.c:636-669`), so
  // moving `(set (mem (+ sp 20)) a2)` into the lifetime of `(set v1 (mem (+ sp 16)))`
  // does NOT invalidate `validate_equiv_mem`.
  const std::vector<Insn> disjoint_outgoing = {
      MakeInsn("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))", 0),
      MakeInsn("(set (reg:SI 8 t0) (const_int 5))", 1),
      MakeInsn("(set (reg:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 8 t0))) "
               "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 8 t0) (nil)))",
               2),
      MakeInsn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 6 a2)) "
               "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
               3),
      MakeInsn("(use (reg/i:SI 2 v0))", 4),
  };
  EXPECT_TRUE(PreservesSched2OrderSafety(disjoint_outgoing, /*cand_in_base=*/{0, 1, 3, 2, 4},
                                         /*prologue_end=*/0, /*epilogue_begin=*/5,
                                         /*live_at_end_s2=*/{}, empty_facts, mm,
                                         /*allow_pure_reader_reg_dead_transfer=*/false, layout));

  // Negative (true pre-reload aliasing): outgoing-argument store `$sp+16`
  // (pre-reload `$sp`) vs local stack load `$sp+32` (pre-reload `$fp`) had
  // distinct stack bases pre-reload (`config/mips/mips.h:1649-1651, 1756-1764`,
  // `sched.c:817-840`), so moving the `$sp+16` store into `$v1`'s live range
  // flips `validate_equiv_mem` from `true` to `false` and must be rejected.
  const std::vector<Insn> cross_base_stack = {
      MakeInsn("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))))", 0),
      MakeInsn("(set (reg:SI 8 t0) (const_int 5))", 1),
      MakeInsn("(set (reg:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 8 t0))) "
               "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 8 t0) (nil)))",
               2),
      MakeInsn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 6 a2)) "
               "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
               3),
      MakeInsn("(use (reg/i:SI 2 v0))", 4),
  };
  EXPECT_FALSE(PreservesSched2OrderSafety(cross_base_stack, /*cand_in_base=*/{0, 1, 3, 2, 4},
                                          /*prologue_end=*/0, /*epilogue_begin=*/5,
                                          /*live_at_end_s2=*/{}, empty_facts, mm,
                                          /*allow_pure_reader_reg_dead_transfer=*/false, layout));
}

TEST(SchedPostReloadBoundsTest,
     FindPostReloadBodyBoundsExcludesTrailingReturnInFramelessLeafBlocks) {
  // Positive: frameless leaf block ending in `(use (reg/i:SI 2 v0))` + `(return)`
  // excludes only `(return)` (`function.c:5516`, `mips.c:mips_expand_epilogue`),
  // keeping `(use (reg/i:SI 2 v0))` inside `[prologue_end, epilogue_begin)`.
  const std::vector<Insn> leaf_return_block = {
      MakeInsn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))", 0),
      MakeInsn("(use (reg/i:SI 2 v0))", 1),
      MakeInsn("(parallel[ (return) (use (reg:SI 31 ra)) ] )", 2, Insn::Kind::kJump),
  };
  const PostReloadBodyBounds ret_bounds = FindPostReloadBodyBounds(leaf_return_block, 0);
  EXPECT_EQ(ret_bounds.prologue_end, 0);
  EXPECT_EQ(ret_bounds.epilogue_begin, 2);

  // Negative: a block ending in an ordinary branch/jump retains `epilogue_begin == n`.
  const std::vector<Insn> jump_block = {
      MakeInsn("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))", 0),
      MakeInsn("(set (pc) (label_ref L1))", 1, Insn::Kind::kJump),
  };
  const PostReloadBodyBounds jmp_bounds = FindPostReloadBodyBounds(jump_block, 1);
  EXPECT_EQ(jmp_bounds.prologue_end, 0);
  EXPECT_EQ(jmp_bounds.epilogue_begin, 2);
}

TEST(SchedPostReloadBoundsTest, Sched1704PostCallCalleeSavedHoistRelaxationPositiveAndNegative) {
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const MachineModel mm = MachineModel::FromProfile(prof);

  auto make_block_with_call = [](absl::Span<const std::string> insns, size_t call_idx) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& blk = cfg.rpo_blocks[0];
    blk.id = 0;
    for (const std::string& s : insns) {
      blk.AddPatternOnly(s);
    }
    auto u_a0 = ParsePatternAndNotes("(use (reg:SI 4 a0))");
    EXPECT_TRUE(u_a0.ok());
    blk.rtl_insns[call_idx].has_explicit_call_fusage = true;
    blk.rtl_insns[call_idx].call_fusage = {u_a0->pattern};
    return cfg;
  };

  // Positive (`sched.c:1704`): start from a pre-`sched2` block where pure
  // callee-saved `$f20 = $f22 + $f24` waits on a high-latency `div:DF $f22`
  // before `call`; `Schedule(kSched2)` sinks `$f20 = $f22 + $f24` after `call`
  // (where `Analyze(post_block)` adds the asymmetric `sched.c:1704` anti-edge),
  // and `InvertBlockOrder(kSched2)` + `PreservesSched2OrderSafety` hoist it
  // back ahead of `call`.
  RtlControlFlowGraph pre_cfg = make_block_with_call(
      {
          "(set (reg:DF 54 $f22) (div:DF (reg:DF 54 $f22) (reg:DF 56 $f24)))",
          "(set (reg:DF 52 $f20) (plus:DF (reg:DF 52 $f20) (reg:DF 54 $f22)))",
          "(set (reg:SI 4 a0) (const_int 1))",
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))",
      },
      /*call_idx=*/3);
  const ParsedSchedRegion pre_reg =
      ParseBlockForSchedModel(pre_cfg.rpo_blocks[0], 0, Phase::kSched2);
  ASSERT_TRUE(pre_reg.valid);
  const RegFacts pre_facts = RegFacts::FromCfg(pre_cfg, prof, Phase::kSched2);
  const DepGraph pre_g = Analyze(pre_reg.sched_block, pre_facts, mm, Phase::kSched2);
  const absl::btree_set<int> live_out = {2, 52, 53, 54, 55};
  const ScheduleResult s2_res =
      Schedule(pre_reg.sched_block, pre_g, pre_facts, mm, Phase::kSched2, live_out);
  ASSERT_EQ(s2_res.order.size(), 5u);
  const int post_f20_pos = static_cast<int>(std::find(s2_res.order.begin(), s2_res.order.end(), 1) -
                                            s2_res.order.begin());
  const int post_call_pos = static_cast<int>(
      std::find(s2_res.order.begin(), s2_res.order.end(), 3) - s2_res.order.begin());
  ASSERT_GT(post_f20_pos, post_call_pos);

  std::vector<Insn> post_block;
  std::vector<int> pre_in_post(5, -1);
  post_block.reserve(5);
  for (int p = 0; p < 5; ++p) {
    Insn insn = pre_reg.sched_block[static_cast<size_t>(s2_res.order[static_cast<size_t>(p)])];
    insn.luid = p;
    post_block.push_back(std::move(insn));
    pre_in_post[static_cast<size_t>(s2_res.order[static_cast<size_t>(p)])] = p;
  }
  const std::optional<std::vector<int>> pos_inv =
      InvertBlockOrder(post_block, pre_facts, mm, Phase::kSched2, live_out, pre_in_post);
  ASSERT_TRUE(pos_inv.has_value());
  EXPECT_LT(std::find(pos_inv->begin(), pos_inv->end(), post_f20_pos) - pos_inv->begin(),
            std::find(pos_inv->begin(), pos_inv->end(), post_call_pos) - pos_inv->begin());
  EXPECT_TRUE(PreservesSched2OrderSafety(post_block, *pos_inv, /*prologue_end=*/0,
                                         /*epilogue_begin=*/5, live_out, pre_facts, mm));

  // Negative: post-call insn writing a call-used reg (`$t0`) MUST NOT be hoisted
  // ahead of the call (rejected by `PreservesSched2OrderSafety`).
  RtlControlFlowGraph neg_call_used = make_block_with_call(
      {
          "(set (reg:SI 4 a0) (const_int 1))",
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )",
          "(set (reg:SI 8 t0) (plus:SI (reg:SI 17 s1) (const_int 5)))",
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))",
      },
      /*call_idx=*/1);
  const ParsedSchedRegion neg_reg =
      ParseBlockForSchedModel(neg_call_used.rpo_blocks[0], 0, Phase::kSched2);
  ASSERT_TRUE(neg_reg.valid);
  const RegFacts neg_facts = RegFacts::FromCfg(neg_call_used, prof, Phase::kSched2);
  const std::vector<int> bad_hoist = {2, 0, 1, 3};
  EXPECT_FALSE(PreservesSched2OrderSafety(neg_reg.sched_block, bad_hoist, /*prologue_end=*/0,
                                          /*epilogue_begin=*/4, /*live_at_end_s2=*/{2, 8},
                                          neg_facts, mm));
}

TEST(SchedPostReloadBoundsTest,
     FindInterleavedPrologueSaveBodyIndicesDetectsSched2InterleavedLeafSpDec) {
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const MachineModel mm = MachineModel::FromProfile(prof);

  // Positive: leaf block where `sched2` hoisted loads ahead of `sp -= 16` and
  // `s.d $f20, 0($sp)` (`bounds.prologue_end == 0`). Both the interleaved
  // `sp -= 16` (idx 1) and `s.d $f20` (idx 2) must be excluded.
  RtlControlFlowGraph pos_cfg;
  pos_cfg.pass = RtlPassKind::kSched2;
  pos_cfg.rpo_blocks.resize(1);
  RtlBasicBlock& pb = pos_cfg.rpo_blocks[0];
  pb.id = 0;
  pb.AddPatternOnly("(set (reg:DF 32 $f0) (mem/u:DF (reg:SI 4 a0)))");
  pb.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -16)))");
  pb.AddPatternOnly("(set (mem:DF (reg:SI 29 sp)) (reg:DF 52 $f20))");
  pb.AddPatternOnly("(set (reg:DF 52 $f20) (mem/u:DF (plus:SI (reg:SI 4 a0) (const_int 8))))");
  pb.AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 52 $f20)))");
  pb.AddPatternOnly("(set (reg:DF 52 $f20) (mem:DF (reg:SI 29 sp)))");
  pb.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 16)))");
  pb.AddPatternOnly("(use (reg/i:DF 32 $f0))");
  const ParsedSchedRegion preg = ParseBlockForSchedModel(pb, 0, Phase::kSched2);
  ASSERT_TRUE(preg.valid);
  const PostReloadBodyBounds pbounds = FindPostReloadBodyBounds(preg.sched_block, 0);
  EXPECT_EQ(pbounds.prologue_end, 0);
  const absl::btree_set<int> excluded =
      FindInterleavedPrologueSaveBodyIndices(preg.sched_block, pbounds, 0, mm);
  EXPECT_TRUE(excluded.contains(1));
  EXPECT_TRUE(excluded.contains(2));
  EXPECT_FALSE(excluded.contains(0));
  EXPECT_FALSE(excluded.contains(3));

  // Negative: if `$sp` was already read/modified before `sp -= 16` (not a
  // prologue decrement), do NOT exclude it as an interleaved prologue.
  RtlControlFlowGraph neg_cfg;
  neg_cfg.pass = RtlPassKind::kSched2;
  neg_cfg.rpo_blocks.resize(1);
  RtlBasicBlock& nb = neg_cfg.rpo_blocks[0];
  nb.id = 0;
  nb.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 29 sp)))");
  nb.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -16)))");
  nb.AddPatternOnly("(set (mem:DF (reg:SI 29 sp)) (reg:DF 52 $f20))");
  nb.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 8 t0))");
  nb.AddPatternOnly("(use (reg/i:SI 2 v0))");
  const ParsedSchedRegion nreg = ParseBlockForSchedModel(nb, 0, Phase::kSched2);
  ASSERT_TRUE(nreg.valid);
  const PostReloadBodyBounds nbounds = FindPostReloadBodyBounds(nreg.sched_block, 0);
  EXPECT_TRUE(FindInterleavedPrologueSaveBodyIndices(nreg.sched_block, nbounds, 0, mm).empty());
}

TEST(SchedPostReloadBoundsTest, PreservesSched2OrderSafetyPureMdOutputAndCallCrossingExemptions) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);
  const RegFacts facts_s2;

  // 1. `reload1.c:3619-3663` (`order_regs_for_reload`): swapping a pure `mflo`
  //    output-reload pair (`hi = $t1`, `hard_reg_n_uses == 0`) ahead of a body insn
  //    defining already-used `lo = $a2` drops `(a2, t1)` interference safely;
  //    if `$t1` is ALSO defined by a non-`md` body insn (`uses > 0`), it is rejected.
  auto make_md_disjoint_block = [](bool t1_also_used_in_body) {
    std::vector<Insn> blk = {
        MakeInsn("(set (reg:SI 6 a2) (plus:SI (reg:SI 4 a0) (const_int 1)))", 0),
        MakeInsn("(parallel[ (set (reg:SI 65 lo) (div:SI (reg:SI 5 a1) (reg:SI 7 a3))) "
                 "(set (reg:SI 64 hi) (mod:SI (reg:SI 5 a1) (reg:SI 7 a3))) ] )",
                 1),
        MakeInsn("(set (reg:SI 9 t1) (reg:SI 65 lo))", 2),
        MakeInsn("(set (mem:SI (symbol_ref:SI (\"g_out\"))) (reg:SI 9 t1)) "
                 "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))",
                 3),
        MakeInsn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 6 a2) (const_int 2))) "
                 "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
                 4),
    };
    if (t1_also_used_in_body) {
      blk.push_back(MakeInsn("(set (reg:SI 9 t1) (plus:SI (reg:SI 2 v0) (const_int 5)))", 5));
      blk.push_back(
          MakeInsn("(set (reg/i:SI 2 v0) (reg:SI 9 t1)) "
                   "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))",
                   6));
      blk.push_back(MakeInsn("(use (reg/i:SI 2 v0))", 7));
    } else {
      blk.push_back(MakeInsn("(use (reg/i:SI 2 v0))", 5));
    }
    return blk;
  };
  {
    const std::vector<Insn> pos_blk = make_md_disjoint_block(/*t1_also_used_in_body=*/false);
    // Base has `(6 a2, 9 t1)` interference; `cand = [1, 2, 3, 0, 4, 5]` drops `(6, 9)`.
    const std::vector<int> pos_cand = {1, 2, 3, 0, 4, 5};
    EXPECT_TRUE(PreservesSched2OrderSafety(pos_blk, pos_cand, /*prologue_end=*/0,
                                           /*epilogue_begin=*/5, /*live_at_end_s2=*/{}, facts_s2,
                                           mm));

    const std::vector<Insn> neg_blk = make_md_disjoint_block(/*t1_also_used_in_body=*/true);
    const std::vector<int> neg_cand = {1, 2, 3, 0, 4, 5, 6, 7};
    EXPECT_FALSE(PreservesSched2OrderSafety(neg_blk, neg_cand, /*prologue_end=*/0,
                                            /*epilogue_begin=*/7, /*live_at_end_s2=*/{}, facts_s2,
                                            mm));
  }

  // 2. `local-alloc.c:2106` / `global.c:927` (`COPY_HARD_REG_SET (..., call_used_reg_set)`):
  //    dropping an interference `(lo, hi)` between a call-used reg `lo` (`$v1`)
  //    and a callee-saved `mflo` output reg `hi` (`$s0`, also defined in the body
  //    so `md_blocked` applies) is safe when `hi` crosses a call (`call_crossing_regs`
  //    excludes `call_used_reg_set`), and rejected when `hi` does NOT cross a call.
  auto make_call_crossing_md_block = [](bool with_call) {
    std::vector<Insn> blk = {
        MakeInsn("(set (reg:SI 3 v1) (plus:SI (reg:SI 4 a0) (const_int 1))) "
                 "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                 0),
        MakeInsn("(parallel[ (set (reg:SI 65 lo) (div:SI (reg:SI 5 a1) (reg:SI 7 a3))) "
                 "(set (reg:SI 64 hi) (mod:SI (reg:SI 5 a1) (reg:SI 7 a3))) ] )",
                 1),
        MakeInsn("(set (reg:SI 16 s0) (reg:SI 65 lo))", 2),
        MakeInsn("(set (mem:SI (symbol_ref:SI (\"g_out\"))) (reg:SI 3 v1)) "
                 "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
                 3),
    };
    if (with_call) {
      Insn call = MakeInsn(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
          "(clobber (reg:SI 31 ra)) ] )",
          4);
      call.kind = Insn::Kind::kCall;
      blk.push_back(std::move(call));
      blk.push_back(MakeInsn("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 2)))", 5));
      blk.push_back(
          MakeInsn("(set (reg/i:SI 2 v0) (reg:SI 16 s0)) "
                   "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
                   6));
      blk.push_back(MakeInsn("(use (reg/i:SI 2 v0))", 7));
    } else {
      blk.push_back(MakeInsn("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 2)))", 4));
      blk.push_back(
          MakeInsn("(set (reg/i:SI 2 v0) (reg:SI 16 s0)) "
                   "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
                   5));
      blk.push_back(MakeInsn("(use (reg/i:SI 2 v0))", 6));
    }
    return blk;
  };
  {
    // Moving insn 3 (`sw g_out, v1 (REG_DEAD v1)`) ahead of `div; mflo s0` (1, 2)
    // drops `(3 v1, 16 s0)` interference while keeping `div; mflo s0` contiguous.
    EXPECT_TRUE(PreservesSched2OrderSafety(
        make_call_crossing_md_block(/*with_call=*/true), /*cand_in_base=*/{0, 3, 1, 2, 4, 5, 6, 7},
        /*prologue_end=*/0, /*epilogue_begin=*/7, /*live_at_end_s2=*/{}, facts_s2, mm));
    EXPECT_FALSE(PreservesSched2OrderSafety(
        make_call_crossing_md_block(/*with_call=*/false), /*cand_in_base=*/{0, 3, 1, 2, 4, 5, 6},
        /*prologue_end=*/0, /*epilogue_begin=*/6, /*live_at_end_s2=*/{}, facts_s2, mm));
  }
}

TEST(SchedPostReloadBoundsTest,
     PreservesSched2OrderSafetyAllowsSymmetricStoreMemEquivInvalidation) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);
  RegFacts facts;

  // Positive (`local-alloc.c:540-603, 990-1000`, `sched.c:3415-3611`):
  // `sched2` moved non-dying store `[2]` (`mem[a0] = v0`) past `[1]` (which
  // carries `REG_DEAD $2` for `[0] $2 = a1 + 1` WITHOUT `REG_EQUIV`). Because
  // `validate_equiv_mem` starts at `[0]` and stops scanning at `REG_DEAD $2`
  // (`[1]`), `base_block` spuriously sees `mem_equiv_valid[2] == true`; moving
  // `[2]` back ahead of `[1]` restores `mem_equiv_valid[2] == false`, matching
  // the absent `REG_EQUIV`.
  {
    const std::vector<Insn> base_block = {
        MakeInsn("(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 1)))", 0),
        MakeInsn("(set (reg:SI 3 v1) (plus:SI (reg:SI 2 v0) (const_int 2))) "
                 "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                 1),
        MakeInsn("(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0))", 2),
    };
    EXPECT_TRUE(PreservesSched2OrderSafety(base_block, /*cand_in_base=*/{0, 2, 1}, /*body_begin=*/0,
                                           /*body_end=*/3,
                                           /*live_at_end_s2=*/{3}, facts, mm));
  }

  // Negative 1: when `[0]` actually carries `(REG_EQUIV (mem:SI (reg:SI 4 a0)))`,
  // moving store `[2]` back ahead of `[1]` invalidates a present `REG_EQUIV`
  // (`validate_equiv_mem` would drop it in `local-alloc`) and must be rejected.
  {
    const std::vector<Insn> base_block = {
        MakeInsn("(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 1))) "
                 "(expr_list:REG_EQUIV (mem:SI (reg:SI 4 a0)) (nil))",
                 0),
        MakeInsn("(set (reg:SI 3 v1) (plus:SI (reg:SI 2 v0) (const_int 2))) "
                 "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                 1),
        MakeInsn("(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0))", 2),
    };
    EXPECT_FALSE(PreservesSched2OrderSafety(base_block, /*cand_in_base=*/{0, 2, 1},
                                            /*body_begin=*/0, /*body_end=*/3,
                                            /*live_at_end_s2=*/{3}, facts, mm));
  }

  // Negative 2: when the store `[2]` itself carries `(REG_DEAD (reg:SI 2 v0))`
  // (rather than crossing an earlier death `d < 2`), moving `[2]` before `[1]`
  // must be rejected.
  {
    const std::vector<Insn> base_block = {
        MakeInsn("(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (const_int 1)))", 0),
        MakeInsn("(set (reg:SI 3 v1) (plus:SI (reg:SI 2 v0) (const_int 2)))", 1),
        MakeInsn("(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0)) "
                 "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                 2),
    };
    EXPECT_FALSE(PreservesSched2OrderSafety(base_block, /*cand_in_base=*/{0, 2, 1},
                                            /*body_begin=*/0, /*body_end=*/3,
                                            /*live_at_end_s2=*/{3}, facts, mm));
  }
}

TEST(SchedPostReloadBoundsTest,
     BuildInvertedRegDeadSeedOrderInBaseHoistsTransitiveSched2Ancestors) {
  // `sched.c:2872-2906, 3415-3611`: when `sched2` sinks a pure reader `j` of
  // `a0` past insn `i` carrying `(REG_DEAD a0)` AND an intermediate insn `a`
  // between `i` and `j` computes an operand feeding `j`,
  // `BuildInvertedRegDeadSeedOrderInBase` must hoist both `a` and `j` ahead of
  // `i` in topological order. Conversely, if `j` depends on `i` itself (or no
  // later reader of `a0` exists), it must return `std::nullopt`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);
  RegFacts facts_s2;
  facts_s2.max_reg_num = kMipsFirstPseudoRegister;

  // Positive: insn `0` carries `(REG_DEAD a0)`, insn `1` computes `t0` from
  // `a1`, and insn `2` reads both `a0` and `t0`. Both `1` and `2` must move
  // ahead of `0` with `1` before `2`.
  {
    const std::vector<Insn> block = {
        MakeInsn("(set (reg:SI 9 t1) (mem:SI (reg:SI 4 a0))) "
                 "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                 0),
        MakeInsn("(set (reg:SI 8 t0) (ashift:SI (reg:SI 5 a1) (const_int 2))) "
                 "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
                 1),
        MakeInsn("(set (reg:SI 10 t2) (plus:SI (reg:SI 4 a0) (reg:SI 8 t0))) "
                 "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
                 2),
        MakeInsn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 9 t1) (reg:SI 10 t2))) "
                 "(expr_list:REG_DEAD (reg:SI 9 t1) (expr_list:REG_DEAD (reg:SI 10 t2) (nil)))",
                 3),
    };
    const std::optional<std::vector<int>> seed = BuildInvertedRegDeadSeedOrderInBase(
        block, /*prologue_end=*/0, /*epilogue_begin=*/4, facts_s2, mm);
    ASSERT_TRUE(seed.has_value());
    auto pos_of = [&](int id) {
      return static_cast<int>(std::find(seed->begin(), seed->end(), id) - seed->begin());
    };
    EXPECT_LT(pos_of(1), pos_of(2));
    EXPECT_LT(pos_of(2), pos_of(0));
  }

  // Negative: `2` depends directly on `0` (`t1`), so hoisting `2` ahead of `0`
  // would violate `base_graph`; `BuildInvertedRegDeadSeedOrderInBase` returns
  // `std::nullopt`.
  {
    const std::vector<Insn> block = {
        MakeInsn("(set (reg:SI 9 t1) (plus:SI (reg:SI 4 a0) (const_int 1))) "
                 "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                 0),
        MakeInsn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 9 t1))) "
                 "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))",
                 1),
    };
    EXPECT_FALSE(BuildInvertedRegDeadSeedOrderInBase(block, /*prologue_end=*/0,
                                                     /*epilogue_begin=*/2, facts_s2, mm)
                     .has_value());
  }
}

TEST(SchedPostReloadBoundsTest,
     PreservesSched2OrderSafetyAllowsSymmetricMemLoadEquivRestorationOnBaseDeath) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);
  RegFacts facts;
  facts.max_reg_num = 72;

  // Positive (`local-alloc.c:589-599, 1051-1055`): `sched2` hoisted insn 1
  // carrying `(REG_DEAD $2 v0)` ahead of `MEM` load insn 2 (`4($2 v0)` without
  // `REG_EQUIV`), causing `validate_equiv_mem` on `base_block` to spuriously
  // report `bv = true`. Restoring insn 1 after insn 2 (`cand = {0, 2, 1, 3, 4}`)
  // transitions `validate_equiv_mem` back to `cv = false`, matching the absence
  // of `REG_EQUIV`.
  const std::vector<Insn> base_no_equiv = {
      MakeInsn("(set (reg:SI 2 v0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))", 0),
      MakeInsn("(set (reg:SI 17 s1) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 8)))) "
               "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
               1),
      MakeInsn("(set (reg:SI 16 s0) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 4))))", 2),
      MakeInsn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1))) "
               "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 17 s1) (nil)))",
               3),
      MakeInsn("(use (reg/i:SI 2 v0))", 4),
  };
  const std::vector<int> cand_uninvert = {0, 2, 1, 3, 4};
  EXPECT_TRUE(PreservesSched2OrderSafety(base_no_equiv, cand_uninvert, /*prologue_end=*/0,
                                         /*epilogue_begin=*/5, /*live_at_end_s2=*/{}, facts, mm,
                                         /*allow_pure_reader_reg_dead_transfer=*/false));

  // Negative 1: if insn 2 DOES carry matching `REG_EQUIV (mem/u:SI ...)`,
  // transitioning `validate_equiv_mem` from `bv = true` to `cv = false` must
  // be rejected because `update_equiv_regs` would no longer attach `REG_EQUIV`.
  std::vector<Insn> base_with_equiv = base_no_equiv;
  base_with_equiv[2] = MakeInsn(
      "(set (reg:SI 16 s0) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 4)))) "
      "(expr_list:REG_EQUIV (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 4))) (nil))",
      2);
  EXPECT_FALSE(PreservesSched2OrderSafety(base_with_equiv, cand_uninvert, /*prologue_end=*/0,
                                          /*epilogue_begin=*/5, /*live_at_end_s2=*/{}, facts, mm,
                                          /*allow_pure_reader_reg_dead_transfer=*/false));

  // Negative 2: when insn 2 loads from an unrelated base `$5 a1` and moving an
  // aliasing memory store past it breaks `validate_equiv_mem` (`bv = true ->
  // cv = false`) without moving any base-reg death after insn 2, reject.
  const std::vector<Insn> base_unrelated_store = {
      MakeInsn("(set (mem:SI (reg:SI 6 a2)) (reg:SI 4 a0))", 0),
      MakeInsn("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 5 a1) (const_int 4))))", 1),
      MakeInsn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 1))) "
               "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
               2),
      MakeInsn("(use (reg/i:SI 2 v0))", 3),
  };
  const std::vector<int> cand_move_store_after = {1, 0, 2, 3};
  EXPECT_FALSE(PreservesSched2OrderSafety(base_unrelated_store, cand_move_store_after,
                                          /*prologue_end=*/0, /*epilogue_begin=*/4,
                                          /*live_at_end_s2=*/{}, facts, mm,
                                          /*allow_pure_reader_reg_dead_transfer=*/false));
}

TEST(SchedPostReloadBoundsTest, BuildInvertedRegDeadSeedOrderInBaseSupportsHoistPullAndDeferModes) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);
  RegFacts facts;
  facts.max_reg_num = 72;

  // Positive (`flow.c:2506`, `sched.c:3415-3611`): insn 1 carries premature
  // `(REG_DEAD $f6)` before independent insn 2 and later pure reader insn 3.
  const std::vector<Insn> inverted = {
      MakeInsn("(set (reg:SF 38 $f6) (mem:SF (reg:SI 4 a0)))", 0),
      MakeInsn("(set (reg:SF 42 $f10) (plus:SF (reg:SF 42 $f10) (reg:SF 38 $f6))) "
               "(expr_list:REG_DEAD (reg:SF 38 $f6) (nil))",
               1),
      MakeInsn("(set (reg:SI 16 s0) (plus:SI (reg:SI 5 a1) (const_int 7)))", 2),
      MakeInsn("(set (reg:SF 40 $f8) (minus:SF (reg:SF 48 $f16) (reg:SF 38 $f6)))", 3),
      MakeInsn("(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 42 $f10) (reg:SF 40 $f8)))", 4),
      MakeInsn("(use (reg/i:SF 32 $f0))", 5),
  };
  const std::optional<std::vector<int>> hoist = BuildInvertedRegDeadSeedOrderInBase(
      inverted, 0, 6, facts, mm, InvertedRegDeadSeedMode::kHoistEarliest);
  const std::optional<std::vector<int>> pull = BuildInvertedRegDeadSeedOrderInBase(
      inverted, 0, 6, facts, mm, InvertedRegDeadSeedMode::kPullBeforeDead);
  const std::optional<std::vector<int>> defer = BuildInvertedRegDeadSeedOrderInBase(
      inverted, 0, 6, facts, mm, InvertedRegDeadSeedMode::kDeferAfterReaders);
  ASSERT_TRUE(hoist.has_value());
  ASSERT_TRUE(pull.has_value());
  ASSERT_TRUE(defer.has_value());
  EXPECT_EQ(*hoist, (std::vector<int>{0, 3, 1, 2, 4, 5}));
  EXPECT_EQ(*pull, (std::vector<int>{0, 3, 1, 2, 4, 5}));
  EXPECT_EQ(*defer, (std::vector<int>{0, 2, 3, 1, 4, 5}));

  // Negative 1: when insn 2 depends on insn 1 (`$f10`), `kDeferAfterReaders`
  // must NOT move insn 1 past its dependent insn 2; it falls back to hoisting 3.
  std::vector<Insn> dep_between = inverted;
  dep_between[2] =
      MakeInsn("(set (reg:SF 44 $f12) (plus:SF (reg:SF 42 $f10) (reg:SF 44 $f12)))", 2);
  const std::optional<std::vector<int>> defer_blocked = BuildInvertedRegDeadSeedOrderInBase(
      dep_between, 0, 6, facts, mm, InvertedRegDeadSeedMode::kDeferAfterReaders);
  ASSERT_TRUE(defer_blocked.has_value());
  EXPECT_EQ(*defer_blocked, (std::vector<int>{0, 3, 1, 2, 4, 5}));

  // Negative 2: when `(REG_DEAD $f6)` is already on the last reader (insn 3),
  // all three modes return `std::nullopt`.
  std::vector<Insn> non_inverted = inverted;
  non_inverted[1] =
      MakeInsn("(set (reg:SF 42 $f10) (plus:SF (reg:SF 42 $f10) (reg:SF 38 $f6)))", 1);
  non_inverted[3] = MakeInsn(
      "(set (reg:SF 40 $f8) (minus:SF (reg:SF 48 $f16) (reg:SF 38 $f6))) "
      "(expr_list:REG_DEAD (reg:SF 38 $f6) (nil))",
      3);
  EXPECT_FALSE(BuildInvertedRegDeadSeedOrderInBase(non_inverted, 0, 6, facts, mm,
                                                   InvertedRegDeadSeedMode::kHoistEarliest)
                   .has_value());
  EXPECT_FALSE(BuildInvertedRegDeadSeedOrderInBase(non_inverted, 0, 6, facts, mm,
                                                   InvertedRegDeadSeedMode::kPullBeforeDead)
                   .has_value());
  EXPECT_FALSE(BuildInvertedRegDeadSeedOrderInBase(non_inverted, 0, 6, facts, mm,
                                                   InvertedRegDeadSeedMode::kDeferAfterReaders)
                   .has_value());
}

TEST(SchedPostReloadBoundsTest, FindPostReloadBodyBoundsSkipsPrologueSmallStructArgShifts) {
  // Positive (`config/mips/mips.c:4976-4992` `mips_expand_prologue`): leading
  // `< 4`-byte by-value struct/union argument right-shifts on strictly
  // increasing arg regs `$a0..$a3` (`4..7`) with optional flow-liveness notes
  // (`REG_DEAD`/`REG_UNUSED`) advance `prologue_end` past the shift prefix.
  {
    const std::vector<Insn> blk = {
        MakeInsn("(set (reg:SI 4 a0) (ashiftrt:SI (reg:SI 4 a0) (const_int 16))) "
                 "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                 0),
        MakeInsn("(set (reg:SI 5 a1) (ashiftrt:SI (reg:SI 5 a1) (const_int 24)))", 1),
        MakeInsn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1)))", 2),
        MakeInsn("(use (reg/i:SI 2 v0))", 3),
    };
    const PostReloadBodyBounds bounds = FindPostReloadBodyBounds(blk, /*block_idx=*/0);
    EXPECT_EQ(bounds.prologue_end, 2);
  }

  // Negative 1: non-increasing register order (`$5` followed by `$4`) stops
  // after `$5` (`prologue_end == 1`).
  {
    const std::vector<Insn> blk = {
        MakeInsn("(set (reg:SI 5 a1) (ashiftrt:SI (reg:SI 5 a1) (const_int 16)))", 0),
        MakeInsn("(set (reg:SI 4 a0) (ashiftrt:SI (reg:SI 4 a0) (const_int 16)))", 1),
        MakeInsn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1)))", 2),
        MakeInsn("(use (reg/i:SI 2 v0))", 3),
    };
    const PostReloadBodyBounds bounds = FindPostReloadBodyBounds(blk, /*block_idx=*/0);
    EXPECT_EQ(bounds.prologue_end, 1);
  }

  // Negative 2: a non-flow note (`REG_EQUIV`) or non-byte-multiple shift count
  // (`const_int 4`) is NOT a `mips_expand_prologue` struct-arg shift.
  {
    const std::vector<Insn> blk_note = {
        MakeInsn("(set (reg:SI 4 a0) (ashiftrt:SI (reg:SI 4 a0) (const_int 16))) "
                 "(expr_list:REG_EQUIV (const_int 0) (nil))",
                 0),
        MakeInsn("(set (reg/i:SI 2 v0) (reg:SI 4 a0))", 1),
        MakeInsn("(use (reg/i:SI 2 v0))", 2),
    };
    EXPECT_EQ(FindPostReloadBodyBounds(blk_note, /*block_idx=*/0).prologue_end, 0);

    const std::vector<Insn> blk_shift = {
        MakeInsn("(set (reg:SI 4 a0) (ashiftrt:SI (reg:SI 4 a0) (const_int 4)))", 0),
        MakeInsn("(set (reg/i:SI 2 v0) (reg:SI 4 a0))", 1),
        MakeInsn("(use (reg/i:SI 2 v0))", 2),
    };
    EXPECT_EQ(FindPostReloadBodyBounds(blk_shift, /*block_idx=*/0).prologue_end, 0);
  }
}

TEST(SchedPostReloadBoundsTest, BuildInvertedRegDeadSeedDeferForwardClosureAndEquivDeath) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);
  RegFacts facts_s2;
  facts_s2.max_reg_num = kMipsFirstPseudoRegister;

  // 1. Positive (`kDeferAfterReaders` forward closure): insn 0 carries
  // `(REG_DEAD s0)` and feeds insn 1 (`t1 = t0 + 2`), while insn 2 is an
  // independent later reader of `s0`. `kDeferAfterReaders` must defer BOTH 0
  // and 1 together after 2, preserving `0 < 1` and placing `2 < 0`.
  {
    const std::vector<Insn> blk = {
        MakeInsn("(set (reg:SI 8 t0) (plus:SI (reg:SI 16 s0) (const_int 1))) "
                 "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
                 0),
        MakeInsn("(set (reg:SI 9 t1) (plus:SI (reg:SI 8 t0) (const_int 2))) "
                 "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
                 1),
        MakeInsn("(set (reg:SI 10 t2) (xor:SI (reg:SI 16 s0) (const_int 3)))", 2),
        MakeInsn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 9 t1) (reg:SI 10 t2)))", 3),
        MakeInsn("(use (reg/i:SI 2 v0))", 4),
    };
    const std::optional<std::vector<int>> seed =
        BuildInvertedRegDeadSeedOrderInBase(blk, /*prologue_end=*/0, /*epilogue_begin=*/4, facts_s2,
                                            mm, InvertedRegDeadSeedMode::kDeferAfterReaders);
    ASSERT_TRUE(seed.has_value());
    EXPECT_EQ(*seed, (std::vector<int>{2, 0, 1, 3, 4}));
  }

  // 2. Negative (`kDeferAfterReaders` dependency guard): when the later reader
  // of `s0` ALSO depends on `i`'s output `t0`, neither deferring `i` after `j`
  // nor hoisting `j` before `i` is legal, so the seed returns `std::nullopt`.
  {
    const std::vector<Insn> blk = {
        MakeInsn("(set (reg:SI 8 t0) (plus:SI (reg:SI 16 s0) (const_int 1))) "
                 "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
                 0),
        MakeInsn("(set (reg:SI 9 t1) (plus:SI (reg:SI 8 t0) (reg:SI 16 s0)))", 1),
        MakeInsn("(set (reg/i:SI 2 v0) (reg:SI 9 t1))", 2),
        MakeInsn("(use (reg/i:SI 2 v0))", 3),
    };
    const std::optional<std::vector<int>> seed =
        BuildInvertedRegDeadSeedOrderInBase(blk, /*prologue_end=*/0, /*epilogue_begin=*/3, facts_s2,
                                            mm, InvertedRegDeadSeedMode::kDeferAfterReaders);
    EXPECT_FALSE(seed.has_value());
  }

  // 3. Positive + Negative (`local-alloc.c:580-599` `validate_equiv_mem`):
  // when later reader `j=1` is a `MEM` load carrying `(REG_EQUIV (mem ... v0))`
  // whose dest `t0` dies at `d=2`, `kDeferAfterReaders` defers `i=0`
  // (`REG_DEAD v0`) past `d=2`; without `REG_EQUIV`, it defers `i=0` right
  // after `j=1` (before `d=2`).
  auto make_equiv_block = [](bool attach_reg_equiv) {
    const std::string load_str =
        attach_reg_equiv
            ? "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 2 v0) (const_int 4)))) "
              "(expr_list:REG_EQUIV (mem:SI (plus:SI (reg:SI 2 v0) (const_int 4))) (nil))"
            : "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 2 v0) (const_int 4))))";
    return std::vector<Insn>{
        MakeInsn("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 2 v0) (const_int 8)))) "
                 "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                 0),
        MakeInsn(load_str, 1),
        MakeInsn("(set (reg:SI 9 t1) (plus:SI (reg:SI 8 t0) (const_int 5))) "
                 "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
                 2),
        MakeInsn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 9 t1)))", 3),
        MakeInsn("(use (reg/i:SI 2 v0))", 4),
    };
  };
  {
    const std::optional<std::vector<int>> with_equiv = BuildInvertedRegDeadSeedOrderInBase(
        make_equiv_block(/*attach_reg_equiv=*/true), /*prologue_end=*/0, /*epilogue_begin=*/4,
        facts_s2, mm, InvertedRegDeadSeedMode::kDeferAfterReaders);
    ASSERT_TRUE(with_equiv.has_value());
    EXPECT_EQ(*with_equiv, (std::vector<int>{1, 2, 0, 3, 4}));

    const std::optional<std::vector<int>> without_equiv = BuildInvertedRegDeadSeedOrderInBase(
        make_equiv_block(/*attach_reg_equiv=*/false), /*prologue_end=*/0, /*epilogue_begin=*/4,
        facts_s2, mm, InvertedRegDeadSeedMode::kDeferAfterReaders);
    ASSERT_TRUE(without_equiv.has_value());
    EXPECT_EQ(*without_equiv, (std::vector<int>{1, 0, 2, 3, 4}));
  }

  // 4. Positive + Negative (`kPullBeforeDead` backward `base_graph` ancestor
  // closure): when later reader `j=2` (`a3 = mem[v0+20]`) has a `kSched2`
  // anti-dep ancestor `a=1` (`t0 = a3 + 4`) after `i=0` (`REG_DEAD v0`),
  // `kPullBeforeDead` pulls `[1, 2]` together ahead of `0` preserving `1 < 2`.
  // Negative: when `a=1` depends on `i=0`, `kPullBeforeDead` cannot pull `j=2`
  // ahead of `0` and returns `std::nullopt`.
  {
    const std::vector<Insn> pull_pos_blk = {
        MakeInsn("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 2 v0) (const_int 32)))) "
                 "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                 0),
        MakeInsn("(set (reg:SI 8 t0) (plus:SI (reg:SI 7 a3) (const_int 4))) "
                 "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))",
                 1),
        MakeInsn("(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 2 v0) (const_int 20))))", 2),
        MakeInsn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 7 a3)))", 3),
        MakeInsn("(use (reg/i:SI 2 v0))", 4),
    };
    const std::optional<std::vector<int>> pull_pos =
        BuildInvertedRegDeadSeedOrderInBase(pull_pos_blk, /*prologue_end=*/0, /*epilogue_begin=*/4,
                                            facts_s2, mm, InvertedRegDeadSeedMode::kPullBeforeDead);
    ASSERT_TRUE(pull_pos.has_value());
    EXPECT_EQ(*pull_pos, (std::vector<int>{1, 2, 0, 3, 4}));

    const std::vector<Insn> pull_neg_blk = {
        MakeInsn("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 2 v0) (const_int 32)))) "
                 "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                 0),
        MakeInsn("(set (reg:SI 8 t0) (plus:SI (reg:SI 16 s0) (reg:SI 7 a3))) "
                 "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))",
                 1),
        MakeInsn("(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 2 v0) (const_int 20))))", 2),
        MakeInsn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 7 a3)))", 3),
        MakeInsn("(use (reg/i:SI 2 v0))", 4),
    };
    const std::optional<std::vector<int>> pull_neg =
        BuildInvertedRegDeadSeedOrderInBase(pull_neg_blk, /*prologue_end=*/0, /*epilogue_begin=*/4,
                                            facts_s2, mm, InvertedRegDeadSeedMode::kPullBeforeDead);
    EXPECT_FALSE(pull_neg.has_value());
  }
}

TEST(SchedPostReloadBoundsTest, BuildInvertedRegDeadSeedPreservesReloadContiguity) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);
  RegFacts facts;
  facts.max_reg_num = 72;

  // Build a block where an earlier `(REG_DEAD v0)` `mem/u` load precedes a
  // later `v0` reader carrying `REG_EQUIV` whose death insn is followed by an
  // adjacent reload spill store (`reload1.c:5641-6155`).
  auto make_block = [](bool invert_v0_dead) {
    std::vector<Insn> blk;
    int id = 0;
    blk.push_back(MakeInsn(
        "(set (reg:SI 2 v0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))", id++));
    if (invert_v0_dead) {
      blk.push_back(
          MakeInsn("(set (reg:SI 17 s1) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 8))))"
                   " (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                   id++));
    }
    // Later reader of `v0` carrying `REG_EQUIV`, its death insn, and an adjacent
    // stack spill store (`reload_adjacent`).
    blk.push_back(
        MakeInsn("(set (reg:SI 7 a3) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 4)))) "
                 "(expr_list:REG_EQUIV (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 4))) (nil))",
                 id++));
    blk.push_back(
        MakeInsn("(set (reg:SI 7 a3) (xor:SI (reg:SI 7 a3) (const_int 6))) "
                 "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))",
                 id++));
    blk.push_back(
        MakeInsn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 7 a3))", id++));
    if (!invert_v0_dead) {
      blk.push_back(
          MakeInsn("(set (reg:SI 17 s1) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 8))))"
                   " (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                   id++));
    }
    blk.push_back(
        MakeInsn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 17 s1) (reg:SI 16 s0))) "
                 "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))",
                 id++));
    blk.push_back(MakeInsn("(use (reg/i:SI 2 v0))", id++));
    return blk;
  };

  // Positive: `BuildInvertedRegDeadSeedOrderInBase` detects the inverted
  // `(REG_DEAD v0)` at idx 1, defers it past the later reader (idx 2), its
  // `REG_EQUIV` death (idx 3), AND the adjacent spill store (idx 4), keeping
  // (3, 4) strictly contiguous.
  {
    const std::vector<Insn> blk = make_block(/*invert_v0_dead=*/true);
    const std::optional<std::vector<int>> seed =
        BuildInvertedRegDeadSeedOrderInBase(blk, /*prologue_end=*/0, static_cast<int>(blk.size()),
                                            facts, mm, InvertedRegDeadSeedMode::kDeferAfterReaders);
    ASSERT_TRUE(seed.has_value());
    std::vector<int> pos(blk.size(), -1);
    for (size_t p = 0; p < seed->size(); ++p) {
      pos[static_cast<size_t>((*seed)[p])] = static_cast<int>(p);
    }
    EXPECT_GT(pos[1], pos[2]);
    EXPECT_GT(pos[1], pos[3]);
    EXPECT_GT(pos[1], pos[4]);
    EXPECT_EQ(pos[4], pos[3] + 1);
  }

  // Negative: when `(REG_DEAD v0)` is already on the last reader of `v0`, no
  // inversion exists and `BuildInvertedRegDeadSeedOrderInBase` returns nullopt.
  {
    const std::vector<Insn> blk = make_block(/*invert_v0_dead=*/false);
    EXPECT_FALSE(BuildInvertedRegDeadSeedOrderInBase(blk, /*prologue_end=*/0,
                                                     static_cast<int>(blk.size()), facts, mm,
                                                     InvertedRegDeadSeedMode::kDeferAfterReaders)
                     .has_value());
  }
}

TEST(SchedPostReloadBoundsTest, CrossClassFprToGprReloadInheritedReadAndSpillStoreSafety) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);
  RegFacts facts;
  facts.max_reg_num = 72;

  // Part 1 (`local-alloc.c:700-839, 1004-1007` + `reload1.c:5186-5257`):
  // Cross-class FP->GPR copy `(set (reg:SF 16 s0) (reg:SF 32 $f0)) (REG_DEAD $f0)`
  // followed by an FPR-only arithmetic consumer of `$f0` with `$s0` and `$f0`
  // unmodified in between is reload inheritance (NOT an inverted `REG_DEAD`).
  auto make_reload_inherit_block = [](bool clobber_s0_in_middle, bool non_fpr_only_consumer) {
    std::vector<Insn> blk;
    int id = 0;
    blk.push_back(MakeInsn("(set (reg:SF 32 $f0) (mem/u:SF (reg:SI 4 a0)))", id++));
    blk.push_back(MakeInsn(
        "(set (reg:SF 16 s0) (reg:SF 32 $f0)) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil))", id++));
    if (clobber_s0_in_middle) {
      blk.push_back(MakeInsn("(set (reg:SI 16 s0) (const_int 9))", id++));
    }
    if (non_fpr_only_consumer) {
      blk.push_back(MakeInsn("(set (reg:SF 34 $f2) (reg:SF 32 $f0))", id++));
    } else {
      blk.push_back(
          MakeInsn("(set (reg:SF 34 $f2) (plus:SF (reg:SF 32 $f0) (reg:SF 44 $f12)))", id++));
    }
    blk.push_back(MakeInsn("(set (reg/i:SF 32 $f0) (reg:SF 34 $f2))", id++));
    blk.push_back(MakeInsn("(use (reg/i:SF 32 $f0))", id++));
    return blk;
  };
  // Positive: reload-inherited FPR-only read with `$s0` intact is NOT flagged as
  // an inverted `REG_DEAD` by `BuildInvertedRegDeadSeedOrderInBase`.
  {
    const std::vector<Insn> blk =
        make_reload_inherit_block(/*clobber_s0_in_middle=*/false, /*non_fpr_only_consumer=*/false);
    EXPECT_FALSE(
        BuildInvertedRegDeadSeedOrderInBase(blk, 0, static_cast<int>(blk.size()), facts, mm)
            .has_value());
    // Also verify `PreservesSched2OrderSafety(..., false)` accepts moving the
    // reload-inherited consumer back ahead of the copy when `sched2` reordered them.
    const std::vector<Insn> base_swapped = {
        blk[0],
        blk[2],  // FPR-only read before copy in `base_block`
        blk[1],  // copy with `(REG_DEAD $f0)`
        blk[3], blk[4],
    };
    const std::vector<int> cand_restored = {0, 2, 1, 3, 4};
    EXPECT_TRUE(PreservesSched2OrderSafety(base_swapped, cand_restored, 0, 5,
                                           /*live_at_end=*/{32}, facts, mm,
                                           /*allow_pure_reader_reg_dead_transfer=*/false));
  }
  // Negative 1: clobbering `$s0` in between invalidates reload inheritance, so
  // `BuildInvertedRegDeadSeedOrderInBase` detects the inverted `(REG_DEAD $f0)`.
  {
    const std::vector<Insn> blk =
        make_reload_inherit_block(/*clobber_s0_in_middle=*/true, /*non_fpr_only_consumer=*/false);
    EXPECT_TRUE(BuildInvertedRegDeadSeedOrderInBase(blk, 0, static_cast<int>(blk.size()), facts, mm)
                    .has_value());
  }
  // Negative 2: a plain register-to-register consumer `(set $f2 $f0)` is NOT an
  // FPR-only arithmetic consumer, so `BuildInvertedRegDeadSeedOrderInBase` flags it.
  {
    const std::vector<Insn> blk =
        make_reload_inherit_block(/*clobber_s0_in_middle=*/false, /*non_fpr_only_consumer=*/true);
    EXPECT_TRUE(BuildInvertedRegDeadSeedOrderInBase(blk, 0, static_cast<int>(blk.size()), facts, mm)
                    .has_value());
  }
  // Negative 3 vs Positive 2 (`calls.c:1843-1908`, `local-alloc.c:703-857`,
  // `reload1.c:5186-5258`, `config/mips/mips.h:1881-1886`):
  // - When `(set (reg:DF 6 a2) (reg:DF 32 $f0)) (REG_DEAD $f0)` already
  //   precedes the FP reader in `.13.sched2` and feeds a subsequent `CALL_INSN`
  //   consuming `$a2`, `BuildInvertedRegDeadSeedOrderInBase` and default
  //   `HasInvertedPureReaderRegDeadInBody` (`allow_outgoing_call_arg_copy = false`)
  //   flag it as a `sched2`-hoisted outgoing call-arg copy (inverted `REG_DEAD`),
  //   whereas `allow_outgoing_call_arg_copy = true` and `PreservesSched2OrderSafety`
  //   on a `.13.sched2` block where the FP reader preceded the copy
  //   (`base_pre_sched2 -> cand_flipped`) accept the `sched1`-hoisted
  //   `optimize_reg_copy_1` + `choose_reload_regs` preimage.
  // - When `CALL_INSN` has explicit `call_fusage` consuming only `$a0` (not `$a2`),
  //   OR is a 0-arg call (`has_explicit_call_fusage == false`, empty `call_fusage`),
  //   `$a2` is a short-lived non-call-arg GPR pseudo and reload inheritance holds
  //   even with `allow_outgoing_call_arg_copy = false`.
  // - Same behavior holds for `SFmode` (`(set (reg:SF 6 a2) (reg:SF 32 $f0))`)
  //   when the call consumes `$a2` (positive) vs omits `$a2` (negative), and
  //   rejects GPR spans extending outside `$a0..$a3` (e.g. `DFmode` at `r3`).
  auto make_call_arg_copy_block = [](std::string_view mode, std::string_view gpr_reg,
                                     std::vector<std::string_view> fusage) {
    return std::vector<Insn>{
        MakeInsn(absl::StrCat("(set (reg:", mode, " 32 $f0) (mem/u:", mode, " (reg:SI 5 a1)))"), 0),
        MakeInsn(absl::StrCat("(set (reg:", mode, " ", gpr_reg, ") (reg:", mode,
                              " 32 $f0)) (expr_list:REG_DEAD (reg:", mode, " 32 $f0) (nil))"),
                 1),
        MakeInsn(absl::StrCat("(set (reg:", mode, " 54 $f22) (plus:", mode, " (reg:", mode,
                              " 54 $f22) (reg:", mode, " 32 $f0))) (expr_list:REG_DEAD (reg:", mode,
                              " 54 $f22) (nil))"),
                 2),
        MakeInsn(absl::StrCat("(parallel[ (set (reg:", mode,
                              " 32 $f0) (call (mem:SI (symbol_ref:SI (\"fn\"))) "
                              "(const_int 24))) (clobber (reg:SI 31 ra)) ] )"),
                 3, Insn::Kind::kCall, std::move(fusage)),
        MakeInsn(absl::StrCat("(set (reg/i:", mode, " 32 $f0) (plus:", mode, " (reg:", mode,
                              " 32 $f0) (reg:", mode, " 54 $f22))) (expr_list:REG_DEAD (reg:", mode,
                              " 32 $f0) (expr_list:REG_DEAD (reg:", mode, " 54 $f22) (nil)))"),
                 4),
        MakeInsn(absl::StrCat("(use (reg/i:", mode, " 32 $f0))"), 5),
    };
  };
  {
    const std::vector<Insn> blk_arg =
        make_call_arg_copy_block("DF", "6 a2", {"(use (reg:SI 4 a0))", "(use (reg:DF 6 a2))"});
    const std::optional<std::vector<int>> seed = BuildInvertedRegDeadSeedOrderInBase(
        blk_arg, 0, static_cast<int>(blk_arg.size()), facts, mm);
    ASSERT_TRUE(seed.has_value());
    const std::vector<int> expected_restored = {0, 2, 1, 3, 4, 5};
    EXPECT_EQ(*seed, expected_restored);
    EXPECT_FALSE(BuildInvertedRegDeadSeedOrderInBase(blk_arg, 0, static_cast<int>(blk_arg.size()),
                                                     facts, mm,
                                                     InvertedRegDeadSeedMode::kHoistEarliest,
                                                     /*excluded_prologue_body_indices=*/{},
                                                     /*allow_outgoing_call_arg_copy=*/true)
                     .has_value());
    EXPECT_TRUE(HasInvertedOutgoingCallArgFprToGprCopyInBody(blk_arg, 0,
                                                             static_cast<int>(blk_arg.size()), mm));
    EXPECT_TRUE(HasInvertedPureReaderRegDeadInBody(blk_arg, 0, static_cast<int>(blk_arg.size()), mm,
                                                   /*allow_outgoing_call_arg_copy=*/false));
    EXPECT_FALSE(HasInvertedPureReaderRegDeadInBody(blk_arg, 0, static_cast<int>(blk_arg.size()),
                                                    mm, /*allow_outgoing_call_arg_copy=*/true));
    EXPECT_TRUE(PreservesSched2OrderSafety(blk_arg, expected_restored, 0, 6,
                                           /*live_at_end=*/{32}, facts, mm,
                                           /*allow_pure_reader_reg_dead_transfer=*/false));
    const std::vector<Insn> base_pre_sched2 = {
        blk_arg[0], blk_arg[2], blk_arg[1], blk_arg[3], blk_arg[4], blk_arg[5],
    };
    EXPECT_FALSE(HasInvertedOutgoingCallArgFprToGprCopyInBody(
        base_pre_sched2, 0, static_cast<int>(base_pre_sched2.size()), mm));
    const std::vector<int> cand_flipped = {0, 2, 1, 3, 4, 5};
    EXPECT_TRUE(PreservesSched2OrderSafety(base_pre_sched2, cand_flipped, 0, 6,
                                           /*live_at_end=*/{32}, facts, mm,
                                           /*allow_pure_reader_reg_dead_transfer=*/false));
  }
  {
    const std::vector<Insn> blk_non_arg =
        make_call_arg_copy_block("DF", "6 a2", {"(use (reg:SI 4 a0))"});
    EXPECT_FALSE(HasInvertedOutgoingCallArgFprToGprCopyInBody(
        blk_non_arg, 0, static_cast<int>(blk_non_arg.size()), mm));
    EXPECT_FALSE(BuildInvertedRegDeadSeedOrderInBase(
                     blk_non_arg, 0, static_cast<int>(blk_non_arg.size()), facts, mm)
                     .has_value());
    EXPECT_FALSE(HasInvertedPureReaderRegDeadInBody(blk_non_arg, 0,
                                                    static_cast<int>(blk_non_arg.size()), mm,
                                                    /*allow_outgoing_call_arg_copy=*/false));
  }
  {
    // Negative: 0-arg call (`has_explicit_call_fusage == false`, empty
    // `call_fusage`) must NOT classify `$a2` as an outgoing call arg.
    const std::vector<Insn> blk_zero_arg = make_call_arg_copy_block("DF", "6 a2", {});
    ASSERT_FALSE(blk_zero_arg[3].pn.has_explicit_call_fusage);
    ASSERT_TRUE(blk_zero_arg[3].pn.call_fusage.empty());
    EXPECT_FALSE(HasInvertedOutgoingCallArgFprToGprCopyInBody(
        blk_zero_arg, 0, static_cast<int>(blk_zero_arg.size()), mm));
    EXPECT_FALSE(BuildInvertedRegDeadSeedOrderInBase(
                     blk_zero_arg, 0, static_cast<int>(blk_zero_arg.size()), facts, mm)
                     .has_value());
    EXPECT_FALSE(HasInvertedPureReaderRegDeadInBody(blk_zero_arg, 0,
                                                    static_cast<int>(blk_zero_arg.size()), mm,
                                                    /*allow_outgoing_call_arg_copy=*/false));
  }
  {
    // Positive (`SFmode`): `(set (reg:SF 6 a2) (reg:SF 32 $f0))` feeding a call
    // with `(use (reg:SF 6 a2))` is classified as an outgoing call-arg copy.
    const std::vector<Insn> blk_sf_pos =
        make_call_arg_copy_block("SF", "6 a2", {"(use (reg:SI 4 a0))", "(use (reg:SF 6 a2))"});
    const std::optional<std::vector<int>> seed = BuildInvertedRegDeadSeedOrderInBase(
        blk_sf_pos, 0, static_cast<int>(blk_sf_pos.size()), facts, mm);
    ASSERT_TRUE(seed.has_value());
    const std::vector<int> expected_restored = {0, 2, 1, 3, 4, 5};
    EXPECT_EQ(*seed, expected_restored);
    EXPECT_TRUE(HasInvertedOutgoingCallArgFprToGprCopyInBody(
        blk_sf_pos, 0, static_cast<int>(blk_sf_pos.size()), mm));
    EXPECT_TRUE(HasInvertedPureReaderRegDeadInBody(blk_sf_pos, 0,
                                                   static_cast<int>(blk_sf_pos.size()), mm,
                                                   /*allow_outgoing_call_arg_copy=*/false));
    EXPECT_FALSE(HasInvertedPureReaderRegDeadInBody(blk_sf_pos, 0,
                                                    static_cast<int>(blk_sf_pos.size()), mm,
                                                    /*allow_outgoing_call_arg_copy=*/true));
  }
  {
    // Negative (`SFmode` without `$a2` in `call_fusage`, plus `DFmode` spanning
    // outside `$a0..$a3` via `r3..r4`).
    const std::vector<Insn> blk_sf_neg =
        make_call_arg_copy_block("SF", "6 a2", {"(use (reg:SI 4 a0))"});
    EXPECT_FALSE(HasInvertedOutgoingCallArgFprToGprCopyInBody(
        blk_sf_neg, 0, static_cast<int>(blk_sf_neg.size()), mm));
    EXPECT_FALSE(BuildInvertedRegDeadSeedOrderInBase(blk_sf_neg, 0,
                                                     static_cast<int>(blk_sf_neg.size()), facts, mm)
                     .has_value());

    const std::vector<Insn> blk_oob_span =
        make_call_arg_copy_block("DF", "3 v1", {"(use (reg:SI 4 a0))", "(use (reg:DF 3 v1))"});
    EXPECT_FALSE(HasInvertedOutgoingCallArgFprToGprCopyInBody(
        blk_oob_span, 0, static_cast<int>(blk_oob_span.size()), mm));
  }

  // Part 2 (`PreservesSched2OrderSafety` `cfg_copy_pairs` check):
  // A `sched2`-deferred `reload1.c:5641-6155` output reload spill store `(set
  // (mem:SF [sp+40]) (reg:SF 38 $f6))` (no `REG_DEAD $f6`, offset 40 in
  // `stack_slot_load_offsets \ caller_save_slot_offsets`) deferred past
  // `(set (reg:SF 40 $f8) (reg:SF 38 $f6))` induces a spurious `(38, 40)`
  // interference. Restoring the spill store immediately after `$f6`'s definition
  // must be accepted (positive), whereas a `REG_DEAD $f6` user store OR a
  // `caller_save_slot_offsets` store must still be rejected (negative).
  auto make_spill_interference_block = [](bool attach_dead_on_store) {
    const std::string spill_store =
        attach_dead_on_store
            ? "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SF 38 $f6)) "
              "(expr_list:REG_DEAD (reg:SF 38 $f6) (nil))"
            : "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SF 38 $f6))";
    return std::vector<Insn>{
        MakeInsn("(set (reg:SF 38 $f6) (mem/u:SF (reg:SI 4 a0)))", 0),
        MakeInsn("(set (reg:SF 40 $f8) (reg:SF 38 $f6))", 1),
        MakeInsn(spill_store, 2),
        MakeInsn("(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 40 $f8) (reg:SF 44 $f12)))", 3),
        MakeInsn("(use (reg/i:SF 32 $f0))", 4),
    };
  };
  PostReloadStackBounds spill_layout;
  spill_layout.valid = true;
  spill_layout.frame_pointer_needed = false;
  spill_layout.starting_frame_offset = 16;
  spill_layout.frame_size = 64;
  spill_layout.has_stack_slot_access_info = true;
  spill_layout.stack_slot_store_offsets.insert(40);
  spill_layout.stack_slot_load_offsets.insert(40);
  spill_layout.cfg_copy_pairs = {{38, 40}};
  const std::vector<int> cand_move_spill_before_copy = {0, 2, 1, 3, 4};

  // Positive: reload spill store (no `REG_DEAD $f6`, non-caller-save slot).
  {
    const std::vector<Insn> blk = make_spill_interference_block(/*attach_dead_on_store=*/false);
    EXPECT_TRUE(PreservesSched2OrderSafety(blk, cand_move_spill_before_copy, 0, 5,
                                           /*live_at_end=*/{32}, facts, mm,
                                           /*allow_pure_reader_reg_dead_transfer=*/false,
                                           spill_layout));
  }
  // Negative 1: caller-save slot store is NOT an output reload spill store.
  {
    const std::vector<Insn> blk = make_spill_interference_block(/*attach_dead_on_store=*/false);
    PostReloadStackBounds cs_layout = spill_layout;
    cs_layout.caller_save_slot_offsets.insert(40);
    EXPECT_FALSE(PreservesSched2OrderSafety(blk, cand_move_spill_before_copy, 0, 5,
                                            /*live_at_end=*/{32}, facts, mm,
                                            /*allow_pure_reader_reg_dead_transfer=*/false,
                                            cs_layout));
  }
  // Negative 2: user store carrying `(REG_DEAD $f6)` is NOT a reload spill store.
  {
    const std::vector<Insn> blk = make_spill_interference_block(/*attach_dead_on_store=*/true);
    EXPECT_FALSE(PreservesSched2OrderSafety(blk, cand_move_spill_before_copy, 0, 5,
                                            /*live_at_end=*/{32}, facts, mm,
                                            /*allow_pure_reader_reg_dead_transfer=*/false,
                                            spill_layout));
  }
}

TEST(SchedPostReloadBoundsTest, FindPostReloadBodyBoundsSkipsVariadicPreSpDecArgHomeStores) {
  // Mirrors `config/mips/mips.c:4996-5020` (`mips_expand_prologue`):
  // pre-`$sp`-decrement variadic GP argument home stores forming a contiguous
  // suffix `[$start..$a3]` preceding a prologue `$sp` decrement are excluded
  // from the `sched1` body so interleaved post-`$sp` callee-save stores are
  // recognized (positive). In a frameless function with no `$sp` decrement
  // (negative 1) or a non-suffix store `$a0` alone (negative 2), `prologue_end`
  // stays at `0`.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);

  // Positive: `4($sp)=$a1, 8($sp)=$a2, 12($sp)=$a3` before `$sp -= 72`, followed
  // by interleaved `$f20` save, `$f20 = 0`, `$s4` save, `$s4 = $a0`.
  {
    const std::vector<Insn> blk = {
        MakeInsn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 5 a1))", 0),
        MakeInsn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:SI 6 a2)) "
                 "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
                 1),
        MakeInsn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (reg:SI 7 a3)) "
                 "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))",
                 2),
        MakeInsn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -72)))", 3),
        MakeInsn("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:DF 52 $f20))", 4),
        MakeInsn("(set (reg:DF 52 $f20) (const_double:DF (cc0) 0 0))", 5),
        MakeInsn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 20 s4))", 6),
        MakeInsn("(set (reg:SI 20 s4) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))", 7),
        MakeInsn("(use (reg:SI 20 s4))", 8),
    };
    const PostReloadBodyBounds bounds = FindPostReloadBodyBounds(blk, /*block_idx=*/0);
    EXPECT_EQ(bounds.prologue_end, 5);
    const absl::btree_set<int> interleaved =
        FindInterleavedPrologueSaveBodyIndices(blk, bounds, /*block_idx=*/0, mm);
    EXPECT_TRUE(interleaved.contains(1));  // blk[6] (`sw $s4, 40($sp)`) is body rel index 1.
  }

  // Negative 1: frameless function (no `$sp` decrement ahead) must NOT skip
  // caller-home `assign_parms` stores.
  {
    const std::vector<Insn> blk = {
        MakeInsn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 5 a1))", 0),
        MakeInsn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:SI 6 a2))", 1),
        MakeInsn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (reg:SI 7 a3))", 2),
        MakeInsn("(set (reg/i:SI 2 v0) (reg:SI 4 a0))", 3),
        MakeInsn("(use (reg/i:SI 2 v0))", 4),
    };
    const PostReloadBodyBounds bounds = FindPostReloadBodyBounds(blk, /*block_idx=*/0);
    EXPECT_EQ(bounds.prologue_end, 0);
  }

  // Negative 2: non-suffix store `$a0` alone (missing `$a1..$a3`) before `$sp -= 32`.
  {
    const std::vector<Insn> blk = {
        MakeInsn("(set (mem:SI (reg:SI 29 sp)) (reg:SI 4 a0))", 0),
        MakeInsn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))", 1),
        MakeInsn("(set (reg/i:SI 2 v0) (reg:SI 5 a1))", 2),
        MakeInsn("(use (reg/i:SI 2 v0))", 3),
    };
    const PostReloadBodyBounds bounds = FindPostReloadBodyBounds(blk, /*block_idx=*/0);
    EXPECT_EQ(bounds.prologue_end, 0);
  }
}

TEST(SchedPostReloadBoundsTest, PreservesSched2OrderSafetyStoreEquivInvalidatorMovedIntoWindow) {
  // Mirrors `local-alloc.c:540-603, 990-1000` (`validate_equiv_mem`,
  // `memref_used_between_p`, `update_equiv_regs`): when `sched2` hoists an
  // address-base update (`addu $a2, $a2, 4`) ahead of a store-equiv producer
  // (`add.s $f2` -> `s.s $f2, 0($a2)`), the post-`sched2` order carries a
  // spurious `(REG_EQUIV (mem:SF (reg:SI 6 a2)))` while the pre-`sched2`
  // candidate moves the base update back into `[producer, store]`. With
  // `allow_pure_reader_reg_dead_transfer = true` (Stage 0) this is accepted so
  // Stage 0 can strip the spurious note; with `false` (Stage 3, after Stage 0
  // has normalized notes) or when no invalidator enters the window, strict
  // equiv-validity preservation rejects the discrepancy.
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  const MachineModel mm = MachineModel::FromProfile(o2_mips1);
  const RegFacts facts_s2;

  // Post-`sched2` order:
  //   [0] `addu $a2, $a2, 4`    (hoisted base update)
  //   [1] `add.s $f2, $f4, $f6` with `(REG_EQUIV (mem:SF (reg:SI 6 a2)))`
  //   [2] `s.s $f2, 0($a2)`     with `(REG_DEAD $f2)`
  std::vector<Insn> base = {
      MakeInsn("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int 4)))", 0),
      MakeInsn("(set (reg:SF 34 $f2) (plus:SF (reg:SF 36 $f4) (reg:SF 38 $f6))) "
               "(expr_list:REG_EQUIV (mem:SF (reg:SI 6 a2)) (nil))",
               1),
      MakeInsn("(set (mem:SF (reg:SI 6 a2)) (reg:SF 34 $f2)) "
               "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))",
               2),
  };
  // Candidate pre-`sched2` order `[1, 0, 2]` moves `[0]` (`addu $a2`) into the
  // `[producer, store]` window of `$f2`, invalidating `REG_EQUIV (mem:SF a2)`.
  const std::vector<int> cand_moves_invalidator_in = {1, 0, 2};

  // Positive (Stage 0 `allow_transfer = true`): accepted because moving the base
  // update into the `[producer, store]` window explains why post-`sched2` had a
  // spurious store `REG_EQUIV` that Stage 0 will strip.
  EXPECT_TRUE(PreservesSched2OrderSafety(base, cand_moves_invalidator_in, 0, 3, {6}, facts_s2, mm,
                                         /*allow_pure_reader_reg_dead_transfer=*/true));

  // Negative (Stage 3 `allow_transfer = false`): rejected because Stage 3 does
  // not strip `REG_EQUIV` notes and must preserve `mem_equiv_valid`.
  EXPECT_FALSE(PreservesSched2OrderSafety(base, cand_moves_invalidator_in, 0, 3, {6}, facts_s2, mm,
                                          /*allow_pure_reader_reg_dead_transfer=*/false));

  // Negative 2: when the hoisted insn does NOT invalidate the store-equiv mem
  // (writes unrelated `$a3`, not `$a2`), `REG_EQUIV (mem:SF a2)` remains valid
  // in both orders (`bv && cv`), so both modes accept `[1, 0, 2]`.
  std::vector<Insn> unrelated_base = base;
  unrelated_base[0] = MakeInsn("(set (reg:SI 7 a3) (plus:SI (reg:SI 7 a3) (const_int 4)))", 0);
  EXPECT_TRUE(PreservesSched2OrderSafety(unrelated_base, cand_moves_invalidator_in, 0, 3, {6, 7},
                                         facts_s2, mm,
                                         /*allow_pure_reader_reg_dead_transfer=*/false));
}

TEST(SchedPostReloadBoundsTest,
     PreservesSched2OrderSafetyRejectsDroppedPerLiveRangeLocalInterference) {
  // Mirrors `local-alloc.c:2158-2182` (`find_free_reg` ascending regno scan):
  // when a standalone non-RMW local live range of `hi` (`$f2`) straddles an
  // independent ordinary birth of lower same-class `lo` (`$f0`), moving `lo`'s
  // birth past `hi`'s death drops that per-live-range `($f0, $f2)` interference
  // (even when `($f0, $f2)` still overlaps in a separate later live range in the
  // same block!). Conversely, a non-straddling move (where `lo` already died
  // before `hi` or was born before `hi`) is allowed.
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  const MachineModel mm = MachineModel::FromProfile(o2_mips1);
  const RegFacts facts_s2;

  // First live range of `$f2` (`[0]..[2]`) straddles `$f0`'s birth at `[1]`
  // (which stays live until `[3]`). A second independent overlap of `($f0, $f2)`
  // exists at `[4]..[6]` so whole-block `interferences` still contains `(32, 34)`.
  std::vector<Insn> base = {
      MakeInsn("(set (reg:SF 34 $f2) (mem:SF (reg:SI 4 a0)))", 0),
      MakeInsn("(set (reg:SF 32 $f0) (const_double:SF (cc0) 0 1048576000))", 1),
      MakeInsn("(set (reg:SF 52 $f20) (plus:SF (reg:SF 52 $f20) (reg:SF 34 $f2))) "
               "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))",
               2),
      MakeInsn("(set (reg:SF 54 $f22) (mult:SF (reg:SF 54 $f22) (reg:SF 32 $f0))) "
               "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
               3),
      MakeInsn("(set (reg:SF 34 $f2) (mem:SF (plus:SI (reg:SI 4 a0) (const_int 4))))", 4),
      MakeInsn("(set (reg:SF 32 $f0) (mem:SF (plus:SI (reg:SI 4 a0) (const_int 8))))", 5),
      MakeInsn("(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 34 $f2))) "
               "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))",
               6),
  };

  // Positive: moving `[1]` (`$f0 = 0.25`) after `[2]` drops the per-live-range
  // `($f0, $f2)` interference on `$f2`'s first live range `[0]..[2]`, so
  // `PreservesSched2OrderSafety` rejects `[0, 2, 1, 3, 4, 5, 6]`.
  const std::vector<int> drops_first_range_interference = {0, 2, 1, 3, 4, 5, 6};
  EXPECT_FALSE(PreservesSched2OrderSafety(base, drops_first_range_interference, 0, 7, {32, 52, 54},
                                          facts_s2, mm));

  // Negative: swapping `[4]` and `[5]` (where `$f0` and `$f2` both stay live
  // into `[6]` — neither drops a straddling `lo` born strictly inside `hi`) is
  // accepted.
  const std::vector<int> preserves_interference = {0, 1, 2, 3, 5, 4, 6};
  EXPECT_TRUE(
      PreservesSched2OrderSafety(base, preserves_interference, 0, 7, {32, 52, 54}, facts_s2, mm));

  // Negative 2: when a lower allocatable same-class register (`$v1 = 3`) is
  // free throughout `hi = $t1 (9)`'s live range, `find_free_reg` was never
  // constrained to `9` by `lo = $t0 (8)`, so dropping `(8, 9)` is accepted.
  std::vector<Insn> free_lower_gpr = {
      MakeInsn("(set (reg:SI 9 t1) (plus:SI (reg:SI 6 a2) (const_int 3)))", 0),
      MakeInsn("(set (reg:SI 8 t0) (ashift:SI (reg:SI 4 a0) (const_int 1)))", 1),
      MakeInsn("(set (mem:SI (symbol_ref:SI (\"g_flag\"))) (reg:SI 8 t0))", 2),
      MakeInsn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 9 t1))) "
               "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))",
               3),
  };
  const std::vector<int> move_t1_before_t0 = {0, 3, 1, 2};
  EXPECT_TRUE(
      PreservesSched2OrderSafety(free_lower_gpr, move_t1_before_t0, 0, 4, {2, 8}, facts_s2, mm));

  // Negative 3: an RMW continuation `(set $f0 (plus $f0 $f4))` of an already-live
  // `$f0` inside `$f2`'s live range is NOT a fresh straddling birth of `$f0`
  // inside `$f2`, so moving it past `$f2`'s death is accepted.
  std::vector<Insn> rmw_continuation = {
      MakeInsn("(set (reg:SF 32 $f0) (mem:SF (reg:SI 4 a0)))", 0),
      MakeInsn("(set (reg:SF 34 $f2) (const_double:SF (cc0) 0 1056964608))", 1),
      MakeInsn("(set (reg:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 36 $f4)))", 2),
      MakeInsn("(set (reg:SF 52 $f20) (mult:SF (reg:SF 52 $f20) (reg:SF 34 $f2))) "
               "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))",
               3),
      MakeInsn("(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 52 $f20))) "
               "(expr_list:REG_DEAD (reg:SF 52 $f20) (nil))",
               4),
  };
  const std::vector<int> defer_rmw_after_f2_death = {0, 1, 3, 2, 4};
  EXPECT_TRUE(PreservesSched2OrderSafety(rmw_continuation, defer_rmw_after_f2_death, 0, 5, {32},
                                         facts_s2, mm));
}

TEST(SchedPostReloadBoundsTest, PerLiveRangeLocalFindFreeRegExcludesReloadProducers) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);
  PostReloadStackBounds stack_layout;
  stack_layout.valid = true;
  stack_layout.frame_pointer_needed = false;
  stack_layout.starting_frame_offset = 16;
  stack_layout.frame_size = 48;
  stack_layout.min_valid_reload_spill_offset = 16;

  // Positive (`local-alloc.c:2158-2182` `find_free_reg`): when `$f0` (32) and
  // `$f2` (34) are both ordinary local defs whose live ranges overlap in
  // `base_block`, reordering so `$f0` dies before `$f2` is born drops the
  // `(32, 34)` interference and MUST be rejected by
  // `PreservesSched2OrderSafety`.
  {
    const std::vector<Insn> base = {
        MakeInsn("(set (reg:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))", 0),
        MakeInsn("(set (reg:SF 34 $f2) (minus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))", 1),
        MakeInsn("(set (mem:SF (reg:SI 4 a0)) (reg:SF 32 $f0)) "
                 "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
                 2),
        MakeInsn("(set (mem:SF (plus:SI (reg:SI 4 a0) (const_int 4))) (reg:SF 34 $f2)) "
                 "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))",
                 3),
    };
    const std::vector<int> disjoint_cand = {0, 2, 1, 3};
    EXPECT_FALSE(PreservesSched2OrderSafety(
        base, disjoint_cand, /*prologue_end=*/0, /*epilogue_begin=*/4, /*live_at_end_s2=*/{},
        RegFacts{}, mm, /*allow_pure_reader_reg_dead_transfer=*/false, stack_layout));
  }

  // Negative 1 (`reload1.c:517-524, 6583`): when `$f0` is a rematerialized
  // `const_double` reload (empty `reg_notes` and NO `(REG_DEAD $f0)` on its
  // last use), `$f0` was inserted post-`local-alloc` into an FP spill reg, so
  // reordering `$f0` ahead of `$f2` does NOT drop a `local-alloc` interference
  // and MUST be allowed.
  {
    const std::vector<Insn> base = {
        MakeInsn("(set (reg:SF 32 $f0) (const_double:SF (cc0) 0 1070596096))", 0),
        MakeInsn("(set (reg:SF 34 $f2) (minus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))", 1),
        MakeInsn("(set (mem:SF (reg:SI 4 a0)) (reg:SF 32 $f0))", 2),
        MakeInsn("(set (mem:SF (plus:SI (reg:SI 4 a0) (const_int 4))) (reg:SF 34 $f2)) "
                 "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))",
                 3),
    };
    const std::vector<int> disjoint_cand = {0, 2, 1, 3};
    EXPECT_TRUE(PreservesSched2OrderSafety(
        base, disjoint_cand, /*prologue_end=*/0, /*epilogue_begin=*/4, /*live_at_end_s2=*/{},
        RegFacts{}, mm, /*allow_pure_reader_reg_dead_transfer=*/false, stack_layout));
  }

  // Negative 2 (`reload1.c:5641-6155`): when `$f0` is a spilled-output reload
  // producer (stored to a stack slot `[sp+28]` and immediately dead), `local-alloc`
  // never assigned `$f0` to that pseudo, so reordering `[0, 2]` ahead of `$f2`
  // MUST be allowed.
  {
    const std::vector<Insn> base = {
        MakeInsn("(set (reg:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))", 0),
        MakeInsn("(set (reg:SF 34 $f2) (minus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))", 1),
        MakeInsn("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SF 32 $f0))", 2),
        MakeInsn("(set (reg:SF 48 $f16) (plus:SF (reg:SF 34 $f2) (reg:SF 44 $f12))) "
                 "(expr_list:REG_DEAD (reg:SF 34 $f2) (nil))",
                 3),
    };
    const std::vector<int> disjoint_cand = {0, 2, 1, 3};
    EXPECT_TRUE(PreservesSched2OrderSafety(
        base, disjoint_cand, /*prologue_end=*/0, /*epilogue_begin=*/4, /*live_at_end_s2=*/{48},
        RegFacts{}, mm, /*allow_pure_reader_reg_dead_transfer=*/false, stack_layout));
  }
}

TEST(SchedPostReloadBoundsTest,
     PreservesSched2OrderSafetyAllowsLoadEquivInvalidatorMovedIntoWindow) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);

  // Positive (`local-alloc.c:540-603, 1049-1055` `validate_equiv_mem`): load `0`
  // (`$v0 = mem[a0]`) carries NO `REG_EQUIV`. In post-`sched2` `base`, `REG_DEAD v0`
  // (`1`) was hoisted ahead of aliasing store `2` (`mem[a1] = $v1`), so `base`
  // spuriously reports `validate_equiv_mem == true`. Restoring store `2` into
  // `(load_pos, cand_dst_death_pos)` (`[0, 2, 1]`) restores `validate_equiv_mem == false`
  // matching the absence of `REG_EQUIV` and MUST pass `PreservesSched2OrderSafety`.
  {
    const std::vector<Insn> base_no_equiv = {
        MakeInsn("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))", 0),
        MakeInsn("(set (reg:SI 8 t0) (plus:SI (reg:SI 2 v0) (const_int 1))) "
                 "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                 1),
        MakeInsn("(set (mem:SI (reg:SI 5 a1)) (reg:SI 3 v1))", 2),
    };
    const std::vector<int> cand_move_store_in = {0, 2, 1};
    EXPECT_FALSE(PreservesSched2OrderSafety(base_no_equiv, cand_move_store_in, /*prologue_end=*/0,
                                            /*epilogue_begin=*/3,
                                            /*live_at_end_s2=*/{8}, RegFacts{}, mm,
                                            /*allow_pure_reader_reg_dead_transfer=*/false));
    EXPECT_TRUE(PreservesSched2OrderSafety(
        base_no_equiv, cand_move_store_in, /*prologue_end=*/0, /*epilogue_begin=*/3,
        /*live_at_end_s2=*/{8}, RegFacts{}, mm,
        /*allow_pure_reader_reg_dead_transfer=*/false, PostReloadStackBounds{},
        /*excluded_prologue_body_indices=*/{},
        /*allow_moved_store_load_equiv_invalidation=*/true));
  }

  // Negative: when load `0` ALREADY carries a matching `REG_EQUIV (mem [a0])`,
  // moving aliasing store `2` into `(load_pos, cand_dst_death_pos)` invalidates
  // the existing equivalence and MUST be rejected even when
  // `allow_moved_store_load_equiv_invalidation` is enabled.
  {
    const std::vector<Insn> base_with_equiv = {
        MakeInsn("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0))) "
                 "(expr_list:REG_EQUIV (mem:SI (reg:SI 4 a0)) (nil))",
                 0),
        MakeInsn("(set (reg:SI 8 t0) (plus:SI (reg:SI 2 v0) (const_int 1))) "
                 "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                 1),
        MakeInsn("(set (mem:SI (reg:SI 5 a1)) (reg:SI 3 v1))", 2),
    };
    const std::vector<int> cand_move_store_in = {0, 2, 1};
    EXPECT_FALSE(PreservesSched2OrderSafety(
        base_with_equiv, cand_move_store_in, /*prologue_end=*/0, /*epilogue_begin=*/3,
        /*live_at_end_s2=*/{8}, RegFacts{}, mm,
        /*allow_pure_reader_reg_dead_transfer=*/false, PostReloadStackBounds{},
        /*excluded_prologue_body_indices=*/{},
        /*allow_moved_store_load_equiv_invalidation=*/true));
  }
}

TEST(SchedPostReloadBoundsTest,
     PreservesSched2OrderSafetyExcludesCallerSaveSlotsFromMemEquivValid) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);

  // `reload1.c:1906` (`save_call_clobbered_regs`, `caller-save.c:349, 411, 573-624`)
  // inserts caller-save restores strictly after `local-alloc.c:559, 947, 1053`
  // (`update_equiv_regs` / `validate_equiv_mem`), so caller-save restores never
  // carry `REG_EQUIV`. Moving a caller-save restore (`sp + 24`) past a disjoint
  // outgoing call-argument store (`sp + 0`, which triggers
  // `PreReloadDistinctStackBasesConflict` in `validate_equiv_mem` while having
  // no `sched2` memory dependence) flips `validate_equiv_mem` on the load,
  // which MUST be allowed when offset 24 is in `caller_save_slot_offsets`
  // (Positive) and rejected when offset 24 is an ordinary non-caller-save local
  // stack slot (Negative).
  const std::vector<Insn> base = {
      MakeInsn("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))", 0),
      MakeInsn("(set (mem:SI (reg:SI 29 sp)) (reg:SI 9 t1))", 1),
      MakeInsn("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 1))) "
               "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
               2),
  };
  const std::vector<int> cand_sink_restore = {1, 0, 2};

  // Positive: offset 24 is a caller-save slot -> excluded from `mem_equiv_valid`.
  PostReloadStackBounds cs_layout;
  cs_layout.valid = true;
  cs_layout.starting_frame_offset = 16;
  cs_layout.frame_size = 48;
  cs_layout.caller_save_slot_offsets = {24};
  EXPECT_TRUE(PreservesSched2OrderSafety(base, cand_sink_restore, /*prologue_end=*/0,
                                         /*epilogue_begin=*/3,
                                         /*live_at_end_s2=*/{2, 9}, RegFacts{}, mm,
                                         /*allow_pure_reader_reg_dead_transfer=*/false, cs_layout));

  // Negative: offset 24 is NOT a caller-save slot -> `mem_equiv_valid` changes
  // from false (store between load and `REG_DEAD`) to true (load after store),
  // so `PreservesSched2OrderSafety` rejects the reorder.
  PostReloadStackBounds non_cs_layout;
  non_cs_layout.valid = true;
  non_cs_layout.starting_frame_offset = 16;
  non_cs_layout.frame_size = 48;
  EXPECT_FALSE(
      PreservesSched2OrderSafety(base, cand_sink_restore, /*prologue_end=*/0, /*epilogue_begin=*/3,
                                 /*live_at_end_s2=*/{2, 9}, RegFacts{}, mm,
                                 /*allow_pure_reader_reg_dead_transfer=*/false, non_cs_layout));
}

TEST(SchedPostReloadBoundsTest,
     IsSched2AchievableWithCanonicalPrologueLargeFrameSaveOrderAndUnchangingGate) {
  // Mirrors `toplev.c:3103` + `config/mips/mips.c:4614-4821, 5022-5053`:
  // 1. With `require_canonical_save_order = true`, large-frame B0 with
  //    `sw $16, -24($13); move $16, $0; sw $31, -20($13)` is achievable from
  //    canonical `sw $31` before `sw $16` (Positive), whereas moving
  //    `move $16, $0` after the saves makes `sw $16` before `sw $31`
  //    unachievable from canonical order (Negative).
  // 2. With `require_canonical_save_order = false`, an interleaved body load
  //    `l.d $f12, 16($4)` ahead of `subu $sp; addu $13; s.d $f22, -40($13)` is
  //    rejected without `/u` (aliasing `$13` store blocks hoisting prologue
  //    ahead of load) and accepted with `/u`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);
  RegFacts facts_s2;
  facts_s2.max_reg_num = 72;

  auto make_gp_save_seq = [](bool move_between_saves) {
    std::vector<Insn> seq;
    int luid = 0;
    seq.push_back(
        MakeInsn("(set (reg:SI 12 t4) (ior:SI (reg:SI 0 $0) (const_int 36040)))", luid++));
    seq.push_back(
        MakeInsn("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (reg:SI 12 t4)))", luid++));
    seq.push_back(
        MakeInsn("(set (reg:SI 13 t5) (plus:SI (reg:SI 12 t4) (reg:SI 29 sp))) "
                 "(expr_list:REG_DEAD (reg:SI 12 t4) (nil))",
                 luid++));
    seq.push_back(
        MakeInsn("(set (mem:SI (plus:SI (reg:SI 13 t5) (const_int -24))) (reg:SI 16 s0))", luid++));
    if (move_between_saves) {
      seq.push_back(MakeInsn("(set (reg:SI 16 s0) (const_int 0))", luid++));
    }
    seq.push_back(
        MakeInsn("(set (mem:SI (plus:SI (reg:SI 13 t5) (const_int -20))) (reg:SI 31 ra))", luid++));
    seq.push_back(MakeInsn(
        "(set (mem:DF (plus:SI (reg:SI 13 t5) (const_int -8))) (reg:DF 54 $f22))", luid++));
    seq.push_back(
        MakeInsn("(set (mem:DF (plus:SI (reg:SI 13 t5) (const_int -16))) "
                 "(reg:DF 52 $f20)) (expr_list:REG_DEAD (reg:SI 13 t5) (nil))",
                 luid++));
    seq.push_back(MakeInsn(
        "(set (reg:DF 52 $f20) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 36056))))", luid++));
    seq.push_back(MakeInsn("(set (reg:SI 2 v0) (lt:SI (reg:SI 5 a1) (const_int 9001)))", luid++));
    if (!move_between_saves) {
      seq.push_back(MakeInsn("(set (reg:SI 16 s0) (const_int 0))", luid++));
    }
    seq.push_back(MakeInsn(
        "(set (pc) (if_then_else (ne:SI (reg:SI 2 v0) (const_int 0)) (label_ref L2) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        luid++));
    seq.back().kind = Insn::Kind::kJump;
    return seq;
  };
  const absl::btree_set<int> live_end = {4, 5, 16, 29, 52, 53};
  EXPECT_TRUE(IsSched2AchievableWithCanonicalPrologue(make_gp_save_seq(/*move_between_saves=*/true),
                                                      0, facts_s2, mm, live_end,
                                                      /*require_canonical_save_order=*/true));
  EXPECT_FALSE(IsSched2AchievableWithCanonicalPrologue(
      make_gp_save_seq(/*move_between_saves=*/false), 0, facts_s2, mm, live_end,
      /*require_canonical_save_order=*/true));

  auto make_interleaved_load_seq = [](bool load_unchanging) {
    const std::string mem_str = load_unchanging
                                    ? "(mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 16)))"
                                    : "(mem:DF (plus:SI (reg:SI 4 a0) (const_int 16)))";
    std::vector<Insn> seq = {
        MakeInsn("(set (reg:SI 12 t4) (ior:SI (reg:SI 0 $0) (const_int 36064)))", 0),
        MakeInsn("(set (reg:DF 44 $f12) " + mem_str + ")", 1),
        MakeInsn("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (reg:SI 12 t4)))", 2),
        MakeInsn("(set (reg:SI 13 t5) (plus:SI (reg:SI 12 t4) (reg:SI 29 sp))) "
                 "(expr_list:REG_DEAD (reg:SI 12 t4) (nil))",
                 3),
        MakeInsn("(set (mem:DF (plus:SI (reg:SI 13 t5) (const_int -40))) (reg:DF 54 $f22)) "
                 "(expr_list:REG_DEAD (reg:SI 13 t5) (nil))",
                 4),
        MakeInsn("(set (reg:DF 54 $f22) (mem/s/u:DF (plus:SI (reg:SI 4 a0) (const_int 48))))", 5),
    };
    return seq;
  };
  EXPECT_FALSE(
      IsSched2AchievableWithCanonicalPrologue(make_interleaved_load_seq(/*load_unchanging=*/false),
                                              0, facts_s2, mm, {4, 29, 44, 45, 54, 55},
                                              /*require_canonical_save_order=*/false));
  EXPECT_TRUE(IsSched2AchievableWithCanonicalPrologue(
      make_interleaved_load_seq(/*load_unchanging=*/true), 0, facts_s2, mm, {4, 29, 44, 45, 54, 55},
      /*require_canonical_save_order=*/false));
}

TEST(SchedPostReloadBoundsTest,
     ValidateEquivMemForPostReloadGateIgnoresReloadSpillAndCallerSaveStores) {
  const CompilationProfile mips1_o2{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-mcpu=r3000", "-Wa,-O2"},
  };
  const MachineModel mm = MachineModel::FromProfile(mips1_o2);
  RegFacts facts_s2;
  facts_s2.max_reg_num = kMipsFirstPseudoRegister;
  PostReloadStackBounds layout;
  layout.valid = true;
  layout.frame_size = 36080;

  auto run_gate = [&](bool include_reload_dead_mem_note, bool mark_as_caller_save) {
    PostReloadStackBounds cur_layout = layout;
    if (mark_as_caller_save) {
      cur_layout.caller_save_slot_offsets.insert(36024);
    }
    const std::string consumer =
        include_reload_dead_mem_note
            ? "(set (reg:DF 50 $f18) (minus:DF (reg:DF 50 $f18) (reg:DF 36 $f4))) "
              "(expr_list:REG_DEAD (mem:DF (plus:SI (reg:SI 29 sp) (const_int 36024))) (nil))"
            : "(set (reg:DF 50 $f18) (minus:DF (reg:DF 50 $f18) (reg:DF 36 $f4))) "
              "(expr_list:REG_DEAD (reg:DF 36 $f4) (nil))";
    const std::vector<Insn> seq = {
        MakeInsn("(set (reg:DF 32 $f0) (mem:DF (reg:SI 4 a0)))", 0),
        MakeInsn("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 36024))) (reg:DF 36 $f4))", 1),
        MakeInsn("(set (reg:DF 36 $f4) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 36024))))", 2),
        MakeInsn(consumer, 3),
        MakeInsn("(set (reg:DF 32 $f0) (mult:DF (reg:DF 32 $f0) (reg:DF 60 $f28))) "
                 "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))",
                 4),
    };
    const std::vector<int> ids = {0, 1, 2, 3, 4};
    return detail::ValidateEquivMemForPostReloadGate(seq, ids, /*start_idx=*/0, /*target_reg=*/32,
                                                     seq[0].pn.pattern.SetSrc(), facts_s2, mm,
                                                     cur_layout, /*excluded_prologue_orig_ids=*/{});
  };

  // Positive 1 (`reload1.c:2296`): store to an `alter_reg`-spilled stack slot
  // proven by `(REG_DEAD (mem [sp+36024]))` did not exist during
  // `local-alloc.c:540-603` (`validate_equiv_mem`), so it does not invalidate
  // `(mem:DF (reg:SI 4 a0))`.
  EXPECT_TRUE(run_gate(/*include_reload_dead_mem_note=*/true, /*mark_as_caller_save=*/false));

  // Positive 2 (`reload1.c:1906`): store to a proven caller-save stack slot
  // likewise does not invalidate `(mem:DF (reg:SI 4 a0))`.
  EXPECT_TRUE(run_gate(/*include_reload_dead_mem_note=*/false, /*mark_as_caller_save=*/true));

  // Negative: a normal user stack store (neither `(REG_DEAD (mem ...))` nor
  // caller-save) conservatively aliases `(mem:DF (reg:SI 4 a0))` under
  // `true_dependence`, so `ValidateEquivMemForPostReloadGate` returns `false`.
  EXPECT_FALSE(run_gate(/*include_reload_dead_mem_note=*/false, /*mark_as_caller_save=*/false));
}

TEST(SchedPostReloadBoundsTest, SpillStoreCopyReloadInheritedReadSafetyAndSeedOrder) {
  // Mirrors `reload1.c:5276-5356, 5733-5751` (`choose_reload_regs` /
  // `find_equiv_reg`): sinking a hoisted reload-inherited input copy
  // `(set (reg:SI 8 t0) (reg:SI 4 a0))` after `(set (mem:SI [sp+20]) (reg:SI 4 a0)) (REG_DEAD a0)`
  // satisfies `IsSpillStoreCopyReloadInheritedRead`, passes
  // `PreservesSched2OrderSafety` (exempting the dropped spurious `(4, 8)`
  // copy-pair interference), and is not treated as an inverted `REG_DEAD` by
  // `BuildInvertedRegDeadSeedOrderInBase`. A callee-saved destination (`$s0`)
  // or a missing non-`USE` consumer fails the predicate and is rejected.
  const CompilationProfile o2_prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
  };
  const MachineModel mm = MachineModel::FromProfile(o2_prof);
  RegFacts facts_s2;
  facts_s2.max_reg_num = kMipsFirstPseudoRegister;
  PostReloadStackBounds layout;
  layout.valid = true;
  layout.frame_size = 48;
  layout.stack_slot_load_offsets.insert(20);

  auto make_block = [](const std::string& copy_dst, bool include_consumer) {
    std::vector<Insn> blk;
    blk.push_back(MakeInsn("(set " + copy_dst + " (reg:SI 4 a0))", 0));
    blk.push_back(
        MakeInsn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0)) "
                 "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                 1));
    if (include_consumer) {
      blk.push_back(MakeInsn("(set (reg:SI 2 v0) (mem:SI " + copy_dst + "))", 2));
      blk.push_back(MakeInsn("(use (reg/i:SI 2 v0))", 3));
    } else {
      blk.push_back(MakeInsn("(use " + copy_dst + ")", 2));
    }
    return blk;
  };

  // Positive: call-used `$t0` (8) with a non-`USE` consumer.
  {
    const std::vector<Insn> base = make_block("(reg:SI 8 t0)", /*include_consumer=*/true);
    const std::vector<int> cand = {1, 0, 2, 3};
    EXPECT_TRUE(detail::IsSpillStoreCopyReloadInheritedRead(base, cand, /*store_pos=*/0,
                                                            /*copy_pos=*/1, /*r=*/4, mm));
    EXPECT_TRUE(PreservesSched2OrderSafety(base, cand, /*prologue_end=*/0, /*epilogue_begin=*/4,
                                           /*live_at_end_s2=*/{}, facts_s2, mm,
                                           /*allow_pure_reader_reg_dead_transfer=*/false, [&]() {
                                             PostReloadStackBounds b = layout;
                                             b.cfg_copy_pairs = {{4, 8}};
                                             return b;
                                           }()));
    std::vector<Insn> sunk = {base[1], base[0], base[2], base[3]};
    for (int i = 0; i < 4; ++i) sunk[static_cast<size_t>(i)].luid = i;
    EXPECT_FALSE(BuildInvertedRegDeadSeedOrderInBase(sunk, 0, 4, facts_s2, mm).has_value());
  }

  // Negative 1: callee-saved `$s0` (16) is not a call-used reload scratch.
  {
    const std::vector<Insn> base = make_block("(reg:SI 16 s0)", /*include_consumer=*/true);
    const std::vector<int> cand = {1, 0, 2, 3};
    EXPECT_FALSE(detail::IsSpillStoreCopyReloadInheritedRead(base, cand, /*store_pos=*/0,
                                                             /*copy_pos=*/1, /*r=*/4, mm));
    EXPECT_FALSE(PreservesSched2OrderSafety(base, cand, /*prologue_end=*/0, /*epilogue_begin=*/4,
                                            /*live_at_end_s2=*/{}, facts_s2, mm,
                                            /*allow_pure_reader_reg_dead_transfer=*/false, [&]() {
                                              PostReloadStackBounds b = layout;
                                              b.cfg_copy_pairs = {{4, 16}};
                                              return b;
                                            }()));
  }

  // Negative 2: copy whose only follower is `(use ...)` (no real consumer).
  {
    const std::vector<Insn> base = make_block("(reg:SI 8 t0)", /*include_consumer=*/false);
    const std::vector<int> cand = {1, 0, 2};
    EXPECT_FALSE(detail::IsSpillStoreCopyReloadInheritedRead(base, cand, /*store_pos=*/0,
                                                             /*copy_pos=*/1, /*r=*/4, mm));
  }
}

TEST(SchedPostReloadBoundsTest,
     ValidateEquivMemAndCollectAdditionsSkipReloadInputLoadAndSubstituteSpilledBase) {
  // Mirrors `local-alloc.c:540-665, 990-1000` + `reload1.c:1980-1988, 2352-2358`:
  // when a reload input load `(set t0 (mem [sp+20]))` sits between a split-RMW
  // init `(set v0 (minus s0 v0)) (REG_DEAD v0)` and its store `(set (mem (+ t0 16)) v0)`,
  // `ValidateEquivMemForPostReloadGate`, `MemrefUsedBetweenForPostReloadGate`,
  // and `CollectSched2ObstructedMemRegEquivAdditions` must ignore the reload-only
  // load and emit `REG_EQUIV (mem (+ (mem (+ sp 20)) 16))` (positive). When the
  // intervening load comes from a non-spill local slot `[sp+16]` (not big-endian
  // `alter_reg` aligned), it MUST still invalidate the store equivalence (negative).
  CompilationProfile prof;
  prof.optimize_level = 2;
  prof.c_flags = {"-O2", "-mips2", "-mcpu=r4000"};
  const MachineModel mm = MachineModel::FromProfile(prof);

  auto run_case = [&](int64_t slot_off) {
    PostReloadStackBounds layout;
    layout.valid = true;
    layout.frame_pointer_needed = false;
    layout.starting_frame_offset = 16;
    layout.frame_size = 64;
    layout.min_valid_reload_spill_offset = 16;
    layout.callee_saved_area_offset = 48;
    layout.has_stack_slot_access_info = true;
    layout.stack_slot_store_offsets.insert(slot_off);
    layout.stack_slot_load_offsets.insert(slot_off);

    const std::string slot_mem =
        "(mem:SI (plus:SI (reg:SI 29 sp) (const_int " + std::to_string(slot_off) + ")))";
    // `base_block` has `sched2`-hoisted reload before the unsplit self-RMW.
    const std::vector<Insn> base_block = {
        MakeInsn("(set " + slot_mem + " (reg:SI 4 a0))", 0),
        MakeInsn("(set (reg:SI 8 t0) " + slot_mem + ")", 1),
        MakeInsn("(set (reg:SI 2 v0) (minus:SI (reg:SI 16 s0) (reg:SI 2 v0)))", 2),
        MakeInsn("(set (mem:SI (plus:SI (reg:SI 8 t0) (const_int 16))) (reg:SI 2 v0)) "
                 "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                 3),
        MakeInsn("(set (reg/i:SI 2 v0) (const_int 0))", 4),
        MakeInsn("(use (reg/i:SI 2 v0))", 5),
    };
    // `cand_seq` unschedules reload `[1]` back between split-RMW `[2]` and store `[3]`.
    std::vector<Insn> cand_seq = {
        base_block[0],
        MakeInsn("(set (reg:SI 2 v0) (minus:SI (reg:SI 16 s0) (reg:SI 2 v0))) "
                 "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
                 2),
        base_block[1],
        base_block[3],
        base_block[4],
        base_block[5],
    };
    const std::vector<int> cand_in_base = {0, 2, 1, 3, 4, 5};
    RegFacts facts;
    facts.frame_pointer_needed = false;
    return detail::CollectSched2ObstructedMemRegEquivAdditions(
        base_block, cand_seq, cand_in_base, /*prologue_end=*/0, /*epilogue_begin=*/6,
        /*live_at_end_s2=*/{2}, facts, mm, layout, /*excluded_prologue_body_indices=*/{},
        /*split_rmw_orig_ids=*/{2});
  };

  const auto pos = run_case(/*slot_off=*/20);
  ASSERT_EQ(pos.size(), 1u);
  EXPECT_EQ(pos[0].target_sched_idx, 2);
  EXPECT_EQ(pos[0].note.datum.ToGccPrintRtlString(),
            "(mem:SI (plus:SI (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (const_int 16)))");

  const auto neg = run_case(/*slot_off=*/16);
  EXPECT_TRUE(neg.empty());
}

TEST(SchedPostReloadBoundsTest, PreservesSched2OrderSafetySkipsStrictReloadOnlySubregSpillSlots) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mcpu=r4000"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);
  const RegFacts empty_facts;
  PostReloadStackBounds layout;
  layout.valid = true;
  layout.frame_pointer_needed = false;
  layout.frame_size = 96;
  layout.starting_frame_offset = 16;

  auto run_safety = [&](bool include_reload_subreg_use, bool add_reg_equiv_on_slot48) {
    std::vector<Insn> blk;
    int luid = 0;
    if (include_reload_subreg_use) {
      blk.push_back(MakeInsn("(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 48))))", luid++));
    }
    blk.push_back(
        MakeInsn("(set (reg:SI 8 t0) (ashiftrt:SI (reg:SI 4 a0) (const_int 31))) "
                 "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                 luid++));
    const int idx_other = luid;
    blk.push_back(MakeInsn("(set (mem:SI (reg:SI 29 sp)) (reg:SI 9 t1))", luid++));
    const int idx_store = luid;
    std::string st =
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 8 t0)) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))";
    blk.push_back(MakeInsn(st, luid++));
    if (add_reg_equiv_on_slot48) {
      blk.push_back(
          MakeInsn("(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48)))) "
                   "(expr_list:REG_EQUIV (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (nil))",
                   luid++));
    }
    blk.push_back(MakeInsn(
        "(set (reg/i:SI 2 v0) (reg:SI 9 t1)) (expr_list:REG_DEAD (reg:SI 9 t1) (nil))", luid++));
    blk.push_back(MakeInsn("(use (reg/i:SI 2 v0))", luid++));

    // Reorder `idx_store` right after the `ashiftrt` def (ahead of `idx_other`).
    std::vector<int> cand;
    for (int i = 0; i < luid; ++i) cand.push_back(i);
    cand[static_cast<size_t>(idx_other)] = idx_store;
    cand[static_cast<size_t>(idx_store)] = idx_other;
    return PreservesSched2OrderSafety(blk, cand, /*prologue_end=*/0, /*epilogue_begin=*/luid,
                                      /*live_at_end_s2=*/{}, empty_facts, mm,
                                      /*allow_pure_reader_reg_dead_transfer=*/false, layout);
  };

  // Positive: `(use (mem:DI [sp+48]))` proves `[sp+48..55]` is a strict
  // reload-only subreg spill slot (`reload1.c:2910-2934`), so moving its
  // subword spill store back across an unknown load does not trip `4d_mem_equiv`.
  EXPECT_TRUE(run_safety(/*include_reload_subreg_use=*/true, /*add_reg_equiv_on_slot48=*/false));
  // Negative 1: without a reload-only marker, moving the store across an
  // unknown `MEM` load flips `mem_equiv_valid` (`bv=0 -> cv=1`) and is rejected.
  EXPECT_FALSE(run_safety(/*include_reload_subreg_use=*/false, /*add_reg_equiv_on_slot48=*/false));
  // Negative 2: when `[sp+48]` carries a `REG_EQUIV` note, it is NOT treated as
  // a strict reload-only slot even if a `(use (mem:DI [sp+48]))` is present.
  EXPECT_FALSE(run_safety(/*include_reload_subreg_use=*/true, /*add_reg_equiv_on_slot48=*/true));
}

TEST(SchedPostReloadBoundsTest,
     FindUniqueInitPosForStoreInSeqMatchesSingleSetParallelPositiveAndNegative) {
  // Mirrors `local-alloc.c:966, 978-982, 990-1027` (`single_set (insn)`):
  // a single-set `PARALLEL` (e.g. `adddi3_internal_1` with `(clobber (reg:SI ...))`)
  // initializes the stored register (positive), whereas a multi-`SET` `PARALLEL`
  // or a non-dying RMW initializer returns `-1` (negative).
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);

  {
    std::vector<Insn> seq;
    seq.push_back(
        MakeInsn("(parallel[ (set (reg:DI 4 a0) (plus:DI (reg:DI 8 t0) (reg:DI 2 v0))) "
                 "(clobber (reg:SI 2 v0)) ] ) "
                 "(expr_list:REG_DEAD (reg:DI 8 t0) (expr_list:REG_DEAD (reg:DI 2 v0) "
                 "(expr_list:REG_UNUSED (reg:SI 2 v0) (nil))))",
                 0));
    seq.push_back(MakeInsn("(set (mem:DI (reg:SI 19 s3)) (reg:DI 4 a0))", 1));
    EXPECT_EQ(detail::FindUniqueInitPosForStoreInSeq(seq, /*store_pos=*/1, /*target_reg=*/4, mm),
              0);
  }
  {
    std::vector<Insn> multi_set;
    multi_set.push_back(
        MakeInsn("(parallel[ (set (reg:SI 4 a0) (div:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
                 "(set (reg:SI 5 a1) (mod:SI (reg:SI 8 t0) (reg:SI 9 t1))) ] )",
                 0));
    multi_set.push_back(MakeInsn("(set (mem:SI (reg:SI 19 s3)) (reg:SI 4 a0))", 1));
    EXPECT_EQ(
        detail::FindUniqueInitPosForStoreInSeq(multi_set, /*store_pos=*/1, /*target_reg=*/4, mm),
        -1);
  }
  {
    std::vector<Insn> rmw_seq;
    rmw_seq.push_back(
        MakeInsn("(parallel[ (set (reg:DI 4 a0) (plus:DI (reg:DI 4 a0) (reg:DI 2 v0))) "
                 "(clobber (reg:SI 2 v0)) ] )",
                 0));
    rmw_seq.push_back(MakeInsn("(set (mem:DI (reg:SI 19 s3)) (reg:DI 4 a0))", 1));
    EXPECT_EQ(
        detail::FindUniqueInitPosForStoreInSeq(rmw_seq, /*store_pos=*/1, /*target_reg=*/4, mm), -1);
  }
}

TEST(SchedPostReloadBoundsTest, RegEquivFrameLocalUneliminationUsesDollarFpSpelling) {
  // Mirrors `config/mips/mips.h:3146` (`DEBUG_REGISTER_NAMES[30] == "$fp"`):
  // `CollectSched2ObstructedMemRegEquivAdditions` un-eliminates frame-local
  // `$sp + off` `REG_EQUIV` addresses to `(reg:SI 30 $fp)` (positive), while
  // outgoing-arg slots below `starting_frame_offset` remain `$sp`-anchored
  // (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const MachineModel mm = MachineModel::FromProfile(o2_prof);
  auto run_case = [&](int64_t slot_off) {
    PostReloadStackBounds layout;
    layout.valid = true;
    layout.frame_size = 64;
    layout.starting_frame_offset = 16;
    layout.frame_pointer_needed = false;
    const std::string store_insn =
        absl::StrCat("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int ", slot_off,
                     "))) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    const std::vector<Insn> base_block = {
        MakeInsn("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))", 0),
        MakeInsn("(set (mem:SI (reg:SI 5 a1)) (reg:SI 6 a2))", 1),
        MakeInsn(store_insn, 2),
        MakeInsn("(set (reg/i:SI 2 v0) (const_int 0))", 3),
        MakeInsn("(use (reg/i:SI 2 v0))", 4),
    };
    const std::vector<Insn> cand_seq = {
        base_block[0], base_block[2], base_block[1], base_block[3], base_block[4],
    };
    const std::vector<int> cand_in_base = {0, 2, 1, 3, 4};
    RegFacts facts;
    return detail::CollectSched2ObstructedMemRegEquivAdditions(
        base_block, cand_seq, cand_in_base, /*prologue_end=*/0, /*epilogue_begin=*/5,
        /*live_at_end_s2=*/{2}, facts, mm, layout, /*excluded_prologue_body_indices=*/{});
  };

  const auto pos = run_case(/*slot_off=*/24);
  ASSERT_FALSE(pos.empty());
  const std::string pos_s = pos[0].note.datum.ToGccPrintRtlString();
  EXPECT_NE(pos_s.find("(reg:SI 30 $fp)"), std::string::npos) << pos_s;
  EXPECT_EQ(pos_s.find("(reg:SI 30 fp)"), std::string::npos) << pos_s;

  const auto neg = run_case(/*slot_off=*/8);
  ASSERT_FALSE(neg.empty());
  const std::string neg_s = neg[0].note.datum.ToGccPrintRtlString();
  EXPECT_NE(neg_s.find("(reg:SI 29 sp)"), std::string::npos) << neg_s;
  EXPECT_EQ(neg_s.find("$fp"), std::string::npos) << neg_s;
}

TEST(SchedPostReloadBoundsTest, HasInvertedPureReaderRegDeadInBodyPositiveAndNegative) {
  // Mirrors `sched.c:3532-3610`: `HasInvertedPureReaderRegDeadInBody` detects a
  // pure reader carrying `(REG_DEAD r)` before a later reader of `r` without an
  // intervening def of `r` (positive), while returning false when `r` is
  // redefined between them or when the first insn itself defines `r` (RMW).
  const CompilationProfile mips1_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const MachineModel mm = MachineModel::FromProfile(mips1_prof);

  // Positive: pure reader `v0 = s1 + 1 (REG_DEAD s1)` before `v1 = s1 + 4`.
  {
    std::vector<Insn> blk = {
        MakeInsn("(set (reg:SI 2 v0) (plus:SI (reg:SI 17 s1) (const_int 1))) "
                 "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))",
                 0),
        MakeInsn("(set (reg:SI 3 v1) (plus:SI (reg:SI 17 s1) (const_int 4)))", 1),
        MakeInsn("(use (reg/i:SI 2 v0))", 2),
    };
    EXPECT_TRUE(HasInvertedPureReaderRegDeadInBody(blk, 0, 3, mm));
  }

  // Negative 1: intervening write to `s1` starts a fresh live range.
  {
    std::vector<Insn> blk = {
        MakeInsn("(set (reg:SI 2 v0) (plus:SI (reg:SI 17 s1) (const_int 1))) "
                 "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))",
                 0),
        MakeInsn("(set (reg:SI 17 s1) (const_int 7))", 1),
        MakeInsn("(set (reg:SI 3 v1) (plus:SI (reg:SI 17 s1) (const_int 4)))", 2),
        MakeInsn("(use (reg/i:SI 2 v0))", 3),
    };
    EXPECT_FALSE(HasInvertedPureReaderRegDeadInBody(blk, 0, 4, mm));
  }

  // Negative 2: RMW insn `s1 = s1 + 1 (REG_DEAD s1)` defines `s1`, not a pure reader.
  {
    std::vector<Insn> blk = {
        MakeInsn("(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (const_int 1))) "
                 "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))",
                 0),
        MakeInsn("(set (reg:SI 3 v1) (plus:SI (reg:SI 17 s1) (const_int 4)))", 1),
        MakeInsn("(use (reg/i:SI 3 v1))", 2),
    };
    EXPECT_FALSE(HasInvertedPureReaderRegDeadInBody(blk, 0, 3, mm));
  }

  // Positive 2 (multi-word partial redef): `(REG_DEAD (reg:DI 16 s0))` covers
  // `{s0, s1}`; redefining only word 0 (`s0`) leaves word 1 (`s1`) active, so
  // a later read of `s1` is still detected as inverted.
  {
    std::vector<Insn> blk = {
        MakeInsn("(set (mem:DI (reg:SI 4 a0)) (reg:DI 16 s0)) "
                 "(expr_list:REG_DEAD (reg:DI 16 s0) (nil))",
                 0),
        MakeInsn("(set (reg:SI 16 s0) (const_int 7))", 1),
        MakeInsn("(set (reg:SI 3 v1) (plus:SI (reg:SI 17 s1) (const_int 4)))", 2),
        MakeInsn("(use (reg/i:SI 3 v1))", 3),
    };
    EXPECT_TRUE(HasInvertedPureReaderRegDeadInBody(blk, 0, 4, mm));
  }

  // Negative 3 (multi-word full redef): redefining both words `(reg:DI 16 s0)`
  // clears the entire `remaining_mask`, so a later read of `s1` is not inverted.
  {
    std::vector<Insn> blk = {
        MakeInsn("(set (mem:DI (reg:SI 4 a0)) (reg:DI 16 s0)) "
                 "(expr_list:REG_DEAD (reg:DI 16 s0) (nil))",
                 0),
        MakeInsn("(set (reg:DI 16 s0) (const_int 7))", 1),
        MakeInsn("(set (reg:SI 3 v1) (plus:SI (reg:SI 17 s1) (const_int 4)))", 2),
        MakeInsn("(use (reg/i:SI 3 v1))", 3),
    };
    EXPECT_FALSE(HasInvertedPureReaderRegDeadInBody(blk, 0, 4, mm));
  }
}

TEST(SchedPostReloadBoundsTest, DirectCallReturnSpillStoreReloadInheritedReadPositiveAndNegative) {
  // Mirrors `reload1.c:5276-5356, 5733-5751` (`choose_reload_regs` /
  // `emit_reload_insns` -> `find_equiv_reg`) + `config/mips/mips.h:1891-1911`
  // (`LIBCALL_VALUE` / `FUNCTION_VALUE_REGNO_P`):
  // 1. Positive: a `CALL_INSN` return-value (`$f0`) stored to stack slot
  //    `[sp+40]` with `(REG_DEAD (reg:DF 32 $f0))`, directly read by a later
  //    `div:DF` without `(REG_DEAD $f0)`, with `[sp+40]` read back later in
  //    the block, is recognized as reload-inherited (NOT an inverted `REG_DEAD`).
  // 2. Negative 1: when `[sp+40]` is NEVER read back (e.g., write-only
  //    outgoing call-arg store), the later `$f0` read IS flagged as inverted.
  // 3. Negative 2: when `$f0` is defined by a non-call ALU op instead of a
  //    `CALL_INSN`, the later `$f0` read IS flagged as inverted.
  // 4. Negative 3: when the preceding `CALL_INSN` returns a GPR (`v0`) instead
  //    of defining `$f0`, the later `$f0` read IS flagged as inverted.
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  const MachineModel mm = MachineModel::FromProfile(o2_mips1);

  enum class DefKind { kFpRetCall, kNonCallAlu, kGprRetCall };
  auto make_blk = [](DefKind kind, bool has_later_slot_load) {
    std::vector<Insn> blk;
    if (kind == DefKind::kFpRetCall) {
      blk.push_back(
          MakeInsn("(parallel[ (set (reg:DF 32 $f0) (call (mem:SI (symbol_ref:SI "
                   "(\"sqrt\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )",
                   0, Insn::Kind::kCall));
    } else if (kind == DefKind::kGprRetCall) {
      blk.push_back(
          MakeInsn("(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI "
                   "(\"helper_int\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )",
                   0, Insn::Kind::kCall));
    } else {
      blk.push_back(
          MakeInsn("(set (reg:DF 32 $f0) (plus:DF (reg:DF 52 $f20) (reg:DF 52 $f20)))", 0));
    }
    blk.push_back(
        MakeInsn("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:DF 32 $f0)) "
                 "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))",
                 1));
    blk.push_back(
        MakeInsn("(set (reg:DF 54 $f22) (div:DF (reg:DF 54 $f22) (reg:DF 32 $f0))) "
                 "(expr_list:REG_DEAD (reg:DF 54 $f22) (nil))",
                 2));
    if (has_later_slot_load) {
      blk.push_back(
          MakeInsn("(set (reg:DF 42 $f10) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 40))))", 3));
    }
    return blk;
  };

  {
    const std::vector<Insn> blk = make_blk(DefKind::kFpRetCall, /*has_later_slot_load=*/true);
    EXPECT_FALSE(HasInvertedPureReaderRegDeadInBody(blk, 0, static_cast<int>(blk.size()), mm));
  }
  {
    const std::vector<Insn> blk = make_blk(DefKind::kFpRetCall, /*has_later_slot_load=*/false);
    EXPECT_TRUE(HasInvertedPureReaderRegDeadInBody(blk, 0, static_cast<int>(blk.size()), mm));
  }
  {
    const std::vector<Insn> blk = make_blk(DefKind::kNonCallAlu, /*has_later_slot_load=*/true);
    EXPECT_TRUE(HasInvertedPureReaderRegDeadInBody(blk, 0, static_cast<int>(blk.size()), mm));
  }
  {
    const std::vector<Insn> blk = make_blk(DefKind::kGprRetCall, /*has_later_slot_load=*/true);
    EXPECT_TRUE(HasInvertedPureReaderRegDeadInBody(blk, 0, static_cast<int>(blk.size()), mm));
  }
}

}  // namespace
}  // namespace rom_nom_nom::lifter::sched_model
