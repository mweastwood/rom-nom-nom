#include "lifter/stack_frame_slot_classifier.h"

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gtest/gtest.h"

namespace rom_nom_nom::lifter {
namespace {

RtlPatternAndNotes MustParsePn(std::string_view sexpr) {
  auto parsed = ParsePatternAndNotes(sexpr);
  EXPECT_TRUE(parsed.ok()) << sexpr;
  return parsed.ok() ? *parsed : RtlPatternAndNotes{};
}

TEST(StackFrameSlotClassifierTest, SpillBucketAlignmentAndRegionClassification) {
  EXPECT_EQ(kMipsSpillSlotBucketBytes, 8);
  EXPECT_EQ(AlignDownToSpillBucket(16, 16), 16);
  EXPECT_EQ(AlignDownToSpillBucket(20, 16), 16);
  EXPECT_EQ(AlignDownToSpillBucket(24, 16), 24);
  EXPECT_EQ(AlignDownToSpillBucket(28, 16), 24);

  const absl::btree_map<int, StackSlotBound> cs_bounds = {
      {8, StackSlotBound{.offset = 24, .byte_size = 4}},
      {32, StackSlotBound{.offset = 32, .byte_size = 8}},
  };
  EXPECT_TRUE(VerifyMonotonicCallerSaveLayout(cs_bounds));

  EXPECT_EQ(ClassifyStackFrameOffset(0, 16, 32, cs_bounds), StackFrameSlotKind::kOutgoingArg);
  EXPECT_EQ(ClassifyStackFrameOffset(12, 16, 32, cs_bounds), StackFrameSlotKind::kOutgoingArg);
  EXPECT_EQ(ClassifyStackFrameOffset(16, 16, 32, cs_bounds), StackFrameSlotKind::kSpillOrLocal);
  EXPECT_EQ(ClassifyStackFrameOffset(24, 16, 32, cs_bounds), StackFrameSlotKind::kCallerSave);
  EXPECT_EQ(ClassifyStackFrameOffset(36, 16, 32, cs_bounds), StackFrameSlotKind::kCallerSave);
  EXPECT_EQ(ClassifyStackFrameOffset(48, 16, 32, cs_bounds), StackFrameSlotKind::kUnknown);
  EXPECT_EQ(ClassifyStackFrameOffset(-4, 16, 32, cs_bounds), StackFrameSlotKind::kUnknown);

  // Non-monotonic caller-save layout (higher regno at lower offset) fails.
  const absl::btree_map<int, StackSlotBound> bad_bounds = {
      {8, StackSlotBound{.offset = 32, .byte_size = 4}},
      {9, StackSlotBound{.offset = 24, .byte_size = 4}},
  };
  EXPECT_FALSE(VerifyMonotonicCallerSaveLayout(bad_bounds));
}

TEST(StackFrameSlotClassifierTest, DeterministicMultiWordAndOverlappingCallerSaveSpans) {
  // Block with multiple saves (GPR `$t0` at idx 0, 2-word DF `$f2/$f3` at idx 1,
  // GPR `$t1` at idx 2) saved across TWO consecutive calls, where the 2-word DF
  // save is restored word-by-word (`$f2` at 4, `$f3` at 5) after call 1 and the
  // GPR `$t0` save is restored after BOTH call 1 and call 2.
  const std::vector<std::vector<RtlPatternAndNotes>> blocks = {
      {
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 8 t0))"),
          MustParsePn("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DF 34 $f2))"),
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 9 t1))"),
          MustParsePn("(call (mem:QI (symbol_ref:SI (\"callee1\"))) (const_int 16))"),
          MustParsePn("(set (reg:SF 34 $f2) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 24))))"),
          MustParsePn("(set (reg:SF 35 $f3) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))))"),
          MustParsePn("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))"),
          MustParsePn("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))"),
          MustParsePn("(call (mem:QI (symbol_ref:SI (\"callee2\"))) (const_int 16))"),
          MustParsePn("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))"),
      },
  };

  const CallerSaveMatchOptions opts{
      .frame_pointer_needed = false,
      .frame_size_bytes = 32,
      .outgoing_args_size = 16,
      .gp64 = false,
      .fp64 = false,
      .opt_caller_saves_enabled = true,
  };

  const CallerSaveCfgClassification cls = ClassifyCallerSavePairsAcrossCfg(blocks, opts);
  ASSERT_EQ(cls.block_matches.size(), 1u);
  ASSERT_EQ(cls.block_matches[0].size(), 3u);

  // Strictly ascending `save_idx` order: 0 (`$t0`), 1 (`$f2/$f3`), 2 (`$t1`).
  EXPECT_EQ(cls.block_matches[0][0].save_idx, 0u);
  EXPECT_EQ(cls.block_matches[0][0].save_span, 1);
  ASSERT_EQ(cls.block_matches[0][0].restores.size(), 2u);
  EXPECT_EQ(cls.block_matches[0][0].restores[0].restore_idx, 6u);
  EXPECT_EQ(cls.block_matches[0][0].restores[1].restore_idx, 9u);

  EXPECT_EQ(cls.block_matches[0][1].save_idx, 1u);
  EXPECT_EQ(cls.block_matches[0][1].save_span, 2);
  ASSERT_EQ(cls.block_matches[0][1].restores.size(), 2u);
  EXPECT_EQ(cls.block_matches[0][1].restores[0].restore_idx, 4u);
  EXPECT_EQ(cls.block_matches[0][1].restores[1].restore_idx, 5u);

  EXPECT_EQ(cls.block_matches[0][2].save_idx, 2u);
  EXPECT_EQ(cls.block_matches[0][2].save_span, 1);
  ASSERT_EQ(cls.block_matches[0][2].restores.size(), 1u);
  EXPECT_EQ(cls.block_matches[0][2].restores[0].restore_idx, 7u);

  EXPECT_EQ(cls.save_span[0], std::vector<int>({1, 2, 1, 0, 0, 0, 0, 0, 0, 0}));
  EXPECT_EQ(cls.restore_span[0], std::vector<int>({0, 0, 0, 0, 1, 1, 1, 1, 0, 1}));
  EXPECT_EQ(cls.aligned_caller_save_base, 16);

  // Monotonic hard-register bounds: `$8 @ 16`, `$9 @ 20`, `$34 @ 24`, `$35 @ 28`.
  ASSERT_EQ(cls.hr_slot_bounds.size(), 4u);
  EXPECT_EQ(cls.hr_slot_bounds.at(8), (StackSlotBound{.offset = 16, .byte_size = 4}));
  EXPECT_EQ(cls.hr_slot_bounds.at(9), (StackSlotBound{.offset = 20, .byte_size = 4}));
  EXPECT_EQ(cls.hr_slot_bounds.at(34), (StackSlotBound{.offset = 24, .byte_size = 4}));
  EXPECT_EQ(cls.hr_slot_bounds.at(35), (StackSlotBound{.offset = 28, .byte_size = 4}));

  // Repeated invocations produce bit-identical ordering and spans.
  for (int iter = 0; iter < 5; ++iter) {
    const CallerSaveCfgClassification again = ClassifyCallerSavePairsAcrossCfg(blocks, opts);
    EXPECT_EQ(again.hr_slot_bounds, cls.hr_slot_bounds);
    EXPECT_EQ(again.save_span, cls.save_span);
    EXPECT_EQ(again.restore_span, cls.restore_span);
    ASSERT_EQ(again.block_matches[0].size(), 3u);
    EXPECT_EQ(again.block_matches[0][0].save_idx, 0u);
    EXPECT_EQ(again.block_matches[0][1].save_idx, 1u);
    EXPECT_EQ(again.block_matches[0][2].save_idx, 2u);
  }
}

TEST(StackFrameSlotClassifierTest, RejectsConflictingInvalidatedAndDisabledCases) {
  const CallerSaveMatchOptions opts{
      .frame_pointer_needed = false,
      .frame_size_bytes = 32,
      .outgoing_args_size = 16,
      .gp64 = false,
      .fp64 = false,
      .opt_caller_saves_enabled = true,
  };

  // Negative 1: `$t0`'s stack slot is touched by an unrelated non-caller-save
  // load in another block, so `$t0` is pruned while `$t1` remains matched.
  const std::vector<std::vector<RtlPatternAndNotes>> partial_conflict = {
      {
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 8 t0))"),
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 9 t1))"),
          MustParsePn("(call (mem:QI (symbol_ref:SI (\"foo\"))) (const_int 16))"),
          MustParsePn("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))"),
          MustParsePn("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))"),
      },
      {
          MustParsePn("(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))"),
      },
  };
  const CallerSaveCfgClassification filtered =
      ClassifyCallerSavePairsAcrossCfg(partial_conflict, opts);
  EXPECT_EQ(filtered.save_span[0], std::vector<int>({0, 1, 0, 0, 0}));
  EXPECT_EQ(filtered.restore_span[0], std::vector<int>({0, 0, 0, 0, 1}));
  EXPECT_FALSE(filtered.hr_slot_bounds.contains(8));
  EXPECT_TRUE(filtered.hr_slot_bounds.contains(9));

  // Negative 2: intervening write to `$t0` before the call invalidates the pending save.
  const std::vector<std::vector<RtlPatternAndNotes>> overwritten_before_call = {
      {
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 8 t0))"),
          MustParsePn("(set (reg:SI 8 t0) (const_int 99))"),
          MustParsePn("(call (mem:QI (symbol_ref:SI (\"foo\"))) (const_int 16))"),
          MustParsePn("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))"),
      },
  };
  const CallerSaveCfgClassification invalidated =
      ClassifyCallerSavePairsAcrossCfg(overwritten_before_call, opts);
  EXPECT_TRUE(invalidated.hr_slot_bounds.empty());
  EXPECT_EQ(invalidated.save_span[0], std::vector<int>({0, 0, 0, 0}));

  // Negative 3: non-monotonic layout (`$t0` at offset 24, `$t1` at offset 16) is rejected.
  const std::vector<std::vector<RtlPatternAndNotes>> non_monotonic = {
      {
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 8 t0))"),
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 9 t1))"),
          MustParsePn("(call (mem:QI (symbol_ref:SI (\"foo\"))) (const_int 16))"),
          MustParsePn("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))"),
          MustParsePn("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))"),
      },
  };
  const CallerSaveCfgClassification rejected_mono =
      ClassifyCallerSavePairsAcrossCfg(non_monotonic, opts);
  EXPECT_TRUE(rejected_mono.hr_slot_bounds.empty());

  // Negative 4: caller-saves disabled returns empty.
  CallerSaveMatchOptions disabled_opts = opts;
  disabled_opts.opt_caller_saves_enabled = false;
  const CallerSaveCfgClassification disabled =
      ClassifyCallerSavePairsAcrossCfg(partial_conflict, disabled_opts);
  EXPECT_TRUE(disabled.hr_slot_bounds.empty());
}

TEST(StackFrameSlotClassifierTest, PreAlterRegPseudoAndFlaggedHardWebAndMipsOverlapHelpers) {
  // Verify `ExtractMipsStackSlotOffset` (`$fp`-only when `frame_pointer_needed`,
  // `$sp` or `$fp` when `!frame_pointer_needed`) and `ExprOverlapsMipsStackInterval`.
  const RtlExpr sp_24 =
      MustParsePn("(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))")
          .pattern.SetSrc()
          .MemAddr();
  const RtlExpr fp_24 =
      MustParsePn("(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 30 fp) (const_int 24))))")
          .pattern.SetSrc()
          .MemAddr();
  EXPECT_EQ(ExtractMipsStackSlotOffset(sp_24, /*frame_pointer_needed=*/false, 16), 24);
  EXPECT_EQ(ExtractMipsStackSlotOffset(fp_24, /*frame_pointer_needed=*/false, 16), 24);
  EXPECT_EQ(ExtractMipsStackSlotOffset(sp_24, /*frame_pointer_needed=*/true, 16), std::nullopt);
  EXPECT_EQ(ExtractMipsStackSlotOffset(fp_24, /*frame_pointer_needed=*/true, 16), 24);
  EXPECT_EQ(ExtractMipsStackSlotOffset(sp_24, /*frame_pointer_needed=*/false, 32), std::nullopt);

  const RtlExpr indexed_addr =
      MustParsePn(
          "(set (reg:SI 2 v0) (plus:SI (plus:SI (reg:SI 29 sp) (reg:SI 4 a0)) (const_int 20)))")
          .pattern;
  EXPECT_TRUE(ExprOverlapsMipsStackInterval(indexed_addr, /*frame_pointer_needed=*/false,
                                            /*elim_to_reg=*/29, 16, 24));
  EXPECT_FALSE(ExprOverlapsMipsStackInterval(indexed_addr, /*frame_pointer_needed=*/false,
                                             /*elim_to_reg=*/29, 24, 32));

  // Pre-`alter_reg` mode (`reg_renumber != nullptr`): matches pseudo save with
  // optional `REG_DEAD` + pseudo restore, AND flagged hard-web lift (`reg/v`)
  // across a call.
  const std::vector<std::vector<RtlPatternAndNotes>> pre_alter_blocks = {
      {
          MustParsePn("(set (reg/v:SI 9 t1) (plus:SI (reg:SI 4 a0) (const_int 3)))"),
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 72)) "
                      "(expr_list:REG_DEAD (reg:SI 72) (nil))"),
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 9 t1)) "
                      "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))"),
          MustParsePn("(call (mem:QI (symbol_ref:SI (\"callee\"))) (const_int 16))"),
          MustParsePn("(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))"),
          MustParsePn("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))"),
          MustParsePn("(set (reg:SI 2 v0) (plus:SI (reg:SI 73) (reg/v:SI 9 t1))) "
                      "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))"),
      },
  };
  const absl::btree_map<int, int> reg_renumber = {{72, 8}, {73, 8}};
  const absl::btree_set<int> cross_call_hrs;
  const CallerSaveMatchOptions pre_opts{
      .frame_pointer_needed = false,
      .frame_size_bytes = 32,
      .outgoing_args_size = 16,
      .gp64 = false,
      .fp64 = false,
      .opt_caller_saves_enabled = true,
      .reg_renumber = &reg_renumber,
      .rtl_cross_call_hrs = &cross_call_hrs,
      .allow_uneliminated_fp_slots = true,
  };
  const CallerSaveCfgClassification cls =
      ClassifyCallerSavePairsAcrossCfg(pre_alter_blocks, pre_opts);
  EXPECT_FALSE(cls.had_bound_conflict);
  ASSERT_EQ(cls.block_matches.size(), 1u);
  ASSERT_EQ(cls.block_matches[0].size(), 2u);
  EXPECT_EQ(cls.block_matches[0][0].save_idx, 1u);
  EXPECT_EQ(cls.block_matches[0][0].save_regno, 72);
  ASSERT_EQ(cls.block_matches[0][0].restores.size(), 1u);
  EXPECT_EQ(cls.block_matches[0][0].restores[0].restore_regno, 73);
  EXPECT_FALSE(cls.block_matches[0][0].restores[0].lift_both_hard_webs);

  EXPECT_EQ(cls.block_matches[0][1].save_idx, 2u);
  EXPECT_EQ(cls.block_matches[0][1].save_regno, 9);
  ASSERT_EQ(cls.block_matches[0][1].restores.size(), 1u);
  EXPECT_EQ(cls.block_matches[0][1].restores[0].restore_regno, 9);
  EXPECT_TRUE(cls.block_matches[0][1].restores[0].lift_both_hard_webs);

  // Negative: conflicting bounds for the same hard reg across two blocks sets
  // `had_bound_conflict == true` and returns empty matches.
  const std::vector<std::vector<RtlPatternAndNotes>> conflict_blocks = {
      {
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 72))"),
          MustParsePn("(call (mem:QI (symbol_ref:SI (\"callee\"))) (const_int 16))"),
          MustParsePn("(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))"),
      },
      {
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 72))"),
          MustParsePn("(call (mem:QI (symbol_ref:SI (\"callee\"))) (const_int 16))"),
          MustParsePn("(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))"),
      },
  };
  const CallerSaveCfgClassification conflicted =
      ClassifyCallerSavePairsAcrossCfg(conflict_blocks, pre_opts);
  EXPECT_TRUE(conflicted.had_bound_conflict);
  EXPECT_TRUE(conflicted.hr_slot_bounds.empty());
}

TEST(StackFrameSlotClassifierTest, PostReloadFrameSlotsPartitionsZonesAndRejectsInvalidBuckets) {
  // Positive: O32 frame (`$sp -= 88`) with exhausted callee-saved GPRs (`$s0..$s7`, `$30`)
  // and FPRs (`$f20..$f30`), Zone-1 big-endian SI spill at `sp+20` (`bk=16, sz=4`),
  // Zone-2 caller-saves (`$t0` @ `sp+24`, `$t1` @ `sp+28`) bracketing a call,
  // Zone-3 big-endian SI spill at `sp+36` (`bk=32, sz=4`) and DF spill at `sp+40`,
  // and block-0 prologue saves starting at `sp+48`.
  RtlControlFlowGraph cfg;
  cfg.sideband.outgoing_args_size = 16;
  cfg.sideband.frame_size_bytes = 32;
  cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
  cfg.sideband.saved_fpr_regnos = {52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};

  const std::vector<std::vector<RtlPatternAndNotes>> blocks = {
      {
          MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))"),
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))"),
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 31 ra))"),
          // Zone-1 SI spill store & load at `sp+20` (`16 + (8 - 4)`).
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 2 v0))"),
          // Zone-2 caller-saves (`$t0 @ 24`, `$t1 @ 28`) across call.
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 8 t0))"),
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 9 t1))"),
          // Zone-3 SI spill store at `sp+36` and DF spill store at `sp+40`.
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 3 v1))"),
          MustParsePn("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:DF 32 $f0))"),
          MustParsePn("(call (mem:QI (symbol_ref:SI (\"callee\"))) (const_int 16))"),
          MustParsePn("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))"),
          MustParsePn("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))"),
          MustParsePn("(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))"),
          MustParsePn("(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))"),
          MustParsePn("(set (reg:DF 34 $f2) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 40))))"),
      },
  };

  const PostReloadFrameSlotClassification cls =
      ClassifyPostReloadFrameSlots(cfg, blocks, /*gp64=*/false, /*fp64=*/false);
  EXPECT_EQ(cls.min_prologue_save_off, 48);
  EXPECT_EQ(cls.caller_save_offsets, absl::btree_set<int64_t>({24, 28}));
  EXPECT_EQ(cls.proven_reload_spill_offsets, absl::btree_set<int64_t>({20, 36, 40}));
  EXPECT_EQ(cls.caller_save_classification.hr_slot_bounds.size(), 2u);

  // Positive 2: Exhausted-bank big-endian `align == -1` spill slot (`sp+20`) that
  // happens to reuse the same temporary reg (`$v0`) across a call is still classified
  // as a Zone-1 spill slot (not caller-save) when `$v0` was neither read before the
  // store nor live-in (`function.c:682-704`, `reload1.c:663`).
  std::vector<std::vector<RtlPatternAndNotes>> same_reg_spill = blocks;
  same_reg_spill[0][11] =
      MustParsePn("(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
  const PostReloadFrameSlotClassification disambiguated =
      ClassifyPostReloadFrameSlots(cfg, same_reg_spill, /*gp64=*/false, /*fp64=*/false);
  EXPECT_EQ(disambiguated.caller_save_offsets, absl::btree_set<int64_t>({24, 28}));
  EXPECT_EQ(disambiguated.proven_reload_spill_offsets, absl::btree_set<int64_t>({20, 36, 40}));

  // Negative 1: When callee-saved GPRs and FPRs are NOT exhausted, Zone-1/Zone-3
  // slots are NOT proven reload spill slots while Zone-2 caller-saves still match.
  RtlControlFlowGraph non_exhausted_cfg = cfg;
  non_exhausted_cfg.sideband.saved_gpr_regnos = {16, 31};
  non_exhausted_cfg.sideband.saved_fpr_regnos = {};
  const PostReloadFrameSlotClassification non_exhausted =
      ClassifyPostReloadFrameSlots(non_exhausted_cfg, blocks, /*gp64=*/false, /*fp64=*/false);
  EXPECT_EQ(non_exhausted.caller_save_offsets, absl::btree_set<int64_t>({24, 28}));
  EXPECT_TRUE(non_exhausted.proven_reload_spill_offsets.empty());

  // Negative 2: Address-escaped stack slot (`(plus sp 20)` outside `MEM`) invalidates
  // the Zone-1 bucket `[16, 24)` while leaving Zone-2 and Zone-3 intact.
  std::vector<std::vector<RtlPatternAndNotes>> escaped_blocks = blocks;
  escaped_blocks[0].push_back(
      MustParsePn("(set (reg:SI 4 a0) (plus:SI (reg:SI 29 sp) (const_int 20)))"));
  const PostReloadFrameSlotClassification escaped =
      ClassifyPostReloadFrameSlots(cfg, escaped_blocks, /*gp64=*/false, /*fp64=*/false);
  EXPECT_EQ(escaped.caller_save_offsets, absl::btree_set<int64_t>({24, 28}));
  EXPECT_EQ(escaped.proven_reload_spill_offsets, absl::btree_set<int64_t>({36, 40}));

  // Negative 3: Non-monotonic caller-save layout (`$t1 @ 24`, `$t0 @ 28`) rejects caller-saves.
  std::vector<std::vector<RtlPatternAndNotes>> non_mono_blocks = blocks;
  non_mono_blocks[0][4] =
      MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 9 t1))");
  non_mono_blocks[0][5] =
      MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 8 t0))");
  non_mono_blocks[0][9] =
      MustParsePn("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
  non_mono_blocks[0][10] =
      MustParsePn("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
  const PostReloadFrameSlotClassification non_mono =
      ClassifyPostReloadFrameSlots(cfg, non_mono_blocks, /*gp64=*/false, /*fp64=*/false);
  EXPECT_TRUE(non_mono.caller_save_offsets.empty());
}

TEST(StackFrameSlotClassifierTest, MipsOutgoingArgsAlignmentAndFrameSplit) {
  // Mirrors `config/mips/mips.h:1820-1828, 2061` and `config/mips/mips.c:4464-4475`.
  EXPECT_EQ(AlignMipsStackBytes(0), 0);
  EXPECT_EQ(AlignMipsStackBytes(16), 16);
  EXPECT_EQ(AlignMipsStackBytes(20), 24);
  EXPECT_EQ(AlignMipsStackBytes(24), 24);

  // 32-bit O32 (`gp64=false`): minimum 16 bytes, rounded up to 8-byte boundary,
  // clamped to `non_reg_size` when `non_reg_size >= 16`.
  EXPECT_EQ(ComputeMipsOutgoingArgsBytes(0, /*gp64=*/false, /*non_reg_size=*/32), 16);
  EXPECT_EQ(ComputeMipsOutgoingArgsBytes(20, /*gp64=*/false, /*non_reg_size=*/32), 24);
  EXPECT_EQ(ComputeMipsOutgoingArgsBytes(40, /*gp64=*/false, /*non_reg_size=*/32), 32);
  EXPECT_EQ(ComputeMipsOutgoingArgsBytes(20, /*gp64=*/false, /*non_reg_size=*/0), 24);

  // 64-bit (`gp64=true`): minimum 32 bytes.
  EXPECT_EQ(ComputeMipsOutgoingArgsBytes(16, /*gp64=*/true, /*non_reg_size=*/48), 32);
  EXPECT_EQ(ComputeMipsOutgoingArgsBytes(36, /*gp64=*/true, /*non_reg_size=*/48), 40);

  // Combined `non_reg_size` split preserves `outgoing + frame == non_reg_size`.
  int outgoing = 0;
  int frame = 0;
  SplitMipsNonRegFrameSize(/*non_reg_size=*/40, /*observed_arg_end=*/20, /*gp64=*/false, &outgoing,
                           &frame);
  EXPECT_EQ(outgoing, 24);
  EXPECT_EQ(frame, 16);

  // Small `non_reg_size < 16` clamps outgoing args cleanly without negative frame size.
  SplitMipsNonRegFrameSize(/*non_reg_size=*/8, /*observed_arg_end=*/16, /*gp64=*/false, &outgoing,
                           &frame);
  EXPECT_EQ(outgoing, 8);
  EXPECT_EQ(frame, 0);
}

TEST(StackFrameSlotClassifierTest, CallFusageCallerSavedArgMasksAndProvenGprSpills) {
  // 1. Caller-saved arg register `$4` (`a0`) saved at `[sp+16]` before call and
  //    restored after call is flagged in the call's mask; disabled flag returns 0.
  const std::vector<std::vector<RtlPatternAndNotes>> cs_blocks = {{
      MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 4 a0))"),
      MustParsePn("(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
                  "(clobber (reg:SI 31 ra)) ] )"),
      MustParsePn("(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))"),
  }};
  const auto enabled_masks = ComputeCallerSavedArgMasksForCallFusage(
      cs_blocks, /*caller_saves_enabled=*/true, /*gp64=*/false, /*fp64=*/false);
  ASSERT_EQ(enabled_masks.size(), 1u);
  ASSERT_EQ(enabled_masks[0].size(), 3u);
  EXPECT_EQ(enabled_masks[0][1], uint64_t{1} << 4);
  const auto disabled_masks = ComputeCallerSavedArgMasksForCallFusage(
      cs_blocks, /*caller_saves_enabled=*/false, /*gp64=*/false, /*fp64=*/false);
  EXPECT_EQ(disabled_masks[0][1], 0u);

  // 2. Proven GPR spill slot at `[sp+20]` (big-endian `bk=16, bk+4=20`, written
  //    by `$4` and loaded into `$5` when all callee-saved GPRs `16..23, 30` are
  //    saved) is returned, while `mem/s` (`in_struct`) or non-exhausted callee
  //    saves are rejected.
  RtlControlFlowGraph cfg;
  cfg.sideband.outgoing_args_size = 16;
  cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
  const std::vector<std::vector<RtlPatternAndNotes>> spill_blocks = {{
      MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0))"),
      MustParsePn("(set (reg:SI 5 a1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))"),
  }};
  EXPECT_EQ(CollectProvenGprSpillOffsetsForCallFusage(cfg, spill_blocks, /*gp64=*/false,
                                                      /*effective_sp_local_limit=*/32, {}),
            absl::btree_set<int64_t>({20}));

  RtlControlFlowGraph non_exhausted_cfg = cfg;
  non_exhausted_cfg.sideband.saved_gpr_regnos = {16, 17, 31};
  EXPECT_TRUE(CollectProvenGprSpillOffsetsForCallFusage(non_exhausted_cfg, spill_blocks,
                                                        /*gp64=*/false,
                                                        /*effective_sp_local_limit=*/32, {})
                  .empty());
}

TEST(StackFrameSlotClassifierTest,
     ClassifyPostReloadFrameSlotsExposesPrologueAndReadBackOffsetsAndNonSpillPredicate) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.sideband.frame_size_bytes = 40;
  cfg.sideband.saved_gpr_regnos = {31};
  const std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks = {{
      MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -40)))"),
      MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 31 ra))"),
      MustParsePn("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SF 40 $f8))"),
      MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 8 t0))"),
      MustParsePn("(set (reg:SF 38 $f6) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))))"),
  }};

  const PostReloadFrameSlotClassification slots =
      ClassifyPostReloadFrameSlots(cfg, parsed_blocks, /*gp64=*/false, /*fp64=*/false);
  EXPECT_EQ(slots.prologue_save_offsets, absl::btree_set<int64_t>({36}));
  EXPECT_EQ(slots.read_back_sp_offsets, absl::btree_set<int64_t>({20}));

  // Prologue save store is NOT a non-spill store.
  EXPECT_FALSE(IsNonPrologueNonSpillSpStore(parsed_blocks[0][1].pattern, slots));
  // Aligned read-back spill store (`20 % 8 == 8 - 4`) is NOT a non-spill store.
  EXPECT_FALSE(IsNonPrologueNonSpillSpStore(parsed_blocks[0][2].pattern, slots));
  // Never-read local `$sp + 4` store IS a non-spill store.
  EXPECT_TRUE(IsNonPrologueNonSpillSpStore(parsed_blocks[0][3].pattern, slots));
  // Flagged `mem/s` store at a read-back offset IS a non-spill store.
  EXPECT_TRUE(IsNonPrologueNonSpillSpStore(
      MustParsePn("(set (mem/s:SF (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SF 40 $f8))")
          .pattern,
      slots));
  // Non-stack store returns false.
  EXPECT_FALSE(IsNonPrologueNonSpillSpStore(
      MustParsePn("(set (mem:SI (reg:SI 4 a0)) (reg:SI 8 t0))").pattern, slots));
}

}  // namespace
}  // namespace rom_nom_nom::lifter
