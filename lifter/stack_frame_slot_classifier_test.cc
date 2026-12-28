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

TEST(StackFrameSlotClassifierTest,
     LargeFrameOriPrologueAndCalleeSavedAndReturnsTwiceHelpersPositiveAndNegative) {
  // 1. Large-frame `ori $12,$0,36064` + `subu $sp,$sp,$12` + `addu $13,$12,$sp`
  //    + `$t5`-based FPR prologue saves (`config/mips/mips.c:4746-4765`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_size_bytes = 36048;
    cfg.sideband.saved_fpr_regnos = {60, 62};
    const std::vector<std::vector<RtlPatternAndNotes>> parsed_blocks = {{
        MustParsePn("(set (reg:SI 12 t4) (ior:SI (reg:SI 0 $0) (const_int 36064)))"),
        MustParsePn("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (reg:SI 12 t4)))"),
        MustParsePn("(set (reg:SI 13 t5) (plus:SI (reg:SI 12 t4) (reg:SI 29 sp)))"),
        MustParsePn("(set (mem:DF (plus:SI (reg:SI 13 t5) (const_int -8))) (reg:DF 62 $f30))"),
        MustParsePn("(set (mem:DF (plus:SI (reg:SI 13 t5) (const_int -16))) (reg:DF 60 $f28))"),
        MustParsePn("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 0))) (reg:DF 32 $f0))"),
    }};
    const PostReloadFrameSlotClassification slots =
        ClassifyPostReloadFrameSlots(cfg, parsed_blocks, /*gp64=*/false, /*fp64=*/false);
    EXPECT_TRUE(slots.found_sp_dec);
    EXPECT_EQ(slots.sp_dec_idx, 1u);
    EXPECT_EQ(slots.prologue_save_offsets, absl::btree_set<int64_t>({36048, 36056}));
    EXPECT_EQ(slots.min_prologue_save_off, 36048);

    // Negative: overwriting `$13` before `s.d` invalidates `$t5` prologue save tracking.
    std::vector<std::vector<RtlPatternAndNotes>> clobbered_t5 = parsed_blocks;
    clobbered_t5[0][2] = MustParsePn("(set (reg:SI 13 t5) (reg:SI 4 a0))");
    const PostReloadFrameSlotClassification bad_slots =
        ClassifyPostReloadFrameSlots(cfg, clobbered_t5, /*gp64=*/false, /*fp64=*/false);
    EXPECT_TRUE(bad_slots.prologue_save_offsets.empty());
  }

  // 2. `HasUnusedMipsCalleeSavedRegForMode` (`global.c:917-988`, `mips.h:1273`):
  //    positive & negative across `SImode`, `!gp64` `DImode`, and `!fp64` `DFmode`.
  {
    const uint64_t gpr_16_to_22 = 0x007f0000ULL;
    const uint64_t gpr_16_to_23 = 0x00ff0000ULL;
    EXPECT_TRUE(
        HasUnusedMipsCalleeSavedRegForMode(RtlMachineMode::kSi, false, false, gpr_16_to_22));
    EXPECT_FALSE(
        HasUnusedMipsCalleeSavedRegForMode(RtlMachineMode::kSi, false, false, gpr_16_to_23));

    // `!gp64` `DImode` requires an even-aligned consecutive pair `(r, r+1)`.
    const uint64_t even_gprs_16_18_20 = (1ULL << 16) | (1ULL << 18) | (1ULL << 20);
    const uint64_t even_gprs_all = even_gprs_16_18_20 | (1ULL << 22);
    EXPECT_TRUE(
        HasUnusedMipsCalleeSavedRegForMode(RtlMachineMode::kDi, false, false, even_gprs_16_18_20));
    EXPECT_FALSE(
        HasUnusedMipsCalleeSavedRegForMode(RtlMachineMode::kDi, false, false, even_gprs_all));

    // `!fp64` `DFmode` requires an even-aligned consecutive FP pair in `52..63`.
    const uint64_t fpr_52_to_61 = 0x3ffULL << 52;
    const uint64_t fpr_52_to_63 = 0xfffULL << 52;
    EXPECT_TRUE(
        HasUnusedMipsCalleeSavedRegForMode(RtlMachineMode::kDf, false, false, fpr_52_to_61));
    EXPECT_FALSE(
        HasUnusedMipsCalleeSavedRegForMode(RtlMachineMode::kDf, false, false, fpr_52_to_63));
  }

  // 3. `IsMipsReturnsTwiceCallPattern` (`calls.c:855-888`):
  {
    auto call_expr = [](const char* sym) {
      return MustParsePn(std::string("(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI "
                                     "(\"") +
                         sym + "\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )")
          .pattern;
    };
    EXPECT_TRUE(IsMipsReturnsTwiceCallPattern(call_expr("setjmp")));
    EXPECT_TRUE(IsMipsReturnsTwiceCallPattern(call_expr("_setjmp")));
    EXPECT_TRUE(IsMipsReturnsTwiceCallPattern(call_expr("__xsetjmp")));
    EXPECT_TRUE(IsMipsReturnsTwiceCallPattern(call_expr("sigsetjmp")));
    EXPECT_TRUE(IsMipsReturnsTwiceCallPattern(call_expr("vfork")));
    EXPECT_FALSE(IsMipsReturnsTwiceCallPattern(call_expr("longjmp")));
    EXPECT_FALSE(IsMipsReturnsTwiceCallPattern(call_expr("printf")));
    EXPECT_FALSE(IsMipsReturnsTwiceCallPattern(call_expr("setjmp_over_15_chars")));
    EXPECT_FALSE(
        IsMipsReturnsTwiceCallPattern(MustParsePn("(set (reg:SI 2 v0) (const_int 1))").pattern));
  }
}

TEST(StackFrameSlotClassifierTest, NarrowedBigEndianSubregSpillBucketPositiveAndNegative) {
  // Mirrors `reload1.c:2928-2970` (`eliminate_regs` `case SUBREG`): a narrowed
  // big-endian `QImode` access (`sp+23`) inside a proven 4-byte `SImode` spill
  // bucket (`sp+20`) preserves only the wide offset (`20`) in
  // `proven_reload_spill_offsets` (positive), while a misaligned sub-offset
  // (`sp+21`) invalidates the bucket (negative).
  RtlControlFlowGraph cfg;
  cfg.sideband.outgoing_args_size = 16;
  cfg.sideband.frame_size_bytes = 24;
  cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};

  auto run_with_sub_off = [&](int sub_off) {
    const std::vector<std::vector<RtlPatternAndNotes>> blocks = {
        {
            MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -80)))"),
            MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 16 s0))"),
            MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 31 ra))"),
            MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 13 t5))"),
            MustParsePn("(set (reg:QI 14 t6) (mem:QI (plus:SI (reg:SI 29 sp) (const_int " +
                        std::to_string(sub_off) + "))))"),
            MustParsePn("(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))"),
        },
    };
    return ClassifyPostReloadFrameSlots(cfg, blocks, /*gp64=*/false, /*fp64=*/false);
  };

  const PostReloadFrameSlotClassification pos = run_with_sub_off(/*sub_off=*/23);
  EXPECT_TRUE(pos.proven_reload_spill_offsets.contains(20));
  EXPECT_FALSE(pos.proven_reload_spill_offsets.contains(23));

  const PostReloadFrameSlotClassification neg = run_with_sub_off(/*sub_off=*/21);
  EXPECT_FALSE(neg.proven_reload_spill_offsets.contains(20));
  EXPECT_FALSE(neg.proven_reload_spill_offsets.contains(21));
}

TEST(StackFrameSlotClassifierTest, BigEndianReloadSubregOffsetHelpersPositiveAndNegative) {
  // Mirrors `reload1.c:2352-2358, 2959-2969`: verify direct big-endian subreg
  // offset validation and wide-slot resolution across 32-bit (`!gp64`) and
  // 64-bit (`gp64`) targets.
  EXPECT_TRUE(IsValidBigEndianReloadSubregOffset(/*wide_off=*/20, /*wide_sz=*/4, /*sub_off=*/23,
                                                 /*sub_sz=*/1, /*gp64=*/false));
  EXPECT_TRUE(IsValidBigEndianReloadSubregOffset(/*wide_off=*/20, /*wide_sz=*/4, /*sub_off=*/22,
                                                 /*sub_sz=*/2, /*gp64=*/false));
  EXPECT_TRUE(IsValidBigEndianReloadSubregOffset(/*wide_off=*/16, /*wide_sz=*/8, /*sub_off=*/20,
                                                 /*sub_sz=*/4, /*gp64=*/false));
  EXPECT_TRUE(IsValidBigEndianReloadSubregOffset(/*wide_off=*/16, /*wide_sz=*/8, /*sub_off=*/23,
                                                 /*sub_sz=*/1, /*gp64=*/true));
  // Negative: misaligned big-endian byte offsets, equal/wider size, or out-of-range.
  EXPECT_FALSE(IsValidBigEndianReloadSubregOffset(20, 4, 21, 1, false));
  EXPECT_FALSE(IsValidBigEndianReloadSubregOffset(20, 4, 20, 2, false));
  EXPECT_FALSE(IsValidBigEndianReloadSubregOffset(20, 4, 20, 4, false));
  EXPECT_FALSE(IsValidBigEndianReloadSubregOffset(20, 4, 24, 1, false));

  const absl::btree_set<int64_t> proven = {20, 32};
  EXPECT_EQ(ResolveProvenBigEndianSpillOffset(20, 4, proven, /*gp64=*/false), 20);
  EXPECT_EQ(ResolveProvenBigEndianSpillOffset(23, 1, proven, /*gp64=*/false), 20);
  EXPECT_EQ(ResolveProvenBigEndianSpillOffset(39, 1, proven, /*gp64=*/true), 32);
  EXPECT_EQ(ResolveProvenBigEndianSpillOffset(21, 1, proven, /*gp64=*/false), std::nullopt);
  EXPECT_EQ(ResolveProvenBigEndianSpillOffset(31, 1, proven, /*gp64=*/false), std::nullopt);
}

TEST(StackFrameSlotClassifierTest,
     SubregLoadSpillBucketPreservesTopDownClassificationPositiveAndNegative) {
  // Mirrors `optabs.c:2429-2526` + `reload1.c:1980-1988`: a full-slot load
  // `(set (subreg:SI (reg:DI 6 a2) 1) (mem:SI (+ sp 28)))` preserves bucket 24
  // (`sp+28`) and lets top-down classification continue to lower bucket 16
  // (`sp+20`) without claiming caller-save (positive), whereas a mismatched-mode
  // `subreg:HI` destination invalidates bucket 24 and halts top-down scan
  // (negative).
  RtlControlFlowGraph cfg;
  cfg.sideband.outgoing_args_size = 16;
  cfg.sideband.frame_size_bytes = 32;
  cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};

  auto run_case = [&](const std::string& subreg_load_insn) {
    const std::vector<std::vector<RtlPatternAndNotes>> blocks = {
        {
            MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -80)))"),
            MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 16 s0))"),
            MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 31 ra))"),
            MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 9 t1))"),
            MustParsePn(subreg_load_insn),
            MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 10 t2))"),
            MustParsePn("(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))"),
        },
    };
    return ClassifyPostReloadFrameSlots(cfg, blocks, /*gp64=*/false, /*fp64=*/false);
  };

  const PostReloadFrameSlotClassification pos = run_case(
      "(set (subreg:SI (reg:DI 6 a2) 1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
  EXPECT_TRUE(pos.proven_reload_spill_offsets.contains(28));
  EXPECT_TRUE(pos.proven_reload_spill_offsets.contains(20));
  EXPECT_TRUE(pos.read_back_sp_offsets.contains(28));
  EXPECT_FALSE(pos.caller_save_offsets.contains(28));

  const PostReloadFrameSlotClassification neg = run_case(
      "(set (subreg:HI (reg:DI 6 a2) 1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
  EXPECT_FALSE(neg.proven_reload_spill_offsets.contains(28));
  EXPECT_FALSE(neg.proven_reload_spill_offsets.contains(20));
}

TEST(StackFrameSlotClassifierTest,
     CallerSaveRegUnusedRestoreAndSubwordExtSpillBucketPositiveAndNegative) {
  // Part A (`caller-save.c:436-467, 722-761`, `sched.c:2779-3018`): a caller-save
  // restore carrying `(REG_UNUSED r_rest)` after call #1 (unread before call #2)
  // is still classified as a caller-save pair (positive), whereas a restore
  // carrying `REG_DEAD` or mismatched-reg `REG_UNUSED` is rejected (negatives).
  auto run_cs = [](const std::string& restore1_note) {
    RtlControlFlowGraph cfg;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_size_bytes = 40;
    cfg.sideband.saved_gpr_regnos = {16, 31};
    const std::vector<std::vector<RtlPatternAndNotes>> blocks = {
        {
            MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -40)))"),
            MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 16 s0))"),
            MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 31 ra))"),
            MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 8 t0))"),
            MustParsePn("(parallel[ (call (mem:SI (symbol_ref:SI (\"f1\"))) (const_int 16)) "
                        "(clobber (reg:SI 31 ra)) ] )"),
            MustParsePn("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24)))) " +
                        restore1_note),
            MustParsePn("(parallel[ (call (mem:SI (symbol_ref:SI (\"f2\"))) (const_int 16)) "
                        "(clobber (reg:SI 31 ra)) ] )"),
            MustParsePn("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))"),
        },
    };
    return ClassifyPostReloadFrameSlots(cfg, blocks, /*gp64=*/false, /*fp64=*/false);
  };
  EXPECT_EQ(run_cs("(expr_list:REG_UNUSED (reg:SI 8 t0) (nil))")
                .caller_save_classification.restore_span[0][5],
            1);
  EXPECT_EQ(run_cs("(expr_list:REG_DEAD (reg:SI 8 t0) (nil))")
                .caller_save_classification.restore_span[0][5],
            0);
  EXPECT_EQ(run_cs("(expr_list:REG_UNUSED (reg:SI 9 t1) (nil))")
                .caller_save_classification.restore_span[0][5],
            0);

  // Part B (`reload1.c:2352-2360, 2941-2970`): a single-offset `QI` spill slot
  // read via `(zero_extend:SI (mem:QI ...))` and a `!gp64` `DI`+`SI` same-offset
  // (`bk + 0`) slot are both classified in `proven_reload_spill_offsets` (positives),
  // while an address-escaped `QI` bucket is invalidated (negative).
  auto run_subword = [](bool escape_qi) {
    RtlControlFlowGraph cfg;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_size_bytes = 40;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    std::vector<RtlPatternAndNotes> insns = {
        MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 16 s0))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 31 ra))"),
        MustParsePn("(set (mem:QI (plus:SI (reg:SI 29 sp) (const_int 31))) (reg:QI 8 t0))"),
        MustParsePn("(set (reg:SI 9 t1) (zero_extend:SI (mem:QI (plus:SI (reg:SI 29 sp) (const_int "
                    "31)))))"),
        MustParsePn("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 4 a0))"),
        MustParsePn("(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))"),
        MustParsePn("(set (reg:DI 2 v0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))))"),
    };
    if (escape_qi) {
      insns.push_back(MustParsePn("(set (reg:SI 6 a2) (plus:SI (reg:SI 29 sp) (const_int 24)))"));
    }
    return ClassifyPostReloadFrameSlots(cfg, {std::move(insns)}, /*gp64=*/false, /*fp64=*/false);
  };
  const PostReloadFrameSlotClassification pos_sw = run_subword(/*escape_qi=*/false);
  EXPECT_TRUE(pos_sw.proven_reload_spill_offsets.contains(31));
  EXPECT_TRUE(pos_sw.proven_reload_spill_offsets.contains(16));

  const PostReloadFrameSlotClassification neg_sw = run_subword(/*escape_qi=*/true);
  EXPECT_FALSE(neg_sw.proven_reload_spill_offsets.contains(31));
}

TEST(StackFrameSlotClassifierTest, WriteOnlyInheritedOutputReloadSpillBucketPositiveAndNegative) {
  // Mirrors `reload1.c:2352, 5186-5356, 6217-6437` + `config/mips/mips.c:5582-5629`:
  // a write-only big-endian `align == -1` stack slot (`sp+44`, `bk=40`) storing a
  // secondary MD output reload (`mflo $s1` -> `sw $s1, 44($sp)`) whose register is
  // inherited by a later consumer (`addu $a0, $a0, $s1`) is classified in
  // `proven_reload_spill_offsets`, unblocks lower buckets (`sp+36`, `sp+20`), and is
  // NOT flagged as a non-spill store by `IsNonPrologueNonSpillSpStore`.
  RtlControlFlowGraph cfg;
  cfg.sideband.outgoing_args_size = 0;
  cfg.sideband.frame_size_bytes = 48;
  cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30};

  auto build_blocks = [](const std::string& prod_insn, const std::string& consumer_insn) {
    std::vector<RtlPatternAndNotes> insns = {
        MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 17 s1))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) (reg:SI 30 $fp))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 7 a3))"),
        MustParsePn("(set (reg:SI 13 t5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 17 s1))"),
        MustParsePn("(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))"),
    };
    if (!prod_insn.empty()) {
      insns.push_back(MustParsePn(prod_insn));
    }
    insns.push_back(
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 17 s1))"));
    if (!consumer_insn.empty()) {
      insns.push_back(MustParsePn(consumer_insn));
    }
    return std::vector<std::vector<RtlPatternAndNotes>>{std::move(insns)};
  };

  // Positive 1: direct-inherited `mflo $s1` -> `sw $s1, 44($sp)` -> `addu $a0, $a0, $s1`.
  {
    const auto blocks = build_blocks("(set (reg:SI 17 s1) (reg:SI 65 lo))",
                                     "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (reg:SI 17 s1)))");
    const PostReloadFrameSlotClassification pos =
        ClassifyPostReloadFrameSlots(cfg, blocks, /*gp64=*/false, /*fp64=*/false);
    EXPECT_EQ(pos.proven_reload_spill_offsets, absl::btree_set<int64_t>({20, 36, 44}));
    EXPECT_FALSE(IsNonPrologueNonSpillSpStore(blocks[0][9].pattern, pos));
  }

  // Positive 2: copy-inherited `DImode` output reload (`movdi $s0, hi` -> `sd $s0, 40($sp)` ->
  // `movdi $v0, $s0` -> `adddi3 $v0, $v0, $s2`).
  {
    RtlControlFlowGraph di_cfg = cfg;
    di_cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23};
    const std::vector<std::vector<RtlPatternAndNotes>> di_blocks = {{
        MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -80)))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))"),
        MustParsePn("(set (reg:DI 16 s0) (reg:DI 64 hi))"),
        MustParsePn("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:DI 16 s0))"),
        MustParsePn("(set (reg:DI 2 v0) (reg:DI 16 s0))"),
        MustParsePn("(parallel[ (set (reg:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 18 s2))) "
                    "(clobber (reg:SI 9 t1)) ] )"),
    }};
    const PostReloadFrameSlotClassification pos_di =
        ClassifyPostReloadFrameSlots(di_cfg, di_blocks, /*gp64=*/false, /*fp64=*/false);
    EXPECT_TRUE(pos_di.proven_reload_spill_offsets.contains(40));
    EXPECT_FALSE(IsNonPrologueNonSpillSpStore(di_blocks[0][3].pattern, pos_di));
  }

  // Negative 1: write-only store with NO inherited consumer after the store is rejected
  // and halts top-down classification.
  {
    const auto blocks = build_blocks("(set (reg:SI 17 s1) (reg:SI 65 lo))", /*consumer_insn=*/"");
    const PostReloadFrameSlotClassification neg =
        ClassifyPostReloadFrameSlots(cfg, blocks, /*gp64=*/false, /*fp64=*/false);
    EXPECT_TRUE(neg.proven_reload_spill_offsets.empty());
    EXPECT_TRUE(IsNonPrologueNonSpillSpStore(blocks[0][9].pattern, neg));
  }

  // Negative 2: plain GPR-to-GPR copy producer (`move $s1, $a0`) is NOT treated as an
  // output-reload spill producer for a write-only slot.
  {
    const auto blocks = build_blocks("(set (reg:SI 17 s1) (reg:SI 4 a0))",
                                     "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (reg:SI 17 s1)))");
    const PostReloadFrameSlotClassification neg =
        ClassifyPostReloadFrameSlots(cfg, blocks, /*gp64=*/false, /*fp64=*/false);
    EXPECT_TRUE(neg.proven_reload_spill_offsets.empty());
  }

  // Negative 3: write-only store in the outgoing call-argument region (`sp+20 < 24`) is
  // never classified as a write-only reload spill slot even when `$s1` is read later.
  {
    RtlControlFlowGraph call_cfg = cfg;
    call_cfg.sideband.outgoing_args_size = 24;
    call_cfg.sideband.frame_size_bytes = 0;
    call_cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    const std::vector<std::vector<RtlPatternAndNotes>> call_blocks = {{
        MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 16 s0))"),
        MustParsePn("(set (reg:SI 17 s1) (reg:SI 65 lo))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 17 s1))"),
        MustParsePn("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (reg:SI 17 s1)))"),
        MustParsePn("(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 24)) "
                    "(clobber (reg:SI 31 ra)) ] )"),
    }};
    const PostReloadFrameSlotClassification neg_call =
        ClassifyPostReloadFrameSlots(call_cfg, call_blocks, /*gp64=*/false, /*fp64=*/false);
    EXPECT_FALSE(neg_call.proven_reload_spill_offsets.contains(20));
  }

  // Positive 3 (B2): conditional-branch consumer (`beq $s1, $0, L1`) directly inheriting
  // `$s1` after `mflo $s1` -> `sw $s1, 44($sp)` classifies `44` in `proven_reload_spill_offsets`.
  {
    const auto blocks = build_blocks(
        "(set (reg:SI 17 s1) (reg:SI 65 lo))",
        "(set (pc) (if_then_else (eq:SI (reg:SI 17 s1) (const_int 0)) (label_ref L1) (pc)))");
    const PostReloadFrameSlotClassification pos_br =
        ClassifyPostReloadFrameSlots(cfg, blocks, /*gp64=*/false, /*fp64=*/false);
    EXPECT_EQ(pos_br.proven_reload_spill_offsets, absl::btree_set<int64_t>({20, 36, 44}));
  }

  // Negative 4 (B2): `mv < s2` copy inheritance with an intervening overwrite of `r_in`
  // between `mv` and `s2` must be rejected.
  {
    RtlControlFlowGraph di_cfg = cfg;
    di_cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23};
    const std::vector<std::vector<RtlPatternAndNotes>> di_blocks = {{
        MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -80)))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))"),
        MustParsePn("(set (reg:DI 16 s0) (reg:DI 64 hi))"),
        MustParsePn("(set (reg:DI 2 v0) (reg:DI 16 s0))"),
        MustParsePn("(set (reg:SI 2 v0) (const_int 7))"),
        MustParsePn("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:DI 16 s0))"),
        MustParsePn("(parallel[ (set (reg:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 18 s2))) "
                    "(clobber (reg:SI 9 t1)) ] )"),
    }};
    const PostReloadFrameSlotClassification neg_clob =
        ClassifyPostReloadFrameSlots(di_cfg, di_blocks, /*gp64=*/false, /*fp64=*/false);
    EXPECT_FALSE(neg_clob.proven_reload_spill_offsets.contains(40));
  }

  // Negative 5 (B4): cross-bank `mtc1 $a0, $f0` -> `s.s $f0, 44($sp)` -> `add.s` is NOT
  // a valid write-only secondary output reload spill slot (no `HI`/`LO` secondary reload).
  {
    RtlControlFlowGraph fp_cfg = cfg;
    fp_cfg.sideband.saved_fpr_regnos = {52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};
    const std::vector<std::vector<RtlPatternAndNotes>> fp_blocks = {{
        MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))"),
        MustParsePn("(set (reg:SF 32 $f0) (reg:SF 4 a0))"),
        MustParsePn("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SF 32 $f0))"),
        MustParsePn("(set (reg:SF 34 $f2) (plus:SF (reg:SF 34 $f2) (reg:SF 32 $f0)))"),
    }};
    const PostReloadFrameSlotClassification neg_fp =
        ClassifyPostReloadFrameSlots(fp_cfg, fp_blocks, /*gp64=*/false, /*fp64=*/false);
    EXPECT_FALSE(neg_fp.proven_reload_spill_offsets.contains(44));
  }

  // Negative 6 (B4): `allow_write_only_inherited_output_reloads = false` (`-O0`)
  // disables write-only inherited output-reload spill-slot classification.
  {
    const auto blocks = build_blocks("(set (reg:SI 17 s1) (reg:SI 65 lo))",
                                     "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (reg:SI 17 s1)))");
    PostReloadFrameSlotOptions o0_opts;
    o0_opts.allow_write_only_inherited_output_reloads = false;
    const PostReloadFrameSlotClassification neg_o0 =
        ClassifyPostReloadFrameSlots(cfg, blocks, /*gp64=*/false, /*fp64=*/false, o0_opts);
    EXPECT_TRUE(neg_o0.proven_reload_spill_offsets.empty());
  }

  // Negative 7 / Control (delete_output_reload, `reload1.c:6217-6235, 6890-6975`):
  // A single-store non-secondary write-only FP slot whose sole consumer leaves
  // the reload scratch dead (`REG_DEAD`) would have been deleted by
  // `delete_output_reload` and is therefore a user stack slot, NOT a spill slot;
  // when a second consumer keeps the scratch live across the first consumer,
  // `delete_output_reload` leaves the store intact and the slot IS a spill slot.
  {
    auto build_fp_case = [&](bool second_consumer) {
      RtlControlFlowGraph fp_cfg = cfg;
      fp_cfg.rpo_blocks.resize(1);
      fp_cfg.sideband.saved_fpr_regnos = {52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};
      std::vector<RtlPatternAndNotes> insns = {
          MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))"),
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))"),
          MustParsePn("(set (reg:DF 32 $f0) (plus:DF (reg:DF 34 $f2) (reg:DF 36 $f4)))"),
          MustParsePn("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:DF 32 $f0))"),
      };
      if (second_consumer) {
        insns.push_back(
            MustParsePn("(set (reg:DF 34 $f2) (mult:DF (reg:DF 34 $f2) (reg:DF 32 $f0)))"));
        insns.push_back(
            MustParsePn("(set (reg:DF 36 $f4) (plus:DF (reg:DF 36 $f4) (reg:DF 32 $f0))) "
                        "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))"));
      } else {
        insns.push_back(
            MustParsePn("(set (reg:DF 34 $f2) (mult:DF (reg:DF 34 $f2) (reg:DF 32 $f0))) "
                        "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))"));
      }
      return ClassifyPostReloadFrameSlots(fp_cfg, {std::move(insns)}, /*gp64=*/false,
                                          /*fp64=*/false);
    };
    EXPECT_FALSE(build_fp_case(/*second_consumer=*/false).proven_reload_spill_offsets.contains(40));
    EXPECT_TRUE(build_fp_case(/*second_consumer=*/true).proven_reload_spill_offsets.contains(40));

    // Positive 1 (B5): return-register `$f0` live into trailing `(use (reg/i:DF 32 $f0))`
    // in an exit block is NOT dead at the sole consumer, so `delete_output_reload`
    // does not delete the store and offset 40 remains a valid spill slot.
    {
      RtlControlFlowGraph fp_cfg = cfg;
      fp_cfg.rpo_blocks.resize(1);
      fp_cfg.sideband.saved_fpr_regnos = {52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};
      const std::vector<std::vector<RtlPatternAndNotes>> fp_blocks = {{
          MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))"),
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))"),
          MustParsePn("(set (reg:DF 32 $f0) (plus:DF (reg:DF 34 $f2) (reg:DF 36 $f4)))"),
          MustParsePn("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:DF 32 $f0))"),
          MustParsePn("(set (reg:DF 34 $f2) (mult:DF (reg:DF 34 $f2) (reg:DF 32 $f0)))"),
          MustParsePn("(use (reg/i:DF 32 $f0))"),
      }};
      EXPECT_TRUE(ClassifyPostReloadFrameSlots(fp_cfg, fp_blocks, /*gp64=*/false, /*fp64=*/false)
                      .proven_reload_spill_offsets.contains(40));
    }

    // Positive 2 (B5, `reload1.c:6217` `find_dummy_reload`): an RMW producer
    // that reads live-in `scr` (`$f0`) in place can reuse a dying non-spill hard
    // reg (`reload_spill_index == -1`), so `delete_output_reload` does not run
    // and offset 40 remains a valid spill slot.
    {
      RtlControlFlowGraph fp_cfg = cfg;
      fp_cfg.rpo_blocks.resize(1);
      fp_cfg.sideband.saved_fpr_regnos = {52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};
      const std::vector<std::vector<RtlPatternAndNotes>> fp_blocks = {{
          MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))"),
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))"),
          MustParsePn("(set (reg:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 34 $f2)))"),
          MustParsePn("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:DF 32 $f0))"),
          MustParsePn("(set (reg:DF 34 $f2) (mult:DF (reg:DF 34 $f2) (reg:DF 32 $f0))) "
                      "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))"),
      }};
      EXPECT_TRUE(ClassifyPostReloadFrameSlots(fp_cfg, fp_blocks, /*gp64=*/false, /*fp64=*/false)
                      .proven_reload_spill_offsets.contains(40));
    }

    // Negative 8 (`local-alloc.c:470-478, 1211-1298` + `reload1.c:6217-6235`):
    // when the RMW producer's dying input `$f0` was defined earlier in the same
    // basic block by a non-earlyclobber full-mode `SET`, `local_alloc` combines
    // both pseudos into one quantity so `reload` cannot keep `$f0` unspilled
    // while spilling the output; `delete_output_reload` would have deleted a
    // spill store, so offset 40 is a user stack slot, NOT a spill slot.
    {
      RtlControlFlowGraph fp_cfg = cfg;
      fp_cfg.rpo_blocks.resize(1);
      fp_cfg.sideband.saved_fpr_regnos = {52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};
      const std::vector<std::vector<RtlPatternAndNotes>> fp_blocks = {{
          MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))"),
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))"),
          MustParsePn("(set (reg:DF 32 $f0) (plus:DF (reg:DF 34 $f2) (reg:DF 36 $f4)))"),
          MustParsePn("(set (reg:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 38 $f6)))"),
          MustParsePn("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:DF 32 $f0))"),
          MustParsePn("(set (reg:DF 34 $f2) (mult:DF (reg:DF 34 $f2) (reg:DF 32 $f0))) "
                      "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))"),
      }};
      EXPECT_FALSE(ClassifyPostReloadFrameSlots(fp_cfg, fp_blocks, /*gp64=*/false, /*fp64=*/false)
                       .proven_reload_spill_offsets.contains(40));
    }

    // Positive 3 (`local-alloc.c:1241-1298, 1767-1772`): when the binary RMW
    // producer places `$f0` in `operand[2]` while `operand[1]` (`$f2`) carries
    // `REG_DEAD` (so `combine_regs` can bind `$f2` first), or when `scr` is
    // read only inside a `MEM` address rather than as a direct full-mode `REG`
    // operand, `local_alloc` does not unconditionally combine `scr` with the
    // output and the slot remains a valid write-only spill slot.
    {
      RtlControlFlowGraph fp_cfg = cfg;
      fp_cfg.rpo_blocks.resize(1);
      fp_cfg.sideband.saved_fpr_regnos = {52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};
      const std::vector<std::vector<RtlPatternAndNotes>> op2_blocks = {{
          MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))"),
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))"),
          MustParsePn("(set (reg:DF 32 $f0) (plus:DF (reg:DF 34 $f2) (reg:DF 36 $f4)))"),
          MustParsePn("(set (reg:DF 32 $f0) (plus:DF (reg:DF 34 $f2) (reg:DF 32 $f0))) "
                      "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))"),
          MustParsePn("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:DF 32 $f0))"),
          MustParsePn("(set (reg:DF 36 $f4) (mult:DF (reg:DF 36 $f4) (reg:DF 32 $f0))) "
                      "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))"),
      }};
      EXPECT_TRUE(ClassifyPostReloadFrameSlots(fp_cfg, op2_blocks, /*gp64=*/false, /*fp64=*/false)
                      .proven_reload_spill_offsets.contains(40));

      RtlControlFlowGraph gpr_cfg = cfg;
      gpr_cfg.rpo_blocks.resize(1);
      const std::vector<std::vector<RtlPatternAndNotes>> mem_addr_blocks = {{
          MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))"),
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))"),
          MustParsePn("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 4)))"),
          MustParsePn("(set (reg:SI 8 t0) (mem:SI (reg:SI 8 t0)))"),
          MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 8 t0))"),
          MustParsePn("(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (reg:SI 8 t0))) "
                      "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))"),
      }};
      EXPECT_TRUE(
          ClassifyPostReloadFrameSlots(gpr_cfg, mem_addr_blocks, /*gp64=*/false, /*fp64=*/false)
              .proven_reload_spill_offsets.contains(44));
    }
  }
}

TEST(StackFrameSlotClassifierTest, LiveInEntryArgCallerSavePositiveAndNegative) {
  // Mirrors `config/mips/mips.h:1881-1884, 1915-1917` (`FUNCTION_ARG_REGNO_P`)
  // and `caller-save.c:705-706, 744-747`: in pre-`alter_reg` mode
  // (`reg_renumber != nullptr`), an unflagged live-in block-0 incoming ABI
  // argument register (`$6 a2`) saved before a call without prior redefinition
  // and restored after the call is recognized as a caller-save pair (positive),
  // whereas an unflagged non-arg reg (`$8 t0`), a redefined `$6 a2`, or a
  // block > 0 live-in `$6 a2` is rejected (negative).
  auto run_case = [&](int regno, bool define_before_save, bool in_block_one) {
    std::vector<RtlPatternAndNotes> blk;
    if (define_before_save) {
      blk.push_back(MustParsePn(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI 4 a0) (const_int 1)))", regno)));
    }
    blk.push_back(MustParsePn(absl::StrFormat(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI %d))", regno)));
    blk.push_back(
        MustParsePn("(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
                    "(const_int 16))) (clobber (reg:SI 31 ra)) ] )"));
    blk.push_back(MustParsePn(absl::StrFormat(
        "(set (reg:SI %d) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))", regno)));
    blk.push_back(
        MustParsePn(absl::StrFormat("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI %d))) "
                                    "(expr_list:REG_DEAD (reg:SI %d) (nil))",
                                    regno, regno)));
    blk.push_back(MustParsePn("(use (reg/i:SI 2 v0))"));

    std::vector<std::vector<RtlPatternAndNotes>> blocks;
    if (in_block_one) {
      blocks.push_back({MustParsePn("(set (reg:SI 3 v1) (const_int 0))")});
    }
    blocks.push_back(std::move(blk));

    absl::btree_map<int, int> reg_renumber;
    absl::btree_set<int> rtl_cross_call_hrs;
    CallerSaveMatchOptions opts;
    opts.frame_pointer_needed = false;
    opts.frame_size_bytes = 32;
    opts.outgoing_args_size = 16;
    opts.reg_renumber = &reg_renumber;
    opts.rtl_cross_call_hrs = &rtl_cross_call_hrs;
    return ClassifyCallerSavePairsAcrossCfg(blocks, opts);
  };

  // Positive: live-in B0 `$6 a2` without prior def matches caller-save slot `sp+24`.
  {
    const CallerSaveCfgClassification pos =
        run_case(/*regno=*/6, /*define_before_save=*/false, /*in_block_one=*/false);
    ASSERT_EQ(pos.block_matches.size(), 1u);
    ASSERT_EQ(pos.block_matches[0].size(), 1u);
    EXPECT_EQ(pos.block_matches[0][0].save_regno, 6);
    EXPECT_TRUE(pos.hr_slot_bounds.contains(6));
  }
  // Negative 1: unflagged live-in non-arg `$8 t0` in B0 is rejected.
  {
    const CallerSaveCfgClassification neg =
        run_case(/*regno=*/8, /*define_before_save=*/false, /*in_block_one=*/false);
    EXPECT_TRUE(neg.block_matches[0].empty());
  }
  // Negative 2: unflagged `$6 a2` redefined before the save in B0 is rejected.
  {
    const CallerSaveCfgClassification neg =
        run_case(/*regno=*/6, /*define_before_save=*/true, /*in_block_one=*/false);
    EXPECT_TRUE(neg.block_matches[0].empty());
  }
  // Negative 3: unflagged `$6 a2` in B1 (`block_idx > 0`) is rejected.
  {
    const CallerSaveCfgClassification neg =
        run_case(/*regno=*/6, /*define_before_save=*/false, /*in_block_one=*/true);
    EXPECT_TRUE(neg.block_matches[1].empty());
  }
}

TEST(StackFrameSlotClassifierTest, ExtractNonVolatileStackMemAndStackBaseDispMem) {
  auto parse = [](std::string_view s) {
    auto r = RtlExpr::Parse(s);
    EXPECT_TRUE(r.ok()) << s;
    return r.ok() ? *r : RtlExpr{};
  };

  int64_t off = -1;
  int64_t sz = -1;
  EXPECT_TRUE(ExtractNonVolatileStackMem(parse("(mem:SI (reg:SI 29 sp))"), 29, &off, &sz));
  EXPECT_EQ(off, 0);
  EXPECT_EQ(sz, 4);

  EXPECT_TRUE(ExtractNonVolatileStackMem(
      parse("(mem/s:DF (plus:SI (reg:SI 29 sp) (const_int 24)))"), 29, &off, &sz));
  EXPECT_EQ(off, 24);
  EXPECT_EQ(sz, 8);

  // Negative offset rejected by default, accepted when `allow_negative=true` (e.g., `$t5 - 4`).
  const RtlExpr neg_t5 = parse("(mem:SI (plus:SI (reg:SI 13 t5) (const_int -4)))");
  EXPECT_FALSE(ExtractNonVolatileStackMem(neg_t5, kMipsTemp2Regno, &off, &sz));
  EXPECT_TRUE(ExtractNonVolatileStackMem(neg_t5, kMipsTemp2Regno, &off, &sz,
                                         /*allow_negative=*/true));
  EXPECT_EQ(off, -4);
  EXPECT_EQ(sz, 4);

  // Volatile `MEM`, `BLKmode`, wrong base reg, and `argp` rejected.
  EXPECT_FALSE(ExtractNonVolatileStackMem(
      parse("(mem/v:SI (plus:SI (reg:SI 29 sp) (const_int 16)))"), 29, &off, &sz));
  EXPECT_FALSE(ExtractNonVolatileStackMem(
      parse("(mem:BLK (plus:SI (reg:SI 29 sp) (const_int 16)))"), 29, &off, &sz));
  EXPECT_FALSE(ExtractNonVolatileStackMem(
      parse("(mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16)))"), 29, &off, &sz));
  const RtlExpr argp_mem =
      RtlExpr::MakeMem(RtlMachineMode::kSi, RtlExpr::MakeArgPointerReg(RtlMachineMode::kSi));
  EXPECT_FALSE(ExtractNonVolatileStackMem(argp_mem, 0, &off, &sz));

  // `ExtractStackBaseDispMem` accepts `$sp` and `$fp` only with non-negative offsets.
  int base = -1;
  EXPECT_TRUE(ExtractStackBaseDispMem(parse("(mem:HI (plus:SI (reg:SI 29 sp) (const_int 8)))"),
                                      &base, &off, &sz));
  EXPECT_EQ(base, 29);
  EXPECT_EQ(off, 8);
  EXPECT_EQ(sz, 2);

  EXPECT_TRUE(ExtractStackBaseDispMem(parse("(mem:QI (reg:SI 30 $fp))"), &base, &off, &sz));
  EXPECT_EQ(base, 30);
  EXPECT_EQ(off, 0);
  EXPECT_EQ(sz, 1);

  EXPECT_FALSE(ExtractStackBaseDispMem(parse("(mem:SI (plus:SI (reg:SI 13 t5) (const_int 8)))"),
                                       &base, &off, &sz));
  EXPECT_FALSE(ExtractStackBaseDispMem(parse("(mem:SI (plus:SI (reg:SI 29 sp) (const_int -4)))"),
                                       &base, &off, &sz));
  EXPECT_FALSE(ExtractStackBaseDispMem(parse("(mem/v:SI (plus:SI (reg:SI 30 $fp) (const_int 4)))"),
                                       &base, &off, &sz));
}

TEST(StackFrameSlotClassifierTest, MipsProloguePatternRecognizersPositiveAndNegative) {
  auto parse = [](std::string_view s) {
    auto r = RtlExpr::Parse(s);
    EXPECT_TRUE(r.ok()) << s;
    return r.ok() ? *r : RtlExpr{};
  };

  EXPECT_EQ(kMipsTemp1Regno, 12);
  EXPECT_EQ(kMipsTemp2Regno, 13);

  // Callee-saved register predicate.
  EXPECT_TRUE(IsCalleeSavedPrologueReg(16));
  EXPECT_TRUE(IsCalleeSavedPrologueReg(23));
  EXPECT_TRUE(IsCalleeSavedPrologueReg(30));
  EXPECT_TRUE(IsCalleeSavedPrologueReg(31));
  EXPECT_TRUE(IsCalleeSavedPrologueReg(52));
  EXPECT_TRUE(IsCalleeSavedPrologueReg(63));
  EXPECT_FALSE(IsCalleeSavedPrologueReg(2));
  EXPECT_FALSE(IsCalleeSavedPrologueReg(12));
  EXPECT_FALSE(IsCalleeSavedPrologueReg(29));
  EXPECT_FALSE(IsCalleeSavedPrologueReg(51));
  EXPECT_FALSE(IsCalleeSavedPrologueReg(64));
  EXPECT_FALSE(IsCalleeSavedPrologueReg(72));

  // Small-frame SP decrement.
  int tsize = 0;
  EXPECT_TRUE(IsSmallPrologueSpDecrement(
      parse("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -48)))"), &tsize));
  EXPECT_EQ(tsize, 48);
  EXPECT_TRUE(IsSmallPrologueSpDecrement(
      parse("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 64)))"), &tsize));
  EXPECT_EQ(tsize, 64);
  EXPECT_FALSE(IsSmallPrologueSpDecrement(
      parse("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 48)))"), &tsize));
  EXPECT_FALSE(IsSmallPrologueSpDecrement(
      parse("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (reg:SI 12 t4)))"), &tsize));

  // Large-frame SP decrement.
  EXPECT_TRUE(IsLargePrologueSpDecrement(
      parse("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (reg:SI 12 t4)))")));
  EXPECT_FALSE(IsLargePrologueSpDecrement(
      parse("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (reg:SI 12 t4)))")));
  EXPECT_FALSE(IsLargePrologueSpDecrement(
      parse("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (reg:SI 13 t5)))")));

  // Large-frame `$t4`/`$t5` const loads and `ori` low-16 merges.
  bool is_ior_lo = true;
  int64_t val = 0;
  EXPECT_TRUE(MatchLargeFrameTempConstLoad(parse("(set (reg:SI 12 t4) (const_int 65536))"),
                                           kMipsTemp1Regno, &is_ior_lo, &val));
  EXPECT_FALSE(is_ior_lo);
  EXPECT_EQ(val, 65536);

  EXPECT_TRUE(MatchLargeFrameTempConstLoad(
      parse("(set (reg:SI 12 t4) (ior:SI (reg:SI 0) (const_int 40960)))"), kMipsTemp1Regno,
      &is_ior_lo, &val));
  EXPECT_FALSE(is_ior_lo);
  EXPECT_EQ(val, 40960);

  EXPECT_TRUE(MatchLargeFrameTempConstLoad(
      parse("(set (reg:SI 12 t4) (ior:SI (reg:SI 12 t4) (const_int 128)))"), kMipsTemp1Regno,
      &is_ior_lo, &val));
  EXPECT_TRUE(is_ior_lo);
  EXPECT_EQ(val, 128);

  EXPECT_FALSE(MatchLargeFrameTempConstLoad(parse("(set (reg/v:SI 12 t4) (const_int 65536))"),
                                            kMipsTemp1Regno, &is_ior_lo, &val));
  EXPECT_FALSE(MatchLargeFrameTempConstLoad(
      parse("(set (reg:SI 12 t4) (ior:SI (reg:SI 12 t4) (const_int 70000)))"), kMipsTemp1Regno,
      &is_ior_lo, &val));
  EXPECT_FALSE(MatchLargeFrameTempConstLoad(parse("(set (reg:SI 13 t5) (const_int 65536))"),
                                            kMipsTemp1Regno, &is_ior_lo, &val));

  // Large-frame `$t5` base add (`$t4 + $sp` or `$t5 + $sp`, either order).
  bool used_t5 = false;
  const RtlExpr t4_plus_sp = parse("(set (reg:SI 13 t5) (plus:SI (reg:SI 12 t4) (reg:SI 29 sp)))");
  const RtlExpr sp_plus_t5 = parse("(set (reg:SI 13 t5) (plus:SI (reg:SI 29 sp) (reg:SI 13 t5)))");
  EXPECT_TRUE(
      IsLargePrologueT5BaseAdd(t4_plus_sp, /*has_t4=*/true, /*has_t5_const=*/false, &used_t5));
  EXPECT_FALSE(used_t5);
  EXPECT_FALSE(
      IsLargePrologueT5BaseAdd(t4_plus_sp, /*has_t4=*/false, /*has_t5_const=*/true, &used_t5));
  EXPECT_TRUE(
      IsLargePrologueT5BaseAdd(sp_plus_t5, /*has_t4=*/false, /*has_t5_const=*/true, &used_t5));
  EXPECT_TRUE(used_t5);

  // `$t5`-based callee-save store.
  int saved_reg = -1;
  EXPECT_TRUE(IsPrologueT5CalleeSaveStore(
      parse("(set (mem:SI (plus:SI (reg:SI 13 t5) (const_int -4))) (reg:SI 31 ra))"), &saved_reg));
  EXPECT_EQ(saved_reg, 31);
  EXPECT_TRUE(IsPrologueT5CalleeSaveStore(parse("(set (mem:DF (reg:SI 13 t5)) (reg:DF 52 $f20))"),
                                          &saved_reg));
  EXPECT_EQ(saved_reg, 52);
  EXPECT_FALSE(IsPrologueT5CalleeSaveStore(
      parse("(set (mem:SI (plus:SI (reg:SI 13 t5) (const_int -4))) (reg:SI 8 t0))"), &saved_reg));
  EXPECT_FALSE(IsPrologueT5CalleeSaveStore(
      parse("(set (mem/v:SI (plus:SI (reg:SI 13 t5) (const_int -4))) (reg:SI 31 ra))"),
      &saved_reg));

  // FP setup (`$fp = $sp`).
  EXPECT_TRUE(IsPrologueFpSetup(parse("(set (reg:SI 30 $fp) (reg:SI 29 sp))")));
  EXPECT_FALSE(IsPrologueFpSetup(parse("(set (reg/v:SI 30 $fp) (reg:SI 29 sp))")));
  EXPECT_FALSE(IsPrologueFpSetup(parse("(set (reg:SI 29 sp) (reg:SI 30 $fp))")));
}

TEST(StackFrameSlotClassifierTest, CollectBlock0PrologueInsnIndicesSmallAndLargeFrames) {
  // Small frame with `sched2`-interleaved body instruction (`$t0 = $a0 + 1`) and
  // body write to `$s1` before a body store of `$s1` (which must NOT be marked prologue).
  const std::vector<RtlPatternAndNotes> small_b0 = {
      MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))"),
      MustParsePn("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))"),
      MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 31 ra))"),
      MustParsePn("(set (reg:SI 30 $fp) (reg:SI 29 sp))"),
      MustParsePn("(set (reg:SI 17 s1) (const_int 99))"),
      MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 17 s1))"),
      MustParsePn("(call (mem:QI (symbol_ref:SI (\"callee\"))) (const_int 16))"),
      MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 16 s0))"),
  };
  const absl::btree_set<size_t> small_idx = CollectBlock0PrologueInsnIndices(small_b0);
  EXPECT_EQ(small_idx, (absl::btree_set<size_t>{0, 2, 3}));

  // Large frame (`tsize = 0x10080`): 2-insn `lui`/`ori` into `$t4`, `sp -= $t4`,
  // `$t5 = $t4 + $sp`, `$t5`-based `$ra` save, separate `$t5` const load + base add
  // for `$f20` save, plus a trailing unused `$t5` body load that must NOT be committed.
  const std::vector<RtlPatternAndNotes> large_b0 = {
      MustParsePn("(set (reg:SI 12 t4) (const_int 65536))"),
      MustParsePn("(set (reg:SI 12 t4) (ior:SI (reg:SI 12 t4) (const_int 128)))"),
      MustParsePn("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (reg:SI 12 t4)))"),
      MustParsePn("(set (reg:SI 13 t5) (plus:SI (reg:SI 12 t4) (reg:SI 29 sp)))"),
      MustParsePn("(set (mem:SI (plus:SI (reg:SI 13 t5) (const_int -4))) (reg:SI 31 ra))"),
      MustParsePn("(set (reg:SI 13 t5) (const_int 65536))"),
      MustParsePn("(set (reg:SI 13 t5) (ior:SI (reg:SI 13 t5) (const_int 64)))"),
      MustParsePn("(set (reg:SI 13 t5) (plus:SI (reg:SI 13 t5) (reg:SI 29 sp)))"),
      MustParsePn("(set (mem:DF (reg:SI 13 t5)) (reg:DF 52 $f20))"),
      MustParsePn("(set (reg:SI 13 t5) (const_int 40000))"),
      MustParsePn("(set (reg:SI 2 v0) (reg:SI 13 t5))"),
  };
  const absl::btree_set<size_t> large_idx = CollectBlock0PrologueInsnIndices(large_b0);
  EXPECT_EQ(large_idx, (absl::btree_set<size_t>{0, 1, 2, 3, 4, 5, 6, 7, 8}));

  // Register-width awareness (`gp64`/`fp64` via `MipsHardRegNregs`):
  // Under 32-bit GPR (`gp64=false`), saving `(reg:DI 16)` spans `{16, 17}` so a
  // subsequent store of `(reg:SI 17)` is NOT a second prologue save; under
  // 64-bit GPR (`gp64=true`), `(reg:DI 16)` occupies only reg 16 so `(reg:SI 17)`
  // IS recognized as a distinct prologue save.
  const std::vector<RtlPatternAndNotes> wide_save_b0 = {
      MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))"),
      MustParsePn("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 16 s0))"),
      MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 17 s1))"),
  };
  EXPECT_EQ(CollectBlock0PrologueInsnIndices(wide_save_b0, /*gp64=*/false, /*fp64=*/false),
            (absl::btree_set<size_t>{0, 1}));
  EXPECT_EQ(CollectBlock0PrologueInsnIndices(wide_save_b0, /*gp64=*/true, /*fp64=*/false),
            (absl::btree_set<size_t>{0, 1, 2}));
}

TEST(StackFrameSlotClassifierTest, AcceptsConstZeroDirectSpillStoreAndSameSizeGpFpModePun) {
  auto make_base_cfg = []() {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 88;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(1);
    return cfg;
  };

  // Positive 1 (`config/mips/mips.md:2784, 3153-3170`, `optabs.c:2485-2525`):
  // direct `(const_int 0)` store (`sw $0, 32($sp)`) into the upper word of a
  // `DImode` spill slot at `sp+32` (alongside a `SImode` lower-word store and
  // `DImode` load) is accepted as a proven reload spill slot.
  {
    const RtlControlFlowGraph cfg = make_base_cfg();
    const std::vector<std::vector<RtlPatternAndNotes>> blocks = {{
        MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (const_int 0))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 8 t0))"),
        MustParsePn("(set (reg:DI 2 v0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))))"),
    }};
    const PostReloadFrameSlotClassification cls =
        ClassifyPostReloadFrameSlots(cfg, blocks, /*gp64=*/false, /*fp64=*/false);
    EXPECT_TRUE(cls.proven_reload_spill_offsets.contains(32));
  }

  // Negative 1: storing a non-zero `(const_int 7)` directly to `sp+32` cannot
  // be emitted by `movsi` `"m" <- "J"` and invalidates the spill bucket.
  {
    const RtlControlFlowGraph cfg = make_base_cfg();
    const std::vector<std::vector<RtlPatternAndNotes>> blocks = {{
        MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (const_int 7))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 8 t0))"),
        MustParsePn("(set (reg:DI 2 v0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))))"),
    }};
    const PostReloadFrameSlotClassification cls =
        ClassifyPostReloadFrameSlots(cfg, blocks, /*gp64=*/false, /*fp64=*/false);
    EXPECT_FALSE(cls.proven_reload_spill_offsets.contains(32));
  }

  // Positive 2 (`reload1.c:2941-2970`): same-size cross-bank scalar mode-pun
  // (`SF` store + `SI` load at `sp+36`, or `DF` store + `DI` load at `sp+24`)
  // shares the exact big-endian spill bucket and is accepted when either
  // callee-saved GPRs or callee-saved FPRs are exhausted (even if the other
  // bank is not exhausted).
  {
    const RtlControlFlowGraph cfg = make_base_cfg();
    const std::vector<std::vector<RtlPatternAndNotes>> blocks = {{
        MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))"),
        MustParsePn("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SF 32 $f0))"),
        MustParsePn("(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))"),
        MustParsePn("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DF 34 $f2))"),
        MustParsePn("(set (reg:DI 4 a0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 24))))"),
    }};
    const PostReloadFrameSlotClassification cls =
        ClassifyPostReloadFrameSlots(cfg, blocks, /*gp64=*/false, /*fp64=*/false);
    EXPECT_TRUE(cls.proven_reload_spill_offsets.contains(36));
    EXPECT_TRUE(cls.proven_reload_spill_offsets.contains(24));
  }

  // Negative 2: mismatched sizes (`DF` 8-byte + `SI` 4-byte at the same offset
  // `sp+24`) invalidate the bucket rather than being treated as a mode pun.
  {
    const RtlControlFlowGraph cfg = make_base_cfg();
    const std::vector<std::vector<RtlPatternAndNotes>> blocks = {{
        MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))"),
        MustParsePn("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DF 34 $f2))"),
        MustParsePn("(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))"),
    }};
    const PostReloadFrameSlotClassification cls =
        ClassifyPostReloadFrameSlots(cfg, blocks, /*gp64=*/false, /*fp64=*/false);
    EXPECT_FALSE(cls.proven_reload_spill_offsets.contains(24));
  }

  // Negative 3: same-size cross-bank `SF`/`SI` access when NEITHER callee-saved
  // GPRs nor callee-saved FPRs are exhausted must NOT be classified as a spill.
  {
    RtlControlFlowGraph cfg = make_base_cfg();
    cfg.sideband.saved_gpr_regnos = {16, 31};
    cfg.sideband.saved_fpr_regnos.clear();
    const std::vector<std::vector<RtlPatternAndNotes>> blocks = {{
        MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))"),
        MustParsePn("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SF 32 $f0))"),
        MustParsePn("(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))"),
    }};
    const PostReloadFrameSlotClassification cls =
        ClassifyPostReloadFrameSlots(cfg, blocks, /*gp64=*/false, /*fp64=*/false);
    EXPECT_FALSE(cls.proven_reload_spill_offsets.contains(36));
  }
}

TEST(StackFrameSlotClassifierTest, AcceptsSingleOffsetSiSfDfDirectZeroSpillStores) {
  auto make_cfg = []() {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 88;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.sideband.saved_fpr_regnos = {52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};
    cfg.rpo_blocks.resize(1);
    return cfg;
  };

  // Positive (`config/mips/mips.md:3278-3305, 3450-3456, 3498-3521`): single-offset
  // `SI` (`const_int 0`), `SF` (`const_double:SF 0.0`), and `DF` (`const_double:DF 0.0`)
  // direct zero spill stores paired with reads are classified as proven spill slots.
  {
    const RtlControlFlowGraph cfg = make_cfg();
    const std::vector<std::vector<RtlPatternAndNotes>> blocks = {{
        MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (const_int 0))"),
        MustParsePn("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))"),
        MustParsePn(
            "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))) (const_double:SF (cc0) 0 0))"),
        MustParsePn("(set (reg:SF 32 $f0) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))))"),
        MustParsePn(
            "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))) (const_double:DF (cc0) 0 0))"),
        MustParsePn("(set (reg:DF 34 $f2) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))))"),
    }};
    const PostReloadFrameSlotClassification cls =
        ClassifyPostReloadFrameSlots(cfg, blocks, /*gp64=*/false, /*fp64=*/false);
    EXPECT_TRUE(cls.proven_reload_spill_offsets.contains(36));
    EXPECT_TRUE(cls.proven_reload_spill_offsets.contains(28));
    EXPECT_TRUE(cls.proven_reload_spill_offsets.contains(16));
  }

  // Negative 1: non-zero `const_double:SF` (1.0f = 1065353216) and non-zero
  // `const_int 1` cannot use `"G"`/`"J"` and invalidate their buckets.
  {
    const RtlControlFlowGraph cfg = make_cfg();
    const std::vector<std::vector<RtlPatternAndNotes>> blocks = {{
        MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (const_int 1))"),
        MustParsePn("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))"),
        MustParsePn("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))) "
                    "(const_double:SF (cc0) 0 1065353216))"),
        MustParsePn("(set (reg:SF 32 $f0) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))))"),
    }};
    const PostReloadFrameSlotClassification cls =
        ClassifyPostReloadFrameSlots(cfg, blocks, /*gp64=*/false, /*fp64=*/false);
    EXPECT_FALSE(cls.proven_reload_spill_offsets.contains(36));
    EXPECT_FALSE(cls.proven_reload_spill_offsets.contains(28));
  }

  // Negative 2: write-only zero store (`n_loads == 0`) must NOT qualify for
  // `write_only_inherited_ok` (which requires strict `all_reg_moves`).
  {
    const RtlControlFlowGraph cfg = make_cfg();
    const std::vector<std::vector<RtlPatternAndNotes>> blocks = {{
        MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -88)))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (const_int 0))"),
    }};
    const PostReloadFrameSlotClassification cls =
        ClassifyPostReloadFrameSlots(cfg, blocks, /*gp64=*/false, /*fp64=*/false);
    EXPECT_FALSE(cls.proven_reload_spill_offsets.contains(36));
  }
}

TEST(StackFrameSlotClassifierTest, AcceptsCrossBankModePunSpillSlotWithEliminateRegsUseMem) {
  // Mirrors `reload1.c:2910-2970` (`eliminate_regs` on same-size cross-bank
  // `SUBREG` of a spilled pseudo):
  // 1. Positive: a single-offset `SI`/`SF` mode-punned spill slot `[sp+44]`
  //    carrying `reload1.c:2932`'s `(use (mem:SI [sp+44]))` is classified as a
  //    proven reload spill slot and does NOT prematurely halt the contiguous
  //    downward bucket scan for lower spill slots (`[sp+36]`).
  // 2. Negative: a single-mode `SImode` slot `[sp+44]` (no cross-bank pun)
  //    with `(use (mem:SI [sp+44]))` is NOT accepted as a plain single-offset
  //    spill slot.
  auto make_cfg = []() {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.sideband.saved_fpr_regnos = {52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};
    cfg.rpo_blocks.resize(1);
    return cfg;
  };

  // Positive: `SI` store + `(use (mem:SI [sp+44]))` + `SF` load at `[sp+44]`,
  // followed by lower bucket `[sp+36]`.
  {
    const RtlControlFlowGraph cfg = make_cfg();
    const std::vector<std::vector<RtlPatternAndNotes>> blocks = {{
        MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 2 v0))"),
        MustParsePn("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))"),
        MustParsePn("(set (reg:SF 40 $f8) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 44))))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 8 t0))"),
        MustParsePn("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))"),
    }};
    const PostReloadFrameSlotClassification cls =
        ClassifyPostReloadFrameSlots(cfg, blocks, /*gp64=*/false, /*fp64=*/false);
    EXPECT_TRUE(cls.proven_reload_spill_offsets.contains(44));
    EXPECT_TRUE(cls.proven_reload_spill_offsets.contains(36));
  }

  // Negative: single-mode `SImode` slot `[sp+44]` with `(use (mem:SI [sp+44]))`
  // (no cross-bank pun) must NOT be accepted.
  {
    const RtlControlFlowGraph cfg = make_cfg();
    const std::vector<std::vector<RtlPatternAndNotes>> blocks = {{
        MustParsePn("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))"),
        MustParsePn("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 2 v0))"),
        MustParsePn("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))"),
        MustParsePn("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))"),
    }};
    const PostReloadFrameSlotClassification cls =
        ClassifyPostReloadFrameSlots(cfg, blocks, /*gp64=*/false, /*fp64=*/false);
    EXPECT_FALSE(cls.proven_reload_spill_offsets.contains(44));
  }
}

}  // namespace
}  // namespace rom_nom_nom::lifter
