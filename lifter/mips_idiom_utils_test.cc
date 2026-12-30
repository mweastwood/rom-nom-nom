#include "lifter/mips_idiom_utils.h"

#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/strings/match.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gtest/gtest.h"

namespace rom_nom_nom::lifter {
namespace {

RtlPatternAndNotes MustParsePn(std::string_view sexpr) {
  auto parsed = ParsePatternAndNotes(sexpr);
  EXPECT_TRUE(parsed.ok()) << sexpr << ": " << parsed.status();
  return *std::move(parsed);
}

std::vector<RtlPatternAndNotes> ParseBlockInsns(const std::vector<std::string_view>& texts) {
  std::vector<RtlPatternAndNotes> out;
  out.reserve(texts.size());
  for (std::string_view text : texts) {
    out.push_back(MustParsePn(text));
  }
  return out;
}

std::string MakeMovstrsiSexpr(int dst_base, int dst_off, int src_base, int src_off, int bytes,
                              int align, int split_kind) {
  auto fmt_addr = [](int base, int off) {
    const std::string reg = "(reg:SI " + std::to_string(base) + ")";
    if (off == 0) {
      return reg;
    }
    return "(plus:SI " + reg + " (const_int " + std::to_string(off) + "))";
  };
  return "(parallel[ (set (mem:BLK " + fmt_addr(dst_base, dst_off) + ") (mem:BLK " +
         fmt_addr(src_base, src_off) +
         ")) (clobber (reg:SI 8 t0)) (clobber (reg:SI 9 t1)) (clobber (reg:SI 10 t2)) "
         "(clobber (reg:SI 11 t3)) (use (const_int " +
         std::to_string(bytes) + ")) (use (const_int " + std::to_string(align) +
         ")) (use (const_int " + std::to_string(split_kind) + ")) ] )";
}

TEST(MipsIdiomUtilsTest, TryRecombineAdjacentSplitMovstrsiPositiveAndNegative) {
  // Positive 1: `movstrsi_internal2` (`split_kind = 1`) + non-conflicting ALU +
  // `movstrsi_internal3` (`split_kind = 2`) recombines into `split_kind = 0`
  // (`config/mips/mips.md:3587-3675`), and adjacent `16 + 8` byte batches
  // coalesce into a single 24-byte `movstrsi_internal` (`mips.c:2361`).
  std::vector<RtlPatternAndNotes> insns = {
      MustParsePn(MakeMovstrsiSexpr(/*dst_base=*/4, 0, /*src_base=*/5, 0, 16, 4, 0)),
      MustParsePn(MakeMovstrsiSexpr(/*dst_base=*/4, 16, /*src_base=*/5, 16, 8, 4, 1)),
      MustParsePn("(set (reg:SI 12 t4) (plus:SI (reg:SI 6 a2) (const_int 1)))"),
      MustParsePn(MakeMovstrsiSexpr(/*dst_base=*/4, 16, /*src_base=*/5, 16, 8, 4, 2)),
  };
  EXPECT_TRUE(TryRecombineAdjacentSplitMovstrsiInBlock(&insns,
                                                       /*mark_newly_folded_sentinel=*/false,
                                                       /*gp64=*/false));
  ASSERT_EQ(insns.size(), 2u);
  int dst_reg = -1;
  int src_reg = -1;
  int64_t dst_off = -1;
  int64_t src_off = -1;
  int total_bytes = 0;
  ASSERT_TRUE(ExtractMovstrsiAddrsAndBytes(insns[0].pattern, &dst_reg, &dst_off, &src_reg, &src_off,
                                           &total_bytes));
  EXPECT_EQ(dst_reg, 4);
  EXPECT_EQ(dst_off, 0);
  EXPECT_EQ(src_reg, 5);
  EXPECT_EQ(src_off, 0);
  EXPECT_EQ(total_bytes, 24);
  EXPECT_TRUE(IsMovstrsiSplitPart(insns[0].pattern, 0));

  // Negative 1: an intervening write to `dst_base` ($a0 = 4) blocks recombination.
  std::vector<RtlPatternAndNotes> blocked_base = {
      MustParsePn(MakeMovstrsiSexpr(/*dst_base=*/4, 0, /*src_base=*/5, 0, 8, 4, 1)),
      MustParsePn("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 8)))"),
      MustParsePn(MakeMovstrsiSexpr(/*dst_base=*/4, 0, /*src_base=*/5, 0, 8, 4, 2)),
  };
  EXPECT_FALSE(TryRecombineAdjacentSplitMovstrsiInBlock(&blocked_base,
                                                        /*mark_newly_folded_sentinel=*/false,
                                                        /*gp64=*/false));
  EXPECT_EQ(blocked_base.size(), 3u);

  // Negative 2: an intervening memory access blocks recombination.
  std::vector<RtlPatternAndNotes> blocked_mem = {
      MustParsePn(MakeMovstrsiSexpr(/*dst_base=*/4, 0, /*src_base=*/5, 0, 8, 4, 1)),
      MustParsePn("(set (reg:SI 12 t4) (mem:SI (reg:SI 6 a2)))"),
      MustParsePn(MakeMovstrsiSexpr(/*dst_base=*/4, 0, /*src_base=*/5, 0, 8, 4, 2)),
  };
  EXPECT_FALSE(TryRecombineAdjacentSplitMovstrsiInBlock(&blocked_mem,
                                                        /*mark_newly_folded_sentinel=*/false,
                                                        /*gp64=*/false));
  EXPECT_EQ(blocked_mem.size(), 3u);
}

TEST(MipsIdiomUtilsTest, RestoreNoConflictExtendClobbersPositiveNegativeAndIdempotent) {
  // Positive 1: Disjoint `extendsidi2` (`lo = src; hi = ashiftrt(src, 31)`)
  // restores `(clobber (reg:DI 18 s2)) (insn_list:REG_LIBCALL (nil))` and
  // `(subreg:SI (reg:DI 18 s2) 1/0)`, and re-running is strictly idempotent.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kSched2;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].instructions = {
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
      "(set (reg:SI 19 s3) (reg:SI 2 v0))",
      "(set (reg:SI 18 s2) (ashiftrt:SI (reg:SI 2 v0) (const_int 31)))",
      "(set (reg/i:DI 2 v0) (xor:DI (reg:DI 18 s2) (reg:DI 6 a2)))",
      "(use (reg/i:DI 2 v0))",
  };
  cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

  RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true);
  ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 6u);
  EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[1],
                                "(clobber (reg:DI 18 s2)) (insn_list:REG_LIBCALL (nil))"))
      << cfg.FormatSummary();
  EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[2],
                                "(set (subreg:SI (reg:DI 18 s2) 1) (reg:SI 2 v0))"))
      << cfg.FormatSummary();
  EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[3],
                                "(set (subreg:SI (reg:DI 18 s2) 0) (ashiftrt:SI (reg:SI 2 v0)"))
      << cfg.FormatSummary();

  // Idempotency: running a second time must not insert a duplicate clobber.
  const std::vector<std::string> after_first = cfg.rpo_blocks[0].instructions;
  RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true);
  EXPECT_EQ(cfg.rpo_blocks[0].instructions, after_first);

  // Negative 1: Without a `DImode` consumer of `(reg:DI 18 s2)`, no clobber is added.
  RtlControlFlowGraph unconsumed;
  unconsumed.pass = RtlPassKind::kSched2;
  unconsumed.rpo_blocks.resize(1);
  unconsumed.rpo_blocks[0].id = 0;
  unconsumed.rpo_blocks[0].instructions = {
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
      "(set (reg:SI 19 s3) (reg:SI 2 v0))",
      "(set (reg:SI 18 s2) (ashiftrt:SI (reg:SI 2 v0) (const_int 31)))",
      "(set (reg/i:SI 2 v0) (reg:SI 19 s3))",
  };
  unconsumed.rpo_blocks[0].SyncRtlInsnsFromInstructions();
  RestoreNoConflictExtendClobbers(&unconsumed, /*gp64=*/false, /*fp64=*/false,
                                  /*runs_sched2=*/true);
  EXPECT_EQ(unconsumed.rpo_blocks[0].instructions.size(), 4u);

  // Negative 2: Under `gp64 = true`, `!TARGET_64BIT` no-conflict restoration is a no-op.
  RtlControlFlowGraph gp64_cfg;
  gp64_cfg.pass = RtlPassKind::kSched2;
  gp64_cfg.rpo_blocks.resize(1);
  gp64_cfg.rpo_blocks[0].id = 0;
  gp64_cfg.rpo_blocks[0].instructions = {
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
      "(set (reg:SI 19 s3) (reg:SI 2 v0))",
      "(set (reg:SI 18 s2) (ashiftrt:SI (reg:SI 2 v0) (const_int 31)))",
      "(set (reg/i:DI 2 v0) (xor:DI (reg:DI 18 s2) (reg:DI 6 a2)))",
  };
  gp64_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
  RestoreNoConflictExtendClobbers(&gp64_cfg, /*gp64=*/true, /*fp64=*/false, /*runs_sched2=*/true);
  EXPECT_EQ(gp64_cfg.rpo_blocks[0].instructions.size(), 4u);
}

TEST(MipsIdiomUtilsTest, ComputeHardRegLiveInTracksCalleeSavedAcrossCalls) {
  // B0: calls `foo` (clobbers `$t0` = 8, preserves `$s0` = 16) -> B1
  // B1: reads `$s0` (16) and `$t0` (8), sets `$v0` (2), returns.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kSched2;
  cfg.rpo_blocks.resize(2);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].instructions = {
      "(parallel[ (call (mem:SI (symbol_ref:SI (\"foo\"))) (const_int 16)) "
      "(clobber (reg:SI 31 ra)) ] )",
  };
  cfg.rpo_blocks[0].successors = {1};
  cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

  cfg.rpo_blocks[1].id = 1;
  cfg.rpo_blocks[1].instructions = {
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 8 t0)))",
      "(use (reg/i:SI 2 v0))",
  };
  cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();

  const std::vector<MipsHardRegSet> live_in =
      ComputeHardRegLiveIn(cfg, /*gp64=*/false, /*fp64=*/false);
  ASSERT_EQ(live_in.size(), 2u);
  // Both `$s0` and `$t0` are live into B1.
  EXPECT_TRUE(live_in[1].Test(16));
  EXPECT_TRUE(live_in[1].Test(8));
  // Callee-saved `$s0` propagates across the call into B0; caller-saved `$t0` is killed by call.
  EXPECT_TRUE(live_in[0].Test(16));
  EXPECT_FALSE(live_in[0].Test(8));
}

TEST(MipsIdiomUtilsTest, TryFoldGp32DiMultiInsnIdiomsPositiveAndLiveScratchNegative) {
  auto make_cfg = [](bool scratch_live_after) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    if (scratch_live_after) {
      cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 6, 7}}, {1, {2, 3, 8}}};
    } else {
      cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 6, 7}}, {1, {2, 3}}};
    }
    return cfg;
  };

  // 4-insn `adddi3_internal_1` (`dL = aL + bL; tmp = dL <u bL; dH = aH + bH; dH = dH + tmp`).
  const std::vector<std::string_view> add_di_insns = {
      "(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (reg:SI 7 a3)))",
      "(set (reg:SI 8 t0) (ltu:SI (reg:SI 3 v1) (reg:SI 7 a3)))",
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 6 a2)))",
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0)))",
  };

  // Positive: dead carry scratch `$8 t0` folds cleanly into `adddi3_internal_1` `PARALLEL`.
  {
    const RtlControlFlowGraph cfg = make_cfg(/*scratch_live_after=*/false);
    std::vector<RtlPatternAndNotes> insns = ParseBlockInsns(add_di_insns);
    EXPECT_TRUE(TryFoldGp32DiMultiInsnIdiomsInBlock(cfg, /*b=*/0,
                                                    /*mark_newly_folded_sentinel=*/false, &insns));
    ASSERT_EQ(insns.size(), 1u);
    const std::string s = insns[0].ToGccPrintRtlString();
    EXPECT_TRUE(absl::StrContains(s, "(set (reg:DI 2 v0) (plus:DI (reg:DI 4 a0) (reg:DI 6 a2)))"))
        << s;
    EXPECT_TRUE(absl::StrContains(s, "(clobber (reg:SI 8 t0))")) << s;
  }

  // Negative: when carry scratch `$8 t0` is live into successor `B1`, folding is forbidden.
  {
    const RtlControlFlowGraph cfg = make_cfg(/*scratch_live_after=*/true);
    std::vector<RtlPatternAndNotes> insns = ParseBlockInsns(add_di_insns);
    EXPECT_FALSE(TryFoldGp32DiMultiInsnIdiomsInBlock(cfg, /*b=*/0,
                                                     /*mark_newly_folded_sentinel=*/false, &insns));
    EXPECT_EQ(insns.size(), 4u);
  }
}

TEST(MipsIdiomUtilsTest, TryFoldGp32DiWitnessedIdiomsPositiveAndUnwitnessedNegative) {
  RtlControlFlowGraph cfg;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;

  const std::vector<std::string_view> xor_and_load_insns = {
      "(set (reg:SI 2 v0) (xor:SI (reg:SI 4 a0) (reg:SI 6 a2)))",
      "(set (reg:SI 3 v1) (xor:SI (reg:SI 5 a1) (reg:SI 7 a3)))",
      "(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))",
      "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))))",
  };

  // Positive: bitwise `xordi3` folds directly, and witnessed `$8:$9` load folds to `movdi`.
  {
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {ParseBlockInsns(xor_and_load_insns)};
    const absl::btree_set<int> compare_pairs;
    const absl::btree_set<int> existing_di = {8};
    MipsWitnessedDiFoldOptions opts;
    EXPECT_TRUE(TryFoldGp32DiWitnessedIdioms(cfg, /*frame_size=*/0, compare_pairs, existing_di,
                                             opts, &blocks));
    ASSERT_EQ(blocks[0].size(), 2u);
    EXPECT_TRUE(absl::StrContains(blocks[0][0].ToGccPrintRtlString(),
                                  "(set (reg:DI 2 v0) (xor:DI (reg:DI 4 a0) (reg:DI 6 a2)))"));
    EXPECT_TRUE(absl::StrContains(blocks[0][1].ToGccPrintRtlString(),
                                  "(set (reg:DI 8 t0) (mem:DI (reg:SI 4 a0)))"));
  }

  // Negative 1: epilogue callee-saved restores (`$s0/$s1` from `16($sp), 20($sp)` within
  // `frame_size = 32`) and unaligned stack loads (`4($sp), 8($sp)`) must NOT fold to `movdi`.
  {
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {
        ParseBlockInsns({
            "(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))",
            "(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))",
            "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))))",
            "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 8))))",
        }),
    };
    const absl::btree_set<int> empty_set;
    MipsWitnessedDiFoldOptions opts;
    EXPECT_FALSE(
        TryFoldGp32DiWitnessedIdioms(cfg, /*frame_size=*/32, empty_set, empty_set, opts, &blocks));
    EXPECT_EQ(blocks[0].size(), 4u);
  }

  // Negative 2: unwitnessed 2-word constant load into `$8:$9` (absent from `existing_di_regs`)
  // must NOT fold into `const_double:DI`.
  {
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {
        ParseBlockInsns({
            "(set (reg:SI 8 t0) (const_int 1))",
            "(set (reg:SI 9 t1) (const_int 2))",
        }),
    };
    const absl::btree_set<int> empty_set;
    MipsWitnessedDiFoldOptions opts;
    EXPECT_FALSE(
        TryFoldGp32DiWitnessedIdioms(cfg, /*frame_size=*/0, empty_set, empty_set, opts, &blocks));
    EXPECT_EQ(blocks[0].size(), 2u);
  }
}

TEST(MipsIdiomUtilsTest, TryFoldMovstrsiBlockMovesNormalDelaySplitAndAliasingNegative) {
  RtlControlFlowGraph cfg;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;

  // 1. Positive (normal 16-byte 4-word `movstrsi_internal`, `split_kind = 0`).
  {
    std::vector<RtlPatternAndNotes> insns = ParseBlockInsns({
        "(set (reg:SI 8 t0) (mem:SI (reg:SI 5 a1)))",
        "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 5 a1) (const_int 4))))",
        "(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 5 a1) (const_int 8))))",
        "(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 5 a1) (const_int 12))))",
        "(set (mem:SI (reg:SI 4 a0)) (reg:SI 8 t0))",
        "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))) (reg:SI 9 t1))",
        "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 8))) (reg:SI 10 t2))",
        "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 12))) (reg:SI 11 t3))",
    });
    MipsMovstrsiFoldOptions opts;
    EXPECT_TRUE(TryFoldMovstrsiBlockMovesInBlock(cfg, /*b=*/0, opts, &insns));
    ASSERT_EQ(insns.size(), 1u);
    const std::string s = insns[0].ToGccPrintRtlString();
    EXPECT_TRUE(absl::StrContains(s, "(mem:BLK (reg:SI 4 a0))")) << s;
    EXPECT_TRUE(absl::StrContains(s, "(mem:BLK (reg:SI 5 a1))")) << s;
    EXPECT_TRUE(absl::StrContains(s, "(use (const_int 16))")) << s;
    EXPECT_TRUE(absl::StrContains(s, "(use (const_int 0))")) << s;
  }

  // 2. Positive (delay-slot split: 3 loads + 2 stores + 3rd store in `(sequence ...)` slot
  //    folds to `movstrsi_internal2` (`split_kind = 1`) + `movstrsi_internal3` (`split_kind = 2`)).
  {
    std::vector<RtlPatternAndNotes> insns = ParseBlockInsns({
        "(set (reg:SI 8 t0) (mem:SI (reg:SI 5 a1)))",
        "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 5 a1) (const_int 4))))",
        "(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 5 a1) (const_int 8))))",
        "(set (mem:SI (reg:SI 4 a0)) (reg:SI 8 t0))",
        "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))) (reg:SI 9 t1))",
        "(sequence[ (jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
        "(insn (set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 8))) (reg:SI 10 t2))) ] )",
    });
    MipsMovstrsiFoldOptions opts;
    opts.allow_delay_slot_split_movstrsi = true;
    EXPECT_TRUE(TryFoldMovstrsiBlockMovesInBlock(cfg, /*b=*/0, opts, &insns));
    ASSERT_EQ(insns.size(), 2u);
    EXPECT_TRUE(IsMovstrsiSplitPart(insns[0].pattern, /*expected_split_kind=*/1))
        << insns[0].ToGccPrintRtlString();
    ASSERT_EQ(insns[1].pattern.op, RtlOp::kSequence);
    ASSERT_GE(insns[1].pattern.children.size(), 2u);
    EXPECT_TRUE(IsMovstrsiSplitPart(insns[1].pattern.children[1].children[0],
                                    /*expected_split_kind=*/2))
        << insns[1].ToGccPrintRtlString();
  }

  // 3. Negative (aliasing overlap: same base `$a0` with overlapping `[0..8)` vs `[4..12)`
  //    must NOT fold).
  {
    std::vector<RtlPatternAndNotes> insns = ParseBlockInsns({
        "(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))",
        "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))))",
        "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))) (reg:SI 8 t0))",
        "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 8))) (reg:SI 9 t1))",
    });
    MipsMovstrsiFoldOptions opts;
    EXPECT_FALSE(TryFoldMovstrsiBlockMovesInBlock(cfg, /*b=*/0, opts, &insns));
    EXPECT_EQ(insns.size(), 4u);
  }
}

TEST(MipsIdiomUtilsTest, TryFoldGp32DfInGprPairMovesPositiveAndDiWitnessedNegative) {
  RtlControlFlowGraph cfg;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;

  const std::vector<std::string_view> df_pair_insns = {
      "(set (reg:SI 6 a2) (mem:SI (reg:SI 4 a0)))",
      "(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))))",
      "(set (reg:DF 32 $f0) (reg:DF 6 a2))",
  };

  // Positive: `(reg:DF 6 a2)` witnesses `$a2:$a3` as `DFmode` when not in `existing_di_regs`.
  {
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {ParseBlockInsns(df_pair_insns)};
    const absl::btree_set<int> empty_set;
    EXPECT_TRUE(TryFoldGp32DfInGprPairMoves(cfg, /*frame_size=*/0, empty_set, empty_set,
                                            /*mark_newly_folded_sentinel=*/false, &blocks));
    ASSERT_EQ(blocks[0].size(), 2u);
    EXPECT_TRUE(absl::StrContains(blocks[0][0].ToGccPrintRtlString(),
                                  "(set (reg:DF 6 a2) (mem:DF (reg:SI 4 a0)))"));
  }

  // Negative: when `6` is in `existing_di_regs`, `DFmode` folding must skip it.
  {
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {ParseBlockInsns(df_pair_insns)};
    const absl::btree_set<int> empty_set;
    const absl::btree_set<int> di_regs = {6};
    EXPECT_FALSE(TryFoldGp32DfInGprPairMoves(cfg, /*frame_size=*/0, empty_set, di_regs,
                                             /*mark_newly_folded_sentinel=*/false, &blocks));
    EXPECT_EQ(blocks[0].size(), 3u);
  }
}

TEST(MipsIdiomUtilsTest, CollectCompareDiamondAndExistingDiAndDetectStackFrameSize) {
  // Ordered 64-bit compare diamond across `B0` (`lt:SI` hi), `B1` (`ne:SI` branch), `B2` (`ltu:SI`
  // lo).
  const std::vector<std::vector<RtlPatternAndNotes>> diamond_blocks = {
      ParseBlockInsns({"(set (reg:SI 8 t0) (lt:SI (reg:SI 4 a0) (reg:SI 6 a2)))"}),
      ParseBlockInsns(
          {"(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (reg:SI 6 a2)) (label_ref L1) (pc)))"}),
      ParseBlockInsns({"(set (reg:SI 8 t0) (ltu:SI (reg:SI 5 a1) (reg:SI 7 a3)))"}),
  };
  absl::btree_set<int> cmp_pairs;
  CollectCompareDiamondDiPairs(diamond_blocks, &cmp_pairs);
  EXPECT_TRUE(cmp_pairs.contains(4));
  EXPECT_TRUE(cmp_pairs.contains(6));

  // Negative: without the preceding `B0` hi compare, plain `ne:SI` branch does NOT record DI pairs.
  const std::vector<std::vector<RtlPatternAndNotes>> plain_eq_blocks = {
      ParseBlockInsns({"(set (reg:SI 8 t0) (const_int 0))"}),
      ParseBlockInsns(
          {"(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (reg:SI 6 a2)) (label_ref L1) (pc)))"}),
      ParseBlockInsns({"(set (reg:SI 8 t0) (ltu:SI (reg:SI 5 a1) (reg:SI 7 a3)))"}),
  };
  absl::btree_set<int> no_cmp_pairs;
  CollectCompareDiamondDiPairs(plain_eq_blocks, &no_cmp_pairs);
  EXPECT_TRUE(no_cmp_pairs.empty());

  // CollectExistingDiEvenRegs positive & negative.
  absl::btree_set<int> di_regs;
  bool has_any_di = false;
  CollectExistingDiEvenRegs({ParseBlockInsns({"(set (reg:DI 4 a0) (reg:DI 6 a2))"})}, &di_regs,
                            &has_any_di);
  EXPECT_TRUE(has_any_di);
  EXPECT_TRUE(di_regs.contains(4));
  EXPECT_TRUE(di_regs.contains(6));

  absl::btree_set<int> no_di_regs;
  bool has_no_di = false;
  CollectExistingDiEvenRegs({ParseBlockInsns({"(set (reg:SI 4 a0) (reg:SI 6 a2))"})}, &no_di_regs,
                            &has_no_di);
  EXPECT_FALSE(has_no_di);
  EXPECT_TRUE(no_di_regs.empty());

  // DetectStackFrameSize positive (`plus -48` and `minus 32`) & negative (leaf = 0).
  RtlControlFlowGraph frame_cfg;
  frame_cfg.rpo_blocks.resize(1);
  frame_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -48)))");
  EXPECT_EQ(DetectStackFrameSize(frame_cfg), 48);

  frame_cfg.rpo_blocks[0].instructions = {
      "(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 32)))"};
  EXPECT_EQ(DetectStackFrameSize(frame_cfg), 32);

  frame_cfg.rpo_blocks[0].instructions = {"(set (reg:SI 2 v0) (const_int 0))"};
  EXPECT_EQ(DetectStackFrameSize(frame_cfg), 0);
}

TEST(MipsIdiomUtilsTest, TryFoldAdjacentDiSubregCopyPairPositiveAndNegative) {
  // Positive: adjacent `subreg:SI (reg:DI) 0` + `1` copies fold into `(set (reg:DI 2 v0) (reg:DI 4
  // a0))` preserving `REG_DEAD (reg:DI 4 a0)` (`config/mips/mips.md:3050-3059`).
  std::vector<std::string> insns = {
      "(set (subreg:SI (reg:DI 2 v0) 0) (subreg:SI (reg:DI 4 a0) 0))",
      "(set (subreg:SI (reg:DI 2 v0) 1) (subreg:SI (reg:DI 4 a0) 1)) "
      "(expr_list:REG_DEAD (reg:DI 4 a0) (nil))",
  };
  EXPECT_TRUE(TryFoldAdjacentDiSubregCopyPairInBlock(&insns));
  ASSERT_EQ(insns.size(), 1u);
  EXPECT_TRUE(absl::StrContains(insns[0], "(set (reg:DI 2 v0) (reg:DI 4 a0))")) << insns[0];
  EXPECT_TRUE(absl::StrContains(insns[0], "REG_DEAD (reg:DI 4 a0)")) << insns[0];

  // Negative: mismatched source registers must NOT fold.
  std::vector<std::string> mismatched = {
      "(set (subreg:SI (reg:DI 2 v0) 0) (subreg:SI (reg:DI 4 a0) 0))",
      "(set (subreg:SI (reg:DI 2 v0) 1) (subreg:SI (reg:DI 6 a2) 1))",
  };
  EXPECT_FALSE(TryFoldAdjacentDiSubregCopyPairInBlock(&mismatched));
  EXPECT_EQ(mismatched.size(), 2u);
}

TEST(MipsIdiomUtilsTest, RestoreNoConflictExtendClobbersUsesMachineModelLoadLatency) {
  // Construct a distance-2 load -> independent ALU -> ALU producer -> zero-extend `lo`/`hi`
  // sequence. On R4000 (`config/mips/mips.md:153-155`, `load` ready = 3), `cand` at distance 2
  // from the load is still stalled (`3 > 2`), so `sched2` places `(clobber (reg:DI 10 t2))`
  // ahead of `cand`. On R3000 (`config/mips/mips.md:157-159`, `load` ready = 2), the intervening
  // independent instruction fills the 1-cycle stall (`2 > 2` is false), so the clobber stays
  // immediately before `lo` (`lo_pos`).
  auto make_dist2_load_cfg = []() {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))",
        "(set (reg:SI 12 t4) (plus:SI (reg:SI 5 a1) (const_int 3)))",
        "(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (const_int 7)))",
        "(set (reg:SI 11 t3) (reg:SI 8 t0))",
        "(set (reg:SI 10 t2) (const_int 0))",
        "(parallel[ (set (reg:DI 2 v0) (plus:DI (reg:DI 6 a2) (reg:DI 10 t2))) "
        "(clobber (reg:SI 4 a0)) ] )",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };

  // Positive (`-mips2 -mcpu=r4000`, `load` ready = 3 > dist 2): clobber hoists to index 2.
  {
    CompilationProfile r4000_prof;
    r4000_prof.optimize_level = 2;
    r4000_prof.c_flags = {"-O2", "-mips2", "-mcpu=r4000"};
    RtlControlFlowGraph cfg = make_dist2_load_cfg();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &r4000_prof);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 7u);
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[2], "(clobber (reg:DI 10 t2))"))
        << cfg.FormatSummary();
  }

  // Negative (`-mips1 -mcpu=r3000`, `load` ready = 2 == dist 2): clobber stays at index 3.
  {
    CompilationProfile r3000_prof;
    r3000_prof.optimize_level = 2;
    r3000_prof.c_flags = {"-O2", "-mips1", "-mcpu=r3000"};
    RtlControlFlowGraph cfg = make_dist2_load_cfg();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &r3000_prof);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 7u);
    EXPECT_FALSE(absl::StrContains(cfg.rpo_blocks[0].instructions[2], "(clobber (reg:DI 10 t2))"))
        << cfg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[3], "(clobber (reg:DI 10 t2))"))
        << cfg.FormatSummary();
  }
}

TEST(MipsIdiomUtilsTest, RestoreMuldi3SubregOperandsRespectsMachineModelImulLatency) {
  // Construct a 32-bit `muldi3` 3-multiply sequence followed by 5 independent ALU instructions
  // and a `v0` subword clobber at offset 6 before `mflo`.
  // On R4000 (`config/mips/mips.md:177-179`, `imul` ready = 10), offset 6 falls inside the
  // `imul` latency window so `(subreg:SI (reg:DI 2 v0) 1)` is restored.
  // On R4650 (`config/mips/mips.md:181-183`, `imul` ready = 4), offset 6 is beyond the 4-cycle
  // `imul` latency shadow so `SUBREG` wrapping does NOT trigger.
  auto make_muldi3_cfg = []() {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(parallel[ (set (reg:DI 64 hi) (mult:DI (zero_extend:DI (reg:SI 23 s7)) (zero_extend:DI "
        "(reg:SI 3 v1)))) (clobber (reg:SI 66 accum)) ] )",
        "(set (reg:DI 18 s2) (reg:DI 64 hi))",
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 23 s7) (reg:SI 2 v0))) (clobber (reg:SI "
        "64 hi)) (clobber (reg:SI 66 accum)) ] )",
        "(set (reg:SI 9 t1) (reg:SI 65 lo))",
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 3 v1) (reg:SI 22 s6))) (clobber (reg:SI "
        "64 hi)) (clobber (reg:SI 66 accum)) ] )",
        "(set (reg:SI 12 t4) (plus:SI (reg:SI 12 t4) (const_int 1)))",
        "(set (reg:SI 13 t5) (plus:SI (reg:SI 13 t5) (const_int 1)))",
        "(set (reg:SI 14 t6) (plus:SI (reg:SI 14 t6) (const_int 1)))",
        "(set (reg:SI 15 t7) (plus:SI (reg:SI 15 t7) (const_int 1)))",
        "(set (reg:SI 24 t8) (plus:SI (reg:SI 24 t8) (const_int 1)))",
        "(parallel[ (set (reg:DI 6 a2) (plus:DI (reg:DI 6 a2) (const_int 7))) (clobber (reg:SI "
        "2 v0)) ] )",
        "(set (reg:SI 8 t0) (reg:SI 65 lo))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };

  // Positive (`-mcpu=r4000`, `imul` ready = 10 >= 6): restores `(subreg:SI (reg:DI 2 v0) 1)`.
  {
    CompilationProfile r4000_prof;
    r4000_prof.optimize_level = 2;
    r4000_prof.c_flags = {"-O2", "-mips2", "-mcpu=r4000"};
    RtlControlFlowGraph cfg = make_muldi3_cfg();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &r4000_prof);
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[0], "(subreg:SI (reg:DI 2 v0) 1)"))
        << cfg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[4], "(subreg:SI (reg:DI 2 v0) 1)"))
        << cfg.FormatSummary();
  }

  // Negative (`-mcpu=r4650`, `imul` ready = 4 < 6): clobber at offset 6 is outside latency shadow.
  {
    CompilationProfile r4650_prof;
    r4650_prof.optimize_level = 2;
    r4650_prof.c_flags = {"-O2", "-mips2", "-mcpu=r4650"};
    RtlControlFlowGraph cfg = make_muldi3_cfg();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &r4650_prof);
    EXPECT_FALSE(absl::StrContains(cfg.rpo_blocks[0].instructions[0], "subreg:SI"))
        << cfg.FormatSummary();
    EXPECT_FALSE(absl::StrContains(cfg.rpo_blocks[0].instructions[4], "subreg:SI"))
        << cfg.FormatSummary();
  }
}

TEST(MipsIdiomUtilsTest, TryFoldMovstrsiTrailingSingleChunkAndConstantAddrPositiveAndNegative) {
  EXPECT_EQ(CountOutputBlockMoveChunks(10, 2, /*gp64=*/false), 3);
  EXPECT_EQ(CountOutputBlockMoveChunks(11, 1, /*gp64=*/false), 5);
  EXPECT_EQ(CountOutputBlockMoveChunks(12, 1, /*gp64=*/false), 3);

  RtlControlFlowGraph cfg;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;

  // 1. Positive vs Negative: trailing single-byte `lb`/`sb` after 4-chunk
  //    10B `movstrsi_internal` coalesces to 11B when contiguous at offset 10,
  //    but does NOT coalesce when at non-contiguous offset 12.
  {
    std::vector<RtlPatternAndNotes> pos = ParseBlockInsns({
        "(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
        "(clobber (reg:SI 2 v0)) (clobber (reg:SI 3 v1)) (clobber (reg:SI 8 t0)) "
        "(clobber (reg:SI 9 t1)) (use (const_int 10)) (use (const_int 1)) (use (const_int 0)) ] )",
        "(set (reg:SI 2 v0) (sign_extend:SI (mem:QI (plus:SI (reg:SI 5 a1) (const_int 10)))))",
        "(set (mem:QI (plus:SI (reg:SI 4 a0) (const_int 10))) (subreg:QI (reg:SI 2 v0) 0))",
    });
    MipsMovstrsiFoldOptions opts;
    EXPECT_TRUE(TryFoldMovstrsiBlockMovesInBlock(cfg, /*b=*/0, opts, &pos));
    ASSERT_EQ(pos.size(), 1u);
    EXPECT_TRUE(absl::StrContains(pos[0].ToGccPrintRtlString(),
                                  "(use (const_int 11)) (use (const_int 1)) (use (const_int 0))"))
        << pos[0].ToGccPrintRtlString();

    std::vector<RtlPatternAndNotes> neg = ParseBlockInsns({
        "(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
        "(clobber (reg:SI 2 v0)) (clobber (reg:SI 3 v1)) (clobber (reg:SI 8 t0)) "
        "(clobber (reg:SI 9 t1)) (use (const_int 10)) (use (const_int 1)) (use (const_int 0)) ] )",
        "(set (reg:SI 2 v0) (sign_extend:SI (mem:QI (plus:SI (reg:SI 5 a1) (const_int 12)))))",
        "(set (mem:QI (plus:SI (reg:SI 4 a0) (const_int 12))) (subreg:QI (reg:SI 2 v0) 0))",
    });
    EXPECT_FALSE(TryFoldMovstrsiBlockMovesInBlock(cfg, /*b=*/0, opts, &neg));
    EXPECT_EQ(neg.size(), 3u);
  }

  // 2. Positive vs Negative (`config/mips/mips.c:2350-2364, 2497-2532`):
  //    dual constant-address `la $5, g_src; la $4, g_dst` + `num_regs=2`
  //    12B batches folds when `allow_constant_addr_movstrsi` is true (`-O1+`),
  //    and does NOT fold when false (`-O0`).
  const std::vector<std::string_view> const_addr_insns = {
      "(set (reg:SI 5 a1) (symbol_ref:SI (\"g_src\")))",
      "(set (reg:SI 4 a0) (symbol_ref:SI (\"g_dst\")))",
      "(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
      "(clobber (reg:SI 2 v0)) (clobber (reg:SI 3 v1)) (clobber (reg:SI 8 t0)) "
      "(clobber (reg:SI 9 t1)) (use (const_int 8)) (use (const_int 1)) (use (const_int 0)) ] )",
      "(parallel[ (set (mem:BLK (plus:SI (reg:SI 4 a0) (const_int 8))) "
      "(mem:BLK (plus:SI (reg:SI 5 a1) (const_int 8)))) "
      "(clobber (reg:SI 2 v0)) (clobber (reg:SI 3 v1)) (clobber (reg:SI 8 t0)) "
      "(clobber (reg:SI 9 t1)) (use (const_int 4)) (use (const_int 1)) (use (const_int 0)) ] )",
  };
  {
    std::vector<RtlPatternAndNotes> pos = ParseBlockInsns(const_addr_insns);
    MipsMovstrsiFoldOptions opts;
    opts.allow_constant_addr_movstrsi = true;
    EXPECT_TRUE(TryFoldMovstrsiBlockMovesInBlock(cfg, /*b=*/0, opts, &pos));
    ASSERT_EQ(pos.size(), 1u);
    const std::string s = pos[0].ToGccPrintRtlString();
    EXPECT_TRUE(absl::StrContains(s, "(mem:BLK (symbol_ref:SI (\"g_dst\")))")) << s;
    EXPECT_TRUE(absl::StrContains(s, "(mem:BLK (symbol_ref:SI (\"g_src\")))")) << s;
    EXPECT_TRUE(absl::StrContains(s, "(clobber (reg:SI 4 a0)) (clobber (reg:SI 5 a1))")) << s;
    EXPECT_TRUE(absl::StrContains(s, "(use (const_int 12)) (use (const_int 1))")) << s;
  }
  {
    std::vector<RtlPatternAndNotes> neg = ParseBlockInsns(const_addr_insns);
    MipsMovstrsiFoldOptions opts;
    opts.allow_constant_addr_movstrsi = false;
    EXPECT_FALSE(TryFoldMovstrsiBlockMovesInBlock(cfg, /*b=*/0, opts, &neg));
    EXPECT_EQ(neg.size(), 4u);
  }

  // 3. Delay-slot trailing single-chunk coalescing pos/neg (`reorg.c`):
  //    - Positive: `return` `SEQUENCE` whose delay slot stores dead `$v0`.
  //    - Negative A: `(use (reg/i:SI 2 v0))` before `return` `SEQUENCE` reads `$v0`.
  //    - Negative B: annulled `SEQUENCE` (`jump_insn/u` or delay-slot `insn/s`).
  {
    MipsMovstrsiFoldOptions opts;
    opts.allow_delay_slot_split_movstrsi = true;

    std::vector<RtlPatternAndNotes> pos_seq = ParseBlockInsns({
        "(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
        "(clobber (reg:SI 2 v0)) (clobber (reg:SI 3 v1)) (clobber (reg:SI 8 t0)) "
        "(clobber (reg:SI 9 t1)) (use (const_int 10)) (use (const_int 1)) (use (const_int 0)) ] )",
        "(set (reg:SI 2 v0) (sign_extend:SI (mem:QI (plus:SI (reg:SI 5 a1) (const_int 10)))))",
        "(sequence[ (jump_insn (return)) "
        "(insn (set (mem:QI (plus:SI (reg:SI 4 a0) (const_int 10))) "
        "(subreg:QI (reg:SI 2 v0) 0))) ] )",
    });
    EXPECT_TRUE(TryFoldMovstrsiBlockMovesInBlock(cfg, /*b=*/0, opts, &pos_seq));
    ASSERT_EQ(pos_seq.size(), 2u);
    EXPECT_TRUE(absl::StrContains(pos_seq[0].ToGccPrintRtlString(),
                                  "(use (const_int 11)) (use (const_int 1)) (use (const_int 1))"))
        << pos_seq[0].ToGccPrintRtlString();

    std::vector<RtlPatternAndNotes> neg_use = ParseBlockInsns({
        "(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
        "(clobber (reg:SI 2 v0)) (clobber (reg:SI 3 v1)) (clobber (reg:SI 8 t0)) "
        "(clobber (reg:SI 9 t1)) (use (const_int 10)) (use (const_int 1)) (use (const_int 0)) ] )",
        "(set (reg:SI 2 v0) (sign_extend:SI (mem:QI (plus:SI (reg:SI 5 a1) (const_int 10)))))",
        "(use (reg/i:SI 2 v0))",
        "(sequence[ (jump_insn (return)) "
        "(insn (set (mem:QI (plus:SI (reg:SI 4 a0) (const_int 10))) "
        "(subreg:QI (reg:SI 2 v0) 0))) ] )",
    });
    EXPECT_FALSE(TryFoldMovstrsiBlockMovesInBlock(cfg, /*b=*/0, opts, &neg_use));
    EXPECT_EQ(neg_use.size(), 4u);

    std::vector<RtlPatternAndNotes> neg_annulled = ParseBlockInsns({
        "(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
        "(clobber (reg:SI 2 v0)) (clobber (reg:SI 3 v1)) (clobber (reg:SI 8 t0)) "
        "(clobber (reg:SI 9 t1)) (use (const_int 10)) (use (const_int 1)) (use (const_int 0)) ] )",
        "(set (reg:SI 2 v0) (sign_extend:SI (mem:QI (plus:SI (reg:SI 5 a1) (const_int 10)))))",
        "(sequence[ (jump_insn/u (return)) "
        "(insn/s (set (mem:QI (plus:SI (reg:SI 4 a0) (const_int 10))) "
        "(subreg:QI (reg:SI 2 v0) 0))) ] )",
    });
    EXPECT_FALSE(TryFoldMovstrsiBlockMovesInBlock(cfg, /*b=*/0, opts, &neg_annulled));
    EXPECT_EQ(neg_annulled.size(), 3u);
  }

  // 4. Single-const 2-insn end-of-block move (`pos + 1 < insns->size()`) and
  //    raw scalar batch width monotonicity (`mips.c:2540-2639`).
  {
    MipsMovstrsiFoldOptions opts;
    opts.allow_constant_addr_movstrsi = true;

    std::vector<RtlPatternAndNotes> end_of_blk = ParseBlockInsns({
        "(set (reg:SI 5 a1) (symbol_ref:SI (\"g_src\")))",
        "(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
        "(clobber (reg:SI 2 v0)) (clobber (reg:SI 3 v1)) (clobber (reg:SI 8 t0)) "
        "(clobber (reg:SI 9 t1)) (use (const_int 12)) (use (const_int 4)) (use (const_int 0)) ] )",
    });
    EXPECT_TRUE(TryFoldMovstrsiBlockMovesInBlock(cfg, /*b=*/0, opts, &end_of_blk));
    ASSERT_EQ(end_of_blk.size(), 1u);
    const std::string s = end_of_blk[0].ToGccPrintRtlString();
    EXPECT_TRUE(
        absl::StrContains(s, "(mem:BLK (reg:SI 4 a0)) (mem:BLK (symbol_ref:SI (\"g_src\")))"))
        << s;
    EXPECT_TRUE(absl::StrContains(s, "(clobber (reg:SI 5 a1))")) << s;

    // Non-monotonic raw widths (`lb` at 0, `lb` at 1, `lh` at 2) must NOT fold.
    std::vector<RtlPatternAndNotes> non_mono = ParseBlockInsns({
        "(set (reg:SI 5 a1) (symbol_ref:SI (\"g_src\")))",
        "(set (reg:SI 2 v0) (sign_extend:SI (mem:QI (reg:SI 5 a1))))",
        "(set (reg:SI 3 v1) (sign_extend:SI (mem:QI (plus:SI (reg:SI 5 a1) (const_int 1)))))",
        "(set (reg:SI 8 t0) (sign_extend:SI (mem:HI (plus:SI (reg:SI 5 a1) (const_int 2)))))",
        "(set (mem:QI (reg:SI 4 a0)) (subreg:QI (reg:SI 2 v0) 0))",
        "(set (mem:QI (plus:SI (reg:SI 4 a0) (const_int 1))) (subreg:QI (reg:SI 3 v1) 0))",
        "(set (mem:HI (plus:SI (reg:SI 4 a0) (const_int 2))) (subreg:HI (reg:SI 8 t0) 0))",
    });
    EXPECT_FALSE(TryFoldMovstrsiBlockMovesInBlock(cfg, /*b=*/0, opts, &non_mono));
    EXPECT_EQ(non_mono.size(), 7u);
  }

  // 5. `allow_speculative_call_arg_clobber` positive & negative contrast:
  //    a 4-word move clobbering `$a2/$a3` before `$a0` overwrite + `CALL_INSN`
  //    folds only when `allow_speculative_call_arg_clobber` is true AND `$a2/$a3`
  //    are not genuinely read before the call.
  {
    const std::vector<std::string_view> call_arg_insns = {
        "(set (reg:SI 2 v0) (mem:SI (reg:SI 9 t1)))",
        "(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 9 t1) (const_int 4))))",
        "(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 9 t1) (const_int 8))))",
        "(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 9 t1) (const_int 12))))",
        "(set (mem:SI (reg:SI 8 t0)) (reg:SI 2 v0))",
        "(set (mem:SI (plus:SI (reg:SI 8 t0) (const_int 4))) (reg:SI 3 v1))",
        "(set (mem:SI (plus:SI (reg:SI 8 t0) (const_int 8))) (reg:SI 6 a2))",
        "(set (mem:SI (plus:SI (reg:SI 8 t0) (const_int 12))) (reg:SI 7 a3))",
        "(set (reg:SI 4 a0) (const_int 1))",
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"sink\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )",
    };
    std::vector<RtlPatternAndNotes> pos_spec = ParseBlockInsns(call_arg_insns);
    MipsMovstrsiFoldOptions opts_on;
    opts_on.allow_speculative_call_arg_clobber = true;
    EXPECT_TRUE(TryFoldMovstrsiBlockMovesInBlock(cfg, /*b=*/0, opts_on, &pos_spec));
    ASSERT_EQ(pos_spec.size(), 3u);
    EXPECT_TRUE(absl::StrContains(pos_spec[0].ToGccPrintRtlString(),
                                  "(use (const_int 16)) (use (const_int 4)) (use (const_int 0))"))
        << pos_spec[0].ToGccPrintRtlString();

    std::vector<RtlPatternAndNotes> neg_flag_off = ParseBlockInsns(call_arg_insns);
    MipsMovstrsiFoldOptions opts_off;
    opts_off.allow_speculative_call_arg_clobber = false;
    EXPECT_FALSE(TryFoldMovstrsiBlockMovesInBlock(cfg, /*b=*/0, opts_off, &neg_flag_off));
    EXPECT_EQ(neg_flag_off.size(), 10u);

    std::vector<RtlPatternAndNotes> neg_real_read = ParseBlockInsns({
        "(set (reg:SI 2 v0) (mem:SI (reg:SI 9 t1)))",
        "(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 9 t1) (const_int 4))))",
        "(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 9 t1) (const_int 8))))",
        "(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 9 t1) (const_int 12))))",
        "(set (mem:SI (reg:SI 8 t0)) (reg:SI 2 v0))",
        "(set (mem:SI (plus:SI (reg:SI 8 t0) (const_int 4))) (reg:SI 3 v1))",
        "(set (mem:SI (plus:SI (reg:SI 8 t0) (const_int 8))) (reg:SI 6 a2))",
        "(set (mem:SI (plus:SI (reg:SI 8 t0) (const_int 12))) (reg:SI 7 a3))",
        "(set (reg:SI 4 a0) (reg:SI 6 a2))",
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"sink\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )",
    });
    EXPECT_FALSE(TryFoldMovstrsiBlockMovesInBlock(cfg, /*b=*/0, opts_on, &neg_real_read));
    EXPECT_EQ(neg_real_read.size(), 10u);
  }
}

TEST(MipsIdiomUtilsTest, TryFoldGp32DiWitnessedIdiomsSkipsO32CallerSavePairSlots) {
  RtlControlFlowGraph cfg;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  const absl::btree_set<int> empty_set;
  const MipsWitnessedDiFoldOptions opts;

  // Negative (`caller-save.c:283, 687` O32 `MOVE_MAX / UNITS_PER_WORD == 1`):
  // caller-saved `$t0:$t1` and `$t2:$t3` (with delay-slot `$t3` save) saved
  // before a `CALL_INSN` and restored into the same registers after must NOT
  // coalesce into `(mem:DI ...)`.
  {
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {ParseBlockInsns({
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 8 t0))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 9 t1))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 10 t2))",
        "(sequence[ (call_insn (parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI "
        "(\"helper\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )) "
        "(insn (set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 11 t3))) ] )",
        "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))))",
        "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))",
        "(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))",
        "(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))",
    })};
    EXPECT_FALSE(
        TryFoldGp32DiWitnessedIdioms(cfg, /*frame_size=*/64, empty_set, empty_set, opts, &blocks));
    EXPECT_EQ(blocks[0].size(), 8u);
  }

  // Positive contrast: the same `sp+32/36` store pair in a block with NO call
  // is a genuine `movdi_internal` spill and DOES fold into `(mem:DI ...)`.
  {
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {ParseBlockInsns({
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 8 t0))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 9 t1))",
        "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))))",
        "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))",
    })};
    EXPECT_TRUE(
        TryFoldGp32DiWitnessedIdioms(cfg, /*frame_size=*/64, empty_set, empty_set, opts, &blocks));
    ASSERT_EQ(blocks[0].size(), 2u);
    EXPECT_TRUE(absl::StrContains(blocks[0][0].ToGccPrintRtlString(),
                                  "(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))) "
                                  "(reg:DI 8 t0))"))
        << blocks[0][0].ToGccPrintRtlString();
    EXPECT_TRUE(absl::StrContains(blocks[0][1].ToGccPrintRtlString(),
                                  "(set (reg:DI 8 t0) "
                                  "(mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))))"))
        << blocks[0][1].ToGccPrintRtlString();
  }
}

TEST(MipsIdiomUtilsTest, TryFoldGp32DiMultiInsnIdiomsAcceptsZeroLowShiftForShift32) {
  RtlControlFlowGraph cfg;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;

  // Positive 1 (`config/mips/mips.md:3756-3770` `ashldi3_internal2`, `k_lo == 0` -> `amt == 32`).
  {
    std::vector<RtlPatternAndNotes> insns = ParseBlockInsns({
        "(set (reg:SI 4 a0) (ashift:SI (reg:SI 7 a3) (const_int 0)))",
        "(set (reg:SI 5 a1) (const_int 0))",
    });
    EXPECT_TRUE(TryFoldGp32DiMultiInsnIdiomsInBlock(cfg, /*b=*/0, /*gp64=*/false, &insns));
    ASSERT_EQ(insns.size(), 1u);
    EXPECT_TRUE(absl::StrContains(insns[0].ToGccPrintRtlString(),
                                  "(set (reg:DI 4 a0) (ashift:DI (reg:DI 6 a2) (const_int 32)))"))
        << insns[0].ToGccPrintRtlString();
  }

  // Positive 2 (`config/mips/mips.md:4208-4222` `lshrdi3_internal2`, `k_lo == 0` -> `amt == 32`).
  {
    std::vector<RtlPatternAndNotes> insns = ParseBlockInsns({
        "(set (reg:SI 5 a1) (lshiftrt:SI (reg:SI 6 a2) (const_int 0)))",
        "(set (reg:SI 4 a0) (const_int 0))",
    });
    EXPECT_TRUE(TryFoldGp32DiMultiInsnIdiomsInBlock(cfg, /*b=*/0, /*gp64=*/false, &insns));
    ASSERT_EQ(insns.size(), 1u);
    EXPECT_TRUE(absl::StrContains(insns[0].ToGccPrintRtlString(),
                                  "(set (reg:DI 4 a0) (lshiftrt:DI (reg:DI 6 a2) (const_int 32)))"))
        << insns[0].ToGccPrintRtlString();
  }

  // Negative: non-zero low/high partner immediate (`const_int 1`) must NOT fold.
  {
    std::vector<RtlPatternAndNotes> neg_ashl = ParseBlockInsns({
        "(set (reg:SI 4 a0) (ashift:SI (reg:SI 7 a3) (const_int 0)))",
        "(set (reg:SI 5 a1) (const_int 1))",
    });
    EXPECT_FALSE(TryFoldGp32DiMultiInsnIdiomsInBlock(cfg, /*b=*/0, /*gp64=*/false, &neg_ashl));
    EXPECT_EQ(neg_ashl.size(), 2u);

    std::vector<RtlPatternAndNotes> neg_lshr = ParseBlockInsns({
        "(set (reg:SI 5 a1) (lshiftrt:SI (reg:SI 6 a2) (const_int 0)))",
        "(set (reg:SI 4 a0) (const_int 1))",
    });
    EXPECT_FALSE(TryFoldGp32DiMultiInsnIdiomsInBlock(cfg, /*b=*/0, /*gp64=*/false, &neg_lshr));
    EXPECT_EQ(neg_lshr.size(), 2u);
  }
}

TEST(MipsIdiomUtilsTest, RestoreNoConflictExtendZeroExtSrcOverwritePrologueHoistMuldi3AndRealign) {
  const CompilationProfile mips2_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  // Part 1 (`TryMatchExtendHighWordFill` + `RestoreMuldi3SubregOperandsInBlock`):
  // a `zero_extend:DI` (`hi = const_int 0`) whose `src_reg` (`$v0`) is overwritten
  // between `lo` and `hi` and whose destination (`$s0:$s1`) feeds a 32-bit `muldi3`
  // sequence wraps `muldi3` operands in `(subreg:SI (reg:DI 16 s0) 0/1)` and
  // inserts `(clobber (reg:DI 16 s0))` (positive); a `sign_extend:DI` whose `hi`
  // still reads the overwritten `$v0` does NOT match (negative).
  auto build_ext_muldi3 = [](bool is_zero_ext) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 2 v0) (mem/u:SI (reg:SI 6 a2)))",
        "(set (reg:SI 17 s1) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        "(set (reg:SI 2 v0) (mem/u:SI (plus:SI (reg:SI 6 a2) (const_int 4))))",
        is_zero_ext ? "(set (reg:SI 16 s0) (const_int 0))"
                    : "(set (reg:SI 16 s0) (ashiftrt:SI (reg:SI 2 v0) (const_int 31)))",
        "(parallel[ (set (reg:DI 64 hi) (mult:DI (zero_extend:DI (reg:SI 17 s1)) "
        "(zero_extend:DI (reg:SI 9 t1)))) (clobber (reg:SI 66 accum)) ] )",
        "(set (reg:DI 12 t4) (reg:DI 64 hi))",
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 17 s1) (reg:SI 8 t0))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )",
        "(set (reg:SI 4 a0) (reg:SI 65 lo))",
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 9 t1) (reg:SI 16 s0))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )",
        "(set (reg:SI 5 a1) (reg:SI 65 lo))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };
  {
    RtlControlFlowGraph pos = build_ext_muldi3(/*is_zero_ext=*/true);
    RestoreNoConflictExtendClobbers(&pos, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &mips2_o2);
    const std::string s = pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(s, "(clobber (reg:DI 16 s0))")) << s;
    EXPECT_TRUE(absl::StrContains(s, "(subreg:SI (reg:DI 16 s0) 1)")) << s;
    EXPECT_TRUE(absl::StrContains(s, "(subreg:SI (reg:DI 16 s0) 0)")) << s;
  }
  {
    RtlControlFlowGraph neg = build_ext_muldi3(/*is_zero_ext=*/false);
    RestoreNoConflictExtendClobbers(&neg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &mips2_o2);
    const std::string s = neg.FormatSummary();
    EXPECT_FALSE(absl::StrContains(s, "(clobber (reg:DI 16 s0))")) << s;
    EXPECT_FALSE(absl::StrContains(s, "(subreg:SI (reg:DI 16 s0)")) << s;
  }

  // Part 2 (`ComputeClobberInsertPos` callee-saved prologue hoist, `mips.c:4891-5063`):
  // when a higher-numbered callee-saved GPR prologue save (`$s7`/`$s6`) follows
  // `sw $s3`/`sw $s2`, `(clobber (reg:DI 18 s2))` hoists immediately after
  // `sw $s2` (positive); without a higher callee-saved prologue save (negative),
  // it stays after the unrelated `andi`.
  auto build_prologue_hoist = [](bool include_higher_callee_save) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -56)))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 19 s3))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 18 s2))",
    };
    if (include_higher_callee_save) {
      cfg.rpo_blocks[0].instructions.push_back(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 23 s7))");
      cfg.rpo_blocks[0].instructions.push_back(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 22 s6))");
    }
    cfg.rpo_blocks[0].instructions.push_back(
        "(set (reg:SI 7 a3) (and:SI (reg:SI 7 a3) "
        "(const_int 15)))");
    cfg.rpo_blocks[0].instructions.push_back("(set (reg:SI 19 s3) (reg:SI 2 v0))");
    cfg.rpo_blocks[0].instructions.push_back(
        "(set (reg:SI 18 s2) (ashiftrt:SI (reg:SI 2 v0) (const_int 31))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    cfg.rpo_blocks[0].instructions.push_back(
        "(set (reg/i:DI 2 v0) (ior:DI (reg:DI 18 s2) (reg:DI 20 s4)))");
    cfg.rpo_blocks[0].instructions.push_back("(use (reg/i:DI 2 v0))");
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };
  {
    RtlControlFlowGraph pos = build_prologue_hoist(/*include_higher_callee_save=*/true);
    RestoreNoConflictExtendClobbers(&pos, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &mips2_o2);
    ASSERT_GE(pos.rpo_blocks[0].instructions.size(), 5u);
    // Placed right after `sw $s2` (`[2]`), ahead of `sw $s7` (`[4]`).
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[0].instructions[3], "(clobber (reg:DI 18 s2))"))
        << pos.FormatSummary();
  }
  {
    RtlControlFlowGraph neg = build_prologue_hoist(/*include_higher_callee_save=*/false);
    RestoreNoConflictExtendClobbers(&neg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &mips2_o2);
    const auto& ins = neg.rpo_blocks[0].instructions;
    auto clob_it = std::find_if(ins.begin(), ins.end(), [](const std::string& s) {
      return absl::StrContains(s, "(clobber (reg:DI 18 s2))");
    });
    auto and_it = std::find_if(ins.begin(), ins.end(), [](const std::string& s) {
      return absl::StrContains(s, "(and:SI");
    });
    ASSERT_NE(clob_it, ins.end());
    ASSERT_NE(and_it, ins.end());
    EXPECT_GT(clob_it - ins.begin(), and_it - ins.begin()) << neg.FormatSummary();
  }

  // Part 3 (`RealignNoConflictClobbersForSched2`): blocks still containing
  // `(sequence ...)` are untouched (negative), whereas unwrapped post-`sched2`
  // blocks with a misplaced `(clobber (reg:DI ...)) (REG_LIBCALL)` move only
  // the invisible clobber without altering any visible instruction order.
  {
    RtlControlFlowGraph seq_cfg;
    seq_cfg.pass = RtlPassKind::kDbr;
    seq_cfg.rpo_blocks.resize(1);
    seq_cfg.rpo_blocks[0].id = 0;
    seq_cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 16 s0))",
        "(clobber (reg:DI 10 t2)) (insn_list:REG_LIBCALL (nil))",
        "(sequence[ (jump_insn (return)) (insn (set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) "
        "(const_int 32)))) ] )",
    };
    seq_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const std::vector<std::string> before = seq_cfg.rpo_blocks[0].instructions;
    RealignNoConflictClobbersForSched2(&seq_cfg, /*gp64=*/false, /*fp64=*/false, &mips2_o2);
    EXPECT_EQ(seq_cfg.rpo_blocks[0].instructions, before);

    // Positive: unwrapped post-`sched2` MIPS1 block with misplaced
    // `(clobber (reg:DI 10 t2)) (REG_LIBCALL)` right before `(subreg:SI ...)`
    // relocates ONLY the invisible clobber into the memory-unit blockage slot
    // ahead of `sw $s1`/`sw $s0` without altering any visible instruction order.
    const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
    RtlControlFlowGraph pos_cfg;
    pos_cfg.pass = RtlPassKind::kJump2;
    pos_cfg.rpo_blocks.resize(1);
    pos_cfg.rpo_blocks[0].id = 0;
    pos_cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 32)))",
        "(set (reg:SI 2 v0) (mem/u:SI (reg:SI 6 a2)))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 17 s1))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 16 s0))",
        "(clobber (reg:DI 10 t2)) (insn_list:REG_LIBCALL (nil))",
        "(set (subreg:SI (reg:DI 10 t2) 1) (reg:SI 2 v0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil))",
        "(set (subreg:SI (reg:DI 10 t2) 0) (const_int 0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil))",
        "(set (reg/i:DI 2 v0) (reg:DI 10 t2)) (expr_list:REG_DEAD (reg:DI 10 t2) (nil))",
        "(use (reg/i:DI 2 v0))",
    };
    pos_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RealignNoConflictClobbersForSched2(&pos_cfg, /*gp64=*/false, /*fp64=*/false, &mips1_o2);
    EXPECT_FALSE(
        absl::StrContains(pos_cfg.rpo_blocks[0].instructions[4], "(clobber (reg:DI 10 t2))"))
        << pos_cfg.FormatSummary();
    EXPECT_TRUE(
        absl::StrContains(pos_cfg.rpo_blocks[0].instructions[2], "(clobber (reg:DI 10 t2))") ||
        absl::StrContains(pos_cfg.rpo_blocks[0].instructions[1], "(clobber (reg:DI 10 t2))"))
        << pos_cfg.FormatSummary();

    // Flagged `(clobber (reg/v:DI ...))` and `(clobber (mem/s:DI ...))` must be
    // handled cleanly by the structured `RtlExpr` AST check (never skipped by
    // unflagged substring filters).
    RtlControlFlowGraph flagged_reg_cfg = pos_cfg;
    flagged_reg_cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 32)))",
        "(set (reg:SI 2 v0) (mem/u:SI (reg:SI 6 a2)))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 17 s1))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 16 s0))",
        "(clobber (reg/v:DI 10 t2)) (insn_list:REG_LIBCALL (nil))",
        "(set (subreg:SI (reg/v:DI 10 t2) 1) (reg:SI 2 v0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil))",
        "(set (subreg:SI (reg/v:DI 10 t2) 0) (const_int 0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil))",
        "(set (reg/i:DI 2 v0) (reg/v:DI 10 t2)) (expr_list:REG_DEAD (reg/v:DI 10 t2) (nil))",
        "(use (reg/i:DI 2 v0))",
    };
    flagged_reg_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RealignNoConflictClobbersForSched2(&flagged_reg_cfg, /*gp64=*/false, /*fp64=*/false, &mips1_o2);
    EXPECT_FALSE(absl::StrContains(flagged_reg_cfg.rpo_blocks[0].instructions[4],
                                   "(clobber (reg/v:DI 10 t2))"))
        << flagged_reg_cfg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(flagged_reg_cfg.rpo_blocks[0].instructions[2],
                                  "(clobber (reg/v:DI 10 t2))") ||
                absl::StrContains(flagged_reg_cfg.rpo_blocks[0].instructions[1],
                                  "(clobber (reg/v:DI 10 t2))"))
        << flagged_reg_cfg.FormatSummary();

    RtlControlFlowGraph flagged_mem_cfg;
    flagged_mem_cfg.pass = RtlPassKind::kJump2;
    flagged_mem_cfg.sideband.frame_pointer_needed = true;
    flagged_mem_cfg.rpo_blocks.resize(1);
    flagged_mem_cfg.rpo_blocks[0].id = 0;
    flagged_mem_cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 2 v0) (mem/s/u:SI (reg:SI 4 a0)))",
        "(clobber (mem/s:DI (plus:SI (reg:SI 30 $fp) (const_int 16))))",
        "(set (reg:SI 3 v1) (const_int 1))",
        "(set (mem/s:QI (reg:SI 5 a1)) (subreg:QI (reg:SI 2 v0) 0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        "(set (reg/i:SI 2 v0) (reg:SI 3 v1))",
        "(use (reg/i:SI 2 v0))",
    };
    flagged_mem_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const std::vector<std::string> mem_before = flagged_mem_cfg.rpo_blocks[0].instructions;
    RealignNoConflictClobbersForSched2(&flagged_mem_cfg, /*gp64=*/false, /*fp64=*/false, &mips1_o2);
    EXPECT_EQ(flagged_mem_cfg.rpo_blocks[0].instructions.size(), mem_before.size());
    EXPECT_NE(flagged_mem_cfg.rpo_blocks[0].instructions[1], mem_before[1])
        << flagged_mem_cfg.FormatSummary();
  }
}

TEST(MipsIdiomUtilsTest, RestoreNoConflictExtendMemSourcedZeroExtendPositiveAndNegative) {
  // Mirrors `optabs.c:2429-2526` + `reload1.c:1980-1988`: a `zero_extendsidi2`
  // whose low word loads from a non-volatile `MEM` spill slot (`[sp+60]`) and
  // whose high word zeroes the paired register (`const_int 0`) restores
  // `(clobber (reg:DI dh)) (REG_LIBCALL)` + `(subreg:SI (reg:DI dh) 1/0)` when
  // consumed as `DImode` (positive), but NOT when the `MEM` is volatile or when
  // the pair is never consumed as `DImode` (negatives).
  const CompilationProfile mips2_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](bool volatile_mem, bool consumed_as_di) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -80)))",
        volatile_mem ? "(set (reg:SI 7 a3) (mem/v:SI (plus:SI (reg:SI 29 sp) (const_int 60))))"
                     : "(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))",
        "(set (reg:SI 6 a2) (const_int 0))",
        consumed_as_di ? "(set (reg/i:DI 2 v0) (ior:DI (reg:DI 2 v0) (reg:DI 6 a2)))"
                       : "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 7 a3) (const_int 1)))",
        consumed_as_di ? "(use (reg/i:DI 2 v0))" : "(use (reg/i:SI 2 v0))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &mips2_o2);
    return cfg.FormatSummary();
  };

  const std::string pos = run_case(/*volatile_mem=*/false, /*consumed_as_di=*/true);
  EXPECT_TRUE(absl::StrContains(pos, "(clobber (reg:DI 6 a2)) (insn_list:REG_LIBCALL (nil))"))
      << pos;
  EXPECT_TRUE(absl::StrContains(
      pos, "(set (subreg:SI (reg:DI 6 a2) 1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))"))
      << pos;
  EXPECT_TRUE(absl::StrContains(pos, "(set (subreg:SI (reg:DI 6 a2) 0) (const_int 0))")) << pos;

  const std::string neg_vol = run_case(/*volatile_mem=*/true, /*consumed_as_di=*/true);
  EXPECT_FALSE(absl::StrContains(neg_vol, "(clobber (reg:DI 6 a2))")) << neg_vol;
  EXPECT_FALSE(absl::StrContains(neg_vol, "(subreg:SI (reg:DI 6 a2)")) << neg_vol;

  const std::string neg_unconsumed = run_case(/*volatile_mem=*/false, /*consumed_as_di=*/false);
  EXPECT_FALSE(absl::StrContains(neg_unconsumed, "(clobber (reg:DI 6 a2))")) << neg_unconsumed;
  EXPECT_FALSE(absl::StrContains(neg_unconsumed, "(subreg:SI (reg:DI 6 a2)")) << neg_unconsumed;
}

TEST(MipsIdiomUtilsTest,
     RestoreNoConflictExtendQiZeroExtendAndSubregDiConsumerPositiveAndNegative) {
  // Mirrors `optabs.c:2429-2526`: (1) `FindNoConflictExtendMatch` matches
  // `(set (reg:SI dl) (zero_extend:SI (reg:QI src)))` + `(set (reg:SI dh) 0)`
  // when consumed via `(subreg:SI (reg:DI dh) 1)` (`ExprReadsExplicitDiReg`
  // recognizes subreg reads of `reg:DI`) (positive); (2) when the zero high
  // word precedes `i` and `i` reads `dh` (`j < i && read_regs.Test(dh)`),
  // folding is rejected (negative 1); (3) when `(subreg:SI (reg:DI dh) 1)` is
  // only a SET destination, not a read, no `NO_CONFLICT` block is formed
  // (negative 2).
  const CompilationProfile mips2_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](std::vector<std::string> insns) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = std::move(insns);
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &mips2_o2);
    return cfg.FormatSummary();
  };

  const std::string pos = run_case({
      "(set (reg:SI 7 a3) (zero_extend:SI (reg:QI 7 a3)))",
      "(set (reg:SI 6 a2) (const_int 0))",
      "(set (reg/i:SI 2 v0) (plus:SI (subreg:SI (reg:DI 6 a2) 1) (const_int 1)))",
      "(use (reg/i:SI 2 v0))",
  });
  EXPECT_TRUE(absl::StrContains(pos, "(clobber (reg:DI 6 a2)) (insn_list:REG_LIBCALL (nil))"))
      << pos;
  EXPECT_LT(pos.find("(clobber (reg:DI 6 a2))"),
            pos.find("(set (reg:SI 7 a3) (zero_extend:SI (reg:QI 7 a3)))"))
      << pos;

  const std::string neg_clob_src = run_case({
      "(set (reg:SI 6 a2) (const_int 0))",
      "(set (reg:SI 7 a3) (zero_extend:SI (reg:QI 6 a2)))",
      "(set (reg/i:DI 2 v0) (ior:DI (reg:DI 2 v0) (reg:DI 6 a2)))",
      "(use (reg/i:DI 2 v0))",
  });
  EXPECT_FALSE(absl::StrContains(neg_clob_src, "(clobber (reg:DI 6 a2))")) << neg_clob_src;

  const std::string neg_write_only_subreg = run_case({
      "(set (reg:SI 7 a3) (zero_extend:SI (reg:QI 10 t2)))",
      "(set (reg:SI 6 a2) (const_int 0))",
      "(set (subreg:SI (reg:DI 6 a2) 1) (reg:SI 4 a0))",
      "(use (reg/i:SI 2 v0))",
  });
  EXPECT_FALSE(absl::StrContains(neg_write_only_subreg, "(clobber (reg:DI 6 a2))"))
      << neg_write_only_subreg;
}

TEST(MipsIdiomUtilsTest, FoldMipsDiSignZeroExtendsResolvesSubwordShiftSignBitOrigin) {
  const CompilationProfile mips2_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](std::vector<std::string> insns) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = std::move(insns);
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &mips2_o2);
    return cfg.FormatSummary();
  };

  // Positive: sign-extending a narrowed `QImode` value via `ashift 24` ->
  // `ashiftrt 24` -> `ashiftrt 31` onto a `DImode` pair wraps the `SUBREG`
  // word writes and emits `(clobber (reg:DI 8 t0)) (REG_LIBCALL)`.
  const std::string pos = run_case({
      "(set (reg:SI 11 t3) (ashift:SI (subreg:SI (reg:QI 10 t2) 0) (const_int 24)))",
      "(set (reg:SI 9 t1) (ashiftrt:SI (reg:SI 11 t3) (const_int 24)))",
      "(set (reg:SI 8 t0) (ashiftrt:SI (reg:SI 11 t3) (const_int 31)))",
      "(set (reg/i:DI 2 v0) (plus:DI (reg:DI 4 a0) (reg:DI 8 t0)))",
      "(use (reg/i:DI 2 v0))",
  });
  EXPECT_TRUE(absl::StrContains(pos, "(clobber (reg:DI 8 t0))")) << pos;
  EXPECT_TRUE(absl::StrContains(pos, "(set (subreg:SI (reg:DI 8 t0) 1)")) << pos;
  EXPECT_TRUE(absl::StrContains(pos, "(set (subreg:SI (reg:DI 8 t0) 0)")) << pos;

  // Negative: when the shift temp is overwritten before `ashiftrt 31`, the
  // high word does not share the same sign-bit origin and must not fold.
  const std::string neg = run_case({
      "(set (reg:SI 11 t3) (ashift:SI (subreg:SI (reg:QI 10 t2) 0) (const_int 24)))",
      "(set (reg:SI 9 t1) (ashiftrt:SI (reg:SI 11 t3) (const_int 24)))",
      "(set (reg:SI 11 t3) (plus:SI (reg:SI 11 t3) (const_int 1)))",
      "(set (reg:SI 8 t0) (ashiftrt:SI (reg:SI 11 t3) (const_int 31)))",
      "(set (reg/i:DI 2 v0) (plus:DI (reg:DI 4 a0) (reg:DI 8 t0)))",
      "(use (reg/i:DI 2 v0))",
  });
  EXPECT_FALSE(absl::StrContains(neg, "(clobber (reg:DI 8 t0))")) << neg;
}

TEST(MipsIdiomUtilsTest, ResolveSignBitOriginTracesSpillAndCopyAndAbortsOnOverlap) {
  const CompilationProfile mips2_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](std::vector<std::string> insns) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = std::move(insns);
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &mips2_o2);
    return cfg.FormatSummary();
  };

  auto build_spill_case = [](std::optional<std::string> intervening_store) {
    std::vector<std::string> insns = {
        "(set (reg:SI 11 t3) (ashift:SI (subreg:SI (reg:QI 10 t2) 0) (const_int 24)))",
        "(set (reg:SI 12 t4) (ashiftrt:SI (reg:SI 11 t3) (const_int 24)))",
        "(set (reg:SI 13 t5) (reg:SI 12 t4))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 13 t5))",
    };
    if (intervening_store.has_value()) {
      insns.push_back(*std::move(intervening_store));
    }
    insns.push_back("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    insns.push_back("(set (reg:SI 8 t0) (ashiftrt:SI (reg:SI 11 t3) (const_int 31)))");
    insns.push_back("(set (reg/i:DI 2 v0) (plus:DI (reg:DI 4 a0) (reg:DI 8 t0)))");
    insns.push_back("(use (reg/i:DI 2 v0))");
    return insns;
  };

  // Positive 1: traces CSE'd `ashiftrt 24` through reg copy and `[sp + 36]`
  // spill slot past a disjoint `[sp + 40]` stack store.
  const std::string pos_spill = run_case(
      build_spill_case("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 4 a0))"));
  EXPECT_TRUE(absl::StrContains(pos_spill, "(clobber (reg:DI 8 t0))")) << pos_spill;
  EXPECT_TRUE(absl::StrContains(pos_spill, "(set (subreg:SI (reg:DI 8 t0) 1)")) << pos_spill;
  EXPECT_TRUE(absl::StrContains(pos_spill, "(set (subreg:SI (reg:DI 8 t0) 0)")) << pos_spill;

  // Positive 2: traces CSE'd `ashiftrt 16` across pure register copies.
  const std::string pos_copy = run_case({
      "(set (reg:SI 11 t3) (ashift:SI (subreg:SI (reg:HI 10 t2) 0) (const_int 16)))",
      "(set (reg:SI 12 t4) (ashiftrt:SI (reg:SI 11 t3) (const_int 16)))",
      "(set (reg:SI 13 t5) (reg:SI 12 t4))",
      "(set (reg:SI 9 t1) (reg:SI 13 t5))",
      "(set (reg:SI 8 t0) (ashiftrt:SI (reg:SI 11 t3) (const_int 31)))",
      "(set (reg/i:DI 2 v0) (plus:DI (reg:DI 4 a0) (reg:DI 8 t0)))",
      "(use (reg/i:DI 2 v0))",
  });
  EXPECT_TRUE(absl::StrContains(pos_copy, "(clobber (reg:DI 8 t0))")) << pos_copy;

  // Negative 1: overlapping `mem:DI [sp + 32]` overwrites `[sp + 36]`.
  const std::string neg_di_overlap = run_case(
      build_spill_case("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:DI 4 a0))"));
  EXPECT_FALSE(absl::StrContains(neg_di_overlap, "(clobber (reg:DI 8 t0))")) << neg_di_overlap;

  // Negative 2: overlapping `mem:SI [sp + 36]` overwrites the spilled value.
  const std::string neg_si_overwrite = run_case(
      build_spill_case("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 4 a0))"));
  EXPECT_FALSE(absl::StrContains(neg_si_overwrite, "(clobber (reg:DI 8 t0))")) << neg_si_overwrite;

  // Negative 3: overlapping `mem:HI [sp + 38]` partially overwrites `[sp + 36]`.
  const std::string neg_hi_overlap = run_case(
      build_spill_case("(set (mem:HI (plus:SI (reg:SI 29 sp) (const_int 38))) (reg:HI 4 a0))"));
  EXPECT_FALSE(absl::StrContains(neg_hi_overlap, "(clobber (reg:DI 8 t0))")) << neg_hi_overlap;

  // Negative 4: non-`$sp` aliasing `MEM` store aborts stack-slot tracing.
  const std::string neg_non_sp_mem =
      run_case(build_spill_case("(set (mem:SI (reg:SI 4 a0)) (reg:SI 5 a1))"));
  EXPECT_FALSE(absl::StrContains(neg_non_sp_mem, "(clobber (reg:DI 8 t0))")) << neg_non_sp_mem;
}

TEST(MipsIdiomUtilsTest, RestoreNoConflictExtendClobbersHoistsAheadOfSubwordSignExtendStackReload) {
  const CompilationProfile mips2_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto run_case = [&](bool stack_load, bool intervening_a0_read, bool runs_sched2) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    RtlBasicBlock bb;
    bb.id = 0;
    const std::string mem =
        stack_load ? "(mem:QI (plus:SI (reg:SI 29 sp) (const_int 23)))" : "(mem:QI (reg:SI 16 s0))";
    bb.AddPatternOnly(absl::StrCat("(set ", mem, " (reg:QI 4 a0))"));
    bb.AddPatternOnly(absl::StrCat("(set (reg:QI 11 t3) ", mem, ")"));
    bb.AddPatternOnly(intervening_a0_read
                          ? "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))"
                          : "(set (reg:SI 8 t0) (const_int 1))");
    bb.AddPatternOnly(
        "(set (reg:SI 2 v0) (ashift:SI (subreg:SI (reg:QI 11 t3) 0) (const_int 24)))");
    bb.AddPatternOnly("(set (reg:SI 5 a1) (ashiftrt:SI (reg:SI 2 v0) (const_int 24)))");
    bb.AddPatternOnly("(set (reg:SI 4 a0) (ashiftrt:SI (reg:SI 2 v0) (const_int 31)))");
    bb.AddPatternOnly("(set (reg/i:DI 2 v0) (plus:DI (reg:DI 14 t6) (reg:DI 4 a0)))");
    bb.AddPatternOnly("(use (reg/i:DI 2 v0))");
    bb.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(bb)};
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, runs_sched2, &mips2_o2);
    return cfg.FormatSummary();
  };

  // Positive: under `runs_sched2 = true`, the `(clobber (reg:DI 4 a0))` hoists
  // ahead of the hoisted stack-slot reload `(set (reg:QI 11 t3) (mem:QI [sp+23]))`.
  const std::string pos =
      run_case(/*stack_load=*/true, /*intervening_a0_read=*/false, /*runs_sched2=*/true);
  const size_t pos_clob = pos.find("(clobber (reg:DI 4 a0))");
  const size_t pos_load = pos.find("(set (reg:QI 11 t3) (mem:QI");
  ASSERT_NE(pos_clob, std::string::npos) << pos;
  ASSERT_NE(pos_load, std::string::npos) << pos;
  EXPECT_LT(pos_clob, pos_load) << pos;

  // Negative 1: non-stack `MEM` load must not hoist the clobber ahead of the load.
  const std::string neg_non_stack =
      run_case(/*stack_load=*/false, /*intervening_a0_read=*/false, /*runs_sched2=*/true);
  const size_t ns_clob = neg_non_stack.find("(clobber (reg:DI 4 a0))");
  const size_t ns_load = neg_non_stack.find("(set (reg:QI 11 t3) (mem:QI");
  ASSERT_NE(ns_clob, std::string::npos) << neg_non_stack;
  ASSERT_NE(ns_load, std::string::npos) << neg_non_stack;
  EXPECT_GT(ns_clob, ns_load) << neg_non_stack;

  // Negative 2: an intervening read of `$a0` prevents hoisting past that read.
  const std::string neg_read =
      run_case(/*stack_load=*/true, /*intervening_a0_read=*/true, /*runs_sched2=*/true);
  const size_t nr_clob = neg_read.find("(clobber (reg:DI 4 a0))");
  const size_t nr_use = neg_read.find("(plus:SI (reg:SI 4 a0) (const_int 1))");
  ASSERT_NE(nr_clob, std::string::npos) << neg_read;
  ASSERT_NE(nr_use, std::string::npos) << neg_read;
  EXPECT_GT(nr_clob, nr_use) << neg_read;

  // Negative 3: when `runs_sched2 = false`, the clobber stays before `ashift`
  // rather than hoisting ahead of the stack reload.
  const std::string neg_o1 =
      run_case(/*stack_load=*/true, /*intervening_a0_read=*/false, /*runs_sched2=*/false);
  const size_t o1_clob = neg_o1.find("(clobber (reg:DI 4 a0))");
  const size_t o1_load = neg_o1.find("(set (reg:QI 11 t3) (mem:QI");
  ASSERT_NE(o1_clob, std::string::npos) << neg_o1;
  ASSERT_NE(o1_load, std::string::npos) << neg_o1;
  EXPECT_GT(o1_clob, o1_load) << neg_o1;
}

TEST(MipsIdiomUtilsTest, TryFoldGp32DiMultiInsnIdiomsFoldsNegdi2InternalPositiveAndNegative) {
  // Mirrors `config/mips/mips.md:1705-1717` (`negdi2_internal`):
  // `subu dL, $0, xL; subu dH, $0, xH; sltu tmp, $0, dL; subu dH, dH, tmp`
  // folds into `(parallel [(set (reg:DI d) (neg:DI (reg:DI x))) (clobber (reg:SI tmp))])`
  // for both distinct (`a2 = -a0`) and in-place (`a0 = -a0`) `DImode` pairs
  // (positives). Neither a live scratch `tmp` after step 3 (negative 1) nor a
  // mismatched low-word borrow test `cmp_lo != d_lo` (negative 2) folds.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;

  // Positive 1: distinct `DImode` pairs (`a2 = -a0`, scratch `v0`).
  {
    std::vector<RtlPatternAndNotes> insns = ParseBlockInsns({
        "(set (reg:SI 7 a3) (neg:SI (reg:SI 5 a1)))",
        "(set (reg:SI 6 a2) (neg:SI (reg:SI 4 a0)))",
        "(set (reg:SI 2 v0) (ne:SI (reg:SI 7 a3) (const_int 0)))",
        "(set (reg:SI 6 a2) (minus:SI (reg:SI 6 a2) (reg:SI 2 v0)))",
        "(set (reg/i:DI 2 v0) (reg:DI 6 a2))",
        "(use (reg/i:DI 2 v0))",
    });
    EXPECT_TRUE(TryFoldGp32DiMultiInsnIdiomsInBlock(cfg, /*b=*/0, /*gp64=*/false, &insns));
    ASSERT_EQ(insns.size(), 3u);
    EXPECT_EQ(insns[0].ToGccPrintRtlString(),
              "(parallel[ (set (reg:DI 6 a2) (neg:DI (reg:DI 4 a0))) "
              "(clobber (reg:SI 2 v0)) ] )");
  }

  // Positive 2: in-place `DImode` negation (`a0 = -a0`, scratch `v0`).
  {
    std::vector<RtlPatternAndNotes> insns = ParseBlockInsns({
        "(set (reg:SI 5 a1) (neg:SI (reg:SI 5 a1)))",
        "(set (reg:SI 4 a0) (neg:SI (reg:SI 4 a0)))",
        "(set (reg:SI 2 v0) (ne:SI (reg:SI 5 a1) (const_int 0)))",
        "(set (reg:SI 4 a0) (minus:SI (reg:SI 4 a0) (reg:SI 2 v0)))",
        "(set (reg/i:DI 2 v0) (reg:DI 4 a0))",
        "(use (reg/i:DI 2 v0))",
    });
    EXPECT_TRUE(TryFoldGp32DiMultiInsnIdiomsInBlock(cfg, /*b=*/0, /*gp64=*/false, &insns));
    ASSERT_EQ(insns.size(), 3u);
    EXPECT_EQ(insns[0].ToGccPrintRtlString(),
              "(parallel[ (set (reg:DI 4 a0) (neg:DI (reg:DI 4 a0))) "
              "(clobber (reg:SI 2 v0)) ] )");
  }

  // Negative 1: scratch `v0` is still read after step 3 -> must NOT fold.
  {
    std::vector<RtlPatternAndNotes> insns = ParseBlockInsns({
        "(set (reg:SI 7 a3) (neg:SI (reg:SI 5 a1)))",
        "(set (reg:SI 6 a2) (neg:SI (reg:SI 4 a0)))",
        "(set (reg:SI 2 v0) (ne:SI (reg:SI 7 a3) (const_int 0)))",
        "(set (reg:SI 6 a2) (minus:SI (reg:SI 6 a2) (reg:SI 2 v0)))",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 6 a2) (reg:SI 2 v0)))",
        "(use (reg/i:SI 2 v0))",
    });
    EXPECT_FALSE(TryFoldGp32DiMultiInsnIdiomsInBlock(cfg, /*b=*/0, /*gp64=*/false, &insns));
    EXPECT_EQ(insns.size(), 6u);
  }

  // Negative 2: mismatched borrow test (`cmp_lo == a1 != d_lo`) -> must NOT fold.
  {
    std::vector<RtlPatternAndNotes> insns = ParseBlockInsns({
        "(set (reg:SI 7 a3) (neg:SI (reg:SI 5 a1)))",
        "(set (reg:SI 6 a2) (neg:SI (reg:SI 4 a0)))",
        "(set (reg:SI 2 v0) (ne:SI (reg:SI 5 a1) (const_int 0)))",
        "(set (reg:SI 6 a2) (minus:SI (reg:SI 6 a2) (reg:SI 2 v0)))",
    });
    EXPECT_FALSE(TryFoldGp32DiMultiInsnIdiomsInBlock(cfg, /*b=*/0, /*gp64=*/false, &insns));
    EXPECT_EQ(insns.size(), 4u);
  }
}

TEST(MipsIdiomUtilsTest,
     SubregDiFoldingRotateGuardRotateClobberAndLiveInExtendPositiveAndNegative) {
  const CompilationProfile mips2_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;

  // 1. `mips.md:407-540, 1763-1990`: `ExtractGp32SiWordGpr` lets `subdi3` and
  //    `xordi3` fold when operands are `(subreg:SI (reg:DI ...) 0/1)`.
  {
    std::vector<RtlPatternAndNotes> insns = ParseBlockInsns({
        "(set (reg:SI 2 v0) (ltu:SI (subreg:SI (reg:DI 14 t6) 1) (subreg:SI (reg:DI 6 a2) 1)))",
        "(set (subreg:SI (reg:DI 4 a0) 1) (minus:SI (subreg:SI (reg:DI 14 t6) 1) "
        "(subreg:SI (reg:DI 6 a2) 1)))",
        "(set (subreg:SI (reg:DI 4 a0) 0) (minus:SI (subreg:SI (reg:DI 14 t6) 0) "
        "(subreg:SI (reg:DI 6 a2) 0)))",
        "(set (subreg:SI (reg:DI 4 a0) 0) (minus:SI (subreg:SI (reg:DI 4 a0) 0) (reg:SI 2 v0)))",
        "(set (reg/i:DI 2 v0) (reg:DI 4 a0))",
        "(use (reg/i:DI 2 v0))",
    });
    EXPECT_TRUE(TryFoldGp32DiMultiInsnIdiomsInBlock(cfg, /*b=*/0, /*gp64=*/false, &insns));
    ASSERT_EQ(insns.size(), 3u);
    EXPECT_EQ(insns[0].ToGccPrintRtlString(),
              "(parallel[ (set (reg:DI 4 a0) (minus:DI (reg:DI 14 t6) (reg:DI 6 a2))) "
              "(clobber (reg:SI 2 v0)) ] )");
  }

  // 2. `optabs.c:746-855`: `HasTrailingDiRotatePartner` stops `ashldi3_internal3`
  //    from folding the first 4 insns of a 6-insn `rotldi3` (negative), while a
  //    standalone 4-insn `ashldi3_internal3` still folds (positive).
  {
    std::vector<RtlPatternAndNotes> rot_insns = ParseBlockInsns({
        "(set (reg:SI 8 t0) (ashift:SI (reg:SI 24 t8) (const_int 13)))",
        "(set (reg:SI 2 v0) (lshiftrt:SI (reg:SI 25 t9) (const_int 19)))",
        "(set (reg:SI 8 t0) (ior:SI (reg:SI 8 t0) (reg:SI 2 v0)))",
        "(set (reg:SI 9 t1) (ashift:SI (reg:SI 25 t9) (const_int 13)))",
        "(set (reg:SI 3 v1) (lshiftrt:SI (reg:SI 24 t8) (const_int 19)))",
        "(set (reg:SI 9 t1) (ior:SI (reg:SI 9 t1) (reg:SI 3 v1)))",
        "(set (reg/i:DI 2 v0) (ior:DI (reg:DI 14 t6) (reg:DI 8 t0)))",
        "(use (reg/i:DI 2 v0))",
    });
    EXPECT_FALSE(TryFoldGp32DiMultiInsnIdiomsInBlock(cfg, /*b=*/0, /*gp64=*/false, &rot_insns));
    EXPECT_EQ(rot_insns.size(), 8u);

    std::vector<RtlPatternAndNotes> shl_insns = ParseBlockInsns({
        "(set (reg:SI 8 t0) (ashift:SI (reg:SI 24 t8) (const_int 13)))",
        "(set (reg:SI 2 v0) (lshiftrt:SI (reg:SI 25 t9) (const_int 19)))",
        "(set (reg:SI 8 t0) (ior:SI (reg:SI 8 t0) (reg:SI 2 v0)))",
        "(set (reg:SI 9 t1) (ashift:SI (reg:SI 25 t9) (const_int 13)))",
        "(set (reg/i:DI 2 v0) (ior:DI (reg:DI 14 t6) (reg:DI 8 t0)))",
        "(use (reg/i:DI 2 v0))",
    });
    EXPECT_TRUE(TryFoldGp32DiMultiInsnIdiomsInBlock(cfg, /*b=*/0, /*gp64=*/false, &shl_insns));
    ASSERT_EQ(shl_insns.size(), 3u);
    EXPECT_TRUE(absl::StrContains(shl_insns[0].ToGccPrintRtlString(), "(ashift:DI (reg:DI 24 t8)"))
        << shl_insns[0].ToGccPrintRtlString();
  }

  // 3. `optabs.c:746-855, 2485-2526`: `RestoreNoConflictDiRotateClobbersInBlock`
  //    restores `(clobber (reg:DI 8 t0)) (REG_LIBCALL)` and `(subreg:SI ...)`
  //    on a 6-insn `rotldi3` consumed as `DImode` (positive), and skips when
  //    never consumed as `DImode` (negative).
  auto run_rot_clobber = [&](bool consumed_as_di) {
    RtlControlFlowGraph rcfg;
    rcfg.pass = RtlPassKind::kJump2;
    rcfg.rpo_blocks.resize(1);
    rcfg.rpo_blocks[0].id = 0;
    rcfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 8 t0) (ashift:SI (reg:SI 24 t8) (const_int 13)))",
        "(set (reg:SI 2 v0) (lshiftrt:SI (reg:SI 25 t9) (const_int 19)))",
        "(set (reg:SI 8 t0) (ior:SI (reg:SI 8 t0) (reg:SI 2 v0)))",
        "(set (reg:SI 9 t1) (ashift:SI (reg:SI 25 t9) (const_int 13)))",
        "(set (reg:SI 3 v1) (lshiftrt:SI (reg:SI 24 t8) (const_int 19)))",
        "(set (reg:SI 9 t1) (ior:SI (reg:SI 9 t1) (reg:SI 3 v1)))",
        consumed_as_di ? "(set (reg/i:DI 2 v0) (ior:DI (reg:DI 14 t6) (reg:DI 8 t0)))"
                       : "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1)))",
        consumed_as_di ? "(use (reg/i:DI 2 v0))" : "(use (reg/i:SI 2 v0))",
    };
    rcfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&rcfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &mips2_o2);
    return rcfg.FormatSummary();
  };
  const std::string rot_pos = run_rot_clobber(/*consumed_as_di=*/true);
  EXPECT_TRUE(absl::StrContains(rot_pos, "(clobber (reg:DI 8 t0)) (insn_list:REG_LIBCALL (nil))"))
      << rot_pos;
  EXPECT_TRUE(absl::StrContains(rot_pos, "(set (subreg:SI (reg:DI 8 t0) 0)")) << rot_pos;
  EXPECT_TRUE(absl::StrContains(rot_pos, "(set (subreg:SI (reg:DI 8 t0) 1)")) << rot_pos;
  const std::string rot_neg = run_rot_clobber(/*consumed_as_di=*/false);
  EXPECT_FALSE(absl::StrContains(rot_neg, "(clobber (reg:DI 8 t0))")) << rot_neg;

  // 4. `expr.c:936-985` + `optabs.c:2485-2526`: live-in `extendsidi2` where
  //    `lo` is copied before `hi = ashiftrt 31` (source defined in predecessor,
  //    not in this block) wraps both words in `(subreg:SI (reg:DI 2 v0) 1/0)`.
  {
    RtlControlFlowGraph ecfg;
    ecfg.pass = RtlPassKind::kJump2;
    ecfg.rpo_blocks.resize(1);
    ecfg.rpo_blocks[0].id = 0;
    ecfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 3 v1) (reg:SI 18 s2))",
        "(set (reg:SI 2 v0) (ashiftrt:SI (reg:SI 18 s2) (const_int 31)))",
        "(set (reg/i:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 16 s0)))",
        "(use (reg/i:DI 2 v0))",
    };
    ecfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&ecfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &mips2_o2);
    const std::string es = ecfg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(es, "(clobber (reg:DI 2 v0))")) << es;
    EXPECT_TRUE(absl::StrContains(es, "(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 18 s2))")) << es;
    EXPECT_TRUE(absl::StrContains(es, "(set (subreg:SI (reg:DI 2 v0) 0) (ashiftrt:SI")) << es;
  }
}

TEST(MipsIdiomUtilsTest, RealignNoConflictClobbersKeepsPreReloadUseMemWithRegDeadFixed) {
  // Mirrors `reload1.c:2928-2934` vs `reorg.c:2917, 3026, 3191`:
  // a pre-reload `(use (mem ...))` carrying a `REG_DEAD` note is fixed in place
  // and must NOT be relocated by `RealignNoConflictClobbersForSched2` (positive),
  // whereas a note-free synthetic post-`flow` `reload1.c:2932` SUBREG-of-MEM
  // `(use (mem ...))` IS eligible for invisible realignment (negative).
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  auto run_case = [&](bool with_reg_dead_note) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.frame_pointer_needed = true;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 2 v0) (mem/s/u:SI (reg:SI 4 a0)))",
        with_reg_dead_note
            ? "(use (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16)))) "
              "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))) (nil))"
            : "(use (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))))",
        "(set (reg:SI 3 v1) (const_int 1))",
        "(set (mem/s:QI (reg:SI 5 a1)) (subreg:QI (reg:SI 2 v0) 0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        "(set (reg/i:SI 2 v0) (reg:SI 3 v1))",
        "(use (reg/i:SI 2 v0))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const std::vector<std::string> before = cfg.rpo_blocks[0].instructions;
    RealignNoConflictClobbersForSched2(&cfg, /*gp64=*/false, /*fp64=*/false, &mips1_o2);
    return std::make_pair(before, cfg.rpo_blocks[0].instructions);
  };

  const auto [pos_before, pos_after] = run_case(/*with_reg_dead_note=*/true);
  EXPECT_EQ(pos_after, pos_before);

  const auto [neg_before, neg_after] = run_case(/*with_reg_dead_note=*/false);
  EXPECT_EQ(neg_after.size(), neg_before.size());
  EXPECT_NE(neg_after[1], neg_before[1]);
}

TEST(MipsIdiomUtilsTest, TryFoldGp32DiMultiInsnIdiomsRequireExplicitDiSubregGate) {
  // Mirrors `config/mips/mips.md:3756-3893, 3983-4118, 4208-4344`: when
  // `require_explicit_di_subreg=true`, 4-insn and 2-insn GP32 `DI` shift
  // idioms fold ONLY if at least one operand in the matched span carries an
  // explicit `(subreg:SI (reg:DI ...))` (positive), avoiding false folding of
  // independent `SImode` shifts on adjacent GPRs (negative).
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kJump2;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;

  // 4-insn `ashift:DI` by 5 with explicit `subreg:SI (reg/v:DI 16 s0)` (positive).
  std::vector<RtlPatternAndNotes> pos4 = ParseBlockInsns({
      "(set (subreg:SI (reg/v:DI 16 s0) 0) (ashift:SI (subreg:SI (reg/v:DI 18 s2) 0) (const_int "
      "5)))",
      "(set (reg:SI 2 v0) (lshiftrt:SI (subreg:SI (reg/v:DI 18 s2) 1) (const_int 27)))",
      "(set (subreg:SI (reg/v:DI 16 s0) 0) (ior:SI (subreg:SI (reg/v:DI 16 s0) 0) (reg:SI 2 v0)))",
      "(set (subreg:SI (reg/v:DI 16 s0) 1) (ashift:SI (subreg:SI (reg/v:DI 18 s2) 1) (const_int "
      "5)))",
  });
  EXPECT_TRUE(TryFoldGp32DiMultiInsnIdiomsInBlock(cfg, /*b=*/0,
                                                  /*mark_newly_folded_sentinel=*/false, &pos4,
                                                  /*compute_live_in_when_sideband_empty=*/false,
                                                  /*require_explicit_di_subreg=*/true));
  ASSERT_EQ(pos4.size(), 1u);
  EXPECT_EQ(pos4[0].ToGccPrintRtlString(),
            "(parallel[ (set (reg/v:DI 16 s0) (ashift:DI (reg/v:DI 18 s2) (const_int 5))) "
            "(clobber (reg:SI 2 v0)) ] )");

  // Same 4-insn shape using plain `reg:SI` (no explicit `subreg:SI (reg:DI)`):
  // rejected when `require_explicit_di_subreg=true` (negative), accepted when false.
  const std::vector<std::string_view> plain_si_4 = {
      "(set (reg:SI 16 s0) (ashift:SI (reg:SI 18 s2) (const_int 5)))",
      "(set (reg:SI 2 v0) (lshiftrt:SI (reg:SI 19 s3) (const_int 27)))",
      "(set (reg:SI 16 s0) (ior:SI (reg:SI 16 s0) (reg:SI 2 v0)))",
      "(set (reg:SI 17 s1) (ashift:SI (reg:SI 19 s3) (const_int 5)))",
  };
  std::vector<RtlPatternAndNotes> neg4 = ParseBlockInsns(plain_si_4);
  EXPECT_FALSE(TryFoldGp32DiMultiInsnIdiomsInBlock(
      cfg, /*b=*/0, /*mark_newly_folded_sentinel=*/false, &neg4,
      /*compute_live_in_when_sideband_empty=*/false, /*require_explicit_di_subreg=*/true));
  EXPECT_EQ(neg4.size(), 4u);

  std::vector<RtlPatternAndNotes> allow4 = ParseBlockInsns(plain_si_4);
  EXPECT_TRUE(TryFoldGp32DiMultiInsnIdiomsInBlock(
      cfg, /*b=*/0, /*mark_newly_folded_sentinel=*/false, &allow4,
      /*compute_live_in_when_sideband_empty=*/false, /*require_explicit_di_subreg=*/false));
  EXPECT_EQ(allow4.size(), 1u);

  // 2-insn `lshiftrt:DI` by 36 with vs without explicit `subreg:SI (reg:DI)`.
  std::vector<RtlPatternAndNotes> pos2 = ParseBlockInsns({
      "(set (subreg:SI (reg/v:DI 16 s0) 1) (lshiftrt:SI (subreg:SI (reg/v:DI 18 s2) 0) (const_int "
      "4)))",
      "(set (subreg:SI (reg/v:DI 16 s0) 0) (const_int 0))",
  });
  EXPECT_TRUE(TryFoldGp32DiMultiInsnIdiomsInBlock(cfg, /*b=*/0,
                                                  /*mark_newly_folded_sentinel=*/false, &pos2,
                                                  /*compute_live_in_when_sideband_empty=*/false,
                                                  /*require_explicit_di_subreg=*/true));
  ASSERT_EQ(pos2.size(), 1u);
  EXPECT_EQ(pos2[0].ToGccPrintRtlString(),
            "(parallel[ (set (reg/v:DI 16 s0) (lshiftrt:DI (reg/v:DI 18 s2) (const_int 36))) "
            "(clobber (reg:SI 2 v0)) ] )");

  std::vector<RtlPatternAndNotes> neg2 = ParseBlockInsns({
      "(set (reg:SI 17 s1) (lshiftrt:SI (reg:SI 18 s2) (const_int 4)))",
      "(set (reg:SI 16 s0) (const_int 0))",
  });
  EXPECT_FALSE(TryFoldGp32DiMultiInsnIdiomsInBlock(
      cfg, /*b=*/0, /*mark_newly_folded_sentinel=*/false, &neg2,
      /*compute_live_in_when_sideband_empty=*/false, /*require_explicit_di_subreg=*/true));
  EXPECT_EQ(neg2.size(), 2u);

  // Negative (`emit-rtl.c:2006-2078`): explicit `subreg:SI (reg:DI)` span where
  // one insn carries a `REG_NOTES` entry (e.g., `REG_DEAD (const_int 0)` from a
  // delay-slot insn) is NOT folded when `require_explicit_di_subreg=true`.
  std::vector<RtlPatternAndNotes> neg_annotated = ParseBlockInsns({
      "(set (subreg:SI (reg/i:DI 2 v0) 1) (plus:SI (subreg:SI (reg:DI 2 v0) 1) (subreg:SI "
      "(reg/v:DI 4 a0) 1)))",
      "(set (reg:SI 6 a2) (ltu:SI (subreg:SI (reg/i:DI 2 v0) 1) (subreg:SI (reg/v:DI 4 a0) 1)))",
      "(set (subreg:SI (reg/i:DI 2 v0) 0) (plus:SI (subreg:SI (reg:DI 2 v0) 0) (subreg:SI "
      "(reg/v:DI 4 a0) 0)))",
      "(set (subreg:SI (reg/i:DI 2 v0) 0) (plus:SI (subreg:SI (reg/i:DI 2 v0) 0) (reg:SI 6 a2))) "
      "(expr_list:REG_DEAD (const_int 0) (nil))",
  });
  EXPECT_FALSE(TryFoldGp32DiMultiInsnIdiomsInBlock(
      cfg, /*b=*/0, /*mark_newly_folded_sentinel=*/false, &neg_annotated,
      /*compute_live_in_when_sideband_empty=*/false, /*require_explicit_di_subreg=*/true));
  EXPECT_EQ(neg_annotated.size(), 4u);

  // Negative (`rtl.h:499, 538` + `optabs.c:746-855`): 6-insn `rotldi3` using
  // `reg/v:DI` (`REG_USERVAR_P`, not volatile) must not fold its 4-insn prefix
  // into `ashift:DI` because `HasTrailingDiRotatePartner` sees past `reg/v:`.
  std::vector<RtlPatternAndNotes> neg_rotl_uservar = ParseBlockInsns({
      "(set (subreg:SI (reg/v:DI 8 t0) 0) (ashift:SI (subreg:SI (reg/v:DI 16 s0) 0) (const_int "
      "13)))",
      "(set (reg:SI 2 v0) (lshiftrt:SI (subreg:SI (reg/v:DI 16 s0) 1) (const_int 19)))",
      "(set (subreg:SI (reg/v:DI 8 t0) 0) (ior:SI (subreg:SI (reg/v:DI 8 t0) 0) (reg:SI 2 v0)))",
      "(set (subreg:SI (reg/v:DI 8 t0) 1) (ashift:SI (subreg:SI (reg/v:DI 16 s0) 1) (const_int "
      "13)))",
      "(set (reg:SI 2 v0) (lshiftrt:SI (subreg:SI (reg/v:DI 16 s0) 0) (const_int 19)))",
      "(set (subreg:SI (reg/v:DI 8 t0) 1) (ior:SI (subreg:SI (reg/v:DI 8 t0) 1) (reg:SI 2 v0)))",
  });
  EXPECT_FALSE(TryFoldGp32DiMultiInsnIdiomsInBlock(
      cfg, /*b=*/0, /*mark_newly_folded_sentinel=*/false, &neg_rotl_uservar,
      /*compute_live_in_when_sideband_empty=*/false, /*require_explicit_di_subreg=*/true));
  EXPECT_EQ(neg_rotl_uservar.size(), 6u);
}

TEST(MipsIdiomUtilsTest, ExprHasVolatileOrAsmDistinguishesVolatileNodes) {
  // Mirrors `rtl.h:499, 536-538, 549` + `reorg.c:330-334`: `flags.volatil` on
  // `REG` (`REG_USERVAR_P`) or `LABEL_REF` (`LABEL_REF_NONLOCAL_P`) and
  // non-volatile `MEM` / `ASM_OPERANDS` are NOT volatile barriers; `MEM/v`,
  // `ASM_OPERANDS/v`, `ASM_INPUT`, and `UNSPEC_VOLATILE` ARE volatile.
  auto must_parse = [](std::string_view s) {
    auto p = ParsePatternAndNotes(s);
    EXPECT_TRUE(p.ok()) << s;
    return p.ok() ? std::move(p->pattern) : RtlExpr{};
  };
  EXPECT_FALSE(ExprHasVolatileOrAsm(must_parse("(set (reg/v:SI 16 s0) (reg/v:SI 4 a0))")));
  RtlExpr nonlocal_label_ref;
  nonlocal_label_ref.op = RtlOp::kLabelRef;
  nonlocal_label_ref.flags.volatil = true;
  EXPECT_FALSE(ExprHasVolatileOrAsm(nonlocal_label_ref));
  EXPECT_FALSE(ExprHasVolatileOrAsm(must_parse("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))")));
  RtlExpr non_volatile_asm_ops;
  non_volatile_asm_ops.op = RtlOp::kAsmOperands;
  EXPECT_FALSE(ExprHasVolatileOrAsm(non_volatile_asm_ops));

  EXPECT_TRUE(ExprHasVolatileOrAsm(must_parse("(set (reg:SI 2 v0) (mem/v:SI (reg:SI 4 a0)))")));
  RtlExpr volatile_asm_ops;
  volatile_asm_ops.op = RtlOp::kAsmOperands;
  volatile_asm_ops.flags.volatil = true;
  EXPECT_TRUE(ExprHasVolatileOrAsm(volatile_asm_ops));
  RtlExpr asm_input;
  asm_input.op = RtlOp::kAsmInput;
  EXPECT_TRUE(ExprHasVolatileOrAsm(asm_input));
  RtlExpr unspec_vol;
  unspec_vol.op = RtlOp::kUnspecVolatile;
  EXPECT_TRUE(ExprHasVolatileOrAsm(unspec_vol));
}

TEST(MipsIdiomUtilsTest, SpilledSignFillSubwordZeroExtendMips1Muldi3AndAdddi3NegSmallInt) {
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // 1. M3 (`optabs.c:2429-2526`): spilled `ashiftrt 31` sign-fill stack slot
  //    wraps `(subreg:SI (reg:DI 2 v0) 0/1)` + `(clobber (reg:DI 2 v0))`
  //    (positive, including `j < i` hoisted reload and `$fp` frame base),
  //    whereas a non-`ashiftrt 31` store, an overlapping non-`SI` (`mem:DI`)
  //    stack overwrite, or a `j < i` reload when `insns[i]` reads `dh` is rejected.
  auto run_spilled_sign = [&](bool valid_sra31_store, bool overlap_di_write = false,
                              bool hoist_hi_before_lo = false, bool use_fp_base = false,
                              bool lo_reads_dh = false) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.sideband.frame_pointer_needed = use_fp_base;
    const std::string base = use_fp_base ? "(reg:SI 30 $fp)" : "(reg:SI 29 sp)";
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].instructions = {
        valid_sra31_store ? "(set (reg:SI 17 s1) (ashiftrt:SI (reg:SI 16 s0) (const_int 31)))"
                          : "(set (reg:SI 17 s1) (plus:SI (reg:SI 16 s0) (const_int 1)))",
        "(set (mem:SI (plus:SI " + base + " (const_int 36))) (reg:SI 17 s1))",
    };
    if (overlap_di_write) {
      cfg.rpo_blocks[0].instructions.push_back("(set (mem:DI (plus:SI " + base +
                                               " (const_int 32))) (reg:DI 4 a0))");
    }
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks[1].id = 1;
    const std::string lo_insn =
        lo_reads_dh ? "(set (reg:SI 3 v1) (reg:SI 2 v0))" : "(set (reg:SI 3 v1) (reg:SI 16 s0))";
    const std::string hi_insn =
        "(set (reg:SI 2 v0) (mem:SI (plus:SI " + base + " (const_int 36))))";
    cfg.rpo_blocks[1].instructions = {
        hoist_hi_before_lo ? hi_insn : lo_insn,
        hoist_hi_before_lo ? lo_insn : hi_insn,
        "(set (reg/i:DI 2 v0) (plus:DI (reg:DI 4 a0) (reg:DI 2 v0)))",
        "(use (reg/i:DI 2 v0))",
    };
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &mips1_o2);
    return cfg.FormatSummary();
  };
  const std::string sign_pos = run_spilled_sign(/*valid_sra31_store=*/true);
  EXPECT_TRUE(absl::StrContains(sign_pos, "(clobber (reg:DI 2 v0))")) << sign_pos;
  EXPECT_TRUE(absl::StrContains(sign_pos, "(set (subreg:SI (reg:DI 2 v0) 0)")) << sign_pos;
  EXPECT_FALSE(
      absl::StrContains(run_spilled_sign(/*valid_sra31_store=*/false), "(clobber (reg:DI 2 v0))"));
  EXPECT_FALSE(
      absl::StrContains(run_spilled_sign(/*valid_sra31_store=*/true, /*overlap_di_write=*/true),
                        "(clobber (reg:DI 2 v0))"));
  EXPECT_TRUE(
      absl::StrContains(run_spilled_sign(/*valid_sra31_store=*/true, /*overlap_di_write=*/false,
                                         /*hoist_hi_before_lo=*/true),
                        "(clobber (reg:DI 2 v0))"));
  EXPECT_FALSE(absl::StrContains(
      run_spilled_sign(/*valid_sra31_store=*/true, /*overlap_di_write=*/false,
                       /*hoist_hi_before_lo=*/true, /*use_fp_base=*/false, /*lo_reads_dh=*/true),
      "(clobber (reg:DI 2 v0))"));
  EXPECT_TRUE(
      absl::StrContains(run_spilled_sign(/*valid_sra31_store=*/true, /*overlap_di_write=*/false,
                                         /*hoist_hi_before_lo=*/false, /*use_fp_base=*/true),
                        "(clobber (reg:DI 2 v0))"));

  // 1b. `IsSpilledSignFillStackSlot` MIPS `SEQUENCE(call_insn, delay_slot)`
  //     execution order: a sign-fill store in a call's delay slot executes
  //     BEFORE the call clobbers caller-saved `$8/$t0` (positive), whereas a
  //     store AFTER the call sees `$8/$t0` clobbered (negative).
  auto run_spilled_sign_call_seq = [&](bool store_in_call_delay_slot) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].instructions.push_back(
        "(set (reg:SI 8 t0) (ashiftrt:SI (reg:SI 16 s0) (const_int 31)))");
    if (store_in_call_delay_slot) {
      cfg.rpo_blocks[0].instructions.push_back(
          "(sequence [(call_insn (call (mem:SI (symbol_ref:SI \"helper\")) (const_int 0))) "
          "(insn (set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 8 t0)))])");
    } else {
      cfg.rpo_blocks[0].instructions.push_back(
          "(call (mem:SI (symbol_ref:SI \"helper\")) (const_int 0))");
      cfg.rpo_blocks[0].instructions.push_back(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 8 t0))");
    }
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].instructions = {
        "(set (reg:SI 3 v1) (reg:SI 16 s0))",
        "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))",
        "(set (reg/i:DI 2 v0) (plus:DI (reg:DI 4 a0) (reg:DI 2 v0)))",
        "(use (reg/i:DI 2 v0))",
    };
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &mips1_o2);
    return cfg.FormatSummary();
  };
  EXPECT_TRUE(absl::StrContains(run_spilled_sign_call_seq(/*store_in_call_delay_slot=*/true),
                                "(clobber (reg:DI 2 v0))"));
  EXPECT_FALSE(absl::StrContains(run_spilled_sign_call_seq(/*store_in_call_delay_slot=*/false),
                                 "(clobber (reg:DI 2 v0))"));

  // 1c. `SuccessorBlockConsumesDiReg` MIPS `SEQUENCE(call_insn, delay_slot)`
  //     order: a caller-saved `DImode` pair `$8:$9` assembled in block 0 is
  //     consumed in block 1 if block 1's call delay slot reads `(reg:DI 8)`
  //     before the call clobbers `$8:$9` (positive), but NOT if the delay slot
  //     is unrelated and the `DImode` read appears only after the call (negative).
  auto run_succ_call_seq_di = [&](bool di_read_in_call_slot) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 9 t1) (reg:SI 16 s0))",
        "(set (reg:SI 8 t0) (const_int 0))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks[1].id = 1;
    if (di_read_in_call_slot) {
      cfg.rpo_blocks[1].instructions = {
          "(sequence [(call_insn (call (mem:SI (symbol_ref:SI \"helper\")) (const_int 0))) "
          "(insn (set (reg:DI 18 s2) (plus:DI (reg:DI 18 s2) (reg:DI 8 t0))))])",
      };
    } else {
      cfg.rpo_blocks[1].instructions = {
          "(sequence [(call_insn (call (mem:SI (symbol_ref:SI \"helper\")) (const_int 0))) "
          "(insn (set (reg:SI 4 a0) (const_int 1)))])",
          "(set (reg:DI 18 s2) (plus:DI (reg:DI 18 s2) (reg:DI 8 t0)))",
      };
    }
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &mips1_o2);
    return cfg.FormatSummary();
  };
  EXPECT_TRUE(absl::StrContains(run_succ_call_seq_di(/*di_read_in_call_slot=*/true),
                                "(clobber (reg:DI 8 t0))"));
  EXPECT_FALSE(absl::StrContains(run_succ_call_seq_di(/*di_read_in_call_slot=*/false),
                                 "(clobber (reg:DI 8 t0))"));

  // 2. M3 (`config/mips/mips.md:2190-2263`): non-volatile `(zero_extend:SI (mem:HI ...))`
  //    low-word source matches `emit_no_conflict_block` (positive); `mem/v` does not (negative).
  auto run_zext_mem = [&](bool volatile_mem) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        volatile_mem ? "(set (reg:SI 5 a1) (zero_extend:SI (mem/v:HI (reg:SI 6 a2))))"
                     : "(set (reg:SI 5 a1) (zero_extend:SI (mem:HI (reg:SI 6 a2))))",
        "(set (reg:SI 4 a0) (const_int 0))",
        "(set (reg/i:DI 2 v0) (plus:DI (reg:DI 8 t0) (reg:DI 4 a0)))",
        "(use (reg/i:DI 2 v0))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &mips1_o2);
    return cfg.FormatSummary();
  };
  EXPECT_TRUE(absl::StrContains(run_zext_mem(/*volatile_mem=*/false), "(clobber (reg:DI 4 a0))"));
  EXPECT_FALSE(absl::StrContains(run_zext_mem(/*volatile_mem=*/true), "(clobber (reg:DI 4 a0))"));

  // 3. M3 (`config/mips/mips.md:835-855`): `-mips1` `mulsi3_internal` + `mflo`
  //    overwriting `b_hi` wraps `umulsidi3` operands in `(subreg:SI (reg:DI ...) 1)`
  //    (positive), whereas an unrelated `mflo` dest leaves bare regs (negative).
  auto run_mips1_muldi3 = [&](bool mflo_overwrites_b_hi, bool runs_sched2 = true) {
    const CompilationProfile prof =
        runs_sched2 ? mips1_o2
                    : CompilationProfile{.optimize_level = 1, .c_flags = {"-O1", "-mips1"}};
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(parallel[ (set (reg:DI 64 hi) (mult:DI (zero_extend:DI (reg:SI 7 a3)) "
        "(zero_extend:DI (reg:SI 5 a1)))) (clobber (reg:SI 66 accum)) ] )",
        "(set (reg:DI 2 v0) (reg:DI 64 hi))",
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 7 a3) (reg:SI 4 a0))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )",
        "(set (reg:SI 13 t5) (reg:SI 65 lo))",
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 5 a1) (reg:SI 6 a2))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )",
        mflo_overwrites_b_hi ? "(set (reg:SI 4 a0) (reg:SI 65 lo))"
                             : "(set (reg:SI 14 t6) (reg:SI 65 lo))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, runs_sched2, &prof);
    return cfg.FormatSummary();
  };
  EXPECT_TRUE(absl::StrContains(run_mips1_muldi3(/*mflo_overwrites_b_hi=*/true),
                                "(subreg:SI (reg:DI 4 a0) 1)"));
  EXPECT_TRUE(
      absl::StrContains(run_mips1_muldi3(/*mflo_overwrites_b_hi=*/true, /*runs_sched2=*/false),
                        "(subreg:SI (reg:DI 4 a0) 1)"));
  EXPECT_FALSE(absl::StrContains(run_mips1_muldi3(/*mflo_overwrites_b_hi=*/false),
                                 "(subreg:SI (reg:DI 4 a0) 1)"));

  // 4. M5 (`config/mips/mips.md:482-494`): 4-insn `adddi3_internal_2` negative
  //    `small_int` folds `C = -7` (positive), rejects `C = -32768` (negative 1)
  //    and live scratch `tmp` (negative 2).
  RtlControlFlowGraph fcfg;
  fcfg.pass = RtlPassKind::kDbr;
  fcfg.rpo_blocks.resize(1);
  fcfg.rpo_blocks[0].id = 0;
  {
    std::vector<RtlPatternAndNotes> pos = ParseBlockInsns({
        "(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int -7)))",
        "(set (reg:SI 2 v0) (ltu:SI (reg:SI 9 t1) (const_int -7)))",
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int -1)))",
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 2 v0)))",
        "(set (reg/i:DI 2 v0) (reg:DI 8 t0))",
        "(use (reg/i:DI 2 v0))",
    });
    EXPECT_TRUE(TryFoldGp32DiMultiInsnIdiomsInBlock(fcfg, 0, false, &pos));
    ASSERT_EQ(pos.size(), 3u);
    EXPECT_EQ(pos[0].ToGccPrintRtlString(),
              "(parallel[ (set (reg:DI 8 t0) (plus:DI (reg:DI 4 a0) (const_int -7))) "
              "(clobber (reg:SI 2 v0)) ] )");
  }
  {
    std::vector<RtlPatternAndNotes> neg_oob = ParseBlockInsns({
        "(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int -32768)))",
        "(set (reg:SI 2 v0) (ltu:SI (reg:SI 9 t1) (const_int -32768)))",
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int -1)))",
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 2 v0)))",
    });
    EXPECT_FALSE(TryFoldGp32DiMultiInsnIdiomsInBlock(fcfg, 0, false, &neg_oob));
    EXPECT_EQ(neg_oob.size(), 4u);
  }
  {
    std::vector<RtlPatternAndNotes> neg_live = ParseBlockInsns({
        "(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int -7)))",
        "(set (reg:SI 2 v0) (ltu:SI (reg:SI 9 t1) (const_int -7)))",
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int -1)))",
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 2 v0)))",
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 2 v0)))",
        "(use (reg/i:SI 2 v0))",
    });
    EXPECT_FALSE(TryFoldGp32DiMultiInsnIdiomsInBlock(fcfg, 0, false, &neg_live));
    EXPECT_EQ(neg_live.size(), 6u);
  }

  // 5. M4 (`config/mips/mips.c:2217, 2361, 2540-2660`): multi-batch `align=1`
  //    coalescing folds `29B + 1B -> 30B` (`chunks = 8 -> 9`, `8 % 4 == 0`,
  //    positive), while rejecting `30B + 1B -> 31B` (`9 % 4 != 0`, negative 1)
  //    and non-monotonic `29B + 4B` (`lk_w > align`, negative 2).
  auto run_movstrsi_tail = [&](int64_t prefix_bytes, std::string_view tail_ld,
                               std::string_view tail_st) {
    RtlControlFlowGraph mcfg;
    mcfg.pass = RtlPassKind::kDbr;
    mcfg.rpo_blocks.resize(1);
    mcfg.rpo_blocks[0].id = 0;
    std::vector<RtlPatternAndNotes> insns = ParseBlockInsns({
        absl::StrCat("(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
                     "(clobber (reg:SI 8 t0)) (clobber (reg:SI 9 t1)) (clobber (reg:SI 10 t2)) "
                     "(clobber (reg:SI 11 t3)) (use (const_int ",
                     prefix_bytes, ")) (use (const_int 1)) (use (const_int 0)) ] )"),
        tail_ld,
        tail_st,
    });
    MipsMovstrsiFoldOptions opts;
    opts.gp64 = false;
    opts.fp64 = false;
    const bool folded = TryFoldMovstrsiBlockMovesInBlock(mcfg, 0, opts, &insns);
    return std::make_pair(folded, insns);
  };
  {
    const auto [folded, insns] = run_movstrsi_tail(
        29, "(set (reg:SI 8 t0) (sign_extend:SI (mem:QI (plus:SI (reg:SI 5 a1) (const_int 29)))))",
        "(set (mem:QI (plus:SI (reg:SI 4 a0) (const_int 29))) (subreg:QI (reg:SI 8 t0) 0))");
    EXPECT_TRUE(folded);
    ASSERT_EQ(insns.size(), 1u);
    EXPECT_TRUE(absl::StrContains(insns[0].ToGccPrintRtlString(), "(use (const_int 30))"))
        << insns[0].ToGccPrintRtlString();
  }
  {
    const auto [folded, insns] = run_movstrsi_tail(
        30, "(set (reg:SI 8 t0) (sign_extend:SI (mem:QI (plus:SI (reg:SI 5 a1) (const_int 30)))))",
        "(set (mem:QI (plus:SI (reg:SI 4 a0) (const_int 30))) (subreg:QI (reg:SI 8 t0) 0))");
    EXPECT_FALSE(folded);
    EXPECT_EQ(insns.size(), 3u);
  }
  {
    const auto [folded, insns] =
        run_movstrsi_tail(29, "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 5 a1) (const_int 29))))",
                          "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 29))) (reg:SI 8 t0))");
    EXPECT_FALSE(folded);
    EXPECT_EQ(insns.size(), 3u);
  }
}

// Mirrors `config/mips/mips.c:4679-4695` (`save_restore_insns`): in an exit
// block, contiguous GP32 `lw` pairs into callee-saved `$sK/$s(K+1)` from
// `$sp+off` fold into `mem:DI`/`mem:DF` when the pair is read later in the
// block (spilled value reload, positive), while an unread pair stays split
// `SImode` (true epilogue restore, negative).
TEST(MipsIdiomUtilsTest, ExitBlockGp32PairLoadFoldsWhenReadLaterButPreservesEpilogueRestore) {
  auto run_di_exit = [](bool read_later_in_block) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    std::vector<std::string_view> lines = {
        "(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))",
        "(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))",
    };
    if (read_later_in_block) {
      lines.push_back("(set (reg/i:DI 2 v0) (xor:DI (reg:DI 20 s4) (reg:DI 16 s0)))");
    } else {
      lines.push_back("(set (reg/i:DI 2 v0) (reg:DI 16 s0))");
    }
    lines.push_back("(use (reg/i:DI 2 v0))");
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {ParseBlockInsns(lines)};
    const bool folded = TryFoldGp32DiWitnessedIdioms(cfg, /*frame_size=*/64, {}, {20, 16, 2},
                                                     MipsWitnessedDiFoldOptions{}, &blocks);
    return std::make_pair(folded, blocks[0]);
  };
  {
    const auto [folded, insns] = run_di_exit(/*read_later_in_block=*/true);
    EXPECT_TRUE(folded);
    ASSERT_EQ(insns.size(), 3u);
    EXPECT_EQ(insns[0].ToGccPrintRtlString(),
              "(set (reg:DI 20 s4) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))))");
  }
  {
    const auto [folded, insns] = run_di_exit(/*read_later_in_block=*/false);
    EXPECT_FALSE(folded);
    EXPECT_EQ(insns.size(), 4u);
  }

  auto run_df_exit = [](bool read_later_in_block) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    std::vector<std::string_view> lines = {
        "(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))",
        "(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))",
    };
    if (read_later_in_block) {
      lines.push_back("(set (reg:DF 32 $f0) (reg:DF 20 s4))");
    } else {
      lines.push_back("(set (reg:DF 20 s4) (reg:DF 32 $f0))");
    }
    lines.push_back("(use (reg/i:DF 32 $f0))");
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {ParseBlockInsns(lines)};
    const bool folded = TryFoldGp32DfInGprPairMoves(cfg, /*frame_size=*/64, {}, {},
                                                    /*mark_newly_folded_sentinel=*/false, &blocks);
    return std::make_pair(folded, blocks[0]);
  };
  {
    const auto [folded, insns] = run_df_exit(/*read_later_in_block=*/true);
    EXPECT_TRUE(folded);
    ASSERT_EQ(insns.size(), 3u);
    EXPECT_EQ(insns[0].ToGccPrintRtlString(),
              "(set (reg:DF 20 s4) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))))");
  }
  {
    const auto [folded, insns] = run_df_exit(/*read_later_in_block=*/false);
    EXPECT_FALSE(folded);
    EXPECT_EQ(insns.size(), 4u);
  }

  // B4: Spill store in non-exit B0 paired with an exit-block read-later
  // callee-saved reload in B1 folds BOTH the store and the reload into `mem:DI`
  // (positive), whereas an unread epilogue restore in B1 leaves both split (negative).
  auto run_di_spill_store_and_exit_reload = [](bool read_later_in_exit) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    std::vector<std::string_view> b0_lines = {
        "(set (reg:SI 18 s2) (reg:SI 4 a0))",
        "(set (reg:SI 19 s3) (reg:SI 5 a1))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 18 s2))",
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 19 s3))",
    };
    std::vector<std::string_view> b1_lines = {
        "(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))",
        "(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))",
        read_later_in_exit ? "(set (reg/i:DI 2 v0) (xor:DI (reg:DI 20 s4) (reg:DI 16 s0)))"
                           : "(set (reg/i:DI 2 v0) (reg:DI 16 s0))",
        "(use (reg/i:DI 2 v0))",
    };
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {ParseBlockInsns(b0_lines),
                                                           ParseBlockInsns(b1_lines)};
    const bool folded = TryFoldGp32DiWitnessedIdioms(cfg, /*frame_size=*/64, {}, {18, 20, 16, 2},
                                                     MipsWitnessedDiFoldOptions{}, &blocks);
    return std::make_pair(folded, blocks);
  };
  {
    const auto [folded, blocks] = run_di_spill_store_and_exit_reload(/*read_later_in_exit=*/true);
    EXPECT_TRUE(folded);
    EXPECT_TRUE(std::any_of(blocks[0].begin(), blocks[0].end(), [](const RtlPatternAndNotes& pn) {
      return pn.ToGccPrintRtlString() ==
             "(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 18 s2))";
    }));
    EXPECT_EQ(blocks[1][0].ToGccPrintRtlString(),
              "(set (reg:DI 20 s4) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))))");
  }
  {
    const auto [folded, blocks] = run_di_spill_store_and_exit_reload(/*read_later_in_exit=*/false);
    EXPECT_TRUE(std::none_of(blocks[0].begin(), blocks[0].end(), [](const RtlPatternAndNotes& pn) {
      return pn.ToGccPrintRtlString().find("mem:DI") != std::string::npos;
    }));
    EXPECT_TRUE(std::none_of(blocks[1].begin(), blocks[1].end(), [](const RtlPatternAndNotes& pn) {
      return pn.ToGccPrintRtlString().find("mem:DI") != std::string::npos;
    }));
    (void)folded;
  }
}

TEST(MipsIdiomUtilsTest, Muldi3CrossMulSynthesizesRegDeadWhenDestSharesOtherWord) {
  auto run_case = [](bool kill_a_lo_on_first_mul, bool kill_a_hi_between_muls) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 64 hi) (mult:DI (zero_extend:DI (reg:SI 5 a1)) "
        "(zero_extend:DI (reg:SI 7 a3)))) (clobber (reg:SI 66 accum)) ] )");
    b0.AddPatternOnly("(set (reg:DI 2 v0) (reg:DI 64 hi))");
    b0.AddPatternOnly(
        kill_a_lo_on_first_mul
            ? "(parallel[ (set (reg:SI 8 t0) (mult:SI (reg:SI 5 a1) (reg:SI 6 a2))) "
              "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
              "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))"
            : "(parallel[ (set (reg:SI 8 t0) (mult:SI (reg:SI 5 a1) (reg:SI 6 a2))) "
              "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
              "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    b0.AddPatternOnly(
        kill_a_hi_between_muls
            ? "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0))) "
              "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))"
            : "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0))) "
              "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 4 a0) (mult:SI (reg:SI 7 a3) (reg:SI 4 a0))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true);
    return cfg.rpo_blocks[0].instructions[4];
  };

  // Positive: `first_mul` killed `a1` and `last_mul` overwrites `a0`, so
  // `UpdateMuldi3CrossMulNotes` synthesizes `REG_DEAD (reg:DI 4 a0)` in operand
  // order after `REG_DEAD (reg:DI 6 a2)` (`flow.c:2510-2534`, `sched.c:2872-2956`).
  {
    const std::string last_mul =
        run_case(/*kill_a_lo_on_first_mul=*/true, /*kill_a_hi_between_muls=*/false);
    const size_t pos_b = last_mul.find("REG_DEAD (reg:DI 6 a2)");
    const size_t pos_a = last_mul.find("REG_DEAD (reg:DI 4 a0)");
    EXPECT_NE(pos_b, std::string::npos) << last_mul;
    EXPECT_NE(pos_a, std::string::npos) << last_mul;
    EXPECT_LT(pos_b, pos_a) << last_mul;
  }
  // Negative 1: `a1` was NOT killed on `first_mul`, so `reg:DI 4 a0` stays live.
  {
    const std::string last_mul =
        run_case(/*kill_a_lo_on_first_mul=*/false, /*kill_a_hi_between_muls=*/false);
    EXPECT_EQ(last_mul.find("REG_DEAD (reg:DI 4 a0)"), std::string::npos) << last_mul;
  }
  // Negative 2: an intervening insn already had `REG_DEAD (reg:SI 4 a0)` under
  // `sched2`, so `last_mul` must NOT duplicate a `REG_DEAD (reg:DI 4 a0)`.
  {
    const std::string last_mul =
        run_case(/*kill_a_lo_on_first_mul=*/true, /*kill_a_hi_between_muls=*/true);
    EXPECT_EQ(last_mul.find("REG_DEAD (reg:DI 4 a0)"), std::string::npos) << last_mul;
  }
}

TEST(MipsIdiomUtilsTest, OverlapSignExtendWrapsSubregsAfterParallelDefAndReturnRmwConsumer) {
  // Mirrors `local-alloc.c:1317-1352, 1722-1838` + `optabs.c:2441-2526`:
  // an overlapping `extendsidi2` (`src_reg == dh == 2`) fed by a single-SET
  // `PARALLEL` (`fix_truncdfsi2`) and consumed by an RMW setting the pinned
  // return register `(reg/i:DI 2 v0)` wraps both halves in
  // `(subreg:SI (reg:DI 2 v0) 1/0)` with `REG_NO_CONFLICT` (positive). Without
  // the killing RMW consumer (`(use (reg/i:DI 2 v0))` directly reads the extend
  // result), it must NOT wrap `REG_NO_CONFLICT` (negative).
  auto run_case = [](bool has_return_rmw_consumer, bool plain_set_producer = false) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(plain_set_producer
                          ? "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))"
                          : "(parallel[ (set (reg:SI 2 v0) (fix:SI (reg:DF 44 $f12))) "
                            "(clobber (reg:SI 3 v1)) (clobber (reg:DF 32 $f0)) ] )");
    b0.AddPatternOnly("(set (reg:SI 3 v1) (reg:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (ashiftrt:SI (reg:SI 2 v0) (const_int 31)))");
    if (has_return_rmw_consumer) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg/i:DI 2 v0) (plus:DI (reg:DI 16 s0) (reg:DI 2 v0))) "
          "(clobber (reg:SI 4 a0)) ] )");
    }
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/false);
    return cfg.FormatSummary();
  };

  const std::string pos = run_case(/*has_return_rmw_consumer=*/true);
  EXPECT_NE(pos.find("(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 2 v0))"), std::string::npos) << pos;
  EXPECT_NE(pos.find("REG_NO_CONFLICT (reg:SI 2 v0)"), std::string::npos) << pos;

  const std::string pos_plain =
      run_case(/*has_return_rmw_consumer=*/true, /*plain_set_producer=*/true);
  EXPECT_NE(pos_plain.find("REG_NO_CONFLICT (reg:SI 2 v0)"), std::string::npos) << pos_plain;

  const std::string neg = run_case(/*has_return_rmw_consumer=*/false);
  EXPECT_EQ(neg.find("REG_NO_CONFLICT (reg:SI 2 v0)"), std::string::npos) << neg;
}

TEST(MipsIdiomUtilsTest, ZeroExtendHoistedHiZeroAcrossSrcDefAndParallelClobberHoist) {
  // 1. Mirrors `optabs.c:2485-2526` + `local-alloc.c:810-846`: hoisted
  // `(set v0 0)` ahead of `src_reg = s0`'s definition still matches
  // `zero_extendsidi2` and wraps `(subreg:SI (reg:DI 2 v0) 0/1)` when `s0` is
  // read after `lo_idx` (positive), whereas a `sign_extend` high-word shift
  // reading `s0` across a def of `s0` must NOT match (negative).
  auto run_hoisted_hi_case = [](bool is_zero_hi) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(is_zero_hi
                          ? "(set (reg:SI 2 v0) (const_int 0))"
                          : "(set (reg:SI 2 v0) (ashiftrt:SI (reg:SI 16 s0) (const_int 31)))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 8))))");
    b0.AddPatternOnly("(set (reg:SI 3 v1) (reg:SI 16 s0))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 18 s2) (minus:DI (reg:DI 18 s2) (reg:DI 2 v0))) "
        "(clobber (reg:SI 4 a0)) ] ) (expr_list:REG_DEAD (reg:DI 2 v0) (nil))");
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (reg:SI 16 s0)) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true);
    return cfg.FormatSummary();
  };

  const std::string pos_zext = run_hoisted_hi_case(/*is_zero_hi=*/true);
  EXPECT_NE(pos_zext.find("(clobber (reg:DI 2 v0))"), std::string::npos) << pos_zext;
  EXPECT_NE(pos_zext.find("(set (subreg:SI (reg:DI 2 v0) 0) (const_int 0))"), std::string::npos)
      << pos_zext;
  EXPECT_NE(pos_zext.find("(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 16 s0))"), std::string::npos)
      << pos_zext;

  const std::string neg_sext = run_hoisted_hi_case(/*is_zero_hi=*/false);
  EXPECT_EQ(neg_sext.find("(clobber (reg:DI 2 v0))"), std::string::npos) << neg_sext;

  // 2. Mirrors `sched.c:2469-2501` + `local-alloc.c:2104-2181`: under
  // `runs_sched2`, a `PARALLEL` producer of `a0 > v1` with scratch clobber
  // `a1 > v1` hoists `(clobber (reg:DI 2 v0))` ahead of the `PARALLEL`
  // (positive), whereas `!runs_sched2` keeps the clobber after it (negative).
  auto run_parallel_hoist_case = [](bool runs_sched2, bool use_adddi3_parallel = false) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(use_adddi3_parallel
                          ? "(parallel[ (set (reg:DI 4 a0) (plus:DI (reg:DI 8 t0) (reg:DI 10 t2))) "
                            "(clobber (reg:SI 6 a2)) ] )"
                          : "(parallel[ (set (reg:SI 4 a0) (fix:SI (reg:DF 44 $f12))) "
                            "(clobber (reg:SI 5 a1)) (clobber (reg:DF 32 $f0)) ] )");
    b0.AddPatternOnly("(set (reg:SI 3 v1) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (ashiftrt:SI (reg:SI 4 a0) (const_int 31)))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg/i:DI 2 v0) (plus:DI (reg:DI 16 s0) (reg:DI 2 v0))) "
        "(clobber (reg:SI 6 a2)) ] )");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, runs_sched2);
    return cfg.rpo_blocks[0].instructions[0];
  };

  EXPECT_NE(run_parallel_hoist_case(/*runs_sched2=*/true).find("(clobber (reg:DI 2 v0))"),
            std::string::npos);
  EXPECT_EQ(run_parallel_hoist_case(/*runs_sched2=*/false).find("(clobber (reg:DI 2 v0))"),
            std::string::npos);
  EXPECT_EQ(run_parallel_hoist_case(/*runs_sched2=*/true, /*use_adddi3_parallel=*/true)
                .find("(clobber (reg:DI 2 v0))"),
            std::string::npos);
}

TEST(MipsIdiomUtilsTest, Muldi3UpgradesSiDeadWhenOtherWordDeadWithoutFirstMulDeadNote) {
  // Mirrors `flow.c:2510-2534` and `sched.c:2872-2956`: when `b`'s high word
  // (`v0`) was loaded from a spill slot so `first_mul` omits `REG_DEAD (reg:SI
  // 2 v0)`, `last_mul`'s `REG_DEAD (reg:SI 3 v1)` still upgrades to
  // `REG_DEAD (reg:DI 2 v0)` iff `v0` is dead after `first_mul` and overwritten
  // before any subsequent read (positive), and stays `REG_DEAD (reg:SI 3 v1)`
  // if `v0` is read between the multiplies or after `last_mul` (negatives).
  auto run_case = [](bool read_v0_between, bool read_v0_after) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (reg:SI 16 s0)))");
    b0.AddPatternOnly("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 19 s3))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 2 v0) 0) (const_int 0))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 64 hi) (mult:DI (zero_extend:DI (reg:SI 9 t1)) "
        "(zero_extend:DI (reg:SI 3 v1)))) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 66 accum) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 11 t3) (mult:SI (reg:SI 9 t1) (reg:SI 2 v0))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED (reg:SI 65 lo) "
        "(expr_list:REG_UNUSED (reg:SI 66 accum) (nil))))");
    if (read_v0_between) {
      b0.AddPatternOnly("(set (reg:SI 14 t6) (plus:SI (reg:SI 2 v0) (const_int 1)))");
    }
    const size_t last_mul_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 12 t4) (mult:SI (reg:SI 3 v1) (reg:SI 8 t0))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:DI 8 t0) "
        "(expr_list:REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED (reg:SI 65 lo) "
        "(expr_list:REG_UNUSED (reg:SI 66 accum) (nil))))))");
    if (read_v0_after) {
      b0.AddPatternOnly("(set (reg:SI 15 t7) (plus:SI (reg:SI 2 v0) (const_int 2)))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 13 t5) (const_int 2)))");
    }
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true);
    return cfg.rpo_blocks[0].instructions[last_mul_idx];
  };

  const std::string pos = run_case(/*read_v0_between=*/false, /*read_v0_after=*/false);
  EXPECT_NE(pos.find("REG_DEAD (reg:DI 2 v0)"), std::string::npos) << pos;
  EXPECT_EQ(pos.find("REG_DEAD (reg:SI 3 v1)"), std::string::npos) << pos;

  const std::string neg_between = run_case(/*read_v0_between=*/true, /*read_v0_after=*/false);
  EXPECT_NE(neg_between.find("(subreg:SI (reg:DI 2 v0) 1)"), std::string::npos) << neg_between;
  EXPECT_EQ(neg_between.find("REG_DEAD (reg:DI 2 v0)"), std::string::npos) << neg_between;
  EXPECT_NE(neg_between.find("REG_DEAD (reg:SI 3 v1)"), std::string::npos) << neg_between;

  const std::string neg_after = run_case(/*read_v0_between=*/false, /*read_v0_after=*/true);
  EXPECT_NE(neg_after.find("(subreg:SI (reg:DI 2 v0) 1)"), std::string::npos) << neg_after;
  EXPECT_EQ(neg_after.find("REG_DEAD (reg:DI 2 v0)"), std::string::npos) << neg_after;
  EXPECT_NE(neg_after.find("REG_DEAD (reg:SI 3 v1)"), std::string::npos) << neg_after;

  // Negative (annulled branch `SEQUENCE`): an annulled delay slot writing `v0`
  // does NOT execute on fallthrough, so when `v0` is live into fallthrough `b1`
  // it must NOT be treated as an unconditional kill of `v0`. By contrast, a
  // non-annulled delay slot writing `v0` executes unconditionally and DOES
  // allow the `DI` upgrade.
  auto run_branch_delay_case = [](bool annulled) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1, 2};
    b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (reg:SI 16 s0)))");
    b0.AddPatternOnly("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 19 s3))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 2 v0) 0) (const_int 0))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 64 hi) (mult:DI (zero_extend:DI (reg:SI 9 t1)) "
        "(zero_extend:DI (reg:SI 3 v1)))) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 66 accum) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 11 t3) (mult:SI (reg:SI 9 t1) (reg:SI 2 v0))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED (reg:SI 65 lo) "
        "(expr_list:REG_UNUSED (reg:SI 66 accum) (nil))))");
    const size_t last_mul_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 12 t4) (mult:SI (reg:SI 3 v1) (reg:SI 8 t0))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:DI 8 t0) "
        "(expr_list:REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED (reg:SI 65 lo) "
        "(expr_list:REG_UNUSED (reg:SI 66 accum) (nil))))))");
    if (annulled) {
      b0.AddPatternOnly(
          "(sequence[ (jump_insn/u (set (pc) (if_then_else (ne (reg:SI 14 t6) (const_int 0)) "
          "(label_ref 2) (pc)))) (insn/s (set (reg:SI 2 v0) (const_int 0))) ] )");
    } else {
      b0.AddPatternOnly(
          "(sequence[ (jump_insn (set (pc) (if_then_else (ne (reg:SI 14 t6) (const_int 0)) "
          "(label_ref 2) (pc)))) (insn (set (reg:SI 2 v0) (const_int 0))) ] )");
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.AddPatternOnly("(set (reg:SI 15 t7) (plus:SI (reg:SI 2 v0) (const_int 2)))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.AddPatternOnly("(set (reg:SI 15 t7) (const_int 0))");
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    cfg.sideband.basic_block_live_at_start[1] = {2};
    cfg.sideband.basic_block_live_at_start[2] = {};
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true);
    return cfg.rpo_blocks[0].instructions[last_mul_idx];
  };

  const std::string neg_annulled = run_branch_delay_case(/*annulled=*/true);
  EXPECT_NE(neg_annulled.find("(subreg:SI (reg:DI 2 v0) 1)"), std::string::npos) << neg_annulled;
  EXPECT_EQ(neg_annulled.find("REG_DEAD (reg:DI 2 v0)"), std::string::npos) << neg_annulled;
  EXPECT_NE(neg_annulled.find("REG_DEAD (reg:SI 3 v1)"), std::string::npos) << neg_annulled;

  const std::string pos_non_annulled = run_branch_delay_case(/*annulled=*/false);
  EXPECT_NE(pos_non_annulled.find("REG_DEAD (reg:DI 2 v0)"), std::string::npos) << pos_non_annulled;
  EXPECT_EQ(pos_non_annulled.find("REG_DEAD (reg:SI 3 v1)"), std::string::npos) << pos_non_annulled;

  // Positive + negative (multi-block `kDbr` CFG with empty
  // `basic_block_live_at_start`): falls back to `ComputeHardRegLiveIn` to
  // determine whether `v0` is dead vs live in successor `b1`.
  auto run_empty_live_at_start_case = [](bool succ_reads_v0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (reg:SI 16 s0)))");
    b0.AddPatternOnly("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 19 s3))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 2 v0) 0) (const_int 0))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 64 hi) (mult:DI (zero_extend:DI (reg:SI 9 t1)) "
        "(zero_extend:DI (reg:SI 3 v1)))) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 66 accum) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 11 t3) (mult:SI (reg:SI 9 t1) (reg:SI 2 v0))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED (reg:SI 65 lo) "
        "(expr_list:REG_UNUSED (reg:SI 66 accum) (nil))))");
    const size_t last_mul_idx = b0.instructions.size();
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 12 t4) (mult:SI (reg:SI 3 v1) (reg:SI 8 t0))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:DI 8 t0) "
        "(expr_list:REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED (reg:SI 65 lo) "
        "(expr_list:REG_UNUSED (reg:SI 66 accum) (nil))))))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    if (succ_reads_v0) {
      b1.AddPatternOnly("(set (reg:SI 15 t7) (plus:SI (reg:SI 2 v0) (const_int 2)))");
    } else {
      b1.AddPatternOnly("(set (reg:SI 2 v0) (const_int 0))");
      b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    }
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    // Leave `cfg.sideband.basic_block_live_at_start` empty to exercise fallback.
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true);
    return cfg.rpo_blocks[0].instructions[last_mul_idx];
  };

  const std::string pos_fallback = run_empty_live_at_start_case(/*succ_reads_v0=*/false);
  EXPECT_NE(pos_fallback.find("REG_DEAD (reg:DI 2 v0)"), std::string::npos) << pos_fallback;
  EXPECT_EQ(pos_fallback.find("REG_DEAD (reg:SI 3 v1)"), std::string::npos) << pos_fallback;

  const std::string neg_fallback = run_empty_live_at_start_case(/*succ_reads_v0=*/true);
  EXPECT_NE(neg_fallback.find("(subreg:SI (reg:DI 2 v0) 1)"), std::string::npos) << neg_fallback;
  EXPECT_EQ(neg_fallback.find("REG_DEAD (reg:DI 2 v0)"), std::string::npos) << neg_fallback;
  EXPECT_NE(neg_fallback.find("REG_DEAD (reg:SI 3 v1)"), std::string::npos) << neg_fallback;
}

TEST(MipsIdiomUtilsTest,
     RestoreNoConflictExtendClobbersConsultsSidebandLiveAtStartAndCrossBlockSucc) {
  // Mirrors `local-alloc.c:1317-1352, 1722-1838` (`combine_regs`): when an
  // overlapping GP32 `extendsidi2` pair (`t1 = t0; t0 = t0 >> 31`) in a
  // non-exit block `b1` is live-out to successor `b2 > b1`, `t0:DI` is NOT
  // block-local, so `RestoreNoConflictExtendClobbers` must NOT synthesize a
  // spurious `(REG_DEAD (reg:SI 8 t0))` on `t0 = t0 >> 31`.
  auto run_case = [](bool populate_sideband, bool di_live_in_b2) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 6 a2) (const_int 1))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.successors = {2};
    b1.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))");
    b1.AddPatternOnly("(set (reg:SI 9 t1) (reg:SI 8 t0))");
    b1.AddPatternOnly("(set (reg:SI 8 t0) (ashiftrt:SI (reg:SI 8 t0) (const_int 31)))");
    b1.AddPatternOnly("(set (mem:DI (reg:SI 5 a1)) (reg:DI 8 t0))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    if (!populate_sideband) {
      if (di_live_in_b2) {
        b2.AddPatternOnly("(set (mem:DI (reg:SI 6 a2)) (reg:DI 8 t0))");
      } else {
        b2.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
      }
      b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    }
    b2.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};
    if (populate_sideband) {
      cfg.sideband.basic_block_live_at_start[0] = {4, 5, 31};
      cfg.sideband.basic_block_live_at_start[1] = {4, 5, 6, 31};
      if (di_live_in_b2) {
        cfg.sideband.basic_block_live_at_start[2] = {6, 8, 9, 31};
      } else {
        cfg.sideband.basic_block_live_at_start[2] = {31};
      }
    }
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true);
    std::string b1_text;
    for (const std::string& insn : cfg.rpo_blocks[1].instructions) {
      b1_text += insn;
      b1_text.push_back('\n');
    }
    return b1_text;
  };

  // Sideband-first path: even with empty `b2`, `basic_block_live_at_start[2]`
  // suppresses `REG_DEAD (reg:SI 8 t0)` when `t0`/`t1` is live-in at `b2`.
  const std::string sb_live = run_case(/*populate_sideband=*/true, /*di_live_in_b2=*/true);
  EXPECT_NE(sb_live.find("(clobber (reg:DI 8 t0))"), std::string::npos) << sb_live;
  EXPECT_EQ(sb_live.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << sb_live;

  const std::string sb_dead = run_case(/*populate_sideband=*/true, /*di_live_in_b2=*/false);
  EXPECT_NE(sb_dead.find("(clobber (reg:DI 8 t0))"), std::string::npos) << sb_dead;
  EXPECT_NE(sb_dead.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << sb_dead;

  // Fallback path (empty `basic_block_live_at_start`): computes cross-block
  // live-in across `b2 > b1`.
  const std::string fb_live = run_case(/*populate_sideband=*/false, /*di_live_in_b2=*/true);
  EXPECT_NE(fb_live.find("(clobber (reg:DI 8 t0))"), std::string::npos) << fb_live;
  EXPECT_EQ(fb_live.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << fb_live;

  const std::string fb_dead = run_case(/*populate_sideband=*/false, /*di_live_in_b2=*/false);
  EXPECT_NE(fb_dead.find("(clobber (reg:DI 8 t0))"), std::string::npos) << fb_dead;
  EXPECT_NE(fb_dead.find("REG_DEAD (reg:SI 8 t0)"), std::string::npos) << fb_dead;
}

TEST(MipsIdiomUtilsTest, RestoreDiSubwordAccessesAndMuldi3DiDefPositiveAndNegative) {
  // Mirrors `final.c:1928-1946` (`alter_subreg`), `optabs.c:1030-1154`
  // (`muldi3` expansion + `product_high` additions), and
  // `sched.c:1669-1708, 1854-1874`:
  // 1. A `muldi3` operand pair defined by a full `(set (reg:DI a2) (mem:DI ...))`
  //    wraps its `alter_subreg`-collapsed `SImode` words to
  //    `(subreg:SI (reg:DI 6 a2) 0/1)`.
  // 2. An active intra-block `(set (reg:DI t0) ...)` followed by a partial
  //    high-word RMW update and a low-word `and:SI` read before a full
  //    `(reg:DI t0)` consumer restores `(subreg:SI (reg:DI 8 t0) 0/1)` (positive).
  // 3. When `t0:DI` has no future `DImode` consumer before overwrite, or a word
  //    is stored to a stack `MEM`, or under `gp64=true`, bare `SImode` regs stay
  //    unwrapped (negative).
  const CompilationProfile mips1_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};

  auto run_case = [&](bool has_future_di_consumer, bool gp64) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DI 6 a2) (mem:DI (reg:SI 16 s0)))");
    b0.AddPatternOnly("(set (reg:DI 4 a0) (mem:DI (reg:SI 17 s1)))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 64 hi) (mult:DI (zero_extend:DI (reg:SI 7 a3)) "
        "(zero_extend:DI (reg:SI 5 a1)))) (clobber (reg:SI 66 accum)) ] )");
    b0.AddPatternOnly(
        "(set (reg:DI 8 t0) (reg:DI 64 hi)) (expr_list:REG_UNUSED (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 7 a3) (reg:SI 4 a0))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    b0.AddPatternOnly("(set (reg:SI 10 t2) (reg:SI 65 lo))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 5 a1) (reg:SI 6 a2))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    b0.AddPatternOnly("(set (reg:SI 11 t3) (reg:SI 65 lo))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 10 t2)))");
    b0.AddPatternOnly("(set (reg:SI 12 t4) (and:SI (reg:SI 9 t1) (const_int 255)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 9 t1))");
    if (has_future_di_consumer) {
      b0.AddPatternOnly("(set (mem:DI (reg:SI 18 s2)) (reg:DI 8 t0))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 8 t0) (const_int 0))");
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 12 t4)))");
    }
    b0.SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&cfg, gp64, /*fp64=*/false, /*runs_sched2=*/true, &mips1_o2);
    return cfg.rpo_blocks[0].instructions;
  };

  // Positive: `muldi3` wraps `a2`/`a0` DI-defined operands; `t0` high-word RMW
  // and `t1` `and:SI` read wrap to `subreg:SI (reg:DI 8 t0) 0/1`; stack store
  // of `t1` stays unwrapped.
  const std::vector<std::string> pos = run_case(/*has_future_di_consumer=*/true, /*gp64=*/false);
  ASSERT_EQ(pos.size(), 12u);
  EXPECT_NE(pos[2].find("(subreg:SI (reg:DI 6 a2) 1)"), std::string::npos) << pos[2];
  EXPECT_NE(pos[2].find("(subreg:SI (reg:DI 4 a0) 1)"), std::string::npos) << pos[2];
  EXPECT_NE(pos[4].find("(subreg:SI (reg:DI 4 a0) 0)"), std::string::npos) << pos[4];
  EXPECT_NE(pos[6].find("(subreg:SI (reg:DI 6 a2) 0)"), std::string::npos) << pos[6];
  EXPECT_NE(pos[8].find("(set (subreg:SI (reg:DI 8 t0) 0) (plus:SI (subreg:SI (reg:DI 8 t0) 0)"),
            std::string::npos)
      << pos[8];
  EXPECT_EQ(pos[3].find("REG_UNUSED"), std::string::npos) << pos[3];
  EXPECT_NE(pos[9].find("(and:SI (subreg:SI (reg:DI 8 t0) 1) (const_int 255))"), std::string::npos)
      << pos[9];
  EXPECT_EQ(pos[10].find("(subreg:SI (reg:DI 8 t0)"), std::string::npos) << pos[10];

  // Negative 1: without a future `DImode` consumer of `t0`, `t0` partial update
  // and `t1` `and:SI` read stay bare `reg:SI`, and `REG_UNUSED` stays intact.
  const std::vector<std::string> neg_no_cons =
      run_case(/*has_future_di_consumer=*/false, /*gp64=*/false);
  ASSERT_EQ(neg_no_cons.size(), 13u);
  EXPECT_NE(neg_no_cons[3].find("REG_UNUSED (reg:SI 8 t0)"), std::string::npos) << neg_no_cons[3];
  EXPECT_EQ(neg_no_cons[8].find("(subreg:SI (reg:DI 8 t0)"), std::string::npos) << neg_no_cons[8];
  EXPECT_EQ(neg_no_cons[9].find("(subreg:SI (reg:DI 8 t0)"), std::string::npos) << neg_no_cons[9];

  // Negative 2: under `gp64=true`, nothing is wrapped.
  const std::vector<std::string> neg_gp64 =
      run_case(/*has_future_di_consumer=*/true, /*gp64=*/true);
  ASSERT_EQ(neg_gp64.size(), 12u);
  EXPECT_EQ(neg_gp64[2].find("subreg:SI"), std::string::npos) << neg_gp64[2];
  EXPECT_EQ(neg_gp64[8].find("subreg:SI"), std::string::npos) << neg_gp64[8];
  EXPECT_EQ(neg_gp64[9].find("subreg:SI"), std::string::npos) << neg_gp64[9];

  // Negative 3: when a bare `SImode` RMW write of `t0` has its `SET_DEST`
  // rejected (here carrying `(REG_DEAD (reg:SI 8 t0))` before a `subreg` read
  // of `t1`), BOTH dest and src must remain bare `reg:SI` (no hybrid
  // bare-dest / `subreg`-src rewrite).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (reg:SI 16 s0)))");
    b0.AddPatternOnly(
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 10 t2))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (subreg:SI (reg:DI 8 t0) 1))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &mips1_o2);
    const std::string& rmw = cfg.rpo_blocks[0].instructions[1];
    EXPECT_EQ(rmw.find("subreg:SI"), std::string::npos) << rmw;
    EXPECT_NE(rmw.find("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 10 t2)))"),
              std::string::npos)
        << rmw;
  }
}

TEST(MipsIdiomUtilsTest, IsGcc272OptabsLibcallSymbolAndPatternExactGrammar) {
  // Positive: every symbol family initialized by `optabs.c:3923-3983, 4103-4297`
  // (`machmode.def:72-84`).
  for (std::string_view sym : {
           "__addsi3",     "__udivsi3",   "__divdi3",      "__umodti3",     "__divmoddi4",
           "__udivmodsi4", "__negdi2",    "__one_cmpldi2", "__ffsdi2",      "__cmpdi2",
           "__cmppdi2",    "__ucmpdi2",   "__ashldi3",     "__lshrti3",     "__umaxsi3",
           "__addsf3",     "__subdf3",    "__mulxf3",      "__divtf3",      "__mindf3",
           "__maxsf3",     "__ftruncdf2", "__negsf2",      "__cmpdf2",      "cabs",
           "ffs",          "__gcc_bcmp",  "__extendsfdf2", "__extenddftf2", "__truncdfsf2",
           "__trunctfdf2", "__eqhf2",     "__nesf2",       "__gtdf2",       "__gexf2",
           "__lttf2",      "__ledf2",     "__floatsisf",   "__floatdidf",   "__floattitf",
           "__fixsfsi",    "__fixdfdi",   "__fixtfti",     "__fixunssfsi",  "__fixunsdfdi",
           "__fixunstfti",
       }) {
    EXPECT_TRUE(IsGcc272OptabsLibcallSymbol(sym)) << "Expected optabs libcall: " << sym;
  }

  // Negative: retail `__*` symbols, standard libc block helpers (never wrapped
  // in `emit_libcall_block`), and invalid mode/arity/opname combinations.
  for (std::string_view sym : {
           "__osDisableInt",
           "__osGetSR",
           "__osRestoreInt",
           "__internal_helper",
           "memcpy",
           "bcopy",
           "memcmp",
           "memset",
           "bzero",
           "__udivsf3",
           "__ftruncsi2",
           "__addqi3",
           "__addhi3",
           "__addsi2",
           "__divdi4",
           "__divmodsf4",
           "__eqdi2",
           "__floatqisf",
           "__fixsfqi",
           "__extenddfsf2",
           "__truncsfdf2",
           "__cmpqi2",
           "__cmppdi3",
           "user_div64",
           "",
           "__",
           "___",
       }) {
    EXPECT_FALSE(IsGcc272OptabsLibcallSymbol(sym)) << "Unexpected optabs libcall: " << sym;
  }

  auto pos_pat = ParsePatternAndNotes(
      "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"__divdi3\"))) "
      "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
  ASSERT_TRUE(pos_pat.ok());
  EXPECT_TRUE(IsGcc272OptabsLibcallPattern(pos_pat->pattern));

  auto neg_pat = ParsePatternAndNotes(
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"__osDisableInt\"))) "
      "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
  ASSERT_TRUE(neg_pat.ok());
  EXPECT_FALSE(IsGcc272OptabsLibcallPattern(neg_pat->pattern));
}

TEST(MipsIdiomUtilsTest, HoistedSignFillRegAndOneSidedMuldi3SubregPositiveAndNegative) {
  const CompilationProfile o1_r4000{.optimize_level = 1,
                                    .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};
  auto build_cfg = [](bool preheader_sra, bool clobber_src_in_loop) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(3);
    // B0 (preheader): defines `$14 t6` and (in positive) hoists `$16 s0 = $14 >> 31`.
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 14 t6) (plus:SI (reg:SI 13 t5) (const_int 1)))",
        preheader_sra ? "(set (reg:SI 16 s0) (ashiftrt:SI (reg:SI 14 t6) (const_int 31)))"
                      : "(set (reg:SI 16 s0) (const_int 0))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    // B1 (loop body -> [B1, B2]): extends `$14` into `$2:$3` using hoisted `$16`,
    // then feeds a 32-bit `muldi3` where operand B loads its high word into `$6`
    // after `umulsidi3($3, $7)` (`optabs.c:1030-1154, 2429-2526`).
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0, 1};
    cfg.rpo_blocks[1].successors = {1, 2};
    cfg.rpo_blocks[1].instructions = {
        "(set (reg:SI 3 v1) (reg:SI 14 t6))",
        "(set (reg:SI 2 v0) (reg:SI 16 s0))",
        "(parallel[ (set (reg:DI 64 hi) (mult:DI (zero_extend:DI (reg:SI 3 v1)) "
        "(zero_extend:DI (reg:SI 7 a3)))) (clobber (reg:SI 66 accum)) ] )",
        "(set (reg:DI 4 a0) (reg:DI 64 hi))",
        "(set (reg:SI 6 a2) (mem:SI (reg:SI 6 a2)))",
        "(parallel[ (set (reg:SI 6 a2) (mult:SI (reg:SI 3 v1) (reg:SI 6 a2))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
        "(set (subreg:SI (reg:DI 4 a0) 0) (plus:SI (subreg:SI (reg:DI 4 a0) 0) (reg:SI 6 a2)))",
        "(parallel[ (set (reg:SI 7 a3) (mult:SI (reg:SI 7 a3) (reg:SI 2 v0))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        "(set (subreg:SI (reg:DI 4 a0) 0) (plus:SI (subreg:SI (reg:DI 4 a0) 0) (reg:SI 7 a3)))",
    };
    if (clobber_src_in_loop) {
      cfg.rpo_blocks[1].instructions.push_back(
          "(set (reg:SI 14 t6) (plus:SI (reg:SI 14 t6) (const_int 1)))");
    }
    cfg.rpo_blocks[1].instructions.push_back(
        "(set (pc) (if_then_else (ne:SI (reg:SI 12 t4) (const_int 0)) (label_ref L0) (pc)))");
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].predecessors = {1};
    cfg.rpo_blocks[2].instructions = {"(use (reg/i:DI 4 a0))"};
    cfg.rpo_blocks[2].SyncRtlInsnsFromInstructions();
    return cfg;
  };

  // Positive: hoisted preheader sign-fill + one-sided `muldi3` wraps `$2:$3`
  // into `(subreg:SI (reg:DI 2 v0) 0/1)`, leaves non-pair `$6`/`$7` unwrapped,
  // and inserts `(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))`.
  {
    RtlControlFlowGraph pos = build_cfg(/*preheader_sra=*/true, /*clobber_src_in_loop=*/false);
    RestoreNoConflictExtendClobbers(&pos, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/false,
                                    &o1_r4000);
    const std::string b1 = pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(b1, "(clobber (reg:DI 2 v0))")) << b1;
    EXPECT_TRUE(absl::StrContains(b1, "(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 14 t6))")) << b1;
    EXPECT_TRUE(absl::StrContains(b1, "(set (subreg:SI (reg:DI 2 v0) 0) (reg:SI 16 s0))")) << b1;
    EXPECT_TRUE(absl::StrContains(b1, "(zero_extend:DI (subreg:SI (reg:DI 2 v0) 1))")) << b1;
    EXPECT_TRUE(absl::StrContains(b1, "REG_DEAD (reg:DI 2 v0)")) << b1;
    EXPECT_FALSE(absl::StrContains(b1, "(reg:DI 6 a2)")) << b1;
  }

  // Negative 1: when preheader sets `$16 = 0` (not `ashiftrt($14, 31)`),
  // `IsHoistedSignFillReg` must reject and leave `$2:$3` unwrapped.
  {
    RtlControlFlowGraph neg_no_sra =
        build_cfg(/*preheader_sra=*/false, /*clobber_src_in_loop=*/false);
    RestoreNoConflictExtendClobbers(&neg_no_sra, /*gp64=*/false, /*fp64=*/false,
                                    /*runs_sched2=*/false, &o1_r4000);
    const std::string b1 = neg_no_sra.FormatSummary();
    EXPECT_FALSE(absl::StrContains(b1, "(clobber (reg:DI 2 v0))")) << b1;
    EXPECT_FALSE(absl::StrContains(b1, "(subreg:SI (reg:DI 2 v0)")) << b1;
  }

  // Negative 2: when the loop body overwrites `$14 t6` along the back-edge,
  // `$16 == ($14 >> 31)` does NOT hold on every reaching path and must NOT match.
  {
    RtlControlFlowGraph neg_clob = build_cfg(/*preheader_sra=*/true, /*clobber_src_in_loop=*/true);
    RestoreNoConflictExtendClobbers(&neg_clob, /*gp64=*/false, /*fp64=*/false,
                                    /*runs_sched2=*/false, &o1_r4000);
    const std::string b1 = neg_clob.FormatSummary();
    EXPECT_FALSE(absl::StrContains(b1, "(clobber (reg:DI 2 v0))")) << b1;
    EXPECT_FALSE(absl::StrContains(b1, "(subreg:SI (reg:DI 2 v0)")) << b1;
  }

  // Negative 3 (`config/mips/mips.h:1203-1210` `CALL_USED_REGISTERS`): a
  // `CALL_INSN` between `sra $24, $16, 31` and `move $18, $24` clobbers `$24`
  // (`$t8`) and must block hoisted sign-fill matching (whereas without the call
  // the exact same sequence wraps `$18:$19`).
  auto build_call_clobber_cfg = [](bool insert_call) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 24 t8) (ashiftrt:SI (reg:SI 16 s0) (const_int 31)))",
    };
    if (insert_call) {
      cfg.rpo_blocks[0].instructions.push_back(
          "(parallel[ (call (mem:SI (symbol_ref:SI \"helper\")) (const_int 16)) "
          "(clobber (reg:SI 31 ra)) ] )");
    }
    cfg.rpo_blocks[0].instructions.push_back("(set (reg:SI 19 s3) (reg:SI 16 s0))");
    cfg.rpo_blocks[0].instructions.push_back("(set (reg:SI 18 s2) (reg:SI 24 t8))");
    cfg.rpo_blocks[0].instructions.push_back("(use (reg/i:DI 18 s2))");
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };
  {
    RtlControlFlowGraph ctrl_pos = build_call_clobber_cfg(/*insert_call=*/false);
    RestoreNoConflictExtendClobbers(&ctrl_pos, /*gp64=*/false, /*fp64=*/false,
                                    /*runs_sched2=*/false, &o1_r4000);
    EXPECT_TRUE(absl::StrContains(ctrl_pos.FormatSummary(), "(clobber (reg:DI 18 s2))"))
        << ctrl_pos.FormatSummary();

    RtlControlFlowGraph neg_t8_call = build_call_clobber_cfg(/*insert_call=*/true);
    RestoreNoConflictExtendClobbers(&neg_t8_call, /*gp64=*/false, /*fp64=*/false,
                                    /*runs_sched2=*/false, &o1_r4000);
    const std::string out = neg_t8_call.FormatSummary();
    EXPECT_FALSE(absl::StrContains(out, "(clobber (reg:DI 18 s2))")) << out;
    EXPECT_FALSE(absl::StrContains(out, "(subreg:SI (reg:DI 18 s2)")) << out;
  }

  // Negative 4 + positive control (MIPS call delay-slot execution order):
  // `sra $8, $16, 31` in a `CALL_INSN`'s delay slot executes BEFORE the call
  // transfers control and clobbers caller-saved `$8 ($t0)`, so it must NOT
  // validate post-call `move $18, $8`; callee-saved `$17 ($s1)` in the exact
  // same call delay slot survives the call and DOES validate `move $18, $17`.
  auto build_call_delay_cfg = [](const char* hi_reg_str) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        absl::StrCat("(sequence[ (call_insn (parallel[ (call (mem:SI (symbol_ref:SI \"helper\")) "
                     "(const_int 16)) (clobber (reg:SI 31 ra)) ] )) "
                     "(insn (set (reg:SI ",
                     hi_reg_str, ") (ashiftrt:SI (reg:SI 16 s0) (const_int 31)))) ] )"),
        "(set (reg:SI 19 s3) (reg:SI 16 s0))",
        absl::StrCat("(set (reg:SI 18 s2) (reg:SI ", hi_reg_str, "))"),
        "(use (reg/i:DI 18 s2))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };
  {
    RtlControlFlowGraph neg_slot_caller_saved = build_call_delay_cfg("8 t0");
    RestoreNoConflictExtendClobbers(&neg_slot_caller_saved, /*gp64=*/false, /*fp64=*/false,
                                    /*runs_sched2=*/false, &o1_r4000);
    const std::string out_neg = neg_slot_caller_saved.FormatSummary();
    EXPECT_FALSE(absl::StrContains(out_neg, "(clobber (reg:DI 18 s2))")) << out_neg;
    EXPECT_FALSE(absl::StrContains(out_neg, "(subreg:SI (reg:DI 18 s2)")) << out_neg;

    RtlControlFlowGraph pos_slot_callee_saved = build_call_delay_cfg("17 s1");
    RestoreNoConflictExtendClobbers(&pos_slot_callee_saved, /*gp64=*/false, /*fp64=*/false,
                                    /*runs_sched2=*/false, &o1_r4000);
    const std::string out_pos = pos_slot_callee_saved.FormatSummary();
    EXPECT_TRUE(absl::StrContains(out_pos, "(clobber (reg:DI 18 s2))")) << out_pos;
    EXPECT_TRUE(absl::StrContains(out_pos, "(set (subreg:SI (reg:DI 18 s2) 0) (reg:SI 17 s1))"))
        << out_pos;
  }
}

TEST(MipsIdiomUtilsTest, SkipsGp32MovdiLoadFoldWhenHighWordFeedsSubwordStore) {
  // Mirrors big-endian MIPS32 (`WORDS_BIG_ENDIAN == 1`, `config/mips/mips.h:168`):
  // truncating a `DImode` pair `(r0, r0+1)` to `HI`/`QI` reads the low word
  // `r0+1`, never the high word `r0`. If `r0` is directly stored as `HI`/`QI`,
  // `[lw r0, off(fp); lw r0+1, off+4(fp)]` are independent `SImode`-promoted
  // narrow parameters (`function.c:assign_parms`), not a `movdi` load.
  RtlControlFlowGraph cfg;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  const absl::btree_set<int> empty_set;
  MipsWitnessedDiFoldOptions opts;

  // Negative: `$4` feeds `(mem:HI ...)` store -> MUST NOT fold into `movdi`.
  {
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {
        ParseBlockInsns({
            "(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 176))))",
            "(set (reg:SI 5 a1) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 180))))",
            "(set (mem:HI (reg:SI 30 $fp)) (subreg:HI (reg:SI 4 a0) 0))",
            "(set (mem:HI (plus:SI (reg:SI 30 $fp) (const_int 2))) (subreg:HI (reg:SI 5 a1) 0))",
        }),
    };
    EXPECT_FALSE(
        TryFoldGp32DiWitnessedIdioms(cfg, /*frame_size=*/128, empty_set, empty_set, opts, &blocks));
    EXPECT_EQ(blocks[0].size(), 4u);
  }

  // Positive control: `$4:$5` stored as 8-byte-aligned `SImode` pair (no `HI`/`QI`
  // subword store of `$4`) DOES fold into `movdi`.
  {
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {
        ParseBlockInsns({
            "(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 176))))",
            "(set (reg:SI 5 a1) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 180))))",
            "(set (mem:SI (reg:SI 8 t0)) (reg:SI 4 a0))",
            "(set (mem:SI (plus:SI (reg:SI 8 t0) (const_int 4))) (reg:SI 5 a1))",
        }),
    };
    EXPECT_TRUE(
        TryFoldGp32DiWitnessedIdioms(cfg, /*frame_size=*/128, empty_set, empty_set, opts, &blocks));
    EXPECT_TRUE(absl::StrContains(blocks[0][0].ToGccPrintRtlString(), "(set (reg:DI 4 a0)"));
  }

  // Positive (CALL_INSN clobber boundary): caller-saved `$4` is clobbered by a
  // `CALL_INSN` before a subsequent `(mem:HI ...)` store of `$4`, so the
  // post-call `sh` does NOT suppress folding the pre-call `movdi` load.
  {
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {
        ParseBlockInsns({
            "(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 176))))",
            "(set (reg:SI 5 a1) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 180))))",
            "(set (mem:SI (reg:SI 8 t0)) (reg:SI 4 a0))",
            "(set (mem:SI (plus:SI (reg:SI 8 t0) (const_int 4))) (reg:SI 5 a1))",
            "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 0)) "
            "(clobber (reg:SI 31 ra)) ] )",
            "(set (mem:HI (reg:SI 30 $fp)) (subreg:HI (reg:SI 4 a0) 0))",
        }),
    };
    EXPECT_TRUE(
        TryFoldGp32DiWitnessedIdioms(cfg, /*frame_size=*/128, empty_set, empty_set, opts, &blocks));
    EXPECT_TRUE(absl::StrContains(blocks[0][0].ToGccPrintRtlString(), "(set (reg:DI 4 a0)"));
  }

  // Negative (`SEQUENCE [call_insn, delay_slot]`): in MIPS execution order,
  // the call delay slot (`children[1]`) executes BEFORE the call (`children[0]`),
  // so a `(mem:HI ...)` store of `$4` in the delay slot consumes the pre-call
  // `$4` and MUST suppress `movdi` load folding.
  {
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {
        ParseBlockInsns({
            "(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 176))))",
            "(set (reg:SI 5 a1) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 180))))",
            "(set (mem:SI (reg:SI 8 t0)) (reg:SI 4 a0))",
            "(set (mem:SI (plus:SI (reg:SI 8 t0) (const_int 4))) (reg:SI 5 a1))",
            "(sequence[ "
            "(call_insn 0 0 0 (parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int "
            "0)) "
            "(clobber (reg:SI 31 ra)) ] ) -1 (nil) (nil)) "
            "(insn 0 0 0 (set (mem:HI (reg:SI 30 $fp)) (subreg:HI (reg:SI 4 a0) 0)) -1 (nil) "
            "(nil)) "
            "] )",
        }),
    };
    TryFoldGp32DiWitnessedIdioms(cfg, /*frame_size=*/128, empty_set, empty_set, opts, &blocks);
    EXPECT_FALSE(absl::StrContains(blocks[0][0].ToGccPrintRtlString(), "(set (reg:DI 4 a0)"));
  }
}

TEST(MipsIdiomUtilsTest, ApplyExtendSubregSuppressesRegDeadWhenFollowedByInPlaceDiRmw) {
  // Mirrors `expr.c:store_expr` + `flow.c:2506-2515` (`!dead_or_set_p`):
  // when a GP32 `sign_extend:DI` into `a0:a1` (`4`) feeds an in-place
  // `adddi3` RMW on `a0:a1` that is followed by a second in-place `DImode` RMW
  // on `a0:a1` before death/overwrite, `a0:a1` is a multi-def accumulator and
  // the first `adddi3` must NOT receive `(REG_DEAD (reg:DI 4 a0))`. Without a
  // subsequent in-place `DImode` RMW (single-use extend temp), `(REG_DEAD
  // (reg:DI 4 a0))` IS attached.
  auto make_cfg = [](bool has_second_rmw) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    std::vector<std::string> insns = {
        "(set (reg:SI 5 a1) (reg:SI 4 a0))",
        "(set (reg:SI 4 a0) (ashiftrt:SI (reg:SI 4 a0) (const_int 31))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(parallel[ (set (reg:DI 4 a0) (plus:DI (reg:DI 4 a0) (reg:DI 6 a2))) "
        "(clobber (reg:SI 2 v0)) ] ) "
        "(expr_list:REG_DEAD (reg:DI 6 a2) (expr_list:REG_UNUSED (reg:SI 2 v0) (nil)))",
    };
    if (has_second_rmw) {
      insns.push_back(
          "(parallel[ (set (reg:DI 4 a0) (plus:DI (reg:DI 4 a0) (reg:DI 8 t0))) "
          "(clobber (reg:SI 2 v0)) ] ) "
          "(expr_list:REG_DEAD (reg:DI 8 t0) (expr_list:REG_UNUSED (reg:SI 2 v0) (nil)))");
    }
    insns.push_back("(set (reg/i:DI 2 v0) (reg:DI 4 a0)) (expr_list:REG_DEAD (reg:DI 4 a0) (nil))");
    insns.push_back("(use (reg/i:DI 2 v0))");
    cfg.rpo_blocks[0].instructions = std::move(insns);
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };
  CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};

  // Positive: second in-place RMW suppresses `REG_DEAD (reg:DI 4 a0)` on first `adddi3`.
  {
    RtlControlFlowGraph pos = make_cfg(/*has_second_rmw=*/true);
    RestoreNoConflictExtendClobbers(&pos, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/false,
                                    &o1_prof);
    bool checked_first_add = false;
    for (const std::string& insn : pos.rpo_blocks[0].instructions) {
      if (absl::StrContains(insn, "(plus:DI (reg:DI 4 a0) (reg:DI 6 a2))")) {
        checked_first_add = true;
        EXPECT_FALSE(absl::StrContains(insn, "REG_DEAD (reg:DI 4 a0)")) << pos.FormatSummary();
      }
    }
    EXPECT_TRUE(checked_first_add) << pos.FormatSummary();
  }

  // Negative 1: without a subsequent in-place `DImode` RMW, the first `adddi3`
  // retains `(REG_DEAD (reg:DI 4 a0))`.
  {
    RtlControlFlowGraph neg = make_cfg(/*has_second_rmw=*/false);
    RestoreNoConflictExtendClobbers(&neg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/false,
                                    &o1_prof);
    bool checked_first_add = false;
    for (const std::string& insn : neg.rpo_blocks[0].instructions) {
      if (absl::StrContains(insn, "(plus:DI (reg:DI 4 a0) (reg:DI 6 a2))")) {
        checked_first_add = true;
        EXPECT_TRUE(absl::StrContains(insn, "REG_DEAD (reg:DI 4 a0)")) << neg.FormatSummary();
      }
    }
    EXPECT_TRUE(checked_first_add) << neg.FormatSummary();
  }

  // Negative 2 (`config/mips/mips.h:1203-1210`): `$24:$25` (`t8:t9`) is
  // call-used, so an intervening `CALL_INSN` stops the forward scan for a
  // subsequent in-place `DImode` RMW and the first `adddi3` retains
  // `(REG_DEAD (reg:DI 24 t8))`.
  {
    RtlControlFlowGraph neg_t8;
    neg_t8.pass = RtlPassKind::kJump2;
    neg_t8.rpo_blocks.resize(1);
    neg_t8.rpo_blocks[0].id = 0;
    neg_t8.rpo_blocks[0].instructions = {
        "(set (reg:SI 25 t9) (reg:SI 24 t8))",
        "(set (reg:SI 24 t8) (ashiftrt:SI (reg:SI 24 t8) (const_int 31))) "
        "(expr_list:REG_DEAD (reg:SI 24 t8) (nil))",
        "(parallel[ (set (reg:DI 24 t8) (plus:DI (reg:DI 24 t8) (reg:DI 6 a2))) "
        "(clobber (reg:SI 2 v0)) ] ) "
        "(expr_list:REG_DEAD (reg:DI 6 a2) (expr_list:REG_UNUSED (reg:SI 2 v0) (nil)))",
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )",
        "(parallel[ (set (reg:DI 24 t8) (plus:DI (reg:DI 24 t8) (reg:DI 8 t0))) "
        "(clobber (reg:SI 2 v0)) ] ) "
        "(expr_list:REG_DEAD (reg:DI 8 t0) (expr_list:REG_UNUSED (reg:SI 2 v0) (nil)))",
        "(set (reg/i:DI 2 v0) (reg:DI 24 t8)) (expr_list:REG_DEAD (reg:DI 24 t8) (nil))",
        "(use (reg/i:DI 2 v0))",
    };
    neg_t8.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&neg_t8, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/false,
                                    &o1_prof);
    bool checked_t8_add = false;
    for (const std::string& insn : neg_t8.rpo_blocks[0].instructions) {
      if (absl::StrContains(insn, "(plus:DI (reg:DI 24 t8) (reg:DI 6 a2))")) {
        checked_t8_add = true;
        EXPECT_TRUE(absl::StrContains(insn, "REG_DEAD (reg:DI 24 t8)")) << neg_t8.FormatSummary();
      }
    }
    EXPECT_TRUE(checked_t8_add) << neg_t8.FormatSummary();
  }
}

TEST(MipsIdiomUtilsTest, NoConflictExtendSurvivesCallOnlyForCalleeSavedDiPair) {
  // Mirrors `config/mips/mips.h:1203-1210` (`CALL_USED_REGISTERS`) +
  // `optabs.c:2429-2526`: a `CALL_INSN` between a GP32 `sign_extend:DI` into a
  // callee-saved pair (`$s0:$s1`, reg 16) and its `DImode` consumer does NOT
  // clobber the pair, so `(clobber (reg:DI 16 s0))` MUST be restored (positive);
  // for a call-used pair (`$a2:$a3`, reg 6), the call clobbers the pair so no
  // clobber marker is inserted (negative).
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  auto run_case = [&](int dh, const std::string& hi_name, const std::string& lo_name) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        absl::StrCat("(set (reg:SI ", dh + 1, " ", lo_name, ") (reg:SI 4 a0))"),
        absl::StrCat("(set (reg:SI ", dh, " ", hi_name, ") (ashiftrt:SI (reg:SI ", dh + 1, " ",
                     lo_name, ") (const_int 31)))"),
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )",
        absl::StrCat("(parallel[ (set (reg:DI 2 v0) (plus:DI (reg:DI ", dh, " ", hi_name,
                     ") (reg:DI 8 t0))) (clobber (reg:SI 10 t2)) ] )"),
        "(use (reg/i:DI 2 v0))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/false,
                                    &o1_prof);
    return cfg;
  };

  // Positive: callee-saved `$s0:$s1` (`16:17`).
  {
    const RtlControlFlowGraph pos = run_case(16, "s0", "s1");
    EXPECT_TRUE(absl::StrContains(pos.FormatSummary(), "(clobber (reg:DI 16 s0))"))
        << pos.FormatSummary();
  }
  // Negative: call-used `$a2:$a3` (`6:7`).
  {
    const RtlControlFlowGraph neg = run_case(6, "a2", "a3");
    EXPECT_FALSE(absl::StrContains(neg.FormatSummary(), "(clobber (reg:DI 6 a2))"))
        << neg.FormatSummary();
  }
}

TEST(MipsIdiomUtilsTest, RestoreDiSubwordAccessesChecksImmediateSuccessorDiConsumer) {
  // Mirrors `optabs.c:1030-1154` (`muldi3`) + `final.c:1928-1946`: when block
  // `B0` sets a GP32 `SImode` word half of `$s0:$s1` (`16:17`) and an immediate
  // successor `B1` consumes `(reg:DI 16 s0)`, `RestoreDiSubwordAccessesInBlock`
  // wraps the half write into `(subreg:SI (reg:DI 16 s0) w)` (positive). When
  // `B1` only reads `(reg:SI 16 s0)` or overwrites `$s0` before any `DImode`
  // read, the write stays bare `(reg:SI ...)` (negative).
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  auto run_case = [&](const std::vector<std::string>& b1_insns) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:DI 16 s0) (reg:DI 4 a0))",
        "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 8 t0)))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].instructions = b1_insns;
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();

    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/false,
                                    &o1_prof);
    return cfg;
  };

  // Positive: successor `B1` consumes `(reg:DI 16 s0)`.
  {
    const RtlControlFlowGraph pos = run_case({
        "(parallel[ (set (reg/i:DI 2 v0) (plus:DI (reg:DI 16 s0) (reg:DI 6 a2))) "
        "(clobber (reg:SI 8 t0)) ] )",
        "(use (reg/i:DI 2 v0))",
    });
    EXPECT_TRUE(
        absl::StrContains(pos.rpo_blocks[0].instructions[1], "(subreg:SI (reg:DI 16 s0) 0)"))
        << pos.FormatSummary();
  }
  // Negative 1: successor `B1` only reads `SImode` `$s0` and `$s1`.
  {
    const RtlControlFlowGraph neg_si = run_case({
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1)))",
        "(use (reg/i:SI 2 v0))",
    });
    EXPECT_FALSE(absl::StrContains(neg_si.rpo_blocks[0].instructions[1], "subreg:SI"))
        << neg_si.FormatSummary();
  }
  // Negative 2: successor `B1` overwrites `$s0` before any `DImode` read.
  {
    const RtlControlFlowGraph neg_clobber = run_case({
        "(set (reg:SI 16 s0) (const_int 9))",
        "(parallel[ (set (reg/i:DI 2 v0) (plus:DI (reg:DI 16 s0) (reg:DI 6 a2))) "
        "(clobber (reg:SI 8 t0)) ] )",
        "(use (reg/i:DI 2 v0))",
    });
    EXPECT_FALSE(absl::StrContains(neg_clobber.rpo_blocks[0].instructions[1], "subreg:SI"))
        << neg_clobber.FormatSummary();
  }
  // Negative 3: successor `B1` has a `SEQUENCE` whose delay-slot `SET_DEST`
  // overwrites `(reg:DI 16 s0)` (must NOT be misread as a `DImode` consumer).
  {
    const RtlControlFlowGraph neg_seq_dest = run_case({
        "(sequence[ (call_insn 0 0 0 (parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16)) (clobber (reg:SI 31 ra)) ] ) -1 (nil) (nil)) "
        "(insn 0 0 0 (set (reg:DI 16 s0) (reg:DI 6 a2)) -1 (nil) (nil)) ] )",
        "(set (reg/i:DI 2 v0) (reg:DI 16 s0))",
        "(use (reg/i:DI 2 v0))",
    });
    EXPECT_FALSE(absl::StrContains(neg_seq_dest.rpo_blocks[0].instructions[1], "subreg:SI"))
        << neg_seq_dest.FormatSummary();
  }
}

TEST(MipsIdiomUtilsTest, TryFoldGp32DfInGprPairMovesFoldsZeroConstAndPairCopyPositiveAndNegative) {
  // Mirrors `config/mips/mips.md:3497-3509` (`movdf_internal1` alt 8) and
  // `config/mips/mips.c:1358-1414`: adjacent `SImode` zero-fills or GPR-pair
  // copies into a `DFmode`-witnessed even GPR pair fold to `(const_double:DF
  // (cc0) 0 0)` / `(reg:DF s0)` iff a reaching `DFmode` read exists across the
  // CFG (positives). An intervening `SImode` read or overwrite before any
  // `DFmode` read blocks folding (negatives).
  const absl::btree_set<int> empty_set;
  auto make_two_blk_cfg = []() {
    RtlControlFlowGraph cfg;
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    return cfg;
  };

  // Positive 1: zero-const `(const_int 0); (const_int 0)` with reaching `DFmode`
  // read in successor block `B1`.
  {
    const RtlControlFlowGraph cfg = make_two_blk_cfg();
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {
        ParseBlockInsns({
            "(set (reg:SI 16 s0) (const_int 0))",
            "(set (reg:SI 17 s1) (const_int 0))",
        }),
        ParseBlockInsns({
            "(set (reg:DF 32 $f0) (reg:DF 16 s0))",
        }),
    };
    EXPECT_TRUE(TryFoldGp32DfInGprPairMoves(cfg, /*frame_size=*/0, empty_set, empty_set,
                                            /*mark_newly_folded_sentinel=*/false, &blocks));
    ASSERT_EQ(blocks[0].size(), 1u);
    EXPECT_TRUE(absl::StrContains(blocks[0][0].ToGccPrintRtlString(),
                                  "(set (reg:DF 16 s0) (const_double:DF (cc0) 0 0))"))
        << blocks[0][0].ToGccPrintRtlString();
  }

  // Positive 2: GPR-pair copy `(reg:SI 16 s0) = a0; (reg:SI 17 s1) = a1` with
  // reaching `DFmode` read.
  {
    const RtlControlFlowGraph cfg = make_two_blk_cfg();
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {
        ParseBlockInsns({
            "(set (reg:SI 16 s0) (reg:SI 4 a0))",
            "(set (reg:SI 17 s1) (reg:SI 5 a1))",
        }),
        ParseBlockInsns({
            "(set (reg:DF 32 $f0) (reg:DF 16 s0))",
        }),
    };
    EXPECT_TRUE(TryFoldGp32DfInGprPairMoves(cfg, /*frame_size=*/0, empty_set, empty_set,
                                            /*mark_newly_folded_sentinel=*/false, &blocks));
    ASSERT_EQ(blocks[0].size(), 1u);
    EXPECT_TRUE(
        absl::StrContains(blocks[0][0].ToGccPrintRtlString(), "(set (reg:DF 16 s0) (reg:DF 4 a0))"))
        << blocks[0][0].ToGccPrintRtlString();
  }

  // Negative 1: `SImode` read of `$s0` before any `DFmode` read blocks folding.
  {
    const RtlControlFlowGraph cfg = make_two_blk_cfg();
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {
        ParseBlockInsns({
            "(set (reg:SI 16 s0) (const_int 0))",
            "(set (reg:SI 17 s1) (const_int 0))",
            "(set (reg:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 1)))",
        }),
        ParseBlockInsns({
            "(set (reg:DF 32 $f0) (reg:DF 16 s0))",
        }),
    };
    EXPECT_FALSE(TryFoldGp32DfInGprPairMoves(cfg, /*frame_size=*/0, empty_set, empty_set,
                                             /*mark_newly_folded_sentinel=*/false, &blocks));
    EXPECT_EQ(blocks[0].size(), 3u);
  }

  // Negative 2: overwrite of `$s0` before the `DFmode` read in `B1` blocks folding.
  {
    const RtlControlFlowGraph cfg = make_two_blk_cfg();
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {
        ParseBlockInsns({
            "(set (reg:SI 16 s0) (reg:SI 4 a0))",
            "(set (reg:SI 17 s1) (reg:SI 5 a1))",
            "(set (reg:SI 16 s0) (const_int 7))",
        }),
        ParseBlockInsns({
            "(set (reg:DF 32 $f0) (reg:DF 16 s0))",
        }),
    };
    EXPECT_FALSE(TryFoldGp32DfInGprPairMoves(cfg, /*frame_size=*/0, empty_set, empty_set,
                                             /*mark_newly_folded_sentinel=*/false, &blocks));
    EXPECT_EQ(blocks[0].size(), 3u);
  }
}

TEST(MipsIdiomUtilsTest,
     RestoreNoConflictExtendClobbersHandlesAndiMaskSpilledHoistedSignFillAndSuccessorDi) {
  // 1. `config/mips/mips.md:2190-2263` + `optabs.c:2429-2526`: `andi dl, src, 65535`
  //    paired with `dh = 0` consumed as `(reg:DI dh)` in an immediate successor
  //    block restores `(clobber (reg:DI dh)) (REG_LIBCALL)` and wraps both
  //    halves in `(subreg:SI (reg:DI dh) w)` (positive 1), whereas a non-zero
  //    high-word fill or missing `DI` consumer does NOT restore it (negatives).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto run_andi_case = [&](int hi_const, bool successor_reads_di) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 17 s1) (and:SI (reg:SI 4 a0) (const_int 65535)))",
        absl::StrCat("(set (reg:SI 16 s0) (const_int ", hi_const, "))"),
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].instructions =
        successor_reads_di
            ? std::vector<std::string>{
                  "(parallel[ (set (reg/i:DI 2 v0) (plus:DI (reg:DI 16 s0) (reg:DI 6 a2))) "
                  "(clobber (reg:SI 8 t0)) ] )",
                  "(use (reg/i:DI 2 v0))",
              }
            : std::vector<std::string>{
                  "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1)))",
                  "(use (reg/i:SI 2 v0))",
              };
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();

    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &o2_prof);
    return cfg;
  };

  {
    const RtlControlFlowGraph pos = run_andi_case(/*hi_const=*/0, /*successor_reads_di=*/true);
    EXPECT_TRUE(absl::StrContains(pos.FormatSummary(), "(clobber (reg:DI 16 s0))"))
        << pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos.FormatSummary(), "(subreg:SI (reg:DI 16 s0) 1)"))
        << pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos.FormatSummary(), "(subreg:SI (reg:DI 16 s0) 0)"))
        << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg_hi = run_andi_case(/*hi_const=*/1, /*successor_reads_di=*/true);
    EXPECT_FALSE(absl::StrContains(neg_hi.FormatSummary(), "(clobber (reg:DI 16 s0))"))
        << neg_hi.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg_si = run_andi_case(/*hi_const=*/0, /*successor_reads_di=*/false);
    EXPECT_FALSE(absl::StrContains(neg_si.FormatSummary(), "(clobber (reg:DI 16 s0))"))
        << neg_si.FormatSummary();
  }

  // 2. Hoisted sign-fill register (`s3 = a0 >> 31`) in dominating predecessor
  //    `B0` paired with a spilled `[sp + 16]` reload into `dl` (`v1`) and
  //    `dh = s3` (`v0 = s3`) in `B1` restores `(clobber (reg:DI 2 v0))`
  //    (positive 2a/2b), whereas:
  //    - an intervening overwrite of `s3` in `B1` blocks it (negative 2a),
  //    - reversed order in `B0` (`s3 = a0 >> 31` before `a0 = [sp + 16]` reload)
  //      blocks it (negative 2b),
  //    - an overlapping `DImode` store to `[sp + 16]` in `B1` blocks it
  //      (negative 2c), and
  //    - an intervening `[sp + 16]` overwrite between `v0 = s3` (`j < i`) and
  //      `v1 = [sp + 16]` (`i`) in `B1` blocks it (negative 2d).
  enum class HoistedSpillMode {
    kStoreThenShift,
    kLoadThenShift,
    kClobberSignReg,
    kShiftBeforeLoadReversed,
    kOverlapDiStoreInPred,
    kInterveningSlotOverwriteBetweenCopyAndReload,
  };
  auto run_hoisted_spill_case = [&](HoistedSpillMode mode) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    if (mode == HoistedSpillMode::kLoadThenShift) {
      cfg.rpo_blocks[0].instructions = {
          "(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))",
          "(set (reg:SI 19 s3) (ashiftrt:SI (reg:SI 4 a0) (const_int 31)))",
      };
    } else if (mode == HoistedSpillMode::kShiftBeforeLoadReversed) {
      cfg.rpo_blocks[0].instructions = {
          "(set (reg:SI 19 s3) (ashiftrt:SI (reg:SI 4 a0) (const_int 31)))",
          "(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))",
      };
    } else {
      cfg.rpo_blocks[0].instructions = {
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 4 a0))",
          "(set (reg:SI 19 s3) (ashiftrt:SI (reg:SI 4 a0) (const_int 31)))",
      };
    }
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].instructions = {};
    if (mode == HoistedSpillMode::kClobberSignReg) {
      cfg.rpo_blocks[1].instructions.push_back("(set (reg:SI 19 s3) (const_int 0))");
    }
    if (mode == HoistedSpillMode::kOverlapDiStoreInPred) {
      cfg.rpo_blocks[1].instructions.push_back(
          "(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 6 a2))");
    }
    if (mode == HoistedSpillMode::kInterveningSlotOverwriteBetweenCopyAndReload) {
      cfg.rpo_blocks[1].instructions.push_back("(set (reg:SI 2 v0) (reg:SI 19 s3))");
      cfg.rpo_blocks[1].instructions.push_back(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 5 a1))");
      cfg.rpo_blocks[1].instructions.push_back(
          "(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    } else {
      cfg.rpo_blocks[1].instructions.push_back(
          "(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))");
      cfg.rpo_blocks[1].instructions.push_back("(set (reg:SI 2 v0) (reg:SI 19 s3))");
    }
    cfg.rpo_blocks[1].instructions.push_back(
        "(parallel[ (set (reg/i:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 6 a2))) "
        "(clobber (reg:SI 8 t0)) ] )");
    cfg.rpo_blocks[1].instructions.push_back("(use (reg/i:DI 2 v0))");
    cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();

    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &o2_prof);
    return cfg;
  };

  {
    const RtlControlFlowGraph pos = run_hoisted_spill_case(HoistedSpillMode::kStoreThenShift);
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[1].instructions[0], "(clobber (reg:DI 2 v0))"))
        << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph pos = run_hoisted_spill_case(HoistedSpillMode::kLoadThenShift);
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[1].instructions[0], "(clobber (reg:DI 2 v0))"))
        << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg = run_hoisted_spill_case(HoistedSpillMode::kClobberSignReg);
    EXPECT_FALSE(absl::StrContains(neg.FormatSummary(), "(clobber (reg:DI 2 v0))"))
        << neg.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg =
        run_hoisted_spill_case(HoistedSpillMode::kShiftBeforeLoadReversed);
    EXPECT_FALSE(absl::StrContains(neg.FormatSummary(), "(clobber (reg:DI 2 v0))"))
        << neg.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg = run_hoisted_spill_case(HoistedSpillMode::kOverlapDiStoreInPred);
    EXPECT_FALSE(absl::StrContains(neg.FormatSummary(), "(clobber (reg:DI 2 v0))"))
        << neg.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg =
        run_hoisted_spill_case(HoistedSpillMode::kInterveningSlotOverwriteBetweenCopyAndReload);
    EXPECT_FALSE(absl::StrContains(neg.FormatSummary(), "(clobber (reg:DI 2 v0))"))
        << neg.FormatSummary();
  }
}

TEST(MipsIdiomUtilsTest, FoldGp32DiConstLoadsGuardsPlainSiConsumersAndRegEqualSplits) {
  // Mirrors `config/mips/mips.md:3037-3059, 3208-3221` (`movdi_internal` has
  // no splitter for `const_double`): adjacent `SImode` constant loads into an
  // even-odd pair `($s0:$s1)` fold to `(set (reg:DI 16 s0) ...)` when consumed
  // in `DImode` (positive), but MUST NOT fold when consumed in plain `SImode`
  // before any `DImode` read (negative 1) or when a split `lui + ori` carries
  // `REG_EQUAL` from `movsi_internal` (negative 2).
  auto run_case = [](const std::vector<std::string_view>& insns) {
    RtlControlFlowGraph cfg;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    std::vector<std::vector<RtlPatternAndNotes>> blocks = {ParseBlockInsns(insns)};
    const absl::btree_set<int> compare_pairs;
    const absl::btree_set<int> existing_di = {16};
    MipsWitnessedDiFoldOptions opts;
    const bool folded = TryFoldGp32DiWitnessedIdioms(cfg, /*frame_size=*/0, compare_pairs,
                                                     existing_di, opts, &blocks);
    return std::make_pair(folded, blocks[0]);
  };

  // Positive: pair `$s0:$s1` is read in `DImode` -> folds to `movdi`.
  {
    const auto [folded, out] = run_case({
        "(set (reg:SI 16 s0) (const_int 0))",
        "(set (reg:SI 17 s1) (const_int 7))",
        "(set (mem:DI (reg:SI 4 a0)) (reg:DI 16 s0))",
    });
    EXPECT_TRUE(folded);
    ASSERT_EQ(out.size(), 2u);
    EXPECT_TRUE(absl::StrContains(out[0].ToGccPrintRtlString(), "(set (reg:DI 16 s0) "))
        << out[0].ToGccPrintRtlString();
  }

  // Negative 1: pair `$s0:$s1` is read in plain `SImode` before any `DImode`
  // use -> `PairConsumedAsPlainSiInBlock` blocks folding.
  {
    const auto [folded, out] = run_case({
        "(set (reg:SI 16 s0) (const_int 0))",
        "(set (reg:SI 17 s1) (const_int 7))",
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1)))",
    });
    EXPECT_FALSE(folded);
    ASSERT_EQ(out.size(), 3u);
    EXPECT_FALSE(absl::StrContains(out[0].ToGccPrintRtlString(), "(reg:DI 16 s0)"))
        << out[0].ToGccPrintRtlString();
  }

  // Negative 2: split `lui + ori` carrying `REG_EQUAL` originated from
  // `movsi_internal` `large_int` splitting -> must NOT fold to `movdi`.
  {
    const auto [folded, out] = run_case({
        "(set (reg:SI 16 s0) (const_int 0))",
        "(set (reg:SI 17 s1) (const_int 131072))",
        "(set (reg:SI 17 s1) (ior:SI (reg:SI 17 s1) (const_int 5))) "
        "(expr_list:REG_EQUAL (const_int 131077) (nil))",
        "(set (mem:DI (reg:SI 4 a0)) (reg:DI 16 s0))",
    });
    EXPECT_FALSE(folded);
    ASSERT_EQ(out.size(), 4u);
    EXPECT_FALSE(absl::StrContains(out[0].ToGccPrintRtlString(), "(reg:DI 16 s0)"))
        << out[0].ToGccPrintRtlString();
  }
}

TEST(MipsIdiomUtilsTest, ComputeClobberInsertPosHoistsAfterLongLatencyOverlapProducer) {
  const CompilationProfile o2_r4k{.optimize_level = 2,
                                  .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](std::string_view prod_insn, bool fillers_feed_later) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        std::string(prod_insn),
        "(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int 7)))",
        "(set (reg:SI 4 a0) (ashift:SI (reg:SI 5 a1) (const_int 2)))",
        "(set (reg:SI 3 v1) (reg:SI 2 v0))",
        "(set (reg:SI 2 v0) (ashiftrt:SI (reg:SI 2 v0) (const_int 31)))",
        fillers_feed_later ? "(set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (reg:SI 4 a0)))"
                           : "(set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (const_int 1)))",
        "(parallel[ (set (reg/i:DI 2 v0) (plus:DI (reg:DI 8 t0) (reg:DI 2 v0))) "
        "(clobber (reg:SI 6 a2)) ] )",
        "(use (reg/i:DI 2 v0))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &o2_r4k);
    return cfg;
  };

  // Positive: `mulsi3` on R4000 (`ResultReadyCost = 10 > 3 = lo_pos - prod`)
  // followed by two stall-filling ALU insns whose dests feed later readers
  // places `(clobber (reg:DI 2 v0)) (REG_LIBCALL)` at `prod + 1` (index 1).
  {
    const RtlControlFlowGraph pos = run_case(
        "(parallel[ (set (reg:SI 2 v0) (mult:SI (reg:SI 5 a1) (reg:SI 2 v0))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )",
        /*fillers_feed_later=*/true);
    ASSERT_EQ(pos.rpo_blocks[0].instructions.size(), 9u) << pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[0].instructions[1],
                                  "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))"))
        << pos.FormatSummary();
  }

  // Negative 1: short-latency ALU producer (`ResultReadyCost = 1 <= lo_pos - prod`)
  // does NOT hoist the clobber ahead of the intervening ALU insns.
  {
    const RtlControlFlowGraph neg =
        run_case("(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (reg:SI 2 v0)))",
                 /*fillers_feed_later=*/true);
    ASSERT_EQ(neg.rpo_blocks[0].instructions.size(), 9u) << neg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(neg.rpo_blocks[0].instructions[3],
                                  "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))"))
        << neg.FormatSummary();
  }

  // Negative 2: when an intervening insn (`$a0`) has no subsequent reader in
  // the block, the clobber stays at `lo_pos` rather than hoisting to `prod + 1`.
  {
    const RtlControlFlowGraph neg = run_case(
        "(parallel[ (set (reg:SI 2 v0) (mult:SI (reg:SI 5 a1) (reg:SI 2 v0))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )",
        /*fillers_feed_later=*/false);
    ASSERT_EQ(neg.rpo_blocks[0].instructions.size(), 9u) << neg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(neg.rpo_blocks[0].instructions[3],
                                  "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))"))
        << neg.FormatSummary();
  }

  // Positive 2: 2-cycle load producer (`ResultReadyCost = 2 >= 2 = lo_pos - prod`)
  // separated from `lo_pos` by 1 filler feeding a later use hoists to `prod + 1`,
  // and multi-word filler dests (`DFmode`) check all words of the span.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))",
        "(set (reg:DF 32 $f0) (mem:DF (reg:SI 5 a1)))",
        "(set (reg:SI 3 v1) (reg:SI 2 v0))",
        "(set (reg:SI 2 v0) (ashiftrt:SI (reg:SI 2 v0) (const_int 31)))",
        "(set (reg:SF 36 $f4) (add:SF (reg:SF 33 $f1) (reg:SF 36 $f4)))",
        "(parallel[ (set (reg/i:DI 2 v0) (plus:DI (reg:DI 8 t0) (reg:DI 2 v0))) "
        "(clobber (reg:SI 6 a2)) ] )",
        "(use (reg/i:DI 2 v0))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &o2_r4k);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 8u) << cfg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[1],
                                  "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))"))
        << cfg.FormatSummary();
  }

  // Positive 3 vs Negative 3: callee-saved filler dest (`$s4`) survives an
  // intervening `CALL_INSN` to feed a later reader (positive: hoists to
  // `prod + 1`), whereas a call-used filler dest (`$t2`) is clobbered by the
  // call (negative: stays at `lo_pos`).
  auto run_call_filler_case = [&](std::string_view filler_reg) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(parallel[ (set (reg:SI 2 v0) (mult:SI (reg:SI 5 a1) (reg:SI 2 v0))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )",
        "(set " + std::string(filler_reg) + " (plus:SI (reg:SI 5 a1) (const_int 7)))",
        "(set (reg:SI 3 v1) (reg:SI 2 v0))",
        "(set (reg:SI 2 v0) (ashiftrt:SI (reg:SI 2 v0) (const_int 31)))",
        "(parallel[ (set (reg:DI 16 s0) (plus:DI (reg:DI 8 t0) (reg:DI 2 v0))) "
        "(clobber (reg:SI 6 a2)) ] )",
        "(call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16))",
        "(set (reg:SI 11 t3) (plus:SI " + std::string(filler_reg) + " (const_int 1)))",
        "(set (reg/i:DI 2 v0) (reg:DI 16 s0))",
        "(use (reg/i:DI 2 v0))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &o2_r4k);
    return cfg;
  };
  {
    const RtlControlFlowGraph pos = run_call_filler_case("(reg:SI 20 s4)");
    ASSERT_EQ(pos.rpo_blocks[0].instructions.size(), 10u) << pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[0].instructions[1],
                                  "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))"))
        << pos.FormatSummary();
    const RtlControlFlowGraph neg = run_call_filler_case("(reg:SI 10 t2)");
    ASSERT_EQ(neg.rpo_blocks[0].instructions.size(), 10u) << neg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(neg.rpo_blocks[0].instructions[2],
                                  "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))"))
        << neg.FormatSummary();
  }
}

TEST(MipsIdiomUtilsTest,
     ComputeClobberInsertPosExtendsidi2StackLoadAndStableSortPositiveAndNegative) {
  // Mirrors `optabs.c:2445-2488` (`emit_no_conflict_block`) and `sched.c:2469-2501`:
  // an `extendsidi2` (`move dl, src; sra dh, src, 31`) whose `src` comes from a
  // stack-slot load steps its `(clobber (reg:DI dh)) (REG_LIBCALL)` back before
  // that stack load, and `SpliceClobberInsnsIntoBlock` preserves block order via
  // `std::stable_sort` when multiple clobbers tie on `insert_pos`.
  const CompilationProfile o2_r4k{.optimize_level = 2,
                                  .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // Positive: two `extendsidi2` pairs fed by stack loads (`$6` from `sp+16`,
  // `$7` from `sp+20`) both step back to `insert_pos = 0` (`$10` from `sp+16`)
  // and `insert_pos = 1` (`$12` from `sp+20`), and when both read the SAME
  // stack load (`$6` from `sp+16`), both tie at `insert_pos = 0` and keep their
  // original block order (`$10` before `$12`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))",
        "(set (reg:SI 11 t3) (reg:SI 6 a2))",
        "(set (reg:SI 10 t2) (ashiftrt:SI (reg:SI 6 a2) (const_int 31)))",
        "(set (reg:SI 13 t5) (reg:SI 6 a2))",
        "(set (reg:SI 12 t4) (ashiftrt:SI (reg:SI 6 a2) (const_int 31)))",
        "(parallel[ (set (reg/i:DI 2 v0) (plus:DI (reg:DI 10 t2) (reg:DI 12 t4))) "
        "(clobber (reg:SI 8 t0)) ] )",
        "(use (reg/i:DI 2 v0))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &o2_r4k);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 9u) << cfg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[0],
                                  "(clobber (reg:DI 10 t2)) (insn_list:REG_LIBCALL (nil))"))
        << cfg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[1],
                                  "(clobber (reg:DI 12 t4)) (insn_list:REG_LIBCALL (nil))"))
        << cfg.FormatSummary();
  }

  // Negative 1: non-stack load `(mem:SI (reg:SI 4 a0))` does NOT step the
  // `extendsidi2` clobber back ahead of the load.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 6 a2) (mem:SI (reg:SI 4 a0)))",
        "(set (reg:SI 11 t3) (reg:SI 6 a2))",
        "(set (reg:SI 10 t2) (ashiftrt:SI (reg:SI 6 a2) (const_int 31)))",
        "(parallel[ (set (reg/i:DI 2 v0) (plus:DI (reg:DI 8 t0) (reg:DI 10 t2))) "
        "(clobber (reg:SI 7 a3)) ] )",
        "(use (reg/i:DI 2 v0))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &o2_r4k);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 6u) << cfg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[1],
                                  "(clobber (reg:DI 10 t2)) (insn_list:REG_LIBCALL (nil))"))
        << cfg.FormatSummary();
  }

  // Negative 2: an intervening write to `dh` (`$10`) between the stack load and
  // `move $11, $6` blocks stepping the clobber back across the write.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))",
        "(set (reg:SI 10 t2) (plus:SI (reg:SI 4 a0) (const_int 1)))",
        "(set (mem:SI (reg:SI 5 a1)) (reg:SI 10 t2))",
        "(set (reg:SI 11 t3) (reg:SI 6 a2))",
        "(set (reg:SI 10 t2) (ashiftrt:SI (reg:SI 6 a2) (const_int 31)))",
        "(parallel[ (set (reg/i:DI 2 v0) (plus:DI (reg:DI 8 t0) (reg:DI 10 t2))) "
        "(clobber (reg:SI 7 a3)) ] )",
        "(use (reg/i:DI 2 v0))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &o2_r4k);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 8u) << cfg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[3],
                                  "(clobber (reg:DI 10 t2)) (insn_list:REG_LIBCALL (nil))"))
        << cfg.FormatSummary();
  }

  // Positive 2 & Negative 3 (`config/mips/mips.h:1192, 1344`): a `$30`-based
  // load `(mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16)))` is a stack-slot
  // reload ONLY when `frame_pointer_needed == true` (stepping the clobber back
  // to index 0), whereas when `frame_pointer_needed == false`, `$30` (`$s8`) is
  // an ordinary GPR pointer and the clobber stays at index 1.
  for (bool fp_needed : {true, false}) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = fp_needed;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 16))))",
        "(set (reg:SI 11 t3) (reg:SI 6 a2))",
        "(set (reg:SI 10 t2) (ashiftrt:SI (reg:SI 6 a2) (const_int 31)))",
        "(parallel[ (set (reg/i:DI 2 v0) (plus:DI (reg:DI 8 t0) (reg:DI 10 t2))) "
        "(clobber (reg:SI 7 a3)) ] )",
        "(use (reg/i:DI 2 v0))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &o2_r4k);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 6u) << cfg.FormatSummary();
    const size_t expected_idx = fp_needed ? 0u : 1u;
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[expected_idx],
                                  "(clobber (reg:DI 10 t2)) (insn_list:REG_LIBCALL (nil))"))
        << "fp_needed=" << fp_needed << "\n"
        << cfg.FormatSummary();
  }

  // Positive 3 vs Negative 4 (`optabs.c:2445-2488`, `reload1.c:1917-1929, 2352,
  // 2360, 2414, 5641`, `config/mips/mips.h:1189, 1296, 1737-1749`):
  // - An address-taken local frame slot (`(plus:SI (reg:SI 29 sp) (const_int
  //   40))` computed outside `MEM` into `$a0` or callee-saved `$30`/`$s8` when
  //   `!frame_pointer_needed`) existed as a `MEM` load before `sched1` (NOT a
  //   `reload1.c` spill/equiv reload), so `(clobber (reg:DI 2 v0))` must NOT
  //   step back ahead of that load (negative).
  // - Epilogue `(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 80)))`
  //   must NOT poison `addr_taken_offsets` with `80` (`argp + 0`), and when
  //   `!frame_pointer_needed`, `(plus:SI (reg:SI 30 $fp) (const_int 40))` uses
  //   callee-saved `$s8` rather than `$fp` so it must NOT poison `40`.
  // - Un-addressed in-frame spill slots (`off = 40`), spilled `REG_EQUIV`
  //   incoming stack-parameter reloads (`off = 80`, `off = 96`), and `/u`
  //   (`RTX_UNCHANGING_P`) spill/equiv reloads (`reload1.c:2360, 2414`) all
  //   step `(clobber (reg:DI 2 v0))` back ahead of the reload load (positive).
  auto run_addr_taken_or_arg_case = [&](bool addr_taken, int load_off,
                                        bool addr_taken_in_s8 = false, bool s8_base_plus_40 = false,
                                        bool unchanging_mem = false) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -80)))",
    };
    if (addr_taken) {
      cfg.rpo_blocks[0].instructions.push_back(
          addr_taken_in_s8 ? "(set (reg:SI 30 $fp) (plus:SI (reg:SI 29 sp) (const_int 40)))"
                           : "(set (reg:SI 4 a0) (plus:SI (reg:SI 29 sp) (const_int 40)))");
    }
    if (s8_base_plus_40) {
      cfg.rpo_blocks[0].instructions.push_back(
          "(set (reg:SI 4 a0) (plus:SI (reg:SI 30 $fp) (const_int 40)))");
    }
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    const std::string mem_head = unchanging_mem ? "(mem/u:SI " : "(mem:SI ";
    cfg.rpo_blocks[1].instructions = {
        "(set (reg:SI 6 a2) " + mem_head + "(plus:SI (reg:SI 29 sp) (const_int " +
            std::to_string(load_off) + "))))",
        "(set (reg:SI 3 v1) (reg:SI 6 a2))",
        "(set (reg:SI 2 v0) (ashiftrt:SI (reg:SI 6 a2) (const_int 31)))",
        "(parallel[ (set (reg/i:DI 2 v0) (plus:DI (reg:DI 8 t0) (reg:DI 2 v0))) "
        "(clobber (reg:SI 7 a3)) ] )",
        "(use (reg/i:DI 2 v0))",
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 80)))",
        "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
    };
    for (auto& blk : cfg.rpo_blocks) {
      blk.SyncRtlInsnsFromInstructions();
    }
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &o2_r4k);
    return cfg;
  };
  {
    const RtlControlFlowGraph pos_spill =
        run_addr_taken_or_arg_case(/*addr_taken=*/false, /*load_off=*/40);
    ASSERT_EQ(pos_spill.rpo_blocks[1].instructions.size(), 8u) << pos_spill.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos_spill.rpo_blocks[1].instructions[0],
                                  "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))"))
        << pos_spill.FormatSummary();

    const RtlControlFlowGraph neg_addr_taken =
        run_addr_taken_or_arg_case(/*addr_taken=*/true, /*load_off=*/40);
    ASSERT_EQ(neg_addr_taken.rpo_blocks[1].instructions.size(), 8u)
        << neg_addr_taken.FormatSummary();
    EXPECT_TRUE(absl::StrContains(neg_addr_taken.rpo_blocks[1].instructions[1],
                                  "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))"))
        << neg_addr_taken.FormatSummary();

    // Negative (`!frame_pointer_needed`): `$30` (`$s8`) holding `sp + 40` is an
    // address-taken local frame slot, NOT a frame-pointer adjustment.
    const RtlControlFlowGraph neg_addr_taken_s8 = run_addr_taken_or_arg_case(
        /*addr_taken=*/true, /*load_off=*/40, /*addr_taken_in_s8=*/true);
    ASSERT_EQ(neg_addr_taken_s8.rpo_blocks[1].instructions.size(), 8u)
        << neg_addr_taken_s8.FormatSummary();
    EXPECT_TRUE(absl::StrContains(neg_addr_taken_s8.rpo_blocks[1].instructions[1],
                                  "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))"))
        << neg_addr_taken_s8.FormatSummary();

    // Positive (`!frame_pointer_needed`): `$30` (`$s8`) as a base in `($30 + 40)`
    // is a general pointer, NOT `$fp`, so local slot `40` is not address-taken.
    const RtlControlFlowGraph pos_s8_non_fp_base = run_addr_taken_or_arg_case(
        /*addr_taken=*/false, /*load_off=*/40, /*addr_taken_in_s8=*/false,
        /*s8_base_plus_40=*/true);
    ASSERT_EQ(pos_s8_non_fp_base.rpo_blocks[1].instructions.size(), 8u)
        << pos_s8_non_fp_base.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos_s8_non_fp_base.rpo_blocks[1].instructions[0],
                                  "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))"))
        << pos_s8_non_fp_base.FormatSummary();

    // Positive (epilogue `sp += 80` must NOT poison `argp + 0` = `off 80`).
    const RtlControlFlowGraph pos_spilled_incoming_arg0 =
        run_addr_taken_or_arg_case(/*addr_taken=*/false, /*load_off=*/80);
    ASSERT_EQ(pos_spilled_incoming_arg0.rpo_blocks[1].instructions.size(), 8u)
        << pos_spilled_incoming_arg0.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos_spilled_incoming_arg0.rpo_blocks[1].instructions[0],
                                  "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))"))
        << pos_spilled_incoming_arg0.FormatSummary();

    // Positive (`reload1.c:2360, 2414`): `/u` (`RTX_UNCHANGING_P`) on a spilled
    // pseudo / `const` incoming-arg reload still steps `(clobber (reg:DI 2 v0))`
    // back ahead of the reload.
    const RtlControlFlowGraph pos_unchanging_arg0 = run_addr_taken_or_arg_case(
        /*addr_taken=*/false, /*load_off=*/80, /*addr_taken_in_s8=*/false,
        /*s8_base_plus_40=*/false, /*unchanging_mem=*/true);
    ASSERT_EQ(pos_unchanging_arg0.rpo_blocks[1].instructions.size(), 8u)
        << pos_unchanging_arg0.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos_unchanging_arg0.rpo_blocks[1].instructions[0],
                                  "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))"))
        << pos_unchanging_arg0.FormatSummary();

    const RtlControlFlowGraph pos_spilled_incoming_arg =
        run_addr_taken_or_arg_case(/*addr_taken=*/false, /*load_off=*/96);
    ASSERT_EQ(pos_spilled_incoming_arg.rpo_blocks[1].instructions.size(), 8u)
        << pos_spilled_incoming_arg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos_spilled_incoming_arg.rpo_blocks[1].instructions[0],
                                  "(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))"))
        << pos_spilled_incoming_arg.FormatSummary();
  }
}

TEST(MipsIdiomUtilsTest, DiShift2ClobberSkipsExtendsidi2PartnerAcrossInPlaceSiRmw) {
  // Mirrors `local-alloc.c:1211-1297, 1317-1352, 1855-1880` (`combine_regs`)
  // and `config/mips/mips.md:1285-1308, 1335-1358` (`divmodsi4`/`udivmodsi4`):
  // when `6 (a2)` is live across an unobservable `ashrdi3_internal2` (`amt >= 32`),
  // undergoes an in-place non-earlyclobber `SImode` register-operand RMW
  // (`mulsi3` or `divmodsi4` `recog_operand[0]`), and then feeds an overlapping
  // `extendsidi2` (`move 7, 6; sra 6, 6, 31`), `6` and `7` occupy the same
  // widened `DImode` quantity across the shift so the shift's clobber must skip
  // `7` and pick `8` (positives). When `6` is overwritten from an unrelated
  // register, from a `MEM` pointer load (`local-alloc.c:1266-1296` never fires
  // on `MEM` base pointers), or only in `divmodsi4`'s second `SET` arm
  // (`recog_operand[3]`), the `combine_regs` chain breaks and `7` is free to be
  // picked as the shift clobber (negatives).
  enum class MidKind {
    kMulsi3Rmw,
    kDivmodsi4Op0Rmw,
    kUnrelatedOverwrite,
    kMemPtrLoad,
    kSignExtendMemPtrLoad,
    kDivmodsi4Op3Only,
  };
  auto run_case = [](MidKind kind) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.instructions = {
        "(set (reg:SI 3 v1) (ashiftrt:SI (reg:SI 4 a0) (const_int 3)))",
        "(set (reg:SI 2 v0) (ashiftrt:SI (reg:SI 4 a0) (const_int 31)))",
    };
    switch (kind) {
      case MidKind::kMulsi3Rmw:
        b0.instructions.push_back(
            "(parallel[ (set (reg:SI 6 a2) (mult:SI (reg:SI 6 a2) (reg:SI 2 v0))) "
            "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )");
        break;
      case MidKind::kDivmodsi4Op0Rmw:
        b0.instructions.push_back(
            "(parallel[ (set (reg:SI 6 a2) (div:SI (reg:SI 6 a2) (reg:SI 2 v0))) "
            "(set (reg:SI 9 t1) (mod:SI (reg:SI 6 a2) (reg:SI 2 v0))) "
            "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
        break;
      case MidKind::kUnrelatedOverwrite:
        b0.instructions.push_back("(set (reg:SI 9 t1) (plus:SI (reg:SI 6 a2) (reg:SI 2 v0)))");
        b0.instructions.push_back("(set (reg:SI 6 a2) (plus:SI (reg:SI 9 t1) (const_int 1)))");
        break;
      case MidKind::kMemPtrLoad:
        b0.instructions.push_back("(set (reg:SI 6 a2) (mem:SI (reg:SI 6 a2)))");
        break;
      case MidKind::kSignExtendMemPtrLoad:
        b0.instructions.push_back("(set (reg:SI 6 a2) (sign_extend:SI (mem:HI (reg:SI 6 a2))))");
        break;
      case MidKind::kDivmodsi4Op3Only:
        b0.instructions.push_back(
            "(parallel[ (set (reg:SI 9 t1) (div:SI (reg:SI 6 a2) (reg:SI 2 v0))) "
            "(set (reg:SI 6 a2) (mod:SI (reg:SI 6 a2) (reg:SI 2 v0))) "
            "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
        break;
    }
    b0.instructions.push_back("(set (reg:SI 7 a3) (reg:SI 6 a2))");
    b0.instructions.push_back("(set (reg:SI 6 a2) (ashiftrt:SI (reg:SI 7 a3) (const_int 31)))");
    b0.instructions.push_back("(set (reg/i:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI 6 a2)))");
    b0.instructions.push_back("(use (reg/i:DI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    std::vector<RtlPatternAndNotes> insns;
    for (const std::string& s : cfg.rpo_blocks[0].instructions) {
      auto parsed = ParsePatternAndNotes(s);
      EXPECT_TRUE(parsed.ok()) << s;
      insns.push_back(*std::move(parsed));
    }
    const bool folded = TryFoldGp32DiMultiInsnIdiomsInBlock(
        cfg, /*b=*/0, /*mark_newly_folded_sentinel=*/false, &insns,
        /*compute_live_in_when_sideband_empty=*/true);
    EXPECT_TRUE(folded);
    return insns[0].ToGccPrintRtlString();
  };

  for (MidKind pos_kind : {MidKind::kMulsi3Rmw, MidKind::kDivmodsi4Op0Rmw}) {
    const std::string pos = run_case(pos_kind);
    EXPECT_TRUE(absl::StrContains(pos, "(ashiftrt:DI (reg:DI 4 a0) (const_int 35))")) << pos;
    EXPECT_TRUE(absl::StrContains(pos, "(clobber (reg:SI 8 t0))")) << pos;
  }

  for (MidKind neg_kind : {MidKind::kUnrelatedOverwrite, MidKind::kMemPtrLoad,
                           MidKind::kSignExtendMemPtrLoad, MidKind::kDivmodsi4Op3Only}) {
    const std::string neg = run_case(neg_kind);
    EXPECT_TRUE(absl::StrContains(neg, "(ashiftrt:DI (reg:DI 4 a0) (const_int 35))")) << neg;
    EXPECT_TRUE(absl::StrContains(neg, "(clobber (reg:SI 7 a3))")) << neg;
  }
}

TEST(MipsIdiomUtilsTest, ZeroExtendSidi2SiOverlapAndO1AndNonIntegratedDiRmwKill) {
  // Mirrors `optabs.c:2429-2526` + `local-alloc.c:1317-1352`:
  // 1. Overlapping `SImode` `zero_extendsidi2` (`move v1, v0; move v0, $0`)
  //    wraps into `(clobber (reg:DI 2 v0)) (REG_LIBCALL)` + `(subreg:SI (reg:DI 2 v0) 1/0)`
  //    when `v0` is live past the block (positive) and does NOT attach
  //    `REG_NO_CONFLICT` when `v0` is killed in-block by a non-integrated
  //    `DImode` RMW before exit (negative).
  // 2. Under `-O1` (`runs_sched2 = false`), a non-overlapping `zero_extendsidi2`
  //    (`move t1, a0; move t0, $0`) with `matched_hi_idx > lo_idx` wraps into
  //    `(subreg:SI (reg:DI 8 t0) 1/0)` (positive), whereas inverted hi-before-lo
  //    order at `-O1` does not wrap (negative).
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};

  auto run_overlap_zext = [&](bool kill_with_non_integrated_di_rmw) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
        "(set (reg:SI 9 t1) (reg:SI 8 t0))",
        "(set (reg:SI 8 t0) (const_int 0))",
    };
    if (kill_with_non_integrated_di_rmw) {
      cfg.rpo_blocks[0].instructions.push_back(
          "(set (reg:DI 8 t0) (xor:DI (reg:DI 8 t0) (reg:DI 6 a2)))");
      cfg.rpo_blocks[0].instructions.push_back("(set (reg/i:DI 2 v0) (reg:DI 8 t0))");
    } else {
      cfg.rpo_blocks[0].instructions.push_back("(set (mem:DI (reg:SI 5 a1)) (reg:DI 8 t0))");
      cfg.rpo_blocks[0].instructions.push_back("(set (reg/i:DI 2 v0) (reg:DI 8 t0))");
    }
    cfg.rpo_blocks[0].instructions.push_back("(use (reg/i:DI 2 v0))");
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true,
                                    &o2_prof);
    return cfg.FormatSummary();
  };

  // Positive: non-integrated `DImode` RMW kills `$8 t0` inside the block
  // (`di_killed_in_block = true`), allowing `SImode` overlapping `zero_extendsidi2`
  // to wrap into `(clobber (reg:DI 8 t0))` + `(subreg 1/0)` + `REG_NO_CONFLICT`.
  // Negative: when `$2 v0` is live into `(use (reg/i:DI 2 v0))` without an
  // in-block kill, `REG_NO_CONFLICT` is NOT attached.
  const std::string killed = run_overlap_zext(/*kill_with_non_integrated_di_rmw=*/true);
  EXPECT_NE(killed.find("REG_NO_CONFLICT (reg:SI 8 t0)"), std::string::npos) << killed;
  {
    RtlControlFlowGraph live_out_cfg;
    live_out_cfg.pass = RtlPassKind::kSched2;
    live_out_cfg.rpo_blocks.resize(1);
    live_out_cfg.rpo_blocks[0].id = 0;
    live_out_cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))",
        "(set (reg:SI 3 v1) (reg:SI 2 v0))",
        "(set (reg:SI 2 v0) (const_int 0))",
        "(use (reg/i:DI 2 v0))",
    };
    live_out_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&live_out_cfg, /*gp64=*/false, /*fp64=*/false,
                                    /*runs_sched2=*/true, &o2_prof);
    EXPECT_EQ(live_out_cfg.FormatSummary().find("REG_NO_CONFLICT"), std::string::npos)
        << live_out_cfg.FormatSummary();
  }

  // Positive (`-O1`, `runs_sched2 == false`): `matched_hi_idx > lo_idx` wraps
  // `(subreg:SI (reg:DI 8 t0) 1/0)`; negative (`hi` before `lo`): stays unwrapped.
  auto run_o1_zext = [&](bool hi_after_lo) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    if (hi_after_lo) {
      cfg.rpo_blocks[0].instructions = {
          "(set (reg:SI 9 t1) (reg:SI 4 a0))",
          "(set (reg:SI 8 t0) (const_int 0))",
      };
    } else {
      cfg.rpo_blocks[0].instructions = {
          "(set (reg:SI 8 t0) (const_int 0))",
          "(set (reg:SI 9 t1) (reg:SI 4 a0))",
      };
    }
    cfg.rpo_blocks[0].instructions.push_back("(set (reg/i:DI 2 v0) (reg:DI 8 t0))");
    cfg.rpo_blocks[0].instructions.push_back("(use (reg/i:DI 2 v0))");
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/false,
                                    &o1_prof);
    return cfg.FormatSummary();
  };
  EXPECT_NE(run_o1_zext(/*hi_after_lo=*/true).find("(subreg:SI (reg:DI 8 t0) 1)"),
            std::string::npos);
  EXPECT_EQ(run_o1_zext(/*hi_after_lo=*/false).find("(subreg:SI (reg:DI 8 t0) 1)"),
            std::string::npos);
}

}  // namespace
}  // namespace rom_nom_nom::lifter
