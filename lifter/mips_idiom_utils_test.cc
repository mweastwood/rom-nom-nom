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

}  // namespace
}  // namespace rom_nom_nom::lifter
