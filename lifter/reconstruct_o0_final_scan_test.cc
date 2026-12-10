#include "lifter/reconstruct_o0_final_scan.h"

#include <string>
#include <vector>

#include "absl/strings/match.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gtest/gtest.h"

namespace rom_nom_nom::lifter {
namespace {

TEST(ReconstructO0FinalScanTest, SkipsNonO0ProfilesAndReconstructsNoConflictDiSequence) {
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto make_no_conflict_cfg = [](bool insert_call_before_consumer) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 2 v0) (ashiftrt:SI (reg:SI 4 a0) (const_int 31)))");
    if (insert_call_before_consumer) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"barrier\"))) (const_int 0)) "
          "(clobber (reg:SI 31 ra)) ] )");
    }
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:DI (reg:SI 6 a2)) (reg:DI 2 v0))");
    cfg.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };

  // Positive (`-O0`): reconstructs `(clobber (reg:DI 2 v0))`, `(subreg:SI (reg:DI 2 v0) 1/0)`,
  // and trailing `(set (reg:DI 2 v0) (reg:DI 2 v0))`.
  {
    RtlControlFlowGraph cfg = make_no_conflict_cfg(/*insert_call_before_consumer=*/false);
    ReconstructO0FinalScanDeletions(&cfg, o0_prof);
    const std::string summary = cfg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(summary, "(clobber (reg:DI 2 v0))")) << summary;
    EXPECT_TRUE(absl::StrContains(summary, "(subreg:SI (reg:DI 2 v0) 1)")) << summary;
    EXPECT_TRUE(absl::StrContains(summary, "(subreg:SI (reg:DI 2 v0) 0)")) << summary;
    EXPECT_TRUE(absl::StrContains(summary, "(set (reg:DI 2 v0) (reg:DI 2 v0))")) << summary;
  }

  // Negative 1: non-`-O0` (`-O2`) leaves the CFG completely untouched.
  {
    RtlControlFlowGraph cfg = make_no_conflict_cfg(/*insert_call_before_consumer=*/false);
    const std::vector<std::string> orig = cfg.rpo_blocks[0].instructions;
    ReconstructO0FinalScanDeletions(&cfg, o2_prof);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions, orig);
  }

  // Negative 2: intervening `CALL_INSN` blocks `NoConflict` clobber/subreg reconstruction.
  {
    RtlControlFlowGraph cfg = make_no_conflict_cfg(/*insert_call_before_consumer=*/true);
    ReconstructO0FinalScanDeletions(&cfg, o0_prof);
    const std::string summary = cfg.FormatSummary();
    EXPECT_FALSE(absl::StrContains(summary, "(clobber (reg:DI 2 v0))")) << summary;
    EXPECT_FALSE(absl::StrContains(summary, "(subreg:SI (reg:DI 2 v0)")) << summary;
  }
}

TEST(ReconstructO0FinalScanTest, ReconstructsSubwordTruncatingSubregsPositiveAndNegative) {
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  // Positive: `SImode` ALU def of `$2 v0` followed by `QImode` store wraps read in `subreg:QI`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:QI (reg:SI 5 a1)) (reg:QI 2 v0))");
    cfg.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    ReconstructO0FinalScanDeletions(&cfg, o0_prof);
    EXPECT_TRUE(absl::StrContains(cfg.FormatSummary(), "(subreg:QI (reg:SI 2 v0) 0)"))
        << cfg.FormatSummary();
  }

  // Negative: `(zero_extend:SI (mem:QI ...))` load does NOT wrap subsequent `QImode` read.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (zero_extend:SI (mem:QI (reg:SI 4 a0))))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:QI (reg:SI 5 a1)) (reg:QI 2 v0))");
    cfg.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    ReconstructO0FinalScanDeletions(&cfg, o0_prof);
    EXPECT_FALSE(absl::StrContains(cfg.FormatSummary(), "(subreg:QI (reg:SI 2 v0) 0)"))
        << cfg.FormatSummary();
  }
}

TEST(ReconstructO0FinalScanTest, ReconstructsTablejumpIndexSelfMovePositiveAndLiveIndexNegative) {
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  auto make_tablejump_cfg = [](bool index_live_in_target) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].addr_vec_targets = {1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (ashift:SI (reg:SI 2 v0) (const_int 2)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (reg:SI 3 v1)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (pc) (reg:SI 3 v1)) (use (label_ref L1)) ] )");

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0};
    if (index_live_in_target) {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
    } else {
      cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 7))");
    }
    cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  // Positive: dead tablejump index `$2 v0` restores `(set (reg:SI 2 v0) (reg:SI 2 v0))` before shl.
  {
    RtlControlFlowGraph cfg = make_tablejump_cfg(/*index_live_in_target=*/false);
    ReconstructO0FinalScanDeletions(&cfg, o0_prof);
    EXPECT_TRUE(
        absl::StrContains(cfg.rpo_blocks[0].instructions[1], "(set (reg:SI 2 v0) (reg:SI 2 v0))"))
        << cfg.FormatSummary();
  }

  // Negative: when `$2 v0` is live into jump-table target `B1`, no self-move is inserted.
  {
    RtlControlFlowGraph cfg = make_tablejump_cfg(/*index_live_in_target=*/true);
    ReconstructO0FinalScanDeletions(&cfg, o0_prof);
    EXPECT_FALSE(absl::StrContains(cfg.FormatSummary(), "(set (reg:SI 2 v0) (reg:SI 2 v0))"))
        << cfg.FormatSummary();
  }
}

TEST(ReconstructO0FinalScanTest, ReconstructsCallArgAndCallReturnSelfMovesPositiveAndNegative) {
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  auto make_call_cfg = [](bool precomputed_arg_alu, bool direct_ret_alu_consumer) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    if (precomputed_arg_alu) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 4 a0) (plus:SI (reg:SI 16 s0) (const_int 3)))");
    } else {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 16 s0))");
    }
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks[0].rtl_insns.back().has_explicit_call_fusage = true;
    cfg.rpo_blocks[0].rtl_insns.back().call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
    };
    if (direct_ret_alu_consumer) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 5)))");
    } else {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    }
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  // Positive: precomputed `$a0` ALU arg restores `(set (reg:SI 4 a0) (reg:SI 4 a0))`, and direct
  // ALU consumer of call return `$v0` restores `(set (reg:SI 2 v0) (reg:SI 2 v0))`.
  {
    RtlControlFlowGraph cfg =
        make_call_cfg(/*precomputed_arg_alu=*/true, /*direct_ret_alu_consumer=*/true);
    ReconstructO0FinalScanDeletions(&cfg, o0_prof);
    const std::string summary = cfg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(summary, "(set (reg:SI 4 a0) (reg:SI 4 a0))")) << summary;
    EXPECT_TRUE(absl::StrContains(summary, "(set (reg:SI 2 v0) (reg:SI 2 v0))")) << summary;
  }

  // Negative: plain reg-to-reg `$a0` setup inside the call load window and unused call return
  // insert neither self-move.
  {
    RtlControlFlowGraph cfg =
        make_call_cfg(/*precomputed_arg_alu=*/false, /*direct_ret_alu_consumer=*/false);
    ReconstructO0FinalScanDeletions(&cfg, o0_prof);
    const std::string summary = cfg.FormatSummary();
    EXPECT_FALSE(absl::StrContains(summary, "(set (reg:SI 4 a0) (reg:SI 4 a0))")) << summary;
    EXPECT_FALSE(absl::StrContains(summary, "(set (reg:SI 2 v0) (reg:SI 2 v0))")) << summary;
  }
}

TEST(ReconstructO0FinalScanTest, ReconstructsPrologueAndObeyRegdeclsScopeUses) {
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  // `-O0` function with `$fp` frame prologue (`addiu $sp, -32; sw $fp, 24($sp); sw $s0, 20($sp);
  // move $fp, $sp`) and a callee-saved register variable `$s0` (`16`) live across a call:
  // `AnalyzeStage0O0PrologueAndTopSpills` skips the prologue saves and `obey_regdecls` scope
  // reconstruction preserves prologue integrity and emits scope `(use ...)` markers cleanly.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.sideband.frame_pointer_needed = true;
  cfg.sideband.frame_size_bytes = 32;
  cfg.sideband.saved_gpr_regnos = {16, 30, 31};
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 31 ra))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 30 $fp))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 16 s0))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 30 $fp) (reg:SI 29 sp))");
  // Body: register variable in `$s0`, second local in `$s1` (wait: use `$s0` only, across call).
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"work\"))) (const_int 16))) "
      "(clobber (reg:SI 31 ra)) ] )");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0)))");
  cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 29 sp) (reg:SI 30 $fp))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 32)))");
  cfg.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  ReconstructO0FinalScanDeletions(&cfg, o0_prof);
  const std::string summary = cfg.FormatSummary();
  // Prologue `sp = sp - 32` must remain at index 0 untouched, and call return self-move + no
  // spurious unreferenced register `(use (reg:SI 17 s1))` should be injected.
  EXPECT_EQ(cfg.rpo_blocks[0].instructions[0],
            "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
  EXPECT_TRUE(absl::StrContains(summary, "(set (reg:SI 2 v0) (reg:SI 2 v0))")) << summary;
  EXPECT_FALSE(absl::StrContains(summary, "(use (reg:SI 17 s1))")) << summary;
}

TEST(ReconstructO0FinalScanTest, LargeFrameO0OriPrologueRecognizesT4AndT5PositiveAndNegative) {
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  // Leave `sideband.frame_size_bytes == 0` so `AnalyzeStage0O0PrologueAndTopSpills`
  // must recover `tsize` and `valid_top_spill_slot_bases` solely from the `ori`
  // `$t4` prologue. The top 8-byte spill slot below the `-4`/`-8` `$t5` saves
  // sits at `t4_imm - 12` (`(t4_imm - 16) + 4` big-endian `SImode`).
  auto build_cfg = [](int64_t t4_imm) {
    const int64_t top_slot_off = t4_imm - 12;
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.sideband.frame_pointer_needed = true;
    cfg.sideband.frame_size_bytes = 0;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {30, 31};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    // `ori $12, $0, t4_imm` (`tc-mips.c:2141-2177`) lifts to `(ior (reg 0) (const_int t4_imm))`.
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 12 t4) (ior:SI (reg:SI 0 $0) (const_int " +
                                     std::to_string(t4_imm) + ")))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (reg:SI 12 t4)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 13 t5) (plus:SI (reg:SI 12 t4) (reg:SI 29 sp)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 13 t5) (const_int -4))) (reg:SI 31 ra))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 13 t5) (const_int -8))) (reg:SI 30 $fp))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 30 $fp) (reg:SI 29 sp))");
    // Call returning `$v0` stored directly into the top 8-byte `$fp` spill slot
    // (`ReconstructO0CallReturnSelfMoves` suppresses `(set v0 v0)` iff `top_slot_off`
    // is in `valid_top_spill_slot_bases`).
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"work\"))) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 30 $fp) (const_int " +
                                     std::to_string(top_slot_off) + "))) (reg:SI 2 v0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (mem:SI (plus:SI (reg:SI 30 $fp) "
        "(const_int " +
        std::to_string(top_slot_off) + "))))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  // Positive (`32768 <= t4_imm <= 65535`): large-frame `ori` prologue recovers
  // `tsize = 36032`, recognizes `36020($fp)` as a valid top-of-frame spill slot,
  // and therefore suppresses `(set (reg:SI 2 v0) (reg:SI 2 v0))`.
  {
    RtlControlFlowGraph cfg = build_cfg(/*t4_imm=*/36032);
    ReconstructO0FinalScanDeletions(&cfg, o0_prof);
    const std::string summary = cfg.FormatSummary();
    EXPECT_FALSE(absl::StrContains(summary, "(set (reg:SI 2 v0) (reg:SI 2 v0))")) << summary;
  }

  // Negative (`t4_imm < 32768`): small `ior` immediate is rejected by the
  // `32768..65535` guard (`tc-mips.c:2141-2177`), so `tsize` is NOT recovered,
  // `52($fp)` is NOT classified as a valid top spill slot, and the call-return
  // self-move `(set (reg:SI 2 v0) (reg:SI 2 v0))` IS inserted.
  {
    RtlControlFlowGraph cfg = build_cfg(/*t4_imm=*/64);
    ReconstructO0FinalScanDeletions(&cfg, o0_prof);
    const std::string summary = cfg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(summary, "(set (reg:SI 2 v0) (reg:SI 2 v0))")) << summary;
  }
}

TEST(ReconstructO0FinalScanTest,
     NoConflictMultiSubwordConsumerAndShiftClobberCollisionPositiveAndNegative) {
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  // Part 1 (`optabs.c:2485-2525`): a `zero_extend:DI` pair into `$t2:$t3`
  // consumed by a multi-insn `SI` subword sequence (`umulsidi3` + `mulsi3`)
  // receives `(clobber (reg:DI 10 t2))` + `(set (reg:DI 10 t2) (reg:DI 10 t2))`
  // (positive); when only one subword (`$t3`) is read before overwrite
  // (negative), no `no_conflict` bracket is synthesized.
  auto build_extend_cfg = [](bool read_both_subwords) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 11 t3) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 10 t2) (const_int 0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:DI 64 hi) (mult:DI (zero_extend:DI (reg:SI 11 t3)) "
        "(zero_extend:DI (reg:SI 5 a1)))) (clobber (reg:SI 66 accum)) ] )");
    if (read_both_subwords) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 10 t2) (reg:SI 5 a1))) "
          "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    }
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DI 10 t2) (const_int 0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 64 hi))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:DI 2 v0))");
    return cfg;
  };
  {
    RtlControlFlowGraph pos = build_extend_cfg(/*read_both_subwords=*/true);
    ReconstructO0FinalScanDeletions(&pos, o0_prof);
    const std::string s = pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(s, "(clobber (reg:DI 10 t2))")) << s;
    EXPECT_TRUE(absl::StrContains(s, "(set (reg:DI 10 t2) (reg:DI 10 t2))")) << s;
  }
  {
    RtlControlFlowGraph neg = build_extend_cfg(/*read_both_subwords=*/false);
    ReconstructO0FinalScanDeletions(&neg, o0_prof);
    const std::string s = neg.FormatSummary();
    EXPECT_FALSE(absl::StrContains(s, "(clobber (reg:DI 10 t2))")) << s;
    EXPECT_FALSE(absl::StrContains(s, "(set (reg:DI 10 t2) (reg:DI 10 t2))")) << s;
  }

  // Part 2 (`stupid.c:468-483` + `config/mips/mips.md:3756-3770`): an
  // `ashldi3_internal2` (`const_int 32`) whose unobservable `match_scratch`
  // `(clobber (reg:SI 10 t2))` immediately precedes a synthesized
  // `(clobber (reg:DI 10 t2))` re-picks its scratch away from `{10, 11}`
  // (positive), whereas an observable `ashldi3` (`const_int 3 < 32`) keeps
  // its scratch clobber unchanged (negative).
  auto build_shift_cfg = [](int shift_amt) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:DI 8 t0) (ashift:DI (reg:DI 8 t0) "
        "(const_int " +
        std::to_string(shift_amt) + "))) (clobber (reg:SI 10 t2)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 11 t3) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 10 t2) (const_int 0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DI 8 t0) (ior:DI (reg:DI 8 t0) (reg:DI 10 t2)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 8 t0))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:DI 2 v0))");
    return cfg;
  };
  {
    RtlControlFlowGraph pos = build_shift_cfg(/*shift_amt=*/32);
    ReconstructO0FinalScanDeletions(&pos, o0_prof);
    ASSERT_GE(pos.rpo_blocks[0].instructions.size(), 2u);
    EXPECT_EQ(pos.rpo_blocks[0].instructions[1], "(clobber (reg:DI 10 t2))") << pos.FormatSummary();
    EXPECT_FALSE(absl::StrContains(pos.rpo_blocks[0].instructions[0], "(clobber (reg:SI 10 t2))"))
        << pos.rpo_blocks[0].instructions[0];
    EXPECT_FALSE(absl::StrContains(pos.rpo_blocks[0].instructions[0], "(clobber (reg:SI 11 t3))"))
        << pos.rpo_blocks[0].instructions[0];
  }
  {
    RtlControlFlowGraph neg = build_shift_cfg(/*shift_amt=*/3);
    ReconstructO0FinalScanDeletions(&neg, o0_prof);
    ASSERT_GE(neg.rpo_blocks[0].instructions.size(), 2u);
    EXPECT_EQ(neg.rpo_blocks[0].instructions[1], "(clobber (reg:DI 10 t2))") << neg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(neg.rpo_blocks[0].instructions[0], "(clobber (reg:SI 10 t2))"))
        << neg.rpo_blocks[0].instructions[0];
  }
}

TEST(ReconstructO0FinalScanTest, SiblingNoConflictBlocksBeforeBinaryDiConsumerPositiveAndNegative) {
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  // Mirrors `optabs.c:2485-2525` (`emit_no_conflict_block`): two back-to-back
  // sibling `zero_extend:DI` sequences (`v0:v1` and `a0:a1`) consumed by a
  // single binary `plus:DI` must BOTH receive `(clobber (reg:DI ...))` +
  // `(set (reg:DI ...) (reg:DI ...))` brackets (positive); when the second pair
  // is not consumed as `DImode` (negative), only the first pair is bracketed.
  auto build_cfg = [](bool second_consumed_as_di) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (reg:SI 8 t0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (const_int 0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 5 a1) (reg:SI 9 t1))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 4 a0) (const_int 0))");
    if (second_consumed_as_di) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(parallel[ (set (reg:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 4 a0))) "
          "(clobber (reg:SI 6 a2)) ] )");
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DI 4 a0) (const_int 0))");
    } else {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 5 a1) (const_int 1)))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(parallel[ (set (reg:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 10 t2))) "
          "(clobber (reg:SI 7 a3)) ] )");
    }
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 2 v0))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:DI 2 v0))");
    return cfg;
  };

  {
    RtlControlFlowGraph pos = build_cfg(/*second_consumed_as_di=*/true);
    ReconstructO0FinalScanDeletions(&pos, o0_prof);
    const std::string s = pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(s, "(clobber (reg:DI 2 v0))")) << s;
    EXPECT_TRUE(absl::StrContains(s, "(set (reg:DI 2 v0) (reg:DI 2 v0))")) << s;
    EXPECT_TRUE(absl::StrContains(s, "(clobber (reg:DI 4 a0))")) << s;
    EXPECT_TRUE(absl::StrContains(s, "(set (reg:DI 4 a0) (reg:DI 4 a0))")) << s;
  }
  {
    RtlControlFlowGraph neg = build_cfg(/*second_consumed_as_di=*/false);
    ReconstructO0FinalScanDeletions(&neg, o0_prof);
    const std::string s = neg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(s, "(clobber (reg:DI 2 v0))")) << s;
    EXPECT_FALSE(absl::StrContains(s, "(clobber (reg:DI 4 a0))")) << s;
    EXPECT_FALSE(absl::StrContains(s, "(set (reg:DI 4 a0) (reg:DI 4 a0))")) << s;
  }
}

TEST(ReconstructO0FinalScanTest, ShiftClobberCollisionWithLiveDiSubwordPositiveAndNegative) {
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  // Mirrors `config/mips/mips.md:3983-3996` (`ashrdi3_internal2`) +
  // `stupid.c:468-483` + `final.c:1933, 2095-2107`: an intervening
  // `ashrdi3_internal2` (`const_int 32`) whose unobservable `match_operand:SI`
  // clobber `(clobber (reg:SI 2 v0))` collides with a computed `(reg:DI 2 v0)`
  // live into a single-word `SI` consumer `(reg:SI 3 v1)` must re-pick its
  // clobber away from `{2, 3, 4, 5}` so `v1` wraps into `(subreg:SI (reg:DI 2 v0) 1)`.
  auto build_cfg = [](int shift_amt, bool keep_v0_live_after_consumer) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (ashiftrt:DI (reg:DI 8 t0) (const_int 32))) "
        "(clobber (reg:SI 6 a2)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:DI 4 a0) (ashiftrt:DI (reg:DI 10 t2) (const_int " +
        std::to_string(shift_amt) + "))) (clobber (reg:SI 2 v0)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 3 v1) (reg:SI 5 a1)))");
    if (keep_v0_live_after_consumer) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 7 a3)))");
    } else {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (const_int 0))");
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 7 a3))");
    }
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  // Positive (`shift_amt == 32`, `v0:v1` dead after consumer): clobber moves
  // away from `{2, 3, 4, 5}` and `v1` wraps in `(subreg:SI (reg:DI 2 v0) 1)`.
  {
    RtlControlFlowGraph pos = build_cfg(/*shift_amt=*/32, /*keep_v0_live_after_consumer=*/false);
    ReconstructO0FinalScanDeletions(&pos, o0_prof);
    ASSERT_GE(pos.rpo_blocks[0].instructions.size(), 3u);
    EXPECT_FALSE(absl::StrContains(pos.rpo_blocks[0].instructions[1], "(clobber (reg:SI 2 v0))"))
        << pos.rpo_blocks[0].instructions[1];
    EXPECT_FALSE(absl::StrContains(pos.rpo_blocks[0].instructions[1], "(clobber (reg:SI 3 v1))"))
        << pos.rpo_blocks[0].instructions[1];
    EXPECT_TRUE(absl::StrContains(pos.FormatSummary(), "(subreg:SI (reg:DI 2 v0) 1)"))
        << pos.FormatSummary();
  }

  // Negative 1 (`shift_amt == 16 < 32`): observable shift scratch clobber must
  // NOT be re-picked.
  {
    RtlControlFlowGraph neg = build_cfg(/*shift_amt=*/16, /*keep_v0_live_after_consumer=*/false);
    ReconstructO0FinalScanDeletions(&neg, o0_prof);
    ASSERT_GE(neg.rpo_blocks[0].instructions.size(), 3u);
    EXPECT_TRUE(absl::StrContains(neg.rpo_blocks[0].instructions[1], "(clobber (reg:SI 2 v0))"))
        << neg.rpo_blocks[0].instructions[1];
  }

  // Negative 2 (`v0` still live after consumer): `{2, 3}` is not dead after the
  // single-word consumer, so the shift clobber must NOT be re-picked.
  {
    RtlControlFlowGraph neg = build_cfg(/*shift_amt=*/32, /*keep_v0_live_after_consumer=*/true);
    ReconstructO0FinalScanDeletions(&neg, o0_prof);
    ASSERT_GE(neg.rpo_blocks[0].instructions.size(), 3u);
    EXPECT_TRUE(absl::StrContains(neg.rpo_blocks[0].instructions[1], "(clobber (reg:SI 2 v0))"))
        << neg.rpo_blocks[0].instructions[1];
  }
}

TEST(ReconstructO0FinalScanTest,
     Muldi3TrailingSelfMoveAndPartialWordNoConflictKillPositiveAndNegative) {
  const CompilationProfile o0_mips2{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};
  const CompilationProfile o0_mips3{.optimize_level = 0, .c_flags = {"-O0", "-mips3"}};

  // Part 1 (`optabs.c:1030-1154, 1146`, `final.c:1800-1806, 1933`): 32-bit
  // `muldi3` sequence (`umulsidi3` -> `(set (reg:DI 4 a0) (reg:DI 64 hi))` ->
  // high-word `plus:SI` updates) reconstructs `(set (reg:DI 4 a0) (reg:DI 4 a0))`
  // and wraps high-word `plus:SI` accesses in `(subreg:SI (reg:DI 4 a0) 0)` even
  // when a later instruction overwrites `(reg:SI 4 a0)` in the same block.
  auto build_muldi3_cfg = [](bool include_hi_add, bool signed_widen = false) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        signed_widen ? "(parallel[ (set (reg:DI 64 hi) (mult:DI (sign_extend:DI (reg:SI 7 a3)) "
                       "(sign_extend:DI (reg:SI 8 t0)))) (clobber (reg:SI 66 accum)) ] )"
                     : "(parallel[ (set (reg:DI 64 hi) (mult:DI (zero_extend:DI (reg:SI 7 a3)) "
                       "(zero_extend:DI (reg:SI 8 t0)))) (clobber (reg:SI 66 accum)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DI 4 a0) (reg:DI 64 hi))");
    if (include_hi_add) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(parallel[ (set (reg:SI 9 t1) (mult:SI (reg:SI 7 a3) (reg:SI 10 t2))) "
          "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )");
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (reg:SI 9 t1)))");
    }
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 4 a0))) "
        "(clobber (reg:SI 6 a2)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 4 a0) (const_int 0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 2 v0))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:DI 2 v0))");
    return cfg;
  };
  {
    RtlControlFlowGraph pos = build_muldi3_cfg(/*include_hi_add=*/true);
    ReconstructO0FinalScanDeletions(&pos, o0_mips2);
    const std::string s = pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(s, "(set (reg:DI 4 a0) (reg:DI 4 a0))")) << s;
    EXPECT_TRUE(absl::StrContains(
        s, "(set (subreg:SI (reg:DI 4 a0) 0) (plus:SI (subreg:SI (reg:DI 4 a0) 0) (reg:SI 9 t1)))"))
        << s;
  }
  {
    // Negative 1: no high-word `plus:SI` update -> no trailing self-move.
    RtlControlFlowGraph neg = build_muldi3_cfg(/*include_hi_add=*/false);
    ReconstructO0FinalScanDeletions(&neg, o0_mips2);
    EXPECT_FALSE(absl::StrContains(neg.FormatSummary(), "(set (reg:DI 4 a0) (reg:DI 4 a0))"))
        << neg.FormatSummary();
  }
  {
    // Negative 2: `-mips3` (`gp64`) -> 32-bit `muldi3` expansion does not apply.
    RtlControlFlowGraph neg = build_muldi3_cfg(/*include_hi_add=*/true);
    ReconstructO0FinalScanDeletions(&neg, o0_mips3);
    EXPECT_FALSE(absl::StrContains(neg.FormatSummary(), "(set (reg:DI 4 a0) (reg:DI 4 a0))"))
        << neg.FormatSummary();
  }
  {
    // Negative 3: `sign_extend:DI` (`mulsidi3_internal`) -> `optabs.c:1059-1069`
    // always picks `umul_widen_optab` (`zero_extend:DI`) on 32-bit MIPS, so no
    // `optabs.c:1146` trailing self-move is injected.
    RtlControlFlowGraph neg = build_muldi3_cfg(/*include_hi_add=*/true, /*signed_widen=*/true);
    ReconstructO0FinalScanDeletions(&neg, o0_mips2);
    EXPECT_FALSE(absl::StrContains(neg.FormatSummary(), "(set (reg:DI 4 a0) (reg:DI 4 a0))"))
        << neg.FormatSummary();
  }

  // Part 2 (`optabs.c:2485-2525`): `no_conflict` `sign_extend:DI` into `(v0, v1)`
  // consumed by subword multiplies where the final consumer overwrites `v0`
  // (`(set (reg:SI 2 v0) (mult:SI ... (reg:SI 2 v0)))`) and the next insn reads
  // the NEW `v0` must recognize `v0` as killed at `end_idx` (positive), while
  // reading the non-overwritten word `v1` after `end_idx` must block (negative).
  auto build_no_conflict_cfg = [](bool read_v1_after_end) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 5 a1) (sign_extend:SI (mem:HI (reg:SI 2 v0))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 4 a0) (ashiftrt:SI (reg:SI 5 a1) (const_int 31)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (reg:SI 5 a1))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:DI 64 hi) (mult:DI (zero_extend:DI (reg:SI 3 v1)) "
        "(zero_extend:DI (reg:SI 7 a3)))) (clobber (reg:SI 66 accum)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DI 6 a2) (reg:DI 64 hi))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (mult:SI (reg:SI 7 a3) (reg:SI 2 v0))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly(
        read_v1_after_end ? "(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (reg:SI 3 v1)))"
                          : "(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (reg:SI 2 v0)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (const_int 0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 6 a2))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:DI 2 v0))");
    return cfg;
  };
  {
    RtlControlFlowGraph pos = build_no_conflict_cfg(/*read_v1_after_end=*/false);
    ReconstructO0FinalScanDeletions(&pos, o0_mips2);
    const std::string s = pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(s, "(clobber (reg:DI 2 v0))")) << s;
    EXPECT_TRUE(absl::StrContains(s, "(set (reg:DI 2 v0) (reg:DI 2 v0))")) << s;
  }
  {
    RtlControlFlowGraph neg = build_no_conflict_cfg(/*read_v1_after_end=*/true);
    ReconstructO0FinalScanDeletions(&neg, o0_mips2);
    EXPECT_FALSE(absl::StrContains(neg.FormatSummary(), "(clobber (reg:DI 2 v0))"))
        << neg.FormatSummary();
  }
}

TEST(ReconstructO0FinalScanTest, UnobservableShiftClobberCollisionWithScopeUsePositiveAndNegative) {
  const CompilationProfile o0_mips2{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  // Mirrors `config/mips/mips.md:3756-3770, 3983-3996, 4208-4222` +
  // `stupid.c:468-483` + `stmt.c:3266-3272, 3498-3499`: two consecutive
  // unobservable `const_int >= 32` `DImode` shift clobbers on `4 a0` in B0 must
  // not block `kB0Local` inference for a downstream `(reg:DI 4 a0)` scope, and
  // BOTH shift clobbers must be re-picked away from `4 a0` (positive). When the
  // shift amounts are `< 32` (observable clobbers), neither clobber may be
  // stripped or moved (negative).
  auto build_cfg = [](int shift_amt) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kDbr;
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (reg:SI 30 $fp)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (ashiftrt:DI (reg:DI 8 t0) (const_int " +
        std::to_string(shift_amt) + "))) (clobber (reg:SI 4 a0)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:DI (plus:SI (reg:SI 30 $fp) (const_int 8))) (reg:DI 2 v0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 30 $fp) (const_int 8))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (ashift:DI (reg:DI 8 t0) (const_int " +
        std::to_string(shift_amt) + "))) (clobber (reg:SI 4 a0)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:DI (plus:SI (reg:SI 30 $fp) (const_int 16))) (reg:DI 2 v0))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:DI 6 a2) (mem:DI (plus:SI (reg:SI 30 $fp) (const_int 16))))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 24))))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(parallel[ (set (reg:DI 4 a0) (ashiftrt:DI (reg:DI 6 a2) (reg:SI 3 v1))) "
        "(clobber (reg:SI 2 v0)) ] )");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DI 2 v0) (not:DI (reg:DI 4 a0)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 2 v0))");
    cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:DI 2 v0))");
    return cfg;
  };
  {
    RtlControlFlowGraph pos = build_cfg(/*shift_amt=*/37);
    ReconstructO0FinalScanDeletions(&pos, o0_mips2);
    const std::string s = pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(s, "(use (reg:DI 4 a0))")) << s;
    EXPECT_FALSE(absl::StrContains(s, "(clobber (reg:SI 4 a0))")) << s;
  }
  {
    RtlControlFlowGraph neg = build_cfg(/*shift_amt=*/13);
    ReconstructO0FinalScanDeletions(&neg, o0_mips2);
    const std::string s = neg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(s, "(clobber (reg:SI 4 a0))")) << s;
  }
}

}  // namespace
}  // namespace rom_nom_nom::lifter
