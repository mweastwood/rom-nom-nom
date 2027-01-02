#include "lifter/invert_final_scan_insn.h"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "core/round_trip_test_cases.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/right_inverse_verifier.h"
#include "gcc_harness/shared_corpus_trace_loader.h"
#include "gcc_harness/subfunction_inverse_provider.h"
#include "gtest/gtest.h"
#include "lifter/mips_idiom_utils.h"
#include "lifter/mips_multi_insn_idioms.h"

namespace rom_nom_nom::lifter {
namespace {

class ProductionFinalScanInsnInverseProvider final
    : public gcc_harness::SubfunctionInverseProvider {
 public:
  std::string InvertFinalScanInsn(std::string_view asm_line_x) const override {
    return lifter::InvertFinalScanInsn(asm_line_x);
  }

  RtlControlFlowGraph InvertFinalScanInsnStream(absl::Span<const std::string> asm_lines_x,
                                                const RtlSidebandState& sideband) const override {
    return lifter::InvertFinalScanInsnLinesToCfg(asm_lines_x, sideband);
  }
};

class InvertFinalScanInsnTest : public ::testing::Test {
 protected:
  void SetUp() override {
    hooks_.ApplyCompilationProfile(
        CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips3", "-Wa,-g"}});
  }

  gcc_harness::GccContext ctx_;
  gcc_harness::FunctionHooks hooks_{&ctx_};
  ProductionFinalScanInsnInverseProvider provider_;
  gcc_harness::RightInverseVerifier verifier_{&ctx_, &hooks_, &provider_};
};

TEST_F(InvertFinalScanInsnTest, SyntheticPositiveIntegerAluAndShifts) {
  constexpr std::string_view kInstructions[] = {
      "nop",
      "move\t$2,$4",
      "move\t$2,$0",
      "li\t$2,0x0000002a",
      "li\t$2,-17",
      "addu\t$2,$4,$5",
      "addu\t$2,$4,16",
      "subu\t$2,$4,$5",
      "subu\t$2,$0,$4",
      "and\t$2,$4,$5",
      "andi\t$2,$4,0x00ff",
      "or\t$2,$4,$5",
      "ori\t$2,$4,0x1234",
      "xor\t$2,$4,$5",
      "xori\t$2,$4,0x0001",
      "nor\t$2,$0,$4",
      "nor\t$2,$4,$5",
      "slt\t$2,$4,$5",
      "slt\t$2,$4,10",
      "slt\t$2,$0,$4",
      "sltu\t$2,$4,$5",
      "sltu\t$2,$4,1",
      "sltu\t$2,$4,10",
      "sltu\t$2,$0,$4",
      "sll\t$2,$4,3",
      "sll\t$2,$4,$5",
      "sra\t$2,$4,5",
      "sra\t$2,$4,$5",
      "srl\t$2,$4,1",
      "srl\t$2,$4,$5",
      "dsll\t$2,$4,37",
      "dsrl\t$2,$4,37",
      "dsra\t$2,$4,37",
  };
  for (std::string_view insn : kInstructions) {
    const auto res = verifier_.VerifyFinalScanInsnRightInverse(insn);
    EXPECT_TRUE(res.matches) << "insn: " << insn << " diff: " << res.diff_detail;
  }
  EXPECT_EQ(InvertFinalScanInsn("dsll32\t$2,$4,5"), InvertFinalScanInsn("dsll\t$2,$4,37"));
  EXPECT_EQ(InvertFinalScanInsn("dsrl32\t$2,$4,5"), InvertFinalScanInsn("dsrl\t$2,$4,37"));
  EXPECT_EQ(InvertFinalScanInsn("dsra32\t$2,$4,5"), InvertFinalScanInsn("dsra\t$2,$4,37"));
}

TEST_F(InvertFinalScanInsnTest, SyntheticPositiveMultiplyDivideAndHiLo) {
  constexpr std::string_view kInstructions[] = {
      "mult\t$4,$5",    "multu\t$4,$5",  "div\t$0,$4,$5",  "divu\t$0,$4,$5", "div\t$2,$4,$5",
      "divu\t$2,$4,$5", "rem\t$2,$4,$5", "remu\t$2,$4,$5", "mflo\t$2",       "mfhi\t$3",
      "mtlo\t$4",       "mthi\t$5",      "mtlo\t$0",
  };
  for (std::string_view insn : kInstructions) {
    const auto res = verifier_.VerifyFinalScanInsnRightInverse(insn);
    EXPECT_TRUE(res.matches) << "insn: " << insn << " diff: " << res.diff_detail;
  }
}

TEST_F(InvertFinalScanInsnTest, SyntheticPositiveLoadsStoresAndAddresses) {
  constexpr std::string_view kInstructions[] = {
      "lw\t$2,0($4)",
      "lw\t$2,16($sp)",
      "lw\t$2,-8($fp)",
      "lw\t$2,ext_arr+4($4)",
      "lw\t$2,ext_global",
      "sw\t$4,0($5)",
      "sw\t$0,8($sp)",
      "lh\t$2,2($4)",
      "lhu\t$2,2($4)",
      "sh\t$4,2($5)",
      "lb\t$2,1($4)",
      "lbu\t$2,1($4)",
      "sb\t$4,1($5)",
      "ulw\t$2,1($4)",
      "usw\t$4,1($5)",
      "swr\t$2,3($4)",
      "lwl\t$2,0($5)\n\tlwr\t$2,3($5)\n\tswl\t$2,0($4)\n\tswr\t$2,3($4)",
      "lwl\t$2,0($5)\n\tlwr\t$2,3($5)\n\tswl\t$2,0($4)",
      "la\t$2,ext_global",
      "la\t$2,ext_arr+16",
      "la\t$2,$L2",
  };
  for (std::string_view insn : kInstructions) {
    const auto res = verifier_.VerifyFinalScanInsnRightInverse(insn);
    EXPECT_TRUE(res.matches) << "insn: " << insn << " diff: " << res.diff_detail;
  }
  // Verify numeric aliases `$29`/`$30` also lift to identical stack/frame RTL.
  EXPECT_EQ(InvertFinalScanInsn("lw\t$2,16($29)"), InvertFinalScanInsn("lw\t$2,16($sp)"));
  EXPECT_EQ(InvertFinalScanInsn("lw\t$2,-8($30)"), InvertFinalScanInsn("lw\t$2,-8($fp)"));
}

TEST_F(InvertFinalScanInsnTest, SyntheticPositiveSplitHiLoInstructions) {
  constexpr std::string_view kInstructions[] = {
      "lui\t$16,%hi(g_foo)",       "lui\t$16,%hi(g_foo+16)",       "lui\t$16,%hi($L2)",
      "addiu\t$16,$16,%lo(g_foo)", "addiu\t$17,$16,%lo(g_foo+16)", "addiu\t$16,$16,%lo($L2)",
      "daddiu\t$16,$16,%lo($L2)",  "lw\t$2,%lo(g_foo+8)($16)",     "sw\t$4,%lo(g_foo)($16)",
      "lh\t$2,%lo(g_short)($16)",  "lhu\t$2,%lo(g_ushort)($16)",   "sh\t$4,%lo(g_short)($16)",
      "lb\t$2,%lo(g_byte)($16)",   "lbu\t$2,%lo(g_ubyte)($16)",    "sb\t$4,%lo(g_byte)($16)",
      "l.s\t$f0,%lo(g_flt)($16)",  "s.s\t$f0,%lo(g_flt)($16)",
  };
  for (std::string_view insn : kInstructions) {
    const auto res = verifier_.VerifyFinalScanInsnRightInverse(insn);
    EXPECT_TRUE(res.matches) << "insn: " << insn << " diff: " << res.diff_detail;
  }
}

TEST_F(InvertFinalScanInsnTest, SyntheticPositiveFloatingPoint) {
  constexpr std::string_view kInstructions[] = {
      "l.s\t$f0,0($4)",
      "s.s\t$f0,4($4)",
      "l.d\t$f0,0($4)",
      "s.d\t$f0,8($4)",
      "li.s\t$2,1.50000000000000000000e0",
      "li.d\t$2,2.25000000000000000000e0",
      "mov.s\t$f0,$f12",
      "mov.d\t$f0,$f12",
      "mfc1\t$2,$f0",
      "mtc1\t$4,$f0",
      "mtc1\t$0,$f0",
      "add.s\t$f0,$f12,$f14",
      "add.d\t$f0,$f12,$f14",
      "sub.s\t$f0,$f12,$f14",
      "sub.d\t$f0,$f12,$f14",
      "mul.s\t$f0,$f12,$f14",
      "mul.d\t$f0,$f12,$f14",
      "div.s\t$f0,$f12,$f14",
      "div.d\t$f0,$f12,$f14",
      "abs.s\t$f0,$f12",
      "abs.d\t$f0,$f12",
      "neg.s\t$f0,$f12",
      "neg.d\t$f0,$f12",
      "sqrt.s\t$f0,$f12",
      "sqrt.d\t$f0,$f12",
      "cvt.d.s\t$f0,$f12",
      "cvt.s.d\t$f0,$f12",
      "trunc.w.s $f2,$f12,$2",
      "trunc.w.d $f2,$f12,$2",
      "mtc1\t$4,$f0\n\tcvt.s.w\t$f0,$f0",
      "mtc1\t$4,$f0\n\tcvt.d.w\t$f0,$f0",
      "l.s\t$f0,0($4)\n\tcvt.s.w\t$f0,$f0",
      "l.s\t$f0,0($4)\n\tcvt.d.w\t$f0,$f0",
      "c.eq.s\t$f12,$f14",
      "c.lt.s\t$f12,$f14",
      "c.le.s\t$f12,$f14",
      "c.eq.d\t$f12,$f14",
      "c.lt.d\t$f12,$f14",
      "c.le.d\t$f12,$f14",
  };
  for (std::string_view insn : kInstructions) {
    const auto res = verifier_.VerifyFinalScanInsnRightInverse(insn);
    EXPECT_TRUE(res.matches) << "insn: " << insn << " diff: " << res.diff_detail;
  }
}

TEST_F(InvertFinalScanInsnTest, TruncWStandaloneAlternativeOnePreservesUnallocatedScratchClobber) {
  // `config/mips/mips.md:2485-2532` (`fix_truncdfsi2` / `fix_truncsfsi2`) +
  // `local-alloc.c:353-355` (`alloc_qty_for_scratch`, `case 'X': return;`):
  // standalone 1-line `trunc.w.{s,d} %0,%1,%2` is `which_alternative == 1`
  // whose operand 3 carries `*X` and stays `(clobber (scratch:{SF,DF}))`,
  // whereas 2-line `trunc.w.{s,d} + mfc1` is `which_alternative == 0` whose
  // operand 3 is allocated to a concrete FPR hard register `(clobber (reg:{SF,DF} ...))`.
  const std::string df_alt1 = InvertFinalScanInsn("trunc.w.d $f0,$f14,$2");
  EXPECT_NE(df_alt1.find("(clobber (scratch:DF))"), std::string::npos) << df_alt1;
  EXPECT_EQ(df_alt1.find("(clobber (reg:DF"), std::string::npos) << df_alt1;
  EXPECT_TRUE(verifier_.VerifyFinalScanInsnRightInverse("trunc.w.d $f0,$f14,$2").matches);

  const std::string sf_alt1 = InvertFinalScanInsn("trunc.w.s $f0,$f12,$2");
  EXPECT_NE(sf_alt1.find("(clobber (scratch:SF))"), std::string::npos) << sf_alt1;
  EXPECT_EQ(sf_alt1.find("(clobber (reg:SF"), std::string::npos) << sf_alt1;
  EXPECT_TRUE(verifier_.VerifyFinalScanInsnRightInverse("trunc.w.s $f0,$f12,$2").matches);

  // Negative: 2-line `which_alternative == 0` (`"=f"` operand 3) allocates a
  // concrete FPR hard-reg clobber rather than `(scratch:DF)`.
  const std::string df_alt0 = InvertFinalScanInsn("trunc.w.d $f0,$f14,$2\n\tmfc1\t$2,$f0");
  EXPECT_NE(df_alt0.find("(clobber (reg:DF 32 $f0))"), std::string::npos) << df_alt0;
  EXPECT_EQ(df_alt0.find("(clobber (scratch:DF))"), std::string::npos) << df_alt0;
  EXPECT_TRUE(
      verifier_.VerifyFinalScanInsnRightInverse("trunc.w.d $f0,$f14,$2\n\tmfc1\t$2,$f0").matches);
}

TEST_F(InvertFinalScanInsnTest, SyntheticPositiveBranchesJumpsAndCalls) {
  constexpr std::string_view kInstructions[] = {
      "j\t$31",         "j\t$2",          "j\t$L2",          "beq\t$4,$5,$L2",  "bne\t$4,$5,$L2",
      "beq\t$4,$0,$L2", "bne\t$4,$0,$L2", "beql\t$4,$5,$L2", "bnel\t$4,$0,$L2", "bgtz\t$4,$L2",
      "blez\t$4,$L2",   "bltz\t$4,$L2",   "bgez\t$4,$L2",    "bgtzl\t$4,$L2",   "blezl\t$4,$L2",
      "bltzl\t$4,$L2",  "bgezl\t$4,$L2",  "bc1t\t$L2",       "bc1f\t$L2",       "bc1tl\t$L2",
      "bc1fl\t$L2",     "jal\text_func",  "jal\t$31,$25",
  };
  for (std::string_view insn : kInstructions) {
    const auto res = verifier_.VerifyFinalScanInsnRightInverse(insn);
    EXPECT_TRUE(res.matches) << "insn: " << insn << " diff: " << res.diff_detail;
  }
}

TEST_F(InvertFinalScanInsnTest, SyntheticNegativeUnrecognizedOrMalformed) {
  constexpr std::string_view kInvalidInputs[] = {
      "",
      "   \t  ",
      "# comment only",
      ".set\tnoreorder",
      ".ent\tfoo",
      "$L2:",
      "foo:",
      "invalid_op\t$2,$4,$5",
      "addu\t$2,$4",
      "addu\t$2,$4,$5,$6",
      "addu\t$99,$4,$5",
      "lw\t$2,16($99)",
      "lw\t$2,16($4",
      "beq\t$4,$5,not_a_local_label",
      "mtc1\t$4,$f0\n\taddu\t$2,$4,$5",
  };
  for (std::string_view bad : kInvalidInputs) {
    EXPECT_EQ(InvertFinalScanInsn(bad), "") << "Expected empty string for: '" << bad << "'";
    const auto res = verifier_.VerifyFinalScanInsnRightInverse(bad);
    EXPECT_FALSE(res.matches) << "Expected failure for: '" << bad << "'";
  }
}

TEST_F(InvertFinalScanInsnTest, InvertFinalScanInsnLinesToCfgStreamTests) {
  // 1. Multi-block CFG with conditional branch, local `$L<n>` labels, and RPO
  //    successor edges.
  {
    const std::vector<std::string> asm_lines = {
        "beq\t$4,$0,$L2", "addu\t$2,$4,$5", "j\t$L3", "$L2:", "move\t$2,$0", "$L3:", "j\t$31",
    };
    RtlSidebandState sideband;
    sideband.frame_size_bytes = 0;
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(asm_lines, sideband);
    EXPECT_EQ(cfg.pass, RtlPassKind::kDbr);
    ASSERT_EQ(cfg.rpo_blocks.size(), 4u);

    // Block 0: conditional branch `beq $4,$0,$L2` -> canonical `[target, fallthrough]` `{2, 1}`.
    EXPECT_FALSE(cfg.rpo_blocks[0].has_label);
    const std::vector<size_t> expected_succ_0 = {2u, 1u};
    EXPECT_EQ(cfg.rpo_blocks[0].successors, expected_succ_0);

    // Block 1: fallthrough `addu $2,$4,$5` + unconditional `j $L3` -> target block 3.
    EXPECT_FALSE(cfg.rpo_blocks[1].has_label);
    const std::vector<size_t> expected_succ_1 = {3u};
    EXPECT_EQ(cfg.rpo_blocks[1].successors, expected_succ_1);

    // Block 2: `$L2:` `move $2,$0` -> fallthrough block 3.
    EXPECT_TRUE(cfg.rpo_blocks[2].has_label);
    const std::vector<size_t> expected_succ_2 = {3u};
    EXPECT_EQ(cfg.rpo_blocks[2].successors, expected_succ_2);

    // Block 3: `$L3:` `j $31` (`return_internal`) -> no successors.
    EXPECT_TRUE(cfg.rpo_blocks[3].has_label);
    EXPECT_TRUE(cfg.rpo_blocks[3].successors.empty());

    const auto snap = hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kFinalScanInsn,
                                                        cfg, {}, 2, {"-O2", "-mips1"});
    const auto res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 2. `.set noreorder` delay-slot `(sequence [(jump_insn ...) (insn ...)])`
  //    and `(sequence [(call_insn ...) (insn ...)])` bundles.
  {
    const std::vector<std::string> asm_lines = {
        ".set\tnoreorder", "jal\t__callee_0", "addiu\t$4,$0,1", ".set\treorder",
        ".set\tnoreorder", "j\t$31",          "addu\t$2,$2,$4", ".set\treorder",
    };
    RtlSidebandState sideband;
    sideband.frame_size_bytes = 16;
    sideband.saved_gpr_regnos = {31};
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(asm_lines, sideband);
    ASSERT_EQ(cfg.rpo_blocks.size(), 1u);
    EXPECT_EQ(cfg.sideband.frame_size_bytes, 16);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 2u);
    EXPECT_TRUE(absl::StartsWith(cfg.rpo_blocks[0].instructions[0], "(sequence [(call_insn "))
        << cfg.rpo_blocks[0].instructions[0];
    EXPECT_TRUE(
        absl::StartsWith(cfg.rpo_blocks[0].instructions[1],
                         "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] ))"))
        << cfg.rpo_blocks[0].instructions[1];
    EXPECT_TRUE(cfg.rpo_blocks[0].successors.empty());

    const auto snap = hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kFinalScanInsn,
                                                        cfg, {}, 2, {"-O2", "-mips1"});
    const auto res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 3. 2-line `mtc1` + `cvt.s.w` / `cvt.d.w` and multi-line `lwl`/`lwr`/`swl`/`swr`
  //    `movstrsi` block moves.
  {
    const std::vector<std::string> asm_lines = {
        "mtc1\t$4,$f0",  "cvt.s.w\t$f0,$f0", "mtc1\t$5,$f2",  "cvt.d.w\t$f2,$f2", "lwl\t$2,0($5)",
        "lwr\t$2,3($5)", "swl\t$2,0($4)",    "swr\t$2,3($4)", "j\t$31",
    };
    RtlSidebandState sideband;
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(asm_lines, sideband);
    ASSERT_EQ(cfg.rpo_blocks.size(), 1u);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 4u);
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[0], "(float:SF "))
        << cfg.rpo_blocks[0].instructions[0];
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[1], "(float:DF "))
        << cfg.rpo_blocks[0].instructions[1];
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[2], "(mem:BLK "))
        << cfg.rpo_blocks[0].instructions[2];
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[3], "(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const auto snap = hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kFinalScanInsn,
                                                        cfg, {}, 2, {"-O2", "-mips1"});
    const auto res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 4. Negative cases: empty input or invalid/unrecognized assembly line causes
  //    `InvertFinalScanInsnLinesToCfg` to return an empty `RtlControlFlowGraph`.
  {
    RtlSidebandState sideband;
    EXPECT_TRUE(InvertFinalScanInsnLinesToCfg({}, sideband).rpo_blocks.empty());

    const std::vector<std::string> bad_insn_lines = {
        "addu\t$2,$4,$5",
        "invalid_mnemonic\t$2,$4,$5",
        "j\t$31",
    };
    EXPECT_TRUE(InvertFinalScanInsnLinesToCfg(bad_insn_lines, sideband).rpo_blocks.empty());

    const std::vector<std::string> unclosed_noreorder = {
        ".set\tnoreorder",
        "j\t$31",
        "nop",
    };
    EXPECT_TRUE(InvertFinalScanInsnLinesToCfg(unclosed_noreorder, sideband).rpo_blocks.empty());
  }

  // 5. Jump-table `Stage0ResolvedJumpTable` lifting (`tablejump` `PARALLEL`,
  //    `addr_vec_targets` preserving duplicates, deduplicated `successors`, and
  //    canonical sequential `L0` table label rewrite).
  {
    const std::vector<std::string> asm_lines = {
        "lw\t$2,$L100000($4)", "j\t$2",  "$L2:", "addiu\t$2,$0,10", "j\t$31", "$L3:",
        "addiu\t$2,$0,20",     "j\t$31",
    };
    const std::vector<Stage0ResolvedJumpTable> jump_tables = {
        Stage0ResolvedJumpTable{
            .table_label_token = "L100000",
            .target_labels = {"$L2", "$L3", "$L2"},
        },
    };
    RtlSidebandState sideband;
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(asm_lines, sideband, jump_tables);
    ASSERT_EQ(cfg.rpo_blocks.size(), 3u);
    const std::vector<size_t> expected_addr_vec = {1u, 2u, 1u};
    const std::vector<size_t> expected_succ = {1u, 2u};
    EXPECT_EQ(cfg.rpo_blocks[0].addr_vec_targets, expected_addr_vec);
    EXPECT_EQ(cfg.rpo_blocks[0].successors, expected_succ);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 2u);
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[0], "(label_ref L0)"))
        << cfg.rpo_blocks[0].instructions[0];
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[1],
              "(parallel[ (set (pc) (reg:SI 2 v0)) (use (label_ref L0)) ] )");

    const auto snap = hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kFinalScanInsn,
                                                        cfg, {}, 2, {"-O2", "-mips1"});
    const auto res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 6. Multi-jump-table GPR dataflow disambiguation inside a loop with hoisted
  //    callee-saved table bases (`$16`/`$17`), CSE-shared `%hi`, a `jal` call,
  //    and REVERSED `.rodata` jump-table order (`L100000` is the SECOND `jr`,
  //    `L100001` is the FIRST `jr`!).
  {
    const std::vector<std::string> asm_lines = {
        // Block 0 (preheader): hoist both jump table bases with shared `%hi` and reversed order!
        "lui\t$16,%hi($L100000)",
        "addiu\t$17,$16,%lo($L100001)",  // $17 ($s1) = base of FIRST switch (L100001)
        "addiu\t$16,$16,%lo($L100000)",  // $16 ($s0) = base of SECOND switch (L100000)
        // Block 1 (loop header + call + first switch dispatch via $17):
        "$L2:",
        "jal\thelper_fn",
        "sll\t$2,$4,2",
        "addu\t$2,$2,$17",
        "lw\t$2,0($2)",
        "j\t$2",
        // Block 2 & 3 (cases of first switch, flowing to second switch `$L5:`):
        "$L3:",
        "addiu\t$5,$5,1",
        "j\t$L5",
        "$L4:",
        "addiu\t$5,$5,2",
        // Block 4 (`$L5:`: second switch dispatch via $16):
        "$L5:",
        "sll\t$3,$6,2",
        "addu\t$3,$16,$3",
        "lw\t$3,0($3)",
        "j\t$3",
        // Block 5 & 6 (cases of second switch, looping back to `$L2:` or returning):
        "$L6:",
        "bne\t$5,$0,$L2",
        "j\t$31",
        "$L7:",
        "j\t$31",
    };
    // Reversed `.rodata` order: `L100000` (for second switch: `$L6, $L7`) comes BEFORE
    // `L100001` (for first switch: `$L3, $L4, $L3`)!
    const std::vector<Stage0ResolvedJumpTable> jump_tables = {
        Stage0ResolvedJumpTable{
            .table_label_token = "L100000",
            .target_labels = {"$L6", "$L7"},
        },
        Stage0ResolvedJumpTable{
            .table_label_token = "L100001",
            .target_labels = {"$L3", "$L4", "$L3"},
        },
    };
    RtlSidebandState sideband;
    sideband.saved_gpr_regnos = {16, 17, 31};
    sideband.frame_size_bytes = 32;
    sideband.is_leaf_function = false;
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(asm_lines, sideband, jump_tables);
    ASSERT_GE(cfg.rpo_blocks.size(), 7u);

    // Block 1 (first switch `jr $2` fed by `$17` = `L100001`) MUST bind to `{2, 3, 2}` (`$L3, $L4,
    // $L3`), NOT `{5, 6}`!
    const std::vector<size_t> expected_first_targets = {2u, 3u, 2u};
    EXPECT_EQ(cfg.rpo_blocks[1].addr_vec_targets, expected_first_targets);

    // Block 4 (second switch `jr $3` fed by `$16` = `L100000`) MUST bind to `{5, 7}` (`$L6, $L7`;
    // Block 6 is the fallthrough `j $31` after `bne $5,$0,$L2`)!
    const std::vector<size_t> expected_second_targets = {5u, 7u};
    EXPECT_EQ(cfg.rpo_blocks[4].addr_vec_targets, expected_second_targets);

    const auto snap = hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kFinalScanInsn,
                                                        cfg, {}, 2, {"-O2", "-mips1"});
    const auto res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 7. Shared `%hi` 64KB page between jump table `L100000` and global function pointer
  //    `g_fn_ptr` (`lw $25,%lo(g_fn_ptr)($16); j $25`), plus an unreferenced jump table
  //    `L100099`: `kLoSum` must NEVER leak `$16`'s `%hi(L100000)` taint into `$25`, and
  //    no positional fallback may attach `L100099` to the function-pointer tail call `j $25`!
  {
    const std::vector<std::string> asm_lines = {
        "lui\t$16,%hi($L100000)",
        "beq\t$4,$0,$L2",
        "lw\t$25,%lo(g_fn_ptr)($16)",
        "j\t$25",
        "$L2:",
        "addiu\t$16,$16,%lo($L100000)",
        "sll\t$2,$5,2",
        "addu\t$2,$2,$16",
        "lw\t$2,0($2)",
        "j\t$2",
        "$L3:",
        "addiu\t$2,$0,10",
        "j\t$31",
        "$L4:",
        "addiu\t$2,$0,20",
        "j\t$31",
    };
    const std::vector<Stage0ResolvedJumpTable> jump_tables = {
        Stage0ResolvedJumpTable{
            .table_label_token = "L100000",
            .target_labels = {"$L3", "$L4"},
        },
        Stage0ResolvedJumpTable{
            .table_label_token = "L100099",
            .target_labels = {"$L4", "$L3"},
        },
    };
    RtlSidebandState sideband;
    sideband.saved_gpr_regnos = {16};
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(asm_lines, sideband, jump_tables);
    ASSERT_EQ(cfg.rpo_blocks.size(), 5u);

    // Block 1 (`lw $25,%lo(g_fn_ptr)($16); j $25`) is a function-pointer tail call, NOT a switch!
    EXPECT_TRUE(cfg.rpo_blocks[1].addr_vec_targets.empty());
    EXPECT_TRUE(cfg.rpo_blocks[1].successors.empty());

    // Block 2 (`j $2` fed by `L100000`) binds cleanly to `{3, 4}`.
    const std::vector<size_t> expected_switch_targets = {3u, 4u};
    EXPECT_EQ(cfg.rpo_blocks[2].addr_vec_targets, expected_switch_targets);

    const auto snap = hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kFinalScanInsn,
                                                        cfg, {}, 2, {"-O2", "-mips1"});
    const auto res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 8. Adjacent 64-bit `dla` macro table bases (`dla $20, $L100000` followed by
  //    `dla $19, $L100001`) must NOT clobber `$20` (`dst + 1`) when writing `DImode` `$19`!
  {
    const std::vector<std::string> asm_lines = {
        "dla\t$20,$L100000",
        "dla\t$19,$L100001",
        "sll\t$2,$4,2",
        "addu\t$2,$2,$20",
        "lw\t$2,0($2)",
        "j\t$2",
        "$L2:",
        "sll\t$3,$5,2",
        "addu\t$3,$3,$19",
        "lw\t$3,0($3)",
        "j\t$3",
        "$L3:",
        "j\t$31",
        "$L4:",
        "j\t$31",
    };
    const std::vector<Stage0ResolvedJumpTable> jump_tables = {
        Stage0ResolvedJumpTable{
            .table_label_token = "L100000",
            .target_labels = {"$L2", "$L3"},
        },
        Stage0ResolvedJumpTable{
            .table_label_token = "L100001",
            .target_labels = {"$L3", "$L4"},
        },
    };
    RtlSidebandState sideband;
    sideband.saved_gpr_regnos = {19, 20};
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(asm_lines, sideband, jump_tables);
    ASSERT_EQ(cfg.rpo_blocks.size(), 4u);
    const std::vector<size_t> expected_jt0 = {1u, 2u};
    const std::vector<size_t> expected_jt1 = {2u, 3u};
    EXPECT_EQ(cfg.rpo_blocks[0].addr_vec_targets, expected_jt0);
    EXPECT_EQ(cfg.rpo_blocks[1].addr_vec_targets, expected_jt1);

    const auto snap = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kFinalScanInsn, cfg, {}, 2, {"-O2", "-mips2", "-mcpu=r4000"});
    const auto res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 9. `.o`-disassembled `!TARGET_64BIT` 64-bit variable shift (`$L2:`, `$L3:`, `$L4:`)
  //    where `$L4:` is ALSO referenced by an earlier conditional branch (`beq $6,$0,$L4`),
  //    plus 2-line `trunc.w.s` + `mfc1` and 2-line `DImode` `li`.
  {
    const std::vector<std::string> asm_lines = {
        "li\t$2,0",
        "li\t$3,1",
        "beq\t$6,$0,$L4",
        "sll\t$7,$6,26",
        "bgez\t$7,$L2",
        "sllv\t$2,$5,$6",
        ".set\tnoreorder",
        "beq\t$0,$0,$L4",
        "addu\t$3,$0,$0",
        ".set\treorder",
        "$L2:",
        ".set\tnoreorder",
        "beq\t$7,$0,$L3",
        "sllv\t$2,$4,$6",
        ".set\treorder",
        "subu\t$7,$0,$6",
        "srlv\t$7,$5,$7",
        "or\t$2,$2,$7",
        "$L3:",
        "sllv\t$3,$5,$6",
        "$L4:",
        "trunc.w.s\t$f2,$f12",
        "mfc1\t$4,$f2",
        "addu\t$2,$2,$4",
        "j\t$31",
    };
    RtlSidebandState sideband;
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(asm_lines, sideband);
    // Block 0 (`li` DImode + `beq $6,$0,$L4`), Block 1 (collapsed `ashift:DI`),
    // Block 2 (`$L4:` `fix_truncsfsi2` + `addu` + `return`).
    ASSERT_EQ(cfg.rpo_blocks.size(), 3u);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[0], "(set (reg:DI 2 v0) (const_int 1))");
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[1].instructions[0], "(ashift:DI "))
        << cfg.rpo_blocks[1].instructions[0];
    EXPECT_TRUE(cfg.rpo_blocks[2].has_label);
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[2].instructions[0], "(fix:SI "))
        << cfg.rpo_blocks[2].instructions[0];

    const auto snap = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kFinalScanInsn, cfg, {}, 2, {"-O2", "-mips2", "-mcpu=r4000"});
    const auto res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 10. `UpgradeR4000Mulsi3Insns` + `NarrowDuplicateConstLoadsInBlocks`: on `-mcpu=r4000`,
  //     consecutive `mult` + `mflo` (with dead `hi`/`lo`) fuse into single-insn `mulsi3_r4000`,
  //     while duplicate same-block constant loads `li $6,1` before a `QI` byte store (`sb`) and a
  //     subsequent `SI` word store (`sw`) recover `(set (reg:QI 6 a2) (const_int 1))` vs
  //     `(set (reg:SI 6 a2) (const_int 1))` and satisfy `VerifySubfunctionBoundaryRightInverse`.
  {
    const std::vector<std::string> asm_lines = {
        "mult\t$4,$5", "mflo\t$2", "li\t$6,1", "sb\t$6,0($7)", "li\t$6,1", "sw\t$6,4($7)", "j\t$31",
    };
    RtlSidebandState sideband;
    sideband.is_leaf_function = true;
    const CompilationProfile profile_r4000{
        .optimize_level = 2,
        .c_flags = {"-O2", "-mips2", "-mcpu=r4000"},
    };
    const RtlControlFlowGraph cfg =
        InvertFinalScanInsnLinesToCfg(asm_lines, sideband, {}, {}, &profile_r4000);
    ASSERT_EQ(cfg.rpo_blocks.size(), 1u);
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[0],
                                  "(set (reg/i:SI 2 v0) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1)))"))
        << cfg.rpo_blocks[0].instructions[0];
    EXPECT_TRUE(
        absl::StrContains(cfg.rpo_blocks[0].instructions[1], "(set (reg:QI 6 a2) (const_int 1))"))
        << cfg.rpo_blocks[0].instructions[1];
    EXPECT_TRUE(
        absl::StrContains(cfg.rpo_blocks[0].instructions[3], "(set (reg:SI 6 a2) (const_int 1))"))
        << cfg.rpo_blocks[0].instructions[3];

    const auto snap = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kFinalScanInsn, cfg, {}, 2, {"-O2", "-mips2", "-mcpu=r4000"});
    const auto res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertFinalScanInsnTest, O0SubwordTruncatingSubregsDistinguishesAluFromNarrowMemLoad) {
  // At `-O0`, GCC 2.7.2 `final_scan_insn` (`final.c:1933, 2095` `alter_subreg`)
  // rewrites `(subreg:QI|HI (reg:SI hr) 0)` into `(reg:QI|HI hr)` in place,
  // whereas narrow `movqi`/`movhi` memory loads (`lbu`/`lhu` disassembled as
  // `(zero_extend:SI (mem:QI|HI ...))`) originally used `(reg:QI|HI hr)`
  // directly. Verify `ReconstructO0FinalScanDeletions` wraps the subword store
  // after an `SImode` ALU `ori` into `(subreg:QI (reg:SI 5 a1) 0)` while
  // keeping the `lhu` + `sh` pair on `(reg:HI 3 v1)`, and satisfies
  // `VerifySubfunctionBoundaryRightInverse(kFinalScanInsn)` at `-O0`.
  const std::vector<std::string> body_asm_lines = {
      "ori\t$5,$4,3", "sb\t$5,0($fp)", "lhu\t$3,4($fp)", "sh\t$3,6($fp)", "lbu\t$2,0($fp)",
  };
  RtlSidebandState sideband;
  sideband.frame_size_bytes = 8;
  sideband.frame_pointer_needed = true;
  sideband.is_leaf_function = true;
  sideband.saved_gpr_regnos = {30};
  const CompilationProfile o0_profile{
      .optimize_level = 0,
      .c_flags = {"-O0", "-mips2", "-mcpu=r4000"},
  };
  const RtlControlFlowGraph cfg =
      InvertFinalScanInsnLinesToCfg(body_asm_lines, sideband, {}, {}, &o0_profile);
  ASSERT_EQ(cfg.rpo_blocks.size(), 1u);

  bool saw_wrapped_alu_subreg = false;
  bool saw_unwrapped_lhu_store = false;
  for (const std::string& insn : cfg.rpo_blocks[0].instructions) {
    if (absl::StrContains(insn, "(subreg:QI (reg:SI 5 a1) 0)")) {
      saw_wrapped_alu_subreg = true;
    }
    if (absl::StrContains(insn, "(reg:HI 3 v1)") &&
        !absl::StrContains(insn, "(subreg:HI (reg:SI 3 v1) 0)")) {
      saw_unwrapped_lhu_store = true;
    }
  }
  EXPECT_TRUE(saw_wrapped_alu_subreg) << cfg.FormatSummary();
  EXPECT_TRUE(saw_unwrapped_lhu_store) << cfg.FormatSummary();

  class O0FinalScanProfileProvider final : public gcc_harness::SubfunctionInverseProvider {
   public:
    explicit O0FinalScanProfileProvider(const CompilationProfile* profile) : profile_(profile) {}
    RtlControlFlowGraph InvertFinalScanInsnStream(absl::Span<const std::string> asm_lines_x,
                                                  const RtlSidebandState& sb) const override {
      return lifter::InvertFinalScanInsnLinesToCfg(asm_lines_x, sb, {}, {}, profile_);
    }

   private:
    const CompilationProfile* profile_;
  };
  O0FinalScanProfileProvider o0_provider(&o0_profile);
  gcc_harness::RightInverseVerifier o0_verifier(&ctx_, &hooks_, &o0_provider);
  const auto snap = hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kFinalScanInsn,
                                                      cfg, {}, 0, {"-O0", "-mips2", "-mcpu=r4000"});
  const auto res = o0_verifier.VerifySubfunctionBoundaryRightInverse(snap);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST_F(InvertFinalScanInsnTest, ReconstructsO0NoConflictBlockDiSubregsAndMatchesBoundary) {
  const std::vector<std::string> body_asm_lines = {
      "sw\t$4,16($fp)", "lw\t$5,16($fp)", "sra\t$4,$5,31",
      "lw\t$3,16($fp)", "move\t$2,$4",    "sd\t$2,8($fp)",
  };
  RtlSidebandState sideband;
  sideband.frame_size_bytes = 16;
  sideband.frame_pointer_needed = true;
  sideband.is_leaf_function = true;
  sideband.saved_gpr_regnos = {30};
  const CompilationProfile o0_profile{
      .optimize_level = 0,
      .c_flags = {"-O0", "-mips2", "-mcpu=r4000"},
  };
  const RtlControlFlowGraph cfg =
      InvertFinalScanInsnLinesToCfg(body_asm_lines, sideband, {}, {}, &o0_profile);
  ASSERT_EQ(cfg.rpo_blocks.size(), 1u);

  bool saw_clobber_di = false;
  bool saw_subreg_lo = false;
  bool saw_subreg_hi = false;
  for (const std::string& insn : cfg.rpo_blocks[0].instructions) {
    if (insn == "(clobber (reg:DI 2 v0))") {
      saw_clobber_di = true;
    }
    if (absl::StrContains(insn, "(set (subreg:SI (reg:DI 2 v0) 1) ")) {
      saw_subreg_lo = true;
    }
    if (absl::StrContains(insn, "(set (subreg:SI (reg:DI 2 v0) 0) ")) {
      saw_subreg_hi = true;
    }
  }
  EXPECT_TRUE(saw_clobber_di) << cfg.FormatSummary();
  EXPECT_TRUE(saw_subreg_lo) << cfg.FormatSummary();
  EXPECT_TRUE(saw_subreg_hi) << cfg.FormatSummary();

  class O0DiSubregProfileProvider final : public gcc_harness::SubfunctionInverseProvider {
   public:
    explicit O0DiSubregProfileProvider(const CompilationProfile* profile) : profile_(profile) {}
    RtlControlFlowGraph InvertFinalScanInsnStream(absl::Span<const std::string> asm_lines_x,
                                                  const RtlSidebandState& sb) const override {
      return lifter::InvertFinalScanInsnLinesToCfg(asm_lines_x, sb, {}, {}, profile_);
    }

   private:
    const CompilationProfile* profile_;
  };
  O0DiSubregProfileProvider o0_provider(&o0_profile);
  gcc_harness::RightInverseVerifier o0_verifier(&ctx_, &hooks_, &o0_provider);
  const auto snap = hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kFinalScanInsn,
                                                      cfg, {}, 0, {"-O0", "-mips2", "-mcpu=r4000"});
  const auto res = o0_verifier.VerifySubfunctionBoundaryRightInverse(snap);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST_F(InvertFinalScanInsnTest, MultiSwitchAndHoistedGlobalsBoundaryRightInverse) {
  constexpr const char* kMultiSwitchSrc = R"(
extern int g_arr_a[16];
extern int g_arr_b[16];
int step_fn(int);
int multi_switch_final_scan(int n, int x, int y) {
  int acc = 0;
  int i;
  for (i = 0; i < n; ++i) {
    x = step_fn(x + i);
    switch (x & 7) {
      case 0: acc += g_arr_a[0]; break;
      case 1: acc += g_arr_a[3]; break;
      case 2: acc -= g_arr_b[1]; break;
      case 3: acc ^= g_arr_b[5]; break;
      case 4: acc += 17; break;
      default: acc -= 3; break;
    }
    switch ((y + i) & 7) {
      case 0: g_arr_a[2] = acc; break;
      case 1: g_arr_b[4] = acc + 1; break;
      case 2: acc += g_arr_b[7]; break;
      case 3: acc -= g_arr_a[6]; break;
      case 4: acc ^= 99; break;
      default: break;
    }
  }
  return acc;
}
)";
  for (const std::vector<std::string>& flags :
       {std::vector<std::string>{"-O2", "-mips1", "-G", "0", "-Wa,-g"},
        std::vector<std::string>{"-O2", "-mips2", "-mcpu=r4000", "-G", "0", "-Wa,-g"}}) {
    const auto trace = hooks_.TraceForwardCompilation(kMultiSwitchSrc, "multi_switch_final_scan",
                                                      flags, "multi_switch_final_scan");
    ASSERT_GE(trace.stage0_input.jump_tables.size(), 2u);
    bool found_snapshot = false;
    for (const auto& snap : trace.subfunction_snapshots) {
      if (snap.subfunction_id != gcc_harness::SubfunctionId::kFinalScanInsn) {
        continue;
      }
      found_snapshot = true;
      const auto res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
      EXPECT_TRUE(res.matches) << res.diff_detail;
    }
    EXPECT_TRUE(found_snapshot);
  }
}

class CorruptedFinalScanInsnInverseProvider final : public gcc_harness::SubfunctionInverseProvider {
 public:
  std::string InvertFinalScanInsn(std::string_view /*asm_line_x*/) const override {
    return "(set (reg:SI 3 v1) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1)))";
  }

  RtlControlFlowGraph InvertFinalScanInsnStream(absl::Span<const std::string> /*asm_lines_x*/,
                                                const RtlSidebandState& sideband) const override {
    RtlControlFlowGraph corrupted;
    corrupted.pass = RtlPassKind::kDbr;
    corrupted.sideband = sideband;
    RtlBasicBlock blk;
    blk.id = 0;
    blk.instructions = {
        "(set (reg:SI 2 v0) (const_int 999))",
        "(parallel[ (return) (use (reg:SI 31 ra)) ] )",
    };
    blk.SyncRtlInsnsFromInstructions();
    corrupted.rpo_blocks = {blk};
    return corrupted;
  }
};

TEST_F(InvertFinalScanInsnTest, NegativeVerifierRejectsCorruptedInverseProvider) {
  CorruptedFinalScanInsnInverseProvider bad_provider;
  gcc_harness::RightInverseVerifier bad_verifier(&ctx_, &hooks_, &bad_provider);

  const auto good_insn = verifier_.VerifyFinalScanInsnRightInverse("addu\t$2,$4,$5");
  EXPECT_TRUE(good_insn.matches) << good_insn.diff_detail;
  const auto bad_insn = bad_verifier.VerifyFinalScanInsnRightInverse("addu\t$2,$4,$5");
  EXPECT_FALSE(bad_insn.matches);
  EXPECT_FALSE(bad_insn.diff_detail.empty());

  constexpr std::string_view kSrc = R"(
int add_pair_for_final_scan(int a, int b) {
  return a + b + 3;
}
)";
  const auto trace = hooks_.TraceForwardCompilation(kSrc, "add_pair_for_final_scan",
                                                    {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
                                                    "add_pair_for_final_scan");
  bool found_snapshot = false;
  for (const auto& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id != gcc_harness::SubfunctionId::kFinalScanInsn) {
      continue;
    }
    found_snapshot = true;
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(snap).matches);
    const auto bad_stream = bad_verifier.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_FALSE(bad_stream.matches);
    EXPECT_FALSE(bad_stream.diff_detail.empty());
  }
  EXPECT_TRUE(found_snapshot);
}

TEST_F(InvertFinalScanInsnTest,
       RecoversO0FinalScanAndMultiUseSubwordZeroExtendAndScalarCallReturn) {
  // 1. `-O0 -mips1` GP32 `DImode` zero store and signed division trap sequence
  //    reconstructed in Stage 0 (`reconstruct_o0_final_scan`).
  {
    constexpr std::string_view kO0Src = R"(
int clear_pair_and_divide(long long* dst, int num, int den) {
  *dst = 0LL;
  return num / den;
}
)";
    const auto trace = hooks_.TraceForwardCompilation(
        kO0Src, "clear_pair_and_divide", {"-O0", "-mips1", "-Wa,-g"}, "clear_pair_and_divide");
    bool found = false;
    for (const auto& snap : trace.subfunction_snapshots) {
      if (snap.subfunction_id == gcc_harness::SubfunctionId::kFinalScanInsn) {
        found = true;
        const auto res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
        EXPECT_TRUE(res.matches) << res.diff_detail;
      }
    }
    EXPECT_TRUE(found);
  }

  // 2. Multi-use unsigned byte load feeding `zero_extend:SI` and cross-branch
  //    `(subreg:SI (reg:QI ...) 0)` arithmetic (`-O2 -mips1 -funsigned-char -Wa,-O2`).
  {
    constexpr std::string_view kSubwordSrc = R"(
void fold_ascii_upper(unsigned char* s, int mark) {
  for (; *s != 0; ++s) {
    unsigned char c = *s;
    if (mark != 0) {
      continue;
    }
    if ((unsigned char)(c - 65u) < 26u) {
      *s = (unsigned char)(c + 32u);
    }
  }
}
)";
    const auto trace = hooks_.TraceForwardCompilation(
        kSubwordSrc, "fold_ascii_upper", {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
        "fold_ascii_upper");
    bool found = false;
    for (const auto& snap : trace.subfunction_snapshots) {
      if (snap.subfunction_id == gcc_harness::SubfunctionId::kFinalScanInsn) {
        found = true;
        const auto res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
        EXPECT_TRUE(res.matches) << res.diff_detail;
      }
    }
    EXPECT_TRUE(found);
  }

  // 3. Discarded scalar `CALL_INSN` return with an unrelated `$3` scratch write on
  //    an early exit must preserve `(set (reg:SI 2 v0) (call ...))` rather than `DImode`.
  {
    constexpr std::string_view kCallSrc = R"(
extern int side_effect_step(int x);
int guard_then_discard_call(int* p, int flag) {
  if (flag == 0) {
    int v = *p + 7;
    *p = v;
    return v ^ 3;
  }
  side_effect_step(flag);
  return 0;
}
)";
    const auto trace =
        hooks_.TraceForwardCompilation(kCallSrc, "guard_then_discard_call",
                                       {"-O2", "-mips2", "-Wa,-g"}, "guard_then_discard_call");
    bool found = false;
    for (const auto& snap : trace.subfunction_snapshots) {
      if (snap.subfunction_id == gcc_harness::SubfunctionId::kFinalScanInsn) {
        found = true;
        const auto res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
        EXPECT_TRUE(res.matches) << res.diff_detail;
        const CompilationProfile prof{snap.optimize_level, snap.c_flags, snap.gp_symbol_sizes};
        const RtlControlFlowGraph lifted = InvertFinalScanInsnLinesToCfg(
            snap.post_asm_lines, snap.post_state.sideband, /*jump_tables=*/{},
            /*constant_pool=*/{}, &prof);
        for (const RtlBasicBlock& blk : lifted.rpo_blocks) {
          for (const std::string& insn : blk.instructions) {
            if (absl::StrContains(insn, "(call ")) {
              EXPECT_FALSE(absl::StrContains(insn, "(reg:DI 2 v0)")) << insn;
            }
          }
        }
      }
    }
    EXPECT_TRUE(found);
  }
}

TEST_F(InvertFinalScanInsnTest, RecoversPrologueHoistedUnchangingPtrMemFlagEndToEndRightInverse) {
  // End-to-end `kFinalScanInsn` right-inverse integration check for a `const`
  // struct pointer function with a call (direct unit tests live in
  // `sched_stage0_attribution_test.cc`).
  constexpr std::string_view kConstSrc = R"(
struct Pair {
  const int a;
  const int b;
};
extern int ext_transform(int x);
int sum_const_pair_impl(const struct Pair* p) {
  int x = p->a;
  int y = p->b;
  return ext_transform(x) + y;
}
)";
  const auto trace = hooks_.TraceForwardCompilation(
      kConstSrc, "sum_const_pair_impl", {"-O2", "-mips2", "-Wa,-g"}, "sum_const_pair_impl");
  bool found = false;
  for (const auto& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == gcc_harness::SubfunctionId::kFinalScanInsn) {
      found = true;
      const auto res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
      EXPECT_TRUE(res.matches) << res.diff_detail;
    }
  }
  EXPECT_TRUE(found);
}

TEST_F(InvertFinalScanInsnTest,
       Gp32DiNotMovstrsiFirstScratchAndInterSrcReadExtendSubregRightInverse) {
  // 1. `!gp64` `DImode` `(not:DI ...)` folding (`one_cmpldi2`): two `nor` instructions on an
  //    even/odd GPR pair witnessed by `DImode` arithmetic fold into `(not:DI (reg:DI ...))`.
  {
    const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-Wa,-g"}};
    RtlSidebandState sideband;
    sideband.is_leaf_function = true;
    const std::vector<std::string> asm_lines = {
        "nor\t$8,$0,$4",  "nor\t$9,$0,$5",   "addu\t$3,$9,$7", "sltu\t$10,$3,$7",
        "addu\t$2,$8,$6", "addu\t$2,$2,$10", "j\t$31",
    };
    const RtlControlFlowGraph lifted =
        InvertFinalScanInsnLinesToCfg(asm_lines, sideband, {}, {}, &prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    bool saw_not_di = false;
    for (const std::string& insn : lifted.rpo_blocks[0].instructions) {
      if (absl::StrContains(insn, "(not:DI (reg:DI 4 a0))")) {
        saw_not_di = true;
      }
    }
    EXPECT_TRUE(saw_not_di) << lifted.FormatSummary();
    const auto snap = hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kFinalScanInsn,
                                                        lifted, {}, 2, prof.c_flags);
    const auto res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 2. First-insn `movstrsi` scratch recovery when `src_base` (`$5 a1`) dies on `movstrsi`.
  {
    const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-Wa,-g"}};
    RtlSidebandState sideband;
    sideband.is_leaf_function = true;
    const std::vector<std::string> asm_lines = {
        "lw\t$6,0($5)",  "lw\t$7,4($5)",  "lw\t$8,8($5)",  "lw\t$2,12($5)", "sw\t$6,0($4)",
        "sw\t$7,4($4)",  "sw\t$8,8($4)",  "sw\t$2,12($4)", "lw\t$6,16($5)", "lw\t$7,20($5)",
        "sw\t$6,16($4)", "sw\t$7,20($4)", "j\t$31",
    };
    const RtlControlFlowGraph lifted =
        InvertFinalScanInsnLinesToCfg(asm_lines, sideband, {}, {}, &prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    bool saw_blk_copy = false;
    for (const std::string& insn : lifted.rpo_blocks[0].instructions) {
      if (absl::StrContains(insn, "(mem:BLK ")) {
        saw_blk_copy = true;
      }
    }
    EXPECT_TRUE(saw_blk_copy) << lifted.FormatSummary();
    const auto snap = hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kFinalScanInsn,
                                                        lifted, {}, 2, prof.c_flags);
    const auto res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 3. `RestoreNoConflictExtendClobbersInBlock` `inter_src_read` `(subreg:SI (reg:DI dh) 0/1)` and
  //    `DImode` consumer `REG_DEAD` note when `src_reg` (`$4 a0`) is read between the two halves of
  //    a sign-extension into `(reg:DI 6 a2)` before an in-place `adddi3` on `(reg:DI 6 a2)`.
  {
    const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-Wa,-g"}};
    RtlSidebandState sideband;
    sideband.is_leaf_function = true;
    const std::vector<std::string> asm_lines = {
        "move\t$7,$4",    "addu\t$8,$4,1",  "sra\t$6,$4,31",  "addu\t$7,$7,$3",
        "sltu\t$9,$7,$3", "addu\t$6,$6,$2", "addu\t$6,$6,$9", "xor\t$7,$7,$8",
        "move\t$2,$6",    "move\t$3,$7",    "j\t$31",
    };
    const RtlControlFlowGraph lifted =
        InvertFinalScanInsnLinesToCfg(asm_lines, sideband, {}, {}, &prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    bool saw_subreg_hi = false;
    bool saw_subreg_lo = false;
    bool saw_consumer_dead = false;
    for (const std::string& insn : lifted.rpo_blocks[0].instructions) {
      if (absl::StrContains(insn, "(set (subreg:SI (reg:DI 6 a2) 0)")) {
        saw_subreg_hi = true;
      }
      if (absl::StrContains(insn, "(set (subreg:SI (reg:DI 6 a2) 1)")) {
        saw_subreg_lo = true;
      }
      if (absl::StrContains(insn, "(plus:DI (reg:DI 6 a2)") &&
          absl::StrContains(insn, "REG_DEAD (reg:DI 6 a2)")) {
        saw_consumer_dead = true;
      }
    }
    EXPECT_TRUE(saw_subreg_hi) << lifted.FormatSummary();
    EXPECT_TRUE(saw_subreg_lo) << lifted.FormatSummary();
    EXPECT_TRUE(saw_consumer_dead) << lifted.FormatSummary();

    const auto snap = hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kFinalScanInsn,
                                                        lifted, {}, 2, prof.c_flags);
    const auto res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertFinalScanInsnTest, RestoreAlterSubregAndNarrowDeadSubwordConstLoads) {
  // 1. `final.c:1928-1946, 2095-2107` (`alter_subreg`): narrow `QI`/`HI` stores
  //    fed by `SImode` ALU and an `SImode`-read incoming ABI argument reconstruct
  //    `(subreg:QI/HI (reg:SI ...) 0)` while `MEM` base addresses stay unwrapped.
  {
    const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-Wa,-g"}};
    RtlSidebandState sideband;
    sideband.is_leaf_function = true;
    const std::vector<std::string> asm_lines = {
        "addu\t$2,$4,1", "sb\t$2,0($5)", "sh\t$4,2($5)", "move\t$2,$4", "j\t$31",
    };
    const RtlControlFlowGraph lifted =
        InvertFinalScanInsnLinesToCfg(asm_lines, sideband, {}, {}, &prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    bool saw_qi_subreg = false;
    bool saw_hi_arg_subreg = false;
    for (const std::string& insn : lifted.rpo_blocks[0].instructions) {
      if (absl::StrContains(insn, "(subreg:QI (reg:SI 2 v0) 0)")) {
        saw_qi_subreg = true;
      }
      if (absl::StrContains(insn, "(subreg:HI (reg:SI 4 a0) 0)")) {
        saw_hi_arg_subreg = true;
      }
      EXPECT_FALSE(absl::StrContains(insn, "(subreg:QI (reg:SI 5 a1)")) << insn;
    }
    EXPECT_TRUE(saw_qi_subreg) << lifted.FormatSummary();
    EXPECT_TRUE(saw_hi_arg_subreg) << lifted.FormatSummary();
    const auto snap = hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kFinalScanInsn,
                                                        lifted, {}, 2, prof.c_flags);
    const auto res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 2. `mips.md:3364, 3416` (`movhi_internal2`/`movqi_internal2`) + `mips.c:1078`:
  //    block-local dead constant loads (`li $2, 255`, `ori $3, $0, 65535`) consumed
  //    exclusively in `QI`/`HI` narrow to `QI`/`HI`, whereas `li $6, 255` consumed
  //    in `SI` stays `SImode`.
  {
    const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-Wa,-g"}};
    RtlSidebandState sideband;
    sideband.is_leaf_function = true;
    const std::vector<std::string> asm_lines = {
        "li\t$2,255", "sb\t$2,0($4)", "ori\t$3,$0,65535", "sh\t$3,2($4)",
        "li\t$6,255", "sw\t$6,4($4)", "j\t$31",
    };
    const RtlControlFlowGraph lifted =
        InvertFinalScanInsnLinesToCfg(asm_lines, sideband, {}, {}, &prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    bool saw_qi_const = false;
    bool saw_hi_const = false;
    bool saw_si_const = false;
    for (const std::string& insn : lifted.rpo_blocks[0].instructions) {
      if (absl::StrContains(insn, "(set (reg:QI 2 v0) (const_int 255))")) {
        saw_qi_const = true;
      }
      if (absl::StrContains(insn, "(set (reg:HI 3 v1) (const_int 65535))")) {
        saw_hi_const = true;
      }
      if (absl::StrContains(insn, "(set (reg:SI 6 a2) (const_int 255))")) {
        saw_si_const = true;
      }
    }
    EXPECT_TRUE(saw_qi_const) << lifted.FormatSummary();
    EXPECT_TRUE(saw_hi_const) << lifted.FormatSummary();
    EXPECT_TRUE(saw_si_const) << lifted.FormatSummary();
    const auto snap = hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kFinalScanInsn,
                                                        lifted, {}, 2, prof.c_flags);
    const auto res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 3. Negative contrasts: an entry ABI arg read solely in `QImode` (`sb $5, 0($4)`)
  //    with no `SImode` read must NOT be wrapped in `(subreg:QI (reg:SI ...) 0)`,
  //    and `-O0` `lhu`/`sh` stays unwrapped for `ReconstructO0FinalScanDeletions`.
  {
    const CompilationProfile prof_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-Wa,-g"}};
    RtlSidebandState sideband;
    sideband.is_leaf_function = true;
    const std::vector<std::string> asm_lines = {
        "sb\t$5,0($4)",
        "j\t$31",
    };
    const RtlControlFlowGraph lifted_o2 =
        InvertFinalScanInsnLinesToCfg(asm_lines, sideband, {}, {}, &prof_o2);
    ASSERT_EQ(lifted_o2.rpo_blocks.size(), 1u);
    for (const std::string& insn : lifted_o2.rpo_blocks[0].instructions) {
      EXPECT_FALSE(absl::StrContains(insn, "(subreg:QI ")) << lifted_o2.FormatSummary();
    }
    const auto snap_o2 = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kFinalScanInsn, lifted_o2, {}, 2, prof_o2.c_flags);
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(snap_o2).matches);

    const CompilationProfile prof_o0{.optimize_level = 0, .c_flags = {"-O0", "-mips2", "-Wa,-g"}};
    const std::vector<std::string> o0_lines = {
        "lhu\t$2,0($4)",
        "sh\t$2,2($4)",
        "j\t$31",
    };
    const RtlControlFlowGraph lifted_o0 =
        InvertFinalScanInsnLinesToCfg(o0_lines, sideband, {}, {}, &prof_o0);
    ASSERT_EQ(lifted_o0.rpo_blocks.size(), 1u);
    for (const std::string& insn : lifted_o0.rpo_blocks[0].instructions) {
      EXPECT_FALSE(absl::StrContains(insn, "(subreg:HI ")) << lifted_o0.FormatSummary();
    }
    const auto snap_o0 = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kFinalScanInsn, lifted_o0, {}, 0, prof_o0.c_flags);
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(snap_o0).matches);
  }

  // 4. Outgoing call-argument `$a0..$a3` constant load followed by a `jal`
  //    must NOT be narrowed to `QI`/`HI` before `ReconstructMissingCallFusage`
  //    runs, whereas non-argument `$v0` followed by `sb` + `jal` narrows cleanly.
  {
    const CompilationProfile prof_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-Wa,-g"}};
    RtlSidebandState sideband;
    sideband.is_leaf_function = false;
    sideband.frame_size_bytes = 24;
    sideband.outgoing_args_size = 16;
    sideband.saved_gpr_regnos = {31};
    const std::vector<std::string> asm_lines = {
        "li\t$2,7", "sb\t$2,0($5)", "li\t$4,1", "sb\t$4,1($5)", "jal\tcallee",
    };
    const RtlControlFlowGraph lifted =
        InvertFinalScanInsnLinesToCfg(asm_lines, sideband, {}, {}, &prof_o2);
    ASSERT_FALSE(lifted.rpo_blocks.empty());
    bool saw_qi_v0 = false;
    bool saw_si_a0 = false;
    for (const std::string& insn : lifted.rpo_blocks[0].instructions) {
      if (absl::StrContains(insn, "(set (reg:QI 2 v0) (const_int 7))")) {
        saw_qi_v0 = true;
      }
      if (absl::StrContains(insn, "(set (reg:SI 4 a0) (const_int 1))")) {
        saw_si_a0 = true;
      }
      EXPECT_FALSE(absl::StrContains(insn, "(set (reg:QI 4 a0) (const_int 1))"))
          << lifted.FormatSummary();
    }
    EXPECT_TRUE(saw_qi_v0) << lifted.FormatSummary();
    EXPECT_TRUE(saw_si_a0) << lifted.FormatSummary();
  }
}

TEST_F(InvertFinalScanInsnTest, FoldFinalScanDiConstDoubleFromGasExpandedLuiOri) {
  // Mirrors `config/mips/mips.c:1368-1402` (`mips_move_2words`, `!TARGET_64BIT`):
  // KMC GAS expands `li $2, 0x00ff00ff; li $3, 0x55aa55aa` into 4 instructions
  // (`lui; ori; lui; ori`). When `$2` is witnessed as a `DImode` pair, Stage 0
  // must fold all 4 instructions into `(set (reg:DI 2 v0) (const_double ...))`;
  // when `$2`/`$3` are only used in `SImode`, the 4 instructions stay uncollapsed.
  const CompilationProfile prof_o2{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  RtlSidebandState sideband;
  sideband.is_leaf_function = true;
  sideband.frame_size_bytes = 0;

  // Positive: `lw $2,16($sp); lw $3,20($sp); and $4,$4,$2; and $5,$5,$3`
  // witnesses `$2` as a `DI` even pair, followed by 4-insn `lui/ori` constant
  // load into `($2, $3)` and `xor:DI` return.
  {
    const std::vector<std::string> asm_lines = {
        "lw\t$2,16($sp)", "lw\t$3,20($sp)",    "and\t$4,$4,$2",  "and\t$5,$5,$3",
        "lui\t$2,0x00ff", "ori\t$2,$2,0x00ff", "lui\t$3,0x55aa", "ori\t$3,$3,0x55aa",
        "xor\t$2,$4,$2",  "xor\t$3,$5,$3",     "jr\t$31",        "nop",
    };
    const RtlControlFlowGraph lifted =
        InvertFinalScanInsnLinesToCfg(asm_lines, sideband, {}, {}, &prof_o2);
    ASSERT_FALSE(lifted.rpo_blocks.empty());
    bool saw_di_const_double = false;
    for (const std::string& insn : lifted.rpo_blocks[0].instructions) {
      if (absl::StrContains(insn, "(set (reg:DI 2 v0) (const_double") &&
          absl::StrContains(insn, "1437226410 16711935")) {
        saw_di_const_double = true;
      }
    }
    EXPECT_TRUE(saw_di_const_double) << lifted.FormatSummary();
  }

  // Negative: without any `DI` witness on `$2`/`$3`, a 4-insn `lui/ori` sequence
  // consumed by an `SImode` add must NOT fold into `(reg:DI 2 v0)`.
  {
    const std::vector<std::string> asm_lines = {
        "lui\t$2,0x00ff",
        "ori\t$2,$2,0x00ff",
        "lui\t$3,0x55aa",
        "ori\t$3,$3,0x55aa",
        "addu\t$2,$2,$3",
        "jr\t$31",
        "nop",
    };
    const RtlControlFlowGraph lifted =
        InvertFinalScanInsnLinesToCfg(asm_lines, sideband, {}, {}, &prof_o2);
    ASSERT_FALSE(lifted.rpo_blocks.empty());
    for (const std::string& insn : lifted.rpo_blocks[0].instructions) {
      EXPECT_FALSE(absl::StrContains(insn, "(set (reg:DI 2 v0)")) << lifted.FormatSummary();
    }
  }
}

TEST_F(InvertFinalScanInsnTest, RestoreNoConflictExtendClobbersDstOverlapsSrcWithPriorRead) {
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-Wa,-g"}};
  // Positive (`optabs.c:2485-2525`, `final.c:1928-1946, 2095-2107`, `sched.c:2779-3018`):
  // when `matched_dh` (`4 a0`) overlaps `src_reg` (`4 a0`) and an earlier insn reads
  // `src_reg`, `RestoreNoConflictExtendClobbersInBlock` wraps both subwords in
  // `(subreg:SI (reg:DI 4 a0) 1/0)`, attaches `REG_NO_CONFLICT (reg:SI 4 a0)`, and
  // prepends `REG_DEAD (reg:SI 4 a0)` ahead of `REG_NO_CONFLICT` on `last_ext`.
  {
    RtlSidebandState sideband;
    sideband.is_leaf_function = true;
    const std::vector<std::string> asm_lines = {
        "addu\t$9,$4,1",  "move\t$5,$4",    "sra\t$4,$4,31",  "addu\t$5,$5,$3",
        "sltu\t$8,$5,$3", "addu\t$4,$4,$2", "addu\t$4,$4,$8", "xor\t$5,$5,$9",
        "move\t$2,$4",    "move\t$3,$5",    "j\t$31",
    };
    const RtlControlFlowGraph lifted =
        InvertFinalScanInsnLinesToCfg(asm_lines, sideband, {}, {}, &prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    bool saw_clobber = false;
    bool saw_subreg_lo = false;
    bool saw_subreg_hi_with_dead_first = false;
    for (const std::string& insn : lifted.rpo_blocks[0].instructions) {
      if (absl::StrContains(insn, "(clobber (reg:DI 4 a0))") &&
          absl::StrContains(insn, "REG_LIBCALL")) {
        saw_clobber = true;
      }
      if (absl::StrContains(insn, "(set (subreg:SI (reg:DI 4 a0) 1)") &&
          absl::StrContains(insn, "REG_NO_CONFLICT (reg:SI 4 a0)")) {
        saw_subreg_lo = true;
      }
      if (absl::StrContains(insn, "(set (subreg:SI (reg:DI 4 a0) 0)")) {
        const size_t dead_pos = insn.find("REG_DEAD (reg:SI 4 a0)");
        const size_t nc_pos = insn.find("REG_NO_CONFLICT (reg:SI 4 a0)");
        if (dead_pos != std::string::npos && nc_pos != std::string::npos && dead_pos < nc_pos) {
          saw_subreg_hi_with_dead_first = true;
        }
      }
    }
    EXPECT_TRUE(saw_clobber) << lifted.FormatSummary();
    EXPECT_TRUE(saw_subreg_lo) << lifted.FormatSummary();
    EXPECT_TRUE(saw_subreg_hi_with_dead_first) << lifted.FormatSummary();
    const auto snap = hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kFinalScanInsn,
                                                        lifted, {}, 2, prof.c_flags);
    const auto res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative contrast: without a prior read of `src_reg` (`4 a0`) before the
  // overlapping sign-extension, subwords remain plain hard-register sets without
  // `REG_NO_CONFLICT` wrapping.
  {
    RtlSidebandState sideband;
    sideband.is_leaf_function = true;
    const std::vector<std::string> asm_lines = {
        "move\t$5,$4", "sra\t$4,$4,31", "sw\t$4,0($6)", "sw\t$5,4($6)", "j\t$31",
    };
    const RtlControlFlowGraph lifted =
        InvertFinalScanInsnLinesToCfg(asm_lines, sideband, {}, {}, &prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    for (const std::string& insn : lifted.rpo_blocks[0].instructions) {
      EXPECT_FALSE(absl::StrContains(insn, "(subreg:SI (reg:DI 4 a0)")) << lifted.FormatSummary();
    }
  }
}

TEST_F(InvertFinalScanInsnTest, NarrowsCrossBlockAndDelaySlotSubwordConstLoadsPositiveAndNegative) {
  const CompilationProfile prof{2, {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"}, {}};
  hooks_.ApplyCompilationProfile(prof);

  // 1. Positive (`config/mips/mips.md:3364, 3416`, `config/mips/mips.c:1078`):
  //    a cross-block `li $2, 193` (in a jump delay slot) and a fallthrough
  //    `li $2, 197` feeding a shared successor `sb $2, 0($4)` both narrow from
  //    `(reg:SI 2 v0)` to `(reg:QI 2 v0)`.
  {
    RtlSidebandState sideband;
    sideband.is_leaf_function = true;
    const std::vector<std::string> asm_lines = {
        "beq\t$5,$0,$L2", ".set\tnoreorder", "j\t$L3", "li\t$2,193",   ".set\treorder",
        "$L2:",           "li\t$2,197",      "$L3:",   "sb\t$2,0($4)", "j\t$31",
    };
    const RtlControlFlowGraph lifted =
        InvertFinalScanInsnLinesToCfg(asm_lines, sideband, {}, {}, &prof);
    const std::string summary = lifted.FormatSummary();
    EXPECT_TRUE(absl::StrContains(summary, "(set (reg:QI 2 v0) (const_int 193))")) << summary;
    EXPECT_TRUE(absl::StrContains(summary, "(set (reg:QI 2 v0) (const_int 197))")) << summary;
    const auto snap = hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kFinalScanInsn,
                                                        lifted, {}, 2, prof.c_flags);
    const auto res = verifier_.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // 2. Negative contrast: when a reachable successor reads `$2` in `SImode`
  //    (`sw $2, 0($4)`), neither the delay-slot nor fallthrough `li $2, C` is
  //    narrowed to `QImode`.
  {
    RtlSidebandState sideband;
    sideband.is_leaf_function = true;
    const std::vector<std::string> asm_lines = {
        "beq\t$5,$0,$L2", ".set\tnoreorder", "j\t$L3", "li\t$2,193",   ".set\treorder",
        "$L2:",           "li\t$2,197",      "$L3:",   "sw\t$2,0($4)", "j\t$31",
    };
    const RtlControlFlowGraph lifted =
        InvertFinalScanInsnLinesToCfg(asm_lines, sideband, {}, {}, &prof);
    const std::string summary = lifted.FormatSummary();
    EXPECT_TRUE(absl::StrContains(summary, "(set (reg:SI 2 v0) (const_int 193))")) << summary;
    EXPECT_TRUE(absl::StrContains(summary, "(set (reg:SI 2 v0) (const_int 197))")) << summary;
  }

  // 3. Positive (`reorg.c:1953-2141, 3349` `redundant_insn` witness): when a
  //    target-stolen `in_struct` delay slot `(set (reg:SI 2) (const_int 2))`
  //    sits on `beq $4, $2, $L3` whose prior fallthrough delay slot already
  //    executed an identical `li $2, 2`, `reorg` could only retain the slot
  //    when the stolen insn had subword mode (`QImode`, feeding `sb $2, ...`).
  {
    RtlSidebandState sideband;
    sideband.is_leaf_function = true;
    const std::vector<std::string> asm_lines = {
        "li\t$2,1",      ".set\tnoreorder", "beq\t$4,$2,$L2", "li\t$2,2",
        ".set\treorder", ".set\tnoreorder", "beq\t$4,$2,$L3", "li\t$2,2",
        ".set\treorder", "j\t$31",          "$L2:",           "j\t$31",
        "$L3:",          "sb\t$2,0($5)",    "j\t$31",
    };
    const RtlControlFlowGraph lifted =
        InvertFinalScanInsnLinesToCfg(asm_lines, sideband, {}, {}, &prof);
    const std::string summary = lifted.FormatSummary();
    EXPECT_TRUE(absl::StrContains(summary, "(insn/s (set (reg:QI 2 v0) (const_int 2))")) << summary;
  }

  // 4. Negative contrast: when the preceding `li $2, 3` has a different
  //    constant than the target-stolen `in_struct` `li $2, 2` on
  //    `beq $4, $2, $L3`, `redundant_insn` does not force narrowing, so the
  //    branch-read `in_struct` guard preserves `SImode`.
  {
    RtlSidebandState sideband;
    sideband.is_leaf_function = true;
    const std::vector<std::string> asm_lines = {
        "li\t$2,1",      ".set\tnoreorder", "beq\t$4,$2,$L2", "li\t$2,3",
        ".set\treorder", ".set\tnoreorder", "beq\t$4,$2,$L3", "li\t$2,2",
        ".set\treorder", "j\t$31",          "$L2:",           "j\t$31",
        "$L3:",          "sb\t$2,0($5)",    "j\t$31",
    };
    const RtlControlFlowGraph lifted =
        InvertFinalScanInsnLinesToCfg(asm_lines, sideband, {}, {}, &prof);
    const std::string summary = lifted.FormatSummary();
    EXPECT_TRUE(absl::StrContains(summary, "(insn/s (set (reg:SI 2 v0) (const_int 2))")) << summary;
  }
}

TEST_F(InvertFinalScanInsnTest, VariadicPrologueArgHomeStoresNotFoldedIntoDf) {
  CompilationProfile prof;
  prof.optimize_level = 2;
  prof.c_flags = {"-O2", "-mcpu=r4000"};
  RtlSidebandState sideband;
  sideband.frame_size_bytes = 32;

  // Negative: pre-`$sp`-decrement variadic `$a2/$a3` home stores at `8($sp)` /
  // `12($sp)` (`mips.c:4998-5020`) must remain separate `SImode` stores.
  // Positive: post-`$sp`-decrement paired stores at `16($sp)` / `20($sp)` fold
  // into a single `mem:DF` store.
  const std::vector<std::string> lines = {
      "sw\t$6,8($sp)",  "sw\t$7,12($sp)", "subu\t$sp,$sp,32",
      "sw\t$4,16($sp)", "sw\t$5,20($sp)", "l.d\t$f0,16($sp)",
  };
  const RtlControlFlowGraph lifted = InvertFinalScanInsnLinesToCfg(lines, sideband, {}, {}, &prof);
  ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
  bool saw_a2_si = false;
  bool saw_a3_si = false;
  bool saw_post_sp_di_or_df = false;
  for (const std::string& insn : lifted.rpo_blocks[0].instructions) {
    if (absl::StrContains(insn,
                          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:SI 6 a2))")) {
      saw_a2_si = true;
    }
    if (absl::StrContains(insn,
                          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (reg:SI 7 a3))")) {
      saw_a3_si = true;
    }
    if (absl::StrContains(insn, "(mem:DI (plus:SI (reg:SI 29 sp) (const_int 16)))") ||
        absl::StrContains(insn, "(mem:DF (plus:SI (reg:SI 29 sp) (const_int 16)))")) {
      saw_post_sp_di_or_df = true;
    }
  }
  EXPECT_TRUE(saw_a2_si) << lifted.FormatSummary();
  EXPECT_TRUE(saw_a3_si) << lifted.FormatSummary();
  EXPECT_TRUE(saw_post_sp_di_or_df) << lifted.FormatSummary();
}

TEST_F(InvertFinalScanInsnTest, RestoreNoConflictExtendClobbersZeroExtendHoistAndMuldi3Subregs) {
  // Positive + negative for Fix 42D (`is_zero_extend_hi_after_lo` subreg wrap
  // + load-stall clobber placement), Fix 42H-2 (callee-saved clobber hoisted
  // across call into unfilled `const_double -> FP arith` stall), and Fix 42H-3
  // (`muldi3` 3-multiply `SUBREG` operand restoration).
  auto make_zext_cfg = [](bool include_load_before_alu) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    RtlBasicBlock blk;
    blk.id = 0;
    if (include_load_before_alu) {
      blk.instructions.push_back("(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))");
      blk.instructions.push_back("(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (const_int 7)))");
    } else {
      blk.instructions.push_back("(set (reg:SI 8 t0) (xor:SI (reg:SI 4 a0) (const_int 7)))");
    }
    blk.instructions.push_back("(set (reg:SI 11 t3) (reg:SI 8 t0))");
    blk.instructions.push_back("(set (reg:SI 10 t2) (const_int 0))");
    blk.instructions.push_back(
        "(parallel[ (set (reg:DI 2 v0) (plus:DI (reg:DI 6 a2) (reg:DI 10 t2))) (clobber (reg:SI 4 "
        "a0)) ] )");
    blk.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(blk));
    return cfg;
  };
  // Positive 42D: load-stalled ALU producer places clobber before ALU and wraps subregs.
  {
    RtlControlFlowGraph cfg = make_zext_cfg(/*include_load_before_alu=*/true);
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true);
    ASSERT_GE(cfg.rpo_blocks[0].instructions.size(), 6u);
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[1], "(clobber (reg:DI 10 t2))"))
        << cfg.FormatSummary();
    EXPECT_TRUE(
        absl::StrContains(cfg.rpo_blocks[0].instructions[3], "(subreg:SI (reg:DI 10 t2) 1)"))
        << cfg.FormatSummary();
    EXPECT_TRUE(
        absl::StrContains(cfg.rpo_blocks[0].instructions[4], "(subreg:SI (reg:DI 10 t2) 0)"))
        << cfg.FormatSummary();
  }
  // Negative 42D: without a preceding load stall, clobber stays immediately before `lo`;
  // and when `dh == src_reg` (destination tied to source), subregs are NOT wrapped without
  // `REG_NO_CONFLICT`.
  {
    RtlControlFlowGraph cfg = make_zext_cfg(/*include_load_before_alu=*/false);
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true);
    ASSERT_GE(cfg.rpo_blocks[0].instructions.size(), 5u);
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[1], "(clobber (reg:DI 10 t2))"))
        << cfg.FormatSummary();
  }
  {
    // Positive (`local-alloc.c:1317-1352`): prior in-block `SImode` def of `t0`
    // feeding an overlapping block-local `zero_extendsidi2` wraps both subregs
    // with `REG_NO_CONFLICT (reg:SI 8 t0)`.
    RtlControlFlowGraph pos_overlap;
    pos_overlap.pass = RtlPassKind::kJump2;
    RtlBasicBlock pos_blk;
    pos_blk.id = 0;
    pos_blk.instructions = {
        "(set (reg:SI 8 t0) (reg:SI 5 a1))",
        "(set (reg:SI 9 t1) (reg:SI 8 t0))",
        "(set (reg:SI 8 t0) (const_int 0))",
        "(parallel[ (set (reg:DI 2 v0) (plus:DI (reg:DI 6 a2) (reg:DI 8 t0))) (clobber (reg:SI 4 "
        "a0)) ] )",
    };
    pos_blk.SyncRtlInsnsFromInstructions();
    pos_overlap.rpo_blocks.push_back(std::move(pos_blk));
    RestoreNoConflictExtendClobbers(&pos_overlap, /*gp64=*/false, /*fp64=*/false,
                                    /*runs_sched2=*/true);
    ASSERT_GE(pos_overlap.rpo_blocks[0].instructions.size(), 5u);
    EXPECT_TRUE(absl::StrContains(pos_overlap.rpo_blocks[0].instructions[2], "subreg:SI"))
        << pos_overlap.FormatSummary();
    EXPECT_TRUE(
        absl::StrContains(pos_overlap.rpo_blocks[0].instructions[2], "REG_NO_CONFLICT (reg:SI 8"))
        << pos_overlap.FormatSummary();

    // Negative: live-in `t0` (no prior in-block def) has no `REG_NO_CONFLICT`,
    // so overlapping `dh == src_reg` leaves both words unwrapped.
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    RtlBasicBlock blk;
    blk.id = 0;
    blk.instructions = {
        "(set (reg:SI 9 t1) (reg:SI 8 t0))",
        "(set (reg:SI 8 t0) (const_int 0))",
        "(parallel[ (set (reg:DI 2 v0) (plus:DI (reg:DI 6 a2) (reg:DI 8 t0))) (clobber (reg:SI 4 "
        "a0)) ] )",
    };
    blk.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(blk));
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true);
    ASSERT_GE(cfg.rpo_blocks[0].instructions.size(), 4u);
    EXPECT_FALSE(absl::StrContains(cfg.rpo_blocks[0].instructions[1], "subreg:SI"))
        << cfg.FormatSummary();
    EXPECT_FALSE(absl::StrContains(cfg.rpo_blocks[0].instructions[2], "subreg:SI"))
        << cfg.FormatSummary();
  }

  // Positive + negative 42H-2: callee-saved `s2/s3` clobber hoists across call
  // into unfilled `const_double -> FP arith` stall; caller-saved `t2/t3` does NOT.
  auto make_cross_call_clobber_cfg = [](int dh, int dl) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    RtlBasicBlock blk;
    blk.id = 0;
    blk.instructions = {
        "(set (reg:SI 4 a0) (reg:SI 22 s6))",
        "(set (reg:SF 52 $f20) (const_double:SF (cc0) 0 1071644672))",
        "(set (reg:SF 52 $f20) (mult:SF (reg:SF 54 $f22) (reg:SF 52 $f20)))",
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int "
        "16))) (clobber (reg:SI 31 ra)) ] )",
        absl::StrCat("(set (reg:SI ", dl, " ", (dl == 19 ? "s3" : "t3"), ") (reg:SI 2 v0))"),
        absl::StrCat("(set (reg:SI ", dh, " ", (dh == 18 ? "s2" : "t2"),
                     ") (ashiftrt:SI (reg:SI 2 v0) (const_int 31)))"),
        absl::StrCat("(set (reg/i:DI 2 v0) (xor:DI (reg:DI 2 v0) (reg:DI ", dh, " ",
                     (dh == 18 ? "s2" : "t2"), ")))"),
    };
    blk.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(blk));
    return cfg;
  };
  {
    RtlControlFlowGraph cfg = make_cross_call_clobber_cfg(18, 19);
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true);
    ASSERT_GE(cfg.rpo_blocks[0].instructions.size(), 8u);
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[2], "(clobber (reg:DI 18 s2))"))
        << cfg.FormatSummary();
  }
  {
    RtlControlFlowGraph cfg = make_cross_call_clobber_cfg(10, 11);
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true);
    ASSERT_GE(cfg.rpo_blocks[0].instructions.size(), 8u);
    EXPECT_FALSE(absl::StrContains(cfg.rpo_blocks[0].instructions[2], "(clobber (reg:DI 10 t2))"))
        << cfg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[4], "(clobber (reg:DI 10 t2))"))
        << cfg.FormatSummary();
  }

  // Positive + negative 42H-3: 32-bit `muldi3` 3-multiply sequence restores
  // `(subreg:SI (reg:DI b_hi) 0/1)` when `b_hi` (`v0`) is clobbered inside the
  // `last_mul -> mflo` window under `runs_sched2`, and skips when `b_hi` is
  // only clobbered after `mflo` or under `!runs_sched2`.
  auto make_muldi3_cfg = [](bool clobber_before_mflo) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kJump2;
    RtlBasicBlock blk;
    blk.id = 0;
    blk.instructions = {
        "(parallel[ (set (reg:DI 64 hi) (mult:DI (zero_extend:DI (reg:SI 23 s7)) (zero_extend:DI "
        "(reg:SI 3 v1)))) (clobber (reg:SI 66 accum)) ] )",
        "(set (reg:DI 18 s2) (reg:DI 64 hi))",
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 23 s7) (reg:SI 2 v0))) (clobber (reg:SI "
        "64 hi)) (clobber (reg:SI 66 accum)) ] )",
        "(set (reg:SI 9 t1) (reg:SI 65 lo))",
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 3 v1) (reg:SI 22 s6))) (clobber (reg:SI "
        "64 hi)) (clobber (reg:SI 66 accum)) ] )",
    };
    const std::string clobber_v0 =
        "(parallel[ (set (reg:DI 6 a2) (plus:DI (reg:DI 6 a2) (const_int 7))) (clobber (reg:SI "
        "2 v0)) ] )";
    const std::string mflo = "(set (reg:SI 8 t0) (reg:SI 65 lo))";
    if (clobber_before_mflo) {
      blk.instructions.push_back(clobber_v0);
      blk.instructions.push_back(mflo);
    } else {
      blk.instructions.push_back(mflo);
      blk.instructions.push_back(clobber_v0);
    }
    blk.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks.push_back(std::move(blk));
    return cfg;
  };
  {
    RtlControlFlowGraph cfg = make_muldi3_cfg(/*clobber_before_mflo=*/true);
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true);
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[0], "(subreg:SI (reg:DI 2 v0) 1)"))
        << cfg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[4], "(subreg:SI (reg:DI 2 v0) 1)"))
        << cfg.FormatSummary();
    EXPECT_FALSE(absl::StrContains(cfg.rpo_blocks[0].instructions[4], "(subreg:SI (reg:DI 22 s6)"))
        << cfg.FormatSummary();
  }
  {
    RtlControlFlowGraph cfg = make_muldi3_cfg(/*clobber_before_mflo=*/false);
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true);
    EXPECT_FALSE(absl::StrContains(cfg.rpo_blocks[0].instructions[4], "subreg:SI"))
        << cfg.FormatSummary();
  }
  {
    RtlControlFlowGraph cfg = make_muldi3_cfg(/*clobber_before_mflo=*/true);
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/false);
    EXPECT_FALSE(absl::StrContains(cfg.rpo_blocks[0].instructions[4], "subreg:SI"))
        << cfg.FormatSummary();
  }
}

TEST_F(InvertFinalScanInsnTest, Adddi3ScratchFoldsBeforeCallUnlessReadByNonCall) {
  CompilationProfile prof;
  prof.optimize_level = 2;
  prof.c_flags = {"-O2", "-mcpu=r4000"};
  RtlSidebandState sideband;
  sideband.frame_size_bytes = 32;
  sideband.saved_gpr_regnos = {31};

  // Positive: `adddi3_internal_1` whose scratch `$5` (`$a1`) immediately
  // precedes a `jal` folds cleanly because conservative call arg uses do not
  // pin a dead internal carry scratch.
  const std::vector<std::string> fold_lines = {
      "subu\t$sp,$sp,32", "sw\t$31,16($sp)",  "addu\t$21,$21,$3", "sltu\t$5,$21,$3",
      "addu\t$20,$20,$2", "addu\t$20,$20,$5", "move\t$4,$22",     "jal\tRecordStage",
  };
  const RtlControlFlowGraph folded =
      InvertFinalScanInsnLinesToCfg(fold_lines, sideband, {}, {}, &prof);
  ASSERT_EQ(folded.rpo_blocks.size(), 1u);
  bool saw_adddi = false;
  for (const std::string& insn : folded.rpo_blocks[0].instructions) {
    if (absl::StrContains(insn, "(set (reg:DI 20 s4) (plus:DI (reg:DI 20 s4) (reg:DI 2 v0)))") &&
        absl::StrContains(insn, "(clobber (reg:SI 5 a1))")) {
      saw_adddi = true;
    }
  }
  EXPECT_TRUE(saw_adddi) << folded.FormatSummary();

  // Negative: when `$5` is genuinely read by a subsequent non-call instruction,
  // `adddi3_internal_1` must NOT fold.
  std::vector<std::string> nofold_lines = fold_lines;
  nofold_lines.insert(nofold_lines.begin() + 6, "addu\t$4,$22,$5");
  const RtlControlFlowGraph not_folded =
      InvertFinalScanInsnLinesToCfg(nofold_lines, sideband, {}, {}, &prof);
  ASSERT_EQ(not_folded.rpo_blocks.size(), 1u);
  for (const std::string& insn : not_folded.rpo_blocks[0].instructions) {
    EXPECT_FALSE(absl::StrContains(insn, "(plus:DI (reg:DI 20 s4) (reg:DI 2 v0))"))
        << not_folded.FormatSummary();
  }
}

TEST_F(InvertFinalScanInsnTest, PromotesPureSfModeCalleeSavedGprsAndLeavesIntegerGprsUntouched) {
  // Mirrors `mips.md:3449-3460` (`movsf_internal1`, `PromoteGprAllocatedSfModeRegs`):
  // callee-saved GPRs whose non-prologue/epilogue uses are purely `SFmode`
  // (`mtc1`/`mfc1`) + `lw`/`lui` defs are promoted to `SFmode` (with `lui`
  // folded into IEEE-754 `const_double:SF`), while integer-used callee-saved
  // GPRs remain `SImode`.
  CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  RtlSidebandState sideband;
  sideband.frame_size_bytes = 32;
  sideband.saved_gpr_regnos = {17, 18, 19};

  const std::vector<std::string> lines = {
      "subu\t$sp,$sp,32", "sw\t$17,16($sp)",    "sw\t$18,20($sp)", "sw\t$19,24($sp)",
      "lw\t$17,0($4)",    "lui\t$18,0x3f80",    "lw\t$19,4($4)",   "mtc1\t$17,$f4",
      "mtc1\t$18,$f6",    "add.s\t$f0,$f4,$f6", "addu\t$2,$19,$5",
  };
  const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(lines, sideband, {}, {}, &o2_prof);
  ASSERT_EQ(cfg.rpo_blocks.size(), 1u);
  const std::string summary = cfg.FormatSummary();
  EXPECT_TRUE(absl::StrContains(summary, "(set (reg:SF 17 s1) (mem:SF")) << summary;
  EXPECT_TRUE(absl::StrContains(summary, "(set (reg:SF 18 s2) (const_double:SF")) << summary;
  EXPECT_TRUE(absl::StrContains(summary, "(set (reg:SI 19 s3) (mem:SI")) << summary;
  EXPECT_FALSE(absl::StrContains(summary, "(reg:SF 19 s3)")) << summary;

  // Loop-hoisted callee-saved GPR `const_double:SF` promotes both the `SET`
  // pattern and any pre-existing `REG_EQUIV (const_int ...)` note to a single
  // `REG_EQUIV (const_double:SF ...)` (no duplicate `REG_EQUIV`), while a
  // loop-hoisted integer GPR keeps `REG_EQUIV (const_int ...)`.
  const std::vector<std::string> loop_lines = {
      "subu\t$sp,$sp,32", "sw\t$18,16($sp)",    "sw\t$19,20($sp)",
      "lui\t$18,0x3e80",  "lui\t$19,0x3e80",    "$L2:",
      "mtc1\t$18,$f4",    "add.s\t$f0,$f0,$f4", "addu\t$2,$2,$19",
      "addiu\t$4,$4,-1",  "bne\t$4,$0,$L2",     "nop",
      "lw\t$18,16($sp)",  "lw\t$19,20($sp)",
  };
  const RtlControlFlowGraph loop_cfg =
      InvertFinalScanInsnLinesToCfg(loop_lines, sideband, {}, {}, &o2_prof);
  ASSERT_GE(loop_cfg.rpo_blocks.size(), 2u);
  bool saw_sf_s2 = false;
  bool saw_si_s3 = false;
  for (const std::string& insn : loop_cfg.rpo_blocks[0].instructions) {
    if (absl::StrContains(insn, "(set (reg:SF 18 s2) (const_double:SF")) {
      saw_sf_s2 = true;
      EXPECT_TRUE(absl::StrContains(insn, "REG_EQUIV (const_double:SF")) << insn;
      EXPECT_FALSE(absl::StrContains(insn, "REG_EQUIV (const_int")) << insn;
    }
    if (absl::StrContains(insn, "(set (reg:SI 19 s3) (const_int 1048576000))")) {
      saw_si_s3 = true;
      EXPECT_TRUE(absl::StrContains(insn, "REG_EQUIV (const_int 1048576000)")) << insn;
      EXPECT_FALSE(absl::StrContains(insn, "const_double:SF")) << insn;
    }
  }
  EXPECT_TRUE(saw_sf_s2) << loop_cfg.FormatSummary();
  EXPECT_TRUE(saw_si_s3) << loop_cfg.FormatSummary();
}

TEST_F(InvertFinalScanInsnTest,
       RestoresDiWordSetccSubregsFoldsAshrdi32Adddi1AndReconstructsO0DiSubwords) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2", "-Wa,-g"}};
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips2", "-Wa,-g"}};

  // 1. `final.c:1933, 2095-2107` (`RestoreAlterSubregNarrowingOperands`):
  //    `DImode` word `setcc` (`slt $2, $4, $6`) restores `(subreg:SI (reg:DI 4 a0) 0)`
  //    and `(subreg:SI (reg:DI 6 a2) 0)` when both operands reach as `DI` word 0,
  //    while an unfolded `subdi3` carry `sltu` followed by `subu` stays bare `SI`.
  {
    RtlSidebandState sb;
    const std::vector<std::string> pos_lines = {
        "lw\t$4,0($16)", "lw\t$5,4($16)",  "lw\t$6,8($16)",  "lw\t$7,12($16)",
        "addu\t$5,$5,1", "sltu\t$8,$5,1",  "addu\t$4,$4,$8", "addu\t$7,$7,1",
        "sltu\t$8,$7,1", "addu\t$6,$6,$8", "slt\t$2,$4,$6",
    };
    const RtlControlFlowGraph pos = InvertFinalScanInsnLinesToCfg(pos_lines, sb, {}, {}, &o1_prof);
    const std::string pos_s = pos.FormatSummary();
    EXPECT_TRUE(
        absl::StrContains(pos_s, "(lt:SI (subreg:SI (reg:DI 4 a0) 0) (subreg:SI (reg:DI 6 a2) 0))"))
        << pos_s;

    const std::vector<std::string> neg_lines = {
        "lw\t$4,0($16)",  "lw\t$5,4($16)",  "lw\t$6,8($16)", "lw\t$7,12($16)", "addu\t$5,$5,1",
        "sltu\t$8,$5,1",  "addu\t$4,$4,$8", "addu\t$7,$7,1", "sltu\t$8,$7,1",  "addu\t$6,$6,$8",
        "sltu\t$2,$5,$7", "subu\t$4,$4,$2", "move\t$2,$4",
    };
    const RtlControlFlowGraph neg = InvertFinalScanInsnLinesToCfg(neg_lines, sb, {}, {}, &o1_prof);
    const std::string neg_s = neg.FormatSummary();
    EXPECT_FALSE(absl::StrContains(neg_s, "(ltu:SI (subreg:SI (reg:DI 4 a0) 1)")) << neg_s;
  }

  // 2. `config/mips/mips.md:3983-3996, 4015-4028` (`ashrdi3_internal2` `k_lo == 0`)
  //    and `config/mips/mips.md:482-494` (`adddi3_internal_2` `C == 1` via `sltiu/eq 0`):
  //    `sra $5, $6, 0; sra $4, $6, 31` folds to `ashiftrt:DI 32` both when `$7`
  //    is dead and when `$7` stays live in `xor $2, $7, $5` (positive), while
  //    narrow sign-extend `sll $6, $6, 16; sra $5, $6, 16; sra $4, $6, 31`
  //    stays unfolded (negative).
  //    `addu $3, $5, 1; sltu $8, $3, 1; addu $2, $4, $8` folds to `plus:DI ... 1`.
  {
    RtlSidebandState sb;
    const std::vector<std::string> pos_lines = {
        "lw\t$6,0($16)", "lw\t$7,4($16)", "sra\t$5,$6,0",   "sra\t$4,$6,31",
        "addu\t$3,$5,1", "sltu\t$8,$3,1", "addu\t$2,$4,$8",
    };
    const RtlControlFlowGraph pos = InvertFinalScanInsnLinesToCfg(pos_lines, sb, {}, {}, &o0_prof);
    const std::string pos_s = pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos_s, "(ashiftrt:DI (reg:DI 6 a2) (const_int 32))")) << pos_s;
    EXPECT_TRUE(absl::StrContains(pos_s, "(plus:DI (reg:DI 4 a0) (const_int 1))")) << pos_s;

    const std::vector<std::string> live_lo_lines = {
        "lw\t$6,0($16)", "lw\t$7,4($16)", "sra\t$5,$6,0", "sra\t$4,$6,31", "xor\t$2,$7,$5",
    };
    const RtlControlFlowGraph live_lo =
        InvertFinalScanInsnLinesToCfg(live_lo_lines, sb, {}, {}, &o1_prof);
    const std::string live_lo_s = live_lo.FormatSummary();
    EXPECT_TRUE(absl::StrContains(live_lo_s, "(ashiftrt:DI (reg:DI 6 a2) (const_int 32))"))
        << live_lo_s;

    const std::vector<std::string> neg_lines = {
        "sll\t$6,$6,16",
        "sra\t$5,$6,16",
        "sra\t$4,$6,31",
        "xor\t$2,$7,$5",
    };
    const RtlControlFlowGraph neg = InvertFinalScanInsnLinesToCfg(neg_lines, sb, {}, {}, &o1_prof);
    const std::string neg_s = neg.FormatSummary();
    EXPECT_FALSE(absl::StrContains(neg_s, "(ashiftrt:DI (reg:DI 6 a2)")) << neg_s;
  }

  // 3. `-O0` `ReconstructO0FinalScanDeletions`:
  //    - `optabs.c:2445-2488`: `extendsidi2` `(clobber (reg:DI hr))` is placed
  //      immediately before the first word store (after `lw; sra`), and `used_after`
  //      permits `end_idx` to overwrite `(reg:DI hr)`.
  //    - `WrapO0SingleBlockDiSubregs`: wraps multi-insn `SI` subword reads of a
  //      computed `DI` def (`adddi3`).
  {
    RtlSidebandState sb;
    sb.frame_pointer_needed = true;
    sb.frame_size_bytes = 32;
    sb.saved_gpr_regnos = {30};
    const std::vector<std::string> lines = {
        "subu\t$sp,$sp,32", "sw\t$fp,24($sp)", "move\t$fp,$sp",   "lw\t$6,0($fp)",
        "sra\t$7,$6,31",    "lw\t$5,0($fp)",   "move\t$4,$7",     "addu\t$5,$5,3",
        "sltu\t$2,$5,3",    "addu\t$4,$4,$2",  "addu\t$8,$5,$16", "addu\t$9,$4,$17",
        "addu\t$2,$8,$9",   "move\t$sp,$fp",   "lw\t$fp,24($sp)", "addu\t$sp,$sp,32",
    };
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o0_prof);
    const std::string s = cfg.FormatSummary();
    const size_t sra_pos = s.find("(ashiftrt:SI ");
    const size_t clob_pos = s.find("(clobber (reg:DI 4 a0))");
    ASSERT_NE(sra_pos, std::string::npos) << s;
    ASSERT_NE(clob_pos, std::string::npos) << s;
    EXPECT_LT(sra_pos, clob_pos) << s;
    EXPECT_TRUE(absl::StrContains(s, "(subreg:SI (reg:DI 4 a0) 1)")) << s;
    EXPECT_TRUE(absl::StrContains(s, "(subreg:SI (reg:DI 4 a0) 0)")) << s;
  }
}

TEST_F(InvertFinalScanInsnTest,
       Stage0ClassBTighteningsAndMultiInsnDiExtendMuldi3SubregRestoration) {
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips2", "-Wa,-g"}};
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // 1. Negative for `reconstruct_o0_final_scan.cc` (`config/mips/mips.md:412-416,
  //    3722-3727`): `-O0` non-earlyclobber `DImode` ops (`subdi3`, constant-count
  //    `ashldi3`) must NOT collapse a trailing `(set dst scratch)` copy.
  {
    RtlSidebandState sb;
    sb.frame_pointer_needed = true;
    sb.frame_size_bytes = 32;
    sb.saved_gpr_regnos = {30};
    const std::vector<std::string> sub_lines = {
        "subu\t$sp,$sp,32", "sw\t$fp,24($sp)",  "move\t$fp,$sp",  "lw\t$4,0($fp)",
        "lw\t$5,4($fp)",    "lw\t$6,8($fp)",    "lw\t$7,12($fp)", "sltu\t$8,$5,$7",
        "subu\t$3,$5,$7",   "subu\t$2,$4,$6",   "subu\t$2,$2,$8", "move\t$4,$2",
        "move\t$5,$3",      "move\t$2,$4",      "move\t$3,$5",    "move\t$sp,$fp",
        "lw\t$fp,24($sp)",  "addu\t$sp,$sp,32",
    };
    const RtlControlFlowGraph sub_cfg =
        InvertFinalScanInsnLinesToCfg(sub_lines, sb, {}, {}, &o0_prof);
    const std::string sub_s = sub_cfg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(sub_s, "(set (reg:DI 4 a0) (reg:DI 2 v0))")) << sub_s;

    const std::vector<std::string> csh_lines = {
        "subu\t$sp,$sp,32", "sw\t$fp,24($sp)", "move\t$fp,$sp",   "lw\t$4,0($fp)",
        "lw\t$5,4($fp)",    "sll\t$2,$4,4",    "srl\t$8,$5,28",   "or\t$2,$2,$8",
        "sll\t$3,$5,4",     "move\t$4,$2",     "move\t$5,$3",     "move\t$2,$4",
        "move\t$3,$5",      "move\t$sp,$fp",   "lw\t$fp,24($sp)", "addu\t$sp,$sp,32",
    };
    const RtlControlFlowGraph csh_cfg =
        InvertFinalScanInsnLinesToCfg(csh_lines, sb, {}, {}, &o0_prof);
    const std::string csh_s = csh_cfg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(csh_s, "(set (reg:DI 4 a0) (reg:DI 2 v0))")) << csh_s;
  }

  // 2. Negative for `MarkSunkOutputReloadCrossedUnchangingLoads` Case B
  //    (`sched.c:2425-2435`): a non-spill `[sp+off]` store between the spill store
  //    and the `mem/s` load must block `/u` tagging.
  {
    RtlSidebandState sb;
    sb.frame_size_bytes = 32;
    sb.outgoing_args_size = 16;
    const std::vector<std::string> lines = {
        "subu\t$sp,$sp,32", "sw\t$4,24($sp)", "sw\t$5,16($sp)",
        "lw\t$2,0($6)",     "addu\t$2,$2,$7", "addu\t$sp,$sp,32",
    };
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof);
    const std::string s = cfg.FormatSummary();
    EXPECT_FALSE(absl::StrContains(s, "mem/s/u:SI (reg:SI 6 a2)")) << s;
  }

  // 3. `RestoreNoConflictExtendClobbers`:
  //    (a) Disjoint `extendsidi2` with `lo = src; hi = ashiftrt(src, 31)` restores
  //        `(clobber (reg:DI dh))` and `(subreg:SI (reg:DI dh) 1/0)`.
  //    (b) `RestoreMuldi3SubregOperandsInBlock` handles `mulsi3_r4000` GPR dests,
  //        strips premature single-word `REG_DEAD` on `first_mul`, and upgrades
  //        `last_mul`'s `(REG_DEAD (reg:SI r_lo))` to `(REG_DEAD (reg:DI r_hi))`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
        "(set (reg:SI 19 s3) (reg:SI 2 v0))",
        "(set (reg:SI 18 s2) (ashiftrt:SI (reg:SI 2 v0) (const_int 31))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
        "(set (reg/i:DI 2 v0) (xor:DI (reg:DI 18 s2) (reg:DI 6 a2))) "
        "(expr_list:REG_DEAD (reg:DI 18 s2) (nil))",
        "(use (reg/i:DI 2 v0))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&cfg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true);
    const std::string s = cfg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(s, "(clobber (reg:DI 18 s2))")) << s;
    EXPECT_TRUE(absl::StrContains(s, "(set (subreg:SI (reg:DI 18 s2) 1) (reg:SI 2 v0))")) << s;
    EXPECT_TRUE(
        absl::StrContains(s, "(set (subreg:SI (reg:DI 18 s2) 0) (ashiftrt:SI (reg:SI 2 v0)"))
        << s;

    // Positive (`extendhisi2 -> extendsidi2` combined by `combine.c` inside an
    // `optabs.c:2485-2526` `emit_no_conflict_block`): `lo = ashiftrt(src, 16);
    // hi = ashiftrt(src, 31)` with preceding `src = ashift(src, 16)` DOES emit
    // `(clobber (reg:DI 4 a0))` + `(subreg:SI (reg:DI 4 a0) 1/0)` in GCC 2.7.2.
    RtlControlFlowGraph pos_hi;
    pos_hi.pass = RtlPassKind::kSched2;
    pos_hi.rpo_blocks.resize(1);
    pos_hi.rpo_blocks[0].id = 0;
    pos_hi.rpo_blocks[0].instructions = {
        "(set (reg:SI 6 a2) (ashift:SI (reg:SI 6 a2) (const_int 16)))",
        "(set (reg:SI 5 a1) (ashiftrt:SI (reg:SI 6 a2) (const_int 16)))",
        "(set (reg:SI 4 a0) (ashiftrt:SI (reg:SI 6 a2) (const_int 31))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
        "(use (reg/i:DI 4 a0))",
    };
    pos_hi.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&pos_hi, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true);
    const std::string pos_hi_s = pos_hi.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos_hi_s, "(clobber (reg:DI 4 a0))")) << pos_hi_s;
    EXPECT_TRUE(absl::StrContains(pos_hi_s, "(set (subreg:SI (reg:DI 4 a0) 1) (ashiftrt:SI"))
        << pos_hi_s;
    EXPECT_TRUE(absl::StrContains(pos_hi_s, "(set (subreg:SI (reg:DI 4 a0) 0) (ashiftrt:SI"))
        << pos_hi_s;

    // Negative: `lo = plus(src, 1); hi = ashiftrt(src, 31)` is not a plain copy
    // or sign-preserving narrow shift and must not wrap `4 a0` into `subreg:SI`.
    RtlControlFlowGraph neg_alu;
    neg_alu.pass = RtlPassKind::kSched2;
    neg_alu.rpo_blocks.resize(1);
    neg_alu.rpo_blocks[0].id = 0;
    neg_alu.rpo_blocks[0].instructions = {
        "(set (reg:SI 5 a1) (plus:SI (reg:SI 6 a2) (const_int 1)))",
        "(set (reg:SI 4 a0) (ashiftrt:SI (reg:SI 6 a2) (const_int 31))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
        "(use (reg/i:DI 4 a0))",
    };
    neg_alu.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    RestoreNoConflictExtendClobbers(&neg_alu, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true);
    EXPECT_FALSE(absl::StrContains(neg_alu.FormatSummary(), "(subreg:SI (reg:DI 4 a0)"))
        << neg_alu.FormatSummary();
  }
  {
    auto build_muldi3_cfg = [](bool last_writes_hi) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kSched2;
      cfg.rpo_blocks.resize(1);
      cfg.rpo_blocks[0].id = 0;
      const std::string last_dst = last_writes_hi ? "(reg:SI 2 v0)" : "(reg:SI 5 a1)";
      cfg.rpo_blocks[0].instructions = {
          "(parallel[ (set (reg:DI 64 hi) (mult:DI (zero_extend:DI (reg:SI 23 s7)) "
          "(zero_extend:DI (reg:SI 3 v1)))) (clobber (reg:SI 66 accum)) ] )",
          "(parallel[ (set (reg:SI 4 a0) (mult:SI (reg:SI 23 s7) (reg:SI 2 v0))) "
          "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_UNUSED (reg:SI 66 accum) "
          "(expr_list:REG_UNUSED (reg:SI 65 lo) (expr_list:REG_UNUSED (reg:SI 64 hi) (nil)))))",
          absl::StrCat("(parallel[ (set ", last_dst,
                       " (mult:SI (reg:SI 3 v1) (reg:SI 22 s6))) "
                       "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) "
                       "(clobber (reg:SI 66 accum)) ] ) "
                       "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))"),
          "(use (reg/i:SI 2 v0))",
      };
      cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
      return cfg;
    };

    RtlControlFlowGraph pos = build_muldi3_cfg(/*last_writes_hi=*/true);
    RestoreNoConflictExtendClobbers(&pos, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/false);
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[0].instructions[1], "(subreg:SI (reg:DI 2 v0) 0)"))
        << pos.FormatSummary();
    EXPECT_FALSE(absl::StrContains(pos.rpo_blocks[0].instructions[1], "REG_DEAD (reg:SI 2 v0)"))
        << pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[0].instructions[1],
                                  "REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED (reg:SI 65 lo) "
                                  "(expr_list:REG_UNUSED (reg:SI 66 accum)"))
        << pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[0].instructions[2], "REG_DEAD (reg:DI 2 v0)"))
        << pos.FormatSummary();

    RtlControlFlowGraph neg = build_muldi3_cfg(/*last_writes_hi=*/false);
    RestoreNoConflictExtendClobbers(&neg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/false);
    EXPECT_FALSE(absl::StrContains(neg.rpo_blocks[0].instructions[1], "(subreg:SI (reg:DI 2 v0)"))
        << neg.FormatSummary();
  }
}

TEST_F(InvertFinalScanInsnTest, Stage0Ashrdi3KloZeroAndMuldi3InterveningDead) {
  // 2. Positive + Negative (`config/mips/mips.md:3983-3996, 4015-4028`):
  //    `ashrdi3_internal2` with `k_lo == 0` (`sra $3, $4, 0; sra $2, $4, 31`)
  //    folds to `(ashiftrt:DI (reg:DI 4 a0) (const_int 32))` even when `$5 a1`
  //    (`s0 + 1`) remains live in the following `xor $2, $5, $3` (positive),
  //    whereas narrow sign-extend `sll $4, $4, 16; sra $3, $4, 16; sra $2, $4, 31`
  //    does NOT fold (negative).
  {
    auto fold_insns = [](const std::vector<std::string>& insn_strs) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kSched2;
      cfg.rpo_blocks.resize(1);
      cfg.rpo_blocks[0].id = 0;
      cfg.rpo_blocks[0].instructions = insn_strs;
      cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
      std::vector<RtlPatternAndNotes> parsed;
      parsed.reserve(insn_strs.size());
      for (const std::string& s : insn_strs) {
        auto pn = ParsePatternAndNotes(s);
        EXPECT_TRUE(pn.ok()) << s;
        parsed.push_back(std::move(*pn));
      }
      TryFoldGp32DiMultiInsnIdiomsInBlock(cfg, /*b=*/0, /*mark_newly_folded_sentinel=*/false,
                                          &parsed);
      std::string out;
      for (const auto& pn : parsed) {
        absl::StrAppend(&out, FormatPatternAndNotes(pn.pattern, pn.reg_notes), "\n");
      }
      return out;
    };

    const std::string pos = fold_insns({
        "(set (reg:SI 4 a0) (mem:SI (reg:SI 16 s0)))",
        "(set (reg:SI 5 a1) (mem:SI (plus:SI (reg:SI 16 s0) (const_int 4))))",
        "(set (reg:SI 3 v1) (ashiftrt:SI (reg:SI 4 a0) (const_int 0)))",
        "(set (reg:SI 2 v0) (ashiftrt:SI (reg:SI 4 a0) (const_int 31)))",
        "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 5 a1) (reg:SI 3 v1)))",
        "(use (reg/i:SI 2 v0))",
    });
    EXPECT_TRUE(absl::StrContains(pos, "(ashiftrt:DI (reg:DI 4 a0) (const_int 32))")) << pos;

    const std::string neg = fold_insns({
        "(set (reg:SI 4 a0) (ashift:SI (reg:SI 4 a0) (const_int 16)))",
        "(set (reg:SI 3 v1) (ashiftrt:SI (reg:SI 4 a0) (const_int 16)))",
        "(set (reg:SI 2 v0) (ashiftrt:SI (reg:SI 4 a0) (const_int 31)))",
        "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 5 a1) (reg:SI 3 v1)))",
        "(use (reg/i:SI 2 v0))",
    });
    EXPECT_FALSE(absl::StrContains(neg, "(ashiftrt:DI ")) << neg;
  }

  // 3. `RestoreMuldi3SubregOperandsInBlock` (`runs_sched2 = true`, F2 polish):
  //    when an intervening instruction between `first_mul` and `last_mul`
  //    carries `(REG_DEAD (reg:SI 2 v0))`, `last_mul`'s `(REG_DEAD (reg:SI 3 v1))`
  //    must NOT be upgraded to `(REG_DEAD (reg:DI 2 v0))` (negative); without
  //    the intervening death (positive), it IS upgraded to `DImode`.
  {
    auto build_sched2_muldi3 = [](bool intervening_hi_dead) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kSched2;
      cfg.rpo_blocks.resize(1);
      cfg.rpo_blocks[0].id = 0;
      std::vector<std::string> insns = {
          "(parallel[ (set (reg:DI 64 hi) (mult:DI (zero_extend:DI (reg:SI 23 s7)) "
          "(zero_extend:DI (reg:SI 3 v1)))) (clobber (reg:SI 66 accum)) ] )",
          "(parallel[ (set (reg:SI 4 a0) (mult:SI (reg:SI 23 s7) (reg:SI 2 v0))) "
          "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )",
      };
      if (intervening_hi_dead) {
        insns.push_back(
            "(set (reg:SI 8 t0) (plus:SI (reg:SI 2 v0) (const_int 1))) "
            "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
      }
      insns.push_back(
          "(parallel[ (set (reg:SI 2 v0) (mult:SI (reg:SI 3 v1) (reg:SI 22 s6))) "
          "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
          "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
      insns.push_back("(use (reg/i:SI 2 v0))");
      cfg.rpo_blocks[0].instructions = std::move(insns);
      cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
      return cfg;
    };

    RtlControlFlowGraph neg = build_sched2_muldi3(/*intervening_hi_dead=*/true);
    RestoreNoConflictExtendClobbers(&neg, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true);
    EXPECT_FALSE(absl::StrContains(neg.rpo_blocks[0].instructions[3], "REG_DEAD (reg:DI 2 v0)"))
        << neg.FormatSummary();

    RtlControlFlowGraph pos = build_sched2_muldi3(/*intervening_hi_dead=*/false);
    RestoreNoConflictExtendClobbers(&pos, /*gp64=*/false, /*fp64=*/false, /*runs_sched2=*/true);
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[0].instructions[2], "REG_DEAD (reg:DI 2 v0)"))
        << pos.FormatSummary();
  }
}

TEST_F(InvertFinalScanInsnTest, OverlapExtendsidi2WrapsPriorDefAndForbidsPartnerClobber) {
  // Mirrors `optabs.c:2485-2525` (`emit_no_conflict_block`) + `local-alloc.c:1317-1352`
  // (`combine_regs`):
  // 1. A prior single-word def `move $8, $7` feeding an overlapping `extendsidi2`
  //    (`move $9, $8; sra $8, $8, 31`) wraps in `REG_LIBCALL`, `(subreg:SI (reg:DI 8 t0) 1/0)`,
  //    `REG_NO_CONFLICT (reg:SI 8 t0)`, and `(REG_DEAD (reg:SI 8 t0))`.
  // 2. An earlier `ashldi3_internal2` (`sll $14, $19, 5; move $15, $0`) must not pick
  //    `$3 (v1)` as its unused clobber while `$2 (v0)` is live into a forward overlapping
  //    `move $3, $2; sra $2, $2, 31`, whereas without that forward `extendsidi2`, `$3` is free.
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  RtlSidebandState sb;
  sb.frame_size_bytes = 0;

  // Positive 1 vs Negative 1: `-O2` overlapping `extendsidi2` after `move $8, $7` + independent
  // load wraps block-local `(reg:DI 8 t0)` in `REG_NO_CONFLICT`, whereas when `(reg:DI 2 v0)`
  // stays live as the hard return register (`local-alloc.c:1774, 1807-1838`), it must NOT split
  // `move $2, $4` into a `REG_NO_CONFLICT` pseudo.
  {
    const std::vector<std::string> lines = {
        "move\t$8,$7",   "lw\t$12,0($4)",  "lw\t$13,4($4)",  "move\t$9,$8",
        "sra\t$8,$8,31", "xor\t$2,$12,$8", "xor\t$3,$13,$9",
    };
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof);
    const std::string s = cfg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(s, "(clobber (reg:DI 8 t0)) (insn_list:REG_LIBCALL")) << s;
    EXPECT_TRUE(absl::StrContains(s, "(set (subreg:SI (reg:DI 8 t0) 1) (reg:SI 8 t0))")) << s;
    EXPECT_TRUE(absl::StrContains(s, "REG_NO_CONFLICT (reg:SI 8 t0)")) << s;

    const std::vector<std::string> neg_ret_lines = {
        "move\t$2,$4", "move\t$8,$5",    "move\t$3,$2",    "sra\t$2,$2,31",  "move\t$9,$8",
        "move\t$8,$0", "addu\t$3,$3,$9", "sltu\t$6,$3,$9", "addu\t$2,$2,$8", "addu\t$2,$2,$6",
    };
    const RtlControlFlowGraph neg_ret_cfg =
        InvertFinalScanInsnLinesToCfg(neg_ret_lines, sb, {}, {}, &o2_prof);
    EXPECT_FALSE(absl::StrContains(neg_ret_cfg.FormatSummary(), "REG_NO_CONFLICT (reg:SI 2 v0)"))
        << neg_ret_cfg.FormatSummary();
  }

  // Positive 2 vs Negative: `ashldi3_internal2` avoids `$3 (v1)` iff `$2 (v0)` feeds
  // a forward overlapping `move $3, $2; sra $2, $2, 31`.
  {
    const std::vector<std::string> pos_lines = {
        "move\t$2,$7", "lw\t$18,0($4)", "lw\t$19,4($4)",  "sll\t$14,$19,5", "move\t$15,$0",
        "move\t$3,$2", "sra\t$2,$2,31", "xor\t$2,$14,$2", "xor\t$3,$15,$3",
    };
    const RtlControlFlowGraph pos_cfg =
        InvertFinalScanInsnLinesToCfg(pos_lines, sb, {}, {}, &o1_prof);
    EXPECT_FALSE(absl::StrContains(pos_cfg.FormatSummary(), "(clobber (reg:SI 3 v1))"))
        << pos_cfg.FormatSummary();

    const std::vector<std::string> neg_lines = {
        "move\t$2,$7",  "lw\t$18,0($4)",   "lw\t$19,4($4)", "sll\t$14,$19,5",
        "move\t$15,$0", "addu\t$2,$14,$2", "move\t$3,$15",
    };
    const RtlControlFlowGraph neg_cfg =
        InvertFinalScanInsnLinesToCfg(neg_lines, sb, {}, {}, &o1_prof);
    EXPECT_TRUE(absl::StrContains(neg_cfg.FormatSummary(), "(clobber (reg:SI 3 v1))"))
        << neg_cfg.FormatSummary();
  }
}

TEST_F(InvertFinalScanInsnTest, InvertUnalignedBlockMoveHalfwordTailAndMips1SingleChunkNop) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-G", "0", "-mips2"}};
  const CompilationProfile mips1_prof{.optimize_level = 2,
                                      .c_flags = {"-O2", "-G", "0", "-mips1", "-funsigned-char"}};
  const RtlSidebandState sb;

  // Positive 1 (`config/mips/mips.c:2540-2639`): `lwl/lwr` + halfword `lh`/`sh`
  // tail folds into `movstrsi_internal` with `bytes = 6`, `align = 2`.
  {
    const std::vector<std::string> lines = {
        "lwl\t$2,0($5)", "lwr\t$2,3($5)", "lh\t$3,4($5)",
        "swl\t$2,0($4)", "swr\t$2,3($4)", "sh\t$3,4($4)",
    };
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof);
    const std::string s = cfg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(s, "(mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))")) << s;
    EXPECT_TRUE(absl::StrContains(s, "(use (const_int 6)) (use (const_int 2)) (use (const_int 0))"))
        << s;
  }

  // Positive 2 (`config/mips/mips.c:2674-2677`): `-mips1` single-chunk `lwl/lwr`
  // with load-delay `nop` before `swl/swr` folds into `movstrsi_internal` (`bytes = 4`).
  {
    const std::vector<std::string> lines = {
        "lwl\t$2,0($5)", "lwr\t$2,3($5)", "nop", "swl\t$2,0($4)", "swr\t$2,3($4)",
    };
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &mips1_prof);
    const std::string s = cfg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(s, "(use (const_int 4)) (use (const_int 1)) (use (const_int 0))"))
        << s;
    EXPECT_FALSE(absl::StrContains(s, "(const_int 0) (nil)")) << s;
  }

  // Negative: non-contiguous halfword offset (`6($5)`/`6($4)` after 4B `lwl/lwr`)
  // must NOT fold into a 6B `align = 2` `movstrsi_internal`.
  {
    const std::vector<std::string> lines = {
        "lwl\t$2,0($5)", "lwr\t$2,3($5)", "lh\t$3,6($5)",
        "swl\t$2,0($4)", "swr\t$2,3($4)", "sh\t$3,6($4)",
    };
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof);
    const std::string s = cfg.FormatSummary();
    EXPECT_FALSE(absl::StrContains(s, "(use (const_int 6)) (use (const_int 2))")) << s;
  }

  // Negative (`config/mips/mips.c:2659-2664`): `load_nop` is emitted strictly
  // when `num == 1`, so `lwl/lwr; nop; lh; swl/swr; sh` (`num == 2`) must NOT
  // fold under `-mips1`.
  {
    const std::vector<std::string> lines = {
        "lwl\t$2,0($5)", "lwr\t$2,3($5)", "nop",          "lh\t$3,4($5)",
        "swl\t$2,0($4)", "swr\t$2,3($4)", "sh\t$3,4($4)",
    };
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &mips1_prof);
    const std::string s = cfg.FormatSummary();
    EXPECT_FALSE(absl::StrContains(s, "(use (const_int 6)) (use (const_int 2))")) << s;
  }
}

TEST_F(InvertFinalScanInsnTest,
       RestoresLiveDiPairSubregsAcrossCallerSavesAndSingleBlockWithoutWrappingSavesOrNonDi) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-Wa,-g"}};

  // Positive (`final.c:1928-1946, 2094-2120` + `caller-save.c:645-760`):
  // `$s6:$s7` and caller-saved `$t0:$t1` are defined as `DImode` in B0, updated
  // via `SImode` ALU in B1/B2/B3 (with `$t0/$t1` saved/restored around `jal` in
  // B2), and read as `DImode` in B4. Cross-block live `SImode` ALU accesses
  // restore `(subreg:SI (reg:DI 22 s6) 1)` and `(subreg:SI (reg:DI 8 t0) 0)`
  // while caller-save `sw`/`lw $8..$9` stay bare `SImode` hard registers.
  {
    RtlSidebandState sb;
    sb.frame_size_bytes = 64;
    sb.outgoing_args_size = 16;
    sb.saved_gpr_regnos = {31};
    sb.is_leaf_function = false;
    const std::vector<std::string> lines = {
        "lw\t$22,0($4)",
        "lw\t$23,4($4)",
        "lw\t$8,8($4)",
        "lw\t$9,12($4)",
        "blez\t$5,$L2",
        "$L1:",
        "xor\t$23,$23,$6",
        "addu\t$8,$8,$6",
        "addiu\t$5,$5,-1",
        "bgtz\t$5,$L1",
        "$L2:",
        "sw\t$8,32($29)",
        "sw\t$9,36($29)",
        ".set\tnoreorder",
        "jal\tcallee",
        "move\t$4,$6",
        ".set\treorder",
        "move\t$23,$2",
        "lw\t$8,32($29)",
        "lw\t$9,36($29)",
        "blez\t$6,$L4",
        "$L3:",
        "xor\t$8,$8,$6",
        "addiu\t$6,$6,-1",
        "bgtz\t$6,$L3",
        "$L4:",
        "addu\t$3,$23,$9",
        "sltu\t$4,$3,$9",
        "addu\t$2,$22,$8",
        "addu\t$2,$2,$4",
    };
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof);
    const std::string s = cfg.FormatSummary();
    ASSERT_FALSE(s.empty());
    EXPECT_TRUE(absl::StrContains(s,
                                  "(set (subreg:SI (reg:DI 22 s6) 1) (xor:SI (subreg:SI "
                                  "(reg:DI 22 s6) 1)"))
        << s;
    EXPECT_TRUE(absl::StrContains(s,
                                  "(set (subreg:SI (reg:DI 8 t0) 0) (plus:SI (subreg:SI "
                                  "(reg:DI 8 t0) 0)"))
        << s;
    EXPECT_TRUE(absl::StrContains(s, "(set (subreg:SI (reg:DI 22 s6) 1) (reg:SI 2 v0))")) << s;
    EXPECT_TRUE(absl::StrContains(s,
                                  "(set (subreg:SI (reg:DI 8 t0) 0) (xor:SI (subreg:SI "
                                  "(reg:DI 8 t0) 0)"))
        << s;
    // Caller-save store/restore instructions must remain bare `SImode` regs.
    EXPECT_TRUE(absl::StrContains(s,
                                  "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) "
                                  "(reg:SI 8 t0))"))
        << s;
    EXPECT_TRUE(absl::StrContains(s,
                                  "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) "
                                  "(const_int 32))))"))
        << s;
  }

  // Positive 2 (`RestoreDiSubwordAccessesInBlock` single-block `DImode` pair):
  // when `$s6:$s7` is defined as `(reg:DI 22 s6)` and consumed as `DImode` in
  // the same block, its intervening `SImode` low-word update wraps in
  // `(subreg:SI (reg:DI 22 s6) 1)`.
  {
    RtlSidebandState sb;
    const std::vector<std::string> lines = {
        "lw\t$22,0($4)",   "lw\t$23,4($4)",  "lw\t$8,8($4)",    "lw\t$9,12($4)",  "xor\t$23,$23,$6",
        "addu\t$3,$23,$9", "sltu\t$4,$3,$9", "addu\t$2,$22,$8", "addu\t$2,$2,$4",
    };
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof);
    const std::string s = cfg.FormatSummary();
    ASSERT_FALSE(s.empty());
    EXPECT_TRUE(absl::StrContains(s, "(subreg:SI (reg:DI 22 s6) 1)")) << s;
  }

  // Negative 1: independent `SImode` loads (non-adjacent offsets, not a
  // `DImode` pair definition) keep bare `SImode` registers even when followed
  // by `xor $23,$23,$6` and a later `SImode` consumer.
  {
    RtlSidebandState sb;
    const std::vector<std::string> lines = {
        "lw\t$22,0($4)",
        "lw\t$23,16($4)",
        "xor\t$23,$23,$6",
        "addu\t$2,$22,$23",
    };
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof);
    const std::string s = cfg.FormatSummary();
    ASSERT_FALSE(s.empty());
    EXPECT_FALSE(absl::StrContains(s, "(subreg:SI (reg:DI 22 s6) 1)")) << s;
  }

  // Negative 2 (two-call `cs_restored` isolation in `StepDiPairBwd`): Call 2
  // caller-saves a `DImode` `$8:$9` pair that is defined right after Call 1,
  // while Call 1 caller-saves `$8` only as a plain `SImode` value whose `DImode`
  // pair from B0 is dead after Call 1. Resetting `cs_restored[8]` at Call 2's
  // store prevents Call 2's `DImode` liveness from bleeding across Call 1 into
  // B1's `xor $8, $8, $6`.
  {
    RtlSidebandState sb;
    sb.frame_size_bytes = 64;
    sb.outgoing_args_size = 16;
    sb.saved_gpr_regnos = {31};
    sb.is_leaf_function = false;
    const std::vector<std::string> lines = {
        "lw\t$22,0($4)",
        "lw\t$23,4($4)",
        "lw\t$8,8($4)",
        "lw\t$9,12($4)",
        "blez\t$5,$L2",
        "$L1:",
        "xor\t$8,$8,$6",
        "addiu\t$5,$5,-1",
        "bgtz\t$5,$L1",
        "$L2:",
        "sw\t$8,24($29)",
        ".set\tnoreorder",
        "jal\tcallee",
        "move\t$4,$6",
        ".set\treorder",
        "lw\t$8,24($29)",
        "addu\t$7,$8,$2",
        "lw\t$8,8($7)",
        "lw\t$9,12($7)",
        "sw\t$8,32($29)",
        "sw\t$9,36($29)",
        ".set\tnoreorder",
        "jal\tcallee",
        "move\t$4,$6",
        ".set\treorder",
        "lw\t$8,32($29)",
        "lw\t$9,36($29)",
        "blez\t$6,$L4",
        "$L3:",
        "xor\t$8,$8,$6",
        "addiu\t$6,$6,-1",
        "bgtz\t$6,$L3",
        "$L4:",
        "addu\t$3,$23,$9",
        "sltu\t$4,$3,$9",
        "addu\t$2,$22,$8",
        "addu\t$2,$2,$4",
    };
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof);
    ASSERT_GE(cfg.rpo_blocks.size(), 4u) << cfg.FormatSummary();
    // B1 (`$L1:` loop before Call 1) must stay bare `(reg:SI 8 t0)`, while
    // B3 (`$L3:` loop after Call 2) still restores `(subreg:SI (reg:DI 8 t0) 0)`.
    auto join_blk = [&](size_t idx) {
      std::string out;
      for (const std::string& ins : cfg.rpo_blocks[idx].instructions) {
        absl::StrAppend(&out, ins, "\n");
      }
      return out;
    };
    const std::string b1_str = join_blk(1);
    const std::string b3_str = join_blk(3);
    EXPECT_FALSE(absl::StrContains(b1_str, "(subreg:SI (reg:DI 8 t0) 0)")) << b1_str;
    EXPECT_TRUE(absl::StrContains(b3_str, "(subreg:SI (reg:DI 8 t0) 0)")) << b3_str;
  }
}

TEST_F(InvertFinalScanInsnTest, NarrowsExclusiveSubwordZeroExtendLoadsPositiveAndNegative) {
  // Mirrors `config/mips/mips.md:3364, 3416` (`movqi_internal2`) and
  // `config/mips/mips.c:1024-1029`: an `lbu` whose destination is read
  // exclusively in `QImode` (`sb`) before being killed narrows to
  // `(set (reg:QI r) (mem:QI ...))` (positive), whereas an `lbu` also read in
  // `SImode` (`addu`) stays `(zero_extend:SI (mem:QI ...))` (negative).
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  RtlSidebandState sb;
  sb.frame_size_bytes = 32;
  sb.outgoing_args_size = 16;
  sb.frame_pointer_needed = false;

  // Positive: `$14` loaded by `lbu`, read solely by `sb`, then overwritten.
  {
    const std::vector<std::string> lines = {
        "lbu\t$14,23($29)",
        "sb\t$14,16($29)",
        "li\t$14,0",
        "move\t$2,$14",
    };
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o1_prof);
    ASSERT_FALSE(cfg.rpo_blocks.empty());
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[0], "(set (reg:QI 14 t6) (mem:QI"))
        << cfg.FormatSummary();
  }

  // Negative: `$14` loaded by `lbu` and read in `SImode` by `addu`.
  {
    const std::vector<std::string> lines = {
        "lbu\t$14,23($29)",
        "sb\t$14,16($29)",
        "addu\t$2,$4,$14",
    };
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o1_prof);
    ASSERT_FALSE(cfg.rpo_blocks.empty());
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[0], "(zero_extend:SI (mem:QI"))
        << cfg.FormatSummary();
  }
}

TEST_F(InvertFinalScanInsnTest, NarrowsSubwordSpillReloadZeroExtendLoadsPositiveAndNegative) {
  // Mirrors `reload1.c:2309-2420`, `combine.c:5682-5900`, and
  // `config/mips/mips.md:3364-3426`: an inherent `QI` spill slot stored at
  // big-endian `sp + 24 + 7 = sp+31` and reloaded via `lbu` into a sole
  // low-8-bit consumer chain (`addiu` -> `sll 24`) narrows to
  // `(set (reg:QI r) (mem:QI (+ sp 31)))` with `(subreg:SI (reg:QI r) 0)` on
  // the consumer (positive). When the consumer demands full 32 bits (`addu`
  // into `$2`), or when the slot was never stored as a `QI` spill, `lbu` stays
  // `(zero_extend:SI (mem:QI ...))` (negatives).
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  RtlSidebandState sb;
  sb.frame_size_bytes = 32;
  sb.outgoing_args_size = 16;
  sb.frame_pointer_needed = false;

  // Positive: `sb` to `sp+31` + `lbu` feeding `addiu` -> `sll 24`.
  {
    const std::vector<std::string> lines = {
        "sb\t$8,31($29)", "lbu\t$9,31($29)", "addiu\t$9,$9,1", "sll\t$9,$9,24", "sra\t$2,$9,24",
    };
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o1_prof);
    ASSERT_GE(cfg.rpo_blocks[0].instructions.size(), 3u);
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[1], "(set (reg:QI 9 t1) (mem:QI"))
        << cfg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[2], "(subreg:SI (reg:QI 9 t1) 0)"))
        << cfg.FormatSummary();
  }

  // Negative 1: full 32-bit consumer `addu $2, $9, $4` keeps `zero_extend:SI`.
  {
    const std::vector<std::string> lines = {
        "sb\t$8,31($29)",
        "lbu\t$9,31($29)",
        "addu\t$2,$9,$4",
    };
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o1_prof);
    ASSERT_GE(cfg.rpo_blocks[0].instructions.size(), 2u);
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[1], "(zero_extend:SI (mem:QI"))
        << cfg.FormatSummary();
    EXPECT_FALSE(absl::StrContains(cfg.rpo_blocks[0].instructions[2], "(subreg:SI (reg:QI"))
        << cfg.FormatSummary();
  }

  // Negative 2: unstored slot (`sp+31` never stored by `sb`) keeps `zero_extend:SI`.
  {
    const std::vector<std::string> lines = {
        "lbu\t$9,31($29)",
        "addiu\t$9,$9,1",
        "sll\t$9,$9,24",
        "sra\t$2,$9,24",
    };
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o1_prof);
    ASSERT_FALSE(cfg.rpo_blocks.empty());
    EXPECT_TRUE(absl::StrContains(cfg.rpo_blocks[0].instructions[0], "(zero_extend:SI (mem:QI"))
        << cfg.FormatSummary();
  }
}

TEST_F(InvertFinalScanInsnTest,
       RestoreLiveDiPairSubregMultiCallCallerSaveRestorePositiveAndNegative) {
  // Mirrors `caller-save.c:455-467` + `final.c:1928-1946`: a caller-saved
  // `DImode` pair `($8,$9)` saved once before call #1 and restored after BOTH
  // call #1 and call #2 without a second save stays live backward across call
  // #2 so an `SImode` read of `$9` before call #2 is wrapped in
  // `(subreg:SI (reg:DI 8 t0) 1)` (positive). When only one word (`$9`, not
  // `$8`) is restored after call #2, call #2 kills the pair backward so `$9`
  // before call #2 stays bare `(reg:SI 9 t1)` (negative).
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-Wa,-g"}};
  RtlSidebandState sb;
  sb.frame_size_bytes = 64;
  sb.outgoing_args_size = 16;
  sb.frame_pointer_needed = false;
  sb.saved_gpr_regnos = {31};
  sb.is_leaf_function = false;

  auto run_case = [&](bool restore_both_after_call2) {
    std::vector<std::string> lines = {
        "lw\t$8,0($4)",
        "lw\t$9,4($4)",
        "sw\t$8,24($29)",
        "sw\t$9,28($29)",
        ".set\tnoreorder",
        "jal\tcallee1",
        "nop",
        ".set\treorder",
        "lw\t$8,24($29)",
        "lw\t$9,28($29)",
        "move\t$4,$9",
        ".set\tnoreorder",
        "jal\tcallee2",
        "nop",
        ".set\treorder",
    };
    if (restore_both_after_call2) {
      lines.push_back("lw\t$8,24($29)");
    }
    lines.push_back("lw\t$9,28($29)");
    lines.push_back("addu\t$3,$23,$9");
    lines.push_back("sltu\t$4,$3,$9");
    lines.push_back("addu\t$2,$22,$8");
    lines.push_back("addu\t$2,$2,$4");
    return InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof);
  };

  const RtlControlFlowGraph pos = run_case(/*restore_both_after_call2=*/true);
  const std::string pos_s = pos.FormatSummary();
  EXPECT_TRUE(absl::StrContains(pos_s, "(set (reg:SI 4 a0) (subreg:SI (reg:DI 8 t0) 1))")) << pos_s;

  const RtlControlFlowGraph neg = run_case(/*restore_both_after_call2=*/false);
  const std::string neg_s = neg.FormatSummary();
  EXPECT_FALSE(absl::StrContains(neg_s, "(set (reg:SI 4 a0) (subreg:SI (reg:DI 8 t0) 1))"))
      << neg_s;
}

TEST_F(InvertFinalScanInsnTest,
       UpgradeDivModAllocatesFreeGprAndSiCmpDelaySlotKeepsBareDestPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // 1. `config/mips/mips.md:1285-1369` + `local-alloc.c:1240-1300, 1798-1864,
  //    2101-2182`: at `-O2`, `div` allocates the lowest free allocatable GPR
  //    (starting at `$2 v0`, skipping `$2 v0` to `$3 v1` when `$2 v0` is live
  //    across the `divmodsi4`, never fixed `$1 at`) for the unused `operands[3]`
  //    remainder arm; `rem` ties its unused `operands[0]` quotient arm to a dying
  //    input (`lhs`, then `rhs`) before falling back to `find_free_reg`.
  auto run_divmod = [&](const std::string& op_insn, bool v0_live_across) {
    RtlSidebandState sb;
    sb.frame_size_bytes = 0;
    sb.is_leaf_function = true;
    std::vector<std::string> lines = {
        "addu\t$2,$4,1",
        op_insn,
    };
    if (v0_live_across) {
      lines.push_back("addu\t$2,$2,$7");
    } else {
      lines.push_back("move\t$2,$7");
    }
    return InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof);
  };
  const std::string dm_free_s =
      run_divmod("div\t$7,$5,$6", /*v0_live_across=*/false).FormatSummary();
  EXPECT_TRUE(absl::StrContains(dm_free_s, "(set (reg:SI 2 v0) (mod:SI")) << dm_free_s;
  EXPECT_TRUE(absl::StrContains(dm_free_s, "REG_UNUSED (reg:SI 2 v0)")) << dm_free_s;
  EXPECT_FALSE(absl::StrContains(dm_free_s, "(reg:SI 1 at)")) << dm_free_s;

  const std::string dm_busy_s =
      run_divmod("div\t$7,$5,$6", /*v0_live_across=*/true).FormatSummary();
  EXPECT_TRUE(absl::StrContains(dm_busy_s, "(set (reg:SI 3 v1) (mod:SI")) << dm_busy_s;
  EXPECT_TRUE(absl::StrContains(dm_busy_s, "REG_UNUSED (reg:SI 3 v1)")) << dm_busy_s;
  EXPECT_FALSE(absl::StrContains(dm_busy_s, "(reg/i:SI 3 v1)")) << dm_busy_s;
  EXPECT_FALSE(absl::StrContains(dm_busy_s, "2 v0) (mod:SI")) << dm_busy_s;
  EXPECT_FALSE(absl::StrContains(dm_busy_s, "(reg:SI 1 at)")) << dm_busy_s;

  const std::string rem_dying_s =
      run_divmod("rem\t$7,$5,$6", /*v0_live_across=*/false).FormatSummary();
  EXPECT_TRUE(absl::StrContains(rem_dying_s, "(set (reg:SI 5 a1) (div:SI")) << rem_dying_s;
  EXPECT_TRUE(absl::StrContains(rem_dying_s, "REG_UNUSED (reg:SI 5 a1)")) << rem_dying_s;
  EXPECT_FALSE(absl::StrContains(rem_dying_s, "(reg:SI 1 at)")) << rem_dying_s;

  // ABI guard (`mips.c:compute_frame_size`): on a leaf function with zero saved
  // callee-saved GPRs, when caller-saved `2..15` are all busy across `div`,
  // unsaved `$16 s0..$23 s7` must be skipped in favor of caller-saved `$24 t8`.
  {
    RtlSidebandState sb_leaf;
    sb_leaf.frame_size_bytes = 0;
    sb_leaf.is_leaf_function = true;
    const std::vector<std::string> busy_lines = {
        "li\t$2,2",        "li\t$3,3",        "li\t$8,8",        "li\t$9,9",
        "li\t$10,10",      "li\t$11,11",      "li\t$12,12",      "li\t$13,13",
        "li\t$14,14",      "li\t$15,15",      "div\t$7,$5,$6",   "addu\t$2,$2,$3",
        "addu\t$2,$2,$4",  "addu\t$2,$2,$5",  "addu\t$2,$2,$6",  "addu\t$2,$2,$7",
        "addu\t$2,$2,$8",  "addu\t$2,$2,$9",  "addu\t$2,$2,$10", "addu\t$2,$2,$11",
        "addu\t$2,$2,$12", "addu\t$2,$2,$13", "addu\t$2,$2,$14", "addu\t$2,$2,$15",
    };
    const std::string busy_s =
        InvertFinalScanInsnLinesToCfg(busy_lines, sb_leaf, {}, {}, &o2_prof).FormatSummary();
    EXPECT_TRUE(absl::StrContains(busy_s, "(set (reg:SI 24 t8) (mod:SI")) << busy_s;
    EXPECT_TRUE(absl::StrContains(busy_s, "REG_UNUSED (reg:SI 24 t8)")) << busy_s;
    EXPECT_FALSE(absl::StrContains(busy_s, "16 s0")) << busy_s;
  }

  // 2. `optabs.c:emit_cmp_insn` / `expmed.c:emit_store_flag` + `mips.md:4520-5050`:
  //    `sltu` in a delay-slot `SEQUENCE` keeps a bare `(reg:SI 4 a0)` dest even
  //    when `$a0:$a1` is live as a `DImode` pair, while still wrapping live
  //    `DImode`-pair sources in `(subreg:SI (reg:DI ...) 1)`.
  RtlSidebandState sb2;
  sb2.frame_size_bytes = 0;
  sb2.is_leaf_function = true;
  const std::vector<std::string> cmp_lines = {
      "xor\t$4,$6,$4", "xor\t$5,$7,$5", ".set\tnoreorder", "bne\t$6,$8,$L2", "sltu\t$4,$7,$9",
      ".set\treorder", "move\t$2,$4",   ".set\tnoreorder", "j\t$31",         "nop",
      ".set\treorder", "$L2:",          "xor\t$2,$4,$6",   "xor\t$3,$5,$7",
  };
  const std::string cmp_s =
      InvertFinalScanInsnLinesToCfg(cmp_lines, sb2, {}, {}, &o2_prof).FormatSummary();
  EXPECT_TRUE(absl::StrContains(cmp_s, "(set (reg:SI 4 a0) (ltu:SI")) << cmp_s;
  EXPECT_FALSE(absl::StrContains(cmp_s, "(set (subreg:SI (reg:DI 4 a0) 0) (ltu:SI")) << cmp_s;
}

TEST_F(InvertFinalScanInsnTest,
       RestoreAlterSubregMixedSiAndDiLowWordAluOperandsPositiveAndNegative) {
  // Mirrors `final.c:1928-1946, 2095-2107` (`alter_subreg`):
  // 1. Positive: a binary `SImode` ALU op mixing a plain `SImode` operand (`$s1`)
  //    with a `DImode` low-word operand (`$t1` from `(reg:DI 8 t0)`) wraps only
  //    the `DImode` low word in `(subreg:SI (reg:DI 8 t0) 1)`, even when `(reg:DI 8 t0)`
  //    is still read as `DImode` afterward (or when the insn overwrites `hi_r`).
  // 2. Negative: when `hi_r` (`$t0`) is subsequently read as a bare non-`DImode`
  //    register, the low-word operand must NOT be wrapped in `(subreg:SI (reg:DI 8 t0) 1)`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  RtlSidebandState sb;
  sb.frame_size_bytes = 0;
  sb.is_leaf_function = true;

  const std::vector<std::string> pos_lines = {
      "ld\t$8,0($4)",  "ld\t$2,8($4)",   "addu\t$17,$17,$9", "sd\t$8,0($5)",
      "sw\t$17,0($6)", "addu\t$2,$9,$3", "j\t$31",           "nop",
  };
  const std::string pos_s =
      InvertFinalScanInsnLinesToCfg(pos_lines, sb, {}, {}, &o2_prof).FormatSummary();
  EXPECT_TRUE(absl::StrContains(
      pos_s, "(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (subreg:SI (reg:DI 8 t0) 1)))"))
      << pos_s;
  EXPECT_TRUE(absl::StrContains(
      pos_s,
      "(set (reg/i:SI 2 v0) (plus:SI (subreg:SI (reg:DI 8 t0) 1) (subreg:SI (reg:DI 2 v0) 1)))"))
      << pos_s;

  const std::vector<std::string> neg_lines = {
      "ld\t$8,0($4)", "addu\t$17,$17,$9", "addu\t$2,$8,$6", "sw\t$17,0($5)", "j\t$31", "nop",
  };
  const std::string neg_s =
      InvertFinalScanInsnLinesToCfg(neg_lines, sb, {}, {}, &o2_prof).FormatSummary();
  EXPECT_TRUE(
      absl::StrContains(neg_s, "(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (reg:SI 9 t1)))"))
      << neg_s;
  EXPECT_FALSE(absl::StrContains(neg_s, "(subreg:SI (reg:DI 8 t0) 1)")) << neg_s;
}

TEST_F(InvertFinalScanInsnTest,
       NarrowDuplicateSubwordLoadAndFallthroughVolatileBarrierAttribution) {
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips1"}};
  const CompilationProfile o1_no_dbr_prof{.optimize_level = 1,
                                          .c_flags = {"-O1", "-mips1", "-fno-delayed-branch"}};
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile o2_mips2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  RtlSidebandState sb;
  sb.frame_size_bytes = 0;
  sb.is_leaf_function = true;

  // Part 1 (`reorg.c:2010, 2018-2038, 2050-2120, 3349-3361, 3675-3730`;
  // `mips.md:3364, 3416`):
  // an unfilled branch followed by an `own_fallthrough` or `own_target` block
  // starting with an identical unclobbered non-self-clobbering `lbu` narrows
  // the duplicate load under `RunsDbrSchedule` (positives); `-fno-delayed-branch`,
  // self-clobbering `lbu $8, 0($8)`, or an intervening store stays
  // `zero_extend:SI` (negatives).
  {
    const std::vector<std::string> pos_lines = {
        "lbu\t$8,0($4)", "beq\t$5,$0,$L2", "lbu\t$8,0($4)", "addu\t$2,$8,$6", "$L2:", "j\t$31",
    };
    const RtlControlFlowGraph pos = InvertFinalScanInsnLinesToCfg(pos_lines, sb, {}, {}, &o1_prof);
    ASSERT_GE(pos.rpo_blocks.size(), 2u) << pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[1].instructions[0], "(set (reg:QI 8 t0) (mem:QI"))
        << pos.FormatSummary();

    const RtlControlFlowGraph neg_no_dbr =
        InvertFinalScanInsnLinesToCfg(pos_lines, sb, {}, {}, &o1_no_dbr_prof);
    ASSERT_GE(neg_no_dbr.rpo_blocks.size(), 2u) << neg_no_dbr.FormatSummary();
    EXPECT_TRUE(
        absl::StrContains(neg_no_dbr.rpo_blocks[1].instructions[0], "(zero_extend:SI (mem:QI"))
        << neg_no_dbr.FormatSummary();
  }
  {
    // Negative (`reorg.c:2018-2038`): self-clobbering `lbu $8, 0($8)` must NOT
    // be narrowed as redundant.
    const std::vector<std::string> self_clobber_lines = {
        "lbu\t$8,0($8)", "beq\t$5,$0,$L2", "lbu\t$8,0($8)", "addu\t$2,$8,$6", "$L2:", "j\t$31",
    };
    const RtlControlFlowGraph neg_self =
        InvertFinalScanInsnLinesToCfg(self_clobber_lines, sb, {}, {}, &o1_prof);
    ASSERT_GE(neg_self.rpo_blocks.size(), 2u) << neg_self.FormatSummary();
    EXPECT_TRUE(
        absl::StrContains(neg_self.rpo_blocks[1].instructions[0], "(zero_extend:SI (mem:QI"))
        << neg_self.FormatSummary();
  }
  {
    // Positive (`reorg.c:3694, 3726`): `own_target` conditional branch narrows
    // duplicate `lbu` at `target_b`.
    const std::vector<std::string> own_target_lines = {
        "lbu\t$8,0($4)", "beq\t$5,$0,$L2", "addu\t$2,$8,$6", "j\t$31",
        "$L2:",          "lbu\t$8,0($4)",  "addu\t$2,$8,$7", "j\t$31",
    };
    const RtlControlFlowGraph pos_tgt =
        InvertFinalScanInsnLinesToCfg(own_target_lines, sb, {}, {}, &o1_prof);
    ASSERT_GE(pos_tgt.rpo_blocks.size(), 3u) << pos_tgt.FormatSummary();
    EXPECT_TRUE(
        absl::StrContains(pos_tgt.rpo_blocks[2].instructions[0], "(set (reg:QI 8 t0) (mem:QI"))
        << pos_tgt.FormatSummary();
  }
  {
    const std::vector<std::string> neg_lines = {
        "lbu\t$8,0($4)",  "sw\t$6,0($5)", "beq\t$5,$0,$L2", "lbu\t$8,0($4)",
        "addu\t$2,$8,$6", "$L2:",         "j\t$31",
    };
    const RtlControlFlowGraph neg = InvertFinalScanInsnLinesToCfg(neg_lines, sb, {}, {}, &o1_prof);
    ASSERT_GE(neg.rpo_blocks.size(), 2u) << neg.FormatSummary();
    EXPECT_TRUE(absl::StrContains(neg.rpo_blocks[1].instructions[0], "(zero_extend:SI (mem:QI"))
        << neg.FormatSummary();
  }

  // Part 2 (`reorg.c:631-640, 715-718, 3316-3460, 3675-3730`):
  // an unfilled conditional branch or unconditional jump whose `own_fallthrough`
  // or `own_target` starts with a unique non-stack `MEM` ahead of a
  // non-conflicting eligible register `SET` marks that `MEM` volatile (`mem/v:`)
  // (positives); stack-frame `MEM`s or `-mips1` opposite-live defs do NOT
  // receive `mem/v:` (negatives).
  {
    const std::vector<std::string> pos_lines = {
        "beq\t$4,$0,$L2", "lw\t$8,0($5)", "li\t$9,7",    "addu\t$2,$8,$9",
        "j\t$31",         "$L2:",         "move\t$2,$0", "j\t$31",
    };
    const RtlControlFlowGraph pos = InvertFinalScanInsnLinesToCfg(pos_lines, sb, {}, {}, &o2_prof);
    ASSERT_GE(pos.rpo_blocks.size(), 2u) << pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[1].instructions[0], "(mem/v:SI"))
        << pos.FormatSummary();
  }
  {
    // Positive (`reorg.c:3694, 3726`): conditional branch `own_target` with
    // `$9` live at `ft_b` marks `target_b`'s `MEM` volatile under `-mips2`
    // (`eligible_for_annul_false`), but NOT under `-mips1`.
    const std::vector<std::string> own_target_cond_lines = {
        "beq\t$4,$0,$L2", "move\t$2,$9", "j\t$31",         "$L2:",
        "lw\t$8,0($5)",   "li\t$9,7",    "addu\t$2,$8,$9", "j\t$31",
    };
    const RtlControlFlowGraph pos_mips2 =
        InvertFinalScanInsnLinesToCfg(own_target_cond_lines, sb, {}, {}, &o2_mips2_prof);
    ASSERT_GE(pos_mips2.rpo_blocks.size(), 3u) << pos_mips2.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos_mips2.rpo_blocks[2].instructions[0], "(mem/v:SI"))
        << pos_mips2.FormatSummary();

    const RtlControlFlowGraph neg_mips1 =
        InvertFinalScanInsnLinesToCfg(own_target_cond_lines, sb, {}, {}, &o2_prof);
    EXPECT_FALSE(absl::StrContains(neg_mips1.FormatSummary(), "mem/v:"))
        << neg_mips1.FormatSummary();
  }
  {
    // Positive (`reorg.c:3675-3698`): unfilled unconditional jump `own_target`
    // (`condition == const_true_rtx`) marks `target_b`'s unique non-stack `MEM`
    // volatile without needing an `opposite_needed` check.
    const std::vector<std::string> own_target_uncond_lines = {
        "j\t$L2", "nop",          "$L3:",     "move\t$2,$0",    "j\t$31",
        "$L2:",   "lw\t$8,0($5)", "li\t$9,7", "addu\t$2,$8,$9", "j\t$31",
    };
    const RtlControlFlowGraph pos_uncond =
        InvertFinalScanInsnLinesToCfg(own_target_uncond_lines, sb, {}, {}, &o2_prof);
    EXPECT_TRUE(absl::StrContains(pos_uncond.FormatSummary(), "(mem/v:SI"))
        << pos_uncond.FormatSummary();
  }
  {
    const std::vector<std::string> neg_stack_lines = {
        "beq\t$4,$0,$L2", "lw\t$8,16($29)", "li\t$9,7",    "addu\t$2,$8,$9",
        "j\t$31",         "$L2:",           "move\t$2,$0", "j\t$31",
    };
    const RtlControlFlowGraph neg_stack =
        InvertFinalScanInsnLinesToCfg(neg_stack_lines, sb, {}, {}, &o2_prof);
    EXPECT_FALSE(absl::StrContains(neg_stack.FormatSummary(), "mem/v:"))
        << neg_stack.FormatSummary();
  }
  {
    const std::vector<std::string> neg_live_lines = {
        "beq\t$4,$0,$L2", "lw\t$8,0($5)", "li\t$9,7",    "addu\t$2,$8,$9",
        "j\t$31",         "$L2:",         "move\t$2,$9", "j\t$31",
    };
    const RtlControlFlowGraph neg_live =
        InvertFinalScanInsnLinesToCfg(neg_live_lines, sb, {}, {}, &o2_prof);
    EXPECT_FALSE(absl::StrContains(neg_live.FormatSummary(), "mem/v:")) << neg_live.FormatSummary();
  }
}

TEST(InvertFinalScanInsnUnitTest, AttributeBackwardScanVolatileBarrierMemsPositiveAndNegative) {
  // Mirrors `reorg.c:320, 625, 712-718, 2901-2955` + `jump.c:1978, 2371-2534` +
  // `config/mips/mips.md:79-82, 130-133`:
  // Case 1 (head-conflicting `SEQUENCE` with `$sp` alias copy): when
  // `sw $5,0($4)` is the unique non-stack `MEM` skipped between an earlier
  // eligible non-memory candidate `addu $2,$6,$7` and a branch `bne $25,$0`
  // whose slot `addiu $25,$25,7` conflicts with the branch head, `sw $5,0($4)`
  // must be attributed `mem/v` (positive), while adding a second non-stack `MEM`
  // or removing the blocked candidate suppresses `/v` (negatives).
  const CompilationProfile o1_mips2_prof{.optimize_level = 1,
                                         .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o1_mips1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips1"}};
  RtlSidebandState sb;
  sb.is_leaf_function = true;
  sb.frame_size_bytes = 0;
  {
    const std::vector<std::string> pos_head_conflict = {
        "addu\t$2,$6,$7",  "sw\t$5,0($4)",     "move\t$24,$29", "lw\t$25,0($24)", ".set\tnoreorder",
        "bne\t$25,$0,$L2", "addiu\t$25,$25,7", ".set\treorder", "li\t$25,9",      "$L2:",
        "j\t$31",
    };
    const RtlControlFlowGraph pos =
        InvertFinalScanInsnLinesToCfg(pos_head_conflict, sb, {}, {}, &o1_mips2_prof);
    EXPECT_TRUE(absl::StrContains(pos.FormatSummary(), "(set (mem/v:SI (reg:SI 4 a0))"))
        << pos.FormatSummary();
  }
  {
    const std::vector<std::string> neg_two_mems = {
        "addu\t$2,$6,$7",
        "sw\t$5,0($4)",
        "sw\t$5,4($4)",
        "move\t$24,$29",
        "lw\t$25,0($24)",
        ".set\tnoreorder",
        "bne\t$25,$0,$L2",
        "addiu\t$25,$25,7",
        ".set\treorder",
        "li\t$25,9",
        "$L2:",
        "j\t$31",
    };
    const RtlControlFlowGraph neg =
        InvertFinalScanInsnLinesToCfg(neg_two_mems, sb, {}, {}, &o1_mips2_prof);
    EXPECT_FALSE(absl::StrContains(neg.FormatSummary(), "mem/v:")) << neg.FormatSummary();
  }
  {
    const std::vector<std::string> neg_no_candidate = {
        "sw\t$5,0($4)",    "move\t$24,$29",   "lw\t$25,0($24)",
        ".set\tnoreorder", "bne\t$25,$0,$L2", "addiu\t$25,$25,7",
        ".set\treorder",   "li\t$25,9",       "$L2:",
        "j\t$31",
    };
    const RtlControlFlowGraph neg =
        InvertFinalScanInsnLinesToCfg(neg_no_candidate, sb, {}, {}, &o1_mips2_prof);
    EXPECT_FALSE(absl::StrContains(neg.FormatSummary(), "mem/v:")) << neg.FormatSummary();
  }

  // Case 2 (cross-jumped unconditional jump `SEQUENCE` whose delay slot matches
  // the trailing insn of `target_b - 1`): under `-mips1`, `lw` is ineligible for
  // delay slots (`mips.md:130-133`), so the unique non-stack `lw` blocking an
  // earlier eligible `xor` gets `mem/v` with any `REG_EQUIV (mem ...)` stripped
  // (positive), whereas a non-matching `target_b - 1` tail does not (negative).
  auto make_xjump_lines = [](bool matching_tail) {
    return std::vector<std::string>{
        "beq\t$4,$0,$L3", "xor\t$8,$6,$7",
        "lw\t$2,0($5)",   ".set\tnoreorder",
        "j\t$L4",         "addu\t$2,$2,$8",
        ".set\treorder",  "$L3:",
        "lw\t$2,4($5)",   matching_tail ? "addu\t$2,$2,$8" : "subu\t$2,$2,$8",
        "$L4:",           "j\t$31",
    };
  };
  {
    const RtlControlFlowGraph pos = InvertFinalScanInsnLinesToCfg(
        make_xjump_lines(/*matching_tail=*/true), sb, {}, {}, &o1_mips1_prof);
    ASSERT_GE(pos.rpo_blocks.size(), 2u) << pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos.rpo_blocks[1].instructions[1], "(mem/v:SI (reg:SI 5 a1))"))
        << pos.FormatSummary();
    EXPECT_FALSE(absl::StrContains(pos.rpo_blocks[1].instructions[1], "REG_EQUIV"))
        << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg = InvertFinalScanInsnLinesToCfg(
        make_xjump_lines(/*matching_tail=*/false), sb, {}, {}, &o1_mips1_prof);
    EXPECT_FALSE(absl::StrContains(neg.FormatSummary(), "mem/v:")) << neg.FormatSummary();
  }
  // Case 2 negative (`toplev.c:3140` `jump2` before `toplev.c:3167` `reorg`):
  // an intervening matching eligible insn (or matching ineligible stack load)
  // between the non-stack `MEM` and `j $L4` refutes Case 2 cross-jump and must
  // NOT mark the `MEM` volatile.
  {
    const std::vector<std::string> neg_matching_intervening_eligible = {
        "beq\t$4,$0,$L3", "xor\t$8,$6,$7",  "lw\t$2,0($5)",  "addiu\t$9,$9,1", ".set\tnoreorder",
        "j\t$L4",         "addu\t$2,$2,$8", ".set\treorder", "$L3:",           "lw\t$2,4($5)",
        "addiu\t$9,$9,1", "addu\t$2,$2,$8", "$L4:",          "j\t$31",
    };
    const RtlControlFlowGraph neg = InvertFinalScanInsnLinesToCfg(neg_matching_intervening_eligible,
                                                                  sb, {}, {}, &o1_mips1_prof);
    EXPECT_FALSE(absl::StrContains(neg.FormatSummary(), "mem/v:")) << neg.FormatSummary();
  }
  {
    const std::vector<std::string> neg_matching_intervening_stack_load = {
        "beq\t$4,$0,$L3", "xor\t$8,$6,$7",  "lw\t$2,0($5)",  "lw\t$9,0($29)", ".set\tnoreorder",
        "j\t$L4",         "addu\t$2,$2,$8", ".set\treorder", "$L3:",          "lw\t$2,4($5)",
        "lw\t$9,0($29)",  "addu\t$2,$2,$8", "$L4:",          "j\t$31",
    };
    const RtlControlFlowGraph neg = InvertFinalScanInsnLinesToCfg(
        neg_matching_intervening_stack_load, sb, {}, {}, &o1_mips1_prof);
    EXPECT_FALSE(absl::StrContains(neg.FormatSummary(), "mem/v:")) << neg.FormatSummary();
  }

  // Case 3 (unfilled `JUMP_INSN` / `(return)` backward scan, `reorg.c:2901-2955`):
  // positive: unfilled `bne $25,$0,$L2` and unfilled `j $31` whose backward
  // scan skips a unique non-stack `MEM` to an eligible non-memory candidate
  // mark that `MEM` `/v`; negative: a closer eligible insn wasn't blocked so
  // the earlier `MEM` stays non-volatile.
  {
    const std::vector<std::string> pos_unfilled_branch = {
        "addu\t$2,$6,$7", "lw\t$25,0($4)", "bne\t$25,$0,$L2", "li\t$2,1", "$L2:", "j\t$31",
    };
    const RtlControlFlowGraph pos =
        InvertFinalScanInsnLinesToCfg(pos_unfilled_branch, sb, {}, {}, &o1_mips2_prof);
    EXPECT_TRUE(absl::StrContains(pos.FormatSummary(), "(mem/v:SI (reg:SI 4 a0))"))
        << pos.FormatSummary();
  }
  {
    const std::vector<std::string> neg_unfilled_branch_closer_eligible = {
        "addu\t$2,$6,$7", "lw\t$25,0($4)", "addiu\t$8,$8,1", "bne\t$25,$0,$L2",
        "li\t$2,1",       "$L2:",          "j\t$31",
    };
    const RtlControlFlowGraph neg = InvertFinalScanInsnLinesToCfg(
        neg_unfilled_branch_closer_eligible, sb, {}, {}, &o1_mips2_prof);
    EXPECT_FALSE(absl::StrContains(neg.FormatSummary(), "mem/v:")) << neg.FormatSummary();
  }
  {
    const std::vector<std::string> pos_unfilled_return = {
        "addu\t$2,$6,$7",
        "lw\t$8,0($4)",
        "j\t$31",
    };
    const RtlControlFlowGraph pos =
        InvertFinalScanInsnLinesToCfg(pos_unfilled_return, sb, {}, {}, &o1_mips1_prof);
    EXPECT_TRUE(absl::StrContains(pos.FormatSummary(), "(mem/v:SI (reg:SI 4 a0))"))
        << pos.FormatSummary();
  }

  // Case 4 (unfilled mid-block `CALL_INSN`, `config/mips/mips.md:135-138`):
  // positive under `!abicalls` (both direct call under `-mips1` and indirect
  // register call under `-mips2`); negative under `-mabicalls` and when a
  // closer eligible insn wasn't blocked.
  {
    RtlSidebandState non_leaf_sb;
    non_leaf_sb.is_leaf_function = false;
    non_leaf_sb.frame_size_bytes = 24;
    const CompilationProfile abicalls_prof{
        .optimize_level = 1, .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-mabicalls"}};
    const std::vector<std::string> call_lines = {
        "addu\t$4,$6,$7",
        "lw\t$25,0($5)",
        "jal\t$31,$25",
        "addu\t$2,$2,$0",
    };
    const RtlControlFlowGraph pos =
        InvertFinalScanInsnLinesToCfg(call_lines, non_leaf_sb, {}, {}, &o1_mips2_prof);
    EXPECT_TRUE(absl::StrContains(pos.FormatSummary(), "(mem/v:SI (reg:SI 5 a1))"))
        << pos.FormatSummary();

    const RtlControlFlowGraph neg_abi =
        InvertFinalScanInsnLinesToCfg(call_lines, non_leaf_sb, {}, {}, &abicalls_prof);
    EXPECT_FALSE(absl::StrContains(neg_abi.FormatSummary(), "mem/v:")) << neg_abi.FormatSummary();

    const std::vector<std::string> neg_closer_call_lines = {
        "addu\t$4,$6,$7", "lw\t$25,0($5)", "addiu\t$8,$8,1", "jal\t$31,$25", "addu\t$2,$2,$0",
    };
    const RtlControlFlowGraph neg_closer =
        InvertFinalScanInsnLinesToCfg(neg_closer_call_lines, non_leaf_sb, {}, {}, &o1_mips2_prof);
    EXPECT_FALSE(absl::StrContains(neg_closer.FormatSummary(), "mem/v:"))
        << neg_closer.FormatSummary();
  }

  // Case 5 (multi-`MEM` `$sp`-alias pattern): when `move $24,$29` aliases `$sp`
  // and a folded `movstrsi` copies from non-stack `0($4)` into `$sp`-alias
  // `0($24)`, `MarkFirstNonStackMemVolatile` must mark ONLY `(mem/v:BLK (reg:SI 4 a0))`
  // volatile and keep the `$sp`-alias destination `(mem:BLK (reg:SI 24 t8))` non-volatile.
  {
    const std::vector<std::string> multi_mem_sp_alias = {
        "addu\t$2,$6,$7", "move\t$24,$29",  "lwl\t$8,0($4)", "lwr\t$8,3($4)",
        "swl\t$8,0($24)", "swr\t$8,3($24)", "j\t$31",
    };
    const RtlControlFlowGraph pos =
        InvertFinalScanInsnLinesToCfg(multi_mem_sp_alias, sb, {}, {}, &o1_mips2_prof);
    EXPECT_TRUE(absl::StrContains(pos.FormatSummary(), "(mem:BLK (reg:SI 24 t8))"))
        << pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos.FormatSummary(), "(mem/v:BLK (reg:SI 4 a0))"))
        << pos.FormatSummary();
    EXPECT_FALSE(absl::StrContains(pos.FormatSummary(), "(mem/v:BLK (reg:SI 24 t8))"))
        << pos.FormatSummary();
  }
}

class InvertFinalScanInsnRoundTripTest : public ::testing::TestWithParam<RoundTripTestCase> {
 protected:
  static void SetUpTestSuite() {
    ctx = new gcc_harness::GccContext();
    hooks = new gcc_harness::FunctionHooks(ctx);
    provider = new ProductionFinalScanInsnInverseProvider();
    verifier = new gcc_harness::RightInverseVerifier(ctx, hooks, provider);
  }

  static void TearDownTestSuite() {
    delete verifier;
    delete provider;
    delete hooks;
    delete ctx;
  }

  static gcc_harness::GccContext* ctx;
  static gcc_harness::FunctionHooks* hooks;
  static ProductionFinalScanInsnInverseProvider* provider;
  static gcc_harness::RightInverseVerifier* verifier;
};

gcc_harness::GccContext* InvertFinalScanInsnRoundTripTest::ctx = nullptr;
gcc_harness::FunctionHooks* InvertFinalScanInsnRoundTripTest::hooks = nullptr;
ProductionFinalScanInsnInverseProvider* InvertFinalScanInsnRoundTripTest::provider = nullptr;
gcc_harness::RightInverseVerifier* InvertFinalScanInsnRoundTripTest::verifier = nullptr;

TEST_P(InvertFinalScanInsnRoundTripTest, RoundTrip2480Cases) {
  const RoundTripTestCase& tc = GetParam();
  const absl::StatusOr<const gcc_harness::FunctionCompilationTrace*> cached_trace =
      gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
  ASSERT_TRUE(cached_trace.ok()) << tc.test_name << ": " << cached_trace.status();
  const gcc_harness::FunctionCompilationTrace& trace = **cached_trace;

  ctx->BeginFunction("harness_func");
  hooks->ApplyCompilationProfile(trace.stage0_input.profile);
  regclass_init();

  bool found_snapshot = false;
  for (const auto& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id != gcc_harness::SubfunctionId::kFinalScanInsn) {
      continue;
    }
    found_snapshot = true;
    const auto res = verifier->VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << "Test case: " << tc.test_name << "\nDiff:\n"
                             << res.diff_detail << "\nExpected asm:\n"
                             << res.expected_summary;
  }
  EXPECT_TRUE(found_snapshot) << "Missing kFinalScanInsn snapshot for " << tc.test_name;
}

TEST(InvertFinalScanInsnUnitTest, RecoversExplicitConstZeroNopDelaySlotPositiveAndNegative) {
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o0_mips2{.optimize_level = 0,
                                    .c_flags = {"-O0", "-mips2", "-mcpu=r4000"}};
  RtlSidebandState sideband;
  sideband.is_leaf_function = true;
  sideband.frame_pointer_needed = true;

  // Positive: under `-O2`, an unfilled `bne` followed by an unblocked
  // own-fallthrough `li $2, 9000` (with `$2` dead at `$L2` and no earlier
  // matching `li $2, 9000`) recovers `(sequence [(jump_insn ...) (insn (const_int 0))])`.
  const std::vector<std::string> pos_lines = {
      "slt\t$3,$2,9001", "bne\t$3,$0,$L2", "li\t$2,0x00002328", "sw\t$2,8($30)", "$L2:",
      "sw\t$0,4($30)",   "j\t$31",
  };
  const RtlControlFlowGraph pos =
      InvertFinalScanInsnLinesToCfg(pos_lines, sideband, {}, {}, &o2_mips2);
  ASSERT_GE(pos.rpo_blocks.size(), 3u) << pos.FormatSummary();
  EXPECT_NE(pos.rpo_blocks[0].instructions.back().find("(insn (const_int 0))"), std::string::npos)
      << pos.FormatSummary();

  // Negative 1: under `-O0` (`!RunsDbrSchedule`), `bne` is NOT wrapped.
  const RtlControlFlowGraph neg_o0 =
      InvertFinalScanInsnLinesToCfg(pos_lines, sideband, {}, {}, &o0_mips2);
  ASSERT_GE(neg_o0.rpo_blocks.size(), 3u) << neg_o0.FormatSummary();
  EXPECT_EQ(neg_o0.rpo_blocks[0].instructions.back().find("(insn (const_int 0))"),
            std::string::npos)
      << neg_o0.FormatSummary();

  // Negative 2 (`reorg.c:2064-2135, 3865`): when an earlier non-annulled
  // `SEQUENCE` in the same label-free run already executes `li $10, 27`, the
  // unfilled `bne` was cleared by `relax_delay_slots` rather than a `nop`.
  const std::vector<std::string> redundant_lines = {
      ".set\tnoreorder",
      "beq\t$2,$0,$L3",
      "li\t$10,0x0000001b",
      ".set\treorder",
      "lh\t$2,0($16)",
      "bne\t$17,$2,$L2",
      "li\t$10,0x0000001b",
      "addu\t$10,$10,3",
      "$L2:",
      "li\t$10,0x0000001b",
      "$L3:",
      "addu\t$10,$10,3",
      "j\t$31",
  };
  const RtlControlFlowGraph neg_red =
      InvertFinalScanInsnLinesToCfg(redundant_lines, sideband, {}, {}, &o2_mips2);
  ASSERT_GE(neg_red.rpo_blocks.size(), 3u) << neg_red.FormatSummary();
  EXPECT_EQ(neg_red.rpo_blocks[1].instructions.back().find("(insn (const_int 0))"),
            std::string::npos)
      << neg_red.FormatSummary();

  // Negative 3 (`stmt.c:547-560, reorg.c:2901-2955`): an unlabeled block `B1`
  // or a block with an intervening `CALL_INSN` before the unfilled branch
  // cannot pull an `emit_nop()` `(const_int 0)` into its delay slot.
  const std::vector<std::string> call_barrier_lines = {
      "jal\t__callee_0", "move\t$4,$2", "bltz\t$4,$L2",  "li\t$2,0x0000001b",
      "sw\t$2,8($30)",   "$L2:",        "sw\t$0,4($30)", "j\t$31",
  };
  const RtlControlFlowGraph neg_call =
      InvertFinalScanInsnLinesToCfg(call_barrier_lines, sideband, {}, {}, &o2_mips2);
  ASSERT_GE(neg_call.rpo_blocks.size(), 3u) << neg_call.FormatSummary();
  EXPECT_EQ(neg_call.rpo_blocks[0].instructions.back().find("(insn (const_int 0))"),
            std::string::npos)
      << neg_call.FormatSummary();
}

TEST(InvertFinalScanInsnUnitTest,
     NopSlotRecoveryAsymmetricRedundancyUncondJumpAndOppositeLoop2Kill) {
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o2_mips1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  RtlSidebandState sideband;
  sideband.is_leaf_function = true;
  sideband.frame_pointer_needed = true;

  // 1. Asymmetric `insn_sets_resource_p` (`reorg.c:2040-2136`): a WAR read
  //    `addu $17,$16,$4` does NOT stop `redundant_insn` from seeing earlier
  //    `li $16, 27` (so NO `nop` slot), whereas `addu $16,$16,$4` SETS `$16`
  //    and DOES stop it (so `(insn (const_int 0))` IS recovered).
  {
    const std::vector<std::string> war_lines = {
        "li\t$16,27", "addu\t$17,$16,$4", "bne\t$17,$0,$L2", "li\t$16,27", "sw\t$16,8($30)",
        "$L2:",       "sw\t$0,4($30)",    "j\t$31",
    };
    const RtlControlFlowGraph war_cfg =
        InvertFinalScanInsnLinesToCfg(war_lines, sideband, {}, {}, &o2_mips2);
    ASSERT_GE(war_cfg.rpo_blocks.size(), 3u) << war_cfg.FormatSummary();
    EXPECT_EQ(war_cfg.rpo_blocks[0].instructions.back().find("(insn (const_int 0))"),
              std::string::npos)
        << war_cfg.FormatSummary();

    const std::vector<std::string> clobber_lines = {
        "li\t$16,27",
        "addu\t$16,$16,$4",
        "addu\t$17,$16,$4",
        "bne\t$17,$0,$L2",
        "li\t$16,27",
        "sw\t$16,8($30)",
        "$L2:",
        "sw\t$0,4($30)",
        "j\t$31",
    };
    const RtlControlFlowGraph clobber_cfg =
        InvertFinalScanInsnLinesToCfg(clobber_lines, sideband, {}, {}, &o2_mips2);
    ASSERT_GE(clobber_cfg.rpo_blocks.size(), 3u) << clobber_cfg.FormatSummary();
    EXPECT_NE(clobber_cfg.rpo_blocks[0].instructions.back().find("(insn (const_int 0))"),
              std::string::npos)
        << clobber_cfg.FormatSummary();
  }

  // 2. Unfilled unconditional jump (`b_allows_nop_slot` widened to uncond jumps):
  //    `B0 = [j $L2]` owning `$L2` with unblocked `li $2, 9000` recovers `(insn (const_int 0))`.
  {
    const std::vector<std::string> uncond_lines = {
        "j\t$L2", "$L3:",        "sw\t$0,4($30)", "j\t$31",
        "$L2:",   "li\t$2,9000", "sw\t$2,8($30)", "j\t$31",
    };
    const RtlControlFlowGraph uncond_cfg =
        InvertFinalScanInsnLinesToCfg(uncond_lines, sideband, {}, {}, &o2_mips2);
    ASSERT_GE(uncond_cfg.rpo_blocks.size(), 3u) << uncond_cfg.FormatSummary();
    EXPECT_NE(uncond_cfg.rpo_blocks[0].instructions.back().find("(insn (const_int 0))"),
              std::string::npos)
        << uncond_cfg.FormatSummary();
  }

  // 3. `reorg.c:2681-2748` Loop-2 overwrite-before-use kill at unlabeled `opp_b`:
  //    under `-mips1`, `B0` defines `$8` and branches on `$8` (`B1` is unlabeled
  //    `opp_b`, so `pending_dead` on `$8` is not flushed before Loop 2). When
  //    `B1` overwrites `$8` first (`li $8, 2`), Loop 2 kills `$8` so `$L2`'s
  //    `lw $2, 0($5)` before `li $8, 5` gets `/v` (pos). When `B1` reads `$8`
  //    first (`addu $8, $8, 2`), `$8` stays live so no `/v` (neg).
  {
    const std::vector<std::string> kill_lines = {
        "addu\t$8,$4,$6", "beq\t$8,$0,$L2", "li\t$8,2", "sw\t$8,0($30)", "j\t$31",
        "$L2:",           "lw\t$2,0($5)",   "li\t$8,5", "sw\t$8,4($30)", "j\t$31",
    };
    const RtlControlFlowGraph pos =
        InvertFinalScanInsnLinesToCfg(kill_lines, sideband, {}, {}, &o2_mips1);
    EXPECT_NE(pos.FormatSummary().find("(mem/v:SI (reg:SI 5 a1))"), std::string::npos)
        << pos.FormatSummary();

    const std::vector<std::string> read_lines = {
        "addu\t$8,$4,$6", "beq\t$8,$0,$L2", "addu\t$8,$8,2", "sw\t$8,0($30)", "j\t$31",
        "$L2:",           "lw\t$2,0($5)",   "li\t$8,5",      "sw\t$8,4($30)", "j\t$31",
    };
    const RtlControlFlowGraph neg =
        InvertFinalScanInsnLinesToCfg(read_lines, sideband, {}, {}, &o2_mips1);
    EXPECT_EQ(neg.FormatSummary().find("(mem/v:SI (reg:SI 5 a1))"), std::string::npos)
        << neg.FormatSummary();
  }
}

TEST(InvertFinalScanInsnUnitTest, HardReg30AlterSubregSpellingUsesDollarFp) {
  // Mirrors `config/mips/mips.h:3146` (`DEBUG_REGISTER_NAMES[30] == "$fp"`):
  // hard reg 30 restored through `RewriteAlterSubregReadsInExpr` / Stage 0
  // prints as `(reg:SI 30 $fp)` (positive), never bare `(reg:SI 30 fp)`, while
  // non-30 GPRs retain standard symbolic names (negative).
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  RtlSidebandState sideband;
  sideband.is_leaf_function = true;
  sideband.frame_pointer_needed = false;
  const std::vector<std::string> lines = {
      "addu\t$30,$4,$5", "sb\t$30,0($6)", "addu\t$2,$30,$4", "j\t$31", "nop",
  };
  const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(lines, sideband, {}, {}, &o2_mips2);
  const std::string summary = cfg.FormatSummary();
  EXPECT_NE(summary.find("(subreg:QI (reg:SI 30 $fp) 0)"), std::string::npos) << summary;
  EXPECT_EQ(summary.find("(reg:SI 30 fp)"), std::string::npos) << summary;
  EXPECT_NE(summary.find("(reg/i:SI 2 v0)"), std::string::npos) << summary;
}

TEST(InvertFinalScanInsnUnitTest, NarrowSubwordSpillReloadZeroExtendLoadsMultiUseAndRmwDest) {
  // Mirrors `reload.c:830-838` + `reload1.c:2944-2956, 6490`: a `lbu` reload
  // from a stored `QI` spill slot whose in-place RMW (`addu $8, $8, $4`) stores
  // back to the same spill slot and whose downstream consumers only observe
  // low 8 bits narrows to `(set (reg:QI 8 t0) (mem:QI ...))` and wraps both
  // RMW dest and src in `(subreg:SI (reg:QI 8 t0) 0)` (positive). When a
  // downstream consumer observes full 32-bit width (`addu $2, $8, $5` returned
  // directly), the `zero_extend:SI` load stays unnarrowed (negative).
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};
  auto run_case = [&](bool full_width_consumer) {
    RtlSidebandState sideband;
    sideband.is_leaf_function = true;
    sideband.frame_pointer_needed = false;
    sideband.frame_size_bytes = 32;
    sideband.outgoing_args_size = 16;
    std::vector<std::string> lines = {
        "sb\t$8,23($29)",
        "lbu\t$8,23($29)",
        "addu\t$8,$8,$4",
        "sb\t$8,23($29)",
    };
    if (full_width_consumer) {
      lines.push_back("addu\t$2,$8,$5");
    } else {
      lines.push_back("sb\t$8,0($6)");
      lines.push_back("addu\t$2,$4,$5");
    }
    return InvertFinalScanInsnLinesToCfg(lines, sideband, {}, {}, &o1_prof);
  };

  // Positive: low-only multi-use web narrows the `lbu` reload and wraps RMW dest+src.
  {
    const RtlControlFlowGraph pos = run_case(/*full_width_consumer=*/false);
    const std::string sum = pos.FormatSummary();
    EXPECT_NE(sum.find("(set (reg:QI 8 t0) (mem:QI"), std::string::npos) << sum;
    EXPECT_NE(sum.find("(set (subreg:SI (reg:QI 8 t0) 0) (plus:SI (subreg:SI (reg:QI 8 t0) 0) "
                       "(reg:SI 4 a0)))"),
              std::string::npos)
        << sum;
  }

  // Negative: full-32-bit return consumer keeps `(zero_extend:SI (mem:QI ...))`.
  {
    const RtlControlFlowGraph neg = run_case(/*full_width_consumer=*/true);
    const std::string sum = neg.FormatSummary();
    EXPECT_NE(sum.find("(zero_extend:SI (mem:QI"), std::string::npos) << sum;
    EXPECT_EQ(sum.find("(set (subreg:SI (reg:QI 8 t0) 0)"), std::string::npos) << sum;
  }

  // Positive (multi-use non-overwriting `depth == 0` web): BOTH `andi $9, $8, 63`
  // and `andi $10, $8, 15` before `li $8, 0` receive `(subreg:SI (reg:QI 8 t0) 0)`
  // with NO bare `(reg:SI 8 t0)` read left behind.
  {
    RtlSidebandState sideband;
    sideband.is_leaf_function = true;
    sideband.frame_pointer_needed = false;
    sideband.frame_size_bytes = 32;
    sideband.outgoing_args_size = 16;
    const std::vector<std::string> lines = {
        "sb\t$8,23($29)",  "lbu\t$8,23($29)", "andi\t$9,$8,63",
        "andi\t$10,$8,15", "li\t$8,0",        "addu\t$2,$9,$10",
    };
    const RtlControlFlowGraph multi =
        InvertFinalScanInsnLinesToCfg(lines, sideband, {}, {}, &o1_prof);
    ASSERT_FALSE(multi.rpo_blocks.empty()) << multi.FormatSummary();
    const auto& insns = multi.rpo_blocks[0].instructions;
    ASSERT_GE(insns.size(), 5u) << multi.FormatSummary();
    EXPECT_NE(insns[1].find("(set (reg:QI 8 t0) (mem:QI"), std::string::npos)
        << multi.FormatSummary();
    EXPECT_NE(insns[2].find("(and:SI (subreg:SI (reg:QI 8 t0) 0) (const_int 63))"),
              std::string::npos)
        << multi.FormatSummary();
    EXPECT_NE(insns[3].find("(and:SI (subreg:SI (reg:QI 8 t0) 0) (const_int 15))"),
              std::string::npos)
        << multi.FormatSummary();
    EXPECT_EQ(insns[2].find("(reg:SI 8 t0)"), std::string::npos) << multi.FormatSummary();
    EXPECT_EQ(insns[3].find("(reg:SI 8 t0)"), std::string::npos) << multi.FormatSummary();
  }

  // Positive (narrower QI store of a narrowed HI load): `lhu $8, 22($sp)` +
  // `andi $9, $8, 255` + `sb $8, 0($6)` keeps `(subreg:QI (reg:HI 8 t0) 0)` on
  // the `mem:QI` store rather than emitting mismatched `(set (mem:QI) (reg:HI))`.
  {
    RtlSidebandState sideband;
    sideband.is_leaf_function = true;
    sideband.frame_pointer_needed = false;
    sideband.frame_size_bytes = 32;
    sideband.outgoing_args_size = 16;
    const std::vector<std::string> lines = {
        "sh\t$8,22($29)", "lhu\t$8,22($29)", "andi\t$9,$8,255",
        "sb\t$8,0($6)",   "li\t$8,0",        "addu\t$2,$9,$4",
    };
    const RtlControlFlowGraph hi_qi =
        InvertFinalScanInsnLinesToCfg(lines, sideband, {}, {}, &o1_prof);
    const std::string sum = hi_qi.FormatSummary();
    EXPECT_NE(sum.find("(set (reg:HI 8 t0) (mem:HI"), std::string::npos) << sum;
    EXPECT_NE(sum.find("(and:SI (subreg:SI (reg:HI 8 t0) 0) (const_int 255))"), std::string::npos)
        << sum;
    EXPECT_EQ(sum.find("(set (mem:QI (reg:SI 6 a2)) (reg:HI 8 t0))"), std::string::npos) << sum;
    EXPECT_TRUE(absl::StrContains(sum, "(set (mem:QI (reg:SI 6 a2)) (reg:QI 8 t0))") ||
                absl::StrContains(sum, "(set (mem:QI (reg:SI 6 a2)) (subreg:QI (reg:HI 8 t0) 0))"))
        << sum;
  }
}

TEST_F(InvertFinalScanInsnTest,
       NarrowCopy1BlockedSubwordCopiesRestoresAlterSubregThroughLowBitRmw) {
  // Mirrors `final.c:1928-1946` (`alter_subreg`) + `local-alloc.c:714-755, 1076`
  // (`optimize_reg_copy_1`): under `-O2` (`flag_expensive_optimizations`), a
  // surviving `move $2, $3` where `$3` dies later in the same block and all
  // reachable downstream uses of `$2` (through low-bit-preserving `addiu`) only
  // observe `HImode` is narrowed to `(set (reg:HI 2 v0) (subreg:HI (reg:SI 3 v1) 0))`
  // (positive). Under `-O1`, or when a downstream op observes high bits (`sra`),
  // it stays `(set (reg:SI 2 v0) (reg:SI 3 v1))` (negatives).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [](const CompilationProfile& prof, std::string_view rmw_op) {
    RtlSidebandState sideband;
    sideband.is_leaf_function = true;
    sideband.frame_pointer_needed = false;
    sideband.frame_size_bytes = 0;
    const std::vector<std::string> lines = {
        "lh\t$3,8($4)", "move\t$2,$3",       "slti\t$5,$3,11", "bne\t$5,$0,$L1",
        "nop",          std::string(rmw_op), "b\t$L2",         "nop",
        "$L1:",         "li\t$2,0",          "$L2:",           "sh\t$2,8($4)",
        "li\t$2,0",
    };
    return InvertFinalScanInsnLinesToCfg(lines, sideband, {}, {}, &prof).FormatSummary();
  };

  // Positive: `-O2` with low-bit-preserving `addiu $2,$2,-5` feeding `sh $2,8($4)`.
  const std::string pos = run_case(o2_prof, "addiu\t$2,$2,-5");
  EXPECT_NE(pos.find("(set (reg:HI 2 v0) (subreg:HI (reg:SI 3 v1) 0))"), std::string::npos) << pos;

  // Negative 1: `-O1` (`!flag_expensive_optimizations`) keeps `SImode` move.
  const std::string neg_o1 = run_case(o1_prof, "addiu\t$2,$2,-5");
  EXPECT_NE(neg_o1.find("(set (reg:SI 2 v0) (reg:SI 3 v1))"), std::string::npos) << neg_o1;

  // Negative 2: arithmetic right shift `sra` observes high bits, blocking narrowing.
  const std::string neg_sra = run_case(o2_prof, "sra\t$2,$2,1");
  EXPECT_NE(neg_sra.find("(set (reg:SI 2 v0) (reg:SI 3 v1))"), std::string::npos) << neg_sra;

  // Positive 2: a pure non-`/i` overwrite `li $8, 0; sw $8, 0($6)` after `sh $8`
  // terminates `$8`'s narrow lifetime cleanly without scanning past the overwrite.
  {
    RtlSidebandState sb;
    sb.is_leaf_function = true;
    const std::vector<std::string> lines = {
        "lh\t$3,8($4)", "move\t$8,$3",  "slti\t$5,$3,11", "sh\t$8,8($4)",
        "li\t$8,0",     "sw\t$8,0($6)", "li\t$2,0",
    };
    const std::string s =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof).FormatSummary();
    EXPECT_NE(s.find("(set (reg:HI 8 t0) (subreg:HI (reg:SI 3 v1) 0))"), std::string::npos) << s;
  }

  // Negative 3: a dead `move $2, $3` immediately overwritten by `li $2, 0` ahead
  // of `sh $2` has no reachable narrow read and must stay `SImode`.
  {
    RtlSidebandState sb;
    sb.is_leaf_function = true;
    const std::vector<std::string> lines = {
        "lh\t$3,8($4)", "move\t$2,$3", "slti\t$5,$3,11", "li\t$2,0", "sh\t$2,8($4)", "li\t$2,0",
    };
    const std::string s =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof).FormatSummary();
    EXPECT_NE(s.find("(set (reg:SI 2 v0) (reg:SI 3 v1))"), std::string::npos) << s;
  }

  // Negative 4: single-block function where `$v0` (`$2`) remains live at exit
  // must NOT narrow `move $2, $3`.
  {
    RtlSidebandState sb;
    sb.is_leaf_function = true;
    const std::vector<std::string> lines = {
        "lh\t$3,8($4)", "move\t$2,$3", "slti\t$5,$3,11", "sh\t$2,8($4)", "addiu\t$2,$2,1",
    };
    const std::string s =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof).FormatSummary();
    EXPECT_NE(s.find("(set (reg:SI 2 v0) (reg:SI 3 v1))"), std::string::npos) << s;
  }

  // Positive 3 (`final.c:1928-1946` `alter_subreg`): low-bit-preserving `SImode`
  // RMW `addiu $2, $2, -5` along a narrowed `HImode` web wraps both dest and
  // read in paradoxical `(subreg:SI (reg:HI 2 v0) 0)` and propagates `HImode`
  // to the downstream `sh $2, 8($4)` store; `-O1` and high-bit-observing `sra`
  // stay `SImode` (negatives).
  EXPECT_NE(pos.find("(set (subreg:SI (reg:HI 2 v0) 0) "
                     "(plus:SI (subreg:SI (reg:HI 2 v0) 0) (const_int -5)))"),
            std::string::npos)
      << pos;
  EXPECT_NE(pos.find("(set (mem:HI (plus:SI (reg:SI 4 a0) (const_int 8))) (reg:HI 2 v0))"),
            std::string::npos)
      << pos;
  EXPECT_EQ(neg_o1.find("(subreg:SI (reg:HI 2 v0) 0)"), std::string::npos) << neg_o1;
  EXPECT_EQ(neg_sra.find("(subreg:SI (reg:HI 2 v0) 0)"), std::string::npos) << neg_sra;

  // Positive 4: `PARALLEL` low-bit-preserving RMW (`mult $2,$6; mflo $2`) in a
  // copy-dominated block is wrapped inside the `PARALLEL`'s `SET` element.
  {
    RtlSidebandState sideband;
    sideband.is_leaf_function = true;
    const std::vector<std::string> lines = {
        "lh\t$3,8($4)", "move\t$2,$3", "slti\t$5,$3,11", "bne\t$5,$0,$L1",
        "nop",          "mult\t$2,$6", "mflo\t$2",       "b\t$L2",
        "nop",          "$L1:",        "li\t$2,0",       "$L2:",
        "sh\t$2,8($4)", "li\t$2,0",
    };
    const std::string s =
        InvertFinalScanInsnLinesToCfg(lines, sideband, {}, {}, &o2_prof).FormatSummary();
    EXPECT_NE(s.find("(set (subreg:SI (reg:HI 2 v0) 0) "
                     "(mult:SI (subreg:SI (reg:HI 2 v0) 0) (reg:SI 6 a2)))"),
              std::string::npos)
        << s;
  }

  // Negative 5 (killing visited predecessor): `B1` is visited from `B0` but
  // overwrites `$2` (`li $2, 0`, so `!exits_live[B1]`) before joining `B2` at
  // `B3`; `B3`'s `addiu $2,$2,-5` is NOT exclusively dominated by `B0`'s copy
  // and must NOT be wrapped in `(subreg:SI (reg:HI 2 v0) 0)`.
  {
    RtlSidebandState sideband;
    sideband.is_leaf_function = true;
    const std::vector<std::string> lines = {
        "lh\t$3,8($4)", "move\t$2,$3",    "slti\t$5,$3,11", "bne\t$5,$0,$L1",
        "nop",          "li\t$2,0",       "b\t$L2",         "nop",
        "$L1:",         "addiu\t$6,$6,1", "$L2:",           "addiu\t$2,$2,-5",
        "sh\t$2,8($4)", "li\t$2,0",
    };
    const std::string s =
        InvertFinalScanInsnLinesToCfg(lines, sideband, {}, {}, &o2_prof).FormatSummary();
    EXPECT_EQ(s.find("(set (subreg:SI (reg:HI 2 v0) 0) "
                     "(plus:SI (subreg:SI (reg:HI 2 v0) 0) (const_int -5)))"),
              std::string::npos)
        << s;
  }

  // Negative 6 (2-hop external entry): external block `B2` (`li $2, 7`) joins
  // `B1`'s narrowed copy at `B3` (`exits_live[B3] == true`), which then flows
  // into `B4`'s `addiu $2,$2,-5`; backward dominance check must catch `B2` and
  // leave `B4`'s `addiu` unwrapped.
  {
    RtlSidebandState sideband;
    sideband.is_leaf_function = true;
    const std::vector<std::string> lines = {
        "beq\t$5,$0,$L1",
        "nop",
        "lh\t$3,8($4)",
        "move\t$2,$3",
        "slti\t$6,$3,11",
        "b\t$L2",
        "nop",
        "$L1:",
        "li\t$2,7",
        "$L2:",
        "beq\t$7,$0,$L3",
        "nop",
        "addiu\t$2,$2,-5",
        "sh\t$2,8($4)",
        "$L3:",
        "li\t$2,0",
    };
    const std::string s =
        InvertFinalScanInsnLinesToCfg(lines, sideband, {}, {}, &o2_prof).FormatSummary();
    EXPECT_EQ(s.find("(set (subreg:SI (reg:HI 2 v0) 0) "
                     "(plus:SI (subreg:SI (reg:HI 2 v0) 0) (const_int -5)))"),
              std::string::npos)
        << s;
  }
}

TEST_F(InvertFinalScanInsnTest,
       Stage0RerunsLivenessAfterPreEquivUnchangingMemAttributionPositiveAndNegative) {
  // Mirrors `toplev.c:3025-3055`, `flow.c:2506-2515`, `sched.c:828-839`, and
  // `local-alloc.c:1266-1300`: when `AttributeStage0PreEquivMemAliasAndVolatileFlags`
  // recovers `mem/u` (`RTX_UNCHANGING_P`) on a prologue-hoisted pointer load
  // feeding a post-call callee-saved RMW (`l.s $f20, 0($4); sw $31, 20($sp);
  // jal Helper; mul.s $f20, $f20, $f0`), Stage 0 must re-run hard-reg liveness
  // / RMW dead-note attribution so the RMW receives `(REG_DEAD (reg:SF 52 $f20))`
  // (positive). When `l.s $f20, 0($4)` follows all prologue saves (non-`/u`,
  // negative), the load stays plain `mem:SF` and the post-call RMW does NOT
  // receive `(REG_DEAD (reg:SF 52 $f20))`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool hoist_load_before_save) {
    RtlSidebandState sb;
    sb.is_leaf_function = false;
    sb.frame_size_bytes = 32;
    sb.outgoing_args_size = 16;
    sb.saved_gpr_regnos = {31};
    sb.saved_fpr_regnos = {52};
    std::vector<std::string> lines = {
        "subu\t$sp,$sp,32",
        "s.d\t$f20,24($sp)",
    };
    if (hoist_load_before_save) {
      lines.push_back("l.s\t$f20,0($4)");
    }
    lines.push_back("sw\t$31,20($sp)");
    if (!hoist_load_before_save) {
      lines.push_back("l.s\t$f20,0($4)");
    }
    lines.push_back("jal\tHelper");
    lines.push_back("mul.s\t$f20,$f20,$f0");
    lines.push_back("add.s\t$f0,$f20,$f0");
    lines.push_back("lw\t$31,20($sp)");
    lines.push_back("l.d\t$f20,24($sp)");
    return InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof);
  };

  const RtlControlFlowGraph pos = run_case(/*hoist_load_before_save=*/true);
  const std::string pos_s = pos.FormatSummary();
  EXPECT_NE(pos_s.find("(set (reg:SF 52 $f20) (mem/u:SF (reg:SI 4 a0)))"), std::string::npos)
      << pos_s;
  EXPECT_NE(pos_s.find("(set (reg:SF 52 $f20) (mult:SF (reg:SF 52 $f20) (reg:SF 32 $f0))) "
                       "(expr_list:REG_DEAD (reg:SF 52 $f20)"),
            std::string::npos)
      << pos_s;

  const RtlControlFlowGraph neg = run_case(/*hoist_load_before_save=*/false);
  const std::string neg_s = neg.FormatSummary();
  EXPECT_EQ(neg_s.find("(mem/u:SF (reg:SI 4 a0))"), std::string::npos) << neg_s;
  EXPECT_EQ(neg_s.find("(set (reg:SF 52 $f20) (mult:SF (reg:SF 52 $f20) (reg:SF 32 $f0))) "
                       "(expr_list:REG_DEAD (reg:SF 52 $f20)"),
            std::string::npos)
      << neg_s;
}

TEST_F(InvertFinalScanInsnTest, RestoreAlterSubregGp32DiLowWordImmediateAluPositiveAndNegative) {
  // Mirrors `final.c:1928-1946, 2095-2107`: under GP32, when `s4:DI` (`$20/$21`)
  // reaches an immediate ALU op on word 1 (`andi $2, $21, 65535`) and high word
  // `$20` is never read as a bare non-`DImode` register afterwards, Stage 0
  // restores `(subreg:SI (reg:DI 20 s4) 1)` (positive). When `$20` IS read as a
  // bare `SImode` register afterwards (negative 1) or under GP64 (negative 2),
  // `$21` must remain a bare `SImode` register.
  const CompilationProfile gp32_o2{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile gp64_o2{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips3", "-mgp64", "-mfp64"}};
  auto run_case = [&](const CompilationProfile& prof, bool read_hi_as_si) {
    RtlSidebandState sb;
    sb.is_leaf_function = true;
    sb.frame_size_bytes = 16;
    sb.saved_gpr_regnos = {20, 21};
    std::vector<std::string> lines = {
        "subu\t$sp,$sp,16", "sw\t$20,0($sp)",  "sw\t$21,4($sp)",   "addu\t$21,$7,$9",
        "sltu\t$3,$21,$9",  "addu\t$20,$6,$8", "addu\t$20,$20,$3", "andi\t$2,$21,0xffff",
    };
    if (read_hi_as_si) {
      lines.push_back("addu\t$2,$2,$20");
    }
    lines.push_back("lw\t$20,0($sp)");
    lines.push_back("lw\t$21,4($sp)");
    lines.push_back("addu\t$sp,$sp,16");
    return InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &prof).FormatSummary();
  };

  const std::string pos = run_case(gp32_o2, /*read_hi_as_si=*/false);
  EXPECT_NE(pos.find("(and:SI (subreg:SI (reg:DI 20 s4) 1) (const_int 65535))"), std::string::npos)
      << pos;

  const std::string neg_hi_read = run_case(gp32_o2, /*read_hi_as_si=*/true);
  EXPECT_EQ(neg_hi_read.find("(and:SI (subreg:SI (reg:DI 20 s4) 1) (const_int 65535))"),
            std::string::npos)
      << neg_hi_read;

  const std::string neg_gp64 = run_case(gp64_o2, /*read_hi_as_si=*/false);
  EXPECT_EQ(neg_gp64.find("(and:SI (subreg:SI (reg:DI 20 s4) 1) (const_int 65535))"),
            std::string::npos)
      << neg_gp64;
}

TEST_F(InvertFinalScanInsnTest,
       NarrowSignExtendedSubwordCopiesAndTargetStealGuardPositiveAndNegative) {
  // Mirrors `final.c:1933, 2095` (`alter_subreg`), `config/mips/mips.md:2340-2368,
  // 2402-2430, 3364-3385, 3416-3437`, and `combine.c:7258-7294`
  // (`num_sign_bit_copies`), plus `reorg_target_steal_recovery.cc` (I3c guard
  // excluding narrowed `(subreg (reg))` copies from target-steal `/s` marking).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};
  const CompilationProfile gp64_prof{.optimize_level = 2,
                                     .c_flags = {"-O2", "-mips3", "-mgp64", "-mfp64"}};
  RtlSidebandState sb;
  sb.is_leaf_function = true;
  sb.frame_size_bytes = 0;

  // Positive 1: straight-line `lb` -> `move` -> `sll 24; sra 24` narrows to `QImode`.
  {
    const std::vector<std::string> lines = {
        "lb\t$8,0($4)", "move\t$9,$8", "sll\t$2,$9,24", "sra\t$2,$2,24", "j\t$31", "nop",
    };
    const std::string out =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof).FormatSummary();
    EXPECT_NE(out.find("(set (reg:QI 9 t1) (subreg:QI (reg:SI 8 t0) 0))"), std::string::npos)
        << out;
    EXPECT_NE(out.find("(ashift:SI (subreg:SI (reg:QI 9 t1) 0) (const_int 24))"), std::string::npos)
        << out;

    // Negative 1a (`-O0`) & Negative 1b (GP64): stay un-narrowed `SImode`.
    const std::string neg_o0 =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o0_prof).FormatSummary();
    EXPECT_EQ(neg_o0.find("(subreg:QI (reg:SI 8 t0) 0)"), std::string::npos) << neg_o0;
    const std::string neg_gp64 =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &gp64_prof).FormatSummary();
    EXPECT_EQ(neg_gp64.find("(subreg:QI (reg:SI 8 t0) 0)"), std::string::npos) << neg_gp64;
  }

  // Positive 2 (`lh` -> `HImode` in a branch delay slot into a dominated block
  // with successors) + I3c target-steal exclusion: narrowed `(subreg:HI (reg:SI))`
  // delay slot stays `(insn ...)` (no `/s`), whereas an arithmetic delay slot
  // in the same CFG DOES receive `(insn/s ...)` from I3c.
  {
    const std::vector<std::string> subreg_slot_lines = {
        "lh\t$8,0($4)",   ".set\tnoreorder", "bne\t$5,$0,$L2", "move\t$9,$8",   ".set\treorder",
        "move\t$2,$0",    "j\t$31",          "$L2:",           "sll\t$2,$9,16", "sra\t$2,$2,16",
        "beq\t$6,$0,$L3", "addu\t$2,$2,$6",  "$L3:",           "j\t$31",
    };
    const std::string pos =
        InvertFinalScanInsnLinesToCfg(subreg_slot_lines, sb, {}, {}, &o2_prof).FormatSummary();
    EXPECT_NE(pos.find("(insn (set (reg:HI 9 t1) (subreg:HI (reg:SI 8 t0) 0))"), std::string::npos)
        << pos;
    EXPECT_EQ(pos.find("(insn/s (set (reg:HI 9 t1)"), std::string::npos) << pos;
    EXPECT_NE(pos.find("(ashift:SI (subreg:SI (reg:HI 9 t1) 0) (const_int 16))"), std::string::npos)
        << pos;

    // Positive contrast for I3c: arithmetic delay slot in the same CFG IS marked `insn/s`.
    const std::vector<std::string> arith_slot_lines = {
        "lh\t$8,0($4)",   ".set\tnoreorder", "bne\t$5,$0,$L2", "addiu\t$9,$8,1", ".set\treorder",
        "move\t$2,$0",    "j\t$31",          "$L2:",           "sll\t$2,$9,16",  "sra\t$2,$2,16",
        "beq\t$6,$0,$L3", "addu\t$2,$2,$6",  "$L3:",           "j\t$31",
    };
    const std::string arith_out =
        InvertFinalScanInsnLinesToCfg(arith_slot_lines, sb, {}, {}, &o2_prof).FormatSummary();
    EXPECT_NE(arith_out.find("(insn/s (set (reg:SI 9 t1) (plus:SI (reg:SI 8 t0) (const_int 1)))"),
              std::string::npos)
        << arith_out;
  }

  // Negative 2: `lw` producer (not `lb`/`lh`) stays `SImode`.
  {
    const std::vector<std::string> lines = {
        "lw\t$8,0($4)", "move\t$9,$8", "sll\t$2,$9,24", "sra\t$2,$2,24", "j\t$31", "nop",
    };
    const std::string out =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof).FormatSummary();
    EXPECT_EQ(out.find("(subreg:QI"), std::string::npos) << out;
  }

  // Negative 3: mismatched shift width (`lb` + `sll 16; sra 16`) stays `SImode`.
  {
    const std::vector<std::string> lines = {
        "lb\t$8,0($4)", "move\t$9,$8", "sll\t$2,$9,16", "sra\t$2,$2,16", "j\t$31", "nop",
    };
    const std::string out =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof).FormatSummary();
    EXPECT_EQ(out.find("(subreg:QI"), std::string::npos) << out;
  }

  // Negative 4: extra non-sign-extend use of `$9` prevents narrowing.
  {
    const std::vector<std::string> lines = {
        "lb\t$8,0($4)",  "move\t$9,$8",    "addu\t$3,$9,$5", "sll\t$2,$9,24",
        "sra\t$2,$2,24", "addu\t$2,$2,$3", "j\t$31",         "nop",
    };
    const std::string out =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof).FormatSummary();
    EXPECT_EQ(out.find("(subreg:QI"), std::string::npos) << out;
  }

  // Negative 5: join block with an un-narrowed predecessor delivering `$9` blocks narrowing.
  {
    const std::vector<std::string> lines = {
        "beq\t$5,$0,$L1", "lb\t$8,0($4)", "move\t$9,$8",   "j\t$L2",        "$L1:",
        "lw\t$9,0($6)",   "$L2:",         "sll\t$2,$9,24", "sra\t$2,$2,24", "j\t$31",
    };
    const std::string out =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof).FormatSummary();
    EXPECT_EQ(out.find("(subreg:QI"), std::string::npos) << out;
  }

  // Negative 6 (R1): 2-hop un-narrowed predecessor (`$L1` -> `$L2` -> `$L3`)
  // must block narrowing even though `$L2` itself is reachable from the copy.
  {
    const std::vector<std::string> lines = {
        "beq\t$5,$0,$L1", "lb\t$8,0($4)",  "move\t$9,$8",      "j\t$L2", "$L1:",
        "lw\t$9,0($6)",   "$L2:",          "addiu\t$10,$10,1", "j\t$L3", "$L3:",
        "sll\t$2,$9,24",  "sra\t$2,$2,24", "j\t$31",
    };
    const std::string out =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof).FormatSummary();
    EXPECT_EQ(out.find("(subreg:QI"), std::string::npos) << out;
  }

  // Negative 7 (R1): predecessor reached from the copy (`visited_entry == true`)
  // that overwrites `$9` with an un-narrowed `lw` before falling into `$L2`
  // must block narrowing.
  {
    const std::vector<std::string> lines = {
        "lb\t$8,0($4)", "move\t$9,$8",   "bne\t$5,$0,$L2", "lw\t$9,0($6)",
        "$L2:",         "sll\t$2,$9,24", "sra\t$2,$2,24",  "j\t$31",
    };
    const std::string out =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof).FormatSummary();
    EXPECT_EQ(out.find("(subreg:QI"), std::string::npos) << out;
  }

  // Positive 3 (R1): annulled branch delay slot overwriting `$9` on the taken
  // edge only kills `$9` on taken `$L2`, so fallthrough `B1` narrows to `QImode`
  // while taken `$L2` stays `SImode`.
  {
    const std::vector<std::string> lines = {
        "lb\t$8,0($4)",  "move\t$9,$8",   ".set\tnoreorder", "bnel\t$5,$0,$L2", "lw\t$9,0($6)",
        ".set\treorder", "sll\t$2,$9,24", "sra\t$2,$2,24",   "j\t$31",          "$L2:",
        "sll\t$2,$9,24", "sra\t$2,$2,24", "j\t$31",
    };
    const RtlControlFlowGraph cfg = InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof);
    ASSERT_EQ(cfg.rpo_blocks.size(), 3u) << cfg.FormatSummary();
    EXPECT_NE(cfg.rpo_blocks[1].instructions[0].find("(subreg:SI (reg:QI 9 t1) 0)"),
              std::string::npos)
        << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[2].instructions[0].find("(subreg:QI"), std::string::npos)
        << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[2].instructions[0].find("(subreg:SI (reg:QI 9 t1) 0)"),
              std::string::npos)
        << cfg.FormatSummary();
  }

  // Negative 8 (R1): annulled branch delay slot overwriting `$9` on the taken
  // edge into join block `$L2` (also reached from fallthrough `B1`) blocks
  // narrowing because `(B0, $L2)` is not a live exit of the narrowed copy.
  {
    const std::vector<std::string> lines = {
        "lb\t$8,0($4)",  "move\t$9,$8",   ".set\tnoreorder",  "bnel\t$5,$0,$L2",
        "lw\t$9,0($6)",  ".set\treorder", "addiu\t$10,$10,1", "$L2:",
        "sll\t$2,$9,24", "sra\t$2,$2,24", "j\t$31",
    };
    const std::string out =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof).FormatSummary();
    EXPECT_EQ(out.find("(subreg:QI"), std::string::npos) << out;
  }

  // Negative 9 (R1): `$v0` (`$2`) escaping live at function exit blocks narrowing.
  {
    const std::vector<std::string> lines = {
        "lb\t$8,0($4)", "move\t$2,$8", "sll\t$9,$2,24", "sra\t$9,$9,24",
        "sw\t$9,0($5)", "j\t$31",      "nop",
    };
    const std::string out =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof).FormatSummary();
    EXPECT_EQ(out.find("(subreg:QI"), std::string::npos) << out;
  }

  // Negative 10 (R1): epilogue delay-slot use of `$9` (`j $31; move $2, $9`) blocks narrowing.
  {
    const std::vector<std::string> lines = {
        "lb\t$8,0($4)",    "move\t$9,$8", "sll\t$10,$9,24", "sra\t$10,$10,24", "sw\t$10,0($5)",
        ".set\tnoreorder", "j\t$31",      "move\t$2,$9",    ".set\treorder",
    };
    const std::string out =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof).FormatSummary();
    EXPECT_EQ(out.find("(subreg:QI"), std::string::npos) << out;
  }
}

TEST_F(InvertFinalScanInsnTest, Stage0ParadoxicalSubwordSpillOutputReloadPositiveAndNegative) {
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};
  RtlSidebandState sb;
  sb.frame_size_bytes = 96;
  sb.outgoing_args_size = 16;
  sb.frame_pointer_needed = false;

  // Positive (`reload.c:916-972`, `reload1.c:6237-6315`, `final.c:1928-1946`):
  // `srl $2,$2,8; sh $2,62($sp)` where `$2` is overwritten before any read and
  // `62($sp)` is a clean big-endian `HImode` spill slot read later restores
  // `(set (subreg:SI (reg:HI 2 v0) 0) (lshiftrt:SI (reg:SI 2 v0) (const_int 8)))`
  // and keeps the spill store as plain `(reg:HI 2 v0)`.
  {
    const std::vector<std::string> lines = {
        "lw\t$2,0($5)", "srl\t$2,$2,8",     "sh\t$2,62($sp)",
        "lw\t$2,4($5)", "lhu\t$10,62($sp)", "addu\t$2,$10,$2",
    };
    const std::string out =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o1_prof).FormatSummary();
    ASSERT_FALSE(out.empty());
    EXPECT_NE(
        out.find("(set (subreg:SI (reg:HI 2 v0) 0) (lshiftrt:SI (reg:SI 2 v0) (const_int 8)))"),
        std::string::npos)
        << out;
    EXPECT_NE(out.find("(set (mem:HI (plus:SI (reg:SI 29 sp) (const_int 62))) (reg:HI 2 v0))"),
              std::string::npos)
        << out;
  }

  // Negative 1: when `$2` is still read after `sh $2,62($sp)`, the `srl` result
  // is not a dead paradoxical output reload and must NOT wrap in `(subreg:SI (reg:HI 2 v0) 0)`.
  {
    const std::vector<std::string> lines = {
        "lw\t$2,0($5)",   "srl\t$2,$2,8",     "sh\t$2,62($sp)",
        "addu\t$2,$2,$4", "lhu\t$10,62($sp)", "addu\t$2,$2,$10",
    };
    const std::string out =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o1_prof).FormatSummary();
    ASSERT_FALSE(out.empty());
    EXPECT_EQ(out.find("(subreg:SI (reg:HI 2 v0) 0)"), std::string::npos) << out;
  }

  // Negative 2: when `60($sp)` is also written as an overlapping `SImode` store,
  // `62($sp)` is not a clean `HImode` spill slot and must NOT wrap.
  {
    const std::vector<std::string> lines = {
        "lw\t$2,0($5)",   "srl\t$2,$2,8",     "sh\t$2,62($sp)",
        "sw\t$4,60($sp)", "lhu\t$10,62($sp)", "addu\t$2,$10,$4",
    };
    const std::string out =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o1_prof).FormatSummary();
    ASSERT_FALSE(out.empty());
    EXPECT_EQ(out.find("(subreg:SI (reg:HI 2 v0) 0)"), std::string::npos) << out;
  }

  // Negative 3 + positive control (`config/mips/mips.h:1203-1210`): `$4 ($a0)`
  // spilled via `sh $4, 62($sp)` and then passed into `jal foo` must NOT wrap
  // because `$a0` may be read as an ABI call argument; non-argument caller-saved
  // `$8 ($t0)` across the exact same `jal foo` DOES wrap.
  {
    const std::vector<std::string> neg_arg = {
        "lw\t$4,0($5)", "srl\t$4,$4,8",     "sh\t$4,62($sp)",
        "jal\tfoo",     "lhu\t$10,62($sp)", "addu\t$2,$10,$2",
    };
    const std::string out_arg =
        InvertFinalScanInsnLinesToCfg(neg_arg, sb, {}, {}, &o1_prof).FormatSummary();
    ASSERT_FALSE(out_arg.empty());
    EXPECT_EQ(out_arg.find("(subreg:SI (reg:HI 4 a0) 0)"), std::string::npos) << out_arg;

    const std::vector<std::string> pos_t0 = {
        "lw\t$8,0($5)", "srl\t$8,$8,8",     "sh\t$8,62($sp)",
        "jal\tfoo",     "lhu\t$10,62($sp)", "addu\t$2,$10,$2",
    };
    const std::string out_t0 =
        InvertFinalScanInsnLinesToCfg(pos_t0, sb, {}, {}, &o1_prof).FormatSummary();
    ASSERT_FALSE(out_t0.empty());
    EXPECT_NE(
        out_t0.find("(set (subreg:SI (reg:HI 8 t0) 0) (lshiftrt:SI (reg:SI 8 t0) (const_int 8)))"),
        std::string::npos)
        << out_t0;
  }

  // Negative 4: indirect call `jal $31,$2` reads `$2` as its call target after
  // `sh $2, 62($sp)`, so `$2` is NOT dead at the store and must NOT wrap.
  {
    const std::vector<std::string> neg_jalr = {
        "lw\t$2,0($5)", "srl\t$2,$2,8",     "sh\t$2,62($sp)",
        "jal\t$31,$2",  "lhu\t$10,62($sp)", "addu\t$2,$10,$2",
    };
    const std::string out_jalr =
        InvertFinalScanInsnLinesToCfg(neg_jalr, sb, {}, {}, &o1_prof).FormatSummary();
    ASSERT_FALSE(out_jalr.empty());
    EXPECT_EQ(out_jalr.find("(subreg:SI (reg:HI 2 v0) 0)"), std::string::npos) << out_jalr;
  }
}

TEST_F(InvertFinalScanInsnTest, TwoLineDiConstLoadOmitsVoidModeOnConstDouble) {
  // Mirrors `print-rtl.c:94-101`: `VOIDmode` is omitted when printing
  // `CONST_DOUBLE` (`(const_double (cc0) lo hi)` instead of
  // `(const_double:VOID ...)`). Positive: valid adjacent even/odd pair emits
  // `(const_double (cc0) ...)` without `:VOID`. Negative: non-adjacent pair
  // fails to fold to a `const_double`.
  const std::string pos = InvertFinalScanInsn("li\t$2,1\n\tli\t$3,2");
  EXPECT_EQ(pos, "(set (reg:DI 2 v0) (const_double (cc0) 2 1))");
  EXPECT_EQ(pos.find(":VOID"), std::string::npos);

  const std::string neg = InvertFinalScanInsn("li\t$2,1\n\tli\t$4,2");
  EXPECT_EQ(neg.find("const_double"), std::string::npos);
}

TEST_F(InvertFinalScanInsnTest, NarrowSignExtendedSubwordCopyWithWidenedArithAndDelaySlot) {
  // Mirrors `optabs.c:expand_binop` + `reorg.c:2950-3250`: a copy from
  // `sign_extend:SI (mem:HI ...)` whose uses are all either direct
  // `sll 16; sra 16` or low-bits-preserving `SImode` arith immediately followed
  // by `sll 16; sra 16` (inline OR hoisted into a conditional-branch delay slot
  // with the shift pair at the live fallthrough head) narrows to `HImode`.
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  RtlSidebandState sb;
  sb.is_leaf_function = true;

  // Positive 1: inline `addiu $2, $16, -16; sll $2, $2, 16; sra $2, $2, 16`
  // plus direct `sll $3, $16, 16; sra $3, $3, 16`.
  {
    const std::vector<std::string> lines = {
        "lh\t$4,0($5)",   "move\t$16,$4",  "addiu\t$2,$16,-16", "sll\t$2,$2,16", "sra\t$2,$2,16",
        "sll\t$3,$16,16", "sra\t$3,$3,16", "addu\t$2,$2,$3",    "jr\t$31",       "nop",
    };
    const std::string out =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o1_prof).FormatSummary();
    EXPECT_NE(out.find("(set (reg:HI 16 s0) (subreg:HI (reg:SI 4 a0) 0))"), std::string::npos)
        << out;
    EXPECT_NE(out.find("(plus:SI (subreg:SI (reg:HI 16 s0) 0) (const_int -16))"), std::string::npos)
        << out;
    EXPECT_NE(out.find("(ashift:SI (subreg:SI (reg:HI 16 s0) 0) (const_int 16))"),
              std::string::npos)
        << out;
  }

  // Positive 2: `addiu $2, $16, -16` hoisted into `beq $6, $0, $L1` delay slot
  // while `$2` is sign-extended at fallthrough head and dead at `$L1`.
  {
    const std::vector<std::string> lines = {
        "lh\t$4,0($5)",
        "move\t$16,$4",
        "beq\t$6,$0,$L1",
        "addiu\t$2,$16,-16",
        "sll\t$2,$2,16",
        "sra\t$2,$2,16",
        "addu\t$7,$7,$2",
        "$L1:",
        "sll\t$2,$16,16",
        "sra\t$2,$2,16",
        "addu\t$2,$2,$7",
        "jr\t$31",
        "nop",
    };
    const std::string out =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o1_prof).FormatSummary();
    EXPECT_NE(out.find("(set (reg:HI 16 s0) (subreg:HI (reg:SI 4 a0) 0))"), std::string::npos)
        << out;
    EXPECT_NE(out.find("(plus:SI (subreg:SI (reg:HI 16 s0) 0) (const_int -16))"), std::string::npos)
        << out;
  }

  // Negative 1: `addiu $2, $16, -16` NOT followed by `sll 16; sra 16` uses full
  // 32-bit value of `$16`, so `$16` must NOT narrow to `HImode`.
  {
    const std::vector<std::string> lines = {
        "lh\t$4,0($5)",  "move\t$16,$4",   "addiu\t$2,$16,-16", "sll\t$3,$16,16",
        "sra\t$3,$3,16", "addu\t$2,$2,$3", "jr\t$31",           "nop",
    };
    const std::string out =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o1_prof).FormatSummary();
    EXPECT_EQ(out.find("(reg:HI 16 s0)"), std::string::npos) << out;
  }

  // Negative 2: `addiu $2, $16, -16; sll $3, $2, 16; sra $3, $3, 16; addu $2, $2, $3`
  // leaves `$2`'s un-sign-extended 32-bit upper bits live across `sll` into `$3`
  // (neither overwriting `$2` nor killing it with `REG_DEAD`), so `$16` must
  // NOT narrow to `HImode`.
  {
    const std::vector<std::string> lines = {
        "lh\t$4,0($5)",  "move\t$16,$4",  "sll\t$6,$16,16", "sra\t$6,$6,16",  "addiu\t$2,$16,-16",
        "sll\t$3,$2,16", "sra\t$3,$3,16", "addu\t$2,$2,$3", "addu\t$2,$2,$6", "jr\t$31",
        "nop",
    };
    const std::string out =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o1_prof).FormatSummary();
    EXPECT_EQ(out.find("(reg:HI 16 s0)"), std::string::npos) << out;
  }

  // Negative 3 (`arith_dst == d`): `addiu $16, $16, -16; sll $3, $16, 16;
  // sra $3, $3, 16; addu $2, $16, $3` reads `$16`'s un-sign-extended 32-bit
  // upper bits after `sll` into `$3`, so `$16` must NOT narrow to `HImode`.
  {
    const std::vector<std::string> lines = {
        "lh\t$4,0($5)",
        "move\t$16,$4",
        "sll\t$6,$16,16",
        "sra\t$6,$6,16",
        "addiu\t$16,$16,-16",
        "sll\t$3,$16,16",
        "sra\t$3,$3,16",
        "addu\t$2,$16,$3",
        "addu\t$2,$2,$6",
        "jr\t$31",
        "nop",
    };
    const std::string out =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o1_prof).FormatSummary();
    EXPECT_EQ(out.find("(reg:HI 16 s0)"), std::string::npos) << out;
  }
}

TEST_F(InvertFinalScanInsnTest,
       NarrowsParadoxicalSubwordInheritedReadAndFoldsDiShift2WithDeadInputClobber) {
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // 1. `NarrowSubwordSpillReloadZeroExtendLoads` (`reload.c:916-972`,
  //    `reload1.c:5186-5258`, `final.c:1928-1946`): when `lhu $9, 12($16);
  //    sh $9, 22($sp)` is followed by a low-16-bits-only inherited read
  //    `sll $4, $9, 16` before a clobbering `jal`, restores `(subreg:SI
  //    (reg:HI 9 t1) 0)` on both def and read while keeping `sh` as plain
  //    `(reg:HI 9 t1)` (positive); a full-width `addu $4, $9, 1` read blocks
  //    paradoxical narrowing (negative).
  auto run_subword_case = [&](const std::string& post_read_insn) {
    RtlSidebandState sb;
    sb.frame_size_bytes = 32;
    sb.outgoing_args_size = 16;
    sb.is_leaf_function = false;
    sb.saved_gpr_regnos = {16, 31};
    const std::vector<std::string> lines = {
        "lhu\t$9,12($16)", "sh\t$9,22($sp)",  post_read_insn,
        "jal\tcallee",     "lhu\t$3,22($sp)", "addu\t$2,$2,$3",
    };
    return InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o1_prof).FormatSummary();
  };
  {
    const std::string pos = run_subword_case("sll\t$4,$9,16");
    ASSERT_FALSE(pos.empty());
    EXPECT_TRUE(absl::StrContains(pos, "(set (subreg:SI (reg:HI 9 t1) 0) (zero_extend:SI")) << pos;
    EXPECT_TRUE(absl::StrContains(pos, "(ashift:SI (subreg:SI (reg:HI 9 t1) 0) (const_int 16))"))
        << pos;
    EXPECT_TRUE(
        absl::StrContains(pos, "(mem:HI (plus:SI (reg:SI 29 sp) (const_int 22))) (reg:HI 9 t1)"))
        << pos;

    const std::string neg = run_subword_case("addiu\t$4,$9,1");
    ASSERT_FALSE(neg.empty());
    EXPECT_FALSE(absl::StrContains(neg, "(subreg:SI (reg:HI 9 t1) 0)")) << neg;
  }

  // 1b. `NarrowSubwordSpillReloadZeroExtendLoads` epilogue & callee-saved guard:
  //     in an exit block with no `jal`, caller-saved `$9` narrows when
  //     `epilogue_delay_pattern` does not read `$9` (positive), but refuses
  //     when `epilogue_delay_pattern` reads `$9` (negative A) or when the reg
  //     is callee-saved `$17` at `RETURN` (negative B).
  auto run_epilogue_case = [&](const std::string& reg, bool with_return,
                               std::optional<std::string> epilogue_delay_pat) {
    RtlSidebandState sb;
    sb.frame_size_bytes = 0;
    sb.outgoing_args_size = 0;
    sb.is_leaf_function = true;
    sb.epilogue_delay_pattern = std::move(epilogue_delay_pat);
    std::vector<std::string> lines = {
        "lhu\t" + reg + ",12($16)", "sh\t" + reg + ",22($sp)", "sll\t$2," + reg + ",16",
        "lhu\t$3,22($sp)",          "addu\t$2,$2,$3",
    };
    if (with_return) {
      lines.push_back("jr\t$31");
      lines.push_back("nop");
    }
    return InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o1_prof).FormatSummary();
  };
  {
    for (bool with_return : {false, true}) {
      const std::string pos = run_epilogue_case("$9", with_return, std::nullopt);
      ASSERT_FALSE(pos.empty());
      EXPECT_TRUE(absl::StrContains(pos, "(subreg:SI (reg:HI 9 t1) 0)")) << pos;

      const std::string neg_epilogue = run_epilogue_case(
          "$9", with_return, "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 9 t1)))");
      ASSERT_FALSE(neg_epilogue.empty());
      EXPECT_FALSE(absl::StrContains(neg_epilogue, "(subreg:SI (reg:HI 9 t1) 0)")) << neg_epilogue;

      const std::string neg_cs = run_epilogue_case("$17", with_return, std::nullopt);
      ASSERT_FALSE(neg_cs.empty());
      EXPECT_FALSE(absl::StrContains(neg_cs, "(subreg:SI (reg:HI 17 s1) 0)")) << neg_cs;
    }
  }

  // 2. `TryFoldDiShift2InsnAt` (`config/mips/mips.md:4208-4212`): when every
  //    caller-saved GPR outside `{dst=$2/$3, src=$10/$11}` is live across
  //    `srl $3, $10, 0 ; move $2, $0`, the non-earlyclobber `=d` operand 3
  //    falls back to dead input `$10` (positive), but refuses to fold when
  //    both `$10` and `$11` remain live after the shift (negative).
  auto run_shift2_case = [&](bool keep_src_live) {
    RtlSidebandState sb;
    sb.frame_size_bytes = 0;
    sb.is_leaf_function = true;
    std::vector<std::string> lines = {
        "li\t$4,4",        "li\t$5,5",        "li\t$6,6",        "li\t$7,7",
        "li\t$8,8",        "li\t$9,9",        "li\t$12,12",      "li\t$13,13",
        "li\t$14,14",      "li\t$15,15",      "li\t$24,24",      "li\t$25,25",
        "lw\t$10,0($4)",   "lw\t$11,4($4)",   "srl\t$3,$10,0",   "move\t$2,$0",
        "addu\t$2,$2,$4",  "addu\t$2,$2,$5",  "addu\t$2,$2,$6",  "addu\t$2,$2,$7",
        "addu\t$2,$2,$8",  "addu\t$2,$2,$9",  "addu\t$2,$2,$12", "addu\t$2,$2,$13",
        "addu\t$2,$2,$14", "addu\t$2,$2,$15", "addu\t$2,$2,$24", "addu\t$2,$2,$25",
    };
    if (keep_src_live) {
      lines.push_back("addu\t$2,$2,$10");
      lines.push_back("addu\t$2,$2,$11");
    }
    lines.push_back("addu\t$2,$2,$3");
    lines.push_back("jr\t$31");
    lines.push_back("nop");
    return InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o1_prof).FormatSummary();
  };
  {
    const std::string pos = run_shift2_case(/*keep_src_live=*/false);
    EXPECT_TRUE(absl::StrContains(pos, "(lshiftrt:DI (reg:DI 10 t2) (const_int 32))")) << pos;
    EXPECT_TRUE(absl::StrContains(pos, "(clobber (reg:SI 10 t2))")) << pos;

    const std::string neg = run_shift2_case(/*keep_src_live=*/true);
    EXPECT_FALSE(absl::StrContains(neg, "(lshiftrt:DI (reg:DI 10 t2) (const_int 32))")) << neg;
  }
}

TEST_F(InvertFinalScanInsnTest,
       RestoreLiveDiPairSubregDataflowGateAndDiSubwordCopyPositiveAndNegative) {
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  // 1. `RestoreLiveDiPairSubregOperands` (`final.c:1928-1946`) `SFmode`
  //    subword pass-through (positive) and CFG-edge dataflow gate preventing
  //    dead loop-backedge `DI` subreg leakage (negative).
  {
    RtlSidebandState sb;
    sb.frame_size_bytes = 0;
    sb.is_leaf_function = true;
    const std::vector<std::string> lines = {
        "lw\t$8,0($4)",       "lw\t$9,4($4)", "mtc1\t$9,$f0", "nop",
        "add.s\t$f0,$f0,$f0", "mfc1\t$9,$f0", "nop",          "xor\t$2,$8,$6",
        "xor\t$3,$9,$7",      "jr\t$31",      "nop",
    };
    const std::string pos =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o1_prof).FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos, "(set (reg:SF 32 $f0) (reg:SF 9 t1))")) << pos;
    EXPECT_TRUE(absl::StrContains(pos, "(xor:DI (reg:DI 8 t0) (reg:DI 6 a2))")) << pos;
  }
  {
    RtlSidebandState sb;
    sb.frame_size_bytes = 0;
    sb.is_leaf_function = true;
    const std::vector<std::string> loop_lines = {
        "$L2:",
        "addu\t$8,$4,1",
        "sw\t$8,0($5)",
        "lw\t$8,0($6)",
        "lw\t$9,4($6)",
        "xor\t$2,$8,$6",
        "xor\t$3,$9,$7",
        "addu\t$4,$4,-1",
        ".set\tnoreorder",
        "bne\t$4,$0,$L2",
        "nop",
        ".set\treorder",
        "jr\t$31",
        "nop",
    };
    const RtlControlFlowGraph neg_cfg =
        InvertFinalScanInsnLinesToCfg(loop_lines, sb, {}, {}, &o1_prof);
    ASSERT_FALSE(neg_cfg.rpo_blocks.empty());
    // At loop header `$L2`, `$8` is overwritten as standalone `SImode` and
    // the `DI` pair `$8:$9` is dead across the backedge: `$L2[0]` must stay
    // bare `(reg:SI 8 t0)`, NOT `(subreg:SI (reg:DI 8 t0) 0)`.
    const std::string& first_loop_insn = neg_cfg.rpo_blocks[0].instructions[0];
    EXPECT_FALSE(absl::StrContains(first_loop_insn, "subreg:SI (reg:DI 8 t0)"))
        << neg_cfg.FormatSummary();
  }

  // 2. `RestoreAlterSubregNarrowingOperands` (`is_di_subword_copy_set`):
  //    standalone GP32 `SImode` copy reading word 1 of a live `DI` pair into a
  //    locally killed destination wraps the source in `(subreg:SI (reg:DI ...) 1)`
  //    (positive), whereas a copy feeding a `DImode` read stays bare (negative).
  auto run_subword_copy = [&](bool dest_feeds_di_read) {
    RtlSidebandState sb;
    sb.frame_size_bytes = 0;
    sb.is_leaf_function = true;
    std::vector<std::string> lines = {
        "lw\t$8,0($4)", "lw\t$9,4($4)", "xor\t$2,$8,$6", "xor\t$3,$9,$7", "move\t$11,$9",
    };
    if (dest_feeds_di_read) {
      lines.push_back("move\t$10,$8");
      lines.push_back("xor\t$2,$2,$10");
      lines.push_back("xor\t$3,$3,$11");
    } else {
      lines.push_back("addu\t$11,$11,5");
      lines.push_back("sw\t$11,0($5)");
    }
    lines.push_back("jr\t$31");
    lines.push_back("nop");
    return InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o1_prof).FormatSummary();
  };
  {
    const std::string pos = run_subword_copy(/*dest_feeds_di_read=*/false);
    EXPECT_TRUE(absl::StrContains(pos, "(set (reg:SI 11 t3) (subreg:SI (reg:DI 8 t0) 1))")) << pos;

    const std::string neg = run_subword_copy(/*dest_feeds_di_read=*/true);
    EXPECT_FALSE(absl::StrContains(neg, "(set (reg:SI 11 t3) (subreg:SI (reg:DI 8 t0) 1))")) << neg;
  }
}

TEST_F(InvertFinalScanInsnTest, ExitBlockLiveInDiPairSubregLiftingPositiveAndNegative) {
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  auto run_exit_pair = [&](bool has_exit_di_consumer, bool kill_pair_before_read_in_exit) {
    RtlSidebandState sb;
    sb.frame_size_bytes = 0;
    sb.is_leaf_function = true;
    // B0 loads `$8:$9` and uses it in `xor:DI` (`xor $10,$8,$6; xor $11,$9,$7`)
    // so `fwd_in[$L1]` carries `DImode` pair `$8:$9` into the exit block `$L1`.
    std::vector<std::string> lines = {
        "lw\t$8,0($4)",   "lw\t$9,4($4)",  "xor\t$10,$8,$6", "xor\t$11,$9,$7",
        "sw\t$10,0($5)",  "sw\t$11,4($5)", "beq\t$5,$0,$L1", "nop",
        "addiu\t$6,$6,1", "$L1:",
    };
    if (kill_pair_before_read_in_exit) {
      // Overwrite both `$8` and `$9` independently at `$L1` entry so `$8:$9`
      // is NOT live-in across `$L1` entry (`fwd_in[exit] == 0`).
      lines.push_back("addiu\t$8,$4,1");
      lines.push_back("addiu\t$9,$5,2");
    }
    // Exit block `$L1` (`bwd_out[exit] == 0`, no successors) reads low word `$9`
    // before an actual `DImode` consumer (`xor $2,$8,$6; xor $3,$9,$7` -> `xor:DI`)
    // so `bwd_in[exit]` makes `$8:$9` eligible inside `$L1`.
    lines.push_back("addu\t$12,$9,$6");
    lines.push_back("sw\t$12,8($4)");
    if (has_exit_di_consumer) {
      lines.push_back("xor\t$2,$8,$6");
      lines.push_back("xor\t$3,$9,$7");
    } else {
      lines.push_back("move\t$2,$12");
    }
    lines.push_back("jr\t$31");
    lines.push_back("nop");
    return InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_mips1);
  };

  auto format_return_block = [](const RtlControlFlowGraph& cfg) -> std::string {
    for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
      std::string out;
      bool has_return = false;
      for (const std::string& insn : blk.instructions) {
        if (absl::StrContains(insn, "(return)")) has_return = true;
        absl::StrAppend(&out, insn, "\n");
      }
      if (has_return) {
        EXPECT_TRUE(blk.successors.empty()) << out;
        return out;
      }
    }
    return "";
  };

  // Positive: exit block `$L1` (`bwd_out[exit] == 0`) with live-in `DImode`
  // pair `$8:$9` and a `DImode` consumer in `$L1` (`bwd_in[exit]` set) wraps
  // the preceding low-word read of `$9` in `$L1` as `(subreg:SI (reg:DI 8 t0) 1)`.
  {
    const RtlControlFlowGraph pos =
        run_exit_pair(/*has_exit_di_consumer=*/true, /*kill_pair_before_read_in_exit=*/false);
    const std::string exit_blk = format_return_block(pos);
    ASSERT_FALSE(exit_blk.empty()) << pos.FormatSummary();
    EXPECT_TRUE(absl::StrContains(exit_blk, "(xor:DI (reg:DI 8 t0)")) << exit_blk;
    EXPECT_TRUE(absl::StrContains(exit_blk, "(subreg:SI (reg:DI 8 t0) 1)"))
        << "exit block:\n"
        << exit_blk << "\nfull:\n"
        << pos.FormatSummary();
  }

  // Negative 1: when `$L1` has NO `DImode` consumer (`bwd_in[exit] == 0`),
  // the low-word read of `$9` in `$L1` stays bare `$9`.
  {
    const RtlControlFlowGraph neg =
        run_exit_pair(/*has_exit_di_consumer=*/false, /*kill_pair_before_read_in_exit=*/false);
    const std::string exit_blk = format_return_block(neg);
    ASSERT_FALSE(exit_blk.empty()) << neg.FormatSummary();
    EXPECT_FALSE(absl::StrContains(exit_blk, "(subreg:SI (reg:DI 8 t0) 1)"))
        << "exit block:\n"
        << exit_blk << "\nfull:\n"
        << neg.FormatSummary();
  }

  // Negative 2: when both `$8` and `$9` are freshly overwritten at `$L1` entry
  // (`fwd_in[exit] == 0`), the low-word read stays bare `$9` even with a later
  // `DImode` consumer in `$L1`.
  {
    const RtlControlFlowGraph neg =
        run_exit_pair(/*has_exit_di_consumer=*/true, /*kill_pair_before_read_in_exit=*/true);
    const std::string exit_blk = format_return_block(neg);
    ASSERT_FALSE(exit_blk.empty()) << neg.FormatSummary();
    EXPECT_FALSE(absl::StrContains(exit_blk, "(subreg:SI (reg:DI 8 t0) 1)"))
        << "exit block:\n"
        << exit_blk << "\nfull:\n"
        << neg.FormatSummary();
  }
}

TEST_F(InvertFinalScanInsnTest,
       FoldUmulsi3HighpartConstDoubleAndDiStorageWitnessPositiveAndNegative) {
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile o2_mips3{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips3", "-mcpu=r4000", "-Wa,-g"}};
  auto run_umul_const = [&](const CompilationProfile& prof, std::string_view lui_imm,
                            std::string_view ori_imm, bool extra_non_umul_use,
                            bool include_unrelated_sltiu) {
    RtlSidebandState sb;
    sb.frame_size_bytes = 0;
    sb.is_leaf_function = true;
    std::vector<std::string> lines = {
        absl::StrCat("lui\t$8,", lui_imm),
        absl::StrCat("ori\t$8,$8,", ori_imm),
        "multu\t$4,$8",
        "mfhi\t$2",
    };
    if (extra_non_umul_use) {
      lines.push_back("addu\t$2,$2,$8");
    }
    if (include_unrelated_sltiu) {
      // Unrelated 32-bit `addu` + `sltiu` carry sequence on `$10/$11` must NOT
      // be mis-folded into `adddi3` solely because `umulsi3_highpart` contains
      // internal `DImode` intermediate arithmetic (`CollectExistingDiEvenRegs`).
      lines.push_back("addu\t$11,$5,$6");
      lines.push_back("sltiu\t$12,$11,5");
      lines.push_back("addu\t$10,$4,$12");
      lines.push_back("addu\t$2,$2,$10");
      lines.push_back("addu\t$2,$2,$11");
    }
    lines.push_back("jr\t$31");
    lines.push_back("nop");
    return InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &prof).FormatSummary();
  };

  // Positive (`!gp64`, negative 32-bit `lui`/`ori` constant feeding only
  // `umulsi3_highpart`): folds into `(set (reg:SI 8 t0) (const_double (cc0) -858993459 0))`
  // (`expmed.c:2556-2593`, `varasm.c:1857-1922`), and internal `DImode` arithmetic
  // inside `umulsi3_highpart` does NOT fabricate a `DImode` `adddi3` storage fold.
  {
    const std::string pos =
        run_umul_const(o2_mips2, "0xcccc", "0xcccd", /*extra_non_umul_use=*/false,
                       /*include_unrelated_sltiu=*/true);
    EXPECT_TRUE(absl::StrContains(pos, "(set (reg:SI 8 t0) (const_double (cc0) -858993459 0))"))
        << pos;
    EXPECT_FALSE(absl::StrContains(pos, "(plus:DI ")) << pos;
  }

  // Negative 1: positive 32-bit constant (`0x66666667`, `combined >= 0`) does
  // NOT fold to `const_double`.
  {
    const std::string neg_pos_const =
        run_umul_const(o2_mips2, "0x6666", "0x6667", /*extra_non_umul_use=*/false,
                       /*include_unrelated_sltiu=*/false);
    EXPECT_FALSE(absl::StrContains(neg_pos_const, "(const_double ")) << neg_pos_const;
  }

  // Negative 2: when `$8` is also consumed by a non-`umulsi3_highpart` ALU
  // insn (`addu $2,$2,$8`), the `lui`/`ori` pair stays unsplit.
  {
    const std::string neg_other_use =
        run_umul_const(o2_mips2, "0xcccc", "0xcccd", /*extra_non_umul_use=*/true,
                       /*include_unrelated_sltiu=*/false);
    EXPECT_FALSE(absl::StrContains(neg_other_use, "(const_double ")) << neg_other_use;
  }

  // Negative 3: under `-mips3` (`gp64 == true`), `TryFoldUmulsi3HighpartConstDoubleInBlock`
  // is skipped (`HOST_BITS_PER_WIDE_INT == 32` `!gp64` guard).
  {
    const std::string neg_gp64 =
        run_umul_const(o2_mips3, "0xcccc", "0xcccd", /*extra_non_umul_use=*/false,
                       /*include_unrelated_sltiu=*/false);
    EXPECT_FALSE(absl::StrContains(neg_gp64, "(const_double ")) << neg_gp64;
  }

  // Negative 4: `SEQUENCE(jump_insn reading $8, delay_slot clobbering $8)` must
  // inspect `sub_head` BEFORE `sub_slot` (branches evaluate their condition
  // before executing the delay slot) and therefore MUST NOT fold `$8` into
  // `const_double`.
  {
    const CompilationProfile o2_mips2_noreorder{
        .optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"}};
    RtlSidebandState sb;
    sb.frame_size_bytes = 0;
    sb.is_leaf_function = true;
    const std::vector<std::string> lines = {
        "lui\t$8,0xcccc", "ori\t$8,$8,0xcccd", "multu\t$4,$8",
        "mfhi\t$2",       ".set\tnoreorder",   "beq\t$8,$0,$L1",
        "addiu\t$8,$0,1", ".set\treorder",     "addiu\t$2,$2,1",
        "$L1:",           "jr\t$31",           "nop",
    };
    const std::string neg_branch_seq =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_mips2_noreorder).FormatSummary();
    EXPECT_TRUE(absl::StrContains(neg_branch_seq, "(sequence [(jump_insn")) << neg_branch_seq;
    EXPECT_FALSE(absl::StrContains(neg_branch_seq, "(const_double ")) << neg_branch_seq;
  }

  // Positive + Negative 5 (`$30` / `$fp`): folds `$30` when `!frame_pointer_needed`,
  // and refuses `$30` when `frame_pointer_needed == true`.
  {
    const std::vector<std::string> fp_lines = {
        "lui\t$30,0xcccc", "ori\t$30,$30,0xcccd", "multu\t$4,$30", "mfhi\t$2", "jr\t$31", "nop",
    };
    RtlSidebandState sb_no_fp;
    sb_no_fp.frame_size_bytes = 0;
    sb_no_fp.is_leaf_function = true;
    sb_no_fp.frame_pointer_needed = false;
    const std::string pos_fp =
        InvertFinalScanInsnLinesToCfg(fp_lines, sb_no_fp, {}, {}, &o2_mips2).FormatSummary();
    EXPECT_TRUE(absl::StrContains(pos_fp, "(set (reg:SI 30 fp) (const_double (cc0) -858993459 0))"))
        << pos_fp;

    RtlSidebandState sb_with_fp = sb_no_fp;
    sb_with_fp.frame_pointer_needed = true;
    const std::string neg_fp =
        InvertFinalScanInsnLinesToCfg(fp_lines, sb_with_fp, {}, {}, &o2_mips2).FormatSummary();
    EXPECT_FALSE(absl::StrContains(neg_fp, "(const_double ")) << neg_fp;
  }
}

TEST(InvertFinalScanInsnUnitTest,
     SubwordSpillOutputReloadAndLowBitZeroExtendNarrowingPositiveAndNegative) {
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile o1_mips2{.optimize_level = 1,
                                    .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  RtlSidebandState sb;
  sb.frame_size_bytes = 64;
  sb.outgoing_args_size = 24;
  sb.is_leaf_function = false;
  sb.frame_pointer_needed = false;

  // 1. `NarrowSubwordSpillOutputReloadDefs` (`local-alloc.c:1010-1015`,
  //    `toplev.c:3391`): at `-O2` (`flag_expensive_optimizations == 1`), a
  //    non-stack `lbu $11, 14($4)` spilled to `sb $11, 39($sp)` narrows to
  //    `(set (reg:QI 11 t3) (mem:QI ...))` (positive); at `-O1`
  //    (`flag_expensive_optimizations == 0`), it remains `zero_extend:SI`
  //    (negative).
  {
    const std::vector<std::string> spill_lines = {
        "lbu\t$11,14($4)", "sb\t$11,39($29)", "sw\t$11,16($29)",
        "lbu\t$9,39($29)", "sll\t$9,$9,24",   "sra\t$2,$9,24",
    };
    const std::string o2_out =
        InvertFinalScanInsnLinesToCfg(spill_lines, sb, {}, {}, &o2_mips2).FormatSummary();
    EXPECT_TRUE(absl::StrContains(
        o2_out, "(set (reg:QI 11 t3) (mem:QI (plus:SI (reg:SI 4 a0) (const_int 14))))"))
        << o2_out;

    const std::string o1_out =
        InvertFinalScanInsnLinesToCfg(spill_lines, sb, {}, {}, &o1_mips2).FormatSummary();
    EXPECT_TRUE(absl::StrContains(
        o1_out,
        "(set (reg:SI 11 t3) (zero_extend:SI (mem:QI (plus:SI (reg:SI 4 a0) (const_int 14)))))"))
        << o1_out;
  }

  // 2. `NarrowMultiUseSubwordZeroExtendWebs` (`is_b0_incoming_subword_param`,
  //    `function.c:3342-3343, 3644-3678, 4127, 4173-4185`, `combine.c:289,
  //    498-519`) & `NarrowParadoxicalSubwordAluZeroExtendPairs` (`calls.c:1141,
  //    1618-1644, 1850-1907, 2005-2025, 3076-3088`, `mips.md:2190-2248`): a
  //    `B0` incoming subword caller stack parameter `lhu $9/$16, 114($29)`
  //    (`>= tsize + 16`) live across `B0 -> B1` narrows to `HImode` and rewrites
  //    both outgoing stack-arg `xor $8, $9, $5 ; andi $8, $8, 0xffff ; sw $8, 16($29)`
  //    and `$a0..$a3` register call-arg `xor $8, $16, $5 ; andi $4, $8, 0xffff ; jal ...`
  //    to `(zero_extend:SI (subreg:HI (reg:SI 8 t0) 0))` (positives); a
  //    single-block `B0`-only incoming `lhu $9, 114($29)` keeps `zero_extend:SI`
  //    on `$9`, an extra full-word read `addu $6, $8, $5` before `andi` blocks
  //    stack-arg narrowing, and an intervening non-call read `addu $6, $4, $5`
  //    before `jal` blocks register call-arg narrowing (negatives).
  {
    const std::vector<std::string> pos_lines = {
        "lhu\t$9,114($29)",   "beq\t$4,$0,$L1", "nop",  "xor\t$8,$9,$5",
        "andi\t$8,$8,0xffff", "sw\t$8,16($29)", "$L1:", "addu\t$2,$9,$5",
    };
    const std::string pos_out =
        InvertFinalScanInsnLinesToCfg(pos_lines, sb, {}, {}, &o2_mips2).FormatSummary();
    EXPECT_TRUE(absl::StrContains(
        pos_out, "(set (reg:HI 9 t1) (mem:HI (plus:SI (reg:SI 29 sp) (const_int 114))))"))
        << pos_out;
    EXPECT_TRUE(absl::StrContains(
        pos_out, "(set (reg:SI 8 t0) (zero_extend:SI (subreg:HI (reg:SI 8 t0) 0)))"))
        << pos_out;

    const std::vector<std::string> pos_reg_arg_lines = {
        "lhu\t$16,114($29)",  "beq\t$4,$0,$L3",      "nop", "xor\t$8,$16,$5",
        "andi\t$4,$8,0xffff", "jal\treg_arg_callee", "nop", "$L3:",
        "addu\t$2,$16,$5",
    };
    const std::string pos_reg_arg_out =
        InvertFinalScanInsnLinesToCfg(pos_reg_arg_lines, sb, {}, {}, &o2_mips2).FormatSummary();
    EXPECT_TRUE(absl::StrContains(
        pos_reg_arg_out, "(set (reg:SI 4 a0) (zero_extend:SI (subreg:HI (reg:SI 8 t0) 0)))"))
        << pos_reg_arg_out;

    const std::vector<std::string> neg_reg_arg_lines = {
        "lhu\t$16,114($29)", "beq\t$4,$0,$L4",      "nop", "xor\t$8,$16,$5", "andi\t$4,$8,0xffff",
        "addu\t$6,$4,$5",    "jal\treg_arg_callee", "nop", "$L4:",           "addu\t$2,$16,$5",
    };
    const std::string neg_reg_arg_out =
        InvertFinalScanInsnLinesToCfg(neg_reg_arg_lines, sb, {}, {}, &o2_mips2).FormatSummary();
    EXPECT_TRUE(absl::StrContains(neg_reg_arg_out, "(and:SI (reg:SI 8 t0) (const_int 65535))"))
        << neg_reg_arg_out;

    const std::vector<std::string> neg_single_blk_lines = {
        "lhu\t$9,114($29)",
        "xor\t$8,$9,$5",
        "addu\t$2,$9,$8",
    };
    const std::string neg_single_blk_out =
        InvertFinalScanInsnLinesToCfg(neg_single_blk_lines, sb, {}, {}, &o2_mips2).FormatSummary();
    EXPECT_TRUE(absl::StrContains(
        neg_single_blk_out,
        "(set (reg:SI 9 t1) (zero_extend:SI (mem:HI (plus:SI (reg:SI 29 sp) (const_int 114)))))"))
        << neg_single_blk_out;

    const std::vector<std::string> neg_fullword_lines = {
        "lhu\t$9,114($29)",   "beq\t$4,$0,$L2", "nop",  "xor\t$8,$9,$5",  "addu\t$6,$8,$5",
        "andi\t$8,$8,0xffff", "sw\t$8,16($29)", "$L2:", "addu\t$2,$9,$5",
    };
    const std::string neg_fullword_out =
        InvertFinalScanInsnLinesToCfg(neg_fullword_lines, sb, {}, {}, &o2_mips2).FormatSummary();
    EXPECT_TRUE(absl::StrContains(neg_fullword_out, "(and:SI (reg:SI 8 t0) (const_int 65535))"))
        << neg_fullword_out;
  }
}

TEST(InvertFinalScanInsnUnitTest,
     O1FprOutputReloadPreservesDeadOperand1PriorityPositiveAndNegative) {
  const CompilationProfile o1_mips2{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
  RtlSidebandState sb;
  sb.is_leaf_function = true;

  // Positive: at `-O1`, `(set (reg:SF 32 $f0) (mult:SF (reg:SF 34 $f2) (reg:SF 32 $f0)))`
  // immediately followed by cross-bank output-reload `mfc1 $2, $f0` (dest is
  // dying operand 1 `$f0`) preserves `(REG_DEAD $f0)` before `(REG_DEAD $f2)`.
  const std::vector<std::string> pos_lines = {
      "lwc1\t$f2,0($4)", "lwc1\t$f0,0($5)", "mul.s\t$f0,$f2,$f0", "mfc1\t$2,$f0", "jr\t$31", "nop",
  };
  const std::string pos_out =
      InvertFinalScanInsnLinesToCfg(pos_lines, sb, {}, {}, &o1_mips2).FormatSummary();
  EXPECT_TRUE(absl::StrContains(
      pos_out,
      "(set (reg:SF 32 $f0) (mult:SF (reg:SF 34 $f2) (reg:SF 32 $f0))) "
      "(expr_list:REG_DEAD (reg:SF 32 $f0) (expr_list:REG_DEAD (reg:SF 34 $f2) (nil)))"))
      << pos_out;

  // Negative: when the FPR destination is operand 0 (`mul.s $f0, $f0, $f2`),
  // normal `flow.c` operand order `(REG_DEAD $f0)` before `(REG_DEAD $f2)` is kept;
  // and when there is no cross-bank GPR copy after `mul.s $f0, $f2, $f0`,
  // normal `flow.c` order `(REG_DEAD $f2)` before `(REG_DEAD $f0)` is preserved.
  const std::vector<std::string> neg_no_copy_lines = {
      "lwc1\t$f2,0($4)", "lwc1\t$f0,0($5)", "mul.s\t$f0,$f2,$f0", "jr\t$31", "nop",
  };
  const std::string neg_out =
      InvertFinalScanInsnLinesToCfg(neg_no_copy_lines, sb, {}, {}, &o1_mips2).FormatSummary();
  EXPECT_TRUE(absl::StrContains(
      neg_out,
      "(set (reg/i:SF 32 $f0) (mult:SF (reg:SF 34 $f2) (reg:SF 32 $f0))) "
      "(expr_list:REG_DEAD (reg:SF 34 $f2) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil)))"))
      << neg_out;
}

TEST(InvertFinalScanInsnUnitTest, RestoreStage0NaturalLoopNotesPositiveAndNegative) {
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile o0_mips2{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};
  RtlSidebandState sb;
  sb.is_leaf_function = true;

  const std::vector<std::string> loop_lines = {
      "move\t$2,$0",    "$L2:", "addu\t$2,$2,$4", "addiu\t$4,$4,-1",
      "bne\t$4,$0,$L2", "nop",  "jr\t$31",        "nop",
  };

  // Positive: at `-O2`, a well-nested natural loop restores balanced
  // `(note NOTE_INSN_LOOP_BEG)` at the header and `(note NOTE_INSN_LOOP_END)`
  // at the exit block.
  {
    const RtlControlFlowGraph pos =
        InvertFinalScanInsnLinesToCfg(loop_lines, sb, {}, {}, &o2_mips2);
    ASSERT_GE(pos.rpo_blocks.size(), 3u) << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[1].instructions.front(), "(note NOTE_INSN_LOOP_BEG)")
        << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[2].instructions.front(), "(note NOTE_INSN_LOOP_END)")
        << pos.FormatSummary();
  }

  // Negative 1: at `-O0`, Stage 0 does NOT restore natural loop notes.
  {
    const RtlControlFlowGraph neg_o0 =
        InvertFinalScanInsnLinesToCfg(loop_lines, sb, {}, {}, &o0_mips2);
    const std::string sum = neg_o0.FormatSummary();
    EXPECT_FALSE(absl::StrContains(sum, "NOTE_INSN_LOOP_BEG")) << sum;
    EXPECT_FALSE(absl::StrContains(sum, "NOTE_INSN_LOOP_END")) << sum;
  }

  // Negative 2 (`jump.c:589` guard): a loop header beginning with a bare
  // unconditional jump does NOT receive `NOTE_INSN_LOOP_BEG`.
  {
    const std::vector<std::string> uncond_hdr_lines = {
        "move\t$2,$0",     "$L2:",           "j\t$L3", "nop",     "$L3:",
        "addiu\t$4,$4,-1", "bne\t$4,$0,$L2", "nop",    "jr\t$31", "nop",
    };
    const RtlControlFlowGraph neg_uncond =
        InvertFinalScanInsnLinesToCfg(uncond_hdr_lines, sb, {}, {}, &o2_mips2);
    const std::string sum = neg_uncond.FormatSummary();
    EXPECT_FALSE(absl::StrContains(sum, "NOTE_INSN_LOOP_BEG")) << sum;
    EXPECT_FALSE(absl::StrContains(sum, "NOTE_INSN_LOOP_END")) << sum;
  }

  // Positive 2 (`stmt.c:2342` + `jump.c:2371-2563`): when a pre-loop
  // unconditional jump enters the loop's latch `max_b` and `e = max_b + 1` is
  // a straight-line `break` payload falling into `e + 1` (which also has
  // another loop exit pred in `[h, max_b]`), `NOTE_INSN_LOOP_END` extends past
  // `e` onto `e + 1`. Without the pre-loop jump into `max_b` (Negative 3),
  // `NOTE_INSN_LOOP_END` stays at `max_b + 1`.
  auto build_cross_jumped_loop = [](bool pre_loop_jumps_to_latch, bool exit_writes_return_reg) {
    std::vector<std::string> lines = {"move\t$2,$0"};
    if (pre_loop_jumps_to_latch) {
      lines.push_back("j\t$L3");
      lines.push_back("nop");
    }
    lines.insert(lines.end(), {
                                  "$L2:",
                                  "beq\t$5,$0,$L4",
                                  "nop",
                                  "addu\t$2,$2,$4",
                                  "$L3:",
                                  "addiu\t$4,$4,-1",
                                  "bne\t$4,$0,$L2",
                                  "nop",
                                  exit_writes_return_reg ? "addiu\t$2,$2,7" : "sw\t$2,0($6)",
                                  "$L4:",
                                  "jr\t$31",
                                  "nop",
                              });
    return lines;
  };
  {
    const RtlControlFlowGraph pos = InvertFinalScanInsnLinesToCfg(
        build_cross_jumped_loop(/*pre_loop_jumps_to_latch=*/true, /*exit_writes_return_reg=*/false),
        sb, {}, {}, &o2_mips2);
    ASSERT_GE(pos.rpo_blocks.size(), 7u) << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[2].instructions.front(), "(note NOTE_INSN_LOOP_BEG)")
        << pos.FormatSummary();
    EXPECT_NE(pos.rpo_blocks[5].instructions.front(), "(note NOTE_INSN_LOOP_END)")
        << pos.FormatSummary();
    EXPECT_EQ(pos.rpo_blocks[6].instructions.front(), "(note NOTE_INSN_LOOP_END)")
        << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg =
        InvertFinalScanInsnLinesToCfg(build_cross_jumped_loop(/*pre_loop_jumps_to_latch=*/false,
                                                              /*exit_writes_return_reg=*/false),
                                      sb, {}, {}, &o2_mips2);
    ASSERT_GE(neg.rpo_blocks.size(), 6u) << neg.FormatSummary();
    EXPECT_EQ(neg.rpo_blocks[1].instructions.front(), "(note NOTE_INSN_LOOP_BEG)")
        << neg.FormatSummary();
    EXPECT_EQ(neg.rpo_blocks[4].instructions.front(), "(note NOTE_INSN_LOOP_END)")
        << neg.FormatSummary();
  }
  // Negative 4: a return-value payload writing `reg/i:SI 2 v0` is a post-loop
  // return path, not a cross-jumped loop `break` payload, so `LOOP_END` stays
  // on `max_b + 1`.
  {
    const RtlControlFlowGraph neg_ret = InvertFinalScanInsnLinesToCfg(
        build_cross_jumped_loop(/*pre_loop_jumps_to_latch=*/true, /*exit_writes_return_reg=*/true),
        sb, {}, {}, &o2_mips2);
    ASSERT_GE(neg_ret.rpo_blocks.size(), 7u) << neg_ret.FormatSummary();
    EXPECT_EQ(neg_ret.rpo_blocks[5].instructions.front(), "(note NOTE_INSN_LOOP_END)")
        << neg_ret.FormatSummary();
  }
}

TEST_F(InvertFinalScanInsnTest, NarrowSignExtendedSubwordCopiesStoreOnlyUsePositiveAndNegative) {
  // Mirrors `combine.c:1898-1987` (`try_combine` `added_sets_1 == 1`) +
  // `final.c:1933, 2095` (`alter_subreg`): after `lb`/`lh` -> `move $d,$s`,
  // when `$d` is consumed solely by a matching-width `sb`/`sh` store value
  // (including inside a branch delay slot), narrow the copy to `(set (reg:QI|HI
  // d) (subreg:QI|HI (reg:SI s) 0))` (positive); when `$d` is also read in the
  // store address or an `SImode` consumer, keep `SImode` (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  RtlSidebandState sb;
  sb.is_leaf_function = true;
  sb.frame_size_bytes = 0;

  // Positive 1: `lb` -> `move` -> `sb` store-only use narrows to `QImode`.
  {
    const std::vector<std::string> lines = {
        "lb\t$8,0($4)", "move\t$9,$8", "sb\t$9,0($5)", "move\t$2,$8", "j\t$31", "nop",
    };
    const std::string out =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof).FormatSummary();
    EXPECT_NE(out.find("(set (reg:QI 9 t1) (subreg:QI (reg:SI 8 t0) 0))"), std::string::npos)
        << out;
    EXPECT_NE(out.find("(set (mem:QI (reg:SI 5 a1)) (reg:QI 9 t1))"), std::string::npos) << out;
  }

  // Positive 2: `lh` -> `move` -> `sh` in a jump delay slot narrows to `HImode`.
  {
    const std::vector<std::string> lines = {
        "lh\t$8,0($4)", "move\t$9,$8",   ".set\tnoreorder", "bne\t$8,$0,$L2",
        "sh\t$9,0($5)", ".set\treorder", "move\t$2,$0",     "j\t$31",
        "nop",          "$L2:",          "move\t$2,$8",     "j\t$31",
        "nop",
    };
    const std::string out =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof).FormatSummary();
    EXPECT_NE(out.find("(set (reg:HI 9 t1) (subreg:HI (reg:SI 8 t0) 0))"), std::string::npos)
        << out;
    EXPECT_NE(out.find("(set (mem:HI (reg:SI 5 a1)) (reg:HI 9 t1))"), std::string::npos) << out;
  }

  // Negative 1: `$9` also read in the store's address (`sb $9,0($9)`).
  {
    const std::vector<std::string> lines = {
        "lb\t$8,0($4)", "move\t$9,$8", "sb\t$9,0($9)", "move\t$2,$8", "j\t$31", "nop",
    };
    const std::string out =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof).FormatSummary();
    EXPECT_EQ(out.find("(subreg:QI (reg:SI 8 t0) 0)"), std::string::npos) << out;
  }

  // Negative 2: `$9` also read by an `SImode` consumer (`addu`).
  {
    const std::vector<std::string> lines = {
        "lb\t$8,0($4)", "move\t$9,$8", "sb\t$9,0($5)", "addu\t$2,$9,$5", "j\t$31", "nop",
    };
    const std::string out =
        InvertFinalScanInsnLinesToCfg(lines, sb, {}, {}, &o2_prof).FormatSummary();
    EXPECT_EQ(out.find("(subreg:QI (reg:SI 8 t0) 0)"), std::string::npos) << out;
  }
}

INSTANTIATE_TEST_SUITE_P(SharedRoundTripSuite, InvertFinalScanInsnRoundTripTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

}  // namespace
}  // namespace rom_nom_nom::lifter
