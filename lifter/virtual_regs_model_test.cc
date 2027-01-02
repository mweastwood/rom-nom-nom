#include "lifter/virtual_regs_model.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "core/round_trip_test_cases.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/shared_corpus_trace_loader.h"
#include "gtest/gtest.h"
#include "lifter/combine_model.h"

namespace rom_nom_nom::lifter::virtual_regs_model {
namespace {

using ::rom_nom_nom::gcc_harness::FunctionCompilationTrace;
using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;
using ::rom_nom_nom::gcc_harness::SubfunctionBoundarySnapshot;
using ::rom_nom_nom::gcc_harness::SubfunctionId;

RtlExpr MustParse(std::string_view sexpr) {
  absl::StatusOr<RtlExpr> parsed = RtlExpr::Parse(sexpr);
  EXPECT_TRUE(parsed.ok()) << "Failed to parse: " << sexpr << " (" << parsed.status() << ")";
  return parsed.value_or(RtlExpr::MakeNil());
}

RtlControlFlowGraph MakeSingleBlockRtlCfg(absl::Span<const std::string_view> patterns,
                                          int outgoing_args_size = 0, int max_regno = 0,
                                          std::vector<int> pointer_regnos = {}) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kRtl;
  cfg.sideband.outgoing_args_size = outgoing_args_size;
  cfg.sideband.max_regno = max_regno;
  cfg.sideband.pointer_regnos = std::move(pointer_regnos);
  RtlBasicBlock blk;
  blk.id = 0;
  for (std::string_view p : patterns) {
    blk.AddPatternOnly(std::string(p));
  }
  cfg.rpo_blocks.push_back(std::move(blk));
  return cfg;
}

class VirtualRegsModelDifferentialTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    ctx = new GccContext();
    hooks = new FunctionHooks(ctx);
  }

  static void TearDownTestSuite() {
    delete hooks;
    hooks = nullptr;
    delete ctx;
    ctx = nullptr;
  }

  static void ExpectExactLiveGccParity(const RtlControlFlowGraph& pre_cfg,
                                       const CompilationProfile& profile, std::string_view label,
                                       bool check_max_regno = true,
                                       std::string_view function_name = "") {
    hooks->ApplyCompilationProfile(profile);
    const RtlControlFlowGraph gcc_post = hooks->RunInstantiateVirtualRegs(*ctx, pre_cfg);
    const VirtualRegsPassResult model_res =
        RunInstantiateVirtualRegsPass(pre_cfg, profile, function_name);
    ASSERT_TRUE(model_res.ok) << label << ": model error: " << model_res.error_detail;
    const RtlCfgPassComparison cmp = model_res.post_cfg.CompareAgainst(gcc_post);
    EXPECT_TRUE(cmp.MatchesExactly())
        << label << ":\n  diff: " << cmp.mismatch_detail
        << "\n  model max_regno=" << model_res.post_cfg.sideband.max_regno
        << " gcc max_regno=" << gcc_post.sideband.max_regno;
    if (check_max_regno) {
      EXPECT_EQ(model_res.post_cfg.sideband.max_regno, gcc_post.sideband.max_regno) << label;
    }
    const VirtualRegsReplayResult replay =
        VerifyInstantiateVirtualRegsReplay(pre_cfg, gcc_post, profile, function_name);
    EXPECT_TRUE(replay.exact_match) << label << ": " << replay.first_diff_detail;
    EXPECT_TRUE(replay.mismatched_blocks.empty()) << label;
    EXPECT_TRUE(replay.pointer_regnos_match) << label;
  }

  static GccContext* ctx;
  static FunctionHooks* hooks;
};

GccContext* VirtualRegsModelDifferentialTest::ctx = nullptr;
FunctionHooks* VirtualRegsModelDifferentialTest::hooks = nullptr;

TEST(VirtualRegsModelUnitTest, ComputeOffsetsAndPlusConstantExactSemantics) {
  RtlSidebandState sb;
  sb.outgoing_args_size = 24;

  const combine_model::CombineTargetConfig o32 = combine_model::CombineTargetConfig::FromProfile(
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1"}});
  const VirtualRegsOffsets off_o32 = ComputeVirtualRegsOffsets(sb, o32);
  EXPECT_EQ(off_o32.pmode, RtlMachineMode::kSi);
  EXPECT_EQ(off_o32.in_arg_offset, 0);
  EXPECT_EQ(off_o32.var_offset, 24);
  EXPECT_EQ(off_o32.dynamic_offset, 24);
  EXPECT_EQ(off_o32.out_arg_offset, 0);

  const combine_model::CombineTargetConfig abicalls =
      combine_model::CombineTargetConfig::FromProfile(
          {.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mabicalls"}});
  const VirtualRegsOffsets off_abi = ComputeVirtualRegsOffsets(sb, abicalls);
  EXPECT_EQ(off_abi.pmode, RtlMachineMode::kSi);
  EXPECT_EQ(off_abi.var_offset, 32);
  EXPECT_EQ(off_abi.dynamic_offset, 24);
  EXPECT_EQ(off_abi.in_arg_offset, 0);
  EXPECT_EQ(off_abi.out_arg_offset, 0);

  const combine_model::CombineTargetConfig long64_abi =
      combine_model::CombineTargetConfig::FromProfile(
          {.optimize_level = 2, .c_flags = {"-O2", "-mips3", "-mlong64", "-mabicalls"}});
  const VirtualRegsOffsets off_l64 = ComputeVirtualRegsOffsets(sb, long64_abi);
  EXPECT_EQ(off_l64.pmode, RtlMachineMode::kDi);
  EXPECT_EQ(off_l64.var_offset, 32);
  EXPECT_EQ(off_l64.dynamic_offset, 24);

  // `explow.c:58-59`: 32-bit `HOST_WIDE_INT` wraparound on `CONST_INT`.
  const RtlExpr wrapped = PlusConstant(MustParse("(const_int 2147483647)"), 1);
  EXPECT_EQ(wrapped.op, RtlOp::kConstInt);
  EXPECT_EQ(wrapped.int_val, -2147483648LL);

  // `explow.c:97-130`: `SYMBOL_REF` + delta wraps in `CONST`; canceling to 0 unwraps.
  const RtlExpr sym_plus = PlusConstant(MustParse("(symbol_ref:SI (\"g_buf\"))"), 16);
  EXPECT_EQ(sym_plus.ToGccPrintRtlString(),
            "(const:SI (plus:SI (symbol_ref:SI (\"g_buf\")) (const_int 16)))");
  const RtlExpr sym_cancel = PlusConstant(sym_plus, -16);
  EXPECT_EQ(sym_cancel.ToGccPrintRtlString(), "(symbol_ref:SI (\"g_buf\"))");

  // `explow.c:90-113`: `CONST(PLUS(MINUS(L1, L2), -8)) + 8` returns raw unwrapped `MINUS`.
  const RtlExpr const_minus =
      MustParse("(const:SI (plus:SI (minus:SI (label_ref L1) (label_ref L2)) (const_int -8)))");
  const RtlExpr canceled_minus = PlusConstant(const_minus, 8);
  EXPECT_EQ(canceled_minus.op, RtlOp::kMinus);
  EXPECT_EQ(canceled_minus.ToGccPrintRtlString(), "(minus:SI (label_ref L1) (label_ref L2))");

  // `explow.c:61-72`: `CONST_DOUBLE` 64-bit carry into high word.
  const RtlExpr cd = MustParse("(const_double (const_int 0) -1 0)");
  const RtlExpr cd_plus = PlusConstant(cd, 1);
  EXPECT_EQ(cd_plus.op, RtlOp::kConstDouble);
  EXPECT_EQ(cd_plus.int_val, 0);
  EXPECT_EQ(cd_plus.int_val_high, 1);
}

TEST_F(VirtualRegsModelDifferentialTest, LiveGccAllFourVirtualRegsZeroSimplifyAndAbicalls) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile o2_abi{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mabicalls"}};

  // All 4 virtual regs (68..71), `var_offset = 16`, `dynamic_offset = 16`,
  // plus zero-offset simplification `(plus (reg 69) -16) -> (reg 30 $fp)`.
  const RtlControlFlowGraph pre = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 72) (mem:SI (reg:SI 68)))",
          "(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 68) (const_int 16))))",
          "(set (reg:SI 74) (mem:SI (reg:SI 69)))",
          "(set (reg:SI 75) (mem:SI (plus:SI (reg:SI 69) (const_int -16))))",
          "(set (reg:SI 76) (mem:SI (plus:SI (reg:SI 69) (const_int 12))))",
          "(set (reg:SI 77) (reg:SI 70))",
          "(set (reg:SI 78) (plus:SI (reg:SI 70) (const_int -16)))",
          "(set (mem:SI (reg:SI 71)) (reg:SI 72))",
          "(set (mem:SI (plus:SI (reg:SI 71) (const_int 8))) (reg:SI 73))",
          "(set (reg/i:SI 2 v0) (reg:SI 74))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/80);

  ExpectExactLiveGccParity(pre, o2, "all_4_vregs_o2");
  ExpectExactLiveGccParity(pre, o2_abi, "all_4_vregs_abicalls");
}

TEST_F(VirtualRegsModelDifferentialTest, LiveGccSplitS1LargeIntAndNeg32768) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // S1 large-int (`32760 + 16 = 32776`, not `SMALL_INT`) and `-32768`
  // (`-32784 + 16 = -32768`, rejected by `addsi3_internal` `mips.md:380`).
  const RtlControlFlowGraph pre = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 72) (plus:SI (reg:SI 69) (const_int 32760)))",
          "(set (reg:SI 73) (plus:SI (reg:SI 69) (const_int -32784)))",
          "(set (reg:SI 74) (plus:SI (reg:SI 70) (const_int 40000)))",
          "(set (reg/i:SI 2 v0) (reg:SI 72))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/75);

  ExpectExactLiveGccParity(pre, o2, "split_s1_large_and_neg32768");
}

TEST_F(VirtualRegsModelDifferentialTest, LiveGccSplitS2BareVirtualRegForceOperand) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // S2a: bare virtual reg in store value (`(set (mem) (reg 69))`) with `var_offset = 16`
  // cannot become `(set (mem) (plus $fp 16))` -> `force_operand` emits 1 add.
  const RtlControlFlowGraph s2a = MakeSingleBlockRtlCfg(
      {
          "(set (mem:SI (reg:SI 72)) (reg:SI 69))",
          "(set (mem:SI (reg:SI 72)) (reg:SI 70))",
          "(set (reg/i:SI 2 v0) (const_int 0))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/73);
  ExpectExactLiveGccParity(s2a, o2, "split_s2a_small_offset");

  // S2b: bare virtual reg with `var_offset = 32768` -> `force_operand` emits
  // `copy_to_mode_reg(32768)` (no `REG_EQUAL`) + `add`.
  const RtlControlFlowGraph s2b = MakeSingleBlockRtlCfg(
      {
          "(set (mem:SI (reg:SI 72)) (reg:SI 69))",
          "(set (reg:SI 73) (reg:SI 70))",
          "(set (reg/i:SI 2 v0) (reg:SI 73))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/32768, /*max_regno=*/74);
  ExpectExactLiveGccParity(s2b, o2, "split_s2b_large_offset");
}

TEST_F(VirtualRegsModelDifferentialTest, LiveGccSplitS3NestedPlusMdebugaBurntPseudoDoubleRegEqual) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile o2_debuga{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mdebuga"}};

  // `-mdebuga` rejects `(plus $fp 32776)` inside `MEM:SI`, burning temp at `function.c:2793`
  // before falling into S3 `force_operand`, while `movstrsi_internal`'s `MEM:BLK` accepts
  // `32752 + 16 = 32768` in-place (`mips.h:2320`, `GET_MODE_SIZE(BLKmode) == 0`).
  const RtlControlFlowGraph mdebuga_mem = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 69) (const_int 32760))))",
          "(parallel[ (set (mem:BLK (plus:SI (reg:SI 69) (const_int 32752))) "
          "(mem:BLK (reg:SI 73))) (clobber (scratch:SI)) (clobber (scratch:SI)) "
          "(clobber (scratch:SI)) (clobber (scratch:SI)) (use (const_int 16)) "
          "(use (const_int 4)) (use (const_int 0)) ] )",
          "(set (reg/i:SI 2 v0) (reg:SI 72))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/74);
  ExpectExactLiveGccParity(mdebuga_mem, o2_debuga, "split_s3_mdebuga_burnt_pseudo");

  // Nested `(plus (plus VIRT foo) CONST)` inside `MEM`:
  // 1) small new_offset `16 + 16 = 32`
  // 2) `-32768` new_offset `-32784 + 16 = -32768` triggering `gen_addsi3`'s
  //    `force_reg(-32768)` + `optabs.c:487-488` `add_equal_note` (DOUBLE `REG_EQUAL`!).
  const RtlControlFlowGraph nested_plus = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 73) (mem:SI (plus:SI (plus:SI (reg:SI 69) (reg:SI 72)) (const_int 16))))",
          "(set (reg:SI 74) (mem:SI (plus:SI (plus:SI (reg:SI 69) (reg:SI 72)) (const_int "
          "-32784))))",
          "(set (reg/i:SI 2 v0) (reg:SI 74))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/75);
  ExpectExactLiveGccParity(nested_plus, o2, "split_s3_nested_plus_and_neg32768_double_reg_equal");
}

TEST_F(VirtualRegsModelDifferentialTest, LiveGccSplitS4SetVirtualDestAndDoubleRegEqual) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // S4: `SET` with virtual dest (`function.c:2673-2707`):
  // 1) `SET_SRC` is `REG`, `var_offset = 16` (`neg_offset = -16`).
  // 2) `SET_SRC` is `PLUS`, `outgoing_args_size = 0` (`neg_offset = 0`, still runs
  // `force_operand`!). 3) `SET_SRC` is `REG`, `var_offset = 32768` (`neg_offset = -32768` -> double
  // `REG_EQUAL`!).
  const RtlControlFlowGraph s4_small = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 69) (reg:SI 72))",
          "(set (reg:SI 70) (plus:SI (reg:SI 72) (const_int 8)))",
          "(set (reg/i:SI 2 v0) (const_int 0))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/73);
  ExpectExactLiveGccParity(s4_small, o2, "split_s4_small_offset");

  const RtlControlFlowGraph s4_zero_plus = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 69) (plus:SI (reg:SI 72) (const_int 4)))",
          "(set (reg:SI 71) (reg:SI 72))",
          "(set (reg/i:SI 2 v0) (const_int 0))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/0, /*max_regno=*/73);
  ExpectExactLiveGccParity(s4_zero_plus, o2, "split_s4_zero_offset_plus_src");

  const RtlControlFlowGraph s4_neg32768 = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 69) (reg:SI 72))",
          "(set (reg/i:SI 2 v0) (const_int 0))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/32768, /*max_regno=*/73);
  ExpectExactLiveGccParity(s4_neg32768, o2, "split_s4_neg32768_double_reg_equal");
}

TEST_F(VirtualRegsModelDifferentialTest,
       LiveGccPreserveSubexpressionsForceMemMinusMultAndValidateReplaceRtx) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile o0{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};
  const CompilationProfile o2_noforce{.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips1", "-fno-force-mem"}};
  const CompilationProfile o2_debuga{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mdebuga"}};
  const CompilationProfile o0_debuga{.optimize_level = 0, .c_flags = {"-O0", "-mips1", "-mdebuga"}};

  // 1. `preserve_subexpressions_p()` (`optabs.c:388-394`): non-`CONST_INT` symbol in S3
  //    reverses pseudo order and adds `REG_EQUAL` at `-O2` vs `-O0`, while `SYMBOL_REF_FLAG`
  //    (`/v`, cost `COSTS_N_INSNS(1) == 2`, NOT `> 2`) does NOT trigger `force_reg`.
  const RtlControlFlowGraph sym_s3 = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 69) (symbol_ref:SI (\"g_big\")))))",
          "(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 69) (symbol_ref/v:SI (\"g_small\")))))",
          "(set (reg/i:SI 2 v0) (reg:SI 72))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/74);
  ExpectExactLiveGccParity(sym_s3, o2_debuga, "preserve_subexpr_o2_debuga");
  ExpectExactLiveGccParity(sym_s3, o0_debuga, "preserve_subexpr_o0_debuga");

  // 2. `flag_force_mem` (`optabs.c:371-375`): nested `MEM` operand inside S3 `force_operand`.
  const RtlControlFlowGraph force_mem_s3 = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 73) (mem:SI (plus:SI (plus:SI (reg:SI 69) (mem:SI (reg:SI 72))) "
          "(const_int 4))))",
          "(set (reg/i:SI 2 v0) (reg:SI 73))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/74);
  ExpectExactLiveGccParity(force_mem_s3, o2, "force_mem_o2");
  ExpectExactLiveGccParity(force_mem_s3, o2_noforce, "force_mem_o2_no_force_mem");
  ExpectExactLiveGccParity(force_mem_s3, o0, "force_mem_o0");

  // 3. `MINUS` and `MULT` (power-of-2 shift, `synth_mult` * 3, * 12, and non-const `mulsi3`)
  //    inside `force_operand` (`expr.c:3699-3723`).
  const RtlControlFlowGraph minus_mult_s3 = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 74) (mem:SI (plus:SI (plus:SI (reg:SI 69) "
          "(minus:SI (reg:SI 72) (const_int 8))) (const_int 4))))",
          "(set (reg:SI 75) (mem:SI (plus:SI (plus:SI (reg:SI 69) "
          "(minus:SI (reg:SI 72) (reg:SI 73))) (const_int 4))))",
          "(set (reg:SI 76) (mem:SI (plus:SI (plus:SI (reg:SI 69) "
          "(mult:SI (reg:SI 72) (const_int 4))) (const_int 4))))",
          "(set (reg:SI 77) (mem:SI (plus:SI (plus:SI (reg:SI 69) "
          "(mult:SI (reg:SI 72) (const_int 3))) (const_int 4))))",
          "(set (reg:SI 78) (mem:SI (plus:SI (plus:SI (reg:SI 69) "
          "(mult:SI (reg:SI 72) (reg:SI 73))) (const_int 4))))",
          "(set (reg/i:SI 2 v0) (reg:SI 74))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/79);
  ExpectExactLiveGccParity(minus_mult_s3, o2, "force_operand_minus_mult_o2");
  ExpectExactLiveGccParity(minus_mult_s3, o0, "force_operand_minus_mult_o0");

  // 4. `validate_replace_rtx` `match_dup` (`recog.c:332-517`): `divmodsi4` where
  //    both `div` and `mod` share `(reg:SI 69)` with `var_offset = 16`.
  const RtlControlFlowGraph match_dup = MakeSingleBlockRtlCfg(
      {
          "(parallel[ (set (reg:SI 73) (div:SI (reg:SI 69) (reg:SI 72))) "
          "(set (reg:SI 74) (mod:SI (reg:SI 69) (reg:SI 72))) "
          "(clobber (scratch:SI)) (clobber (scratch:SI)) (clobber (scratch:SI)) ] )",
          "(set (reg/i:SI 2 v0) (reg:SI 73))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/75);
  ExpectExactLiveGccParity(match_dup, o2, "validate_replace_rtx_divmod_match_dup");
}

TEST_F(VirtualRegsModelDifferentialTest,
       LiveGccVolatileOkVisitOrderRegNotesCallInsnAndPointerRegnos) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile o2_debuga{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mdebuga"}};

  // 1. `MEM /v` (`volatile_ok = 1`), binary child visit order (`XEXP(1)` before `XEXP(0)`
  //    verified via distinct pseudo numbers!), `REG_NOTES` (`object = NULL`, including
  //    out-of-range `-mdebuga` `MEM` inside `REG_EQUAL`), and `pointer_regnos` invariance.
  const RtlControlFlowGraph vol_and_notes = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 72) (mem/v:SI (plus:SI (reg:SI 69) (const_int 4)))) "
          "(expr_list:REG_EQUAL (mem:SI (plus:SI (reg:SI 69) (const_int 40000))) (nil))",
          "(set (reg:SI 73) (plus:SI (reg:SI 69) (reg:SI 70)))",
          "(set (reg/i:SI 2 v0) (reg:SI 73))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/74, /*pointer_regnos=*/{72});
  ExpectExactLiveGccParity(vol_and_notes, o2_debuga, "volatile_ok_visit_order_and_reg_notes");

  // 2. `CALL_INSN` `REG_NOTES` drop (`gcc_context.cc:4666, 4700`) and `call_fusage` invariance.
  RtlControlFlowGraph call_cfg;
  call_cfg.pass = RtlPassKind::kRtl;
  call_cfg.sideband.outgoing_args_size = 16;
  call_cfg.sideband.max_regno = 74;
  call_cfg.sideband.pointer_regnos = {72};
  RtlBasicBlock blk;
  blk.id = 0;
  blk.AddPatternOnly("(set (reg:SI 4 a0) (mem:SI (reg:SI 69)))");
  RtlInsn call_insn;
  call_insn.canonical_pattern =
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16))) "
      "(clobber (reg:SI 31 ra)) ] ) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))";
  call_insn.has_explicit_call_fusage = true;
  call_insn.call_fusage = {MustParse("(use (reg:SI 4 a0))"), MustParse("(use (reg:SI 69))")};
  blk.AddInsn(std::move(call_insn));
  blk.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 2 v0))");
  blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
  call_cfg.rpo_blocks.push_back(std::move(blk));
  ExpectExactLiveGccParity(call_cfg, o2, "call_insn_reg_notes_drop_and_fusage_invariance");
}

TEST_F(VirtualRegsModelDifferentialTest,
       LiveGccPicScratchOp0PreserveAsmTrailingClobberSetOrderAndReplayMismatch) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile o0{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};
  const CompilationProfile o2_pic{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-fpic"}};
  const CompilationProfile o2_debuga{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mdebuga"}};

  // 1. `-fpic` `pic_address_needs_scratch` in S1 (`gen_move_insn`) and S3 (`force_reg`).
  const RtlControlFlowGraph pic_cfg = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 72) (plus:SI (reg:SI 69) "
          "(const:SI (plus:SI (symbol_ref:SI (\"g_arr\")) (const_int 40000)))))",
          "(set (reg:SI 73) (mem:SI (plus:SI (reg:SI 69) "
          "(const:SI (plus:SI (symbol_ref:SI (\"g_arr\")) (const_int 40000))))))",
          "(set (reg/i:SI 2 v0) (reg:SI 73))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/74);
  ExpectExactLiveGccParity(pic_cfg, o2_pic, "pic_address_needs_scratch_s1_and_s3");

  // 2. `preserve_subexpressions_p()` on `op0` (`optabs.c:388-390`) via `MINUS` with
  //    expensive `SYMBOL_REF` in `op0` at `-O2` vs `-O0`.
  const RtlControlFlowGraph op0_preserve = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 73) (mem:SI (plus:SI (plus:SI (reg:SI 69) "
          "(minus:SI (symbol_ref:SI (\"g_sym\")) (reg:SI 72))) (const_int 4))))",
          "(set (reg/i:SI 2 v0) (reg:SI 73))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/74);
  ExpectExactLiveGccParity(op0_preserve, o2, "preserve_subexpr_op0_o2");
  ExpectExactLiveGccParity(op0_preserve, o0, "preserve_subexpr_op0_o0");

  // 3. `ASM_OPERANDS` with volatile `MEM` virtual reg (`recog.c:108-128`),
  //    trailing-`CLOBBER` stripping on `PARALLEL` (`recog.c:251-279`), and
  //    `SET_DEST` -> `SET_SRC` visit order (`function.c:2709-2711`).
  const RtlControlFlowGraph asm_clob_order = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 72) (asm_operands:SI (\"nop\") (\"=r\") 0 "
          "[ (mem/v:SI (plus:SI (reg:SI 69) (const_int 4))) ] "
          "[ (asm_input:SI (\"m\")) ] (\"t.c\") 1))",
          "(parallel[ (set (reg:SI 73) (mem:SI (plus:SI (reg:SI 69) (const_int 8)))) "
          "(clobber (reg:SI 74)) ] )",
          "(set (mem:SI (plus:SI (reg:SI 69) (const_int 32760))) (reg:SI 69))",
          "(set (reg/i:SI 2 v0) (reg:SI 73))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/75);
  ExpectExactLiveGccParity(asm_clob_order, o2_debuga,
                           "asm_operands_trailing_clobber_and_set_dest_before_src");

  // 4. Negative replay verification: mismatched instruction and mismatched `pointer_regnos`
  //    must be accurately reported by `VerifyInstantiateVirtualRegsReplay`.
  const RtlControlFlowGraph expected_bad = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 72) (mem:SI (reg:SI 30 $fp)))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/73, /*pointer_regnos=*/{72});
  const RtlControlFlowGraph pre_small = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 72) (mem:SI (reg:SI 69)))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/73, /*pointer_regnos=*/{});
  const VirtualRegsReplayResult bad_replay =
      VerifyInstantiateVirtualRegsReplay(pre_small, expected_bad, o2);
  EXPECT_FALSE(bad_replay.exact_match);
  EXPECT_EQ(bad_replay.mismatched_blocks, (absl::btree_set<size_t>{0}));
  EXPECT_FALSE(bad_replay.pointer_regnos_match);
  EXPECT_FALSE(bad_replay.first_diff_detail.empty());
}

TEST(VirtualRegsModelUnitTest, PureModelMips3Long64DImodePointers) {
  // Pure model verification for `-mips3 -mlong64` (`Pmode == DImode`, `mips.h:2641`):
  // not run live through `gcc_harness` because `gcc_context.cc:885, 2679` hardcodes `SImode`
  // for `virtual_*_rtx` and `arg_pointer_rtx`.
  const CompilationProfile l64{.optimize_level = 2,
                               .c_flags = {"-O2", "-mips3", "-mlong64", "-mabicalls"}};
  const RtlControlFlowGraph pre = MakeSingleBlockRtlCfg(
      {
          "(set (reg:DI 72) (mem:DI (reg:DI 68)))",
          "(set (reg:DI 73) (plus:DI (reg:DI 69) (const_int 32760)))",
          "(set (reg:DI 74) (mem:DI (plus:DI (plus:DI (reg:DI 69) (reg:DI 72)) (const_int "
          "-32792))))",
          "(set (reg:DI 69) (reg:DI 72))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/75);
  // Under `-mabicalls`, `var_offset = 16 + 8 = 24`.
  // Insn 0: `(mem:DI (reg:DI 0 argp))`.
  // Insn 1: `32760 + 24 = 32784` -> S1 emits `(set (reg:DI 75) (const_int 32784))` + `plus:DI $fp
  // r75`. Insn 2: `-32792 + 24 = -32768` -> burns `r76`, `force_operand` emits `r77 = $fp + r72`,
  //         `r78 = r77 + r79` with `r79 = -32768` (`REG_EQUAL`) and `REG_EQUAL (plus:DI r77
  //         -32768)`.
  // Insn 3: S4 `SET_DEST == 69`, `neg_offset = -24` -> emits `r80 = r72 + -24` + `(set $fp r80)`.
  const VirtualRegsPassResult res = RunInstantiateVirtualRegsPass(pre, l64);
  ASSERT_TRUE(res.ok) << res.error_detail;
  ASSERT_EQ(res.post_cfg.rpo_blocks.size(), 1u);
  EXPECT_EQ(res.post_cfg.sideband.max_regno, 81);
  const auto& insns = res.post_cfg.rpo_blocks[0].instructions;
  ASSERT_EQ(insns.size(), 9u);
  EXPECT_EQ(insns[0], "(set (reg:DI 72) (mem:DI (reg:DI 0 argp)))");
  EXPECT_EQ(insns[1], "(set (reg:DI 75) (const_int 32784))");
  EXPECT_EQ(insns[2], "(set (reg:DI 73) (plus:DI (reg:DI 30 $fp) (reg:DI 75)))");
  EXPECT_EQ(insns[3], "(set (reg:DI 77) (plus:DI (reg:DI 30 $fp) (reg:DI 72)))");
  EXPECT_EQ(insns[4],
            "(set (reg:DI 79) (const_int -32768)) (expr_list:REG_EQUAL (const_int -32768) (nil))");
  EXPECT_EQ(insns[5],
            "(set (reg:DI 78) (plus:DI (reg:DI 77) (reg:DI 79))) "
            "(expr_list:REG_EQUAL (plus:DI (reg:DI 77) (const_int -32768)) (nil))");
  EXPECT_EQ(insns[6], "(set (reg:DI 74) (mem:DI (reg:DI 78)))");
  EXPECT_EQ(insns[7], "(set (reg:DI 80) (plus:DI (reg:DI 72) (const_int -24)))");
  EXPECT_EQ(insns[8], "(set (reg:DI 30 $fp) (reg:DI 80))");
}

TEST(VirtualRegsModelUnitTest, StrictRtxEqualPRecursiveArgPointerDistinction) {
  const RtlExpr argp = RtlExpr::MakeArgPointerReg(RtlMachineMode::kSi);
  const RtlExpr zero = MustParse("(reg:SI 0 $0)");
  EXPECT_FALSE(StrictRtxEqualP(argp, zero));
  EXPECT_TRUE(StrictRtxEqualP(argp, RtlExpr::MakeArgPointerReg(RtlMachineMode::kSi)));
  EXPECT_TRUE(StrictRtxEqualP(zero, MustParse("(reg:SI 0 $0)")));

  const RtlExpr plus_argp = MustParse("(plus:SI (reg:SI 0 argp) (const_int 4))");
  const RtlExpr plus_zero = MustParse("(plus:SI (reg:SI 0 $0) (const_int 4))");
  EXPECT_FALSE(StrictRtxEqualP(plus_argp, plus_zero));
  EXPECT_TRUE(StrictRtxEqualP(plus_argp, MustParse("(plus:SI (reg:SI 0 argp) (const_int 4))")));

  const RtlExpr mem_argp = MustParse("(mem:SI (plus:SI (reg:SI 0 argp) (const_int 4)))");
  const RtlExpr mem_zero = MustParse("(mem:SI (plus:SI (reg:SI 0 $0) (const_int 4)))");
  EXPECT_FALSE(StrictRtxEqualP(mem_argp, mem_zero));
  EXPECT_TRUE(
      StrictRtxEqualP(mem_argp, MustParse("(mem:SI (plus:SI (reg:SI 0 argp) (const_int 4)))")));
}

extern "C" {
int GccAsmNOperands(rtx_def* body) asm("asm_noperands");
}  // extern "C"

TEST_F(VirtualRegsModelDifferentialTest, LiveGccMultiOutputParallelAsmOperandsSharedInputVec) {
  // 1. In-place 2-output `PARALLEL` `ASM_OPERANDS` consuming `(mem:SI (reg:SI 69))`
  //    (shared input/constraint vectors are natively linked by `gcc_context.cc:2653-2697`).
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const RtlControlFlowGraph in_place_asm = MakeSingleBlockRtlCfg(
      {
          "(parallel[ "
          "(set (reg:SI 72) (asm_operands/v:SI (\"nop\") (\"=r\") 0 "
          "[ (mem:SI (reg:SI 69)) ] "
          "[ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
          "(set (reg:SI 73) (asm_operands/v:SI (\"nop\") (\"=r\") 1 "
          "[ (mem:SI (reg:SI 69)) ] "
          "[ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
          "] )",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/74);
  ExpectExactLiveGccParity(in_place_asm, o2, "multi_out_asm_in_place");
  const VirtualRegsPassResult in_place_res = RunInstantiateVirtualRegsPass(in_place_asm, o2);
  ASSERT_TRUE(in_place_res.ok) << in_place_res.error_detail;
  ASSERT_EQ(in_place_res.post_cfg.rpo_blocks[0].instructions.size(), 1u);
  EXPECT_EQ(in_place_res.post_cfg.sideband.max_regno, 74);

  // 2. 2-output `PARALLEL` `ASM_OPERANDS` whose shared input fails `-mdebuga`
  //    address validation and triggers an S3 split: sibling arms stay synchronized
  //    and only ONE split sequence (not two!) is emitted.
  const CompilationProfile o2_debuga{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mdebuga"}};
  const RtlControlFlowGraph split_asm = MakeSingleBlockRtlCfg(
      {
          "(parallel[ "
          "(set (reg:SI 72) (asm_operands/v:SI (\"nop\") (\"=r\") 0 "
          "[ (mem:SI (plus:SI (reg:SI 69) (const_int 32760))) ] "
          "[ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
          "(set (reg:SI 73) (asm_operands/v:SI (\"nop\") (\"=r\") 1 "
          "[ (mem:SI (plus:SI (reg:SI 69) (const_int 32760))) ] "
          "[ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
          "] )",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/74);
  ExpectExactLiveGccParity(split_asm, o2_debuga, "multi_out_asm_mdebuga_s3_split");
  const VirtualRegsPassResult split_res = RunInstantiateVirtualRegsPass(split_asm, o2_debuga);
  ASSERT_TRUE(split_res.ok) << split_res.error_detail;
  EXPECT_EQ(split_res.post_cfg.sideband.max_regno, 77);
  const auto& insns = split_res.post_cfg.rpo_blocks[0].instructions;
  ASSERT_EQ(insns.size(), 3u);
  EXPECT_EQ(insns[0], "(set (reg:SI 76) (const_int 32776))");
  EXPECT_EQ(insns[1], "(set (reg:SI 75) (plus:SI (reg:SI 30 $fp) (reg:SI 76)))");
  EXPECT_EQ(insns[2],
            "(parallel[ "
            "(set (reg:SI 72) (asm_operands/v:SI (\"nop\") (\"=r\") 0[ (mem:SI (reg:SI 75)) ] "
            "[ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
            "(set (reg:SI 73) (asm_operands/v:SI (\"nop\") (\"=r\") 1[ (mem:SI (reg:SI 75)) ] "
            "[ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
            "] )");
}

TEST_F(VirtualRegsModelDifferentialTest, LiveGccTrailingClobberStripCollapseAndShrinkPathSafety) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // 1. 2-element `PARALLEL` collapse during recursive traversal of a trailing
  //    `(clobber (plus:SI (reg:SI 69) (reg:SI 68)))`:
  //    - Insn 0 has non-empty `SET_SRC` `(plus:SI (reg:SI 73) (reg:SI 74))` so
  //      unadjusted path `[1, 0]` would alias element 0's `SET_SRC`.
  //    - Insn 1 has leaf `SET_SRC` `(reg:SI 73)` so `[1, 0]` would index OOB.
  const RtlControlFlowGraph collapse_cfg = MakeSingleBlockRtlCfg(
      {
          "(parallel[ (set (reg:SI 72) (plus:SI (reg:SI 73) (reg:SI 74))) "
          "(clobber (plus:SI (reg:SI 69) (reg:SI 68))) ] )",
          "(parallel[ (set (reg:SI 72) (reg:SI 73)) "
          "(clobber (plus:SI (reg:SI 69) (reg:SI 68))) ] )",
          "(set (reg/i:SI 2 v0) (reg:SI 72))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/75);
  ExpectExactLiveGccParity(collapse_cfg, o2, "trailing_clobber_2elem_parallel_collapse");
  const VirtualRegsPassResult collapse_res = RunInstantiateVirtualRegsPass(collapse_cfg, o2);
  ASSERT_TRUE(collapse_res.ok) << collapse_res.error_detail;
  EXPECT_EQ(collapse_res.post_cfg.sideband.max_regno, 75);
  EXPECT_EQ(collapse_res.post_cfg.rpo_blocks[0].instructions[0],
            "(set (reg:SI 72) (plus:SI (reg:SI 73) (reg:SI 74)))");
  EXPECT_EQ(collapse_res.post_cfg.rpo_blocks[0].instructions[1], "(set (reg:SI 72) (reg:SI 73))");

  // 2. 4-element `PARALLEL` shrink (`mulsi3_internal` with 2 scratches + extra
  //    4th trailing `(clobber (plus:SI (reg:SI 69) (reg:SI 68)))` stripped down
  //    to 3-element `PARALLEL` during traversal of element 3).
  const RtlControlFlowGraph shrink_cfg = MakeSingleBlockRtlCfg(
      {
          "(parallel[ (set (reg:SI 72) (mult:SI (reg:SI 73) (reg:SI 74))) "
          "(clobber (scratch:SI)) (clobber (scratch:SI)) "
          "(clobber (plus:SI (reg:SI 69) (reg:SI 68))) ] )",
          "(set (reg/i:SI 2 v0) (reg:SI 72))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/16, /*max_regno=*/75);
  ExpectExactLiveGccParity(shrink_cfg, o2, "trailing_clobber_4elem_parallel_shrink");
  const VirtualRegsPassResult shrink_res = RunInstantiateVirtualRegsPass(shrink_cfg, o2);
  ASSERT_TRUE(shrink_res.ok) << shrink_res.error_detail;
  EXPECT_EQ(shrink_res.post_cfg.sideband.max_regno, 75);
  EXPECT_EQ(shrink_res.post_cfg.rpo_blocks[0].instructions[0],
            "(parallel[ (set (reg:SI 72) (mult:SI (reg:SI 73) (reg:SI 74))) "
            "(clobber (scratch:SI)) (clobber (scratch:SI)) ] )");
}

TEST_F(VirtualRegsModelDifferentialTest, MalformedMultiOutputParallelAsmOperandsRejectedNoOob) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  struct BadCase {
    const char* label;
    const char* sexpr;
  };
  static constexpr BadCase kCases[] = {
      // 1. Mismatched input exprs with arm 0 strictly deeper than arm 1
      //    (`(mem (plus (reg 69) 4))` vs `(mem (reg 69))`) — must NOT alias or crash OOB.
      {
          "mismatched_input_expr_deeper_arm0",
          "(parallel[ "
          "(set (reg:SI 72) (asm_operands/v:SI (\"nop\") (\"=r\") 0 "
          "[ (mem:SI (plus:SI (reg:SI 69) (const_int 4))) ] [ (asm_input:SI (\"m\")) ] (\"t.c\") "
          "1)) "
          "(set (reg:SI 73) (asm_operands/v:SI (\"nop\") (\"=r\") 1 "
          "[ (mem:SI (reg:SI 69)) ] [ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
          "] )",
      },
      // 2. Mismatched input constraints (`"m"` vs `"r"`).
      {
          "mismatched_input_constraint",
          "(parallel[ "
          "(set (reg:SI 72) (asm_operands/v:SI (\"nop\") (\"=r\") 0 "
          "[ (mem:SI (reg:SI 69)) ] [ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
          "(set (reg:SI 73) (asm_operands/v:SI (\"nop\") (\"=r\") 1 "
          "[ (mem:SI (reg:SI 69)) ] [ (asm_input:SI (\"r\")) ] (\"t.c\") 1)) "
          "] )",
      },
      // 3. Mismatched template strings (`"nop"` vs `"move %0,%1"`).
      {
          "mismatched_template_string",
          "(parallel[ "
          "(set (reg:SI 72) (asm_operands/v:SI (\"nop\") (\"=r\") 0 "
          "[ (mem:SI (reg:SI 69)) ] [ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
          "(set (reg:SI 73) (asm_operands/v:SI (\"move %0,%1\") (\"=r\") 1 "
          "[ (mem:SI (reg:SI 69)) ] [ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
          "] )",
      },
      // 4. `argp` vs `$0` input mismatch (`(mem (reg 0 argp))` vs `(mem (reg 0 $0))`),
      //    with `(mem (reg 68))` on arm 0 turning into `(mem (reg 0 argp))` before recog.
      {
          "argp_vs_zero_input_mismatch",
          "(parallel[ "
          "(set (reg:SI 72) (asm_operands/v:SI (\"nop\") (\"=r\") 0 "
          "[ (mem:SI (reg:SI 68)) ] [ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
          "(set (reg:SI 73) (asm_operands/v:SI (\"nop\") (\"=r\") 1 "
          "[ (mem:SI (reg:SI 0 $0)) ] [ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
          "] )",
      },
      // 5. Volatile flag mismatch on shared `MEM` input (`(mem/v ...)` vs `(mem ...)`).
      {
          "mem_volatile_flag_mismatch",
          "(parallel[ "
          "(set (reg:SI 72) (asm_operands/v:SI (\"nop\") (\"=r\") 0 "
          "[ (mem/v:SI (reg:SI 69)) ] [ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
          "(set (reg:SI 73) (asm_operands/v:SI (\"nop\") (\"=r\") 1 "
          "[ (mem:SI (reg:SI 69)) ] [ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
          "] )",
      },
  };

  hooks->ApplyCompilationProfile(o2);
  for (const BadCase& tc : kCases) {
    const RtlControlFlowGraph bad_cfg =
        MakeSingleBlockRtlCfg({tc.sexpr}, /*outgoing_args_size=*/16, /*max_regno=*/74);
    const VirtualRegsPassResult res = RunInstantiateVirtualRegsPass(bad_cfg, o2);
    EXPECT_FALSE(res.ok) << tc.label;
    EXPECT_FALSE(res.error_detail.empty()) << tc.label;

    // Verify exact live-GCC `asm_noperands` rejection on the materialized pattern.
    ctx->BeginFunction("harness_func");
    rtx_def* gcc_pat = ctx->ParseRtx(tc.sexpr);
    ASSERT_NE(gcc_pat, nullptr) << tc.label;
    EXPECT_EQ(GccAsmNOperands(gcc_pat), -1) << tc.label;
  }
}

TEST_F(VirtualRegsModelDifferentialTest, LiveGccEmbeddedPicTextSymbolAndLabelRefGetFnaddr) {
  const CompilationProfile embedded_pic{.optimize_level = 2,
                                        .c_flags = {"-O2", "-mips1", "-membedded-pic"}};
  ctx->BeginFunction("harness_func");

  // 1. Text `symbol_ref` virtual-reg S1 split under `-O2 -mips1 -membedded-pic`:
  //    emits `get_fnaddr` at function start with `VOIDmode` bracketed
  //    `(unspec[ (symbol_ref:SI ("harness_func")) ] 1)`.
  const RtlControlFlowGraph sym_cfg = MakeSingleBlockRtlCfg(
      {
          "(set (reg:SI 72) (plus:SI (reg:SI 69) (symbol_ref:SI (\"ext_text_fn\"))))",
          "(set (reg/i:SI 2 v0) (reg:SI 72))",
          "(use (reg/i:SI 2 v0))",
      },
      /*outgoing_args_size=*/0, /*max_regno=*/73);
  ExpectExactLiveGccParity(sym_cfg, embedded_pic, "embedded_pic_text_symbol_ref_s1");
  const VirtualRegsPassResult sym_res = RunInstantiateVirtualRegsPass(sym_cfg, embedded_pic);
  ASSERT_TRUE(sym_res.ok) << sym_res.error_detail;
  ASSERT_FALSE(sym_res.post_cfg.rpo_blocks[0].instructions.empty());
  EXPECT_EQ(sym_res.post_cfg.rpo_blocks[0].instructions[0],
            "(parallel[ (set (reg:SI 74) (unspec[ (symbol_ref:SI (\"harness_func\")) ] 1)) "
            "(clobber (reg:SI 31 ra)) ] )");

  // 2. `label_ref` virtual-reg S1 split under `-O2 -mips1 -membedded-pic` in a
  //    2-block CFG with labeled block 1 (`L0`).
  RtlControlFlowGraph lbl_cfg;
  lbl_cfg.pass = RtlPassKind::kRtl;
  lbl_cfg.sideband.outgoing_args_size = 0;
  lbl_cfg.sideband.max_regno = 73;
  RtlBasicBlock b0;
  b0.id = 0;
  b0.successors = {1};
  b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 69) (label_ref L0)))");
  RtlBasicBlock b1;
  b1.id = 1;
  b1.has_label = true;
  b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72))");
  b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
  lbl_cfg.rpo_blocks.push_back(std::move(b0));
  lbl_cfg.rpo_blocks.push_back(std::move(b1));
  ExpectExactLiveGccParity(lbl_cfg, embedded_pic, "embedded_pic_label_ref_s1");

  // 3. Non-default function name (`"custom_pic_fn"`) AND labeled entry block `L0`:
  //    `mips.c:890` emits `get_fnaddr` before `L0`, producing a new unlabeled
  //    entry block 0 (`successors = {1}`) and shifting all existing blocks by +1.
  ctx->BeginFunction("custom_pic_fn");
  RtlControlFlowGraph labeled_entry_cfg;
  labeled_entry_cfg.pass = RtlPassKind::kRtl;
  labeled_entry_cfg.sideband.outgoing_args_size = 0;
  labeled_entry_cfg.sideband.max_regno = 73;
  RtlBasicBlock le0;
  le0.id = 0;
  le0.has_label = true;
  le0.successors = {1};
  le0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 69) (symbol_ref:SI (\"ext_text_fn\"))))");
  RtlBasicBlock le1;
  le1.id = 1;
  le1.has_label = true;
  le1.predecessors = {0};
  le1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72))");
  le1.AddPatternOnly("(use (reg/i:SI 2 v0))");
  labeled_entry_cfg.rpo_blocks.push_back(std::move(le0));
  labeled_entry_cfg.rpo_blocks.push_back(std::move(le1));

  ExpectExactLiveGccParity(labeled_entry_cfg, embedded_pic, "embedded_pic_custom_fn_labeled_entry",
                           /*check_max_regno=*/true, "custom_pic_fn");
  const VirtualRegsPassResult le_res =
      RunInstantiateVirtualRegsPass(labeled_entry_cfg, embedded_pic, "custom_pic_fn");
  ASSERT_TRUE(le_res.ok) << le_res.error_detail;
  ASSERT_EQ(le_res.post_cfg.rpo_blocks.size(), 3u);
  EXPECT_FALSE(le_res.post_cfg.rpo_blocks[0].has_label);
  EXPECT_EQ(le_res.post_cfg.rpo_blocks[0].id, 0u);
  EXPECT_EQ(le_res.post_cfg.rpo_blocks[0].successors, (std::vector<size_t>{1}));
  ASSERT_EQ(le_res.post_cfg.rpo_blocks[0].instructions.size(), 1u);
  EXPECT_EQ(le_res.post_cfg.rpo_blocks[0].instructions[0],
            "(parallel[ (set (reg:SI 74) (unspec[ (symbol_ref:SI (\"custom_pic_fn\")) ] 1)) "
            "(clobber (reg:SI 31 ra)) ] )");
  EXPECT_TRUE(le_res.post_cfg.rpo_blocks[1].has_label);
  EXPECT_EQ(le_res.post_cfg.rpo_blocks[1].id, 1u);
  EXPECT_EQ(le_res.post_cfg.rpo_blocks[1].successors, (std::vector<size_t>{2}));
  EXPECT_EQ(le_res.post_cfg.rpo_blocks[1].predecessors, (std::vector<size_t>{0}));
  EXPECT_EQ(le_res.post_cfg.rpo_blocks[2].id, 2u);
  EXPECT_EQ(le_res.post_cfg.rpo_blocks[2].predecessors, (std::vector<size_t>{1}));
  ASSERT_EQ(le_res.emitted_insns_per_block.size(), 3u);
  EXPECT_EQ(le_res.emitted_insns_per_block[0], 1u);

  // Restore default function name for subsequent tests on the shared suite fixture.
  ctx->BeginFunction("harness_func");
}

TEST_F(VirtualRegsModelDifferentialTest, LiveGccPlusConstantVoidModeLabelRefWithNonZeroOffset) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // `explow.c:55, 125, 130`: `plus_constant((label_ref L0), 16)` preserves
  // `VOIDmode` (`(const (plus (label_ref L0) (const_int 16)))`, NOT `:SI`).
  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kRtl;
  pre.sideband.outgoing_args_size = 16;
  pre.sideband.max_regno = 73;
  RtlBasicBlock b0;
  b0.id = 0;
  b0.successors = {1};
  b0.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 69) (label_ref L0)))");
  RtlBasicBlock b1;
  b1.id = 1;
  b1.has_label = true;
  b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72))");
  b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
  pre.rpo_blocks.push_back(std::move(b0));
  pre.rpo_blocks.push_back(std::move(b1));

  ExpectExactLiveGccParity(pre, o2, "plus_constant_voidmode_label_ref_out16");
  const VirtualRegsPassResult res = RunInstantiateVirtualRegsPass(pre, o2);
  ASSERT_TRUE(res.ok) << res.error_detail;
  ASSERT_EQ(res.post_cfg.rpo_blocks[0].instructions.size(), 2u);
  EXPECT_EQ(res.post_cfg.rpo_blocks[0].instructions[0],
            "(set (reg:SI 73) (const (plus (label_ref L0) (const_int 16))))");

  // Unsigned 32-bit wrap in `PlusConstant` without signed-overflow UB.
  const RtlExpr max_ci = RtlExpr::MakeConstInt(std::numeric_limits<int32_t>::max());
  const RtlExpr wrapped = PlusConstant(max_ci, 1);
  EXPECT_EQ(wrapped.op, RtlOp::kConstInt);
  EXPECT_EQ(wrapped.int_val, std::numeric_limits<int32_t>::min());

  const RtlExpr sym_plus_max =
      MustParse("(const:SI (plus:SI (symbol_ref:SI (\"g\")) (const_int 2147483647)))");
  const RtlExpr sym_wrapped = PlusConstant(sym_plus_max, 1);
  EXPECT_EQ(sym_wrapped.ToGccPrintRtlString(),
            "(const:SI (plus:SI (symbol_ref:SI (\"g\")) (const_int -2147483648)))");
}

TEST(VirtualRegsModelUnitTest, FormatPatternAndNotesExactRecursesAndBoundsChecksGenericItems) {
  // 1. `(unspec[ (reg:SI 72) ] 0)` inside `REG_EQUAL` note.
  const RtlExpr pat_move = MustParse("(set (reg:SI 73) (reg:SI 72))");
  RtlRegNote eq_note;
  eq_note.list_op = RtlOp::kExprList;
  eq_note.kind = RtlMachineMode::kRegEqual;
  eq_note.datum = MustParse("(unspec[ (reg:SI 72) ] 0)");
  EXPECT_EQ(FormatPatternAndNotesExact(pat_move, {eq_note}),
            "(set (reg:SI 73) (reg:SI 72)) "
            "(expr_list:REG_EQUAL (unspec[ (reg:SI 72) ] 0) (nil))");

  // 2. `(unspec[ (reg:SI 72) ] 0)` inside `(use ...)`.
  const RtlExpr use_unspec = MustParse("(use (unspec[ (reg:SI 72) ] 0))");
  EXPECT_EQ(FormatPatternAndNotesExact(use_unspec, {}), "(use (unspec[ (reg:SI 72) ] 0))");

  // 3. Out-of-bounds `GenericItem` indices (including `SIZE_MAX` wrap) must never
  //    abort/throw via out-of-range indexing.
  RtlExpr bad_asm;
  bad_asm.op = RtlOp::kAsmOperands;
  bad_asm.mode = RtlMachineMode::kSi;
  bad_asm.generic_items.push_back(
      RtlExpr::GenericItem{.kind = RtlExpr::GenericItem::Kind::kParenQuotedString, .text = "nop"});
  bad_asm.generic_items.push_back(
      RtlExpr::GenericItem{.kind = RtlExpr::GenericItem::Kind::kBracketedChildSlice,
                           .child_index = 5,
                           .child_count = 3});
  bad_asm.generic_items.push_back(
      RtlExpr::GenericItem{.kind = RtlExpr::GenericItem::Kind::kBracketedChildSlice,
                           .child_index = std::numeric_limits<size_t>::max(),
                           .child_count = 2});
  bad_asm.generic_items.push_back(
      RtlExpr::GenericItem{.kind = RtlExpr::GenericItem::Kind::kChildExpr, .child_index = 99});
  EXPECT_EQ(FormatPatternAndNotesExact(bad_asm, {}), "(asm_operands:SI (\"nop\")[ ] [ ])");

  RtlExpr bad_unknown;
  bad_unknown.op = RtlOp::kUnknown;
  bad_unknown.raw_op = "custom_op";
  bad_unknown.generic_items.push_back(
      RtlExpr::GenericItem{.kind = RtlExpr::GenericItem::Kind::kChildExpr, .child_index = 42});
  bad_unknown.generic_items.push_back(
      RtlExpr::GenericItem{.kind = RtlExpr::GenericItem::Kind::kBracketedChildSlice,
                           .child_index = 10,
                           .child_count = 4});
  EXPECT_EQ(FormatPatternAndNotesExact(bad_unknown, {}), "(custom_op [])");
}

TEST(VirtualRegsModelUnitTest, VerifyReplayBlamesEffectiveLoopNoteAndCallFusageMismatches) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // 1. Effective `call_fusage` mismatch on block 1 when `expected` encodes
  //    `call_fusage` on `rtl_insns` vs inline-parsed `instructions`.
  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kRtl;
  pre.sideband.max_regno = 73;
  RtlBasicBlock b0;
  b0.id = 0;
  b0.successors = {1};
  b0.AddPatternOnly("(set (reg:SI 72) (const_int 1))");
  RtlBasicBlock b1;
  b1.id = 1;
  RtlInsn call_insn;
  call_insn.canonical_pattern = "(call (mem:QI (symbol_ref:SI (\"callee\"))) (const_int 0))";
  call_insn.has_explicit_call_fusage = true;
  call_insn.call_fusage = {MustParse("(use (reg:SI 4 a0))")};
  b1.AddInsn(call_insn);
  pre.rpo_blocks.push_back(std::move(b0));
  pre.rpo_blocks.push_back(std::move(b1));

  RtlControlFlowGraph exp_wrong_fu = pre;
  exp_wrong_fu.rpo_blocks[1].rtl_insns[0].call_fusage = {MustParse("(use (reg:SI 5 a1))")};
  const VirtualRegsReplayResult fu_res = VerifyInstantiateVirtualRegsReplay(pre, exp_wrong_fu, o2);
  EXPECT_FALSE(fu_res.exact_match);
  EXPECT_EQ(fu_res.mismatched_blocks, (absl::btree_set<size_t>{1}));

  // 2. Effective per-insn `loop_note_kind` mismatch when `rtl_insns` loop note
  //    metadata disagrees with `expected` at the same instruction index.
  RtlControlFlowGraph exp_wrong_note = pre;
  exp_wrong_note.rpo_blocks[0].rtl_insns[0].loop_note_kind = RtlLoopNoteKind::kLoopBeg;
  const VirtualRegsReplayResult note_res =
      VerifyInstantiateVirtualRegsReplay(pre, exp_wrong_note, o2);
  EXPECT_FALSE(note_res.exact_match);
  EXPECT_EQ(note_res.mismatched_blocks, (absl::btree_set<size_t>{0}));
}

// =============================================================================
// Full Shared Corpus Differential Parity Sweep (4,928 Cases, 32 Shards)
// =============================================================================

class VirtualRegsModelCorpusParityTest : public VirtualRegsModelDifferentialTest,
                                         public ::testing::WithParamInterface<RoundTripTestCase> {};

TEST_P(VirtualRegsModelCorpusParityTest, MatchesLiveGccInstantiateVirtualRegsBitForBit) {
  const RoundTripTestCase& tc = GetParam();
  const absl::StatusOr<const FunctionCompilationTrace*> cached_trace =
      gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
  ASSERT_TRUE(cached_trace.ok()) << tc.test_name << ": " << cached_trace.status();
  const FunctionCompilationTrace& trace = **cached_trace;

  const SubfunctionBoundarySnapshot* snap = nullptr;
  for (const SubfunctionBoundarySnapshot& s : trace.subfunction_snapshots) {
    if (s.subfunction_id == SubfunctionId::kInstantiateVirtualRegs) {
      snap = &s;
      break;
    }
  }
  ASSERT_NE(snap, nullptr) << tc.test_name << ": missing kInstantiateVirtualRegs snapshot";

  const CompilationProfile profile{
      .optimize_level = snap->optimize_level,
      .c_flags = snap->c_flags,
      .gp_symbol_sizes = snap->gp_symbol_sizes,
  };

  // 1. Exact bit-for-bit parity against the cached `kInstantiateVirtualRegs` trace snapshot.
  const VirtualRegsReplayResult snap_replay =
      VerifyInstantiateVirtualRegsReplay(snap->pre_state, snap->post_state, profile);
  EXPECT_TRUE(snap_replay.exact_match)
      << tc.test_name << " (snapshot parity): " << snap_replay.first_diff_detail;

  // 2. Exact bit-for-bit parity (including `sideband.max_regno`) against live GCC.
  ExpectExactLiveGccParity(snap->pre_state, profile, absl::StrCat(tc.test_name, " (live GCC)"));
}

INSTANTIATE_TEST_SUITE_P(AllSharedCorpusCases, VirtualRegsModelCorpusParityTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

}  // namespace
}  // namespace rom_nom_nom::lifter::virtual_regs_model
