#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/match.h"
#include "core/c_ast.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/right_inverse_verifier.h"
#include "gcc_harness/subfunction_inverse_provider.h"
#include "gcc_harness/toy_subfunction_inverses.h"
#include "gtest/gtest.h"

extern "C" {
extern char call_fixed_regs[];
extern char mips_reg_names[68][8];
extern int flag_pic;
extern int flag_signed_char;
extern int flag_volatile;
extern int flag_pcc_struct_return;
extern int flag_pack_struct;
extern int flag_float_store;
extern void* sizetype;
}  // extern "C"

namespace rom_nom_nom::gcc_harness {
namespace {

int TreeTypeSizeBytes(const void* type_node) {
  if (type_node == nullptr) {
    return -1;
  }
  const void* size_node =
      *reinterpret_cast<const void* const*>(static_cast<const char*>(type_node) + 32);
  if (size_node == nullptr) {
    return -1;
  }
  // `struct tree_int_cst::int_cst_low` sits at offset 24 (after 24-byte `tree_common`).
  const int64_t size_bits =
      *reinterpret_cast<const int64_t*>(static_cast<const char*>(size_node) + 24);
  return static_cast<int>(size_bits / 8);
}

TEST(GccContextTest, ParseRtxAndFormatRtxPreserveFlagsAndModes) {
  GccContext ctx;
  ctx.BeginFunction("flag_test");

  Rtx user_reg = ctx.ParseRtx("(reg/v:SI 72)");
  ASSERT_NE(user_reg, nullptr);
  EXPECT_EQ(user_reg->code, kReg);
  EXPECT_EQ(user_reg->mode, kSiMode);
  EXPECT_EQ(user_reg->volatil, 1u);
  EXPECT_EQ(ctx.FormatRtx(user_reg), "(reg/v:SI 72)");

  Rtx ret_reg = ctx.ParseRtx("(reg/i:SI 2 v0)");
  ASSERT_NE(ret_reg, nullptr);
  EXPECT_EQ(ret_reg->code, kReg);
  EXPECT_EQ(ret_reg->integrated, 1u);
  EXPECT_EQ(ctx.FormatRtx(ret_reg), "(reg/i:SI 2 v0)");

  Rtx struct_mem = ctx.ParseRtx("(mem/s:HI (plus:SI (reg:SI 4 a0) (const_int 6)))");
  ASSERT_NE(struct_mem, nullptr);
  EXPECT_EQ(struct_mem->code, kMem);
  EXPECT_EQ(struct_mem->mode, kHiMode);
  EXPECT_EQ(struct_mem->in_struct, 1u);
  EXPECT_EQ(ctx.FormatRtx(struct_mem), "(mem/s:HI (plus:SI (reg:SI 4 a0) (const_int 6)))");

  Rtx const_mem = ctx.ParseRtx("(mem/u:SI (symbol_ref:SI (\"g_table\")))");
  ASSERT_NE(const_mem, nullptr);
  EXPECT_EQ(const_mem->code, kMem);
  EXPECT_EQ(const_mem->unchanging, 1u);

  // Verify `ParseRtx` preserves explicit mode on comparison inside
  // `if_then_else` without secret mode coercion.
  Rtx cond_void =
      ctx.ParseRtx("(if_then_else (eq (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc))");
  ASSERT_NE(cond_void, nullptr);
  EXPECT_EQ(cond_void->fld[0].rtx->mode, kVoidMode);

  Rtx cond_si =
      ctx.ParseRtx("(if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc))");
  ASSERT_NE(cond_si, nullptr);
  EXPECT_EQ(cond_si->fld[0].rtx->mode, kSiMode);
}

TEST(GccContextTest, PseudoRegistersSharePointerIdentityWhileHardRegFlagsAreIsolated) {
  GccContext ctx;
  ctx.BeginFunction("reg_identity_test");

  Rtx p1 = ctx.ParseRtx("(reg:SI 75)");
  Rtx p2 = ctx.ParseRtx("(reg/v:SI 75)");
  ASSERT_NE(p1, nullptr);
  EXPECT_EQ(p1, p2);
  EXPECT_EQ(p1->volatil, 1u);

  Rtx hard_i = ctx.ParseRtx("(reg/i:SI 2 v0)");
  Rtx hard_plain = ctx.ParseRtx("(reg:SI 2 v0)");
  ASSERT_NE(hard_i, nullptr);
  ASSERT_NE(hard_plain, nullptr);
  EXPECT_NE(hard_i, hard_plain);
  EXPECT_EQ(hard_i->integrated, 1u);
  EXPECT_EQ(hard_plain->integrated, 0u);
}

TEST(GccContextTest, MaterializeAndDematerializeMultiBlockCfgWithSequencesNotesAndLabels) {
  GccContext ctx;
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks.resize(3);

  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].AddPatternOnly("(note NOTE_INSN_LOOP_BEG)");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
      "(const_int 0)) (label_ref L0) (pc)))) (insn (set (reg/v:SI 3 v1) "
      "(const_int 1)))])");
  cfg.rpo_blocks[0].successors = {2, 1};

  cfg.rpo_blocks[1].id = 1;
  cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg/v:SI 3 v1))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  cfg.rpo_blocks[1].AddPatternOnly("(note NOTE_INSN_LOOP_END)");
  cfg.rpo_blocks[1].successors = {2};

  cfg.rpo_blocks[2].id = 2;
  cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  cfg.rpo_blocks[2].successors = {};

  Rtx head = ctx.MaterializeFromCfg(cfg);
  ASSERT_NE(head, nullptr);

  RtlControlFlowGraph round_trip = ctx.DematerializeToCfg(head, RtlPassKind::kDbr);
  RtlCfgPassComparison cmp = round_trip.CompareAgainst(cfg);
  EXPECT_TRUE(cmp.MatchesExactly()) << cmp.mismatch_detail;
}

TEST(GccContextTest, MaterializeAndDematerializeSyncsRtlSidebandState) {
  GccContext ctx;
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kLreg;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
  cfg.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  cfg.sideband.max_regno = 76;
  cfg.sideband.reg_renumber[72] = 2;
  cfg.sideband.reg_renumber[74] = 16;
  cfg.sideband.reg_n_sets[72] = 1;
  cfg.sideband.reg_n_deaths[72] = 1;
  cfg.sideband.reg_live_length[72] = 4;
  cfg.sideband.reg_n_calls_crossed[74] = 2;
  cfg.sideband.basic_block_live_at_start[0].insert(4);
  cfg.sideband.basic_block_live_at_start[0].insert(72);
  cfg.sideband.epilogue_delay_pattern = "(set (reg:SI 2 v0) (const_int 9))";

  Rtx head = ctx.MaterializeFromCfg(cfg);
  ASSERT_NE(head, nullptr);
  EXPECT_GE(ctx.MaxRegNum(), 76);
  EXPECT_EQ(ctx.GetRegRenumber(72), 2);
  EXPECT_EQ(ctx.GetRegRenumber(74), 16);
  EXPECT_EQ(ctx.GetRegRenumber(73), -1);

  ctx.SetRegRenumber(75, 3);
  EXPECT_EQ(ctx.GetRegRenumber(75), 3);

  RtlControlFlowGraph demat = ctx.DematerializeToCfg(head, RtlPassKind::kLreg);
  EXPECT_GE(demat.sideband.max_regno, 76);
  EXPECT_EQ(demat.sideband.reg_renumber[72], 2);
  EXPECT_EQ(demat.sideband.reg_renumber[74], 16);
  EXPECT_EQ(demat.sideband.reg_renumber[75], 3);
  EXPECT_EQ(demat.sideband.reg_n_sets[72], 1);
  EXPECT_EQ(demat.sideband.reg_n_deaths[72], 1);
  EXPECT_EQ(demat.sideband.reg_live_length[72], 4);
  EXPECT_EQ(demat.sideband.reg_n_calls_crossed[74], 2);
  EXPECT_TRUE(demat.sideband.basic_block_live_at_start[0].contains(4));
  EXPECT_TRUE(demat.sideband.basic_block_live_at_start[0].contains(72));
  ASSERT_TRUE(demat.sideband.epilogue_delay_pattern.has_value());
  EXPECT_EQ(*demat.sideband.epilogue_delay_pattern, "(set (reg:SI 2 v0) (const_int 9))");
}

TEST(FunctionHooksTest, Stage0FinalAndGasHooksEmitAndAssembleMachineWords) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  ctx.BeginFunction("stage0_hook_test");
  Rtx insn = ctx.EmitPattern("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 5)))");
  ASSERT_NE(insn, nullptr);

  std::string single_asm = hooks.RunFinalScanInsn(insn);
  EXPECT_TRUE(absl::StrContains(single_asm, "addu\t$2,$4,5")) << single_asm;

  uint32_t ip_word = hooks.RunGasMipsIp("addiu $2,$4,5");
  EXPECT_EQ(ip_word, 0x24820005u);

  uint32_t single_word = hooks.RunGasAppendInsn("addiu $2,$4,5");
  EXPECT_EQ(single_word, 0x24820005u);

  std::vector<uint32_t> macro_words = hooks.RunGasMacro("li $2,0x12345678");
  ASSERT_EQ(macro_words.size(), 2u);
  EXPECT_EQ(macro_words[0], 0x3c021234u);
  EXPECT_EQ(macro_words[1], 0x34425678u);

  std::string prologue = hooks.RunFunctionPrologue(0);
  std::string epilogue = hooks.RunFunctionEpilogue(0);
  EXPECT_TRUE(absl::StrContains(prologue, ".ent\tstage0_hook_test"));
  EXPECT_TRUE(absl::StrContains(epilogue, "j\t$31"));

  std::vector<uint32_t> branch_words = hooks.RunGasMdAssemble(
      "\tbeq\t$4,$0,$L2\n"
      "\tnop\n"
      "\taddiu\t$2,$4,1\n"
      "$L2:\n"
      "\tj\t$31\n"
      "\tnop\n");
  ASSERT_EQ(branch_words.size(), 5u);
  EXPECT_EQ(branch_words[0], 0x10800002u);
  EXPECT_EQ(branch_words[1], 0x00000000u);
  EXPECT_EQ(branch_words[2], 0x24820001u);
  EXPECT_EQ(branch_words[3], 0x03e00008u);
  EXPECT_EQ(branch_words[4], 0x00000000u);
}

TEST(FunctionHooksTest, Stage1ReorgSubfunctionHooksFillDelaySlotsAndReturns) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  // Test `end_of_function_label` cleanup + genuine `make_return_insns`:
  ctx.BeginFunction("reorg_return_test");
  ctx.EmitPattern("(set (reg/i:SI 2 v0) (const_int 7))");
  ctx.EmitPattern("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  ctx.EmitPattern("(barrier)");
  ctx.EmitPattern("(code_label L0)");

  hooks.RunMakeReturnInsns();
  EXPECT_TRUE(absl::StrContains(ctx.DumpInsnChain(), "(return)")) << ctx.DumpInsnChain();
  EXPECT_FALSE(absl::StrContains(ctx.DumpInsnChain(), "code_label")) << ctx.DumpInsnChain();

  // Test `fill_simple_delay_slots`:
  ctx.BeginFunction("reorg_simple_delay_test");
  ctx.EmitPattern("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
  ctx.EmitPattern("(set (pc) (label_ref L0))");
  ctx.EmitPattern("(barrier)");
  ctx.EmitPattern("(code_label L0)");
  hooks.RunFillSimpleDelaySlots(/*non_jumps_p=*/0);
  RtlControlFlowGraph simple_cfg = ctx.DematerializeToCfg();
  ASSERT_FALSE(simple_cfg.rpo_blocks.empty());
  ASSERT_FALSE(simple_cfg.rpo_blocks[0].instructions.empty());
  EXPECT_TRUE(absl::StartsWith(simple_cfg.rpo_blocks[0].instructions[0], "(sequence ["));
}

TEST(FunctionHooksTest, Stage2JumpCrossJumpHooksDetectAndMergeIdenticalTails) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  ctx.BeginFunction("cross_jump_hook_test");
  ctx.EmitPattern(
      "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
      "(label_ref L0) (pc)))");
  ctx.EmitPattern("(set (reg:SI 3 v1) (const_int 10))");
  Rtx tail1 = ctx.EmitPattern("(set (reg:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 5 a1)))");
  Rtx j1 = ctx.EmitPattern("(set (pc) (label_ref L1))");
  ctx.EmitPattern("(barrier)");
  ctx.EmitPattern("(code_label L0)");
  ctx.EmitPattern("(set (reg:SI 3 v1) (const_int 20))");
  Rtx tail2 = ctx.EmitPattern("(set (reg:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 5 a1)))");
  Rtx l1 = ctx.EmitPattern("(code_label L1)");

  CrossJumpSearchResult cj = hooks.RunFindCrossJump(j1, l1, 1);
  EXPECT_EQ(cj.e1, tail1);
  EXPECT_EQ(cj.e2, tail2);

  hooks.RunDoCrossJump(j1, cj.e1, cj.e2);
  RtlControlFlowGraph after_cj = ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kJump2);
  EXPECT_EQ(after_cj.BlockCount(), 4u);
}

TEST(FunctionHooksTest, Stage3SchedHooksScheduleBasicBlock) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  ctx.BeginFunction("sched_hook_test");
  ctx.EmitPattern("(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 2)))");
  ctx.EmitPattern("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))");
  ctx.EmitPattern("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1)))");
  ctx.EmitPattern("(use (reg/i:SI 2 v0))");

  hooks.RunScheduleBlock(0);
  RtlControlFlowGraph scheduled = ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kSched2);
  ASSERT_EQ(scheduled.BlockCount(), 1u);
  ASSERT_EQ(scheduled.rpo_blocks[0].instructions.size(), 4u);
  // Load latency scheduling moves the independent `(reg:SI 3 v1)` addition
  // between the load and its consumer.
  EXPECT_TRUE(absl::StrContains(scheduled.rpo_blocks[0].instructions[1], "(reg:SI 3 v1)"));
}

TEST(FunctionHooksTest, Stage4And5AllocHooksAllocateLocalAndGlobalPseudos) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  ctx.BeginFunction("alloc_hook_test");
  ctx.EmitPattern("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
  ctx.EmitPattern("(set (reg/i:SI 2 v0) (ashift:SI (reg:SI 72) (const_int 2)))");
  ctx.EmitPattern("(use (reg/i:SI 2 v0))");

  hooks.RunLocalAlloc();
  ASSERT_NE(reg_renumber, nullptr);
  EXPECT_GE(reg_renumber[72], 0);
  hooks.RunAlterReg(72, -1);

  RtlControlFlowGraph allocated = ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kLreg);
  ASSERT_EQ(allocated.BlockCount(), 1u);
  EXPECT_FALSE(absl::StrContains(allocated.rpo_blocks[0].instructions[0], "(reg:SI 72)"));
}

TEST(FunctionHooksTest, Stage7CombineHooksSimplifyAndCombineLinkedInsns) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  ctx.BeginFunction("combine_hook_test");
  Rtx i2 = ctx.EmitPattern("(set (reg:SI 2 v0) (lt:SI (reg:SI 4 a0) (const_int 1)))");
  Rtx i3 = ctx.EmitPattern("(set (reg:SI 2 v0) (xor:SI (reg:SI 2 v0) (const_int 1)))");
  ctx.EmitPattern("(use (reg/i:SI 2 v0))");

  // Direct test of `simplify_rtx`:
  Rtx x = ctx.ParseRtx("(xor:SI (lt:SI (reg:SI 4 a0) (const_int 1)) (const_int 1))");
  Rtx simplified = hooks.RunSimplifyRtx(x, kSiMode);
  ASSERT_NE(simplified, nullptr);
  EXPECT_EQ(ctx.FormatRtx(simplified), "(ge:SI (reg:SI 4 a0) (const_int 1))");

  // Direct test of `try_combine`:
  i3->fld[5].rtx = gen_rtx(kInsnList, kVoidMode, i2, nullptr);
  hooks.RunTryCombine(i3, i2, nullptr);
  EXPECT_EQ(i2->code, kNote);
  EXPECT_EQ(i2->fld[4].rtint, kNoteInsnDeleted);
  EXPECT_EQ(ctx.FormatRtx(i3->fld[3].rtx),
            "(set (reg:SI 2 v0) (gt:SI (reg:SI 4 a0) (const_int 0)))");
}

TEST(FunctionHooksTest, Stage8FlowHooksDeleteDeadStoresAndAttachRegDeadNotes) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  ctx.BeginFunction("flow_hook_test");
  Rtx dead_insn = ctx.EmitPattern("(set (reg:SI 2 v0) (const_int 1))");
  ctx.EmitPattern("(set (reg:SI 3 v1) (plus:SI (reg:SI 4 a0) (const_int 2)))");
  Rtx live_insn = ctx.EmitPattern("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (const_int 3)))");
  ctx.EmitPattern("(use (reg/i:SI 2 v0))");

  hooks.RunFlowAnalysis();
  EXPECT_EQ(dead_insn->code, kNote);
  EXPECT_EQ(dead_insn->fld[4].rtint, kNoteInsnDeleted);
  ASSERT_NE(live_insn->fld[6].rtx, nullptr);
  EXPECT_EQ(live_insn->fld[6].rtx->mode, kRegDead);
}

TEST(FunctionHooksTest, Stage9And11CseHooksFoldIdentityXorAndConstants) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  ctx.BeginFunction("cse_hook_test");
  Rtx expr = ctx.ParseRtx("(plus:SI (const_int 10) (const_int 22))");
  Rtx folded = hooks.RunFoldRtx(expr);
  ASSERT_NE(folded, nullptr);
  EXPECT_EQ(ctx.FormatRtx(folded), "(const_int 32)");

  ctx.EmitPattern("(set (reg:SI 72) (const_int 5))");
  Rtx add_insn = ctx.EmitPattern("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (const_int 3)))");
  hooks.RunCseMain(/*first=*/nullptr, /*nregs=*/0, /*after_loop=*/0);
  EXPECT_EQ(ctx.FormatRtx(add_insn->fld[3].rtx), "(set (reg/i:SI 2 v0) (const_int 8))");
}

TEST(FunctionHooksTest, Stage10LoopOptimizeHoistsLoopInvariantComputation) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  ctx.BeginFunction("loop_hook_test");
  ctx.EmitPattern("(set (reg:SI 74) (reg:SI 4 a0))");
  ctx.EmitPattern("(set (reg:SI 73) (const_int 0))");
  ctx.EmitPattern("(note NOTE_INSN_LOOP_BEG)");
  ctx.EmitPattern("(code_label L0)");
  ctx.EmitPattern("(set (reg:SI 72) (plus:SI (reg:SI 74) (const_int 16)))");
  ctx.EmitPattern("(set (reg:SI 73) (plus:SI (reg:SI 73) (reg:SI 72)))");
  ctx.EmitPattern("(note NOTE_INSN_LOOP_CONT)");
  ctx.EmitPattern(
      "(set (pc) (if_then_else (lt:SI (reg:SI 73) (const_int 100)) "
      "(label_ref L0) (pc)))");
  ctx.EmitPattern("(note NOTE_INSN_LOOP_END)");
  ctx.EmitPattern("(set (reg/i:SI 2 v0) (reg:SI 73))");
  ctx.EmitPattern("(use (reg/i:SI 2 v0))");

  hooks.RunLoopOptimize(/*first=*/nullptr, /*unroll_p=*/0);
  RtlControlFlowGraph loop_cfg = ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kLoop);
  ASSERT_GE(loop_cfg.BlockCount(), 2u);
  bool found_in_preheader = false;
  for (const std::string& pat : loop_cfg.rpo_blocks[0].instructions) {
    if (absl::StrContains(pat, "(set (reg:SI 72) (plus:SI (reg:SI 74) (const_int 16)))")) {
      found_in_preheader = true;
    }
  }
  EXPECT_TRUE(found_in_preheader);
}

// =============================================================================
// 1-to-1 Right-Inverse Property Verification Tests: f_i(g_i(x)) == x
// across all 26 individual GCC 2.7.2 & Binutils 2.6 GAS functions
// =============================================================================

TEST(RightInverseVerifierTest,
     Stage0SubfunctionRightInversesForMipsIpMacroAppendInsnFinalScanAndPrologue) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  RightInverseVerifier verifier(&ctx, &hooks);

  // 1. `tc-mips.c:mips_ip` right-inverse:
  RightInverseResult ip_res1 = verifier.VerifyGasMipsIpRightInverse(0x24820005u);  // addiu $2,$4,5
  EXPECT_TRUE(ip_res1.matches) << ip_res1.diff_detail;
  RightInverseResult ip_res2 = verifier.VerifyGasMipsIpRightInverse(0x00851021u);  // addu $2,$4,$5
  EXPECT_TRUE(ip_res2.matches) << ip_res2.diff_detail;

  // 2. `tc-mips.c:macro` right-inverse (`li $v0, 0x80012345`):
  const std::vector<uint32_t> macro_words = {
      0x3c028001u,  // lui $v0, 0x8001
      0x34422345u,  // ori $v0, $v0, 0x2345
  };
  RightInverseResult macro_res = verifier.VerifyGasMacroRightInverse(macro_words);
  EXPECT_TRUE(macro_res.matches) << macro_res.diff_detail;

  // 3. `tc-mips.c:append_insn` (`.set reorder`) right-inverse:
  // Case 3a: GAS swaps `addiu $2,$4,5` into the delay slot of `jr $31`.
  const std::vector<uint32_t> append_swap_words = {
      0x03e00008u,  // jr $31
      0x24820005u,  // addiu $2,$4,5
  };
  RightInverseResult append_swap_res = verifier.VerifyGasAppendInsnRightInverse(append_swap_words);
  EXPECT_TRUE(append_swap_res.matches) << append_swap_res.diff_detail;

  // Case 3b: GAS inserts `nop` into the delay slot of `jr $31` when `mips_emit_delays` is active.
  const std::vector<uint32_t> append_nop_words = {
      0x03e00008u,  // jr $31
      0x00000000u,  // nop
  };
  RightInverseResult append_nop_res = verifier.VerifyGasAppendInsnRightInverse(append_nop_words);
  EXPECT_TRUE(append_nop_res.matches) << append_nop_res.diff_detail;

  // 4. `final.c:final_scan_insn` right-inverse:
  RightInverseResult final_scan_res1 = verifier.VerifyFinalScanInsnRightInverse("addu\t$2,$4,$5");
  EXPECT_TRUE(final_scan_res1.matches) << final_scan_res1.diff_detail;
  RightInverseResult final_scan_res2 = verifier.VerifyFinalScanInsnRightInverse("lw\t$2,16($4)");
  EXPECT_TRUE(final_scan_res2.matches) << final_scan_res2.diff_detail;

  // 5. `mips.c:function_prologue` + `mips.c:function_epilogue` right-inverse:
  ctx.BeginFunction("prologue_epilogue_verify_fn");
  const std::string target_prologue_epilogue =
      hooks.RunFunctionPrologueEpilogue(/*frame_size=*/24,
                                        /*saved_gpr_mask=*/0x80030000u);
  RightInverseResult prol_res =
      verifier.VerifyFunctionPrologueEpilogueRightInverse(target_prologue_epilogue);
  EXPECT_TRUE(prol_res.matches) << prol_res.diff_detail;

  // Whole-stage `final` + `md_assemble` right-inverse on unscheduled & scheduled words:
  const std::vector<uint32_t> unscheduled_words = {
      0x24820005u,  // addiu $v0, $a0, 5
      0x03e00008u,  // jr $ra
      0x00000000u,  // nop
  };
  RightInverseResult stage0_res1 = verifier.VerifyFinalAndGasStageRightInverse(unscheduled_words);
  EXPECT_TRUE(stage0_res1.matches) << stage0_res1.diff_detail;

  const std::vector<uint32_t> scheduled_words = {
      0x00851021u,  // addu $v0, $a0, $a1
      0x03e00008u,  // jr $ra
      0x00021080u,  // sll $v0, $v0, 2 (in return delay slot)
  };
  RightInverseResult stage0_res2 = verifier.VerifyFinalAndGasStageRightInverse(scheduled_words);
  EXPECT_TRUE(stage0_res2.matches) << stage0_res2.diff_detail;
}

TEST(RightInverseVerifierTest, Stage1DbrScheduleAndSubfunctionsRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  RightInverseVerifier verifier(&ctx, &hooks);

  // 6. `reorg.c:make_return_insns` + `end_of_function_label` right-inverse:
  RtlControlFlowGraph ret_cfg;
  ret_cfg.pass = RtlPassKind::kDbr;
  ret_cfg.rpo_blocks.resize(1);
  ret_cfg.rpo_blocks[0].AddPatternOnly(
      "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
      "(insn (set (reg/i:SI 2 v0) (const_int 42)))])");
  RightInverseResult ret_res = verifier.VerifyMakeReturnInsnsRightInverse(ret_cfg);
  EXPECT_TRUE(ret_res.matches) << ret_res.diff_detail;

  // 7. `reorg.c:relax_delay_slots` right-inverse (including multi-block B1 branch):
  RtlControlFlowGraph relax_cfg;
  relax_cfg.pass = RtlPassKind::kDbr;
  relax_cfg.rpo_blocks.resize(4);
  relax_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (lt:SI (reg:SI 4 a0) (const_int 0)) "
      "(label_ref L0) (pc)))");
  relax_cfg.rpo_blocks[0].successors = {2, 1};
  relax_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (pc) (if_then_else (eq:SI (reg:SI 3 v1) (const_int 0)) "
      "(label_ref L1) (pc)))");
  relax_cfg.rpo_blocks[1].successors = {3, 2};
  relax_cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 1))");
  relax_cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  relax_cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 2))");
  relax_cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  RightInverseResult relax_res = verifier.VerifyRelaxDelaySlotsRightInverse(relax_cfg);
  EXPECT_TRUE(relax_res.matches) << relax_res.diff_detail;

  // 8. `reorg.c:fill_eager_delay_slots` right-inverse on BOTH fallthrough (`insn`)
  // and target-thread (`insn/s`) stolen delay slots:
  RtlControlFlowGraph eager_fallthrough_cfg;
  eager_fallthrough_cfg.pass = RtlPassKind::kDbr;
  eager_fallthrough_cfg.rpo_blocks.resize(3);
  eager_fallthrough_cfg.rpo_blocks[0].AddPatternOnly(
      "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
      "(const_int 0)) (label_ref L0) (pc)))) (insn (set (reg:SI 3 v1) "
      "(const_int 1)))])");
  eager_fallthrough_cfg.rpo_blocks[0].successors = {2, 1};
  eager_fallthrough_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 5 a1))) "
      "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
  eager_fallthrough_cfg.rpo_blocks[1].successors = {2};
  eager_fallthrough_cfg.rpo_blocks[2].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0)))");
  eager_fallthrough_cfg.rpo_blocks[2].AddPatternOnly(
      "(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  eager_fallthrough_cfg.sideband.basic_block_live_at_start = {
      {0, {2, 4, 5, 31}}, {1, {3, 4, 5, 31}}, {2, {2, 4, 31}}};
  RightInverseResult eager_ft_res =
      verifier.VerifyFillEagerDelaySlotsRightInverse(eager_fallthrough_cfg);
  EXPECT_TRUE(eager_ft_res.matches) << eager_ft_res.diff_detail;

  // Case 8b: Target-thread stolen delay slot (`insn/s`):
  RtlControlFlowGraph eager_target_cfg;
  eager_target_cfg.pass = RtlPassKind::kDbr;
  eager_target_cfg.rpo_blocks.resize(3);
  eager_target_cfg.rpo_blocks[0].AddPatternOnly(
      "(sequence [(jump_insn (set (pc) (if_then_else (eq:SI (reg:SI 4 a0) "
      "(const_int 0)) (label_ref L0) (pc)))) (insn/s (set (reg:SI 3 v1) "
      "(const_int 9)))])");
  eager_target_cfg.rpo_blocks[0].successors = {2, 1};
  eager_target_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 5 a1) (plus:SI (reg:SI 4 a0) (const_int 1)))");
  eager_target_cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 5 a1))");
  eager_target_cfg.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  eager_target_cfg.rpo_blocks[2].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 5 a1)))");
  eager_target_cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  eager_target_cfg.sideband.basic_block_live_at_start = {
      {0, {4, 5, 31}}, {1, {4, 31}}, {2, {3, 5, 31}}};
  RightInverseResult eager_tgt_res =
      verifier.VerifyFillEagerDelaySlotsRightInverse(eager_target_cfg);
  EXPECT_TRUE(eager_tgt_res.matches) << eager_tgt_res.diff_detail;

  // 9. `reorg.c:fill_simple_delay_slots` right-inverse:
  RtlControlFlowGraph simple_cfg;
  simple_cfg.pass = RtlPassKind::kDbr;
  simple_cfg.rpo_blocks.resize(2);
  simple_cfg.rpo_blocks[0].AddPatternOnly(
      "(sequence [(jump_insn (set (pc) (label_ref L0))) "
      "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 3))))])");
  simple_cfg.rpo_blocks[0].successors = {1};
  simple_cfg.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  RightInverseResult simple_res = verifier.VerifyFillSimpleDelaySlotsRightInverse(simple_cfg);
  EXPECT_TRUE(simple_res.matches) << simple_res.diff_detail;

  // 10. `reorg.c:dbr_schedule` right-inverse:
  RtlControlFlowGraph dbr_cfg;
  dbr_cfg.pass = RtlPassKind::kDbr;
  dbr_cfg.rpo_blocks.resize(1);
  dbr_cfg.rpo_blocks[0].AddPatternOnly(
      "(sequence [(jump_insn (parallel[ (return) (use (reg:SI 31 ra)) ] )) "
      "(insn (set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1))))])");
  RightInverseResult dbr_res = verifier.VerifyDbrStageRightInverse(dbr_cfg);
  EXPECT_TRUE(dbr_res.matches) << dbr_res.diff_detail;
}

TEST(RightInverseVerifierTest, Stage2Jump2CrossJumpRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  RightInverseVerifier verifier(&ctx, &hooks);

  // 11. `jump.c:do_cross_jump` + `find_cross_jump` right-inverse:
  RtlControlFlowGraph jump2_cfg;
  jump2_cfg.pass = RtlPassKind::kJump2;
  jump2_cfg.rpo_blocks.resize(4);
  jump2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
      "(label_ref L0) (pc)))");
  jump2_cfg.rpo_blocks[0].successors = {2, 1};

  jump2_cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 6 a2) (const_int 1))");
  jump2_cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 3 v1) (const_int 10))");
  jump2_cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L1))");
  jump2_cfg.rpo_blocks[1].successors = {3};

  jump2_cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 6 a2) (const_int 2))");
  jump2_cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 3 v1) (const_int 20))");
  jump2_cfg.rpo_blocks[2].successors = {3};

  jump2_cfg.rpo_blocks[3].AddPatternOnly(
      "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 5 a1)))");
  jump2_cfg.rpo_blocks[3].AddPatternOnly("(set (reg:SI 2 v0) (reg:SI 3 v1))");
  jump2_cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
  jump2_cfg.rpo_blocks[3].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  jump2_cfg.rpo_blocks[3].successors = {};

  RightInverseResult res = verifier.VerifyDoCrossJumpRightInverse(jump2_cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST(RightInverseVerifierTest, Stage3Sched2AndStage6Sched1RightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  RightInverseVerifier verifier(&ctx, &hooks);

  // 12. `sched.c:schedule_block` / `schedule_insns` right-inverse:
  RtlControlFlowGraph sched2_cfg;
  sched2_cfg.pass = RtlPassKind::kSched2;
  sched2_cfg.rpo_blocks.resize(1);
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 2))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
      "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  RightInverseResult sb_res = verifier.VerifyScheduleBlockRightInverse(sched2_cfg);
  EXPECT_TRUE(sb_res.matches) << sb_res.diff_detail;

  RightInverseResult sched2_res = verifier.VerifySched2StageRightInverse(sched2_cfg);
  EXPECT_TRUE(sched2_res.matches) << sched2_res.diff_detail;

  RtlControlFlowGraph sched1_cfg = sched2_cfg;
  sched1_cfg.pass = RtlPassKind::kSched;
  RightInverseResult sched1_res = verifier.VerifySched1StageRightInverse(sched1_cfg);
  EXPECT_TRUE(sched1_res.matches) << sched1_res.diff_detail;
}

TEST(RightInverseVerifierTest, Stage4And5AlterRegBlockAllocAndUpdateEquivRegsRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  RightInverseVerifier verifier(&ctx, &hooks);

  // 13. `reload1.c:alter_reg` & `global.c:global_alloc` right-inverse:
  RtlControlFlowGraph greg_cfg;
  greg_cfg.pass = RtlPassKind::kGreg;
  greg_cfg.rpo_blocks.resize(1);
  greg_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  greg_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (ashift:SI (reg:SI 2 v0) (const_int 2))) "
      "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
  greg_cfg.rpo_blocks[0].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  RightInverseResult alter_res = verifier.VerifyAlterRegRightInverse(greg_cfg);
  EXPECT_TRUE(alter_res.matches) << alter_res.diff_detail;

  RightInverseResult greg_res = verifier.VerifyGlobalReloadStageRightInverse(greg_cfg);
  EXPECT_TRUE(greg_res.matches) << greg_res.diff_detail;

  // `global.c:global_alloc` boundary right-inverse (`VerifyGlobalAllocRightInverse`):
  RtlControlFlowGraph global_alloc_pre;
  global_alloc_pre.pass = RtlPassKind::kLreg;
  global_alloc_pre.rpo_blocks.resize(1);
  global_alloc_pre.rpo_blocks[0].id = 0;
  global_alloc_pre.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 7)))");
  global_alloc_pre.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (ashift:SI (reg:SI 72) (const_int 2)))");
  global_alloc_pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  const SubfunctionBoundarySnapshot global_snap =
      hooks.ExecuteSubfunctionBoundary(SubfunctionId::kGlobalAlloc, global_alloc_pre);
  ASSERT_TRUE(global_snap.post_state.sideband.reg_renumber.contains(72));
  RightInverseResult global_alloc_res =
      verifier.VerifyGlobalAllocRightInverse(global_snap.post_state);
  EXPECT_TRUE(global_alloc_res.matches) << global_alloc_res.diff_detail;

  // `reload1.c:reload` boundary right-inverse (`VerifyReloadRightInverse`):
  RtlControlFlowGraph reload_pre;
  reload_pre.pass = RtlPassKind::kGreg;
  reload_pre.rpo_blocks.resize(1);
  reload_pre.rpo_blocks[0].id = 0;
  reload_pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (mem:SI (reg:SI 30 fp)))");
  reload_pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  const SubfunctionBoundarySnapshot reload_snap =
      hooks.ExecuteSubfunctionBoundary(SubfunctionId::kReload, reload_pre);
  ASSERT_EQ(reload_snap.post_state.BlockCount(), 1u);
  EXPECT_EQ(reload_snap.post_state.rpo_blocks[0].instructions[0],
            "(set (reg/i:SI 2 v0) (mem:SI (reg:SI 29 sp)))");
  RightInverseResult reload_res = verifier.VerifyReloadRightInverse(reload_snap.post_state);
  EXPECT_TRUE(reload_res.matches) << reload_res.diff_detail;

  // 14. `local-alloc.c:block_alloc` right-inverse (scratch clobber allocation):
  RtlControlFlowGraph block_alloc_cfg;
  block_alloc_cfg.pass = RtlPassKind::kLreg;
  block_alloc_cfg.rpo_blocks.resize(1);
  block_alloc_cfg.rpo_blocks[0].AddPatternOnly(
      "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
      "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) "
      "(expr_list:REG_UNUSED (reg:SI 64 hi) "
      "(expr_list:REG_UNUSED (reg:SI 66 accum) (nil)))))");
  block_alloc_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (reg:SI 65 lo)) "
      "(expr_list:REG_DEAD (reg:SI 65 lo) (nil))");
  block_alloc_cfg.rpo_blocks[0].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  RightInverseResult ba_res = verifier.VerifyBlockAllocRightInverse(block_alloc_cfg);
  EXPECT_TRUE(ba_res.matches) << ba_res.diff_detail;

  // 15. `local-alloc.c:update_equiv_regs` right-inverse:
  RtlControlFlowGraph equiv_cfg;
  equiv_cfg.pass = RtlPassKind::kLreg;
  equiv_cfg.rpo_blocks.resize(1);
  equiv_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  equiv_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 73) (reg:SI 72)) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))");
  equiv_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 73) (const_int 2)))");
  equiv_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 73))) "
      "(expr_list:REG_DEAD (reg:SI 73) (nil))");
  equiv_cfg.rpo_blocks[0].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  RightInverseResult equiv_res = verifier.VerifyUpdateEquivRegsRightInverse(equiv_cfg);
  EXPECT_TRUE(equiv_res.matches) << equiv_res.diff_detail;

  RightInverseResult lreg_res = verifier.VerifyLocalAllocStageRightInverse(equiv_cfg);
  EXPECT_TRUE(lreg_res.matches) << lreg_res.diff_detail;

  // Verify exact reverse compilation order in Stage 4 & Stage 5 verifiers:
  // - Stage 5 (`VerifyLocalAllocStageRightInverse`): `InvertBlockAlloc` BEFORE
  // `InvertUpdateEquivRegs`
  // - Stage 4 (`VerifyGlobalReloadStageRightInverse`): `InvertAlterReg` -> `InvertReload` ->
  // `InvertGlobalAlloc`
  class OrderRecordingProvider final : public ToySubfunctionInverses {
   public:
    mutable std::vector<std::string> calls;

    RtlControlFlowGraph InvertBlockAlloc(const RtlControlFlowGraph& x) const override {
      calls.push_back("InvertBlockAlloc");
      return ToySubfunctionInverses::InvertBlockAlloc(x);
    }
    RtlControlFlowGraph InvertUpdateEquivRegs(const RtlControlFlowGraph& x) const override {
      calls.push_back("InvertUpdateEquivRegs");
      return ToySubfunctionInverses::InvertUpdateEquivRegs(x);
    }
    RtlControlFlowGraph InvertAlterReg(const RtlControlFlowGraph& x,
                                       int pseudo_regno) const override {
      calls.push_back("InvertAlterReg");
      return ToySubfunctionInverses::InvertAlterReg(x, pseudo_regno);
    }
    RtlControlFlowGraph InvertReload(const RtlControlFlowGraph& x) const override {
      calls.push_back("InvertReload");
      return ToySubfunctionInverses::InvertReload(x);
    }
    RtlControlFlowGraph InvertGlobalAlloc(const RtlControlFlowGraph& x) const override {
      calls.push_back("InvertGlobalAlloc");
      return ToySubfunctionInverses::InvertGlobalAlloc(x);
    }
  };

  OrderRecordingProvider order_provider;
  RightInverseVerifier order_verifier(&ctx, &hooks, &order_provider);
  EXPECT_TRUE(order_verifier.VerifyLocalAllocStageRightInverse(equiv_cfg).matches);
  EXPECT_EQ(order_provider.calls,
            (std::vector<std::string>{"InvertBlockAlloc", "InvertUpdateEquivRegs"}));

  order_provider.calls.clear();
  EXPECT_TRUE(order_verifier.VerifyGlobalReloadStageRightInverse(greg_cfg).matches);
  EXPECT_EQ(order_provider.calls,
            (std::vector<std::string>{"InvertAlterReg", "InvertReload", "InvertGlobalAlloc"}));

  // Verify `RunReload(first, /*global=*/1)` safely initializes `global.c` tables
  // even when reload spills an eliminable/occupied hard register (`retry_global_alloc`)
  // without relying on a live `global_alloc` stack frame.
  ctx.BeginFunction("reload_global_one_fn");
  RtlControlFlowGraph global_reload_cfg;
  global_reload_cfg.pass = RtlPassKind::kGreg;
  global_reload_cfg.sideband.max_regno = 74;
  global_reload_cfg.sideband.reg_renumber[72] = 30;  // Allocated to `$fp`, spans diamond blocks.
  global_reload_cfg.sideband.reg_renumber[73] = 2;
  global_reload_cfg.rpo_blocks.resize(3);
  global_reload_cfg.rpo_blocks[0].id = 0;
  global_reload_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 3)))");
  global_reload_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (gt:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
  global_reload_cfg.rpo_blocks[0].successors = {1, 2};
  global_reload_cfg.rpo_blocks[1].id = 1;
  global_reload_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int 10)))");
  global_reload_cfg.rpo_blocks[1].successors = {2};
  global_reload_cfg.rpo_blocks[2].id = 2;
  global_reload_cfg.rpo_blocks[2].has_label = true;
  global_reload_cfg.rpo_blocks[2].AddPatternOnly(
      "(set (reg:SI 73) (plus:SI (reg:SI 72) (reg:SI 5 a1)))");
  global_reload_cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73))");
  global_reload_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
  SubfunctionBoundarySnapshot global_reload_snap =
      hooks.ExecuteSubfunctionBoundary(SubfunctionId::kReload, global_reload_cfg, {},
                                       /*optimize_level=*/2, {"-O2", "-fno-omit-frame-pointer"});
  ASSERT_EQ(global_reload_snap.post_state.BlockCount(), 3u);
  // Because `global == 1` (`optimize_level > 0`) and `-fno-omit-frame-pointer`
  // forced `spill_hard_reg(30, /*global=*/1, ...)`, `retry_global_alloc`
  // reallocated pseudo `72` into another hard GPR instead of spilling to `mem`.
  EXPECT_TRUE(global_reload_snap.post_state.sideband.reg_renumber.contains(72));
  EXPECT_NE(global_reload_snap.post_state.sideband.reg_renumber.at(72), 30);
  EXPECT_GE(global_reload_snap.post_state.sideband.reg_renumber.at(72), 0);

  // Verify single-BB `global_alloc` pseudo classification in `PrepareGlobalReloadState`:
  // `local_alloc` never allocates `$fp` (`30`), so a single-BB pseudo with
  // `reg_renumber[72] = 30` must still receive a `reg_allocno` entry and be
  // reallocated to a free GPR by `retry_global_alloc` under `-fno-omit-frame-pointer`.
  ctx.BeginFunction("reload_global_single_bb_fp_fn");
  RtlControlFlowGraph single_bb_fp_cfg;
  single_bb_fp_cfg.pass = RtlPassKind::kGreg;
  single_bb_fp_cfg.sideband.max_regno = 73;
  single_bb_fp_cfg.sideband.reg_renumber[72] = 30;
  single_bb_fp_cfg.rpo_blocks.resize(1);
  single_bb_fp_cfg.rpo_blocks[0].id = 0;
  single_bb_fp_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 5)))");
  single_bb_fp_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (ashift:SI (reg:SI 72) (const_int 1)))");
  single_bb_fp_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  SubfunctionBoundarySnapshot single_bb_fp_snap =
      hooks.ExecuteSubfunctionBoundary(SubfunctionId::kReload, single_bb_fp_cfg, {},
                                       /*optimize_level=*/2, {"-O2", "-fno-omit-frame-pointer"});
  ASSERT_EQ(single_bb_fp_snap.post_state.BlockCount(), 1u);
  EXPECT_TRUE(single_bb_fp_snap.post_state.sideband.reg_renumber.contains(72));
  EXPECT_NE(single_bb_fp_snap.post_state.sideband.reg_renumber.at(72), 30);
  EXPECT_GE(single_bb_fp_snap.post_state.sideband.reg_renumber.at(72), 0);

  // Verify `-O0` (`optimize == 0`) stage-level right-inverse replay:
  // - `VerifyLocalAllocStageRightInverse` skips `local_alloc` (`toplev.c:3048-3053`).
  // - `VerifyGlobalReloadStageRightInverse` runs `stupid_life_analysis` +
  //   `RunReload(nullptr, /*global=*/0)` (`toplev.c:3079-3083`), allocating
  //   `register int acc` to `$s0` (`16`) rather than `global_alloc`'s `$v0` (`2`).
  const FunctionCompilationTrace o0_stage_trace = hooks.TraceForwardCompilation(
      "int add_two_reg(int a, int b) { register int acc = a + b; return acc; }\n", "add_two_reg",
      {"-O0"}, "stage4_stage5_o0_verify");
  ASSERT_EQ(optimize, 0);
  ASSERT_TRUE(o0_stage_trace.pass_snapshots.contains(RtlPassKind::kLreg));
  ASSERT_TRUE(o0_stage_trace.pass_snapshots.contains(RtlPassKind::kGreg));
  RightInverseResult o0_lreg_res = verifier.VerifyLocalAllocStageRightInverse(
      o0_stage_trace.pass_snapshots.at(RtlPassKind::kLreg));
  EXPECT_TRUE(o0_lreg_res.matches) << o0_lreg_res.diff_detail;
  RightInverseResult o0_greg_res = verifier.VerifyGlobalReloadStageRightInverse(
      o0_stage_trace.pass_snapshots.at(RtlPassKind::kGreg));
  EXPECT_TRUE(o0_greg_res.matches) << o0_greg_res.diff_detail;

  // Restore default `-O2` compiler flags for subsequent tests in the suite.
  hooks.ExecuteSubfunctionBoundary(SubfunctionId::kReload, reload_pre, {}, /*optimize_level=*/2,
                                   {"-O2"});
}

TEST(RightInverseVerifierTest, Stage7SimplifyRtxSubstAndTryCombineRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  RightInverseVerifier verifier(&ctx, &hooks);

  // 16. `combine.c:simplify_rtx` right-inverse:
  RightInverseResult simp_res =
      verifier.VerifySimplifyRtxRightInverse("(ge:SI (reg:SI 4 a0) (const_int 1))");
  EXPECT_TRUE(simp_res.matches) << simp_res.diff_detail;

  // 17. `combine.c:subst` right-inverse:
  RightInverseResult subst_res =
      verifier.VerifySubstRightInverse("(set (reg:SI 2 v0) (gt:SI (reg:SI 4 a0) (const_int 0)))");
  EXPECT_TRUE(subst_res.matches) << subst_res.diff_detail;

  // 18. `combine.c:try_combine` & `combine_instructions` right-inverse:
  RtlControlFlowGraph combine_cfg;
  combine_cfg.pass = RtlPassKind::kCombine;
  combine_cfg.rpo_blocks.resize(1);
  combine_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (gt:SI (reg:SI 4 a0) (const_int 0))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  combine_cfg.rpo_blocks[0].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  RightInverseResult tc_res = verifier.VerifyTryCombineRightInverse(combine_cfg);
  EXPECT_TRUE(tc_res.matches) << tc_res.diff_detail;

  RightInverseResult comb_res = verifier.VerifyCombineStageRightInverse(combine_cfg);
  EXPECT_TRUE(comb_res.matches) << comb_res.diff_detail;
}

TEST(RightInverseVerifierTest, Stage8FindBasicBlocksAndPropagateBlockRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  RightInverseVerifier verifier(&ctx, &hooks);

  // 19. `flow.c:find_basic_blocks` right-inverse:
  RtlControlFlowGraph fbb_cfg;
  fbb_cfg.pass = RtlPassKind::kFlow;
  fbb_cfg.rpo_blocks.resize(1);
  fbb_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
  fbb_cfg.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  RightInverseResult fbb_res = verifier.VerifyFindBasicBlocksRightInverse(fbb_cfg);
  EXPECT_TRUE(fbb_res.matches) << fbb_res.diff_detail;

  // 20. `flow.c:propagate_block` / `life_analysis` / `flow_analysis` right-inverse:
  RtlControlFlowGraph flow_cfg;
  flow_cfg.pass = RtlPassKind::kFlow;
  flow_cfg.rpo_blocks.resize(1);
  flow_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 72) (reg:SI 4 a0)) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  flow_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 73) (reg:SI 5 a1)) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  flow_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 74) (lt:SI (reg:SI 72) (reg:SI 73))) "
      "(expr_list:REG_DEAD (reg:SI 72) "
      "(expr_list:REG_DEAD (reg:SI 73) (nil)))");
  flow_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (reg:SI 74)) "
      "(expr_list:REG_DEAD (reg:SI 74) (nil))");
  flow_cfg.rpo_blocks[0].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  RightInverseResult prop_res = verifier.VerifyPropagateBlockRightInverse(flow_cfg);
  EXPECT_TRUE(prop_res.matches) << prop_res.diff_detail;

  RightInverseResult flow_res = verifier.VerifyFlowStageRightInverse(flow_cfg);
  EXPECT_TRUE(flow_res.matches) << flow_res.diff_detail;
}

TEST(RightInverseVerifierTest, Stage9And11FoldRtxAndCseBasicBlockRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  RightInverseVerifier verifier(&ctx, &hooks);

  // 21. `cse.c:fold_rtx` right-inverse:
  RightInverseResult fold_res = verifier.VerifyFoldRtxRightInverse("(const_int 32)");
  EXPECT_TRUE(fold_res.matches) << fold_res.diff_detail;

  // 22. `cse.c:cse_basic_block` & `cse_main` right-inverse:
  RtlControlFlowGraph cse_cfg;
  cse_cfg.pass = RtlPassKind::kCse;
  cse_cfg.rpo_blocks.resize(1);
  cse_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 1)))");
  cse_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 72))");
  cse_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (ashift:SI (reg:SI 72) (const_int 1)))");
  cse_cfg.rpo_blocks[0].AddPatternOnly("(use (reg:SI 73))");
  cse_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  RightInverseResult cse_bb_res = verifier.VerifyCseBasicBlockRightInverse(cse_cfg);
  EXPECT_TRUE(cse_bb_res.matches) << cse_bb_res.diff_detail;

  RightInverseResult cse1_res = verifier.VerifyCse1StageRightInverse(cse_cfg);
  EXPECT_TRUE(cse1_res.matches) << cse1_res.diff_detail;

  RtlControlFlowGraph cse2_cfg = cse_cfg;
  cse2_cfg.pass = RtlPassKind::kCse2;
  RightInverseResult cse2_res = verifier.VerifyCse2StageRightInverse(cse2_cfg);
  EXPECT_TRUE(cse2_res.matches) << cse2_res.diff_detail;
}

TEST(RightInverseVerifierTest, Stage10ScanLoopAndStrengthReduceRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  RightInverseVerifier verifier(&ctx, &hooks);

  // 23. `loop.c:scan_loop` & `loop_optimize` right-inverse:
  RtlControlFlowGraph loop_cfg;
  loop_cfg.pass = RtlPassKind::kLoop;
  loop_cfg.rpo_blocks.resize(3);
  loop_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (reg:SI 4 a0))");
  loop_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (const_int 0))");
  loop_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 74) (const_int 16)))");
  loop_cfg.rpo_blocks[0].AddPatternOnly("(note NOTE_INSN_LOOP_BEG)");
  loop_cfg.rpo_blocks[0].successors = {1};

  loop_cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 73) (reg:SI 72)))");
  loop_cfg.rpo_blocks[1].AddPatternOnly("(note NOTE_INSN_LOOP_CONT)");
  loop_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (pc) (if_then_else (lt:SI (reg:SI 73) (const_int 100)) "
      "(label_ref L0) (pc)))");
  loop_cfg.rpo_blocks[1].successors = {1, 2};

  loop_cfg.rpo_blocks[2].AddPatternOnly("(note NOTE_INSN_LOOP_END)");
  loop_cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73))");
  loop_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
  loop_cfg.rpo_blocks[2].successors = {};

  RightInverseResult scan_res = verifier.VerifyScanLoopRightInverse(loop_cfg);
  EXPECT_TRUE(scan_res.matches) << scan_res.diff_detail;

  RightInverseResult loop_res = verifier.VerifyLoopStageRightInverse(loop_cfg);
  EXPECT_TRUE(loop_res.matches) << loop_res.diff_detail;

  // 24. `loop.c:strength_reduce` right-inverse:
  RtlControlFlowGraph sr_cfg;
  sr_cfg.pass = RtlPassKind::kLoop;
  sr_cfg.sideband.pointer_regnos = {79};
  sr_cfg.rpo_blocks.resize(3);
  sr_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
  sr_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (const_int 0))");
  sr_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (const_int 0))");
  sr_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 79) (reg:SI 72))");
  sr_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (const_int 99))");
  sr_cfg.rpo_blocks[0].AddPatternOnly("(note NOTE_INSN_LOOP_BEG)");
  sr_cfg.rpo_blocks[0].successors = {1};

  sr_cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 76) (mem:SI (reg:SI 79)))");
  sr_cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 73) (reg:SI 76)))");
  sr_cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 74) (plus:SI (reg:SI 74) (const_int -1)))");
  sr_cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 79) (plus:SI (reg:SI 79) (const_int 4)))");
  sr_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (pc) (if_then_else (ge:SI (reg:SI 74) (const_int 0)) "
      "(label_ref L0) (pc))) (expr_list:REG_NONNEG (nil) (nil))");
  sr_cfg.rpo_blocks[1].successors = {1, 2};

  sr_cfg.rpo_blocks[2].AddPatternOnly("(note NOTE_INSN_LOOP_END)");
  sr_cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 74) (const_int 100))");
  sr_cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73))");
  sr_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
  sr_cfg.rpo_blocks[2].successors = {};

  RightInverseResult sr_res = verifier.VerifyStrengthReduceRightInverse(sr_cfg);
  EXPECT_TRUE(sr_res.matches) << sr_res.diff_detail;
}

TEST(RightInverseVerifierTest, Stage12JumpRedirectAndJump1OptimizeRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  RightInverseVerifier verifier(&ctx, &hooks);

  // 25. `jump.c:redirect_jump` / `invert_jump` right-inverse:
  RtlControlFlowGraph redirect_cfg;
  redirect_cfg.pass = RtlPassKind::kJump;
  redirect_cfg.rpo_blocks.resize(3);
  redirect_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) "
      "(label_ref L0) (pc)))");
  redirect_cfg.rpo_blocks[0].successors = {2, 1};
  redirect_cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 1))");
  redirect_cfg.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  redirect_cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 2))");
  redirect_cfg.rpo_blocks[2].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  RightInverseResult redir_res = verifier.VerifyJumpRedirectRightInverse(redirect_cfg);
  EXPECT_TRUE(redir_res.matches) << redir_res.diff_detail;

  // 26. `jump.c:jump_optimize` (`cross_jump=0, noop_moves=0`) right-inverse:
  RtlControlFlowGraph expected_jump;
  expected_jump.pass = RtlPassKind::kJump;
  expected_jump.rpo_blocks.resize(1);
  expected_jump.rpo_blocks[0].AddPatternOnly("(set (reg/v:SI 72) (reg:SI 4 a0))");
  expected_jump.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg/v:SI 72) (const_int 1)))");

  RightInverseResult jump1_res = verifier.VerifyJump1StageRightInverse(expected_jump);
  EXPECT_TRUE(jump1_res.matches) << jump1_res.diff_detail;

  // Verify explicit `SubfunctionInverseProvider` injection into `RightInverseVerifier`:
  const ToySubfunctionInverses custom_provider;
  RightInverseVerifier custom_verifier(&ctx, &hooks, &custom_provider);
  EXPECT_EQ(custom_verifier.InverseProvider(), &custom_provider);
  RightInverseResult custom_res = custom_verifier.VerifyJump1StageRightInverse(expected_jump);
  EXPECT_TRUE(custom_res.matches) << custom_res.diff_detail;
}

TEST(FunctionHooksTest, Stage13TreeToRtlExpansionHooksExecuteInProcess) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  FunctionDeclaration two_arg_fn(CType::S32(), "harness_func",
                                 {
                                     CParameter{CType::S32(), "p0"},
                                     CParameter{CType::S32(), "p1"},
                                 },
                                 std::make_unique<CompoundStatement>());

  // 13. `RunExpandFunctionStart`:
  RtlControlFlowGraph start_cfg = hooks.RunExpandFunctionStart(two_arg_fn);
  ASSERT_EQ(start_cfg.rpo_blocks.size(), 1u);
  EXPECT_EQ(start_cfg.rpo_blocks[0].instructions.size(), 2u);

  // 12. `RunExpandDecl`:
  VariableDeclarationStatement local_decl(
      CType::S32(), "local_var",
      CExpression::Binary("+", CExpression::Identifier("p0"), CExpression::Integer(5)));
  RtlControlFlowGraph decl_cfg = hooks.RunExpandDecl(local_decl, two_arg_fn);
  ASSERT_FALSE(decl_cfg.rpo_blocks.empty());
  EXPECT_FALSE(decl_cfg.rpo_blocks[0].instructions.empty());

  // 4. `RunExpandExpr`:
  std::unique_ptr<CExpression> add_expr =
      CExpression::Binary("+", CExpression::Identifier("p0"), CExpression::Identifier("p1"));
  RtlControlFlowGraph expr_cfg = hooks.RunExpandExpr(*add_expr, two_arg_fn);
  ASSERT_EQ(expr_cfg.rpo_blocks.size(), 1u);
  ASSERT_EQ(expr_cfg.rpo_blocks[0].instructions.size(), 1u);

  // 5. `RunExpandAssignment`:
  RtlControlFlowGraph assign_cfg =
      hooks.RunExpandAssignment(*CExpression::Identifier("p0"), *add_expr, two_arg_fn);
  ASSERT_EQ(assign_cfg.rpo_blocks.size(), 1u);
  ASSERT_FALSE(assign_cfg.rpo_blocks[0].instructions.empty());

  // 6. `RunDoStoreFlag`:
  std::unique_ptr<CExpression> lt_expr =
      CExpression::Binary("<", CExpression::Identifier("p0"), CExpression::Identifier("p1"));
  RtlControlFlowGraph sflag_cfg = hooks.RunDoStoreFlag(*lt_expr, two_arg_fn);
  ASSERT_EQ(sflag_cfg.rpo_blocks.size(), 1u);
  EXPECT_GE(sflag_cfg.rpo_blocks[0].instructions.size(), 1u);

  // 7. `RunDoJump`:
  RtlControlFlowGraph jump_cfg = hooks.RunDoJump(*lt_expr, two_arg_fn);
  ASSERT_EQ(jump_cfg.rpo_blocks.size(), 1u);
  ASSERT_FALSE(jump_cfg.rpo_blocks[0].instructions.empty());

  // 8. `RunExpandCall`:
  std::vector<std::unique_ptr<CExpression>> call_args;
  call_args.push_back(CExpression::Identifier("p0"));
  call_args.push_back(CExpression::Identifier("p1"));
  CallExpression call_expr(CExpression::Identifier("callee_fn"), std::move(call_args));
  RtlControlFlowGraph call_cfg =
      hooks.RunExpandCall(call_expr, two_arg_fn, CType::S32(), /*target_pseudo_regno=*/74,
                          /*ignore_result=*/false);
  ASSERT_EQ(call_cfg.rpo_blocks.size(), 1u);
  EXPECT_GE(call_cfg.rpo_blocks[0].instructions.size(), 3u);

  // 9. `RunExpandCond`:
  IfStatement if_stmt(
      CExpression::Binary("<", CExpression::Identifier("p0"), CExpression::Identifier("p1")),
      CStatement::Expression(
          CExpression::Assignment("=", CExpression::Identifier("p0"), CExpression::Integer(1))),
      CStatement::Expression(
          CExpression::Assignment("=", CExpression::Identifier("p0"), CExpression::Integer(2))));
  RtlControlFlowGraph cond_cfg = hooks.RunExpandCond(if_stmt, two_arg_fn);
  EXPECT_GE(cond_cfg.rpo_blocks.size(), 3u);

  // 10. `RunExpandLoop`:
  std::unique_ptr<CStatement> while_stmt = CStatement::While(
      CExpression::Binary("<", CExpression::Identifier("p0"), CExpression::Identifier("p1")),
      CStatement::Expression(CExpression::Assignment(
          "=", CExpression::Identifier("p0"),
          CExpression::Binary("+", CExpression::Identifier("p0"), CExpression::Integer(1)))));
  RtlControlFlowGraph loop_cfg = hooks.RunExpandLoop(*while_stmt, two_arg_fn);
  EXPECT_GE(loop_cfg.rpo_blocks.size(), 2u);

  // 11. `RunExpandCase`:
  std::vector<SwitchCase> switch_cases;
  auto case1_body = std::make_unique<CompoundStatement>();
  case1_body->AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("p1"), CExpression::Integer(10))));
  case1_body->AddStatement(CStatement::Break());
  switch_cases.push_back(
      SwitchCase{.case_values = {1}, .is_default = false, .body = std::move(case1_body)});

  auto case2_body = std::make_unique<CompoundStatement>();
  case2_body->AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("p1"), CExpression::Integer(20))));
  case2_body->AddStatement(CStatement::Break());
  switch_cases.push_back(
      SwitchCase{.case_values = {2}, .is_default = false, .body = std::move(case2_body)});

  SwitchStatement switch_stmt(CExpression::Identifier("p0"), std::move(switch_cases));
  RtlControlFlowGraph case_cfg = hooks.RunExpandCase(switch_stmt, two_arg_fn);
  EXPECT_GE(case_cfg.rpo_blocks.size(), 4u);

  // 3. `RunExpandReturn`:
  ReturnStatement ret_stmt(
      CExpression::Binary("+", CExpression::Identifier("p0"), CExpression::Identifier("p1")));
  RtlControlFlowGraph ret_cfg = hooks.RunExpandReturn(ret_stmt, two_arg_fn);
  ASSERT_EQ(ret_cfg.rpo_blocks.size(), 1u);
  EXPECT_GE(ret_cfg.rpo_blocks[0].instructions.size(), 3u);

  // 2. `RunExpandFunctionEnd`:
  RtlControlFlowGraph fn_end_cfg = hooks.RunExpandFunctionEnd(ret_cfg, two_arg_fn);
  EXPECT_EQ(fn_end_cfg.rpo_blocks.size(), 2u);

  // 1. `RunInstantiateVirtualRegs`:
  RtlControlFlowGraph pre_virt_cfg;
  pre_virt_cfg.pass = RtlPassKind::kRtl;
  pre_virt_cfg.rpo_blocks.resize(1);
  pre_virt_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 69) (const_int 8))) (reg:SI 72))");
  RtlControlFlowGraph post_virt_cfg = hooks.RunInstantiateVirtualRegs(pre_virt_cfg);
  ASSERT_EQ(post_virt_cfg.rpo_blocks.size(), 1u);
  ASSERT_EQ(post_virt_cfg.rpo_blocks[0].instructions.size(), 1u);
  EXPECT_TRUE(absl::StrContains(post_virt_cfg.rpo_blocks[0].instructions[0], "(reg:SI 30"));
}

TEST(RightInverseVerifierTest, Stage13AllThirteenExpansionSubfunctionsRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  RightInverseVerifier verifier(&ctx, &hooks);

  FunctionDeclaration two_arg_fn(CType::S32(), "harness_func",
                                 {
                                     CParameter{CType::S32(), "p0"},
                                     CParameter{CType::S32(), "p1"},
                                 },
                                 std::make_unique<CompoundStatement>());

  // 27. `instantiate_virtual_regs` right-inverse:
  RtlControlFlowGraph pre_virt_cfg;
  pre_virt_cfg.pass = RtlPassKind::kRtl;
  pre_virt_cfg.rpo_blocks.resize(1);
  pre_virt_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 69) (const_int 8))) (reg:SI 72))");
  pre_virt_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 71) (const_int 16))) (reg:SI 73))");
  RtlControlFlowGraph post_virt_cfg = hooks.RunInstantiateVirtualRegs(pre_virt_cfg);
  RightInverseResult virt_res = verifier.VerifyInstantiateVirtualRegsRightInverse(post_virt_cfg);
  EXPECT_TRUE(virt_res.matches) << virt_res.diff_detail;

  // 28. `expand_function_end` right-inverse:
  ReturnStatement ret_stmt(
      CExpression::Binary("+", CExpression::Identifier("p0"), CExpression::Identifier("p1")));
  RtlControlFlowGraph ret_cfg = hooks.RunExpandReturn(ret_stmt, two_arg_fn);
  RtlControlFlowGraph post_fn_end_cfg = hooks.RunExpandFunctionEnd(ret_cfg, two_arg_fn);
  RightInverseResult fn_end_res = verifier.VerifyExpandFunctionEndRightInverse(post_fn_end_cfg);
  EXPECT_TRUE(fn_end_res.matches) << fn_end_res.diff_detail;

  // 29. `expand_return` right-inverse (both value return and void return):
  RightInverseResult ret_res = verifier.VerifyExpandReturnRightInverse(ret_cfg);
  EXPECT_TRUE(ret_res.matches) << ret_res.diff_detail;

  FunctionDeclaration void_fn(CType::Void(), "harness_func", {},
                              std::make_unique<CompoundStatement>());
  RtlControlFlowGraph void_ret_cfg = hooks.RunExpandReturn(ReturnStatement(), void_fn);
  RightInverseResult void_ret_res = verifier.VerifyExpandReturnRightInverse(void_ret_cfg);
  EXPECT_TRUE(void_ret_res.matches) << void_ret_res.diff_detail;

  // 30. `expand_expr` right-inverse:
  std::unique_ptr<CExpression> compound_expr = CExpression::Binary(
      "-", CExpression::Binary("+", CExpression::Identifier("p0"), CExpression::Identifier("p1")),
      CExpression::Integer(7));
  RtlControlFlowGraph post_expr_cfg = hooks.RunExpandExpr(*compound_expr, two_arg_fn);
  RightInverseResult expr_res = verifier.VerifyExpandExprRightInverse(post_expr_cfg);
  EXPECT_TRUE(expr_res.matches) << expr_res.diff_detail;

  // 31. `expand_assignment` right-inverse (scalar and pointer dereference):
  RtlControlFlowGraph post_assign_cfg =
      hooks.RunExpandAssignment(*CExpression::Identifier("p0"), *compound_expr, two_arg_fn);
  RightInverseResult assign_res = verifier.VerifyExpandAssignmentRightInverse(post_assign_cfg);
  EXPECT_TRUE(assign_res.matches) << assign_res.diff_detail;

  FunctionDeclaration ptr_fn(CType::Void(), "harness_func",
                             {
                                 CParameter{CType::S32().MakePointer(), "p0"},
                                 CParameter{CType::S32(), "p1"},
                             },
                             std::make_unique<CompoundStatement>());
  RtlControlFlowGraph post_ptr_assign_cfg =
      hooks.RunExpandAssignment(*CExpression::Unary("*", CExpression::Identifier("p0")),
                                *CExpression::Identifier("p1"), ptr_fn);
  RightInverseResult ptr_assign_res =
      verifier.VerifyExpandAssignmentRightInverse(post_ptr_assign_cfg);
  EXPECT_TRUE(ptr_assign_res.matches) << ptr_assign_res.diff_detail;

  // 32. `do_store_flag` right-inverse (`<`, `>=`, `==`):
  std::unique_ptr<CExpression> lt_expr =
      CExpression::Binary("<", CExpression::Identifier("p0"), CExpression::Identifier("p1"));
  RtlControlFlowGraph post_sflag_lt = hooks.RunDoStoreFlag(*lt_expr, two_arg_fn);
  RightInverseResult sflag_lt_res = verifier.VerifyDoStoreFlagRightInverse(post_sflag_lt);
  EXPECT_TRUE(sflag_lt_res.matches) << sflag_lt_res.diff_detail;

  std::unique_ptr<CExpression> ge_expr =
      CExpression::Binary(">=", CExpression::Identifier("p0"), CExpression::Identifier("p1"));
  RtlControlFlowGraph post_sflag_ge = hooks.RunDoStoreFlag(*ge_expr, two_arg_fn);
  RightInverseResult sflag_ge_res = verifier.VerifyDoStoreFlagRightInverse(post_sflag_ge);
  EXPECT_TRUE(sflag_ge_res.matches) << sflag_ge_res.diff_detail;

  std::unique_ptr<CExpression> eq_expr =
      CExpression::Binary("==", CExpression::Identifier("p0"), CExpression::Identifier("p1"));
  RtlControlFlowGraph post_sflag_eq = hooks.RunDoStoreFlag(*eq_expr, two_arg_fn);
  RightInverseResult sflag_eq_res = verifier.VerifyDoStoreFlagRightInverse(post_sflag_eq);
  EXPECT_TRUE(sflag_eq_res.matches) << sflag_eq_res.diff_detail;

  // 33. `do_jump` right-inverse (relational and short-circuit `&&` / `||`):
  RtlControlFlowGraph post_jump_lt = hooks.RunDoJump(*lt_expr, two_arg_fn);
  RightInverseResult jump_lt_res = verifier.VerifyDoJumpRightInverse(post_jump_lt);
  EXPECT_TRUE(jump_lt_res.matches) << jump_lt_res.diff_detail;

  std::unique_ptr<CExpression> and_cond = CExpression::Binary(
      "&&", CExpression::Binary(">", CExpression::Identifier("p0"), CExpression::Integer(0)),
      CExpression::Binary(">", CExpression::Identifier("p1"), CExpression::Integer(0)));
  RtlControlFlowGraph post_jump_and = hooks.RunDoJump(*and_cond, two_arg_fn);
  RightInverseResult jump_and_res = verifier.VerifyDoJumpRightInverse(post_jump_and);
  EXPECT_TRUE(jump_and_res.matches) << jump_and_res.diff_detail;

  std::unique_ptr<CExpression> or_cond = CExpression::Binary(
      "||", CExpression::Binary(">", CExpression::Identifier("p0"), CExpression::Integer(0)),
      CExpression::Binary(">", CExpression::Identifier("p1"), CExpression::Integer(0)));
  RtlControlFlowGraph post_jump_or = hooks.RunDoJump(*or_cond, two_arg_fn);
  RightInverseResult jump_or_res = verifier.VerifyDoJumpRightInverse(post_jump_or);
  EXPECT_TRUE(jump_or_res.matches) << jump_or_res.diff_detail;

  // 34. `expand_call` right-inverse:
  std::vector<std::unique_ptr<CExpression>> call_args;
  call_args.push_back(CExpression::Identifier("p0"));
  call_args.push_back(CExpression::Identifier("p1"));
  CallExpression call_expr(CExpression::Identifier("helper_fn"), std::move(call_args));
  RtlControlFlowGraph post_call_cfg =
      hooks.RunExpandCall(call_expr, two_arg_fn, CType::S32(), /*target_pseudo_regno=*/74,
                          /*ignore_result=*/false);
  RightInverseResult call_res = verifier.VerifyExpandCallRightInverse(post_call_cfg);
  EXPECT_TRUE(call_res.matches) << call_res.diff_detail;

  // 35. `expand_cond` right-inverse (`if-then` and `if-then-else`):
  IfStatement if_else_stmt(
      CExpression::Binary("<", CExpression::Identifier("p0"), CExpression::Identifier("p1")),
      CStatement::Expression(
          CExpression::Assignment("=", CExpression::Identifier("p0"), CExpression::Integer(10))),
      CStatement::Expression(
          CExpression::Assignment("=", CExpression::Identifier("p0"), CExpression::Integer(20))));
  RtlControlFlowGraph post_cond_cfg = hooks.RunExpandCond(if_else_stmt, two_arg_fn);
  RightInverseResult cond_res = verifier.VerifyExpandCondRightInverse(post_cond_cfg);
  EXPECT_TRUE(cond_res.matches) << cond_res.diff_detail;

  // 36. `expand_loop` right-inverse:
  std::unique_ptr<CStatement> while_stmt = CStatement::While(
      CExpression::Binary("<", CExpression::Identifier("p0"), CExpression::Identifier("p1")),
      CStatement::Expression(CExpression::Assignment(
          "=", CExpression::Identifier("p0"),
          CExpression::Binary("+", CExpression::Identifier("p0"), CExpression::Integer(1)))));
  RtlControlFlowGraph post_loop_cfg = hooks.RunExpandLoop(*while_stmt, two_arg_fn);
  RightInverseResult loop_res = verifier.VerifyExpandLoopRightInverse(post_loop_cfg);
  EXPECT_TRUE(loop_res.matches) << loop_res.diff_detail;

  // 37. `expand_case` right-inverse:
  std::vector<SwitchCase> switch_cases;
  auto case1_body = std::make_unique<CompoundStatement>();
  case1_body->AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("p1"), CExpression::Integer(100))));
  case1_body->AddStatement(CStatement::Break());
  switch_cases.push_back(
      SwitchCase{.case_values = {1}, .is_default = false, .body = std::move(case1_body)});

  auto case2_body = std::make_unique<CompoundStatement>();
  case2_body->AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("p1"), CExpression::Integer(200))));
  case2_body->AddStatement(CStatement::Break());
  switch_cases.push_back(
      SwitchCase{.case_values = {2}, .is_default = false, .body = std::move(case2_body)});

  auto default_body = std::make_unique<CompoundStatement>();
  default_body->AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("p1"), CExpression::Integer(300))));
  default_body->AddStatement(CStatement::Break());
  switch_cases.push_back(
      SwitchCase{.case_values = {}, .is_default = true, .body = std::move(default_body)});

  SwitchStatement switch_stmt(CExpression::Identifier("p0"), std::move(switch_cases));
  RtlControlFlowGraph post_case_cfg = hooks.RunExpandCase(switch_stmt, two_arg_fn);
  RightInverseResult case_res = verifier.VerifyExpandCaseRightInverse(post_case_cfg);
  EXPECT_TRUE(case_res.matches) << case_res.diff_detail;

  // 38. `expand_decl` right-inverse:
  VariableDeclarationStatement local_decl(
      CType::S32(), "local_var",
      CExpression::Binary("+", CExpression::Identifier("p0"), CExpression::Identifier("p1")));
  RtlControlFlowGraph post_decl_cfg = hooks.RunExpandDecl(local_decl, two_arg_fn);
  RightInverseResult decl_res = verifier.VerifyExpandDeclRightInverse(post_decl_cfg);
  EXPECT_TRUE(decl_res.matches) << decl_res.diff_detail;

  // 39. `expand_function_start` + `assign_parms` right-inverse (including promoted narrow args):
  FunctionDeclaration mixed_parm_fn(CType::S32(), "harness_func",
                                    {
                                        CParameter{CType::S32(), "p0"},
                                        CParameter{CType::S16(), "p1"},
                                        CParameter{CType::U8(), "p2"},
                                    },
                                    std::make_unique<CompoundStatement>());
  RtlControlFlowGraph post_start_cfg = hooks.RunExpandFunctionStart(mixed_parm_fn);
  RightInverseResult start_res = verifier.VerifyExpandFunctionStartRightInverse(post_start_cfg);
  EXPECT_TRUE(start_res.matches) << start_res.diff_detail;
}

TEST(RightInverseVerifierTest, SingleMethodSubfunctionInverseProviderSubclassAndBoundaryVerifier) {
  // Verify that a `SubfunctionInverseProvider` subclass can override only a
  // single `Invert*` method under test without stubbing the other 40 methods,
  // and that all unoverridden methods return non-identity sentinels that fail
  // verification rather than vacuously passing.
  class SingleMethodProvider final : public SubfunctionInverseProvider {
   public:
    std::string InvertGasMipsIp(uint32_t word_x) const override {
      if (word_x == 0x00851021u) {
        return "addu $2,$4,$5";
      }
      if (word_x == 0x03e00008u) {
        return "jr $31";
      }
      return "nop";
    }
  };

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  SingleMethodProvider single_provider;
  RightInverseVerifier single_verifier(&ctx, &hooks, &single_provider);

  RightInverseResult mips_ip_res = single_verifier.VerifyGasMipsIpRightInverse(0x00851021u);
  EXPECT_TRUE(mips_ip_res.matches) << mips_ip_res.diff_detail;

  // Default Stage 13 methods return `absl::UnimplementedError`.
  RtlControlFlowGraph dummy_cfg;
  EXPECT_FALSE(single_provider.InvertExpandReturn(dummy_cfg).ok());

  // Verify `VerifySubfunctionBoundaryRightInverse` across all 30 subfunction
  // boundary snapshots of a forward-traced function for both `full_verifier`
  // and `single_verifier` (at both `-O2` and `-O0`).
  RightInverseVerifier full_verifier(&ctx, &hooks);
  const FunctionCompilationTrace trace =
      hooks.TraceForwardCompilation("int add_two(int a, int b) { return a + b; }\n", "add_two",
                                    {"-O2"}, "boundary_right_inverse_add_two");
  ASSERT_EQ(trace.subfunction_snapshots.size(), AllSubfunctionIds().size());
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    SCOPED_TRACE(SubfunctionIdName(snap.subfunction_id));
    RightInverseResult res = full_verifier.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << SubfunctionIdName(snap.subfunction_id) << ": " << res.diff_detail;

    RightInverseResult single_res = single_verifier.VerifySubfunctionBoundaryRightInverse(snap);
    if (snap.subfunction_id == SubfunctionId::kGasMipsIp) {
      EXPECT_TRUE(single_res.matches)
          << SubfunctionIdName(snap.subfunction_id) << ": " << single_res.diff_detail;
    } else {
      EXPECT_FALSE(single_res.matches)
          << "Expected unoverridden " << SubfunctionIdName(snap.subfunction_id)
          << " on SingleMethodProvider to fail verification (-O2)";
    }
  }

  const FunctionCompilationTrace trace_o0 =
      hooks.TraceForwardCompilation("int add_two(int a, int b) { return a + b; }\n", "add_two",
                                    {"-O0"}, "boundary_right_inverse_add_two_O0");
  ASSERT_EQ(trace_o0.subfunction_snapshots.size(), AllSubfunctionIds().size());
  for (const SubfunctionBoundarySnapshot& snap : trace_o0.subfunction_snapshots) {
    SCOPED_TRACE(SubfunctionIdName(snap.subfunction_id));
    if (snap.subfunction_id != SubfunctionId::kGasMipsIp) {
      RightInverseResult single_res = single_verifier.VerifySubfunctionBoundaryRightInverse(snap);
      EXPECT_FALSE(single_res.matches)
          << "Expected unoverridden " << SubfunctionIdName(snap.subfunction_id)
          << " on SingleMethodProvider to fail verification (-O0)";
    }
  }
}

TEST(RightInverseVerifierTest, Stage0MetadataExtractionAndRightInverseVerification) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  // 1. Verify `RunGasMdAssembleWithMetadata` extracts relocations (`kMips26`,
  //    `kMipsHi16`, `kMipsLo16`), `.rdata` jump tables, and `.rdata` float/double
  //    constant pools (`$LC*` and GAS `li.d`).
  constexpr std::string_view kRichAsm = R"(
	.rdata
	.align	3
$LC0:
	.word	0x400921fb
	.word	0x54442d18
	.align	2
$L10:
	.word	$L2
	.word	$L3
	.word	$L4
	.word	$L2
	.word	$L3
	.text
	.align	2
	.ent	rich_stage0
rich_stage0:
	.frame	$sp,24,$31
	.mask	0x80000000,-8
	subu	$sp,$sp,24
	sw	$31,16($sp)
	sltiu	$2,$4,5
	beq	$2,$0,$L4
	sll	$2,$4,2
	lw	$2,$L10($2)
	j	$2
$L2:
	jal	callee_alpha
	lw	$3,g_counter+4
	j	$L5
$L3:
	jal	callee_beta
	l.d	$f0,$LC0
	mfc1	$3,$f0
	j	$L5
$L4:
	li.d	$f2,1.5
	mfc1	$3,$f2
$L5:
	move	$2,$3
	lw	$31,16($sp)
	addu	$sp,$sp,24
	j	$31
	.end	rich_stage0
)";
  const Stage0FunctionInput stage0 = hooks.RunGasMdAssembleWithMetadata(kRichAsm);
  ASSERT_FALSE(stage0.machine_words.empty());
  ASSERT_EQ(stage0.jump_tables.size(), 1u);
  EXPECT_EQ(stage0.jump_tables[0].label_name, "$L10");
  EXPECT_EQ(stage0.jump_tables[0].target_word_indices.size(), 5u);
  EXPECT_GE(stage0.constant_pool.size(), 2u);

  bool saw_callee_alpha = false;
  bool saw_callee_beta = false;
  bool saw_counter_hi = false;
  bool saw_counter_lo = false;
  for (const auto& reloc : stage0.relocations) {
    if (reloc.kind == Stage0RelocKind::kMips26 && reloc.symbol_name == "callee_alpha") {
      saw_callee_alpha = true;
    }
    if (reloc.kind == Stage0RelocKind::kMips26 && reloc.symbol_name == "callee_beta") {
      saw_callee_beta = true;
    }
    if (reloc.kind == Stage0RelocKind::kMipsHi16 && reloc.symbol_name == "g_counter" &&
        reloc.addend == 4) {
      saw_counter_hi = true;
    }
    if (reloc.kind == Stage0RelocKind::kMipsLo16 && reloc.symbol_name == "g_counter" &&
        reloc.addend == 4) {
      saw_counter_lo = true;
    }
  }
  EXPECT_TRUE(saw_callee_alpha);
  EXPECT_TRUE(saw_callee_beta);
  EXPECT_TRUE(saw_counter_hi);
  EXPECT_TRUE(saw_counter_lo);

  // 2. Verify `VerifyFinalAndGasStageRightInverse(const Stage0FunctionInput&)`
  //    accepts an exact inverse and rejects symbol/addend/jump-table/pool mismatches.
  constexpr std::string_view kSource = R"(
extern int callee_one(int);
extern int callee_two(int);
extern int g_table[8];
int dispatch_func(int kind, int x) {
  switch (kind) {
    case 0: return callee_one(x) + g_table[1];
    case 1: return callee_two(x) + g_table[3];
    case 2: return x * 3;
    case 3: return x - 7;
    case 4: return x + 11;
    default: return 0;
  }
}
)";
  const FunctionCompilationTrace trace =
      hooks.TraceForwardCompilation(kSource, "dispatch_func", {"-O2"}, "stage0_verifier_test");
  const RtlControlFlowGraph exact_dbr = trace.pass_snapshots.at(RtlPassKind::kDbr);

  class ConfigurableStage0Provider final : public SubfunctionInverseProvider {
   public:
    explicit ConfigurableStage0Provider(RtlControlFlowGraph cfg) : cfg_(std::move(cfg)) {}
    RtlControlFlowGraph InvertFinalAndGasFunction(const Stage0FunctionInput&) const override {
      return cfg_;
    }

   private:
    RtlControlFlowGraph cfg_;
  };

  ConfigurableStage0Provider exact_provider(exact_dbr);
  RightInverseVerifier exact_verifier(&ctx, &hooks, &exact_provider);
  const RightInverseResult ok_res =
      exact_verifier.VerifyFinalAndGasStageRightInverse(trace.stage0_input);
  EXPECT_TRUE(ok_res.matches) << ok_res.diff_detail;

  // Negative case A: wrong relocation symbol name in expected `Stage0FunctionInput`.
  Stage0FunctionInput bad_sym_input = trace.stage0_input;
  ASSERT_FALSE(bad_sym_input.relocations.empty());
  bad_sym_input.relocations[0].symbol_name = "wrong_symbol_name";
  EXPECT_FALSE(exact_verifier.VerifyFinalAndGasStageRightInverse(bad_sym_input).matches);

  // Negative case B: wrong relocation addend in expected `Stage0FunctionInput`.
  Stage0FunctionInput bad_addend_input = trace.stage0_input;
  bad_addend_input.relocations[0].addend += 16;
  EXPECT_FALSE(exact_verifier.VerifyFinalAndGasStageRightInverse(bad_addend_input).matches);

  // Negative case C: wrong jump-table target index in expected `Stage0FunctionInput`.
  Stage0FunctionInput bad_jt_input = trace.stage0_input;
  ASSERT_FALSE(bad_jt_input.jump_tables.empty());
  ASSERT_FALSE(bad_jt_input.jump_tables[0].target_word_indices.empty());
  bad_jt_input.jump_tables[0].target_word_indices[0] += 1;
  EXPECT_FALSE(exact_verifier.VerifyFinalAndGasStageRightInverse(bad_jt_input).matches);

  // Negative case D: wrong constant-pool word when constant pool is present.
  constexpr std::string_view kFloatSource =
      "double scale_pi(double x) { return x * 3.141592653589793 + 2.718281828459045; }\n";
  const FunctionCompilationTrace fp_trace =
      hooks.TraceForwardCompilation(kFloatSource, "scale_pi", {"-O2"}, "stage0_fp_pool_test");
  ASSERT_FALSE(fp_trace.stage0_input.constant_pool.empty());
  ConfigurableStage0Provider fp_provider(fp_trace.pass_snapshots.at(RtlPassKind::kDbr));
  RightInverseVerifier fp_verifier(&ctx, &hooks, &fp_provider);
  EXPECT_TRUE(fp_verifier.VerifyFinalAndGasStageRightInverse(fp_trace.stage0_input).matches);

  Stage0FunctionInput bad_pool_input = fp_trace.stage0_input;
  bad_pool_input.constant_pool[0].words[0] ^= 0x00000001u;
  EXPECT_FALSE(fp_verifier.VerifyFinalAndGasStageRightInverse(bad_pool_input).matches);
}

TEST(GccHarnessTest, ArgPointerRtxVsHardwareZeroDisambiguationAndReloadElimination) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ctx.BeginFunction("argp_vs_zero_test");

  // 1. Verify `(reg:SI 0 argp)` and `(reg:SI 0 $0)` round-trip distinctly
  //    through `ParseRtx` and `FormatRtx`.
  auto parsed_argp = ctx.ParseRtx("(reg:SI 0 argp)");
  auto parsed_zero = ctx.ParseRtx("(reg:SI 0 $0)");
  ASSERT_NE(parsed_argp, nullptr);
  ASSERT_NE(parsed_zero, nullptr);
  EXPECT_NE(parsed_argp, parsed_zero);
  EXPECT_EQ(ctx.FormatRtx(parsed_argp), "(reg:SI 0 argp)");
  EXPECT_EQ(ctx.FormatRtx(parsed_zero), "(reg:SI 0 $0)");

  // 2. Verify `RunReload` (`eliminate_regs` with `global = 1`) eliminates
  //    `(reg:SI 0 argp)` (`arg_pointer_rtx`) into `$sp`/`$fp` stack addressing
  //    while leaving hardware `$zero` (`(reg:SI 0 $0)`) untouched.
  RtlControlFlowGraph pre_reload;
  pre_reload.pass = RtlPassKind::kLreg;
  pre_reload.sideband.frame_size_bytes = 8;
  RtlBasicBlock blk;
  blk.id = 0;
  blk.instructions = {
      "(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 0 argp) (const_int 16))))",
      "(set (mem:SI (reg:SI 5 a1)) (reg:SI 0 $0))",
      "(use (reg/i:SI 2 v0))",
  };
  blk.SyncRtlInsnsFromInstructions();
  pre_reload.rpo_blocks = {blk};

  auto first = ctx.MaterializeFromCfg(pre_reload);
  ASSERT_NE(first, nullptr);
  hooks.RunReload(first, /*global=*/1);
  const RtlControlFlowGraph post_reload = ctx.DematerializeToCfg(first, RtlPassKind::kGreg);
  ASSERT_EQ(post_reload.rpo_blocks.size(), 1u);
  ASSERT_GE(post_reload.rpo_blocks[0].instructions.size(), 2u);

  const std::string& reloaded_arg_load = post_reload.rpo_blocks[0].instructions[0];
  const std::string& untouched_zero_store = post_reload.rpo_blocks[0].instructions[1];
  EXPECT_EQ(reloaded_arg_load.find("argp"), std::string::npos) << reloaded_arg_load;
  EXPECT_NE(reloaded_arg_load.find("(reg:SI 29 sp)"), std::string::npos) << reloaded_arg_load;
  EXPECT_NE(untouched_zero_store.find("(reg:SI 0 $0)"), std::string::npos) << untouched_zero_store;
}

TEST(GccHarnessTest, ConstantPoolMaterializationAndVerifySuffixRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  constexpr std::string_view kPoolSource = R"(
extern int sink_val(double);
int pool_branch(int cond, double x) {
  if (cond > 0) {
    return sink_val(x * 3.141592653589793 + (-0.0));
  }
  return sink_val(x - 2.718281828459045);
}
)";

  for (const std::vector<std::string>& flags :
       {std::vector<std::string>{"-O2", "-mips2", "-mcpu=r4000", "-G", "8", "-Wa,-g"},
        std::vector<std::string>{"-O2", "-mips2", "-mcpu=r4000", "-G", "0", "-Wa,-O2"},
        std::vector<std::string>{"-O0", "-mips2", "-mcpu=r4000", "-Wa,-g"}}) {
    const FunctionCompilationTrace trace =
        hooks.TraceForwardCompilation(kPoolSource, "pool_branch", flags, "pool_suffix_test");
    ASSERT_FALSE(trace.stage0_input.constant_pool.empty());
    ASSERT_FALSE(trace.pass_snapshots.at(RtlPassKind::kDbr).sideband.constant_pool.empty());
    EXPECT_EQ(trace.stage0_input.profile.c_flags, flags);

    class TraceSnapshotInverseProvider final : public SubfunctionInverseProvider {
     public:
      explicit TraceSnapshotInverseProvider(const FunctionCompilationTrace* t) : t_(t) {}
      RtlControlFlowGraph InvertFinalAndGasFunction(const Stage0FunctionInput&) const override {
        return t_->pass_snapshots.at(RtlPassKind::kDbr);
      }
      RtlControlFlowGraph InvertDbrSchedule(const RtlControlFlowGraph&) const override {
        return t_->pass_snapshots.at(RtlPassKind::kJump2);
      }
      RtlControlFlowGraph InvertDoCrossJump(const RtlControlFlowGraph&) const override {
        return t_->pass_snapshots.at(RtlPassKind::kSched2);
      }

     private:
      const FunctionCompilationTrace* t_;
    };

    TraceSnapshotInverseProvider provider(&trace);
    RightInverseVerifier verifier(&ctx, &hooks, &provider);

    for (RtlPassKind pass : {RtlPassKind::kDbr, RtlPassKind::kJump2, RtlPassKind::kSched2}) {
      const RightInverseResult ok = verifier.VerifySuffixRightInverse(pass, trace.stage0_input);
      EXPECT_TRUE(ok.matches) << "pass=" << static_cast<int>(pass) << " diff:\n" << ok.diff_detail;
    }

    // Negative check 1: Dropping `constant_pool` from lifted CFG must fail
    // `VerifySuffixRightInverse` (no `unresolved_symbolic_pool_ref` loophole).
    class DroppedPoolProvider final : public SubfunctionInverseProvider {
     public:
      explicit DroppedPoolProvider(RtlControlFlowGraph cfg) : cfg_(std::move(cfg)) {
        cfg_.sideband.constant_pool.clear();
      }
      RtlControlFlowGraph InvertFinalAndGasFunction(const Stage0FunctionInput&) const override {
        return cfg_;
      }

     private:
      RtlControlFlowGraph cfg_;
    };
    DroppedPoolProvider dropped_pool(trace.pass_snapshots.at(RtlPassKind::kDbr));
    RightInverseVerifier bad_pool_verifier(&ctx, &hooks, &dropped_pool);
    EXPECT_FALSE(
        bad_pool_verifier.VerifySuffixRightInverse(RtlPassKind::kDbr, trace.stage0_input).matches);

    // Negative check 2: Empty Stage 0 CFG must fail at every optimization level,
    // and empty intermediate CFG at `kSched2` must fail when `optimize > 0`.
    class EmptyDbrProvider final : public SubfunctionInverseProvider {
     public:
      RtlControlFlowGraph InvertFinalAndGasFunction(const Stage0FunctionInput&) const override {
        return {};
      }
    };
    EmptyDbrProvider empty_dbr;
    RightInverseVerifier empty_dbr_verifier(&ctx, &hooks, &empty_dbr);
    EXPECT_FALSE(
        empty_dbr_verifier.VerifySuffixRightInverse(RtlPassKind::kDbr, trace.stage0_input).matches);

    if (trace.optimize_level > 0) {
      class EmptySched2Provider final : public SubfunctionInverseProvider {
       public:
        explicit EmptySched2Provider(const FunctionCompilationTrace* t) : t_(t) {}
        RtlControlFlowGraph InvertFinalAndGasFunction(const Stage0FunctionInput&) const override {
          return t_->pass_snapshots.at(RtlPassKind::kDbr);
        }
        RtlControlFlowGraph InvertDbrSchedule(const RtlControlFlowGraph&) const override {
          return t_->pass_snapshots.at(RtlPassKind::kJump2);
        }
        RtlControlFlowGraph InvertDoCrossJump(const RtlControlFlowGraph&) const override {
          return {};
        }

       private:
        const FunctionCompilationTrace* t_;
      };
      EmptySched2Provider empty_sched2(&trace);
      RightInverseVerifier empty_verifier(&ctx, &hooks, &empty_sched2);
      EXPECT_FALSE(empty_verifier.VerifySuffixRightInverse(RtlPassKind::kSched2, trace.stage0_input)
                       .matches);
    }
  }
}

Stage0FunctionInput LinkStage0InputForTest(const Stage0FunctionInput& reloc_in) {
  Stage0FunctionInput linked;
  linked.machine_words = reloc_in.machine_words;
  linked.base_vram = 0x80020000u;
  linked.gp_vram = 0x80060000u;
  linked.profile = reloc_in.profile;
  linked.profile.gp_symbol_sizes.clear();
  linked.jump_tables = reloc_in.jump_tables;
  linked.constant_pool = reloc_in.constant_pool;

  std::vector<std::pair<std::string, uint32_t>> sym_vrams;
  auto find_sym = [&](const std::string& s, uint32_t* out) -> bool {
    for (const auto& [k, v] : sym_vrams) {
      if (k == s) {
        *out = v;
        return true;
      }
    }
    return false;
  };

  uint32_t next_rodata = 0x80030000u;
  uint32_t next_func = 0x80040000u;
  uint32_t next_gp_data = 0x80059000u;
  uint32_t next_data = 0x80070000u;

  for (Stage0JumpTable& jt : linked.jump_tables) {
    jt.table_vram = next_rodata;
    sym_vrams.emplace_back(jt.label_name, jt.table_vram);
    next_rodata += static_cast<uint32_t>(jt.target_word_indices.size() * 4u + 16u);
  }
  for (Stage0ConstantPoolEntry& cp : linked.constant_pool) {
    if (cp.section_name == ".lit4" || cp.section_name == ".lit8" || cp.section_name == ".sdata") {
      cp.entry_vram = next_gp_data;
      next_gp_data += 16u;
    } else {
      cp.entry_vram = next_rodata;
      next_rodata += 16u;
    }
    sym_vrams.emplace_back(cp.label_name, cp.entry_vram);
  }

  for (const Stage0Relocation& rel : reloc_in.relocations) {
    uint32_t existing = 0;
    if (find_sym(rel.symbol_name, &existing)) {
      continue;
    }
    int64_t max_addend = 0;
    bool any_gp = false;
    bool any_call = false;
    for (const Stage0Relocation& r2 : reloc_in.relocations) {
      if (r2.symbol_name == rel.symbol_name) {
        if (r2.addend > max_addend) {
          max_addend = r2.addend;
        }
        if (r2.kind == Stage0RelocKind::kMipsGpRel16 || r2.kind == Stage0RelocKind::kMipsLiteral) {
          any_gp = true;
        }
        if (r2.kind == Stage0RelocKind::kMips26) {
          any_call = true;
        }
      }
    }
    uint32_t assigned = 0;
    const uint32_t span_bytes = static_cast<uint32_t>((max_addend > 0 ? max_addend : 0) + 16);
    if (any_call) {
      assigned = next_func;
      next_func += 64u;
    } else if (any_gp) {
      assigned = next_gp_data;
      next_gp_data += (span_bytes + 15u) & ~15u;
    } else {
      assigned = next_data;
      next_data += (span_bytes + 63u) & ~63u;
    }
    sym_vrams.emplace_back(rel.symbol_name, assigned);
    linked.vram_to_symbol[assigned] = rel.symbol_name;
    const auto gp_sz_it = reloc_in.profile.gp_symbol_sizes.find(rel.symbol_name);
    if (gp_sz_it != reloc_in.profile.gp_symbol_sizes.end() && gp_sz_it->second > 0) {
      linked.vram_to_symbol_size[assigned] = gp_sz_it->second;
    } else if (max_addend > 0) {
      linked.vram_to_symbol_size[assigned] = span_bytes;
    }
  }

  std::vector<bool> relocated_word(linked.machine_words.size(), false);
  for (const Stage0Relocation& rel : reloc_in.relocations) {
    uint32_t sym_vram = 0;
    if (rel.word_index >= linked.machine_words.size() || !find_sym(rel.symbol_name, &sym_vram)) {
      continue;
    }
    relocated_word[rel.word_index] = true;
    const uint32_t full_addr = static_cast<uint32_t>(static_cast<int64_t>(sym_vram) + rel.addend);
    if (rel.kind == Stage0RelocKind::kMips26) {
      linked.machine_words[rel.word_index] =
          (linked.machine_words[rel.word_index] & 0xfc000000u) | ((full_addr >> 2) & 0x03ffffffu);
    } else if (rel.kind == Stage0RelocKind::kMipsHi16) {
      const uint32_t hi = ((full_addr + 0x8000u) >> 16) & 0xffffu;
      linked.machine_words[rel.word_index] =
          (linked.machine_words[rel.word_index] & 0xffff0000u) | hi;
    } else if (rel.kind == Stage0RelocKind::kMipsLo16) {
      linked.machine_words[rel.word_index] =
          (linked.machine_words[rel.word_index] & 0xffff0000u) | (full_addr & 0xffffu);
    } else if (rel.kind == Stage0RelocKind::kMipsGpRel16 ||
               rel.kind == Stage0RelocKind::kMipsLiteral) {
      const int32_t delta = static_cast<int32_t>(full_addr - linked.gp_vram);
      linked.machine_words[rel.word_index] = (linked.machine_words[rel.word_index] & 0xffff0000u) |
                                             (static_cast<uint32_t>(delta) & 0xffffu);
    }
  }
  for (size_t idx = 0; idx < linked.machine_words.size();) {
    const uint32_t w = linked.machine_words[idx];
    if (!relocated_word[idx] && ((w >> 26) & 0x3fu) == 0x02u) {
      const uint32_t local_idx = w & 0x03ffffffu;
      const uint32_t target_vram = linked.base_vram + local_idx * 4u;
      linked.machine_words[idx] = 0x08000000u | ((target_vram >> 2) & 0x03ffffffu);
    }
    const uint32_t op = (w >> 26) & 0x3fu;
    const uint32_t funct = w & 0x3fu;
    const bool has_delay =
        (op == 0x01u || op == 0x02u || op == 0x03u || (op >= 0x04u && op <= 0x07u) ||
         (op >= 0x14u && op <= 0x17u) || (op == 0x00u && (funct == 0x08u || funct == 0x09u)) ||
         (op == 0x11u && ((w >> 21) & 0x1fu) == 0x08u));
    idx += has_delay ? 2u : 1u;
  }
  return linked;
}

TEST(RightInverseVerifierTest, LinkedRomStaticRelocationAndAdversarialNegativeChecks) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  // 1. Multi-jump-table + global struct/array + `$gp` small-data + constant pool function.
  constexpr std::string_view kMultiSwitchAndGpSrc = R"(
struct ActorState {
  int flags;
  int x;
  int y;
  int z;
};
extern struct ActorState g_actor;
int g_small_counter;
extern double sink_step(double, int);

int multi_switch_gp(int n, const int* ops, const int* modes, double base) {
  int acc = g_actor.z + g_small_counter;
  int i;
  for (i = 0; i < n; ++i) {
    switch (ops[i]) {
      case 0: acc += 3; break;
      case 1: acc -= 5; break;
      case 2: acc ^= 9; break;
      case 3: acc += g_actor.y; break;
      case 4: acc -= g_small_counter; break;
      default: acc += 1; break;
    }
    switch (modes[i]) {
      case 10: base = base * 1.618033988749895 + 0.5772156649015329; break;
      case 11: base = base - 2.718281828459045; break;
      case 12: acc += (int)sink_step(base, acc); break;
      case 13: acc -= 17; break;
      case 14: acc += 23; break;
      default: break;
    }
  }
  g_small_counter = acc;
  return acc;
}
)";
  const FunctionCompilationTrace trace = hooks.TraceForwardCompilation(
      kMultiSwitchAndGpSrc, "multi_switch_gp",
      {"-O2", "-mips2", "-mcpu=r4000", "-G", "8", "-Wa,-g"}, "linked_rom_verifier_test");
  ASSERT_GE(trace.stage0_input.jump_tables.size(), 2u);
  ASSERT_FALSE(trace.stage0_input.constant_pool.empty());
  bool saw_gp_reloc_for_small_counter = false;
  for (const Stage0Relocation& rel : trace.stage0_input.relocations) {
    if (rel.symbol_name == "g_small_counter" && rel.kind == Stage0RelocKind::kMipsGpRel16) {
      saw_gp_reloc_for_small_counter = true;
      break;
    }
  }
  ASSERT_TRUE(saw_gp_reloc_for_small_counter);

  class ExactTraceProvider final : public SubfunctionInverseProvider {
   public:
    explicit ExactTraceProvider(const FunctionCompilationTrace* t) : t_(t) {}
    RtlControlFlowGraph InvertFinalAndGasFunction(const Stage0FunctionInput&) const override {
      return t_->pass_snapshots.at(RtlPassKind::kDbr);
    }
    RtlControlFlowGraph InvertDbrSchedule(const RtlControlFlowGraph&) const override {
      return t_->pass_snapshots.at(RtlPassKind::kJump2);
    }
    RtlControlFlowGraph InvertDoCrossJump(const RtlControlFlowGraph&) const override {
      return t_->pass_snapshots.at(RtlPassKind::kSched2);
    }

   private:
    const FunctionCompilationTrace* t_;
  };

  ExactTraceProvider exact_provider(&trace);
  RightInverseVerifier verifier(&ctx, &hooks, &exact_provider);

  const Stage0FunctionInput linked_ok = LinkStage0InputForTest(trace.stage0_input);
  ASSERT_TRUE(linked_ok.profile.gp_symbol_sizes.empty());
  EXPECT_TRUE(verifier.VerifyFinalAndGasStageRightInverse(linked_ok).matches);
  EXPECT_TRUE(verifier.VerifySuffixRightInverse(RtlPassKind::kSched2, linked_ok).matches);

  // Adversarial Negative A0: Omitting or inflating `vram_to_symbol_size` on `-G 8` `$gp` scalar
  // `g_small_counter` causes GAS to emit 2-word `%hi`/`%lo` instead of 1-word `$gp`-relative insns.
  {
    uint32_t small_vram = 0;
    for (const auto& [vram, name] : linked_ok.vram_to_symbol) {
      if (name == "g_small_counter") {
        small_vram = vram;
        break;
      }
    }
    ASSERT_NE(small_vram, 0u);
    ASSERT_TRUE(linked_ok.vram_to_symbol_size.contains(small_vram));
    ASSERT_EQ(linked_ok.vram_to_symbol_size.at(small_vram), 4u);

    Stage0FunctionInput missing_gp_size = linked_ok;
    missing_gp_size.vram_to_symbol_size.erase(small_vram);
    EXPECT_FALSE(verifier.VerifyFinalAndGasStageRightInverse(missing_gp_size).matches);
    EXPECT_FALSE(verifier.VerifySuffixRightInverse(RtlPassKind::kSched2, missing_gp_size).matches);

    Stage0FunctionInput oversized_gp_sym = linked_ok;
    oversized_gp_sym.vram_to_symbol_size[small_vram] = 16u;
    EXPECT_FALSE(verifier.VerifyFinalAndGasStageRightInverse(oversized_gp_sym).matches);
    EXPECT_FALSE(verifier.VerifySuffixRightInverse(RtlPassKind::kSched2, oversized_gp_sym).matches);
  }

  // Reversed `.rodata` jump-table layout in `linked_ok` (preserving each table's
  // true `table_vram` and `target_word_indices`) must also pass!
  Stage0FunctionInput linked_rev_jts = linked_ok;
  std::reverse(linked_rev_jts.jump_tables.begin(), linked_rev_jts.jump_tables.end());
  EXPECT_TRUE(verifier.VerifyFinalAndGasStageRightInverse(linked_rev_jts).matches);
  EXPECT_TRUE(verifier.VerifySuffixRightInverse(RtlPassKind::kSched2, linked_rev_jts).matches);

  // Adversarial Negative A: Wrong global symbol VRAM (`g_actor` shifted by +4).
  {
    Stage0FunctionInput bad_global_vram = linked_ok;
    uint32_t orig_actor_vram = 0;
    for (const auto& [vram, name] : bad_global_vram.vram_to_symbol) {
      if (name == "g_actor") {
        orig_actor_vram = vram;
        break;
      }
    }
    ASSERT_NE(orig_actor_vram, 0u);
    bad_global_vram.vram_to_symbol.erase(orig_actor_vram);
    bad_global_vram.vram_to_symbol[orig_actor_vram + 4u] = "g_actor";
    EXPECT_FALSE(verifier.VerifyFinalAndGasStageRightInverse(bad_global_vram).matches);
    EXPECT_FALSE(verifier.VerifySuffixRightInverse(RtlPassKind::kSched2, bad_global_vram).matches);
  }

  // Adversarial Negative B: Swapped `table_vram` on the 2-jump-table function.
  {
    Stage0FunctionInput swapped_jt_vram = linked_ok;
    std::swap(swapped_jt_vram.jump_tables[0].table_vram, swapped_jt_vram.jump_tables[1].table_vram);
    EXPECT_FALSE(verifier.VerifyFinalAndGasStageRightInverse(swapped_jt_vram).matches);
    EXPECT_FALSE(verifier.VerifySuffixRightInverse(RtlPassKind::kSched2, swapped_jt_vram).matches);
  }

  // Adversarial Negative C: Wrong `entry_vram` and wrong constant-pool float/double bits.
  {
    Stage0FunctionInput bad_cp_vram = linked_ok;
    bad_cp_vram.constant_pool[0].entry_vram += 8u;
    EXPECT_FALSE(verifier.VerifyFinalAndGasStageRightInverse(bad_cp_vram).matches);
    EXPECT_FALSE(verifier.VerifySuffixRightInverse(RtlPassKind::kSched2, bad_cp_vram).matches);

    Stage0FunctionInput bad_cp_bits = linked_ok;
    ASSERT_FALSE(bad_cp_bits.constant_pool[0].words.empty());
    bad_cp_bits.constant_pool[0].words[0] ^= 0x00000001u;
    EXPECT_FALSE(verifier.VerifyFinalAndGasStageRightInverse(bad_cp_bits).matches);
    EXPECT_FALSE(verifier.VerifySuffixRightInverse(RtlPassKind::kSched2, bad_cp_bits).matches);
  }

  // Adversarial Negative D: Wrong `R_MIPS_26` callee VRAM (`sink_step` shifted by +8 or missing).
  {
    Stage0FunctionInput bad_callee = linked_ok;
    uint32_t orig_callee_vram = 0;
    for (const auto& [vram, name] : bad_callee.vram_to_symbol) {
      if (name == "sink_step") {
        orig_callee_vram = vram;
        break;
      }
    }
    ASSERT_NE(orig_callee_vram, 0u);
    bad_callee.vram_to_symbol.erase(orig_callee_vram);
    bad_callee.vram_to_symbol[orig_callee_vram + 8u] = "sink_step";
    EXPECT_FALSE(verifier.VerifyFinalAndGasStageRightInverse(bad_callee).matches);
    EXPECT_FALSE(verifier.VerifySuffixRightInverse(RtlPassKind::kSched2, bad_callee).matches);

    Stage0FunctionInput missing_callee = linked_ok;
    missing_callee.vram_to_symbol.erase(orig_callee_vram);
    EXPECT_FALSE(verifier.VerifyFinalAndGasStageRightInverse(missing_callee).matches);
  }

  // Adversarial Negative E: Unresolved symbol emitted by a buggy lifter must fail hard.
  {
    class UnresolvedSymProvider final : public SubfunctionInverseProvider {
     public:
      RtlControlFlowGraph InvertFinalAndGasFunction(const Stage0FunctionInput&) const override {
        RtlControlFlowGraph cfg;
        cfg.pass = RtlPassKind::kDbr;
        RtlBasicBlock blk;
        blk.id = 0;
        blk.AddPatternOnly(
            "(set (reg:SI 2 v0) (mem:SI (symbol_ref:SI (\"unresolved_bogus_sym\"))))");
        blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
        cfg.rpo_blocks = {std::move(blk)};
        return cfg;
      }
    };
    UnresolvedSymProvider bad_sym_prov;
    RightInverseVerifier bad_sym_verifier(&ctx, &hooks, &bad_sym_prov);
    Stage0FunctionInput zero_mem_rom;
    zero_mem_rom.base_vram = 0x80020000u;
    zero_mem_rom.machine_words = {0x3c020000u, 0x8c420000u, 0x03e00008u, 0x00000000u};
    zero_mem_rom.profile.optimize_level = 2;
    EXPECT_FALSE(bad_sym_verifier.VerifyFinalAndGasStageRightInverse(zero_mem_rom).matches);
  }

  // Adversarial Negative F: Orphaned `R_MIPS_HI16` without matching `R_MIPS_LO16` must fail hard.
  {
    class OrphanedHiProvider final : public SubfunctionInverseProvider {
     public:
      RtlControlFlowGraph InvertFinalAndGasFunction(const Stage0FunctionInput&) const override {
        RtlControlFlowGraph cfg;
        cfg.pass = RtlPassKind::kDbr;
        RtlBasicBlock blk;
        blk.id = 0;
        blk.AddPatternOnly("(set (reg:SI 2 v0) (high:SI (symbol_ref:SI (\"g_orphan\"))))");
        blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
        cfg.rpo_blocks = {std::move(blk)};
        return cfg;
      }
    };
    OrphanedHiProvider orphan_prov;
    RightInverseVerifier orphan_verifier(&ctx, &hooks, &orphan_prov);
    Stage0FunctionInput orphan_rom;
    orphan_rom.base_vram = 0x80020000u;
    orphan_rom.vram_to_symbol[0x80030000u] = "g_orphan";
    orphan_rom.machine_words = {0x3c028003u, 0x03e00008u, 0x00000000u};
    orphan_rom.profile.optimize_level = 2;
    const RightInverseResult orphan_res =
        orphan_verifier.VerifyFinalAndGasStageRightInverse(orphan_rom);
    EXPECT_FALSE(orphan_res.matches);
    EXPECT_TRUE(absl::StrContains(orphan_res.diff_detail, "Orphaned R_MIPS_HI16"))
        << orphan_res.diff_detail;
  }

  // Adversarial Negative G: Orphaned `R_MIPS_LO16` (`lw $v0, %lo(g_foo)($a0)` with
  // `g_foo == 0x80030010` and zero `lui` against `lw $v0, 16($a0)`) must fail hard!
  {
    class OrphanedLoProvider final : public SubfunctionInverseProvider {
     public:
      RtlControlFlowGraph InvertFinalAndGasFunction(const Stage0FunctionInput&) const override {
        RtlControlFlowGraph cfg;
        cfg.pass = RtlPassKind::kDbr;
        RtlBasicBlock blk;
        blk.id = 0;
        blk.AddPatternOnly(
            "(set (reg:SI 2 v0) (mem:SI (lo_sum:SI (reg:SI 4 a0) (symbol_ref:SI (\"g_foo\")))))");
        blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
        cfg.rpo_blocks = {std::move(blk)};
        return cfg;
      }
    };
    OrphanedLoProvider orphan_lo_prov;
    RightInverseVerifier orphan_lo_verifier(&ctx, &hooks, &orphan_lo_prov);
    Stage0FunctionInput orphan_lo_rom;
    orphan_lo_rom.base_vram = 0x80020000u;
    orphan_lo_rom.vram_to_symbol[0x80030010u] = "g_foo";
    orphan_lo_rom.machine_words = {0x8c820010u, 0x03e00008u, 0x00000000u};
    orphan_lo_rom.profile.optimize_level = 2;
    const RightInverseResult orphan_lo_res =
        orphan_lo_verifier.VerifyFinalAndGasStageRightInverse(orphan_lo_rom);
    EXPECT_FALSE(orphan_lo_res.matches);
    EXPECT_TRUE(absl::StrContains(orphan_lo_res.diff_detail, "Orphaned R_MIPS_LO16"))
        << orphan_lo_res.diff_detail;
  }

  // Adversarial Negative G2: Register- and kill-sensitive `R_MIPS_HI16` 64KB page
  // provenance on a shared page (`g_alpha == 0x80030010`, `g_beta == 0x80030020`, both on
  // page `0x8003`):
  //   (a) Wrong base register: `$s0` legitimately loads `%hi(g_alpha)` (`0x8003`), while
  //       `lw $v0, %lo(g_beta)($a0)` uses incoming pointer `$a0` (`$4`), which never held
  //       `R_MIPS_HI16` `0x8003` — MUST fail hard even though page `0x8003` is backed in `$s0`!
  //   (b) Killed base register: `lui $s0, %hi(g_alpha)` followed by `lw $s0, %lo(g_alpha)($s0)`
  //       (overwriting `$s0` with a loaded value) and then `lw $v0, %lo(g_beta)($s0)` — MUST
  //       fail hard because `$s0` no longer holds `R_MIPS_HI16` `0x8003`!
  {
    class SharedPageWrongBaseProvider final : public SubfunctionInverseProvider {
     public:
      RtlControlFlowGraph InvertFinalAndGasFunction(const Stage0FunctionInput&) const override {
        RtlControlFlowGraph cfg;
        cfg.pass = RtlPassKind::kDbr;
        cfg.sideband.saved_gpr_regnos = {16};
        cfg.sideband.frame_size_bytes = 0;
        cfg.sideband.is_leaf_function = true;
        RtlBasicBlock blk;
        blk.id = 0;
        blk.AddPatternOnly("(set (reg:SI 16 s0) (high:SI (symbol_ref:SI (\"g_alpha\"))))");
        blk.AddPatternOnly(
            "(set (reg:SI 3 v1) (mem:SI (lo_sum:SI (reg:SI 16 s0) (symbol_ref:SI "
            "(\"g_alpha\")))))");
        blk.AddPatternOnly(
            "(set (reg:SI 2 v0) (mem:SI (lo_sum:SI (reg:SI 4 a0) (symbol_ref:SI (\"g_beta\")))))");
        blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
        cfg.rpo_blocks = {std::move(blk)};
        return cfg;
      }
    };
    SharedPageWrongBaseProvider wrong_base_prov;
    RightInverseVerifier wrong_base_verifier(&ctx, &hooks, &wrong_base_prov);
    Stage0FunctionInput wrong_base_rom;
    wrong_base_rom.base_vram = 0x80020000u;
    wrong_base_rom.vram_to_symbol[0x80030010u] = "g_alpha";
    wrong_base_rom.vram_to_symbol[0x80030020u] = "g_beta";
    wrong_base_rom.machine_words = {
        0x27bdfff8u,  // addiu $sp, $sp, -8
        0xafb00000u,  // sw $s0, 0($sp)
        0x3c108003u,  // lui $s0, 0x8003 (%hi(g_alpha))
        0x8e030010u,  // lw $v1, 0x0010($s0) (%lo(g_alpha))
        0x8c820020u,  // lw $v0, 0x0020($a0) (pointer offset off $a0, NOT %lo(g_beta)!)
        0x8fb00000u,  // lw $s0, 0($sp)
        0x27bd0008u,  // addiu $sp, $sp, 8
        0x03e00008u,  // jr $ra
        0x00000000u,  // nop
    };
    wrong_base_rom.profile = {.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-Wa,-g"}};
    const RightInverseResult wrong_base_res =
        wrong_base_verifier.VerifyFinalAndGasStageRightInverse(wrong_base_rom);
    EXPECT_FALSE(wrong_base_res.matches);
    EXPECT_TRUE(
        absl::StrContains(wrong_base_res.diff_detail, "base register $4 lacks R_MIPS_HI16 backing"))
        << wrong_base_res.diff_detail;

    class SharedPageKilledBaseProvider final : public SubfunctionInverseProvider {
     public:
      RtlControlFlowGraph InvertFinalAndGasFunction(const Stage0FunctionInput&) const override {
        RtlControlFlowGraph cfg;
        cfg.pass = RtlPassKind::kDbr;
        cfg.sideband.saved_gpr_regnos = {16};
        cfg.sideband.frame_size_bytes = 0;
        cfg.sideband.is_leaf_function = true;
        RtlBasicBlock blk;
        blk.id = 0;
        blk.AddPatternOnly("(set (reg:SI 16 s0) (high:SI (symbol_ref:SI (\"g_alpha\"))))");
        blk.AddPatternOnly(
            "(set (reg:SI 16 s0) (mem:SI (lo_sum:SI (reg:SI 16 s0) "
            "(symbol_ref:SI (\"g_alpha\")))))");
        blk.AddPatternOnly(
            "(set (reg:SI 2 v0) (mem:SI (lo_sum:SI (reg:SI 16 s0) (symbol_ref:SI (\"g_beta\")))))");
        blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
        cfg.rpo_blocks = {std::move(blk)};
        return cfg;
      }
    };
    SharedPageKilledBaseProvider killed_base_prov;
    RightInverseVerifier killed_base_verifier(&ctx, &hooks, &killed_base_prov);
    Stage0FunctionInput killed_base_rom = wrong_base_rom;
    killed_base_rom.machine_words = {
        0x27bdfff8u,  // addiu $sp, $sp, -8
        0xafb00000u,  // sw $s0, 0($sp)
        0x3c108003u,  // lui $s0, 0x8003 (%hi(g_alpha))
        0x8e100010u,  // lw $s0, 0x0010($s0) (overwrites $s0!)
        0x8e020020u,  // lw $v0, 0x0020($s0) (dereferencing loaded pointer $s0, NOT %lo(g_beta)!)
        0x8fb00000u,  // lw $s0, 0($sp)
        0x27bd0008u,  // addiu $sp, $sp, 8
        0x03e00008u,  // jr $ra
        0x00000000u,  // nop
    };
    const RightInverseResult killed_base_res =
        killed_base_verifier.VerifyFinalAndGasStageRightInverse(killed_base_rom);
    EXPECT_FALSE(killed_base_res.matches);
    EXPECT_TRUE(absl::StrContains(killed_base_res.diff_detail,
                                  "base register $16 lacks R_MIPS_HI16 backing"))
        << killed_base_res.diff_detail;
  }

  // Adversarial Negative H: Illegal RTL patterns containing `high` or `lo_sum` must be
  // rejected by `ValidateMaterializedInsnsRecognizable` and `VerifyFinalAndGasStageRightInverse`!
  {
    const std::vector<std::string> invalid_hilo_patterns = {
        "(set (high:SI (symbol_ref:SI (\"g_x\"))) (reg:SI 4 a0))",
        "(set (mem:SI (reg:SI 4 a0)) (mem:SI (lo_sum:SI (reg:SI 5 a1) (symbol_ref:SI (\"g_x\")))))",
        "(set (mem:SI (lo_sum:SI (reg:SI 5 a1) (symbol_ref:SI (\"g_x\")))) "
        "(plus:SI (reg:SI 4 a0) (const_int 1)))",
        "(set (reg:SI 2 v0) (lo_sum:SI (const_int 1) (const_int 2)))",
    };
    for (const std::string& bad_pat : invalid_hilo_patterns) {
      class InvalidHiLoProvider final : public SubfunctionInverseProvider {
       public:
        explicit InvalidHiLoProvider(std::string pat) : pat_(std::move(pat)) {}
        RtlControlFlowGraph InvertFinalAndGasFunction(const Stage0FunctionInput&) const override {
          RtlControlFlowGraph cfg;
          cfg.pass = RtlPassKind::kDbr;
          RtlBasicBlock blk;
          blk.id = 0;
          blk.AddPatternOnly(pat_);
          blk.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
          cfg.rpo_blocks = {std::move(blk)};
          return cfg;
        }

       private:
        std::string pat_;
      };
      InvalidHiLoProvider bad_prov(bad_pat);
      RightInverseVerifier bad_verifier(&ctx, &hooks, &bad_prov);
      Stage0FunctionInput dummy_rom;
      dummy_rom.base_vram = 0x80020000u;
      dummy_rom.vram_to_symbol[0x80030000u] = "g_x";
      dummy_rom.machine_words = {0x03e00008u, 0x00000000u};
      dummy_rom.profile.optimize_level = 2;
      const RightInverseResult bad_res = bad_verifier.VerifyFinalAndGasStageRightInverse(dummy_rom);
      EXPECT_FALSE(bad_res.matches) << bad_pat;
      EXPECT_TRUE(absl::StrContains(bad_res.diff_detail, "Unrecognizable RTL insn"))
          << bad_pat << ": " << bad_res.diff_detail;
    }
  }
}

TEST(GccHarnessTest, InProcessTargetSwitchingAcrossMips3Mips2R4000AndMips1UnsignedChar) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  const std::string c_src = R"(
typedef long long s64;
typedef int s32;
typedef float f32;
s64 TargetSwitchProbe(s64 a, s64 b, s32 scale, f32 f, char* p) {
  s64 prod = (a * b) + ((s64)scale * 13LL);
  s32 trunc_i = (s32)f + (s32)(*p);
  return (prod << (scale & 7)) + (s64)trunc_i;
}
)";

  const FunctionCompilationTrace mips3_trace = hooks.TraceForwardCompilation(
      c_src, "TargetSwitchProbe", {"-O2", "-mips3"}, "TargetSwitchProbe_Mips3");
  EXPECT_TRUE(absl::StrContains(mips3_trace.final_asm_text, "dmult")) << mips3_trace.final_asm_text;
  EXPECT_TRUE(absl::StrContains(mips3_trace.final_asm_text, "lb\t")) << mips3_trace.final_asm_text;
  EXPECT_FALSE(mips3_trace.final_machine_words.empty());

  // Immediately switch in-process to `-O1 -mips2 -mcpu=r4000` (32-bit GPRs/FPRs,
  // `mulsi3_r4000` scratch `hi`/`lo` clobbers + `umulsidi3_internal` `=x` reload).
  const FunctionCompilationTrace mips2_o1_trace = hooks.TraceForwardCompilation(
      c_src, "TargetSwitchProbe", {"-O1", "-mips2", "-mcpu=r4000"}, "TargetSwitchProbe_Mips2O1");
  EXPECT_FALSE(absl::StrContains(mips2_o1_trace.final_asm_text, "dmult"))
      << mips2_o1_trace.final_asm_text;
  EXPECT_TRUE(absl::StrContains(mips2_o1_trace.final_asm_text, "multu\t"))
      << mips2_o1_trace.final_asm_text;
  EXPECT_FALSE(mips2_o1_trace.final_machine_words.empty());

  // Switch in-process to `-O2 -mips1 -funsigned-char -Wa,-O2` (3-operand
  // `trunc.w.s`, unsigned `char` -> `lbu`, and 1-slot COP1 load hazard NOPs).
  const FunctionCompilationTrace mips1_uchar_trace = hooks.TraceForwardCompilation(
      c_src, "TargetSwitchProbe", {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
      "TargetSwitchProbe_Mips1UnsignedChar");
  EXPECT_TRUE(absl::StrContains(mips1_uchar_trace.final_asm_text, "lbu\t"))
      << mips1_uchar_trace.final_asm_text;
  EXPECT_FALSE(mips1_uchar_trace.final_machine_words.empty());

  // Switch back to default signed `char` (`-O2 -mips2 -mcpu=r4000`) and verify
  // `char_type_node` is restored to signed (`lb`).
  const FunctionCompilationTrace mips2_o2_trace = hooks.TraceForwardCompilation(
      c_src, "TargetSwitchProbe", {"-O2", "-mips2", "-mcpu=r4000"}, "TargetSwitchProbe_Mips2O2");
  EXPECT_TRUE(absl::StrContains(mips2_o2_trace.final_asm_text, "lb\t"))
      << mips2_o2_trace.final_asm_text;
  EXPECT_FALSE(mips2_o2_trace.final_machine_words.empty());
}

TEST(GccHarnessTest, GasDirectionalNumericLabelsMatchExternalAssembler) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  // 1. Multiple `!TARGET_64BIT` 64-bit variable shifts in one function reuse
  //    GAS directional numeric local labels `1:`, `2:`, `3:` with `1f`, `2f`, `3f`.
  const std::string c_src = R"(
typedef long long s64;
typedef unsigned long long u64;
s64 VarShiftPair(s64 a, u64 b, int n, int m) {
  return (a << (n & 63)) ^ (s64)(b >> (m & 63));
}
)";
  const FunctionCompilationTrace trace = hooks.TraceForwardCompilation(
      c_src, "VarShiftPair", {"-O2", "-mips1"}, "VarShiftPair_O2_Mips1");
  ASSERT_FALSE(trace.stage0_input.machine_words.empty());
  ASSERT_LE(trace.stage0_input.machine_words.size(), trace.final_machine_words.size());
  for (size_t i = 0; i < trace.stage0_input.machine_words.size(); ++i) {
    EXPECT_EQ(trace.stage0_input.machine_words[i], trace.final_machine_words[i])
        << "Mismatch at word " << i << ":\n"
        << trace.final_asm_text;
  }

  // 2. Explicit forward (`1f`) and backward (`1b`) directional numeric labels.
  const std::vector<uint32_t> fb_words = hooks.RunGasMdAssemble(
      "\tbeq\t$4,$0,1f\n"
      "\tnop\n"
      "1:\n"
      "\taddiu\t$4,$4,-1\n"
      "\tbne\t$4,$0,1b\n"
      "\tnop\n"
      "1:\n"
      "\tj\t$31\n"
      "\tnop\n");
  ASSERT_EQ(fb_words.size(), 7u);
  // Word 0 (`beq $4,$0,1f` -> Word 2): offset = 2 - (0 + 1) = +1 (`0x10800001`).
  EXPECT_EQ(fb_words[0], 0x10800001u);
  // Word 3 (`bne $4,$0,1b` -> Word 2): offset = 2 - (3 + 1) = -2 (`0x1480fffe`).
  EXPECT_EQ(fb_words[3], 0x1480fffeu);
}

TEST(GccHarnessTest, RepeatedLit8LiteralPoolAssemblyAcrossFragChunkBoundaries) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-G", "8", "-mips2"}});

  constexpr std::string_view kLit8Asm =
      "\t.set\treorder\n"
      "\tli.d\t$f6,4.503599627370496e+15\n"
      "\tj\t$31\n";
  // `4.503599627370496e+15` (`2^52`) in IEEE-754 big-endian double is `0x43300000_00000000`.
  const std::vector<uint32_t> expected_words = {0x43300000u, 0x00000000u};
  for (int iter = 0; iter < 400; ++iter) {
    const Stage0FunctionInput in = hooks.RunGasMdAssembleWithMetadata(kLit8Asm);
    ASSERT_EQ(in.constant_pool.size(), 1u) << "iter=" << iter;
    EXPECT_EQ(in.constant_pool[0].section_name, ".lit8") << "iter=" << iter;
    EXPECT_EQ(in.constant_pool[0].words, expected_words) << "iter=" << iter;
  }
}

TEST(GccHarnessTest, LoopNotesMaterializeRoundTripAndDriveLoopOptimizeHoisting) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ctx.BeginFunction("loop_notes_probe");

  auto make_loop_cfg = [](bool with_loop_notes) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kCse;
    cfg.rpo_blocks.resize(3);

    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/v:SI 72) (const_int 0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/v:SI 73) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/v:SI 74) (const_int 0))");
    if (with_loop_notes) {
      cfg.rpo_blocks[0].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
    }
    cfg.rpo_blocks[0].successors = {1};

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 75) (plus:SI (reg/v:SI 73) (const_int 100)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg/v:SI 74) (plus:SI (reg/v:SI 74) (reg:SI 75)))");
    if (with_loop_notes) {
      cfg.rpo_blocks[1].AddLoopNote(RtlLoopNoteKind::kLoopCont);
    }
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg/v:SI 72) (plus:SI (reg/v:SI 72) (const_int 1)))");
    if (with_loop_notes) {
      cfg.rpo_blocks[1].AddLoopNote(RtlLoopNoteKind::kLoopVtop);
    }
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (lt:SI (reg/v:SI 72) (const_int 8)) (label_ref L0) (pc)))");
    cfg.rpo_blocks[1].successors = {1, 2};

    cfg.rpo_blocks[2].id = 2;
    if (with_loop_notes) {
      cfg.rpo_blocks[2].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
    }
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg/v:SI 74))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  const RtlControlFlowGraph with_notes = make_loop_cfg(/*with_loop_notes=*/true);
  Rtx head = ctx.MaterializeFromCfg(with_notes);
  ASSERT_NE(head, nullptr);
  const RtlControlFlowGraph round_tripped = ctx.DematerializeToCfg(head, RtlPassKind::kCse);
  ASSERT_EQ(round_tripped.rpo_blocks.size(), 3u);
  EXPECT_EQ(round_tripped.rpo_blocks[0].LoopNotes(),
            (std::vector<RtlLoopNoteKind>{RtlLoopNoteKind::kLoopBeg}));
  EXPECT_EQ(round_tripped.rpo_blocks[1].LoopNotes(),
            (std::vector<RtlLoopNoteKind>{RtlLoopNoteKind::kLoopCont, RtlLoopNoteKind::kLoopVtop}));
  EXPECT_EQ(round_tripped.rpo_blocks[2].LoopNotes(),
            (std::vector<RtlLoopNoteKind>{RtlLoopNoteKind::kLoopEnd}));

  const auto scan_with_notes = hooks.ExecuteSubfunctionBoundary(
      SubfunctionId::kScanLoop, with_notes, {}, /*optimize_level=*/2, {"-O2", "-mips2"});
  bool hoisted_to_preheader = false;
  for (const std::string& pat : scan_with_notes.post_state.rpo_blocks[0].instructions) {
    if (absl::StrContains(pat, "(plus:SI (reg/v:SI 73) (const_int 100))")) {
      hoisted_to_preheader = true;
      break;
    }
  }
  EXPECT_TRUE(hoisted_to_preheader) << scan_with_notes.post_state.FormatSummary();

  // Without `NOTE_INSN_LOOP_*` markers, `loop.c` sees `max_loop_num == 0` and cannot hoist.
  const RtlControlFlowGraph without_notes = make_loop_cfg(/*with_loop_notes=*/false);
  const auto scan_without_notes = hooks.ExecuteSubfunctionBoundary(
      SubfunctionId::kScanLoop, without_notes, {}, /*optimize_level=*/2, {"-O2", "-mips2"});
  bool hoisted_without_notes = false;
  for (const std::string& pat : scan_without_notes.post_state.rpo_blocks[0].instructions) {
    if (absl::StrContains(pat, "(plus:SI (reg/v:SI 73) (const_int 100))")) {
      hoisted_without_notes = true;
      break;
    }
  }
  EXPECT_FALSE(hoisted_without_notes);
}

TEST(GccHarnessTest, InterBlockCallFusageSynthesisAndExplicitEmptyFusageFidelity) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ctx.BeginFunction("call_fusage_probe");

  // 1. Diamond CFG without explicit `call_fusage`: `$5` (`a1`) defined in `B0`, `$4` (`a0`)
  // defined on both arms `B1` and `B2`, reaching a `call_insn` in `B3`. Inter-block reaching
  // definitions must synthesize `(use (reg:SI 5 a1))` and `(use (reg:SI 4 a0))`.
  RtlControlFlowGraph diamond_cfg;
  diamond_cfg.pass = RtlPassKind::kRtl;
  diamond_cfg.rpo_blocks.resize(4);
  diamond_cfg.rpo_blocks[0].id = 0;
  diamond_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 5 a1) (const_int 7))");
  diamond_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (eq:SI (reg:SI 6 a2) (const_int 0)) (label_ref L0) (pc)))");
  diamond_cfg.rpo_blocks[0].successors = {2, 1};

  diamond_cfg.rpo_blocks[1].id = 1;
  diamond_cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 4 a0) (const_int 11))");
  diamond_cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L1))");
  diamond_cfg.rpo_blocks[1].successors = {3};

  diamond_cfg.rpo_blocks[2].id = 2;
  diamond_cfg.rpo_blocks[2].has_label = true;
  diamond_cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 4 a0) (const_int 22))");
  diamond_cfg.rpo_blocks[2].successors = {3};

  diamond_cfg.rpo_blocks[3].id = 3;
  diamond_cfg.rpo_blocks[3].has_label = true;
  diamond_cfg.rpo_blocks[3].AddPatternOnly(
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"two_arg_callee\"))) "
      "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
  diamond_cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 2 v0))");
  diamond_cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");

  Rtx diamond_head = ctx.MaterializeFromCfg(diamond_cfg);
  ASSERT_NE(diamond_head, nullptr);
  const RtlControlFlowGraph diamond_demat = ctx.DematerializeToCfg(diamond_head, RtlPassKind::kRtl);
  ASSERT_EQ(diamond_demat.rpo_blocks.size(), 4u);
  ASSERT_FALSE(diamond_demat.rpo_blocks[3].rtl_insns.empty());
  const RtlInsn& synth_call = diamond_demat.rpo_blocks[3].rtl_insns[0];
  EXPECT_TRUE(synth_call.has_explicit_call_fusage);
  ASSERT_EQ(synth_call.call_fusage.size(), 2u);
  EXPECT_EQ(synth_call.call_fusage[0].ToGccPrintRtlString(), "(use (reg:SI 5 a1))");
  EXPECT_EQ(synth_call.call_fusage[1].ToGccPrintRtlString(), "(use (reg:SI 4 a0))");

  // 2. Explicit empty `call_fusage` (`has_explicit_call_fusage = true`, `call_fusage = {}`) on a
  // 0-arg call preceded by a scratch `$4` write must NOT synthesize `(use (reg:SI 4 a0))`, so
  // `flow.c` marks the dead `$4` write with `REG_UNUSED` (and deletes it).
  RtlControlFlowGraph zero_arg_cfg;
  zero_arg_cfg.pass = RtlPassKind::kCse2;
  zero_arg_cfg.rpo_blocks.resize(1);
  zero_arg_cfg.rpo_blocks[0].id = 0;
  zero_arg_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 4 a0) (const_int 999))");
  RtlInsn zero_call;
  zero_call.canonical_pattern =
      "(parallel[ (call (mem:SI (symbol_ref:SI (\"zero_arg_callee\"))) (const_int 16)) "
      "(clobber (reg:SI 31 ra)) ] )";
  zero_call.has_explicit_call_fusage = true;
  zero_call.call_fusage.clear();
  zero_arg_cfg.rpo_blocks[0].AddInsn(std::move(zero_call));

  Rtx zero_head = ctx.MaterializeFromCfg(zero_arg_cfg);
  ASSERT_NE(zero_head, nullptr);
  const RtlControlFlowGraph zero_demat = ctx.DematerializeToCfg(zero_head, RtlPassKind::kCse2);
  ASSERT_EQ(zero_demat.rpo_blocks[0].rtl_insns.size(), 2u);
  EXPECT_TRUE(zero_demat.rpo_blocks[0].rtl_insns[1].has_explicit_call_fusage);
  EXPECT_TRUE(zero_demat.rpo_blocks[0].rtl_insns[1].call_fusage.empty());

  const auto flow_snap = hooks.ExecuteSubfunctionBoundary(
      SubfunctionId::kPropagateBlock, zero_arg_cfg, {}, /*optimize_level=*/2, {"-O2", "-mips2"});
  ASSERT_EQ(flow_snap.post_state.rpo_blocks.size(), 1u);
  // Because `zero_arg_callee` has empty `CALL_INSN_FUNCTION_USAGE`, `propagate_block` deletes the
  // dead `(set (reg:SI 4 a0) (const_int 999))` instruction completely!
  EXPECT_EQ(flow_snap.post_state.rpo_blocks[0].instructions.size(), 1u)
      << flow_snap.post_state.FormatSummary();
}

TEST(GccHarnessTest, RegPointerUserVarInStructAndUnchangingFlagsRoundTripLosslessly) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  const std::string c_src = R"(
struct Pair {
  int a;
  int b;
};
int LoadStructAndScale(struct Pair* p, const int* k_tbl, int idx) {
  int local_acc = p->a + p->b;
  return local_acc + k_tbl[idx];
}
)";
  const RtlControlFlowGraph initial_cfg =
      hooks.CompileCSourceToInitialRtlCfg(c_src, "LoadStructAndScale", {"-O2", "-mips2"});
  EXPECT_FALSE(initial_cfg.sideband.pointer_regnos.empty());

  Rtx head = ctx.MaterializeFromCfg(initial_cfg);
  ASSERT_NE(head, nullptr);
  const RtlControlFlowGraph demat_cfg = ctx.DematerializeToCfg(head, RtlPassKind::kRtl);
  EXPECT_EQ(demat_cfg.sideband.pointer_regnos, initial_cfg.sideband.pointer_regnos);

  bool saw_user_var_reg = false;
  bool saw_in_struct_mem = false;
  for (const auto& blk : demat_cfg.rpo_blocks) {
    for (const std::string& pat : blk.instructions) {
      if (absl::StrContains(pat, "(reg/v:")) saw_user_var_reg = true;
      if (absl::StrContains(pat, "(mem/s:")) saw_in_struct_mem = true;
    }
  }
  EXPECT_TRUE(saw_user_var_reg) << demat_cfg.FormatSummary();
  EXPECT_TRUE(saw_in_struct_mem) << demat_cfg.FormatSummary();

  const RtlCfgPassComparison cmp = demat_cfg.CompareAgainst(initial_cfg);
  EXPECT_TRUE(cmp.MatchesExactly()) << cmp.mismatch_detail;
}

TEST(GccHarnessTest, UnbundledAtomicCseMainThreadJumpsAndVerifyThreadJumpsRightInverse) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  // Build a 6-block CFG:
  //   B0: redundant `(73 + 4)` twice, sets `reg 72 = reg 5 (a1)`, branches on `reg 72 != 0` to
  //       `L0` (`B2`) or falls through to `B1`.
  //   B1: sets `reg 72 = reg 4 (a0)` and falls through to join block `B2` (`L0`).
  //   B2 (`L0`): branches on `(ne:SI (reg:SI 72) (const_int 0))` to `L1` (`B4`) or falls through
  //       to `B3`.
  //   B3: sets `v0 = reg 74` and jumps to exit `B5` (`L2`).
  //   B4 (`L1`): sets `v0 = reg 74 + reg 75` and falls through to exit `B5` (`L2`).
  //   B5 (`L2`): `(use (reg/i:SI 2 v0))`.
  // Per `toplev.c:2857-2871`, CSE1 runs `thread_jumps(..., 1)` *before* `cse_main(..., 0)` +
  // `delete_dead_from_cse` + `jump_optimize`; per `toplev.c:2915-2936`, CSE2 runs
  // `jump_optimize` -> `cse_main(..., 1)` -> conditional `jump_optimize` *before*
  // `thread_jumps(..., 0)`.
  RtlControlFlowGraph pre_cse_cfg;
  pre_cse_cfg.pass = RtlPassKind::kJump;
  pre_cse_cfg.rpo_blocks.resize(6);

  pre_cse_cfg.rpo_blocks[0].id = 0;
  pre_cse_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 4 a0))");
  pre_cse_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (plus:SI (reg:SI 73) (const_int 4)))");
  pre_cse_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 73) (const_int 4)))");
  pre_cse_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 5 a1))");
  pre_cse_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (ne:SI (reg:SI 72) (const_int 0)) (label_ref L0) (pc)))");
  pre_cse_cfg.rpo_blocks[0].successors = {2, 1};

  pre_cse_cfg.rpo_blocks[1].id = 1;
  pre_cse_cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
  pre_cse_cfg.rpo_blocks[1].successors = {2};

  pre_cse_cfg.rpo_blocks[2].id = 2;
  pre_cse_cfg.rpo_blocks[2].has_label = true;
  pre_cse_cfg.rpo_blocks[2].AddPatternOnly(
      "(set (pc) (if_then_else (ne:SI (reg:SI 72) (const_int 0)) (label_ref L1) (pc)))");
  pre_cse_cfg.rpo_blocks[2].successors = {4, 3};

  pre_cse_cfg.rpo_blocks[3].id = 3;
  pre_cse_cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 74))");
  pre_cse_cfg.rpo_blocks[3].AddPatternOnly("(set (pc) (label_ref L2))");
  pre_cse_cfg.rpo_blocks[3].successors = {5};

  pre_cse_cfg.rpo_blocks[4].id = 4;
  pre_cse_cfg.rpo_blocks[4].has_label = true;
  pre_cse_cfg.rpo_blocks[4].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 74) (reg:SI 75)))");
  pre_cse_cfg.rpo_blocks[4].successors = {5};

  pre_cse_cfg.rpo_blocks[5].id = 5;
  pre_cse_cfg.rpo_blocks[5].has_label = true;
  pre_cse_cfg.rpo_blocks[5].AddPatternOnly("(use (reg/i:SI 2 v0))");

  // 1. Atomic `kCseBasicBlockCse1` eliminates the duplicate `(plus:SI (reg:SI 73) (const_int 4))`
  // inside `B0`, WITHOUT running `thread_jumps` (`B0` still branches to `B2`!).
  const auto atomic_cse_snap = hooks.ExecuteSubfunctionBoundary(
      SubfunctionId::kCseBasicBlockCse1, pre_cse_cfg, {}, /*optimize_level=*/2, {"-O2", "-mips2"});
  EXPECT_EQ(atomic_cse_snap.post_state.rpo_blocks[0].successors, (std::vector<size_t>{2, 1}));
  size_t plus4_count = 0;
  for (const std::string& pat : atomic_cse_snap.post_state.rpo_blocks[0].instructions) {
    if (absl::StrContains(pat, "(plus:SI")) {
      ++plus4_count;
    }
  }
  EXPECT_EQ(plus4_count, 1u) << atomic_cse_snap.post_state.FormatSummary();

  // 2. CSE1 pipeline order (`toplev.c:2857-2871`): `kThreadJumpsCse1` BEFORE `kCseBasicBlockCse1`
  // -> `kJumpOptimizeCse1`!
  const auto cse1_thread_snap = hooks.ExecuteSubfunctionBoundary(
      SubfunctionId::kThreadJumpsCse1, pre_cse_cfg, {}, /*optimize_level=*/2, {"-O2", "-mips2"});
  ASSERT_FALSE(
      cse1_thread_snap.post_state.CompareAgainst(cse1_thread_snap.pre_state).MatchesExactly());
  EXPECT_EQ(cse1_thread_snap.post_state.rpo_blocks[0].successors, (std::vector<size_t>{3, 1}));

  const auto cse1_main_snap = hooks.ExecuteSubfunctionBoundary(
      SubfunctionId::kCseBasicBlockCse1, cse1_thread_snap.post_state, {}, 2, {"-O2", "-mips2"});
  const auto cse1_post_snap = hooks.ExecuteSubfunctionBoundary(
      SubfunctionId::kJumpOptimizeCse1, cse1_main_snap.post_state, {}, 2, {"-O2", "-mips2"});

  // 3. CSE2 pipeline order (`toplev.c:2915-2936`): `kJumpOptimizeCse2Pre` -> `kCseBasicBlockCse2`
  // -> `kJumpOptimizeCse2` BEFORE `kThreadJumpsCse2`!
  const auto cse2_pre_j =
      hooks.ExecuteSubfunctionBoundary(SubfunctionId::kJumpOptimizeCse2Pre, pre_cse_cfg, {},
                                       /*optimize_level=*/2, {"-O2", "-mips2"});
  const auto cse2_main = hooks.ExecuteSubfunctionBoundary(
      SubfunctionId::kCseBasicBlockCse2, cse2_pre_j.post_state, {}, 2, {"-O2", "-mips2"});
  const auto cse2_post_j = hooks.ExecuteSubfunctionBoundary(
      SubfunctionId::kJumpOptimizeCse2, cse2_main.post_state, {}, 2, {"-O2", "-mips2"});
  const auto cse2_thread_snap = hooks.ExecuteSubfunctionBoundary(
      SubfunctionId::kThreadJumpsCse2, cse2_post_j.post_state, {}, 2, {"-O2", "-mips2"});
  ASSERT_FALSE(
      cse2_thread_snap.post_state.CompareAgainst(cse2_thread_snap.pre_state).MatchesExactly());

  // 4. `VerifyThreadJumpsRightInverse`, `VerifyCse1StageRightInverse`, and
  // `VerifyCse2StageRightInverse` with `thread_jumps` active (positive + adversarial negative).
  class UnthreadingStageProvider final : public ToySubfunctionInverses {
   public:
    UnthreadingStageProvider(RtlControlFlowGraph cse1_pre_tj, RtlControlFlowGraph cse1_pre_cse,
                             RtlControlFlowGraph cse2_tj_out,
                             RtlControlFlowGraph expected_cse2_pre_tj,
                             RtlControlFlowGraph cse2_pre_cse)
        : cse1_pre_tj_(std::move(cse1_pre_tj)),
          cse1_pre_cse_(std::move(cse1_pre_cse)),
          cse2_tj_out_(std::move(cse2_tj_out)),
          expected_cse2_pre_tj_(std::move(expected_cse2_pre_tj)),
          cse2_pre_cse_(std::move(cse2_pre_cse)) {}
    RtlControlFlowGraph InvertThreadJumps(const RtlControlFlowGraph&,
                                          bool before_loop) const override {
      return before_loop ? cse1_pre_tj_ : cse2_tj_out_;
    }
    RtlControlFlowGraph InvertCseBasicBlock(const RtlControlFlowGraph& x) const override {
      if (x.pass == RtlPassKind::kCse) {
        return cse1_pre_cse_;
      }
      if (x.CompareAgainst(expected_cse2_pre_tj_).MatchesExactly()) {
        return cse2_pre_cse_;
      }
      RtlControlFlowGraph pass_thru = x;
      pass_thru.pass = RtlPassKind::kLoop;
      return pass_thru;
    }
    RtlControlFlowGraph InvertJump1Optimize(const RtlControlFlowGraph& x) const override {
      return x;
    }

   private:
    RtlControlFlowGraph cse1_pre_tj_;
    RtlControlFlowGraph cse1_pre_cse_;
    RtlControlFlowGraph cse2_tj_out_;
    RtlControlFlowGraph expected_cse2_pre_tj_;
    RtlControlFlowGraph cse2_pre_cse_;
  };

  hooks.ApplyCompilationProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}});
  UnthreadingStageProvider good_prov(cse1_thread_snap.pre_state, cse1_main_snap.pre_state,
                                     cse2_thread_snap.pre_state, cse2_thread_snap.pre_state,
                                     cse2_main.pre_state);
  RightInverseVerifier good_verifier(&ctx, &hooks, &good_prov);
  const RightInverseResult pos_tj_res = good_verifier.VerifyThreadJumpsRightInverse(
      cse1_thread_snap.post_state, /*before_loop=*/true);
  EXPECT_TRUE(pos_tj_res.matches) << pos_tj_res.diff_detail;

  const RightInverseResult pos_cse1_res =
      good_verifier.VerifyCse1StageRightInverse(cse1_post_snap.post_state);
  EXPECT_TRUE(pos_cse1_res.matches) << pos_cse1_res.diff_detail;

  const RightInverseResult pos_cse2_res =
      good_verifier.VerifyCse2StageRightInverse(cse2_thread_snap.post_state);
  EXPECT_TRUE(pos_cse2_res.matches) << pos_cse2_res.diff_detail;

  // Adversarial negative: an `InvertThreadJumps` that corrupts `rpo_blocks[3]` in CSE1/CSE2 must
  // fail `VerifyThreadJumpsRightInverse`, `VerifyCse1StageRightInverse`, and
  // `VerifyCse2StageRightInverse`.
  RtlControlFlowGraph bad_unthreaded = cse1_thread_snap.pre_state;
  bad_unthreaded.rpo_blocks[3].instructions[0] = "(set (reg/i:SI 2 v0) (const_int 12345))";
  bad_unthreaded.rpo_blocks[3].SyncRtlInsnsFromInstructions();
  RtlControlFlowGraph bad_cse2_unthreaded = cse2_thread_snap.pre_state;
  bad_cse2_unthreaded.rpo_blocks[3].instructions[0] = "(set (reg/i:SI 2 v0) (const_int 12345))";
  bad_cse2_unthreaded.rpo_blocks[3].SyncRtlInsnsFromInstructions();

  UnthreadingStageProvider bad_prov(bad_unthreaded, cse1_main_snap.pre_state, bad_cse2_unthreaded,
                                    cse2_thread_snap.pre_state, cse2_main.pre_state);
  RightInverseVerifier bad_verifier(&ctx, &hooks, &bad_prov);
  EXPECT_FALSE(
      bad_verifier.VerifyThreadJumpsRightInverse(cse1_thread_snap.post_state, /*before_loop=*/true)
          .matches);
  EXPECT_FALSE(bad_verifier.VerifyCse1StageRightInverse(cse1_post_snap.post_state).matches);
  EXPECT_FALSE(bad_verifier.VerifyCse2StageRightInverse(cse2_thread_snap.post_state).matches);
}

TEST(GccContextTest, ParseRtxPointerFlagBeforeBeginFunctionAndResetFunctionFalseHygiene) {
  // 1. `ParseRtx` on `(reg/f:SI ...)` BEFORE `BeginFunction` and with high pseudo regno must be
  // completely memory-safe.
  GccContext fresh_ctx;
  Rtx pre_begin_ptr = fresh_ctx.ParseRtx("(reg/f:SI 72)");
  ASSERT_NE(pre_begin_ptr, nullptr);
  EXPECT_EQ(pre_begin_ptr->code, kReg);
  EXPECT_EQ(pre_begin_ptr->fld[0].rtint, 72);

  fresh_ctx.BeginFunction("ptr_hygiene_test");
  Rtx high_pseudo_ptr = fresh_ctx.ParseRtx("(reg/f:SI 512)");
  ASSERT_NE(high_pseudo_ptr, nullptr);
  EXPECT_EQ(high_pseudo_ptr->code, kReg);
  EXPECT_EQ(high_pseudo_ptr->fld[0].rtint, 512);

  // 2. `MaterializeFromCfg(..., /*reset_function=*/false)` must clear stale `regno_pointer_flag`
  // entries from an earlier state in the same `BeginFunction` scope.
  RtlControlFlowGraph ptr_cfg;
  ptr_cfg.pass = RtlPassKind::kRtl;
  ptr_cfg.rpo_blocks.resize(1);
  ptr_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
  ptr_cfg.rpo_blocks[0].AddPatternOnly("(return)");
  ptr_cfg.sideband.pointer_regnos = {72};

  Rtx head1 = fresh_ctx.MaterializeFromCfg(ptr_cfg, /*reset_function=*/true);
  ASSERT_NE(head1, nullptr);
  RtlControlFlowGraph demat1 = fresh_ctx.DematerializeToCfg(head1, RtlPassKind::kRtl);
  EXPECT_EQ(demat1.sideband.pointer_regnos, (std::vector<int>{72}));

  RtlControlFlowGraph non_ptr_cfg = ptr_cfg;
  non_ptr_cfg.sideband.pointer_regnos.clear();
  non_ptr_cfg.rpo_blocks[0].instructions.insert(non_ptr_cfg.rpo_blocks[0].instructions.begin() + 1,
                                                "(set (reg/i:SI 2 v0) (mem:SI (reg:SI 72)))");
  non_ptr_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
  Rtx head2 = fresh_ctx.MaterializeFromCfg(non_ptr_cfg, /*reset_function=*/false);
  ASSERT_NE(head2, nullptr);
  RtlControlFlowGraph demat2 = fresh_ctx.DematerializeToCfg(head2, RtlPassKind::kRtl);
  EXPECT_TRUE(demat2.sideband.pointer_regnos.empty());
}

TEST(RightInverseVerifierTest,
     AdversarialNegativeRejectsDroppedLoopNotesCallFusageAndPointerRegnos) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  // Build a valid `SubfunctionId::kDoCrossJump` snapshot carrying:
  //   - `NOTE_INSN_LOOP_BEG` / `NOTE_INSN_LOOP_END`
  //   - `CALL_INSN` with explicit 1-arg `call_fusage` (`(use (reg:SI 4 a0))`)
  //   - `sideband.pointer_regnos = {72}`
  RtlControlFlowGraph base_cfg;
  base_cfg.pass = RtlPassKind::kSched2;
  base_cfg.sideband.pointer_regnos = {72};
  base_cfg.rpo_blocks.resize(1);
  base_cfg.rpo_blocks[0].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
  RtlInsn call_insn;
  call_insn.canonical_pattern =
      "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee_one_arg\"))) (const_int 16)) "
      "(clobber (reg:SI 31 ra)) ] )";
  call_insn.has_explicit_call_fusage = true;
  call_insn.call_fusage = {RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4))};
  base_cfg.rpo_blocks[0].AddInsn(std::move(call_insn));
  base_cfg.rpo_blocks[0].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
  base_cfg.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

  const SubfunctionBoundarySnapshot snap = hooks.ExecuteSubfunctionBoundary(
      SubfunctionId::kDoCrossJump, base_cfg, {}, /*optimize_level=*/2, {"-O2", "-mips2"});

  RightInverseVerifier ok_verifier(&ctx, &hooks);
  const RightInverseResult ok_res = ok_verifier.VerifySubfunctionBoundaryRightInverse(snap);
  ASSERT_TRUE(ok_res.matches) << ok_res.diff_detail;

  // (a) Dropping `NOTE_INSN_LOOP_*` must fail `RightInverseVerifier` (`.matches == false`).
  class DropLoopNotesProvider final : public ToySubfunctionInverses {
   public:
    RtlControlFlowGraph InvertDoCrossJump(const RtlControlFlowGraph& x) const override {
      RtlControlFlowGraph bad = x;
      auto& insns = bad.rpo_blocks[0].instructions;
      insns.erase(
          std::remove_if(insns.begin(), insns.end(),
                         [](const std::string& p) { return ParseRtlLoopNoteKind(p).has_value(); }),
          insns.end());
      bad.rpo_blocks[0].SyncRtlInsnsFromInstructions();
      return bad;
    }
  };
  DropLoopNotesProvider drop_loop_prov;
  RightInverseVerifier drop_loop_verifier(&ctx, &hooks, &drop_loop_prov);
  EXPECT_FALSE(drop_loop_verifier.VerifySubfunctionBoundaryRightInverse(snap).matches);

  // (b1) Dropping `has_explicit_call_fusage = false` must fail `RightInverseVerifier` even if
  // `MaterializeFromCfg` would have synthesized a fallback.
  class DropExplicitFusageFlagProvider final : public ToySubfunctionInverses {
   public:
    RtlControlFlowGraph InvertDoCrossJump(const RtlControlFlowGraph& x) const override {
      RtlControlFlowGraph bad = x;
      for (auto& rinsn : bad.rpo_blocks[0].rtl_insns) {
        rinsn.has_explicit_call_fusage = false;
        rinsn.call_fusage.clear();
      }
      return bad;
    }
  };
  DropExplicitFusageFlagProvider drop_fusage_flag_prov;
  RightInverseVerifier drop_fusage_flag_verifier(&ctx, &hooks, &drop_fusage_flag_prov);
  EXPECT_FALSE(drop_fusage_flag_verifier.VerifySubfunctionBoundaryRightInverse(snap).matches);

  // (b2) Corrupting `call_fusage` (clearing `(use (reg:SI 4 a0))` while keeping
  // `has_explicit_call_fusage = true`) must fail `RightInverseVerifier` via `CompareAgainst`.
  class CorruptCallFusageArgsProvider final : public ToySubfunctionInverses {
   public:
    RtlControlFlowGraph InvertDoCrossJump(const RtlControlFlowGraph& x) const override {
      RtlControlFlowGraph bad = x;
      for (auto& rinsn : bad.rpo_blocks[0].rtl_insns) {
        if (rinsn.has_explicit_call_fusage) {
          rinsn.call_fusage.clear();
        }
      }
      return bad;
    }
  };
  CorruptCallFusageArgsProvider corrupt_fusage_prov;
  RightInverseVerifier corrupt_fusage_verifier(&ctx, &hooks, &corrupt_fusage_prov);
  const RightInverseResult corrupt_fusage_res =
      corrupt_fusage_verifier.VerifySubfunctionBoundaryRightInverse(snap);
  EXPECT_FALSE(corrupt_fusage_res.matches);
  EXPECT_FALSE(corrupt_fusage_res.cfg_comparison.call_fusage_match);

  // (c) Dropping or corrupting `sideband.pointer_regnos` must fail `RightInverseVerifier`.
  class DropPointerRegnosProvider final : public ToySubfunctionInverses {
   public:
    RtlControlFlowGraph InvertDoCrossJump(const RtlControlFlowGraph& x) const override {
      RtlControlFlowGraph bad = x;
      bad.sideband.pointer_regnos.clear();
      return bad;
    }
  };
  DropPointerRegnosProvider drop_ptr_prov;
  RightInverseVerifier drop_ptr_verifier(&ctx, &hooks, &drop_ptr_prov);
  const RightInverseResult drop_ptr_res =
      drop_ptr_verifier.VerifySubfunctionBoundaryRightInverse(snap);
  EXPECT_FALSE(drop_ptr_res.matches);
  EXPECT_FALSE(drop_ptr_res.cfg_comparison.pointer_regnos_match);
}

TEST(RightInverseVerifierTest, AdversarialNegativePostCseJumpAndCseJumpsAlteredVerification) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  // 1. `InvertJumpOptimizePostCse` must be invoked without any `snap.pre_state` oracle access and
  // its candidate pre-image must NEVER be silently discarded on `kJumpOptimizeCse1` (`-O1`) or
  // `kJumpOptimizeCse2` (`-O2`), even when `cse_jumps_altered == false`.
  const FunctionCompilationTrace trace_o1 = hooks.TraceForwardCompilation(
      "int add_two(int a, int b) { return a + b; }\n", "add_two", {"-O1"}, "post_cse_jump_neg_o1");
  const FunctionCompilationTrace trace_o2 = hooks.TraceForwardCompilation(
      "int add_two(int a, int b) { return a + b; }\n", "add_two", {"-O2"}, "post_cse_jump_neg_o2");

  const SubfunctionBoundarySnapshot* cse1_j_o1_ptr = nullptr;
  for (const auto& s : trace_o1.subfunction_snapshots) {
    if (s.subfunction_id == SubfunctionId::kJumpOptimizeCse1) {
      cse1_j_o1_ptr = &s;
      break;
    }
  }
  const SubfunctionBoundarySnapshot* cse2_j_o2_ptr = nullptr;
  for (const auto& s : trace_o2.subfunction_snapshots) {
    if (s.subfunction_id == SubfunctionId::kJumpOptimizeCse2) {
      cse2_j_o2_ptr = &s;
      break;
    }
  }
  ASSERT_NE(cse1_j_o1_ptr, nullptr);
  ASSERT_NE(cse2_j_o2_ptr, nullptr);
  ASSERT_FALSE(cse1_j_o1_ptr->pre_state.sideband.cse_jumps_altered);
  ASSERT_FALSE(cse1_j_o1_ptr->post_state.sideband.cse_jumps_altered);
  ASSERT_FALSE(cse2_j_o2_ptr->pre_state.sideband.cse_jumps_altered);
  ASSERT_FALSE(cse2_j_o2_ptr->post_state.sideband.cse_jumps_altered);

  // Strip `pre_state` completely to prove `VerifySubfunctionBoundaryRightInverse` is oracle-free.
  SubfunctionBoundarySnapshot oracle_free_cse1_j = *cse1_j_o1_ptr;
  oracle_free_cse1_j.pre_state = {};
  SubfunctionBoundarySnapshot oracle_free_cse2_j = *cse2_j_o2_ptr;
  oracle_free_cse2_j.pre_state = {};

  RightInverseVerifier ok_verifier(&ctx, &hooks);
  EXPECT_TRUE(ok_verifier.VerifySubfunctionBoundaryRightInverse(oracle_free_cse1_j).matches);
  EXPECT_TRUE(ok_verifier.VerifySubfunctionBoundaryRightInverse(oracle_free_cse2_j).matches);

  class CorruptedJumpOptimizePostCseProvider final : public ToySubfunctionInverses {
   public:
    RtlControlFlowGraph InvertJumpOptimizePostCse(const RtlControlFlowGraph& x,
                                                  bool /*after_loop*/) const override {
      RtlControlFlowGraph bad = x;
      if (!bad.rpo_blocks.empty() && !bad.rpo_blocks[0].instructions.empty()) {
        bad.rpo_blocks[0].instructions[0] = "(set (reg:SI 72) (const_int 99999))";
        bad.rpo_blocks[0].SyncRtlInsnsFromInstructions();
      }
      bad.sideband.cse_jumps_altered = false;
      return bad;
    }
  };
  CorruptedJumpOptimizePostCseProvider bad_post_cse_jump_prov;
  RightInverseVerifier bad_post_cse_jump_verifier(&ctx, &hooks, &bad_post_cse_jump_prov);
  EXPECT_FALSE(
      bad_post_cse_jump_verifier.VerifySubfunctionBoundaryRightInverse(oracle_free_cse1_j).matches);
  EXPECT_FALSE(
      bad_post_cse_jump_verifier.VerifySubfunctionBoundaryRightInverse(oracle_free_cse2_j).matches);

  hooks.ApplyCompilationProfile({.optimize_level = 1, .c_flags = {"-O1"}});
  EXPECT_TRUE(ok_verifier.VerifyCse1StageRightInverse(trace_o1.pass_snapshots.at(RtlPassKind::kCse))
                  .matches);
  EXPECT_FALSE(bad_post_cse_jump_verifier
                   .VerifyCse1StageRightInverse(trace_o1.pass_snapshots.at(RtlPassKind::kCse))
                   .matches);

  hooks.ApplyCompilationProfile({.optimize_level = 2, .c_flags = {"-O2"}});
  EXPECT_TRUE(
      ok_verifier.VerifyCse2StageRightInverse(trace_o2.pass_snapshots.at(RtlPassKind::kCse2))
          .matches);
  EXPECT_FALSE(bad_post_cse_jump_verifier
                   .VerifyCse2StageRightInverse(trace_o2.pass_snapshots.at(RtlPassKind::kCse2))
                   .matches);

  // 2. `kCseBasicBlockCse1`, `kCseBasicBlockCse2`, and `VerifyCseBasicBlockRightInverse` must
  // reject any candidate pre-image whose forward replay mismatches `sideband.cse_jumps_altered`.
  RtlControlFlowGraph pre_fold_branch_cfg;
  pre_fold_branch_cfg.pass = RtlPassKind::kJump;
  pre_fold_branch_cfg.rpo_blocks.resize(4);
  pre_fold_branch_cfg.rpo_blocks[0].id = 0;
  pre_fold_branch_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (const_int 0))");
  pre_fold_branch_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (eq:SI (reg:SI 72) (const_int 0)) (label_ref L0) (pc)))");
  pre_fold_branch_cfg.rpo_blocks[0].successors = {2, 1};

  pre_fold_branch_cfg.rpo_blocks[1].id = 1;
  pre_fold_branch_cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 10))");
  pre_fold_branch_cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L1))");
  pre_fold_branch_cfg.rpo_blocks[1].successors = {3};

  pre_fold_branch_cfg.rpo_blocks[2].id = 2;
  pre_fold_branch_cfg.rpo_blocks[2].has_label = true;
  pre_fold_branch_cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 20))");
  pre_fold_branch_cfg.rpo_blocks[2].successors = {3};

  pre_fold_branch_cfg.rpo_blocks[3].id = 3;
  pre_fold_branch_cfg.rpo_blocks[3].has_label = true;
  pre_fold_branch_cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");

  const SubfunctionBoundarySnapshot cse1_altered_snap = hooks.ExecuteSubfunctionBoundary(
      SubfunctionId::kCseBasicBlockCse1, pre_fold_branch_cfg, {}, 2, {"-O2", "-mips2"});
  RtlControlFlowGraph pre_fold_cse2_cfg = pre_fold_branch_cfg;
  pre_fold_cse2_cfg.pass = RtlPassKind::kLoop;
  const SubfunctionBoundarySnapshot cse2_altered_snap = hooks.ExecuteSubfunctionBoundary(
      SubfunctionId::kCseBasicBlockCse2, pre_fold_cse2_cfg, {}, 2, {"-O2", "-mips2"});
  ASSERT_TRUE(cse1_altered_snap.post_state.sideband.cse_jumps_altered);
  ASSERT_TRUE(cse2_altered_snap.post_state.sideband.cse_jumps_altered);

  // A broken `InvertCseBasicBlock` that leaves the branch already folded reproduces the post-CSE
  // instructions structurally, but produces `replayed.post_state.sideband.cse_jumps_altered ==
  // false != true` and must be rejected.
  class IdentityCseBasicBlockProvider final : public ToySubfunctionInverses {
   public:
    RtlControlFlowGraph InvertCseBasicBlock(const RtlControlFlowGraph& x) const override {
      RtlControlFlowGraph out = x;
      out.sideband.cse_jumps_altered = false;
      return out;
    }
  };
  IdentityCseBasicBlockProvider id_cse_prov;
  RightInverseVerifier id_cse_verifier(&ctx, &hooks, &id_cse_prov);

  const RightInverseResult bad_cse1_res =
      id_cse_verifier.VerifySubfunctionBoundaryRightInverse(cse1_altered_snap);
  EXPECT_FALSE(bad_cse1_res.matches);
  EXPECT_TRUE(absl::StrContains(bad_cse1_res.diff_detail, "sideband.cse_jumps_altered"))
      << bad_cse1_res.diff_detail;

  const RightInverseResult bad_cse2_res =
      id_cse_verifier.VerifySubfunctionBoundaryRightInverse(cse2_altered_snap);
  EXPECT_FALSE(bad_cse2_res.matches);
  EXPECT_TRUE(absl::StrContains(bad_cse2_res.diff_detail, "sideband.cse_jumps_altered"))
      << bad_cse2_res.diff_detail;

  const RightInverseResult bad_cse_bb_res =
      id_cse_verifier.VerifyCseBasicBlockRightInverse(cse2_altered_snap.post_state);
  EXPECT_FALSE(bad_cse_bb_res.matches);
  EXPECT_TRUE(absl::StrContains(bad_cse_bb_res.diff_detail, "sideband.cse_jumps_altered"))
      << bad_cse_bb_res.diff_detail;

  // Conversely, an inverse that unfolds the constant-folded branch reproduces both the post-CSE
  // CFG and `sideband.cse_jumps_altered == true`.
  class UnfoldBranchCseProvider final : public ToySubfunctionInverses {
   public:
    UnfoldBranchCseProvider(RtlControlFlowGraph pre_cse1, RtlControlFlowGraph pre_cse2)
        : pre_cse1_(std::move(pre_cse1)), pre_cse2_(std::move(pre_cse2)) {}
    RtlControlFlowGraph InvertCseBasicBlock(const RtlControlFlowGraph& x) const override {
      return x.pass == RtlPassKind::kCse ? pre_cse1_ : pre_cse2_;
    }

   private:
    RtlControlFlowGraph pre_cse1_;
    RtlControlFlowGraph pre_cse2_;
  };
  UnfoldBranchCseProvider unfold_prov(pre_fold_branch_cfg, pre_fold_cse2_cfg);
  RightInverseVerifier unfold_verifier(&ctx, &hooks, &unfold_prov);
  EXPECT_TRUE(unfold_verifier.VerifySubfunctionBoundaryRightInverse(cse1_altered_snap).matches);
  EXPECT_TRUE(unfold_verifier.VerifySubfunctionBoundaryRightInverse(cse2_altered_snap).matches);
}

TEST(GccHarnessTest, PreservesRegnoPointerFlagFidelityAcrossLocalAllocHooksAndVerifiers) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  // Pseudo 72 is declared in `pointer_regnos` without a pointer-inducing `PLUS`/`MEM`
  // expression (unguarded `restore_reg_data` + `reg_scan` would clear `regno_pointer_flag[72]`).
  // Pseudo 73 is a non-pointer integer holding `sp + 16` (unguarded `reg_scan` would set
  // `regno_pointer_flag[73] = 1`).
  RtlControlFlowGraph pre_cfg;
  pre_cfg.pass = RtlPassKind::kSched;
  pre_cfg.rpo_blocks.resize(1);
  pre_cfg.rpo_blocks[0].id = 0;
  pre_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
  pre_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 29 sp) (const_int 16)))");
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 73))) "
      "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 73) (nil)))");
  pre_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  pre_cfg.sideband.pointer_regnos = {72};

  // 1. `RunUpdateEquivRegs` preserves `pointer_regnos == {72}`.
  hooks.ApplyCompilationProfile({.optimize_level = 2, .c_flags = {"-O2"}});
  ctx.MaterializeFromCfg(pre_cfg);
  hooks.RunUpdateEquivRegs();
  const RtlControlFlowGraph after_equiv =
      ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kLreg);
  EXPECT_EQ(after_equiv.sideband.pointer_regnos, std::vector<int>({72}));

  // 2. `ExecuteSubfunctionBoundary(kBlockAlloc)` preserves `pointer_regnos == {72}` at `-O2` &
  // `-O0`.
  const SubfunctionBoundarySnapshot ba_o2 =
      hooks.ExecuteSubfunctionBoundary(SubfunctionId::kBlockAlloc, after_equiv, {}, 2, {"-O2"});
  EXPECT_EQ(ba_o2.post_state.sideband.pointer_regnos, std::vector<int>({72}));

  const SubfunctionBoundarySnapshot ba_o0 =
      hooks.ExecuteSubfunctionBoundary(SubfunctionId::kBlockAlloc, pre_cfg, {}, 0, {"-O0"});
  EXPECT_EQ(ba_o0.post_state.sideband.pointer_regnos, std::vector<int>({72}));

  // 3. `RunLocalAlloc` preserves `pointer_regnos == {72}`.
  hooks.ApplyCompilationProfile({.optimize_level = 2, .c_flags = {"-O2"}});
  ctx.MaterializeFromCfg(pre_cfg);
  hooks.RunLocalAlloc();
  const RtlControlFlowGraph after_lreg = ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kLreg);
  EXPECT_EQ(after_lreg.sideband.pointer_regnos, std::vector<int>({72}));

  // 4. `RightInverseVerifier` catches corrupted `pointer_regnos` without post-pass masking.
  class CorruptedPointerFlagProvider final : public ToySubfunctionInverses {
   public:
    CorruptedPointerFlagProvider(RtlControlFlowGraph pre, RtlControlFlowGraph mid)
        : pre_(std::move(pre)), mid_(std::move(mid)) {}
    RtlControlFlowGraph InvertUpdateEquivRegs(const RtlControlFlowGraph&,
                                              const CompilationProfile&) const override {
      RtlControlFlowGraph bad = pre_;
      bad.sideband.pointer_regnos = {73};
      return bad;
    }
    RtlControlFlowGraph InvertBlockAlloc(const RtlControlFlowGraph&,
                                         const CompilationProfile&) const override {
      RtlControlFlowGraph bad = mid_;
      bad.sideband.pointer_regnos = {73};
      return bad;
    }

   private:
    RtlControlFlowGraph pre_;
    RtlControlFlowGraph mid_;
  };
  CorruptedPointerFlagProvider bad_prov(pre_cfg, after_equiv);
  RightInverseVerifier bad_verifier(&ctx, &hooks, &bad_prov);
  hooks.ApplyCompilationProfile({.optimize_level = 2, .c_flags = {"-O2"}});
  EXPECT_FALSE(bad_verifier.VerifyUpdateEquivRegsRightInverse(after_equiv).matches);
  EXPECT_FALSE(bad_verifier.VerifyBlockAllocRightInverse(ba_o2.post_state).matches);
  EXPECT_FALSE(bad_verifier.VerifyLocalAllocStageRightInverse(after_lreg).matches);
}

TEST(GccHarnessTest, Sched1HooksAndVerifiersHonorFlagsAndPreservePointerRegnos) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  // Two independent memory loads followed by a sum: `schedule_insns` at `-O2`
  // reorders instructions to cover load latency, whereas `-O1` and
  // `-O2 -fno-schedule-insns` must skip `schedule_insns` (`toplev.c:3028`).
  // Also sets `pointer_regnos = {72}` while pseudo 74 holds `sp + 16` to verify
  // `RunScheduleInsns` and `ExecuteSubfunctionBoundary(kScheduleBlockSched1)`
  // never clobber or hallucinate `regno_pointer_flag`.
  RtlControlFlowGraph combine_cfg;
  combine_cfg.pass = RtlPassKind::kCombine;
  combine_cfg.rpo_blocks.resize(1);
  combine_cfg.rpo_blocks[0].id = 0;
  combine_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 74) (plus:SI (reg:SI 29 sp) (const_int 16)))");
  combine_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (mem:SI (reg:SI 4 a0)))");
  combine_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))");
  combine_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 73) (reg:SI 74))) "
      "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 74) (nil)))");
  combine_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  combine_cfg.sideband.pointer_regnos = {72};
  combine_cfg.sideband.basic_block_live_at_start[0] = {4, 29};
  combine_cfg.sideband.reg_live_length[72] = 2;
  combine_cfg.sideband.reg_live_length[73] = -1;
  combine_cfg.sideband.reg_live_length[74] = 4;

  // 1. At `-O2`, `RunScheduleInsns` hoists `(set 72 (mem a0))` ahead of
  // `(set 74 (plus sp 16))` (stretching `reg_live_length[72]` from 2 to 3 and
  // shrinking `reg_live_length[74]` from 4 to 3) while preserving
  // `pointer_regnos == {72}` and keeping negative `reg_live_length[73] == -1`
  // untouched (`sched.c:4946`).
  hooks.ApplyCompilationProfile({.optimize_level = 2, .c_flags = {"-O2"}});
  ctx.MaterializeFromCfg(combine_cfg);
  hooks.RunScheduleInsns();
  const RtlControlFlowGraph sched_o2 = ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kSched);
  EXPECT_EQ(sched_o2.sideband.pointer_regnos, std::vector<int>({72}));
  ASSERT_TRUE(sched_o2.sideband.reg_live_length.contains(72));
  EXPECT_EQ(sched_o2.sideband.reg_live_length.at(72), 3);
  ASSERT_TRUE(sched_o2.sideband.reg_live_length.contains(74));
  EXPECT_EQ(sched_o2.sideband.reg_live_length.at(74), 3);
  ASSERT_TRUE(sched_o2.sideband.reg_live_length.contains(73));
  EXPECT_EQ(sched_o2.sideband.reg_live_length.at(73), -1);
  EXPECT_FALSE(sched_o2.CompareAgainst(combine_cfg).MatchesExactly());

  const SubfunctionBoundarySnapshot boundary_o2 = hooks.ExecuteSubfunctionBoundary(
      SubfunctionId::kScheduleBlockSched1, combine_cfg, {}, 2, {"-O2"});
  EXPECT_EQ(boundary_o2.post_state.sideband.pointer_regnos, std::vector<int>({72}));
  ASSERT_TRUE(boundary_o2.post_state.sideband.reg_live_length.contains(72));
  EXPECT_EQ(boundary_o2.post_state.sideband.reg_live_length.at(72), 3);
  ASSERT_TRUE(boundary_o2.post_state.sideband.reg_live_length.contains(74));
  EXPECT_EQ(boundary_o2.post_state.sideband.reg_live_length.at(74), 3);
  ASSERT_TRUE(boundary_o2.post_state.sideband.reg_live_length.contains(73));
  EXPECT_EQ(boundary_o2.post_state.sideband.reg_live_length.at(73), -1);
  EXPECT_TRUE(boundary_o2.post_state.CompareAgainst(sched_o2).MatchesExactly());

  // 2. At `-O1` and `-O2 -fno-schedule-insns`, `VerifySched1StageRightInverse`
  // must NOT invoke `RunScheduleInsns()` (`toplev.c:3028`), so an unscheduled
  // `.07.sched` snapshot matches an identity `Combine` pre-image.
  class PassthroughSchedProvider final : public SubfunctionInverseProvider {
   public:
    RtlControlFlowGraph InvertScheduleBlock(const RtlControlFlowGraph& x,
                                            const CompilationProfile&) const override {
      RtlControlFlowGraph y = x;
      y.pass = RtlPassKind::kCombine;
      return y;
    }
  };
  PassthroughSchedProvider passthrough_prov;
  RightInverseVerifier verifier(&ctx, &hooks, &passthrough_prov);

  RtlControlFlowGraph unscheduled_sched = combine_cfg;
  unscheduled_sched.pass = RtlPassKind::kSched;

  hooks.ApplyCompilationProfile({.optimize_level = 1, .c_flags = {"-O1"}});
  EXPECT_TRUE(verifier.VerifySched1StageRightInverse(unscheduled_sched).matches);

  hooks.ApplyCompilationProfile({.optimize_level = 2, .c_flags = {"-O2", "-fno-schedule-insns"}});
  EXPECT_TRUE(verifier.VerifySched1StageRightInverse(unscheduled_sched).matches);

  hooks.ApplyCompilationProfile({.optimize_level = 0, .c_flags = {"-O0"}});
  EXPECT_TRUE(verifier.VerifySched1StageRightInverse(unscheduled_sched).matches);

  // At `-O2` (where `flag_schedule_insns != 0`), an unscheduled identity inverse
  // does NOT match `unscheduled_sched` because `RunScheduleInsns()` reorders it.
  hooks.ApplyCompilationProfile({.optimize_level = 2, .c_flags = {"-O2"}});
  EXPECT_FALSE(verifier.VerifySched1StageRightInverse(unscheduled_sched).matches);
}

TEST(GccHarnessTest, MaterializeFromCfgReallocatesRegNSetsAcrossGrowingFunctions) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile({.optimize_level = 1, .c_flags = {"-O1"}});

  // 1. Run `flow_analysis` on a small function (`max_regno = 74`), which allocates `reg_n_sets`
  //    inside GCC's `rtl_obstack`.
  ctx.BeginFunction("small_fn");
  RtlControlFlowGraph small_cfg;
  small_cfg.pass = RtlPassKind::kLreg;
  small_cfg.sideband.max_regno = 74;
  RtlBasicBlock small_bb;
  small_bb.id = 0;
  small_bb.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
  small_bb.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))");
  small_bb.AddPatternOnly("(use (reg/i:SI 2 v0))");
  small_cfg.rpo_blocks = {small_bb};
  Rtx small_head = ctx.MaterializeFromCfg(small_cfg);
  ASSERT_NE(small_head, nullptr);
  hooks.RunFlowAnalysis(small_head, 74);

  // 2. Begin a new function with many pseudos (`max_regno = 160`) and populated `reg_n_sets`.
  //    `BeginFunction` must clear `reg_n_sets` and `MaterializeFromCfg` must allocate a fresh
  //    buffer rather than writing out-of-bounds into the reset `rtl_obstack`.
  ctx.BeginFunction("large_fn");
  RtlControlFlowGraph large_cfg;
  large_cfg.pass = RtlPassKind::kLreg;
  large_cfg.sideband.max_regno = 160;
  RtlBasicBlock large_bb;
  large_bb.id = 0;
  large_bb.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
  large_cfg.sideband.reg_n_sets[72] = 1;
  for (int r = 73; r < 160; ++r) {
    large_bb.AddPatternOnly(
        "(set (reg:SI " + std::to_string(r) + ") (plus:SI (reg:SI " + std::to_string(r - 1) +
        ") (const_int 1))) (expr_list:REG_DEAD (reg:SI " + std::to_string(r - 1) + ") (nil))");
    large_cfg.sideband.reg_n_sets[r] = 1;
  }
  large_bb.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (reg:SI 159)) (expr_list:REG_DEAD (reg:SI 159) (nil))");
  large_bb.AddPatternOnly("(use (reg/i:SI 2 v0))");
  large_cfg.rpo_blocks = {large_bb};

  Rtx large_head = ctx.MaterializeFromCfg(large_cfg);
  ASSERT_NE(large_head, nullptr);
  const RtlControlFlowGraph round_tripped = ctx.DematerializeToCfg(large_head, RtlPassKind::kLreg);
  EXPECT_TRUE(round_tripped.CompareAgainst(large_cfg).MatchesExactly())
      << round_tripped.CompareAgainst(large_cfg).mismatch_detail;
}

TEST(GccHarnessTest, BlockAllocResetsRegclassPrefclassAcrossO1Invocations) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile({.optimize_level = 1, .c_flags = {"-O1"}});

  // 1. Run `RunLocalAlloc` on a small `-O1` function (`max_regno = 74`), which
  //    allocates `regclass.c`'s static `prefclass` array on `rtl_obstack`
  //    (`regclass.c:918`).
  ctx.BeginFunction("small_lreg_fn");
  RtlControlFlowGraph small_cfg;
  small_cfg.pass = RtlPassKind::kLreg;
  small_cfg.sideband.max_regno = 74;
  RtlBasicBlock small_bb;
  small_bb.id = 0;
  small_bb.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
  small_bb.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))");
  small_bb.AddPatternOnly("(use (reg/i:SI 2 v0))");
  small_cfg.rpo_blocks = {small_bb};
  Rtx small_head = ctx.MaterializeFromCfg(small_cfg);
  ASSERT_NE(small_head, nullptr);
  hooks.RunLocalAlloc(small_head);

  // 2. Build a larger `-O1` function (`max_regno = 140`) with chained local
  //    pseudos and run `ExecuteSubfunctionBoundary(kBlockAlloc)` twice back-to-back.
  //    Without `regclass_init()` resetting `prefclass = 0` (`toplev.c:2957`,
  //    `regclass.c:620-623`), `record_reg_classes` (`regclass.c:1299`) reads
  //    freed/reused `rtl_obstack` bytes through the dangling `prefclass` on
  //    `pass == 0` under `-O1` (`flag_expensive_optimizations == 0`), causing
  //    corrupted preferred classes and divergent `reg_renumber` between call 1
  //    and call 2.
  RtlControlFlowGraph large_cfg;
  large_cfg.pass = RtlPassKind::kLreg;
  large_cfg.sideband.max_regno = 140;
  RtlBasicBlock large_bb;
  large_bb.id = 0;
  large_bb.AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
  for (int r = 73; r < 140; ++r) {
    large_bb.AddPatternOnly(
        "(set (reg:SI " + std::to_string(r) + ") (plus:SI (reg:SI " + std::to_string(r - 1) +
        ") (const_int 1))) (expr_list:REG_DEAD (reg:SI " + std::to_string(r - 1) + ") (nil))");
  }
  large_bb.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (reg:SI 139)) (expr_list:REG_DEAD (reg:SI 139) (nil))");
  large_bb.AddPatternOnly("(use (reg/i:SI 2 v0))");
  large_cfg.rpo_blocks = {large_bb};

  const SubfunctionBoundarySnapshot ba1 = hooks.ExecuteSubfunctionBoundary(
      SubfunctionId::kBlockAlloc, large_cfg, {}, /*optimize_level=*/1, {"-O1"});
  const SubfunctionBoundarySnapshot ba2 = hooks.ExecuteSubfunctionBoundary(
      SubfunctionId::kBlockAlloc, large_cfg, {}, /*optimize_level=*/1, {"-O1"});

  EXPECT_TRUE(ba1.post_state.CompareAgainst(ba2.post_state).MatchesExactly())
      << ba1.post_state.CompareAgainst(ba2.post_state).mismatch_detail;
  EXPECT_EQ(ba1.post_state.sideband.reg_renumber, ba2.post_state.sideband.reg_renumber);
  ASSERT_FALSE(ba1.post_state.sideband.reg_renumber.empty());
  // Every chained pseudo `r72..r139` should be combined into a single GPR
  // quantity and allocated to a valid GPR (`< 32`), never misclassified into
  // `ST_REGS` or spilled.
  for (int r = 72; r < 140; ++r) {
    auto it = ba1.post_state.sideband.reg_renumber.find(r);
    ASSERT_NE(it, ba1.post_state.sideband.reg_renumber.end()) << "r" << r << " was not allocated";
    EXPECT_GE(it->second, 0) << "r" << r;
    EXPECT_LT(it->second, 32) << "r" << r;
  }
}

TEST(GccHarnessTest, RunScheduleInsnsPostReloadWithoutPrologueNotesAvoidsStalePrologueSegfault) {
  // Regression test for `function.c:5454-5455, 5617-5663`: after compiling a
  // function with a prologue/epilogue (which populates `function.c`'s static
  // `prologue`/`epilogue` UID arrays), running `RunScheduleInsns` post-reload
  // on a freshly materialized CFG without `NOTE_INSN_PROLOGUE_END` /
  // `NOTE_INSN_EPILOGUE_BEG` notes must not segfault when UIDs overlap.
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  const auto trace = hooks.TraceForwardCompilation(
      R"(
extern int ext_fn(int x);
int caller_with_prologue(int a, int b) {
  int r = ext_fn(a + 1);
  return r + b;
}
)",
      "caller_with_prologue", {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}, "stale_prologue_seed");
  ASSERT_FALSE(trace.stage0_input.machine_words.empty());

  // Materialize a post-reload CFG with enough insns to overlap `prologue` UIDs
  // and no `NOTE_INSN_PROLOGUE_END` / `NOTE_INSN_EPILOGUE_BEG` notes.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  RtlBasicBlock bb;
  bb.id = 0;
  for (int i = 0; i < 40; ++i) {
    bb.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 1)))");
  }
  bb.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 4 a0)))");
  bb.AddPatternOnly("(use (reg/i:SI 2 v0))");
  cfg.rpo_blocks = {bb};

  hooks.ApplyCompilationProfile({.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}});
  Rtx head = ctx.MaterializeFromCfg(cfg);
  ASSERT_NE(head, nullptr);
  hooks.RunScheduleInsns(head);
  const RtlControlFlowGraph post = ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kSched2);
  ASSERT_EQ(post.rpo_blocks.size(), 1u);
  EXPECT_EQ(post.rpo_blocks[0].instructions.size(), bb.instructions.size());
}

TEST(GccHarnessTest, GlobalAllocSubfunctionSkipsReloadSoTraceMatchesSingleReload) {
  // Regression test for `global.c:580` (`global_alloc()` invoking `reload()`):
  // `TraceForwardCompilation` separates `SubfunctionId::kGlobalAlloc` and
  // `SubfunctionId::kReload`. Wrapping `reload` during `kGlobalAlloc` ensures
  // `reload()` runs exactly once in `kReload` rather than twice, so
  // `kGlobalAlloc` -> `kReload` -> `kAlterReg` produces the same `kGreg` RTL
  // (including stack-slot assignment order for `HI/LO` spills vs unallocated
  // `ST_REGS` pseudos) as single-call `RunGlobalAlloc()`.
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  const std::vector<std::string> flags = {"-O2", "-mips2", "-mcpu=r4000", "-G", "0"};
  const FunctionCompilationTrace trace = hooks.TraceForwardCompilation(
      R"(
long long mul_widening_spill(int a, int b, int c, int d) {
  long long p = (long long)a * (long long)b;
  long long q = (long long)c * (long long)d;
  long long r = p + 0x123456789abcdef0LL;
  if (a > 0) {
    r += q;
  } else {
    r -= q;
  }
  return r + p;
}
)",
      "mul_widening_spill", flags, "single_reload_global_alloc_parity");
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kLreg));
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kGreg));

  const RtlControlFlowGraph& lreg_cfg = trace.pass_snapshots.at(RtlPassKind::kLreg);
  const RtlControlFlowGraph& traced_greg_cfg = trace.pass_snapshots.at(RtlPassKind::kGreg);

  // Replay single-`reload()` `RunGlobalAlloc()` directly from `lreg_cfg`
  // (exact path used by real `cc1` and `VerifyGlobalReloadStageRightInverse`).
  hooks.ApplyCompilationProfile({.optimize_level = 2, .c_flags = flags});
  Rtx head = ctx.MaterializeFromCfg(lreg_cfg);
  ASSERT_NE(head, nullptr);
  hooks.RunGlobalAlloc(head);
  const RtlControlFlowGraph single_reload_greg =
      ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kGreg);

  const auto cmp = traced_greg_cfg.CompareAgainst(single_reload_greg);
  EXPECT_TRUE(cmp.MatchesExactly()) << cmp.mismatch_detail;
}

TEST(GccHarnessTest, DematerializePreservesNegativeRegLiveLengthSentinelAndOmitsZero) {
  // Mirrors `global.c:388` (`reg_live_length[i] != -1`): `DematerializeToCfg`
  // must preserve `-1` sentinels on phantom `alter_reg` gap pseudos across
  // subfunction boundaries (`kUpdateEquivRegs` -> `kBlockAlloc` ->
  // `kGlobalAlloc` -> `kReload`) while still omitting `0` entries.
  GccContext ctx;
  ctx.BeginFunction("sentinel_roundtrip");

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kSched;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
  cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  cfg.sideband.max_regno = 76;
  cfg.sideband.reg_n_refs[74] = 2;
  cfg.sideband.reg_live_length[74] = -1;
  cfg.sideband.reg_n_refs[75] = 2;
  cfg.sideband.reg_live_length[75] = 0;

  Rtx head = ctx.MaterializeFromCfg(cfg);
  ASSERT_NE(head, nullptr);
  const RtlControlFlowGraph roundtripped = ctx.DematerializeToCfg(head, RtlPassKind::kSched);
  ASSERT_TRUE(roundtripped.sideband.reg_live_length.contains(74));
  EXPECT_EQ(roundtripped.sideband.reg_live_length.at(74), -1);
  EXPECT_FALSE(roundtripped.sideband.reg_live_length.contains(75));
}

TEST(GccHarnessTest, CombineStatePreservesMultiWordHardRegNSetsAcrossRegScan) {
  // Regression test for `toplev.c:2983-3034`, `flow.c:2035-2049`, and
  // `regclass.c:1713, 1782-1791`: real GCC 2.7.2 never runs `reg_scan` between
  // `flow_analysis` and `combine_instructions`. `reg_scan` zeroes `reg_n_sets`
  // and recounts only base `REGNO(dest)` without iterating `HARD_REGNO_NREGS`,
  // which previously clobbered `reg_n_sets[7]` (`$a3`, second word of
  // `(reg:DF 6 a2)`) from `3` down to `1`. Verify `PrepareCombineState` /
  // `RunCombineInstructions` / `ExecuteCombinePassGranular` preserve
  // multi-word hard-reg `reg_n_sets` across `kFlow -> kCombine -> kSched`.
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  const std::vector<std::string> flags = {"-O2", "-mips2", "-mcpu=r4000", "-G", "0"};
  const FunctionCompilationTrace trace = hooks.TraceForwardCompilation(
      R"(
extern double ext_df_callee(int a, double x);
double df_arg_multiword_nsets(int a, int b, double x) {
  double r1 = ext_df_callee(a, x);
  double r2 = ext_df_callee(b, r1 + x);
  return r1 + r2;
}
)",
      "df_arg_multiword_nsets", flags, "preserve_multiword_reg_n_sets");
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kFlow));
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kCombine));
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kSched));

  const RtlControlFlowGraph& flow_cfg = trace.pass_snapshots.at(RtlPassKind::kFlow);
  const RtlControlFlowGraph& combine_cfg = trace.pass_snapshots.at(RtlPassKind::kCombine);
  const RtlControlFlowGraph& sched_cfg = trace.pass_snapshots.at(RtlPassKind::kSched);

  // `$a3` (reg 7) is the second word of `(reg:DF 6 a2)` passed to both calls
  // (plus incoming argument setup), so `flow_analysis` sets `reg_n_sets[7] >= 2`.
  ASSERT_TRUE(flow_cfg.sideband.reg_n_sets.contains(7));
  const int flow_a3_n_sets = flow_cfg.sideband.reg_n_sets.at(7);
  EXPECT_GE(flow_a3_n_sets, 2);

  // Replay `RunCombineInstructions` (which invokes `PrepareCombineState` when
  // `LOG_LINKS` exist) directly on materialized `flow_cfg` and verify
  // `reg_n_sets[7]` is preserved across the harness-only `reg_scan` call and
  // matches `combine_cfg` (produced via `ExecuteCombinePassGranular`).
  hooks.ApplyCompilationProfile({.optimize_level = 2, .c_flags = flags});
  Rtx head = ctx.MaterializeFromCfg(flow_cfg);
  ASSERT_NE(head, nullptr);
  hooks.RunCombineInstructions(head, flow_cfg.sideband.max_regno);
  const RtlControlFlowGraph replayed_combine =
      ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kCombine);
  ASSERT_TRUE(replayed_combine.sideband.reg_n_sets.contains(7));
  EXPECT_GE(replayed_combine.sideband.reg_n_sets.at(7), 2);
  EXPECT_EQ(replayed_combine.sideband.reg_n_sets.at(7), flow_a3_n_sets);
  ASSERT_TRUE(combine_cfg.sideband.reg_n_sets.contains(7));
  EXPECT_EQ(combine_cfg.sideband.reg_n_sets.at(7), flow_a3_n_sets);
  ASSERT_TRUE(sched_cfg.sideband.reg_n_sets.contains(7));
  EXPECT_EQ(sched_cfg.sideband.reg_n_sets.at(7), flow_a3_n_sets);
}

TEST(GccHarnessTest, CombineWithoutLogLinksPreservesMultiWordHardRegNSetsAcrossRegScan) {
  // Regression test for `toplev.c:2983-3034`, `flow.c:2035-2049`, and
  // `regclass.c:1713, 1782-1791`: when `flow_analysis` has already run
  // (`reg_n_deaths != nullptr`) and no `LOG_LINKS` are attached on the
  // materialized insn stream (`!has_existing_log_links`), `RunCombineInstructions`
  // and `ExecuteCombinePassGranular` must preserve `flow_analysis`'s exact
  // multi-word hard-reg `reg_n_sets` across `reg_scan` before
  // `CaptureExistingFlowState` snapshots `reg_n_sets`. Specifically, when `$a3`
  // (reg 7) is written BOTH as the high/second word of `(reg:DF 6 a2)` and by
  // an explicit `(set (reg:SI 7 a3) ...)`, `reg_scan` otherwise clobbers
  // `reg_n_sets[7]` down to `1 (> 0)` and `RestoreExistingFlowState` overwrites
  // `flow_analysis`'s exact count.
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  const std::vector<std::string> flags = {"-O2", "-mips2", "-mcpu=r4000", "-G", "0"};
  const FunctionCompilationTrace trace = hooks.TraceForwardCompilation(
      R"(
extern int ext_mixed_df(int a, int b, double d);
extern int ext_mixed_si4(int a, int b, int c, int d);
int mixed_df_and_si_a3_nsets(int a, int b, double d, int c) {
  int r1 = ext_mixed_df(a, b, d);
  int r2 = ext_mixed_si4(r1, b, c, a ^ b);
  return r1 + r2;
}
)",
      "mixed_df_and_si_a3_nsets", flags, "preserve_nsets_without_log_links");
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kFlow));
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kCombine));
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kSched));

  const RtlControlFlowGraph& flow_cfg = trace.pass_snapshots.at(RtlPassKind::kFlow);
  const RtlControlFlowGraph& combine_cfg = trace.pass_snapshots.at(RtlPassKind::kCombine);
  ASSERT_TRUE(flow_cfg.sideband.reg_n_sets.contains(7));
  const int flow_a3_n_sets = flow_cfg.sideband.reg_n_sets.at(7);
  ASSERT_GE(flow_a3_n_sets, 2);

  auto clear_log_links = [](Rtx head) {
    for (Rtx insn = head; insn != nullptr; insn = insn->fld[2].rtx) {
      if (insn->code == kInsn || insn->code == kJumpInsn || insn->code == kCallInsn) {
        insn->fld[5].rtx = nullptr;
      }
    }
  };

  // 1. `RunCombineInstructions` with `!has_existing_log_links && reg_n_deaths != nullptr`.
  ctx.BeginFunction("replay_run_combine_no_log_links");
  hooks.ApplyCompilationProfile({.optimize_level = 2, .c_flags = flags});
  Rtx head = ctx.MaterializeFromCfg(flow_cfg);
  ASSERT_NE(head, nullptr);
  clear_log_links(head);
  hooks.RunCombineInstructions(head, flow_cfg.sideband.max_regno);
  const RtlControlFlowGraph replayed_run =
      ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kCombine);
  ASSERT_TRUE(replayed_run.sideband.reg_n_sets.contains(7));
  EXPECT_EQ(replayed_run.sideband.reg_n_sets.at(7), flow_a3_n_sets);
  EXPECT_EQ(combine_cfg.sideband.reg_n_sets.at(7), flow_a3_n_sets);

  // 2. `ExecuteCombinePassGranular` (via `SubfunctionId::kTryCombine` on
  //    materialized `flow_cfg`, where `!has_existing_log_links && reg_n_deaths != nullptr`).
  ctx.BeginFunction("replay_granular_combine_no_log_links");
  hooks.ApplyCompilationProfile({.optimize_level = 2, .c_flags = flags});
  const SubfunctionBoundarySnapshot granular_snap =
      hooks.ExecuteSubfunctionBoundary(SubfunctionId::kTryCombine, flow_cfg, {},
                                       /*optimize_level=*/2, flags);
  ASSERT_TRUE(granular_snap.post_state.sideband.reg_n_sets.contains(7));
  EXPECT_EQ(granular_snap.post_state.sideband.reg_n_sets.at(7), flow_a3_n_sets);
}

TEST(GccHarnessTest, PreimageOverloadsVerifyValidAndRejectEmptyOrCorruptedPreimages) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  RightInverseVerifier verifier(&ctx, &hooks);
  const std::vector<std::string> flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"};
  const FunctionCompilationTrace trace = hooks.TraceForwardCompilation(
      R"(
int preimage_probe(int a, int b) {
  int c = a + b;
  if (c > 10) {
    return c * 3 + 7;
  }
  return c - 5;
}
)",
      "preimage_probe", flags, "preimage_overload_test");

  ASSERT_FALSE(trace.stage0_input.machine_words.empty());
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kCombine));
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kSched));
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kLreg));
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kGreg));
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kSched2));
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kJump2));
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kDbr));

  auto corrupt_cfg = [](RtlControlFlowGraph cfg) {
    if (!cfg.rpo_blocks.empty()) {
      cfg.rpo_blocks[0].instructions = {"(set (reg/i:SI 2 v0) (const_int 12345))",
                                        "(use (reg/i:SI 2 v0))"};
      cfg.rpo_blocks[0].successors.clear();
      cfg.rpo_blocks.resize(1);
      cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    }
    return cfg;
  };
  const RtlControlFlowGraph empty_cfg;

  // 1. `VerifySuffixRightInverse` preimage overload on `kDbr` (`ran_rtl_passes == false`)
  //    and `kCombine` (`ran_rtl_passes == true`).
  const RtlControlFlowGraph& dbr_snap = trace.pass_snapshots.at(RtlPassKind::kDbr);
  const RtlControlFlowGraph& combine_snap = trace.pass_snapshots.at(RtlPassKind::kCombine);
  EXPECT_TRUE(
      verifier.VerifySuffixRightInverse(RtlPassKind::kDbr, trace.stage0_input, dbr_snap).matches);
  EXPECT_TRUE(
      verifier.VerifySuffixRightInverse(RtlPassKind::kCombine, trace.stage0_input, combine_snap)
          .matches);
  EXPECT_FALSE(
      verifier.VerifySuffixRightInverse(RtlPassKind::kDbr, trace.stage0_input, empty_cfg).matches);
  EXPECT_FALSE(verifier.VerifySuffixRightInverse(RtlPassKind::kDbr, Stage0FunctionInput{}, dbr_snap)
                   .matches);
  EXPECT_FALSE(verifier
                   .VerifySuffixRightInverse(RtlPassKind::kCombine, trace.stage0_input,
                                             corrupt_cfg(combine_snap))
                   .matches);

  // 2. All 7 per-stage preimage overloads: positive on genuine trace pre-state,
  //    negative on empty and corrupted preimages.
  const CompilationProfile profile = trace.stage0_input.profile;
  auto reset_ctx = [&]() {
    ctx.BeginFunction("preimage_stage");
    hooks.ApplyCompilationProfile(profile);
    regclass_init();
  };

  const RtlControlFlowGraph& jump2_snap = trace.pass_snapshots.at(RtlPassKind::kJump2);
  reset_ctx();
  EXPECT_TRUE(verifier.VerifyDbrStageRightInverse(dbr_snap, jump2_snap).matches);
  reset_ctx();
  EXPECT_FALSE(verifier.VerifyDbrStageRightInverse(dbr_snap, empty_cfg).matches);
  reset_ctx();
  EXPECT_FALSE(verifier.VerifyDbrStageRightInverse(dbr_snap, corrupt_cfg(jump2_snap)).matches);

  const RtlControlFlowGraph& sched2_snap = trace.pass_snapshots.at(RtlPassKind::kSched2);
  reset_ctx();
  EXPECT_TRUE(verifier.VerifyJump2CrossJumpStageRightInverse(jump2_snap, sched2_snap).matches);
  reset_ctx();
  EXPECT_FALSE(verifier.VerifyJump2CrossJumpStageRightInverse(jump2_snap, empty_cfg).matches);
  reset_ctx();
  EXPECT_FALSE(
      verifier.VerifyJump2CrossJumpStageRightInverse(jump2_snap, corrupt_cfg(sched2_snap)).matches);

  const RtlControlFlowGraph& greg_snap = trace.pass_snapshots.at(RtlPassKind::kGreg);
  const RtlControlFlowGraph& lreg_snap = trace.pass_snapshots.at(RtlPassKind::kLreg);
  reset_ctx();
  EXPECT_TRUE(verifier.VerifyGlobalReloadStageRightInverse(greg_snap, lreg_snap).matches);
  reset_ctx();
  EXPECT_FALSE(verifier.VerifyGlobalReloadStageRightInverse(greg_snap, empty_cfg).matches);
  reset_ctx();
  EXPECT_FALSE(
      verifier.VerifyGlobalReloadStageRightInverse(greg_snap, corrupt_cfg(lreg_snap)).matches);

  const RtlControlFlowGraph& sched_snap = trace.pass_snapshots.at(RtlPassKind::kSched);
  reset_ctx();
  EXPECT_TRUE(verifier.VerifyLocalAllocStageRightInverse(lreg_snap, sched_snap).matches);
  reset_ctx();
  EXPECT_FALSE(verifier.VerifyLocalAllocStageRightInverse(lreg_snap, empty_cfg).matches);
  reset_ctx();
  EXPECT_FALSE(
      verifier.VerifyLocalAllocStageRightInverse(lreg_snap, corrupt_cfg(sched_snap)).matches);

  reset_ctx();
  EXPECT_TRUE(verifier.VerifySched1StageRightInverse(sched_snap, combine_snap).matches);
  reset_ctx();
  EXPECT_FALSE(verifier.VerifySched1StageRightInverse(sched_snap, empty_cfg).matches);
  reset_ctx();
  EXPECT_FALSE(
      verifier.VerifySched1StageRightInverse(sched_snap, corrupt_cfg(combine_snap)).matches);

  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kBlockAlloc) {
      reset_ctx();
      EXPECT_TRUE(verifier.VerifyBlockAllocRightInverse(snap.post_state, snap.pre_state).matches);
      reset_ctx();
      EXPECT_FALSE(verifier.VerifyBlockAllocRightInverse(snap.post_state, empty_cfg).matches);
      reset_ctx();
      EXPECT_FALSE(
          verifier.VerifyBlockAllocRightInverse(snap.post_state, corrupt_cfg(snap.pre_state))
              .matches);
    } else if (snap.subfunction_id == SubfunctionId::kUpdateEquivRegs) {
      reset_ctx();
      EXPECT_TRUE(
          verifier.VerifyUpdateEquivRegsRightInverse(snap.post_state, snap.pre_state).matches);
      reset_ctx();
      EXPECT_FALSE(verifier.VerifyUpdateEquivRegsRightInverse(snap.post_state, empty_cfg).matches);
      reset_ctx();
      EXPECT_FALSE(
          verifier.VerifyUpdateEquivRegsRightInverse(snap.post_state, corrupt_cfg(snap.pre_state))
              .matches);
    }
  }
}

TEST(GccHarnessTest, ApplyCompilerFlagsPreservesCallerSaveStateAcrossCacheHits) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  const CompilationProfile o2_mips2 = {
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
  };
  const CompilationProfile o2_no_csave = {
      .optimize_level = 2,
      .c_flags = {"-O2", "-fno-caller-saves", "-mips2", "-mcpu=r4000", "-Wa,-g"},
  };
  const CompilationProfile o2_mips3 = {
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips3"},
  };

  auto expect_o2_mips2_call_fixed = [](const char* label) {
    for (int r = 33; r <= 51; r += 2) {
      EXPECT_NE(call_fixed_regs[r], 0) << label << " odd -mfp32 FPR " << r;
    }
    for (int r = 64; r <= 67; ++r) {
      EXPECT_NE(call_fixed_regs[r], 0) << label << " MD/FPSW reg " << r;
    }
    EXPECT_EQ(call_fixed_regs[2], 0) << label << " savable $v0";
    EXPECT_EQ(call_fixed_regs[32], 0) << label << " savable $f0";
  };

  // Start from `-fno-caller-saves` so the first `-O2 -mips2` call below is
  // guaranteed to be a backend-init cache miss.
  hooks.ApplyCompilationProfile(o2_no_csave);
  EXPECT_EQ(call_fixed_regs[33], 0);
  EXPECT_EQ(call_fixed_regs[64], 0);

  // Positive: cache miss followed by consecutive cache hit with identical flags
  // must both retain `init_caller_save()`'s `call_fixed_regs` entries
  // (`toplev.c:2021, 2030-2031`, `regclass.c:376-393`, `caller-save.c:110-204`).
  hooks.ApplyCompilationProfile(o2_mips2);
  expect_o2_mips2_call_fixed("miss");
  hooks.ApplyCompilationProfile(o2_mips2);
  expect_o2_mips2_call_fixed("hit");

  // Trace-compile a 10-double + 12-GPR caller-save reproducer twice in a row
  // so call #2 exercises the cache-hit path inside `TraceForwardCompilation`
  // without aborting in `caller-save.c:665` (`insert_save_restore`).
  RoundTripTestCase tc;
  tc.test_name = "CallerSaveCacheHitRepro_O2_WaG";
  tc.function_name = "CallerSaveCacheHitRepro";
  tc.options.c_flags = o2_mips2.c_flags;
  tc.original_c = R"(
extern s32 PingSide(s32 x);

f64 CallerSaveCacheHitRepro(const s32* ia, const f64* da,
                            s32 n, s32 cond, s32 cond2) {
    s32 v0 = ia[0], v1 = ia[1], v2 = ia[2], v3 = ia[3];
    s32 v4 = ia[4], v5 = ia[5], v6 = ia[6], v7 = ia[7];
    s32 v8 = ia[8], v9 = ia[9], v10 = ia[10], v11 = ia[11];
    f64 d0 = da[0], d1 = da[1], d2 = da[2], d3 = da[3];
    f64 d4 = da[4], d5 = da[5], d6 = da[6], d7 = da[7];
    f64 d8 = da[8], d9 = da[9];
    s32 i, res = 0;
    for (i = 0; i < n; i++) {
        v0 += i; v1 ^= i; v2 += i + 1; v3 ^= i + 2;
        v4 += i + 3; v5 ^= i + 4; v6 += i + 5; v7 ^= i + 6;
        v8 += i + 7; v9 ^= i + 8; v10 += i + 9; v11 += i + 10;
        d0 += 1.0; d1 += 2.0; d2 += 3.0; d3 += 4.0; d4 += 5.0;
        d5 += 6.0; d6 += 7.0; d7 += 8.0; d8 += 9.0; d9 += 10.0;
    }
    if (cond > 0) {
        res = PingSide(cond);
        if (cond2 > 0) {
            res += 7;
        } else {
            res -= 3;
        }
    }
    for (i = 0; i < n; i++) {
        v0 ^= i; v1 += i; v2 ^= i; v3 += i;
        v4 ^= i; v5 += i; v6 ^= i; v7 += i;
        v8 ^= i; v9 += i; v10 ^= i; v11 += i;
        d0 += 0.5; d1 += 0.5; d2 += 0.5; d3 += 0.5; d4 += 0.5;
        d5 += 0.5; d6 += 0.5; d7 += 0.5; d8 += 0.5; d9 += 0.5;
    }
    return (f64)(res + v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11) +
           d0 + d1 + d2 + d3 + d4 + d5 + d6 + d7 + d8 + d9;
}
)";
  hooks.ApplyCompilationProfile(o2_no_csave);
  hooks.ApplyCompilationProfile(o2_mips2);
  const FunctionCompilationTrace trace1 = hooks.TraceForwardCompilation(tc);
  ASSERT_FALSE(trace1.final_machine_words.empty());
  hooks.ApplyCompilationProfile(o2_mips2);
  const FunctionCompilationTrace trace2 = hooks.TraceForwardCompilation(tc);
  EXPECT_EQ(trace2.final_machine_words, trace1.final_machine_words);
  EXPECT_EQ(trace2.pass_snapshots.at(RtlPassKind::kGreg).sideband.reg_renumber,
            trace1.pass_snapshots.at(RtlPassKind::kGreg).sideband.reg_renumber);

  // Negative: toggling `-fno-caller-saves` must clear odd-FPR and MD marks, and
  // toggling back to `-O2 -mips2` must restore them on both miss and hit.
  hooks.ApplyCompilationProfile(o2_no_csave);
  EXPECT_EQ(call_fixed_regs[33], 0);
  EXPECT_EQ(call_fixed_regs[64], 0);
  hooks.ApplyCompilationProfile(o2_mips2);
  expect_o2_mips2_call_fixed("restore_miss");
  hooks.ApplyCompilationProfile(o2_mips2);
  expect_o2_mips2_call_fixed("restore_hit");

  // ISA switch (`-mips3` `-mfp64` <-> `-mips2` `-mfp32`): under `-mfp64`, odd
  // FPRs are directly savable (`call_fixed_regs[33] == 0`), while `HI`/`LO`/
  // `HILO`/`FPSW` stay call-fixed; returning to `-mips2` restores `-mfp32` on
  // both miss and hit.
  hooks.ApplyCompilationProfile(o2_mips3);
  EXPECT_EQ(call_fixed_regs[33], 0);
  for (int r = 64; r <= 67; ++r) {
    EXPECT_NE(call_fixed_regs[r], 0) << "mips3 MD/FPSW reg " << r;
  }
  hooks.ApplyCompilationProfile(o2_mips2);
  expect_o2_mips2_call_fixed("isa_return_miss");
  hooks.ApplyCompilationProfile(o2_mips2);
  expect_o2_mips2_call_fixed("isa_return_hit");
}

TEST(GccHarnessTest, ClobberRegSharesRegUnusedPointerWithoutReversingScratchOrder) {
  // Mirrors `local-alloc.c:1553-1557` (`PUT_CODE(qty_scratch_rtx[q], REG)`),
  // `reload1.c:3509-3531` (`spill_hard_reg`), `reload1.c:6257-6261`
  // (`emit_reload_insns`), and `rtlanal.c:1218` (`find_reg_note` pointer
  // identity): deserialized `(clobber (reg:M hr))` operands must share the
  // exact `rtx` pointer with their `REG_UNUSED` note while remaining separate
  // from `set_dest_regs` so `reverse_scratch_order` is preserved.

  // Positive 1: direct pointer identity for both `PARALLEL` `(clobber (reg:SI 3 v1))`
  // and standalone `(clobber (reg:SI 3 v1))`.
  {
    GccContext ctx;
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly(
        "(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
        "(clobber (reg:SI 3 v1)) (use (const_int 17)) (use (const_int 1)) (use (const_int 0)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 3 v1) (nil))");
    bb0.AddPatternOnly("(clobber (reg:SI 3 v1)) (expr_list:REG_UNUSED (reg:SI 3 v1) (nil))");
    cfg.rpo_blocks.push_back(std::move(bb0));

    Rtx head = ctx.MaterializeFromCfg(cfg);
    ASSERT_NE(head, nullptr);
    int matched_parallel = 0;
    int matched_standalone = 0;
    for (Rtx insn = head; insn != nullptr; insn = insn->fld[2].rtx) {
      if (insn->code != kInsn || insn->fld[3].rtx == nullptr || insn->fld[6].rtx == nullptr) {
        continue;
      }
      Rtx pat = insn->fld[3].rtx;
      Rtx note = insn->fld[6].rtx;
      ASSERT_EQ(note->code, kExprList);
      ASSERT_EQ(note->mode, kRegUnused);
      if (pat->code == kParallel) {
        Rtx clob = pat->fld[0].rtvec->elem[1].rtx;
        ASSERT_EQ(clob->code, kClobber);
        EXPECT_EQ(clob->fld[0].rtx, note->fld[0].rtx);
        ++matched_parallel;
      } else if (pat->code == kClobber) {
        EXPECT_EQ(pat->fld[0].rtx, note->fld[0].rtx);
        ++matched_standalone;
      }
    }
    EXPECT_EQ(matched_parallel, 1);
    EXPECT_EQ(matched_standalone, 1);
  }

  // Negative (`reverse_scratch_order` preservation): in a `kLreg` `PARALLEL`
  // with pseudo `SET_DEST` `(reg:SI 80)`, hard-reg `(clobber (reg:SI 2 v0))`,
  // and TWO `(clobber (scratch:SI))`, `(clobber (reg:SI 2 v0))` shares its
  // `REG_UNUSED` pointer without triggering `reverse_scratch_order = true`, so
  // the two `(scratch:SI)` `REG_UNUSED` notes stay in forward order.
  {
    GccContext ctx;
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kLreg;
    cfg.sideband.max_regno = 82;
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly(
        "(parallel[ (set (reg:SI 80) (ffs:SI (reg:SI 72))) "
        "(clobber (reg:SI 2 v0)) (clobber (scratch:SI)) (clobber (scratch:SI)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 2 v0) (expr_list:REG_UNUSED (scratch:SI) "
        "(expr_list:REG_UNUSED (scratch:SI) (nil))))");
    cfg.rpo_blocks.push_back(std::move(bb0));

    Rtx head = ctx.MaterializeFromCfg(cfg);
    ASSERT_NE(head, nullptr);
    bool checked = false;
    for (Rtx insn = head; insn != nullptr; insn = insn->fld[2].rtx) {
      if (insn->code != kInsn || insn->fld[3].rtx == nullptr ||
          insn->fld[3].rtx->code != kParallel) {
        continue;
      }
      Rtx pat = insn->fld[3].rtx;
      Rtx clob_v0 = pat->fld[0].rtvec->elem[1].rtx->fld[0].rtx;
      Rtx clob_s0 = pat->fld[0].rtvec->elem[2].rtx->fld[0].rtx;
      Rtx clob_s1 = pat->fld[0].rtvec->elem[3].rtx->fld[0].rtx;
      ASSERT_NE(clob_s0, clob_s1);
      std::vector<Rtx> unused_data;
      for (Rtx note = insn->fld[6].rtx; note != nullptr; note = note->fld[1].rtx) {
        if (note->code == kExprList && note->mode == kRegUnused) {
          unused_data.push_back(note->fld[0].rtx);
        }
      }
      ASSERT_EQ(unused_data.size(), 3u);
      EXPECT_EQ(unused_data[0], clob_v0);
      EXPECT_EQ(unused_data[1], clob_s0);
      EXPECT_EQ(unused_data[2], clob_s1);
      checked = true;
    }
    EXPECT_TRUE(checked);
  }

  // Positive 2 (live-GCC `spill_hard_reg` end-to-end): replay `RunGlobalAlloc`
  // on a deserialized `.08.lreg` CFG where `local_alloc` assigns a hard reg
  // to a `movstrsi_internal` `match_scratch` and `reload1.c:3509-3531`
  // (`spill_hard_reg`) evicts it; verify `.09.greg` rewrites the `REG_UNUSED`
  // note to the new reload register (zero stale `REG_UNUSED`) and matches the
  // traced `.09.greg` snapshot identically.
  {
    GccContext ctx;
    FunctionHooks hooks(&ctx);
    const std::vector<std::string> flags = {"-O1", "-mips2", "-mcpu=r4000", "-G", "0"};
    const FunctionCompilationTrace trace = hooks.TraceForwardCompilation(
        R"(
typedef struct {
  unsigned char b[17];
} Bytes17;

extern int ext_pressure_call(int x);

int evicted_local_scratch_repro(Bytes17* dst, const Bytes17* src,
                                const int* p, int k) {
  int a0 = p[0], a1 = p[1], a2 = p[2], a3 = p[3];
  int a4 = p[4], a5 = p[5], a6 = p[6], a7 = p[7];
  int a8 = p[8], a9 = p[9], a10 = p[10], a11 = p[11];
  int r;
  *dst = *src;
  r = ext_pressure_call(k + a0 + a1);
  return r + a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 +
         dst->b[0] + dst->b[16];
}
)",
        "evicted_local_scratch_repro", flags, "clobber_reg_unused_spill_hard_reg");
    ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kLreg));
    ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kGreg));

    const RtlControlFlowGraph& lreg_cfg = trace.pass_snapshots.at(RtlPassKind::kLreg);
    const RtlControlFlowGraph& traced_greg = trace.pass_snapshots.at(RtlPassKind::kGreg);

    // Confirm the traced `.08.lreg` -> `.09.greg` actually evicted a
    // `local_alloc` hard-reg scratch on `movstrsi_internal`.
    auto find_movstr_insn = [](const RtlControlFlowGraph& cfg) -> std::string {
      for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
        for (const std::string& insn : blk.instructions) {
          if (absl::StrContains(insn, "(mem:BLK")) {
            return insn;
          }
        }
      }
      return "";
    };
    const std::string lreg_movstr = find_movstr_insn(lreg_cfg);
    const std::string traced_greg_movstr = find_movstr_insn(traced_greg);
    ASSERT_FALSE(lreg_movstr.empty());
    ASSERT_FALSE(traced_greg_movstr.empty());
    ASSERT_NE(lreg_movstr, traced_greg_movstr)
        << "Expected `spill_hard_reg` to evict a local-alloc scratch on `movstrsi_internal`";

    hooks.ApplyCompilationProfile({.optimize_level = 1, .c_flags = flags});
    Rtx head = ctx.MaterializeFromCfg(lreg_cfg);
    ASSERT_NE(head, nullptr);
    hooks.RunGlobalAlloc(head);
    const RtlControlFlowGraph replayed_greg =
        ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kGreg);

    const auto cmp = traced_greg.CompareAgainst(replayed_greg);
    EXPECT_TRUE(cmp.MatchesExactly()) << cmp.mismatch_detail;
    EXPECT_EQ(find_movstr_insn(replayed_greg), traced_greg_movstr);
  }
}

TEST(GccHarnessTest,
     VerifyReloadRightInverseMatchesSubfunctionKReloadOnDeleteOutputReloadUnallocatedPseudo) {
  // Mirrors `reload1.c:6929-6974` (`delete_output_reload`) and
  // `gcc_harness/function_hooks.cc:7464-7471` (`SubfunctionId::kReload`):
  // when an initially unallocated single-block pseudo (`reg_renumber[72] == -1`)
  // has its stack store deleted by `delete_output_reload`, GCC sets
  // `reg_renumber[72] = reload_reg` and calls `alter_reg(72, -1)`, mutating
  // `REGNO(regno_reg_rtx[72])` in place. Both `SubfunctionId::kReload` and
  // `VerifyReloadRightInverse` must restore pseudo regno `72` for all
  // post-reload allocated pseudos so the exact pre-reload CFG is a valid right
  // inverse (positive), while a corrupted pre-reload CFG is rejected (negative).
  class FixedPreimageProvider final : public SubfunctionInverseProvider {
   public:
    explicit FixedPreimageProvider(RtlControlFlowGraph preimage) : preimage_(std::move(preimage)) {}
    RtlControlFlowGraph InvertReload(const RtlControlFlowGraph& /*x*/) const override {
      return preimage_;
    }

   private:
    RtlControlFlowGraph preimage_;
  };

  const std::vector<std::string> flags = {"-O2", "-mips2", "-mcpu=r4000", "-G", "0"};
  RtlControlFlowGraph pre_reload;
  pre_reload.pass = RtlPassKind::kGreg;
  pre_reload.sideband.max_regno = 73;
  pre_reload.sideband.reg_n_refs[72] = 2;
  pre_reload.sideband.reg_n_sets[72] = 1;
  pre_reload.sideband.reg_live_length[72] = 2;
  pre_reload.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
  pre_reload.rpo_blocks.resize(1);
  pre_reload.rpo_blocks[0].id = 0;
  pre_reload.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (xor:SI (reg:SI 4 a0) (const_int 1)))");
  pre_reload.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 72))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 72) (nil)))");
  pre_reload.rpo_blocks[0].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
  pre_reload.rpo_blocks[0].SyncRtlInsnsFromInstructions();

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ctx.BeginFunction("delete_output_reload_unalloc_parity");
  hooks.ApplyCompilationProfile({.optimize_level = 2, .c_flags = flags});
  regclass_init();
  const SubfunctionBoundarySnapshot reload_snap =
      hooks.ExecuteSubfunctionBoundary(SubfunctionId::kReload, pre_reload, {},
                                       /*optimize_level=*/2, flags);
  ASSERT_TRUE(reload_snap.post_state.sideband.reg_renumber.contains(72))
      << "Expected delete_output_reload (reload1.c:6972) to assign a hard reg to unallocated r72";
  ASSERT_EQ(reload_snap.post_state.BlockCount(), 1u);
  bool found_pseudo_dead_note = false;
  for (const std::string& insn : reload_snap.post_state.rpo_blocks[0].instructions) {
    if (insn.find("REG_DEAD (reg:SI 72)") != std::string::npos) {
      found_pseudo_dead_note = true;
    }
  }
  ASSERT_TRUE(found_pseudo_dead_note) << reload_snap.post_state.FormatSummary();

  // Positive: exact ground-truth pre-reload CFG (with `72` absent from
  // `reg_renumber`) satisfies `VerifyReloadRightInverse`.
  {
    ctx.BeginFunction("delete_output_reload_verify_pos");
    hooks.ApplyCompilationProfile({.optimize_level = 2, .c_flags = flags});
    regclass_init();
    const FixedPreimageProvider pos_provider(pre_reload);
    const RightInverseVerifier verifier(&ctx, &hooks, &pos_provider);
    const RightInverseResult res = verifier.VerifyReloadRightInverse(reload_snap.post_state);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative: a corrupted pre-reload CFG fails `VerifyReloadRightInverse`.
  {
    RtlControlFlowGraph bad_pre = pre_reload;
    bad_pre.rpo_blocks[0].instructions[0] =
        "(set (reg:SI 72) (xor:SI (reg:SI 4 a0) (const_int 2)))";
    bad_pre.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    ctx.BeginFunction("delete_output_reload_verify_neg");
    hooks.ApplyCompilationProfile({.optimize_level = 2, .c_flags = flags});
    regclass_init();
    const FixedPreimageProvider neg_provider(bad_pre);
    const RightInverseVerifier verifier(&ctx, &hooks, &neg_provider);
    const RightInverseResult res = verifier.VerifyReloadRightInverse(reload_snap.post_state);
    EXPECT_FALSE(res.matches);
  }
}

TEST(GccHarnessTest, ExecuteCombinePassGranularTracksThisBasicBlockAndPreservesCrossBlockLoops) {
  // Regression test for `combine.c:548-563, 648, 661, 11041-11044`:
  // `ExecuteCombinePassGranular` must initialize and advance `this_basic_block`
  // so `distribute_links` stops at `basic_block_head[this_basic_block + 1]`
  // instead of leaking cross-basic-block `LOG_LINKS` from a pre-loop `i = 0`
  // initialization into loop-body uses of `i`, which previously miscompiled
  // loop-body branches into dead code and aborted `local-alloc.c:2093`.
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  constexpr std::string_view kLoopSrc = R"(
extern int ext_poll_hook(int ch, int idx, int lim);
int loop_combine_bb_boundary_probe(const short* in, short* out, int lim,
                                   volatile unsigned int* status, int ch) {
  int i;
  int acc = 0;
  unsigned int st = *status;
  if (lim < 0) lim = 0;
  if (lim > 64) lim = 64;
  if ((st & 0x80000000u) == 0u && (int)(st & 0xffffu) < lim) {
    acc = ext_poll_hook(ch, (int)(st & 0xffffu), lim);
  }
  for (i = 0; i < lim; i++) {
    int v = in[i] + acc;
    out[i] = (short)v;
    acc = v ^ 3;
    if ((i & 15) == 15 && (*status & 0x40000000u) != 0u) {
      acc += ext_poll_hook(ch, i, lim);
    }
  }
  return acc;
}
)";

  for (const std::string& opt_flag : {std::string("-O1"), std::string("-O2")}) {
    const std::vector<std::string> flags = {opt_flag, "-mips2", "-mcpu=r4000", "-G", "0"};
    const FunctionCompilationTrace trace = hooks.TraceForwardCompilation(
        kLoopSrc, "loop_combine_bb_boundary_probe", flags, "combine_bb_boundary_probe_" + opt_flag);
    ASSERT_FALSE(trace.stage0_input.machine_words.empty()) << opt_flag;
    ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kCombine)) << opt_flag;
    ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kLreg)) << opt_flag;

    // Positive: both external calls (`ext_poll_hook`) must survive combine and
    // final assembly — neither the pre-loop call nor the in-loop `(i & 15) == 15`
    // call may be folded away by illegal cross-BB `LOG_LINKS`.
    int combine_call_count = 0;
    for (const auto& bb : trace.pass_snapshots.at(RtlPassKind::kCombine).rpo_blocks) {
      for (const std::string& insn : bb.instructions) {
        if (insn.find("ext_poll_hook") != std::string::npos) {
          ++combine_call_count;
        }
      }
    }
    EXPECT_EQ(combine_call_count, 2)
        << "Expected both ext_poll_hook calls to survive combine at " << opt_flag;
  }

  // Negative/contrast: legitimate same-basic-block constant combination still
  // fires in `ExecuteCombinePassGranular` (tracking `this_basic_block` does not
  // inhibit intra-block `LOG_LINKS` combination).
  constexpr std::string_view kIntraBlockSrc = R"(
int intra_block_combine_probe(int x) {
  int y = x & 0xff;
  return (y << 16) >> 16;
}
)";
  const std::vector<std::string> o2_flags = {"-O2", "-mips2", "-mcpu=r4000", "-G", "0"};
  const FunctionCompilationTrace intra_trace = hooks.TraceForwardCompilation(
      kIntraBlockSrc, "intra_block_combine_probe", o2_flags, "intra_block_combine_probe");
  ASSERT_TRUE(intra_trace.pass_snapshots.contains(RtlPassKind::kCombine));
  const RtlControlFlowGraph& intra_combine = intra_trace.pass_snapshots.at(RtlPassKind::kCombine);
  bool saw_shift = false;
  for (const auto& bb : intra_combine.rpo_blocks) {
    for (const std::string& insn : bb.instructions) {
      if (insn.find("ashift") != std::string::npos || insn.find("ashiftrt") != std::string::npos) {
        saw_shift = true;
      }
    }
  }
  EXPECT_FALSE(saw_shift) << "Expected same-BB `(x & 0xff) << 16 >> 16` shifts to fold in combine";
}

TEST(GccHarnessTest, AlterRegProjectsMultiWordLivePseudosIntoBasicBlockLiveAtStart) {
  // Regression test for `reorg.c:2512-2541` (`mark_target_live_regs`) +
  // `reload1.c:2309-2326` (`alter_reg`) + `config/mips/mips.h:1255-1258`
  // (`HARD_REGNO_NREGS`): `SubfunctionId::kAlterReg` must project every live
  // renumbered pseudo in `basic_block_live_at_start[b]` onto its full hard
  // register span `[hr, hr + HARD_REGNO_NREGS(hr, mode))` while leaving the
  // original pseudo bit intact, so `reorg` preserves both words of `DI`/`DF`
  // pairs across `-O2 -mips1` delay-slot filling and single-word `SI` pseudos
  // mark only `hr` (not `hr + 1`).
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  const std::vector<std::string> flags = {"-O2", "-mips1", "-G", "0"};

  // 1. Direct `kAlterReg` boundary check (positive multi-word `DI`/`DF` +
  //    negative single-word `SI` contrast).
  {
    RtlControlFlowGraph pre_cfg;
    pre_cfg.pass = RtlPassKind::kGreg;
    pre_cfg.rpo_blocks.resize(2);
    pre_cfg.rpo_blocks[0].id = 0;
    pre_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DI 72) (reg:DI 4 a0))");
    pre_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DF 73) (reg:DF 44 $f12))");
    pre_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (reg:SI 6 a2))");
    pre_cfg.rpo_blocks[0].successors = {1};
    pre_cfg.rpo_blocks[1].id = 1;
    pre_cfg.rpo_blocks[1].has_label = true;
    pre_cfg.rpo_blocks[1].predecessors = {0};
    pre_cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 72))");
    pre_cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:DF 32 $f0) (reg:DF 73))");
    pre_cfg.rpo_blocks[1].AddPatternOnly("(use (reg:SI 74))");
    pre_cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:DI 2 v0))");
    pre_cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:DF 32 $f0))");
    pre_cfg.sideband.max_regno = 75;
    pre_cfg.sideband.reg_renumber = {{72, 16}, {73, 52}, {74, 18}};
    pre_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31, 44, 45};
    pre_cfg.sideband.basic_block_live_at_start[1] = {29, 31, 72, 73, 74};

    ctx.BeginFunction("alter_reg_multiword_live_probe");
    const SubfunctionBoundarySnapshot snap =
        hooks.ExecuteSubfunctionBoundary(SubfunctionId::kAlterReg, pre_cfg, {}, 2, flags);
    ASSERT_TRUE(snap.post_state.sideband.basic_block_live_at_start.contains(1))
        << snap.post_state.FormatSummary();
    const auto& live1 = snap.post_state.sideband.basic_block_live_at_start.at(1);
    // Original pseudo bits remain untouched.
    EXPECT_TRUE(live1.contains(72));
    EXPECT_TRUE(live1.contains(73));
    EXPECT_TRUE(live1.contains(74));
    // Positive: `DI` pseudo `72 -> $s0 (16)` sets both `16` and `17`;
    // `DF` pseudo `73 -> $f20 (52)` sets both `52` and `53`.
    EXPECT_TRUE(live1.contains(16));
    EXPECT_TRUE(live1.contains(17));
    EXPECT_TRUE(live1.contains(52));
    EXPECT_TRUE(live1.contains(53));
    // Negative contrast: single-word `SI` pseudo `74 -> $s2 (18)` sets only
    // `18`, not `19`.
    EXPECT_TRUE(live1.contains(18));
    EXPECT_FALSE(live1.contains(19));
  }

  // 2. End-to-end `-O2 -mips1` forward trace across `kAlterReg ->
  //    kFillEagerDelaySlots` on a `DI` + `DF` loop: verify every live `DI`/`DF`
  //    pseudo renumbered to an even hard reg `hr` preserves BOTH `hr` and
  //    `hr + 1` in `kGreg.sideband.basic_block_live_at_start` and that `reorg`
  //    never clobbers a live odd word of a `DI` pair in a delay slot.
  constexpr std::string_view kDiDfLoopSrc = R"(
extern int sink_step(int x);
long long di_df_loop_live_probe(const long long* xs, const double* ds, int n, double* out_d) {
  long long acc = 0;
  double dacc = 0.0;
  int i;
  for (i = 0; i < n; i++) {
    long long v = xs[i];
    if ((int)v & 1) {
      acc += v;
      dacc += ds[i];
    } else {
      acc ^= v;
      if (sink_step(i) != 0) {
        acc += 3;
      }
    }
  }
  *out_d = dacc;
  return acc;
}
)";
  const FunctionCompilationTrace trace = hooks.TraceForwardCompilation(
      kDiDfLoopSrc, "di_df_loop_live_probe", flags, "alter_reg_di_df_loop_live_probe");
  ASSERT_FALSE(trace.stage0_input.machine_words.empty());
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kGreg));
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kDbr));

  const RtlControlFlowGraph* pre_alter_reg = nullptr;
  const RtlControlFlowGraph* post_eager = nullptr;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kAlterReg) {
      pre_alter_reg = &snap.pre_state;
    } else if (snap.subfunction_id == SubfunctionId::kFillEagerDelaySlots) {
      post_eager = &snap.post_state;
    }
  }
  ASSERT_NE(pre_alter_reg, nullptr);
  ASSERT_NE(post_eager, nullptr);

  // Collect `DI` and `DF` pseudo register numbers from pre-`kAlterReg` RTL.
  std::map<int, RtlMachineMode> multiword_pseudos;
  for (const RtlBasicBlock& blk : pre_alter_reg->rpo_blocks) {
    for (const std::string& raw : blk.instructions) {
      auto pn = ParsePatternAndNotes(raw);
      if (!pn.ok()) continue;
      pn->pattern.Visit([&](const RtlExpr& n) {
        if (n.IsPseudoReg() && (n.mode == RtlMachineMode::kDi || n.mode == RtlMachineMode::kDf)) {
          multiword_pseudos[n.RegNo()] = n.mode;
        }
      });
    }
  }
  ASSERT_FALSE(multiword_pseudos.empty());

  const RtlControlFlowGraph& k_greg = trace.pass_snapshots.at(RtlPassKind::kGreg);
  int verified_di_pairs = 0;
  int verified_df_pairs = 0;
  for (const auto& [bb_idx, pre_live] : pre_alter_reg->sideband.basic_block_live_at_start) {
    ASSERT_TRUE(k_greg.sideband.basic_block_live_at_start.contains(bb_idx));
    const auto& post_live = k_greg.sideband.basic_block_live_at_start.at(bb_idx);
    for (int pseudo : pre_live) {
      auto mit = multiword_pseudos.find(pseudo);
      auto rit = pre_alter_reg->sideband.reg_renumber.find(pseudo);
      if (mit == multiword_pseudos.end() || rit == pre_alter_reg->sideband.reg_renumber.end() ||
          rit->second < 0) {
        continue;
      }
      const int hr = rit->second;
      EXPECT_TRUE(post_live.contains(hr)) << "bb=" << bb_idx << " pseudo=" << pseudo;
      EXPECT_TRUE(post_live.contains(hr + 1)) << "bb=" << bb_idx << " pseudo=" << pseudo;
      if (mit->second == RtlMachineMode::kDi) {
        ++verified_di_pairs;
      } else {
        ++verified_df_pairs;
      }
    }
  }
  EXPECT_GT(verified_di_pairs, 0);
  EXPECT_GT(verified_df_pairs, 0);

  // Verify `kFillEagerDelaySlots` never steals/places an `insn/s` delay slot
  // that clobbers the live odd word of a `DI` pair on a non-annulled branch
  // whose opposite target has that odd word live at block start.
  for (size_t b = 0; b < post_eager->rpo_blocks.size(); ++b) {
    const RtlBasicBlock& blk = post_eager->rpo_blocks[b];
    if (blk.instructions.empty() || blk.successors.size() != 2) continue;
    auto pn = ParsePatternAndNotes(blk.instructions.back());
    if (!pn.ok() || pn->pattern.op != RtlOp::kSequence || pn->pattern.children.size() != 2) {
      continue;
    }
    const RtlExpr& head_wrap = pn->pattern.children[0];
    const RtlExpr& slot_wrap = pn->pattern.children[1];
    if (head_wrap.op != RtlOp::kJumpInsn || head_wrap.flags.unchanging ||
        slot_wrap.op != RtlOp::kInsn || !slot_wrap.flags.in_struct) {
      continue;
    }
    auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(slot_wrap);
    if (!slot_pn.ok() || !slot_pn->pattern.IsSet() || !slot_pn->pattern.SetDest().IsHardReg()) {
      continue;
    }
    const int written_r = slot_pn->pattern.SetDest().RegNo();
    const size_t opp_b = (blk.successors[0] == b + 1) ? blk.successors[0] : blk.successors[1];
    const auto lit = post_eager->sideband.basic_block_live_at_start.find(static_cast<int>(opp_b));
    if (lit != post_eager->sideband.basic_block_live_at_start.end()) {
      EXPECT_FALSE(lit->second.contains(written_r))
          << "Non-annulled stolen slot in bb " << b << " clobbers live reg " << written_r
          << " at opposite successor " << opp_b;
    }
  }
}

TEST(GccHarnessTest, InvertTryCombineForwardsCompilationProfileAndGatesO0) {
  class RecordingTryCombineProvider final : public SubfunctionInverseProvider {
   public:
    RtlControlFlowGraph InvertTryCombine(const RtlControlFlowGraph& x,
                                         const CompilationProfile& profile) const override {
      seen_profiles.push_back(profile);
      RtlControlFlowGraph out = x;
      out.pass = RtlPassKind::kFlow;
      return out;
    }

    mutable std::vector<CompilationProfile> seen_profiles;
  };

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  RecordingTryCombineProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  static constexpr std::string_view kSrc = R"c(
int combine_profile_probe(const unsigned char* p, int x) {
  return (int)p[0] + (x <= 10);
}
)c";

  // 1. `-O2 -mips3`: both `VerifySubfunctionBoundaryRightInverse(kTryCombine)` and
  //    `VerifyCombineStageRightInverse` forward the active `CompilationProfile`.
  {
    const std::vector<std::string> o2_flags = {"-O2", "-mips3"};
    const FunctionCompilationTrace trace =
        hooks.TraceForwardCompilation(kSrc, "combine_profile_probe", o2_flags, "combine_prof_o2");
    const SubfunctionBoundarySnapshot* snap = nullptr;
    for (const SubfunctionBoundarySnapshot& s : trace.subfunction_snapshots) {
      if (s.subfunction_id == SubfunctionId::kTryCombine) {
        snap = &s;
        break;
      }
    }
    ASSERT_NE(snap, nullptr);
    provider.seen_profiles.clear();
    const RightInverseResult boundary_res = verifier.VerifySubfunctionBoundaryRightInverse(*snap);
    EXPECT_TRUE(boundary_res.matches) << boundary_res.diff_detail;
    ASSERT_EQ(provider.seen_profiles.size(), 1u);
    EXPECT_EQ(provider.seen_profiles[0].optimize_level, 2);
    EXPECT_EQ(provider.seen_profiles[0].c_flags, o2_flags);

    hooks.ApplyCompilationProfile(CompilationProfile{.optimize_level = 2, .c_flags = o2_flags});
    provider.seen_profiles.clear();
    const RightInverseResult stage_res = verifier.VerifyCombineStageRightInverse(snap->post_state);
    EXPECT_TRUE(stage_res.matches) << stage_res.diff_detail;
    ASSERT_EQ(provider.seen_profiles.size(), 1u);
    EXPECT_EQ(provider.seen_profiles[0].optimize_level, 2);
    EXPECT_EQ(provider.seen_profiles[0].c_flags, o2_flags);
  }

  // 2. `-O0 -mips1`: `VerifyCombineStageRightInverse` forwards `-O0` profile AND
  //    gates `RunCombineInstructions()` on `optimize > 0` (`toplev.c:3003`),
  //    preserving uncombined `-O0` RTL verbatim without running `combine`.
  {
    const std::vector<std::string> o0_flags = {"-O0", "-mips1"};
    const FunctionCompilationTrace trace =
        hooks.TraceForwardCompilation(kSrc, "combine_profile_probe", o0_flags, "combine_prof_o0");
    auto comb_it = trace.pass_snapshots.find(RtlPassKind::kCombine);
    ASSERT_NE(comb_it, trace.pass_snapshots.end());

    hooks.ApplyCompilationProfile(CompilationProfile{.optimize_level = 0, .c_flags = o0_flags});
    provider.seen_profiles.clear();
    const RightInverseResult o0_stage_res =
        verifier.VerifyCombineStageRightInverse(comb_it->second);
    EXPECT_TRUE(o0_stage_res.matches) << o0_stage_res.diff_detail;
    ASSERT_EQ(provider.seen_profiles.size(), 1u);
    EXPECT_EQ(provider.seen_profiles[0].optimize_level, 0);
    EXPECT_EQ(provider.seen_profiles[0].c_flags, o0_flags);
  }
}

TEST(GccHarnessTest, CombineHooksPreservePointerRegnosAndTwoArgVerifierChecksPreimage) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  const std::vector<std::string> o2_flags = {"-O2", "-mips1"};
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = o2_flags};

  // Build a valid `.05.flow` CFG containing:
  // - `(mem:SI (reg:SI 72))` and `(mem:SI (reg:SI 78))` (pseudo memory bases),
  // - `(set (reg:SI 74) (plus:SI (reg:SI 29 sp) (const_int 16)))` (`$sp + const`),
  // - `(set (reg:SI 75) (symbol_ref:SI ("g_sym")))` (`symbol_ref`).
  // In genuine GCC 2.7.2 (`toplev.c:3003-3004`), Stage 7 never invokes `reg_scan`,
  // so `kSimplifyRtx`, `kSubst`, `kTryCombine`, and `RunCombineInstructions` must
  // preserve `sideband.pointer_regnos` verbatim (neither dropping explicit flags
  // nor hallucinating flags on `72`, `74`, `75`, or `78`).
  auto make_flow_cfg = [](std::vector<int> pointer_regnos) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 82;
    cfg.sideband.pointer_regnos = std::move(pointer_regnos);
    cfg.sideband.basic_block_live_at_start[0] = {29, 72, 78};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (plus:SI (reg:SI 29 sp) (const_int 16)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 75) (symbol_ref:SI (\"g_sym\")))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 73) (mem:SI (reg:SI 72))) (expr_list:REG_DEAD (reg:SI 72) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 76) (mem:SI (reg:SI 78))) (expr_list:REG_DEAD (reg:SI 78) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 77) (plus:SI (reg:SI 73) (reg:SI 74))) "
        "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 74) (nil)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 79) (xor:SI (reg:SI 77) (reg:SI 75))) "
        "(expr_list:REG_DEAD (reg:SI 77) (expr_list:REG_DEAD (reg:SI 75) (nil)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 79) (reg:SI 76))) "
        "(expr_list:REG_DEAD (reg:SI 79) (expr_list:REG_DEAD (reg:SI 76) (nil)))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  for (const std::vector<int>& expected_ptrs : std::vector<std::vector<int>>{{72}, {}}) {
    const RtlControlFlowGraph flow_cfg = make_flow_cfg(expected_ptrs);

    for (SubfunctionId sub_id :
         {SubfunctionId::kSimplifyRtx, SubfunctionId::kSubst, SubfunctionId::kTryCombine}) {
      ctx.BeginFunction("combine_ptr_preserve_sub");
      const SubfunctionBoundarySnapshot snap =
          hooks.ExecuteSubfunctionBoundary(sub_id, flow_cfg, {}, /*optimize_level=*/2, o2_flags);
      EXPECT_EQ(snap.post_state.sideband.pointer_regnos, expected_ptrs)
          << "sub_id=" << static_cast<int>(sub_id);
    }

    ctx.BeginFunction("combine_ptr_preserve_full");
    hooks.ApplyCompilationProfile(o2_prof);
    ctx.MaterializeFromCfg(flow_cfg);
    hooks.RunCombineInstructions();
    const RtlControlFlowGraph post_full =
        ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kCombine);
    EXPECT_EQ(post_full.sideband.pointer_regnos, expected_ptrs);
  }

  // Positive & negative tests for 2-arg `VerifyCombineStageRightInverse(combine_cfg_x,
  // lifted_flow)`.
  RtlControlFlowGraph pre_flow;
  pre_flow.pass = RtlPassKind::kFlow;
  pre_flow.sideband.max_regno = 76;
  pre_flow.sideband.basic_block_live_at_start[0] = {4};
  pre_flow.rpo_blocks.resize(1);
  pre_flow.rpo_blocks[0].id = 0;
  pre_flow.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 3))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  pre_flow.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (const_int 4))) "
      "(expr_list:REG_DEAD (reg:SI 72) (nil))");
  pre_flow.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  ctx.BeginFunction("combine_two_arg_fwd");
  hooks.ApplyCompilationProfile(o2_prof);
  ctx.MaterializeFromCfg(pre_flow);
  hooks.RunCombineInstructions();
  const RtlControlFlowGraph expected_combine =
      ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kCombine);
  ASSERT_EQ(expected_combine.rpo_blocks.size(), 1u);
  ASSERT_EQ(expected_combine.rpo_blocks[0].instructions.size(), 2u);

  // `SubfunctionInverseProvider` has default no-op `InvertTryCombine` -> proves
  // the 2-arg overload verifies `lifted_flow` directly without invoking the provider.
  SubfunctionInverseProvider empty_provider;
  RightInverseVerifier verifier(&ctx, &hooks, &empty_provider);
  hooks.ApplyCompilationProfile(o2_prof);

  // Positive: valid preimage replays to `expected_combine` bit-for-bit.
  const RightInverseResult pos_res =
      verifier.VerifyCombineStageRightInverse(expected_combine, pre_flow);
  EXPECT_TRUE(pos_res.matches) << pos_res.diff_detail;

  // Negative 1: corrupted preimage (wrong constant) fails verification.
  RtlControlFlowGraph bad_flow = pre_flow;
  bad_flow.rpo_blocks[0].instructions[0] =
      "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 9))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))";
  bad_flow.rpo_blocks[0].SyncRtlInsnsFromInstructions();
  const RightInverseResult neg_bad =
      verifier.VerifyCombineStageRightInverse(expected_combine, bad_flow);
  EXPECT_FALSE(neg_bad.matches);

  // Negative 2: empty preimage fails verification.
  const RightInverseResult neg_empty =
      verifier.VerifyCombineStageRightInverse(expected_combine, RtlControlFlowGraph{});
  EXPECT_FALSE(neg_empty.matches);

  // Negative 3: `-O0` passthrough gating (uncombined `pre_flow` matches itself at `-O0`,
  // whereas `expected_combine` does NOT match `pre_flow` at `-O0`).
  hooks.ApplyCompilationProfile(
      CompilationProfile{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}});
  RtlControlFlowGraph o0_combine = pre_flow;
  o0_combine.pass = RtlPassKind::kCombine;
  EXPECT_TRUE(verifier.VerifyCombineStageRightInverse(o0_combine, pre_flow).matches);
  EXPECT_FALSE(verifier.VerifyCombineStageRightInverse(expected_combine, pre_flow).matches);
}

TEST(GccHarnessTest, MaterializeHighMaxRegnoFitsRegScanRepeatSpan) {
  // Regression for `regclass.c:1695-1713`: `reg_scan(..., 0)` sets
  // `highest_regno_in_uid_map = nregs + nregs / 20`, so when `max_regno >= 340`
  // (`nregs / 20 > 16`), a subsequent `RunThreadJumps` (`reg_scan(..., 1)`)
  // `bzero`s `highest_regno_in_uid_map` entries of `reg_n_sets`. Ensure
  // `MaterializeFromCfg` sizes sideband arrays to fit `base + base / 20 + 16`.
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kCse;
  cfg.sideband.max_regno = 380;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 375) (plus:SI (reg:SI 4 a0) (const_int 1)))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 375))");
  cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  ctx.BeginFunction("high_max_regno_thread_jumps");
  hooks.ApplyCompilationProfile(o2_prof);
  Rtx head = ctx.MaterializeFromCfg(cfg);
  ASSERT_NE(head, nullptr);
  hooks.RunThreadJumps(head, 380, /*flag_before_loop=*/1);
  const RtlControlFlowGraph out = ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kCse);
  ASSERT_EQ(out.rpo_blocks.size(), 1u);
  EXPECT_GE(out.rpo_blocks[0].instructions.size(), 3u);
}

TEST(GccHarnessTest, MaterializeSharesRegEquivMemWithSetSrcForCombine) {
  // Mirrors `function.c:3832-3834`, `emit-rtl.c:1523-1542`, `combine.c:915-916`,
  // and `rtlanal.c:1218`: `find_reg_note(insn, REG_EQUIV, src)` checks pointer
  // identity (`XEXP(link, 0) == src`) when deciding whether a `MEM` load can
  // combine across an intervening store.
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  auto run_combine = [&](const std::string& load_mem, const std::string& equiv_mem) {
    RtlControlFlowGraph flow;
    flow.pass = RtlPassKind::kFlow;
    flow.sideband.max_regno = 76;
    flow.rpo_blocks.resize(1);
    flow.rpo_blocks[0].id = 0;
    flow.rpo_blocks[0].AddPatternOnly("(set (reg:HI 72) " + load_mem + ") (expr_list:REG_EQUIV " +
                                      equiv_mem + " (nil))");
    flow.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (reg:SI 4 a0)) (const_int 7)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    flow.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (zero_extend:SI (reg:HI 72))) "
        "(expr_list:REG_DEAD (reg:HI 72) (nil))");
    flow.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    ctx.BeginFunction("reg_equiv_mem_share_combine");
    hooks.ApplyCompilationProfile(o2_prof);
    ctx.MaterializeFromCfg(flow);
    hooks.RunCombineInstructions();
    return ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kCombine);
  };

  // Positive: sharable `argp + const` `MEM` matching `REG_EQUIV` shares the
  // `rtx` pointer, allowing `combine_instructions` to fold the load into
  // `zero_extend:SI (mem:HI ...)` across the intervening store.
  {
    const std::string argp_mem = "(mem:HI (plus:SI (reg:SI 0 argp) (const_int 18)))";
    const RtlControlFlowGraph out = run_combine(argp_mem, argp_mem);
    ASSERT_EQ(out.rpo_blocks.size(), 1u);
    const std::string summary = out.FormatSummary();
    EXPECT_NE(summary.find("(zero_extend:SI (mem:HI (plus:SI (reg:SI 0 argp) (const_int 18))))"),
              std::string::npos)
        << summary;
  }

  // Negative 1: non-sharable base-register `MEM` (`$a1`) must NOT share its
  // pointer with `REG_EQUIV`, so `combine_instructions` does NOT fold across
  // the intervening store.
  {
    const std::string reg_mem = "(mem:HI (reg:SI 5 a1))";
    const RtlControlFlowGraph out = run_combine(reg_mem, reg_mem);
    ASSERT_EQ(out.rpo_blocks.size(), 1u);
    const std::string summary = out.FormatSummary();
    EXPECT_EQ(summary.find("(zero_extend:SI (mem:HI (reg:SI 5 a1)))"), std::string::npos)
        << summary;
  }

  // Negative 2: mismatched `REG_EQUIV` offset on `argp + const` must NOT share
  // its pointer with `SET_SRC`, blocking cross-store combination.
  {
    const std::string src_mem = "(mem:HI (plus:SI (reg:SI 0 argp) (const_int 18)))";
    const std::string other_mem = "(mem:HI (plus:SI (reg:SI 0 argp) (const_int 22)))";
    const RtlControlFlowGraph out = run_combine(src_mem, other_mem);
    ASSERT_EQ(out.rpo_blocks.size(), 1u);
    const std::string summary = out.FormatSummary();
    EXPECT_EQ(summary.find("(zero_extend:SI (mem:HI (plus:SI (reg:SI 0 argp) (const_int 18))))"),
              std::string::npos)
        << summary;
  }
}

TEST(GccHarnessTest, InvertPropagateBlockForwardsProfileAndDispatchesO0StupidLifeAnalysis) {
  auto strip_liveness_notes = [](const RtlControlFlowGraph& x) {
    RtlControlFlowGraph out = x;
    out.pass = RtlPassKind::kFlow;
    for (RtlBasicBlock& blk : out.rpo_blocks) {
      for (std::string& pat : blk.instructions) {
        absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(pat);
        if (!pn.ok()) {
          continue;
        }
        pn->reg_notes.erase(std::remove_if(pn->reg_notes.begin(), pn->reg_notes.end(),
                                           [](const RtlRegNote& n) {
                                             return n.kind == RtlMachineMode::kRegDead ||
                                                    n.kind == RtlMachineMode::kRegUnused;
                                           }),
                            pn->reg_notes.end());
        pat = pn->ToSexprString();
      }
      blk.SyncRtlInsnsFromInstructions();
    }
    return out;
  };

  class RecordingPropagateProvider final : public SubfunctionInverseProvider {
   public:
    explicit RecordingPropagateProvider(
        std::function<RtlControlFlowGraph(const RtlControlFlowGraph&)> strip_fn)
        : strip_fn_(std::move(strip_fn)) {}

    RtlControlFlowGraph InvertPropagateBlock(const RtlControlFlowGraph& x,
                                             const CompilationProfile& profile) const override {
      seen_profiles.push_back(profile);
      return strip_fn_(x);
    }

    mutable std::vector<CompilationProfile> seen_profiles;

   private:
    std::function<RtlControlFlowGraph(const RtlControlFlowGraph&)> strip_fn_;
  };

  class LegacyOneArgPropagateProvider final : public SubfunctionInverseProvider {
   public:
    explicit LegacyOneArgPropagateProvider(
        std::function<RtlControlFlowGraph(const RtlControlFlowGraph&)> strip_fn)
        : strip_fn_(std::move(strip_fn)) {}

    RtlControlFlowGraph InvertPropagateBlock(const RtlControlFlowGraph& x) const override {
      ++one_arg_calls;
      return strip_fn_(x);
    }

    mutable int one_arg_calls = 0;

   private:
    std::function<RtlControlFlowGraph(const RtlControlFlowGraph&)> strip_fn_;
  };

  class StaleDeadNoteO0Provider final : public SubfunctionInverseProvider {
   public:
    RtlControlFlowGraph InvertPropagateBlock(const RtlControlFlowGraph& x,
                                             const CompilationProfile& /*profile*/) const override {
      RtlControlFlowGraph out = x;
      for (RtlBasicBlock& blk : out.rpo_blocks) {
        for (std::string& pat : blk.instructions) {
          absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(pat);
          if (pn.ok() && pn->pattern.op == RtlOp::kSet) {
            RtlRegNote stale;
            stale.kind = RtlMachineMode::kRegDead;
            stale.list_op = RtlOp::kExprList;
            stale.datum = RtlExpr::MakeReg(RtlMachineMode::kSi, 4);
            pn->reg_notes.push_back(std::move(stale));
            pat = pn->ToSexprString();
            blk.SyncRtlInsnsFromInstructions();
            return out;
          }
        }
      }
      return out;
    }
  };

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  RecordingPropagateProvider recording_provider(strip_liveness_notes);
  RightInverseVerifier recording_verifier(&ctx, &hooks, &recording_provider);

  static constexpr std::string_view kSrc = R"c(
int propagate_profile_probe(int a, int b) {
  int c = a + b;
  if (c > 0) {
    return c * 3;
  }
  return a - b;
}
)c";

  auto find_propagate_snap = [](const FunctionCompilationTrace& trace) {
    for (const SubfunctionBoundarySnapshot& s : trace.subfunction_snapshots) {
      if (s.subfunction_id == SubfunctionId::kPropagateBlock) {
        return &s;
      }
    }
    return static_cast<const SubfunctionBoundarySnapshot*>(nullptr);
  };

  // 1. `-O2 -mips3`: both `VerifySubfunctionBoundaryRightInverse(kPropagateBlock)` and
  //    `VerifyPropagateBlockRightInverse` forward the active `CompilationProfile`.
  {
    const std::vector<std::string> o2_flags = {"-O2", "-mips3"};
    const FunctionCompilationTrace trace =
        hooks.TraceForwardCompilation(kSrc, "propagate_profile_probe", o2_flags, "prop_prof_o2");
    const SubfunctionBoundarySnapshot* snap = find_propagate_snap(trace);
    ASSERT_NE(snap, nullptr);

    recording_provider.seen_profiles.clear();
    const RightInverseResult boundary_res =
        recording_verifier.VerifySubfunctionBoundaryRightInverse(*snap);
    EXPECT_TRUE(boundary_res.matches) << boundary_res.diff_detail;
    ASSERT_EQ(recording_provider.seen_profiles.size(), 1u);
    EXPECT_EQ(recording_provider.seen_profiles[0].optimize_level, 2);
    EXPECT_EQ(recording_provider.seen_profiles[0].c_flags, o2_flags);

    hooks.ApplyCompilationProfile(CompilationProfile{.optimize_level = 2, .c_flags = o2_flags});
    recording_provider.seen_profiles.clear();
    const RightInverseResult stage_res =
        recording_verifier.VerifyPropagateBlockRightInverse(snap->post_state);
    EXPECT_TRUE(stage_res.matches) << stage_res.diff_detail;
    ASSERT_EQ(recording_provider.seen_profiles.size(), 1u);
    EXPECT_EQ(recording_provider.seen_profiles[0].optimize_level, 2);
    EXPECT_EQ(recording_provider.seen_profiles[0].c_flags, o2_flags);

    // Legacy 1-arg `InvertPropagateBlock(x)` virtual fallback works in both paths.
    LegacyOneArgPropagateProvider legacy_provider(strip_liveness_notes);
    RightInverseVerifier legacy_verifier(&ctx, &hooks, &legacy_provider);
    EXPECT_TRUE(legacy_verifier.VerifySubfunctionBoundaryRightInverse(*snap).matches);
    hooks.ApplyCompilationProfile(CompilationProfile{.optimize_level = 2, .c_flags = o2_flags});
    EXPECT_TRUE(legacy_verifier.VerifyPropagateBlockRightInverse(snap->post_state).matches);
    EXPECT_EQ(legacy_provider.one_arg_calls, 2);
  }

  // 2. `-O0 -mips1`: `VerifyPropagateBlockRightInverse` forwards `-O0` profile AND
  //    dispatches `stupid_life_analysis` (`toplev.c:2969-2977`) without stripping
  //    notes, passing on clean `-O0` `.05.flow` and rejecting stale `REG_DEAD` notes.
  {
    const std::vector<std::string> o0_flags = {"-O0", "-mips1"};
    const FunctionCompilationTrace trace =
        hooks.TraceForwardCompilation(kSrc, "propagate_profile_probe", o0_flags, "prop_prof_o0");
    const SubfunctionBoundarySnapshot* snap = find_propagate_snap(trace);
    ASSERT_NE(snap, nullptr);

    recording_provider.seen_profiles.clear();
    const RightInverseResult boundary_res =
        recording_verifier.VerifySubfunctionBoundaryRightInverse(*snap);
    EXPECT_TRUE(boundary_res.matches) << boundary_res.diff_detail;
    ASSERT_EQ(recording_provider.seen_profiles.size(), 1u);
    EXPECT_EQ(recording_provider.seen_profiles[0].optimize_level, 0);
    EXPECT_EQ(recording_provider.seen_profiles[0].c_flags, o0_flags);

    hooks.ApplyCompilationProfile(CompilationProfile{.optimize_level = 0, .c_flags = o0_flags});
    recording_provider.seen_profiles.clear();
    const RightInverseResult o0_pass_res =
        recording_verifier.VerifyPropagateBlockRightInverse(snap->post_state);
    EXPECT_TRUE(o0_pass_res.matches) << o0_pass_res.diff_detail;
    ASSERT_EQ(recording_provider.seen_profiles.size(), 1u);
    EXPECT_EQ(recording_provider.seen_profiles[0].optimize_level, 0);
    EXPECT_EQ(recording_provider.seen_profiles[0].c_flags, o0_flags);

    // Negative: a buggy `-O0` inverse leaving stale `REG_DEAD` notes MUST fail.
    StaleDeadNoteO0Provider stale_provider;
    RightInverseVerifier stale_verifier(&ctx, &hooks, &stale_provider);
    hooks.ApplyCompilationProfile(CompilationProfile{.optimize_level = 0, .c_flags = o0_flags});
    const RightInverseResult o0_fail_res =
        stale_verifier.VerifyPropagateBlockRightInverse(snap->post_state);
    EXPECT_FALSE(o0_fail_res.matches)
        << "VerifyPropagateBlockRightInverse at -O0 must reject stale REG_DEAD notes";
  }
}

TEST(GccContextTest, EmptyFormatERtvecAllocatesZeroLengthVectorAndSurvivesFlow) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  ctx.BeginFunction("empty_asm_operands_rtvec_test");

  Rtx asm_rtx = ctx.ParseRtx("(asm_operands/v (\"\") (\"\") 0[ ] [ ] (\"\") 1)");
  ASSERT_NE(asm_rtx, nullptr);
  ASSERT_NE(asm_rtx->fld[3].rtvec, nullptr);
  ASSERT_NE(asm_rtx->fld[4].rtvec, nullptr);
  EXPECT_EQ(asm_rtx->fld[3].rtvec->num_elem, 0);
  EXPECT_EQ(asm_rtx->fld[4].rtvec->num_elem, 0);

  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kFlow;
  pre.sideband.max_regno = 75;
  pre.sideband.pointer_regnos = {72};
  pre.rpo_blocks.resize(1);
  pre.rpo_blocks[0].id = 0;
  pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
  pre.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 72)) (const_int 1))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(parallel[ (asm_operands/v (\"\") (\"\") 0[ ] [ ] (\"\") 1) "
      "(clobber (mem:BLK (scratch))) ] )");
  pre.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 72)) (const_int 2))");
  pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
  pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  const std::vector<std::string> o2_flags = {"-O2", "-mips2"};
  const SubfunctionBoundarySnapshot snap =
      hooks.ExecuteSubfunctionBoundary(SubfunctionId::kPropagateBlock, pre, {}, 2, o2_flags, {});
  ASSERT_EQ(snap.post_state.rpo_blocks.size(), 1u);
  EXPECT_EQ(snap.post_state.rpo_blocks[0].instructions.size(), 6u);
  EXPECT_EQ(snap.post_state.rpo_blocks[0].instructions[2],
            "(parallel[ (asm_operands/v (\"\") (\"\") 0[ ] [ ] (\"\") 1) "
            "(clobber (mem:BLK (scratch))) ] )");

  ctx.BeginFunction("empty_asm_operands_flow_analysis");
  hooks.ApplyCompilationProfile(CompilationProfile{.optimize_level = 2, .c_flags = o2_flags});
  Rtx head = ctx.MaterializeFromCfg(pre);
  ASSERT_NE(head, nullptr);
  hooks.RunFlowAnalysis(head, 0);
  const RtlControlFlowGraph flow_out = ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kFlow);
  ASSERT_EQ(flow_out.rpo_blocks.size(), 1u);
  EXPECT_EQ(flow_out.rpo_blocks[0].instructions.size(), 6u);
}

TEST(GccHarnessTest, InvertFindBasicBlocksForwardsProfileAndGatesO0NoOp) {
  auto to_cse2_identity = [](const RtlControlFlowGraph& x) {
    RtlControlFlowGraph out = x;
    out.pass = RtlPassKind::kCse2;
    return out;
  };

  class RecordingFindBasicBlocksProvider final : public SubfunctionInverseProvider {
   public:
    explicit RecordingFindBasicBlocksProvider(
        std::function<RtlControlFlowGraph(const RtlControlFlowGraph&)> fn)
        : fn_(std::move(fn)) {}

    RtlControlFlowGraph InvertFindBasicBlocks(const RtlControlFlowGraph& x,
                                              const CompilationProfile& profile) const override {
      seen_profiles.push_back(profile);
      return fn_(x);
    }

    mutable std::vector<CompilationProfile> seen_profiles;

   private:
    std::function<RtlControlFlowGraph(const RtlControlFlowGraph&)> fn_;
  };

  class LegacyOneArgFindBasicBlocksProvider final : public SubfunctionInverseProvider {
   public:
    explicit LegacyOneArgFindBasicBlocksProvider(
        std::function<RtlControlFlowGraph(const RtlControlFlowGraph&)> fn)
        : fn_(std::move(fn)) {}

    RtlControlFlowGraph InvertFindBasicBlocks(const RtlControlFlowGraph& x) const override {
      ++one_arg_calls;
      return fn_(x);
    }

    mutable int one_arg_calls = 0;

   private:
    std::function<RtlControlFlowGraph(const RtlControlFlowGraph&)> fn_;
  };

  class BogusDeadBlockProvider final : public SubfunctionInverseProvider {
   public:
    RtlControlFlowGraph InvertFindBasicBlocks(
        const RtlControlFlowGraph& x, const CompilationProfile& /*profile*/) const override {
      RtlControlFlowGraph out = x;
      out.pass = RtlPassKind::kCse2;
      if (!out.rpo_blocks.empty()) {
        out.rpo_blocks.back().has_trailing_barrier = true;
      }
      RtlBasicBlock dead_blk;
      dead_blk.id = static_cast<uint32_t>(out.rpo_blocks.size());
      dead_blk.AddPatternOnly("(set (reg:SI 72) (const_int 1234))");
      dead_blk.AddPatternOnly("(use (reg:SI 72))");
      out.rpo_blocks.push_back(std::move(dead_blk));
      return out;
    }
  };

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  RecordingFindBasicBlocksProvider recording_provider(to_cse2_identity);
  RightInverseVerifier recording_verifier(&ctx, &hooks, &recording_provider);

  static constexpr std::string_view kSrc = R"c(
int find_bb_profile_probe(int a, int b) {
  if (a > 0) {
    return a + b;
  }
  return a - b;
}
)c";

  auto find_fbb_snap = [](const FunctionCompilationTrace& trace) {
    for (const SubfunctionBoundarySnapshot& s : trace.subfunction_snapshots) {
      if (s.subfunction_id == SubfunctionId::kFindBasicBlocks) {
        return &s;
      }
    }
    return static_cast<const SubfunctionBoundarySnapshot*>(nullptr);
  };

  // Explicit 2-block CFG whose second block is unreachable after a `return` + `BARRIER`.
  RtlControlFlowGraph unreach_cfg;
  unreach_cfg.pass = RtlPassKind::kFlow;
  unreach_cfg.sideband.max_regno = 76;
  unreach_cfg.rpo_blocks.resize(2);
  unreach_cfg.rpo_blocks[0].id = 0;
  unreach_cfg.rpo_blocks[0].has_trailing_barrier = true;
  unreach_cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
  unreach_cfg.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  unreach_cfg.rpo_blocks[1].id = 1;
  unreach_cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 72) (const_int 99))");
  unreach_cfg.rpo_blocks[1].AddPatternOnly("(use (reg:SI 72))");

  // 1. `-O2 -mips3`: both `VerifySubfunctionBoundaryRightInverse(kFindBasicBlocks)` and
  //    `VerifyFindBasicBlocksRightInverse` forward the exact `CompilationProfile`,
  //    legacy 1-arg fallback works in both paths, and `RunFindBasicBlocks()` executes
  //    (rejecting an out-of-image unreachable block under an identity inverse).
  {
    const std::vector<std::string> o2_flags = {"-O2", "-mips3"};
    const FunctionCompilationTrace trace =
        hooks.TraceForwardCompilation(kSrc, "find_bb_profile_probe", o2_flags, "fbb_prof_o2");
    const SubfunctionBoundarySnapshot* snap = find_fbb_snap(trace);
    ASSERT_NE(snap, nullptr);

    recording_provider.seen_profiles.clear();
    const RightInverseResult boundary_res =
        recording_verifier.VerifySubfunctionBoundaryRightInverse(*snap);
    EXPECT_TRUE(boundary_res.matches) << boundary_res.diff_detail;
    ASSERT_EQ(recording_provider.seen_profiles.size(), 1u);
    EXPECT_EQ(recording_provider.seen_profiles[0].optimize_level, 2);
    EXPECT_EQ(recording_provider.seen_profiles[0].c_flags, o2_flags);

    hooks.ApplyCompilationProfile(CompilationProfile{.optimize_level = 2, .c_flags = o2_flags});
    recording_provider.seen_profiles.clear();
    const RightInverseResult direct_res =
        recording_verifier.VerifyFindBasicBlocksRightInverse(snap->post_state);
    EXPECT_TRUE(direct_res.matches) << direct_res.diff_detail;
    ASSERT_EQ(recording_provider.seen_profiles.size(), 1u);
    EXPECT_EQ(recording_provider.seen_profiles[0].optimize_level, 2);
    EXPECT_EQ(recording_provider.seen_profiles[0].c_flags, o2_flags);

    // Legacy 1-arg `InvertFindBasicBlocks(x)` virtual fallback works in both paths.
    LegacyOneArgFindBasicBlocksProvider legacy_provider(to_cse2_identity);
    RightInverseVerifier legacy_verifier(&ctx, &hooks, &legacy_provider);
    EXPECT_TRUE(legacy_verifier.VerifySubfunctionBoundaryRightInverse(*snap).matches);
    hooks.ApplyCompilationProfile(CompilationProfile{.optimize_level = 2, .c_flags = o2_flags});
    EXPECT_TRUE(legacy_verifier.VerifyFindBasicBlocksRightInverse(snap->post_state).matches);
    EXPECT_EQ(legacy_provider.one_arg_calls, 2);

    // Negative `-O2`: an out-of-image target CFG containing an unreachable block MUST
    // fail under an identity inverse because `RunFindBasicBlocks()` prunes block 1.
    hooks.ApplyCompilationProfile(CompilationProfile{.optimize_level = 2, .c_flags = o2_flags});
    const RightInverseResult o2_unreach_res =
        recording_verifier.VerifyFindBasicBlocksRightInverse(unreach_cfg);
    EXPECT_FALSE(o2_unreach_res.matches)
        << "VerifyFindBasicBlocksRightInverse at -O2 must execute RunFindBasicBlocks and reject "
           "out-of-image unreachable blocks";
  }

  // 2. `-O0 -mips1`: both paths forward `-O0`, skip `RunFindBasicBlocks` matching
  //    `toplev.c:2954-2984` & `function_hooks.cc:7298` (unreachable blocks survive!),
  //    and reject a buggy inverse that injects an extra synthetic dead block.
  {
    const std::vector<std::string> o0_flags = {"-O0", "-mips1"};
    const FunctionCompilationTrace trace =
        hooks.TraceForwardCompilation(kSrc, "find_bb_profile_probe", o0_flags, "fbb_prof_o0");
    const SubfunctionBoundarySnapshot* snap = find_fbb_snap(trace);
    ASSERT_NE(snap, nullptr);

    recording_provider.seen_profiles.clear();
    const RightInverseResult boundary_res =
        recording_verifier.VerifySubfunctionBoundaryRightInverse(*snap);
    EXPECT_TRUE(boundary_res.matches) << boundary_res.diff_detail;
    ASSERT_EQ(recording_provider.seen_profiles.size(), 1u);
    EXPECT_EQ(recording_provider.seen_profiles[0].optimize_level, 0);
    EXPECT_EQ(recording_provider.seen_profiles[0].c_flags, o0_flags);

    hooks.ApplyCompilationProfile(CompilationProfile{.optimize_level = 0, .c_flags = o0_flags});
    recording_provider.seen_profiles.clear();
    const RightInverseResult direct_res =
        recording_verifier.VerifyFindBasicBlocksRightInverse(snap->post_state);
    EXPECT_TRUE(direct_res.matches) << direct_res.diff_detail;
    ASSERT_EQ(recording_provider.seen_profiles.size(), 1u);
    EXPECT_EQ(recording_provider.seen_profiles[0].optimize_level, 0);
    EXPECT_EQ(recording_provider.seen_profiles[0].c_flags, o0_flags);

    // Positive `-O0` unreachable-block survival in both boundary and direct paths.
    const SubfunctionBoundarySnapshot o0_unreach_snap = hooks.ExecuteSubfunctionBoundary(
        SubfunctionId::kFindBasicBlocks, unreach_cfg, {}, 0, o0_flags, {});
    ASSERT_EQ(o0_unreach_snap.post_state.rpo_blocks.size(), 2u);

    recording_provider.seen_profiles.clear();
    const RightInverseResult o0_unreach_boundary =
        recording_verifier.VerifySubfunctionBoundaryRightInverse(o0_unreach_snap);
    EXPECT_TRUE(o0_unreach_boundary.matches) << o0_unreach_boundary.diff_detail;
    ASSERT_EQ(recording_provider.seen_profiles.size(), 1u);
    EXPECT_EQ(recording_provider.seen_profiles[0].optimize_level, 0);

    hooks.ApplyCompilationProfile(CompilationProfile{.optimize_level = 0, .c_flags = o0_flags});
    recording_provider.seen_profiles.clear();
    const RightInverseResult o0_unreach_direct =
        recording_verifier.VerifyFindBasicBlocksRightInverse(o0_unreach_snap.post_state);
    EXPECT_TRUE(o0_unreach_direct.matches) << o0_unreach_direct.diff_detail;
    ASSERT_EQ(recording_provider.seen_profiles.size(), 1u);
    EXPECT_EQ(recording_provider.seen_profiles[0].optimize_level, 0);

    // Negative `-O0`: injecting a bogus unreachable block MUST fail in both paths
    // because `-O0` does not run `find_basic_blocks` to prune it.
    BogusDeadBlockProvider bogus_provider;
    RightInverseVerifier bogus_verifier(&ctx, &hooks, &bogus_provider);
    EXPECT_FALSE(bogus_verifier.VerifySubfunctionBoundaryRightInverse(*snap).matches)
        << "VerifySubfunctionBoundaryRightInverse at -O0 must reject injected dead blocks";
    hooks.ApplyCompilationProfile(CompilationProfile{.optimize_level = 0, .c_flags = o0_flags});
    EXPECT_FALSE(bogus_verifier.VerifyFindBasicBlocksRightInverse(snap->post_state).matches)
        << "VerifyFindBasicBlocksRightInverse at -O0 must reject injected dead blocks";
  }
}

std::string ExpandAstBodyToRtlDump(GccContext& ctx, const FunctionDeclaration& fn,
                                   bool declare_body_locals = true) {
  ctx.BeginFunctionFromAst(fn, /*run_expand_function_start=*/true, declare_body_locals);
  ctx.ExpandCStatement(fn.Body());
  return ctx.DumpInsnChain();
}

TEST(GccContextAstLoweringTest, RecordUnionNestedSelfRefPackedBitfieldsAndBlkMode) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}});

  // 1. Nested anonymous struct inside tagged struct:
  //    struct Outer { u8 tag; struct { s16 lo; s16 hi; } inner; s32 tail; };
  auto inner_rec = std::make_shared<CRecordType>(CRecordType{
      .tag = "",
      .is_union = false,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "lo", .type = CType::S16()},
              CRecordField{.name = "hi", .type = CType::S16()},
          },
  });
  auto outer_rec = std::make_shared<CRecordType>(CRecordType{
      .tag = "Outer",
      .is_union = false,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "tag", .type = CType::U8()},
              CRecordField{.name = "inner", .type = CType::Record(inner_rec)},
              CRecordField{.name = "tail", .type = CType::S32()},
          },
  });
  {
    auto body = std::make_unique<CompoundStatement>();
    auto sum_lo_hi = CExpression::Binary(
        "+",
        CExpression::MemberAccess(
            CExpression::MemberAccess(CExpression::Identifier("o"), "inner", /*is_arrow=*/true),
            "lo", /*is_arrow=*/false),
        CExpression::MemberAccess(
            CExpression::MemberAccess(CExpression::Identifier("o"), "inner", /*is_arrow=*/true),
            "hi", /*is_arrow=*/false));
    auto sum_all = CExpression::Binary(
        "+",
        CExpression::Binary(
            "+", CExpression::MemberAccess(CExpression::Identifier("o"), "tag", /*is_arrow=*/true),
            std::move(sum_lo_hi)),
        CExpression::MemberAccess(CExpression::Identifier("o"), "tail", /*is_arrow=*/true));
    body->AddStatement(CStatement::Return(std::move(sum_all)));
    FunctionDeclaration fn(CType::S32(), "read_outer", {{CType::Record(outer_rec, 1), "o"}},
                           std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    EXPECT_TRUE(absl::StrContains(dump, "mem/s:QI")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "mem/s:HI")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "(const_int 2)")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "(const_int 4)")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "(const_int 8)")) << dump;
  }

  // 2. Union overlay (`UNION_TYPE`): `i` and `f` share offset 0, `bytes[2]` is offset +2.
  auto overlay_rec = std::make_shared<CRecordType>(CRecordType{
      .tag = "Overlay",
      .is_union = true,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "i", .type = CType::S32()},
              CRecordField{.name = "f", .type = CType::F32()},
              CRecordField{.name = "bytes", .type = CType::U8(), .array_dimensions = {4}},
          },
  });
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=", CExpression::MemberAccess(CExpression::Identifier("u"), "f", /*is_arrow=*/true),
        CExpression::Float(2.5, /*is_float=*/true))));
    body->AddStatement(CStatement::Return(CExpression::Binary(
        "+", CExpression::MemberAccess(CExpression::Identifier("u"), "i", /*is_arrow=*/true),
        CExpression::ArrayIndex(
            CExpression::MemberAccess(CExpression::Identifier("u"), "bytes", /*is_arrow=*/true),
            CExpression::Integer(2)))));
    FunctionDeclaration fn(CType::S32(), "read_union", {{CType::Record(overlay_rec, 1), "u"}},
                           std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    EXPECT_TRUE(absl::StrContains(dump, "mem/s:SF")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "mem/s:SI")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "mem/s:QI")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "(const_int 2)")) << dump;
  }

  // 3. Self-referential struct `struct Node { s32 val; struct Node* next; }`.
  auto node_rec = std::make_shared<CRecordType>(CRecordType{
      .tag = "Node",
      .is_union = false,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "val", .type = CType::S32()},
              CRecordField{.name = "next", .type = CType{"struct Node", false, 1}},
          },
  });
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::Return(CExpression::MemberAccess(
        CExpression::MemberAccess(CExpression::Identifier("head"), "next", /*is_arrow=*/true),
        "val", /*is_arrow=*/true)));
    FunctionDeclaration fn(CType::S32(), "next_val", {{CType::Record(node_rec, 1), "head"}},
                           std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    EXPECT_TRUE(absl::StrContains(dump, "(const_int 4)")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "mem/s:SI")) << dump;
  }

  // 4. Packed vs natural alignment (`{ u8 tag; s32 word; }`).
  auto natural_rec = std::make_shared<CRecordType>(CRecordType{
      .tag = "NaturalPair",
      .is_union = false,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "tag", .type = CType::U8()},
              CRecordField{.name = "word", .type = CType::S32()},
          },
  });
  auto packed_rec = std::make_shared<CRecordType>(CRecordType{
      .tag = "PackedPair",
      .is_union = false,
      .is_packed = true,
      .fields =
          {
              CRecordField{.name = "tag", .type = CType::U8()},
              CRecordField{.name = "word", .type = CType::S32()},
          },
  });
  {
    auto make_word_reader = [](const std::string& name,
                               const std::shared_ptr<const CRecordType>& rec) {
      auto body = std::make_unique<CompoundStatement>();
      body->AddStatement(CStatement::Return(
          CExpression::MemberAccess(CExpression::Identifier("p"), "word", /*is_arrow=*/true)));
      return FunctionDeclaration(CType::S32(), name, {{CType::Record(rec, 1), "p"}},
                                 std::move(body));
    };
    const std::string natural_dump =
        ExpandAstBodyToRtlDump(ctx, make_word_reader("read_natural", natural_rec));
    const std::string packed_dump =
        ExpandAstBodyToRtlDump(ctx, make_word_reader("read_packed", packed_rec));
    EXPECT_TRUE(absl::StrContains(natural_dump, "(const_int 4)")) << natural_dump;
    EXPECT_FALSE(absl::StrContains(packed_dump, "(const_int 4)")) << packed_dump;
    EXPECT_TRUE(absl::StrContains(packed_dump, "(const_int 1)") ||
                absl::StrContains(packed_dump, "mem/s:BLK"))
        << packed_dump;
  }

  // 5. Bitfields: unsigned `a:3`, signed `b:5`, unnamed `:0` alignment padding, `c:4`.
  auto bits_rec = std::make_shared<CRecordType>(CRecordType{
      .tag = "Bits",
      .is_union = false,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "a", .type = CType::U32(), .bitfield_width = 3},
              CRecordField{.name = "b", .type = CType::S32(), .bitfield_width = 5},
              CRecordField{.name = "", .type = CType::U32(), .bitfield_width = 0},
              CRecordField{.name = "c", .type = CType::U32(), .bitfield_width = 4},
          },
  });
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=", CExpression::MemberAccess(CExpression::Identifier("bf"), "b", /*is_arrow=*/true),
        CExpression::Identifier("v"))));
    auto sum = CExpression::Binary(
        "+",
        CExpression::Binary(
            "+", CExpression::MemberAccess(CExpression::Identifier("bf"), "a", /*is_arrow=*/true),
            CExpression::MemberAccess(CExpression::Identifier("bf"), "b", /*is_arrow=*/true)),
        CExpression::MemberAccess(CExpression::Identifier("bf"), "c", /*is_arrow=*/true));
    body->AddStatement(CStatement::Return(std::move(sum)));
    FunctionDeclaration fn(CType::S32(), "rw_bits",
                           {{CType::Record(bits_rec, 1), "bf"}, {CType::S32(), "v"}},
                           std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    // `:0` unnamed padding pushes `c` into the next 4-byte word at offset `+4`.
    EXPECT_TRUE(absl::StrContains(dump, "(const_int 4)")) << dump;
    // Signed bitfield `b` requires arithmetic right shift (`ashiftrt`) or `sign_extract`.
    EXPECT_TRUE(absl::StrContains(dump, "ashiftrt") || absl::StrContains(dump, "sign_extract"))
        << dump;
    // Unsigned bitfields `a`/`c` use `lshiftrt` or `zero_extract`.
    EXPECT_TRUE(absl::StrContains(dump, "lshiftrt") || absl::StrContains(dump, "zero_extract"))
        << dump;
  }

  // 6. Anonymous shared `CRecordType` 24-byte `BLKmode` copy (`*dst = *src` and `local = *src`).
  auto big_rec = std::make_shared<CRecordType>(CRecordType{
      .tag = "",
      .is_union = false,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "a", .type = CType::S32()},
              CRecordField{.name = "b", .type = CType::S32()},
              CRecordField{.name = "c", .type = CType::S32()},
              CRecordField{.name = "d", .type = CType::S32()},
              CRecordField{.name = "e", .type = CType::S32()},
              CRecordField{.name = "f", .type = CType::S32()},
          },
  });
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::VariableDeclaration(CType::Record(big_rec), "local"));
    body->AddStatement(CStatement::Expression(
        CExpression::Assignment("=", CExpression::Unary("*", CExpression::Identifier("dst")),
                                CExpression::Unary("*", CExpression::Identifier("src")))));
    body->AddStatement(CStatement::Expression(
        CExpression::Assignment("=", CExpression::Identifier("local"),
                                CExpression::Unary("*", CExpression::Identifier("src")))));
    body->AddStatement(CStatement::Return(
        CExpression::MemberAccess(CExpression::Identifier("local"), "f", /*is_arrow=*/false)));
    FunctionDeclaration fn(CType::S32(), "copy_big",
                           {{CType::Record(big_rec, 1), "dst"}, {CType::Record(big_rec, 1), "src"}},
                           std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    // `local.f` is at offset +20 inside the stack-allocated `BLKmode` local (`virtual-stack-vars`
    // = reg 69), and both 24-byte struct copies emit `mem:BLK` `movstrsi` blocks.
    EXPECT_TRUE(absl::StrContains(dump, "(const_int 20)")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "(reg:SI 69)")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "mem:BLK")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "(use (const_int 24))")) << dump;
  }
}

TEST(GccContextAstLoweringTest, ComponentRefReadWriteCompoundAndAddressOf) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}});

  auto point_rec = std::make_shared<CRecordType>(CRecordType{
      .tag = "Point",
      .is_union = false,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "x", .type = CType::S32()},
              CRecordField{.name = "y", .type = CType::S32()},
          },
  });

  // Local `Point pt`: `.x = a; .y = b; .x += 5; s32* py = &pt.y; return pt.x + *py;`
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::VariableDeclaration(CType::Record(point_rec), "pt"));
    body->AddStatement(CStatement::VariableDeclaration(CType::S32().MakePointer(), "py"));
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=", CExpression::MemberAccess(CExpression::Identifier("pt"), "x", false),
        CExpression::Identifier("a"))));
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=", CExpression::MemberAccess(CExpression::Identifier("pt"), "y", false),
        CExpression::Identifier("b"))));
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "+=", CExpression::MemberAccess(CExpression::Identifier("pt"), "x", false),
        CExpression::Integer(5))));
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=", CExpression::Identifier("py"),
        CExpression::Unary("&",
                           CExpression::MemberAccess(CExpression::Identifier("pt"), "y", false)))));
    body->AddStatement(CStatement::Return(CExpression::Binary(
        "+", CExpression::MemberAccess(CExpression::Identifier("pt"), "x", false),
        CExpression::Unary("*", CExpression::Identifier("py")))));
    FunctionDeclaration fn(CType::S32(), "local_point_ops",
                           {{CType::S32(), "a"}, {CType::S32(), "b"}}, std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    // `&pt.y` forces `pt` onto the stack (`virtual-stack-vars` = reg 69).
    EXPECT_TRUE(absl::StrContains(dump, "(reg:SI 69)")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "(const_int 5)")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "(const_int 4)")) << dump;
  }

  // Pointer `Point* p`: `p->x += p->y; return &p->y;`
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "+=", CExpression::MemberAccess(CExpression::Identifier("p"), "x", true),
        CExpression::MemberAccess(CExpression::Identifier("p"), "y", true))));
    body->AddStatement(CStatement::Return(CExpression::Unary(
        "&", CExpression::MemberAccess(CExpression::Identifier("p"), "y", true))));
    FunctionDeclaration fn(CType::S32().MakePointer(), "ptr_point_addr",
                           {{CType::Record(point_rec, 1), "p"}}, std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    EXPECT_TRUE(absl::StrContains(dump, "mem/s:SI")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "(plus:SI")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "(const_int 4)")) << dump;
  }
}

TEST(GccContextAstLoweringTest, IndirectRefAndVolatileQualifiers) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}});

  // 1. `volatile u32* hw`: `*hw = v; return *hw;` emits `mem/v:SI` on store and load.
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::Expression(
        CExpression::Assignment("=", CExpression::Unary("*", CExpression::Identifier("hw")),
                                CExpression::Identifier("v"))));
    body->AddStatement(CStatement::Return(CExpression::Unary("*", CExpression::Identifier("hw"))));
    FunctionDeclaration fn(CType::U32(), "rw_volatile_ptr",
                           {{CType::U32().MakeVolatile().MakePointer(), "hw"}, {CType::U32(), "v"}},
                           std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    EXPECT_TRUE(absl::StrContains(dump, "mem/v:SI")) << dump;
  }

  // 2. `const volatile u32* ro_hw`: preserves `/v` despite `const`.
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(
        CStatement::Return(CExpression::Unary("*", CExpression::Identifier("ro_hw"))));
    FunctionDeclaration fn(CType::U32(), "read_const_volatile_ptr",
                           {{CType::U32().MakeConst().MakeVolatile().MakePointer(), "ro_hw"}},
                           std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    EXPECT_TRUE(absl::StrContains(dump, "mem/v/u:SI")) << dump;
  }

  // 3. Contrast negative check: non-volatile `u32* normal` must NOT emit `mem/v`.
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(
        CStatement::Return(CExpression::Unary("*", CExpression::Identifier("normal"))));
    FunctionDeclaration fn(CType::U32(), "read_normal_ptr",
                           {{CType::U32().MakePointer(), "normal"}}, std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    EXPECT_TRUE(absl::StrContains(dump, "mem:SI")) << dump;
    EXPECT_FALSE(absl::StrContains(dump, "mem/v")) << dump;
  }

  // 4. Struct with volatile field (`status` has `/v`, `data` does not; local forced to stack).
  auto hw_reg = std::make_shared<CRecordType>(CRecordType{
      .tag = "HwReg",
      .is_union = false,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "status", .type = CType::U32().MakeVolatile()},
              CRecordField{.name = "data", .type = CType::U32()},
          },
  });
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::VariableDeclaration(CType::Record(hw_reg), "local"));
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=", CExpression::MemberAccess(CExpression::Identifier("local"), "status", false),
        CExpression::MemberAccess(CExpression::Identifier("reg"), "status", true))));
    body->AddStatement(CStatement::Return(CExpression::Binary(
        "+", CExpression::MemberAccess(CExpression::Identifier("local"), "status", false),
        CExpression::MemberAccess(CExpression::Identifier("reg"), "data", true))));
    FunctionDeclaration fn(CType::U32(), "hw_reg_ops", {{CType::Record(hw_reg, 1), "reg"}},
                           std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    EXPECT_TRUE(absl::StrContains(dump, "mem/s/v:SI")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "mem/s:SI")) << dump;
    // `C_TYPE_FIELDS_VOLATILE` forces `local` onto the stack (`virtual-stack-vars` = reg 69).
    EXPECT_TRUE(absl::StrContains(dump, "(mem/s/v:SI (reg:SI 69))")) << dump;
  }

  // 5. Volatile local scalar forced onto stack (`mem/v:SI` on `virtual-stack-vars` = reg 69).
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::VariableDeclaration(CType::S32().MakeVolatile(), "v",
                                                       CExpression::Identifier("a")));
    body->AddStatement(CStatement::Return(CExpression::Identifier("v")));
    FunctionDeclaration fn(CType::S32(), "volatile_local", {{CType::S32(), "a"}}, std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    EXPECT_TRUE(absl::StrContains(dump, "(mem/v:SI (reg:SI 69))")) << dump;
  }

  // 6. Volatile local array `volatile u32 buf[4]` via BOTH `CType::array_dimensions` AND
  //    legacy `VariableDeclarationStatement::ArraySize()`.
  for (bool use_legacy_array_size : {false, true}) {
    auto body = std::make_unique<CompoundStatement>();
    CType buf_type = CType::U32().MakeVolatile();
    std::optional<size_t> legacy_size;
    if (use_legacy_array_size) {
      legacy_size = 4;
    } else {
      buf_type.array_dimensions = {4};
    }
    body->AddStatement(CStatement::VariableDeclaration(buf_type, "buf", nullptr, legacy_size));
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=",
        CExpression::ArrayIndex(CExpression::Identifier("buf"), CExpression::Identifier("idx")),
        CExpression::Identifier("val"))));
    body->AddStatement(CStatement::Return(
        CExpression::ArrayIndex(CExpression::Identifier("buf"), CExpression::Identifier("idx"))));
    FunctionDeclaration fn(CType::U32(), use_legacy_array_size ? "vol_arr_legacy" : "vol_arr_dims",
                           {{CType::S32(), "idx"}, {CType::U32(), "val"}}, std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    EXPECT_TRUE(absl::StrContains(dump, "mem/s/v:SI") || absl::StrContains(dump, "mem/v:SI"))
        << "use_legacy_array_size=" << use_legacy_array_size << "\n"
        << dump;
  }

  // 7. External volatile global (`g_hw_ctrl`) emits `mem/v:SI` on `symbol_ref`.
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(
        CStatement::Return(CExpression::Identifier("g_hw_ctrl", CType::U32().MakeVolatile())));
    FunctionDeclaration fn(CType::U32(), "read_ext_vol", {}, std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    EXPECT_TRUE(absl::StrContains(dump, "mem/v:SI")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "g_hw_ctrl")) << dump;
  }
}

TEST(GccContextAstLoweringTest, DiModeArithmeticLiteralsAndComparisons) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}});

  // s64 & u64 ops + 64-bit LL/ULL/negative-LL literals + signed vs unsigned shift/compare.
  auto body = std::make_unique<CompoundStatement>();
  body->AddStatement(CStatement::VariableDeclaration(
      CType::S64(), "x",
      CExpression::Binary(
          "+", CExpression::Identifier("a"),
          CExpression::Integer(0x100000005LL, /*is_hex=*/true, /*is_unsigned=*/false,
                               /*is_long_long=*/true))));
  body->AddStatement(CStatement::Expression(CExpression::Assignment(
      "-=", CExpression::Identifier("x"),
      CExpression::Integer(-10000000000LL, /*is_hex=*/false, /*is_unsigned=*/false,
                           /*is_long_long=*/true))));
  body->AddStatement(CStatement::VariableDeclaration(
      CType::U64(), "y",
      CExpression::Binary(
          "^", CExpression::Identifier("u"),
          CExpression::Integer(static_cast<int64_t>(0x00ff00ff55aa55aaULL), /*is_hex=*/true,
                               /*is_unsigned=*/true, /*is_long_long=*/true))));
  body->AddStatement(CStatement::Expression(CExpression::Assignment(
      "=", CExpression::Identifier("y"),
      CExpression::Binary(">>", CExpression::Identifier("y"), CExpression::Integer(33)))));
  body->AddStatement(CStatement::Expression(CExpression::Assignment(
      "=", CExpression::Identifier("x"),
      CExpression::Binary(">>", CExpression::Identifier("x"), CExpression::Integer(5)))));
  body->AddStatement(CStatement::If(
      CExpression::Binary("<", CExpression::Identifier("x"),
                          CExpression::Integer(0, false, false, true)),
      CStatement::Return(CExpression::Cast(CType::S64(), CExpression::Identifier("y")))));
  body->AddStatement(CStatement::If(CExpression::Binary(">", CExpression::Identifier("y"),
                                                        CExpression::Integer(0, false, true, true)),
                                    CStatement::Return(CExpression::Identifier("x"))));
  body->AddStatement(CStatement::Return(CExpression::Integer(0, false, false, true)));

  FunctionDeclaration fn(CType::S64(), "di_ops", {{CType::S64(), "a"}, {CType::U64(), "u"}},
                         std::move(body));
  const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
  EXPECT_TRUE(absl::StrContains(dump, ":DI")) << dump;
  // Exact 64-bit constant words:
  //   0x100000005LL        -> (const_double (const_int 0) 5 1)
  //   -= -10000000000LL    -> += 10000000000LL -> (const_double (const_int 0) 1410065408 2)
  //   0x00ff00ff55aa55aaULL -> (const_double (const_int 0) 1437226410 16711935)
  EXPECT_TRUE(absl::StrContains(dump, "(const_double (const_int 0) 5 1)")) << dump;
  EXPECT_TRUE(absl::StrContains(dump, "(const_double (const_int 0) 1410065408 2)")) << dump;
  EXPECT_TRUE(absl::StrContains(dump, "(const_double (const_int 0) 1437226410 16711935)")) << dump;
  // Signed `s64 >> 5` -> `ashiftrt:DI`, unsigned `u64 >> 33` -> `lshiftrt:DI`.
  EXPECT_TRUE(absl::StrContains(dump, "ashiftrt:DI")) << dump;
  EXPECT_TRUE(absl::StrContains(dump, "lshiftrt:DI")) << dump;
}

TEST(GccContextAstLoweringTest, SfModeFloatLiteralTruncationAndUnaryPlus) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}});

  // Compare `1.1f` (`SFmode`, truncated via `real_value_truncate(kSfMode, 1.1)`) against `1.1`
  // (`DFmode`). Also verify unary `+` on `s8` promotes cleanly without crashing.
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::Return(CExpression::Binary(
        "+", CExpression::Identifier("x"), CExpression::Float(1.1, /*is_float=*/true))));
    FunctionDeclaration fn(CType::F32(), "add_f32_lit", {{CType::F32(), "x"}}, std::move(body));
    const std::string sf_dump = ExpandAstBodyToRtlDump(ctx, fn);
    // IEEE-754 single-precision truncation of 1.1 widened to double is 0x3ff19999a0000000
    // (low=-1610612736, high=1072798105), distinct from double 1.1 (0x3ff199999999999a).
    EXPECT_TRUE(
        absl::StrContains(sf_dump, "(const_double:SF (const_int 0) -1610612736 1072798105)"))
        << sf_dump;
  }
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::Return(CExpression::Binary(
        "+", CExpression::Identifier("x"), CExpression::Float(1.1, /*is_float=*/false))));
    FunctionDeclaration fn(CType::F64(), "add_f64_lit", {{CType::F64(), "x"}}, std::move(body));
    const std::string df_dump = ExpandAstBodyToRtlDump(ctx, fn);
    EXPECT_TRUE(
        absl::StrContains(df_dump, "(const_double:DF (const_int 0) -1717986918 1072798105)"))
        << df_dump;
  }
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::Return(
        CExpression::Unary("+", CExpression::Identifier("c"), /*is_prefix=*/true)));
    FunctionDeclaration fn(CType::S32(), "unary_plus_s8", {{CType::S8(), "c"}}, std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    EXPECT_TRUE(absl::StrContains(dump, "reg/i:SI 2 v0")) << dump;
  }
}

TEST(GccContextAstLoweringTest, PostAndPreIncDecAcrossScalarsPointersStructsAndVolatile) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}});

  auto pair_rec = std::make_shared<CRecordType>(CRecordType{
      .tag = "IncPair",
      .is_union = false,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "a", .type = CType::S32()},
              CRecordField{.name = "count", .type = CType::S32()},
          },
  });

  // 1. Pointer stride `p++` on 8-byte `struct IncPair*` increments by 8, and `p->count++`
  //    updates offset +4 with `/s`.
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::VariableDeclaration(
        CType::S32(), "old_c",
        CExpression::Unary("++",
                           CExpression::MemberAccess(CExpression::Identifier("p"), "count", true),
                           /*is_prefix=*/false)));
    body->AddStatement(CStatement::Expression(
        CExpression::Unary("++", CExpression::Identifier("p"), /*is_prefix=*/false)));
    body->AddStatement(CStatement::Return(
        CExpression::Binary("+", CExpression::Identifier("old_c"),
                            CExpression::MemberAccess(CExpression::Identifier("p"), "a", true))));
    FunctionDeclaration fn(CType::S32(), "inc_struct_ptr", {{CType::Record(pair_rec, 1), "p"}},
                           std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    EXPECT_TRUE(absl::StrContains(dump, "(const_int 8)")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "(const_int 4)")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "mem/s:SI")) << dump;
  }

  // 2. `*dst++ = *src++` and volatile `(*hw)++` plus scalar `x++` / `++x`.
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=",
        CExpression::Unary("*", CExpression::Unary("++", CExpression::Identifier("dst"), false)),
        CExpression::Unary("*", CExpression::Unary("++", CExpression::Identifier("src"), false)))));
    body->AddStatement(CStatement::VariableDeclaration(
        CType::U32(), "prev_hw",
        CExpression::Unary("++", CExpression::Unary("*", CExpression::Identifier("hw")),
                           /*is_prefix=*/false)));
    body->AddStatement(CStatement::VariableDeclaration(
        CType::S32(), "s_post",
        CExpression::Unary("++", CExpression::Identifier("x"), /*is_prefix=*/false)));
    body->AddStatement(CStatement::VariableDeclaration(
        CType::S32(), "s_pre",
        CExpression::Unary("--", CExpression::Identifier("x"), /*is_prefix=*/true)));
    body->AddStatement(CStatement::Return(CExpression::Binary(
        "+", CExpression::Cast(CType::S32(), CExpression::Identifier("prev_hw")),
        CExpression::Binary("+", CExpression::Identifier("s_post"),
                            CExpression::Identifier("s_pre")))));
    FunctionDeclaration fn(CType::S32(), "inc_deref_and_vol",
                           {{CType::S32().MakePointer(), "dst"},
                            {CType::S32().MakePointer(), "src"},
                            {CType::U32().MakeVolatile().MakePointer(), "hw"},
                            {CType::S32(), "x"}},
                           std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    EXPECT_TRUE(absl::StrContains(dump, "(const_int 4)")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "mem/v:SI")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "(const_int -1)")) << dump;
  }
}

TEST(GccContextAstLoweringTest, CompoundExprSideEffectsAndPureLhsElision) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}});

  // Side-effecting LHS `(x = a + 1, x * 2)` keeps both the assignment and multiply.
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::VariableDeclaration(CType::S32(), "x"));
    body->AddStatement(CStatement::Return(CExpression::Binary(
        ",",
        CExpression::Assignment(
            "=", CExpression::Identifier("x"),
            CExpression::Binary("+", CExpression::Identifier("a"), CExpression::Integer(1))),
        CExpression::Binary("*", CExpression::Identifier("x"), CExpression::Integer(2)))));
    FunctionDeclaration fn(CType::S32(), "comma_side_effect", {{CType::S32(), "a"}},
                           std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    EXPECT_TRUE(absl::StrContains(dump, "(plus:SI")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "ashift:SI") || absl::StrContains(dump, "mult:SI")) << dump;
  }

  // Pure LHS `(a + 123, b)` is elided by `build_compound_expr` (`c-typeck.c:3958-3996`).
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::Return(CExpression::Binary(
        ",", CExpression::Binary("+", CExpression::Identifier("a"), CExpression::Integer(123)),
        CExpression::Identifier("b"))));
    FunctionDeclaration fn(CType::S32(), "comma_pure_lhs",
                           {{CType::S32(), "a"}, {CType::S32(), "b"}}, std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    EXPECT_FALSE(absl::StrContains(dump, "(const_int 123)")) << dump;
  }
}

TEST(GccContextAstLoweringTest, RegisterAsmLocalVariablePinsHardRegister) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}});

  // Test both top-level pre-declared (`declare_body_locals=true`) and nested-block `register asm`.
  auto body = std::make_unique<CompoundStatement>();
  body->AddStatement(CStatement::VariableDeclaration(
      CType::S32(), "s0_val",
      CExpression::Binary("+", CExpression::Identifier("a"), CExpression::Integer(1)),
      /*array_size=*/std::nullopt, /*register_annotation=*/"$16"));
  auto inner = std::make_unique<CompoundStatement>();
  inner->AddStatement(CStatement::VariableDeclaration(
      CType::S32(), "s1_val",
      CExpression::Binary("+", CExpression::Identifier("s0_val"), CExpression::Integer(2)),
      /*array_size=*/std::nullopt, /*register_annotation=*/"$17"));
  inner->AddStatement(CStatement::Expression(CExpression::Assignment(
      "=", CExpression::Identifier("s0_val"), CExpression::Identifier("s1_val"))));
  body->AddStatement(std::move(inner));
  body->AddStatement(CStatement::Return(CExpression::Identifier("s0_val")));

  FunctionDeclaration fn(CType::S32(), "reg_asm_local", {{CType::S32(), "a"}}, std::move(body));
  const std::string dump = ExpandAstBodyToRtlDump(ctx, fn, /*declare_body_locals=*/true);
  EXPECT_TRUE(absl::StrContains(dump, "(reg/v:SI 16 s0)")) << dump;
  EXPECT_TRUE(absl::StrContains(dump, "(reg/v:SI 17 s1)")) << dump;
}

TEST(GccContextAstLoweringTest, NestedCompoundStatementShadowingRestoresOuterDecl) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}});

  // s32 x = 10; s32 out = 0; { s32 x = 20; out = x; } out += x; return out;
  auto body = std::make_unique<CompoundStatement>();
  body->AddStatement(CStatement::VariableDeclaration(CType::S32(), "x", CExpression::Integer(10)));
  body->AddStatement(CStatement::VariableDeclaration(CType::S32(), "out", CExpression::Integer(0)));
  auto inner = std::make_unique<CompoundStatement>();
  inner->AddStatement(CStatement::VariableDeclaration(CType::S32(), "x", CExpression::Integer(20)));
  inner->AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Identifier("out"), CExpression::Identifier("x"))));
  body->AddStatement(std::move(inner));
  body->AddStatement(CStatement::Expression(
      CExpression::Assignment("+=", CExpression::Identifier("out"), CExpression::Identifier("x"))));
  body->AddStatement(CStatement::Return(CExpression::Identifier("out")));

  FunctionDeclaration fn(CType::S32(), "shadow_scope", {}, std::move(body));
  ExpandAstBodyToRtlDump(ctx, fn, /*declare_body_locals=*/true);
  const RtlControlFlowGraph cfg = ctx.DematerializeToCfg(nullptr, RtlPassKind::kRtl);

  int outer_x_reg = -1;
  int inner_x_reg = -1;
  int out_reg = -1;
  bool saw_out_copy_from_inner = false;
  bool saw_out_plus_outer = false;
  for (const RtlBasicBlock& bb : cfg.rpo_blocks) {
    for (const std::string& insn : bb.instructions) {
      auto parsed = RtlExpr::Parse(insn);
      if (!parsed.ok() || parsed->op != RtlOp::kSet || parsed->children.size() != 2) {
        continue;
      }
      const RtlExpr& dst = parsed->children[0];
      const RtlExpr& src = parsed->children[1];
      if (!dst.IsReg()) {
        continue;
      }
      if (src.IsConstInt()) {
        if (src.int_val == 10) {
          outer_x_reg = dst.RegNo();
        } else if (src.int_val == 20) {
          inner_x_reg = dst.RegNo();
        } else if (src.int_val == 0) {
          out_reg = dst.RegNo();
        }
      } else if (src.IsReg() && dst.RegNo() == out_reg && src.RegNo() == inner_x_reg) {
        saw_out_copy_from_inner = true;
      } else if (src.op == RtlOp::kPlus && src.children.size() == 2 && dst.RegNo() == out_reg) {
        const RtlExpr& op0 = src.children[0];
        const RtlExpr& op1 = src.children[1];
        if (op0.IsReg() && op1.IsReg() &&
            ((op0.RegNo() == out_reg && op1.RegNo() == outer_x_reg) ||
             (op1.RegNo() == out_reg && op0.RegNo() == outer_x_reg))) {
          saw_out_plus_outer = true;
        }
      }
    }
  }
  EXPECT_GE(outer_x_reg, 72);
  EXPECT_GE(inner_x_reg, 72);
  EXPECT_NE(outer_x_reg, inner_x_reg) << "Inner shadowed `x` must allocate a distinct pseudo";
  EXPECT_TRUE(saw_out_copy_from_inner);
  EXPECT_TRUE(saw_out_plus_outer) << "After inner block exit, `x` must resolve back to outer `x`";
}

TEST(GccContextAstLoweringTest, SwitchUnsignedAnd64BitCasesAndVaListType) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile(
      CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}});

  // 1. Unsigned 32-bit `switch` with `0`, `0x80000000`, `0xFFFFFFFF`.
  {
    std::vector<SwitchCase> cases;
    auto c0 = std::make_unique<CompoundStatement>();
    c0->AddStatement(CStatement::Return(CExpression::Integer(1)));
    cases.push_back(SwitchCase{.case_values = {0}, .is_default = false, .body = std::move(c0)});
    auto c1 = std::make_unique<CompoundStatement>();
    c1->AddStatement(CStatement::Return(CExpression::Integer(2)));
    cases.push_back(
        SwitchCase{.case_values = {0x80000000LL}, .is_default = false, .body = std::move(c1)});
    auto c2 = std::make_unique<CompoundStatement>();
    c2->AddStatement(CStatement::Return(CExpression::Integer(3)));
    cases.push_back(
        SwitchCase{.case_values = {0xFFFFFFFFLL}, .is_default = false, .body = std::move(c2)});
    auto def = std::make_unique<CompoundStatement>();
    def->AddStatement(CStatement::Return(CExpression::Integer(0)));
    cases.push_back(SwitchCase{.case_values = {}, .is_default = true, .body = std::move(def)});

    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::Switch(CExpression::Identifier("u"), std::move(cases)));
    FunctionDeclaration fn(CType::S32(), "switch_u32_high", {{CType::U32(), "u"}}, std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    EXPECT_TRUE(absl::StrContains(dump, "-2147483648")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "(const_int -1)")) << dump;
  }

  // 2. 64-bit `s64` `switch` with `0x100000005LL`.
  {
    std::vector<SwitchCase> cases;
    auto c0 = std::make_unique<CompoundStatement>();
    c0->AddStatement(CStatement::Return(CExpression::Integer(11)));
    cases.push_back(SwitchCase{.case_values = {0}, .is_default = false, .body = std::move(c0)});
    auto c1 = std::make_unique<CompoundStatement>();
    c1->AddStatement(CStatement::Return(CExpression::Integer(22)));
    cases.push_back(
        SwitchCase{.case_values = {0x100000005LL}, .is_default = false, .body = std::move(c1)});
    auto def = std::make_unique<CompoundStatement>();
    def->AddStatement(CStatement::Return(CExpression::Integer(33)));
    cases.push_back(SwitchCase{.case_values = {}, .is_default = true, .body = std::move(def)});

    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::Switch(CExpression::Identifier("v"), std::move(cases)));
    FunctionDeclaration fn(CType::S32(), "switch_s64", {{CType::S64(), "v"}}, std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    EXPECT_TRUE(absl::StrContains(dump, "(const_double (const_int 0) 5 1)")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "(const_int 22)")) << dump;
  }

  // 3. `va_list` and `__gnuc_va_list` lower to `char*` pointer pseudos marked in
  //    `regno_pointer_flag`.
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::VariableDeclaration(CType::Named("va_list"), "ap"));
    body->AddStatement(CStatement::VariableDeclaration(CType::Named("__gnuc_va_list"), "ap2"));
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=", CExpression::Identifier("ap"), CExpression::Identifier("buf"))));
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=", CExpression::Identifier("ap2"), CExpression::Identifier("ap"))));
    body->AddStatement(CStatement::Return(CExpression::Unary("*", CExpression::Identifier("ap2"))));
    FunctionDeclaration fn(CType::S32(), "va_list_ptr",
                           {{CType::Named("char").MakePointer(), "buf"}}, std::move(body));
    ExpandAstBodyToRtlDump(ctx, fn);
    const RtlControlFlowGraph cfg = ctx.DematerializeToCfg(nullptr, RtlPassKind::kRtl);
    // Both `ap` and `ap2` (and `buf`) should be marked as pointer pseudos.
    EXPECT_GE(cfg.sideband.pointer_regnos.size(), 3u);
  }
}

void ExpectAstMatchesCc1InitialRtl(GccContext& ctx, FunctionHooks& hooks,
                                   const FunctionDeclaration& ast_fn, std::string_view c_source,
                                   const std::vector<std::string>& c_flags = {"-O2", "-mips3"},
                                   bool check_post_instantiate = true, int optimize_level = 2) {
  static constexpr std::string_view kBaseTypedefs = R"(
typedef signed char s8;
typedef unsigned char u8;
typedef signed short s16;
typedef unsigned short u16;
typedef signed int s32;
typedef unsigned int u32;
typedef signed long long s64;
typedef unsigned long long u64;
typedef float f32;
typedef double f64;
typedef char* va_list;
)";
  std::string full_src(kBaseTypedefs);
  full_src.push_back('\n');
  full_src.append(c_source);

  // 1. Pre-`instantiate_virtual_regs` `.00.rtl` comparison against `cc1`.
  const FunctionCompilationTrace cc1_trace =
      hooks.TraceForwardCompilation(full_src, ast_fn.Name(), c_flags, ast_fn.Name());
  auto it = cc1_trace.pass_snapshots.find(RtlPassKind::kRtl);
  ASSERT_NE(it, cc1_trace.pass_snapshots.end()) << "Missing cc1 .00.rtl for " << ast_fn.Name();
  const RtlControlFlowGraph& cc1_pre = it->second;

  hooks.ApplyCompilationProfile(
      CompilationProfile{.optimize_level = optimize_level, .c_flags = c_flags});
  const RtlControlFlowGraph ast_pre =
      hooks.RunExpandFunction(ctx, ast_fn, /*run_instantiate_virtual_regs=*/false);

  const RtlCfgPassComparison pre_cmp = ast_pre.CompareAgainstAlphaEquivalent(cc1_pre);
  EXPECT_TRUE(pre_cmp.MatchesExactly())
      << "Pre-instantiate .00.rtl mismatch for `" << ast_fn.Name() << "`:\n"
      << pre_cmp.mismatch_detail << "\n--- AST ---\n"
      << ast_pre.FormatSummary() << "\n--- CC1 ---\n"
      << cc1_pre.FormatSummary();
  EXPECT_EQ(ast_pre.sideband.is_variadic, cc1_pre.sideband.is_variadic) << ast_fn.Name();
  EXPECT_EQ(ast_pre.sideband.returns_aggregate_in_memory,
            cc1_pre.sideband.returns_aggregate_in_memory)
      << ast_fn.Name();
  EXPECT_EQ(ast_pre.sideband.prologue_args, cc1_pre.sideband.prologue_args) << ast_fn.Name();
  EXPECT_EQ(ast_pre.sideband.frame_size_bytes, cc1_pre.sideband.frame_size_bytes) << ast_fn.Name();

  // 2. Post-`instantiate_virtual_regs` `.00.rtl` comparison against `cc1`.
  if (check_post_instantiate) {
    const RtlControlFlowGraph cc1_post =
        hooks.CompileCSourceToInitialRtlCfg(full_src, ast_fn.Name(), c_flags);
    hooks.ApplyCompilationProfile(
        CompilationProfile{.optimize_level = optimize_level, .c_flags = c_flags});
    const RtlControlFlowGraph ast_post =
        hooks.RunExpandFunction(ctx, ast_fn, /*run_instantiate_virtual_regs=*/true);
    const RtlCfgPassComparison post_cmp = ast_post.CompareAgainstAlphaEquivalent(cc1_post);
    EXPECT_TRUE(post_cmp.MatchesExactly())
        << "Post-instantiate .00.rtl mismatch for `" << ast_fn.Name() << "`:\n"
        << post_cmp.mismatch_detail;
    EXPECT_EQ(ast_post.sideband.is_variadic, cc1_post.sideband.is_variadic) << ast_fn.Name();
    EXPECT_EQ(ast_post.sideband.returns_aggregate_in_memory,
              cc1_post.sideband.returns_aggregate_in_memory)
        << ast_fn.Name();
    EXPECT_EQ(ast_post.sideband.prologue_args, cc1_post.sideband.prologue_args) << ast_fn.Name();
  }
}

TEST(GccContextDifferentialExpandTest, ClassBFixesIntegerConstantExternShadowAndParamDecay) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  // 1. Non-`LL` constant `0x800266C0` (is_hex=false, is_unsigned=false) MUST stay 32-bit unsigned
  //    `SImode` (`c-lex.c:1582-1589`), while explicit `is_long_long=true` produces `DImode`.
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::Return(CExpression::Binary(
        "+", CExpression::Identifier("x"),
        CExpression::Integer(0x800266C0LL, /*is_hex=*/false, /*is_unsigned=*/false,
                             /*is_long_long=*/false))));
    FunctionDeclaration fn(CType::U32(), "lit_u32_si", {{CType::U32(), "x"}}, std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    EXPECT_FALSE(absl::StrContains(dump, ":DI")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "-2147326272")) << dump;
    ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
u32 lit_u32_si(u32 x) { return x + 2147641024; }
)");
  }
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::Return(CExpression::Binary(
        "+", CExpression::Identifier("x"),
        CExpression::Integer(0x800266C0LL, /*is_hex=*/false, /*is_unsigned=*/false,
                             /*is_long_long=*/true))));
    FunctionDeclaration fn(CType::S64(), "lit_s64_di", {{CType::S64(), "x"}}, std::move(body));
    const std::string dump = ExpandAstBodyToRtlDump(ctx, fn);
    EXPECT_TRUE(absl::StrContains(dump, ":DI")) << dump;
    EXPECT_TRUE(absl::StrContains(dump, "(const_double (const_int 0) -2147326272 0)")) << dump;
    ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
s64 lit_s64_di(s64 x) { return x + 2147641024LL; }
)");
  }

  // 2. Local variable shadowing an `extern` global declared in `ExternalDeclarations()` must
  //    allocate its own local decl instead of mutating `(symbol_ref "g_shadow")`.
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::VariableDeclaration(
        CType::S32(), "g_shadow",
        CExpression::Binary("+", CExpression::Identifier("a"), CExpression::Integer(7))));
    body->AddStatement(CStatement::Return(CExpression::Binary(
        "+", CExpression::Identifier("g_shadow"), CExpression::Identifier("b"))));
    FunctionDeclaration fn(CType::S32(), "shadow_extern_local",
                           {{CType::S32(), "a"}, {CType::S32(), "b"}}, std::move(body));
    fn.AddExternalDeclaration("g_shadow", CType::S32());
    const RtlControlFlowGraph ast_cfg =
        hooks.RunExpandFunction(ctx, fn, /*run_instantiate_virtual_regs=*/false);
    // Must never emit a memory reference to external `g_shadow`.
    for (const RtlBasicBlock& bb : ast_cfg.rpo_blocks) {
      for (const std::string& insn : bb.instructions) {
        EXPECT_FALSE(absl::StrContains(insn, "g_shadow")) << insn;
      }
    }
    ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
extern s32 g_shadow;
s32 shadow_extern_local(s32 a, s32 b) {
  s32 g_shadow = a + 7;
  return g_shadow + b;
}
)");
  }

  // 3. Array & function parameter decay in `TYPE_ARG_TYPES` and function-pointer prototypes.
  {
    CType arr_param = CType::S32();
    arr_param.array_dimensions = {4};
    CType fn_param = CType::Function(CType::S32(), {CType::S32()});
    auto body = std::make_unique<CompoundStatement>();
    std::vector<std::unique_ptr<CExpression>> args;
    args.push_back(
        CExpression::ArrayIndex(CExpression::Identifier("arr"), CExpression::Integer(2)));
    body->AddStatement(
        CStatement::Return(CExpression::Call(CExpression::Identifier("cb"), std::move(args))));
    FunctionDeclaration fn(CType::S32(), "decay_param_fn", {{arr_param, "arr"}, {fn_param, "cb"}},
                           std::move(body));
    ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
s32 decay_param_fn(s32 arr[4], s32 cb(s32)) {
  return cb(arr[2]);
}
)");
  }
}

TEST(GccContextDifferentialExpandTest, Family1ComponentRefIndirectRefAndRecords) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  // Nested struct + union + array-in-struct + `.` / `->` + `&obj.field` + `=` + `+=`.
  auto sub_rec = std::make_shared<CRecordType>(CRecordType{
      .tag = "",
      .is_union = false,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "x", .type = CType::S16()},
              CRecordField{.name = "y", .type = CType::S16()},
          },
  });
  auto val_union = std::make_shared<CRecordType>(CRecordType{
      .tag = "",
      .is_union = true,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "i", .type = CType::S32()},
              CRecordField{.name = "b", .type = CType::U8(), .array_dimensions = {4}},
          },
  });
  auto box_rec = std::make_shared<CRecordType>(CRecordType{
      .tag = "Box",
      .is_union = false,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "pt", .type = CType::Record(sub_rec)},
              CRecordField{.name = "u", .type = CType::Record(val_union)},
              CRecordField{.name = "arr", .type = CType::S32(), .array_dimensions = {3}},
          },
  });
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::VariableDeclaration(CType::Record(box_rec), "local"));
    body->AddStatement(CStatement::VariableDeclaration(CType::S32().MakePointer(), "pa"));
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=",
        CExpression::MemberAccess(
            CExpression::MemberAccess(CExpression::Identifier("local"), "pt", false), "x", false),
        CExpression::MemberAccess(
            CExpression::MemberAccess(CExpression::Identifier("p"), "pt", true), "y", false))));
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "+=",
        CExpression::MemberAccess(
            CExpression::MemberAccess(CExpression::Identifier("p"), "u", true), "i", false),
        CExpression::ArrayIndex(
            CExpression::MemberAccess(CExpression::Identifier("p"), "arr", true),
            CExpression::Integer(1)))));
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=", CExpression::Identifier("pa"),
        CExpression::Unary(
            "&", CExpression::ArrayIndex(
                     CExpression::MemberAccess(CExpression::Identifier("local"), "arr", false),
                     CExpression::Integer(2))))));
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=", CExpression::Unary("*", CExpression::Identifier("pa")),
        CExpression::ArrayIndex(
            CExpression::MemberAccess(
                CExpression::MemberAccess(CExpression::Identifier("p"), "u", true), "b", false),
            CExpression::Integer(3)))));
    body->AddStatement(CStatement::Return(CExpression::Binary(
        "+",
        CExpression::MemberAccess(
            CExpression::MemberAccess(CExpression::Identifier("local"), "pt", false), "x", false),
        CExpression::Unary("*", CExpression::Identifier("pa")))));
    FunctionDeclaration fn(CType::S32(), "diff_nested_box", {{CType::Record(box_rec, 1), "p"}},
                           std::move(body));
    ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
struct Box {
  struct { s16 x; s16 y; } pt;
  union { s32 i; u8 b[4]; } u;
  s32 arr[3];
};
s32 diff_nested_box(struct Box* p) {
  struct Box local;
  s32* pa;
  local.pt.x = p->pt.y;
  p->u.i += p->arr[1];
  pa = &local.arr[2];
  *pa = p->u.b[3];
  return local.pt.x + *pa;
}
)");
  }

  // Self-referential `struct Node { s32 val; struct Node* next; }`.
  auto node_rec = std::make_shared<CRecordType>(CRecordType{
      .tag = "ListNode",
      .is_union = false,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "val", .type = CType::S32()},
              CRecordField{.name = "next", .type = CType{"struct ListNode", false, 1}},
          },
  });
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::Return(CExpression::Binary(
        "+", CExpression::MemberAccess(CExpression::Identifier("h"), "val", true),
        CExpression::MemberAccess(
            CExpression::MemberAccess(CExpression::Identifier("h"), "next", true), "val", true))));
    FunctionDeclaration fn(CType::S32(), "diff_self_ref", {{CType::Record(node_rec, 1), "h"}},
                           std::move(body));
    ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
struct ListNode { s32 val; struct ListNode* next; };
s32 diff_self_ref(struct ListNode* h) {
  return h->val + h->next->val;
}
)");
  }
}

TEST(GccContextDifferentialExpandTest, Family2BitfieldsSignedUnsignedCrossByteAndZeroPadding) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  auto bits_rec = std::make_shared<CRecordType>(CRecordType{
      .tag = "DiffBits",
      .is_union = false,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "a", .type = CType::U32(), .bitfield_width = 3},
              CRecordField{.name = "b", .type = CType::S32(), .bitfield_width = 5},
              CRecordField{.name = "", .type = CType::U32(), .bitfield_width = 0},
              CRecordField{.name = "c", .type = CType::U32(), .bitfield_width = 4},
              CRecordField{.name = "d", .type = CType::U8(), .bitfield_width = 5},
              CRecordField{.name = "e", .type = CType::U8(), .bitfield_width = 6},
          },
  });
  auto body = std::make_unique<CompoundStatement>();
  body->AddStatement(CStatement::Expression(CExpression::Assignment(
      "=", CExpression::MemberAccess(CExpression::Identifier("p"), "b", true),
      CExpression::Identifier("v"))));
  body->AddStatement(CStatement::Expression(CExpression::Assignment(
      "=", CExpression::MemberAccess(CExpression::Identifier("p"), "e", true),
      CExpression::Identifier("v"))));
  auto sum1 =
      CExpression::Binary("+", CExpression::MemberAccess(CExpression::Identifier("p"), "a", true),
                          CExpression::MemberAccess(CExpression::Identifier("p"), "b", true));
  auto sum2 = CExpression::Binary(
      "+", CExpression::MemberAccess(CExpression::Identifier("p"), "c", true),
      CExpression::Binary("+", CExpression::MemberAccess(CExpression::Identifier("p"), "d", true),
                          CExpression::MemberAccess(CExpression::Identifier("p"), "e", true)));
  body->AddStatement(
      CStatement::Return(CExpression::Binary("+", std::move(sum1), std::move(sum2))));
  FunctionDeclaration fn(CType::S32(), "diff_bitfields",
                         {{CType::Record(bits_rec, 1), "p"}, {CType::S32(), "v"}}, std::move(body));
  ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
struct DiffBits {
  u32 a : 3;
  s32 b : 5;
  u32 : 0;
  u32 c : 4;
  u8 d : 5;
  u8 e : 6;
};
s32 diff_bitfields(struct DiffBits* p, s32 v) {
  p->b = v;
  p->e = v;
  return (p->a + p->b) + (p->c + (p->d + p->e));
}
)");
}

TEST(GccContextDifferentialExpandTest, Family3VolatileAndConstVolatile) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  auto hw_rec = std::make_shared<CRecordType>(CRecordType{
      .tag = "DiffHw",
      .is_union = false,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "ctrl", .type = CType::U32().MakeVolatile()},
              CRecordField{.name = "data", .type = CType::U32()},
          },
  });
  auto body = std::make_unique<CompoundStatement>();
  body->AddStatement(CStatement::VariableDeclaration(CType::S32().MakeVolatile(), "lv",
                                                     CExpression::Identifier("g_mmio")));
  body->AddStatement(CStatement::VariableDeclaration(CType::Record(hw_rec), "local_hw"));
  body->AddStatement(CStatement::Expression(
      CExpression::Assignment("=", CExpression::Unary("*", CExpression::Identifier("hw")),
                              CExpression::Unary("*", CExpression::Identifier("ro_hw")))));
  body->AddStatement(CStatement::Expression(CExpression::Assignment(
      "=", CExpression::MemberAccess(CExpression::Identifier("local_hw"), "ctrl", false),
      CExpression::MemberAccess(CExpression::Identifier("dev"), "ctrl", true))));
  body->AddStatement(CStatement::Return(CExpression::Binary(
      "+",
      CExpression::Binary(
          "+", CExpression::Identifier("lv"),
          CExpression::Cast(CType::S32(), CExpression::MemberAccess(
                                              CExpression::Identifier("local_hw"), "ctrl", false))),
      CExpression::Cast(CType::S32(),
                        CExpression::MemberAccess(CExpression::Identifier("dev"), "data", true)))));

  FunctionDeclaration fn(CType::S32(), "diff_volatile",
                         {{CType::U32().MakeVolatile().MakePointer(), "hw"},
                          {CType::U32().MakeConst().MakeVolatile().MakePointer(), "ro_hw"},
                          {CType::Record(hw_rec, 1), "dev"}},
                         std::move(body));
  fn.AddExternalDeclaration("g_mmio", CType::S32().MakeVolatile());
  ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
struct DiffHw { volatile u32 ctrl; u32 data; };
extern volatile s32 g_mmio;
s32 diff_volatile(volatile u32* hw, const volatile u32* ro_hw, struct DiffHw* dev) {
  volatile s32 lv = g_mmio;
  struct DiffHw local_hw;
  *hw = *ro_hw;
  local_hw.ctrl = dev->ctrl;
  return (lv + (s32)local_hw.ctrl) + (s32)dev->data;
}
)");
}

TEST(GccContextDifferentialExpandTest, Family4IndirectCallsPrototypesAndFnPtrReturns) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  const CType bin_op_fp = CType::FunctionPointer(CType::S32(), {CType::S32(), CType::S32()});
  const CType mixed_fp = CType::FunctionPointer(CType::F32(), {CType::F32(), CType::S64()});
  auto vtable_rec = std::make_shared<CRecordType>(CRecordType{
      .tag = "DiffVtable",
      .is_union = false,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "open", .type = bin_op_fp},
              CRecordField{.name = "mix", .type = mixed_fp},
          },
  });

  // 1. Param fn-ptr with `f32` + `s64` (NO spurious float->double), struct-field `vt->open`,
  //    deref `(*cb)(...)`, fn-ptr array `table[idx](...)`, returned fn-ptr `GetOp(k)(a, b)`,
  //    cast `((BinOpFn)raw)(a, b)`, and prototyped direct call `MixF32(f, d)`.
  auto body = std::make_unique<CompoundStatement>();
  body->AddStatement(CStatement::VariableDeclaration(
      CType::F32(), "m1", CExpression::Call(CExpression::Identifier("cb"), [&] {
        std::vector<std::unique_ptr<CExpression>> a;
        a.push_back(CExpression::Identifier("f"));
        a.push_back(CExpression::Identifier("d"));
        return a;
      }())));
  body->AddStatement(CStatement::VariableDeclaration(
      CType::F32(), "m2",
      CExpression::Call(
          CExpression::Unary("*", CExpression::MemberAccess(CExpression::Identifier("vt"), "mix",
                                                            /*is_arrow=*/true)),
          [&] {
            std::vector<std::unique_ptr<CExpression>> a;
            a.push_back(CExpression::Identifier("m1"));
            a.push_back(CExpression::Identifier("d"));
            return a;
          }())));
  body->AddStatement(CStatement::VariableDeclaration(
      CType::F32(), "m3", CExpression::Call(CExpression::Identifier("MixF32"), [&] {
        std::vector<std::unique_ptr<CExpression>> a;
        a.push_back(CExpression::Identifier("m2"));
        a.push_back(CExpression::Identifier("d"));
        return a;
      }())));
  auto call_vt = CExpression::Call(
      CExpression::MemberAccess(CExpression::Identifier("vt"), "open", true), [&] {
        std::vector<std::unique_ptr<CExpression>> a;
        a.push_back(CExpression::Identifier("k"));
        a.push_back(CExpression::Cast(CType::S32(), CExpression::Identifier("m3")));
        return a;
      }());
  auto call_table = CExpression::Call(
      CExpression::ArrayIndex(CExpression::Identifier("g_table"), CExpression::Identifier("k")),
      [&] {
        std::vector<std::unique_ptr<CExpression>> a;
        a.push_back(CExpression::Identifier("k"));
        a.push_back(CExpression::Integer(3));
        return a;
      }());
  auto call_returned =
      CExpression::Call(CExpression::Call(CExpression::Identifier("GetOp"),
                                          [&] {
                                            std::vector<std::unique_ptr<CExpression>> a;
                                            a.push_back(CExpression::Identifier("k"));
                                            return a;
                                          }()),
                        [&] {
                          std::vector<std::unique_ptr<CExpression>> a;
                          a.push_back(CExpression::Identifier("k"));
                          a.push_back(CExpression::Integer(5));
                          return a;
                        }());
  auto call_cast =
      CExpression::Call(CExpression::Cast(bin_op_fp, CExpression::Identifier("raw")), [&] {
        std::vector<std::unique_ptr<CExpression>> a;
        a.push_back(CExpression::Identifier("k"));
        a.push_back(CExpression::Integer(7));
        return a;
      }());
  body->AddStatement(CStatement::Return(CExpression::Binary(
      "+", CExpression::Binary("+", std::move(call_vt), std::move(call_table)),
      CExpression::Binary("+", std::move(call_returned), std::move(call_cast)))));

  CType table_type = bin_op_fp;
  table_type.array_dimensions = {4};
  FunctionDeclaration fn(CType::S32(), "diff_indirect_calls",
                         {{mixed_fp, "cb"},
                          {CType::Record(vtable_rec, 1), "vt"},
                          {CType::Void().MakePointer(), "raw"},
                          {CType::S32(), "k"},
                          {CType::F32(), "f"},
                          {CType::S64(), "d"}},
                         std::move(body));
  fn.AddExternalDeclaration("g_table", table_type);
  fn.AddExternalDeclaration("GetOp", CType::Function(bin_op_fp, {CType::S32()}));
  fn.AddExternalDeclaration("MixF32", CType::Function(CType::F32(), {CType::F32(), CType::S64()}));

  ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
typedef s32 (*BinOpFn)(s32, s32);
typedef f32 (*MixFn)(f32, s64);
struct DiffVtable {
  BinOpFn open;
  MixFn mix;
};
extern BinOpFn g_table[4];
extern BinOpFn GetOp(s32);
extern f32 MixF32(f32, s64);
s32 diff_indirect_calls(MixFn cb, struct DiffVtable* vt, void* raw, s32 k, f32 f, s64 d) {
  f32 m1 = cb(f, d);
  f32 m2 = (*vt->mix)(m1, d);
  f32 m3 = MixF32(m2, d);
  return (vt->open(k, (s32)m3) + g_table[k](k, 3)) + (GetOp(k)(k, 5) + ((BinOpFn)raw)(k, 7));
}
)");
}

TEST(GccContextDifferentialExpandTest, Family5PostAndPreIncDec) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  auto pair_rec = std::make_shared<CRecordType>(CRecordType{
      .tag = "StepPair",
      .is_union = false,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "a", .type = CType::S32()},
              CRecordField{.name = "count", .type = CType::S32()},
          },
  });
  auto body = std::make_unique<CompoundStatement>();
  body->AddStatement(CStatement::Expression(CExpression::Assignment(
      "=", CExpression::Unary("*", CExpression::Unary("++", CExpression::Identifier("dst"), false)),
      CExpression::Binary(
          "+",
          CExpression::Binary(
              "*",
              CExpression::Unary("*",
                                 CExpression::Unary("++", CExpression::Identifier("src"), false)),
              CExpression::Integer(5)),
          CExpression::Integer(10)))));
  body->AddStatement(CStatement::VariableDeclaration(
      CType::S32(), "old_c",
      CExpression::Unary(
          "++", CExpression::MemberAccess(CExpression::Identifier("p"), "count", true), false)));
  body->AddStatement(
      CStatement::Expression(CExpression::Unary("++", CExpression::Identifier("p"), false)));
  body->AddStatement(CStatement::VariableDeclaration(
      CType::S32(), "dec_a",
      CExpression::Unary(
          "--",
          CExpression::ArrayIndex(CExpression::Identifier("dst"), CExpression::Identifier("i")),
          false)));
  body->AddStatement(CStatement::Return(CExpression::Binary(
      "+",
      CExpression::Binary("+", CExpression::Identifier("old_c"),
                          CExpression::MemberAccess(CExpression::Identifier("p"), "a", true)),
      CExpression::Identifier("dec_a"))));

  FunctionDeclaration fn(CType::S32(), "diff_inc_dec",
                         {{CType::S32().MakePointer(), "dst"},
                          {CType::S32().MakePointer(), "src"},
                          {CType::Record(pair_rec, 1), "p"},
                          {CType::S32(), "i"}},
                         std::move(body));
  ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
struct StepPair { s32 a; s32 count; };
s32 diff_inc_dec(s32* dst, s32* src, struct StepPair* p, s32 i) {
  *dst++ = (*src++ * 5) + 10;
  {
    s32 old_c = p->count++;
    p++;
    {
      s32 dec_a = dst[i]--;
      return (old_c + p->a) + dec_a;
    }
  }
}
)");
}

TEST(GccContextDifferentialExpandTest, Family6CompoundExpr) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  // Side-effecting comma, nested comma, pure-LHS elision, and `va_arg`-style comma.
  auto body = std::make_unique<CompoundStatement>();
  body->AddStatement(CStatement::VariableDeclaration(CType::S32(), "x"));
  body->AddStatement(CStatement::VariableDeclaration(CType::S32(), "y"));
  body->AddStatement(CStatement::VariableDeclaration(
      CType::S32(), "v1",
      CExpression::Binary(
          ",",
          CExpression::Assignment(
              "=", CExpression::Identifier("x"),
              CExpression::Binary("+", CExpression::Identifier("a"), CExpression::Integer(1))),
          CExpression::Binary("*", CExpression::Identifier("x"), CExpression::Integer(2)))));
  body->AddStatement(CStatement::VariableDeclaration(
      CType::S32(), "v2",
      CExpression::Binary(
          ",",
          CExpression::Binary(
              ",",
              CExpression::Assignment(
                  "=", CExpression::Identifier("x"),
                  CExpression::Binary("+", CExpression::Identifier("a"), CExpression::Integer(3))),
              CExpression::Assignment(
                  "=", CExpression::Identifier("y"),
                  CExpression::Binary("+", CExpression::Identifier("b"), CExpression::Integer(4)))),
          CExpression::Binary("+", CExpression::Identifier("x"), CExpression::Identifier("y")))));
  body->AddStatement(CStatement::VariableDeclaration(
      CType::S32(), "v3",
      CExpression::Binary(
          ",", CExpression::Binary("+", CExpression::Identifier("a"), CExpression::Integer(99)),
          CExpression::Identifier("b"))));
  body->AddStatement(CStatement::VariableDeclaration(
      CType::S32(), "v4",
      CExpression::Binary(
          ",",
          CExpression::Assignment("+=", CExpression::Identifier("ap"), CExpression::Integer(4)),
          CExpression::Unary(
              "*", CExpression::Cast(CType::S32().MakePointer(),
                                     CExpression::Binary("-", CExpression::Identifier("ap"),
                                                         CExpression::Integer(4)))))));
  body->AddStatement(CStatement::Return(CExpression::Binary(
      "+", CExpression::Binary("+", CExpression::Identifier("v1"), CExpression::Identifier("v2")),
      CExpression::Binary("+", CExpression::Identifier("v3"), CExpression::Identifier("v4")))));

  FunctionDeclaration fn(
      CType::S32(), "diff_compound_expr",
      {{CType::S32(), "a"}, {CType::S32(), "b"}, {CType::Named("va_list"), "ap"}}, std::move(body));
  ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
s32 diff_compound_expr(s32 a, s32 b, va_list ap) {
  s32 x;
  s32 y;
  s32 v1 = (x = a + 1, x * 2);
  s32 v2 = ((x = a + 3, y = b + 4), x + y);
  s32 v3 = (a + 99, b);
  s32 v4 = (ap += 4, *(s32*)(ap - 4));
  return (v1 + v2) + (v3 + v4);
}
)");
}

TEST(GccContextDifferentialExpandTest, Family7BlkModeParamsCopiesAndReturns) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  // 1. 2-byte `BytePair` + 3-byte `Color3` small struct params by value (proves `prologue_args`
  //    sideband + big-endian MIPS small-struct shift parity!) and small struct return by value.
  auto byte_pair = std::make_shared<CRecordType>(CRecordType{
      .tag = "BytePair",
      .is_union = false,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "a", .type = CType::U8()},
              CRecordField{.name = "b", .type = CType::U8()},
          },
  });
  auto color3 = std::make_shared<CRecordType>(CRecordType{
      .tag = "Color3",
      .is_union = false,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "r", .type = CType::U8()},
              CRecordField{.name = "g", .type = CType::U8()},
              CRecordField{.name = "b", .type = CType::U8()},
          },
  });
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::VariableDeclaration(CType::Record(byte_pair), "out"));
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=", CExpression::MemberAccess(CExpression::Identifier("out"), "a", false),
        CExpression::Binary("+",
                            CExpression::MemberAccess(CExpression::Identifier("bp"), "a", false),
                            CExpression::MemberAccess(CExpression::Identifier("c"), "r", false)))));
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=", CExpression::MemberAccess(CExpression::Identifier("out"), "b", false),
        CExpression::Binary("+",
                            CExpression::MemberAccess(CExpression::Identifier("bp"), "b", false),
                            CExpression::MemberAccess(CExpression::Identifier("c"), "b", false)))));
    body->AddStatement(CStatement::Return(CExpression::Identifier("out")));
    FunctionDeclaration fn(CType::Record(byte_pair), "diff_small_struct_by_val",
                           {{CType::Record(byte_pair), "bp"}, {CType::Record(color3), "c"}},
                           std::move(body));
    ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
struct BytePair { u8 a; u8 b; };
struct Color3 { u8 r; u8 g; u8 b; };
struct BytePair diff_small_struct_by_val(struct BytePair bp, struct Color3 c) {
  struct BytePair out;
  out.a = bp.a + c.r;
  out.b = bp.b + c.b;
  return out;
}
)");
  }

  // 2. 8B `Vec2i` + 20B `Vec5i` params by value, local `BLKmode` copy `b = v5`, and 16B `Mat2x2`
  //    struct return by value + caller receiving `Pos3i` struct return from `FetchPos(id)`.
  auto vec2i = std::make_shared<CRecordType>(CRecordType{
      .tag = "Vec2i",
      .is_union = false,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "x", .type = CType::S32()},
              CRecordField{.name = "y", .type = CType::S32()},
          },
  });
  auto vec5i = std::make_shared<CRecordType>(CRecordType{
      .tag = "Vec5i",
      .is_union = false,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "v", .type = CType::S32(), .array_dimensions = {5}},
          },
  });
  auto mat2x2 = std::make_shared<CRecordType>(CRecordType{
      .tag = "Mat2x2",
      .is_union = false,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "m00", .type = CType::S32()},
              CRecordField{.name = "m01", .type = CType::S32()},
              CRecordField{.name = "m10", .type = CType::S32()},
              CRecordField{.name = "m11", .type = CType::S32()},
          },
  });
  auto pos3i = std::make_shared<CRecordType>(CRecordType{
      .tag = "Pos3i",
      .is_union = false,
      .is_packed = false,
      .fields =
          {
              CRecordField{.name = "x", .type = CType::S32()},
              CRecordField{.name = "y", .type = CType::S32()},
              CRecordField{.name = "z", .type = CType::S32()},
          },
  });
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::VariableDeclaration(CType::Record(vec5i), "copy5",
                                                       CExpression::Identifier("v5")));
    body->AddStatement(CStatement::VariableDeclaration(
        CType::Record(pos3i), "p", CExpression::Call(CExpression::Identifier("FetchPos"), [&] {
          std::vector<std::unique_ptr<CExpression>> a;
          a.push_back(CExpression::MemberAccess(CExpression::Identifier("v2"), "x", false));
          return a;
        }())));
    body->AddStatement(CStatement::VariableDeclaration(CType::Record(mat2x2), "res"));
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=", CExpression::MemberAccess(CExpression::Identifier("res"), "m00", false),
        CExpression::Binary(
            "+", CExpression::MemberAccess(CExpression::Identifier("p"), "x", false),
            CExpression::ArrayIndex(
                CExpression::MemberAccess(CExpression::Identifier("copy5"), "v", false),
                CExpression::Integer(0))))));
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=", CExpression::MemberAccess(CExpression::Identifier("res"), "m01", false),
        CExpression::MemberAccess(CExpression::Identifier("p"), "y", false))));
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=", CExpression::MemberAccess(CExpression::Identifier("res"), "m10", false),
        CExpression::MemberAccess(CExpression::Identifier("p"), "z", false))));
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=", CExpression::MemberAccess(CExpression::Identifier("res"), "m11", false),
        CExpression::Binary(
            "+", CExpression::MemberAccess(CExpression::Identifier("v2"), "y", false),
            CExpression::ArrayIndex(
                CExpression::MemberAccess(CExpression::Identifier("copy5"), "v", false),
                CExpression::Integer(4))))));
    body->AddStatement(CStatement::Return(CExpression::Identifier("res")));

    FunctionDeclaration fn(CType::Record(mat2x2), "diff_blk_structs",
                           {{CType::Record(vec2i), "v2"}, {CType::Record(vec5i), "v5"}},
                           std::move(body));
    fn.AddExternalDeclaration("FetchPos", CType::Function(CType::Record(pos3i), {CType::S32()}));
    ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
struct Vec2i { s32 x; s32 y; };
struct Vec5i { s32 v[5]; };
struct Mat2x2 { s32 m00; s32 m01; s32 m10; s32 m11; };
struct Pos3i { s32 x; s32 y; s32 z; };
extern struct Pos3i FetchPos(s32);
struct Mat2x2 diff_blk_structs(struct Vec2i v2, struct Vec5i v5) {
  struct Vec5i copy5 = v5;
  struct Pos3i p = FetchPos(v2.x);
  struct Mat2x2 res;
  res.m00 = p.x + copy5.v[0];
  res.m01 = p.y;
  res.m10 = p.z;
  res.m11 = v2.y + copy5.v[4];
  return res;
}
)");
  }
}

TEST(GccContextDifferentialExpandTest, Family8VariadicVaListAndBuiltins) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  // 1. Variadic callee `s32 diff_sum_varargs(s32 count, ...)` using `__builtin_next_arg(count)`.
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::VariableDeclaration(
        CType::Named("va_list"), "ap",
        CExpression::Cast(CType::Named("va_list"),
                          CExpression::Call(CExpression::Identifier("__builtin_next_arg"), [&] {
                            std::vector<std::unique_ptr<CExpression>> a;
                            a.push_back(CExpression::Identifier("count"));
                            return a;
                          }()))));
    body->AddStatement(
        CStatement::VariableDeclaration(CType::S32(), "sum", CExpression::Integer(0)));
    body->AddStatement(CStatement::VariableDeclaration(CType::S32(), "i", CExpression::Integer(0)));
    auto loop_body = std::make_unique<CompoundStatement>();
    loop_body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "+=", CExpression::Identifier("sum"),
        CExpression::Binary(
            ",",
            CExpression::Assignment("+=", CExpression::Identifier("ap"), CExpression::Integer(4)),
            CExpression::Unary(
                "*", CExpression::Cast(CType::S32().MakePointer(),
                                       CExpression::Binary("-", CExpression::Identifier("ap"),
                                                           CExpression::Integer(4))))))));
    body->AddStatement(CStatement::For(
        CStatement::Expression(
            CExpression::Assignment("=", CExpression::Identifier("i"), CExpression::Integer(0))),
        CExpression::Binary("<", CExpression::Identifier("i"), CExpression::Identifier("count")),
        CExpression::Unary("++", CExpression::Identifier("i"), true), std::move(loop_body)));
    body->AddStatement(CStatement::Return(CExpression::Identifier("sum")));

    FunctionDeclaration fn(CType::S32(), "diff_sum_varargs", {{CType::S32(), "count"}},
                           std::move(body), /*is_static=*/false, FunctionOptimizationMode::kAuto,
                           /*is_variadic=*/true);
    ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
s32 diff_sum_varargs(s32 count, ...) {
  va_list ap = (va_list)__builtin_next_arg(count);
  s32 sum = 0;
  s32 i = 0;
  for (i = 0; i < count; ++i) {
    sum += (ap += 4, *(s32*)(ap - 4));
  }
  return sum;
}
)");
  }

  // 2. Caller invoking variadic `extern s32 FormatSink(s32 ch, ...);` with `f32` argument
  //    (proving default promotion `float -> double` on variadic args) + `__builtin_alloca` &
  //    `__builtin_abs`.
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::VariableDeclaration(
        CType::S32().MakePointer(), "buf",
        CExpression::Cast(CType::S32().MakePointer(),
                          CExpression::Call(CExpression::Identifier("__builtin_alloca"), [&] {
                            std::vector<std::unique_ptr<CExpression>> a;
                            a.push_back(CExpression::Identifier("n"));
                            return a;
                          }()))));
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=", CExpression::ArrayIndex(CExpression::Identifier("buf"), CExpression::Integer(0)),
        CExpression::Call(CExpression::Identifier("__builtin_abs"), [&] {
          std::vector<std::unique_ptr<CExpression>> a;
          a.push_back(CExpression::Identifier("ch"));
          return a;
        }()))));
    body->AddStatement(
        CStatement::Return(CExpression::Call(CExpression::Identifier("FormatSink"), [&] {
          std::vector<std::unique_ptr<CExpression>> a;
          a.push_back(
              CExpression::ArrayIndex(CExpression::Identifier("buf"), CExpression::Integer(0)));
          a.push_back(CExpression::Identifier("val"));
          return a;
        }())));

    FunctionDeclaration fn(CType::S32(), "diff_variadic_caller_and_builtins",
                           {{CType::S32(), "ch"}, {CType::U32(), "n"}, {CType::F32(), "val"}},
                           std::move(body));
    fn.AddExternalDeclaration("FormatSink",
                              CType::Function(CType::S32(), {CType::S32()}, /*is_variadic=*/true));
    ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
extern s32 FormatSink(s32 ch, ...);
s32 diff_variadic_caller_and_builtins(s32 ch, u32 n, f32 val) {
  s32* buf = (s32*)__builtin_alloca(n);
  buf[0] = __builtin_abs(ch);
  return FormatSink(buf[0], val);
}
)");
  }
}

TEST(GccContextDifferentialExpandTest, Family9DiModeSfModeRegisterAsmSubwordReturnAndSwitch) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  // 1. DImode arithmetic/shifts/comparisons/literals.
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::VariableDeclaration(
        CType::S64(), "x",
        CExpression::Binary("+", CExpression::Identifier("a"),
                            CExpression::Integer(0x100000005LL, true, false, true))));
    body->AddStatement(CStatement::VariableDeclaration(
        CType::U64(), "y",
        CExpression::Binary(
            "^", CExpression::Identifier("u"),
            CExpression::Integer(static_cast<int64_t>(0x00ff00ff55aa55aaULL), true, true, true))));
    body->AddStatement(CStatement::If(
        CExpression::Binary("<", CExpression::Identifier("x"),
                            CExpression::Integer(-10000000000LL, false, false, true)),
        CStatement::Return(CExpression::Cast(
            CType::S64(),
            CExpression::Binary(">>", CExpression::Identifier("y"), CExpression::Integer(33))))));
    body->AddStatement(CStatement::Return(
        CExpression::Binary(">>", CExpression::Identifier("x"), CExpression::Integer(5))));
    FunctionDeclaration fn(CType::S64(), "diff_dimode", {{CType::S64(), "a"}, {CType::U64(), "u"}},
                           std::move(body));
    ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
s64 diff_dimode(s64 a, u64 u) {
  s64 x = a + 0x100000005LL;
  u64 y = u ^ 0x00ff00ff55aa55aaULL;
  if (x < -10000000000LL) {
    return (s64)(y >> 33);
  }
  return x >> 5;
}
)");
  }

  // 2. `SFmode` float literal truncation (`1.1f`) & `DFmode` (`1.1`).
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::Return(CExpression::Binary(
        "+",
        CExpression::Cast(CType::F64(),
                          CExpression::Binary("+", CExpression::Identifier("f"),
                                              CExpression::Float(1.1, /*is_float=*/true))),
        CExpression::Binary("+", CExpression::Identifier("d"),
                            CExpression::Float(1.1, /*is_float=*/false)))));
    FunctionDeclaration fn(CType::F64(), "diff_float_trunc",
                           {{CType::F32(), "f"}, {CType::F64(), "d"}}, std::move(body));
    ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
f64 diff_float_trunc(f32 f, f64 d) {
  return (f64)(f + 1.1f) + (d + 1.1);
}
)");
  }

  // 3. `register s32 r asm("$16") = x + 1; return r;`.
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::VariableDeclaration(
        CType::S32(), "r",
        CExpression::Binary("+", CExpression::Identifier("x"), CExpression::Integer(1)),
        std::nullopt, "$16"));
    body->AddStatement(CStatement::Return(CExpression::Identifier("r")));
    FunctionDeclaration fn(CType::S32(), "diff_reg_asm", {{CType::S32(), "x"}}, std::move(body));
    ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
s32 diff_reg_asm(s32 x) {
  register s32 r asm("$16") = x + 1;
  return r;
}
)");
  }

  // 4. Subword `s16` and `u8` return value promotion (`c-decl.c:6131-6146`).
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::Return(CExpression::Cast(
        CType::S16(),
        CExpression::Binary("+", CExpression::Identifier("a"), CExpression::Identifier("b")))));
    FunctionDeclaration fn(CType::S16(), "diff_ret_s16", {{CType::S16(), "a"}, {CType::S16(), "b"}},
                           std::move(body));
    ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
s16 diff_ret_s16(s16 a, s16 b) { return (s16)(a + b); }
)");
  }
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::Return(CExpression::Cast(
        CType::U8(),
        CExpression::Binary("^", CExpression::Identifier("a"), CExpression::Integer(0x5A, true)))));
    FunctionDeclaration fn(CType::U8(), "diff_ret_u8", {{CType::U8(), "a"}}, std::move(body));
    ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
u8 diff_ret_u8(u8 a) { return (u8)(a ^ 0x5A); }
)");
  }

  // 5. 64-bit `s64` and unsigned `u32` `switch`.
  {
    std::vector<SwitchCase> cases;
    auto c0 = std::make_unique<CompoundStatement>();
    c0->AddStatement(CStatement::Return(CExpression::Integer(1)));
    cases.push_back(SwitchCase{.case_values = {0}, .is_default = false, .body = std::move(c0)});
    auto c1 = std::make_unique<CompoundStatement>();
    c1->AddStatement(CStatement::Return(CExpression::Integer(2)));
    cases.push_back(
        SwitchCase{.case_values = {0x80000000LL}, .is_default = false, .body = std::move(c1)});
    auto def = std::make_unique<CompoundStatement>();
    def->AddStatement(CStatement::Return(CExpression::Integer(3)));
    cases.push_back(SwitchCase{.case_values = {}, .is_default = true, .body = std::move(def)});
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::Switch(CExpression::Identifier("u"), std::move(cases)));
    FunctionDeclaration fn(CType::S32(), "diff_switch_u32", {{CType::U32(), "u"}}, std::move(body));
    ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
s32 diff_switch_u32(u32 u) {
  switch (u) {
    case 0: return 1;
    case 0x80000000U: return 2;
    default: return 3;
  }
}
)");
  }
  {
    std::vector<SwitchCase> cases;
    auto c0 = std::make_unique<CompoundStatement>();
    c0->AddStatement(CStatement::Return(CExpression::Integer(10)));
    cases.push_back(SwitchCase{.case_values = {0}, .is_default = false, .body = std::move(c0)});
    auto c1 = std::make_unique<CompoundStatement>();
    c1->AddStatement(CStatement::Return(CExpression::Integer(20)));
    cases.push_back(
        SwitchCase{.case_values = {0x100000005LL}, .is_default = false, .body = std::move(c1)});
    auto def = std::make_unique<CompoundStatement>();
    def->AddStatement(CStatement::Return(CExpression::Integer(30)));
    cases.push_back(SwitchCase{.case_values = {}, .is_default = true, .body = std::move(def)});
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::Switch(CExpression::Identifier("v"), std::move(cases)));
    FunctionDeclaration fn(CType::S32(), "diff_switch_s64", {{CType::S64(), "v"}}, std::move(body));
    ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
s32 diff_switch_s64(s64 v) {
  switch (v) {
    case 0: return 10;
    case 0x100000005LL: return 20;
    default: return 30;
  }
}
)");
  }
}

TEST(GccContextDifferentialExpandTest, AdversarialReviewRound1Regressions) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  // 1. Sibling nested blocks at `-O2` must call `expand_start_bindings`/`expand_end_bindings`
  //    so block 2 reuses block 1's 16-byte stack slot (`frame_size_bytes == 16`, not `32`).
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(
        CStatement::VariableDeclaration(CType::S32(), "sum", CExpression::Integer(0)));

    auto blk1 = std::make_unique<CompoundStatement>();
    blk1->AddStatement(
        CStatement::VariableDeclaration(CType::S32(), "a", nullptr, /*array_size=*/4));
    blk1->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=", CExpression::ArrayIndex(CExpression::Identifier("a"), CExpression::Integer(0)),
        CExpression::Identifier("k"))));
    blk1->AddStatement(CStatement::Expression(CExpression::Assignment(
        "+=", CExpression::Identifier("sum"),
        CExpression::ArrayIndex(CExpression::Identifier("a"), CExpression::Integer(0)))));
    body->AddStatement(std::move(blk1));

    auto blk2 = std::make_unique<CompoundStatement>();
    blk2->AddStatement(
        CStatement::VariableDeclaration(CType::S32(), "b", nullptr, /*array_size=*/4));
    blk2->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=", CExpression::ArrayIndex(CExpression::Identifier("b"), CExpression::Integer(0)),
        CExpression::Binary("+", CExpression::Identifier("k"), CExpression::Integer(1)))));
    blk2->AddStatement(CStatement::Expression(CExpression::Assignment(
        "+=", CExpression::Identifier("sum"),
        CExpression::ArrayIndex(CExpression::Identifier("b"), CExpression::Integer(0)))));
    body->AddStatement(std::move(blk2));

    body->AddStatement(CStatement::Return(CExpression::Identifier("sum")));
    FunctionDeclaration fn(CType::S32(), "diff_sibling_blocks", {{CType::S32(), "k"}},
                           std::move(body));
    ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
s32 diff_sibling_blocks(s32 k) {
  s32 sum = 0;
  { s32 a[4]; a[0] = k; sum += a[0]; }
  { s32 b[4]; b[0] = k + 1; sum += b[0]; }
  return sum;
}
)");
  }

  // 2. `-O0` (`obey_regdecls == 1`) with multiple `register` and non-`register` locals:
  //    `FinishFunctionBindings` and nested `expand_end_bindings` must emit `(use ...)`
  //    in GCC's exact reverse-declaration (`getdecls()`) order.
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::VariableDeclaration(
        CType::S32(), "r1",
        CExpression::Binary("+", CExpression::Identifier("a"), CExpression::Integer(1)),
        std::nullopt, std::string("")));
    body->AddStatement(CStatement::VariableDeclaration(
        CType::S32(), "r2",
        CExpression::Binary("+", CExpression::Identifier("a"), CExpression::Integer(2)),
        std::nullopt, std::string("")));
    body->AddStatement(CStatement::VariableDeclaration(
        CType::S32(), "s",
        CExpression::Binary("+", CExpression::Identifier("r1"), CExpression::Identifier("r2"))));
    auto inner = std::make_unique<CompoundStatement>();
    inner->AddStatement(CStatement::VariableDeclaration(
        CType::S32(), "inner_r",
        CExpression::Binary("*", CExpression::Identifier("s"), CExpression::Integer(3)),
        std::nullopt, std::string("")));
    inner->AddStatement(CStatement::Expression(CExpression::Assignment(
        "+=", CExpression::Identifier("s"), CExpression::Identifier("inner_r"))));
    body->AddStatement(std::move(inner));
    body->AddStatement(CStatement::Return(CExpression::Identifier("s")));
    FunctionDeclaration fn(CType::S32(), "diff_o0_reg_locals", {{CType::S32(), "a"}},
                           std::move(body));
    ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
s32 diff_o0_reg_locals(s32 a) {
  register s32 r1 = a + 1;
  register s32 r2 = a + 2;
  s32 s = r1 + r2;
  {
    register s32 inner_r = s * 3;
    s += inner_r;
  }
  return s;
}
)",
                                  {"-O0", "-mips3"}, /*check_post_instantiate=*/true,
                                  /*optimize_level=*/0);
  }

  // 3. Two consecutive `RunExpandFunction` calls with overlapping string literals and NO
  //    intervening `cc1` compilation must reset `const_hash_table` so `$LC0`/`$LC1` never collide.
  {
    CType str_sink_sig =
        CType::Function(CType::S32(), {CType::Named("char").MakeConst().MakePointer(),
                                       CType::Named("char").MakeConst().MakePointer()});

    auto body1 = std::make_unique<CompoundStatement>();
    std::vector<std::unique_ptr<CExpression>> args1;
    args1.push_back(CExpression::String("alpha"));
    args1.push_back(CExpression::String("beta"));
    body1->AddStatement(CStatement::Return(
        CExpression::Call(CExpression::Identifier("SinkPair"), std::move(args1))));
    FunctionDeclaration fn1(CType::S32(), "diff_str_fn1", {}, std::move(body1));
    fn1.AddExternalDeclaration("SinkPair", str_sink_sig);

    auto body2 = std::make_unique<CompoundStatement>();
    std::vector<std::unique_ptr<CExpression>> args2;
    args2.push_back(CExpression::String("gamma"));
    args2.push_back(CExpression::String("alpha"));
    body2->AddStatement(CStatement::Return(
        CExpression::Call(CExpression::Identifier("SinkPair"), std::move(args2))));
    FunctionDeclaration fn2(CType::S32(), "diff_str_fn2", {}, std::move(body2));
    fn2.AddExternalDeclaration("SinkPair", str_sink_sig);

    // Run `fn1` then `fn2` back-to-back via `RunExpandFunction` without calling `cc1` in between.
    hooks.ApplyCompilationProfile(
        CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}});
    (void)hooks.RunExpandFunction(ctx, fn1, /*run_instantiate_virtual_regs=*/false);
    const RtlControlFlowGraph fn2_back_to_back =
        hooks.RunExpandFunction(ctx, fn2, /*run_instantiate_virtual_regs=*/false);

    // Compare `fn2_back_to_back` directly against a fresh `cc1` compilation of `fn2`.
    const std::string fn2_src = R"(
typedef signed int s32;
extern s32 SinkPair(const char*, const char*);
s32 diff_str_fn2(void) { return SinkPair("gamma", "alpha"); }
)";
    const FunctionCompilationTrace cc1_trace =
        hooks.TraceForwardCompilation(fn2_src, "diff_str_fn2", {"-O2", "-mips3"}, "diff_str_fn2");
    ASSERT_TRUE(cc1_trace.pass_snapshots.contains(RtlPassKind::kRtl));
    const RtlCfgPassComparison cmp = fn2_back_to_back.CompareAgainstAlphaEquivalent(
        cc1_trace.pass_snapshots.at(RtlPassKind::kRtl));
    EXPECT_TRUE(cmp.MatchesExactly()) << cmp.mismatch_detail;
  }

  // 4. Undeclared external global function pointer via `SymbolType()` (indirect call) and
  //    undeclared external direct function passed as a callback argument + called.
  {
    CType cb_ptr_type = CType::FunctionPointer(CType::S32(), {CType::S32(), CType::S32()});
    CType cb_fn_type = CType::Function(CType::S32(), {CType::S32(), CType::S32()});
    CType reg_sig = CType::Function(CType::S32(), {cb_ptr_type});

    auto body = std::make_unique<CompoundStatement>();
    std::vector<std::unique_ptr<CExpression>> g_args;
    g_args.push_back(CExpression::Identifier("a"));
    g_args.push_back(CExpression::Identifier("b"));
    body->AddStatement(CStatement::VariableDeclaration(
        CType::S32(), "r1",
        CExpression::Call(CExpression::Identifier("g_cb", cb_ptr_type), std::move(g_args))));

    std::vector<std::unique_ptr<CExpression>> reg_args;
    reg_args.push_back(CExpression::Identifier("MyCallback", cb_fn_type));
    body->AddStatement(CStatement::VariableDeclaration(
        CType::S32(), "r2",
        CExpression::Call(CExpression::Identifier("RegisterCb", reg_sig), std::move(reg_args))));

    std::vector<std::unique_ptr<CExpression>> direct_args;
    direct_args.push_back(CExpression::Identifier("r1"));
    direct_args.push_back(CExpression::Identifier("r2"));
    body->AddStatement(CStatement::Return(CExpression::Call(
        CExpression::Identifier("MyCallback", cb_fn_type), std::move(direct_args))));

    FunctionDeclaration fn(CType::S32(), "diff_extern_fnptr_and_cb",
                           {{CType::S32(), "a"}, {CType::S32(), "b"}}, std::move(body));
    ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
extern s32 (*g_cb)(s32, s32);
extern s32 MyCallback(s32, s32);
extern s32 RegisterCb(s32 (*)(s32, s32));
s32 diff_extern_fnptr_and_cb(s32 a, s32 b) {
  s32 r1 = g_cb(a, b);
  s32 r2 = RegisterCb(MyCallback);
  return MyCallback(r1, r2);
}
)");
  }

  // 5. High-bit hex `LL` literal (`0x8000000000000000LL`) must be typed `unsigned long long`
  //    (emitting unsigned `ltu:DI`) while negative decimal `LL` stays signed (`lt:DI`).
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::Return(CExpression::Binary(
        "+",
        CExpression::Binary("<", CExpression::Identifier("x"),
                            CExpression::Integer(static_cast<int64_t>(0x8000000000000000ULL),
                                                 /*is_hex=*/true, /*is_unsigned=*/false,
                                                 /*is_long_long=*/true)),
        CExpression::Binary("<", CExpression::Identifier("x"),
                            CExpression::Integer(-10000000000LL, /*is_hex=*/false,
                                                 /*is_unsigned=*/false,
                                                 /*is_long_long=*/true)))));
    FunctionDeclaration fn(CType::S32(), "diff_hex_hi64_cmp", {{CType::S64(), "x"}},
                           std::move(body));
    // Use native `int`/`long long` matching `BuildCTypeTree(S32/S64)` directly
    // (a `typedef signed int s32` creates a distinct type variant in GCC 2.7.2
    // that triggers `fold-const.c:3252-3261`'s `NOP_EXPR`-into-`COND_EXPR` push).
    ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
int diff_hex_hi64_cmp(long long x) {
  return (x < 0x8000000000000000LL) + (x < -10000000000LL);
}
)");
  }

  // 6. Array declaration with a stray `register_annotation` must lower as a stack array
  //    (matching `VariableDeclarationStatement::ToString` and `cc1`), and lone `CType::Void()`
  //    parameter in `FunctionDeclaration` must lower as a zero-parameter function.
  {
    auto body = std::make_unique<CompoundStatement>();
    body->AddStatement(CStatement::VariableDeclaration(CType::U8(), "buf", nullptr,
                                                       /*array_size=*/4, std::string("$16")));
    body->AddStatement(CStatement::Expression(CExpression::Assignment(
        "=", CExpression::ArrayIndex(CExpression::Identifier("buf"), CExpression::Integer(0)),
        CExpression::Integer(7))));
    body->AddStatement(CStatement::Return(
        CExpression::ArrayIndex(CExpression::Identifier("buf"), CExpression::Integer(0))));
    FunctionDeclaration fn(CType::S32(), "diff_array_reg_guard_and_void_param",
                           {{CType::Void(), ""}}, std::move(body));
    ExpectAstMatchesCc1InitialRtl(ctx, hooks, fn, R"(
s32 diff_array_reg_guard_and_void_param(void) {
  u8 buf[4];
  buf[0] = 7;
  return buf[0];
}
)");
  }
}

TEST(GccContextDifferentialExpandTest, ReorgUnfilledSlotsObstackLifecycleAndChunkGrowth) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  // 1. Round 2 HIGH #1 regression: `RunFillSimpleDelaySlots(/*non_jumps_p=*/1)` leaves
  //    an unfilled `JUMP_INSN` in `unfilled_slots_obstack`; immediately invoking
  //    `TraceForwardCompilation` (`permanent_allocation(1)` + `cc1` `dbr_schedule`)
  //    must reset `unfilled_slots_obstack` so `cc1` never dereferences freed RTL.
  {
    RtlControlFlowGraph jump_cfg;
    jump_cfg.pass = RtlPassKind::kSched2;
    jump_cfg.rpo_blocks.resize(2);
    jump_cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 1))");
    jump_cfg.rpo_blocks[0].AddPatternOnly("(set (pc) (label_ref L0))");
    jump_cfg.rpo_blocks[0].successors = {1};
    jump_cfg.rpo_blocks[1].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    ctx.MaterializeFromCfg(jump_cfg);
    hooks.RunFillSimpleDelaySlots(/*non_jumps_p=*/1);

    const FunctionCompilationTrace trace = hooks.TraceForwardCompilation(
        "int after_reorg_subpass(int a, int b) { if (a) return b + 1; return b - 1; }\n",
        "after_reorg_subpass", {"-O2", "-mips3"}, "after_reorg_subpass");
    ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kDbr));
    EXPECT_FALSE(trace.pass_snapshots.at(RtlPassKind::kDbr).rpo_blocks.empty());
  }

  // 2. Round 2 MEDIUM #2 regression: > 507 delay-slot insns overflow the initial 4096-byte
  //    `unfilled_slots_obstack` chunk (`_obstack_newchunk`). Both `PrepareReorgState`
  //    (`maybe_empty_object = 1`) and `RunDbrSchedule` must survive chunk growth and teardown
  //    without `obstack_free` calling `abort()`.
  {
    constexpr size_t kNumBlocks = 535;
    RtlControlFlowGraph big_cfg;
    big_cfg.pass = RtlPassKind::kSched2;
    big_cfg.rpo_blocks.resize(kNumBlocks);
    for (size_t i = 0; i + 1 < kNumBlocks; ++i) {
      big_cfg.rpo_blocks[i].AddPatternOnly(
          "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L" +
          std::to_string(i) + ") (pc)))");
      big_cfg.rpo_blocks[i].successors = {i + 1, i + 1};
    }
    big_cfg.rpo_blocks[kNumBlocks - 1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    big_cfg.rpo_blocks[kNumBlocks - 1].AddPatternOnly(
        "(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    ctx.MaterializeFromCfg(big_cfg);
    hooks.RunFillSimpleDelaySlots(/*non_jumps_p=*/1);

    ctx.MaterializeFromCfg(big_cfg);
    hooks.RunDbrSchedule();
    const RtlControlFlowGraph post_dbr = ctx.DematerializeToCfg(ctx.GetInsns(), RtlPassKind::kDbr);
    EXPECT_FALSE(post_dbr.rpo_blocks.empty());
  }
}

TEST(GccHarnessTest, InvertInstantiateVirtualRegsForwardsCompilationProfile) {
  class RecordingVirtualRegsProvider final : public SubfunctionInverseProvider {
   public:
    explicit RecordingVirtualRegsProvider(RtlControlFlowGraph preimage)
        : preimage_(std::move(preimage)) {}

    RtlControlFlowGraph InvertInstantiateVirtualRegs(
        const RtlControlFlowGraph& /*x*/, const CompilationProfile& profile) const override {
      seen_profiles.push_back(profile);
      return preimage_;
    }

    mutable std::vector<CompilationProfile> seen_profiles;

   private:
    RtlControlFlowGraph preimage_;
  };

  class LegacyOneArgVirtualRegsProvider final : public SubfunctionInverseProvider {
   public:
    explicit LegacyOneArgVirtualRegsProvider(RtlControlFlowGraph preimage)
        : preimage_(std::move(preimage)) {}

    RtlControlFlowGraph InvertInstantiateVirtualRegs(
        const RtlControlFlowGraph& /*x*/) const override {
      ++one_arg_calls;
      return preimage_;
    }

    mutable int one_arg_calls = 0;

   private:
    RtlControlFlowGraph preimage_;
  };

  static constexpr std::string_view kSrc = R"c(
int vreg_profile_probe(int a, int b) {
  int local = a + b;
  return local;
}
)c";

  auto find_vreg_snap = [](const FunctionCompilationTrace& trace) {
    for (const SubfunctionBoundarySnapshot& s : trace.subfunction_snapshots) {
      if (s.subfunction_id == SubfunctionId::kInstantiateVirtualRegs) {
        return &s;
      }
    }
    return static_cast<const SubfunctionBoundarySnapshot*>(nullptr);
  };

  GccContext ctx;
  FunctionHooks hooks(&ctx);

  const std::vector<std::pair<int, std::vector<std::string>>> profiles = {
      {2, {"-O2", "-mips3"}},
      {0, {"-O0", "-mips1", "-mabicalls"}},
  };
  for (const auto& [opt_level, flags] : profiles) {
    const FunctionCompilationTrace trace =
        hooks.TraceForwardCompilation(kSrc, "vreg_profile_probe", flags, "vreg_prof");
    const SubfunctionBoundarySnapshot* snap = find_vreg_snap(trace);
    ASSERT_NE(snap, nullptr);

    RecordingVirtualRegsProvider recording_provider(snap->pre_state);
    RightInverseVerifier recording_verifier(&ctx, &hooks, &recording_provider);

    const RightInverseResult boundary_res =
        recording_verifier.VerifySubfunctionBoundaryRightInverse(*snap);
    EXPECT_TRUE(boundary_res.matches) << boundary_res.diff_detail;
    ASSERT_EQ(recording_provider.seen_profiles.size(), 1u);
    EXPECT_EQ(recording_provider.seen_profiles[0].optimize_level, opt_level);
    EXPECT_EQ(recording_provider.seen_profiles[0].c_flags, flags);

    hooks.ApplyCompilationProfile(
        CompilationProfile{.optimize_level = opt_level, .c_flags = flags});
    recording_provider.seen_profiles.clear();
    const RightInverseResult direct_res =
        recording_verifier.VerifyInstantiateVirtualRegsRightInverse(snap->post_state);
    EXPECT_TRUE(direct_res.matches) << direct_res.diff_detail;
    ASSERT_EQ(recording_provider.seen_profiles.size(), 1u);
    EXPECT_EQ(recording_provider.seen_profiles[0].optimize_level, opt_level);
    EXPECT_EQ(recording_provider.seen_profiles[0].c_flags, flags);

    // Backward-compatible 1-arg virtual fallback works in both verifier entry points.
    LegacyOneArgVirtualRegsProvider legacy_provider(snap->pre_state);
    RightInverseVerifier legacy_verifier(&ctx, &hooks, &legacy_provider);
    EXPECT_TRUE(legacy_verifier.VerifySubfunctionBoundaryRightInverse(*snap).matches);
    hooks.ApplyCompilationProfile(
        CompilationProfile{.optimize_level = opt_level, .c_flags = flags});
    EXPECT_TRUE(legacy_verifier.VerifyInstantiateVirtualRegsRightInverse(snap->post_state).matches);
    EXPECT_EQ(legacy_provider.one_arg_calls, 2);

    // `CaptureSubfunctionBoundary` captures the identical `kInstantiateVirtualRegs`
    // pre/post boundary without executing downstream passes.
    RoundTripTestCase tc;
    tc.test_name = "vreg_capture_probe";
    tc.function_name = "vreg_profile_probe";
    tc.original_c = std::string(kSrc);
    tc.options.c_flags = flags;
    const SubfunctionBoundarySnapshot captured =
        hooks.CaptureSubfunctionBoundary(SubfunctionId::kInstantiateVirtualRegs, tc);
    EXPECT_EQ(captured.subfunction_id, SubfunctionId::kInstantiateVirtualRegs);
    EXPECT_EQ(captured.optimize_level, snap->optimize_level);
    EXPECT_EQ(captured.c_flags, snap->c_flags);
    EXPECT_TRUE(captured.pre_state.CompareAgainst(snap->pre_state).MatchesExactly());
    EXPECT_TRUE(captured.post_state.CompareAgainst(snap->post_state).MatchesExactly());
  }
}

TEST(GccHarnessTest, MultiOutputParallelAsmOperandsSharedInputVecValidation) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  // 1. Positive: valid 2-output `PARALLEL` `ASM_OPERANDS` with identical template,
  //    input vector, and input-constraint vector shares `fld[3]`/`fld[4]` pointers
  //    (`stmt.c:1500`) and executes `RunInstantiateVirtualRegs` under `-mdebuga`
  //    emitting a single S3 split sequence (`3` insns, `max_regno == 77`).
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kRtl;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.max_regno = 74;
    RtlBasicBlock blk;
    blk.id = 0;
    blk.AddPatternOnly(
        "(parallel[ "
        "(set (reg:SI 72) (asm_operands/v:SI (\"nop\") (\"=r\") 0 "
        "[ (mem:SI (plus:SI (reg:SI 69) (const_int 32760))) ] "
        "[ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
        "(set (reg:SI 73) (asm_operands/v:SI (\"nop\") (\"=r\") 1 "
        "[ (mem:SI (plus:SI (reg:SI 69) (const_int 32760))) ] "
        "[ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
        "] )");
    pre.rpo_blocks.push_back(std::move(blk));

    Rtx first = ctx.MaterializeFromCfg(pre, /*reset_function=*/true);
    ASSERT_NE(first, nullptr);
    Rtx insn = first;
    while (insn != nullptr && insn->code != kInsn) {
      insn = insn->fld[2].rtx;
    }
    ASSERT_NE(insn, nullptr);
    Rtx pat = insn->fld[3].rtx;
    ASSERT_NE(pat, nullptr);
    ASSERT_EQ(pat->code, kParallel);
    ASSERT_EQ(pat->fld[0].rtvec->num_elem, 2);
    Rtx asm0 = pat->fld[0].rtvec->elem[0].rtx->fld[1].rtx;
    Rtx asm1 = pat->fld[0].rtvec->elem[1].rtx->fld[1].rtx;
    EXPECT_EQ(asm1->fld[3].rtvec, asm0->fld[3].rtvec);
    EXPECT_EQ(asm1->fld[4].rtvec, asm0->fld[4].rtvec);

    hooks.ApplyCompilationProfile(
        CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mdebuga"}});
    const RtlControlFlowGraph post = hooks.RunInstantiateVirtualRegs(ctx, pre);
    ASSERT_EQ(post.rpo_blocks.size(), 1u);
    EXPECT_EQ(post.rpo_blocks[0].instructions.size(), 3u);
    EXPECT_EQ(post.sideband.max_regno, 77);
  }

  // 2. Negative: malformed `PARALLEL` combining two `ASM_OPERANDS` with different
  //    input expressions, different input constraints, or different templates MUST
  //    NOT share or overwrite `fld[3]`/`fld[4]`.
  const std::vector<std::string> mismatched_parallels = {
      // Mismatched input expression (`reg 69` vs `plus reg 69 4`).
      "(parallel[ "
      "(set (reg:SI 72) (asm_operands/v:SI (\"nop\") (\"=r\") 0 "
      "[ (mem:SI (reg:SI 69)) ] [ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
      "(set (reg:SI 73) (asm_operands/v:SI (\"nop\") (\"=r\") 1 "
      "[ (mem:SI (plus:SI (reg:SI 69) (const_int 4))) ] [ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
      "] )",
      // Mismatched input constraint (`"m"` vs `"r"`).
      "(parallel[ "
      "(set (reg:SI 72) (asm_operands/v:SI (\"nop\") (\"=r\") 0 "
      "[ (reg:SI 74) ] [ (asm_input:SI (\"m\")) ] (\"t.c\") 1)) "
      "(set (reg:SI 73) (asm_operands/v:SI (\"nop\") (\"=r\") 1 "
      "[ (reg:SI 74) ] [ (asm_input:SI (\"r\")) ] (\"t.c\") 1)) "
      "] )",
      // Mismatched template string (`"nop"` vs `"move %0,%1"`).
      "(parallel[ "
      "(set (reg:SI 72) (asm_operands/v:SI (\"nop\") (\"=r\") 0 "
      "[ (reg:SI 74) ] [ (asm_input:SI (\"r\")) ] (\"t.c\") 1)) "
      "(set (reg:SI 73) (asm_operands/v:SI (\"move %0,%1\") (\"=r\") 1 "
      "[ (reg:SI 74) ] [ (asm_input:SI (\"r\")) ] (\"t.c\") 1)) "
      "] )",
  };
  for (size_t idx = 0; idx < mismatched_parallels.size(); ++idx) {
    RtlControlFlowGraph bad;
    bad.pass = RtlPassKind::kRtl;
    bad.sideband.max_regno = 75;
    RtlBasicBlock blk;
    blk.id = 0;
    blk.AddPatternOnly(mismatched_parallels[idx]);
    bad.rpo_blocks.push_back(std::move(blk));

    Rtx first = ctx.MaterializeFromCfg(bad, /*reset_function=*/true);
    ASSERT_NE(first, nullptr) << "case " << idx;
    Rtx insn = first;
    while (insn != nullptr && insn->code != kInsn) {
      insn = insn->fld[2].rtx;
    }
    ASSERT_NE(insn, nullptr) << "case " << idx;
    Rtx pat = insn->fld[3].rtx;
    ASSERT_NE(pat, nullptr) << "case " << idx;
    ASSERT_EQ(pat->code, kParallel) << "case " << idx;
    ASSERT_EQ(pat->fld[0].rtvec->num_elem, 2) << "case " << idx;
    Rtx asm0 = pat->fld[0].rtvec->elem[0].rtx->fld[1].rtx;
    Rtx asm1 = pat->fld[0].rtvec->elem[1].rtx->fld[1].rtx;
    EXPECT_NE(asm1->fld[3].rtvec, asm0->fld[3].rtvec) << "case " << idx;
    EXPECT_NE(asm1->fld[4].rtvec, asm0->fld[4].rtvec) << "case " << idx;
    if (idx == 0) {
      EXPECT_NE(ctx.FormatRtx(asm0->fld[3].rtvec->elem[0].rtx),
                ctx.FormatRtx(asm1->fld[3].rtvec->elem[0].rtx));
    }
  }
}

TEST(GccHarnessTest, ApplyCompilerFlagsResetsFlagPicAcrossProfiles) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  const CompilationProfile non_pic{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const std::vector<std::pair<std::string, CompilationProfile>> pic_profiles = {
      {"mabicalls",
       CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mabicalls"}}},
      {"fpic", CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-fpic"}}},
      {"membedded_pic",
       CompilationProfile{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-membedded-pic"}}},
  };

  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kRtl;
  pre.sideband.outgoing_args_size = 0;
  pre.sideband.max_regno = 73;
  RtlBasicBlock blk;
  blk.id = 0;
  blk.AddPatternOnly(
      "(set (reg:SI 72) (plus:SI (reg:SI 69) "
      "(const:SI (plus:SI (symbol_ref:SI (\"g_arr\")) (const_int 40000)))))");
  pre.rpo_blocks.push_back(std::move(blk));

  for (const auto& [label, pic_prof] : pic_profiles) {
    hooks.ApplyCompilationProfile(pic_prof);
    EXPECT_NE(flag_pic, 0) << label;

    hooks.ApplyCompilationProfile(non_pic);
    EXPECT_EQ(flag_pic, 0) << label << " leaked flag_pic into non-PIC profile";

    const RtlControlFlowGraph post = hooks.RunInstantiateVirtualRegs(ctx, pre);
    ASSERT_EQ(post.rpo_blocks.size(), 1u) << label;
    ASSERT_EQ(post.rpo_blocks[0].instructions.size(), 2u) << label;
    EXPECT_EQ(post.rpo_blocks[0].instructions[0],
              "(set (reg:SI 73) "
              "(const:SI (plus:SI (symbol_ref:SI (\"g_arr\")) (const_int 40000))))")
        << label;
    EXPECT_EQ(post.rpo_blocks[0].instructions[1],
              "(set (reg:SI 72) (plus:SI (reg:SI 30 $fp) (reg:SI 73)))")
        << label;
    EXPECT_EQ(post.sideband.max_regno, 74) << label;
  }
}

TEST(GccHarnessTest, VerifyExpandFunctionEndForwardsActiveProfileAndSupportsLegacyOverload) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  auto make_small_struct = []() {
    auto rec = std::make_shared<CRecordType>();
    rec->tag = "SmallRet";
    rec->fields.push_back(CRecordField{.name = "a", .type = CType::S32()});
    return CType::Record(std::move(rec));
  };

  // 1. Positive: 2-arg `InvertExpandFunctionEnd(x, profile)` receives the exact
  //    active `CompilationProfile` and verifies live replay across profiles.
  class ProfileAwareProvider : public SubfunctionInverseProvider {
   public:
    absl::StatusOr<ExpandFunctionEndInput> InvertExpandFunctionEnd(
        const RtlControlFlowGraph& x, const CompilationProfile& profile) const override {
      seen_profiles.push_back(profile);
      ExpandFunctionEndInput in;
      in.body_cfg.pass = RtlPassKind::kRtl;
      if (return_bad_preimage) {
        in.func_decl =
            FunctionDeclaration(CType::S32(), "f", {}, std::make_unique<CompoundStatement>());
        return in;
      }
      if (return_error) {
        return absl::InvalidArgumentError("forced error");
      }
      const bool returns_struct =
          !x.rpo_blocks.empty() && !x.rpo_blocks.back().instructions.empty();
      if (returns_struct) {
        auto rec = std::make_shared<CRecordType>();
        rec->tag = "Agg20";
        for (int i = 0; i < 5; ++i) {
          rec->fields.push_back(
              CRecordField{.name = "f" + std::to_string(i), .type = CType::S32()});
        }
        in.func_decl = FunctionDeclaration(CType::Record(std::move(rec)), "f", {},
                                           std::make_unique<CompoundStatement>());
      } else {
        in.func_decl =
            FunctionDeclaration(CType::Void(), "f", {}, std::make_unique<CompoundStatement>());
      }
      return in;
    }

    mutable std::vector<CompilationProfile> seen_profiles;
    bool return_bad_preimage = false;
    bool return_error = false;
  };

  ProfileAwareProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  const std::vector<CompilationProfile> profiles = {
      {.optimize_level = 0, .c_flags = {"-O0", "-mips1"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips3", "-mlong64"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-freg-struct-return"}},
  };
  const FunctionDeclaration small_ret_fn(make_small_struct(), "f", {},
                                         std::make_unique<CompoundStatement>());
  RtlControlFlowGraph empty_body;
  empty_body.pass = RtlPassKind::kRtl;

  for (const CompilationProfile& prof : profiles) {
    hooks.ApplyCompilationProfile(prof);
    const RtlControlFlowGraph post_x = hooks.RunExpandFunctionEnd(ctx, empty_body, small_ret_fn);
    const RightInverseResult res = verifier.VerifyExpandFunctionEndRightInverse(post_x);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
  ASSERT_EQ(provider.seen_profiles.size(), profiles.size());
  for (size_t i = 0; i < profiles.size(); ++i) {
    EXPECT_EQ(provider.seen_profiles[i], profiles[i]);
  }

  // 2. Positive backward compatibility: a provider overriding ONLY the legacy
  //    1-arg `InvertExpandFunctionEnd(x)` is still invoked via base delegation.
  class LegacyOneArgProvider : public SubfunctionInverseProvider {
   public:
    absl::StatusOr<ExpandFunctionEndInput> InvertExpandFunctionEnd(
        const RtlControlFlowGraph& /*x*/) const override {
      invoked_count += 1;
      ExpandFunctionEndInput in;
      in.body_cfg.pass = RtlPassKind::kRtl;
      in.func_decl =
          FunctionDeclaration(CType::Void(), "f", {}, std::make_unique<CompoundStatement>());
      return in;
    }
    mutable int invoked_count = 0;
  };

  LegacyOneArgProvider legacy;
  RightInverseVerifier legacy_verifier(&ctx, &hooks, &legacy);
  hooks.ApplyCompilationProfile({.optimize_level = 2, .c_flags = {"-O2", "-mips1"}});
  const FunctionDeclaration void_fn(CType::Void(), "f", {}, std::make_unique<CompoundStatement>());
  const RtlControlFlowGraph void_post = hooks.RunExpandFunctionEnd(ctx, empty_body, void_fn);
  const RightInverseResult legacy_res =
      legacy_verifier.VerifyExpandFunctionEndRightInverse(void_post);
  EXPECT_TRUE(legacy_res.matches) << legacy_res.diff_detail;
  EXPECT_EQ(legacy.invoked_count, 1);

  // 3. Negative: mismatched preimage and error status both fail verification.
  const RtlControlFlowGraph agg_post = hooks.RunExpandFunctionEnd(ctx, empty_body, small_ret_fn);
  ASSERT_EQ(agg_post.rpo_blocks.size(), 1u);
  ASSERT_EQ(agg_post.rpo_blocks[0].instructions.size(), 2u);

  provider.return_bad_preimage = true;
  const RightInverseResult bad_res = verifier.VerifyExpandFunctionEndRightInverse(agg_post);
  EXPECT_FALSE(bad_res.matches);

  provider.return_bad_preimage = false;
  provider.return_error = true;
  const RightInverseResult err_res = verifier.VerifyExpandFunctionEndRightInverse(agg_post);
  EXPECT_FALSE(err_res.matches);
}

TEST(GccHarnessTest, ApplyCompilerFlagsResetsStructReturnPackStructAndFloatStoreAcrossProfiles) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  const CompilationProfile default_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile default_o0{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};

  auto s32_struct = std::make_shared<CRecordType>();
  s32_struct->tag = "WordStruct";
  s32_struct->fields.push_back(CRecordField{.name = "a", .type = CType::S32()});
  const FunctionDeclaration ret_word_struct_fn(CType::Record(s32_struct), "ret_s", {},
                                               std::make_unique<CompoundStatement>());
  RtlControlFlowGraph empty_body;
  empty_body.pass = RtlPassKind::kRtl;

  // 1. `-freg-struct-return` and `-fno-pcc-struct-return` must not leak into default `-O2`.
  for (const char* flag : {"-freg-struct-return", "-fno-pcc-struct-return"}) {
    hooks.ApplyCompilationProfile({.optimize_level = 2, .c_flags = {"-O2", "-mips1", flag}});
    EXPECT_EQ(flag_pcc_struct_return, 0) << flag;
    const RtlControlFlowGraph reg_ret =
        hooks.RunExpandFunctionEnd(ctx, empty_body, ret_word_struct_fn);
    ASSERT_EQ(reg_ret.rpo_blocks.size(), 1u) << flag;
    EXPECT_TRUE(reg_ret.rpo_blocks[0].instructions.empty()) << flag;

    hooks.ApplyCompilationProfile(default_o2);
    EXPECT_EQ(flag_pcc_struct_return, 1) << flag << " leaked into default profile";
    const RtlControlFlowGraph pcc_ret =
        hooks.RunExpandFunctionEnd(ctx, empty_body, ret_word_struct_fn);
    ASSERT_EQ(pcc_ret.rpo_blocks.size(), 1u) << flag;
    ASSERT_EQ(pcc_ret.rpo_blocks[0].instructions.size(), 2u) << flag;
    EXPECT_EQ(pcc_ret.rpo_blocks[0].instructions[0], "(set (reg/i:SI 2 v0) (reg/v:SI 72))");
    EXPECT_EQ(pcc_ret.rpo_blocks[0].instructions[1], "(use (reg/i:SI 2 v0))");
  }

  // 2. `-fpack-struct` must not leak into subsequent unpacked profiles.
  auto packed_probe = std::make_shared<CRecordType>();
  packed_probe->tag = "PackProbe";
  packed_probe->fields.push_back(CRecordField{.name = "a", .type = CType::S8()});
  packed_probe->fields.push_back(CRecordField{.name = "b", .type = CType::S16()});
  const FunctionDeclaration pack_param_fn(CType::Void(), "pack_p",
                                          {CParameter{CType::Record(packed_probe), "p"}},
                                          std::make_unique<CompoundStatement>());

  hooks.ApplyCompilationProfile(
      {.optimize_level = 0, .c_flags = {"-O0", "-mips1", "-fpack-struct"}});
  EXPECT_EQ(flag_pack_struct, 1);
  // Packed `{s8, s16}` has size 3 < 4 (`BLKmode`), allocating shift pseudo 72 at `-O0`.
  const RtlControlFlowGraph packed_post =
      hooks.RunExpandFunctionEnd(ctx, empty_body, pack_param_fn);
  ASSERT_EQ(packed_post.rpo_blocks.size(), 2u);
  ASSERT_EQ(packed_post.rpo_blocks[0].instructions.size(), 1u);
  EXPECT_EQ(packed_post.rpo_blocks[0].instructions[0], "(use (reg:SI 72))");

  hooks.ApplyCompilationProfile(default_o0);
  EXPECT_EQ(flag_pack_struct, 0);
  // Unpacked `{s8, s16}` has size 4 (`BLKmode`, `align = 16 < 32`), so NO shift pseudo at `-O0`.
  const RtlControlFlowGraph unpacked_post =
      hooks.RunExpandFunctionEnd(ctx, empty_body, pack_param_fn);
  ASSERT_EQ(unpacked_post.rpo_blocks.size(), 1u);
  EXPECT_TRUE(unpacked_post.rpo_blocks[0].instructions.empty());

  // 3. `-ffloat-store` must not leak into subsequent profiles.
  const FunctionDeclaration float_param_fn(CType::Void(), "fp_p", {CParameter{CType::F32(), "x"}},
                                           std::make_unique<CompoundStatement>());
  hooks.ApplyCompilationProfile(
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-ffloat-store"}});
  EXPECT_EQ(flag_float_store, 1);
  const RtlControlFlowGraph fstore_post =
      hooks.RunExpandFunctionEnd(ctx, empty_body, float_param_fn);
  EXPECT_EQ(fstore_post.sideband.max_regno, 72);

  hooks.ApplyCompilationProfile(default_o2);
  EXPECT_EQ(flag_float_store, 0);
  const RtlControlFlowGraph normal_fp_post =
      hooks.RunExpandFunctionEnd(ctx, empty_body, float_param_fn);
  EXPECT_EQ(normal_fp_post.sideband.max_regno, 73);
}

TEST(GccHarnessTest, ApplyCompilerFlagsSyncsLongAndCachedPointerTypesForMlong64) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  const CompilationProfile mips3_32{.optimize_level = 2, .c_flags = {"-O2", "-mips3"}};
  const CompilationProfile mips3_long64{.optimize_level = 2,
                                        .c_flags = {"-O2", "-mips3", "-mlong64"}};
  const CompilationProfile mips3_long64_regret{
      .optimize_level = 2, .c_flags = {"-O2", "-mips3", "-mlong64", "-freg-struct-return"}};

  const CType t_long = CType::Named("long");
  const CType t_ulong = CType::Named("unsigned long");
  const CType t_const_long = CType::Named("long").MakeConst();
  const CType t_int_ptr = CType::S32().MakePointer();
  const CType t_int_ptr_ptr = CType::S32().MakePointer().MakePointer();
  const CType t_const_int_ptr = CType::S32().MakeConst().MakePointer();
  const CType t_void_ptr = CType::Void().MakePointer();
  const CType t_const_void_ptr = CType::Void().MakeConst().MakePointer();
  const CType t_fn_ptr_int = CType::FunctionPointer(CType::S32(), {CType::S32()});
  const CType t_fn_ptr_void = CType::FunctionPointer(CType::Void(), {});

  auto make_wrap_struct = [](std::string tag, CType field_type) {
    auto rec = std::make_shared<CRecordType>();
    rec->tag = std::move(tag);
    rec->fields.push_back(CRecordField{.name = "f", .type = std::move(field_type)});
    return CType::Record(std::move(rec));
  };
  auto ptr_and_int = std::make_shared<CRecordType>();
  ptr_and_int->tag = "PtrAndInt";
  ptr_and_int->fields.push_back(CRecordField{.name = "p", .type = t_int_ptr});
  ptr_and_int->fields.push_back(CRecordField{.name = "n", .type = CType::S32()});
  auto fn_ptr_and_int = std::make_shared<CRecordType>();
  fn_ptr_and_int->tag = "FnPtrAndInt";
  fn_ptr_and_int->fields.push_back(CRecordField{.name = "cb", .type = t_fn_ptr_int});
  fn_ptr_and_int->fields.push_back(CRecordField{.name = "n", .type = CType::S32()});

  RtlControlFlowGraph empty_body;
  empty_body.pass = RtlPassKind::kRtl;
  const FunctionDeclaration ret_ptr_and_int_fn(CType::Record(ptr_and_int), "ret_pi", {},
                                               std::make_unique<CompoundStatement>());
  const FunctionDeclaration ret_fn_ptr_and_int_fn(CType::Record(fn_ptr_and_int), "ret_fpi", {},
                                                  std::make_unique<CompoundStatement>());

  // Step 1: Populate permanent cached pointers (including `type_hash_table` function pointers)
  // & qualified variants under 32-bit `-mips3`.
  hooks.ApplyCompilationProfile(mips3_32);
  ctx.BeginFunction("long64_probe_32a");
  for (const CType& t : {t_long, t_ulong, t_const_long, t_int_ptr, t_int_ptr_ptr, t_const_int_ptr,
                         t_void_ptr, t_const_void_ptr, t_fn_ptr_int, t_fn_ptr_void}) {
    EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(t)), 4) << t.ToString();
  }
  EXPECT_EQ(TreeTypeSizeBytes(sizetype), 4);
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(CType::Record(ptr_and_int))), 8);
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(CType::Record(fn_ptr_and_int))), 8);

  // Step 2: Switch to `-mips3 -mlong64` — previously cached `long`, `T*`, `T**`, `const T*`,
  // function pointers (`type_hash_table`), and `sizetype` must all widen to 8 bytes while `s32`
  // remains 4 bytes.
  hooks.ApplyCompilationProfile(mips3_long64);
  ctx.BeginFunction("long64_probe_64");
  for (const CType& t : {t_long, t_ulong, t_const_long, t_int_ptr, t_int_ptr_ptr, t_const_int_ptr,
                         t_void_ptr, t_const_void_ptr, t_fn_ptr_int, t_fn_ptr_void}) {
    EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(t)), 8) << t.ToString();
  }
  EXPECT_EQ(TreeTypeSizeBytes(sizetype), 8);
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(CType::S32())), 4);
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(make_wrap_struct("WLong", t_long))), 8);
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(make_wrap_struct("WPtr", t_int_ptr))), 8);
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(make_wrap_struct("WPtr2", t_int_ptr_ptr))), 8);
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(make_wrap_struct("WCPtr", t_const_int_ptr))), 8);
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(make_wrap_struct("WFnPtr", t_fn_ptr_int))), 8);
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(CType::Record(ptr_and_int))), 16);
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(CType::Record(fn_ptr_and_int))), 16);

  const RtlControlFlowGraph post_64 =
      hooks.RunExpandFunctionEnd(ctx, empty_body, ret_ptr_and_int_fn);
  ASSERT_EQ(post_64.rpo_blocks.size(), 1u);
  ASSERT_EQ(post_64.rpo_blocks[0].instructions.size(), 2u);
  EXPECT_EQ(post_64.rpo_blocks[0].instructions[0], "(set (reg/i:DI 2 v0) (reg/v:DI 72))");
  EXPECT_EQ(post_64.rpo_blocks[0].instructions[1], "(use (reg/i:DI 2 v0))");

  // Under `-mips3 -mlong64 -freg-struct-return`, single-word 64-bit `struct { const int* p; }`,
  // `struct { long f; }`, and `struct { int (*cb)(int); }` have `DImode` (returned in register),
  // whereas 16-byte `struct { int (*cb)(int); int n; }` is `BLKmode` (returned in memory).
  hooks.ApplyCompilationProfile(mips3_long64_regret);
  const FunctionDeclaration ret_wlong(make_wrap_struct("WLongR", t_long), "rl", {},
                                      std::make_unique<CompoundStatement>());
  const FunctionDeclaration ret_wcptr(make_wrap_struct("WCPtrR", t_const_int_ptr), "rp", {},
                                      std::make_unique<CompoundStatement>());
  const FunctionDeclaration ret_wfnptr(make_wrap_struct("WFnPtrR", t_fn_ptr_int), "rf", {},
                                       std::make_unique<CompoundStatement>());
  EXPECT_TRUE(
      hooks.RunExpandFunctionEnd(ctx, empty_body, ret_wlong).rpo_blocks[0].instructions.empty());
  EXPECT_TRUE(
      hooks.RunExpandFunctionEnd(ctx, empty_body, ret_wcptr).rpo_blocks[0].instructions.empty());
  EXPECT_TRUE(
      hooks.RunExpandFunctionEnd(ctx, empty_body, ret_wfnptr).rpo_blocks[0].instructions.empty());
  const RtlControlFlowGraph post_fpi_64 =
      hooks.RunExpandFunctionEnd(ctx, empty_body, ret_fn_ptr_and_int_fn);
  ASSERT_EQ(post_fpi_64.rpo_blocks.size(), 1u);
  ASSERT_EQ(post_fpi_64.rpo_blocks[0].instructions.size(), 2u);
  EXPECT_EQ(post_fpi_64.rpo_blocks[0].instructions[0], "(set (reg/i:DI 2 v0) (reg/v:DI 72))");
  EXPECT_EQ(post_fpi_64.rpo_blocks[0].instructions[1], "(use (reg/i:DI 2 v0))");

  // Step 3: Switch BACK to 32-bit `-mips3` — all cached types must revert cleanly to 4 bytes.
  hooks.ApplyCompilationProfile(mips3_32);
  ctx.BeginFunction("long64_probe_32b");
  for (const CType& t : {t_long, t_ulong, t_const_long, t_int_ptr, t_int_ptr_ptr, t_const_int_ptr,
                         t_void_ptr, t_const_void_ptr, t_fn_ptr_int, t_fn_ptr_void}) {
    EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(t)), 4) << t.ToString();
  }
  EXPECT_EQ(TreeTypeSizeBytes(sizetype), 4);
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(CType::Record(ptr_and_int))), 8);
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(CType::Record(fn_ptr_and_int))), 8);

  const RtlControlFlowGraph post_32 =
      hooks.RunExpandFunctionEnd(ctx, empty_body, ret_ptr_and_int_fn);
  ASSERT_EQ(post_32.rpo_blocks.size(), 1u);
  ASSERT_EQ(post_32.rpo_blocks[0].instructions.size(), 2u);
  EXPECT_EQ(post_32.rpo_blocks[0].instructions[0], "(set (reg/i:SI 2 v0) (reg/v:SI 72))");
  EXPECT_EQ(post_32.rpo_blocks[0].instructions[1], "(use (reg/i:SI 2 v0))");
}

TEST(GccHarnessTest, ApplyCompilerFlagsSafelyIgnoresUnrecognizedFOptionsWithinBounds) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  hooks.ApplyCompilationProfile({
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-fnonexistent-alpha-opt", "-fno-nonexistent-beta-opt",
                  "-freg-struct-return", "-fpack-struct", "-ffloat-store"},
  });
  EXPECT_EQ(flag_pcc_struct_return, 0);
  EXPECT_EQ(flag_pack_struct, 1);
  EXPECT_EQ(flag_float_store, 1);

  hooks.ApplyCompilationProfile({
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-fno-nonexistent-gamma-opt", "-fnonexistent-delta-opt"},
  });
  EXPECT_EQ(flag_pcc_struct_return, 1);
  EXPECT_EQ(flag_pack_struct, 0);
  EXPECT_EQ(flag_float_store, 0);
}

TEST(GccHarnessTest,
     SyncBuiltinTypesHandlesPermanentArraysMint64NegatedCharFlagsRnamesAndFOptions) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);

  // 1. Populate permanent `ARRAY_TYPE`s (`long[1]`, `long[2]`, `void*[2]`, `long[2][3]`)
  //    into `type_hash_table[59]` via file-scope declarations under 32-bit `-mips1`.
  const std::string c_src = R"(
long g_arr1[1];
long g_arr2[2];
void *g_parr2[2];
long g_mat[2][3];
int SeedPermanentArrays(void) { return (int)(g_arr1[0] + g_arr2[0]); }
)";
  (void)hooks.CompileCSourceToInitialRtlCfg(c_src, "SeedPermanentArrays", {"-O2", "-mips1"});

  auto make_array_type = [](CType elem, std::vector<size_t> dims) {
    elem.array_dimensions = std::move(dims);
    return elem;
  };
  auto make_wrap_struct = [](std::string tag, CType field_type) {
    auto rec = std::make_shared<CRecordType>();
    rec->tag = std::move(tag);
    rec->fields = {{.name = "f", .type = std::move(field_type)}};
    return CType::Record(std::move(rec));
  };
  CType t_long;
  t_long.name = "long";
  CType t_void_ptr = CType::Void();
  t_void_ptr.pointer_depth = 1;
  const CType t_long_1 = make_array_type(t_long, {1});
  const CType t_long_2 = make_array_type(t_long, {2});
  const CType t_vptr_2 = make_array_type(t_void_ptr, {2});
  const CType t_long_2x3 = make_array_type(t_long, {2, 3});
  CType t_fn_int = CType::Void();
  t_fn_int.function_type = std::make_shared<CFunctionType>(CFunctionType{
      .return_type = CType::S32(),
      .parameter_types = {CType::S32()},
      .is_prototyped = true,
      .is_variadic = false,
  });

  // Switch to `-mips3 -mlong64 -freg-struct-return`: cached permanent arrays & function types
  // must re-layout to 64-bit sizes/modes (`long[1]=8B`, `long[2]=16B`, `void*[2]=16B`,
  // `long[2][3]=48B`, `int(int)=16B`).
  const CompilationProfile mips3_long64_reg{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips3", "-mlong64", "-freg-struct-return"},
  };
  hooks.ApplyCompilationProfile(mips3_long64_reg);
  ctx.BeginFunction("perm_arr_64");
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(make_wrap_struct("WL1_64", t_long_1))), 8);
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(make_wrap_struct("WL2_64", t_long_2))), 16);
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(make_wrap_struct("WP2_64", t_vptr_2))), 16);
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(make_wrap_struct("WM_64", t_long_2x3))), 48);
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(t_fn_int)), 16);

  RtlControlFlowGraph empty_body;
  empty_body.pass = RtlPassKind::kRtl;
  empty_body.sideband.max_regno = 73;
  empty_body.rpo_blocks.push_back(RtlBasicBlock{});
  const FunctionDeclaration ret_w2(make_wrap_struct("WL2Ret", t_long_2), "rw2", {},
                                   std::make_unique<CompoundStatement>());
  const RtlControlFlowGraph post_w2_64 = hooks.RunExpandFunctionEnd(ctx, empty_body, ret_w2);
  ASSERT_EQ(post_w2_64.rpo_blocks.size(), 1u);
  ASSERT_EQ(post_w2_64.rpo_blocks[0].instructions.size(), 2u);
  EXPECT_EQ(post_w2_64.rpo_blocks[0].instructions[0], "(set (reg/i:DI 2 v0) (reg/v:DI 72))");

  // Switch back to `-mips1 -freg-struct-return`: cached permanent arrays must revert to 32-bit!
  hooks.ApplyCompilationProfile(
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-freg-struct-return"}});
  ctx.BeginFunction("perm_arr_32");
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(make_wrap_struct("WL1_32", t_long_1))), 4);
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(make_wrap_struct("WL2_32", t_long_2))), 8);
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(make_wrap_struct("WP2_32", t_vptr_2))), 8);
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(make_wrap_struct("WM_32", t_long_2x3))), 24);
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(t_fn_int)), 8);

  // 2. `-mint64`: `int` becomes 64-bit (`8B`, `DImode`), and reverts cleanly to 4B under `-mips3`.
  hooks.ApplyCompilationProfile({.optimize_level = 0, .c_flags = {"-O0", "-mips3", "-mint64"}});
  ctx.BeginFunction("mint64_probe");
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(CType::S32())), 8);
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(CType::U32())), 8);
  const FunctionDeclaration s8_param_fn(CType::Void(), "f", {{CType::S8(), "c"}},
                                        std::make_unique<CompoundStatement>());
  const RtlControlFlowGraph post_mint64 = hooks.RunExpandFunctionEnd(ctx, empty_body, s8_param_fn);
  ASSERT_EQ(post_mint64.rpo_blocks.size(), 2u);
  ASSERT_EQ(post_mint64.rpo_blocks[0].instructions.size(), 2u);
  EXPECT_EQ(post_mint64.rpo_blocks[0].instructions[0], "(use (reg:DI 72))");
  EXPECT_EQ(post_mint64.rpo_blocks[0].instructions[1], "(use (reg:QI 73))");

  hooks.ApplyCompilationProfile({.optimize_level = 0, .c_flags = {"-O0", "-mips3"}});
  ctx.BeginFunction("mint32_reverted");
  EXPECT_EQ(TreeTypeSizeBytes(ctx.BuildCTypeTree(CType::S32())), 4);

  // 3. `-fno-signed-char` / `-fno-unsigned-char`, `-mrnames`, and non-`-O` `f_options`
  // (`-fvolatile`).
  hooks.ApplyCompilationProfile(
      {.optimize_level = 2,
       .c_flags = {"-O2", "-mips1", "-fno-signed-char", "-fvolatile", "-mrnames"}});
  EXPECT_EQ(flag_signed_char, 0);
  EXPECT_EQ(flag_volatile, 1);
  EXPECT_EQ(std::string_view(mips_reg_names[0]), "$zero");

  hooks.ApplyCompilationProfile(
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-fno-unsigned-char"}});
  EXPECT_EQ(flag_signed_char, 1);
  EXPECT_EQ(flag_volatile, 0);
  EXPECT_EQ(std::string_view(mips_reg_names[0]), "$0");
}

TEST(GccHarnessTest, RunExpandFunctionEndSupportsRegisterParamsAndSaveExprRegs) {
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  hooks.ApplyCompilationProfile({.optimize_level = 0, .c_flags = {"-O0", "-mips1"}});

  // `register int x` at `-O0` allocates pseudo 72 with `REG_USERVAR_P = 1` (`/v`).
  RtlControlFlowGraph body;
  body.pass = RtlPassKind::kRtl;
  body.sideband.max_regno = 76;
  RtlBasicBlock b0;
  b0.id = 0;
  b0.AddPatternOnly("(set (reg:SI 73) (const_int 1))");
  b0.AddPatternOnly("(set (reg:SI 74) (const_int 2))");
  b0.AddPatternOnly("(set (reg:SI 75) (const_int 3))");
  body.rpo_blocks.push_back(std::move(b0));

  const FunctionDeclaration reg_fn(CType::Void(), "reg_fn",
                                   {{CType::S32(), "x", /*is_register=*/true}},
                                   std::make_unique<CompoundStatement>());
  const RtlControlFlowGraph post = hooks.RunExpandFunctionEnd(
      ctx, body, reg_fn, /*save_expr_regnos=*/{74, 75}, /*save_expr_birth_insn_index=*/1);
  ASSERT_EQ(post.rpo_blocks.size(), 2u);
  // `use_variable_after` inserts reversed `[75, 74]` at index 1 in B0, and `use_variable`
  // appends `[72 (/v), 74, 75]` at the end of B0.
  ASSERT_EQ(post.rpo_blocks[0].instructions.size(), 8u);
  EXPECT_EQ(post.rpo_blocks[0].instructions[0], "(set (reg:SI 73) (const_int 1))");
  EXPECT_EQ(post.rpo_blocks[0].instructions[1], "(use (reg:SI 75))");
  EXPECT_EQ(post.rpo_blocks[0].instructions[2], "(use (reg:SI 74))");
  EXPECT_EQ(post.rpo_blocks[0].instructions[3], "(set (reg:SI 74) (const_int 2))");
  EXPECT_EQ(post.rpo_blocks[0].instructions[4], "(set (reg:SI 75) (const_int 3))");
  EXPECT_EQ(post.rpo_blocks[0].instructions[5], "(use (reg/v:SI 72))");
  EXPECT_EQ(post.rpo_blocks[0].instructions[6], "(use (reg:SI 74))");
  EXPECT_EQ(post.rpo_blocks[0].instructions[7], "(use (reg:SI 75))");
}

}  // namespace
}  // namespace rom_nom_nom::gcc_harness
