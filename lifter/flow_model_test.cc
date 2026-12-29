#include "lifter/flow_model.h"

#include <cstdio>
#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "core/round_trip_test_cases.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/shared_corpus_trace_loader.h"
#include "gtest/gtest.h"

extern "C" {
extern int g_obey_regdecls asm("obey_regdecls");
extern int g_max_regno asm("max_regno");
int GMaxRegNum(void) asm("max_reg_num");
void GRestoreRegData(rtx_def* first) asm("restore_reg_data");
void GRegScan(rtx_def* f, int nregs, int repeat) asm("reg_scan");
void GRegclassInit(void) asm("regclass_init");
void GRegclass(rtx_def* f, int nregs) asm("regclass");
void GStupidLifeAnalysis(rtx_def* f, int nregs, FILE* file) asm("stupid_life_analysis");
}

namespace rom_nom_nom::lifter::flow_model {
namespace {

using ::rom_nom_nom::gcc_harness::FunctionCompilationTrace;
using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;
using ::rom_nom_nom::gcc_harness::Rtx;
using ::rom_nom_nom::gcc_harness::SubfunctionBoundarySnapshot;
using ::rom_nom_nom::gcc_harness::SubfunctionId;

class FlowModelDifferentialTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    ctx = new GccContext();
    hooks = new FunctionHooks(ctx);
  }

  static void TearDownTestSuite() {
    delete hooks;
    delete ctx;
    hooks = nullptr;
    ctx = nullptr;
  }

  static RtlControlFlowGraph RunGccMode(const RtlControlFlowGraph& pre_cfg,
                                        const CompilationProfile& profile, FlowDispatchMode mode) {
    ctx->BeginFunction("flow_model_diff_fn");
    if (mode == FlowDispatchMode::kGranularPropagateBlock) {
      const SubfunctionBoundarySnapshot snap = hooks->ExecuteSubfunctionBoundary(
          SubfunctionId::kPropagateBlock, pre_cfg, {}, profile.optimize_level, profile.c_flags,
          profile.gp_symbol_sizes);
      return snap.post_state;
    }
    hooks->ApplyCompilationProfile(profile);
    Rtx head = ctx->MaterializeFromCfg(pre_cfg);
    if (profile.optimize_level <= 0) {
      if (head != nullptr) {
        g_obey_regdecls = 1;
        GRestoreRegData(head);
        g_max_regno = GMaxRegNum();
        GRegScan(head, g_max_regno, 0);
        GRegclassInit();
        GRegclass(head, g_max_regno);
        GStupidLifeAnalysis(head, g_max_regno, nullptr);
      }
    } else if (mode == FlowDispatchMode::kGccLifeAnalysis) {
      hooks->RunLifeAnalysis(head, 0);
    } else {
      hooks->RunFlowAnalysis(head, 0);
    }
    return ctx->DematerializeToCfg(ctx->GetInsns(), RtlPassKind::kFlow);
  }

  static void AssertParityWithGcc(const RtlControlFlowGraph& pre_cfg,
                                  const CompilationProfile& profile, FlowDispatchMode mode,
                                  const std::string& label) {
    const RtlControlFlowGraph gcc_out = RunGccMode(pre_cfg, profile, mode);
    const FlowReplayResult replay = VerifyFlowReplay(pre_cfg, gcc_out, profile, mode);
    EXPECT_TRUE(replay.exact_rtl_match) << label << " RTL mismatch: " << replay.first_diff_detail;
    EXPECT_TRUE(replay.exact_sideband_match)
        << label << " sideband mismatch: " << replay.sideband_diff_detail;
  }

  static GccContext* ctx;
  static FunctionHooks* hooks;
};

GccContext* FlowModelDifferentialTest::ctx = nullptr;
FunctionHooks* FlowModelDifferentialTest::hooks = nullptr;

// =============================================================================
// 1. Targeted Positive & Negative Synthetic Differential Tests
// =============================================================================

TEST_F(FlowModelDifferentialTest, InsnDeadPDeletesDeadScalarAndParallelKeepsClobberUseFpArgp) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kFlow;
  cfg.sideband.max_regno = 80;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  // Dead scalar reg store -> deleted.
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (const_int 11))");
  // Dead PARALLEL with CLOBBER/USE -> deleted.
  cfg.rpo_blocks[0].AddPatternOnly(
      "(parallel[ (set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 1))) "
      "(clobber (reg:SI 74)) ] )");
  // Live PARALLEL with one dead SET arm + SCRATCH clobber -> kept with REG_UNUSED.
  cfg.rpo_blocks[0].AddPatternOnly(
      "(parallel[ (set (reg:SI 75) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
      "(clobber (scratch:SI)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) ] )");
  // Standalone CLOBBER -> NOT deleted, receives REG_UNUSED.
  cfg.rpo_blocks[0].AddPatternOnly("(clobber (reg:SI 76))");
  // Live return + standalone USE.
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 75))");
  cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGranularPropagateBlock, "dead_p_granular");
  AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGccLifeAnalysis, "dead_p_life");

  auto res = RunFlowPass(cfg, o2, FlowDispatchMode::kGccLifeAnalysis);
  ASSERT_TRUE(res.ok()) << res.status();
  ASSERT_EQ(res->deleted_insns.size(), 2u);
  EXPECT_EQ(res->post_cfg.rpo_blocks[0].instructions.size(), 4u);
}

TEST_F(FlowModelDifferentialTest, LastMemSetRedundantStoreAndAllNegativeGuards) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // Positive 1: consecutive identical non-volatile non-$sp MEM stores -> earlier deleted.
  // Also preserved across constant stack pop `(set (reg:SI 29) (plus:SI (reg:SI 29) 16))`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 75;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 72)) (const_int 1))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 16)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 72)) (const_int 2))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGranularPropagateBlock, "last_mem_pos_gran");
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGccLifeAnalysis, "last_mem_pos_life");
    auto res = RunFlowPass(cfg, o2, FlowDispatchMode::kGccLifeAnalysis);
    ASSERT_TRUE(res.ok()) << res.status();
    ASSERT_EQ(res->deleted_insns.size(), 1u);
    EXPECT_EQ(res->deleted_insns[0].reason, DeletedInsnReason::kRedundantMemStore);
  }

  // Negative guards: volatile MEM /v, $sp-based store, intervening MEM read,
  // intervening CALL_INSN, and intervening base-reg def must all inhibit deletion.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 78;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem/v:SI (reg:SI 72)) (const_int 1))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem/v:SI (reg:SI 72)) (const_int 2))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 29 sp)) (const_int 3))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 29 sp)) (const_int 4))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 72)) (const_int 5))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (mem:SI (reg:SI 5 a1)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 72)) (const_int 6))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 72)) (const_int 7))");
    RtlInsn call_insn;
    call_insn.canonical_pattern =
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"bar\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )";
    call_insn.has_explicit_call_fusage = true;
    cfg.rpo_blocks[0].AddInsn(call_insn);
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 72)) (const_int 8))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    // Note: `(set (mem:SI (reg:SI 72)) (const_int 6))` IS followed immediately by `7` (so `6` is
    // deleted!), while all guarded pairs (`1`/`2`, `3`/`4`, `5`/`7`, `7`/`8`) survive!
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGranularPropagateBlock, "last_mem_neg_gran");
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGccLifeAnalysis, "last_mem_neg_life");
  }
}

TEST_F(FlowModelDifferentialTest, LibcallDeadPCallSpanVsNonCallEmitNoConflictBlock) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1) Dead libcall with CALL_INSN -> entire [REG_LIBCALL .. REG_RETVAL] span deleted.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 75;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 4 a0) (reg:SI 5 a1)) (insn_list:REG_LIBCALL (nil))");
    RtlInsn call_insn;
    call_insn.canonical_pattern =
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"__divsi3\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )";
    call_insn.has_explicit_call_fusage = true;
    call_insn.call_fusage.push_back(RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)));
    cfg.rpo_blocks[0].AddInsn(call_insn);
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 72) (reg:SI 2 v0)) (insn_list:REG_RETVAL (nil))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 7))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGranularPropagateBlock, "dead_libcall_gran");
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGccLifeAnalysis, "dead_libcall_life");
    auto res = RunFlowPass(cfg, o2, FlowDispatchMode::kGccLifeAnalysis);
    ASSERT_TRUE(res.ok()) << res.status();
    EXPECT_EQ(res->post_cfg.rpo_blocks[0].instructions.size(), 2u);
  }

  // 2) Dead non-call `emit_no_conflict_block` -> `libcall_dead_p == 0`; SETs deleted,
  //    standalone `(clobber (reg:DI 72)) (REG_LIBCALL)` survives with `REG_UNUSED`!
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 75;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(clobber (reg:DI 72)) (insn_list:REG_LIBCALL (nil))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (subreg:SI (reg:DI 72) 0) (const_int 0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (subreg:SI (reg:DI 72) 1) (reg:SI 4 a0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:DI 72) (reg:DI 72)) "
        "(expr_list:REG_EQUAL (zero_extend:DI (reg:SI 4 a0)) "
        "(insn_list:REG_RETVAL (nil)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 9))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGranularPropagateBlock, "dead_noconflict_gran");
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGccLifeAnalysis, "dead_noconflict_life");
    auto res = RunFlowPass(cfg, o2, FlowDispatchMode::kGccLifeAnalysis);
    ASSERT_TRUE(res.ok()) << res.status();
    EXPECT_EQ(res->post_cfg.rpo_blocks[0].instructions.size(), 3u);
  }
}

TEST_F(FlowModelDifferentialTest, DispatchModeDivergencesSelfMoveVolatileAndElimRegSet) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1) Live self-move without REG_EQUAL + dead volatile load + self-move WITH REG_EQUAL:
  //    models exact divergence between `kGranularPropagateBlock` and `kGccLifeAnalysis`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 76;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 72))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 72) (reg:SI 72)) (expr_list:REG_EQUAL (reg:SI 4 a0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (mem/v:SI (reg:SI 5 a1)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGranularPropagateBlock, "div_granular");
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGccLifeAnalysis, "div_life");
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGccFlowAnalysis, "div_flow");
  }

  // 2) `elim_reg_set`: `(reg:SI 0 argp)` marks `regs_ever_live[0]` in `kGccLifeAnalysis`
  //    and `kGranularPropagateBlock` (`elim_reg_set = {30, 66}`), but NOT in `kGccFlowAnalysis`
  //    (`elim_reg_set = {0, 30}`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 74;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 72) (mem:SI (plus:SI (reg:SI 0 argp) (const_int 16))))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGranularPropagateBlock, "elim_gran");
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGccLifeAnalysis, "elim_life");
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGccFlowAnalysis, "elim_flow");

    auto life_res = RunFlowPass(cfg, o2, FlowDispatchMode::kGccLifeAnalysis);
    auto flow_res = RunFlowPass(cfg, o2, FlowDispatchMode::kGccFlowAnalysis);
    ASSERT_TRUE(life_res.ok() && flow_res.ok());
    EXPECT_TRUE(life_res->regs_ever_live.contains(0));
    EXPECT_FALSE(flow_res->regs_ever_live.contains(0));
  }

  // 3) `-fno-omit-frame-pointer`: `$sp` (29) exit-live in granular, NOT exit-live in life/flow.
  {
    const CompilationProfile no_omit{
        .optimize_level = 2,
        .c_flags = {"-O2", "-mips2", "-fno-omit-frame-pointer"},
    };
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 74;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    AssertParityWithGcc(cfg, no_omit, FlowDispatchMode::kGranularPropagateBlock, "no_omit_gran");
    AssertParityWithGcc(cfg, no_omit, FlowDispatchMode::kGccLifeAnalysis, "no_omit_life");
    AssertParityWithGcc(cfg, no_omit, FlowDispatchMode::kGccFlowAnalysis, "no_omit_flow");
  }
}

TEST_F(FlowModelDifferentialTest, MultiWordHardRegPartialDeathsSubregMemOrderAndCalls) {
  // 1) Multi-word DI/DF partial REG_UNUSED and REG_DEAD across `-mips2` vs `-mips3 -mgp64 -mfp64`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 76;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DI 4 a0) (mem:DI (reg:SI 6 a2)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const CompilationProfile mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
    const CompilationProfile mips3_64{.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips3", "-mgp64", "-mfp64"}};
    AssertParityWithGcc(cfg, mips2, FlowDispatchMode::kGranularPropagateBlock, "di_mips2_gran");
    AssertParityWithGcc(cfg, mips2, FlowDispatchMode::kGccLifeAnalysis, "di_mips2_life");
    AssertParityWithGcc(cfg, mips3_64, FlowDispatchMode::kGranularPropagateBlock, "di_mips3_gran");
    AssertParityWithGcc(cfg, mips3_64, FlowDispatchMode::kGccLifeAnalysis, "di_mips3_life");
  }

  // 2) `SUBREG` narrowing multi-word write (`mark_dest = 1`, double `reg_n_refs`), `MEM` dest
  //    addr-before-src `REG_DEAD` order, and `CALL_INSN` `call_fusage` + `reg_n_calls_crossed`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 78;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 72)) (reg:SI 73))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DI 74) (const_int 0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (subreg:SI (reg:DI 74) 1) (reg:SI 6 a2))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 7 a3))");
    RtlInsn call_insn;
    call_insn.canonical_pattern =
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )";
    call_insn.has_explicit_call_fusage = true;
    call_insn.call_fusage.push_back(RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)));
    cfg.rpo_blocks[0].AddInsn(call_insn);
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (subreg:SI (reg:DI 74) 1)))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGranularPropagateBlock, "subreg_call_gran");
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGccLifeAnalysis, "subreg_call_life");
  }
}

TEST_F(FlowModelDifferentialTest, NestedLoopsPointerRegnosAndO0StupidSuidSpacing) {
  // 1) Multi-block loop with `NOTE_INSN_LOOP_BEG`/`END` + `pointer_regnos` propagation.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 80;
    cfg.rpo_blocks.resize(4);

    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {3, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (mem:SI (reg:SI 72)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 75) (plus:SI (reg:SI 72) (const_int 4)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 73) (const_int 0)) (label_ref L1) (pc)))");

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].successors = {1, 2};
    cfg.rpo_blocks[1].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 76) (mem:SI (reg:SI 75)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 74) (plus:SI (reg:SI 74) (reg:SI 76)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int -1)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 73) (const_int 0)) (label_ref L0) (pc)))");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[2].AddLoopNote(RtlLoopNoteKind::kLoopEnd);

    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 74))");
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
    const CompilationProfile o0{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGranularPropagateBlock, "loop_o2_gran");
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGccLifeAnalysis, "loop_o2_life");
    AssertParityWithGcc(cfg, o0, FlowDispatchMode::kGranularPropagateBlock, "loop_o0_gran");
    AssertParityWithGcc(cfg, o0, FlowDispatchMode::kGccLifeAnalysis, "loop_o0_life");
  }

  // 2) `-O0` dead set immediately before a `CODE_LABEL` + `CALL_INSN`:
  //    exact chain-node `suid` spacing distinguishes `last_call_suid == where_born + 2`
  //    (NOT crossing call) vs without `CODE_LABEL` (`last_call_suid == where_born + 1`, crossing!).
  {
    const CompilationProfile o0{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 75;
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (const_int 1))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    RtlInsn call_insn;
    call_insn.canonical_pattern =
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"baz\"))) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] )";
    call_insn.has_explicit_call_fusage = true;
    cfg.rpo_blocks[1].AddInsn(call_insn);
    cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");

    AssertParityWithGcc(cfg, o0, FlowDispatchMode::kGranularPropagateBlock, "o0_suid_label_gran");
    AssertParityWithGcc(cfg, o0, FlowDispatchMode::kGccLifeAnalysis, "o0_suid_label_life");
  }
}

TEST_F(FlowModelDifferentialTest, RejectsUnbalancedLoopNotesAndDetectsDeadNotePermutations) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1) Unbalanced `NOTE_INSN_LOOP_END` must return `InvalidArgumentError`.
  {
    RtlControlFlowGraph bad;
    bad.pass = RtlPassKind::kFlow;
    bad.rpo_blocks.resize(1);
    bad.rpo_blocks[0].id = 0;
    bad.rpo_blocks[0].AddLoopNote(RtlLoopNoteKind::kLoopEnd);
    bad.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    bad.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    EXPECT_FALSE(RunFlowPass(bad, o2).ok());
  }

  // 2) `VerifyFlowReplay` populates `preferred_block_dead_note_orders` when an input
  //    has swapped `REG_DEAD` note order relative to `flow.c` (`mark_used_regs`).
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kFlow;
    pre.sideband.max_regno = 76;
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 73)))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    RtlControlFlowGraph expected_good = RunGccMode(pre, o2, FlowDispatchMode::kGccLifeAnalysis);
    RtlControlFlowGraph swapped = expected_good;
    // Swap `(REG_DEAD r72)` and `(REG_DEAD r73)` on insn 2.
    swapped.rpo_blocks[0].instructions[2] =
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 73))) "
        "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 72) (nil)))";
    swapped.rpo_blocks[0].SyncRtlInsnsFromInstructions();

    const FlowReplayResult replay = VerifyFlowReplay(StripFlowNotesAndSideband(swapped), swapped,
                                                     o2, FlowDispatchMode::kGccLifeAnalysis);
    EXPECT_FALSE(replay.exact_rtl_match);
    EXPECT_TRUE(replay.mismatched_blocks.contains(0));
    ASSERT_TRUE(replay.preferred_block_dead_note_orders.contains(0));
    ASSERT_TRUE(replay.preferred_block_dead_note_orders.at(0).contains(2));
    EXPECT_EQ(replay.preferred_block_dead_note_orders.at(0).at(2), (std::vector<int>{72, 73}));

    // Negative: when a non-`REG_DEAD` note (`REG_EQUAL`) is misplaced ahead of `REG_DEAD`,
    // it is NOT a pure `REG_DEAD` permutation -> `preferred_block_dead_note_orders` must stay
    // empty for that instruction.
    RtlControlFlowGraph misplaced = expected_good;
    misplaced.rpo_blocks[0].instructions[2] =
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 73))) "
        "(expr_list:REG_EQUAL (const_int 0) "
        "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 72) (nil))))";
    misplaced.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    const FlowReplayResult misplaced_replay = VerifyFlowReplay(
        StripFlowNotesAndSideband(misplaced), misplaced, o2, FlowDispatchMode::kGccLifeAnalysis);
    EXPECT_FALSE(misplaced_replay.exact_rtl_match);
    EXPECT_FALSE(misplaced_replay.preferred_block_dead_note_orders.contains(0));
  }
}

TEST_F(FlowModelDifferentialTest,
       StackPopPrecedenceCallFusageClobberSubregEdgeCasesTablejumpAndEmptyBlocks) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1) Constant stack pop precedence (`flow.c:1478-1492` runs before `1559-1568`):
  //    with `-fno-omit-frame-pointer`, `$sp` is NOT exit-live in `kGccLifeAnalysis`
  //    so trailing `(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 16)))` is DELETED,
  //    whereas in `kGranularPropagateBlock` `$sp` IS exit-live so it SURVIVES!
  {
    const CompilationProfile no_omit{.optimize_level = 2,
                                     .c_flags = {"-O2", "-mips2", "-fno-omit-frame-pointer"}};
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 74;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 16)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    AssertParityWithGcc(cfg, no_omit, FlowDispatchMode::kGranularPropagateBlock, "sp_pop_gran");
    AssertParityWithGcc(cfg, no_omit, FlowDispatchMode::kGccLifeAnalysis, "sp_pop_life");
    auto g_res = RunFlowPass(cfg, no_omit, FlowDispatchMode::kGranularPropagateBlock);
    auto l_res = RunFlowPass(cfg, no_omit, FlowDispatchMode::kGccLifeAnalysis);
    ASSERT_TRUE(g_res.ok() && l_res.ok());
    EXPECT_EQ(g_res->post_cfg.rpo_blocks[0].instructions.size(), 3u);
    EXPECT_EQ(l_res->post_cfg.rpo_blocks[0].instructions.size(), 2u);
  }

  // 2) `CALL_INSN` duplicate operand + `call_fusage` `CLOBBER` (`rtlanal.c:1143-1145`):
  //    verifies internal `CALL_INSN` `REG_NOTES` deduplicates `reg_n_deaths` and
  //    `CLOBBER` in `call_fusage` suppresses `REG_DEAD` / `reg_n_deaths`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 76;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 6 a2))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 5 a1) (reg:SI 7 a3))");
    RtlInsn call_insn;
    call_insn.canonical_pattern =
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (reg:SI 4 a0)) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] )";
    call_insn.has_explicit_call_fusage = true;
    call_insn.call_fusage.push_back(RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)));
    call_insn.call_fusage.push_back(RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, 5)));
    call_insn.call_fusage.push_back(RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 5)));
    cfg.rpo_blocks[0].AddInsn(call_insn);
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGranularPropagateBlock, "call_clob_gran");
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGccLifeAnalysis, "call_clob_life");
  }

  // 3) `STRICT_LOW_PART`, `ZERO_EXTRACT`, `PARALLEL` of self-moves + `CLOBBER`, and
  //    paradoxical `SUBREG` dest (`rtlanal.c:1154-1159` strict equality vs `flow.c:2600`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 78;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (strict_low_part (subreg:HI (reg:SI 72) 0)) (reg:HI 5 a1))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (zero_extract:SI (reg:SI 72) (const_int 8) (const_int 8)) (reg:SI 6 a2))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 72) (reg:SI 72)) (clobber (reg:SI 73)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (reg:SI 7 a3))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (subreg:DI (reg:SI 74) 0) (zero_extend:DI (reg:SI 74)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 74)))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGranularPropagateBlock, "subreg_ext_gran");
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGccLifeAnalysis, "subreg_ext_life");
  }

  // 4) Switch tablejump (`addr_vec_targets`) + empty labeled block after dead-store deletion.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 78;
    cfg.rpo_blocks.resize(4);

    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1, 2};
    cfg.rpo_blocks[0].addr_vec_targets = {1, 2};
    cfg.rpo_blocks[0].has_trailing_barrier = true;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1))");
    cfg.rpo_blocks[0].AddPatternOnly("(parallel[ (set (pc) (reg:SI 72)) (use (label_ref L0)) ] )");

    // B1: labeled block whose ONLY instruction is a dead store -> becomes empty labeled block!
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 75) (const_int 42))");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int 1)))");

    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73))");
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");

    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGranularPropagateBlock, "tbl_empty_gran");
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGccLifeAnalysis, "tbl_empty_life");
  }

  // 5) `StripFlowNotesAndSideband` preserves non-liveness notes, `max_regno`, `pointer_regnos`,
  //    and clears all flow-generated sideband maps.
  {
    RtlControlFlowGraph flow_cfg;
    flow_cfg.pass = RtlPassKind::kFlow;
    flow_cfg.sideband.max_regno = 90;
    flow_cfg.sideband.pointer_regnos = {72};
    flow_cfg.sideband.basic_block_live_at_start[0] = {4, 29, 30};
    flow_cfg.sideband.reg_n_refs[72] = 2;
    flow_cfg.sideband.reg_n_sets[72] = 1;
    flow_cfg.sideband.reg_n_deaths[72] = 1;
    flow_cfg.sideband.reg_live_length[72] = 2;
    flow_cfg.sideband.reg_n_calls_crossed[72] = 1;
    flow_cfg.sideband.reg_renumber[72] = 16;
    flow_cfg.sideband.saved_gpr_regnos = {2, 4};
    flow_cfg.rpo_blocks.resize(1);
    flow_cfg.rpo_blocks[0].id = 0;
    flow_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 72) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) "
        "(expr_list:REG_UNUSED (reg:SI 72) "
        "(expr_list:REG_EQUAL (const_int 5) (nil))))");

    const RtlControlFlowGraph stripped = StripFlowNotesAndSideband(flow_cfg);
    EXPECT_EQ(stripped.sideband.max_regno, 90);
    EXPECT_EQ(stripped.sideband.pointer_regnos, (std::vector<int>{72}));
    EXPECT_TRUE(stripped.sideband.basic_block_live_at_start.empty());
    EXPECT_TRUE(stripped.sideband.reg_n_refs.empty());
    EXPECT_TRUE(stripped.sideband.reg_n_sets.empty());
    EXPECT_TRUE(stripped.sideband.reg_n_deaths.empty());
    EXPECT_TRUE(stripped.sideband.reg_live_length.empty());
    EXPECT_TRUE(stripped.sideband.reg_n_calls_crossed.empty());
    EXPECT_TRUE(stripped.sideband.reg_renumber.empty());
    EXPECT_TRUE(stripped.sideband.saved_gpr_regnos.empty());
    EXPECT_EQ(stripped.rpo_blocks[0].instructions[0],
              "(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_EQUAL (const_int 5) (nil))");
  }
}

TEST_F(FlowModelDifferentialTest,
       DematerializationLabelMergeDuplicateSuccsSynthJumpReturnSpAndSidebandEdgeCases) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1) Labeled fallthrough block emptied by dead-store deletion before another labeled block:
  //    consecutive `CODE_LABEL`s `[L_B1, L_B2]` merge into ONE output block with canonical `L0`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 78;
    cfg.rpo_blocks.resize(3);

    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq (reg:SI 72) (const_int 0)) (label_ref L1) (pc)))");

    // B1: labeled fallthrough block whose ONLY insn is a dead store -> deleted!
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 75) (const_int 42))");

    // B2: labeled target block merged with emptied B1's `CODE_LABEL`.
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");

    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGranularPropagateBlock, "lbl_merge_gran");
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGccLifeAnalysis, "lbl_merge_life");

    auto res = RunFlowPass(cfg, o2, FlowDispatchMode::kGranularPropagateBlock);
    ASSERT_TRUE(res.ok()) << res.status();
    EXPECT_EQ(res->post_cfg.rpo_blocks.size(), 2U);
    EXPECT_EQ(res->post_cfg.rpo_blocks[0].successors, (std::vector<size_t>{1, 1}));
    EXPECT_NE(res->post_cfg.rpo_blocks[0].instructions.back().find("(label_ref L0)"),
              std::string::npos);
  }

  // 2) Unlabeled fallthrough dead-store block deleted after a conditional branch:
  //    preserves duplicate `{1, 1}` successors (`taken == fallthrough`).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 78;
    cfg.rpo_blocks.resize(3);

    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (ne (reg:SI 72) (const_int 0)) (label_ref L0) (pc)))");

    // B1: unlabeled fallthrough dead store.
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = false;
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 75) (const_int 99))");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");

    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGranularPropagateBlock, "dup_succ_gran");
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGccLifeAnalysis, "dup_succ_life");

    auto res = RunFlowPass(cfg, o2, FlowDispatchMode::kGranularPropagateBlock);
    ASSERT_TRUE(res.ok()) << res.status();
    EXPECT_EQ(res->post_cfg.rpo_blocks.size(), 2U);
    EXPECT_EQ(res->post_cfg.rpo_blocks[0].successors, (std::vector<size_t>{1, 1}));
  }

  // 3) Synthesized unconditional jump whose canonical sequential label `L1` != RPO index `3`
  //    (unlabeled B0 & B1, labeled B2 = L0, labeled B3 = L1).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 78;
    cfg.rpo_blocks.resize(4);

    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq (reg:SI 72) (const_int 0)) (label_ref L0) (pc)))");

    // B1: unlabeled, sole successor = 3 != b + 1 -> synthesizes `(set (pc) (label_ref L1))`.
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int 1)))");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 7))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[2].AddPatternOnly("(parallel [(return) (use (reg:SI 31 ra))])");

    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72))");
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");

    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGranularPropagateBlock, "synth_lbl_gran");
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGccLifeAnalysis, "synth_lbl_life");

    auto res = RunFlowPass(cfg, o2, FlowDispatchMode::kGranularPropagateBlock);
    ASSERT_TRUE(res.ok()) << res.status();
    ASSERT_EQ(res->post_cfg.rpo_blocks.size(), 4U);
    EXPECT_EQ(res->post_cfg.rpo_blocks[1].instructions.back(), "(set (pc) (label_ref L1))");
  }

  // 4) Non-last block ending with `(parallel [(return) (use (reg:SI 31 ra))])` under
  //    `-O2 -fno-omit-frame-pointer`: in `kGranularPropagateBlock`, `$sp` is DEAD at
  //    `RETURN` (`flow.c:2634-2639`) so B1's stack pop is DELETED, while `$sp` is LIVE
  //    at function exit (`function_hooks.cc:4715-4718`) so B2's stack pop SURVIVES.
  //    In `kGccLifeAnalysis`, BOTH stack pops are DELETED.
  {
    const CompilationProfile no_omit{.optimize_level = 2,
                                     .c_flags = {"-O2", "-mips2", "-fno-omit-frame-pointer"}};
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 76;
    cfg.rpo_blocks.resize(3);

    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq (reg:SI 72) (const_int 0)) (label_ref L0) (pc)))");

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 16)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[1].AddPatternOnly("(parallel [(return) (use (reg:SI 31 ra))])");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].AddPatternOnly(
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 16)))");
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");

    AssertParityWithGcc(cfg, no_omit, FlowDispatchMode::kGranularPropagateBlock, "ret_sp_gran");
    AssertParityWithGcc(cfg, no_omit, FlowDispatchMode::kGccLifeAnalysis, "ret_sp_life");

    auto res_gran = RunFlowPass(cfg, no_omit, FlowDispatchMode::kGranularPropagateBlock);
    ASSERT_TRUE(res_gran.ok()) << res_gran.status();
    EXPECT_EQ(res_gran->post_cfg.rpo_blocks[1].instructions.size(), 3U);
    EXPECT_EQ(res_gran->post_cfg.rpo_blocks[2].instructions.size(), 3U);

    auto res_life = RunFlowPass(cfg, no_omit, FlowDispatchMode::kGccLifeAnalysis);
    ASSERT_TRUE(res_life.ok()) << res_life.status();
    EXPECT_EQ(res_life->post_cfg.rpo_blocks[1].instructions.size(), 3U);
    EXPECT_EQ(res_life->post_cfg.rpo_blocks[2].instructions.size(), 2U);
  }

  // 5) All-dead single-block function returns 1 empty block (`core/rtl_sexpr_utils.cc:925`),
  //    plus `reg_scan` first-`REG_EQUAL`-only, `call_fusage` `/f`, and `sideband` max_regno.
  {
    RtlControlFlowGraph all_dead;
    all_dead.pass = RtlPassKind::kFlow;
    all_dead.sideband.max_regno = 76;
    all_dead.rpo_blocks.resize(1);
    all_dead.rpo_blocks[0].id = 0;
    all_dead.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (const_int 1))");

    AssertParityWithGcc(all_dead, o2, FlowDispatchMode::kGranularPropagateBlock, "all_dead_gran");
    AssertParityWithGcc(all_dead, o2, FlowDispatchMode::kGccLifeAnalysis, "all_dead_life");
    auto res_dead = RunFlowPass(all_dead, o2, FlowDispatchMode::kGranularPropagateBlock);
    ASSERT_TRUE(res_dead.ok()) << res_dead.status();
    EXPECT_EQ(res_dead->post_cfg.rpo_blocks.size(), 1U);
    EXPECT_TRUE(res_dead->post_cfg.rpo_blocks[0].instructions.empty());

    // First-`REG_EQUAL`-only (`regclass.c:1828`) + `call_fusage` `/f` + `reg_n_sets` max_regno.
    RtlControlFlowGraph ptr_cfg;
    ptr_cfg.pass = RtlPassKind::kFlow;
    ptr_cfg.sideband.max_regno = 78;
    ptr_cfg.sideband.reg_n_sets[92] = 1;
    ptr_cfg.rpo_blocks.resize(1);
    ptr_cfg.rpo_blocks[0].id = 0;
    // First REG_EQUAL is `(const_int 0)` (not addr const); second is `(symbol_ref "foo")`:
    // `find_reg_note` checks ONLY the first, so pseudo 72 must NOT enter `pointer_regnos`.
    ptr_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 72) (reg:SI 4 a0)) "
        "(expr_list:REG_EQUAL (const_int 0) "
        "(expr_list:REG_EQUAL (symbol_ref:SI (\"foo\")) (nil)))");
    RtlInsn call_insn;
    call_insn.canonical_pattern =
        "(parallel [(set (reg:SI 2 v0) (call (mem:QI (symbol_ref:SI (\"ext_fn\"))) (const_int 0))) "
        "(clobber (reg:SI 31 ra))])";
    call_insn.has_explicit_call_fusage = true;
    auto fu_expr = RtlExpr::Parse("(use (reg/f:SI 75))");
    ASSERT_TRUE(fu_expr.ok()) << fu_expr.status();
    call_insn.call_fusage.push_back(*fu_expr);
    ptr_cfg.rpo_blocks[0].AddInsn(std::move(call_insn));
    ptr_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 72)))");
    ptr_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    AssertParityWithGcc(ptr_cfg, o2, FlowDispatchMode::kGranularPropagateBlock, "ptr_edge_gran");
    AssertParityWithGcc(ptr_cfg, o2, FlowDispatchMode::kGccLifeAnalysis, "ptr_edge_life");
    auto res_ptr = RunFlowPass(ptr_cfg, o2, FlowDispatchMode::kGranularPropagateBlock);
    ASSERT_TRUE(res_ptr.ok()) << res_ptr.status();
    EXPECT_EQ(res_ptr->post_cfg.sideband.max_regno, 93);
    EXPECT_EQ(res_ptr->post_cfg.sideband.pointer_regnos, (std::vector<int>{75}));
  }
}

TEST_F(FlowModelDifferentialTest, AsmOperandsVectorFormattingDeadNotesAndMemoryClobberBarrier) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 1) Non-empty `asm_operands/v` with 2 input operands, `REG_DEAD` notes, and
  //    `(clobber (mem:BLK (scratch)))` separating identical stores (must preserve
  //    BOTH stores AND match GCC `print-rtl.c:130-158` `0[ ... ] [ ... ]` spacing).
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 76;
    cfg.sideband.pointer_regnos = {72};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 5 a1))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 74) (reg:SI 6 a2))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 72)) (reg:SI 73))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (asm_operands/v (\"\") (\"\") 0[ (reg:SI 73) (reg:SI 74) ] "
        "[ (asm_input:SI (\"r\")) (asm_input:SI (\"r\")) ] (\"\") 10) "
        "(clobber (mem:BLK (scratch))) ] )");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 72)) (reg:SI 73))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 73))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGranularPropagateBlock, "asm_ops_gran");
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGccLifeAnalysis, "asm_ops_life");

    auto fwd = RunFlowPass(cfg, o2, FlowDispatchMode::kGranularPropagateBlock);
    ASSERT_TRUE(fwd.ok()) << fwd.status();
    EXPECT_TRUE(fwd->deleted_insns.empty());
    ASSERT_EQ(fwd->post_cfg.rpo_blocks[0].instructions.size(), 8U);
    EXPECT_EQ(fwd->post_cfg.rpo_blocks[0].instructions[4],
              "(parallel[ (asm_operands/v (\"\") (\"\") 0[ (reg:SI 73) (reg:SI 74) ] "
              "[ (asm_input:SI (\"r\")) (asm_input:SI (\"r\")) ] (\"\") 10) "
              "(clobber (mem:BLK (scratch))) ] ) (expr_list:REG_DEAD (reg:SI 74) (nil))");

    // Verify `StripFlowNotesAndSideband` preserves exact `print-rtl.c` `asm_operands` spacing.
    const RtlControlFlowGraph stripped = StripFlowNotesAndSideband(fwd->post_cfg);
    EXPECT_EQ(stripped.rpo_blocks[0].instructions[4],
              "(parallel[ (asm_operands/v (\"\") (\"\") 0[ (reg:SI 73) (reg:SI 74) ] "
              "[ (asm_input:SI (\"r\")) (asm_input:SI (\"r\")) ] (\"\") 10) "
              "(clobber (mem:BLK (scratch))) ] )");
  }

  // 2) Pure 0-operand memory barrier `(asm_operands/v ("") ("") 0[ ] [ ] ("") 20)`:
  //    preserves exact `0[ ] [ ]` formatting and blocks redundant store elimination.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 75;
    cfg.sideband.pointer_regnos = {72};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 72)) (const_int 1))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (asm_operands/v (\"\") (\"\") 0[ ] [ ] (\"\") 20) "
        "(clobber (mem:BLK (scratch))) ] )");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:SI (reg:SI 72)) (const_int 2))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGranularPropagateBlock, "asm_ops_empty_gran");
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGccLifeAnalysis, "asm_ops_empty_life");
    auto fwd = RunFlowPass(cfg, o2, FlowDispatchMode::kGranularPropagateBlock);
    ASSERT_TRUE(fwd.ok()) << fwd.status();
    EXPECT_TRUE(fwd->deleted_insns.empty());
    ASSERT_EQ(fwd->post_cfg.rpo_blocks[0].instructions.size(), 6U);
    EXPECT_EQ(fwd->post_cfg.rpo_blocks[0].instructions[2],
              "(parallel[ (asm_operands/v (\"\") (\"\") 0[ ] [ ] (\"\") 20) "
              "(clobber (mem:BLK (scratch))) ] )");
  }
}

TEST_F(FlowModelDifferentialTest,
       FindBasicBlocksPrunesUnreachableBlockAndRedundantJumpInBothModes) {
  const CompilationProfile o1{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};

  // B0 jumps unconditionally over unreachable B1 to B2 (`L0`).
  // `flow.c:638-729` deletes unreachable B1 AND deletes B0's now-redundant jump
  // to `L0`, while `kGranularPropagateBlock` vs `kGccLifeAnalysis` diverge on
  // `reg_live_length` of `$sp`/`$fp` because `ExecuteLifeAnalysisGranular`
  // (`function_hooks.cc:4758-4759`) checks `basic_block_end[0]->code == kJumpInsn`.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kFlow;
  cfg.sideband.max_regno = 76;
  cfg.rpo_blocks.resize(3);

  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].successors = {2};
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (reg:SI 4 a0))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72))");
  cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (pc) (label_ref L0))");

  cfg.rpo_blocks[1].id = 1;
  cfg.rpo_blocks[1].successors = {2};
  cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 73) (const_int 99))");
  cfg.rpo_blocks[1].AddPatternOnly("(use (reg:SI 73))");

  cfg.rpo_blocks[2].id = 2;
  cfg.rpo_blocks[2].has_label = true;

  AssertParityWithGcc(cfg, o1, FlowDispatchMode::kGranularPropagateBlock, "unreach_prune_gran");
  AssertParityWithGcc(cfg, o1, FlowDispatchMode::kGccLifeAnalysis, "unreach_prune_life");

  auto fwd = RunFlowPass(cfg, o1, FlowDispatchMode::kGranularPropagateBlock);
  ASSERT_TRUE(fwd.ok()) << fwd.status();
  ASSERT_EQ(fwd->post_cfg.rpo_blocks.size(), 2U);
  EXPECT_EQ(fwd->post_cfg.rpo_blocks[0].instructions.size(), 3U);
}

TEST_F(FlowModelDifferentialTest, RegScanSeedsStackFrameArgAndVirtualPointerRegnos) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile o0{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  // 1) Derive pseudo `r72` from `$sp` (`reg:SI 29 sp`) with NO bare `(mem (reg 29))`
  //    and empty initial `pointer_regnos`: `emit-rtl.c:3268-3276` seeds `$sp`, so
  //    `reg_scan_mark_refs` must propagate `pointer_regnos == {72}` matching GCC.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 74;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 29 sp) (const_int 16)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 72))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGranularPropagateBlock, "sp_ptr_seed_o2_gran");
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGccLifeAnalysis, "sp_ptr_seed_o2_life");
    AssertParityWithGcc(cfg, o0, FlowDispatchMode::kGranularPropagateBlock, "sp_ptr_seed_o0_gran");
    AssertParityWithGcc(cfg, o0, FlowDispatchMode::kGccLifeAnalysis, "sp_ptr_seed_o0_life");

    for (FlowDispatchMode mode :
         {FlowDispatchMode::kGranularPropagateBlock, FlowDispatchMode::kGccLifeAnalysis}) {
      auto fwd = RunFlowPass(cfg, o2, mode);
      ASSERT_TRUE(fwd.ok()) << fwd.status();
      EXPECT_EQ(fwd->post_cfg.sideband.pointer_regnos, (std::vector<int>{72}));
    }
  }

  // 2) Also verify frame pointer (`reg:SI 30 fp`) and virtual stack-vars (`reg:SI 69`)
  //    seed `REGNO_POINTER_FLAG` identically to live GCC.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kFlow;
    cfg.sideband.max_regno = 76;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 30 $fp) (const_int 8)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 69) (const_int 4)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 73)))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGranularPropagateBlock, "fp_virt_ptr_gran");
    AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGccLifeAnalysis, "fp_virt_ptr_life");
    auto fwd = RunFlowPass(cfg, o2, FlowDispatchMode::kGccLifeAnalysis);
    ASSERT_TRUE(fwd.ok()) << fwd.status();
    EXPECT_EQ(fwd->post_cfg.sideband.pointer_regnos, (std::vector<int>{72, 73}));
  }
}

TEST_F(FlowModelDifferentialTest, HardRegOnlyCfgFloorsMaxRegnoAtFirstUserPseudoRegister) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile o0{.optimize_level = 0, .c_flags = {"-O0", "-mips2"}};

  // Hard-reg-only CFG with `max_regno = 0`: mirrors `emit-rtl.c:83, 532-535`
  // (`reg_rtx_no = LAST_VIRTUAL_REGISTER + 1 = 72`), so both `-O2` and `-O0`
  // report `max_regno == 72` and `-O0` sets `reg_n_deaths[0..71] == 1`.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kFlow;
  cfg.sideband.max_regno = 0;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
  cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGranularPropagateBlock, "hard_only_o2_gran");
  AssertParityWithGcc(cfg, o2, FlowDispatchMode::kGccLifeAnalysis, "hard_only_o2_life");
  AssertParityWithGcc(cfg, o0, FlowDispatchMode::kGranularPropagateBlock, "hard_only_o0_gran");
  AssertParityWithGcc(cfg, o0, FlowDispatchMode::kGccLifeAnalysis, "hard_only_o0_life");

  auto fwd_o2 = RunFlowPass(cfg, o2, FlowDispatchMode::kGccLifeAnalysis);
  ASSERT_TRUE(fwd_o2.ok()) << fwd_o2.status();
  EXPECT_EQ(fwd_o2->post_cfg.sideband.max_regno, kMipsFirstUserPseudoRegister);

  auto fwd_o0 = RunFlowPass(cfg, o0, FlowDispatchMode::kGccLifeAnalysis);
  ASSERT_TRUE(fwd_o0.ok()) << fwd_o0.status();
  EXPECT_EQ(fwd_o0->post_cfg.sideband.max_regno, kMipsFirstUserPseudoRegister);
  EXPECT_EQ(fwd_o0->post_cfg.sideband.reg_n_deaths.size(),
            static_cast<size_t>(kMipsFirstUserPseudoRegister));
  for (int r = 0; r < kMipsFirstUserPseudoRegister; ++r) {
    auto it = fwd_o0->post_cfg.sideband.reg_n_deaths.find(r);
    ASSERT_NE(it, fwd_o0->post_cfg.sideband.reg_n_deaths.end())
        << "missing reg_n_deaths[" << r << "]";
    EXPECT_EQ(it->second, 1) << "reg_n_deaths[" << r << "]";
  }
}

// =============================================================================
// 2. Full Shared Corpus Differential Parity (4,928 Cases, 32 Shards)
// =============================================================================

class FlowModelRoundTripTest : public FlowModelDifferentialTest,
                               public ::testing::WithParamInterface<RoundTripTestCase> {};

TEST_P(FlowModelRoundTripTest, FullSharedCorpusForwardParityBothModes) {
  const RoundTripTestCase& tc = GetParam();
  const absl::StatusOr<const FunctionCompilationTrace*> cached_trace =
      gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
  ASSERT_TRUE(cached_trace.ok()) << tc.test_name << ": " << cached_trace.status();
  const FunctionCompilationTrace& trace = **cached_trace;
  const CompilationProfile& profile = trace.stage0_input.profile;

  const SubfunctionBoundarySnapshot* prop_snap = nullptr;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kPropagateBlock) {
      prop_snap = &snap;
      break;
    }
  }
  ASSERT_NE(prop_snap, nullptr) << tc.test_name;

  // Mode A: `kGranularPropagateBlock` against cached `kPropagateBlock` snapshot
  // (verifies BOTH exact RTL/notes AND full flow sideband).
  {
    const FlowReplayResult replay_gran =
        VerifyFlowReplay(prop_snap->pre_state, prop_snap->post_state, profile,
                         FlowDispatchMode::kGranularPropagateBlock);
    EXPECT_TRUE(replay_gran.exact_rtl_match)
        << tc.test_name << " [granular RTL]: " << replay_gran.first_diff_detail;
    EXPECT_TRUE(replay_gran.exact_sideband_match)
        << tc.test_name << " [granular sideband]: " << replay_gran.sideband_diff_detail;
  }

  // Mode B: `kGccLifeAnalysis` against live in-process `RunLifeAnalysis()` (`-O1+`)
  // / `stupid_life_analysis` (`-O0`) (verifies BOTH exact RTL/notes AND full sideband).
  AssertParityWithGcc(prop_snap->pre_state, profile, FlowDispatchMode::kGccLifeAnalysis,
                      tc.test_name + " [life_analysis]");
}

INSTANTIATE_TEST_SUITE_P(AllRoundTripCases, FlowModelRoundTripTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

}  // namespace
}  // namespace rom_nom_nom::lifter::flow_model
