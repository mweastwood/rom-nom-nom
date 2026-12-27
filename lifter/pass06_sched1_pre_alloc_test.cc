#include "lifter/pass06_sched1_pre_alloc.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "core/round_trip_test_cases.h"
#include "core/rtl_cfg.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/right_inverse_verifier.h"
#include "gcc_harness/shared_corpus_trace_loader.h"
#include "gcc_harness/subfunction_inverse_provider.h"
#include "gtest/gtest.h"
#include "lifter/cumulative_lift_chain.h"
#include "lifter/invert_alter_reg.h"
#include "lifter/invert_block_alloc.h"
#include "lifter/invert_do_cross_jump.h"
#include "lifter/invert_fill_eager_delay_slots.h"
#include "lifter/invert_fill_simple_delay_slots.h"
#include "lifter/invert_final_scan_insn.h"
#include "lifter/invert_function_prologue_epilogue.h"
#include "lifter/invert_gas_append_insn.h"
#include "lifter/invert_gas_macro.h"
#include "lifter/invert_gas_mips_ip.h"
#include "lifter/invert_global_alloc.h"
#include "lifter/invert_make_return_insns.h"
#include "lifter/invert_relax_delay_slots.h"
#include "lifter/invert_reload.h"
#include "lifter/invert_schedule_block.h"
#include "lifter/invert_update_equiv_regs.h"
#include "lifter/pass00_final_and_gas.h"
#include "lifter/pass01_dbr_schedule.h"
#include "lifter/pass02_jump2_cross_jump.h"
#include "lifter/pass03_sched2_post_reload.h"
#include "lifter/pass04_greg_reload.h"
#include "lifter/pass05_lreg_local_alloc.h"
#include "lifter/pipeline_search.h"
#include "lifter/stage0_test_utils.h"

namespace rom_nom_nom::lifter {
namespace {

using ::rom_nom_nom::gcc_harness::FunctionCompilationTrace;
using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;
using ::rom_nom_nom::gcc_harness::PrologueEpilogueFrameSpec;
using ::rom_nom_nom::gcc_harness::RightInverseResult;
using ::rom_nom_nom::gcc_harness::RightInverseVerifier;
using ::rom_nom_nom::gcc_harness::SubfunctionBoundarySnapshot;
using ::rom_nom_nom::gcc_harness::SubfunctionId;
using ::rom_nom_nom::gcc_harness::SubfunctionInverseProvider;

class ProductionPass06InverseProvider final : public SubfunctionInverseProvider {
 public:
  std::string InvertGasMipsIp(uint32_t word_x) const override {
    return rom_nom_nom::InvertGasMipsIp(word_x);
  }

  std::string InvertGasMacro(absl::Span<const uint32_t> macro_words_x) const override {
    return rom_nom_nom::InvertGasMacro(macro_words_x);
  }

  std::vector<std::string> InvertGasAppendInsn(absl::Span<const uint32_t> words_x) const override {
    return rom_nom_nom::InvertGasAppendInsn(words_x);
  }

  std::vector<std::string> InvertGasAppendInsn(
      absl::Span<const uint32_t> words_x, absl::Span<const std::string> c_flags) const override {
    return rom_nom_nom::InvertGasAppendInsn(words_x, c_flags);
  }

  std::string InvertFinalScanInsn(std::string_view asm_line_x) const override {
    return lifter::InvertFinalScanInsn(asm_line_x);
  }

  PrologueEpilogueFrameSpec InvertFunctionPrologueEpilogue(
      std::string_view asm_text_x) const override {
    const auto spec = lifter::InvertFunctionPrologueEpilogue(asm_text_x);
    return {
        .var_size = spec.var_size,
        .saved_gpr_mask = spec.saved_gpr_mask,
        .saved_fpr_mask = spec.saved_fpr_mask,
    };
  }

  RtlControlFlowGraph InvertFinalAndGasFunction(
      absl::Span<const uint32_t> machine_words_x) const override {
    return lifter::InvertFinalAndGasFunction(machine_words_x);
  }

  RtlControlFlowGraph InvertFinalAndGasFunction(const Stage0FunctionInput& input_x) const override {
    return lifter::InvertFinalAndGasFunction(input_x);
  }

  RtlControlFlowGraph InvertMakeReturnInsns(
      const RtlControlFlowGraph& dbr_return_cfg_x) const override {
    return lifter::InvertMakeReturnInsns(dbr_return_cfg_x);
  }

  RtlControlFlowGraph InvertRelaxDelaySlots(
      const RtlControlFlowGraph& dbr_relaxed_cfg_x) const override {
    return lifter::InvertRelaxDelaySlots(dbr_relaxed_cfg_x);
  }

  RtlControlFlowGraph InvertFillEagerDelaySlots(
      const RtlControlFlowGraph& dbr_eager_cfg_x) const override {
    return lifter::InvertFillEagerDelaySlots(dbr_eager_cfg_x);
  }

  RtlControlFlowGraph InvertFillEagerDelaySlots(const RtlControlFlowGraph& dbr_eager_cfg_x,
                                                const CompilationProfile& profile) const override {
    return lifter::InvertFillEagerDelaySlots(dbr_eager_cfg_x, profile);
  }

  RtlControlFlowGraph InvertFillSimpleDelaySlots(
      const RtlControlFlowGraph& dbr_simple_cfg_x) const override {
    return lifter::InvertFillSimpleDelaySlots(dbr_simple_cfg_x);
  }

  RtlControlFlowGraph InvertFillSimpleDelaySlots(const RtlControlFlowGraph& dbr_simple_cfg_x,
                                                 const CompilationProfile& profile) const override {
    return lifter::InvertFillSimpleDelaySlots(dbr_simple_cfg_x, profile);
  }

  RtlControlFlowGraph InvertDbrSchedule(const RtlControlFlowGraph& dbr_cfg_x) const override {
    return lifter::InvertPass01DbrSchedule(dbr_cfg_x);
  }

  RtlControlFlowGraph InvertDbrSchedule(const RtlControlFlowGraph& dbr_cfg_x,
                                        const CompilationProfile& profile) const override {
    return lifter::InvertPass01DbrSchedule(dbr_cfg_x, profile);
  }

  RtlControlFlowGraph InvertDoCrossJump(const RtlControlFlowGraph& jump2_cfg_x) const override {
    return lifter::InvertPass02Jump2CrossJump(jump2_cfg_x);
  }

  RtlControlFlowGraph InvertDoCrossJump(const RtlControlFlowGraph& jump2_cfg_x,
                                        const CompilationProfile& profile) const override {
    return lifter::InvertPass02Jump2CrossJump(jump2_cfg_x, profile);
  }

  RtlControlFlowGraph InvertScheduleBlock(
      const RtlControlFlowGraph& scheduled_cfg_x) const override {
    if (scheduled_cfg_x.pass == RtlPassKind::kSched) {
      return lifter::InvertPass06Sched1PreAlloc(scheduled_cfg_x);
    }
    return lifter::InvertScheduleBlock(scheduled_cfg_x);
  }

  RtlControlFlowGraph InvertScheduleBlock(const RtlControlFlowGraph& scheduled_cfg_x,
                                          const CompilationProfile& profile) const override {
    if (scheduled_cfg_x.pass == RtlPassKind::kSched) {
      return lifter::InvertPass06Sched1PreAlloc(scheduled_cfg_x, profile);
    }
    return lifter::InvertScheduleBlock(scheduled_cfg_x, profile);
  }

  RtlControlFlowGraph InvertSched2PostReload(const RtlControlFlowGraph& scheduled_cfg_x,
                                             const CompilationProfile& profile,
                                             bool /*sched2_enabled*/) const override {
    return lifter::InvertPass03Sched2PostReload(scheduled_cfg_x, profile);
  }

  RtlControlFlowGraph InvertAlterReg(const RtlControlFlowGraph& allocated_cfg_x,
                                     int pseudo_regno) const override {
    return lifter::InvertAlterReg(allocated_cfg_x, pseudo_regno);
  }

  RtlControlFlowGraph InvertAlterReg(const RtlControlFlowGraph& allocated_cfg_x,
                                     const CompilationProfile& profile,
                                     int pseudo_regno) const override {
    return lifter::InvertAlterReg(allocated_cfg_x, profile, pseudo_regno);
  }

  RtlControlFlowGraph InvertReload(const RtlControlFlowGraph& reload_cfg_x) const override {
    absl::StatusOr<RtlControlFlowGraph> res = lifter::InvertReload(reload_cfg_x);
    return res.ok() ? *res : RtlControlFlowGraph{};
  }

  RtlControlFlowGraph InvertReload(const RtlControlFlowGraph& reload_cfg_x,
                                   const CompilationProfile& profile) const override {
    absl::StatusOr<RtlControlFlowGraph> res = lifter::InvertReload(reload_cfg_x, profile);
    return res.ok() ? *res : RtlControlFlowGraph{};
  }

  RtlControlFlowGraph InvertGlobalAlloc(const RtlControlFlowGraph& greg_cfg_x) const override {
    absl::StatusOr<RtlControlFlowGraph> res = lifter::InvertGlobalAlloc(greg_cfg_x);
    return res.ok() ? *res : RtlControlFlowGraph{};
  }

  RtlControlFlowGraph InvertGlobalAlloc(const RtlControlFlowGraph& greg_cfg_x,
                                        const CompilationProfile& profile) const override {
    absl::StatusOr<RtlControlFlowGraph> res = lifter::InvertGlobalAlloc(greg_cfg_x, profile);
    return res.ok() ? *res : RtlControlFlowGraph{};
  }

  RtlControlFlowGraph InvertBlockAlloc(const RtlControlFlowGraph& lreg_cfg_x) const override {
    absl::StatusOr<RtlControlFlowGraph> res = lifter::InvertBlockAlloc(lreg_cfg_x);
    return res.ok() ? *res : RtlControlFlowGraph{};
  }

  RtlControlFlowGraph InvertBlockAlloc(const RtlControlFlowGraph& lreg_cfg_x,
                                       const CompilationProfile& profile) const override {
    absl::StatusOr<RtlControlFlowGraph> res = lifter::InvertBlockAlloc(lreg_cfg_x, profile);
    return res.ok() ? *res : RtlControlFlowGraph{};
  }

  RtlControlFlowGraph InvertUpdateEquivRegs(const RtlControlFlowGraph& lreg_cfg_x) const override {
    absl::StatusOr<RtlControlFlowGraph> res = lifter::InvertUpdateEquivRegs(lreg_cfg_x);
    return res.ok() ? *res : RtlControlFlowGraph{};
  }

  RtlControlFlowGraph InvertUpdateEquivRegs(const RtlControlFlowGraph& lreg_cfg_x,
                                            const CompilationProfile& profile) const override {
    absl::StatusOr<RtlControlFlowGraph> res = lifter::InvertUpdateEquivRegs(lreg_cfg_x, profile);
    return res.ok() ? *res : RtlControlFlowGraph{};
  }
};

class CorruptedPass06InverseProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertScheduleBlock(const RtlControlFlowGraph& scheduled_cfg_x,
                                          const CompilationProfile& profile) const override {
    RtlControlFlowGraph out = lifter::InvertPass06Sched1PreAlloc(scheduled_cfg_x, profile);
    if (!out.rpo_blocks.empty() && !out.rpo_blocks[0].instructions.empty()) {
      out.rpo_blocks[0].instructions[0] = "(set (reg:SI 72) (const_int 999))";
      out.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    }
    return out;
  }
};

class Pass06Sched1PreAllocTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    trace_ctx = new GccContext();
    trace_hooks = new FunctionHooks(trace_ctx);
    verify_ctx = new GccContext();
    verify_hooks = new FunctionHooks(verify_ctx);
    provider = new ProductionPass06InverseProvider();
    verifier = new RightInverseVerifier(verify_ctx, verify_hooks, provider);
  }

  static void TearDownTestSuite() {
    delete verifier;
    verifier = nullptr;
    delete provider;
    provider = nullptr;
    delete verify_hooks;
    verify_hooks = nullptr;
    delete verify_ctx;
    verify_ctx = nullptr;
    delete trace_hooks;
    trace_hooks = nullptr;
    delete trace_ctx;
    trace_ctx = nullptr;
  }

  static GccContext* trace_ctx;
  static FunctionHooks* trace_hooks;
  static GccContext* verify_ctx;
  static FunctionHooks* verify_hooks;
  static ProductionPass06InverseProvider* provider;
  static RightInverseVerifier* verifier;
};

GccContext* Pass06Sched1PreAllocTest::trace_ctx = nullptr;
FunctionHooks* Pass06Sched1PreAllocTest::trace_hooks = nullptr;
GccContext* Pass06Sched1PreAllocTest::verify_ctx = nullptr;
FunctionHooks* Pass06Sched1PreAllocTest::verify_hooks = nullptr;
ProductionPass06InverseProvider* Pass06Sched1PreAllocTest::provider = nullptr;
RightInverseVerifier* Pass06Sched1PreAllocTest::verifier = nullptr;

TEST_F(Pass06Sched1PreAllocTest, RejectsEmptyMalformedAndCorruptedInputs) {
  RtlControlFlowGraph empty_cfg;
  EXPECT_TRUE(InvertPass06Sched1PreAlloc(empty_cfg).rpo_blocks.empty());
  EXPECT_TRUE(InvertSched1PreAlloc(empty_cfg).rpo_blocks.empty());

  RtlControlFlowGraph malformed_cfg;
  malformed_cfg.pass = RtlPassKind::kSched;
  RtlBasicBlock bb0;
  bb0.id = 0;
  bb0.instructions = {"(set (reg:SI 72) (plus:SI (reg:SI 4 a0)"};
  malformed_cfg.rpo_blocks.push_back(bb0);
  EXPECT_TRUE(InvertPass06Sched1PreAlloc(malformed_cfg).rpo_blocks.empty());
  EXPECT_TRUE(InvertPass06Sched1PreAlloc(malformed_cfg, {.optimize_level = 0, .c_flags = {"-O0"}})
                  .rpo_blocks.empty());

  RtlControlFlowGraph bad_succ_cfg;
  bad_succ_cfg.pass = RtlPassKind::kSched;
  RtlBasicBlock bb_bad_edge;
  bb_bad_edge.id = 0;
  bb_bad_edge.instructions = {"(set (reg/i:SI 2 v0) (const_int 0))", "(use (reg/i:SI 2 v0))"};
  bb_bad_edge.successors = {5};
  bb_bad_edge.SyncRtlInsnsFromInstructions();
  bad_succ_cfg.rpo_blocks.push_back(bb_bad_edge);
  EXPECT_TRUE(InvertPass06Sched1PreAlloc(bad_succ_cfg).rpo_blocks.empty());

  for (const std::string& opt_flag : {std::string("-O2"), std::string("-O0")}) {
    trace_ctx->BeginFunction("harness_init");
    trace_hooks->ApplyCompilationProfile({opt_flag == "-O0" ? 0 : 2, {opt_flag}, {}});
    regclass_init();
    const FunctionCompilationTrace trace = trace_hooks->TraceForwardCompilation(
        "int simple_add(int a, int b) { return a + b + 3; }\n", "simple_add", {opt_flag});
    ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kSched));
    CorruptedPass06InverseProvider bad_provider;
    RightInverseVerifier bad_verifier(verify_ctx, verify_hooks, &bad_provider);
    verify_ctx->BeginFunction("harness_func");
    verify_hooks->ApplyCompilationProfile(trace.stage0_input.profile);
    EXPECT_FALSE(
        bad_verifier.VerifySched1StageRightInverse(trace.pass_snapshots.at(RtlPassKind::kSched))
            .matches);
  }
}

TEST_F(Pass06Sched1PreAllocTest, HonorsOptimizationAndScheduleFlags) {
  RtlControlFlowGraph split_cfg;
  split_cfg.pass = RtlPassKind::kSched;
  split_cfg.sideband.reg_n_sets[72] = 2;
  split_cfg.rpo_blocks.resize(1);
  split_cfg.rpo_blocks[0].id = 0;
  split_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (const_int 305397760))");
  split_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 72) (ior:SI (reg:SI 72) (const_int 22136))) "
      "(expr_list:REG_EQUAL (const_int 305419896) (nil))");
  split_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 4 a0))) "
      "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))");
  split_cfg.rpo_blocks[0].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  // At `-O2`, `RunsSched1()` is true: `InvertUpdateFlowInfo` re-merges the split `large_int`.
  const RtlControlFlowGraph o2_out =
      InvertPass06Sched1PreAlloc(split_cfg, {.optimize_level = 2, .c_flags = {"-O2"}});
  ASSERT_EQ(o2_out.BlockCount(), 1u);
  EXPECT_EQ(o2_out.pass, RtlPassKind::kCombine);
  ASSERT_EQ(o2_out.rpo_blocks[0].instructions.size(), 3u);
  EXPECT_EQ(o2_out.sideband.reg_n_sets.at(72), 1);

  // At `-O1` and `-O2 -fno-schedule-insns`, `RunsSched1()` is false: passthrough without merging.
  const RtlControlFlowGraph o1_out =
      InvertPass06Sched1PreAlloc(split_cfg, {.optimize_level = 1, .c_flags = {"-O1"}});
  ASSERT_EQ(o1_out.BlockCount(), 1u);
  EXPECT_EQ(o1_out.pass, RtlPassKind::kCombine);
  EXPECT_EQ(o1_out.rpo_blocks[0].instructions.size(), 4u);
  EXPECT_EQ(o1_out.sideband.reg_n_sets.at(72), 2);

  const RtlControlFlowGraph nosched_out = InvertPass06Sched1PreAlloc(
      split_cfg, {.optimize_level = 2, .c_flags = {"-O2", "-fno-schedule-insns"}});
  ASSERT_EQ(nosched_out.BlockCount(), 1u);
  EXPECT_EQ(nosched_out.pass, RtlPassKind::kCombine);
  EXPECT_EQ(nosched_out.rpo_blocks[0].instructions.size(), 4u);
}

TEST_F(Pass06Sched1PreAllocTest, RestorePreSched1FlowLivenessPreventsSched1DeadNotesAborts) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2"}};

  // 1. Extra `REG_DEAD` on a self-updating `SET` (`dead_or_set_p == true`, which would leave
  //    `dead_notes != 0` and trigger `sched.c:3968` `abort()`): `InvertPass06Sched1PreAlloc`
  //    strips the illegal self-`REG_DEAD` while leaving `(use (reg/i:SI 2 v0))` untouched, and
  //    forward `RunScheduleInsns` completes cleanly without aborting.
  RtlControlFlowGraph self_dead_cfg;
  self_dead_cfg.pass = RtlPassKind::kSched;
  self_dead_cfg.rpo_blocks.resize(3);
  self_dead_cfg.rpo_blocks[0].id = 0;
  self_dead_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (const_int 0))");
  self_dead_cfg.rpo_blocks[0].successors = {1};

  self_dead_cfg.rpo_blocks[1].id = 1;
  self_dead_cfg.rpo_blocks[1].has_label = true;
  self_dead_cfg.rpo_blocks[1].predecessors = {0, 1};
  self_dead_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0))) "
      "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
  self_dead_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))");
  self_dead_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (pc) (if_then_else (gt:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc)))");
  self_dead_cfg.rpo_blocks[1].successors = {1, 2};

  self_dead_cfg.rpo_blocks[2].id = 2;
  self_dead_cfg.rpo_blocks[2].predecessors = {1};
  self_dead_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");

  const RtlControlFlowGraph cleaned_self_dead = InvertPass06Sched1PreAlloc(self_dead_cfg, o2_prof);
  ASSERT_EQ(cleaned_self_dead.BlockCount(), 3u);
  EXPECT_EQ(cleaned_self_dead.rpo_blocks[1].instructions[0],
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0)))");
  EXPECT_EQ(cleaned_self_dead.rpo_blocks[2].instructions[0], "(use (reg/i:SI 2 v0))");

  verify_ctx->BeginFunction("self_dead_replay");
  verify_hooks->ApplyCompilationProfile(o2_prof);
  verify_ctx->MaterializeFromCfg(cleaned_self_dead);
  verify_hooks->RunScheduleInsns();
  const RtlControlFlowGraph replayed_self =
      verify_ctx->DematerializeToCfg(verify_ctx->GetInsns(), RtlPassKind::kSched);
  EXPECT_EQ(replayed_self.BlockCount(), 3u);

  // 2. Missing intra-block `REG_DEAD` immediately before a full redefinition of `r72` (which
  //    would exhaust `dead_notes == 0` and trigger `sched.c:2728` `abort()`):
  //    `InvertPass06Sched1PreAlloc` restores `(REG_DEAD (reg:SI 72))` and `RunScheduleInsns`
  //    completes cleanly without aborting.
  RtlControlFlowGraph missing_dead_cfg;
  missing_dead_cfg.pass = RtlPassKind::kSched;
  missing_dead_cfg.rpo_blocks.resize(1);
  missing_dead_cfg.rpo_blocks[0].id = 0;
  missing_dead_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 72) (plus:SI (reg:SI 4 a0) (const_int 8))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  missing_dead_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 7)))");
  missing_dead_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 72) (and:SI (reg:SI 73) (const_int -8))) "
      "(expr_list:REG_DEAD (reg:SI 73) (nil))");
  missing_dead_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (reg:SI 72)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
  missing_dead_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  const RtlControlFlowGraph repaired_missing =
      InvertPass06Sched1PreAlloc(missing_dead_cfg, o2_prof);
  ASSERT_EQ(repaired_missing.BlockCount(), 1u);
  EXPECT_EQ(repaired_missing.rpo_blocks[0].instructions[1],
            "(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 7))) "
            "(expr_list:REG_DEAD (reg:SI 72) (nil))");

  verify_ctx->BeginFunction("missing_dead_replay");
  verify_hooks->ApplyCompilationProfile(o2_prof);
  verify_ctx->MaterializeFromCfg(repaired_missing);
  verify_hooks->RunScheduleInsns();
  const RtlControlFlowGraph replayed_missing =
      verify_ctx->DematerializeToCfg(verify_ctx->GetInsns(), RtlPassKind::kSched);
  ASSERT_EQ(replayed_missing.BlockCount(), 1u);
  EXPECT_EQ(replayed_missing.rpo_blocks[0].instructions[1],
            "(set (reg:SI 73) (plus:SI (reg:SI 72) (const_int 7))) "
            "(expr_list:REG_DEAD (reg:SI 72) (nil))");

  // 3. `VOIDmode` hard-register `REG_DEAD` note (`(reg 67 $fcr31)` on a `CC_FP` branch, where
  //    `HARD_REGNO_NREGS(67, VOIDmode) == 0` at `mips.h:1257` causes `sched.c:3589` to skip
  //    clearing bit 67 and triggers `sched.c:3968` `abort()`): `InvertPass06Sched1PreAlloc`
  //    repairs the note mode to `CC_FP` and `RunScheduleInsns` completes cleanly.
  RtlControlFlowGraph void_ccfp_cfg;
  void_ccfp_cfg.pass = RtlPassKind::kSched;
  void_ccfp_cfg.rpo_blocks.resize(2);
  void_ccfp_cfg.rpo_blocks[0].id = 0;
  void_ccfp_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:CC_FP 67 $fcr31) (lt:CC_FP (reg:SF 44 $f12) (reg:SF 46 $f14))) "
      "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SF 46 $f14) (nil)))");
  void_ccfp_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (ne:CC_FP (reg:CC_FP 67 $fcr31) (const_int 0)) (label_ref L0) "
      "(pc))) (expr_list:REG_DEAD (reg 67 $fcr31) (nil))");
  void_ccfp_cfg.rpo_blocks[0].successors = {1, 1};
  void_ccfp_cfg.rpo_blocks[1].id = 1;
  void_ccfp_cfg.rpo_blocks[1].has_label = true;
  void_ccfp_cfg.rpo_blocks[1].predecessors = {0};
  void_ccfp_cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
  void_ccfp_cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");

  const RtlControlFlowGraph repaired_void = InvertPass06Sched1PreAlloc(void_ccfp_cfg, o2_prof);
  ASSERT_EQ(repaired_void.BlockCount(), 2u);
  EXPECT_NE(repaired_void.rpo_blocks[0].instructions[1].find("REG_DEAD (reg:CC_FP 67 $fcr31)"),
            std::string::npos);

  verify_ctx->BeginFunction("void_ccfp_replay");
  verify_hooks->ApplyCompilationProfile(o2_prof);
  verify_ctx->MaterializeFromCfg(repaired_void);
  verify_hooks->RunScheduleInsns();
  const RtlControlFlowGraph replayed_void =
      verify_ctx->DematerializeToCfg(verify_ctx->GetInsns(), RtlPassKind::kSched);
  EXPECT_EQ(replayed_void.BlockCount(), 2u);
}

TEST_F(Pass06Sched1PreAllocTest, RestoresCallReturnValueAndPartialSubregLivenessInSched1) {
  const CompilationProfile o2_prof = {2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};

  // 1. Step B (`sched.c:3532-3611`) must NOT kill `call_used_regs` on the forward scan: a
  //    `CALL_INSN` marks its explicit return-value `SET` `(reg:SI 2 v0)` live, so a subsequent
  //    store reading `v0` before `(use (reg/i:SI 2 v0))` must NOT receive a bogus `REG_DEAD v0`.
  RtlControlFlowGraph call_ret_cfg;
  call_ret_cfg.pass = RtlPassKind::kSched;
  call_ret_cfg.rpo_blocks.resize(1);
  call_ret_cfg.rpo_blocks[0].id = 0;
  call_ret_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  call_ret_cfg.rpo_blocks[0].AddPatternOnly(
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref \"helper\")) (const_int 16))) "
      "(clobber (reg:SI 31 ra)) ] )");
  call_ret_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (reg:SI 72)) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
  call_ret_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  const RtlControlFlowGraph lifted_call_ret = InvertPass06Sched1PreAlloc(call_ret_cfg, o2_prof);
  ASSERT_EQ(lifted_call_ret.BlockCount(), 1u);
  ASSERT_EQ(lifted_call_ret.rpo_blocks[0].instructions.size(), 4u);
  EXPECT_EQ(lifted_call_ret.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 2 v0)"),
            std::string::npos)
      << lifted_call_ret.rpo_blocks[0].instructions[2];

  verify_ctx->BeginFunction("call_ret_replay");
  verify_hooks->ApplyCompilationProfile(o2_prof);
  verify_ctx->MaterializeFromCfg(lifted_call_ret);
  verify_hooks->RunScheduleInsns();
  const RtlControlFlowGraph replayed_call_ret =
      verify_ctx->DematerializeToCfg(verify_ctx->GetInsns(), RtlPassKind::kSched);
  ASSERT_EQ(replayed_call_ret.BlockCount(), 1u);
  EXPECT_EQ(replayed_call_ret.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:SI 2 v0)"),
            std::string::npos)
      << replayed_call_ret.rpo_blocks[0].instructions[2];

  // 2. Partial-def `SUBREG` (`sched.c:2320-2366, 3543, 3783`): two word-sized `subreg:SI` writes
  //    into `(reg:DI 72)` mark `72` live on the forward pass without full-killing it on the
  //    backward pass, preserving `(REG_DEAD (reg:DI 72))` on the final copy.
  RtlControlFlowGraph subreg_cfg;
  subreg_cfg.pass = RtlPassKind::kSched;
  subreg_cfg.rpo_blocks.resize(1);
  subreg_cfg.rpo_blocks[0].id = 0;
  subreg_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (subreg:SI (reg:DI 72) 0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  subreg_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (subreg:SI (reg:DI 72) 1) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  subreg_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:DI 2 v0) (reg:DI 72)) (expr_list:REG_DEAD (reg:DI 72) (nil))");
  subreg_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:DI 2 v0))");

  const RtlControlFlowGraph lifted_subreg = InvertPass06Sched1PreAlloc(subreg_cfg, o2_prof);
  ASSERT_EQ(lifted_subreg.BlockCount(), 1u);
  ASSERT_EQ(lifted_subreg.rpo_blocks[0].instructions.size(), 4u);
  EXPECT_NE(lifted_subreg.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:DI 72)"),
            std::string::npos)
      << lifted_subreg.rpo_blocks[0].instructions[2];

  verify_ctx->BeginFunction("subreg_replay");
  verify_hooks->ApplyCompilationProfile(o2_prof);
  verify_ctx->MaterializeFromCfg(lifted_subreg);
  verify_hooks->RunScheduleInsns();
  const RtlControlFlowGraph replayed_subreg =
      verify_ctx->DematerializeToCfg(verify_ctx->GetInsns(), RtlPassKind::kSched);
  ASSERT_EQ(replayed_subreg.BlockCount(), 1u);
  EXPECT_NE(replayed_subreg.rpo_blocks[0].instructions[2].find("REG_DEAD (reg:DI 72)"),
            std::string::npos)
      << replayed_subreg.rpo_blocks[0].instructions[2];
}

TEST_F(Pass06Sched1PreAllocTest, PreservesExactReplayAcrossSplitLargeIntAndPendingFlushChain) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // Construct a pre-`sched1` block containing a split-eligible `large_int`
  // (`0x55aa1234` = `1437204480 | 4660`) alongside a 35-load `mem/u` chain and
  // multiple independent stores. Forward `sched1` splits the `large_int` into
  // non-adjacent `lui` / `ori` and hoists `mem/u` loads ahead of stores.
  // `InvertPass06Sched1PreAlloc` must produce a `kCombine` preimage that
  // replays bit-for-bit under real GCC `schedule_insns` (`sched.c:4825-4848`).
  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kCombine;
  pre.rpo_blocks.resize(1);
  pre.rpo_blocks[0].id = 0;
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (reg/v:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (plus:SI (reg/v:SI 72) (const_int 1)))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (mem/v:SI (symbol_ref:SI (\"g_p06_s1\"))) (reg:SI 73)) "
      "(expr_list:REG_DEAD (reg:SI 73) (nil))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 74) (plus:SI (reg/v:SI 72) (const_int 2))) "
      "(expr_list:REG_DEAD (reg/v:SI 72) (nil))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (mem/v:SI (symbol_ref:SI (\"g_p06_s2\"))) (reg:SI 74)) "
      "(expr_list:REG_DEAD (reg:SI 74) (nil))");
  pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 80) (mem/u:SI (symbol_ref:SI (\"g_p06_arr\"))))");
  for (int k = 1; k < 35; ++k) {
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 81) (mem/u:SI (const:SI (plus:SI (symbol_ref:SI "
        "(\"g_p06_arr\")) (const_int " +
        std::to_string(k * 4) + ")))))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 80) (plus:SI (reg:SI 80) (reg:SI 81))) "
        "(expr_list:REG_DEAD (reg:SI 81) (nil))");
  }
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (symbol_ref:SI (\"g_p06_sink\"))) (reg:SI 80)) "
      "(expr_list:REG_DEAD (reg:SI 80) (nil))");
  pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 85) (const_int 1437209140))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (symbol_ref:SI (\"g_p06_c_sink\"))) (reg:SI 85)) "
      "(expr_list:REG_DEAD (reg:SI 85) (nil))");
  pre.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
  pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  verify_ctx->BeginFunction("p06_split_large_int_flush_fwd");
  verify_hooks->ApplyCompilationProfile(o2_prof);
  regclass_init();
  verify_ctx->MaterializeFromCfg(pre);
  verify_hooks->RunScheduleInsns();
  const RtlControlFlowGraph sched1_out =
      verify_ctx->DematerializeToCfg(verify_ctx->GetInsns(), RtlPassKind::kSched);
  ASSERT_EQ(sched1_out.BlockCount(), 1u);

  verify_ctx->BeginFunction("p06_split_large_int_flush_verify");
  verify_hooks->ApplyCompilationProfile(o2_prof);
  const RightInverseResult res = verifier->VerifySched1StageRightInverse(sched1_out);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST_F(Pass06Sched1PreAllocTest, GuidedPreimageOrderRefinementPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  // Build a 2-block CFG where block 1 computes `(r86 + 1.0) * 0.5`: forward
  // `sched1` hoists `r108 = 0.5` ahead of `r107 = r86 + r106`, so both
  // `[1.0, 0.5, plus, mult]` and `[1.0, plus, 0.5, mult]` replay identically
  // under forward `kSched1` (`sched.c:schedule_insns`).
  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kCombine;
  pre.rpo_blocks.resize(2);
  pre.rpo_blocks[0].id = 0;
  pre.rpo_blocks[0].successors = {1};
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (reg:DF 86) (float:DF (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L0) (pc))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  pre.rpo_blocks[1].id = 1;
  pre.rpo_blocks[1].has_label = true;
  pre.rpo_blocks[1].predecessors = {0};
  pre.rpo_blocks[1].AddPatternOnly(
      "(set (reg:DF 106) (const_double:DF (cc0) 0 1072693248)) "
      "(expr_list:REG_EQUAL (const_double:DF (cc0) 0 1072693248) (nil))");
  pre.rpo_blocks[1].AddPatternOnly(
      "(set (reg:DF 107) (plus:DF (reg:DF 86) (reg:DF 106))) "
      "(expr_list:REG_DEAD (reg:DF 86) (expr_list:REG_DEAD (reg:DF 106) (nil)))");
  pre.rpo_blocks[1].AddPatternOnly(
      "(set (reg:DF 108) (const_double:DF (cc0) 0 1071644672)) "
      "(expr_list:REG_EQUAL (const_double:DF (cc0) 0 1071644672) (nil))");
  pre.rpo_blocks[1].AddPatternOnly(
      "(set (reg/i:DF 32 $f0) (mult:DF (reg:DF 107) (reg:DF 108))) "
      "(expr_list:REG_DEAD (reg:DF 107) (expr_list:REG_DEAD (reg:DF 108) (nil)))");
  pre.rpo_blocks[1].AddPatternOnly("(use (reg/i:DF 32 $f0))");
  pre.sideband.basic_block_live_at_start[0] = {4, 5};
  pre.sideband.basic_block_live_at_start[1] = {86};

  verify_ctx->BeginFunction("p06_guided_order_fwd");
  verify_hooks->ApplyCompilationProfile(o2_prof);
  regclass_init();
  verify_ctx->MaterializeFromCfg(pre);
  verify_hooks->RunScheduleInsns();
  const RtlControlFlowGraph sched1_out =
      verify_ctx->DematerializeToCfg(verify_ctx->GetInsns(), RtlPassKind::kSched);
  ASSERT_EQ(sched1_out.BlockCount(), 2u);
  ASSERT_EQ(sched1_out.rpo_blocks[1].instructions.size(), 5u);
  size_t idx_one = 5, idx_half = 5, idx_plus = 5, idx_mult = 5, idx_use = 5;
  for (size_t i = 0; i < sched1_out.rpo_blocks[1].instructions.size(); ++i) {
    const std::string& s = sched1_out.rpo_blocks[1].instructions[i];
    if (s.find("1072693248") != std::string::npos) idx_one = i;
    if (s.find("1071644672") != std::string::npos) idx_half = i;
    if (s.find("(plus:DF") != std::string::npos) idx_plus = i;
    if (s.find("(mult:DF") != std::string::npos) idx_mult = i;
    if (s.find("(use ") != std::string::npos) idx_use = i;
  }
  ASSERT_LT(idx_one, 5u);
  ASSERT_LT(idx_half, 5u);
  ASSERT_LT(idx_plus, 5u);
  ASSERT_LT(idx_mult, 5u);
  ASSERT_LT(idx_use, 5u);

  // Positive: pass-agnostic guidance placing `plus` before `0.5` yields a distinct
  // verified preimage that replays bit-for-bit under real GCC `schedule_insns`.
  StageGuidance good_guidance;
  good_guidance.preferred_input_insn_order[1] = {idx_one, idx_plus, idx_half, idx_mult, idx_use};
  const RtlControlFlowGraph guided = InvertPass06Sched1PreAlloc(sched1_out, o2_prof, good_guidance);
  ASSERT_EQ(guided.BlockCount(), 2u);
  ASSERT_EQ(guided.rpo_blocks[1].instructions.size(), 5u);
  size_t out_plus = 5, out_half = 5;
  for (size_t i = 0; i < guided.rpo_blocks[1].instructions.size(); ++i) {
    const std::string& s = guided.rpo_blocks[1].instructions[i];
    if (s.find("(plus:DF") != std::string::npos) out_plus = i;
    if (s.find("1071644672") != std::string::npos) out_half = i;
  }
  EXPECT_LT(out_plus, out_half) << guided.FormatSummary();
  verify_ctx->BeginFunction("p06_guided_order_verify_pos");
  verify_hooks->ApplyCompilationProfile(o2_prof);
  regclass_init();
  const RightInverseResult pos_res = verifier->VerifySched1StageRightInverse(sched1_out, guided);
  EXPECT_TRUE(pos_res.matches) << pos_res.diff_detail;

  // Negative: illegal guidance violating data dependencies (`mult` before `plus` and `1.0`)
  // must be safely rejected while still returning a valid exact `kSched1` preimage.
  StageGuidance bad_guidance;
  bad_guidance.preferred_input_insn_order[1] = {idx_mult, idx_plus, idx_one, idx_half, idx_use};
  const RtlControlFlowGraph fallback =
      InvertPass06Sched1PreAlloc(sched1_out, o2_prof, bad_guidance);
  ASSERT_EQ(fallback.BlockCount(), 2u);
  verify_ctx->BeginFunction("p06_guided_order_verify_neg");
  verify_hooks->ApplyCompilationProfile(o2_prof);
  regclass_init();
  const RightInverseResult neg_res = verifier->VerifySched1StageRightInverse(sched1_out, fallback);
  EXPECT_TRUE(neg_res.matches) << neg_res.diff_detail;
}

TEST_F(Pass06Sched1PreAllocTest, InvertPass06Sched1PreAllocRevertsInvalidLargeIntMergeCleanly) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // Positive: non-adjacent `lui` / `r76=a0+1` / `r77=r76+2` / `ori` in B2 where
  // `r76` and `r77` are also set in B0 (`reg_n_sets[75] == reg_n_sets[76] ==
  // reg_n_sets[77] == 2`, so none of `ori`/`r76`/`r77` is `birthing_insn_p`,
  // `sched.c:2469-2493`): BOTH merged placements (`ori` slot -> `r76` beats
  // `lui` on LUID, and `lui` slot -> `r77` beats `ori` on LUID) fail `kSched1`
  // replay, whereas reverting to the un-merged 5-insn B2 restores exact
  // `kSched1` replay AND `reg_n_sets[75] == 2`.
  // `InvertPass06Sched1PreAllocWithChoices` must unconditionally revert to the
  // verified un-merged block and emit ZERO invalid `ChoicePoint`s.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched;
    cfg.sideband.max_regno = 78;
    cfg.sideband.reg_n_sets[75] = 2;
    cfg.sideband.reg_n_sets[76] = 2;
    cfg.sideband.reg_n_sets[77] = 2;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {29, 31, 76, 77};
    cfg.sideband.basic_block_live_at_start[2] = {4, 29, 31};
    cfg.sideband.basic_block_live_at_start[3] = {2, 29, 31};
    cfg.rpo_blocks.resize(4);

    auto& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {2, 1};
    b0.AddPatternOnly("(set (reg:SI 76) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 77) (reg:SI 5 a1))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L0) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {3};
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 76) (reg:SI 77))) "
        "(expr_list:REG_DEAD (reg:SI 76) (expr_list:REG_DEAD (reg:SI 77) (nil)))");
    b1.AddPatternOnly("(set (pc) (label_ref L1))");
    b1.SyncRtlInsnsFromInstructions();

    auto& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.successors = {3};
    b2.AddPatternOnly("(set (reg:SI 75) (const_int 305397760))");
    b2.AddPatternOnly(
        "(set (reg:SI 76) (plus:SI (reg:SI 4 a0) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b2.AddPatternOnly(
        "(set (reg:SI 77) (plus:SI (reg:SI 76) (const_int 2))) "
        "(expr_list:REG_DEAD (reg:SI 76) (nil))");
    b2.AddPatternOnly(
        "(set (reg:SI 75) (ior:SI (reg:SI 75) (const_int 22136))) "
        "(expr_list:REG_EQUAL (const_int 305419896) (nil))");
    b2.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 77) (reg:SI 75))) "
        "(expr_list:REG_DEAD (reg:SI 77) (expr_list:REG_DEAD (reg:SI 75) (nil)))");
    b2.SyncRtlInsnsFromInstructions();

    auto& b3 = cfg.rpo_blocks[3];
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {1, 2};
    b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b3.SyncRtlInsnsFromInstructions();

    std::vector<ChoicePoint> choices;
    const RtlControlFlowGraph out =
        InvertPass06Sched1PreAllocWithChoices(cfg, o2_prof, {}, &choices);
    ASSERT_EQ(out.BlockCount(), 4u);
    EXPECT_TRUE(choices.empty());
    EXPECT_EQ(out.rpo_blocks[2].instructions.size(), 5u);
    ASSERT_TRUE(out.sideband.reg_n_sets.contains(75));
    EXPECT_EQ(out.sideband.reg_n_sets.at(75), 2);
    verify_ctx->BeginFunction("p06_revert_invalid_merge");
    verify_hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const RightInverseResult res = verifier->VerifySched1StageRightInverse(cfg, out);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative: an adjacent `lui`+`ori` pair whose merged `large_int` replays
  // identically under `kSched1` keeps the merged 3-insn form and emits ZERO
  // choices, verified against real GCC `VerifySched1StageRightInverse`.
  {
    RtlControlFlowGraph adj_cfg;
    adj_cfg.pass = RtlPassKind::kSched;
    adj_cfg.sideband.max_regno = 77;
    adj_cfg.sideband.reg_n_sets[75] = 2;
    adj_cfg.sideband.basic_block_live_at_start[0] = {4, 29, 31};
    adj_cfg.rpo_blocks.resize(1);
    auto& b0 = adj_cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 75) (const_int 305397760))");
    b0.AddPatternOnly(
        "(set (reg:SI 75) (ior:SI (reg:SI 75) (const_int 22136))) "
        "(expr_list:REG_EQUAL (const_int 305419896) (nil))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 75) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 75) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();

    std::vector<ChoicePoint> choices;
    const RtlControlFlowGraph out =
        InvertPass06Sched1PreAllocWithChoices(adj_cfg, o2_prof, {}, &choices);
    ASSERT_EQ(out.BlockCount(), 1u);
    EXPECT_TRUE(choices.empty());
    EXPECT_EQ(out.rpo_blocks[0].instructions.size(), 3u);
    verify_ctx->BeginFunction("p06_keep_valid_adj_merge");
    verify_hooks->ApplyCompilationProfile(o2_prof);
    regclass_init();
    const RightInverseResult res = verifier->VerifySched1StageRightInverse(adj_cfg, out);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

class Pass06Sched1PreAllocRoundTripTest : public Pass06Sched1PreAllocTest,
                                          public ::testing::WithParamInterface<RoundTripTestCase> {
};

TEST_P(Pass06Sched1PreAllocRoundTripTest, Stage06AndCumulativeSuffixAcrossSharedCorpus) {
  const RoundTripTestCase& tc = GetParam();
  const absl::StatusOr<const FunctionCompilationTrace*> trace_or =
      gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
  ASSERT_TRUE(trace_or.ok()) << tc.test_name << ": " << trace_or.status();
  const FunctionCompilationTrace& trace = **trace_or;
  ASSERT_FALSE(trace.stage0_input.machine_words.empty()) << tc.test_name;
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kSched)) << tc.test_name;

  // 1. Standalone Stage 6 right-inverse (`VerifySched1StageRightInverse` with precomputed
  //    preimage `stitched_combine`, plus `kScheduleBlockSched1` boundary snapshot check).
  const RtlControlFlowGraph& sched_snap = trace.pass_snapshots.at(RtlPassKind::kSched);
  const RtlControlFlowGraph stitched_combine =
      InvertPass06Sched1PreAlloc(sched_snap, trace.stage0_input.profile);
  ASSERT_FALSE(stitched_combine.rpo_blocks.empty()) << "Empty Pass06 output for " << tc.test_name;
  EXPECT_EQ(stitched_combine.pass, RtlPassKind::kCombine);

  verify_ctx->BeginFunction("harness_func");
  verify_hooks->ApplyCompilationProfile(trace.stage0_input.profile);
  regclass_init();
  const RightInverseResult stage_res =
      verifier->VerifySched1StageRightInverse(sched_snap, stitched_combine);
  EXPECT_TRUE(stage_res.matches) << "Stage 6 standalone mismatch for " << tc.test_name << ":\n"
                                 << stage_res.diff_detail;

  bool found_sched1_boundary = false;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kScheduleBlockSched1) {
      found_sched1_boundary = true;
      // Avoid duplicate GCC `sched1` replay when the boundary post-state is identical to
      // `sched_snap` (which was just verified above with the exact same
      // `InvertPass06Sched1PreAlloc` preimage). If a boundary post-state ever differs, verify it
      // explicitly.
      if (!snap.post_state.CompareAgainst(sched_snap).MatchesExactly()) {
        verify_ctx->BeginFunction("harness_boundary");
        verify_hooks->ApplyCompilationProfile(trace.stage0_input.profile);
        regclass_init();
        const RightInverseResult b_res = verifier->VerifySubfunctionBoundaryRightInverse(snap);
        EXPECT_TRUE(b_res.matches)
            << "kScheduleBlockSched1 boundary mismatch for " << tc.test_name << ":\n"
            << b_res.diff_detail;
      }
    }
  }
  EXPECT_TRUE(found_sched1_boundary) << tc.test_name;

  // 2. Fresh Stage 0 -> 6 chain lifted once via `PipelineSolver` and reused across
  //    both Stage 6 and Stage 0..6 suffix verification via the pure preimage overloads.
  const CumulativeLiftChain chain = LiftCumulativeChain(trace.stage0_input, RtlPassKind::kCombine);
  ASSERT_TRUE(chain.Ok()) << "LiftCumulativeChain(kCombine) failed at " << chain.failure_stage
                          << " for " << tc.test_name;
  const RtlControlFlowGraph& p5 = chain.stages.at(RtlPassKind::kSched);
  const RtlControlFlowGraph& p6 = chain.stages.at(RtlPassKind::kCombine);
  EXPECT_EQ(p6.pass, RtlPassKind::kCombine);

  verify_ctx->BeginFunction("harness_fresh_stage6");
  verify_hooks->ApplyCompilationProfile(trace.stage0_input.profile);
  regclass_init();
  const RightInverseResult fresh_stage_res = verifier->VerifySched1StageRightInverse(p5, p6);
  EXPECT_TRUE(fresh_stage_res.matches)
      << "Fresh Stage 6 right-inverse mismatch for " << tc.test_name << ":\n"
      << fresh_stage_res.diff_detail;

  // 3. Cumulative fresh-GccContext `VerifySuffixRightInverse(RtlPassKind::kCombine, ...)` on
  //    BOTH relocatable `.o` AND distinct linked-ROM inputs.
  const RightInverseResult suffix_res =
      verifier->VerifySuffixRightInverse(RtlPassKind::kCombine, trace.stage0_input, p6);
  EXPECT_TRUE(suffix_res.matches) << "Stage 0..6 relocatable suffix mismatch for " << tc.test_name
                                  << ":\n"
                                  << suffix_res.diff_detail;

  const Stage0FunctionInput linked_stage0 = BakeLinkedRomStage0Input(trace.stage0_input);
  if (HasDistinctLinkedRomRepresentation(trace.stage0_input, linked_stage0)) {
    const CumulativeLiftChain linked_chain =
        LiftCumulativeChain(linked_stage0, RtlPassKind::kCombine);
    ASSERT_TRUE(linked_chain.Ok()) << "Linked LiftCumulativeChain(kCombine) failed at "
                                   << linked_chain.failure_stage << " for " << tc.test_name;
    const RtlControlFlowGraph& lp6 = linked_chain.stages.at(RtlPassKind::kCombine);
    const RightInverseResult linked_suffix_res =
        verifier->VerifySuffixRightInverse(RtlPassKind::kCombine, linked_stage0, lp6);
    EXPECT_TRUE(linked_suffix_res.matches)
        << "Stage 0..6 linked-ROM suffix mismatch for " << tc.test_name << ":\n"
        << linked_suffix_res.diff_detail;
  }
}

INSTANTIATE_TEST_SUITE_P(SharedRoundTripSuite, Pass06Sched1PreAllocRoundTripTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

}  // namespace
}  // namespace rom_nom_nom::lifter
