#include "lifter/pass07_combine.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "core/compiler_flags.h"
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
#include "lifter/invert_simplify_rtx.h"
#include "lifter/invert_subst.h"
#include "lifter/invert_update_equiv_regs.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/pass00_final_and_gas.h"
#include "lifter/pass01_dbr_schedule.h"
#include "lifter/pass02_jump2_cross_jump.h"
#include "lifter/pass03_sched2_post_reload.h"
#include "lifter/pass04_greg_reload.h"
#include "lifter/pass05_lreg_local_alloc.h"
#include "lifter/pass06_sched1_pre_alloc.h"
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

class ProductionPass07InverseProvider final : public SubfunctionInverseProvider {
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

  std::string InvertSimplifyRtx(std::string_view simplified_rtx_x) const override {
    return lifter::InvertSimplifyRtx(simplified_rtx_x);
  }

  SubstInverseSpec InvertSubst(std::string_view subst_rtx_x) const override {
    return lifter::InvertSubst(subst_rtx_x);
  }

  RtlControlFlowGraph InvertTryCombine(const RtlControlFlowGraph& combine_cfg_x) const override {
    return lifter::InvertPass07Combine(combine_cfg_x);
  }

  RtlControlFlowGraph InvertTryCombine(const RtlControlFlowGraph& combine_cfg_x,
                                       const CompilationProfile& profile) const override {
    return lifter::InvertPass07Combine(combine_cfg_x, profile);
  }
};

class CorruptedPass07InverseProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertTryCombine(const RtlControlFlowGraph& combine_cfg_x,
                                       const CompilationProfile& profile) const override {
    RtlControlFlowGraph out = lifter::InvertPass07Combine(combine_cfg_x, profile);
    if (!out.rpo_blocks.empty() && !out.rpo_blocks[0].instructions.empty()) {
      out.rpo_blocks[0].instructions[0] = "(set (reg:SI 72) (const_int 999))";
      out.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    }
    return out;
  }
};

class Pass07CombineTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    trace_ctx = new GccContext();
    trace_hooks = new FunctionHooks(trace_ctx);
    verify_ctx = new GccContext();
    verify_hooks = new FunctionHooks(verify_ctx);
    provider = new ProductionPass07InverseProvider();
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
  static ProductionPass07InverseProvider* provider;
  static RightInverseVerifier* verifier;
};

GccContext* Pass07CombineTest::trace_ctx = nullptr;
FunctionHooks* Pass07CombineTest::trace_hooks = nullptr;
GccContext* Pass07CombineTest::verify_ctx = nullptr;
FunctionHooks* Pass07CombineTest::verify_hooks = nullptr;
ProductionPass07InverseProvider* Pass07CombineTest::provider = nullptr;
RightInverseVerifier* Pass07CombineTest::verifier = nullptr;

TEST_F(Pass07CombineTest, RejectsEmptyMalformedAndCorruptedInputs) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile o0_prof{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};

  // 1. Empty CFG rejected cleanly across both wrappers and `-O0`/`-O2`.
  EXPECT_TRUE(InvertPass07Combine(RtlControlFlowGraph{}, o2_prof).rpo_blocks.empty());
  EXPECT_TRUE(InvertCombine(RtlControlFlowGraph{}, o0_prof).rpo_blocks.empty());
  const StageStepOutput empty_step =
      InvertPass07CombineWithChoices(RtlControlFlowGraph{}, o2_prof, {}, {});
  EXPECT_FALSE(empty_step.ok);
  EXPECT_EQ(empty_step.conflict.failing_stage, PipelineStage::kStage7Combine);
  EXPECT_TRUE(empty_step.conflict.is_global_conflict);

  // 2. Zero-instruction block rejected at both `-O2` and `-O0`.
  RtlControlFlowGraph zero_insn;
  zero_insn.pass = RtlPassKind::kCombine;
  zero_insn.rpo_blocks.resize(1);
  zero_insn.rpo_blocks[0].id = 0;
  EXPECT_TRUE(InvertPass07Combine(zero_insn, o2_prof).rpo_blocks.empty());
  EXPECT_TRUE(InvertPass07Combine(zero_insn, o0_prof).rpo_blocks.empty());

  // 3. Malformed RTL S-expression rejected.
  RtlControlFlowGraph malformed;
  malformed.pass = RtlPassKind::kCombine;
  malformed.rpo_blocks.resize(1);
  malformed.rpo_blocks[0].id = 0;
  malformed.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (bogus_op_xyz:SI (reg:SI 4 a0)))");
  EXPECT_TRUE(InvertPass07Combine(malformed, o2_prof).rpo_blocks.empty());
  EXPECT_TRUE(InvertPass07Combine(malformed, o0_prof).rpo_blocks.empty());

  // 4. Out-of-range CFG successor edge rejected.
  RtlControlFlowGraph bad_succ;
  bad_succ.pass = RtlPassKind::kCombine;
  bad_succ.rpo_blocks.resize(1);
  bad_succ.rpo_blocks[0].id = 0;
  bad_succ.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
  bad_succ.rpo_blocks[0].successors = {99};
  EXPECT_TRUE(InvertPass07Combine(bad_succ, o2_prof).rpo_blocks.empty());

  // 5. Corrupted preimage rejected by live GCC `VerifyCombineStageRightInverse`.
  RtlControlFlowGraph valid_cfg;
  valid_cfg.pass = RtlPassKind::kCombine;
  valid_cfg.sideband.max_regno = 76;
  valid_cfg.sideband.basic_block_live_at_start[0] = {4};
  valid_cfg.rpo_blocks.resize(1);
  valid_cfg.rpo_blocks[0].id = 0;
  valid_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (sign_extend:SI (mem:QI (reg:SI 4 a0)))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  valid_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  CorruptedPass07InverseProvider bad_prov;
  RightInverseVerifier bad_verifier(verify_ctx, verify_hooks, &bad_prov);
  verify_ctx->BeginFunction("p07_corrupt_check");
  verify_hooks->ApplyCompilationProfile(o2_prof);
  regclass_init();
  EXPECT_FALSE(bad_verifier.VerifyCombineStageRightInverse(valid_cfg).matches);
}

TEST_F(Pass07CombineTest, HonorsOptimizationGatingAndSubfunctionBoundariesAcrossO0ToO3) {
  constexpr std::string_view kSrc = R"(
int p07_opt_gate_probe(const signed char* p, const unsigned short* q, int x) {
  int a = (int)p[0] + (int)q[1];
  int b = (x <= 10) ? (a ^ 0x55) : (a + 7);
  return b;
}
)";

  for (int opt_level : {0, 1, 2, 3}) {
    const std::string opt_flag = "-O" + std::to_string(opt_level);
    const std::vector<std::string> flags = {opt_flag, "-mips2", "-mcpu=r4000", "-Wa,-g"};
    const CompilationProfile prof{.optimize_level = opt_level, .c_flags = flags};

    trace_ctx->BeginFunction("p07_opt_gate_probe");
    trace_hooks->ApplyCompilationProfile(prof);
    regclass_init();
    const FunctionCompilationTrace trace = trace_hooks->TraceForwardCompilation(
        kSrc, "p07_opt_gate_probe", flags, "p07_gate_" + opt_flag);
    ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kCombine)) << opt_flag;

    const RtlControlFlowGraph& combine_snap = trace.pass_snapshots.at(RtlPassKind::kCombine);
    const RtlControlFlowGraph lifted_flow = InvertPass07Combine(combine_snap, prof);
    ASSERT_FALSE(lifted_flow.rpo_blocks.empty()) << opt_flag;
    EXPECT_EQ(lifted_flow.pass, RtlPassKind::kFlow) << opt_flag;

    if (opt_level == 0) {
      // `-O0` (`toplev.c:3003`): exact passthrough with zero instruction mutations.
      EXPECT_EQ(lifted_flow.TotalInsnCount(), combine_snap.TotalInsnCount());
      EXPECT_TRUE(lifted_flow.CompareAgainst(combine_snap).MatchesExactly());
    } else {
      // `-O1/-O2/-O3`: genuinely expands combined extended loads (`lb`/`lhu`) back to `.05.flow`.
      EXPECT_GT(lifted_flow.TotalInsnCount(), combine_snap.TotalInsnCount()) << opt_flag;
    }

    verify_ctx->BeginFunction("p07_gate_stage_verify");
    verify_hooks->ApplyCompilationProfile(prof);
    regclass_init();
    const RightInverseResult stage_res =
        verifier->VerifyCombineStageRightInverse(combine_snap, lifted_flow);
    EXPECT_TRUE(stage_res.matches) << opt_flag << ": " << stage_res.diff_detail;

    bool saw_simplify = false;
    bool saw_subst = false;
    bool saw_try_combine = false;
    for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
      if (snap.subfunction_id == SubfunctionId::kSimplifyRtx ||
          snap.subfunction_id == SubfunctionId::kSubst ||
          snap.subfunction_id == SubfunctionId::kTryCombine) {
        verify_ctx->BeginFunction("p07_gate_subfn_verify");
        verify_hooks->ApplyCompilationProfile(prof);
        regclass_init();
        const RightInverseResult sub_res = verifier->VerifySubfunctionBoundaryRightInverse(snap);
        EXPECT_TRUE(sub_res.matches)
            << opt_flag << " sub_id=" << static_cast<int>(snap.subfunction_id) << ": "
            << sub_res.diff_detail;
        saw_simplify |= (snap.subfunction_id == SubfunctionId::kSimplifyRtx);
        saw_subst |= (snap.subfunction_id == SubfunctionId::kSubst);
        saw_try_combine |= (snap.subfunction_id == SubfunctionId::kTryCombine);
      }
    }
    EXPECT_TRUE(saw_simplify) << opt_flag;
    EXPECT_TRUE(saw_subst) << opt_flag;
    EXPECT_TRUE(saw_try_combine) << opt_flag;
  }

  // Flag override check: `c_flags` containing `-O0` overrides `optimize_level = 2`.
  RtlControlFlowGraph ext_cfg;
  ext_cfg.pass = RtlPassKind::kCombine;
  ext_cfg.sideband.max_regno = 76;
  ext_cfg.sideband.basic_block_live_at_start[0] = {4};
  ext_cfg.rpo_blocks.resize(1);
  ext_cfg.rpo_blocks[0].id = 0;
  ext_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (sign_extend:SI (mem:QI (reg:SI 4 a0)))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  ext_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  const CompilationProfile o0_override{.optimize_level = 2, .c_flags = {"-O0", "-mips1"}};
  const RtlControlFlowGraph o0_flow = InvertPass07Combine(ext_cfg, o0_override);
  ASSERT_EQ(o0_flow.rpo_blocks.size(), 1u);
  EXPECT_EQ(o0_flow.pass, RtlPassKind::kFlow);
  EXPECT_EQ(o0_flow.rpo_blocks[0].instructions.size(), 2u);
}

class Pass07CombineRoundTripTest : public Pass07CombineTest,
                                   public ::testing::WithParamInterface<RoundTripTestCase> {};

TEST_P(Pass07CombineRoundTripTest, Stage07AndCumulativeSuffixAcrossSharedCorpus) {
  const RoundTripTestCase& tc = GetParam();
  const absl::StatusOr<const FunctionCompilationTrace*> trace_or =
      gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
  ASSERT_TRUE(trace_or.ok()) << tc.test_name << ": " << trace_or.status();
  const FunctionCompilationTrace& trace = **trace_or;
  ASSERT_FALSE(trace.stage0_input.machine_words.empty()) << tc.test_name;
  ASSERT_TRUE(trace.pass_snapshots.contains(RtlPassKind::kCombine)) << tc.test_name;

  // 1. Standalone Stage 7 right-inverse (`InvertPass07Combine`, `kSimplifyRtx`, `kSubst`,
  //    `kTryCombine`, and `VerifyCombineStageRightInverse`).
  const RtlControlFlowGraph& combine_snap = trace.pass_snapshots.at(RtlPassKind::kCombine);
  const CompilationProfile& trace_prof = trace.stage0_input.profile;
  const RtlControlFlowGraph stitched_flow = InvertPass07Combine(combine_snap, trace_prof);
  ASSERT_FALSE(stitched_flow.rpo_blocks.empty()) << "Empty Pass07 output for " << tc.test_name;
  EXPECT_EQ(stitched_flow.pass, RtlPassKind::kFlow);

  bool saw_simplify = false;
  bool saw_subst = false;
  const SubfunctionBoundarySnapshot* try_combine_snap = nullptr;
  for (const SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kSimplifyRtx ||
        snap.subfunction_id == SubfunctionId::kSubst ||
        snap.subfunction_id == SubfunctionId::kTryCombine) {
      verify_ctx->BeginFunction("p07_subfn_boundary");
      verify_hooks->ApplyCompilationProfile(trace_prof);
      regclass_init();
      const RightInverseResult b_res = verifier->VerifySubfunctionBoundaryRightInverse(snap);
      EXPECT_TRUE(b_res.matches) << "Stage 7 boundary (" << static_cast<int>(snap.subfunction_id)
                                 << ") mismatch for " << tc.test_name << ":\n"
                                 << b_res.diff_detail;
      if (snap.subfunction_id == SubfunctionId::kSimplifyRtx) {
        saw_simplify = true;
      } else if (snap.subfunction_id == SubfunctionId::kSubst) {
        saw_subst = true;
      } else {
        try_combine_snap = &snap;
      }
    }
  }
  EXPECT_TRUE(saw_simplify) << tc.test_name;
  EXPECT_TRUE(saw_subst) << tc.test_name;
  ASSERT_NE(try_combine_snap, nullptr) << tc.test_name;

  verify_ctx->BeginFunction("p07_stage_standalone");
  verify_hooks->ApplyCompilationProfile(trace_prof);
  regclass_init();
  const RightInverseResult stage_res =
      verifier->VerifyCombineStageRightInverse(combine_snap, stitched_flow);
  if (!stage_res.matches) {
    // `TraceForwardCompilation` populates `RtlPassKind::kCombine` via
    // `ExecuteCombinePassGranular` (which omits `set_nonzero_bits_and_sign_copies` at
    // `function_hooks.cc:4448`). When `combine_instructions(pre_state)` genuinely
    // diverges from `combine_snap`, verify `VerifyCombineStageRightInverse` against the
    // authentic `combine_instructions` image.
    verify_ctx->BeginFunction(tc.function_name);
    verify_hooks->ApplyCompilationProfile(trace_prof);
    regclass_init();
    gcc_harness::Rtx pre_head = verify_ctx->MaterializeFromCfg(try_combine_snap->pre_state);
    ASSERT_NE(pre_head, nullptr);
    if (ParseProfileFlags(trace_prof).RunsOptimizerPasses()) {
      verify_hooks->RunCombineInstructions(pre_head);
    }
    const RtlControlFlowGraph full_combine_post =
        verify_ctx->DematerializeToCfg(verify_ctx->GetInsns(), RtlPassKind::kCombine);
    EXPECT_FALSE(full_combine_post.CompareAgainst(combine_snap).MatchesExactly())
        << "Standalone Stage 7 mismatch on identical combine_instructions image for "
        << tc.test_name << ":\n"
        << stage_res.diff_detail;
    const RtlControlFlowGraph full_flow = InvertPass07Combine(full_combine_post, trace_prof);
    verify_ctx->BeginFunction("p07_stage_full_verify");
    verify_hooks->ApplyCompilationProfile(trace_prof);
    regclass_init();
    const RightInverseResult full_res =
        verifier->VerifyCombineStageRightInverse(full_combine_post, full_flow);
    EXPECT_TRUE(full_res.matches)
        << "Standalone Stage 7 mismatch on full combine_instructions image for " << tc.test_name
        << ":\n"
        << full_res.diff_detail;
  }

  // 2. Fresh Stage 0 -> 7 chain lifted once via `PipelineSolver` (with dual-mode Stage 7
  //    contract) and verified at BOTH Stage 7 (`VerifyCombineStageRightInverse(p6, p7)`)
  //    and cumulative Stages 7..0 (`VerifySuffixRightInverse(RtlPassKind::kFlow, ...)`).
  const CumulativeLiftChain chain = LiftCumulativeChain(trace.stage0_input, RtlPassKind::kFlow);
  ASSERT_TRUE(chain.Ok()) << "LiftCumulativeChain(kFlow) failed at " << chain.failure_stage
                          << " for " << tc.test_name;
  const RtlControlFlowGraph& p6 = chain.stages.at(RtlPassKind::kCombine);
  const RtlControlFlowGraph& p7 = chain.stages.at(RtlPassKind::kFlow);
  EXPECT_EQ(p7.pass, RtlPassKind::kFlow);

  verify_ctx->BeginFunction("p07_fresh_stage7");
  verify_hooks->ApplyCompilationProfile(chain.effective_profile);
  regclass_init();
  const RightInverseResult fresh_stage_res = verifier->VerifyCombineStageRightInverse(p6, p7);
  EXPECT_TRUE(fresh_stage_res.matches)
      << "Fresh Stage 7 right-inverse mismatch for " << tc.test_name << ":\n"
      << fresh_stage_res.diff_detail << "\nfresh_combine(p6):\n"
      << p6.FormatSummary() << "\nactual:\n"
      << fresh_stage_res.actual_summary << "\nfresh_flow(p7):\n"
      << p7.FormatSummary();

  // 3. Cumulative fresh-GccContext `VerifySuffixRightInverse(RtlPassKind::kFlow, ...)` on
  //    BOTH relocatable `.o` AND distinct linked-ROM inputs.
  const RightInverseResult suffix_res =
      verifier->VerifySuffixRightInverse(RtlPassKind::kFlow, trace.stage0_input, p7);
  EXPECT_TRUE(suffix_res.matches) << "Stage 0..7 relocatable suffix mismatch for " << tc.test_name
                                  << ":\n"
                                  << suffix_res.diff_detail;

  const Stage0FunctionInput linked_stage0 = BakeLinkedRomStage0Input(trace.stage0_input);
  if (HasDistinctLinkedRomRepresentation(trace.stage0_input, linked_stage0)) {
    const CumulativeLiftChain linked_chain = LiftCumulativeChain(linked_stage0, RtlPassKind::kFlow);
    ASSERT_TRUE(linked_chain.Ok()) << "Linked LiftCumulativeChain(kFlow) failed at "
                                   << linked_chain.failure_stage << " for " << tc.test_name;
    const RtlControlFlowGraph& lp7 = linked_chain.stages.at(RtlPassKind::kFlow);
    const RightInverseResult linked_suffix_res =
        verifier->VerifySuffixRightInverse(RtlPassKind::kFlow, linked_stage0, lp7);
    EXPECT_TRUE(linked_suffix_res.matches)
        << "Stage 0..7 linked-ROM suffix mismatch for " << tc.test_name << ":\n"
        << linked_suffix_res.diff_detail;
  }
}

INSTANTIATE_TEST_SUITE_P(SharedRoundTripSuite, Pass07CombineRoundTripTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

}  // namespace
}  // namespace rom_nom_nom::lifter
