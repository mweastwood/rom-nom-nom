#include "lifter/invert_schedule_block.h"

#include <cstddef>
#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "core/compiler_flags.h"
#include "core/round_trip_test_cases.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/right_inverse_verifier.h"
#include "gcc_harness/shared_corpus_trace_loader.h"
#include "gcc_harness/subfunction_inverse_provider.h"
#include "gtest/gtest.h"
#include "lifter/invert_update_flow_info.h"
#include "lifter/pipeline_search.h"
#include "lifter/reconstruct_hard_reg_liveness.h"
#include "lifter/stages_0_6_pipeline.h"

namespace rom_nom_nom::lifter {
namespace {

class ProductionScheduleBlockProvider final : public gcc_harness::SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertScheduleBlock(
      const RtlControlFlowGraph& scheduled_cfg_x) const override {
    return lifter::InvertScheduleBlock(scheduled_cfg_x);
  }

  RtlControlFlowGraph InvertScheduleBlock(const RtlControlFlowGraph& scheduled_cfg_x,
                                          const CompilationProfile& profile) const override {
    return lifter::InvertScheduleBlock(scheduled_cfg_x, profile);
  }

  RtlControlFlowGraph InvertSched2PostReload(const RtlControlFlowGraph& scheduled_cfg_x,
                                             const CompilationProfile& profile,
                                             bool sched2_enabled) const override {
    RtlControlFlowGraph cfg =
        sched2_enabled ? lifter::InvertScheduleBlock(scheduled_cfg_x, profile) : scheduled_cfg_x;
    return InvertThreadPrologueAndEpilogueInsns(cfg, profile);
  }
};

class InvertScheduleBlockTest : public ::testing::Test {
 protected:
  static RtlControlFlowGraph SolveStage3ThroughSched1(const RtlControlFlowGraph& sched2_cfg,
                                                      const CompilationProfile& profile,
                                                      PipelineSearchResult* out_result = nullptr,
                                                      bool verify_alloc_replay = true,
                                                      bool verify_sched2_replay = true) {
    const PipelineSearchResult solved =
        MakeStages0To6PipelineSolver(profile, RtlPassKind::kCombine,
                                     {.verify_sched2_replay = verify_sched2_replay,
                                      .verify_alloc_replay = verify_alloc_replay,
                                      .start_pass = RtlPassKind::kSched2})
            .SolveFromCfg(sched2_cfg);
    if (out_result != nullptr) {
      *out_result = solved;
    }
    if (const auto it = solved.stage_cfgs.find(PipelineStage::kStage3Sched2PostReload);
        it != solved.stage_cfgs.end()) {
      return it->second;
    }
    return {};
  }

  gcc_harness::GccContext ctx_;
  gcc_harness::FunctionHooks hooks_{&ctx_};
  ProductionScheduleBlockProvider provider_;
  gcc_harness::RightInverseVerifier verifier_{&ctx_, &hooks_, &provider_};
};

TEST_F(InvertScheduleBlockTest, Sched2LoadLatencySlotUnscheduling) {
  RtlControlFlowGraph sched2_cfg;
  sched2_cfg.pass = RtlPassKind::kSched2;
  sched2_cfg.rpo_blocks.resize(1);
  sched2_cfg.rpo_blocks[0].id = 0;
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

  // Under `-O2 -fno-schedule-insns` (`!RunsSched1()`), `InvertScheduleBlock` unschedules
  // the load latency slot (`alu` before `load`). Under `-O2` (`RunsSched1()`), Stage 3
  // selects the unique `sched1`-achievable preimage (`load` before `alu`), since `sched1`
  // always hoists `ready=3` loads ahead of `ready=1` ALU ops feeding the same add.
  const CompilationProfile no_s1_profile{.optimize_level = 2,
                                         .c_flags = {"-O2", "-fno-schedule-insns"}};
  const RtlControlFlowGraph lifted_no_s1 = InvertScheduleBlock(sched2_cfg, no_s1_profile);
  ASSERT_EQ(lifted_no_s1.BlockCount(), 1u);
  EXPECT_EQ(lifted_no_s1.pass, RtlPassKind::kGreg);
  ASSERT_EQ(lifted_no_s1.rpo_blocks[0].instructions.size(), 4u);
  EXPECT_EQ(lifted_no_s1.rpo_blocks[0].instructions[0],
            "(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 2))) "
            "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  EXPECT_EQ(lifted_no_s1.rpo_blocks[0].instructions[1],
            "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0))) "
            "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");

  const RtlControlFlowGraph lifted = InvertScheduleBlock(sched2_cfg);
  ASSERT_EQ(lifted.BlockCount(), 1u);
  EXPECT_EQ(lifted.pass, RtlPassKind::kGreg);
  ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 4u);
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[0],
            "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0))) "
            "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[1],
            "(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 2))) "
            "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");

  const gcc_harness::RightInverseResult sb_res =
      verifier_.VerifyScheduleBlockRightInverse(sched2_cfg);
  EXPECT_TRUE(sb_res.matches) << sb_res.diff_detail;

  const gcc_harness::RightInverseResult stage_res =
      verifier_.VerifySched2StageRightInverse(sched2_cfg);
  EXPECT_TRUE(stage_res.matches) << stage_res.diff_detail;
}

TEST_F(InvertScheduleBlockTest, Sched1PreAllocPseudoRegLoadLatencyUnscheduling) {
  RtlControlFlowGraph sched1_cfg;
  sched1_cfg.pass = RtlPassKind::kSched;
  sched1_cfg.rpo_blocks.resize(1);
  sched1_cfg.rpo_blocks[0].id = 0;
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 72) (mem:SI (reg:SI 4 a0))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 73) (ashift:SI (reg:SI 5 a1) (const_int 3))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (minus:SI (reg:SI 72) (reg:SI 73))) "
      "(expr_list:REG_DEAD (reg:SI 72) (expr_list:REG_DEAD (reg:SI 73) (nil)))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  const RtlControlFlowGraph lifted = InvertScheduleBlock(sched1_cfg);
  ASSERT_EQ(lifted.BlockCount(), 1u);
  EXPECT_EQ(lifted.pass, RtlPassKind::kCombine);
  ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 4u);
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[0],
            "(set (reg:SI 73) (ashift:SI (reg:SI 5 a1) (const_int 3))) "
            "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[1],
            "(set (reg:SI 72) (mem:SI (reg:SI 4 a0))) "
            "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");

  const gcc_harness::RightInverseResult sb_res =
      verifier_.VerifyScheduleBlockRightInverse(sched1_cfg);
  EXPECT_TRUE(sb_res.matches) << sb_res.diff_detail;

  const gcc_harness::RightInverseResult stage_res =
      verifier_.VerifySched1StageRightInverse(sched1_cfg);
  EXPECT_TRUE(stage_res.matches) << stage_res.diff_detail;
}

TEST_F(InvertScheduleBlockTest, TwoStepConsumerChainLoadLatencyUnscheduling) {
  RtlControlFlowGraph sched2_cfg;
  sched2_cfg.pass = RtlPassKind::kSched2;
  sched2_cfg.rpo_blocks.resize(1);
  sched2_cfg.rpo_blocks[0].id = 0;
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 7))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
      "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  const CompilationProfile no_s1_profile{.optimize_level = 2,
                                         .c_flags = {"-O2", "-fno-schedule-insns"}};
  const RtlControlFlowGraph lifted_no_s1 = InvertScheduleBlock(sched2_cfg, no_s1_profile);
  ASSERT_EQ(lifted_no_s1.BlockCount(), 1u);
  ASSERT_EQ(lifted_no_s1.rpo_blocks[0].instructions.size(), 5u);
  EXPECT_EQ(lifted_no_s1.rpo_blocks[0].instructions[0],
            "(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 7))) "
            "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  EXPECT_EQ(lifted_no_s1.rpo_blocks[0].instructions[1],
            "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0))) "
            "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");

  const RtlControlFlowGraph lifted = InvertScheduleBlock(sched2_cfg);
  ASSERT_EQ(lifted.BlockCount(), 1u);
  ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 5u);
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[0],
            "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0))) "
            "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");

  const gcc_harness::RightInverseResult sb_res =
      verifier_.VerifyScheduleBlockRightInverse(sched2_cfg);
  EXPECT_TRUE(sb_res.matches) << sb_res.diff_detail;

  const gcc_harness::RightInverseResult stage_res =
      verifier_.VerifySched2StageRightInverse(sched2_cfg);
  EXPECT_TRUE(stage_res.matches) << stage_res.diff_detail;
}

TEST_F(InvertScheduleBlockTest, HoistedFpProducersAndCallArgsBeforeStoreClusterUnschedule) {
  hooks_.ApplyCompilationProfile(
      {.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}});
  RtlControlFlowGraph sched1_cfg;
  sched1_cfg.pass = RtlPassKind::kSched;
  sched1_cfg.rpo_blocks.resize(1);
  sched1_cfg.rpo_blocks[0].id = 0;
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 75) (plus:SF (reg/v:SF 73) (reg/v:SF 74)))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 76) (minus:SF (reg/v:SF 73) (reg/v:SF 74)))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem/s:SF (plus:SI (reg:SI 30 $fp) (const_int 16))) (reg/v:SF 73)) "
      "(expr_list:REG_DEAD (reg/v:SF 73) (nil))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem/s:SF (plus:SI (reg:SI 30 $fp) (const_int 20))) (reg/v:SF 74)) "
      "(expr_list:REG_DEAD (reg/v:SF 74) (nil))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem/s:SF (plus:SI (reg:SI 30 $fp) (const_int 24))) (reg:SF 75)) "
      "(expr_list:REG_DEAD (reg:SF 75) (nil))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem/s:SF (plus:SI (reg:SI 30 $fp) (const_int 28))) (reg:SF 76)) "
      "(expr_list:REG_DEAD (reg:SF 76) (nil))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"sink\"))) (const_int 16))) "
      "(clobber (reg:SI 31 ra)) ] )");
  sched1_cfg.rpo_blocks[0].rtl_insns.back().has_explicit_call_fusage = true;
  sched1_cfg.rpo_blocks[0].rtl_insns.back().call_fusage = {
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
  };

  const CompilationProfile r4000_profile{.optimize_level = 2,
                                         .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const RtlControlFlowGraph unscheduled = InvertScheduleBlock(sched1_cfg, r4000_profile);
  ASSERT_EQ(unscheduled.BlockCount(), 1u);
  ASSERT_EQ(unscheduled.rpo_blocks[0].instructions.size(), 7u);
  EXPECT_EQ(unscheduled.rpo_blocks[0].instructions[0],
            "(set (mem/s:SF (plus:SI (reg:SI 30 $fp) (const_int 16))) (reg/v:SF 73)) "
            "(expr_list:REG_DEAD (reg/v:SF 73) (nil))");
  EXPECT_EQ(unscheduled.rpo_blocks[0].instructions[1],
            "(set (mem/s:SF (plus:SI (reg:SI 30 $fp) (const_int 20))) (reg/v:SF 74)) "
            "(expr_list:REG_DEAD (reg/v:SF 74) (nil))");
  EXPECT_EQ(unscheduled.rpo_blocks[0].instructions[2],
            "(set (reg:SF 75) (plus:SF (reg/v:SF 73) (reg/v:SF 74)))");
  EXPECT_EQ(unscheduled.rpo_blocks[0].instructions[3],
            "(set (mem/s:SF (plus:SI (reg:SI 30 $fp) (const_int 24))) (reg:SF 75)) "
            "(expr_list:REG_DEAD (reg:SF 75) (nil))");
  EXPECT_EQ(unscheduled.rpo_blocks[0].instructions[4],
            "(set (reg:SF 76) (minus:SF (reg/v:SF 73) (reg/v:SF 74)))");
  EXPECT_EQ(unscheduled.rpo_blocks[0].instructions[5],
            "(set (mem/s:SF (plus:SI (reg:SI 30 $fp) (const_int 28))) (reg:SF 76)) "
            "(expr_list:REG_DEAD (reg:SF 76) (nil))");

  hooks_.ApplyCompilationProfile(r4000_profile);
  const gcc_harness::RightInverseResult sb_res =
      verifier_.VerifyScheduleBlockRightInverse(sched1_cfg);
  EXPECT_TRUE(sb_res.matches) << sb_res.diff_detail;

  const gcc_harness::RightInverseResult stage_res =
      verifier_.VerifySched1StageRightInverse(sched1_cfg);
  EXPECT_TRUE(stage_res.matches) << stage_res.diff_detail;
}

TEST_F(InvertScheduleBlockTest, InterleavedMips1FpProducersAndCallArgsAcrossStoresUnschedule) {
  const CompilationProfile mips1_profile{.optimize_level = 2,
                                         .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  hooks_.ApplyCompilationProfile(mips1_profile);
  RtlControlFlowGraph sched1_cfg;
  sched1_cfg.pass = RtlPassKind::kSched;
  sched1_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 30, 73, 74};
  sched1_cfg.rpo_blocks.resize(1);
  sched1_cfg.rpo_blocks[0].id = 0;
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 4 a0) (plus:SI (reg:SI 30 $fp) (const_int 16)))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 5 a1) (const_int 1)) (expr_list:REG_EQUAL (const_int 1) (nil))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(parallel[ (call (mem:SI (symbol_ref:SI (\"init_vec4\"))) (const_int 16)) "
      "(clobber (reg:SI 31 ra)) ] )");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 4 a0) (plus:SI (reg:SI 30 $fp) (const_int 32)))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 5 a1) (const_int 2)) (expr_list:REG_EQUAL (const_int 2) (nil))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem/s:SF (plus:SI (reg:SI 30 $fp) (const_int 16))) (reg/v:SF 73))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 75) (plus:SF (reg/v:SF 73) (reg/v:SF 74)))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem/s:SF (plus:SI (reg:SI 30 $fp) (const_int 20))) (reg/v:SF 74))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 76) (minus:SF (reg/v:SF 73) (reg/v:SF 74)))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem/s:SF (plus:SI (reg:SI 30 $fp) (const_int 24))) (reg:SF 75)) "
      "(expr_list:REG_DEAD (reg:SF 75) (nil))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem/s:SF (plus:SI (reg:SI 30 $fp) (const_int 28))) (reg:SF 76)) "
      "(expr_list:REG_DEAD (reg:SF 76) (nil))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(parallel[ (call (mem:SI (symbol_ref:SI (\"init_vec4\"))) (const_int 16)) "
      "(clobber (reg:SI 31 ra)) ] )");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 78) (mem/s:SF (plus:SI (reg:SI 30 $fp) (const_int 16))))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 79) (mem/s:SF (plus:SI (reg:SI 30 $fp) (const_int 20))))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 80) (plus:SF (reg:SF 78) (reg:SF 79))) "
      "(expr_list:REG_DEAD (reg:SF 78) (expr_list:REG_DEAD (reg:SF 79) (nil)))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 80) (reg/v:SF 73))) "
      "(expr_list:REG_DEAD (reg:SF 80) (expr_list:REG_DEAD (reg/v:SF 73) (nil)))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(use (reg/i:SF 32 $f0)) (expr_list:REG_DEAD (reg/i:SF 32 $f0) (nil))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(use (reg/v:SF 74)) (expr_list:REG_DEAD (reg/v:SF 74) (nil))");
  sched1_cfg.rpo_blocks[0].rtl_insns[2].has_explicit_call_fusage = true;
  sched1_cfg.rpo_blocks[0].rtl_insns[2].call_fusage = {
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 5)),
  };
  sched1_cfg.rpo_blocks[0].rtl_insns[11].has_explicit_call_fusage = true;
  sched1_cfg.rpo_blocks[0].rtl_insns[11].call_fusage = {
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 5)),
  };

  const RtlControlFlowGraph unscheduled = InvertScheduleBlock(sched1_cfg, mips1_profile);
  ASSERT_EQ(unscheduled.BlockCount(), 1u);
  ASSERT_EQ(unscheduled.rpo_blocks[0].instructions.size(), 18u);
  EXPECT_EQ(unscheduled.rpo_blocks[0].instructions[3],
            "(set (mem/s:SF (plus:SI (reg:SI 30 $fp) (const_int 16))) (reg/v:SF 73))");
  EXPECT_EQ(unscheduled.rpo_blocks[0].instructions[4],
            "(set (mem/s:SF (plus:SI (reg:SI 30 $fp) (const_int 20))) (reg/v:SF 74))");
  EXPECT_EQ(unscheduled.rpo_blocks[0].instructions[5],
            "(set (reg:SF 75) (plus:SF (reg/v:SF 73) (reg/v:SF 74)))");
  EXPECT_EQ(unscheduled.rpo_blocks[0].instructions[7],
            "(set (reg:SF 76) (minus:SF (reg/v:SF 73) (reg/v:SF 74)))");
  EXPECT_EQ(unscheduled.rpo_blocks[0].instructions[9],
            "(set (reg:SI 4 a0) (plus:SI (reg:SI 30 $fp) (const_int 32)))");

  const gcc_harness::RightInverseResult sb_res =
      verifier_.VerifyScheduleBlockRightInverse(sched1_cfg);
  EXPECT_TRUE(sb_res.matches) << sb_res.diff_detail;
}

TEST_F(InvertScheduleBlockTest, PostReloadPrologueFpSetupInterleavedWithBodyLoadUnschedules) {
  // In `sched2`, `schedule_block(0)` can hoist a body load ahead of the
  // prologue's `(set (reg:SI 30 $fp) (reg:SI 29 sp))` instruction so that the
  // `$fp` setup fills the load delay slot.
  RtlControlFlowGraph sched2_cfg;
  sched2_cfg.pass = RtlPassKind::kSched2;
  sched2_cfg.sideband.outgoing_args_size = 16;
  sched2_cfg.sideband.basic_block_live_at_start[0] = {4, 29, 30, 31};
  sched2_cfg.rpo_blocks.resize(1);
  sched2_cfg.rpo_blocks[0].id = 0;
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 40)))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 31 ra))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 30 $fp))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 16 s0))");
  // Hoisted body load before `(set (reg:SI 30 $fp) (reg:SI 29 sp))`:
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 30 $fp) (reg:SI 29 sp))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 30 $fp)))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  const RtlControlFlowGraph unscheduled = InvertScheduleBlock(sched2_cfg);
  ASSERT_EQ(unscheduled.BlockCount(), 1u);
  EXPECT_EQ(unscheduled.pass, RtlPassKind::kGreg);
  ASSERT_EQ(unscheduled.rpo_blocks[0].instructions.size(), 8u);
  // `(set (reg:SI 30 $fp) (reg:SI 29 sp))` is restored back into the prologue
  // prefix at index 4, before the body load at index 5.
  EXPECT_EQ(unscheduled.rpo_blocks[0].instructions[4], "(set (reg:SI 30 $fp) (reg:SI 29 sp))");
  EXPECT_EQ(unscheduled.rpo_blocks[0].instructions[5],
            "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0))) "
            "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");

  const RtlControlFlowGraph unthreaded = InvertThreadPrologueAndEpilogueInsns(unscheduled);
  ASSERT_EQ(unthreaded.BlockCount(), 1u);
  EXPECT_TRUE(unthreaded.sideband.frame_pointer_needed);
  EXPECT_FALSE(unthreaded.sideband.is_leaf_function);
  EXPECT_EQ(unthreaded.sideband.frame_size_bytes, 8);
  const std::vector<int> expected_gprs = {16, 30, 31};
  EXPECT_EQ(unthreaded.sideband.saved_gpr_regnos, expected_gprs);
  ASSERT_EQ(unthreaded.rpo_blocks[0].instructions.size(), 3u);
  EXPECT_EQ(unthreaded.rpo_blocks[0].instructions[0],
            "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0))) "
            "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");

  const gcc_harness::RightInverseResult stage_res =
      verifier_.VerifySched2StageRightInverse(sched2_cfg);
  EXPECT_TRUE(stage_res.matches) << stage_res.diff_detail;

  class PrologueAndSched2Provider final : public gcc_harness::SubfunctionInverseProvider {
   public:
    RtlControlFlowGraph InvertScheduleBlock(
        const RtlControlFlowGraph& scheduled_cfg_x) const override {
      return InvertThreadPrologueAndEpilogueInsns(lifter::InvertScheduleBlock(scheduled_cfg_x));
    }
    RtlControlFlowGraph InvertSched2PostReload(const RtlControlFlowGraph& scheduled_cfg_x,
                                               const CompilationProfile& profile,
                                               bool sched2_enabled) const override {
      RtlControlFlowGraph cfg =
          sched2_enabled ? lifter::InvertScheduleBlock(scheduled_cfg_x, profile) : scheduled_cfg_x;
      return InvertThreadPrologueAndEpilogueInsns(cfg, profile);
    }
  };
  PrologueAndSched2Provider prologue_provider;
  gcc_harness::RightInverseVerifier prologue_verifier(&ctx_, &hooks_, &prologue_provider);
  gcc_harness::SubfunctionBoundarySnapshot sched2_snap;
  sched2_snap.subfunction_id = gcc_harness::SubfunctionId::kScheduleBlockSched2;
  sched2_snap.optimize_level = 2;
  sched2_snap.post_state = sched2_cfg;
  const gcc_harness::RightInverseResult boundary_res =
      prologue_verifier.VerifySubfunctionBoundaryRightInverse(sched2_snap);
  EXPECT_TRUE(boundary_res.matches) << boundary_res.diff_detail;
}

TEST_F(InvertScheduleBlockTest, UpdateFlowInfoReMergesSplitLargeIntMoveAndUpdatesSideband) {
  // `0x12345678` == `305419896`, upper 16 bits `0x12340000` == `305397760`,
  // lower 16 bits `0x00005678` == `22136`.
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

  const RtlControlFlowGraph merged = InvertUpdateFlowInfo(split_cfg);
  ASSERT_EQ(merged.BlockCount(), 1u);
  ASSERT_EQ(merged.rpo_blocks[0].instructions.size(), 3u);
  EXPECT_EQ(merged.rpo_blocks[0].instructions[0],
            "(set (reg:SI 72) (const_int 305419896)) "
            "(expr_list:REG_EQUAL (const_int 305419896) (nil))");
  EXPECT_EQ(merged.sideband.reg_n_sets.at(72), 1);

  class UpdateFlowInfoAndSched1Provider final : public gcc_harness::SubfunctionInverseProvider {
   public:
    RtlControlFlowGraph InvertScheduleBlock(
        const RtlControlFlowGraph& scheduled_cfg_x) const override {
      return InvertUpdateFlowInfo(lifter::InvertScheduleBlock(scheduled_cfg_x));
    }
    RtlControlFlowGraph InvertScheduleBlock(const RtlControlFlowGraph& scheduled_cfg_x,
                                            const CompilationProfile& profile) const override {
      return InvertUpdateFlowInfo(lifter::InvertScheduleBlock(scheduled_cfg_x, profile));
    }
  };
  UpdateFlowInfoAndSched1Provider ufi_provider;
  gcc_harness::RightInverseVerifier ufi_verifier(&ctx_, &hooks_, &ufi_provider);
  const gcc_harness::RightInverseResult stage_res =
      ufi_verifier.VerifySched1StageRightInverse(split_cfg);
  EXPECT_TRUE(stage_res.matches) << stage_res.diff_detail;

  gcc_harness::SubfunctionBoundarySnapshot sched1_snap;
  sched1_snap.subfunction_id = gcc_harness::SubfunctionId::kScheduleBlockSched1;
  sched1_snap.optimize_level = 2;
  sched1_snap.post_state = split_cfg;
  const gcc_harness::RightInverseResult boundary_res =
      ufi_verifier.VerifySubfunctionBoundaryRightInverse(sched1_snap);
  EXPECT_TRUE(boundary_res.matches) << boundary_res.diff_detail;
}

TEST_F(InvertScheduleBlockTest, UpdateFlowInfoHandlesNonAdjacentSubregAndInterferingPairs) {
  // 1. Non-adjacent `lui` / `ori` split pair separated by an independent instruction, plus a
  //    `(subreg:SI (reg:DI 74) 1)` split pair (`mips.md:3209` `register_operand`).
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kSched;
  cfg.sideband.reg_n_sets[72] = 2;
  cfg.sideband.reg_n_sets[74] = 2;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (const_int 305397760))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 5)))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 72) (ior:SI (reg:SI 72) (const_int 22136))) "
      "(expr_list:REG_EQUAL (const_int 305419896) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (subreg:SI (reg:DI 74) 1) (const_int 305397760))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (subreg:SI (reg:DI 74) 1) (ior:SI (subreg:SI (reg:DI 74) 1) (const_int 22136)))");

  const RtlControlFlowGraph merged = InvertUpdateFlowInfo(cfg);
  ASSERT_EQ(merged.BlockCount(), 1u);
  ASSERT_EQ(merged.rpo_blocks[0].instructions.size(), 3u);
  EXPECT_EQ(merged.rpo_blocks[0].instructions[0],
            "(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 5)))");
  EXPECT_EQ(merged.rpo_blocks[0].instructions[1],
            "(set (reg:SI 72) (const_int 305419896)) "
            "(expr_list:REG_EQUAL (const_int 305419896) (nil))");
  EXPECT_EQ(merged.rpo_blocks[0].instructions[2],
            "(set (subreg:SI (reg:DI 74) 1) (const_int 305419896))");
  EXPECT_EQ(merged.sideband.reg_n_sets.at(72), 1);
  EXPECT_EQ(merged.sideband.reg_n_sets.at(74), 1);

  // 2. Intervening read of the target register must block merging.
  RtlControlFlowGraph blocked_cfg;
  blocked_cfg.pass = RtlPassKind::kSched;
  blocked_cfg.sideband.reg_n_sets[72] = 2;
  blocked_cfg.rpo_blocks.resize(1);
  blocked_cfg.rpo_blocks[0].id = 0;
  blocked_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (const_int 305397760))");
  blocked_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (reg:SI 72))");
  blocked_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 72) (ior:SI (reg:SI 72) (const_int 22136)))");
  const RtlControlFlowGraph not_merged = InvertUpdateFlowInfo(blocked_cfg);
  ASSERT_EQ(not_merged.rpo_blocks[0].instructions.size(), 3u);
  EXPECT_EQ(not_merged.sideband.reg_n_sets.at(72), 2);

  // 2b. Mid-block `NOTE_INSN_LOOP_BEG` or `unspec_volatile` barrier also blocks non-adjacent merge.
  RtlControlFlowGraph loop_barrier_cfg;
  loop_barrier_cfg.pass = RtlPassKind::kSched;
  loop_barrier_cfg.sideband.reg_n_sets[72] = 2;
  loop_barrier_cfg.rpo_blocks.resize(1);
  loop_barrier_cfg.rpo_blocks[0].id = 0;
  loop_barrier_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (const_int 305397760))");
  loop_barrier_cfg.rpo_blocks[0].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
  loop_barrier_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 72) (ior:SI (reg:SI 72) (const_int 22136)))");
  const RtlControlFlowGraph not_merged_barrier = InvertUpdateFlowInfo(loop_barrier_cfg);
  ASSERT_EQ(not_merged_barrier.rpo_blocks[0].instructions.size(), 3u);
  EXPECT_EQ(not_merged_barrier.sideband.reg_n_sets.at(72), 2);

  // 3. Hardened validation rejects negative regnos and out-of-bounds sideband entries.
  RtlControlFlowGraph bad_sideband = cfg;
  bad_sideband.sideband.basic_block_live_at_start[5] = {4};
  EXPECT_TRUE(InvertScheduleBlock(bad_sideband).rpo_blocks.empty());
  EXPECT_TRUE(InvertUpdateFlowInfo(bad_sideband).rpo_blocks.empty());

  RtlControlFlowGraph neg_reg_sideband = cfg;
  neg_reg_sideband.sideband.reg_n_sets[-1] = 1;
  EXPECT_TRUE(InvertScheduleBlock(neg_reg_sideband).rpo_blocks.empty());
  EXPECT_TRUE(InvertUpdateFlowInfo(neg_reg_sideband).rpo_blocks.empty());

  // 4. `place_at_first_insn` placement (`sched.c:3098, 4825-4854`):
  //    Positive: `place_at_first_insn = true` places the merged `large_int` at
  //    the `lui` slot (index 0, before the intervening `plus`), whereas
  //    `place_at_first_insn = false` places it at the `ori` slot (index 1).
  //    Negative: an intervening read of `r72` still blocks merging in both modes.
  const RtlControlFlowGraph merged_first = InvertUpdateFlowInfo(cfg, /*place_at_first_insn=*/true);
  ASSERT_EQ(merged_first.BlockCount(), 1u);
  ASSERT_EQ(merged_first.rpo_blocks[0].instructions.size(), 3u);
  EXPECT_EQ(merged_first.rpo_blocks[0].instructions[0],
            "(set (reg:SI 72) (const_int 305419896)) "
            "(expr_list:REG_EQUAL (const_int 305419896) (nil))");
  EXPECT_EQ(merged_first.rpo_blocks[0].instructions[1],
            "(set (reg:SI 73) (plus:SI (reg:SI 4 a0) (const_int 5)))");
  EXPECT_EQ(merged_first.sideband.reg_n_sets.at(72), 1);

  const RtlControlFlowGraph blocked_first =
      InvertUpdateFlowInfo(blocked_cfg, /*place_at_first_insn=*/true);
  ASSERT_EQ(blocked_first.rpo_blocks[0].instructions.size(), 3u);
  EXPECT_EQ(blocked_first.sideband.reg_n_sets.at(72), 2);
}

TEST_F(InvertScheduleBlockTest, MultiBlockCfgUnschedulesEachBlockIndependently) {
  RtlControlFlowGraph multi_cfg;
  multi_cfg.pass = RtlPassKind::kSched2;
  multi_cfg.rpo_blocks.resize(4);
  multi_cfg.rpo_blocks[0].id = 0;
  multi_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L0) (pc))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  multi_cfg.rpo_blocks[0].successors = {2, 1};

  multi_cfg.rpo_blocks[1].id = 1;
  multi_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 2 v0) (mem:SI (reg:SI 5 a1))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  multi_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 3 v1) (plus:SI (reg:SI 6 a2) (const_int 4))) "
      "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
  multi_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
      "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
  multi_cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L1))");
  multi_cfg.rpo_blocks[1].successors = {3};

  multi_cfg.rpo_blocks[2].id = 2;
  multi_cfg.rpo_blocks[2].has_label = true;
  multi_cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
  multi_cfg.rpo_blocks[2].successors = {3};

  multi_cfg.rpo_blocks[3].id = 3;
  multi_cfg.rpo_blocks[3].has_label = true;
  multi_cfg.rpo_blocks[3].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
  multi_cfg.rpo_blocks[3].successors = {};

  const CompilationProfile no_s1_profile{.optimize_level = 2,
                                         .c_flags = {"-O2", "-fno-schedule-insns"}};
  const RtlControlFlowGraph lifted_no_s1 = InvertScheduleBlock(multi_cfg, no_s1_profile);
  ASSERT_EQ(lifted_no_s1.BlockCount(), 4u);
  EXPECT_EQ(lifted_no_s1.rpo_blocks[1].instructions[0],
            "(set (reg:SI 3 v1) (plus:SI (reg:SI 6 a2) (const_int 4))) "
            "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
  EXPECT_EQ(lifted_no_s1.rpo_blocks[1].instructions[1],
            "(set (reg:SI 2 v0) (mem:SI (reg:SI 5 a1))) "
            "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");

  const RtlControlFlowGraph lifted = InvertScheduleBlock(multi_cfg);
  ASSERT_EQ(lifted.BlockCount(), 4u);
  EXPECT_EQ(lifted.rpo_blocks[1].instructions[0],
            "(set (reg:SI 2 v0) (mem:SI (reg:SI 5 a1))) "
            "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  EXPECT_EQ(lifted.rpo_blocks[1].instructions[1],
            "(set (reg:SI 3 v1) (plus:SI (reg:SI 6 a2) (const_int 4))) "
            "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");

  const gcc_harness::RightInverseResult stage_res =
      verifier_.VerifySched2StageRightInverse(multi_cfg);
  EXPECT_TRUE(stage_res.matches) << stage_res.diff_detail;
}

TEST_F(InvertScheduleBlockTest, CalleeSavedFpAluSunkAcrossCallUnschedulesBeforeFirstCall) {
  hooks_.ApplyCompilationProfile(
      {.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}});
  RtlControlFlowGraph sched2_cfg;
  sched2_cfg.pass = RtlPassKind::kSched2;
  sched2_cfg.sideband.basic_block_live_at_start[0] = {29, 52, 54, 56, 60};
  sched2_cfg.rpo_blocks.resize(1);
  sched2_cfg.rpo_blocks[0].id = 0;
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 44 $f12) (reg:SF 52 $f20)) "
      "(expr_list:REG_DEAD (reg:SF 52 $f20) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 5 a1) (const_int 0))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"Step\"))) (const_int 16))) "
      "(clobber (reg:SI 31 ra)) ] )");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 52 $f20) (reg:SF 32 $f0)) "
      "(expr_list:REG_DEAD (reg:SF 32 $f0) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 44 $f12) (plus:SF (reg:SF 52 $f20) (reg:SF 56 $f24))) "
      "(expr_list:REG_DEAD (reg:SF 52 $f20) (expr_list:REG_DEAD (reg:SF 56 $f24) (nil)))");
  // Sunk callee-saved `$f28 += $f22` interleaved into second call's arg setup:
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 60 $f28) (plus:SF (reg:SF 60 $f28) (reg:SF 54 $f22))) "
      "(expr_list:REG_DEAD (reg:SF 54 $f22) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 5 a1) (const_int 1))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"Step\"))) (const_int 16))) "
      "(clobber (reg:SI 31 ra)) ] )");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 60 $f28))) "
      "(expr_list:REG_DEAD (reg:SF 60 $f28) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(use (reg/i:SF 32 $f0)) (expr_list:REG_DEAD (reg/i:SF 32 $f0) (nil))");
  sched2_cfg.rpo_blocks[0].rtl_insns[2].has_explicit_call_fusage = true;
  sched2_cfg.rpo_blocks[0].rtl_insns[2].call_fusage = {
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSf, 44)),
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 5)),
  };
  sched2_cfg.rpo_blocks[0].rtl_insns[7].has_explicit_call_fusage = true;
  sched2_cfg.rpo_blocks[0].rtl_insns[7].call_fusage = {
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSf, 44)),
      RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 5)),
  };

  const CompilationProfile no_s1_profile{
      .optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-fno-schedule-insns"}};
  const RtlControlFlowGraph lifted_no_s1 = InvertScheduleBlock(sched2_cfg, no_s1_profile);
  ASSERT_EQ(lifted_no_s1.BlockCount(), 1u);
  ASSERT_EQ(lifted_no_s1.rpo_blocks[0].instructions.size(), 10u);
  EXPECT_EQ(lifted_no_s1.rpo_blocks[0].instructions[2],
            "(set (reg:SF 60 $f28) (plus:SF (reg:SF 60 $f28) (reg:SF 54 $f22))) "
            "(expr_list:REG_DEAD (reg:SF 54 $f22) (nil))");

  const CompilationProfile r4000_profile{.optimize_level = 2,
                                         .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  PipelineSearchResult solved;
  const RtlControlFlowGraph lifted =
      SolveStage3ThroughSched1(sched2_cfg, r4000_profile, &solved, /*verify_alloc_replay=*/false);
  ASSERT_TRUE(solved.ok) << solved.last_conflict.reason;
  ASSERT_EQ(lifted.BlockCount(), 1u);
  ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 10u);
  // Under `-O2 -mips2 -mcpu=r4000`, `$f28 += $f22` (`fadd`, ready 4) is still unscheduled before
  // the first call (at index 1, ahead of `a1 = 0`, for `sched1` achievability).
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[1],
            "(set (reg:SF 60 $f28) (plus:SF (reg:SF 60 $f28) (reg:SF 54 $f22))) "
            "(expr_list:REG_DEAD (reg:SF 54 $f22) (nil))");

  hooks_.ApplyCompilationProfile(r4000_profile);
  const gcc_harness::RightInverseResult sb_res =
      verifier_.VerifyScheduleBlockRightInverse(sched2_cfg);
  EXPECT_TRUE(sb_res.matches) << sb_res.diff_detail;
}

TEST_F(InvertScheduleBlockTest, RejectsEmptyAndMalformedCfgs) {
  // 1. Empty CFG.
  RtlControlFlowGraph empty_cfg;
  EXPECT_TRUE(InvertScheduleBlock(empty_cfg).rpo_blocks.empty());
  EXPECT_TRUE(InvertUpdateFlowInfo(empty_cfg).rpo_blocks.empty());
  EXPECT_TRUE(InvertThreadPrologueAndEpilogueInsns(empty_cfg).rpo_blocks.empty());

  // 2. Unbalanced parentheses in RTL pattern.
  RtlControlFlowGraph unbalanced_cfg;
  unbalanced_cfg.rpo_blocks.resize(1);
  unbalanced_cfg.rpo_blocks[0].id = 0;
  unbalanced_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (const_int 1)");
  EXPECT_TRUE(InvertScheduleBlock(unbalanced_cfg).rpo_blocks.empty());
  EXPECT_TRUE(InvertUpdateFlowInfo(unbalanced_cfg).rpo_blocks.empty());
  EXPECT_TRUE(InvertThreadPrologueAndEpilogueInsns(unbalanced_cfg).rpo_blocks.empty());

  // 3. Unknown RTL opcode.
  RtlControlFlowGraph unknown_op_cfg;
  unknown_op_cfg.rpo_blocks.resize(1);
  unknown_op_cfg.rpo_blocks[0].id = 0;
  unknown_op_cfg.rpo_blocks[0].AddPatternOnly("(bogus_rtl_op (reg:SI 2 v0))");
  EXPECT_TRUE(InvertScheduleBlock(unknown_op_cfg).rpo_blocks.empty());

  // 4. Out-of-bounds successor index.
  RtlControlFlowGraph bad_succ_cfg;
  bad_succ_cfg.rpo_blocks.resize(1);
  bad_succ_cfg.rpo_blocks[0].id = 0;
  bad_succ_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (const_int 1))");
  bad_succ_cfg.rpo_blocks[0].successors = {5};
  EXPECT_TRUE(InvertScheduleBlock(bad_succ_cfg).rpo_blocks.empty());

  // 5. Mismatched block ID.
  RtlControlFlowGraph bad_id_cfg;
  bad_id_cfg.rpo_blocks.resize(1);
  bad_id_cfg.rpo_blocks[0].id = 3;
  bad_id_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (const_int 1))");
  EXPECT_TRUE(InvertScheduleBlock(bad_id_cfg).rpo_blocks.empty());

  // 6. Out-of-bounds `addr_vec_targets` index.
  RtlControlFlowGraph bad_addr_vec_cfg;
  bad_addr_vec_cfg.rpo_blocks.resize(1);
  bad_addr_vec_cfg.rpo_blocks[0].id = 0;
  bad_addr_vec_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (const_int 1))");
  bad_addr_vec_cfg.rpo_blocks[0].addr_vec_targets = {4};
  EXPECT_TRUE(InvertScheduleBlock(bad_addr_vec_cfg).rpo_blocks.empty());
}

TEST_F(InvertScheduleBlockTest, VerifierRejectsCorruptedScheduleBlockProvider) {
  class CorruptedScheduleBlockProvider final : public gcc_harness::SubfunctionInverseProvider {
   public:
    RtlControlFlowGraph InvertScheduleBlock(
        const RtlControlFlowGraph& scheduled_cfg_x) const override {
      RtlControlFlowGraph bad = scheduled_cfg_x;
      if (!bad.rpo_blocks.empty() && bad.rpo_blocks[0].instructions.size() >= 3) {
        // Corrupt the schedule by moving the dependent consumer ahead of its
        // producer load.
        std::swap(bad.rpo_blocks[0].instructions[0], bad.rpo_blocks[0].instructions[2]);
        bad.rpo_blocks[0].SyncRtlInsnsFromInstructions();
      }
      return bad;
    }
    RtlControlFlowGraph InvertScheduleBlock(const RtlControlFlowGraph& scheduled_cfg_x,
                                            const CompilationProfile& /*profile*/) const override {
      return InvertScheduleBlock(scheduled_cfg_x);
    }
  };

  RtlControlFlowGraph sched2_cfg;
  sched2_cfg.pass = RtlPassKind::kSched2;
  sched2_cfg.rpo_blocks.resize(1);
  sched2_cfg.rpo_blocks[0].id = 0;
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

  CorruptedScheduleBlockProvider bad_provider;
  gcc_harness::RightInverseVerifier bad_verifier(&ctx_, &hooks_, &bad_provider);
  const gcc_harness::RightInverseResult bad_res =
      bad_verifier.VerifyScheduleBlockRightInverse(sched2_cfg);
  EXPECT_FALSE(bad_res.matches);
}

TEST_F(InvertScheduleBlockTest, MultiBlockFallthroughPreservesLabelsWithoutLiveAtStartSideband) {
  hooks_.ApplyCompilationProfile({.optimize_level = 2, .c_flags = {}});
  RtlControlFlowGraph sched2_cfg;
  sched2_cfg.pass = RtlPassKind::kSched2;
  ASSERT_TRUE(sched2_cfg.sideband.basic_block_live_at_start.empty());
  sched2_cfg.rpo_blocks.resize(2);
  sched2_cfg.rpo_blocks[0].id = 0;
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 8)))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (const_int 2))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
      "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
  sched2_cfg.rpo_blocks[0].successors = {1};

  sched2_cfg.rpo_blocks[1].id = 1;
  sched2_cfg.rpo_blocks[1].has_label = false;
  sched2_cfg.rpo_blocks[1].predecessors = {0};
  sched2_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
  sched2_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 8)))");
  sched2_cfg.rpo_blocks[1].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  const RtlControlFlowGraph lifted = InvertScheduleBlock(sched2_cfg);
  ASSERT_EQ(lifted.BlockCount(), 2u);
  EXPECT_TRUE(lifted.rpo_blocks[1].has_label);
  EXPECT_TRUE(lifted.sideband.basic_block_live_at_start.empty());

  const gcc_harness::RightInverseResult sb_res =
      verifier_.VerifyScheduleBlockRightInverse(sched2_cfg);
  EXPECT_TRUE(sb_res.matches) << sb_res.diff_detail;

  const gcc_harness::RightInverseResult stage_res =
      verifier_.VerifySched2StageRightInverse(sched2_cfg);
  EXPECT_TRUE(stage_res.matches) << stage_res.diff_detail;

  gcc_harness::SubfunctionBoundarySnapshot sched2_snap;
  sched2_snap.subfunction_id = gcc_harness::SubfunctionId::kScheduleBlockSched2;
  sched2_snap.optimize_level = 2;
  sched2_snap.post_state = sched2_cfg;
  const gcc_harness::RightInverseResult boundary_res =
      verifier_.VerifySubfunctionBoundaryRightInverse(sched2_snap);
  EXPECT_TRUE(boundary_res.matches) << boundary_res.diff_detail;
}

TEST_F(InvertScheduleBlockTest,
       ZeroArgCallWithoutExplicitFusageDoesNotGuessArgRegsAndInlineFusageWorks) {
  hooks_.ApplyCompilationProfile(
      {.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}});

  // 1. Fusage-free 0-argument `CALL_INSN`: `$a0..$a3` must NOT be heuristically guessed as read by
  // the call when `has_explicit_call_fusage == false`.
  RtlControlFlowGraph zero_arg_cfg;
  zero_arg_cfg.pass = RtlPassKind::kSched2;
  zero_arg_cfg.sideband.basic_block_live_at_start[0] = {29, 31, 54, 60};
  zero_arg_cfg.rpo_blocks.resize(1);
  zero_arg_cfg.rpo_blocks[0].id = 0;
  zero_arg_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 16)))");
  zero_arg_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 0))) (reg:SI 31 ra))");
  zero_arg_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:DF 60 $f28))");
  zero_arg_cfg.rpo_blocks[0].AddPatternOnly(
      "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"StepZero\"))) "
      "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
  zero_arg_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 60 $f28) (plus:SF (reg:SF 60 $f28) (reg:SF 54 $f22))) "
      "(expr_list:REG_DEAD (reg:SF 54 $f22) (nil))");
  zero_arg_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 4 a0) (const_int 1)) "
      "(expr_list:REG_UNUSED (reg:SI 4 a0) (nil))");
  zero_arg_cfg.rpo_blocks[0].AddPatternOnly(
      "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"StepZero\"))) "
      "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
  zero_arg_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 60 $f28))) "
      "(expr_list:REG_DEAD (reg:SF 60 $f28) (nil))");
  zero_arg_cfg.rpo_blocks[0].AddPatternOnly(
      "(use (reg/i:SF 32 $f0)) (expr_list:REG_DEAD (reg/i:SF 32 $f0) (nil))");
  ASSERT_FALSE(zero_arg_cfg.rpo_blocks[0].rtl_insns[3].has_explicit_call_fusage);
  ASSERT_FALSE(zero_arg_cfg.rpo_blocks[0].rtl_insns[6].has_explicit_call_fusage);

  const RtlControlFlowGraph lifted_zero_arg = InvertScheduleBlock(zero_arg_cfg);
  ASSERT_EQ(lifted_zero_arg.BlockCount(), 1u);
  ASSERT_EQ(lifted_zero_arg.rpo_blocks[0].instructions.size(), 9u);
  // `$f28 += $f22` stays at index 4 (after the first `StepZero` call) rather than being falsely
  // hoisted across it as if `(set (reg:SI 4 a0) (const_int 1))` were an argument setup.
  EXPECT_EQ(lifted_zero_arg.rpo_blocks[0].instructions[4],
            "(set (reg:SF 60 $f28) (plus:SF (reg:SF 60 $f28) (reg:SF 54 $f22))) "
            "(expr_list:REG_DEAD (reg:SF 54 $f22) (nil))");

  // With explicit empty `call_fusage = {}` (`(nil)`, as dematerialized by `GccContext` for a
  // 0-argument `CALL_INSN`), both `VerifySched2StageRightInverse` and
  // `VerifySubfunctionBoundaryRightInverse` pass `.matches == true`.
  RtlControlFlowGraph explicit_zero_arg_cfg = zero_arg_cfg;
  explicit_zero_arg_cfg.rpo_blocks[0].rtl_insns[3].has_explicit_call_fusage = true;
  explicit_zero_arg_cfg.rpo_blocks[0].rtl_insns[6].has_explicit_call_fusage = true;

  const gcc_harness::RightInverseResult zero_arg_stage_res =
      verifier_.VerifySched2StageRightInverse(explicit_zero_arg_cfg);
  EXPECT_TRUE(zero_arg_stage_res.matches) << zero_arg_stage_res.diff_detail;

  class PrologueAndSched2Provider final : public gcc_harness::SubfunctionInverseProvider {
   public:
    RtlControlFlowGraph InvertScheduleBlock(
        const RtlControlFlowGraph& scheduled_cfg_x) const override {
      return InvertThreadPrologueAndEpilogueInsns(lifter::InvertScheduleBlock(scheduled_cfg_x));
    }
    RtlControlFlowGraph InvertSched2PostReload(const RtlControlFlowGraph& scheduled_cfg_x,
                                               const CompilationProfile& profile,
                                               bool sched2_enabled) const override {
      RtlControlFlowGraph cfg =
          sched2_enabled ? lifter::InvertScheduleBlock(scheduled_cfg_x, profile) : scheduled_cfg_x;
      return InvertThreadPrologueAndEpilogueInsns(cfg, profile);
    }
  };
  PrologueAndSched2Provider prologue_provider;
  gcc_harness::RightInverseVerifier prologue_verifier(&ctx_, &hooks_, &prologue_provider);
  gcc_harness::SubfunctionBoundarySnapshot zero_arg_snap;
  zero_arg_snap.subfunction_id = gcc_harness::SubfunctionId::kScheduleBlockSched2;
  zero_arg_snap.optimize_level = 2;
  zero_arg_snap.c_flags = {"-O2", "-mips2", "-mcpu=r4000"};
  zero_arg_snap.post_state = explicit_zero_arg_cfg;
  const gcc_harness::RightInverseResult zero_arg_boundary_res =
      prologue_verifier.VerifySubfunctionBoundaryRightInverse(zero_arg_snap);
  EXPECT_TRUE(zero_arg_boundary_res.matches) << zero_arg_boundary_res.diff_detail;

  // 2. Inline `call_fusage` S-expression on `instructions` (with empty `rtl_insns`) and multi-word
  // `DImode` span (`(use (reg:DI 4 a0))` covering both `a0` (`4`) and `a1` (`5`)).
  RtlControlFlowGraph inline_fusage_cfg;
  inline_fusage_cfg.pass = RtlPassKind::kSched2;
  inline_fusage_cfg.sideband.basic_block_live_at_start[0] = {4, 29, 52, 54, 56, 60};
  inline_fusage_cfg.rpo_blocks.resize(1);
  inline_fusage_cfg.rpo_blocks[0].id = 0;
  inline_fusage_cfg.rpo_blocks[0].instructions = {
      "(set (reg:SF 44 $f12) (reg:SF 52 $f20)) (expr_list:REG_DEAD (reg:SF 52 $f20) (nil))",
      "(set (reg:SI 5 a1) (const_int 0))",
      "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"StepDi\"))) "
      "(const_int 16))) (clobber (reg:SI 31 ra)) ] ) "
      "(expr_list (use (reg:SF 44 $f12)) (expr_list (use (reg:DI 4 a0)) (nil)))",
      "(set (reg:SF 52 $f20) (reg:SF 32 $f0)) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil))",
      "(set (reg:SF 44 $f12) (plus:SF (reg:SF 52 $f20) (reg:SF 56 $f24))) "
      "(expr_list:REG_DEAD (reg:SF 52 $f20) (expr_list:REG_DEAD (reg:SF 56 $f24) (nil)))",
      "(set (reg:SF 60 $f28) (plus:SF (reg:SF 60 $f28) (reg:SF 54 $f22))) "
      "(expr_list:REG_DEAD (reg:SF 54 $f22) (nil))",
      "(set (reg:SI 5 a1) (const_int 1))",
      "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"StepDi\"))) "
      "(const_int 16))) (clobber (reg:SI 31 ra)) ] ) "
      "(expr_list (use (reg:SF 44 $f12)) (expr_list (use (reg:DI 4 a0)) (nil)))",
      "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 60 $f28))) "
      "(expr_list:REG_DEAD (reg:SF 60 $f28) (nil))",
      "(use (reg/i:SF 32 $f0)) (expr_list:REG_DEAD (reg/i:SF 32 $f0) (nil))",
  };
  ASSERT_TRUE(inline_fusage_cfg.rpo_blocks[0].rtl_insns.empty());

  const CompilationProfile r4000_profile{.optimize_level = 2,
                                         .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const RtlControlFlowGraph lifted_inline = InvertScheduleBlock(inline_fusage_cfg, r4000_profile);
  ASSERT_EQ(lifted_inline.BlockCount(), 1u);
  ASSERT_EQ(lifted_inline.rpo_blocks[0].instructions.size(), 10u);
  EXPECT_EQ(lifted_inline.rpo_blocks[0].instructions[2],
            "(set (reg:SF 60 $f28) (plus:SF (reg:SF 60 $f28) (reg:SF 54 $f22))) "
            "(expr_list:REG_DEAD (reg:SF 54 $f22) (nil))");

  // Also verify right-inverse replay on the canonical `RtlInsn::call_fusage` form of the same
  // `DImode` argument span.
  RtlControlFlowGraph canon_di_fusage_cfg = inline_fusage_cfg;
  canon_di_fusage_cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
  for (size_t k : {2u, 7u}) {
    ASSERT_TRUE(canon_di_fusage_cfg.rpo_blocks[0].rtl_insns[k].has_explicit_call_fusage);
    canon_di_fusage_cfg.rpo_blocks[0].instructions[k] =
        "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"StepDi\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )";
  }
  hooks_.ApplyCompilationProfile(r4000_profile);
  const gcc_harness::RightInverseResult di_sb_res =
      verifier_.VerifyScheduleBlockRightInverse(canon_di_fusage_cfg);
  EXPECT_TRUE(di_sb_res.matches) << di_sb_res.diff_detail;
}

TEST_F(InvertScheduleBlockTest, PrologueSmallStructShiftsZeroAndNonZeroFrameRoundTrip) {
  // 1. `tsize == 0` leaf function taking 1-byte (`$4 >> 24`) and 2-byte (`$5 >> 16`) structs.
  const std::string leaf_src = R"(
typedef struct { unsigned char v; } S1;
typedef struct { unsigned char hi; signed char lo; } S2;
int sum_small_structs(S1 a, S2 b) {
  return (int)a.v + (int)b.hi - (int)b.lo;
}
)";
  const auto leaf_trace = hooks_.TraceForwardCompilation(leaf_src, "sum_small_structs",
                                                         {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
                                                         "prologue_small_struct_leaf");
  bool checked_leaf = false;
  for (const auto& snap : leaf_trace.subfunction_snapshots) {
    if (snap.subfunction_id != gcc_harness::SubfunctionId::kScheduleBlockSched2) {
      continue;
    }
    checked_leaf = true;
    const RtlControlFlowGraph lifted =
        InvertThreadPrologueAndEpilogueInsns(InvertScheduleBlock(snap.post_state));
    ASSERT_EQ(lifted.sideband.prologue_args.size(), 2u);
    EXPECT_EQ(lifted.sideband.prologue_args[0].byte_size, 1);
    EXPECT_EQ(lifted.sideband.prologue_args[1].byte_size, 2);
    const auto replayed = hooks_.ExecuteSubfunctionBoundary(snap, lifted);
    const auto cmp = replayed.post_state.CompareAgainst(snap.post_state);
    EXPECT_TRUE(cmp.MatchesExactly()) << cmp.mismatch_detail;
  }
  EXPECT_TRUE(checked_leaf);

  // 2. `tsize > 0` function taking a 3-byte (`BLKmode`, `$4 >> 8`) struct.
  const std::string blk_src = R"(
typedef struct { unsigned char r, g, b; } S3;
int sum_rgb_struct(S3 c, int scale) {
  return ((int)c.r + (int)c.g + (int)c.b) * scale;
}
)";
  const auto blk_trace = hooks_.TraceForwardCompilation(blk_src, "sum_rgb_struct",
                                                        {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
                                                        "prologue_small_struct_blk");
  bool checked_blk = false;
  for (const auto& snap : blk_trace.subfunction_snapshots) {
    if (snap.subfunction_id != gcc_harness::SubfunctionId::kScheduleBlockSched2) {
      continue;
    }
    checked_blk = true;
    const RtlControlFlowGraph lifted =
        InvertThreadPrologueAndEpilogueInsns(InvertScheduleBlock(snap.post_state));
    ASSERT_EQ(lifted.sideband.prologue_args.size(), 1u);
    EXPECT_EQ(lifted.sideband.prologue_args[0].byte_size, 3);
    const auto replayed = hooks_.ExecuteSubfunctionBoundary(snap, lifted);
    const auto cmp = replayed.post_state.CompareAgainst(snap.post_state);
    EXPECT_TRUE(cmp.MatchesExactly()) << cmp.mismatch_detail;
  }
  EXPECT_TRUE(checked_blk);
}

TEST_F(InvertScheduleBlockTest, PrologueVariadicHomeStoresZeroAndNonZeroFrameRoundTrip) {
  const std::string var_src = R"(
typedef char* va_list;
#define va_start(ap, last) ((ap) = (va_list)&(last) + 4)
#define va_arg(ap, type) (((type*)((ap) += 4))[-1])
#define va_end(ap) ((void)0)
int var_sum(int base, int count, ...) {
  va_list ap;
  int i, total = base;
  va_start(ap, count);
  for (i = 0; i < count; ++i) {
    total += va_arg(ap, int);
  }
  va_end(ap);
  return total;
}
)";
  for (const auto& flags : {std::vector<std::string>{"-O0", "-mips2", "-mcpu=r4000", "-Wa,-g"},
                            std::vector<std::string>{"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}}) {
    const auto trace = hooks_.TraceForwardCompilation(var_src, "var_sum", flags, "prologue_var");
    bool checked = false;
    for (const auto& snap : trace.subfunction_snapshots) {
      if (snap.subfunction_id != gcc_harness::SubfunctionId::kScheduleBlockSched2) {
        continue;
      }
      checked = true;
      RtlControlFlowGraph unsched =
          (snap.optimize_level >= 2) ? InvertScheduleBlock(snap.post_state) : snap.post_state;
      const RtlControlFlowGraph lifted = InvertThreadPrologueAndEpilogueInsns(unsched);
      EXPECT_TRUE(lifted.sideband.is_variadic);
      ASSERT_EQ(lifted.sideband.prologue_args.size(), 2u);
      const auto replayed = hooks_.ExecuteSubfunctionBoundary(snap, lifted);
      const auto cmp = replayed.post_state.CompareAgainst(snap.post_state);
      EXPECT_TRUE(cmp.MatchesExactly()) << cmp.mismatch_detail;
    }
    EXPECT_TRUE(checked);
  }
}

TEST_F(InvertScheduleBlockTest, PrologueLargeStackFrameOver32KbRoundTrip) {
  const std::string large_src = R"(
extern int sink_buf(int* buf, int n);
int large_frame_fn(int seed) {
  int big_buf[8500];
  big_buf[0] = seed;
  big_buf[8499] = seed + 1;
  return sink_buf(big_buf, 8500) + seed;
}
)";
  for (const auto& flags : {std::vector<std::string>{"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"},
                            std::vector<std::string>{"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}}) {
    const auto trace =
        hooks_.TraceForwardCompilation(large_src, "large_frame_fn", flags, "prologue_large_frame");
    bool checked = false;
    for (const auto& snap : trace.subfunction_snapshots) {
      if (snap.subfunction_id != gcc_harness::SubfunctionId::kScheduleBlockSched2) {
        continue;
      }
      checked = true;
      RtlControlFlowGraph unsched =
          (snap.optimize_level >= 2) ? InvertScheduleBlock(snap.post_state) : snap.post_state;
      const RtlControlFlowGraph lifted = InvertThreadPrologueAndEpilogueInsns(unsched);
      EXPECT_GE(lifted.sideband.frame_size_bytes, 34000);
      EXPECT_FALSE(lifted.sideband.is_leaf_function);
      // Verify no `$sp` subtraction remains in entry block 0 before replay.
      for (const std::string& pat_str : lifted.rpo_blocks[0].instructions) {
        auto parsed = ParsePatternAndNotes(pat_str);
        ASSERT_TRUE(parsed.ok());
        if (parsed->pattern.IsSet() && parsed->pattern.SetDest().IsReg()) {
          EXPECT_NE(parsed->pattern.SetDest().RegNo(), 29);
        }
      }
      const auto replayed = hooks_.ExecuteSubfunctionBoundary(snap, lifted);
      const auto cmp = replayed.post_state.CompareAgainst(snap.post_state);
      EXPECT_TRUE(cmp.MatchesExactly()) << cmp.mismatch_detail;
    }
    EXPECT_TRUE(checked);
  }
}

TEST_F(InvertScheduleBlockTest, Sched2RestoresNoConflictExtendClobberAndHiLoSubregDependency) {
  // Post-reload `kSched2` block with a 2-insn `zero_extendsidi2` into `(reg:DI 2 v0)` and an
  // `extendsidi2` into `(reg:DI 64 hi)` (`mtlo` separated from `mthi` by `sched2`'s 3-cycle
  // `imuldiv` output latency): `InvertScheduleBlock` restores `(clobber (reg:DI 2 v0))`,
  // `(clobber (reg:DI 64 hi))`, and `(subreg:SI (reg:DI 64 hi) 1)` on `mtlo`, and round-trips
  // cleanly through GCC's `schedule_insns`.
  RtlControlFlowGraph sched2_cfg;
  sched2_cfg.pass = RtlPassKind::kSched2;
  sched2_cfg.sideband.is_leaf_function = true;
  sched2_cfg.sideband.basic_block_live_at_start[0] = {4, 6, 29, 31};
  sched2_cfg.rpo_blocks.resize(1);
  sched2_cfg.rpo_blocks[0].id = 0;
  sched2_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 65 lo) (reg:SI 6 a2))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 7 a3) (ashiftrt:SI (reg:SI 6 a2) (const_int 31))) "
      "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 3 v1) (reg:SI 4 a0)) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (const_int 0))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 64 hi) (reg:SI 7 a3)) "
      "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:DI 8 t0) (reg:DI 64 hi)) "
      "(expr_list:REG_DEAD (reg:DI 64 hi) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:DI 2 v0) (plus:DI (reg:DI 2 v0) (reg:DI 8 t0))) "
      "(expr_list:REG_DEAD (reg:DI 8 t0) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(use (reg/i:DI 2 v0)) (expr_list:REG_DEAD (reg/i:DI 2 v0) (nil))");

  const RtlControlFlowGraph unscheduled = InvertScheduleBlock(sched2_cfg);
  ASSERT_EQ(unscheduled.BlockCount(), 1u);
  EXPECT_EQ(unscheduled.pass, RtlPassKind::kGreg);

  size_t di_v0_clobber_count = 0;
  size_t di_hilo_clobber_count = 0;
  bool saw_mtlo_subreg = false;
  for (const std::string& pat_str : unscheduled.rpo_blocks[0].instructions) {
    auto parsed = ParsePatternAndNotes(pat_str);
    ASSERT_TRUE(parsed.ok());
    const std::string bare = parsed->pattern.ToGccPrintRtlString();
    if (bare == "(clobber (reg:DI 2 v0))") {
      ++di_v0_clobber_count;
    } else if (bare == "(clobber (reg:DI 64 hi))") {
      ++di_hilo_clobber_count;
    } else if (bare == "(set (subreg:SI (reg:DI 64 hi) 1) (reg:SI 6 a2))") {
      saw_mtlo_subreg = true;
    }
  }
  EXPECT_EQ(di_v0_clobber_count, 1u);
  EXPECT_EQ(di_hilo_clobber_count, 1u);
  EXPECT_TRUE(saw_mtlo_subreg);

  const RtlControlFlowGraph scheduled_with_clobbers =
      hooks_
          .ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kScheduleBlockSched2, unscheduled,
                                      {}, 2, {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"})
          .post_state;
  const gcc_harness::RightInverseResult stage_res =
      verifier_.VerifySched2StageRightInverse(scheduled_with_clobbers);
  EXPECT_TRUE(stage_res.matches) << stage_res.diff_detail;
}

TEST_F(InvertScheduleBlockTest,
       Sched2HighPressureDivModPostCallAluAndOutgoingStackArgsRightInverse) {
  // Exercises all three post-reload `sched2` unscheduling transforms via `RightInverseVerifier`:
  //   1. `UnscheduleDelayedHiLoReloads`: `divmoddisi4` `mfhi`/`mflo` output reloads delayed across
  //      independent instructions by `imuldiv` latency;
  //   2. `UnschedulePostCallHoistedCalleeSavedAlu`: post-call hoisted callee-saved ALU + adjacent
  //      single-use reload load sunk back before their shared loop consumer;
  //   3. `UnscheduleSunkPreCallStackStores`: pre-call spilled stack-arg stores + `sched.c:1740`
  //      `pending_lists_length > 32` `mem/u` prologue load & `-mips1` callee-saved `[load, alu]`
  //      pairs restored to canonical `.09.greg` order.
  const std::string src = R"(
int ProbeCall(int a, int b);
int EightArgSink(int a, int b, int c, int d, int e, int f, int g, int h);

int DivModSpillPressure(const int* p, int d1, int d2) {
  int v0 = p[0], v1 = p[1], v2 = p[2], v3 = p[3], v4 = p[4], v5 = p[5];
  int q1 = v0 / d1, r1 = v0 % d1;
  int q2 = (v1 + q1) / d2, r2 = (v2 + r1) % d2;
  return (q1 ^ r2) + (q2 ^ r1) + v3 + v4 + v5;
}

int LoopCallReloadPair(const int* arr, int n, int seed) {
  int s0 = arr[0], s1 = arr[1], s2 = arr[2], s3 = arr[3], s4 = arr[4];
  int s5 = arr[5], s6 = arr[6], s7 = arr[7], acc = seed, i;
  for (i = 0; i < n; i++) {
    int c = ProbeCall(i + s0, acc ^ s7);
    acc = (acc + c + s1) ^ (s2 + s3 - s4 + s5 - s6);
  }
  return acc;
}

int SpillsPlus8Args(const int* p, int k) {
  int a0 = p[0] + 1, a1 = p[1] - 2, a2 = p[2] + 3, a3 = p[3] - 4;
  int a4 = p[4] + 5, a5 = p[5] - 6, a6 = p[6] + 7, a7 = p[7] - 8;
  int a8 = p[8] + 9, a9 = p[9] - 10, a10 = p[10] + 11, a11 = p[11] - 12;
  int a12 = p[12] + 13, a13 = p[13] - 14;
  int r = EightArgSink(a0 ^ k, a1 + k, a2 ^ a8, a3 + a9, a4 ^ a10, a5 + a11, a6 ^ a12, a7 + a13);
  return r + a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12 + a13;
}
)";

  for (const auto& flags : {std::vector<std::string>{"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
                            std::vector<std::string>{"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}}) {
    for (const char* fn : {"DivModSpillPressure", "LoopCallReloadPair", "SpillsPlus8Args"}) {
      const auto trace = hooks_.TraceForwardCompilation(src, fn, flags, "sched2_high_pressure");
      bool found_sched2 = false;
      for (const auto& snap : trace.subfunction_snapshots) {
        if (snap.subfunction_id != gcc_harness::SubfunctionId::kScheduleBlockSched2) {
          continue;
        }
        found_sched2 = true;
        const gcc_harness::RightInverseResult boundary_res =
            verifier_.VerifySubfunctionBoundaryRightInverse(snap);
        EXPECT_TRUE(boundary_res.matches) << fn << ": " << boundary_res.diff_detail;
        hooks_.ApplyCompilationProfile(trace.stage0_input.profile);
        const gcc_harness::RightInverseResult stage_res =
            verifier_.VerifySched2StageRightInverse(snap.post_state);
        EXPECT_TRUE(stage_res.matches) << fn << ": " << stage_res.diff_detail;
      }
      EXPECT_TRUE(found_sched2) << fn;
    }
  }
}

TEST_F(InvertScheduleBlockTest, Sched2ConsecutiveCallerSaveRestoresAndEarlyclobberDiRightInverse) {
  const std::string src = R"(
int CallHook(int a, int b);

int ConsecutiveCallerSaveLoop(const int* v, int n) {
  int c0 = 1, c1 = 2, c2 = 3, c3 = 4, c4 = 5, c5 = 6, c6 = 7, c7 = 8, c8 = 9, c9 = 10;
  int m0 = v[0], m1 = v[1], m2 = v[2], m3 = v[3], m4 = v[4], m5 = v[5];
  int c10 = 11, c11 = 12, i;
  for (i = 0; i < n; i++) {
    int r = CallHook(i, c0 + c11);
    c0 = (c0 + m0) ^ r;
    c1 = (c1 + m1) + c0;
    c2 = (c2 ^ m2) + c1;
    c3 = (c3 + m3) ^ c2;
    c4 = (c4 - m4) + c3;
    c5 = (c5 + m5) ^ c4;
    c6 = (c6 ^ c5) + m5;
    c7 = (c7 + c6) ^ m4;
    c8 = (c8 - c7) + m3;
    c9 = (c9 ^ c8) + m2;
    c10 = (c10 + c9) ^ m1;
    c11 = (c11 - c10) + m0;
  }
  return c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8 + c9 + c10 + c11;
}

long long EarlyclobberDiAccum(long long a, long long b, long long c) {
  return (a + b - c) + 0x100000005LL;
}
)";

  for (const auto& flags : {std::vector<std::string>{"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
                            std::vector<std::string>{"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}}) {
    for (const char* fn : {"ConsecutiveCallerSaveLoop", "EarlyclobberDiAccum"}) {
      const auto trace = hooks_.TraceForwardCompilation(src, fn, flags, "sched2_cs_and_di");
      bool found_sched2 = false;
      for (const auto& snap : trace.subfunction_snapshots) {
        if (snap.subfunction_id != gcc_harness::SubfunctionId::kScheduleBlockSched2) {
          continue;
        }
        found_sched2 = true;
        const gcc_harness::RightInverseResult boundary_res =
            verifier_.VerifySubfunctionBoundaryRightInverse(snap);
        EXPECT_TRUE(boundary_res.matches) << fn << ": " << boundary_res.diff_detail;
        hooks_.ApplyCompilationProfile(trace.stage0_input.profile);
        const gcc_harness::RightInverseResult stage_res =
            verifier_.VerifySched2StageRightInverse(snap.post_state);
        EXPECT_TRUE(stage_res.matches) << fn << ": " << stage_res.diff_detail;
      }
      EXPECT_TRUE(found_sched2) << fn;
    }
  }
}

TEST_F(InvertScheduleBlockTest, Sched2HoistsSpillOutputReloadStorePastUnchangingMemRead) {
  // GCC `sched.c:828, 852` (`true_dependence` / `anti_dependence`): an unchanging non-volatile
  // `(mem/s/u:SI ...)` read (such as an incoming stack-passed parameter) never conflicts with a
  // non-unchanging reload spill-slot store `(set (mem:SI (plus:SI sp off)) ...)`. When `sched2`
  // schedules the `mem/s/u` load into the 1-cycle load-delay shadow of a reload producer load
  // `(set v1 (mem a0))`, verify `InvertScheduleBlock` hoists the spill output-reload store back up
  // to `prod_idx + 1` past the intervening `mem/s/u` load and satisfies
  // `VerifySched2StageRightInverse`.
  hooks_.ApplyCompilationProfile({.optimize_level = 2, .c_flags = {"-O2", "-mips1"}});
  RtlControlFlowGraph sched2_cfg;
  sched2_cfg.pass = RtlPassKind::kSched2;
  sched2_cfg.sideband.frame_size_bytes = 8;
  sched2_cfg.sideband.outgoing_args_size = 16;
  sched2_cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
  sched2_cfg.sideband.basic_block_live_at_start = {{0, {4, 29}}, {1, {6, 29}}};
  sched2_cfg.rpo_blocks.resize(2);

  // `B0`: producer `v1 = *a0` (priority 4), intervening `mem/s/u` incoming-arg load into `a2`
  // (priority 3, scheduled into `v1`'s load-delay slot), and sunk pure output-reload store
  // `[sp + 20] = v1` (`bucket 16`, `off = 16 + (8 - 4) = 20`).
  sched2_cfg.rpo_blocks[0].id = 0;
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 3 v1) (mem:SI (reg:SI 4 a0))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 6 a2) (mem/s/u:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 3 v1))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly("(set (pc) (label_ref L0))");
  sched2_cfg.rpo_blocks[0].successors = {1};

  // `B1`: reload from `[sp + 20]` so `IdentifySched2CallerSaveAndSpillOffsets` proves `off == 20`
  // is a reload spill slot (`all_saved_gprs_used && n_stores >= 1 && n_loads >= 1`).
  sched2_cfg.rpo_blocks[1].id = 1;
  sched2_cfg.rpo_blocks[1].has_label = true;
  sched2_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
  sched2_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 6 a2))) "
      "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) "
      "(expr_list:REG_DEAD (reg:SI 6 a2) (nil)))");
  sched2_cfg.rpo_blocks[1].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  const CompilationProfile profile{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const RtlControlFlowGraph lifted = InvertScheduleBlock(sched2_cfg, profile);
  ASSERT_EQ(lifted.BlockCount(), 2u);
  ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 4u);
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[0],
            "(set (reg:SI 3 v1) (mem:SI (reg:SI 4 a0))) "
            "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[1],
            "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 3 v1))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[2],
            "(set (reg:SI 6 a2) (mem/s/u:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");

  const gcc_harness::RightInverseResult sb_res =
      verifier_.VerifySched2StageRightInverse(sched2_cfg);
  EXPECT_TRUE(sb_res.matches) << sb_res.diff_detail;
}

TEST_F(InvertScheduleBlockTest, CanonicalizesAdjacentSpillInputReloadPairsToOperandOrder) {
  // When `sched2` reorders two adjacent reload spill-slot input loads feeding the same binary
  // instruction (`operand 1` loaded before `operand 0`, e.g., on `r4000` where `t1` depends on
  // an earlier spill store `sw 20($sp)` giving `t1` higher backward-schedule priority while
  // `Blockage(kLoad, kStore) == 2 > Blockage(kLoad, kLoad) == 1` stalls `sw` behind `t2`),
  // `InvertScheduleBlock` restores GCC `find_reloads` ascending operand order (`operand 0`
  // reload before `operand 1` reload) while preserving exact `kSched2` replay.
  const CompilationProfile profile{.optimize_level = 2, .c_flags = {"-O2", "-mcpu=r4000"}};
  hooks_.ApplyCompilationProfile(profile);
  RtlControlFlowGraph pre_sched2_cfg;
  pre_sched2_cfg.pass = RtlPassKind::kSched2;
  pre_sched2_cfg.sideband.frame_size_bytes = 32;
  pre_sched2_cfg.sideband.outgoing_args_size = 16;
  pre_sched2_cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
  pre_sched2_cfg.rpo_blocks.resize(2);

  // Two 8-byte reload spill buckets at `16` (`off = 20`) and `24` (`off = 28`).
  pre_sched2_cfg.rpo_blocks[0].id = 0;
  pre_sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0)) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  pre_sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 5 a1)) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  pre_sched2_cfg.rpo_blocks[0].AddPatternOnly("(set (pc) (label_ref L0))");
  pre_sched2_cfg.rpo_blocks[0].successors = {1};

  // Pre-`sched2` `B1`: `[sp+20] -> t1` (operand 0) precedes `[sp+28] -> t2` (operand 1).
  // `t2` is hoisted ahead of `sw 20($sp)` by `sched2` (`[a3 = mem(a2), t2, sw 20($sp), t1,
  // minus]`); `InvertScheduleBlock` sinks `t2` back to `minus` (producing `[t2, t1, minus]`) and
  // then `CanonicalizeAdjacentSpillInputReloadPairs` restores ascending operand order `[t1, t2,
  // minus]` while preserving exact `kSched2` replay!
  pre_sched2_cfg.rpo_blocks[1].id = 1;
  pre_sched2_cfg.rpo_blocks[1].has_label = true;
  pre_sched2_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 7 a3) (mem:SI (reg:SI 6 a2))) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
  pre_sched2_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 7 a3))");
  pre_sched2_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
  pre_sched2_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
  pre_sched2_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (minus:SI (reg:SI 9 t1) (reg:SI 10 t2))) "
      "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) "
      "(expr_list:REG_DEAD (reg:SI 9 t1) (nil)))");
  pre_sched2_cfg.rpo_blocks[1].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
      gcc_harness::SubfunctionId::kScheduleBlockSched2, pre_sched2_cfg, {}, 2, profile.c_flags);
  const RtlControlFlowGraph& sched2_cfg = fwd.post_state;
  ASSERT_EQ(sched2_cfg.BlockCount(), 2u);
  ASSERT_EQ(sched2_cfg.rpo_blocks[1].instructions.size(), 6u);
  // Confirm real GCC `sched2` hoisted `t2` (operand 1) ahead of `sw 20($sp)` and `t1` (operand 0).
  EXPECT_EQ(sched2_cfg.rpo_blocks[1].instructions[1],
            "(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))")
      << sched2_cfg.FormatSummary();
  EXPECT_EQ(sched2_cfg.rpo_blocks[1].instructions[3],
            "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))")
      << sched2_cfg.FormatSummary();

  const RtlControlFlowGraph lifted = InvertScheduleBlock(sched2_cfg, profile);
  ASSERT_EQ(lifted.BlockCount(), 2u);
  ASSERT_EQ(lifted.rpo_blocks[1].instructions.size(), 6u);
  EXPECT_EQ(lifted.rpo_blocks[1].instructions[2],
            "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
  EXPECT_EQ(lifted.rpo_blocks[1].instructions[3],
            "(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");

  const gcc_harness::RightInverseResult sb_res =
      verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
  EXPECT_TRUE(sb_res.matches) << sb_res.diff_detail;
}

TEST_F(InvertScheduleBlockTest, RestoresCrossBankReloadSpillRoundRobinOrder) {
  // In `reload1.c:2229, 4758-4766` (`compare_spill_regs` + `allocate_reload_reg`),
  // `GR_REGS` spill registers (`9 = t1`, `10 = t2`) precede `FP_REGS` spill
  // registers (`40 = $f8`) in `spill_regs[]`. Witnessing `t1` (`[sp+20]`), then
  // `$f8` (`mtc1 $fp, $f8`), then `t2` (`[sp+28]`) proves `sched2` hoisted the
  // `t1` reload + consumer ahead of the `$f8` reload + consumer; verify
  // `InvertScheduleBlock` sinks `[g1, g1 + 1]` back immediately after `[f, f + 1]`
  // and passes exact `kScheduleBlockSched2` right-inverse.
  const CompilationProfile profile{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto find_pos = [](const RtlBasicBlock& blk, std::string_view sub) {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(sub) != std::string::npos) {
        return i;
      }
    }
    return blk.instructions.size();
  };

  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kSched2;
  pre.sideband.frame_size_bytes = 32;
  pre.sideband.outgoing_args_size = 16;
  pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
  pre.sideband.basic_block_live_at_start[0] = {4, 5, 6, 16, 19, 29, 30, 31, 62};
  pre.sideband.basic_block_live_at_start[1] = {16, 19, 29, 30, 31, 62};
  pre.rpo_blocks.resize(2);

  pre.rpo_blocks[0].id = 0;
  pre.rpo_blocks[0].successors = {1};
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0)) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 5 a1)) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (ne (reg:SI 6 a2) (const_int 0)) (label_ref 1) (pc))) "
      "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");

  pre.rpo_blocks[1].id = 1;
  pre.rpo_blocks[1].predecessors = {0};
  pre.rpo_blocks[1].has_label = true;
  pre.rpo_blocks[1].AddPatternOnly("(set (reg:SF 40 $f8) (reg:SF 30 $fp))");
  pre.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SF 32 $f0) (mult:SF (reg:SF 40 $f8) (reg:SF 62 $f30))) "
      "(expr_list:REG_DEAD (reg:SF 40 $f8) (expr_list:REG_DEAD (reg:SF 62 $f30) "
      "(expr_list:REG_DEAD (reg:SF 30 $fp) (nil))))");
  pre.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
  pre.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 2 v0) (xor:SI (reg:SI 9 t1) (reg:SI 19 s3))) "
      "(expr_list:REG_DEAD (reg:SI 9 t1) (expr_list:REG_DEAD (reg:SI 19 s3) (nil)))");
  pre.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 2 v0))) "
      "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
  pre.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
  pre.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 16 s0) (xor:SI (reg:SI 16 s0) (reg:SI 10 t2))) "
      "(expr_list:REG_DEAD (reg:SI 10 t2) (nil))");
  pre.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SF 34 $f2) (float:SF (reg:SI 16 s0))) "
      "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
  pre.rpo_blocks[1].AddPatternOnly(
      "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 34 $f2))) "
      "(expr_list:REG_DEAD (reg:SF 34 $f2) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil)))");
  pre.rpo_blocks[1].AddPatternOnly("(use (reg/i:SF 32 $f0))");

  const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
      gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, profile.c_flags);
  ASSERT_EQ(fwd.post_state.BlockCount(), 2u);
  // Confirm GCC `sched2` hoisted `t1` ahead of `$f8`.
  ASSERT_LT(find_pos(fwd.post_state.rpo_blocks[1],
                     "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))"),
            find_pos(fwd.post_state.rpo_blocks[1], "(set (reg:SF 40 $f8) (reg:SF 30 $fp))"))
      << fwd.post_state.FormatSummary();

  const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, profile);
  ASSERT_EQ(lifted.BlockCount(), 2u);
  const size_t lift_f8 = find_pos(lifted.rpo_blocks[1], "(set (reg:SF 40 $f8) (reg:SF 30 $fp))");
  const size_t lift_t1 = find_pos(
      lifted.rpo_blocks[1], "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
  EXPECT_LT(lift_f8, lift_t1) << lifted.FormatSummary();

  hooks_.ApplyCompilationProfile(profile);
  const gcc_harness::RightInverseResult res = verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST_F(InvertScheduleBlockTest, UnschedulesSunkMdOutputReloadAndHoistedFprOutputReloadProducer) {
  const CompilationProfile profile{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  auto find_pos = [](const RtlBasicBlock& blk, std::string_view sub) {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(sub) != std::string::npos) {
        return i;
      }
    }
    return blk.instructions.size();
  };

  // 1. Two `mulsi3_internal` `PARALLEL`s in one block (`other_md == true`), with
  //    the second `mflo` (`(set 3 v1 (reg:SI 65 lo))`) sunk by GCC `sched2` past
  //    `(set 6 a2 (plus 9 t1 6 a2))`.
  // 2. A `sched2`-hoisted `"=f"` output reload producer
  //    `(set 34 $f2 (float:SF 16 s0))` ahead of `(set 2 v0 (mem:SI 5 a1))` reading
  //    `5 a1` (`WAR` hazard preventing hoisting `(set 5 a1 $f2)`).
  // (Cross-bank `RELOAD_OTHER` `REG_DEAD` placement is owned by Stage 0 and
  // verified in `reconstruct_hard_reg_liveness_test.cc`.)
  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kSched2;
  pre.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 16, 29, 31};
  pre.rpo_blocks.resize(1);
  pre.rpo_blocks[0].id = 0;
  pre.rpo_blocks[0].AddPatternOnly(
      "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
      "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_UNUSED (reg:SI 64 hi) "
      "(expr_list:REG_UNUSED (reg:SI 66 accum) (nil))))");
  pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 9 t1) (reg:SI 65 lo))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 6 a2) (reg:SI 7 a3))) "
      "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
      "(expr_list:REG_DEAD (reg:SI 7 a3) (expr_list:REG_UNUSED (reg:SI 64 hi) "
      "(expr_list:REG_UNUSED (reg:SI 66 accum) (nil))))");
  pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (reg:SI 65 lo))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 6 a2) (plus:SI (reg:SI 9 t1) (reg:SI 6 a2))) "
      "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 6 a2) (minus:SI (reg:SI 6 a2) (reg:SI 3 v1))) "
      "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 2 v0) (mem:SI (reg:SI 5 a1))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 34 $f2) (float:SF (reg:SI 16 s0))) "
      "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
  pre.rpo_blocks[0].AddPatternOnly("(set (reg:SF 5 a1) (reg:SF 34 $f2))");
  pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 5 a1) (xor:SI (reg:SI 5 a1) (const_int 3)))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 6 a2))) "
      "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
  pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
      gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, profile.c_flags);
  ASSERT_EQ(fwd.post_state.BlockCount(), 1u);
  const RtlBasicBlock& post_blk = fwd.post_state.rpo_blocks[0];
  // Confirm GCC `sched2` genuinely sunk `mflo` past `plus` and hoisted `float`
  // ahead of `mem(a1)` while leaving `mfc1` after `mem(a1)`.
  ASSERT_LT(find_pos(post_blk, "(set (reg:SI 6 a2) (plus:SI (reg:SI 9 t1) (reg:SI 6 a2)))"),
            find_pos(post_blk, "(set (reg:SI 3 v1) (reg:SI 65 lo))"))
      << fwd.post_state.FormatSummary();
  ASSERT_LT(find_pos(post_blk, "(set (reg:SF 34 $f2) (float:SF (reg:SI 16 s0)))"),
            find_pos(post_blk, "(set (reg:SI 2 v0) (mem:SI (reg:SI 5 a1)))"))
      << fwd.post_state.FormatSummary();
  ASSERT_LT(find_pos(post_blk, "(set (reg:SI 2 v0) (mem:SI (reg:SI 5 a1)))"),
            find_pos(post_blk, "(set (reg:SF 5 a1) (reg:SF 34 $f2))"))
      << fwd.post_state.FormatSummary();

  const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, profile);
  ASSERT_EQ(lifted.BlockCount(), 1u);
  const RtlBasicBlock& lift_blk = lifted.rpo_blocks[0];
  const size_t mult2_pos = find_pos(lift_blk, "(mult:SI (reg:SI 6 a2) (reg:SI 7 a3))");
  const size_t mflo2_pos = find_pos(lift_blk, "(set (reg:SI 3 v1) (reg:SI 65 lo))");
  const size_t float_pos = find_pos(lift_blk, "(set (reg:SF 34 $f2) (float:SF (reg:SI 16 s0)))");
  const size_t mfc1_pos = find_pos(lift_blk, "(set (reg:SF 5 a1) (reg:SF 34 $f2))");
  EXPECT_EQ(mult2_pos + 1, mflo2_pos) << lifted.FormatSummary();
  EXPECT_EQ(float_pos + 1, mfc1_pos) << lifted.FormatSummary();

  hooks_.ApplyCompilationProfile(profile);
  const gcc_harness::RightInverseResult res = verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST_F(InvertScheduleBlockTest,
       RunsSched1CallerSavedDeadOrderGuardAndSched2DeletedNoopMovesRightInverse) {
  // 1. `UnscheduleBlockInstructions` `runs_sched1` caller-saved `REG_DEAD` `gpr_alloc_ord` guard:
  //    under `-O3` (`runs_sched1 == true`), a general-pointer load into `$8` (`t0`, `ord = 6`)
  //    followed by a 1-cycle ALU killing `$5` (`a1`, `ord = 3 < 6`) was already in `[load, alu]`
  //    order after `sched1` (so `local_alloc` saw `$5` live across the load and picked `$8`) and
  //    must NOT be swapped into `[alu, load]` by `InvertScheduleBlock`.
  RtlControlFlowGraph o3_sched2_cfg;
  o3_sched2_cfg.pass = RtlPassKind::kSched2;
  o3_sched2_cfg.sideband.basic_block_live_at_start[0] = {5, 12, 29, 31};
  o3_sched2_cfg.rpo_blocks.resize(1);
  o3_sched2_cfg.rpo_blocks[0].id = 0;
  o3_sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 8 t0) (mem:SI (reg:SI 12 t4))) (expr_list:REG_DEAD (reg:SI 12 t4) (nil))");
  o3_sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 3))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  o3_sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
      "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))");
  o3_sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  const CompilationProfile o3_prof{.optimize_level = 3, .c_flags = {"-O3", "-mips2"}};
  const RtlControlFlowGraph lifted_o3 = InvertScheduleBlock(o3_sched2_cfg, o3_prof);
  ASSERT_EQ(lifted_o3.rpo_blocks[0].instructions.size(), 4u);
  EXPECT_NE(lifted_o3.rpo_blocks[0].instructions[0].find("(mem:SI (reg:SI 12 t4))"),
            std::string::npos);
  hooks_.ApplyCompilationProfile(o3_prof);
  const gcc_harness::RightInverseResult o3_res =
      verifier_.VerifySched2StageRightInverse(o3_sched2_cfg);
  EXPECT_TRUE(o3_res.matches) << o3_res.diff_detail;

  // Contrast: with `-fno-schedule-insns` (`runs_sched1 == false`), `InvertScheduleBlock` swaps
  // `[load, alu]` back to pre-`sched2` `[alu, load]` order and satisfies
  // `VerifySched2StageRightInverse`.
  const CompilationProfile no_s1_prof{.optimize_level = 2,
                                      .c_flags = {"-O2", "-fno-schedule-insns", "-mips2"}};
  const RtlControlFlowGraph lifted_o2 = InvertScheduleBlock(o3_sched2_cfg, no_s1_prof);
  ASSERT_EQ(lifted_o2.rpo_blocks[0].instructions.size(), 4u);
  EXPECT_NE(lifted_o2.rpo_blocks[0].instructions[0].find("(plus:SI (reg:SI 5 a1)"),
            std::string::npos);
  hooks_.ApplyCompilationProfile(no_s1_prof);
  EXPECT_TRUE(verifier_.VerifySched2StageRightInverse(o3_sched2_cfg).matches);

  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  // 2. Stage 3 post-reload noop-move restoration (`RestoreSched2DeletedNoopMoves` inside
  //    `InvertScheduleBlock` and `RestoreSched2PreScheduleDeletedNoopMoves` folded into
  //    `InvertThreadPrologueAndEpilogueInsns`).
  RtlControlFlowGraph arg_pref_cfg;
  arg_pref_cfg.pass = RtlPassKind::kSched2;
  arg_pref_cfg.sideband.basic_block_live_at_start = {{0, {4}}, {1, {3, 4}}, {2, {3, 4}}};
  arg_pref_cfg.rpo_blocks.resize(3);
  arg_pref_cfg.rpo_blocks[0].id = 0;
  arg_pref_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (const_int 0))");
  arg_pref_cfg.rpo_blocks[0].successors = {1};
  arg_pref_cfg.rpo_blocks[1].id = 1;
  arg_pref_cfg.rpo_blocks[1].has_label = true;
  arg_pref_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 1)))");
  arg_pref_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (pc) (if_then_else (lt:SI (reg:SI 3 v1) (reg:SI 4 a0)) (label_ref L0) (pc)))");
  arg_pref_cfg.rpo_blocks[1].successors = {1, 2};
  arg_pref_cfg.rpo_blocks[2].id = 2;
  arg_pref_cfg.rpo_blocks[2].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 3 v1))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))");
  arg_pref_cfg.rpo_blocks[2].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  const RtlControlFlowGraph lifted_arg_pref =
      InvertThreadPrologueAndEpilogueInsns(InvertScheduleBlock(arg_pref_cfg, o2_prof), o2_prof);
  ASSERT_GE(lifted_arg_pref.rpo_blocks[0].instructions.size(), 2u);
  EXPECT_EQ(lifted_arg_pref.rpo_blocks[0].instructions[0],
            "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  EXPECT_TRUE(verifier_.VerifySched2StageRightInverse(arg_pref_cfg).matches);
}

TEST_F(InvertScheduleBlockTest, Sched1ModelInversionReunitesSplitLargeIntPair) {
  // Stage 6 `UnscheduleSched1WithModel`: when `sched1` interleaves an independent load between
  // a split `large_int` `lui` (`0x12340000` == `305397760`) and `ori` (`0x5678` == `22136`),
  // `InvertScheduleBlock(..., RtlPassKind::kSched)` uses `sched_model::InvertBlockOrder(kSched1)`
  // with `preferred_adjacent` pairs to reunite `lui; ori` into adjacent slots while still
  // matching exact forward `sched1` replay.
  const CompilationProfile profile{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  hooks_.ApplyCompilationProfile(profile);

  RtlControlFlowGraph sched1_cfg;
  sched1_cfg.pass = RtlPassKind::kSched;
  sched1_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
  sched1_cfg.sideband.reg_n_sets[72] = 2;
  sched1_cfg.sideband.reg_n_sets[73] = 1;
  sched1_cfg.rpo_blocks.resize(1);
  sched1_cfg.rpo_blocks[0].id = 0;
  sched1_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (const_int 305397760))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 73) (mem:SI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 72) (ior:SI (reg:SI 72) (const_int 22136))) "
      "(expr_list:REG_EQUAL (const_int 305419896) (nil))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 74) (plus:SI (reg:SI 5 a1) (const_int 3))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 75) (plus:SI (reg:SI 73) (reg:SI 72))) "
      "(expr_list:REG_DEAD (reg:SI 73) (expr_list:REG_DEAD (reg:SI 72) (nil)))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 75) (reg:SI 74))) "
      "(expr_list:REG_DEAD (reg:SI 75) (expr_list:REG_DEAD (reg:SI 74) (nil)))");
  sched1_cfg.rpo_blocks[0].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  const RtlControlFlowGraph unscheduled = InvertScheduleBlock(sched1_cfg, profile);
  ASSERT_EQ(unscheduled.BlockCount(), 1u);
  EXPECT_EQ(unscheduled.pass, RtlPassKind::kCombine);
  const auto& insns = unscheduled.rpo_blocks[0].instructions;
  ASSERT_EQ(insns.size(), 7u);

  size_t lui_idx = insns.size();
  size_t ori_idx = insns.size();
  for (size_t i = 0; i < insns.size(); ++i) {
    if (insns[i].find("(const_int 305397760)") != std::string::npos) {
      lui_idx = i;
    } else if (insns[i].find("(const_int 22136)") != std::string::npos) {
      ori_idx = i;
    }
  }
  ASSERT_LT(lui_idx, insns.size());
  ASSERT_LT(ori_idx, insns.size());
  EXPECT_EQ(ori_idx, lui_idx + 1u);

  const RtlControlFlowGraph merged = InvertUpdateFlowInfo(unscheduled);
  ASSERT_EQ(merged.rpo_blocks[0].instructions.size(), 6u);
  EXPECT_EQ(merged.sideband.reg_n_sets.at(72), 1);

  const gcc_harness::RightInverseResult sb_res =
      verifier_.VerifyScheduleBlockRightInverse(sched1_cfg);
  EXPECT_TRUE(sb_res.matches) << sb_res.diff_detail;

  const gcc_harness::RightInverseResult stage_res =
      verifier_.VerifySched1StageRightInverse(sched1_cfg);
  EXPECT_TRUE(stage_res.matches) << stage_res.diff_detail;
}

TEST_F(InvertScheduleBlockTest,
       Sched2PreimageSelectionPicksSched1AchievableOrderPreservingInvariants) {
  // Stage 3 `SelectSched1AchievablePreimageForSched2`: when `s0` and `s1` stay live into `B1`,
  // swapping `[load v0 = *s0, alu v1 = s1 + 2]` preserves exact hard-register interferences,
  // `REG_DEAD` order, and `MEM` equivalence validity. Under `-O2 -mips2 -mcpu=r4000`
  // (`RunsSched1() == true`), `UnscheduleBlockInstructions` produces `Q_base = [alu, load, ...]`
  // (outside `Im(F_sched1)`), and `SelectSched1AchievablePreimageForSched2` selects the
  // forward-`sched2`-verified preimage `Q_cand = [load, alu, ...]` (inside `Im(F_sched1)`).
  // With `-fno-schedule-insns` (`RunsSched1() == false`), `Q_base = [alu, load, ...]` is kept.
  RtlControlFlowGraph sched2_cfg;
  sched2_cfg.pass = RtlPassKind::kSched2;
  sched2_cfg.sideband.basic_block_live_at_start[0] = {16, 17};
  sched2_cfg.sideband.basic_block_live_at_start[1] = {2, 16, 17};
  sched2_cfg.rpo_blocks.resize(2);
  sched2_cfg.rpo_blocks[0].id = 0;
  sched2_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 16 s0)))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 3 v1) (plus:SI (reg:SI 17 s1) (const_int 2)))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
      "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly("(set (pc) (label_ref L0))");
  sched2_cfg.rpo_blocks[0].successors = {1};

  sched2_cfg.rpo_blocks[1].id = 1;
  sched2_cfg.rpo_blocks[1].has_label = true;
  sched2_cfg.rpo_blocks[1].predecessors = {0};
  sched2_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0))) "
      "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
  sched2_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 17 s1))) "
      "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))");
  sched2_cfg.rpo_blocks[1].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const RtlControlFlowGraph lifted_o2 = InvertScheduleBlock(sched2_cfg, o2_prof);
  ASSERT_EQ(lifted_o2.rpo_blocks[0].instructions.size(), 4u);
  EXPECT_NE(lifted_o2.rpo_blocks[0].instructions[0].find("(mem:SI (reg:SI 16 s0))"),
            std::string::npos);
  hooks_.ApplyCompilationProfile(o2_prof);
  const gcc_harness::RightInverseResult o2_stage =
      verifier_.VerifySched2StageRightInverse(sched2_cfg);
  EXPECT_TRUE(o2_stage.matches) << o2_stage.diff_detail;

  const CompilationProfile no_s1_prof{
      .optimize_level = 2, .c_flags = {"-O2", "-fno-schedule-insns", "-mips2", "-mcpu=r4000"}};
  const RtlControlFlowGraph lifted_no_s1 = InvertScheduleBlock(sched2_cfg, no_s1_prof);
  ASSERT_EQ(lifted_no_s1.rpo_blocks[0].instructions.size(), 4u);
  EXPECT_NE(lifted_no_s1.rpo_blocks[0].instructions[0].find("(plus:SI (reg:SI 17 s1)"),
            std::string::npos);
  hooks_.ApplyCompilationProfile(no_s1_prof);
  const gcc_harness::RightInverseResult no_s1_stage =
      verifier_.VerifySched2StageRightInverse(sched2_cfg);
  EXPECT_TRUE(no_s1_stage.matches) << no_s1_stage.diff_detail;
}

TEST_F(InvertScheduleBlockTest, Stage3SelectorAllowsDistinctHardRegInterferenceChange) {
  const CompilationProfile o2_profile{.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  hooks_.ApplyCompilationProfile(o2_profile);

  // Two independent ALU+store chains (`v0` / `v1`) whose hard-reg interferences differ
  // between `sched2` and `sched1` orders (`v0` dying before `v1` is born).
  RtlControlFlowGraph sched2_cfg;
  sched2_cfg.pass = RtlPassKind::kSched2;
  sched2_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29};
  sched2_cfg.rpo_blocks.resize(1);
  sched2_cfg.rpo_blocks[0].id = 0;
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (reg:SI 6 a2)))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 3 v1) (minus:SI (reg:SI 5 a1) (reg:SI 6 a2))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0)) "
      "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 4 a0) (const_int 4))) (reg:SI 3 v1)) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))");

  PipelineSearchResult solved;
  const RtlControlFlowGraph lifted = SolveStage3ThroughSched1(sched2_cfg, o2_profile, &solved);
  ASSERT_TRUE(solved.ok) << solved.last_conflict.reason;
  ASSERT_EQ(lifted.BlockCount(), 1u);
  ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 4u);
  // Gate (b) allows distinct hard-reg interference changes (`v0` dying before `v1` is born),
  // selecting `[v0=a1+a2; mem[a0]=v0; v1=a1-a2; mem[a0+4]=v1]` in `Im(F_sched1)`.
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[1],
            "(set (mem:SI (reg:SI 4 a0)) (reg:SI 2 v0)) "
            "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
  EXPECT_EQ(lifted.rpo_blocks[0].instructions[2],
            "(set (reg:SI 3 v1) (minus:SI (reg:SI 5 a1) (reg:SI 6 a2))) "
            "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))");

  const gcc_harness::RightInverseResult stage_res =
      verifier_.VerifySched2StageRightInverse(sched2_cfg);
  EXPECT_TRUE(stage_res.matches) << stage_res.diff_detail;
}

TEST_F(InvertScheduleBlockTest, Stage3SelectorPreservesMdOutputAndStackReloadContiguity) {
  const CompilationProfile o2_profile{.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  hooks_.ApplyCompilationProfile(o2_profile);

  // Post-reload `sched2`-scheduled block containing a `smulsi3_highpart` -> `mfhi` (`reg 64`)
  // output reload (with `sched2` having interleaved `lw t0, 8(sp)` and `v1 = a2 + 1` in the
  // multiply latency shadow). `InvertScheduleBlock` must restore `mfhi` contiguously after
  // `mult` and keep the plain stack-slot input reload `lw t0` contiguous before its consumer,
  // while preserving exact `sched2` right-inverse replay.
  RtlControlFlowGraph sched2_cfg;
  sched2_cfg.pass = RtlPassKind::kSched2;
  sched2_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29};
  sched2_cfg.rpo_blocks.resize(1);
  sched2_cfg.rpo_blocks[0].id = 0;
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(parallel[ (set (reg:SI 64 hi) (truncate:SI (lshiftrt:DI (mult:DI "
      "(sign_extend:DI (reg:SI 4 a0)) (sign_extend:DI (reg:SI 5 a1))) (const_int 32)))) "
      "(clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 8))))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 3 v1) (plus:SI (reg:SI 6 a2) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 2 v0) (reg:SI 64 hi)) (expr_list:REG_DEAD (reg:SI 64 hi) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0))) "
      "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
      "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  const RtlControlFlowGraph lifted = InvertScheduleBlock(sched2_cfg, o2_profile);
  ASSERT_EQ(lifted.BlockCount(), 1u);
  ASSERT_EQ(lifted.rpo_blocks[0].instructions.size(), 7u);
  const auto& insns = lifted.rpo_blocks[0].instructions;
  auto find_substr = [&](const std::string& sub) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(sub) != std::string::npos) {
        return static_cast<int>(i);
      }
    }
    return -1;
  };
  const int mul_pos = find_substr("(mult:DI");
  const int mfhi_pos = find_substr("(set (reg:SI 2 v0) (reg:SI 64 hi))");
  const int stack_ld_pos = find_substr("(mem:SI (plus:SI (reg:SI 29 sp) (const_int 8)))");
  const int stack_use_pos = find_substr("(plus:SI (reg:SI 2 v0) (reg:SI 8 t0))");
  ASSERT_GE(mul_pos, 0);
  ASSERT_GE(mfhi_pos, 0);
  ASSERT_GE(stack_ld_pos, 0);
  ASSERT_GE(stack_use_pos, 0);
  EXPECT_EQ(mfhi_pos, mul_pos + 1);
  EXPECT_EQ(stack_ld_pos + 1, stack_use_pos);

  const gcc_harness::RightInverseResult stage_res =
      verifier_.VerifySched2StageRightInverse(sched2_cfg);
  EXPECT_TRUE(stage_res.matches) << stage_res.diff_detail;
}

TEST_F(InvertScheduleBlockTest, ReadjoinsAndPreservesCrossBankFprToGprOutputReloadContiguity) {
  // Mirrors `reload1.c:5641, 6239-6285` (`emit_reload_insns`): a cross-bank
  // `"=f"` FPR->GPR (`mfc1`) output reload `(set (reg:SF 5 a1) (reg:SF 34 $f2))`
  // carrying no `REG_DEAD $f2` was emitted immediately after its producing FP
  // arithmetic insn `(set (reg:SF 34 $f2) (mult:SF ...))` and then separated by
  // `sched2` interleaving an independent GPR arg setup into the FP latency
  // shadow. Both `ReadjoinCrossBankFprOutputReloads` and
  // `sched_model::IsAdjacentReloadContiguityPair` must reunite and preserve
  // adjacency through `SelectSched1AchievablePreimageForSched2`.
  const CompilationProfile profile{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  hooks_.ApplyCompilationProfile(profile);

  auto build_cfg = [](bool move_has_reg_dead) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.basic_block_live_at_start[0] = {16, 29, 31, 44, 46};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 34 $f2) (mult:SF (reg:SF 44 $f12) (reg:SF 46 $f14))) "
        "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SF 46 $f14) (nil)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 4 a0) (mem:SI (reg:SI 16 s0)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        move_has_reg_dead
            ? "(set (reg:SF 5 a1) (reg:SF 34 $f2)) (expr_list:REG_DEAD (reg:SF 34 $f2) (nil))"
            : "(set (reg:SF 5 a1) (reg:SF 34 $f2))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks[0].rtl_insns.back().has_explicit_call_fusage = true;
    cfg.rpo_blocks[0].rtl_insns.back().call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSf, 5)),
    };
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 16 s0) (nil)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
    return cfg;
  };

  // Positive: reload-emitted `mfc1` (no `REG_DEAD $f2`) is reunited directly
  // after `mult:SF` and survives `SelectSched1AchievablePreimageForSched2`.
  const RtlControlFlowGraph reload_cfg = build_cfg(/*move_has_reg_dead=*/false);
  const RtlControlFlowGraph lifted_reload = InvertScheduleBlock(reload_cfg, profile);
  ASSERT_EQ(lifted_reload.rpo_blocks.size(), 1u);
  const auto& reload_insns = lifted_reload.rpo_blocks[0].instructions;
  ASSERT_EQ(reload_insns.size(), 6u);
  EXPECT_NE(reload_insns[0].find("(mult:SF"), std::string::npos) << reload_insns[0];
  EXPECT_EQ(reload_insns[1], "(set (reg:SF 5 a1) (reg:SF 34 $f2))") << reload_insns[1];
  const gcc_harness::RightInverseResult pos_res =
      verifier_.VerifySched2StageRightInverse(reload_cfg);
  EXPECT_TRUE(pos_res.matches) << pos_res.diff_detail;

  // Negative: when `(set (reg:SF 5 a1) (reg:SF 34 $f2))` carries `REG_DEAD $f2`,
  // it is a pre-reload pseudo copy rather than a `reload1.c` output reload and
  // is not forcibly hoisted ahead of `(set (reg:SI 4 a0) (reg:SI 16 s0))`.
  const RtlControlFlowGraph copy_cfg = build_cfg(/*move_has_reg_dead=*/true);
  const RtlControlFlowGraph lifted_copy = InvertScheduleBlock(copy_cfg, profile);
  ASSERT_EQ(lifted_copy.rpo_blocks.size(), 1u);
  const auto& copy_insns = lifted_copy.rpo_blocks[0].instructions;
  ASSERT_EQ(copy_insns.size(), 6u);
  EXPECT_NE(copy_insns[1].find("(set (reg:SI 4 a0) (mem:SI (reg:SI 16 s0)))"), std::string::npos)
      << copy_insns[1];
  const gcc_harness::RightInverseResult neg_res = verifier_.VerifySched2StageRightInverse(copy_cfg);
  EXPECT_TRUE(neg_res.matches) << neg_res.diff_detail;
}

TEST_F(InvertScheduleBlockTest, SelectSched1AchievablePreimageHoistsDisplacedBlock0EntryArgCopy) {
  // Post-reload `sched2` on block 0 frequently interleaves prologue callee-save stores
  // (`toplev.c:3103`, `function.c:5516`) and an early body load ahead of a second
  // entry-parameter copy `(set s2 a1)` (`function.c:5129-5144`, `sched.c:3191-3215`).
  // Stage 3 `SelectSched1AchievablePreimageForSched2` must hoist `(set s2 a1)` back
  // into the block-0 entry-arg prefix while verifying bit-exact `sched2` right-inverse.
  const CompilationProfile profile{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  hooks_.ApplyCompilationProfile(profile);

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kSched2;
  cfg.rpo_blocks.resize(3);
  cfg.sideband.basic_block_live_at_start[0] = {4, 5, 17, 18, 29, 31};
  cfg.sideband.basic_block_live_at_start[1] = {3, 17, 18, 29, 31};
  cfg.sideband.basic_block_live_at_start[2] = {3, 17, 18, 29, 31};

  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].successors = {2, 1};
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 17 s1)) "
      "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 17 s1) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 31 ra))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 18 s2)) "
      "(expr_list:REG_DEAD (reg:SI 18 s2) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:HI 2 v0) (mem:HI (plus:SI (reg:SI 17 s1) (const_int 12)))) "
      "(expr_list:REG_EQUIV (mem:HI (plus:SI (reg:SI 17 s1) (const_int 12))) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 18 s2) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (const_int 0))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 2 v0) (and:SI (subreg:SI (reg:HI 2 v0) 0) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:HI 2 v0) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L0) (pc))) "
      "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");

  cfg.rpo_blocks[1].id = 1;
  cfg.rpo_blocks[1].predecessors = {0, 1};
  cfg.rpo_blocks[1].successors = {2};
  cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 1)))");

  cfg.rpo_blocks[2].id = 2;
  cfg.rpo_blocks[2].has_label = true;
  cfg.rpo_blocks[2].predecessors = {0, 1};
  cfg.rpo_blocks[2].AddPatternOnly(
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 17 s1) (reg:SI 18 s2))) "
      "(expr_list:REG_DEAD (reg:SI 17 s1) (expr_list:REG_DEAD (reg:SI 18 s2) (nil)))");
  cfg.rpo_blocks[2].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
      "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))");
  cfg.rpo_blocks[2].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  const RtlControlFlowGraph lifted = InvertScheduleBlock(cfg, profile);
  ASSERT_EQ(lifted.rpo_blocks.size(), 3u);
  const auto& b0 = lifted.rpo_blocks[0].instructions;
  ASSERT_EQ(b0.size(), 10u);
  auto idx_of = [](const std::vector<std::string>& insns, std::string_view needle) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) {
        return static_cast<int>(i);
      }
    }
    return -1;
  };
  const int s2_copy_idx = idx_of(b0, "(set (reg:SI 18 s2) (reg:SI 5 a1))");
  const int load_idx = idx_of(b0, "(mem:HI (plus:SI (reg:SI 17 s1) (const_int 12)))");
  const int sw_s2_idx = idx_of(b0, "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 24)))");
  ASSERT_GE(s2_copy_idx, 0);
  ASSERT_GE(load_idx, 0);
  ASSERT_GE(sw_s2_idx, 0);
  // Positive: displaced `(set s2 a1)` stays after prologue save `sw s2` and hoists ahead of load.
  EXPECT_LT(sw_s2_idx, s2_copy_idx);
  EXPECT_LT(s2_copy_idx, load_idx);

  const gcc_harness::RightInverseResult res = verifier_.VerifySched2StageRightInverse(cfg);
  EXPECT_TRUE(res.matches) << res.diff_detail;

  // Negative: when `-fno-schedule-insns` disables `sched1`, Stage 3 keeps the post-`sched2`
  // placement without hoisting `(set s2 a1)` ahead of the load.
  const CompilationProfile no_s1_prof{
      .optimize_level = 2, .c_flags = {"-O2", "-fno-schedule-insns", "-mips2", "-mcpu=r4000"}};
  const RtlControlFlowGraph lifted_no_s1 = InvertScheduleBlock(cfg, no_s1_prof);
  ASSERT_EQ(lifted_no_s1.rpo_blocks.size(), 3u);
  const auto& no_s1_b0 = lifted_no_s1.rpo_blocks[0].instructions;
  EXPECT_GT(idx_of(no_s1_b0, "(set (reg:SI 18 s2) (reg:SI 5 a1))"),
            idx_of(no_s1_b0, "(mem:HI (plus:SI (reg:SI 17 s1) (const_int 12)))"));
}

TEST_F(InvertScheduleBlockTest, Stage3PreimageSelectionDisablesImplicitPostCallRmwSplits) {
  // Mirrors `flow.c:2506-2515` and Stage 4's `REG_DEAD` conservation invariant:
  // when a post-call RMW `A = (set $s0 (plus:SI $s0 $v0))` has NO
  // `(REG_DEAD $s0)` note, Stage 4 keeps `$s0` as a single multi-set pseudo
  // (`reg_n_sets == 2`, `birthing_insn_p == false`), so `sched1` always places
  // `A` before a single-set post-call load `B = (set $v1 (mem:SI $s1))`
  // (`birthing_insn_p == true`). When `sched2` hoists `B` before `A` to hide
  // load latency, disabling implicit `allow_post_call_combine_regs_split` makes
  // Stage 3 reject `B; A` and un-schedule back to `A; B`. With an explicit
  // `(REG_DEAD $s0)` note on `A`, `A` is single-set (`birthing_insn_p == true`)
  // and `B; A` is already `kSched1`-achievable so Stage 3 leaves `B` before `A`.
  const CompilationProfile profile{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  hooks_.ApplyCompilationProfile(profile);

  auto make_post_sched2_cfg = [&](bool attach_rmw_dead_note) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(1);
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 16, 17, 29, 31};

    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 16 s0)) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 16 s0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 17 s1)) "
        "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 17 s1) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 31 ra))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.rtl_insns[6].has_explicit_call_fusage = true;
    b0.rtl_insns[6].call_fusage = {};
    b0.AddPatternOnly(
        "(set (reg:SI 2 v0) (mem:SI (reg:SI 2 v0))) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 3 v1) (plus:SI (reg:SI 17 s1) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))");
    b0.AddPatternOnly(
        attach_rmw_dead_note
            ? "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 2 v0))) "
              "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))"
            : "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 2 v0))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
    return cfg;
  };

  auto idx_of = [](const std::vector<std::string>& insns, std::string_view needle) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) {
        return static_cast<int>(i);
      }
    }
    return -1;
  };

  const std::string_view rmw_pat = "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 2 v0)))";
  const std::string_view chain_pat = "(set (reg:SI 3 v1) (plus:SI (reg:SI 17 s1) (const_int 1)))";

  // Positive: `sched2` hoists the 2-step `v1` chain head before `rmw` (`prio 3 > 2`);
  // without `(REG_DEAD s0)`, Stage 3 knows `rmw` is multi-set (`birthing == false`)
  // and un-schedules `rmw` back before `chain_pat`.
  const RtlControlFlowGraph pos_cfg = make_post_sched2_cfg(/*attach_rmw_dead_note=*/false);
  ASSERT_LT(idx_of(pos_cfg.rpo_blocks[0].instructions, chain_pat),
            idx_of(pos_cfg.rpo_blocks[0].instructions, rmw_pat))
      << pos_cfg.FormatSummary();
  PipelineSearchResult pos_solved;
  const RtlControlFlowGraph pos_lifted = SolveStage3ThroughSched1(pos_cfg, profile, &pos_solved);
  ASSERT_TRUE(pos_solved.ok) << pos_solved.last_conflict.reason;
  EXPECT_LT(idx_of(pos_lifted.rpo_blocks[0].instructions, rmw_pat),
            idx_of(pos_lifted.rpo_blocks[0].instructions, chain_pat))
      << pos_lifted.FormatSummary();
  const gcc_harness::RightInverseResult pos_res = verifier_.VerifySched2StageRightInverse(pos_cfg);
  EXPECT_TRUE(pos_res.matches) << pos_res.diff_detail;

  // Negative: when `rmw` carries an explicit `(REG_DEAD s0)` note, `chain; rmw`
  // is already `kSched1`-achievable, so Stage 3 leaves `chain_pat` before `rmw`.
  const RtlControlFlowGraph dead_cfg = make_post_sched2_cfg(/*attach_rmw_dead_note=*/true);
  ASSERT_LT(idx_of(dead_cfg.rpo_blocks[0].instructions, chain_pat),
            idx_of(dead_cfg.rpo_blocks[0].instructions, rmw_pat))
      << dead_cfg.FormatSummary();
  PipelineSearchResult dead_solved;
  const RtlControlFlowGraph dead_lifted = SolveStage3ThroughSched1(dead_cfg, profile, &dead_solved);
  ASSERT_TRUE(dead_solved.ok) << dead_solved.last_conflict.reason;
  EXPECT_LT(idx_of(dead_lifted.rpo_blocks[0].instructions, chain_pat),
            idx_of(dead_lifted.rpo_blocks[0].instructions, rmw_pat))
      << dead_lifted.FormatSummary();
  const gcc_harness::RightInverseResult dead_res =
      verifier_.VerifySched2StageRightInverse(dead_cfg);
  EXPECT_TRUE(dead_res.matches) << dead_res.diff_detail;
}

TEST_F(InvertScheduleBlockTest,
       SelectSched1AchievablePreimageRefinesCanonicalSeedsAcrossSunkFpConsumers) {
  // `expr.c:4027`, `sched.c:2428`: when post-reload `sched2` sinks multi-cycle
  // FP ALU consumers (`add.d`) past subsequent `l.d` loads,
  // `SelectSched1AchievablePreimageForSched2` refines canonical pre-`sched1`
  // topological seeds (`kMaxSeedRefineRounds = 4`) to recover a
  // `kSched2`-replayable, `kSched1`-achievable preimage.
  RoundTripTestCase tc;
  tc.test_name = "SyntheticFpAccumulatorSeedRefine";
  tc.function_name = "harness_func";
  tc.original_c = R"(
double harness_func(const double* p) {
  double a = p[0], b = p[1], c = p[2], d = p[3], e = p[4];
  double f = p[5], g = p[6], h = p[7], i = p[8], j = p[9];
  double s0 = (a + b) + (c + d);
  double s1 = (e + f) + (g + h);
  return (s0 + s1) + (i + j) + (a * j) + (b * i);
}
)";
  tc.options.c_flags = {"-O2", "-mips2", "-mcpu=r4000"};
  const gcc_harness::FunctionCompilationTrace trace = hooks_.TraceForwardCompilation(tc);
  const CompilationProfile& o2_prof = trace.stage0_input.profile;

  const gcc_harness::SubfunctionBoundarySnapshot* sched2_snap = nullptr;
  for (const gcc_harness::SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == gcc_harness::SubfunctionId::kScheduleBlockSched2) {
      sched2_snap = &snap;
      break;
    }
  }
  ASSERT_NE(sched2_snap, nullptr);

  // Positive (`-O2`): Stages 3..6 search reorders the post-`sched2` block into a
  // `kSched1`-achievable preimage AND passes exact `kSched2` right-inverse.
  PipelineSearchResult o2_solved;
  const RtlControlFlowGraph lifted_o2 =
      SolveStage3ThroughSched1(sched2_snap->post_state, o2_prof, &o2_solved);
  ASSERT_TRUE(o2_solved.ok) << o2_solved.last_conflict.reason;
  EXPECT_NE(lifted_o2.rpo_blocks[0].instructions,
            sched2_snap->post_state.rpo_blocks[0].instructions);
  const gcc_harness::RightInverseResult res_o2 =
      verifier_.VerifySubfunctionBoundaryRightInverse(*sched2_snap);
  EXPECT_TRUE(res_o2.matches) << res_o2.diff_detail;

  // Negative (`-fno-schedule-insns`): when `sched1` is disabled, Stages 3..6
  // does not reorder for `kSched1` and preserves the post-`sched2` block order.
  CompilationProfile no_s1_prof = o2_prof;
  no_s1_prof.c_flags.push_back("-fno-schedule-insns");
  PipelineSearchResult no_s1_solved;
  const RtlControlFlowGraph lifted_no_s1 =
      SolveStage3ThroughSched1(sched2_snap->post_state, no_s1_prof, &no_s1_solved);
  ASSERT_TRUE(no_s1_solved.ok) << no_s1_solved.last_conflict.reason;
  EXPECT_EQ(lifted_no_s1.rpo_blocks[0].instructions,
            InvertThreadPrologueAndEpilogueInsns(sched2_snap->post_state, no_s1_prof)
                .rpo_blocks[0]
                .instructions);
}

TEST_F(InvertScheduleBlockTest, SelectSched1PreimageHoistsStaleInvertedRegDeadWithTransitiveDeps) {
  // `sched.c:2872-2906, 3415-3611`: when real GCC 2.7.2 `sched2` hoists an insn
  // `i` carrying `(REG_DEAD s0)` ahead of a pure reader `j` of `s0` AND `j`'s
  // transitive `kSched2` ancestor `a` (because a post-reload spill/reload raises
  // `i`'s `kSched2` priority above `a` while `kSched1` drops the matched spill),
  // `SelectSched1AchievablePreimageForSched2` must NOT fast-path skip the block
  // even if `base_view` is trivially `kSched1`-achievable; it must lift BOTH `a`
  // and `j` ahead of `i` so `(REG_DEAD s0)` rests on the true last reader.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  hooks_.ApplyCompilationProfile(o2_prof);

  RtlControlFlowGraph pre_cfg;
  pre_cfg.pass = RtlPassKind::kGreg;
  pre_cfg.sideband.frame_size_bytes = 32;
  pre_cfg.sideband.basic_block_live_at_start[0] = {16, 17, 29, 31};
  pre_cfg.rpo_blocks.resize(1);
  pre_cfg.rpo_blocks[0].id = 0;
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 8 t0) (ashift:SI (reg:SI 17 s1) (const_int 2))) "
      "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))");
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 10 t2) (plus:SI (reg:SI 16 s0) (reg:SI 8 t0))) "
      "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 9 t1) (xor:SI (reg:SI 16 s0) (const_int 7))) "
      "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 9 t1)) "
      "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))");
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 9 t1) (reg:SI 10 t2))) "
      "(expr_list:REG_DEAD (reg:SI 9 t1) (expr_list:REG_DEAD (reg:SI 10 t2) (nil)))");
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");

  const gcc_harness::SubfunctionBoundarySnapshot snap =
      hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kScheduleBlockSched2, pre_cfg);
  ASSERT_EQ(snap.post_state.rpo_blocks.size(), 1u);

  auto find_sub = [](const std::vector<std::string>& insns, const std::string& s) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(s) != std::string::npos) {
        return static_cast<int>(i);
      }
    }
    return -1;
  };

  // Sanity check: real GCC 2.7.2 `sched2` indeed inverted `xor` (`REG_DEAD s0`)
  // ahead of `ashift` and `add`.
  ASSERT_LT(find_sub(snap.post_state.rpo_blocks[0].instructions, "(xor:SI (reg:SI 16 s0)"),
            find_sub(snap.post_state.rpo_blocks[0].instructions, "(plus:SI (reg:SI 16 s0)"))
      << snap.post_state.FormatSummary();

  // Positive (`-O2 -mips1`): Stage 3 lifts BOTH `ashift` (`a`) and `add` (`j`)
  // ahead of `xor` (`i`, `REG_DEAD s0`) AND satisfies exact `kSched2` right-inverse.
  {
    const RtlControlFlowGraph lifted = InvertScheduleBlock(snap.post_state, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    const auto& insns = lifted.rpo_blocks[0].instructions;
    const int ashift_pos = find_sub(insns, "(ashift:SI");
    const int add_pos = find_sub(insns, "(plus:SI (reg:SI 16 s0)");
    const int xor_pos = find_sub(insns, "(xor:SI (reg:SI 16 s0)");
    ASSERT_GE(ashift_pos, 0);
    ASSERT_GE(add_pos, 0);
    ASSERT_GE(xor_pos, 0);
    EXPECT_LT(ashift_pos, add_pos) << lifted.FormatSummary();
    EXPECT_LT(add_pos, xor_pos) << lifted.FormatSummary();
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative (`-fno-schedule-insns`): disabling Stage 3 `sched1` preimage
  // selection leaves the post-`sched2` inverted order (`xor_pos < add_pos`).
  {
    CompilationProfile no_s1_prof = o2_prof;
    no_s1_prof.c_flags.push_back("-fno-schedule-insns");
    const RtlControlFlowGraph lifted = InvertScheduleBlock(snap.post_state, no_s1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    const auto& insns = lifted.rpo_blocks[0].instructions;
    EXPECT_LT(find_sub(insns, "(xor:SI (reg:SI 16 s0)"),
              find_sub(insns, "(plus:SI (reg:SI 16 s0)"));
  }
}

TEST_F(InvertScheduleBlockTest,
       ReadjoinCrossBankFprOutputReloadsHoistsPrologueSavesInOrderAndInheritedReaders) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000", "-fno-schedule-insns"}, {}};
  auto find_sub = [](const std::vector<std::string>& insns, const std::string& sub) -> size_t {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(sub) != std::string::npos) {
        return i;
      }
    }
    return insns.size();
  };

  // Positive (`reload1.c:5186-5249, 5641`, `mips.c:4587, 4891`): block 0 with
  // prologue saves of `$ra` and `$s1`, plus `add.s $f0,$f0,$f30`, cross-bank
  // output reload `mfc1 s1,$f0`, and inherited FP reader `add.s $f12,$f22,$f0`
  // (followed by overwrite `li.s $f0, 0.5` before trailing `(use $f0)`).
  // GCC `sched2` interleaves `add.s $f0` with prologue saves and hoists
  // `add.s $f12` ahead of `mfc1 s1,$f0`; `InvertScheduleBlock` restores
  // prologue saves ahead of `add.s $f0` (`sw $ra < sw $s1`) and re-adjoins
  // `mfc1 s1,$f0` immediately after `add.s $f0` while passing exact right-inverse.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 80;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.saved_gpr_regnos = {17, 31};
    pre.sideband.basic_block_live_at_start[0] = {17, 29, 31, 32, 54, 62};
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 62 $f30))) "
        "(expr_list:REG_DEAD (reg:SF 62 $f30) (nil))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SF 17 s1) (reg:SF 32 $f0))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 44 $f12) (plus:SF (reg:SF 54 $f22) (reg:SF 32 $f0))) "
        "(expr_list:REG_DEAD (reg:SF 32 $f0) (expr_list:REG_DEAD (reg:SF 54 $f22) (nil)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SF 32 $f0) (const_double:SF (cc0) 0 1071644672))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 44 $f12))) "
        "(expr_list:REG_DEAD (reg:SF 44 $f12) (nil))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SF 32 $f0))");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 1u);
    const auto& post_insns = fwd.post_state.rpo_blocks[0].instructions;
    ASSERT_LT(find_sub(post_insns, "(set (reg:SF 44 $f12) (plus:SF"),
              find_sub(post_insns, "(set (reg:SF 17 s1) (reg:SF 32 $f0))"))
        << fwd.post_state.FormatSummary();

    const RtlControlFlowGraph out = InvertScheduleBlock(fwd.post_state, o2_prof);
    ASSERT_EQ(out.rpo_blocks.size(), 1u);
    const auto& insns = out.rpo_blocks[0].instructions;
    const size_t ra_pos = find_sub(insns, "(reg:SI 31 ra))");
    const size_t s1_save_pos = find_sub(insns, "(reg:SI 17 s1))");
    const size_t prod_pos = find_sub(insns, "(set (reg:SF 32 $f0) (plus:SF");
    const size_t mv_pos = find_sub(insns, "(set (reg:SF 17 s1) (reg:SF 32 $f0))");
    const size_t inh_pos = find_sub(insns, "(set (reg:SF 44 $f12) (plus:SF");
    EXPECT_LT(ra_pos, s1_save_pos) << out.FormatSummary();
    EXPECT_LT(s1_save_pos, prod_pos) << out.FormatSummary();
    EXPECT_EQ(mv_pos, prod_pos + 1) << out.FormatSummary();
    EXPECT_LT(mv_pos, inh_pos) << out.FormatSummary();

    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative: when `$f0` is NOT overwritten before `(use (reg/i:SF 32 $f0))`
  // (`$f0` remains live into the return value), `mfc1 s1,$f0` must NOT hoist
  // as a dead output-reload scratch and right-inverse stays exact.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.basic_block_live_at_start[0] = {4, 29, 31, 32, 54, 62};
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 62 $f30))) "
        "(expr_list:REG_DEAD (reg:SF 62 $f30) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 44 $f12) (plus:SF (reg:SF 54 $f22) (reg:SF 32 $f0))) "
        "(expr_list:REG_DEAD (reg:SF 54 $f22) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SF (reg:SI 4 a0)) (reg:SF 44 $f12)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SF 44 $f12) (nil)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SF 17 s1) (reg:SF 32 $f0))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SF 32 $f0))");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 1u);
    const auto& post_insns = fwd.post_state.rpo_blocks[0].instructions;
    ASSERT_LT(find_sub(post_insns, "(set (reg:SF 44 $f12)"),
              find_sub(post_insns, "(set (reg:SF 17 s1)"))
        << fwd.post_state.FormatSummary();
    const RtlControlFlowGraph out = InvertScheduleBlock(fwd.post_state, o2_prof);
    ASSERT_EQ(out.rpo_blocks.size(), 1u);
    const auto& insns = out.rpo_blocks[0].instructions;
    EXPECT_LT(find_sub(insns, "(set (reg:SF 44 $f12)"), find_sub(insns, "(set (reg:SF 17 s1)"))
        << out.FormatSummary();

    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertScheduleBlockTest, AlignEarlyReturnNoopMoveBlockForSched1VerifiesAllThreeGates) {
  // Positive (`sched.c:4803-4818`, `jump.c:308, 427-433`): in an early-return
  // conditional-branch `kSched2` block `B0 -> {B2(exit), B1(other)}` where `$f0`
  // is dead on `B1` and read by `c.eq.s` before the branch, `InvertScheduleBlock`
  // restores `(set (reg/i:SF 32 $f0) (reg:SF 32 $f0)) (REG_DEAD $f0)` before the
  // branch AND (`RunsSched1() == true`) `AlignEarlyReturnNoopMoveBlockForSched1`
  // re-aligns `B0` into `Im(F_sched1)` (hoisting `[1]` ahead of birthing `[0]`)
  // while preserving exact `kSched2` replay (`VerifySched2StageRightInverse`).
  RtlControlFlowGraph sched2_cfg;
  sched2_cfg.pass = RtlPassKind::kSched2;
  sched2_cfg.sideband.basic_block_live_at_start = {{0, {4, 44, 46}}, {1, {4}}, {2, {32}}};
  sched2_cfg.rpo_blocks.resize(3);
  sched2_cfg.rpo_blocks[0].id = 0;
  sched2_cfg.rpo_blocks[0].successors = {2, 1};
  sched2_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SF 36 $f4) (mem:SF (reg:SI 4 a0)))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14))) "
      "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_DEAD (reg:SF 46 $f14) (nil)))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 36 $f4) (plus:SF (reg:SF 36 $f4) (reg:SF 36 $f4)))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:CC_FP 67 $fcr31) (eq:CC_FP (reg:SF 32 $f0) (reg:SF 36 $f4))) "
      "(expr_list:REG_DEAD (reg:SF 36 $f4) (nil))");
  sched2_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (eq:CC_FP (reg:CC_FP 67 $fcr31) (const_int 0)) "
      "(label_ref L0) (pc))) (expr_list:REG_DEAD (reg:CC_FP 67 $fcr31) (nil))");

  sched2_cfg.rpo_blocks[1].id = 1;
  sched2_cfg.rpo_blocks[1].predecessors = {0};
  sched2_cfg.rpo_blocks[1].successors = {2};
  sched2_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg/i:SF 32 $f0) (mem:SF (plus:SI (reg:SI 4 a0) (const_int 4)))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");

  sched2_cfg.rpo_blocks[2].id = 2;
  sched2_cfg.rpo_blocks[2].has_label = true;
  sched2_cfg.rpo_blocks[2].predecessors = {0, 1};
  sched2_cfg.rpo_blocks[2].AddPatternOnly(
      "(use (reg/i:SF 32 $f0)) (expr_list:REG_DEAD (reg/i:SF 32 $f0) (nil))");

  const CompilationProfile mips1_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  PipelineSearchResult s1_solved;
  const RtlControlFlowGraph lifted_s1 = SolveStage3ThroughSched1(sched2_cfg, mips1_o2, &s1_solved);
  ASSERT_TRUE(s1_solved.ok) << s1_solved.last_conflict.reason;
  ASSERT_EQ(lifted_s1.rpo_blocks[0].instructions.size(), 6u) << lifted_s1.FormatSummary();
  EXPECT_EQ(lifted_s1.rpo_blocks[0].instructions[4],
            "(set (reg/i:SF 32 $f0) (reg:SF 32 $f0)) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil))");
  EXPECT_NE(lifted_s1.rpo_blocks[0].instructions[1].find("(plus:SF (reg:SF 36 $f4)"),
            std::string::npos)
      << lifted_s1.FormatSummary();
  EXPECT_NE(lifted_s1.rpo_blocks[0].instructions[2].find("(plus:SF (reg:SF 44 $f12)"),
            std::string::npos)
      << lifted_s1.FormatSummary();
  hooks_.ApplyCompilationProfile(mips1_o2);
  const gcc_harness::RightInverseResult res_s1 =
      verifier_.VerifySched2StageRightInverse(sched2_cfg);
  EXPECT_TRUE(res_s1.matches) << res_s1.diff_detail;

  // Negative contrast (`!RunsSched1()`): skips early-return noop alignment
  // while still restoring the noop copy and passing `VerifySched2StageRightInverse`.
  const CompilationProfile no_s1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-fno-schedule-insns", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  PipelineSearchResult no_s1_solved;
  const RtlControlFlowGraph lifted_no_s1 =
      SolveStage3ThroughSched1(sched2_cfg, no_s1, &no_s1_solved);
  ASSERT_TRUE(no_s1_solved.ok) << no_s1_solved.last_conflict.reason;
  ASSERT_EQ(lifted_no_s1.rpo_blocks[0].instructions.size(), 6u) << lifted_no_s1.FormatSummary();
  EXPECT_NE(lifted_no_s1.rpo_blocks[0].instructions[1].find("(plus:SF (reg:SF 44 $f12)"),
            std::string::npos)
      << lifted_no_s1.FormatSummary();
  hooks_.ApplyCompilationProfile(no_s1);
  const gcc_harness::RightInverseResult res_no_s1 =
      verifier_.VerifySched2StageRightInverse(sched2_cfg);
  EXPECT_TRUE(res_no_s1.matches) << res_no_s1.diff_detail;
}

TEST_F(InvertScheduleBlockTest,
       RestoreAndAlignCondExprNoopMoveForSched1RestoresDiamondCopyAndVerifiesGates) {
  // `sched.c:4803-4821`, `expr.c:5867-5908`, `jump.c:699-834`: on a `-O2 -mips1`
  // `COND_EXPR` diamond (`(x > 0) ? (unsigned)x : 0u`) where `sched2` deleted
  // the pre-branch noop copy `(set (reg:SI r) (reg:SI r)) (REG_DEAD r)` and
  // reordered the stack load of `x` across an independent store so `B0` is not
  // in `Im(F_sched1)`:
  //   - Positive (`-O2 -mips1`): `RestoreAndAlignCondExprNoopMoveForSched1`
  //     restores the deleted noop copy and aligns `B0` into `Im(F_sched1)`
  //     while passing exact `VerifySubfunctionBoundaryRightInverse`.
  //   - Negative (`-fno-schedule-insns`): does NOT insert the noop copy.
  RoundTripTestCase tc;
  tc.test_name = "SyntheticCondExprStackArgNoopCopy";
  tc.function_name = "harness_func";
  tc.original_c = R"(
struct Packet {
  unsigned int f0 : 5;
  unsigned int f1 : 6;
  int f2 : 5;
  unsigned int f3 : 16;
  int f4 : 11;
  unsigned int f5 : 10;
  unsigned int f6 : 11;
};
void harness_func(struct Packet* dst, unsigned int a, unsigned int b, int c, int d, int x) {
  dst->f0 = a;
  dst->f1 = b;
  dst->f2 = c;
  dst->f3 = (unsigned int)d;
  dst->f4 = x;
  dst->f5 = (x > 0) ? (unsigned int)x : 0u;
  dst->f6 = b * 4u;
}
)";
  tc.options.c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"};
  const gcc_harness::FunctionCompilationTrace trace = hooks_.TraceForwardCompilation(tc);
  const CompilationProfile& mips1_o2 = trace.stage0_input.profile;

  const gcc_harness::SubfunctionBoundarySnapshot* sched2_snap = nullptr;
  for (const gcc_harness::SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == gcc_harness::SubfunctionId::kScheduleBlockSched2) {
      sched2_snap = &snap;
      break;
    }
  }
  ASSERT_NE(sched2_snap, nullptr);
  ASSERT_GE(sched2_snap->post_state.rpo_blocks.size(), 3u)
      << sched2_snap->post_state.FormatSummary();

  // Positive: restores the deleted pre-branch noop copy and verifies exact `sched2` replay.
  {
    PipelineSearchResult pos_solved;
    const RtlControlFlowGraph lifted =
        SolveStage3ThroughSched1(sched2_snap->post_state, mips1_o2, &pos_solved);
    ASSERT_TRUE(pos_solved.ok) << pos_solved.last_conflict.reason;
    EXPECT_EQ(lifted.rpo_blocks[0].instructions.size(),
              InvertThreadPrologueAndEpilogueInsns(sched2_snap->post_state, mips1_o2)
                      .rpo_blocks[0]
                      .instructions.size() +
                  1)
        << lifted.FormatSummary();
    bool found_restored_noop_copy = false;
    for (const std::string& raw : lifted.rpo_blocks[0].instructions) {
      auto parsed = ParsePatternAndNotes(raw);
      if (parsed.ok() && parsed->pattern.IsSet() && parsed->pattern.SetDest().IsHardReg() &&
          parsed->pattern.SetSrc().IsHardReg() &&
          parsed->pattern.SetDest().RegNo() == parsed->pattern.SetSrc().RegNo()) {
        for (const RtlRegNote& note : parsed->reg_notes) {
          if (note.kind == RtlMachineMode::kRegDead && note.datum.IsHardReg() &&
              note.datum.RegNo() == parsed->pattern.SetDest().RegNo()) {
            found_restored_noop_copy = true;
          }
        }
      }
    }
    EXPECT_TRUE(found_restored_noop_copy) << lifted.FormatSummary();
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(*sched2_snap);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative 1 (`-fno-schedule-insns`): skips `COND_EXPR` noop alignment
  // and does not insert a noop copy into `B0`.
  {
    CompilationProfile no_s1 = mips1_o2;
    no_s1.c_flags.push_back("-fno-schedule-insns");
    PipelineSearchResult no_s1_solved;
    const RtlControlFlowGraph lifted =
        SolveStage3ThroughSched1(sched2_snap->post_state, no_s1, &no_s1_solved);
    ASSERT_TRUE(no_s1_solved.ok) << no_s1_solved.last_conflict.reason;
    EXPECT_EQ(lifted.rpo_blocks[0].instructions.size(),
              InvertThreadPrologueAndEpilogueInsns(sched2_snap->post_state, no_s1)
                  .rpo_blocks[0]
                  .instructions.size())
        << lifted.FormatSummary();
  }

  // Negative 2 (non-diamond fall-through arm): mutating `B1` so it no longer
  // unconditionally overwrites `cond_reg` suppresses noop-copy restoration.
  {
    RtlControlFlowGraph broken_diamond = sched2_snap->post_state;
    ASSERT_GE(broken_diamond.rpo_blocks.size(), 2u);
    broken_diamond.rpo_blocks[1].AddPatternOnly("(set (reg:SI 15 t7) (const_int 1))");
    std::vector<ChoicePoint> choices;
    const RtlControlFlowGraph unsched =
        InvertScheduleBlockWithChoices(broken_diamond, mips1_o2, {}, &choices);
    for (const ChoicePoint& cp : choices) {
      EXPECT_EQ(cp.debug_label.find("stage3_cond_expr_noop"), std::string::npos) << cp.debug_label;
    }
    const RtlControlFlowGraph lifted = InvertThreadPrologueAndEpilogueInsns(unsched, mips1_o2);
    ASSERT_FALSE(lifted.rpo_blocks.empty());
    EXPECT_EQ(lifted.rpo_blocks[0].instructions.size(),
              InvertThreadPrologueAndEpilogueInsns(broken_diamond, mips1_o2)
                  .rpo_blocks[0]
                  .instructions.size())
        << lifted.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest,
       SelectSched1PreimageSunkConsumerHoistAndRegDeadRepairPositiveAndNegative) {
  // `sched.c:3144-3942`: when real GCC 2.7.2 `sched2` sinks an integer load's
  // consumer past a competing FP load's consumer in a genuine post-reload block,
  // Stage 3 (`SelectSched1AchievablePreimageForSched2` +
  // `CollectSched1SunkConsumerHoistCoreOrders`) lifts a `kSched1`-achievable
  // preimage while preserving exact `VerifySubfunctionBoundaryRightInverse`
  // under `-O2` (positive), whereas `-fno-schedule-insns` leaves the `sched2`
  // order untouched (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  hooks_.ApplyCompilationProfile(o2_prof);

  RtlControlFlowGraph pre_cfg;
  pre_cfg.pass = RtlPassKind::kGreg;
  pre_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 44, 46};
  pre_cfg.rpo_blocks.resize(1);
  pre_cfg.rpo_blocks[0].id = 0;
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 34 $f2) (mem:SF (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 36 $f4) (mem:SF (reg:SI 5 a1))) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 34 $f2) (plus:SF (reg:SF 34 $f2) (reg:SF 44 $f12))) "
      "(expr_list:REG_DEAD (reg:SF 34 $f2) (expr_list:REG_DEAD (reg:SF 44 $f12) (nil)))");
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 36 $f4) (mult:SF (reg:SF 36 $f4) (reg:SF 46 $f14))) "
      "(expr_list:REG_DEAD (reg:SF 36 $f4) (expr_list:REG_DEAD (reg:SF 46 $f14) (nil)))");
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 34 $f2) (reg:SF 36 $f4))) "
      "(expr_list:REG_DEAD (reg:SF 34 $f2) (expr_list:REG_DEAD (reg:SF 36 $f4) (nil)))");
  pre_cfg.rpo_blocks[0].AddPatternOnly(
      "(use (reg/i:SF 32 $f0)) (expr_list:REG_DEAD (reg/i:SF 32 $f0) (nil))");

  const gcc_harness::SubfunctionBoundarySnapshot snap =
      hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kScheduleBlockSched2, pre_cfg);
  ASSERT_EQ(snap.post_state.rpo_blocks.size(), 1u);

  // Positive (`-O2`): Stage 3 lifts a `kSched1`-achievable preimage AND passes
  // exact `VerifySubfunctionBoundaryRightInverse`.
  {
    const RtlControlFlowGraph lifted = InvertScheduleBlock(snap.post_state, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(snap);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative (`-fno-schedule-insns`): Stage 3 skips `SelectSched1AchievablePreimageForSched2`
  // and preserves the post-`sched2` block order unchanged.
  {
    CompilationProfile no_s1_prof = o2_prof;
    no_s1_prof.c_flags.push_back("-fno-schedule-insns");
    const RtlControlFlowGraph lifted = InvertScheduleBlock(snap.post_state, no_s1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions, snap.post_state.rpo_blocks[0].instructions);
  }
}

TEST_F(InvertScheduleBlockTest, Stage3RepairsRelaxedAchievableCandidateOnSpillsWith8OutgoingArgs) {
  // Mirrors `sched.c:2872-2906, 3415-3611` + `caller-save.c:349-620`:
  // a high-pressure post-reload block with an 8-outgoing-arg call and caller-
  // saved/spilled live ranges requires Stage 3 (`TryCommitAchievableSched1Candidate`
  // + `TrySelectSched1AchievablePreimageForBlock`) to hand off relaxed-safety
  // achievable candidates to `REG_DEAD` inversion repair (while rejecting
  // unrepaired unsafe candidates) so both `kSched2` replay and `kSched1`
  // achievability succeed under `-O2` (positive), while `-fno-schedule-insns`
  // leaves the post-`sched2` block untouched (negative).
  RoundTripTestCase tc;
  tc.test_name = "TestSpills8Args";
  tc.function_name = "TestSpills8Args";
  tc.original_c = R"(
extern int Sink8(int a0, int a1, int a2, int a3, int a4, int a5, int a6, int a7);
int TestSpills8Args(const int* p) {
  int v0 = p[0] + 1;
  int v1 = p[1] + 2;
  int v2 = p[2] + 3;
  int v3 = p[3] + 4;
  int v4 = p[4] ^ 5;
  int v5 = p[5] ^ 6;
  int v6 = p[6] ^ 7;
  int v7 = p[7] ^ 8;
  int v8 = p[8] - 9;
  int v9 = p[9] - 10;
  int v10 = p[10] + 11;
  int v11 = p[11] + 12;
  int r = Sink8(v0 + v1, v2 + v3, v4 + v5, v6 + v7, v8, v9, v10, v11);
  return r + (v0 ^ v6) + (v1 ^ v7) + (v2 ^ v8) + (v3 ^ v9) + (v4 ^ v10) + (v5 ^ v11);
}
)";
  tc.options.c_flags = {"-O2", "-mips2"};
  const gcc_harness::FunctionCompilationTrace trace = hooks_.TraceForwardCompilation(tc);
  const CompilationProfile& o2_prof = trace.stage0_input.profile;

  const gcc_harness::SubfunctionBoundarySnapshot* sched2_snap = nullptr;
  for (const auto& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == gcc_harness::SubfunctionId::kScheduleBlockSched2) {
      sched2_snap = &snap;
      break;
    }
  }
  ASSERT_NE(sched2_snap, nullptr);

  // Positive (`-O2`): Stage 3 lifts a verified `kSched2` preimage matching
  // `VerifySubfunctionBoundaryRightInverse` and `VerifySched2StageRightInverse`.
  {
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(*sched2_snap);
    EXPECT_TRUE(res.matches) << res.diff_detail;
    const gcc_harness::RightInverseResult stage_res =
        verifier_.VerifySched2StageRightInverse(sched2_snap->post_state);
    EXPECT_TRUE(stage_res.matches) << stage_res.diff_detail;
  }

  // Negative (`-fno-schedule-insns -fno-schedule-insns2`): Stage 3 is a no-op
  // and keeps the post-`sched2` block order unchanged.
  {
    CompilationProfile no_sched_prof = o2_prof;
    no_sched_prof.c_flags.push_back("-fno-schedule-insns");
    no_sched_prof.c_flags.push_back("-fno-schedule-insns2");
    const RtlControlFlowGraph lifted = InvertScheduleBlock(sched2_snap->post_state, no_sched_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), sched2_snap->post_state.rpo_blocks.size());
    EXPECT_EQ(lifted.rpo_blocks[0].instructions,
              sched2_snap->post_state.rpo_blocks[0].instructions);
  }
}

TEST_F(InvertScheduleBlockTest, Stage3SinksCallerSaveRestoreBeforeFirstPostCallConsumer) {
  // Mirrors `caller-save.c:410-411, 568-615` (`restore_referenced_regs`):
  // when Stage 3 selects a `kSched1`-achievable preimage for a high-pressure
  // `-O2 -mips1` block with a caller-saved GPR restored after a call, the
  // restore load must sit immediately before its first post-call consumer.
  RoundTripTestCase tc;
  tc.test_name = "TestCallerSaveRestoreSink";
  tc.function_name = "TestCallerSaveRestoreSink";
  tc.original_c = R"(
extern int Dispatch8(int a0, int a1, int a2, int a3, int a4, int a5, int a6, int a7);
int TestCallerSaveRestoreSink(const int* in) {
  int x0 = in[0] + 10, x1 = in[1] + 20, x2 = in[2] + 30, x3 = in[3] + 40;
  int x4 = in[4] ^ 15, x5 = in[5] ^ 25, x6 = in[6] ^ 35, x7 = in[7] ^ 45;
  int x8 = in[8] - 5, x9 = in[9] - 15, x10 = in[10] - 25, x11 = in[11] - 35;
  int x12 = in[12] + 99, x13 = in[13] ^ 77;
  int res1 = Dispatch8(x0, x1, x2, x3, x4, x5, x6, x7);
  int res2 = Dispatch8(x13, x12, x11, x10, x9, x8, res1, x0 + x7);
  return res1 + res2 + (x1 ^ x12) + (x2 ^ x11) + (x3 ^ x10) + (x4 ^ x9) + (x5 ^ x8) + x6 + x13;
}
)";
  tc.options.c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"};
  const gcc_harness::FunctionCompilationTrace trace = hooks_.TraceForwardCompilation(tc);
  const CompilationProfile& prof = trace.stage0_input.profile;
  const gcc_harness::SubfunctionBoundarySnapshot* sched2_snap = nullptr;
  for (const auto& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == gcc_harness::SubfunctionId::kScheduleBlockSched2) {
      sched2_snap = &snap;
      break;
    }
  }
  ASSERT_NE(sched2_snap, nullptr);

  // Simulate post-Stage-0..2 input (notes erased by `final.c`, then reconstructed).
  RtlControlFlowGraph p2_sim = sched2_snap->post_state;
  for (RtlBasicBlock& blk : p2_sim.rpo_blocks) {
    for (std::string& s : blk.instructions) {
      auto p = ParsePatternAndNotes(s);
      if (p.ok()) {
        p->reg_notes.clear();
        s = p->ToSexprString();
      }
    }
    blk.rtl_insns.clear();
  }
  ReconstructPostDbrHardRegLivenessAndReturnUse(&p2_sim, prof);
  const RtlControlFlowGraph lifted = InvertScheduleBlock(p2_sim, prof);
  ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
  const auto& insns = lifted.rpo_blocks[0].instructions;
  int restore_idx = -1;
  int consumer_idx = -1;
  for (size_t i = 0; i < insns.size(); ++i) {
    if (insns[i].find("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))") !=
        std::string::npos) {
      restore_idx = static_cast<int>(i);
    } else if (restore_idx >= 0 &&
               insns[i].find("(set (reg:SI 3 v1) (plus:SI") != std::string::npos) {
      consumer_idx = static_cast<int>(i);
      break;
    }
  }
  ASSERT_GE(restore_idx, 0) << lifted.FormatSummary();
  ASSERT_GE(consumer_idx, 0) << lifted.FormatSummary();
  EXPECT_EQ(consumer_idx, restore_idx + 1) << "p2_sim:\n"
                                           << p2_sim.FormatSummary() << "\nlifted:\n"
                                           << lifted.FormatSummary();

  // Also test the exact post-Stage-0..2 `-Wa,-O2` form (interleaved prologue
  // `sp + -120` at index 5, `mem/u` loads, `lw $3, 72($sp)` hoisted before
  // `move $16, $2` after the first call).
  RtlControlFlowGraph p2_interleaved = p2_sim;
  p2_interleaved.rpo_blocks[0].instructions = {
      "(set (reg:SI 2 v0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
      "(set (reg:SI 3 v1) (mem/u:SI (reg:SI 2 v0)))",
      "(set (reg:SI 5 a1) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 4)))) "
      "(expr_list:REG_EQUIV (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 4))) (nil))",
      "(set (reg:SI 6 a2) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 8)))) "
      "(expr_list:REG_EQUIV (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 8))) (nil))",
      "(set (reg:SI 7 a3) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 12)))) "
      "(expr_list:REG_EQUIV (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 12))) (nil))",
      "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -120)))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 108))) (reg:SI 23 s7)) "
      "(expr_list:REG_DEAD (reg:SI 23 s7) (nil))",
      "(set (reg:SI 23 s7) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 16)))) "
      "(expr_list:REG_EQUIV (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 16))) (nil))",
      "(set (reg:SI 8 t0) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 20)))) "
      "(expr_list:REG_EQUIV (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 20))) (nil))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 96))) (reg:SI 20 s4)) "
      "(expr_list:REG_DEAD (reg:SI 20 s4) (nil))",
      "(set (reg:SI 20 s4) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 28)))) "
      "(expr_list:REG_EQUIV (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 28))) (nil))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 104))) (reg:SI 22 s6)) "
      "(expr_list:REG_DEAD (reg:SI 22 s6) (nil))",
      "(set (reg:SI 22 s6) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 36)))) "
      "(expr_list:REG_EQUIV (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 36))) (nil))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))) (reg:SI 19 s3)) "
      "(expr_list:REG_DEAD (reg:SI 19 s3) (nil))",
      "(set (reg:SI 19 s3) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 40)))) "
      "(expr_list:REG_EQUIV (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 40))) (nil))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))) (reg:SI 18 s2)) "
      "(expr_list:REG_DEAD (reg:SI 18 s2) (nil))",
      "(set (reg:SI 18 s2) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 44)))) "
      "(expr_list:REG_EQUIV (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 44))) (nil))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))) (reg:SI 17 s1)) "
      "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))",
      "(set (reg:SI 17 s1) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 48)))) "
      "(expr_list:REG_EQUIV (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 48))) (nil))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 100))) (reg:SI 21 s5)) "
      "(expr_list:REG_DEAD (reg:SI 21 s5) (nil))",
      "(set (reg:SI 21 s5) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 52)))) "
      "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 116))) (reg:SI 31 ra)) "
      "(expr_list:REG_DEAD (reg:SI 31 ra) (nil))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 112))) (reg:SI 30 $fp)) "
      "(expr_list:REG_DEAD (reg:SI 30 $fp) (nil))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) (reg:SI 16 s0)) "
      "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))",
      "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 10)))",
      "(set (reg:SI 4 a0) (reg:SI 3 v1))",
      "(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int 20))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
      "(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int 30))) "
      "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
      "(set (reg:SI 7 a3) (plus:SI (reg:SI 7 a3) (const_int 40))) "
      "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))",
      "(set (reg:SI 23 s7) (xor:SI (reg:SI 23 s7) (const_int 15))) "
      "(expr_list:REG_DEAD (reg:SI 23 s7) (nil))",
      "(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (const_int 25))) "
      "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
      "(set (reg:SI 20 s4) (xor:SI (reg:SI 20 s4) (const_int 45))) "
      "(expr_list:REG_DEAD (reg:SI 20 s4) (nil))",
      "(set (reg:SI 22 s6) (plus:SI (reg:SI 22 s6) (const_int -15))) "
      "(expr_list:REG_DEAD (reg:SI 22 s6) (nil))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 5 a1))",
      "(set (reg:SI 5 a1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))",
      "(set (reg:SI 19 s3) (plus:SI (reg:SI 19 s3) (const_int -25))) "
      "(expr_list:REG_DEAD (reg:SI 19 s3) (nil))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 6 a2))",
      "(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))",
      "(set (reg:SI 18 s2) (plus:SI (reg:SI 18 s2) (const_int -35))) "
      "(expr_list:REG_DEAD (reg:SI 18 s2) (nil))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 8 t0))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 8 t0))",
      "(set (reg:SI 8 t0) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 24)))) "
      "(expr_list:REG_EQUIV (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 24))) (nil))",
      "(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (const_int 99))) "
      "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 7 a3))",
      "(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))))",
      "(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (const_int 35))) "
      "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 8 t0))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 8 t0))",
      "(set (reg:SI 8 t0) (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 32)))) "
      "(expr_list:REG_EQUIV (mem/u:SI (plus:SI (reg:SI 2 v0) (const_int 32))) (nil))",
      "(set (reg:SI 21 s5) (xor:SI (reg:SI 21 s5) (const_int 77))) "
      "(expr_list:REG_DEAD (reg:SI 21 s5) (nil))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 23 s7))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 20 s4))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 3 v1))",
      "(set (reg:SI 30 $fp) (plus:SI (reg:SI 8 t0) (const_int -5))) "
      "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))",
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Dispatch8Args\"))) "
      "(const_int 32))) (clobber (reg:SI 31 ra)) ] )",
      "(set (reg:SI 4 a0) (reg:SI 21 s5))",
      "(set (reg:SI 5 a1) (reg:SI 17 s1))",
      "(set (reg:SI 6 a2) (reg:SI 18 s2))",
      "(set (reg:SI 7 a3) (reg:SI 19 s3))",
      "(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))",
      "(set (reg:SI 16 s0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 22 s6))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 30 $fp))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 16 s0))",
      "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 20 s4))) "
      "(expr_list:REG_DEAD (reg:SI 20 s4) (nil))",
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 3 v1)) "
      "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Dispatch8Args\"))) "
      "(const_int 32))) (clobber (reg:SI 31 ra)) ] )",
      "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 2 v0))) "
      "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
      "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))",
      "(set (reg:SI 23 s7) (xor:SI (reg:SI 23 s7) (reg:SI 22 s6))) "
      "(expr_list:REG_DEAD (reg:SI 22 s6) (nil))",
      "(set (reg:SI 5 a1) (xor:SI (reg:SI 9 t1) (reg:SI 17 s1))) "
      "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) "
      "(expr_list:REG_DEAD (reg:SI 17 s1) (nil)))",
      "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))",
      "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 5 a1))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))",
      "(set (reg:SI 6 a2) (xor:SI (reg:SI 9 t1) (reg:SI 18 s2))) "
      "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) "
      "(expr_list:REG_DEAD (reg:SI 18 s2) (nil)))",
      "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))))",
      "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 6 a2))) "
      "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))",
      "(set (reg:SI 7 a3) (xor:SI (reg:SI 9 t1) (reg:SI 19 s3))) "
      "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) "
      "(expr_list:REG_DEAD (reg:SI 19 s3) (nil)))",
      "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 7 a3))) "
      "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))",
      "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))",
      "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 23 s7))) "
      "(expr_list:REG_DEAD (reg:SI 23 s7) (nil))",
      "(set (reg:SI 2 v0) (xor:SI (reg:SI 9 t1) (reg:SI 30 $fp))) "
      "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) "
      "(expr_list:REG_DEAD (reg:SI 30 $fp) (nil)))",
      "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))))",
      "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 2 v0))) "
      "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))",
      "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 9 t1))) "
      "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (nil))",
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 21 s5))) "
      "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 21 s5) (nil)))",
      "(use (reg/i:SI 2 v0))",
  };
  p2_interleaved.rpo_blocks[0].rtl_insns.clear();
  ReconstructMissingCallFusage(&p2_interleaved, prof);
  const RtlControlFlowGraph lifted2 = InvertScheduleBlock(p2_interleaved, prof);
  const auto& insns2 = lifted2.rpo_blocks[0].instructions;
  int r2 = -1, c2 = -1;
  for (size_t i = 0; i < insns2.size(); ++i) {
    if (insns2[i].find("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))") !=
        std::string::npos) {
      r2 = static_cast<int>(i);
    } else if (r2 >= 0 && insns2[i].find("(set (reg:SI 3 v1) (plus:SI") != std::string::npos) {
      c2 = static_cast<int>(i);
      break;
    }
  }
  ASSERT_GE(r2, 0);
  ASSERT_GE(c2, 0);
  EXPECT_EQ(c2, r2 + 1) << lifted2.FormatSummary();

  // Negative: when `-fno-schedule-insns -fno-schedule-insns2` disables both
  // scheduling passes, `InvertScheduleBlock` leaves the block order unchanged
  // (so the hoisted restore load at index 59 stays separated from its consumer
  // at index 64).
  CompilationProfile no_sched_prof = prof;
  no_sched_prof.c_flags.push_back("-fno-schedule-insns");
  no_sched_prof.c_flags.push_back("-fno-schedule-insns2");
  const RtlControlFlowGraph untouched = InvertScheduleBlock(p2_interleaved, no_sched_prof);
  EXPECT_EQ(untouched.rpo_blocks[0].instructions, p2_interleaved.rpo_blocks[0].instructions);
}

TEST_F(InvertScheduleBlockTest,
       RestoreNoConflictExtendClobbersScansCalleeSavedAcrossCallWithoutDuplication) {
  // Mirrors `sched.c:2201-2234` + `config/mips/mips.h` (`CALL_USED_REGISTERS`):
  // `sched2` can hoist `(clobber (reg:DI 18 s2))` across a `CALL_INSN` because
  // `$s2/$s3` are callee-saved. `RestoreNoConflictExtendClobbers` must find that
  // existing clobber across the call instead of synthesizing a duplicate.
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto make_cfg = [&](bool use_callee_saved, bool read_before_extend) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    const std::string hi = use_callee_saved ? "(reg:SI 18 s2)" : "(reg:SI 8 t0)";
    const std::string lo = use_callee_saved ? "(reg:SI 19 s3)" : "(reg:SI 9 t1)";
    const std::string di = use_callee_saved ? "(reg:DI 18 s2)" : "(reg:DI 8 t0)";
    cfg.rpo_blocks[0].AddPatternOnly("(clobber " + di + ")");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    if (read_before_extend) {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (plus:SI " + hi + " (const_int 1)))");
    }
    cfg.rpo_blocks[0].AddPatternOnly("(set " + lo + " (reg:SI 2 v0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set " + hi + " (const_int 0))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (mem:DI (reg:SI 4 a0)) " + di + ")");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 1))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };
  auto count_clobber = [](const RtlControlFlowGraph& cfg, std::string_view needle) {
    int n = 0;
    for (const std::string& insn : cfg.rpo_blocks[0].instructions) {
      if (insn.find(needle) != std::string::npos) {
        ++n;
      }
    }
    return n;
  };

  // Positive: callee-saved `(clobber (reg:DI 18 s2))` hoisted above the call is
  // found across the `CALL_INSN`, so no duplicate clobber is synthesized.
  const RtlControlFlowGraph pos =
      InvertScheduleBlock(make_cfg(/*use_callee_saved=*/true, /*read_before_extend=*/false), prof);
  ASSERT_EQ(pos.rpo_blocks.size(), 1u);
  EXPECT_EQ(count_clobber(pos, "(clobber (reg:DI 18 s2))"), 1) << pos.FormatSummary();

  // Negative 1: call-clobbered `$t0/$t1` cannot hoist a clobber across `CALL_INSN`,
  // so the post-call extend synthesizes its own `(clobber (reg:DI 8 t0))`.
  const RtlControlFlowGraph neg_call_used =
      InvertScheduleBlock(make_cfg(/*use_callee_saved=*/false, /*read_before_extend=*/false), prof);
  ASSERT_EQ(neg_call_used.rpo_blocks.size(), 1u);
  EXPECT_EQ(count_clobber(neg_call_used, "(clobber (reg:DI 8 t0))"), 2)
      << neg_call_used.FormatSummary();

  // Negative 2: an intervening read of `$s2` blocks finding the earlier clobber,
  // so a new `(clobber (reg:DI 18 s2))` is synthesized for the post-read extend.
  const RtlControlFlowGraph neg_read =
      InvertScheduleBlock(make_cfg(/*use_callee_saved=*/true, /*read_before_extend=*/true), prof);
  ASSERT_EQ(neg_read.rpo_blocks.size(), 1u);
  EXPECT_EQ(count_clobber(neg_read, "(clobber (reg:DI 18 s2))"), 2) << neg_read.FormatSummary();
}

TEST_F(InvertScheduleBlockTest, Sched2UnschedulingNeverMutatesOrSynthesizesRegDeadNotes) {
  // Mirrors `sched.c:3415, 3764, 3941, 4825` (`reload_completed != 0`): post-reload
  // `sched2` never creates, deletes, or rewrites `REG_DEAD` notes. Stage 3 must
  // therefore leave every instruction's `REG_DEAD` multiset untouched on genuine
  // `.10.sched2` inputs (spill/cross-bank note recovery is owned by Stage 0 and
  // tested in `reconstruct_hard_reg_liveness_test.cc`).
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto verify_reg_dead_multiset_unchanged = [&](const RtlControlFlowGraph& pre) {
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, prof.c_flags);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 1u);
    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    std::vector<std::string> post_sorted = fwd.post_state.rpo_blocks[0].instructions;
    std::vector<std::string> lift_sorted = lifted.rpo_blocks[0].instructions;
    std::sort(post_sorted.begin(), post_sorted.end());
    std::sort(lift_sorted.begin(), lift_sorted.end());
    EXPECT_EQ(lift_sorted, post_sorted) << lifted.FormatSummary();

    hooks_.ApplyCompilationProfile(prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  };

  // Case 1: stack store (`mem`, `mem/s`, `mem/v`) followed by inherited reader.
  for (std::string_view mem_tag : {"mem", "mem/s", "mem/v"}) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 32;
    pre.sideband.saved_gpr_regnos = {16};
    pre.sideband.basic_block_live_at_start[0] = {4, 16, 29, 31};
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    const std::string slot =
        "(" + std::string(mem_tag) + ":SI (plus:SI (reg:SI 29 sp) (const_int 16)))";
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 3))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    pre.rpo_blocks[0].AddPatternOnly("(set " + slot + " (reg:SI 16 s0))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    verify_reg_dead_multiset_unchanged(pre);
  }

  // Case 2: cross-bank `mtc1`/`fp_op`/`mfc1` triplet with `REG_DEAD` on `mtc1`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.basic_block_live_at_start[0] = {7, 29, 31, 44};
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 36 $f4) (reg:SF 7 a3)) (expr_list:REG_DEAD (reg:SF 7 a3) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 36 $f4) (plus:SF (reg:SF 36 $f4) (reg:SF 44 $f12))) "
        "(expr_list:REG_DEAD (reg:SF 44 $f12) (nil))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SF 5 a1) (reg:SF 36 $f4))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    verify_reg_dead_multiset_unchanged(pre);
  }
}

TEST_F(InvertScheduleBlockTest,
       RepairSched2BlockReplayRecoversExactReplayAfterCallerSaveRestoreSinking) {
  // Mirrors `sched.c:schedule_block`: when heuristic caller-save restore sinking
  // displaces restores past equal-priority ALU/const insns and breaks exact
  // `kSched2` replay tie-break order, `RepairSched2BlockReplayIfBroken` repairs
  // the block so forward `kSched2` reproduces the target sequence exactly.
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kSched2;
  cfg.sideband.frame_size_bytes = 48;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 8 t0))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 9 t1))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 10 t2))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
      "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 11 t3) (const_int 7))");
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 12 t4) (const_int 11))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0))) "
      "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 9 t1))) "
      "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 10 t2))) "
      "(expr_list:REG_DEAD (reg:SI 10 t2) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 11 t3))) "
      "(expr_list:REG_DEAD (reg:SI 11 t3) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 12 t4))) "
      "(expr_list:REG_DEAD (reg:SI 12 t4) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  // Schedule forward once under real GCC `sched2` so `target_sched2` is a
  // genuine `sched2` output block.
  const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
      gcc_harness::SubfunctionId::kScheduleBlockSched2, cfg, {}, 2, prof.c_flags);
  const gcc_harness::RightInverseResult res = verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
  EXPECT_TRUE(res.matches) << res.diff_detail;

  // Negative: when `-fno-schedule-insns2` is set, `InvertScheduleBlock` does not
  // invoke `sched2` replay repair and leaves the block untouched.
  CompilationProfile no_s2 = prof;
  no_s2.c_flags.push_back("-fno-schedule-insns");
  no_s2.c_flags.push_back("-fno-schedule-insns2");
  const RtlControlFlowGraph untouched = InvertScheduleBlock(fwd.post_state, no_s2);
  EXPECT_EQ(untouched.rpo_blocks[0].instructions, fwd.post_state.rpo_blocks[0].instructions);
}

TEST_F(InvertScheduleBlockTest,
       ReadjoinsMdDiOutputReloadAndSinksJumpInputReloadAndCallerSaveChain) {
  CompilationProfile prof;
  prof.optimize_level = 2;
  prof.c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"};

  // 1. Positive (`reload1.c:6631`): `ReadjoinMdDiOutputReloads` moves the
  //    `DI` `hi/lo` output reload pair (`mfhi/mflo` + `sp` spill store) back
  //    immediately after `mult:DI` when `sched2` interleaved an independent
  //    load between them.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 6}}};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:DI 64 hi) (mult:DI (sign_extend:DI (reg:SI 4 a0)) "
        "(sign_extend:DI (reg:SI 5 a1)))) (clobber (reg:SI 66 accum)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:DI 10 t2) (reg:DI 64 hi))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 10 t2))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 6 a2) (const_int 1)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 10 t2)))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, cfg, {}, 2, prof.c_flags);
    const RtlControlFlowGraph out = InvertScheduleBlock(fwd.post_state, prof);
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(fwd).matches)
        << out.FormatSummary();
    auto idx_of = [](const std::vector<std::string>& insns, std::string_view needle) -> int {
      for (size_t i = 0; i < insns.size(); ++i) {
        if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
      }
      return -1;
    };
    const int mult_i = idx_of(out.rpo_blocks[0].instructions, "(mult:DI ");
    const int s1_i = idx_of(out.rpo_blocks[0].instructions, "(set (reg:DI 10 t2) (reg:DI 64 hi))");
    const int s2_i = idx_of(out.rpo_blocks[0].instructions, "(mem:DI (plus:SI (reg:SI 29 sp)");
    ASSERT_GE(mult_i, 0);
    EXPECT_EQ(s1_i, mult_i + 1) << out.FormatSummary();
    EXPECT_EQ(s2_i, mult_i + 2) << out.FormatSummary();
  }

  // 1b. Positive + Negative (`sched.c:3144`, `reload1.c:6631`):
  //     When `sched2` schedules an independent non-`/u` load into `(m_idx, s1_idx)`
  //     and sinks `s2` past a second `mult:DI`, `ReadjoinMdDiOutputReloads`
  //     hoists the non-`/u` load ahead of `mult:DI` so `s1` and `s2` re-adjoin
  //     without requiring a speculative `/u` flag.
  //     When the load overwrites an input of `mult:DI` (anti-dependent on
  //     `mult:DI`), it must NOT be hoisted ahead of `mult:DI`.
  {
    auto idx_of = [](const std::vector<std::string>& insns, std::string_view needle) -> int {
      for (size_t i = 0; i < insns.size(); ++i) {
        if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
      }
      return -1;
    };
    RtlControlFlowGraph pre_cfg;
    pre_cfg.pass = RtlPassKind::kSched2;
    pre_cfg.sideband.frame_size_bytes = 32;
    pre_cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 6, 7}}, {1, {4, 5, 6, 7}}, {2, {4}}};
    pre_cfg.rpo_blocks.resize(3);
    pre_cfg.rpo_blocks[0].id = 0;
    pre_cfg.rpo_blocks[0].successors = {1, 2};
    pre_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 7 a3) (const_int 0)) (label_ref L2) (pc)))");
    pre_cfg.rpo_blocks[1].id = 1;
    pre_cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 6 a2)))");
    pre_cfg.rpo_blocks[1].AddPatternOnly(
        "(parallel[ (set (reg:DI 64 hi) (mult:DI (sign_extend:DI (reg:SI 4 a0)) "
        "(sign_extend:DI (reg:SI 5 a1)))) (clobber (reg:SI 66 accum)) ] )");
    pre_cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DI 10 t2) (reg:DI 64 hi))");
    pre_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 10 t2))");
    pre_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 1)))");
    pre_cfg.rpo_blocks[1].AddPatternOnly(
        "(parallel[ (set (reg:DI 64 hi) (mult:DI (zero_extend:DI (reg:SI 8 t0)) "
        "(zero_extend:DI (reg:SI 7 a3)))) (clobber (reg:SI 66 accum)) ] )");
    pre_cfg.rpo_blocks[1].AddPatternOnly("(set (reg:DI 12 t4) (reg:DI 64 hi))");
    pre_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 10 t2) (reg:SI 12 t4)))");
    pre_cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
    pre_cfg.rpo_blocks[2].id = 2;
    pre_cfg.rpo_blocks[2].has_label = true;
    pre_cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 4 a0))");
    pre_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");

    CompilationProfile s2_only_prof;
    s2_only_prof.optimize_level = 2;
    s2_only_prof.c_flags = {"-O2", "-fno-schedule-insns", "-mips2", "-mcpu=r4000", "-Wa,-g"};
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre_cfg, {}, 2, s2_only_prof.c_flags);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 3);
    const int fwd_mult = idx_of(fwd.post_state.rpo_blocks[1].instructions, "(sign_extend:DI ");
    const int fwd_load =
        idx_of(fwd.post_state.rpo_blocks[1].instructions, "(mem:SI (reg:SI 6 a2))");
    const int fwd_s1 =
        idx_of(fwd.post_state.rpo_blocks[1].instructions, "(set (reg:DI 10 t2) (reg:DI 64 hi))");
    const int fwd_s2 =
        idx_of(fwd.post_state.rpo_blocks[1].instructions, "(mem:DI (plus:SI (reg:SI 29 sp)");
    ASSERT_LT(fwd_mult, fwd_load) << fwd.post_state.FormatSummary();
    ASSERT_LT(fwd_load, fwd_s1) << fwd.post_state.FormatSummary();
    ASSERT_GT(fwd_s2, fwd_s1 + 1) << fwd.post_state.FormatSummary();

    const RtlControlFlowGraph pos_out = InvertScheduleBlock(fwd.post_state, s2_only_prof);
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(fwd).matches)
        << pos_out.FormatSummary();
    const int pos_load = idx_of(pos_out.rpo_blocks[1].instructions, "(mem:SI (reg:SI 6 a2))");
    const int pos_mult = idx_of(pos_out.rpo_blocks[1].instructions, "(sign_extend:DI ");
    const int pos_s1 =
        idx_of(pos_out.rpo_blocks[1].instructions, "(set (reg:DI 10 t2) (reg:DI 64 hi))");
    const int pos_s2 =
        idx_of(pos_out.rpo_blocks[1].instructions, "(mem:DI (plus:SI (reg:SI 29 sp)");
    ASSERT_GE(pos_load, 0);
    ASSERT_GE(pos_mult, 0);
    EXPECT_LT(pos_load, pos_mult) << pos_out.FormatSummary();
    EXPECT_EQ(pos_s1, pos_mult + 1) << pos_out.FormatSummary();
    EXPECT_EQ(pos_s2, pos_mult + 2) << pos_out.FormatSummary();

    // Negative: when the load in `(m_idx, s1_idx)` overwrites `mult:DI`'s input
    // `$4 a0` (anti-dependent on `mult:DI`), `ReadjoinMdDiOutputReloads` must
    // not hoist it ahead of `mult:DI`.
    RtlControlFlowGraph neg_cfg = fwd.post_state;
    for (std::string& s : neg_cfg.rpo_blocks[1].instructions) {
      if (s.find("(mem:SI (reg:SI 6 a2))") != std::string::npos) {
        s = "(set (reg:SI 4 a0) (mem:SI (reg:SI 6 a2)))";
      } else if (s.find("(plus:SI (reg:SI 8 t0)") != std::string::npos) {
        s = "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))";
      }
    }
    neg_cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    const RtlControlFlowGraph neg_out = InvertScheduleBlock(neg_cfg, s2_only_prof);
    const int neg_load = idx_of(neg_out.rpo_blocks[1].instructions, "(mem:SI (reg:SI 6 a2))");
    const int neg_mult = idx_of(neg_out.rpo_blocks[1].instructions, "(sign_extend:DI ");
    ASSERT_GE(neg_load, 0);
    ASSERT_GE(neg_mult, 0);
    EXPECT_GT(neg_load, neg_mult) << neg_out.FormatSummary();
  }

  // 2. Positive + Negative (`caller-save.c:559-646` + `reload1.c:6583`):
  //    forward caller-save user hoisting resolves a dependent restore chain
  //    (`lw $6`, `lw $7`, `xor $6`, `addu $7, $7, $6`) and re-sinks a jump's
  //    stack-slot input reload immediately before the conditional jump.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 48;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {31};
    cfg.sideband.basic_block_live_at_start = {{0, {4}}, {1, {2}}, {2, {2}}};
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1, 2};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 6 a2) (xor:SI (reg:SI 6 a2) (reg:SI 2 v0)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 7 a3) (plus:SI (reg:SI 7 a3) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 7 a3))) "
        "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 8 t0) (const_int 0)) (label_ref L2) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, cfg, {}, 2, prof.c_flags);
    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, prof);
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(fwd).matches)
        << lifted.FormatSummary();

    // 3. Pure jump input reload sinking (`reload1.c:6583`) in a non-call block:
    //    `sched2` hoists `(set (reg:SI 8 t0) (mem:SI (+ sp 4)))` (a proven
    //    reload spill slot at `8k+4` with all callee-saved GPRs used) ahead of
    //    an independent ALU chain in `B1`, and `InvertScheduleBlock` re-sinks
    //    it immediately before the conditional jump.
    RtlControlFlowGraph jump_cfg;
    jump_cfg.pass = RtlPassKind::kSched2;
    jump_cfg.sideband.frame_size_bytes = 64;
    jump_cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30};
    jump_cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 6}}, {1, {4, 5}}, {2, {2}}, {3, {2}}};
    jump_cfg.rpo_blocks.resize(4);
    jump_cfg.rpo_blocks[0].id = 0;
    jump_cfg.rpo_blocks[0].successors = {1};
    jump_cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 6 a2)) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    jump_cfg.rpo_blocks[1].id = 1;
    jump_cfg.rpo_blocks[1].has_label = true;
    jump_cfg.rpo_blocks[1].successors = {2, 3};
    jump_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    jump_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 2 v0) (xor:SI (reg:SI 2 v0) (reg:SI 5 a1)))");
    jump_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))))");
    jump_cfg.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 8 t0) (const_int 0)) (label_ref L3) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    jump_cfg.rpo_blocks[2].id = 2;
    jump_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    jump_cfg.rpo_blocks[3].id = 3;
    jump_cfg.rpo_blocks[3].has_label = true;
    jump_cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const gcc_harness::SubfunctionBoundarySnapshot jfwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, jump_cfg, {}, 2, prof.c_flags);
    RtlControlFlowGraph jpost = jfwd.post_state;
    jpost.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30};
    const RtlControlFlowGraph jlifted = InvertScheduleBlock(jpost, prof);
    ASSERT_GE(jlifted.rpo_blocks[1].instructions.size(), 4u);
    const size_t jn = jlifted.rpo_blocks[1].instructions.size();
    EXPECT_NE(jlifted.rpo_blocks[1].instructions[jn - 2].find("(set (reg:SI 8 t0) (mem:SI"),
              std::string::npos)
        << jlifted.FormatSummary();
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(jfwd).matches)
        << jlifted.FormatSummary();

    // Negative: under `-O1` (no `sched2`), `InvertScheduleBlock` does not sink
    // the hoisted reload before the jump.
    CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
    const RtlControlFlowGraph untouched = InvertScheduleBlock(jpost, o1_prof);
    ASSERT_GE(untouched.rpo_blocks[1].instructions.size(), 4u);
    EXPECT_NE(untouched.rpo_blocks[1].instructions[0].find("(set (reg:SI 8 t0) (mem:SI"),
              std::string::npos)
        << untouched.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest, RestoresRoundRobinFpReloadGroupOrderWhenSched2Verified) {
  // Mirrors `reload1.c:702, 2229, 4758-4767` (`RestoreRoundRobinFpReloadGroupOrder`):
  // when `sched2` swaps two independent adjacent FP spill-register groups so
  // the higher spill reg (`$f8 = 40`) precedes the lower spill reg (`$f6 = 38`)
  // across an interleaved prologue callee-saved GPR store, Stage 3 restores the
  // `$f6` group ahead of `$f8` iff verified against exact `kSched2` replay
  // (positive), and leaves `-O1` (`!RunsSched2()`) untouched (negative).
  // Build a genuine pre-`sched2` block with `$f6` before `$f8` (on caller-saved
  // `$8 t0` / `$9 t1` so no prologue stores interleave), where `$f8`'s `div:SF`
  // has higher critical-path priority than `$f6`'s `plus:SF`, so real GCC
  // `sched2` swaps `$f8` ahead of `$f6`. Stage 3 must restore `$f6` ahead of
  // `$f8` (positive) while `-O1` leaves the block untouched (negative).
  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kGreg;
  pre.sideband.basic_block_live_at_start[0] = {8, 9, 29, 32, 34};
  pre.rpo_blocks.resize(1);
  pre.rpo_blocks[0].id = 0;
  pre.rpo_blocks[0].AddPatternOnly("(set (reg:SF 38 $f6) (reg:SF 9 t1))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 38 $f6) (plus:SF (reg:SF 38 $f6) (reg:SF 34 $f2)))");
  pre.rpo_blocks[0].AddPatternOnly("(set (reg:SF 9 t1) (reg:SF 38 $f6))");
  pre.rpo_blocks[0].AddPatternOnly("(set (reg:SF 40 $f8) (reg:SF 8 t0))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 40 $f8) (div:SF (reg:SF 40 $f8) (reg:SF 32 $f0)))");
  pre.rpo_blocks[0].AddPatternOnly("(set (reg:SF 8 t0) (reg:SF 40 $f8))");
  pre.rpo_blocks[0].AddPatternOnly("(use (reg:SF 8 t0))");
  pre.rpo_blocks[0].AddPatternOnly("(use (reg:SF 9 t1))");

  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  hooks_.ApplyCompilationProfile(o2_prof);
  const gcc_harness::SubfunctionBoundarySnapshot snap =
      hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kScheduleBlockSched2, pre);
  ASSERT_EQ(snap.post_state.rpo_blocks.size(), 1u);
  const RtlControlFlowGraph& post = snap.post_state;

  // Positive (`-O2` with `sched2`): `sched2` scheduled `$f8` (`div:SF`) ahead
  // of `$f6` (`plus:SF`), and Stage 3 restores `$f6` ahead of `$f8` while
  // verifying exact `kSched2` replay.
  {
    const auto find_pos = [](const RtlControlFlowGraph& cfg, std::string_view sub) {
      for (size_t i = 0; i < cfg.rpo_blocks[0].instructions.size(); ++i) {
        if (cfg.rpo_blocks[0].instructions[i].find(sub) != std::string::npos) {
          return i;
        }
      }
      return cfg.rpo_blocks[0].instructions.size();
    };
    ASSERT_LT(find_pos(post, "(set (reg:SF 40 $f8) (reg:SF 8 t0))"),
              find_pos(post, "(set (reg:SF 38 $f6) (reg:SF 9 t1))"))
        << post.FormatSummary();
    const RtlControlFlowGraph lifted = InvertScheduleBlock(post, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_LT(find_pos(lifted, "(set (reg:SF 38 $f6) (reg:SF 9 t1))"),
              find_pos(lifted, "(set (reg:SF 40 $f8) (reg:SF 8 t0))"))
        << lifted.FormatSummary();
    const gcc_harness::RightInverseResult res = verifier_.VerifySched2StageRightInverse(post);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative (`-O1`, `!RunsSched2()`): Stage 3 does not reorder the block.
  {
    const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
    const RtlControlFlowGraph untouched = InvertScheduleBlock(post, o1_prof);
    ASSERT_EQ(untouched.rpo_blocks.size(), 1u);
    EXPECT_EQ(untouched.rpo_blocks[0].instructions, post.rpo_blocks[0].instructions);
  }
}

TEST_F(InvertScheduleBlockTest,
       CanonicalizesAdjacentCalleeSavedMtc1AndSpillConstDoublePairsButSkipsAbiArgMoves) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto find_pos = [](const RtlControlFlowGraph& cfg, std::string_view sub) {
    for (size_t i = 0; i < cfg.rpo_blocks[0].instructions.size(); ++i) {
      if (cfg.rpo_blocks[0].instructions[i].find(sub) != std::string::npos) {
        return i;
      }
    }
    return cfg.rpo_blocks[0].instructions.size();
  };

  // Positive 1 (`reload1.c:5186-5258, 6475-6482`, `sched.c:2385-2429`): genuine GCC
  // `sched2` reorders adjacent callee-saved GPR->FPR `mtc1` input reloads when
  // `s0` is stalled on a preceding load (`$f8 = s1` scheduled ahead of
  // `$f6 = s0` for `(plus:SF $f6 $f8)`, with `$f8` inherited into a later FP
  // consumer). `InvertScheduleBlock` swaps them back into left-to-right operand
  // order (`$f6` before `$f8`) while preserving exact `kScheduleBlockSched2`
  // right-inverse.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.basic_block_live_at_start[0] = {4, 17, 29, 31};
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (reg:SI 4 a0)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SF 38 $f6) (reg:SF 16 s0))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SF 40 $f8) (reg:SF 17 s1))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 36 $f4) (plus:SF (reg:SF 38 $f6) (reg:SF 40 $f8)))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (mult:SF (reg:SF 36 $f4) (reg:SF 40 $f8)))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SF 32 $f0))");
    pre.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 1u);
    ASSERT_LT(find_pos(fwd.post_state, "(set (reg:SF 40 $f8) (reg:SF 17 s1))"),
              find_pos(fwd.post_state, "(set (reg:SF 38 $f6) (reg:SF 16 s0))"))
        << fwd.post_state.FormatSummary();

    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_LT(find_pos(lifted, "(set (reg:SF 38 $f6) (reg:SF 16 s0))"),
              find_pos(lifted, "(set (reg:SF 40 $f8) (reg:SF 17 s1))"))
        << "POST=" << fwd.post_state.FormatSummary() << "\nLIFTED=" << lifted.FormatSummary();
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative 1a: identical genuine GCC `sched2` schedule using caller-saved
  // GPR moves (`$t0`, `$t1`) with `$f8` inherited into a later consumer — these
  // are NOT callee-saved cross-bank spill reloads and must preserve their
  // scheduled order while maintaining exact right-inverse.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.basic_block_live_at_start[0] = {4, 9, 29, 31};
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SF 38 $f6) (reg:SF 8 t0))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SF 40 $f8) (reg:SF 9 t1))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 36 $f4) (plus:SF (reg:SF 38 $f6) (reg:SF 40 $f8)))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (mult:SF (reg:SF 36 $f4) (reg:SF 40 $f8)))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SF 32 $f0))");
    pre.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 1u);
    ASSERT_LT(find_pos(fwd.post_state, "(set (reg:SF 40 $f8) (reg:SF 9 t1))"),
              find_pos(fwd.post_state, "(set (reg:SF 38 $f6) (reg:SF 8 t0))"))
        << fwd.post_state.FormatSummary();

    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_LT(find_pos(lifted, "(set (reg:SF 40 $f8) (reg:SF 9 t1))"),
              find_pos(lifted, "(set (reg:SF 38 $f6) (reg:SF 8 t0))"))
        << lifted.FormatSummary();
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative 1b (`sched.c:2385-2429` `rank_for_schedule` `INSN_LUID` tie-break):
  // when neither `s0` nor `s1` is stalled, swapping `[$f8 = s1, $f6 = s0]` into
  // `[$f6 = s0, $f8 = s1]` is NOT a valid `kSched2` preimage (equal priority 9
  // breaks ties strictly by `INSN_LUID`). `InvertScheduleBlock` must NOT break
  // `kSched2` right-inverse.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.basic_block_live_at_start[0] = {16, 17, 29, 31};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SF 40 $f8) (reg:SF 17 s1))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SF 38 $f6) (reg:SF 16 s0))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 36 $f4) (plus:SF (reg:SF 38 $f6) (reg:SF 40 $f8)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (mult:SF (reg:SF 36 $f4) (reg:SF 40 $f8)))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SF 32 $f0))");
    cfg.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const RtlControlFlowGraph lifted = InvertScheduleBlock(cfg, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_LT(find_pos(lifted, "(set (reg:SF 40 $f8) (reg:SF 17 s1))"),
              find_pos(lifted, "(set (reg:SF 38 $f6) (reg:SF 16 s0))"))
        << lifted.FormatSummary();
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res = verifier_.VerifySched2StageRightInverse(cfg);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Positive 2 (`reload1.c:6475-6482`, `sched.c:2385-2429`): genuine GCC
  // `sched2` hoists an independent spill-slot input load (`$f8 = mem(sp+60)`)
  // ahead of an output-sharing `const_double` reload (`$f10`) whose WAR read
  // of `$f10` is load-stalled on `$f12 = mem(a1)` before
  // `(set $f10 (mult $f8 $f10))`. `InvertScheduleBlock` restores `const_double`
  // ahead of the spill load while preserving exact `kScheduleBlockSched2`
  // right-inverse.
  {
    auto find_blk_pos = [](const RtlBasicBlock& blk, std::string_view sub) {
      for (size_t i = 0; i < blk.instructions.size(); ++i) {
        if (blk.instructions[i].find(sub) != std::string::npos) {
          return i;
        }
      }
      return blk.instructions.size();
    };

    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 64;
    pre.sideband.saved_gpr_regnos = {31};
    pre.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31, 42, 44};
    pre.sideband.basic_block_live_at_start[1] = {5, 29, 42};
    pre.rpo_blocks.resize(2);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].successors = {1};
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SF 44 $f12)) "
        "(expr_list:REG_DEAD (reg:SF 44 $f12) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (ne (reg:SI 4 a0) (const_int 0)) (label_ref 1) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");

    pre.rpo_blocks[1].id = 1;
    pre.rpo_blocks[1].predecessors = {0};
    pre.rpo_blocks[1].has_label = true;
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SF 44 $f12) (mem:SF (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SF 36 $f4) (plus:SF (reg:SF 42 $f10) (reg:SF 44 $f12))) "
        "(expr_list:REG_DEAD (reg:SF 42 $f10) (expr_list:REG_DEAD (reg:SF 44 $f12) (nil)))");
    pre.rpo_blocks[1].AddPatternOnly("(set (reg:SF 42 $f10) (const_double:SF (cc0) 0 1070596096))");
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SF 40 $f8) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 60))))");
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SF 42 $f10) (mult:SF (reg:SF 40 $f8) (reg:SF 42 $f10))) "
        "(expr_list:REG_DEAD (reg:SF 40 $f8) (nil))");
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SF 42 $f10)) "
        "(expr_list:REG_DEAD (reg:SF 42 $f10) (nil))");
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SF 38 $f6) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 52))))");
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 38 $f6) (reg:SF 36 $f4))) "
        "(expr_list:REG_DEAD (reg:SF 38 $f6) (expr_list:REG_DEAD (reg:SF 36 $f4) (nil)))");
    pre.rpo_blocks[1].AddPatternOnly("(use (reg/i:SF 32 $f0))");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 2u);
    ASSERT_LT(find_blk_pos(fwd.post_state.rpo_blocks[1], "(set (reg:SF 40 $f8) (mem:SF"),
              find_blk_pos(fwd.post_state.rpo_blocks[1], "(const_double:SF (cc0) 0 1070596096)"))
        << fwd.post_state.FormatSummary();

    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 2u);
    EXPECT_LT(find_blk_pos(lifted.rpo_blocks[1], "(const_double:SF (cc0) 0 1070596096)"),
              find_blk_pos(lifted.rpo_blocks[1], "(set (reg:SF 40 $f8) (mem:SF"))
        << lifted.FormatSummary();
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertScheduleBlockTest, ReadjoinsSunkMfloLoOutputReloadUnlessLoClobbered) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  auto build_cfg = [](bool clobber_lo_between, bool consumer_carries_lo_dead) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    if (clobber_lo_between) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 6 a2) (reg:SI 7 a3))) "
          "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    } else {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 6 a2) (const_int 1)))");
    }
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (reg:SI 65 lo))");
    if (consumer_carries_lo_dead) {
      cfg.rpo_blocks[0].instructions.push_back(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0))) "
          "(expr_list:REG_DEAD (reg:SI 65 lo) (nil))");
    } else {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0)))");
    }
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return cfg;
  };

  // Positive (`sched.c:1685-1703`, `reload1.c:emit_reload_insns`): independent
  // insn between `mult:SI -> 65 lo` and `(set v0 (reg:SI 65 lo))` allows
  // `ReadjoinMdDiOutputReloads` to pull `mflo` back immediately after `mult:SI`.
  {
    const RtlControlFlowGraph lifted = InvertScheduleBlock(
        build_cfg(/*clobber_lo_between=*/false, /*consumer_carries_lo_dead=*/false), o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    ASSERT_GE(lifted.rpo_blocks[0].instructions.size(), 3u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[1].find("(set (reg:SI 2 v0) (reg:SI 65 lo))"),
              std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative 1: an intervening write to `65 lo` blocks hoisting `mflo` past it.
  {
    const RtlControlFlowGraph lifted = InvertScheduleBlock(
        build_cfg(/*clobber_lo_between=*/true, /*consumer_carries_lo_dead=*/false), o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    ASSERT_GE(lifted.rpo_blocks[0].instructions.size(), 3u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[2].find("(set (reg:SI 2 v0) (reg:SI 65 lo))"),
              std::string::npos)
        << lifted.FormatSummary();
  }

  // Negative 2: a subsequent `(REG_DEAD (reg:SI 65 lo))` on the consumer marks
  // `mflo` as an input reload of a `65 lo`-allocated pseudo, so it stays
  // anchored immediately before its consumer.
  {
    const RtlControlFlowGraph lifted = InvertScheduleBlock(
        build_cfg(/*clobber_lo_between=*/false, /*consumer_carries_lo_dead=*/true), o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    ASSERT_GE(lifted.rpo_blocks[0].instructions.size(), 3u);
    EXPECT_NE(lifted.rpo_blocks[0].instructions[2].find("(set (reg:SI 2 v0) (reg:SI 65 lo))"),
              std::string::npos)
        << lifted.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest,
       RestorePreSched1FlowLivenessReplacesStrictlyContainedPartialHardRegDeadNote) {
  // Mirrors `flow.c:2537` + `sched.c:2746-2753, 2888-2889` (`dead_notes`
  // conservation): when a multi-word hard reg `(reg:DI 2 v0)` has all words
  // dead at an instruction that already carries only a partial-word
  // `(REG_DEAD (reg:SI 3 v1))` note, `RestorePreSched1FlowLiveness` Step C must
  // replace the partial note with `(REG_DEAD (reg:DI 2 v0))` so `sched1` does
  // not exhaust `dead_notes` in `create_reg_dead_note`; when word 2 stays live,
  // it must keep only `(REG_DEAD (reg:SI 3 v1))`.
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-Wa,-O2"}};
  auto build_cfg = [](bool word2_stays_live) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kCombine;
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].instructions = {
        "(set (reg:DI 2 v0) (mem:DI (reg:SI 4 a0)))",
        "(set (reg:SI 72) (plus:SI (subreg:SI (reg:DI 2 v0) 1) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))",
        word2_stays_live ? "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 72) (reg:SI 2 v0)))"
                         : "(set (reg/i:SI 2 v0) (reg:SI 72))",
        "(use (reg/i:SI 2 v0))",
    };
    cfg.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    return cfg;
  };

  {
    RtlControlFlowGraph pos = build_cfg(/*word2_stays_live=*/false);
    RestorePreSched1FlowLiveness(&pos, o2_prof);
    const std::string& insn1 = pos.rpo_blocks[0].instructions[1];
    EXPECT_NE(insn1.find("(expr_list:REG_DEAD (reg:DI 2 v0)"), std::string::npos) << insn1;
    EXPECT_EQ(insn1.find("REG_DEAD (reg:SI 3 v1)"), std::string::npos) << insn1;
  }
  {
    RtlControlFlowGraph neg = build_cfg(/*word2_stays_live=*/true);
    RestorePreSched1FlowLiveness(&neg, o2_prof);
    const std::string& insn1 = neg.rpo_blocks[0].instructions[1];
    EXPECT_NE(insn1.find("REG_DEAD (reg:SI 3 v1)"), std::string::npos) << insn1;
    EXPECT_EQ(insn1.find("REG_DEAD (reg:DI 2 v0)"), std::string::npos) << insn1;
  }
}

TEST_F(InvertScheduleBlockTest, SinksPreScratchDeadChainPastMatchScratchParallelWhenVerified) {
  // Mirrors `local-alloc.c:1396-1401, 1416-1417, 2158-2182` + `mips.h:1186-1193`
  // (`SinkPreScratchDeadChainsIfVerified`): when `sched2` hoists a dead
  // lower-alloc-order chain (`$f0`) ahead of a `match_scratch` `PARALLEL`
  // (`fix_truncsfsi2` with `(clobber (reg:SF 34 $f2))` + `(clobber (reg:SI 2 v0))`)
  // while `$f0` dies before the `PARALLEL`, Stage 3 sinks the chain past the
  // `PARALLEL` iff verified under exact `kSched2` replay (positive), and leaves
  // `-O1` (`!RunsSched2()`) untouched (negative).
  const CompilationProfile mips1_o2{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips1"}};

  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kGreg;
  pre.sideband.basic_block_live_at_start[0] = {4, 16, 29, 31, 44, 46};
  pre.rpo_blocks.resize(1);
  pre.rpo_blocks[0].id = 0;
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 32 $f0) (mult:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(parallel[ (set (reg:SI 3 v1) (fix:SI (reg:SF 44 $f12))) "
      "(clobber (reg:SI 2 v0)) (clobber (reg:SF 34 $f2)) ] ) "
      "(expr_list:REG_DEAD (reg:SF 44 $f12) (expr_list:REG_UNUSED (reg:SI 2 v0) "
      "(expr_list:REG_UNUSED (reg:SF 34 $f2) (nil))))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 46 $f14))) "
      "(expr_list:REG_DEAD (reg:SF 46 $f14) (nil))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SF (reg:SI 4 a0)) (reg:SF 32 $f0)) "
      "(expr_list:REG_DEAD (reg:SF 32 $f0) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 16 s0))) "
      "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 16 s0) (nil)))");
  pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  hooks_.ApplyCompilationProfile(mips1_o2);
  const gcc_harness::SubfunctionBoundarySnapshot fwd =
      hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kScheduleBlockSched2, pre);
  ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 1u);
  const RtlControlFlowGraph& post = fwd.post_state;
  auto find_pos = [](const RtlControlFlowGraph& cfg, std::string_view sub) {
    for (size_t i = 0; i < cfg.rpo_blocks[0].instructions.size(); ++i) {
      if (cfg.rpo_blocks[0].instructions[i].find(sub) != std::string::npos) {
        return i;
      }
    }
    return cfg.rpo_blocks[0].instructions.size();
  };

  // Positive: under `-O2`, if `sched2` hoisted the `$f0` death store ahead of
  // `fix:SI`, `InvertScheduleBlock` sinks it back past `fix:SI` while
  // maintaining exact `kSched2` replay right-inverse.
  {
    const RtlControlFlowGraph lifted = InvertScheduleBlock(post, mips1_o2);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    const gcc_harness::RightInverseResult res = verifier_.VerifySched2StageRightInverse(post);
    EXPECT_TRUE(res.matches) << res.diff_detail << "\nlifted:\n" << lifted.FormatSummary();
    if (find_pos(post, "(set (mem:SF (reg:SI 4 a0))") < find_pos(post, "(fix:SI ")) {
      EXPECT_GT(find_pos(lifted, "(set (mem:SF (reg:SI 4 a0))"), find_pos(lifted, "(fix:SI "))
          << lifted.FormatSummary();
    }
  }

  // Negative: under `-O1` (`!RunsSched2()`), `SinkPreScratchDeadChainsIfVerified`
  // does not run and preserves the input order verbatim.
  {
    const RtlControlFlowGraph untouched = InvertScheduleBlock(post, o1_prof);
    ASSERT_EQ(untouched.rpo_blocks.size(), 1u);
    EXPECT_EQ(untouched.rpo_blocks[0].instructions, post.rpo_blocks[0].instructions);
  }
}

TEST_F(InvertScheduleBlockTest, AlignRestoredNoConflictRetvalNoopsForSched1PositiveAndNegative) {
  // Mirrors `sched.c:schedule_block` + `reload1.c`: after
  // `RestoreSched2PreScheduleDeletedNoopMoves` restores a synthetic
  // `(set (reg:DI dh) (reg:DI dh)) (REG_RETVAL)` no-op immediately after the last
  // `REG_NO_CONFLICT` subword set, `AlignRestoredNoConflictRetvalNoopsForSched1`
  // shifts it past an independent `argp` load when `Schedule(kSched1)` places that
  // load before `REG_RETVAL` (positive), while never moving `REG_RETVAL` past an
  // instruction that reads `dh` (negative).
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  auto find_pos = [](const RtlControlFlowGraph& cfg, std::string_view sub) {
    for (size_t i = 0; i < cfg.rpo_blocks[0].instructions.size(); ++i) {
      if (cfg.rpo_blocks[0].instructions[i].find(sub) != std::string::npos) {
        return i;
      }
    }
    return cfg.rpo_blocks[0].instructions.size();
  };

  auto build_cfg = [](bool consumer_immediately_after_subword) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 2 v0) (mem/s:SI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (subreg:SI (reg:DI 2 v0) 0) (const_int 0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 2 v0) (nil))");
    if (consumer_immediately_after_subword) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 4 a0) (plus:SI (subreg:SI (reg:DI 2 v0) 1) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:DI 2 v0) (nil))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg/i:SI 2 v0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    } else {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 4 a0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 5 a1) (plus:SI (subreg:SI (reg:DI 2 v0) 1) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:DI 2 v0) (nil))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 3 v1) (plus:SI (reg:SI 5 a1) (reg:SI 4 a0))) "
          "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg/i:SI 2 v0) (reg:SI 3 v1)) (expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    }
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  // Positive: restored `REG_RETVAL` aligns after the independent `20($sp)` load.
  {
    PipelineSearchResult pos_solved;
    const RtlControlFlowGraph lifted = SolveStage3ThroughSched1(
        build_cfg(/*consumer_immediately_after_subword=*/false), o2_prof, &pos_solved,
        /*verify_alloc_replay=*/false, /*verify_sched2_replay=*/false);
    ASSERT_TRUE(pos_solved.ok) << pos_solved.last_conflict.reason;
    const size_t rv_pos = find_pos(lifted, "REG_RETVAL");
    const size_t ld_pos = find_pos(lifted, "(const_int 20)");
    ASSERT_LT(rv_pos, lifted.rpo_blocks[0].instructions.size()) << lifted.FormatSummary();
    ASSERT_LT(ld_pos, lifted.rpo_blocks[0].instructions.size()) << lifted.FormatSummary();
    EXPECT_GT(rv_pos, ld_pos) << lifted.FormatSummary();
  }

  // Negative: when the consumer of `(reg:DI 2 v0)` immediately follows
  // `(subreg:SI (reg:DI 2 v0) 1)`, `REG_RETVAL` stays strictly before the consumer.
  {
    PipelineSearchResult neg_solved;
    const RtlControlFlowGraph lifted = SolveStage3ThroughSched1(
        build_cfg(/*consumer_immediately_after_subword=*/true), o2_prof, &neg_solved,
        /*verify_alloc_replay=*/false, /*verify_sched2_replay=*/false);
    ASSERT_TRUE(neg_solved.ok) << neg_solved.last_conflict.reason;
    const size_t rv_pos = find_pos(lifted, "REG_RETVAL");
    const size_t cons_pos = find_pos(lifted, "(plus:SI (subreg:SI (reg:DI 2 v0) 1)");
    ASSERT_LT(rv_pos, lifted.rpo_blocks[0].instructions.size()) << lifted.FormatSummary();
    ASSERT_LT(cons_pos, lifted.rpo_blocks[0].instructions.size()) << lifted.FormatSummary();
    EXPECT_LT(rv_pos, cons_pos) << lifted.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest,
       OrdersCallerSaveRestoreBeforeInputReloadAndCanonicalizesInputReloads) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto find_pos = [](const RtlControlFlowGraph& cfg, std::string_view sub) {
    for (size_t i = 0; i < cfg.rpo_blocks[0].instructions.size(); ++i) {
      if (cfg.rpo_blocks[0].instructions[i].find(sub) != std::string::npos) {
        return i;
      }
    }
    return cfg.rpo_blocks[0].instructions.size();
  };

  // Positive 1 (`reload1.c:1906, 1938, 5641`): `save_call_clobbered_regs` runs
  // strictly before `reload_as_needed`. When real `sched2` hoists caller-save
  // restore `$f4 = [sp+16]` above independent ALU insns, Stage 3 sinks `$f4`
  // back down toward its consumer `u` while stopping strictly BEFORE `u`'s
  // contiguous input reload `$f10 = [sp+20]`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.frame_size_bytes = 48;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.saved_gpr_regnos = {16, 17, 31};
    pre.sideband.basic_block_live_at_start[0] = {16, 17, 29, 31, 36, 44};
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SF 44 $f12))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SF 36 $f4))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 16 s0) (const_int 1)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 16 s0) (xor:SI (reg:SI 8 t0) (reg:SI 17 s1)))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 36 $f4) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 16))))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 36 $f4) (plus:SF (reg:SF 36 $f4) (reg:SF 42 $f10)))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 36 $f4))) "
        "(expr_list:REG_DEAD (reg:SF 36 $f4) (nil))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg:SI 16 s0))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SF 32 $f0))");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
    ASSERT_LT(find_pos(fwd.post_state, "(set (reg:SF 36 $f4) (mem:SF"),
              find_pos(fwd.post_state, "(xor:SI "))
        << fwd.post_state.FormatSummary();
    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    const size_t pos_cs = find_pos(lifted, "(set (reg:SF 36 $f4) (mem:SF");
    const size_t pos_in = find_pos(lifted, "(set (reg:SF 42 $f10) (mem:SF");
    const size_t pos_u = find_pos(lifted, "(plus:SF (reg:SF 36 $f4) (reg:SF 42 $f10))");
    EXPECT_LT(pos_cs, pos_in) << lifted.FormatSummary();
    EXPECT_LT(pos_in, pos_u) << lifted.FormatSummary();
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(fwd).matches)
        << lifted.FormatSummary();
  }

  // Positive 2 & Negative (`reload1.c:6476-6482`): when `sched2` swaps two
  // adjacent independent non-`const_double` input reloads (`$f8 = s0` and
  // `$f10 = [sp+20]`, where `l.s` has higher latency than `mtc1`) feeding
  // `(plus:SF $f8 $f10)` into reverse operand order (`$f10` before `$f8`),
  // Stage 3 canonicalizes them back to ascending operand preorder (`$f8` before
  // `$f10`), whereas a `const_double` input reload is not swapped.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.frame_size_bytes = 64;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.saved_gpr_regnos = {16, 31};
    pre.sideband.basic_block_live_at_start[0] = {4, 16, 29, 31, 36, 44};
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SF 44 $f12))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SF 36 $f4))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 36 $f4) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 16))))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SF 40 $f8) (reg:SF 16 s0))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 38 $f6) (plus:SF (reg:SF 40 $f8) (reg:SF 42 $f10)))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 38 $f6))) "
        "(expr_list:REG_DEAD (reg:SF 38 $f6) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 36 $f4))) "
        "(expr_list:REG_DEAD (reg:SF 36 $f4) (nil))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SF 32 $f0))");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
    ASSERT_LT(find_pos(fwd.post_state, "(set (reg:SF 42 $f10) (mem:SF"),
              find_pos(fwd.post_state, "(set (reg:SF 40 $f8) (reg:SF 16 s0))"))
        << fwd.post_state.FormatSummary();
    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_LT(find_pos(lifted, "(set (reg:SF 40 $f8) (reg:SF 16 s0))"),
              find_pos(lifted, "(set (reg:SF 42 $f10) (mem:SF"))
        << lifted.FormatSummary();
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(fwd).matches)
        << lifted.FormatSummary();

    // Negative: when the second operand reload (`$f10`) is a `const_double`
    // placed ahead of `$f8 = [sp+20]`, Stage 3 does NOT swap the `const_double`
    // reload behind the stack load.
    RtlControlFlowGraph neg_pre = pre;
    neg_pre.rpo_blocks[0].instructions.clear();
    neg_pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SF 44 $f12))");
    neg_pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SF 36 $f4))");
    neg_pre.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SF 32 $f0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    neg_pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 36 $f4) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 16))))");
    neg_pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 42 $f10) (const_double:SF (cc0) 0 1070596096))");
    neg_pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 40 $f8) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))))");
    neg_pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 38 $f6) (plus:SF (reg:SF 40 $f8) (reg:SF 42 $f10)))");
    neg_pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 38 $f6))) "
        "(expr_list:REG_DEAD (reg:SF 38 $f6) (nil))");
    neg_pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 36 $f4))) "
        "(expr_list:REG_DEAD (reg:SF 36 $f4) (nil))");
    neg_pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SF 32 $f0))");
    const gcc_harness::SubfunctionBoundarySnapshot neg_fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, neg_pre, {}, 2, o2_prof.c_flags);
    const RtlControlFlowGraph neg_lifted = InvertScheduleBlock(neg_fwd.post_state, o2_prof);
    ASSERT_EQ(neg_lifted.rpo_blocks.size(), 1u);
    EXPECT_LT(find_pos(neg_lifted, "(const_double:SF"),
              find_pos(neg_lifted, "(set (reg:SF 40 $f8) (mem:SF"))
        << neg_lifted.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest, RepairSched2PreservesTrailingNoopSelfMoveUnderO1Sched2) {
  // `-O1 -fschedule-insns2`: `flags.RunsSched1()` is false while
  // `flags.RunsSched2()` is true. `InvertScheduleBlock` must still populate
  // `pre_unsched_cfg` and verify/repair `kSched2` replay, and must NEVER place
  // a post-reload no-op self-move (`sched.c:4803-4818`,
  // `rtx_equal_function_value_matters == 0`) at `pos < n - 1` where GCC would
  // delete it.
  CompilationProfile o1_s2_prof;
  o1_s2_prof.optimize_level = 1;
  o1_s2_prof.c_flags = {"-O1", "-fschedule-insns2", "-mips2", "-mcpu=r4000"};

  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kSched2;
  pre.sideband.frame_size_bytes = 32;
  pre.sideband.basic_block_live_at_start = {{0, {4, 5}}};
  pre.rpo_blocks.resize(1);
  pre.rpo_blocks[0].id = 0;
  pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))");
  pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 3)))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
      "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))");
  pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 4 a0))");

  const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
      gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 1, o1_s2_prof.c_flags);
  const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o1_s2_prof);
  ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
  ASSERT_FALSE(lifted.rpo_blocks[0].instructions.empty());
  EXPECT_EQ(lifted.rpo_blocks[0].instructions.back(), "(set (reg:SI 4 a0) (reg:SI 4 a0))")
      << lifted.FormatSummary();

  hooks_.ApplyCompilationProfile(o1_s2_prof);
  const gcc_harness::RightInverseResult res =
      verifier_.VerifySched2StageRightInverse(fwd.post_state);
  EXPECT_TRUE(res.matches) << res.diff_detail;
}

TEST_F(InvertScheduleBlockTest,
       UnscheduleSched2WithModelAdjacentPairContractsCallerSaveRestoreWithConsumer) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto find_pos = [](const RtlControlFlowGraph& cfg, std::string_view sub) {
    for (size_t i = 0; i < cfg.rpo_blocks[0].instructions.size(); ++i) {
      if (cfg.rpo_blocks[0].instructions[i].find(sub) != std::string::npos) {
        return i;
      }
    }
    return cfg.rpo_blocks[0].instructions.size();
  };

  // Positive (`reload1.c:1906, 1938`, `caller-save.c:411, 573-624`):
  // After a call, GCC `sched2` splits a caller-save restore (`$t0 = mem[24($sp)]`)
  // from its first consumer (`$v0 = $t0 + $s1`) by interleaving an independent
  // loop increment (`$s0 = $s0 + 1`) into the load latency slot.
  // `UnscheduleSched2WithModel` encodes `(restore, consumer)` via
  // `sched_model::AdjacentPair` supernode contraction so the restore stays
  // immediately adjacent to its consumer while preserving exact right-inverse.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 48;
    pre.sideband.saved_gpr_regnos = {16, 17, 31};
    pre.sideband.basic_block_live_at_start[0] = {4, 16, 17, 29, 31};
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -48)))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 31 ra))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 17 s1))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 16 s0))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 7)))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 8 t0))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 17 s1) (plus:SI (reg:SI 8 t0) (reg:SI 17 s1)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 1)))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1)))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 1u);
    const size_t fwd_restore = find_pos(
        fwd.post_state, "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    const size_t fwd_inc =
        find_pos(fwd.post_state, "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 1)))");
    const size_t fwd_consumer =
        find_pos(fwd.post_state, "(set (reg:SI 17 s1) (plus:SI (reg:SI 8 t0) (reg:SI 17 s1)))");
    ASSERT_LT(fwd_restore, fwd_inc) << fwd.post_state.FormatSummary();
    ASSERT_LT(fwd_inc, fwd_consumer) << fwd.post_state.FormatSummary();

    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    const size_t lift_restore =
        find_pos(lifted, "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    const size_t lift_consumer =
        find_pos(lifted, "(set (reg:SI 17 s1) (plus:SI (reg:SI 8 t0) (reg:SI 17 s1)))");
    EXPECT_EQ(lift_restore + 1, lift_consumer) << lifted.FormatSummary();

    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative: when the post-call load is a regular non-caller-save memory load
  // `(mem:SI (reg:SI 18 s2))` (NOT from a caller-save stack slot), `sched1`
  // itself hoists the load ahead of the independent ALU op, so Stage 3 keeps
  // the `sched1`-achievable interleaved order (`load`, `inc`, `consumer`) while
  // preserving exact right-inverse.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 48;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 31};
    pre.sideband.basic_block_live_at_start[0] = {4, 16, 17, 18, 29, 31};
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -48)))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 31 ra))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 18 s2))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 17 s1))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 16 s0))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 18 s2)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 1)))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 17 s1) (plus:SI (reg:SI 8 t0) (reg:SI 17 s1)))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1)))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    const size_t lift_load = find_pos(lifted, "(set (reg:SI 8 t0) (mem:SI (reg:SI 18 s2)))");
    const size_t lift_inc =
        find_pos(lifted, "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (const_int 1)))");
    const size_t lift_consumer =
        find_pos(lifted, "(set (reg:SI 17 s1) (plus:SI (reg:SI 8 t0) (reg:SI 17 s1)))");
    EXPECT_LT(lift_load, lift_inc) << lifted.FormatSummary();
    EXPECT_LT(lift_inc, lift_consumer) << lifted.FormatSummary();

    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertScheduleBlockTest, UnscheduleSched1WithModelPreservesCallReturnCopyAndJumpTail) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto find_pos = [](const RtlControlFlowGraph& cfg, std::string_view sub) {
    for (size_t i = 0; i < cfg.rpo_blocks[0].instructions.size(); ++i) {
      if (cfg.rpo_blocks[0].instructions[i].find(sub) != std::string::npos) {
        return i;
      }
    }
    return cfg.rpo_blocks[0].instructions.size();
  };

  // Positive (`calls.c:2039, 2114`, `flow.c:447-452`): `UnscheduleSched1WithModel`
  // anchors the post-call `$v0` return-value copy immediately after the `CALL_INSN`,
  // preserves the terminating conditional `JUMP_INSN` at the block tail, and
  // maintains exact `kScheduleBlockSched1` right-inverse.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.sideband.max_regno = 76;
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {74, 29, 31};
    pre.rpo_blocks.resize(2);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].successors = {1};
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 73) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"probe\"))) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] )");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 74) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 75) (mem:SI (reg:SI 72))) (expr_list:REG_DEAD (reg:SI 72) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 74) (plus:SI (reg:SI 74) (reg:SI 75))) "
        "(expr_list:REG_DEAD (reg:SI 75) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (ne (reg:SI 74) (reg:SI 73)) (label_ref 1) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 73) (nil))");
    pre.rpo_blocks[1].id = 1;
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (reg:SI 74)) (expr_list:REG_DEAD (reg:SI 74) (nil))");
    pre.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched1, pre, {}, 2, o2_prof.c_flags);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 2u);
    // Verify GCC hoisted the independent load ahead of the `$v0` copy after the call.
    ASSERT_LT(find_pos(fwd.post_state, "(set (reg:SI 75) (mem:SI (reg:SI 72)))"),
              find_pos(fwd.post_state, "(set (reg:SI 74) (reg:SI 2 v0))"))
        << fwd.post_state.FormatSummary();

    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 2u);
    EXPECT_EQ(lifted.pass, RtlPassKind::kCombine);
    const size_t call_pos = find_pos(lifted, "(call (mem:SI (symbol_ref:SI (\"probe\")))");
    const size_t copy_pos = find_pos(lifted, "(set (reg:SI 74) (reg:SI 2 v0))");
    EXPECT_EQ(call_pos + 1, copy_pos) << lifted.FormatSummary();
    EXPECT_NE(lifted.rpo_blocks[0].instructions.back().find("(set (pc) (if_then_else"),
              std::string::npos)
        << lifted.FormatSummary();

    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative: when an independent consumer reads `$v0` directly before the copy,
  // `UnscheduleSched1WithModel` must NOT violate data dependencies or right-inverse.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.sideband.max_regno = 76;
    pre.sideband.basic_block_live_at_start[0] = {4, 29, 31};
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"probe\"))) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] )");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 1)))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 74) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 75) (mem:SI (reg:SI 72))) (expr_list:REG_DEAD (reg:SI 72) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 74) (reg:SI 75))) "
        "(expr_list:REG_DEAD (reg:SI 74) (expr_list:REG_DEAD (reg:SI 75) (nil)))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched1, pre, {}, 2, o2_prof.c_flags);
    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    EXPECT_LT(find_pos(lifted, "(plus:SI (reg:SI 2 v0) (const_int 1))"),
              find_pos(lifted, "(set (reg:SI 74) (reg:SI 2 v0))"))
        << lifted.FormatSummary();

    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertScheduleBlockTest,
       UnscheduleSched1WithModelRelocatesRegDeadNotesAcrossReorderedReaders) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto find_pos = [](const RtlBasicBlock& blk, std::string_view sub) {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(sub) != std::string::npos) {
        return i;
      }
    }
    return blk.instructions.size();
  };

  // Positive (`sched.c:3559-3609, 3764-3882`): when `UnscheduleSched1WithModel`
  // reorders two independent readers of `(reg:SF 75)` so the post-`sched1` last
  // reader (which carried `REG_DEAD (reg:SF 75)`) now precedes another reader
  // of `(reg:SF 75)`, `RestorePreSched1FlowLiveness` preserves the death across
  // Step B and relocates `REG_DEAD` onto the new last reader so Stage 6
  // right-inverse replay succeeds bit-exact.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.sideband.max_regno = 82;
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 73) (reg:SF 5 a1)) (expr_list:REG_DEAD (reg:SF 5 a1) (nil))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SF 75) (mem:SF (reg:SI 72)))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 76) (mem:SF (plus:SI (reg:SI 72) (const_int 4))))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SF (plus:SI (reg:SI 72) (const_int 8))) "
        "(reg:SF 75)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 77) (mult:SF (reg:SF 75) (reg:SF 76))) "
        "(expr_list:REG_DEAD (reg:SF 76) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 78) (plus:SF (reg:SF 75) (reg:SF 73))) "
        "(expr_list:REG_DEAD (reg:SF 75) (expr_list:REG_DEAD (reg:SF 73) (nil)))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 77) (reg:SF 78))) "
        "(expr_list:REG_DEAD (reg:SF 77) (expr_list:REG_DEAD (reg:SF 78) (nil)))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SF 32 $f0))");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched1, pre, {}, 2, o2_prof.c_flags);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 1u);
    const RtlBasicBlock& post_blk = fwd.post_state.rpo_blocks[0];
    const size_t fwd_store =
        find_pos(post_blk, "(set (mem:SF (plus:SI (reg:SI 72) (const_int 8)))");
    const size_t fwd_add =
        find_pos(post_blk, "(set (reg:SF 78) (plus:SF (reg:SF 75) (reg:SF 73)))");
    ASSERT_LT(fwd_add, fwd_store) << fwd.post_state.FormatSummary();
    ASSERT_NE(post_blk.instructions[fwd_store].find("REG_DEAD (reg:SF 75)"), std::string::npos)
        << fwd.post_state.FormatSummary();

    RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    RestorePreSched1FlowLiveness(&lifted, o2_prof);
    const RtlBasicBlock& lift_blk = lifted.rpo_blocks[0];
    const size_t lift_store =
        find_pos(lift_blk, "(set (mem:SF (plus:SI (reg:SI 72) (const_int 8)))");
    const size_t lift_add =
        find_pos(lift_blk, "(set (reg:SF 78) (plus:SF (reg:SF 75) (reg:SF 73)))");
    const size_t lift_mult =
        find_pos(lift_blk, "(set (reg:SF 77) (mult:SF (reg:SF 75) (reg:SF 76)))");
    const size_t last_reader = std::max(lift_add, lift_mult);
    const size_t mid_reader = std::min(lift_add, lift_mult);
    ASSERT_LT(lift_store, last_reader) << lifted.FormatSummary();
    EXPECT_EQ(lift_blk.instructions[lift_store].find("REG_DEAD (reg:SF 75)"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_EQ(lift_blk.instructions[mid_reader].find("REG_DEAD (reg:SF 75)"), std::string::npos)
        << lifted.FormatSummary();
    EXPECT_NE(lift_blk.instructions[last_reader].find("REG_DEAD (reg:SF 75)"), std::string::npos)
        << lifted.FormatSummary();
    ctx_.BeginFunction("harness_reloc_pos");
    hooks_.ApplyCompilationProfile(o2_prof);
    regclass_init();
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySched1StageRightInverse(fwd.post_state, lifted);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative: when `(reg:SF 75)` is live-out into successor block 1, neither
  // reader in block 0 may receive a bogus `REG_DEAD (reg:SF 75)` after
  // unscheduling, and block 1 retains the sole `REG_DEAD (reg:SF 75)`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched;
    pre.sideband.max_regno = 82;
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {75, 77, 78, 29, 31};
    pre.rpo_blocks.resize(2);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].successors = {1};
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 72) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 73) (reg:SF 5 a1)) (expr_list:REG_DEAD (reg:SF 5 a1) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 74) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SF 75) (mem:SF (reg:SI 72)))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 76) (mem:SF (plus:SI (reg:SI 72) (const_int 4))))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SF (plus:SI (reg:SI 72) (const_int 8))) "
        "(reg:SF 75)) (expr_list:REG_DEAD (reg:SI 72) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 77) (mult:SF (reg:SF 75) (reg:SF 76))) "
        "(expr_list:REG_DEAD (reg:SF 76) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SF 78) (plus:SF (reg:SF 75) (reg:SF 73))) "
        "(expr_list:REG_DEAD (reg:SF 73) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (ne (reg:SI 74) (const_int 0)) (label_ref 1) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 74) (nil))");
    pre.rpo_blocks[1].id = 1;
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SF 79) (plus:SF (reg:SF 77) (reg:SF 78))) "
        "(expr_list:REG_DEAD (reg:SF 77) (expr_list:REG_DEAD (reg:SF 78) (nil)))");
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 79) (reg:SF 75))) "
        "(expr_list:REG_DEAD (reg:SF 79) (expr_list:REG_DEAD (reg:SF 75) (nil)))");
    pre.rpo_blocks[1].AddPatternOnly("(use (reg/i:SF 32 $f0))");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched1, pre, {}, 2, o2_prof.c_flags);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 2u);

    RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 2u);
    for (const std::string& insn : lifted.rpo_blocks[0].instructions) {
      EXPECT_EQ(insn.find("REG_DEAD (reg:SF 75)"), std::string::npos) << lifted.FormatSummary();
    }
    EXPECT_NE(lifted.rpo_blocks[1].instructions[1].find("REG_DEAD (reg:SF 75)"), std::string::npos)
        << lifted.FormatSummary();

    RestorePreSched1FlowLiveness(&lifted, o2_prof);
    ctx_.BeginFunction("harness_reloc_neg");
    hooks_.ApplyCompilationProfile(o2_prof);
    regclass_init();
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySched1StageRightInverse(fwd.post_state, lifted);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertScheduleBlockTest,
       RestoreAdjacentInputReloadOperandOrderCanonicalizesSiblingSpillLoads) {
  const CompilationProfile mips1_prof{.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  auto find_pos = [](const RtlBasicBlock& blk, std::string_view sub) {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(sub) != std::string::npos) {
        return i;
      }
    }
    return blk.instructions.size();
  };

  // Positive (`reload1.c:6478-6482`): exhaust all callee-saved GPRs
  // (`{16..23, 30, 31}`) so `ClassifyPostReloadFrameSlots` proves big-endian
  // reload spill slots `{28, 36, 44}` (and excludes unstored `sp + 20`).
  // In block 1, Group A combines unstored `t3 = mem(sp + 20)` with proven
  // `t2 = mem(sp + 44)` feeding `plus(t2, t3)` (so `UnscheduleSched2WithModel`'s
  // whole-block `include_sibling_swaps=true` candidate is rejected by
  // `PreservesPostReloadOrderSafety` and falls back to `include_sibling_swaps=false`,
  // leaving `[t3, t2]` AND `[t1, t0]` unswapped). Then
  // `RestoreAdjacentInputReloadOperandOrder` runs per-pair: it skips `[t3, t2]`
  // (`20` not in `proven_reload_spill_offsets`) and itself performs the verified
  // `[t1, t0] -> [t0, t1]` swap on Group B (`{28, 36}`).
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 48;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {6, 7, 16, 17, 18, 19, 20, 21, 29, 31};
    pre.rpo_blocks.resize(2);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].successors = {1};
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 5 a1)) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 19 s3))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (ne (reg:SI 19 s3) (const_int 0)) (label_ref 1) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 19 s3) (nil))");
    pre.rpo_blocks[1].id = 1;
    pre.rpo_blocks[1].predecessors = {0};
    pre.rpo_blocks[1].has_label = true;
    // Group B: load-stalled `t0` causes GCC `sched2` to hoist proven
    // `t1 = mem(sp + 36)` ahead of proven `t0 = mem(sp + 28)`.
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 8 t0) (mem:SI (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 16 s0) (xor:SI (reg:SI 8 t0) (reg:SI 18 s2))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 18 s2) (nil)))");
    pre.rpo_blocks[1].AddPatternOnly("(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (const_int 3)))");
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 2 v0) (xor:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))");
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 17 s1))) "
        "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))");
    // Group A (chained after `v0` so `t2` sits immediately before `plus(t2, t3)`
    // in `fwd.post_state`): `s4 = xor(t2, v0)` WAR-stalls proven
    // `t2 = mem(sp + 44)` while unstored `t3 = mem(sp + 20)` hoists ahead.
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 10 t2) (mem:SI (reg:SI 7 a3))) "
        "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 20 s4) (xor:SI (reg:SI 10 t2) (reg:SI 2 v0))) "
        "(expr_list:REG_DEAD (reg:SI 10 t2) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))");
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 19 s3) (plus:SI (reg:SI 10 t2) (reg:SI 11 t3))) "
        "(expr_list:REG_DEAD (reg:SI 10 t2) (expr_list:REG_DEAD (reg:SI 11 t3) (nil)))");
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 19 s3) (reg:SI 20 s4))) "
        "(expr_list:REG_DEAD (reg:SI 19 s3) (expr_list:REG_DEAD (reg:SI 20 s4) (nil)))");
    pre.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, mips1_prof.c_flags);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 2u);
    const RtlBasicBlock& post_blk = fwd.post_state.rpo_blocks[1];
    const size_t post_t3 =
        find_pos(post_blk, "(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    const size_t post_t2 =
        find_pos(post_blk, "(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    const size_t post_plus =
        find_pos(post_blk, "(set (reg:SI 19 s3) (plus:SI (reg:SI 10 t2) (reg:SI 11 t3)))");
    ASSERT_LT(post_t3, post_t2) << fwd.post_state.FormatSummary();
    ASSERT_EQ(post_t2 + 1, post_plus) << fwd.post_state.FormatSummary();
    ASSERT_LT(
        find_pos(post_blk, "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))"),
        find_pos(post_blk, "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))"))
        << fwd.post_state.FormatSummary();

    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, mips1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 2u);
    const RtlBasicBlock& lift_blk = lifted.rpo_blocks[1];
    const size_t lift_t3 =
        find_pos(lift_blk, "(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    const size_t lift_t2 =
        find_pos(lift_blk, "(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    const size_t lift_t0 =
        find_pos(lift_blk, "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    const size_t lift_t1 =
        find_pos(lift_blk, "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    const size_t lift_xor =
        find_pos(lift_blk, "(set (reg:SI 2 v0) (xor:SI (reg:SI 8 t0) (reg:SI 9 t1)))");
    // Group A stays `[t3, t2]` (proving `UnscheduleSched2WithModel`'s whole-block
    // `include_sibling_swaps=true` was rejected by `PreservesPostReloadOrderSafety`),
    // while Group B is swapped to `[t0, t1, xor(t0, t1)]` specifically by
    // `RestoreAdjacentInputReloadOperandOrder`.
    EXPECT_LT(lift_t3, lift_t2) << lifted.FormatSummary();
    EXPECT_EQ(lift_t0 + 1, lift_t1) << lifted.FormatSummary();
    EXPECT_EQ(lift_t1 + 1, lift_xor) << lifted.FormatSummary();

    hooks_.ApplyCompilationProfile(mips1_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative: exhaust all callee-saved GPRs (`{16..23, 30, 31}`) so `{28, 36}`
  // are proven big-endian spill slots, and keep both spill loads in block 1
  // unstalled so GCC `sched2` selects `[t1, t0]` by `INSN_LUID` tie-break
  // (`sched.c:2385-2429`). `RestoreAdjacentInputReloadOperandOrder` evaluates
  // the `[t1, t0] -> [t0, t1]` swap, rejects it via forward `kSched2` replay,
  // and preserves exact right-inverse.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 48;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 7, 16, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {16, 29, 31};
    pre.rpo_blocks.resize(2);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].successors = {1};
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 5 a1)) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (ne (reg:SI 7 a3) (const_int 0)) (label_ref 1) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
    pre.rpo_blocks[1].id = 1;
    pre.rpo_blocks[1].predecessors = {0};
    pre.rpo_blocks[1].has_label = true;
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))");
    pre.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, mips1_prof.c_flags);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 2u);
    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, mips1_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 2u);
    EXPECT_LT(find_pos(lifted.rpo_blocks[1],
                       "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))"),
              find_pos(lifted.rpo_blocks[1],
                       "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))"))
        << lifted.FormatSummary();

    hooks_.ApplyCompilationProfile(mips1_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertScheduleBlockTest, Sched2NoopMovesRestoresLoopArgSelfMoveAndMatchesForwardPass) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-Wa,-g"}, {}};
  const std::string expected_arg_noop_move =
      "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))";

  RtlControlFlowGraph o2_cfg;
  o2_cfg.pass = RtlPassKind::kSched2;
  o2_cfg.sideband.is_leaf_function = true;
  o2_cfg.sideband.basic_block_live_at_start = {
      {0, {4, 29, 31}}, {1, {3, 4, 29, 31}}, {2, {3, 4, 29, 31}}};
  o2_cfg.rpo_blocks.resize(3);
  o2_cfg.rpo_blocks[0].id = 0;
  o2_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (const_int 0))");
  o2_cfg.rpo_blocks[0].successors = {1};

  o2_cfg.rpo_blocks[1].id = 1;
  o2_cfg.rpo_blocks[1].has_label = true;
  o2_cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 1)))");
  o2_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (pc) (if_then_else (ne:SI (reg:SI 3 v1) (reg:SI 4 a0)) (label_ref L0) (pc)))");
  o2_cfg.rpo_blocks[1].predecessors = {0, 1};
  o2_cfg.rpo_blocks[1].successors = {1, 2};

  o2_cfg.rpo_blocks[2].id = 2;
  o2_cfg.rpo_blocks[2].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 3 v1))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))");
  o2_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
  o2_cfg.rpo_blocks[2].predecessors = {1};

  const RtlControlFlowGraph orig_o2_cfg = o2_cfg;
  RestoreSched2DeletedNoopMoves(&o2_cfg, o2_prof);
  ASSERT_EQ(o2_cfg.rpo_blocks[0].instructions.size(), 2u);
  EXPECT_EQ(o2_cfg.rpo_blocks[0].instructions[0], expected_arg_noop_move);
  RestoreSched2DeletedNoopMoves(&o2_cfg, o2_prof);
  EXPECT_EQ(o2_cfg.rpo_blocks[0].instructions.size(), 2u);

  const gcc_harness::SubfunctionBoundarySnapshot sched2_snap = hooks_.ExecuteSubfunctionBoundary(
      gcc_harness::SubfunctionId::kScheduleBlockSched2, o2_cfg, {}, o2_prof.optimize_level,
      o2_prof.c_flags, o2_prof.gp_symbol_sizes);
  ASSERT_EQ(sched2_snap.post_state.rpo_blocks.size(), orig_o2_cfg.rpo_blocks.size());
  EXPECT_EQ(sched2_snap.post_state.rpo_blocks[0].instructions,
            orig_o2_cfg.rpo_blocks[0].instructions);
}

TEST_F(InvertScheduleBlockTest, RestoresPreScheduleNonEntryCallArgSelfMovesAndMatchesSched2) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-Wa,-g"}, {}};

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kSched2;
  cfg.sideband.is_leaf_function = false;
  cfg.sideband.saved_gpr_regnos = {31};
  cfg.sideband.frame_size_bytes = 24;
  cfg.sideband.outgoing_args_size = 16;
  cfg.sideband.basic_block_live_at_start[0] = {5, 29, 31};
  cfg.sideband.basic_block_live_at_start[1] = {4, 29, 31};

  RtlBasicBlock b0;
  b0.id = 0;
  b0.AddPatternOnly(
      "(set (reg:SI 4 a0) (plus:SI (reg:SI 5 a1) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  b0.successors = {1};
  cfg.rpo_blocks.push_back(std::move(b0));

  RtlBasicBlock b1;
  b1.id = 1;
  b1.has_label = true;
  b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 4 a0))");
  b1.AddPatternOnly(
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI \"Callee\")) (const_int 16))) "
      "(clobber (reg:SI 31 ra)) ] ) (expr_list:REG_DEAD (reg:SI 4 a0) (nil)) "
      "(expr_list (use (reg:SI 4 a0)) (nil))");
  b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 2 v0))");
  b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
  b1.predecessors = {0};
  cfg.rpo_blocks.push_back(std::move(b1));

  RestoreSched2PreScheduleDeletedNoopMoves(&cfg, o2_prof);
  ASSERT_EQ(cfg.rpo_blocks[1].instructions.size(), 5u);
  EXPECT_EQ(cfg.rpo_blocks[1].instructions[1],
            "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");

  const gcc_harness::SubfunctionBoundarySnapshot sched2_snap = hooks_.ExecuteSubfunctionBoundary(
      gcc_harness::SubfunctionId::kScheduleBlockSched2, cfg, {}, o2_prof.optimize_level,
      o2_prof.c_flags, o2_prof.gp_symbol_sizes);
  bool has_self_move_after_sched2 = false;
  for (const std::string& insn_s : sched2_snap.post_state.rpo_blocks[1].instructions) {
    if (insn_s.find("(set (reg:SI 4 a0) (reg:SI 4 a0))") != std::string::npos) {
      has_self_move_after_sched2 = true;
    }
  }
  EXPECT_FALSE(has_self_move_after_sched2) << sched2_snap.post_state.FormatSummary();
}

TEST_F(InvertScheduleBlockTest,
       RestoresMutatedLoopArgSelfMoveCaseGAndGuardedAgainstHigherLocalAllocReg) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};

  // 1. Positive Case G (`function.c:3629-3641` + `sched.c:2469-2480`): multi-block loop where
  //    `$4 a0` is RMW-mutated (`a0 += 4`) while the only block-local register in `B1` is
  //    `$2 v0` (lower in natural allocation order than `$4 a0`).
  RtlControlFlowGraph safe_cfg;
  safe_cfg.pass = RtlPassKind::kSched2;
  safe_cfg.sideband.is_leaf_function = true;
  safe_cfg.sideband.basic_block_live_at_start = {
      {0, {4, 5, 29, 31}}, {1, {3, 4, 5, 29, 31}}, {2, {3, 29, 31}}};
  safe_cfg.rpo_blocks.resize(3);
  safe_cfg.rpo_blocks[0].id = 0;
  safe_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (const_int 0))");
  safe_cfg.rpo_blocks[0].AddPatternOnly(
      "(set (pc) (if_then_else (le:SI (reg:SI 5 a1) (const_int 0)) (label_ref L1) (pc)))");
  safe_cfg.rpo_blocks[0].successors = {2, 1};

  safe_cfg.rpo_blocks[1].id = 1;
  safe_cfg.rpo_blocks[1].has_label = true;
  safe_cfg.rpo_blocks[1].predecessors = {0, 1};
  safe_cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))");
  safe_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 4)))");
  safe_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 2 v0))) "
      "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
  safe_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (reg:SI 5 a1) (plus:SI (reg:SI 5 a1) (const_int -1)))");
  safe_cfg.rpo_blocks[1].AddPatternOnly(
      "(set (pc) (if_then_else (gt:SI (reg:SI 5 a1) (const_int 0)) (label_ref L0) (pc)))");
  safe_cfg.rpo_blocks[1].successors = {1, 2};

  safe_cfg.rpo_blocks[2].id = 2;
  safe_cfg.rpo_blocks[2].has_label = true;
  safe_cfg.rpo_blocks[2].predecessors = {0, 1};
  safe_cfg.rpo_blocks[2].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (reg:SI 3 v1)) (expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
  safe_cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");

  RtlControlFlowGraph restored = safe_cfg;
  RestoreSched2DeletedNoopMoves(&restored, o2_prof);
  ASSERT_EQ(restored.rpo_blocks[0].instructions.size(), 4u);
  EXPECT_EQ(restored.rpo_blocks[0].instructions[0],
            "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  EXPECT_EQ(restored.rpo_blocks[0].instructions[1],
            "(set (reg:SI 5 a1) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");

  const gcc_harness::SubfunctionBoundarySnapshot sched2_snap = hooks_.ExecuteSubfunctionBoundary(
      gcc_harness::SubfunctionId::kScheduleBlockSched2, restored, {}, o2_prof.optimize_level,
      o2_prof.c_flags, o2_prof.gp_symbol_sizes);
  EXPECT_EQ(sched2_snap.post_state.rpo_blocks[0].instructions, safe_cfg.rpo_blocks[0].instructions);

  // 2. Negative `local-alloc.c:2158-2182` guard: a block-local pseudo in `B1` uses `$8 t0`
  //    (higher in natural allocation order than `$4 a0` / `$5 a1`) while `$4 a0` and `$5 a1`
  //    are live, so Case G must NOT restore entry self-moves.
  RtlControlFlowGraph guarded_cfg = safe_cfg;
  guarded_cfg.rpo_blocks[1].instructions[0] = "(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))";
  guarded_cfg.rpo_blocks[1].instructions[2] =
      "(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 8 t0))) "
      "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))";
  guarded_cfg.rpo_blocks[1].SyncRtlInsnsFromInstructions();
  RestoreSched2DeletedNoopMoves(&guarded_cfg, o2_prof);
  EXPECT_EQ(guarded_cfg.rpo_blocks[0].instructions.size(), 2u);
}

TEST_F(InvertScheduleBlockTest, CaseESingleBlockDiPairSelfMoveOmitsSelfDeadNote) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kSched2;
  cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 29, 31}}};
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg:SI 8 t0) (plus:SI (reg:SI 2 v0) (reg:SI 5 a1))) "
      "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (mem:SI (reg:SI 4 a0)) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly(
      "(set (reg/i:SI 2 v0) (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
  cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

  RtlControlFlowGraph restored = cfg;
  RestoreSched2DeletedNoopMoves(&restored, o2_prof);
  ASSERT_EQ(restored.rpo_blocks[0].instructions.size(), cfg.rpo_blocks[0].instructions.size() + 1);
  EXPECT_EQ(restored.rpo_blocks[0].instructions[0], "(set (reg:DI 4 a0) (reg:DI 4 a0))");

  RtlControlFlowGraph restored_twice = restored;
  RestoreSched2DeletedNoopMoves(&restored_twice, o2_prof);
  EXPECT_EQ(restored_twice.rpo_blocks[0].instructions, restored.rpo_blocks[0].instructions);
}

TEST_F(InvertScheduleBlockTest, RestoreSched2PreScheduleCallReturnNoopMoves) {
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000"}, {}};
  const CompilationProfile r3000_prof{2, {"-O2", "-mips1"}, {}};

  // 1. Positive Pattern 1 (`calls.c:479`, `sched.c:4803-4821`): post-call RMW
  //    chain in `$v0` ending in `(set (reg/i:SI 2 v0) ...)` with `REG_DEAD $v0`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.basic_block_live_at_start = {{0, {16, 17, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"helper\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (minus:SI (reg:SI 2 v0) (reg:SI 17 s1))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 17 s1) (nil)))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    RtlControlFlowGraph restored = cfg;
    RestoreSched2PreScheduleDeletedNoopMoves(&restored, o2_prof);
    ASSERT_EQ(restored.rpo_blocks[0].instructions.size(), 5u);
    EXPECT_EQ(restored.rpo_blocks[0].instructions[1],
              "(set (reg:SI 2 v0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");

    const gcc_harness::SubfunctionBoundarySnapshot sched2_snap = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, restored, {}, o2_prof.optimize_level,
        o2_prof.c_flags, o2_prof.gp_symbol_sizes);
    bool has_self_move = false;
    for (const std::string& insn_s : sched2_snap.post_state.rpo_blocks[0].instructions) {
      if (insn_s.find("(set (reg:SI 2 v0) (reg:SI 2 v0))") != std::string::npos) {
        has_self_move = true;
      }
    }
    EXPECT_FALSE(has_self_move) << sched2_snap.post_state.FormatSummary();
  }

  // 2. Positive Pattern 2 (`optabs.c:2554`, `config/mips/mips.h:2944-2946`):
  //    independent non-memory `ashift:DI` stays ahead of the restored copy.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.basic_block_live_at_start = {{0, {16, 17, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"__moddi3\"))) "
        "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:DI 16 s0) (ashift:DI (reg:DI 16 s0) (const_int 2))) "
        "(clobber (reg:SI 4 a0)) ] ) (expr_list:REG_UNUSED (reg:SI 4 a0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:DI 8 t0) (plus:DI (reg:DI 16 s0) (reg:DI 2 v0))) "
        "(clobber (reg:SI 4 a0)) ] ) (expr_list:REG_DEAD (reg:DI 16 s0) "
        "(expr_list:REG_DEAD (reg:DI 2 v0) (expr_list:REG_UNUSED (reg:SI 4 a0) (nil))))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:DI 2 v0) (reg:DI 8 t0))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:DI 2 v0))");

    RtlControlFlowGraph restored = cfg;
    RestoreSched2PreScheduleDeletedNoopMoves(&restored, o2_prof);
    ASSERT_EQ(restored.rpo_blocks[0].instructions.size(), 6u);
    EXPECT_NE(restored.rpo_blocks[0].instructions[1].find("(ashift:DI"), std::string::npos);
    EXPECT_EQ(restored.rpo_blocks[0].instructions[2],
              "(set (reg:DI 2 v0) (reg:DI 2 v0)) "
              "(expr_list:REG_DEAD (reg:DI 2 v0) (insn_list:REG_RETVAL (nil)))");
  }

  // 3. `MachineModel` 2-cycle vs 3-cycle load placement (`config/mips/mips.md:153-159`):
  //    an intervening memory load feeding `first_use_idx` stays ahead of the
  //    restored copy on `-mips1` (`r3000`, load `ready = 2`), whereas on
  //    `-mcpu=r4000` (load `ready = 3`) the copy stays immediately after `call`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.basic_block_live_at_start = {{0, {16, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"helper\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 16 s0)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 8 t0) (nil)))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    RtlControlFlowGraph r3000_out = cfg;
    RestoreSched2PreScheduleDeletedNoopMoves(&r3000_out, r3000_prof);
    ASSERT_EQ(r3000_out.rpo_blocks[0].instructions.size(), 5u);
    EXPECT_EQ(r3000_out.rpo_blocks[0].instructions[2],
              "(set (reg:SI 2 v0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");

    RtlControlFlowGraph r4000_out = cfg;
    RestoreSched2PreScheduleDeletedNoopMoves(&r4000_out, o2_prof);
    ASSERT_EQ(r4000_out.rpo_blocks[0].instructions.size(), 5u);
    EXPECT_EQ(r4000_out.rpo_blocks[0].instructions[1],
              "(set (reg:SI 2 v0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
  }

  // 4. Negative: plain post-call copy into a callee-saved register does NOT fire.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.basic_block_live_at_start = {{0, {29, 31}}};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"helper\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 16 s0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (reg:SI 16 s0)) (expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    RtlControlFlowGraph restored = cfg;
    RestoreSched2PreScheduleDeletedNoopMoves(&restored, o2_prof);
    EXPECT_EQ(restored.rpo_blocks[0].instructions, cfg.rpo_blocks[0].instructions);
  }
}

TEST_F(InvertScheduleBlockTest, RestoresNoConflictSignExtendRetvalAndEntrySelfMove) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-Wa,-g"}};
  hooks_.ApplyCompilationProfile(o2_prof);

  auto make_no_conflict_cfg = []() {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.basic_block_live_at_start = {{0, {4, 6, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    cfg.rpo_blocks[0].AddPatternOnly("(clobber (reg:DI 4 a0)) (insn_list:REG_LIBCALL (nil))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (subreg:SI (reg:DI 4 a0) 1) (reg:SI 4 a0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (subreg:SI (reg:DI 4 a0) 0) (ashiftrt:SI (reg:SI 4 a0) (const_int 31))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil)))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:DI (reg:SI 6 a2)) (reg:DI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (expr_list:REG_DEAD (reg:DI 4 a0) (nil)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 2 v0))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  {
    RtlControlFlowGraph restored = make_no_conflict_cfg();
    RestoreSched2PreScheduleDeletedNoopMoves(&restored, o2_prof);
    ASSERT_EQ(restored.rpo_blocks[0].instructions.size(), 9u) << restored.FormatSummary();
    EXPECT_EQ(restored.rpo_blocks[0].instructions[0],
              "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    EXPECT_EQ(restored.rpo_blocks[0].instructions[5],
              "(set (reg:DI 4 a0) (reg:DI 4 a0)) "
              "(insn_list:REG_RETVAL "
              "(expr_list:REG_EQUAL (sign_extend:DI (reg:SI 4 a0)) (nil)))");

    const gcc_harness::SubfunctionBoundarySnapshot sched2_snap = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, restored, {}, o2_prof.optimize_level,
        o2_prof.c_flags, o2_prof.gp_symbol_sizes);
    bool has_retval_self_move = false;
    for (const std::string& insn_s : sched2_snap.post_state.rpo_blocks[0].instructions) {
      if (insn_s.find("(set (reg:DI 4 a0) (reg:DI 4 a0))") != std::string::npos) {
        has_retval_self_move = true;
      }
    }
    EXPECT_FALSE(has_retval_self_move) << sched2_snap.post_state.FormatSummary();
  }
  {
    RtlControlFlowGraph cfg = make_no_conflict_cfg();
    RestoreSched2PreScheduleDeletedNoopMoves(&cfg, o2_prof);
    const std::vector<std::string> once = cfg.rpo_blocks[0].instructions;
    RestoreSched2PreScheduleDeletedNoopMoves(&cfg, o2_prof);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions, once);
  }
  {
    const CompilationProfile gp64_prof{.optimize_level = 2,
                                       .c_flags = {"-O2", "-mips3", "-mgp64", "-Wa,-g"}};
    RtlControlFlowGraph cfg = make_no_conflict_cfg();
    const std::vector<std::string> orig = cfg.rpo_blocks[0].instructions;
    RestoreSched2PreScheduleDeletedNoopMoves(&cfg, gp64_prof);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions, orig);
  }
}

TEST_F(InvertScheduleBlockTest, RestoresDeletedNoopEarlyReturnValueMovesBeforeConditionalJump) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-Wa,-O2"}};

  auto make_early_ret_cfg = [](bool other_reads_ret_hr, bool jump_reads_ret_hr) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.rpo_blocks.resize(3);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    if (jump_reads_ret_hr) {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))");
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 2 v0) (const_int 1)))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (pc) (if_then_else (eq:SI (reg:SI 2 v0) (const_int 0)) (label_ref L2) (pc)))");
      cfg.rpo_blocks[1].id = 1;
      cfg.rpo_blocks[1].successors = {2};
      cfg.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 3 v1))");
      cfg.rpo_blocks[2].id = 2;
      cfg.rpo_blocks[2].has_label = true;
      cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
      cfg.sideband.basic_block_live_at_start = {{0, {4}}, {1, {3}}, {2, {2}}};
    } else {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SF 32 $f0) (mem:SF (reg:SI 4 a0)))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:CC_FP 67 $fcr31) (eq:CC_FP (reg:SF 32 $f0) (reg:SF 44 $f12)))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (pc) (if_then_else (eq:CC_FP (reg:CC_FP 67 $fcr31) (const_int 0)) "
          "(label_ref L2) (pc)))");
      cfg.rpo_blocks[1].id = 1;
      cfg.rpo_blocks[1].successors = {2};
      if (other_reads_ret_hr) {
        cfg.rpo_blocks[1].AddPatternOnly(
            "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 32 $f0) (reg:SF 44 $f12)))");
        cfg.sideband.basic_block_live_at_start = {{0, {4, 44}}, {1, {32, 44}}, {2, {32}}};
      } else {
        cfg.rpo_blocks[1].AddPatternOnly(
            "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))");
        cfg.sideband.basic_block_live_at_start = {{0, {4, 44, 46}}, {1, {44, 46}}, {2, {32}}};
      }
      cfg.rpo_blocks[2].id = 2;
      cfg.rpo_blocks[2].has_label = true;
      cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SF 32 $f0))");
    }
    return cfg;
  };

  {
    RtlControlFlowGraph cfg =
        make_early_ret_cfg(/*other_reads_ret_hr=*/false, /*jump_reads_ret_hr=*/false);
    RestoreSched2DeletedNoopMoves(&cfg, o2_prof);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 4u) << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[2],
              "(set (reg/i:SF 32 $f0) (reg:SF 32 $f0)) (expr_list:REG_DEAD (reg:SF 32 $f0) (nil))");
    const std::vector<std::string> once = cfg.rpo_blocks[0].instructions;
    RestoreSched2DeletedNoopMoves(&cfg, o2_prof);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions, once);
  }
  {
    RtlControlFlowGraph cfg =
        make_early_ret_cfg(/*other_reads_ret_hr=*/true, /*jump_reads_ret_hr=*/false);
    const std::vector<std::string> orig = cfg.rpo_blocks[0].instructions;
    RestoreSched2DeletedNoopMoves(&cfg, o2_prof);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions, orig);
  }
  {
    RtlControlFlowGraph cfg =
        make_early_ret_cfg(/*other_reads_ret_hr=*/false, /*jump_reads_ret_hr=*/true);
    const std::vector<std::string> orig = cfg.rpo_blocks[0].instructions;
    RestoreSched2DeletedNoopMoves(&cfg, o2_prof);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions, orig);
  }
}

TEST_F(InvertScheduleBlockTest, CaseBSequentialLoopPreheaderArgCopyPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-Wa,-g"}};

  auto make_case_b_cfg = [](bool add_multicycle_load_in_preheader, bool arg_live_after_loop) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}},    {1, {4, 5, 8, 29, 31}}, {2, {4, 5, 8, 29, 31}},
        {3, {4, 5, 8, 29, 31}}, {4, {2, 29, 31}},
    };
    if (arg_live_after_loop) {
      cfg.sideband.basic_block_live_at_start[4].insert(4);
    }
    cfg.rpo_blocks.resize(5);

    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (const_int 0))");
    cfg.rpo_blocks[0].successors = {1};

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].predecessors = {0, 1};
    cfg.rpo_blocks[1].successors = {1, 2};
    cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 1)))");
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (lt:SI (reg:SI 8 t0) (reg:SI 5 a1)) (label_ref L0) (pc)))");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].predecessors = {1};
    cfg.rpo_blocks[2].successors = {3};
    if (add_multicycle_load_in_preheader) {
      cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (reg:SI 5 a1)))");
    } else {
      cfg.rpo_blocks[2].AddPatternOnly("(set (reg:SI 3 v1) (const_int 0))");
    }

    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors = {2, 3};
    cfg.rpo_blocks[3].successors = {3, 4};
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (const_int 4)))");
    cfg.rpo_blocks[3].AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    cfg.rpo_blocks[3].AddPatternOnly(
        "(set (pc) (if_then_else (lt:SI (reg:SI 4 a0) (reg:SI 8 t0)) (label_ref L1) (pc)))");

    cfg.rpo_blocks[4].id = 4;
    cfg.rpo_blocks[4].predecessors = {3};
    cfg.rpo_blocks[4].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 2 v0))");
    cfg.rpo_blocks[4].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  {
    RtlControlFlowGraph cfg =
        make_case_b_cfg(/*add_multicycle_load_in_preheader=*/false, /*arg_live_after_loop=*/false);
    RestoreSched2DeletedNoopMoves(&cfg, o2_prof);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 2u) << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[0],
              "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    ASSERT_EQ(cfg.rpo_blocks[2].instructions.size(), 2u) << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[2].instructions[0],
              "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  }
  {
    RtlControlFlowGraph cfg =
        make_case_b_cfg(/*add_multicycle_load_in_preheader=*/true, /*arg_live_after_loop=*/false);
    RestoreSched2DeletedNoopMoves(&cfg, o2_prof);
    EXPECT_EQ(cfg.rpo_blocks[2].instructions.size(), 1u) << cfg.FormatSummary();
  }
  {
    RtlControlFlowGraph cfg =
        make_case_b_cfg(/*add_multicycle_load_in_preheader=*/false, /*arg_live_after_loop=*/true);
    RestoreSched2DeletedNoopMoves(&cfg, o2_prof);
    EXPECT_EQ(cfg.rpo_blocks[2].instructions.size(), 1u) << cfg.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest, CaseCMultiBlockLocalAllocArgSuggPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-Wa,-g"}};

  auto make_case_c_cfg = [](bool insert_call_before_dst_death) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = !insert_call_before_dst_death;
    cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 29, 31}}, {1, {4, 29, 31}}, {2, {29, 31}}};
    cfg.rpo_blocks.resize(3);

    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 5 a1) (const_int 0)) (label_ref L1) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {2};
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 7))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    if (insert_call_before_dst_death) {
      cfg.rpo_blocks[1].AddPatternOnly(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"callee\"))) (const_int 0)) "
          "(clobber (reg:SI 31 ra)) ] )");
    }
    cfg.rpo_blocks[1].AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_out\"))) (reg:SI 8 t0)) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0, 1};
    cfg.rpo_blocks[2].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  {
    RtlControlFlowGraph cfg = make_case_c_cfg(/*insert_call_before_dst_death=*/false);
    RestoreSched2DeletedNoopMoves(&cfg, o2_prof);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 2u) << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[0],
              "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  }
  {
    RtlControlFlowGraph cfg = make_case_c_cfg(/*insert_call_before_dst_death=*/true);
    RestoreSched2DeletedNoopMoves(&cfg, o2_prof);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions.size(), 1u) << cfg.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest, CaseDSingleBlockEntryCopySuggPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-Wa,-g"}};

  auto make_case_d_cfg = [](bool use_higher_early_reg) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {{0, {4, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    const std::string early = use_higher_early_reg ? "(reg:SI 8 t0)" : "(reg:SI 2 v0)";
    const std::string early_i = use_higher_early_reg ? "(reg/i:SI 8 t0)" : "(reg/i:SI 2 v0)";
    cfg.rpo_blocks[0].AddPatternOnly("(set " + early + " (plus:SI (reg:SI 4 a0) (const_int 1)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 4)))");
    cfg.rpo_blocks[0].AddPatternOnly("(set " + early_i + " (plus:SI " + early +
                                     " (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  {
    RtlControlFlowGraph cfg = make_case_d_cfg(/*use_higher_early_reg=*/false);
    RestoreSched2DeletedNoopMoves(&cfg, o2_prof);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 5u) << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[0],
              "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  }
  {
    RtlControlFlowGraph cfg = make_case_d_cfg(/*use_higher_early_reg=*/true);
    RestoreSched2DeletedNoopMoves(&cfg, o2_prof);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions.size(), 4u) << cfg.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest, CaseFSingleBlockEntryFirstInsnMovstrsiPositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-Wa,-g"}};

  auto make_case_f_cfg = [](bool read_arg_after_movstrsi) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {{0, {4, 5, 29, 31}}};
    cfg.rpo_blocks.resize(1);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (mem:BLK (reg:SI 4 a0)) (mem:BLK (reg:SI 5 a1))) "
        "(clobber (reg:SI 8 t0)) (clobber (reg:SI 9 t1)) (clobber (reg:SI 10 t2)) "
        "(clobber (reg:SI 11 t3)) (use (const_int 16)) (use (const_int 4)) (use (const_int 0)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    if (read_arg_after_movstrsi) {
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg/i:SI 2 v0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    } else {
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    }
    cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  {
    RtlControlFlowGraph cfg = make_case_f_cfg(/*read_arg_after_movstrsi=*/true);
    RestoreSched2DeletedNoopMoves(&cfg, o2_prof);
    ASSERT_EQ(cfg.rpo_blocks[0].instructions.size(), 4u) << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[0].instructions[0],
              "(set (reg:SI 4 a0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  }
  {
    RtlControlFlowGraph cfg = make_case_f_cfg(/*read_arg_after_movstrsi=*/false);
    RestoreSched2DeletedNoopMoves(&cfg, o2_prof);
    EXPECT_EQ(cfg.rpo_blocks[0].instructions.size(), 3u) << cfg.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest, RestoresDeletedNoopSharedReturnMovePositiveAndNegative) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-Wa,-g"}};

  auto make_shared_ret_cfg = [](bool pred_already_integrated) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 29, 31}}, {1, {3, 4, 29, 31}}, {2, {3, 5, 29, 31}}, {3, {2, 29, 31}}};
    cfg.rpo_blocks.resize(4);

    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {2, 1};
    cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 3 v1) (const_int 10))");
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))");

    const std::string ret_dst = pred_already_integrated ? "(reg/i:SI 2 v0)" : "(reg:SI 2 v0)";
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].predecessors = {0};
    cfg.rpo_blocks[1].successors = {3};
    cfg.rpo_blocks[1].AddPatternOnly("(set " + ret_dst + " (plus:SI (reg:SI 3 v1) (reg:SI 4 a0)))");
    cfg.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L2))");

    cfg.rpo_blocks[2].id = 2;
    cfg.rpo_blocks[2].has_label = true;
    cfg.rpo_blocks[2].predecessors = {0};
    cfg.rpo_blocks[2].successors = {3};
    cfg.rpo_blocks[2].AddPatternOnly("(set " + ret_dst + " (plus:SI (reg:SI 3 v1) (reg:SI 5 a1)))");

    cfg.rpo_blocks[3].id = 3;
    cfg.rpo_blocks[3].has_label = true;
    cfg.rpo_blocks[3].predecessors = {1, 2};
    cfg.rpo_blocks[3].AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  {
    RtlControlFlowGraph cfg = make_shared_ret_cfg(/*pred_already_integrated=*/false);
    RestoreSched2DeletedNoopMoves(&cfg, o2_prof);
    ASSERT_EQ(cfg.rpo_blocks[3].instructions.size(), 2u) << cfg.FormatSummary();
    EXPECT_EQ(cfg.rpo_blocks[3].instructions[0],
              "(set (reg/i:SI 2 v0) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
  }
  {
    RtlControlFlowGraph cfg = make_shared_ret_cfg(/*pred_already_integrated=*/true);
    RestoreSched2DeletedNoopMoves(&cfg, o2_prof);
    EXPECT_EQ(cfg.rpo_blocks[3].instructions.size(), 1u) << cfg.FormatSummary();
  }
}

class InvertScheduleBlockCorpusTest : public ::testing::TestWithParam<RoundTripTestCase> {
 protected:
  gcc_harness::GccContext ctx_;
  gcc_harness::FunctionHooks hooks_{&ctx_};
  ProductionScheduleBlockProvider provider_;
  gcc_harness::RightInverseVerifier verifier_{&ctx_, &hooks_, &provider_};
};

TEST_P(InvertScheduleBlockCorpusTest, Sched1AndSched2BoundaryRightInverseMatchesOnCorpusCase) {
  const RoundTripTestCase& tc = GetParam();
  const absl::StatusOr<const gcc_harness::FunctionCompilationTrace*> cached_trace =
      gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
  ASSERT_TRUE(cached_trace.ok()) << tc.test_name << ": " << cached_trace.status();
  const gcc_harness::FunctionCompilationTrace& trace = **cached_trace;

  ctx_.BeginFunction("harness_func");
  hooks_.ApplyCompilationProfile(trace.stage0_input.profile);
  regclass_init();

  bool found_sched1 = false;
  bool found_sched2 = false;
  for (const gcc_harness::SubfunctionBoundarySnapshot& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == gcc_harness::SubfunctionId::kScheduleBlockSched1) {
      found_sched1 = true;
      const gcc_harness::RightInverseResult res =
          verifier_.VerifySubfunctionBoundaryRightInverse(snap);
      EXPECT_TRUE(res.matches) << "kScheduleBlockSched1 failed for " << tc.test_name << ": "
                               << res.diff_detail;
    } else if (snap.subfunction_id == gcc_harness::SubfunctionId::kScheduleBlockSched2) {
      found_sched2 = true;
      const gcc_harness::RightInverseResult res =
          verifier_.VerifySubfunctionBoundaryRightInverse(snap);
      EXPECT_TRUE(res.matches) << "kScheduleBlockSched2 failed for " << tc.test_name << ": "
                               << res.diff_detail;
      if (ParseCompilationProfileFlags(trace.stage0_input.profile).RunsSched2()) {
        ctx_.BeginFunction("harness_sched2_stage");
        hooks_.ApplyCompilationProfile(trace.stage0_input.profile);
        regclass_init();
        const gcc_harness::RightInverseResult sched_only_res =
            verifier_.VerifySched2StageRightInverse(snap.post_state);
        EXPECT_TRUE(sched_only_res.matches) << "VerifySched2StageRightInverse failed for "
                                            << tc.test_name << ": " << sched_only_res.diff_detail;
      }
    }
  }
  EXPECT_TRUE(found_sched1);
  EXPECT_TRUE(found_sched2);
}

// Regression for Checkpoint F4 fuzz-exposed bug (`Seed0074`): when a function
// passes multiple `< 4`-byte by-value structs (`config/mips/mips.c:2968-2978,
// 4976-4992`), `sched2` can sink a later struct-arg `ashiftrt` past `sp -= tsize`
// into the body (right before its `assign_parms` `ashift` + `REG_EQUIV (mem argp)`
// consumer). `InvertScheduleBlock` must hoist the interleaved struct-arg shift
// back before `sp -= tsize` (and order GPR saves before FPR saves per
// `mips.c:4614-4720`) so `InvertThreadPrologueAndEpilogueInsns` strips all
// prologue shifts and satisfies exact `kScheduleBlockSched2` right-inverse.
TEST_F(InvertScheduleBlockTest, HoistsInterleavedSmallStructPrologueArgShiftBeforeSpDecrement) {
  const CompilationProfile prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-fno-omit-frame-pointer"},
  };

  // Positive: 2-byte (`a0`, shift 16) + 3-byte (`a1`, shift 8) small-struct args
  // with `$fp` + `$ra` + `$f20` frame where `sched2` sinks `a1 >>= 8` past
  // `sp -= 64` right before `a1 <<= 8`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.frame_size_bytes = 32;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.frame_pointer_needed = true;
    pre.sideband.saved_gpr_regnos = {30, 31};
    pre.sideband.saved_fpr_regnos = {52, 53};
    pre.sideband.prologue_args = {
        MipsPrologueArgSpec{
            .kind = MipsPrologueArgKind::kStructOrUnion,
            .byte_size = 2,
            .align_bits = 16,
            .gcc_mode = 2,
        },
        MipsPrologueArgSpec{
            .kind = MipsPrologueArgKind::kStructOrUnion,
            .byte_size = 3,
            .align_bits = 8,
            .gcc_mode = 26,
        },
    };
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 4 a0) (ashift:SI (reg:SI 4 a0) (const_int 16))) "
        "(expr_list:REG_EQUIV (mem/s:SI (reg:SI 0 argp)) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem/s:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 2 v0) (zero_extend:SI (mem/s:QI (plus:SI (reg:SI 29 sp) (const_int 24)))))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 5 a1) (ashift:SI (reg:SI 5 a1) (const_int 8))) "
        "(expr_list:REG_EQUIV (mem/s:SI (plus:SI (reg:SI 0 argp) (const_int 4))) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem/s:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 5 a1)) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 3 v1) (zero_extend:SI (mem/s:QI (plus:SI (reg:SI 29 sp) (const_int 28)))))");
    pre.rpo_blocks[0].AddPatternOnly("(set (reg:SF 52 $f20) (const_double:SF (cc0) 0 0))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, prof.c_flags);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 1u);

    auto find_pat = [](const RtlControlFlowGraph& cfg, RtlOp src_op, int regno) -> size_t {
      const auto& insns = cfg.rpo_blocks[0].instructions;
      for (size_t i = 0; i < insns.size(); ++i) {
        auto pn = ParsePatternAndNotes(insns[i]);
        if (pn.ok() && pn->pattern.IsSet() && pn->pattern.SetDest().IsHardReg() &&
            pn->pattern.SetDest().RegNo() == regno && pn->pattern.SetSrc().op == src_op) {
          return i;
        }
      }
      return insns.size();
    };
    // Verify the test input genuinely triggers `sched2` sinking `a1 >>= 8` past `sp -= 64`.
    const size_t fwd_sp = find_pat(fwd.post_state, RtlOp::kMinus, 29);
    const size_t fwd_a1_sra = find_pat(fwd.post_state, RtlOp::kAshiftrt, 5);
    ASSERT_LT(fwd_sp, fwd.post_state.rpo_blocks[0].instructions.size());
    ASSERT_LT(fwd_a1_sra, fwd.post_state.rpo_blocks[0].instructions.size());
    EXPECT_GT(fwd_a1_sra, fwd_sp) << fwd.post_state.FormatSummary();

    const RtlControlFlowGraph unscheduled = InvertScheduleBlock(fwd.post_state, prof);
    ASSERT_EQ(unscheduled.rpo_blocks.size(), 1u);
    const size_t unsched_sp = find_pat(unscheduled, RtlOp::kMinus, 29);
    const size_t unsched_a1_sra = find_pat(unscheduled, RtlOp::kAshiftrt, 5);
    EXPECT_LT(unsched_a1_sra, unsched_sp) << unscheduled.FormatSummary();

    const RtlControlFlowGraph stripped = InvertThreadPrologueAndEpilogueInsns(unscheduled, prof);
    ASSERT_EQ(stripped.rpo_blocks.size(), 1u);
    EXPECT_EQ(stripped.sideband.prologue_args.size(), 2u);
    EXPECT_EQ(find_pat(stripped, RtlOp::kAshiftrt, 5), stripped.rpo_blocks[0].instructions.size());

    const gcc_harness::SubfunctionBoundarySnapshot replay = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, stripped, {}, 2, prof.c_flags);
    EXPECT_TRUE(replay.post_state.CompareAgainst(fwd.post_state).MatchesExactly())
        << replay.post_state.CompareAgainst(fwd.post_state).mismatch_detail;
  }

  // Negative: an ordinary user `(reg/v:SI 5 a1)` arithmetic right-shift by 8
  // after `sp -= N` (no `REG_EQUIV (mem argp)` small-struct witness) must NOT
  // be hoisted ahead of `sp -= N` or stripped as a prologue struct-arg shift.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.frame_size_bytes = 16;
    pre.sideband.frame_pointer_needed = true;
    pre.sideband.saved_gpr_regnos = {30};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg/v:SI 5 a1) (ashiftrt:SI (reg/v:SI 5 a1) (const_int 8)))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg/v:SI 4 a0) (reg/v:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg/v:SI 4 a0) (expr_list:REG_DEAD (reg/v:SI 5 a1) (nil)))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, prof.c_flags);
    const RtlControlFlowGraph unscheduled = InvertScheduleBlock(fwd.post_state, prof);
    const RtlControlFlowGraph stripped = InvertThreadPrologueAndEpilogueInsns(unscheduled, prof);
    EXPECT_TRUE(stripped.sideband.prologue_args.empty());

    const gcc_harness::SubfunctionBoundarySnapshot replay = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, stripped, {}, 2, prof.c_flags);
    EXPECT_TRUE(replay.post_state.CompareAgainst(fwd.post_state).MatchesExactly())
        << replay.post_state.CompareAgainst(fwd.post_state).mismatch_detail;
  }
}

TEST_F(InvertScheduleBlockTest, UnscheduleSched2RepairsNonIdempotentCallBoundaryBlock) {
  // `sched.c:1704-1707, 3144-3939`: post-reload `schedule_insns` is not
  // idempotent when a call-boundary schedule alters LUID tie-breaks or
  // `last_function_call` edges. Even when soft preferences do not request a
  // move, `UnscheduleSched2WithModel` must detect that the identity order does
  // not replay `target` and repair it via `sched_model::InvertBlockOrder`.
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-Wa,-G0"}};
  hooks_.ApplyCompilationProfile(prof);

  // Positive: non-idempotent post-reload call-boundary block where real GCC
  // `F_sched2(F_sched2(pre)) != F_sched2(pre)`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.max_regno = 72;
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {29, 31};
    pre.rpo_blocks.resize(2);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].successors = {1};
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 4 a0) (reg/v:SI 5 a1)) (expr_list:REG_DEAD (reg/v:SI 5 a1) (nil))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 5 a1) (const_int 100)) (expr_list:REG_EQUAL (const_int 100) (nil))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg:SI 4 a0))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 16 s0) (mem:SI (symbol_ref:SI (\"g_slot_in\"))))");
    pre.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"helper_fn\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    {
      auto use_a1 = ParsePatternAndNotes("(use (reg:SI 5 a1))");
      auto use_a0 = ParsePatternAndNotes("(use (reg:SI 4 a0))");
      ASSERT_TRUE(use_a1.ok() && use_a0.ok());
      pre.rpo_blocks[0].rtl_insns.back().has_explicit_call_fusage = true;
      pre.rpo_blocks[0].rtl_insns.back().call_fusage = {use_a1->pattern, use_a0->pattern};
    }
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (symbol_ref:SI (\"g_slot_out\"))) (reg:SI 16 s0)) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
    pre.rpo_blocks[0].AddPatternOnly("(set (pc) (label_ref L0))");
    pre.rpo_blocks[1].id = 1;
    pre.rpo_blocks[1].predecessors = {0};

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, prof.c_flags);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 2u);

    // Non-vacuity check: re-running real GCC `sched2` directly on `fwd.post_state`
    // changes the schedule, proving identity is NOT a valid right-inverse.
    RtlControlFlowGraph id_as_greg = fwd.post_state;
    id_as_greg.pass = RtlPassKind::kGreg;
    const gcc_harness::SubfunctionBoundarySnapshot second_fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, id_as_greg, {}, 2, prof.c_flags);
    EXPECT_FALSE(second_fwd.post_state.CompareAgainst(fwd.post_state).MatchesExactly())
        << "Fixture must be non-idempotent under real GCC sched2:\n"
        << fwd.post_state.FormatSummary();

    const gcc_harness::RightInverseResult res =
        verifier_.VerifySched2StageRightInverse(fwd.post_state);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative: an already-fixed-point single-block post-reload schedule with no
  // soft preference moves is preserved untouched and replays bit-for-bit.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.max_regno = 72;
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    pre.rpo_blocks.resize(1);
    pre.rpo_blocks[0].id = 0;
    pre.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    pre.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, prof.c_flags);
    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, prof);
    EXPECT_EQ(lifted.rpo_blocks[0].instructions, fwd.post_state.rpo_blocks[0].instructions);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySched2StageRightInverse(fwd.post_state);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertScheduleBlockTest, PostReloadSinksHoistedInheritedCopyReloadAfterSpillStore) {
  // Mirrors `reload1.c:5276-5356, 5733-5751` (`choose_reload_regs` /
  // `find_equiv_reg`) + `sched.c`: a reload-inherited input copy
  // `(set (reg:SI 8 t0) (reg:SI 4 a0))` hoisted by `sched2` ahead of its
  // spill-slot copy-init store `(set (mem:SI [sp+20]) (reg:SI 4 a0)) (REG_DEAD a0)`
  // is sunk back after the store directly before its consumer when `$t0` dies
  // at that consumer, and is NOT sunk when `$t0` remains live after the consumer.
  const CompilationProfile prof{.optimize_level = 2,
                                .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto make_cfg = [](bool keep_t0_live_after_cons) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 48;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.max_regno = 74;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    RtlBasicBlock bb0;
    bb0.id = 0;
    bb0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 48)))");
    bb0.AddPatternOnly("(set (reg:SI 8 t0) (reg:SI 4 a0))");
    bb0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    bb0.AddPatternOnly(
        "(parallel[ (set (mem:BLK (reg:SI 8 t0)) (mem:BLK (reg:SI 5 a1))) "
        "(clobber (reg:SI 3 v1)) (clobber (reg:SI 4 a0)) (clobber (reg:SI 6 a2)) "
        "(clobber (reg:SI 9 t1)) (use (const_int 17)) (use (const_int 1)) (use (const_int 0)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (expr_list:REG_UNUSED (reg:SI 3 v1) "
        "(expr_list:REG_UNUSED (reg:SI 4 a0) (expr_list:REG_UNUSED (reg:SI 6 a2) "
        "(expr_list:REG_UNUSED (reg:SI 9 t1) (nil))))))");
    if (keep_t0_live_after_cons) {
      bb0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (mem:SI (reg:SI 8 t0))) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    } else {
      bb0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
      bb0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (mem:SI (reg:SI 8 t0))) "
          "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (nil))");
    }
    bb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    cfg.rpo_blocks.push_back(std::move(bb0));
    return cfg;
  };
  auto find_idx = [](const std::vector<std::string>& insns, absl::string_view needle) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };
  {
    const RtlControlFlowGraph lifted =
        InvertScheduleBlock(make_cfg(/*keep_t0_live_after_cons=*/false), prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    const auto& insns = lifted.rpo_blocks[0].instructions;
    const int store_idx = find_idx(insns, "(const_int 20))) (reg:SI 4 a0)");
    const int copy_idx = find_idx(insns, "(set (reg:SI 8 t0) (reg:SI 4 a0))");
    const int cons_idx = find_idx(insns, "(mem:BLK (reg:SI 8 t0))");
    ASSERT_GE(store_idx, 0);
    ASSERT_GE(copy_idx, 0);
    ASSERT_GE(cons_idx, 0);
    EXPECT_GT(copy_idx, store_idx) << lifted.FormatSummary();
    EXPECT_EQ(copy_idx + 1, cons_idx) << lifted.FormatSummary();
  }
  {
    const RtlControlFlowGraph lifted =
        InvertScheduleBlock(make_cfg(/*keep_t0_live_after_cons=*/true), prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 1u);
    const auto& insns = lifted.rpo_blocks[0].instructions;
    const int store_idx = find_idx(insns, "(const_int 20))) (reg:SI 4 a0)");
    const int copy_idx = find_idx(insns, "(set (reg:SI 8 t0) (reg:SI 4 a0))");
    ASSERT_GE(store_idx, 0);
    ASSERT_GE(copy_idx, 0);
    EXPECT_LT(copy_idx, store_idx) << lifted.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest,
       RestoresLeadingPairFpSpillOrderAndEndOfBlockJumpCallerSaveRestores) {
  auto find_idx = [](const std::vector<std::string>& insns, absl::string_view needle) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  // Part 1 (`reload1.c:4757-4766` `leading_pair_violation`):
  // 4-group `DFmode` spill-load-and-add chain whose scheduled order starts with
  // `($f4, $f2, $f2, $f4)` restores strict round-robin `($f2, $f4, $f2, $f4)`
  // under `-O2` while verifying exact `kSched2` replay (positive), and stays
  // untouched under `-O1` (negative).
  {
    const CompilationProfile o2_prof{.optimize_level = 2,
                                     .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
    const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};
    RtlControlFlowGraph fp_pre;
    fp_pre.pass = RtlPassKind::kGreg;
    fp_pre.sideband.frame_size_bytes = 64;
    fp_pre.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
    fp_pre.sideband.basic_block_live_at_start[0] = {4, 29, 31, 38, 40};
    fp_pre.sideband.basic_block_live_at_start[1] = {29, 31, 38, 40};
    fp_pre.rpo_blocks.resize(2);
    fp_pre.rpo_blocks[0].id = 0;
    fp_pre.rpo_blocks[0].successors = {1};
    fp_pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DF 38 $f6))");
    fp_pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DF 40 $f8))");
    fp_pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:DF 38 $f6))");
    fp_pre.rpo_blocks[0].AddPatternOnly(
        "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:DF 40 $f8))");
    fp_pre.rpo_blocks[1].id = 1;
    fp_pre.rpo_blocks[1].has_label = true;
    fp_pre.rpo_blocks[1].predecessors = {0};
    fp_pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:DF 34 $f2) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))))");
    fp_pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:DF 38 $f6) (plus:DF (reg:DF 38 $f6) (reg:DF 34 $f2))) "
        "(expr_list:REG_DEAD (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))) (nil))");
    fp_pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:DF 36 $f4) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))))");
    fp_pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:DF 40 $f8) (div:DF (reg:DF 40 $f8) (reg:DF 36 $f4))) "
        "(expr_list:REG_DEAD (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))) (nil))");
    fp_pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:DF 34 $f2) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 32))))");
    fp_pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:DF 38 $f6) (plus:DF (reg:DF 38 $f6) (reg:DF 34 $f2))) "
        "(expr_list:REG_DEAD (mem:DF (plus:SI (reg:SI 29 sp) (const_int 32))) (nil))");
    fp_pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:DF 36 $f4) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 40))))");
    fp_pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg:DF 40 $f8) (plus:DF (reg:DF 40 $f8) (reg:DF 36 $f4))) "
        "(expr_list:REG_DEAD (mem:DF (plus:SI (reg:SI 29 sp) (const_int 40))) (nil))");
    fp_pre.rpo_blocks[1].AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 38 $f6) (reg:DF 40 $f8)))");
    fp_pre.rpo_blocks[1].AddPatternOnly("(use (reg/i:DF 32 $f0))");

    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, fp_pre, {}, 2, o2_prof.c_flags);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 2u);
    ASSERT_LT(find_idx(fwd.post_state.rpo_blocks[1].instructions, "(const_int 24)"),
              find_idx(fwd.post_state.rpo_blocks[1].instructions, "(const_int 16)"))
        << fwd.post_state.FormatSummary();
    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_prof);
    EXPECT_LT(find_idx(lifted.rpo_blocks[1].instructions, "(const_int 16)"),
              find_idx(lifted.rpo_blocks[1].instructions, "(const_int 24)"))
        << lifted.FormatSummary();
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(fwd).matches)
        << lifted.FormatSummary();

    const RtlControlFlowGraph o1_untouched = InvertScheduleBlock(fwd.post_state, o1_prof);
    EXPECT_EQ(o1_untouched.rpo_blocks[1].instructions, fwd.post_state.rpo_blocks[1].instructions);
  }

  // Part 2 (`caller-save.c:498-504`, `reload1.c:1906, 1938, 2221`):
  // under `-O2 -mips1`, end-of-block caller-save restores (`$a2`, `$t0`, `$t1`,
  // `$t3`) before `blez $t4` (`REG_DEAD (mem [sp+184])`) with `sched2`-hoisted
  // `$t4 = [sp+184]` ahead of `$t3` unschedule back to `[move $t2, $v0; lw $a2,
  // $t0, $t1, $t3; lw $t4, 184; blez $t4]` (positive); without `(REG_DEAD (mem
  // [sp+184]))` (negative), `$t4` stays ahead of `$t3`.
  {
    const CompilationProfile mips1_o2{
        .optimize_level = 2,
        .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
    };
    auto build_eob = [](bool has_mem_dead) {
      RtlControlFlowGraph cfg;
      cfg.pass = RtlPassKind::kSched2;
      cfg.sideband.frame_size_bytes = 160;
      cfg.sideband.outgoing_args_size = 16;
      cfg.sideband.saved_gpr_regnos = {31};
      cfg.sideband.is_leaf_function = false;
      cfg.sideband.basic_block_live_at_start[0] = {4, 6, 8, 9, 11, 29, 31};
      cfg.sideband.basic_block_live_at_start[1] = {6, 8, 9, 10, 11, 29, 31};
      cfg.sideband.basic_block_live_at_start[2] = {6, 8, 9, 10, 11, 29, 31};
      cfg.rpo_blocks.resize(3);
      cfg.rpo_blocks[0].id = 0;
      cfg.rpo_blocks[0].successors = {2, 1};
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 6 a2))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 8 t0))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 9 t1))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 11 t3))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"ping\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 10 t2) (reg:SI 2 v0)) (expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 184))))");
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))))");
      cfg.rpo_blocks[0].AddPatternOnly(
          has_mem_dead
              ? "(set (pc) (if_then_else (le:SI (reg:SI 12 t4) (const_int 0)) (label_ref L2) "
                "(pc))) (expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 184))) "
                "(nil))"
              : "(set (pc) (if_then_else (le:SI (reg:SI 12 t4) (const_int 0)) (label_ref L2) "
                "(pc)))");
      cfg.rpo_blocks[1].id = 1;
      cfg.rpo_blocks[1].predecessors = {0};
      cfg.rpo_blocks[1].AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 10 t2) (reg:SI 6 a2)))");
      cfg.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
      cfg.rpo_blocks[2].id = 2;
      cfg.rpo_blocks[2].has_label = true;
      cfg.rpo_blocks[2].predecessors = {0};
      cfg.rpo_blocks[2].AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 11 t3)))");
      cfg.rpo_blocks[2].AddPatternOnly("(use (reg/i:SI 2 v0))");
      return cfg;
    };

    hooks_.ApplyCompilationProfile(mips1_o2);
    const gcc_harness::SubfunctionBoundarySnapshot pos_fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, build_eob(/*has_mem_dead=*/true), {}, 2,
        mips1_o2.c_flags);
    const RtlControlFlowGraph pos_lifted = InvertScheduleBlock(pos_fwd.post_state, mips1_o2);
    const auto& pos_insns = pos_lifted.rpo_blocks[0].instructions;
    EXPECT_LT(find_idx(pos_insns, "(set (reg:SI 10 t2) (reg:SI 2 v0))"),
              find_idx(pos_insns, "(set (reg:SI 6 a2) (mem:SI"))
        << pos_lifted.FormatSummary();
    EXPECT_LT(find_idx(pos_insns, "(set (reg:SI 11 t3) (mem:SI"),
              find_idx(pos_insns, "(set (reg:SI 12 t4) (mem:SI"))
        << pos_lifted.FormatSummary();
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(pos_fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;

    const RtlControlFlowGraph neg_cfg = build_eob(/*has_mem_dead=*/false);
    const RtlControlFlowGraph neg_lifted = InvertScheduleBlock(neg_cfg, mips1_o2);
    const auto& neg_insns = neg_lifted.rpo_blocks[0].instructions;
    EXPECT_LT(find_idx(neg_insns, "(set (reg:SI 12 t4) (mem:SI"),
              find_idx(neg_insns, "(set (reg:SI 11 t3) (mem:SI"))
        << neg_lifted.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest,
       RestoresDisjointNoConflictRetvalNoopForSched1OnlyWhenSched1NeedsIt) {
  // Mirrors `optabs.c:2507-2523` + `sched.c:4803-4818`: when a `-O2 -mips2`
  // `!gp64` block contains an unpaired disjoint `(clobber (reg:DI dh))`
  // `(REG_LIBCALL)` + `(subreg:SI (reg:DI dh) 1/0)` zero-extend writes without
  // `REG_NO_CONFLICT`, `InvertThreadPrologueAndEpilogueInsns` restores the
  // deleted synthetic `REG_RETVAL` self-move iff needed for `kSched1`
  // achievability (positive), while leaving both an already-`kSched1`-achievable
  // block and `-O1` untouched without `REG_RETVAL` (negative).
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips2"}};

  auto build_cfg = [](bool include_interleaved_argp_load) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.basic_block_live_at_start[0] = {4, 29};
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly(
        "(set (reg:SI 14 t6) (mem/s:SI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly("(clobber (reg:DI 10 t2)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 10 t2) 0) (const_int 0))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 10 t2) 1) (reg:SI 14 t6)) "
        "(expr_list:REG_DEAD (reg:SI 14 t6) (nil))");
    if (include_interleaved_argp_load) {
      b0.AddPatternOnly("(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
      b0.AddPatternOnly(
          "(set (reg:SI 13 t5) (plus:SI (subreg:SI (reg:DI 10 t2) 1) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:DI 10 t2) (nil))");
      b0.AddPatternOnly(
          "(set (reg:SI 15 t7) (plus:SI (reg:SI 13 t5) (reg:SI 12 t4))) "
          "(expr_list:REG_DEAD (reg:SI 13 t5) (expr_list:REG_DEAD (reg:SI 12 t4) (nil)))");
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (reg:SI 15 t7)) (expr_list:REG_DEAD (reg:SI 15 t7) (nil))");
    } else {
      b0.AddPatternOnly(
          "(set (reg:SI 13 t5) (plus:SI (subreg:SI (reg:DI 10 t2) 1) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:DI 10 t2) (nil))");
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (reg:SI 13 t5)) (expr_list:REG_DEAD (reg:SI 13 t5) (nil))");
    }
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    return cfg;
  };

  // Positive: `20($sp)` load (`ready = 3`) is only `kSched1`-achievable after
  // Stages 3..6 search restores the synthetic `(set (reg:DI 10 t2) (reg:DI 10 t2))`
  // `(REG_RETVAL)` self-move.
  const RtlControlFlowGraph pos_in = build_cfg(/*include_interleaved_argp_load=*/true);
  PipelineSearchResult pos_solved;
  const RtlControlFlowGraph pos_lifted = SolveStage3ThroughSched1(
      pos_in, o2_prof, &pos_solved, /*verify_alloc_replay=*/false, /*verify_sched2_replay=*/false);
  ASSERT_TRUE(pos_solved.ok) << pos_solved.last_conflict.reason;
  const std::string pos_summary = pos_lifted.FormatSummary();
  EXPECT_NE(pos_summary.find("(set (reg:DI 10 t2) (reg:DI 10 t2)) (insn_list:REG_RETVAL"),
            std::string::npos)
      << pos_summary;

  // Negative 1: without the interleaved load, the block is already
  // `kSched1`-achievable, so no synthetic `REG_RETVAL` is inserted.
  PipelineSearchResult neg_ach_solved;
  const RtlControlFlowGraph neg_ach = SolveStage3ThroughSched1(
      build_cfg(/*include_interleaved_argp_load=*/false), o2_prof, &neg_ach_solved,
      /*verify_alloc_replay=*/false, /*verify_sched2_replay=*/false);
  ASSERT_TRUE(neg_ach_solved.ok) << neg_ach_solved.last_conflict.reason;
  EXPECT_EQ(neg_ach.FormatSummary().find("REG_RETVAL"), std::string::npos)
      << neg_ach.FormatSummary();

  // Negative 2: under `-O1` (`!RunsSched1()`), `pos_in` is left without `REG_RETVAL`.
  PipelineSearchResult neg_o1_solved;
  const RtlControlFlowGraph neg_o1 =
      SolveStage3ThroughSched1(pos_in, o1_prof, &neg_o1_solved, /*verify_alloc_replay=*/false,
                               /*verify_sched2_replay=*/false);
  ASSERT_TRUE(neg_o1_solved.ok) << neg_o1_solved.last_conflict.reason;
  EXPECT_EQ(neg_o1.FormatSummary().find("REG_RETVAL"), std::string::npos) << neg_o1.FormatSummary();
}

TEST_F(InvertScheduleBlockTest, CallerSavePreCallStoreOrderAndSubregUsePairingPositiveAndNegative) {
  // Mirrors `caller-save.c:455-462` (`save_call_clobbered_regs` Rule F2) and
  // `reload1.c:2928-2933`:
  // 1. Caller-save save stores hoisted ahead of an independent call-arg setup
  //    or out of ascending hard-reg order are restored right before `CALL_INSN`
  //    in ascending hard-reg order (`$7` then `$8`) (positive), whereas a
  //    non-caller-save local stack store (no post-call restore) is not moved
  //    into the caller-save save cluster (negative).
  // 2. A narrowed big-endian `SUBREG` spill reload (`sp+31` inside proven `SI`
  //    slot `sp+28`) pairs `(use (mem:SI (+ sp 28)))` immediately before `lbu`
  //    and ahead of its `sb` consumer (positive), while an unrelated `(use ...)`
  //    for `sp+36` is not pulled ahead of `sp+31`'s `lbu` (negative).
  const CompilationProfile o2_prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
  };
  auto find_idx = [](const std::vector<std::string>& insns, std::string_view sub) {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(sub) != std::string::npos) return i;
    }
    return insns.size();
  };

  // Part 1: Rule F2 caller-save pre-call stores (positive & negative).
  // Materialize a canonical `.09.greg` CFG (`... a0 = a2 + 16; sw 24(sp), a3;
  // sw 28(sp), t0; call`), run real GCC 2.7.2 `schedule_insns` (`sched2`) to
  // obtain the exact `.10.sched2` schedule where `sw 28(sp), t0` and
  // `sw 24(sp), a3` are hoisted ahead of `a0 = a2 + 16` (with `sw 28` ahead of
  // `sw 24`), then verify `InvertScheduleBlock` restores `a0 < sw7 < sw8 < call`
  // when post-call restores prove caller-save slots (positive) and leaves them
  // unmoved when no restores exist (negative).
  {
    hooks_.ApplyCompilationProfile(o2_prof);
    auto run_sched2 = [&](bool include_restores) {
      RtlControlFlowGraph greg;
      greg.pass = RtlPassKind::kGreg;
      greg.sideband.frame_pointer_needed = false;
      greg.sideband.frame_size_bytes = 32;
      greg.sideband.outgoing_args_size = 16;
      greg.sideband.saved_gpr_regnos = {31};
      greg.sideband.basic_block_live_at_start[0] = {5, 7, 8, 29, 31};
      greg.sideband.basic_block_live_at_start[1] = {5, 7, 8, 29};
      greg.rpo_blocks.resize(2);

      RtlBasicBlock& b0 = greg.rpo_blocks[0];
      b0.id = 0;
      b0.successors = {1};
      b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 31 ra))");
      b0.SyncRtlInsnsFromInstructions();

      RtlBasicBlock& b1 = greg.rpo_blocks[1];
      b1.id = 1;
      b1.has_label = true;
      b1.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 7 a3) (const_int 1)))");
      b1.AddPatternOnly(
          "(set (reg:SI 6 a2) (mem/u:SI (reg:SI 5 a1))) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
      b1.AddPatternOnly("(set (reg:SI 6 a2) (mem/u:SI (reg:SI 6 a2)))");
      b1.AddPatternOnly(
          "(set (reg:SI 4 a0) (plus:SI (reg:SI 6 a2) (const_int 16))) "
          "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 7 a3))");
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 8 t0))");
      b1.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
          "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
      const size_t call_idx = b1.instructions.size() - 1;
      if (include_restores) {
        b1.AddPatternOnly("(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
        b1.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
        b1.AddPatternOnly(
            "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 7 a3))) "
            "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 7 a3) (nil)))");
        b1.AddPatternOnly(
            "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0))) "
            "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 8 t0) (nil)))");
      } else {
        b1.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 2 v0))");
      }
      b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
      b1.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
      b1.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))");
      b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      b1.SyncRtlInsnsFromInstructions();
      b1.rtl_insns[call_idx].has_explicit_call_fusage = true;
      b1.rtl_insns[call_idx].call_fusage = {
          RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kSi, 4)),
      };
      ctx_.MaterializeFromCfg(greg);
      hooks_.RunScheduleInsns();
      RtlControlFlowGraph s2 = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
      s2.sideband = greg.sideband;
      return s2;
    };

    const RtlControlFlowGraph pos_in = run_sched2(/*include_restores=*/true);
    ASSERT_EQ(pos_in.BlockCount(), 2u);
    ASSERT_LT(find_idx(pos_in.rpo_blocks[1].instructions, "(const_int 28))) (reg:SI 8 t0)"),
              find_idx(pos_in.rpo_blocks[1].instructions, "(set (reg:SI 4 a0) (plus:SI"))
        << pos_in.FormatSummary();
    const RtlControlFlowGraph pos = InvertScheduleBlock(pos_in, o2_prof);
    const auto& pi = pos.rpo_blocks[1].instructions;
    const size_t arg_setup = find_idx(pi, "(set (reg:SI 4 a0) (plus:SI");
    const size_t sw7 = find_idx(pi, "(const_int 24))) (reg:SI 7 a3)");
    const size_t sw8 = find_idx(pi, "(const_int 28))) (reg:SI 8 t0)");
    const size_t call = find_idx(pi, "(call (mem:SI (symbol_ref:SI (\"callee\")))");
    EXPECT_LT(arg_setup, sw7) << pos.FormatSummary();
    EXPECT_LT(sw7, sw8) << pos.FormatSummary();
    EXPECT_LT(sw8, call) << pos.FormatSummary();

    const RtlControlFlowGraph neg_in = run_sched2(/*include_restores=*/false);
    ASSERT_EQ(neg_in.BlockCount(), 2u);
    const RtlControlFlowGraph neg = InvertScheduleBlock(neg_in, o2_prof);
    const auto& ni = neg.rpo_blocks[1].instructions;
    EXPECT_LT(find_idx(ni, "(const_int 28))) (reg:SI 8 t0)"),
              find_idx(ni, "(set (reg:SI 4 a0) (plus:SI"))
        << neg.FormatSummary();
  }

  // Part 2: Narrowed big-endian `SUBREG` `(use (mem))` pairing (positive & negative).
  {
    hooks_.ApplyCompilationProfile(o2_prof);
    auto run_subreg_sched2 = [&](int use_off) {
      RtlControlFlowGraph greg;
      greg.pass = RtlPassKind::kGreg;
      greg.sideband.frame_pointer_needed = false;
      greg.sideband.frame_size_bytes = 24;
      greg.sideband.outgoing_args_size = 16;
      greg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
      greg.sideband.basic_block_live_at_start[0] = {4,  5,  16, 17, 18, 19, 20,
                                                    21, 22, 23, 29, 30, 31};
      greg.sideband.basic_block_live_at_start[1] = {4, 5, 29};
      greg.sideband.basic_block_live_at_start[2] = {3, 29};
      greg.rpo_blocks.resize(3);

      RtlBasicBlock& b0 = greg.rpo_blocks[0];
      b0.id = 0;
      b0.successors = {1};
      b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -80)))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 31 ra))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 30 fp))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 23 s7))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 22 s6))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 21 s5))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 20 s4))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 19 s3))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 18 s2))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 17 s1))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 16 s0))");
      b0.SyncRtlInsnsFromInstructions();

      RtlBasicBlock& b1 = greg.rpo_blocks[1];
      b1.id = 1;
      b1.has_label = true;
      b1.successors = {2};
      b1.AddPatternOnly(
          "(set (reg:SI 13 t5) (mem/u:SI (reg:SI 4 a0))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
      b1.AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 13 t5)) "
          "(expr_list:REG_DEAD (reg:SI 13 t5) (nil))");
      b1.AddPatternOnly(
          "(set (reg:SI 3 v1) (mem/u:SI (reg:SI 5 a1))) "
          "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
      b1.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (const_int 1)))");
      b1.AddPatternOnly("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int " +
                        std::to_string(use_off) + "))))");
      b1.AddPatternOnly("(set (reg:QI 14 t6) (mem:QI (plus:SI (reg:SI 29 sp) (const_int 31))))");
      b1.AddPatternOnly(
          "(set (mem:QI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:QI 14 t6)) "
          "(expr_list:REG_DEAD (reg:QI 14 t6) (nil))");
      b1.SyncRtlInsnsFromInstructions();

      RtlBasicBlock& b2 = greg.rpo_blocks[2];
      b2.id = 2;
      b2.has_label = true;
      b2.AddPatternOnly("(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b2.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 12 t4) (reg:SI 3 v1))) "
          "(expr_list:REG_DEAD (reg:SI 12 t4) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))");
      b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
      b2.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))))");
      b2.AddPatternOnly("(set (reg:SI 30 fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
      b2.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))))");
      b2.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
      b2.AddPatternOnly("(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
      b2.AddPatternOnly("(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
      b2.AddPatternOnly("(set (reg:SI 19 s3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))))");
      b2.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))))");
      b2.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
      b2.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))");
      b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 80)))");
      b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      b2.SyncRtlInsnsFromInstructions();

      ctx_.MaterializeFromCfg(greg);
      hooks_.RunScheduleInsns();
      RtlControlFlowGraph s2 = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
      s2.sideband = greg.sideband;
      return s2;
    };

    const RtlControlFlowGraph pos_in = run_subreg_sched2(/*use_off=*/28);
    ASSERT_EQ(pos_in.BlockCount(), 3u);
    ASSERT_LT(find_idx(pos_in.rpo_blocks[1].instructions, "(const_int 31))))"),
              find_idx(pos_in.rpo_blocks[1].instructions,
                       "(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))"))
        << pos_in.FormatSummary();
    const RtlControlFlowGraph pos = InvertScheduleBlock(pos_in, o2_prof);
    const auto& pi = pos.rpo_blocks[1].instructions;
    const size_t use28 = find_idx(pi, "(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    const size_t lbu31 = find_idx(pi, "(const_int 31))))");
    const size_t sb16 = find_idx(pi, "(const_int 16))) (reg:QI 14 t6)");
    EXPECT_EQ(use28 + 1, lbu31) << pos.FormatSummary();
    EXPECT_EQ(lbu31 + 1, sb16) << pos.FormatSummary();

    const RtlControlFlowGraph neg_in = run_subreg_sched2(/*use_off=*/36);
    ASSERT_EQ(neg_in.BlockCount(), 3u);
    const RtlControlFlowGraph neg = InvertScheduleBlock(neg_in, o2_prof);
    const auto& ni = neg.rpo_blocks[1].instructions;
    const size_t neg_use36 = find_idx(ni, "(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    const size_t neg_lbu31 = find_idx(ni, "(const_int 31))))");
    EXPECT_NE(neg_use36 + 1, neg_lbu31) << neg.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest,
       PreferHoistBlock0LiveOutEntryArgCopyAboveLowerHardRegDefPositiveAndNegative) {
  // Mirrors `function.c:assign_parms`, `sched.c:3191-3215`, and
  // `global.c:587-608` (`allocno_compare`): when `sched2` sinks a live-out B0
  // entry-arg copy (`move $12, $5`) below an earlier live-out def of a lower
  // same-bank hard reg (`lw $7, 0($4)` where `7 < 12`), `InvertScheduleBlock`
  // hoists `move $12, $5` back above `lw $7, 0($4)` (positive), while leaving
  // an already-`kSched1`-achievable non-live-out copy in place (negative).
  const CompilationProfile o2_prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
  };
  auto find_idx = [](const std::vector<std::string>& insns, std::string_view sub) {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(sub) != std::string::npos) return i;
    }
    return insns.size();
  };

  // Positive: `move $12, $5` sunk below live-out `lw $7, 0($4)` + `lw $8, 4($4)`
  // (plus a trailing `li $4, 0` making unhoisted order non-`kSched1`-achievable
  // unless hoisted via `prefer_hoist_b0_arg`).
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {4, 7, 8, 12, 29, 31};
    pre.rpo_blocks.resize(2);
    RtlBasicBlock& b0 = pre.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly(
        "(set (reg:SI 12 t4) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (mem/u:SI (reg:SI 4 a0)))");
    b0.AddPatternOnly(
        "(set (reg:SI 8 t0) (mem/u:SI (plus:SI (reg:SI 4 a0) (const_int 4)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 4 a0) (const_int 0))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (le:SI (reg:SI 12 t4) (const_int 0)) (label_ref L1) (pc)))");
    RtlBasicBlock& b1 = pre.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 7 a3) (reg:SI 8 t0)))");
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 12 t4)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    for (RtlBasicBlock& blk : pre.rpo_blocks) blk.SyncRtlInsnsFromInstructions();

    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_prof);
    const auto& li = lifted.rpo_blocks[0].instructions;
    EXPECT_LT(find_idx(li, "(set (reg:SI 12 t4) (reg:SI 5 a1))"),
              find_idx(li, "(set (reg:SI 7 a3) (mem/u:SI"))
        << lifted.FormatSummary();
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative: when the copy destination `$12` is NOT live-out (and block is
  // already `kSched1`-achievable), the copy is not forced above an independent
  // lower-hard-reg def.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 7 a3) (mem/u:SI (reg:SI 4 a0)))");
    b0.AddPatternOnly(
        "(set (reg:SI 12 t4) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 7 a3) (reg:SI 12 t4))) "
        "(expr_list:REG_DEAD (reg:SI 7 a3) (expr_list:REG_DEAD (reg:SI 12 t4) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const RtlControlFlowGraph lifted = InvertScheduleBlock(cfg, o2_prof);
    const auto& li = lifted.rpo_blocks[0].instructions;
    EXPECT_LT(find_idx(li, "(set (reg:SI 7 a3) (mem/u:SI"),
              find_idx(li, "(set (reg:SI 12 t4) (reg:SI 5 a1))"))
        << lifted.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest,
       ParallelOutputSpillInheritedAndAdjacentCallerMtc1SiblingSwapPositiveAndNegative) {
  const CompilationProfile o2_prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
  };
  auto find_idx = [](const std::vector<std::string>& insns, std::string_view sub) {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(sub) != std::string::npos) return i;
    }
    return insns.size();
  };

  // Part A (`reload1.c:5276-5356, 6490, 6583`, `mips.md:1285-1369`): Rule 3
  // matches a multi-`SET` `PARALLEL` `divmodsi4` output spill store
  // `(set (mem:SI (+ sp 28)) (reg:SI 9 t1))` across an intervening inheriting
  // reader `(set t2 (plus t1 1))` hoisted by `sched2` (positive: pulls
  // `sw t1, 28(sp)` right after `divmodsi4` and passes right-inverse), while
  // leaving the store in place when `[sp+28]` is not a proven reload spill slot
  // (negative).
  auto build_parallel_spill_pre = [](bool proven_spill_slot) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {22, 31};
    cfg.sideband.basic_block_live_at_start[0] = {2, 22, 29, 31};
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 22 s6) (div:SI (reg:SI 22 s6) (reg:SI 2 v0))) "
        "(set (reg:SI 9 t1) (mod:SI (reg:SI 22 s6) (reg:SI 2 v0))) "
        "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    if (!proven_spill_slot) {
      // Intervening load from the SAME spill slot `[sp+28]` blocks Rule 3 from
      // hoisting `sw t1, 28(sp)` ahead of the intervening insn.
      b0.AddPatternOnly("(set (reg:SI 14 t6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    }
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 9 t1))");
    // Inheriting reader with a longer chain than the spill reload so `sched2`
    // hoists `addiu t2, t1, 1` ahead of `sw t1, 28(sp)`.
    b0.AddPatternOnly(
        "(set (reg:SI 10 t2) (plus:SI (reg:SI 9 t1) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    b0.AddPatternOnly("(set (reg:SI 10 t2) (ashift:SI (reg:SI 10 t2) (const_int 2)))");
    b0.AddPatternOnly("(set (reg:SI 10 t2) (xor:SI (reg:SI 10 t2) (const_int 7)))");
    b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (const_int 3)))");
    b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (const_int 5)))");
    if (proven_spill_slot) {
      b0.AddPatternOnly("(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (reg:SI 11 t3)))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (reg:SI 14 t6)))");
    }
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 22 s6) (reg:SI 10 t2)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    return cfg;
  };
  {
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::SubfunctionBoundarySnapshot pos_fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2,
        build_parallel_spill_pre(/*proven_spill_slot=*/true), {}, 2, o2_prof.c_flags);
    ASSERT_LT(find_idx(pos_fwd.post_state.rpo_blocks[0].instructions,
                       "(plus:SI (reg:SI 9 t1) (const_int 1))"),
              find_idx(pos_fwd.post_state.rpo_blocks[0].instructions,
                       "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 9 t1)"))
        << pos_fwd.post_state.FormatSummary();
    const RtlControlFlowGraph pos = InvertScheduleBlock(pos_fwd.post_state, o2_prof);
    const auto& pi = pos.rpo_blocks[0].instructions;
    const size_t div_pos = find_idx(pi, "(div:SI");
    const size_t st_pos =
        find_idx(pi, "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 9 t1)");
    const size_t add_pos = find_idx(pi, "(plus:SI (reg:SI 9 t1) (const_int 1))");
    EXPECT_EQ(div_pos + 1, st_pos) << pos.FormatSummary();
    EXPECT_LT(st_pos, add_pos) << pos.FormatSummary();
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(pos_fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;

    const gcc_harness::SubfunctionBoundarySnapshot neg_fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2,
        build_parallel_spill_pre(/*proven_spill_slot=*/false), {}, 2, o2_prof.c_flags);
    const RtlControlFlowGraph neg = InvertScheduleBlock(neg_fwd.post_state, o2_prof);
    const auto& ni = neg.rpo_blocks[0].instructions;
    EXPECT_LT(find_idx(ni, "(set (reg:SI 14 t6) (mem:SI"),
              find_idx(ni, "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 9 t1)"))
        << neg.FormatSummary();
    const gcc_harness::RightInverseResult neg_res =
        verifier_.VerifySubfunctionBoundaryRightInverse(neg_fwd);
    EXPECT_TRUE(neg_res.matches) << neg_res.diff_detail;
  }

  // Part B (`reload1.c:6478-6482`): Rule 4 includes an adjacent caller-saved
  // `mtc1` input reload (`cons == i + 1`) in `input_groups[cons]` so when
  // `sched2` hoists sibling `$f6 = a2` ahead of load-stalled `$f4 = a0`,
  // `InvertScheduleBlock` sorts `($f4, $f6)` back into ascending operand
  // preorder and matches right-inverse (positive), while skipping a singleton
  // adjacent `is_caller_mtc1` (negative).
  auto build_mtc1_pre = [](bool has_sibling_f6) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.basic_block_live_at_start[0] = {6, 7, 16, 29, 31, 38, 39};
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DF 4 a0) (mem/u:DF (reg:SI 16 s0)))");
    b0.AddPatternOnly("(set (reg:DF 36 $f4) (reg:DF 4 a0))");
    if (has_sibling_f6) {
      b0.AddPatternOnly("(set (reg:DF 38 $f6) (reg:DF 6 a2))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 8 t0) (const_int 1))");
    }
    b0.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 36 $f4) (reg:DF 38 $f6))) "
        "(expr_list:REG_DEAD (reg:DF 36 $f4) (expr_list:REG_DEAD (reg:DF 38 $f6) (nil)))");
    b0.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    return cfg;
  };
  {
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::SubfunctionBoundarySnapshot pos_fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, build_mtc1_pre(/*has_sibling_f6=*/true),
        {}, 2, o2_prof.c_flags);
    ASSERT_LT(find_idx(pos_fwd.post_state.rpo_blocks[0].instructions,
                       "(set (reg:DF 38 $f6) (reg:DF 6 a2))"),
              find_idx(pos_fwd.post_state.rpo_blocks[0].instructions,
                       "(set (reg:DF 36 $f4) (reg:DF 4 a0))"))
        << pos_fwd.post_state.FormatSummary();
    const RtlControlFlowGraph pos = InvertScheduleBlock(pos_fwd.post_state, o2_prof);
    const auto& pi = pos.rpo_blocks[0].instructions;
    EXPECT_LT(find_idx(pi, "(set (reg:DF 36 $f4) (reg:DF 4 a0))"),
              find_idx(pi, "(set (reg:DF 38 $f6) (reg:DF 6 a2))"))
        << pos.FormatSummary();
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(pos_fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;

    const gcc_harness::SubfunctionBoundarySnapshot neg_fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, build_mtc1_pre(/*has_sibling_f6=*/false),
        {}, 2, o2_prof.c_flags);
    const RtlControlFlowGraph neg = InvertScheduleBlock(neg_fwd.post_state, o2_prof);
    const auto& ni = neg.rpo_blocks[0].instructions;
    EXPECT_EQ(ni, neg_fwd.post_state.rpo_blocks[0].instructions) << neg.FormatSummary();
    const gcc_harness::RightInverseResult neg_res =
        verifier_.VerifySubfunctionBoundaryRightInverse(neg_fwd);
    EXPECT_TRUE(neg_res.matches) << neg_res.diff_detail;
  }
}

TEST_F(InvertScheduleBlockTest, OutputSpillPrefSkipsSpillLoadProducerPositiveAndNegative) {
  // Mirrors `reload1.c:5641-6639`: a proven spill-slot input-reload load
  // `(set (reg:SI 13 t5) (zero_extend:SI (mem:QI (+ sp 39))))` is NEVER the
  // producer of an output-reload store. When `(set (mem:QI (+ sp 23)) (reg:QI 13 t5))`
  // follows an intervening store `(set (mem:QI (+ sp 16)) (reg:QI 14 t6))`,
  // `CollectProvenOutputSpillPreferences` must NOT hoist the `sp+23` store
  // ahead of `sp+16` (positive). Conversely, when `$13` comes from an ALU
  // producer `(set (reg:SI 13 t5) (xor:SI (reg:SI 13 t5) (const_int 1)))`,
  // `CollectProvenOutputSpillPreferences` DOES hoist the proven spill store
  // immediately after its ALU producer (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto find_idx = [](const std::vector<std::string>& insns, std::string_view needle) -> size_t {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return i;
    }
    return insns.size();
  };
  auto build_pre_cfg = [](bool spill_load_producer) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 16, 29, 31};
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    // Proven spill slots: `sp+36` (`SI`, subreg `QI` at `sp+39`) and `sp+31` (`QI`, bucket 24).
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    if (spill_load_producer) {
      b0.AddPatternOnly("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
      b0.AddPatternOnly(
          "(set (reg:SI 13 t5) (zero_extend:SI (mem:QI (plus:SI (reg:SI 29 sp) (const_int 39)))))");
      b0.AddPatternOnly("(set (reg:SI 14 t6) (mem/u:SI (reg:SI 16 s0)))");
      b0.AddPatternOnly("(set (mem:QI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:QI 14 t6))");
      b0.AddPatternOnly("(set (mem:QI (plus:SI (reg:SI 29 sp) (const_int 31))) (reg:QI 13 t5))");
    } else {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 13 t5) (div:SI (reg:SI 12 t4) (reg:SI 5 a1))) "
          "(set (reg:SI 9 t1) (mod:SI (reg:SI 12 t4) (reg:SI 5 a1))) "
          "(clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
          "(expr_list:REG_UNUSED (reg:SI 9 t1) (nil))");
      b0.AddPatternOnly("(set (mem:QI (plus:SI (reg:SI 29 sp) (const_int 31))) (reg:QI 13 t5))");
      b0.AddPatternOnly(
          "(set (reg:SI 10 t2) (plus:SI (reg:SI 13 t5) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:SI 13 t5) (nil))");
      b0.AddPatternOnly("(set (reg:SI 10 t2) (ashift:SI (reg:SI 10 t2) (const_int 2)))");
      b0.AddPatternOnly("(set (reg:SI 10 t2) (xor:SI (reg:SI 10 t2) (const_int 7)))");
      b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (const_int 3)))");
    }
    if (spill_load_producer) {
      b0.AddPatternOnly(
          "(set (reg:SI 8 t0) (zero_extend:SI (mem:QI (plus:SI (reg:SI 29 sp) (const_int 16)))))");
      b0.AddPatternOnly("(set (reg:SI 8 t0) (ashift:SI (reg:SI 8 t0) (const_int 2)))");
      b0.AddPatternOnly("(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (const_int 7)))");
      b0.AddPatternOnly(
          "(set (reg:SI 2 v0) (zero_extend:SI (mem:QI (plus:SI (reg:SI 29 sp) (const_int 31)))))");
      b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0)))");
    } else {
      b0.AddPatternOnly(
          "(set (reg:SI 2 v0) (zero_extend:SI (mem:QI (plus:SI (reg:SI 29 sp) (const_int 31)))))");
      b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 10 t2)))");
    }
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 12 t4)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    return cfg;
  };

  hooks_.ApplyCompilationProfile(o2_prof);
  // Positive: spill-load producer does NOT hoist `sb sp+31` ahead of `sb sp+16`.
  const gcc_harness::SubfunctionBoundarySnapshot pos_fwd = hooks_.ExecuteSubfunctionBoundary(
      gcc_harness::SubfunctionId::kScheduleBlockSched2, build_pre_cfg(/*spill_load_producer=*/true),
      {}, 2, o2_prof.c_flags);
  const RtlControlFlowGraph pos = InvertScheduleBlock(pos_fwd.post_state, o2_prof);
  const auto& pi = pos.rpo_blocks[0].instructions;
  EXPECT_LT(find_idx(pi, "(mem:QI (plus:SI (reg:SI 29 sp) (const_int 16)))"),
            find_idx(pi, "(mem:QI (plus:SI (reg:SI 29 sp) (const_int 31))) (reg:QI 13"))
      << pos.FormatSummary();
  EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(pos_fwd).matches);

  // Negative: `div` producer sinks `sb sp+31` below inheriting `addiu t2, t5, 1`
  // in `sched2`, and `CollectProvenOutputSpillPreferences` hoists `sb sp+31`
  // back immediately after `div`, ahead of `addiu t2, t5, 1`.
  const gcc_harness::SubfunctionBoundarySnapshot neg_fwd = hooks_.ExecuteSubfunctionBoundary(
      gcc_harness::SubfunctionId::kScheduleBlockSched2,
      build_pre_cfg(/*spill_load_producer=*/false), {}, 2, o2_prof.c_flags);
  ASSERT_LT(find_idx(neg_fwd.post_state.rpo_blocks[0].instructions,
                     "(plus:SI (reg:SI 13 t5) (const_int 1))"),
            find_idx(neg_fwd.post_state.rpo_blocks[0].instructions,
                     "(mem:QI (plus:SI (reg:SI 29 sp) (const_int 31))) (reg:QI 13"))
      << neg_fwd.post_state.FormatSummary();
  const RtlControlFlowGraph neg = InvertScheduleBlock(neg_fwd.post_state, o2_prof);
  const auto& ni = neg.rpo_blocks[0].instructions;
  EXPECT_LT(find_idx(ni, "(mem:QI (plus:SI (reg:SI 29 sp) (const_int 31))) (reg:QI 13"),
            find_idx(ni, "(plus:SI (reg:SI 13 t5) (const_int 1))"))
      << neg.FormatSummary();
  EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(neg_fwd).matches);
}

TEST_F(InvertScheduleBlockTest,
       Stage3ChainsCallerSaveBeforeSubregSpillUseAndPairsSameSlotSelfCopy) {
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mcpu=r4000"}};
  auto find_idx = [](absl::Span<const std::string> insns, std::string_view needle) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  // Positive: post-`sched2` block where `sched2` hoists caller-save restore
  // `lw $t0, 24($sp)` ahead of `sw $v0, 36($sp)` / second `(use (mem:DI [sp+32]))`
  // and separates same-slot spilled self-copy `ld $t2, 32($sp)` from
  // `sd $t2, 32($sp)`. Stage 3 must restore the contiguous pre-`sched2` chain
  // `[lw $t0, 24($sp), (use [sp+32]), sra $t0]` (not `[use2, lw $t0, sra]`) and
  // keep `ld $t2, 32($sp)` immediately ahead of `sd $t2, 32($sp)`.
  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kGreg;
  pre.sideband.frame_size_bytes = 64;
  pre.sideband.outgoing_args_size = 16;
  pre.sideband.frame_pointer_needed = false;
  pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
  pre.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
  RtlBasicBlock b0;
  b0.id = 0;
  b0.AddPatternOnly("(set (reg:SI 8 t0) (reg:SI 4 a0))");
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 8 t0))");
  b0.AddPatternOnly(
      "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Foo\"))) (const_int 16))) "
      "(clobber (reg:SI 31 ra)) ] )");
  b0.AddPatternOnly(
      "(clobber (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32)))) "
      "(insn_list:REG_LIBCALL (nil))");
  b0.AddPatternOnly("(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))))");
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 2 v0))");
  b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
  b0.AddPatternOnly("(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))))");
  b0.AddPatternOnly(
      "(set (reg:SI 8 t0) (ashiftrt:SI (reg:SI 8 t0) (const_int 31))) "
      "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 8 t0))");
  b0.AddPatternOnly("(set (reg:DI 10 t2) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))))");
  b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:DI 10 t2))");
  b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 2 v0) (const_int 1)))");
  b0.AddPatternOnly(
      "(set (reg/i:DI 2 v0) (ior:DI (reg:DI 10 t2) (reg:DI 10 t2))) "
      "(expr_list:REG_DEAD (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))) (nil))");
  b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
  b0.SyncRtlInsnsFromInstructions();
  pre.rpo_blocks = {std::move(b0)};
  hooks_.ApplyCompilationProfile(o2_prof);
  const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
      gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
  const auto& post_insns = fwd.post_state.rpo_blocks[0].instructions;
  auto find_nth_idx = [](absl::Span<const std::string> vec, std::string_view needle,
                         int nth) -> int {
    int seen = 0;
    for (size_t i = 0; i < vec.size(); ++i) {
      if (vec[i].find(needle) != std::string::npos) {
        if (seen == nth) return static_cast<int>(i);
        ++seen;
      }
    }
    return -1;
  };
  const int post_cs_idx =
      find_idx(post_insns, "(reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24)))");
  const int post_sw_lo_idx =
      find_idx(post_insns, "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 2");
  const int post_use2_idx =
      find_nth_idx(post_insns, "(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))))", 1);
  const int post_ld_idx =
      find_idx(post_insns, "(reg:DI 10 t2) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32)))");
  const int post_sd_idx =
      find_idx(post_insns, "(mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:DI 10");
  ASSERT_GE(post_cs_idx, 0) << fwd.post_state.FormatSummary();
  ASSERT_GE(post_sw_lo_idx, 0) << fwd.post_state.FormatSummary();
  ASSERT_GE(post_use2_idx, 0) << fwd.post_state.FormatSummary();
  ASSERT_GE(post_ld_idx, 0) << fwd.post_state.FormatSummary();
  ASSERT_GE(post_sd_idx, 0) << fwd.post_state.FormatSummary();
  ASSERT_LT(post_cs_idx, post_sw_lo_idx) << fwd.post_state.FormatSummary();
  ASSERT_LT(post_sw_lo_idx, post_use2_idx) << fwd.post_state.FormatSummary();
  ASSERT_GT(post_sd_idx, post_ld_idx + 1) << fwd.post_state.FormatSummary();

  const RtlControlFlowGraph inv = InvertScheduleBlock(fwd.post_state, o2_prof);
  const auto& insns = inv.rpo_blocks[0].instructions;
  const int cs_idx =
      find_idx(insns, "(reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24)))");
  const int sw_lo_idx =
      find_idx(insns, "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 2");
  const int use2_idx =
      find_nth_idx(insns, "(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))))", 1);
  const int sra_idx = find_idx(insns, "(ashiftrt:SI (reg:SI 8 t0) (const_int 31))");
  const int ld_idx =
      find_idx(insns, "(reg:DI 10 t2) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32)))");
  const int sd_idx = find_idx(insns, "(mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:DI 10");
  ASSERT_GE(cs_idx, 0);
  ASSERT_GE(sw_lo_idx, 0);
  ASSERT_GE(use2_idx, 0);
  ASSERT_GE(sra_idx, 0);
  ASSERT_GE(ld_idx, 0);
  ASSERT_GE(sd_idx, 0);
  EXPECT_LT(sw_lo_idx, cs_idx) << inv.FormatSummary();
  EXPECT_EQ(cs_idx + 1, use2_idx) << inv.FormatSummary();
  EXPECT_EQ(use2_idx + 1, sra_idx) << inv.FormatSummary();
  EXPECT_EQ(ld_idx + 1, sd_idx) << inv.FormatSummary();
  EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(fwd).matches);

  // Negative: a spill store `[sp+32]` fed by a load from a distinct proven
  // spill slot `[sp+40]` (where the loaded register remains live past the store
  // so it is not an input reload) is NOT forced adjacent by
  // `CollectProvenOutputSpillPreferences`.
  RtlControlFlowGraph neg_pre;
  neg_pre.pass = RtlPassKind::kGreg;
  neg_pre.sideband.frame_size_bytes = 64;
  neg_pre.sideband.outgoing_args_size = 16;
  neg_pre.sideband.frame_pointer_needed = false;
  neg_pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
  neg_pre.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
  RtlBasicBlock nb0;
  nb0.id = 0;
  nb0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 3)))");
  nb0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:SI 8 t0))");
  nb0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 5 a1) (const_int 5)))");
  nb0.AddPatternOnly("(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40))))");
  nb0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 8 t0) (const_int 1)))");
  nb0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (const_int 2)))");
  nb0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (const_int 3)))");
  nb0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (const_int 4)))");
  nb0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 10 t2))");
  nb0.AddPatternOnly("(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))))");
  nb0.AddPatternOnly("(set (reg:SI 12 t4) (plus:SI (reg:SI 10 t2) (reg:SI 11 t3)))");
  nb0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 12 t4) (reg:SI 9 t1)))");
  nb0.AddPatternOnly("(use (reg/i:SI 2 v0))");
  nb0.SyncRtlInsnsFromInstructions();
  neg_pre.rpo_blocks = {std::move(nb0)};
  const gcc_harness::SubfunctionBoundarySnapshot neg_fwd = hooks_.ExecuteSubfunctionBoundary(
      gcc_harness::SubfunctionId::kScheduleBlockSched2, neg_pre, {}, 2, o2_prof.c_flags);
  const auto& neg_post_insns = neg_fwd.post_state.rpo_blocks[0].instructions;
  const int neg_post_ld =
      find_idx(neg_post_insns, "(reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40)))");
  const int neg_post_st =
      find_idx(neg_post_insns, "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 10");
  ASSERT_GE(neg_post_ld, 0) << neg_fwd.post_state.FormatSummary();
  ASSERT_GE(neg_post_st, 0) << neg_fwd.post_state.FormatSummary();
  ASSERT_GT(neg_post_st, neg_post_ld + 1) << neg_fwd.post_state.FormatSummary();

  const RtlControlFlowGraph neg_inv = InvertScheduleBlock(neg_fwd.post_state, o2_prof);
  const auto& neg_insns = neg_inv.rpo_blocks[0].instructions;
  const int neg_ld =
      find_idx(neg_insns, "(reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 40)))");
  const int neg_st =
      find_idx(neg_insns, "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 10");
  ASSERT_GE(neg_ld, 0);
  ASSERT_GE(neg_st, 0);
  EXPECT_GT(neg_st, neg_ld + 1) << neg_inv.FormatSummary();
  EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(neg_fwd).matches);
}

TEST_F(InvertScheduleBlockTest,
       CollectProvenOutputSpillPreferencesPairsV1SpillUnderDiReturnPositiveAndNegative) {
  // Mirrors `reload1.c:6486-6490`: a function returning `DImode` has
  // `(use (reg/i:DI 2 v0))` covering both `$v0` (`2`) and `$v1` (`3`), yet
  // `$v1` is still an ordinary scratch register for intermediate `QImode`
  // output-reload spill stores `(set (mem:QI [sp+23]) (reg:QI 3 v1))`.
  // `CollectProvenOutputSpillPreferences` must NOT skip `$v1` due to
  // `use_pinned_regs` (positive), while leaving a non-stack memory store from
  // `$v1` unpaired (negative).
  const CompilationProfile o2_prof{2, {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}, {}};

  auto find_idx = [](const std::vector<std::string>& insns, std::string_view needle) {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  auto run_case = [&](bool use_proven_spill_slot) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.frame_size_bytes = 64;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 6 a2) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 8 t0) (const_int 2)))");
    b0.AddPatternOnly(
        "(set (reg:QI 3 v1) (mem/u:QI (plus:SI (reg:SI 4 a0) (const_int 2)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    if (use_proven_spill_slot) {
      b0.AddPatternOnly("(set (mem:QI (plus:SI (reg:SI 29 sp) (const_int 23))) (reg:QI 3 v1))");
    } else {
      b0.AddPatternOnly(
          "(set (mem:QI (reg:SI 5 a1)) (reg:QI 3 v1)) "
          "(expr_list:REG_DEAD (reg:QI 3 v1) (nil))");
    }
    b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 9 t1) (const_int 3)))");
    b0.AddPatternOnly("(set (reg:SI 11 t3) (plus:SI (reg:SI 10 t2) (const_int 4)))");
    b0.AddPatternOnly("(set (reg:SI 12 t4) (plus:SI (reg:SI 11 t3) (const_int 5)))");
    if (use_proven_spill_slot) {
      b0.AddPatternOnly("(set (reg:QI 13 t5) (mem:QI (plus:SI (reg:SI 29 sp) (const_int 23))))");
      b0.AddPatternOnly(
          "(set (reg:SI 12 t4) (plus:SI (reg:SI 12 t4) "
          "(subreg:SI (reg:QI 13 t5) 0)))");
    }
    b0.AddPatternOnly("(set (reg/i:DI 2 v0) (zero_extend:DI (reg:SI 12 t4)))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    pre.rpo_blocks = {std::move(b0)};
    return hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kScheduleBlockSched2, pre,
                                             {}, 2, o2_prof.c_flags);
  };

  // Positive: `sched2` separates `lbu $v1` from `sb $v1, 23($sp)`, and
  // `InvertScheduleBlock` re-pairs them adjacently despite `(use (reg/i:DI 2 v0))`.
  {
    const gcc_harness::SubfunctionBoundarySnapshot fwd = run_case(/*use_proven_spill_slot=*/true);
    const auto& post_insns = fwd.post_state.rpo_blocks[0].instructions;
    const int post_lbu = find_idx(post_insns, "(reg:QI 3 v1) (mem/u:QI");
    const int post_sb = find_idx(post_insns, "(const_int 23))) (reg:QI 3");
    ASSERT_GE(post_lbu, 0) << fwd.post_state.FormatSummary();
    ASSERT_GT(post_sb, post_lbu + 1) << fwd.post_state.FormatSummary();

    const RtlControlFlowGraph inv = InvertScheduleBlock(fwd.post_state, o2_prof);
    const auto& inv_insns = inv.rpo_blocks[0].instructions;
    const int inv_lbu = find_idx(inv_insns, "(reg:QI 3 v1) (mem/u:QI");
    const int inv_sb = find_idx(inv_insns, "(const_int 23))) (reg:QI 3");
    ASSERT_GE(inv_lbu, 0);
    EXPECT_EQ(inv_lbu + 1, inv_sb) << inv.FormatSummary();
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(fwd).matches);
  }

  // Negative: storing `$v1` into a non-stack memory address `(mem:QI a1)` is
  // NOT a proven output spill and is NOT forced adjacent after `sched2` separates them.
  {
    const gcc_harness::SubfunctionBoundarySnapshot fwd = run_case(/*use_proven_spill_slot=*/false);
    const auto& post_insns = fwd.post_state.rpo_blocks[0].instructions;
    const int post_lbu = find_idx(post_insns, "(reg:QI 3 v1) (mem/u:QI");
    const int post_sb = find_idx(post_insns, "(mem:QI (reg:SI 5 a1)) (reg:QI 3");
    ASSERT_GE(post_lbu, 0) << fwd.post_state.FormatSummary();
    ASSERT_GT(post_sb, post_lbu + 1) << fwd.post_state.FormatSummary();

    const RtlControlFlowGraph inv = InvertScheduleBlock(fwd.post_state, o2_prof);
    const auto& inv_insns = inv.rpo_blocks[0].instructions;
    const int inv_lbu = find_idx(inv_insns, "(reg:QI 3 v1) (mem/u:QI");
    const int inv_sb = find_idx(inv_insns, "(mem:QI (reg:SI 5 a1)) (reg:QI 3");
    ASSERT_GE(inv_lbu, 0);
    EXPECT_GT(inv_sb, inv_lbu + 1) << inv.FormatSummary();
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(fwd).matches);
  }
}

// Mirrors `caller-save.c:455-462` (`save_call_clobbered_regs`): verifies Stage 3
// canonicalizes contiguous caller-save stores immediately before a `CALL_INSN`
// into ascending hard-register order `(8, 9)` when verified against exact
// forward `kSched2` replay (positive), and leaves non-stack stores untouched
// (negative).
TEST_F(InvertScheduleBlockTest, CanonicalizeCallerSaveStoresBeforeCallPositiveAndNegative) {
  CompilationProfile o2_prof;
  o2_prof.optimize_level = 2;
  o2_prof.c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"};

  auto run_case = [&](bool stack_caller_save_slots) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.frame_size_bytes = 48;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.saved_gpr_regnos = {31};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0)))");
    if (stack_caller_save_slots) {
      // Pre-`sched2` ascending caller-save stores `(8, 9)` (`caller-save.c:455-462`):
      // GCC `sched2` flips them to `(9, 8)` because `lw $t0` has 2-cycle latency.
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 8 t0))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 9 t1))");
    } else {
      // Ordinary non-stack memory stores in `(9, 8)` order (NOT caller-save slots).
      b0.AddPatternOnly("(set (mem:SI (reg:SI 6 a2)) (reg:SI 9 t1))");
      b0.AddPatternOnly("(set (mem:SI (reg:SI 7 a3)) (reg:SI 8 t0))");
    }
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Helper\"))) (const_int "
        "16))) (clobber (reg:SI 31 ra)) ] )");
    if (stack_caller_save_slots) {
      b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
      b0.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b0.AddPatternOnly(
          "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
          "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0))) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    } else {
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 3)))");
    }
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    pre.rpo_blocks = {std::move(b0)};
    return hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kScheduleBlockSched2, pre,
                                             {}, 2, o2_prof.c_flags);
  };

  auto find_idx = [](const std::vector<std::string>& insns, std::string_view needle) {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) {
        return static_cast<int>(i);
      }
    }
    return -1;
  };

  // Positive: GCC `sched2` emits caller-save stores in `(9, 8)` order, and
  // `InvertScheduleBlock` canonicalizes them back to ascending `(8, 9)` before the call.
  {
    const gcc_harness::SubfunctionBoundarySnapshot fwd = run_case(/*stack_caller_save_slots=*/true);
    const auto& post_insns = fwd.post_state.rpo_blocks[0].instructions;
    const int post_t0 = find_idx(post_insns, "(const_int 24))) (reg:SI 8 t0)");
    const int post_t1 = find_idx(post_insns, "(const_int 28))) (reg:SI 9 t1)");
    ASSERT_GE(post_t0, 0) << fwd.post_state.FormatSummary();
    ASSERT_GE(post_t1, 0) << fwd.post_state.FormatSummary();
    ASSERT_LT(post_t1, post_t0) << fwd.post_state.FormatSummary();

    const RtlControlFlowGraph inv = InvertScheduleBlock(fwd.post_state, o2_prof);
    const auto& inv_insns = inv.rpo_blocks[0].instructions;
    const int inv_t0 = find_idx(inv_insns, "(const_int 24))) (reg:SI 8 t0)");
    const int inv_t1 = find_idx(inv_insns, "(const_int 28))) (reg:SI 9 t1)");
    ASSERT_GE(inv_t0, 0);
    ASSERT_GE(inv_t1, 0);
    EXPECT_LT(inv_t0, inv_t1) << inv.FormatSummary();
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(fwd).matches);
  }

  // Negative: ordinary non-stack stores via `$a2`/`$a3` remain in `(9, 8)` order.
  {
    const gcc_harness::SubfunctionBoundarySnapshot fwd =
        run_case(/*stack_caller_save_slots=*/false);
    const RtlControlFlowGraph inv = InvertScheduleBlock(fwd.post_state, o2_prof);
    const auto& inv_insns = inv.rpo_blocks[0].instructions;
    const int inv_a2 = find_idx(inv_insns, "(mem:SI (reg:SI 6 a2)) (reg:SI 9 t1)");
    const int inv_a3 = find_idx(inv_insns, "(mem:SI (reg:SI 7 a3)) (reg:SI 8 t0)");
    ASSERT_GE(inv_a2, 0) << inv.FormatSummary();
    ASSERT_GE(inv_a3, 0) << inv.FormatSummary();
    EXPECT_LT(inv_a2, inv_a3) << inv.FormatSummary();
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(fwd).matches);
  }
}

TEST_F(InvertScheduleBlockTest,
       ResinkSubregSpillMemClobberAndHoistLocalB0ArgCopyPositiveAndNegative) {
  const CompilationProfile o2_prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
  };
  auto find_idx = [](const std::vector<std::string>& insns, std::string_view needle) {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  // Part 1 (`reload1.c:2928-2934`, `optabs.c:2485-2498`): when `sched2` hoists
  // both `(clobber (mem:DI [sp+32])) (REG_LIBCALL)` and `(use (mem:DI [sp+32]))`
  // ahead of unrelated ALU/load ops, `InvertScheduleBlock` re-sinks both
  // markers immediately before the narrowed subreg write `(mem:SI [sp+36])`
  // (positive). When a full-width `(mem:DI [sp+32])` write intervenes first,
  // `clobber` stays ahead of the full-width store (negative).
  {
    auto run_spill_clobber = [&](bool intervening_full_store) {
      RtlControlFlowGraph pre;
      pre.pass = RtlPassKind::kGreg;
      pre.sideband.frame_size_bytes = 64;
      pre.sideband.outgoing_args_size = 16;
      pre.sideband.frame_pointer_needed = false;
      pre.sideband.saved_gpr_regnos = {31};
      pre.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31};
      RtlBasicBlock b0;
      b0.id = 0;
      b0.AddPatternOnly("(set (reg:SI 8 t0) (mem/u:SI (reg:SI 4 a0)))");
      b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 8 t0) (const_int 3)))");
      b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 9 t1) (const_int 5)))");
      b0.AddPatternOnly(
          "(clobber (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32)))) "
          "(insn_list:REG_LIBCALL (nil))");
      if (intervening_full_store) {
        b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:DI 4 a0))");
      }
      b0.AddPatternOnly("(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 6 a2))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 6 a2))");
      b0.AddPatternOnly("(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
      b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 10 t2) (reg:SI 11 t3)))");
      b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
      b0.SyncRtlInsnsFromInstructions();
      pre.rpo_blocks = {std::move(b0)};
      hooks_.ApplyCompilationProfile(o2_prof);
      return hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kScheduleBlockSched2,
                                               pre, {}, 2, o2_prof.c_flags);
    };

    const gcc_harness::SubfunctionBoundarySnapshot pos_fwd =
        run_spill_clobber(/*intervening_full_store=*/false);
    const RtlControlFlowGraph pos = InvertScheduleBlock(pos_fwd.post_state, o2_prof);
    const auto& pi = pos.rpo_blocks[0].instructions;
    const int pos_clob = find_idx(pi, "(clobber (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))))");
    const int pos_use = find_idx(pi, "(use (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))))");
    const int pos_sw36 =
        find_idx(pi, "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 6 a2))");
    ASSERT_GE(pos_clob, 0) << pos.FormatSummary();
    ASSERT_GE(pos_use, 0) << pos.FormatSummary();
    ASSERT_GE(pos_sw36, 0) << pos.FormatSummary();
    EXPECT_EQ(pos_clob + 1, pos_use) << pos.FormatSummary();
    EXPECT_EQ(pos_use + 1, pos_sw36) << pos.FormatSummary();
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(pos_fwd).matches);

    const gcc_harness::SubfunctionBoundarySnapshot neg_fwd =
        run_spill_clobber(/*intervening_full_store=*/true);
    const RtlControlFlowGraph neg = InvertScheduleBlock(neg_fwd.post_state, o2_prof);
    const auto& ni = neg.rpo_blocks[0].instructions;
    const int neg_clob = find_idx(ni, "(clobber (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))))");
    const int neg_full =
        find_idx(ni, "(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:DI 4 a0))");
    ASSERT_GE(neg_clob, 0) << neg.FormatSummary();
    ASSERT_GE(neg_full, 0) << neg.FormatSummary();
    EXPECT_LT(neg_clob, neg_full) << neg.FormatSummary();
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(neg_fwd).matches);
  }

  // Part 2 (`sched.c:3191-3215`, `local-alloc.c:1662-1695`): in B0, when a
  // block-local (non-live-out) entry-arg copy `$8 t0 = $5 a1` is sunk by
  // `sched2` below an earlier load `lbu $6 a2, 0($3 v1)` following an earlier
  // entry-arg copy `$3 v1 = $4 a0` (`3 < 8`), `InvertScheduleBlock` hoists
  // `$8 t0 = $5 a1` back ahead of `lbu` (positive). When `$3 v1` is instead
  // defined by a non-arg-copy load (not an entry-arg copy), the later copy is
  // not hoisted above it (negative).
  {
    auto build_b0_case = [&](bool prev_is_arg_copy) {
      RtlControlFlowGraph pre;
      pre.pass = RtlPassKind::kGreg;
      pre.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
      RtlBasicBlock b0;
      b0.id = 0;
      if (prev_is_arg_copy) {
        b0.AddPatternOnly(
            "(set (reg:SI 3 v1) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
        b0.AddPatternOnly(
            "(set (reg:SI 8 t0) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
        b0.AddPatternOnly("(set (reg:SI 6 a2) (zero_extend:SI (mem/u:QI (reg:SI 3 v1))))");
      } else {
        b0.AddPatternOnly(
            "(set (reg:SI 3 v1) (mem/u:SI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) "
            "(nil))");
        b0.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 3 v1) (const_int 1)))");
        b0.AddPatternOnly(
            "(set (reg:SI 8 t0) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
      }
      b0.AddPatternOnly("(set (reg:SI 4 a0) (const_int 0))");
      b0.AddPatternOnly("(set (reg:SI 10 t2) (ashift:SI (reg:SI 6 a2) (const_int 24)))");
      b0.AddPatternOnly("(set (reg:SI 11 t3) (ashiftrt:SI (reg:SI 10 t2) (const_int 24)))");
      b0.AddPatternOnly(
          "(set (reg:SI 12 t4) (zero_extend:SI (mem/u:QI (reg:SI 8 t0)))) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
      b0.AddPatternOnly("(set (reg:SI 13 t5) (plus:SI (reg:SI 11 t3) (reg:SI 12 t4)))");
      b0.AddPatternOnly("(set (reg:SI 13 t5) (plus:SI (reg:SI 13 t5) (reg:SI 4 a0)))");
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 13 t5) (reg:SI 3 v1))) "
          "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
      b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
      b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      b0.SyncRtlInsnsFromInstructions();
      pre.rpo_blocks = {std::move(b0)};
      hooks_.ApplyCompilationProfile(o2_prof);
      return hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kScheduleBlockSched2,
                                               pre, {}, 2, o2_prof.c_flags);
    };

    const gcc_harness::SubfunctionBoundarySnapshot pos_fwd =
        build_b0_case(/*prev_is_arg_copy=*/true);
    const RtlControlFlowGraph pos = InvertScheduleBlock(pos_fwd.post_state, o2_prof);
    const auto& pi = pos.rpo_blocks[0].instructions;
    const int pos_copy = find_idx(pi, "(set (reg:SI 8 t0) (reg:SI 5 a1))");
    const int pos_lbu = find_idx(pi, "(zero_extend:SI (mem/u:QI (reg:SI 3 v1)))");
    ASSERT_GE(pos_copy, 0) << pos.FormatSummary();
    ASSERT_GE(pos_lbu, 0) << pos.FormatSummary();
    EXPECT_LT(pos_copy, pos_lbu) << pos.FormatSummary();
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(pos_fwd).matches);

    const gcc_harness::SubfunctionBoundarySnapshot neg_fwd =
        build_b0_case(/*prev_is_arg_copy=*/false);
    const RtlControlFlowGraph neg = InvertScheduleBlock(neg_fwd.post_state, o2_prof);
    const auto& ni = neg.rpo_blocks[0].instructions;
    const int neg_load = find_idx(ni, "(set (reg:SI 3 v1) (mem/u:SI (reg:SI 4 a0)))");
    const int neg_copy = find_idx(ni, "(set (reg:SI 8 t0) (reg:SI 5 a1))");
    ASSERT_GE(neg_load, 0) << neg.FormatSummary();
    ASSERT_GE(neg_copy, 0) << neg.FormatSummary();
    EXPECT_LT(neg_load, neg_copy) << neg.FormatSummary();
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(neg_fwd).matches);
  }
}

TEST_F(InvertScheduleBlockTest,
       RejoinSplitLibcallAndSinkLuidBlockedCallerSaveRestoresPositiveAndNegative) {
  // Mirrors `optabs.c:2485-2526` (`emit_no_conflict_block`),
  // `caller-save.c:410-411, 573-629` (`restore_referenced_regs`), and
  // `sched.c:2385-2429` (`INSN_LUID` tie-breaking): when `sched2` splits a
  // multi-word `REG_LIBCALL` sequence and hoists a later caller-save restore's
  // consumer ahead of an earlier LUID-blocked caller-save restore's consumer,
  // `InvertScheduleBlock` rejoins the `REG_LIBCALL` group and sinks the
  // LUID-blocked restores before their consumers (positive). When a RAW dep
  // prevents reordering the two consumers, the legal post-call order is
  // preserved (negative).
  const CompilationProfile o2_prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
  };
  auto find_idx = [](const std::vector<std::string>& insns, std::string_view needle) {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  auto run_case = [&](bool raw_blocks_reorder) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.frame_size_bytes = 64;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.saved_gpr_regnos = {31};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 8 t0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 9 t1))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Helper\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 8 t0) (const_int 5)))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b0.AddPatternOnly("(clobber (reg:DI 6 a2)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly(
        raw_blocks_reorder
            ? "(set (subreg:SI (reg:DI 6 a2) 1) (plus:SI (reg:SI 16 s0) (reg:SI 10 t2)))"
            : "(set (subreg:SI (reg:DI 6 a2) 1) (reg:SI 16 s0))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 6 a2) 0) (ashiftrt:SI (reg:SI 9 t1) (const_int 31))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 11 t3) (plus:SI (subreg:SI (reg:DI 6 a2) 0) (subreg:SI (reg:DI 6 a2) 1)))");
    b0.AddPatternOnly("(set (reg:SI 11 t3) (plus:SI (reg:SI 11 t3) (reg:SI 10 t2)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 11 t3) (reg:SI 16 s0)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    pre.rpo_blocks = {std::move(b0)};
    hooks_.ApplyCompilationProfile(o2_prof);
    return hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kScheduleBlockSched2, pre,
                                             {}, 2, o2_prof.c_flags);
  };

  for (bool raw_blocks_reorder : {false, true}) {
    const gcc_harness::SubfunctionBoundarySnapshot fwd = run_case(raw_blocks_reorder);
    const RtlControlFlowGraph inv = InvertScheduleBlock(fwd.post_state, o2_prof);
    const auto& ii = inv.rpo_blocks[0].instructions;
    const int clob = find_idx(ii, "(clobber (reg:DI 6 a2))");
    const int sub1 = find_idx(ii, "(subreg:SI (reg:DI 6 a2) 1)");
    const int sub0 = find_idx(ii, "(subreg:SI (reg:DI 6 a2) 0)");
    const int t2_def = find_idx(ii, "(set (reg:SI 10 t2) (plus:SI (reg:SI 8 t0)");
    ASSERT_GE(clob, 0) << inv.FormatSummary();
    ASSERT_GE(sub1, 0) << inv.FormatSummary();
    ASSERT_GE(sub0, 0) << inv.FormatSummary();
    ASSERT_GE(t2_def, 0) << inv.FormatSummary();
    EXPECT_LT(clob, sub1) << inv.FormatSummary();
    EXPECT_LT(sub1, sub0) << inv.FormatSummary();
    if (raw_blocks_reorder) {
      EXPECT_LT(t2_def, sub1) << inv.FormatSummary();
    } else {
      // Split `REG_LIBCALL` prefix rejoined cleanly (`clob`..`sub0` contiguous).
      EXPECT_LE(sub0 - clob, 3) << inv.FormatSummary();
    }
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(fwd).matches);
  }
}

TEST_F(InvertScheduleBlockTest, RejoinSplitLibcallGuardsRegDeadAndReloadContiguityNegative) {
  // Mirrors `flow.c:2504-2529` (`REG_DEAD` reader order) and
  // `reload1.c:emit_reload_insns` (adjacent MD/reload contiguity pairs):
  // 1. `HasMovePastHazard` rejects sinking a split `REG_LIBCALL` prefix
  //    reading `$s0` past an intervening reader carrying `(REG_DEAD (reg:SI 16 s0))`.
  // 2. `SplitsAdjacentReloadPairAtBoundary` rejects inserting a relocated
  //    LUID-blocked caller-save unit between an adjacent `(div, mflo)` MD
  //    output-reload pair.
  const CompilationProfile o2_prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
  };
  auto find_idx = [](const std::vector<std::string>& insns, std::string_view needle) {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  // Negative 1: intervening `(REG_DEAD (reg:SI 16 s0))` blocks sinking `subreg 1`
  // (which also reads `$s0`) past `t2_def`, preserving `REG_DEAD` reader order.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 31};
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 16, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 64)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 8 t0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 9 t1))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Helper\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 2 v0))");
    b0.AddPatternOnly("(clobber (reg:DI 6 a2)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 6 a2) 1) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly(
        "(set (reg:SI 10 t2) (plus:SI (reg:SI 8 t0) (reg:SI 16 s0))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 6 a2) 0) (ashiftrt:SI (reg:SI 9 t1) (const_int 31))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 11 t3) (plus:SI (subreg:SI (reg:DI 6 a2) 0) (subreg:SI (reg:DI 6 a2) 1)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 11 t3) (reg:SI 10 t2)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};

    const RtlControlFlowGraph inv = InvertScheduleBlock(cfg, o2_prof);
    const auto& ii = inv.rpo_blocks[0].instructions;
    const int sub1 = find_idx(ii, "(subreg:SI (reg:DI 6 a2) 1)");
    const int t2_dead = find_idx(ii, "REG_DEAD (reg:SI 16 s0)");
    ASSERT_GE(sub1, 0) << inv.FormatSummary();
    ASSERT_GE(t2_dead, 0) << inv.FormatSummary();
    EXPECT_LT(sub1, t2_dead) << inv.FormatSummary();
  }

  // Negative 2: adjacent `(div, mflo)` MD output-reload pair at the insertion
  // boundary (`max_blocked_stop + 1`) is never split by
  // `SinkLuidBlockedCallerSaveRestoreGroups`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 31};
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 16, 17, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 64)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 8 t0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 9 t1))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Helper\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b0.AddPatternOnly("(set (reg:SI 11 t3) (plus:SI (reg:SI 9 t1) (const_int 7)))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 65 lo) (div:SI (reg:SI 8 t0) (reg:SI 17 s1))) "
        "(set (reg:SI 64 hi) (mod:SI (reg:SI 8 t0) (reg:SI 17 s1))) ] )");
    b0.AddPatternOnly("(set (reg:SI 10 t2) (reg:SI 65 lo))");
    b0.AddPatternOnly("(set (reg:SI 12 t4) (plus:SI (reg:SI 10 t2) (reg:SI 11 t3)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 12 t4) (reg:SI 16 s0)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    const RtlControlFlowGraph inv = InvertScheduleBlock(cfg, o2_prof);
    const auto& ii = inv.rpo_blocks[0].instructions;
    const int div_idx = find_idx(ii, "(div:SI (reg:SI 8 t0)");
    const int mflo_idx = find_idx(ii, "(set (reg:SI 10 t2) (reg:SI 65 lo))");
    ASSERT_GE(div_idx, 0) << inv.FormatSummary();
    ASSERT_GE(mflo_idx, 0) << inv.FormatSummary();
    EXPECT_EQ(div_idx + 1, mflo_idx) << inv.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest, ResolveLocalAllocPriorityInversionsPositiveAndNegative) {
  // Mirrors `local-alloc.c:1266-1297, 1469-1540, 1598-1695, 2108-2182` +
  // `optabs.c:2485-2526` + `flow.c:2504-2534` + `reload1.c:emit_reload_insns`:
  // 1. Positive (Move Type 1): when `sched2` hoists a `DI` `REG_LIBCALL` def
  //    unit ahead of independent `[sp+off]`-reloaded `REG_LIBCALL` units so a
  //    higher-numbered `DI` qty (`$4 a0`) gains higher `block_alloc` priority
  //    than `$2 v0`, `InvertScheduleBlock` re-sinks the full 3-insn `$2 v0`
  //    unit after the intervening units while preserving exact real-GCC
  //    `kSched2` replay.
  // 2. Positive (Move Type 2): when `sched2` hoists a higher-numbered local
  //    register's (`$6 a2`'s) death chain `{t2, t4}` ahead of `$3 v1`'s
  //    `[sp+32]`-reloaded death insn, `InvertScheduleBlock` sinks `$6 a2`'s
  //    death chain `{t2, t4}` past `$3 v1`'s death insn so `pri($3) > pri($6)`
  //    while preserving exact real-GCC `kSched2` replay.
  // 3. Negative: an intervening `(REG_DEAD (reg:SI 16 s0))` reader (`HasMovePastHazard`)
  //    or adjacent `(div, mflo)` boundary (`SplitsAdjacentReloadPairAtBoundary`)
  //    strictly blocks unsound sinking.
  const CompilationProfile o2_prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
  };
  auto find_idx = [](const std::vector<std::string>& insns, std::string_view needle) {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  // Positive 1 (Move Type 1): real GCC `sched2` hoists `$2 v0`'s fast `DI`
  // `REG_LIBCALL` def unit ahead of `[sp+32]`-reloaded `$16 s0` during its
  // 3-cycle load-delay slots, creating a `($2, $4)` local priority inversion;
  // `TrySinkDiLibcallForInversion` sinks `$2 v0`'s unit back after `$16 s0`
  // and passes `VerifySubfunctionBoundaryRightInverse`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.frame_size_bytes = 64;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 31};
    pre.sideband.basic_block_live_at_start[0] = {6, 7, 18, 19, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(clobber (reg:DI 4 a0)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 4 a0) 1) (reg:SI 19 s3)) "
        "(expr_list:REG_DEAD (reg:SI 19 s3) (expr_list:REG_NO_CONFLICT (reg:SI 19 s3) (nil)))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 4 a0) 0) (const_int 0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 19 s3) (nil))");
    b0.AddPatternOnly("(clobber (reg:DI 18 s2)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 18 s2) 1) (reg:SI 18 s2)) "
        "(expr_list:REG_DEAD (reg:SI 18 s2) (expr_list:REG_NO_CONFLICT (reg:SI 18 s2) (nil)))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 18 s2) 0) (const_int 0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 18 s2) (nil))");
    b0.AddPatternOnly("(clobber (reg:DI 16 s0)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 11 t3) (plus:SI (reg:SI 6 a2) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 11 t3)) "
        "(expr_list:REG_DEAD (reg:SI 11 t3) (nil))");
    b0.AddPatternOnly("(set (reg:SI 13 t5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 16 s0) 1) (reg:SI 13 t5)) "
        "(expr_list:REG_DEAD (reg:SI 13 t5) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (nil)))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 16 s0) 0) (const_int 0))");
    b0.AddPatternOnly("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 2 v0) 1) (reg:SI 7 a3)) "
        "(expr_list:REG_DEAD (reg:SI 7 a3) (expr_list:REG_NO_CONFLICT (reg:SI 7 a3) (nil)))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 2 v0) 0) (const_int 0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 7 a3) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 4 a0) (plus:DI (reg:DI 4 a0) (reg:DI 18 s2))) "
        "(clobber (reg:SI 6 a2)) ] ) "
        "(expr_list:REG_DEAD (reg:DI 4 a0) (expr_list:REG_DEAD (reg:DI 18 s2) "
        "(expr_list:REG_UNUSED (reg:SI 6 a2) (nil))))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 4 a0) (plus:DI (reg:DI 4 a0) (reg:DI 16 s0))) "
        "(clobber (reg:SI 6 a2)) ] ) "
        "(expr_list:REG_DEAD (reg:DI 4 a0) (expr_list:REG_DEAD (reg:DI 16 s0) "
        "(expr_list:REG_UNUSED (reg:SI 6 a2) (nil))))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 4 a0) (plus:DI (reg:DI 4 a0) (reg:DI 2 v0))) "
        "(clobber (reg:SI 6 a2)) ] ) "
        "(expr_list:REG_DEAD (reg:DI 4 a0) (expr_list:REG_DEAD (reg:DI 2 v0) "
        "(expr_list:REG_UNUSED (reg:SI 6 a2) (nil))))");
    b0.AddPatternOnly(
        "(set (reg/i:DI 2 v0) (not:DI (reg:DI 4 a0))) "
        "(expr_list:REG_DEAD (reg:DI 4 a0) (nil))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    pre.rpo_blocks = {std::move(b0)};

    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
    const auto& post_ii = fwd.post_state.rpo_blocks[0].instructions;
    const int post_v0_clob = find_idx(post_ii, "(clobber (reg:DI 2 v0))");
    const int post_s0_sub0 = find_idx(post_ii, "(set (subreg:SI (reg:DI 16 s0) 0)");
    ASSERT_GE(post_v0_clob, 0) << fwd.post_state.FormatSummary();
    ASSERT_GE(post_s0_sub0, 0) << fwd.post_state.FormatSummary();
    ASSERT_LT(post_v0_clob, post_s0_sub0) << fwd.post_state.FormatSummary();

    const RtlControlFlowGraph inv = InvertScheduleBlock(fwd.post_state, o2_prof);
    const auto& ii = inv.rpo_blocks[0].instructions;
    const int v0_clob = find_idx(ii, "(clobber (reg:DI 2 v0))");
    const int s0_sub0 = find_idx(ii, "(set (subreg:SI (reg:DI 16 s0) 0)");
    ASSERT_GE(v0_clob, 0) << inv.FormatSummary();
    ASSERT_GE(s0_sub0, 0) << inv.FormatSummary();
    EXPECT_GT(v0_clob, s0_sub0) << inv.FormatSummary();
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(fwd).matches);
  }

  // Positive 2 (Move Type 2) + Negative 1 (`REG_DEAD` reader order hazard):
  // - Positive (`reg_dead_blocks == false`): `kSched1`-achievable block where
  //   `$3 v1` dies at `t3 = v1 + t7` (consuming a `[sp+32]` spill reload) ahead
  //   of `$6 a2`'s 2-insn death chain `{t2, t4}`. Because `lw t7, [sp+32]` has
  //   3-cycle load latency in `kSched2`, real GCC `kSched2` fills its delay
  //   slots with `{t2, t4}`, inverting `pri($6) > pri($3)`. Sinking `{t2, t4}`
  //   past `t3` resolves `($3, $6)`, replays `kSched2`, is `kSched1`-achievable,
  //   and passes `VerifySubfunctionBoundaryRightInverse`.
  // - Negative (`reg_dead_blocks == true`): an intervening `(REG_DEAD s0)` on
  //   `$3 v1`'s death insn blocks sinking `$6 a2`'s reader of `s0` past it.
  for (bool reg_dead_blocks : {false, true}) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.frame_size_bytes = 64;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.frame_pointer_needed = false;
    if (reg_dead_blocks) {
      pre.sideband.saved_gpr_regnos = {16};
    }
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 16, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(
        "(set (reg:SI 3 v1) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 6 a2) (reg:SI 5 a1)) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 3 v1) (const_int 11)))");
    if (!reg_dead_blocks) {
      b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 6 a2) (const_int 13)))");
      b0.AddPatternOnly(
          "(set (reg:SI 14 t6) (plus:SI (reg:SI 3 v1) (reg:SI 7 a3))) "
          "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
      b0.AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 14 t6)) "
          "(expr_list:REG_DEAD (reg:SI 14 t6) (nil))");
      b0.AddPatternOnly(
          "(set (reg:SI 10 t2) (plus:SI (reg:SI 6 a2) (reg:SI 9 t1))) "
          "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
      b0.AddPatternOnly("(set (reg:SI 15 t7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))))");
      b0.AddPatternOnly(
          "(set (reg:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 15 t7))) "
          "(expr_list:REG_DEAD (reg:SI 3 v1) "
          "(expr_list:REG_DEAD (reg:SI 15 t7) "
          "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (nil))))");
      b0.AddPatternOnly(
          "(set (reg:SI 12 t4) (plus:SI (reg:SI 6 a2) (reg:SI 10 t2))) "
          "(expr_list:REG_DEAD (reg:SI 6 a2) (expr_list:REG_DEAD (reg:SI 10 t2) (nil)))");
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 12 t4))) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 12 t4) (nil)))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 6 a2) (const_int 13)))");
      b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 6 a2) (reg:SI 9 t1)))");
      // Already before `$3 v1`'s `(REG_DEAD s0)` in `pre`; cannot be sunk past it.
      b0.AddPatternOnly(
          "(set (reg:SI 12 t4) (plus:SI (reg:SI 6 a2) (reg:SI 16 s0))) "
          "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
      b0.AddPatternOnly(
          "(set (reg:SI 11 t3) (plus:SI (reg:SI 3 v1) (reg:SI 16 s0))) "
          "(expr_list:REG_DEAD (reg:SI 3 v1) (expr_list:REG_DEAD (reg:SI 16 s0) (nil)))");
      b0.AddPatternOnly(
          "(set (reg:SI 11 t3) (plus:SI (reg:SI 11 t3) (reg:SI 10 t2))) "
          "(expr_list:REG_DEAD (reg:SI 10 t2) (nil))");
      b0.AddPatternOnly(
          "(set (reg:SI 11 t3) (plus:SI (reg:SI 11 t3) (reg:SI 7 a3))) "
          "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
      b0.AddPatternOnly(
          "(set (reg:SI 11 t3) (plus:SI (reg:SI 11 t3) (reg:SI 9 t1))) "
          "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 11 t3) (reg:SI 12 t4))) "
          "(expr_list:REG_DEAD (reg:SI 11 t3) (expr_list:REG_DEAD (reg:SI 12 t4) (nil)))");
    }
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    pre.rpo_blocks = {std::move(b0)};

    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
    const auto& post_ii = fwd.post_state.rpo_blocks[0].instructions;
    const int post_a2_dead = find_idx(post_ii, "REG_DEAD (reg:SI 6 a2)");
    const int post_v1_dead = find_idx(post_ii, "REG_DEAD (reg:SI 3 v1)");
    ASSERT_GE(post_a2_dead, 0) << fwd.post_state.FormatSummary();
    ASSERT_GE(post_v1_dead, 0) << fwd.post_state.FormatSummary();
    ASSERT_LT(post_a2_dead, post_v1_dead) << fwd.post_state.FormatSummary();

    const RtlControlFlowGraph inv = InvertScheduleBlock(fwd.post_state, o2_prof);
    const auto& ii = inv.rpo_blocks[0].instructions;
    const int a2_dead = find_idx(ii, "REG_DEAD (reg:SI 6 a2)");
    const int v1_dead = find_idx(ii, "REG_DEAD (reg:SI 3 v1)");
    ASSERT_GE(a2_dead, 0) << inv.FormatSummary();
    ASSERT_GE(v1_dead, 0) << inv.FormatSummary();
    if (reg_dead_blocks) {
      EXPECT_LT(a2_dead, v1_dead) << inv.FormatSummary();
    } else {
      EXPECT_GT(a2_dead, v1_dead) << inv.FormatSummary();
      EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(fwd).matches);
    }
  }

  // Negative 2 (`SplitsAdjacentReloadPairAtBoundary`): an adjacent `(div, mflo)`
  // MD output-reload pair at `$3 v1`'s death boundary must never be split by
  // sinking `$8 t0`'s death chain between the `div` and `mflo` insns.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {18, 22, 31};
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 64)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (reg:SI 3 v1) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.AddPatternOnly("(set (reg:SI 6 a2) (zero_extend:SI (mem/u:QI (reg:SI 3 v1))))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (zero_extend:SI (mem/u:QI (reg:SI 8 t0))))");
    b0.AddPatternOnly(
        "(set (reg:SI 18 s2) (zero_extend:SI (mem/u:QI (plus:SI (reg:SI 8 t0) (const_int 1)))))");
    b0.AddPatternOnly(
        "(set (reg:SI 22 s6) (zero_extend:SI (mem/u:QI (plus:SI (reg:SI 8 t0) (const_int 2))))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 10 t2) (zero_extend:SI (mem/u:QI (plus:SI (reg:SI 3 v1) (const_int 1)))))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 65 lo) (div:SI (reg:SI 10 t2) (reg:SI 3 v1))) "
        "(set (reg:SI 64 hi) (mod:SI (reg:SI 10 t2) (reg:SI 3 v1))) ] ) "
        "(expr_list:REG_DEAD (reg:SI 10 t2) (expr_list:REG_DEAD (reg:SI 3 v1) (nil)))");
    b0.AddPatternOnly(
        "(set (reg:SI 11 t3) (reg:SI 65 lo)) (expr_list:REG_DEAD (reg:SI 65 lo) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 12 t4) (plus:SI (reg:SI 22 s6) (reg:SI 18 s2))) "
        "(expr_list:REG_DEAD (reg:SI 22 s6) (expr_list:REG_DEAD (reg:SI 18 s2) (nil)))");
    b0.AddPatternOnly(
        "(set (reg:SI 12 t4) (plus:SI (reg:SI 12 t4) (reg:SI 11 t3))) "
        "(expr_list:REG_DEAD (reg:SI 11 t3) (nil))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 12 t4) (reg:SI 7 a3))) "
        "(expr_list:REG_DEAD (reg:SI 12 t4) (expr_list:REG_DEAD (reg:SI 7 a3) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};

    const RtlControlFlowGraph inv = InvertScheduleBlock(cfg, o2_prof);
    const auto& ii = inv.rpo_blocks[0].instructions;
    const int div_idx = find_idx(ii, "(div:SI");
    const int mflo_idx = find_idx(ii, "(set (reg:SI 11 t3) (reg:SI 65 lo))");
    ASSERT_GE(div_idx, 0) << inv.FormatSummary();
    ASSERT_GE(mflo_idx, 0) << inv.FormatSummary();
    EXPECT_EQ(mflo_idx, div_idx + 1) << inv.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest,
       SinkPreScratchDeadChainsRespectsHardRegnoModeOkForSfScratchPositiveAndNegative) {
  // Mirrors `local-alloc.c:2158-2177` (`find_free_reg`) +
  // `config/mips/mips.h:1273-1274` (`HARD_REGNO_MODE_OK`): under `-mfp32`,
  // odd FPRs (`$f1`, `$f3`) are NOT legal candidates for an `SFmode` scratch
  // on `fix_truncsfsi2`. With `$f0` and `$f2` live across `fix_truncsfsi2`
  // (`clobber (reg:SF 36 $f4)`), `fix_truncsfsi2` has no missing barriers, so
  // `SinkPreScratchDeadChainsIfVerified` sinks an earlier `(REG_DEAD $f4)`
  // chain past `fix_truncdfsi2` (`clobber (reg:DF 38 $f6)`) while keeping it
  // ahead of `fix_truncsfsi2` (positive). Under `-mfp64` where odd FPRs ARE
  // legal for `SFmode`, `fix_truncsfsi2` sees free odd FPRs and pushes `last_p`
  // past `fix_truncdfsi2` so `(REG_DEAD $f4)` cannot sink across `fix_truncdfsi2`
  // (negative).
  const CompilationProfile mfp32_prof{.optimize_level = 2,
                                      .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile mfp64_prof{
      .optimize_level = 2, .c_flags = {"-O2", "-mips3", "-mgp64", "-mfp64", "-mcpu=r4000"}};
  auto find_idx = [](const std::vector<std::string>& insns, std::string_view needle) {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };
  auto run_case = [&](const CompilationProfile& prof) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.is_leaf_function = true;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DF 32 $f0) (mem/u:DF (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:DF 34 $f2) (mem/u:DF (plus:SI (reg:SI 4 a0) (const_int 8))))");
    b0.AddPatternOnly(
        "(set (reg:DF 36 $f4) (mem/u:DF (plus:SI (reg:SI 4 a0) (const_int 16)))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SF 42 $f10) (mem/u:SF (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (fix:SI (reg:DF 32 $f0))) "
        "(clobber (reg:SI 3 v1)) (clobber (reg:DF 38 $f6)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 3 v1) (expr_list:REG_UNUSED (reg:DF 38 $f6) (nil)))");
    b0.AddPatternOnly(
        "(set (reg:DF 40 $f8) (plus:DF (reg:DF 36 $f4) (reg:DF 34 $f2))) "
        "(expr_list:REG_DEAD (reg:DF 36 $f4) (nil))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 3 v1) (fix:SI (reg:SF 42 $f10))) "
        "(clobber (reg:SI 4 a0)) (clobber (reg:SF 36 $f4)) ] ) "
        "(expr_list:REG_DEAD (reg:SF 42 $f10) (expr_list:REG_UNUSED (reg:SI 4 a0) "
        "(expr_list:REG_UNUSED (reg:SF 36 $f4) (nil))))");
    b0.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    b0.AddPatternOnly(
        "(set (mem:SI (reg:SI 6 a2)) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (expr_list:REG_DEAD (reg:SI 2 v0) (nil)))");
    b0.AddPatternOnly(
        "(set (reg:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 40 $f8))) "
        "(expr_list:REG_DEAD (reg:DF 40 $f8) (nil))");
    b0.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 34 $f2))) "
        "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))");
    b0.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b0.SyncRtlInsnsFromInstructions();
    pre.rpo_blocks = {std::move(b0)};

    hooks_.ApplyCompilationProfile(prof);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, prof.c_flags);
    const RtlControlFlowGraph inv = InvertScheduleBlock(fwd.post_state, prof);
    const auto& ii = inv.rpo_blocks[0].instructions;
    return std::make_tuple(find_idx(ii, "REG_DEAD (reg:DF 36 $f4)"),
                           find_idx(ii, "(clobber (reg:DF 38 $f6))"),
                           find_idx(ii, "(clobber (reg:SF 36 $f4))"), inv.FormatSummary(),
                           verifier_.VerifySubfunctionBoundaryRightInverse(fwd).matches);
  };

  const auto [pos_f4, pos_fixdf, pos_fixsf, pos_sum, pos_ok] = run_case(mfp32_prof);
  ASSERT_GE(pos_f4, 0) << pos_sum;
  ASSERT_GE(pos_fixdf, 0) << pos_sum;
  ASSERT_GE(pos_fixsf, 0) << pos_sum;
  EXPECT_GT(pos_f4, pos_fixdf) << pos_sum;
  EXPECT_LT(pos_f4, pos_fixsf) << pos_sum;
  EXPECT_TRUE(pos_ok) << pos_sum;

  const auto [neg_f4, neg_fixdf, neg_fixsf, neg_sum, neg_ok] = run_case(mfp64_prof);
  ASSERT_GE(neg_f4, 0) << neg_sum;
  ASSERT_GE(neg_fixdf, 0) << neg_sum;
  ASSERT_GE(neg_fixsf, 0) << neg_sum;
  EXPECT_LT(neg_f4, neg_fixdf) << neg_sum;
  EXPECT_TRUE(neg_ok) << neg_sum;
}

TEST_F(InvertScheduleBlockTest,
       ReuniteSplitProvenInputReloadHoistsConsumerWhenSched1OmitsDeletedCopy) {
  // Mirrors `reload1.c:6475-6486` (`emit_reload_insns`): when post-reload
  // `sched2` separates a proven `DImode` spill-slot input reload `(set (reg:DI
  // 6 a2) (mem:DI (+ sp 24)))` from its `adddi3` consumer (sinking `adddi3`
  // past an independent `sll -> sra -> sw` chain whose projected `kSched1`
  // priority exceeds `adddi3` once `reload` deletes the call-arg copy),
  // `ReuniteSplitInputReloadsIfVerified` hoists `adddi3` back immediately after
  // the spill load under exact `kSched2` replay + `PreservesPostReloadOrderSafety`
  // (positive). When `[sp+24]` is marked `in_struct` (not a proven spill slot),
  // the load and `adddi3` are not forced adjacent (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto find_idx = [](absl::Span<const std::string> insns, std::string_view needle) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };
  auto run_case = [&](bool proven_spill_slot) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.frame_size_bytes = 32;
    pre.sideband.outgoing_args_size = 24;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    pre.sideband.basic_block_live_at_start[0] = {6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 31};
    pre.sideband.basic_block_live_at_start[1] = {17, 18, 20, 21, 29};

    const std::string mem_str = proven_spill_slot
                                    ? "(mem:DI (plus:SI (reg:SI 29 sp) (const_int 24)))"
                                    : "(mem/s:DI (plus:SI (reg:SI 29 sp) (const_int 24)))";

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))) (reg:SI 30 $fp))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))) (reg:SI 23 s7))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) (reg:SI 22 s6))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 21 s5))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 20 s4))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 19 s3))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 18 s2))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set " + mem_str + " (reg:DI 6 a2))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.AddPatternOnly("(set (reg:DI 6 a2) " + mem_str + ")");
    b1.AddPatternOnly(
        "(parallel[ (set (reg:DI 6 a2) (plus:DI (reg:DI 6 a2) (reg:DI 20 s4))) "
        "(clobber (reg:SI 2 v0)) ] ) (expr_list:REG_DEAD " +
        mem_str +
        " (expr_list:REG_DEAD (reg:SI 20 s4) (expr_list:REG_UNUSED (reg:SI 2 v0) (nil))))");
    b1.AddPatternOnly(
        "(set (reg:SI 17 s1) (and:SI (reg:SI 17 s1) (const_int 65535))) "
        "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))");
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 17 s1))");
    b1.AddPatternOnly(
        "(set (reg:SI 16 s0) (ashift:SI (reg:SI 18 s2) (const_int 24))) "
        "(expr_list:REG_DEAD (reg:SI 18 s2) (nil))");
    b1.AddPatternOnly(
        "(set (reg:SI 16 s0) (ashiftrt:SI (reg:SI 16 s0) (const_int 24))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 16 s0))");
    b1.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"Callee\"))) "
        "(const_int 24))) (clobber (reg:SI 31 ra)) ] )");
    const size_t call_idx = b1.instructions.size() - 1;
    b1.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 17 s1))) "
        "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))");
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))))");
    b1.AddPatternOnly("(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))))");
    b1.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))))");
    b1.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
    b1.AddPatternOnly("(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))))");
    b1.AddPatternOnly("(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
    b1.AddPatternOnly("(set (reg:SI 19 s3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))))");
    b1.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
    b1.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    b1.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    b1.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();
    b1.rtl_insns[call_idx].has_explicit_call_fusage = true;
    b1.rtl_insns[call_idx].call_fusage = {
        RtlExpr::MakeUse(RtlExpr::MakeReg(RtlMachineMode::kDi, 6)),
    };
    pre.rpo_blocks = {std::move(b0), std::move(b1)};

    hooks_.ApplyCompilationProfile(o2_prof);
    ctx_.MaterializeFromCfg(pre);
    hooks_.RunScheduleInsns();
    RtlControlFlowGraph post = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
    post.sideband = pre.sideband;
    const RtlControlFlowGraph inv = InvertScheduleBlock(post, o2_prof);
    const auto& post_b1 = post.rpo_blocks[1].instructions;
    const auto& inv_b1 = inv.rpo_blocks[1].instructions;
    // Verify forward `sched2` replay of `inv` matches `post` on `B1`.
    ctx_.MaterializeFromCfg(inv);
    hooks_.RunScheduleInsns();
    const RtlControlFlowGraph replayed = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
    const bool ok = replayed.BlockCount() == post.BlockCount() &&
                    replayed.rpo_blocks[1].instructions == post.rpo_blocks[1].instructions;
    return std::make_tuple(find_idx(post_b1, "(set (reg:DI 6 a2) " + mem_str),
                           find_idx(post_b1, "(plus:DI"),
                           find_idx(inv_b1, "(set (reg:DI 6 a2) " + mem_str),
                           find_idx(inv_b1, "(plus:DI"), inv.FormatSummary(), ok);
  };

  // Positive: `sched2` separates `ld $a2, 24($sp)` from `adddi3`, and
  // `ReuniteSplitInputReloadsIfVerified` reunites them contiguously while
  // preserving exact `kSched2` right-inverse.
  {
    const auto [post_ld, post_add, inv_ld, inv_add, sum, ok] = run_case(/*proven_spill_slot=*/true);
    ASSERT_GE(post_ld, 0) << sum;
    ASSERT_GT(post_add, post_ld + 1) << sum;
    EXPECT_EQ(inv_ld + 1, inv_add) << sum;
    EXPECT_TRUE(ok) << sum;
  }

  // Negative: `mem/s:DI` (`in_struct`) is NOT a proven reload spill slot, so
  // `adddi3` is not forced adjacent ahead of the higher-priority `sll->sra->sw`
  // chain, while still preserving exact `kSched2` right-inverse.
  {
    const auto [post_ld, post_add, inv_ld, inv_add, sum, ok] =
        run_case(/*proven_spill_slot=*/false);
    ASSERT_GE(post_ld, 0) << sum;
    ASSERT_GT(post_add, post_ld + 1) << sum;
    EXPECT_GT(inv_add, inv_ld + 1) << sum;
    EXPECT_TRUE(ok) << sum;
  }
}

TEST_F(InvertScheduleBlockTest, CalleeSavedFprMtc1AndInheritedSpillReloadReunion) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto find_idx = [](const std::vector<std::string>& insns, std::string_view sub) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(sub) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  // Part A: Spilled callee-saved FPR (`$f30` = `62`) cross-bank `mtc1` input
  // reload (`reload1.c:1611-1890, 3606-3712, 5641-6130`). When `$f30` dies at
  // the FP arithmetic consumer (`dead_after`), `InvertScheduleBlock` reunites
  // `mtc1` contiguously before `plus:DF` (positive). When `$f30` stays live
  // after `plus:DF` (`!dead_after`), it is NOT falsely forced adjacent
  // (negative).
  auto run_cs_mtc1 = [&](bool fpr_live_after_add) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 16, 29, 31, 44};
    RtlBasicBlock b0;
    b0.id = 0;
    // `prio(mtc1) = 7 > prio(t0 chain) = 6 > prio(plus:SF) = 5`, so `sched2`
    // issues `mtc1` first, then `t0` ahead of `plus:SF`, separating them.
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (xor:SI (reg:SI 8 t0) (reg:SI 5 a1)))");
    b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 9 t1) (const_int 3)))");
    b0.AddPatternOnly("(set (reg:SI 11 t3) (xor:SI (reg:SI 10 t2) (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:SI 12 t4) (plus:SI (reg:SI 11 t3) (const_int 5)))");
    b0.AddPatternOnly("(set (mem:SI (reg:SI 4 a0)) (reg:SI 12 t4))");
    b0.AddPatternOnly("(set (reg:SF 62 $f30) (reg:SF 16 s0))");
    b0.AddPatternOnly("(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 62 $f30) (reg:SF 44 $f12)))");
    if (fpr_live_after_add) {
      b0.AddPatternOnly("(set (mem:SF (reg:SI 5 a1)) (reg:SF 62 $f30))");
    }
    b0.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    pre.rpo_blocks = {std::move(b0)};

    hooks_.ApplyCompilationProfile(o2_prof);
    ctx_.MaterializeFromCfg(pre);
    hooks_.RunScheduleInsns();
    RtlControlFlowGraph post = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
    post.sideband = pre.sideband;
    const RtlControlFlowGraph inv = InvertScheduleBlock(post, o2_prof);
    ctx_.MaterializeFromCfg(inv);
    hooks_.RunScheduleInsns();
    const RtlControlFlowGraph replayed = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
    const bool ok = replayed.BlockCount() == post.BlockCount() &&
                    replayed.rpo_blocks[0].instructions == post.rpo_blocks[0].instructions;
    const auto& post_b0 = post.rpo_blocks[0].instructions;
    const auto& inv_b0 = inv.rpo_blocks[0].instructions;
    return std::make_tuple(find_idx(post_b0, "(set (reg:SF 62 $f30) (reg:SF 16 s0))"),
                           find_idx(post_b0, "(plus:SF (reg:SF 62 $f30)"),
                           find_idx(inv_b0, "(set (reg:SF 62 $f30) (reg:SF 16 s0))"),
                           find_idx(inv_b0, "(plus:SF (reg:SF 62 $f30)"), inv.FormatSummary(), ok);
  };
  {
    const auto [post_m, post_a, inv_m, inv_a, sum, ok] = run_cs_mtc1(/*fpr_live_after_add=*/false);
    ASSERT_GE(post_m, 0) << sum;
    ASSERT_GT(post_a, post_m + 1) << sum;
    EXPECT_EQ(inv_m + 1, inv_a) << sum;
    EXPECT_TRUE(ok) << sum;
  }
  {
    const auto [post_m, post_a, inv_m, inv_a, sum, ok] = run_cs_mtc1(/*fpr_live_after_add=*/true);
    ASSERT_GE(post_m, 0) << sum;
    ASSERT_GT(post_a, post_m + 1) << sum;
    EXPECT_GT(inv_a, inv_m + 1) << sum;
    EXPECT_TRUE(ok) << sum;
  }

  // Part B: Inherited proven spill-slot input reload whose spill register `$t0`
  // is reused across either:
  //   (1) an initial non-writing read + RMW + writeback (`cons_is_rmw=false`), or
  //   (2) a direct RMW consumer `cons: t0 <- t0 + 1` + writeback (`cons_is_rmw=true`)
  // (`reload1.c:5276-5356, 5641-6130`). When the RMW writes back to the SAME
  // proven spill slot `[sp+28]` (positive), `IsInheritedSpillReloadDeadAfterChain`
  // reunites `lw $t0, 28($sp)` right before its first consumer. When the RMW
  // writes to a different spill slot `[sp+20]` instead (negative), it is NOT
  // forced adjacent while still preserving exact replay.
  auto run_inherited_spill = [&](bool writeback_to_same_spill_slot, bool cons_is_rmw) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.frame_size_bytes = 96;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {4,  5,  6,  7,  16, 17, 18, 19,
                                                 20, 21, 22, 23, 29, 30, 31};
    pre.sideband.basic_block_live_at_start[2] = {2, 29};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))) (reg:SI 30 $fp))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))) (reg:SI 23 s7))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) (reg:SI 22 s6))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 21 s5))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 20 s4))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 19 s3))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 18 s2))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 5 a1))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.successors = {2};
    b1.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b1.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 6 a2) (const_int 7)))");
    if (!cons_is_rmw) {
      b1.AddPatternOnly("(set (reg:SI 6 a2) (xor:SI (reg:SI 10 t2) (reg:SI 7 a3)))");
      b1.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 8 t0) (reg:SI 6 a2)))");
    }
    b1.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 1)))");
    if (writeback_to_same_spill_slot) {
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 8 t0))");
    } else {
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 8 t0))");
    }
    if (!cons_is_rmw) {
      b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 9 t1) (reg:SI 5 a1)))");
    } else {
      b1.AddPatternOnly("(set (reg/i:SI 2 v0) (xor:SI (reg:SI 10 t2) (reg:SI 7 a3)))");
    }
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.AddPatternOnly("(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 12 t4)))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))))");
    b2.AddPatternOnly("(set (reg:SI 30 $fp) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))))");
    b2.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))))");
    b2.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
    b2.AddPatternOnly("(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))))");
    b2.AddPatternOnly("(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
    b2.AddPatternOnly("(set (reg:SI 19 s3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))))");
    b2.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
    b2.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    b2.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();
    pre.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};

    hooks_.ApplyCompilationProfile(o2_prof);
    ctx_.MaterializeFromCfg(pre);
    hooks_.RunScheduleInsns();
    RtlControlFlowGraph post = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
    post.sideband = pre.sideband;
    const RtlControlFlowGraph inv = InvertScheduleBlock(post, o2_prof);
    ctx_.MaterializeFromCfg(inv);
    hooks_.RunScheduleInsns();
    const RtlControlFlowGraph replayed = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
    const bool ok = replayed.BlockCount() == post.BlockCount() &&
                    replayed.rpo_blocks[1].instructions == post.rpo_blocks[1].instructions;
    const auto& post_b1 = post.rpo_blocks[1].instructions;
    const auto& inv_b1 = inv.rpo_blocks[1].instructions;
    const std::string_view cons_pat = cons_is_rmw ? "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0)"
                                                  : "(set (reg:SI 9 t1) (plus:SI (reg:SI 8 t0)";
    return std::make_tuple(
        find_idx(post_b1, "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))"),
        find_idx(post_b1, cons_pat),
        find_idx(inv_b1, "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))"),
        find_idx(inv_b1, cons_pat), inv.FormatSummary(), ok);
  };
  for (bool cons_is_rmw : {false, true}) {
    {
      const auto [post_lw, post_u, inv_lw, inv_u, sum, ok] =
          run_inherited_spill(/*writeback_to_same_spill_slot=*/true, cons_is_rmw);
      ASSERT_GE(post_lw, 0) << sum;
      ASSERT_GT(post_u, post_lw + 1) << sum;
      EXPECT_EQ(inv_lw + 1, inv_u) << sum;
      EXPECT_TRUE(ok) << sum;
    }
    {
      const auto [post_lw, post_u, inv_lw, inv_u, sum, ok] =
          run_inherited_spill(/*writeback_to_same_spill_slot=*/false, cons_is_rmw);
      ASSERT_GE(post_lw, 0) << sum;
      ASSERT_GT(post_u, post_lw + 1) << sum;
      EXPECT_GT(inv_u, inv_lw + 1) << sum;
      EXPECT_TRUE(ok) << sum;
    }
  }
}

TEST_F(InvertScheduleBlockTest, RestoreRoundRobinTwoRegGprSpillOrderAndReuniteSiblingInputReloads) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto find_idx = [](const std::vector<std::string>& insns, std::string_view needle) {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  // Positive (`reload1.c:4758-4766, 6475-6486`):
  // 1. In B0, `sched2` hoists independent `not:DI -> s6 -> [sp+8]` ahead of
  //    `neg:DI -> s4 -> [sp+0]`, followed by the 2-reg earlyclobber group
  //    `[move s6 a2; lshiftrt s4 s6 (clobber a2); move v0 s4]` (output `s4`
  //    allocated before input `s6`). `RestoreRoundRobinTwoRegSpillOrder`
  //    sinks `not:DI -> s6` past `neg:DI -> s4` (`[s4, s6, {s4, s6}]`) while
  //    preserving exact forward `kSched2` replay.
  // 2. In B1, `sched2` hoists `[0] lw s6 [sp+0]` ahead of `lshiftrt v0 t2 7`,
  //    splitting it from sibling `[2] lw s4 [sp+8]` feeding `[3] xor a0 s6 s4`.
  //    `ReuniteSplitInputReloadsIfVerified` sinks `lw s6` immediately before
  //    sibling `lw s4` (preserving `LUID(s6) < LUID(s4)`).
  // Negative: when B0 already ends in `[neg:DI -> s4; not:DI -> s6]` without
  // hoisting, `InvertScheduleBlock` preserves the valid order and exact replay.
  auto run_case = [&](bool include_two_reg_tail) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.is_leaf_function = true;
    pre.sideband.frame_size_bytes = 96;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    pre.sideband.basic_block_live_at_start[0] = {4,  5,  6,  7,  16, 17, 18, 19,
                                                 20, 21, 22, 23, 29, 30, 31};
    pre.sideband.basic_block_live_at_start[1] = {4, 6, 7, 29, 31};
    pre.sideband.basic_block_live_at_start[2] = {10, 11, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))) (reg:SI 30 $fp))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))) (reg:SI 23 s7))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) (reg:SI 22 s6))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 21 s5))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 20 s4))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 19 s3))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 18 s2))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 16 s0))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.has_label = true;
    b1.AddPatternOnly(
        "(set (reg:DI 14 t6) (reg:DI 6 a2)) (expr_list:REG_DEAD (reg:DI 6 a2) (nil))");
    b1.AddPatternOnly("(set (reg:DI 6 a2) (mem/u:DI (reg:SI 4 a0)))");
    b1.AddPatternOnly(
        "(parallel[ (set (reg:DI 20 s4) (neg:DI (reg:DI 6 a2))) (clobber (reg:SI 2 v0)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 2 v0) (nil))");
    b1.AddPatternOnly("(set (mem:DI (reg:SI 29 sp)) (reg:DI 20 s4))");
    b1.AddPatternOnly("(set (reg:DI 22 s6) (not:DI (reg:DI 14 t6)))");
    b1.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:DI 22 s6))");
    if (include_two_reg_tail) {
      b1.AddPatternOnly("(set (reg:SI 2 v0) (const_int 3))");
      b1.AddPatternOnly("(set (reg:DI 22 s6) (reg:DI 6 a2))");
      b1.AddPatternOnly(
          "(parallel[ (set (reg:DI 20 s4) (lshiftrt:DI (reg:DI 22 s6) (reg:SI 2 v0))) "
          "(clobber (reg:SI 6 a2)) ] ) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_UNUSED (reg:SI 6 a2) (nil)))");
      b1.AddPatternOnly("(set (reg:DI 2 v0) (reg:DI 20 s4))");
      b1.AddPatternOnly("(set (reg:DI 10 t2) (xor:DI (reg:DI 14 t6) (reg:DI 2 v0)))");
    } else {
      b1.AddPatternOnly("(set (reg:DI 10 t2) (xor:DI (reg:DI 14 t6) (reg:DI 6 a2)))");
    }
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.predecessors = {1};
    b2.has_label = true;
    b2.AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (lshiftrt:DI (reg:DI 10 t2) (const_int 7))) "
        "(clobber (reg:SI 6 a2)) ] ) "
        "(expr_list:REG_DEAD (reg:DI 10 t2) (expr_list:REG_UNUSED (reg:SI 6 a2) (nil)))");
    b2.AddPatternOnly("(set (reg:DI 22 s6) (mem:DI (reg:SI 29 sp)))");
    b2.AddPatternOnly("(set (reg:DI 20 s4) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 8))))");
    b2.AddPatternOnly(
        "(set (reg:DI 4 a0) (xor:DI (reg:DI 22 s6) (reg:DI 20 s4))) "
        "(expr_list:REG_DEAD (mem:DI (reg:SI 29 sp)) "
        "(expr_list:REG_DEAD (mem:DI (plus:SI (reg:SI 29 sp) (const_int 8))) (nil)))");
    b2.AddPatternOnly(
        "(parallel[ (set (reg/i:DI 2 v0) (plus:DI (reg:DI 4 a0) (reg:DI 2 v0))) "
        "(clobber (reg:SI 6 a2)) ] ) "
        "(expr_list:REG_DEAD (reg:DI 4 a0) (expr_list:REG_DEAD (reg:DI 2 v0) "
        "(expr_list:REG_UNUSED (reg:SI 6 a2) (nil))))");
    b2.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b2.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
    b2.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))))");
    b2.AddPatternOnly("(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
    b2.AddPatternOnly("(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))))");
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();
    pre.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};

    hooks_.ApplyCompilationProfile(o2_prof);
    ctx_.MaterializeFromCfg(pre);
    hooks_.RunScheduleInsns();
    RtlControlFlowGraph post = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
    post.sideband = pre.sideband;
    const RtlControlFlowGraph inv = InvertScheduleBlock(post, o2_prof);
    ctx_.MaterializeFromCfg(inv);
    hooks_.RunScheduleInsns();
    const RtlControlFlowGraph replayed = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
    const bool ok = replayed.BlockCount() == post.BlockCount() &&
                    replayed.rpo_blocks[1].instructions == post.rpo_blocks[1].instructions &&
                    replayed.rpo_blocks[2].instructions == post.rpo_blocks[2].instructions;
    return std::make_tuple(post, inv, ok);
  };

  // Positive: `sched2` hoists `not:DI -> s6` ahead of load-stalled `neg:DI -> s4`
  // in B1; with the 2-reg tail `{first=s4, last=s6}`,
  // `RestoreRoundRobinTwoRegSpillOrder` restores `neg:DI -> s4` before
  // `not:DI -> s6`, and B2 reunites `lw s6` before sibling `lw s4`.
  {
    const auto [post, inv, ok] = run_case(/*include_two_reg_tail=*/true);
    EXPECT_TRUE(ok) << inv.FormatSummary();
    ASSERT_LT(find_idx(post.rpo_blocks[1].instructions, "(not:DI (reg:DI 14 t6))"),
              find_idx(post.rpo_blocks[1].instructions, "(neg:DI (reg:DI 6 a2))"))
        << post.FormatSummary();
    const auto& b1 = inv.rpo_blocks[1].instructions;
    EXPECT_LT(find_idx(b1, "(neg:DI (reg:DI 6 a2))"), find_idx(b1, "(not:DI (reg:DI 14 t6))"))
        << inv.FormatSummary();
    const auto& b2 = inv.rpo_blocks[2].instructions;
    const int p_s6 = find_idx(b2, "(set (reg:DI 22 s6) (mem:DI (reg:SI 29 sp)))");
    const int p_s4 = find_idx(b2, "(set (reg:DI 20 s4) (mem:DI (plus:SI (reg:SI 29 sp)");
    const int p_xor = find_idx(b2, "(xor:DI (reg:DI 22 s6) (reg:DI 20 s4))");
    EXPECT_EQ(p_s6 + 1, p_s4) << inv.FormatSummary();
    EXPECT_EQ(p_s4 + 1, p_xor) << inv.FormatSummary();
  }
  // Negative 1: without a 3rd round-robin group proving a `(s6, s4, s4)` violation,
  // B1's 2-group `(s6, s4)` order is NOT speculatively reversed, while exact
  // replay still holds.
  {
    const auto [post, inv, ok] = run_case(/*include_two_reg_tail=*/false);
    EXPECT_TRUE(ok) << inv.FormatSummary();
    const auto& b1 = inv.rpo_blocks[1].instructions;
    EXPECT_LT(find_idx(b1, "(not:DI (reg:DI 14 t6))"), find_idx(b1, "(neg:DI (reg:DI 6 a2))"))
        << inv.FormatSummary();
  }
  // Negative 2 (`config/mips/mips.c:4530-4760`): in a B0 block with a mid-body
  // callee-saved store after a body insn and an epilogue `$sp += 96` (no
  // contiguous prologue save of `s4`/`s6`), `ScanB0PrologueGprSaves` must NOT
  // treat those stores or `$sp += 96` as prologue saves, keeping live-in
  // `s4`/`s6` protected in `live_boundary` so B0's order stays intact.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.is_leaf_function = true;
    pre.sideband.frame_size_bytes = 96;
    pre.sideband.saved_gpr_regnos = {20, 21, 22, 23, 31};
    pre.sideband.basic_block_live_at_start[0] = {4, 6, 7, 20, 21, 22, 23, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {10, 11, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))) (reg:SI 31 ra))");
    // Body insn ends the contiguous prologue; later stores of `s4`/`s6` are mid-body.
    b0.AddPatternOnly(
        "(set (reg:DI 14 t6) (reg:DI 6 a2)) (expr_list:REG_DEAD (reg:DI 6 a2) (nil))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 20 s4))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) (reg:SI 22 s6))");
    b0.AddPatternOnly("(set (reg:DI 6 a2) (mem/u:DI (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:DI 22 s6) (not:DI (reg:DI 14 t6)))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:DI 22 s6))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 20 s4) (neg:DI (reg:DI 6 a2))) (clobber (reg:SI 2 v0)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 2 v0) (nil))");
    b0.AddPatternOnly("(set (mem:DI (reg:SI 29 sp)) (reg:DI 20 s4))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (const_int 3))");
    b0.AddPatternOnly("(set (reg:DI 22 s6) (reg:DI 6 a2))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 20 s4) (lshiftrt:DI (reg:DI 22 s6) (reg:SI 2 v0))) "
        "(clobber (reg:SI 6 a2)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_UNUSED (reg:SI 6 a2) (nil)))");
    b0.AddPatternOnly("(set (reg:DI 2 v0) (reg:DI 20 s4))");
    b0.AddPatternOnly("(set (reg:DI 10 t2) (xor:DI (reg:DI 14 t6) (reg:DI 2 v0)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.has_label = true;
    b1.AddPatternOnly("(set (reg:DI 22 s6) (mem:DI (reg:SI 29 sp)))");
    b1.AddPatternOnly("(set (reg:DI 20 s4) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 8))))");
    b1.AddPatternOnly("(set (reg/i:DI 2 v0) (xor:DI (reg:DI 22 s6) (reg:DI 20 s4)))");
    b1.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b1.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();
    pre.rpo_blocks = {std::move(b0), std::move(b1)};

    hooks_.ApplyCompilationProfile(o2_prof);
    ctx_.MaterializeFromCfg(pre);
    hooks_.RunScheduleInsns();
    RtlControlFlowGraph post = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
    post.sideband = pre.sideband;
    const RtlControlFlowGraph inv = InvertScheduleBlock(post, o2_prof);
    const auto& inv_b0 = inv.rpo_blocks[0].instructions;
    EXPECT_LT(find_idx(inv_b0, "(not:DI (reg:DI 14 t6))"),
              find_idx(inv_b0, "(neg:DI (reg:DI 6 a2))"))
        << inv.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest, RestoreRoundRobinTwoRegSpillOrderResetsAfterMdOutputReloadBarrier) {
  // Mirrors `reload1.c:3716-3721, 3773-3778` (`compare_spill_regs` sorts
  // `spill_regs[]` strictly ascending by hard reg number),
  // `config/mips/mips.h:1217-1238` (`GP_REG_LAST < FP_REG_FIRST <
  // MD_REG_FIRST`), and `reload1.c:4757-4768, 4860`: a reload-inserted `HI`/`LO`
  // output reload `(set (reg:SI t0) (reg:SI 65 lo))` (without `REG_DEAD lo`)
  // resets the 2-register GPR spill round-robin cycle so the next spill reload
  // starts on `r_lo` (`s0`), regardless of earlier-block touch order. When
  // `(set t0 lo)` carries `REG_DEAD lo` (not a reload MD barrier), or when `b0`
  // touches `s1` before `s0` while `b1` already has `s0` ahead of `s1`, no
  // spurious swap occurs.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto find_idx = [](const std::vector<std::string>& insns, absl::string_view needle) {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };
  auto run_case = [&](bool md_has_reg_dead, bool reverse_b0_and_b1_roles) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.frame_size_bytes = 32;
    pre.sideband.outgoing_args_size = 0;
    pre.sideband.max_regno = 72;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {4, 5, 29, 31, 65};
    pre.sideband.basic_block_live_at_start[2] = {6, 7, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    if (reverse_b0_and_b1_roles) {
      b0.AddPatternOnly("(set (reg:SI 17 s1) (reg:SI 5 a1))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 17 s1))");
      b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 4 a0))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (reg:SI 16 s0))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 4 a0))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (reg:SI 16 s0))");
      b0.AddPatternOnly("(set (reg:SI 17 s1) (reg:SI 5 a1))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 17 s1))");
    }
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED (reg:SI 66 accum) (nil)))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (ne (reg:SI 4 a0) (const_int 0)) (label_ref 1) (pc)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.has_label = true;
    b1.AddPatternOnly(md_has_reg_dead ? "(set (reg:SI 8 t0) (reg:SI 65 lo)) "
                                        "(expr_list:REG_DEAD (reg:SI 65 lo) (nil))"
                                      : "(set (reg:SI 8 t0) (reg:SI 65 lo))");
    b1.AddPatternOnly("(set (reg:SI 11 t3) (mem/u:SI (reg:SI 8 t0)))");
    if (reverse_b0_and_b1_roles) {
      // `sched2` hoists `s0 = 222` ahead of `s1 = t3`, producing `(s0, s1)`.
      b1.AddPatternOnly("(set (reg:SI 17 s1) (reg:SI 11 t3))");
      b1.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 17 s1) (reg:SI 4 a0)))");
      b1.AddPatternOnly("(set (reg:SI 16 s0) (const_int 222))");
      b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 16 s0) (reg:SI 5 a1)))");
      b1.AddPatternOnly("(set (reg:SI 6 a2) (xor:SI (reg:SI 6 a2) (const_int 3)))");
      b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int 5)))");
    } else {
      // Pre-`sched2` order has `mflo t0` -> 2-cycle `lw/u t3, 0(t0)` -> `G2 (s0)`
      // (`s0 = t3; a3 = s0 + a0`) ahead of `G1 (s1)` (`s1 = 222; a2 = s1 + a1`).
      // Because `s0 = t3` stalls on `lw/u t3` while `G1 (s1)` is ready with
      // priority 4 (`a2` chain), GCC `sched2` hoists `G1 (s1)` ahead of `G2 (s0)`.
      b1.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 11 t3))");
      b1.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 16 s0) (reg:SI 4 a0)))");
      b1.AddPatternOnly("(set (reg:SI 17 s1) (const_int 222))");
      b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 17 s1) (reg:SI 5 a1)))");
      b1.AddPatternOnly("(set (reg:SI 6 a2) (xor:SI (reg:SI 6 a2) (const_int 3)))");
      b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int 5)))");
    }
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.predecessors = {1};
    b2.has_label = true;
    b2.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b2.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))))");
    b2.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 6 a2) (reg:SI 7 a3)))");
    b2.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 17 s1)))");
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0)))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();
    pre.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
    return std::make_pair(fwd, InvertScheduleBlock(fwd.post_state, o2_prof));
  };

  // Positive: without `REG_DEAD lo`, MD output reload resets round-robin so
  // `s0` (`s0 = t3`) is restored ahead of `s1` (`222`) after `sched2` hoisted `s1`.
  {
    const auto [fwd, pos] = run_case(/*md_has_reg_dead=*/false, /*reverse_b0_and_b1_roles=*/false);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 3u);
    EXPECT_LT(
        find_idx(fwd.post_state.rpo_blocks[1].instructions, "(const_int 222)"),
        find_idx(fwd.post_state.rpo_blocks[1].instructions, "(set (reg:SI 16 s0) (reg:SI 11 t3))"))
        << fwd.post_state.FormatSummary();
    const auto& insns = pos.rpo_blocks[1].instructions;
    EXPECT_LT(find_idx(insns, "(set (reg:SI 16 s0) (reg:SI 11 t3))"),
              find_idx(insns, "(const_int 222)"))
        << pos.FormatSummary();
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
  // Negative 1: with `REG_DEAD lo`, no MD round-robin reset barrier fires, so
  // `s1` (`222`) stays ahead of `s0` (`s0 = t3`).
  {
    const auto [fwd, neg] = run_case(/*md_has_reg_dead=*/true, /*reverse_b0_and_b1_roles=*/false);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 3u);
    const auto& insns = neg.rpo_blocks[1].instructions;
    EXPECT_LT(find_idx(insns, "(const_int 222)"),
              find_idx(insns, "(set (reg:SI 16 s0) (reg:SI 11 t3))"))
        << neg.FormatSummary();
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
  // Negative 2: earlier block `b0` touching `r_hi` (`s1`) before `r_lo` (`s0`)
  // does NOT invert `compare_spill_regs` order (`s0 < s1`), so `b1`'s `(s0, s1)`
  // order after the MD reset barrier is preserved without mis-swapping to `(s1, s0)`.
  {
    const auto [fwd, neg2] = run_case(/*md_has_reg_dead=*/false, /*reverse_b0_and_b1_roles=*/true);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 3u);
    EXPECT_LT(
        find_idx(fwd.post_state.rpo_blocks[1].instructions, "(const_int 222)"),
        find_idx(fwd.post_state.rpo_blocks[1].instructions, "(set (reg:SI 17 s1) (reg:SI 11 t3))"))
        << fwd.post_state.FormatSummary();
    const auto& insns = neg2.rpo_blocks[1].instructions;
    EXPECT_LT(find_idx(insns, "(const_int 222)"),
              find_idx(insns, "(set (reg:SI 17 s1) (reg:SI 11 t3))"))
        << neg2.FormatSummary();
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertScheduleBlockTest, ReuniteSplitOutputSpillReloadsAndPreserveAdjacentOutputSpillPairs) {
  // Mirrors `reload1.c:6490, 6583` (`emit_reload_insns`): a split proven
  // output-spill store `(set (mem:SI [sp+20]) (reg:SI 6 a2))` is reunited
  // immediately after its producer `(set (reg:SI 6 a2) (mem/u:SI (reg:SI 5 a1)))`
  // when verified against `kSched2` replay and order safety; when an intervening
  // load from `[sp+20]` creates a true memory hazard, when a `DImode` spill store
  // is preceded by a narrow `SImode` def (or intervening write to `r + 1`), or
  // when the spill store carries `REG_DEAD r`, it must NOT be falsely paired.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto find_idx = [](const std::vector<std::string>& insns, absl::string_view needle) {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };
  enum class CaseKind {
    kPositive,
    kBlockingSameSlotLoad,
    kNarrowSiDefForDiStore,
    kInterveningHighWordWriteForDiStore,
    kStoreWithRegDead,
  };
  auto run_case = [&](CaseKind kind) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.frame_size_bytes = 32;
    pre.sideband.outgoing_args_size = 0;
    pre.sideband.max_regno = 72;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {16, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.has_label = true;

    if (kind == CaseKind::kBlockingSameSlotLoad) {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 4 a0))");
      b0.AddPatternOnly("(set (reg:SI 6 a2) (mem/u:SI (reg:SI 5 a1)))");
      b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 6 a2))");
      b1.AddPatternOnly("(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
      b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 7 a3)))");
    } else if (kind == CaseKind::kNarrowSiDefForDiStore) {
      b0.AddPatternOnly("(set (reg:SI 6 a2) (mem/u:SI (reg:SI 5 a1)))");
      b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 9)))");
      b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 6 a2))");
      b1.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))))");
      b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 8 t0)))");
    } else if (kind == CaseKind::kInterveningHighWordWriteForDiStore) {
      b0.AddPatternOnly("(set (reg:DI 6 a2) (mem/u:DI (reg:SI 5 a1)))");
      b0.AddPatternOnly("(set (subreg:SI (reg:DI 6 a2) 1) (plus:SI (reg:SI 4 a0) (const_int 9)))");
      b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 3)))");
      b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 6 a2))");
      b1.AddPatternOnly("(set (reg:DI 8 t0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))))");
      b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 8 t0)))");
    } else if (kind == CaseKind::kStoreWithRegDead) {
      b0.AddPatternOnly("(set (reg:SI 6 a2) (mem/u:SI (reg:SI 5 a1)))");
      b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 9)))");
      b0.AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 6 a2)) "
          "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
      b1.AddPatternOnly("(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
      b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 7 a3)))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 6 a2) (mem/u:SI (reg:SI 5 a1)))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 6 a2))");
      b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 9)))");
      b1.AddPatternOnly("(set (reg:SI 7 a3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
      b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 7 a3)))");
    }
    b0.SyncRtlInsnsFromInstructions();
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();
    pre.rpo_blocks = {std::move(b0), std::move(b1)};

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
    return std::make_pair(fwd, InvertScheduleBlock(fwd.post_state, o2_prof));
  };

  // Positive: `sched2` splits `lw/u a2` and `[sp+20] = a2` with `addiu s0`, and
  // `InvertScheduleBlock` reunites `[sp+20] = a2` immediately after `lw/u a2`.
  {
    const auto [fwd, pos] = run_case(CaseKind::kPositive);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 2u);
    const auto& post_insns = fwd.post_state.rpo_blocks[0].instructions;
    EXPECT_GT(find_idx(post_insns,
                       "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 6 a2))"),
              find_idx(post_insns, "(set (reg:SI 6 a2) (mem/u:SI (reg:SI 5 a1)))") + 1)
        << fwd.post_state.FormatSummary();
    const auto& insns = pos.rpo_blocks[0].instructions;
    const int prod = find_idx(insns, "(set (reg:SI 6 a2) (mem/u:SI (reg:SI 5 a1)))");
    const int st =
        find_idx(insns, "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 6 a2))");
    EXPECT_GE(prod, 0);
    EXPECT_EQ(st, prod + 1) << pos.FormatSummary();
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
  // Negative 1: intervening read from `[sp+20]` prevents moving `[sp+20] = a2`
  // above the read.
  {
    const auto [fwd, neg] = run_case(CaseKind::kBlockingSameSlotLoad);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 2u);
    const auto& insns = neg.rpo_blocks[0].instructions;
    const int rd =
        find_idx(insns, "(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    const int st =
        find_idx(insns, "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 6 a2))");
    EXPECT_GE(rd, 0);
    EXPECT_LT(rd, st) << neg.FormatSummary();
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
  // Negative 2: `DImode` spill store preceded by narrow `SImode` def of `a2` is
  // NOT falsely paired/reunited ahead of `addiu s0`.
  {
    const auto [fwd, neg] = run_case(CaseKind::kNarrowSiDefForDiStore);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 2u);
    const auto& insns = neg.rpo_blocks[0].instructions;
    const int add = find_idx(insns, "(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 9)))");
    const int st =
        find_idx(insns, "(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 6 a2))");
    EXPECT_GE(add, 0);
    EXPECT_LT(add, st) << neg.FormatSummary();
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
  // Negative 3: `DImode` spill store with intervening write to high word `a3`
  // (`a2 + 1`) is NOT falsely paired/reunited ahead of the high-word write.
  {
    const auto [fwd, neg] = run_case(CaseKind::kInterveningHighWordWriteForDiStore);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 2u);
    const auto& insns = neg.rpo_blocks[0].instructions;
    const int hi_w =
        find_idx(insns, "(set (subreg:SI (reg:DI 6 a2) 1) (plus:SI (reg:SI 4 a0) (const_int 9)))");
    const int st =
        find_idx(insns, "(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DI 6 a2))");
    EXPECT_GE(hi_w, 0);
    EXPECT_LT(hi_w, st) << neg.FormatSummary();
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
  // Negative 4: spill store carrying `(REG_DEAD a2)` is rejected by
  // `MatchProvenOutputSpillStore` and NOT reunited ahead of `addiu s0`.
  {
    const auto [fwd, neg] = run_case(CaseKind::kStoreWithRegDead);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 2u);
    const auto& insns = neg.rpo_blocks[0].instructions;
    const int add = find_idx(insns, "(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 9)))");
    const int st =
        find_idx(insns, "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 6 a2))");
    EXPECT_GE(add, 0);
    EXPECT_LT(add, st) << neg.FormatSummary();
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertScheduleBlockTest, PairNoNoteDeadIncomingArgReloadBeforeConsumerPositiveAndNegative) {
  const CompilationProfile o2_prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };

  auto run_case = [&](bool attach_reg_dead_on_cons) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 64;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.is_leaf_function = false;
    pre.sideband.max_regno = 72;
    pre.sideband.saved_gpr_regnos = {31};
    pre.sideband.basic_block_live_at_start[0] = {4, 11, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {5, 11, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 11 t3))");
    b0.AddPatternOnly(
        "(parallel[ (call (mem:SI (symbol_ref:SI (\"ping\"))) (const_int 16)) "
        "(clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (reg:SI 11 t3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly("(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 104))))");
    b0.AddPatternOnly(attach_reg_dead_on_cons ? "(set (reg:SI 5 a1) (mem:SI (reg:SI 12 t4))) "
                                                "(expr_list:REG_DEAD (reg:SI 12 t4) (nil))"
                                              : "(set (reg:SI 5 a1) (mem:SI (reg:SI 12 t4)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.has_label = true;
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 11 t3) (reg:SI 5 a1)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();
    pre.rpo_blocks = {std::move(b0), std::move(b1)};

    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
    return std::make_pair(fwd, InvertScheduleBlock(fwd.post_state, o2_prof));
  };
  auto find_idx = [](const std::vector<std::string>& insns, absl::string_view needle) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  // Positive: `sched2` hoists no-note dead incoming-arg reload `lw $12, 104($sp)`
  // above caller-save restore `lw $11, 24($sp)`, and `InvertScheduleBlock`
  // reunites it immediately before its consumer `lw $5, 0($12)` (`rest < ld`
  // and `ld + 1 == cons`).
  {
    const auto [fwd, pos] = run_case(/*attach_reg_dead_on_cons=*/false);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 2u);
    const auto& post_insns = fwd.post_state.rpo_blocks[0].instructions;
    EXPECT_LT(find_idx(post_insns, "(set (reg:SI 12 t4) (mem:SI"),
              find_idx(post_insns, "(set (reg:SI 11 t3) (mem:SI"))
        << fwd.post_state.FormatSummary();
    const auto& insns = pos.rpo_blocks[0].instructions;
    const int rest = find_idx(insns, "(set (reg:SI 11 t3) (mem:SI");
    const int ld = find_idx(insns, "(set (reg:SI 12 t4) (mem:SI");
    const int cons = find_idx(insns, "(set (reg:SI 5 a1) (mem:SI (reg:SI 12 t4)))");
    ASSERT_GE(rest, 0) << pos.FormatSummary();
    ASSERT_GE(ld, 0) << pos.FormatSummary();
    ASSERT_GE(cons, 0) << pos.FormatSummary();
    EXPECT_LT(rest, ld) << pos.FormatSummary();
    EXPECT_EQ(ld + 1, cons) << pos.FormatSummary();
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
  // Negative control: when the consumer carries `(REG_DEAD (reg:SI 12 t4))`,
  // the no-note incoming-reload branch does not force pairing (`ld < rest < cons`).
  {
    const auto [fwd, neg] = run_case(/*attach_reg_dead_on_cons=*/true);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 2u);
    const auto& insns = neg.rpo_blocks[0].instructions;
    const int ld = find_idx(insns, "(set (reg:SI 12 t4) (mem:SI");
    const int rest = find_idx(insns, "(set (reg:SI 11 t3) (mem:SI");
    const int cons = find_idx(insns, "(set (reg:SI 5 a1) (mem:SI (reg:SI 12 t4)))");
    ASSERT_GE(ld, 0) << neg.FormatSummary();
    ASSERT_GE(rest, 0) << neg.FormatSummary();
    ASSERT_GE(cons, 0) << neg.FormatSummary();
    EXPECT_LT(ld, rest) << neg.FormatSummary();
    EXPECT_LT(rest, cons) << neg.FormatSummary();
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertScheduleBlockTest,
       ReuniteSplitIncomingArgInputReloadSingleAndInheritedPositiveAndNegative) {
  const CompilationProfile o2_prof{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };

  auto run_case = [&](bool inherited_chain, bool attach_reg_dead_on_last_u) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 64;
    pre.sideband.outgoing_args_size = 0;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.is_leaf_function = true;
    pre.sideband.max_regno = 72;
    pre.sideband.basic_block_live_at_start[0] = {4, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (const_int 64)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (const_int 1))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (const_int 2))");
    b0.AddPatternOnly("(set (reg:SI 13 t5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
    if (inherited_chain) {
      b0.AddPatternOnly("(set (reg:SI 5 a1) (mem:SI (reg:SI 13 t5)))");
      b0.AddPatternOnly(
          attach_reg_dead_on_last_u
              ? "(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 13 t5) (const_int 4)))) "
                "(expr_list:REG_DEAD (reg:SI 13 t5) (nil))"
              : "(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 13 t5) (const_int 4))))");
      b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (reg:SI 6 a2)))");
    } else {
      b0.AddPatternOnly(attach_reg_dead_on_last_u ? "(set (reg:SI 5 a1) (mem:SI (reg:SI 13 t5))) "
                                                    "(expr_list:REG_DEAD (reg:SI 13 t5) (nil))"
                                                  : "(set (reg:SI 5 a1) (mem:SI (reg:SI 13 t5)))");
      b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 5 a1) (reg:SI 4 a0)))");
    }
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 9 t1)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 64)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    pre.rpo_blocks = {std::move(b0)};

    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
    return std::make_pair(fwd, InvertScheduleBlock(fwd.post_state, o2_prof));
  };
  auto find_idx = [](const std::vector<std::string>& insns, absl::string_view needle) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  // Positive 1 (single dying consumer, no caller-save slots): `sched2` splits
  // `lw $13, 80($sp)` from `lw $5, 0($13)` with independent fills, and
  // `ReuniteSplitInputReloadsIfVerified` reunites `ld + 1 == cons`.
  {
    const auto [fwd, pos] =
        run_case(/*inherited_chain=*/false, /*attach_reg_dead_on_last_u=*/false);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 1u);
    const auto& post_insns = fwd.post_state.rpo_blocks[0].instructions;
    EXPECT_GT(find_idx(post_insns, "(set (reg:SI 5 a1) (mem:SI (reg:SI 13 t5)))") -
                  find_idx(post_insns, "(set (reg:SI 13 t5) (mem:SI"),
              1)
        << fwd.post_state.FormatSummary();
    const auto& insns = pos.rpo_blocks[0].instructions;
    const int ld = find_idx(insns, "(set (reg:SI 13 t5) (mem:SI");
    const int cons = find_idx(insns, "(set (reg:SI 5 a1) (mem:SI (reg:SI 13 t5)))");
    ASSERT_GE(ld, 0) << pos.FormatSummary();
    ASSERT_GE(cons, 0) << pos.FormatSummary();
    EXPECT_EQ(ld + 1, cons) << pos.FormatSummary();
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Positive 2 (inherited read-only chain ending at `last_u` without
  // `(REG_DEAD $13)`): `ReuniteSplitInputReloadsIfVerified` reunites
  // `lw $13, 80($sp)` immediately before the first consumer `lw $5, 0($13)`.
  {
    const auto [fwd, pos] = run_case(/*inherited_chain=*/true, /*attach_reg_dead_on_last_u=*/false);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 1u);
    const auto& post_insns = fwd.post_state.rpo_blocks[0].instructions;
    EXPECT_GT(find_idx(post_insns, "(set (reg:SI 5 a1) (mem:SI (reg:SI 13 t5)))") -
                  find_idx(post_insns, "(set (reg:SI 13 t5) (mem:SI"),
              1)
        << fwd.post_state.FormatSummary();
    const auto& insns = pos.rpo_blocks[0].instructions;
    const int ld = find_idx(insns, "(set (reg:SI 13 t5) (mem:SI");
    const int cons = find_idx(insns, "(set (reg:SI 5 a1) (mem:SI (reg:SI 13 t5)))");
    ASSERT_GE(ld, 0) << pos.FormatSummary();
    ASSERT_GE(cons, 0) << pos.FormatSummary();
    EXPECT_EQ(ld + 1, cons) << pos.FormatSummary();
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative: when the dying consumer carries `(REG_DEAD (reg:SI 13 t5))`,
  // `ReuniteSplitInputReloadsIfVerified` does not force adjacency (`ld + 1 < cons`).
  {
    const auto [fwd, neg] = run_case(/*inherited_chain=*/false, /*attach_reg_dead_on_last_u=*/true);
    ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 1u);
    const auto& insns = neg.rpo_blocks[0].instructions;
    const int ld = find_idx(insns, "(set (reg:SI 13 t5) (mem:SI");
    const int cons = find_idx(insns, "(set (reg:SI 5 a1) (mem:SI (reg:SI 13 t5)))");
    ASSERT_GE(ld, 0) << neg.FormatSummary();
    ASSERT_GE(cons, 0) << neg.FormatSummary();
    EXPECT_GT(cons - ld, 1) << neg.FormatSummary();
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertScheduleBlockTest, RestoreSunkOutputSpillLiveOverlapHoistsBeforeDyingLowerReg) {
  // Mirrors `local-alloc.c:2158-2182` (`find_free_reg`) + `reload1.c:6490, 6583`
  // (`emit_reload_insns`): when `sched2` sinks an adjacent `(prod -> spill_store)`
  // pair for `$a1 (5)` past an independent instruction where lower-numbered
  // same-bank `$v0 (2)` dies, hoisting `(prod, spill_store)` ahead of `$v0`'s
  // death restores `$v0`/`$a1` live overlap when `$v0` is free through `last_u`
  // (positive), but leaves the order untouched when `$v0` is reused before
  // `last_u` (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};

  auto run_case = [&](bool reuse_v0_before_last_u) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30};
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 31}},
        {1, {2, 4, 6, 7, 29, 31}},
    };

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    // `kScheduleBlockSched2` emits prologue saves for all `saved_gpr_regnos`
    // (`$16..$23, $30`) at `[sp+24..56]`, proving `[sp+16]` as a reload spill
    // slot (`stack_frame_slot_classifier.cc:2279`).
    b0.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    // High-latency `mult:SI` consuming `$v0 (2)` (`REG_DEAD $v0`), so `sched2`
    // ALWAYS schedules `v0_die` at cycle 0 and `(a1_prod, a1_st)` at cycles 1..2
    // whether `(a1_prod, a1_st)` sits before or after `v0_die` in pre-`sched2`.
    b1.AddPatternOnly(
        "(parallel[ (set (reg:SI 8 t0) (mult:SI (reg:SI 2 v0) (reg:SI 7 a3))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_UNUSED (reg:SI 64 hi) "
        "(expr_list:REG_UNUSED (reg:SI 65 lo) (expr_list:REG_UNUSED (reg:SI 66 accum) (nil)))))");
    // Adjacent `(prod -> spill_store)` pair on `$a1 (5)` (`src_r = 5 > 2`), no
    // `REG_DEAD $a1`, writing big-endian 4-byte reload spill slot `[sp+20]`
    // (inside 8-byte bucket `bk = 16`, `16 + (8 - 4) = 20`).
    b1.AddPatternOnly("(set (reg:SI 5 a1) (plus:SI (reg:SI 6 a2) (const_int 7)))");
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 5 a1))");
    // Keep `$a1 (5)` alive, and optionally reuse `$v0 (2)` before `last_u`.
    b1.AddPatternOnly(
        "(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (reg:SI 7 a3))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    if (reuse_v0_before_last_u) {
      b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 3)))");
      b1.AddPatternOnly(
          "(set (reg:SI 8 t0) (plus:SI (reg:SI 2 v0) (reg:SI 9 t1))) "
          "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))");
    } else {
      b1.AddPatternOnly(
          "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1))) "
          "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    }
    // Reload `[sp+20]` (`last_u` with `REG_DEAD [sp+20]`) into `$t2 (10)`.
    b1.AddPatternOnly(
        "(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20)))) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (nil))");
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 10 t2))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 10 t2) (nil)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};

    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, cfg, {}, o2_prof.optimize_level,
        o2_prof.c_flags, o2_prof.gp_symbol_sizes);
    // Stage 0 attaches `(REG_DEAD (mem:SI [sp+20]))` on the dying reload load
    // (`fwd.post_state` strips MEM `REG_DEAD` notes inside `sched2`).
    RtlControlFlowGraph post_with_mem_dead = fwd.post_state;
    for (std::string& insn_s : post_with_mem_dead.rpo_blocks[1].instructions) {
      if (insn_s.find("(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))") !=
              std::string::npos &&
          insn_s.find("REG_DEAD") == std::string::npos) {
        insn_s += " (expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (nil))";
      }
    }
    post_with_mem_dead.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    const absl::StatusOr<RtlControlFlowGraph> inv =
        InvertScheduleBlock(post_with_mem_dead, o2_prof);
    EXPECT_TRUE(inv.ok()) << inv.status();
    return std::make_pair(fwd, inv.ok() ? *inv : RtlControlFlowGraph{});
  };

  auto find_idx = [](const std::vector<std::string>& insns, absl::string_view needle) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  // Positive: `(prod, spill_store)` on `$a1 (5)` is hoisted ahead of `$v0 (2)`'s death.
  {
    const auto [fwd, pos] = run_case(/*reuse_v0_before_last_u=*/false);
    ASSERT_EQ(pos.rpo_blocks.size(), 2u);
    const auto& insns = pos.rpo_blocks[1].instructions;
    const int v0_die = find_idx(insns, "(mult:SI (reg:SI 2 v0)");
    const int a1_prod = find_idx(insns, "(set (reg:SI 5 a1) (plus:SI (reg:SI 6 a2)");
    const int a1_st = find_idx(insns, "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20)))");
    ASSERT_GE(v0_die, 0) << pos.FormatSummary();
    ASSERT_GE(a1_prod, 0) << pos.FormatSummary();
    ASSERT_GE(a1_st, 0) << pos.FormatSummary();
    EXPECT_EQ(a1_prod + 1, a1_st) << pos.FormatSummary();
    EXPECT_LT(a1_st, v0_die) << pos.FormatSummary();
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative: when `$v0 (2)` is reused before `last_u`, hoisting does NOT occur.
  {
    const auto [fwd, neg] = run_case(/*reuse_v0_before_last_u=*/true);
    ASSERT_EQ(neg.rpo_blocks.size(), 2u);
    const auto& insns = neg.rpo_blocks[1].instructions;
    const int v0_die = find_idx(insns, "(mult:SI (reg:SI 2 v0)");
    const int a1_prod = find_idx(insns, "(set (reg:SI 5 a1) (plus:SI (reg:SI 6 a2)");
    ASSERT_GE(v0_die, 0) << neg.FormatSummary();
    ASSERT_GE(a1_prod, 0) << neg.FormatSummary();
    EXPECT_GT(a1_prod, v0_die) << neg.FormatSummary();
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertScheduleBlockTest, RestoreSunkOutputSpillLiveOverlapRespectsRmwDeadAndFprSizing) {
  auto find_idx = [](const std::vector<std::string>& insns, absl::string_view needle) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  // (a) Negative: RMW `insns[k]` with `(REG_DEAD $v0)` that ALSO writes `$v0`
  // does NOT free `$v0` across `[k+1, last_u]`, so `(a1_prod, a1_st)` must NOT
  // hoist ahead of it.
  {
    const CompilationProfile o2_prof{.optimize_level = 2,
                                     .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30};
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 31}},
        {1, {2, 4, 6, 7, 29, 31}},
    };

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 4 a0)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    // RMW `mult` reads AND writes `$v0 (2)` (`$v0` is live through the final
    // add after `last_u`, untouched across `[k+1, last_u]`).
    b1.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (mult:SI (reg:SI 2 v0) (reg:SI 7 a3))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED (reg:SI 65 lo) "
        "(expr_list:REG_UNUSED (reg:SI 66 accum) (nil))))");
    b1.AddPatternOnly("(set (reg:SI 5 a1) (plus:SI (reg:SI 6 a2) (const_int 7)))");
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 5 a1))");
    b1.AddPatternOnly(
        "(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (reg:SI 7 a3))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b1.AddPatternOnly(
        "(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20)))) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (nil))");
    b1.AddPatternOnly(
        "(set (reg:SI 8 t0) (plus:SI (reg:SI 9 t1) (reg:SI 10 t2))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (expr_list:REG_DEAD (reg:SI 10 t2) (nil)))");
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};

    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, cfg, {}, o2_prof.optimize_level,
        o2_prof.c_flags, o2_prof.gp_symbol_sizes);
    RtlControlFlowGraph post = fwd.post_state;
    // Inject a post-reload RMW `(REG_DEAD (reg:SI 2 v0))` note on `mult` plus
    // Stage 0's `(REG_DEAD (mem:SI [sp+20]))` on `last_u`.
    for (std::string& insn_s : post.rpo_blocks[1].instructions) {
      if (insn_s.find("(set (reg:SI 2 v0) (mult:SI (reg:SI 2 v0)") != std::string::npos &&
          insn_s.find("REG_DEAD") == std::string::npos) {
        const size_t pos = insn_s.find("(expr_list:");
        ASSERT_NE(pos, std::string::npos);
        insn_s.insert(pos, "(expr_list:REG_DEAD (reg:SI 2 v0) ");
        insn_s.push_back(')');
      }
      if (insn_s.find("(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))") !=
              std::string::npos &&
          insn_s.find("REG_DEAD") == std::string::npos) {
        insn_s += " (expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (nil))";
      }
    }
    post.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    const absl::StatusOr<RtlControlFlowGraph> inv = InvertScheduleBlock(post, o2_prof);
    ASSERT_TRUE(inv.ok()) << inv.status();
    const auto& insns = inv->rpo_blocks[1].instructions;
    const int v0_rmw = find_idx(insns, "(mult:SI (reg:SI 2 v0)");
    const int a1_prod = find_idx(insns, "(set (reg:SI 5 a1) (plus:SI (reg:SI 6 a2)");
    ASSERT_GE(v0_rmw, 0) << inv->FormatSummary();
    ASSERT_GE(a1_prod, 0) << inv->FormatSummary();
    EXPECT_GT(a1_prod, v0_rmw) << inv->FormatSummary();
  }

  // (b) `-mgp64 -mfp32` `DFmode` spill uses 4-byte FPR unit size (`wide_sz = 8`,
  // not `16`), so an earlier access to `[sp+24]` does NOT collide with the
  // `[sp+16]` `DFmode` spill and hoisting succeeds cleanly.
  {
    const CompilationProfile gp64_fp32_prof{
        .optimize_level = 2,
        .c_flags = {"-O2", "-mips3", "-mgp64", "-mfp32", "-mcpu=r4000", "-Wa,-g"},
    };
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 16;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30};
    cfg.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
    cfg.sideband.basic_block_live_at_start = {
        {0, {4,  16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 31, 44, 45,
             46, 47, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63}},
        {1, {4, 29, 31, 44, 45, 46, 47}},
    };

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DF 44 $f12))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    // Prior access to `[sp+24]` (`*wide_off + 8`) — would falsely collide if
    // `wide_sz` used `gp64` (`2 * 8 = 16`) instead of `fp64` (`2 * 4 = 8`).
    b1.AddPatternOnly("(set (reg:DF 34 $f2) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))))");
    // High-latency `div:DF` kills lower-numbered even FPR `$f2 (34)`.
    b1.AddPatternOnly(
        "(set (reg:DF 38 $f6) (div:DF (reg:DF 34 $f2) (reg:DF 46 $f14))) "
        "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))");
    // Adjacent `(prod -> spill_store)` on `$f4 (36)` (`src_r = 36 > 34`, `DFmode`)
    // writing `[sp+16]`.
    b1.AddPatternOnly("(set (reg:DF 36 $f4) (plus:DF (reg:DF 44 $f12) (reg:DF 46 $f14)))");
    b1.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DF 36 $f4))");
    b1.AddPatternOnly(
        "(set (reg:DF 40 $f8) (plus:DF (reg:DF 36 $f4) (reg:DF 44 $f12))) "
        "(expr_list:REG_DEAD (reg:DF 36 $f4) (nil))");
    b1.AddPatternOnly(
        "(set (reg:DF 42 $f10) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16)))) "
        "(expr_list:REG_DEAD (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))) (nil))");
    b1.AddPatternOnly(
        "(set (reg:DF 38 $f6) (plus:DF (reg:DF 38 $f6) (reg:DF 40 $f8))) "
        "(expr_list:REG_DEAD (reg:DF 40 $f8) (nil))");
    b1.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 38 $f6) (reg:DF 42 $f10))) "
        "(expr_list:REG_DEAD (reg:DF 38 $f6) (expr_list:REG_DEAD (reg:DF 42 $f10) (nil)))");
    b1.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};

    hooks_.ApplyCompilationProfile(gp64_fp32_prof);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, cfg, {}, gp64_fp32_prof.optimize_level,
        gp64_fp32_prof.c_flags, gp64_fp32_prof.gp_symbol_sizes);
    RtlControlFlowGraph post = fwd.post_state;
    for (std::string& insn_s : post.rpo_blocks[1].instructions) {
      if (insn_s.find("(set (reg:DF 42 $f10) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))))") !=
              std::string::npos &&
          insn_s.find("REG_DEAD") == std::string::npos) {
        insn_s += " (expr_list:REG_DEAD (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))) (nil))";
      }
    }
    post.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    const absl::StatusOr<RtlControlFlowGraph> inv = InvertScheduleBlock(post, gp64_fp32_prof);
    ASSERT_TRUE(inv.ok()) << inv.status();
    const auto& insns = inv->rpo_blocks[1].instructions;
    const int f2_die = find_idx(insns, "(div:DF (reg:DF 34 $f2)");
    const int f4_st = find_idx(insns, "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16)))");
    ASSERT_GE(f2_die, 0) << inv->FormatSummary();
    ASSERT_GE(f4_st, 0) << inv->FormatSummary();
    EXPECT_LT(f4_st, f2_die) << "POST=" << post.FormatSummary() << "\nINV=" << inv->FormatSummary();
    hooks_.ApplyCompilationProfile(gp64_fp32_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // (c) Negative: under `-mfp32` (`!fp64`), a dying odd FPR (`$f3 = 35`) is
  // illegal for `SFmode` (`HARD_REGNO_MODE_OK`), so `(f4_prod, f4_st)` on
  // `$f4 (36)` does NOT hoist ahead of `$f3`'s death.
  {
    const CompilationProfile fp32_prof{.optimize_level = 2,
                                       .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 8;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30};
    cfg.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
    cfg.sideband.basic_block_live_at_start = {
        {0, {4,  16, 17, 18, 19, 20, 21, 22, 23, 29, 30, 31, 35, 44,
             46, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63}},
        {1, {4, 29, 31, 35, 44, 46}},
    };

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SF 32 $f0) (reg:SF 44 $f12))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    // High-latency `div:SF` kills odd FPR `$f3 (35 < 36)` (invalid for `SFmode`
    // under `-mfp32`).
    b1.AddPatternOnly(
        "(set (reg:SF 38 $f6) (div:SF (reg:SF 35 $f3) (reg:SF 46 $f14))) "
        "(expr_list:REG_DEAD (reg:SF 35 $f3) (nil))");
    b1.AddPatternOnly("(set (reg:SF 36 $f4) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))");
    b1.AddPatternOnly("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SF 36 $f4))");
    b1.AddPatternOnly(
        "(set (reg:SF 40 $f8) (plus:SF (reg:SF 36 $f4) (reg:SF 44 $f12))) "
        "(expr_list:REG_DEAD (reg:SF 36 $f4) (nil))");
    b1.AddPatternOnly(
        "(set (reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20)))) "
        "(expr_list:REG_DEAD (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))) (nil))");
    b1.AddPatternOnly(
        "(set (reg:SF 38 $f6) (plus:SF (reg:SF 38 $f6) (reg:SF 40 $f8))) "
        "(expr_list:REG_DEAD (reg:SF 40 $f8) (nil))");
    b1.AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 38 $f6) (reg:SF 42 $f10))) "
        "(expr_list:REG_DEAD (reg:SF 38 $f6) (expr_list:REG_DEAD (reg:SF 42 $f10) (nil)))");
    b1.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};

    hooks_.ApplyCompilationProfile(fp32_prof);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, cfg, {}, fp32_prof.optimize_level,
        fp32_prof.c_flags, fp32_prof.gp_symbol_sizes);
    RtlControlFlowGraph post = fwd.post_state;
    for (std::string& insn_s : post.rpo_blocks[1].instructions) {
      if (insn_s.find("(set (reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))))") !=
              std::string::npos &&
          insn_s.find("REG_DEAD") == std::string::npos) {
        insn_s += " (expr_list:REG_DEAD (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))) (nil))";
      }
    }
    post.rpo_blocks[1].SyncRtlInsnsFromInstructions();
    const absl::StatusOr<RtlControlFlowGraph> inv = InvertScheduleBlock(post, fp32_prof);
    ASSERT_TRUE(inv.ok()) << inv.status();
    const auto& insns = inv->rpo_blocks[1].instructions;
    const int f3_die = find_idx(insns, "(div:SF (reg:SF 35 $f3)");
    const int f4_prod = find_idx(insns, "(set (reg:SF 36 $f4) (plus:SF");
    ASSERT_GE(f3_die, 0) << inv->FormatSummary();
    ASSERT_GE(f4_prod, 0) << inv->FormatSummary();
    EXPECT_GT(f4_prod, f3_die) << inv->FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest, RestoreHoistedDyingUseSpanOrderSinksHoistedConeAndVerifiesSched2) {
  // Mirrors `local-alloc.c:1598-1623, 2158-2182` (`qty_compare_1`,
  // `find_free_reg`), `sched.c:2385-2429, 3144-3356` (`rank_for_schedule`,
  // `schedule_block`), and `reload1.c:3628-3712` (`order_regs_for_reload`):
  // when `sched2` hoists a dying use of higher-numbered `$t4 (12)` and its
  // dependent FP multiply above independent ALU updates so that its pre-reload
  // span shrinks below overlapping lower-numbered `$t3 (11)`,
  // `RestoreHoistedDyingUseSpanOrder` sinks the 2-insn cone until
  // `new_pre_span(12) > new_pre_span(11)` and verifies exact `kSched2` replay
  // (positive), but leaves the order untouched when spans are not inverted
  // (`11 < 12`) or when `B.use` directly depends on the cone (negatives).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto find_idx = [](const std::vector<std::string>& insns, absl::string_view needle) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  auto run_case = [&](bool swap_regs, bool cone_blocked_by_b_use) {
    const std::string a_reg = swap_regs ? "(reg:SI 11 t3)" : "(reg:SI 12 t4)";
    const std::string b_reg = swap_regs ? "(reg:SI 12 t4)" : "(reg:SI 11 t3)";

    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 0;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 6, 7, 8, 9, 29, 31, 44, 45, 46, 47}},
        {1, {6, 7, 8, 10, 29, 31, 32, 33}},
    };

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    // `B` is loaded from `[$4]`, then `$4 += 4` (anti-dep), then `A` is loaded
    // from `[$4]` (true-dep), forcing `B.def < A.def` in every legal schedule
    // so `A` and `B` strictly overlap even when `sched2` hoists `A.use`'s cone.
    b0.AddPatternOnly("(set " + b_reg + " (mem:SI (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 4)))");
    b0.AddPatternOnly("(set " + a_reg +
                      " (mem:SI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    if (cone_blocked_by_b_use) {
      // `B.use` depends directly on `$f0` written by `A.use`'s cone, so the cone
      // cannot sink past `B.use` (nor absorb `B.use`).
      b0.AddPatternOnly("(set (reg:DF 32 $f0) (float:DF " + a_reg + ")) (expr_list:REG_DEAD " +
                        a_reg + " (nil))");
      b0.AddPatternOnly("(set (reg:DF 32 $f0) (mult:DF (reg:DF 32 $f0) (reg:DF 44 $f12)))");
      b0.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int 1)))");
      b0.AddPatternOnly(
          "(set (mem:DF (reg:SI 11 t3)) (reg:DF 32 $f0)) "
          "(expr_list:REG_DEAD (reg:SI 11 t3) (nil))");
      b0.AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 46 $f14)))");
    } else {
      // Pre-`sched2`: `B.use` and 3 independent ALU bumps precede the
      // high-latency 2-insn FP cone `{float:DF A, mult:DF $f0}`, so `sched2`
      // hoists `{float, mult}` above them and inverts `span(A) < span(B)`.
      b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) " + b_reg +
                        ")) (expr_list:REG_DEAD " + b_reg + " (nil))");
      b0.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int 1)))");
      b0.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 7 a3) (const_int 2)))");
      b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 3)))");
      b0.AddPatternOnly("(set (reg:DF 32 $f0) (float:DF " + a_reg + ")) (expr_list:REG_DEAD " +
                        a_reg + " (nil))");
      b0.AddPatternOnly("(set (reg:DF 32 $f0) (mult:DF (reg:DF 32 $f0) (reg:DF 44 $f12)))");
      b0.AddPatternOnly("(set (reg:DF 34 $f2) (float:DF (reg:SI 9 t1)))");
      b0.AddPatternOnly(
          "(set (reg:SI 10 t2) (plus:SI (reg:SI 9 t1) (const_int 4))) "
          "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
      b0.AddPatternOnly(
          "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 34 $f2))) "
          "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))");
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (reg:SI 7 a3)))");
    b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (reg:SI 8 t0)))");
    b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (reg:SI 10 t2)))");
    b1.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};

    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, cfg, {}, o2_prof.optimize_level,
        o2_prof.c_flags, o2_prof.gp_symbol_sizes);
    const absl::StatusOr<RtlControlFlowGraph> inv = InvertScheduleBlock(fwd.post_state, o2_prof);
    EXPECT_TRUE(inv.ok()) << inv.status();
    return std::make_tuple(fwd, inv.ok() ? *inv : RtlControlFlowGraph{});
  };

  // Positive: `A = $12 > $11 = B`, `sched2` hoists `{float:DF $12, mult:DF $f0}`
  // above the ALU bumps, inverting `span($12) < span($11)`; inversion sinks the
  // cone until `span($12) > span($11)` and replays identically under `kSched2`.
  {
    const auto [fwd, pos] = run_case(/*swap_regs=*/false, /*cone_blocked_by_b_use=*/false);
    const auto& post_insns = fwd.post_state.rpo_blocks[0].instructions;
    const int post_a_def = find_idx(post_insns, "(set (reg:SI 12 t4)");
    const int post_b_def = find_idx(post_insns, "(set (reg:SI 11 t3)");
    const int post_a_use = find_idx(post_insns, "(float:DF (reg:SI 12 t4))");
    const int post_b_use = find_idx(post_insns, "(plus:SI (reg:SI 9 t1) (reg:SI 11 t3))");
    ASSERT_GE(post_a_def, 0);
    ASSERT_GE(post_b_def, 0);
    ASSERT_GE(post_a_use, 0);
    ASSERT_GE(post_b_use, 0);
    // Confirm `sched2` genuinely hoisted `A.use` so `span(A) <= span(B)` before inversion.
    ASSERT_LE(post_a_use - post_a_def, post_b_use - post_b_def) << fwd.post_state.FormatSummary();

    const auto& inv_insns = pos.rpo_blocks[0].instructions;
    const int inv_a_def = find_idx(inv_insns, "(set (reg:SI 12 t4)");
    const int inv_b_def = find_idx(inv_insns, "(set (reg:SI 11 t3)");
    const int inv_a_use = find_idx(inv_insns, "(float:DF (reg:SI 12 t4))");
    const int inv_b_use = find_idx(inv_insns, "(plus:SI (reg:SI 9 t1) (reg:SI 11 t3))");
    ASSERT_GE(inv_a_def, 0);
    ASSERT_GE(inv_b_def, 0);
    ASSERT_GE(inv_a_use, 0);
    ASSERT_GE(inv_b_use, 0);
    EXPECT_GT(inv_a_use - inv_a_def, inv_b_use - inv_b_def) << pos.FormatSummary();

    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative 1: non-inverted register order (`A = $11 < $12 = B`) leaves the
  // hoisted cone untouched.
  {
    const auto [fwd, neg] = run_case(/*swap_regs=*/true, /*cone_blocked_by_b_use=*/false);
    const auto& inv_insns = neg.rpo_blocks[0].instructions;
    const int inv_a_def = find_idx(inv_insns, "(set (reg:SI 11 t3)");
    const int inv_b_def = find_idx(inv_insns, "(set (reg:SI 12 t4)");
    const int inv_a_use = find_idx(inv_insns, "(float:DF (reg:SI 11 t3))");
    const int inv_b_use = find_idx(inv_insns, "(plus:SI (reg:SI 9 t1) (reg:SI 12 t4))");
    ASSERT_GE(inv_a_def, 0);
    ASSERT_GE(inv_b_def, 0);
    ASSERT_GE(inv_a_use, 0);
    ASSERT_GE(inv_b_use, 0);
    EXPECT_LE(inv_a_use - inv_a_def, inv_b_use - inv_b_def) << neg.FormatSummary();
  }

  // Negative 2: when `B.use` depends on `cone` (`$f0`), `cone` cannot absorb or
  // cross `B.use`, so order stays intact.
  {
    const auto [fwd, neg] = run_case(/*swap_regs=*/false, /*cone_blocked_by_b_use=*/true);
    const auto& inv_insns = neg.rpo_blocks[0].instructions;
    const int inv_a_use = find_idx(inv_insns, "(float:DF (reg:SI 12 t4))");
    const int inv_b_use = find_idx(inv_insns, "(set (mem:DF (reg:SI 11 t3)) (reg:DF 32 $f0))");
    ASSERT_GE(inv_a_use, 0);
    ASSERT_GE(inv_b_use, 0);
    EXPECT_LT(inv_a_use, inv_b_use) << neg.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest, RestoreHoistedDyingUseSpanOrderGuardsOddFprAndRmwUse) {
  auto find_idx = [](const std::vector<std::string>& insns, absl::string_view needle) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  // (a) Negative (`-mfp32` odd-FPR guard): odd FPR `$f3 (35)` is rejected on
  // `!fp64`, so hoisted `$f4 (36)` span is NOT inverted against `$f3 (35)`.
  {
    const CompilationProfile fp32_prof{
        .optimize_level = 2,
        .c_flags = {"-O2", "-mips2", "-mfp32", "-mcpu=r4000", "-Wa,-g"},
    };
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start = {
        {0, {6, 7, 8, 29, 31, 44, 46}},
    };
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SF 36 $f4) (plus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))");
    b0.AddPatternOnly("(set (reg:SF 35 $f3) (minus:SF (reg:SF 44 $f12) (reg:SF 46 $f14)))");
    b0.AddPatternOnly(
        "(set (reg:SF 38 $f6) (div:SF (reg:SF 36 $f4) (reg:SF 44 $f12))) "
        "(expr_list:REG_DEAD (reg:SF 36 $f4) (nil))");
    b0.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 7 a3) (const_int 2)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 3)))");
    b0.AddPatternOnly(
        "(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 38 $f6) (reg:SF 35 $f3))) "
        "(expr_list:REG_DEAD (reg:SF 38 $f6) (expr_list:REG_DEAD (reg:SF 35 $f3) "
        "(nil)))");
    b0.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b0.AddPatternOnly("(use (reg:SI 6 a2))");
    b0.AddPatternOnly("(use (reg:SI 7 a3))");
    b0.AddPatternOnly("(use (reg:SI 8 t0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};

    const absl::StatusOr<RtlControlFlowGraph> inv = InvertScheduleBlock(cfg, fp32_prof);
    ASSERT_TRUE(inv.ok()) << inv.status();
    const auto& insns = inv->rpo_blocks[0].instructions;
    const int f4_use = find_idx(insns, "(div:SF (reg:SF 36 $f4)");
    const int a2_bump = find_idx(insns, "(set (reg:SI 6 a2) (plus:SI");
    ASSERT_GE(f4_use, 0);
    ASSERT_GE(a2_bump, 0);
    EXPECT_LT(f4_use, a2_bump) << inv->FormatSummary();
  }

  // (b) Negative (RMW `write_regs` guard): when lower span `B = $11` is
  // consumed by an RMW instruction (`write_regs` contains `11`), `$11` is not a
  // pure non-RMW dying span and hoisted `$12` is left untouched.
  {
    const CompilationProfile o2_prof{
        .optimize_level = 2,
        .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
    };
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 6, 7, 8, 9, 29, 31, 44, 45}},
    };
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 12 t4) (plus:SI (reg:SI 4 a0) (const_int 3)))");
    b0.AddPatternOnly("(set (reg:SI 11 t3) (plus:SI (reg:SI 5 a1) (const_int 5)))");
    b0.AddPatternOnly(
        "(set (reg:DF 32 $f0) (float:DF (reg:SI 12 t4))) "
        "(expr_list:REG_DEAD (reg:SI 12 t4) (nil))");
    b0.AddPatternOnly("(set (reg:DF 32 $f0) (mult:DF (reg:DF 32 $f0) (reg:DF 44 $f12)))");
    b0.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 7 a3) (const_int 2)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 3)))");
    // RMW on `$11`: writes `$11` as well as reading it.
    b0.AddPatternOnly(
        "(set (reg:SI 11 t3) (plus:SI (reg:SI 11 t3) (reg:SI 9 t1))) "
        "(expr_list:REG_DEAD (reg:SI 11 t3) (nil))");
    b0.AddPatternOnly(
        "(set (reg:DF 34 $f2) (float:DF (reg:SI 11 t3))) "
        "(expr_list:REG_DEAD (reg:SI 11 t3) (nil))");
    b0.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 34 $f2))) "
        "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))");
    b0.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b0.AddPatternOnly("(use (reg:SI 6 a2))");
    b0.AddPatternOnly("(use (reg:SI 7 a3))");
    b0.AddPatternOnly("(use (reg:SI 8 t0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};

    const absl::StatusOr<RtlControlFlowGraph> inv = InvertScheduleBlock(cfg, o2_prof);
    ASSERT_TRUE(inv.ok()) << inv.status();
    const auto& insns = inv->rpo_blocks[0].instructions;
    const int t4_use = find_idx(insns, "(float:DF (reg:SI 12 t4))");
    const int a2_bump = find_idx(insns, "(set (reg:SI 6 a2) (plus:SI");
    ASSERT_GE(t4_use, 0);
    ASSERT_GE(a2_bump, 0);
    EXPECT_LT(t4_use, a2_bump) << inv->FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest, RestoreHoistedDyingUseSpanOrderGuardsSharedUseAndStackMemDead) {
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto find_idx = [](const std::vector<std::string>& insns, absl::string_view needle) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  // (a) Negative (shared dying use `a.use_idx == bs.use_idx`): `$12` (`[2..3]`,
  // span 1) and `$11` (`[0..3]`, span 3) both die at the SAME instruction `[3]`.
  // Sinking `[3]` would shift both deaths equally without un-inverting them, so
  // `RestoreHoistedDyingUseSpanOrder` must reject `a.use_idx == bs.use_idx` and
  // leave `[3]` ahead of the ALU bumps.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 0;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 6, 7, 8, 29, 31, 44, 45, 46, 47}},
        {1, {6, 7, 8, 29, 31, 32, 33}},
    };
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 11 t3) (mem:SI (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 4)))");
    b0.AddPatternOnly(
        "(set (reg:SI 12 t4) (mem:SI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 9 t1) (plus:SI (reg:SI 11 t3) (reg:SI 12 t4))) "
        "(expr_list:REG_DEAD (reg:SI 11 t3) (expr_list:REG_DEAD (reg:SI 12 t4) (nil)))");
    b0.AddPatternOnly(
        "(set (reg:DF 32 $f0) (float:DF (reg:SI 9 t1))) (expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    b0.AddPatternOnly("(set (reg:DF 32 $f0) (mult:DF (reg:DF 32 $f0) (reg:DF 44 $f12)))");
    b0.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 7 a3) (const_int 2)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 3)))");
    b0.AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 46 $f14)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (reg:SI 7 a3)))");
    b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (reg:SI 8 t0)))");
    b1.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};

    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, cfg, {}, o2_prof.optimize_level,
        o2_prof.c_flags, o2_prof.gp_symbol_sizes);
    const absl::StatusOr<RtlControlFlowGraph> inv = InvertScheduleBlock(fwd.post_state, o2_prof);
    ASSERT_TRUE(inv.ok()) << inv.status();
    const auto& insns = inv->rpo_blocks[0].instructions;
    const int shared_use = find_idx(insns, "(plus:SI (reg:SI 11 t3) (reg:SI 12 t4))");
    const int a2_bump = find_idx(insns, "(set (reg:SI 6 a2) (plus:SI");
    ASSERT_GE(shared_use, 0);
    ASSERT_GE(a2_bump, 0);
    EXPECT_LT(shared_use, a2_bump) << inv->FormatSummary();
  }

  // (b) Paired A/B test for stack `MEM` `REG_DEAD` guard: `cone` includes a
  // stack-slot load `(set (reg:SI 12 t4) (mem:SI [sp+16]))` absorbed via WAR
  // on `$12`. Without `(REG_DEAD (mem:SI [sp+16]))` on `B.use`, `cone` sinks
  // past `B.use` to un-invert `($12, $11)`; when `B.use` carries
  // `(REG_DEAD (mem:SI [sp+16]))`, `B.use` must NOT move before the live
  // `[sp+16]` read in `cone`.
  auto run_stack_mem_case = [&](bool b_use_kills_stack_slot) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 6, 7, 8, 9, 29, 31, 44, 45}},
        {1, {6, 7, 8, 10, 29, 31, 32, 33}},
    };
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 11 t3) (mem:SI (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 4)))");
    b0.AddPatternOnly(
        "(set (reg:SI 12 t4) (mem:SI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (reg:SI 11 t3))) "
        "(expr_list:REG_DEAD (reg:SI 11 t3) (nil))");
    b0.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 7 a3) (const_int 2)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 3)))");
    b0.AddPatternOnly(
        "(set (reg:DF 32 $f0) (float:DF (reg:SI 12 t4))) (expr_list:REG_DEAD (reg:SI 12 t4) "
        "(nil))");
    b0.AddPatternOnly("(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    b0.AddPatternOnly(
        "(set (reg:DF 36 $f4) (float:DF (reg:SI 12 t4))) (expr_list:REG_DEAD (reg:SI 12 t4) "
        "(nil))");
    b0.AddPatternOnly(
        "(set (reg:DF 32 $f0) (mult:DF (reg:DF 32 $f0) (reg:DF 36 $f4))) "
        "(expr_list:REG_DEAD (reg:DF 36 $f4) (nil))");
    b0.AddPatternOnly("(set (reg:DF 34 $f2) (float:DF (reg:SI 9 t1)))");
    b0.AddPatternOnly(
        "(set (reg:SI 10 t2) (plus:SI (reg:SI 9 t1) (const_int 4))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    b0.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 34 $f2))) "
        "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (reg:SI 7 a3)))");
    b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (reg:SI 8 t0)))");
    b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (reg:SI 10 t2)))");
    b1.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};

    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, cfg, {}, o2_prof.optimize_level,
        o2_prof.c_flags, o2_prof.gp_symbol_sizes);
    RtlControlFlowGraph post = fwd.post_state;
    // Confirm `sched2` scheduled `stack_ld` ahead of `b_use` in `post`.
    {
      const auto& p_insns = post.rpo_blocks[0].instructions;
      const int p_ld = find_idx(p_insns, "(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp)");
      const int p_bu = find_idx(p_insns, "(plus:SI (reg:SI 9 t1) (reg:SI 11 t3))");
      EXPECT_GE(p_ld, 0) << post.FormatSummary();
      EXPECT_GE(p_bu, 0) << post.FormatSummary();
      EXPECT_LT(p_ld, p_bu) << post.FormatSummary();
    }
    if (b_use_kills_stack_slot) {
      for (std::string& insn_s : post.rpo_blocks[0].instructions) {
        const size_t pos = insn_s.find("(expr_list:REG_DEAD (reg:SI 11 t3) (nil))");
        if (pos != std::string::npos) {
          insn_s.replace(pos, std::string("(expr_list:REG_DEAD (reg:SI 11 t3) (nil))").size(),
                         "(expr_list:REG_DEAD (reg:SI 11 t3) (expr_list:REG_DEAD "
                         "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (nil)))");
        }
      }
      post.rpo_blocks[0].SyncRtlInsnsFromInstructions();
    }
    const absl::StatusOr<RtlControlFlowGraph> inv = InvertScheduleBlock(post, o2_prof);
    EXPECT_TRUE(inv.ok()) << inv.status();
    return inv.ok() ? *inv : RtlControlFlowGraph{};
  };

  {
    const RtlControlFlowGraph pos = run_stack_mem_case(/*b_use_kills_stack_slot=*/false);
    const auto& insns = pos.rpo_blocks[0].instructions;
    const int stack_ld = find_idx(insns, "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 16)))");
    const int b_use = find_idx(insns, "(plus:SI (reg:SI 9 t1) (reg:SI 11 t3))");
    ASSERT_GE(stack_ld, 0) << pos.FormatSummary();
    ASSERT_GE(b_use, 0) << pos.FormatSummary();
    EXPECT_GT(stack_ld, b_use) << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg = run_stack_mem_case(/*b_use_kills_stack_slot=*/true);
    const auto& insns = neg.rpo_blocks[0].instructions;
    const int stack_ld = find_idx(insns, "(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp)");
    const int b_use = find_idx(insns, "(plus:SI (reg:SI 9 t1) (reg:SI 11 t3))");
    ASSERT_GE(stack_ld, 0) << neg.FormatSummary();
    ASSERT_GE(b_use, 0) << neg.FormatSummary();
    EXPECT_LT(stack_ld, b_use) << neg.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest, RestoreHoistedDyingUseSpanOrderSkipsMdOutputReloadSpan) {
  // Mirrors `local-alloc.c:76-78, 470-478` (`CLASS_LIKELY_SPILLED_P`),
  // `global.c:1203` (`retry_global_alloc`), `reload1.c:2232, 3497`, and
  // `config/mips/mips.h:1375-1387` (`LO_REG` / `HI_REG` / `MD_REGS`):
  // an `mflo` output reload `(set (reg:SI 12 t4) (reg:SI 65 lo))` (without
  // `REG_DEAD lo`) comes from an `MD_REGS`-preferred pseudo whose final GPR
  // number does not obey `local-alloc.c:qty_compare_1` span order, so
  // `RestoreHoistedDyingUseSpanOrder` must NOT sink its hoisted dying-use cone
  // below an overlapping lower-numbered GPR `$t3 (11)` (positive guard), while
  // a plain GPR load into `$t4 (12)` still sinks below `$t3`'s dying use
  // (negative contrast).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto find_idx = [](const std::vector<std::string>& insns, absl::string_view needle) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };
  auto run_case = [&](bool use_md_output_reload) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 0;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 6, 7, 8, 9, 29, 31, 44, 45}},
        {1, {6, 7, 8, 10, 29, 31, 32, 33}},
    };

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 11 t3) (mem:SI (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int 4)))");
    if (use_md_output_reload) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 65 lo) (div:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
          "(set (reg:SI 64 hi) (mod:SI (reg:SI 4 a0) (reg:SI 5 a1))) ]) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) "
          "(expr_list:REG_UNUSED (reg:SI 64 hi) (nil))))");
      b0.AddPatternOnly("(set (reg:SI 12 t4) (reg:SI 65 lo))");
    } else {
      b0.AddPatternOnly(
          "(set (reg:SI 12 t4) (mem:SI (reg:SI 4 a0))) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    }
    b0.AddPatternOnly(
        "(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (reg:SI 11 t3))) "
        "(expr_list:REG_DEAD (reg:SI 11 t3) (nil))");
    b0.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 7 a3) (const_int 2)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (const_int 3)))");
    b0.AddPatternOnly(
        "(set (reg:DF 32 $f0) (float:DF (reg:SI 12 t4))) (expr_list:REG_DEAD (reg:SI 12 t4) "
        "(nil))");
    b0.AddPatternOnly("(set (reg:DF 32 $f0) (mult:DF (reg:DF 32 $f0) (reg:DF 44 $f12)))");
    b0.AddPatternOnly("(set (reg:DF 34 $f2) (float:DF (reg:SI 9 t1)))");
    b0.AddPatternOnly(
        "(set (reg:SI 10 t2) (plus:SI (reg:SI 9 t1) (const_int 4))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    b0.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 34 $f2))) "
        "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (reg:SI 7 a3)))");
    b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (reg:SI 8 t0)))");
    b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (reg:SI 10 t2)))");
    b1.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b1.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};

    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, cfg, {}, o2_prof.optimize_level,
        o2_prof.c_flags, o2_prof.gp_symbol_sizes);
    const RtlControlFlowGraph inv = InvertScheduleBlock(fwd.post_state, o2_prof);
    return std::make_pair(fwd.post_state, inv);
  };

  {
    const auto [post, inv] = run_case(/*use_md_output_reload=*/true);
    const auto& p_insns = post.rpo_blocks[0].instructions;
    const auto& i_insns = inv.rpo_blocks[0].instructions;
    const int p_t4_use = find_idx(p_insns, "(float:DF (reg:SI 12 t4))");
    const int p_t3_use = find_idx(p_insns, "(plus:SI (reg:SI 9 t1) (reg:SI 11 t3))");
    ASSERT_GE(p_t4_use, 0) << post.FormatSummary();
    ASSERT_GE(p_t3_use, 0) << post.FormatSummary();
    EXPECT_LT(p_t4_use, p_t3_use) << post.FormatSummary();

    const int i_t4_use = find_idx(i_insns, "(float:DF (reg:SI 12 t4))");
    const int i_t3_use = find_idx(i_insns, "(plus:SI (reg:SI 9 t1) (reg:SI 11 t3))");
    ASSERT_GE(i_t4_use, 0) << inv.FormatSummary();
    ASSERT_GE(i_t3_use, 0) << inv.FormatSummary();
    EXPECT_LT(i_t4_use, i_t3_use) << inv.FormatSummary();
  }
  {
    const auto [post, inv] = run_case(/*use_md_output_reload=*/false);
    const auto& i_insns = inv.rpo_blocks[0].instructions;
    const int i_t4_use = find_idx(i_insns, "(float:DF (reg:SI 12 t4))");
    const int i_t3_use = find_idx(i_insns, "(plus:SI (reg:SI 9 t1) (reg:SI 11 t3))");
    ASSERT_GE(i_t4_use, 0) << inv.FormatSummary();
    ASSERT_GE(i_t3_use, 0) << inv.FormatSummary();
    EXPECT_GT(i_t4_use, i_t3_use) << inv.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest, RestoreRoundRobinTwoRegSpillOrderSkipsPureInheritedSpillReader) {
  // Mirrors `reload1.c:4757-4870, 5186-5258` (`allocate_reload_reg` vs
  // `choose_reload_regs` inheritance): a pure inherited reader of an
  // already-live spill register `$s1` (`17`) (no preceding input reload, no
  // write to `$s1`, no following output reload) does not allocate a reload
  // register or advance `last_spill_reg`. Therefore `[alloc(s1),
  // inherit_read(s1), alloc(s0)]` preserves strict 2-reg round-robin
  // alternation and must not spuriously hoist the `s0` spill group ahead of
  // the inherited `s1` consumer (positive). When the middle consumer IS
  // preceded by a genuine `$s1` input reload (`[alloc(s1), in_reload(s1)+use,
  // alloc(s0)]` produced by `sched2` hoisting the second `s1` group ahead of
  // `s0`), round-robin recovery still restores `s0` ahead of the second `s1`
  // input-reload group (negative / contrast).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto find_idx = [](const std::vector<std::string>& insns, absl::string_view needle) {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };
  auto run_case = [&](bool pure_inherited_reader) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.frame_size_bytes = 32;
    pre.sideband.outgoing_args_size = 0;
    pre.sideband.max_regno = 72;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 8, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {4, 5, 8, 29, 31};
    pre.sideband.basic_block_live_at_start[2] = {6, 7, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 17 s1) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 17 s1))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (ne (reg:SI 4 a0) (const_int 0)) (label_ref 1) (pc)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.has_label = true;
    // Spill group 1 (`s1 = 17` -> `sp+20`) + load `t3` feeding `s0`.
    b1.AddPatternOnly("(set (reg:SI 17 s1) (plus:SI (reg:SI 8 t0) (const_int 7)))");
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 17 s1))");
    b1.AddPatternOnly("(set (reg:SI 11 t3) (mem/u:SI (reg:SI 8 t0)))");
    if (pure_inherited_reader) {
      // Pure inherited read of `s1` (`reload1.c:5186-5258`): valid alternation
      // `s1 -> s0`. The high-priority `a2` chain keeps `a2 = s1 + a1` ahead of
      // `s0` in `sched2`, so a buggy round-robin pass that counts `a2 = s1 + a1`
      // as a second `s1` allocation would spuriously hoist `s0` ahead of it.
      b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 17 s1) (reg:SI 5 a1)))");
      b1.AddPatternOnly("(set (reg:SI 6 a2) (xor:SI (reg:SI 6 a2) (const_int 3)))");
      b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int 5)))");
      b1.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 11 t3))");
      b1.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 16 s0) (reg:SI 4 a0)))");
    } else {
      // Pre-`sched2` order has `s0` input-reload group (stalled on `lw/u t3`)
      // BEFORE a genuine second `s1` input-reload group (`s1 = 222; a2 = s1 + a1; ...`),
      // so `sched2` hoists the second `s1` group ahead of `s0`, producing `[s1, s1, s0]`.
      b1.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 11 t3))");
      b1.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 16 s0) (reg:SI 4 a0)))");
      b1.AddPatternOnly("(set (reg:SI 17 s1) (const_int 222))");
      b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 17 s1) (reg:SI 5 a1)))");
      b1.AddPatternOnly("(set (reg:SI 6 a2) (xor:SI (reg:SI 6 a2) (const_int 3)))");
      b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 6 a2) (const_int 5)))");
    }
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.predecessors = {1};
    b2.has_label = true;
    b2.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b2.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))))");
    b2.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 6 a2) (reg:SI 7 a3)))");
    b2.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 17 s1)))");
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 16 s0)))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();
    pre.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};

    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, o2_prof.optimize_level,
        o2_prof.c_flags, o2_prof.gp_symbol_sizes);
    return std::make_pair(fwd.post_state, InvertScheduleBlock(fwd.post_state, o2_prof));
  };

  {
    const auto [post, inv] = run_case(/*pure_inherited_reader=*/true);
    const auto& post_insns = post.rpo_blocks[1].instructions;
    const auto& inv_insns = inv.rpo_blocks[1].instructions;
    const int post_inherit = find_idx(post_insns, "(plus:SI (reg:SI 17 s1) (reg:SI 5 a1))");
    const int post_s0_use = find_idx(post_insns, "(plus:SI (reg:SI 16 s0) (reg:SI 4 a0))");
    ASSERT_GE(post_inherit, 0) << post.FormatSummary();
    ASSERT_GE(post_s0_use, 0) << post.FormatSummary();
    ASSERT_LT(post_inherit, post_s0_use) << post.FormatSummary();

    const int inherit_idx = find_idx(inv_insns, "(plus:SI (reg:SI 17 s1) (reg:SI 5 a1))");
    const int s0_use_idx = find_idx(inv_insns, "(plus:SI (reg:SI 16 s0) (reg:SI 4 a0))");
    ASSERT_GE(inherit_idx, 0) << inv.FormatSummary();
    ASSERT_GE(s0_use_idx, 0) << inv.FormatSummary();
    EXPECT_LT(inherit_idx, s0_use_idx)
        << "Pure inherited spill reader must stay before the subsequent s0 group:\n"
        << inv.FormatSummary();
  }
  {
    const auto [post, inv] = run_case(/*pure_inherited_reader=*/false);
    const auto& post_insns = post.rpo_blocks[1].instructions;
    const auto& inv_insns = inv.rpo_blocks[1].instructions;
    const int post_s1_use = find_idx(post_insns, "(plus:SI (reg:SI 17 s1) (reg:SI 5 a1))");
    const int post_s0_use = find_idx(post_insns, "(plus:SI (reg:SI 16 s0) (reg:SI 4 a0))");
    ASSERT_GE(post_s1_use, 0) << post.FormatSummary();
    ASSERT_GE(post_s0_use, 0) << post.FormatSummary();
    ASSERT_LT(post_s1_use, post_s0_use) << post.FormatSummary();

    const int inv_s1_use = find_idx(inv_insns, "(plus:SI (reg:SI 17 s1) (reg:SI 5 a1))");
    const int inv_s0_use = find_idx(inv_insns, "(plus:SI (reg:SI 16 s0) (reg:SI 4 a0))");
    ASSERT_GE(inv_s1_use, 0) << inv.FormatSummary();
    ASSERT_GE(inv_s0_use, 0) << inv.FormatSummary();
    EXPECT_LT(inv_s0_use, inv_s1_use)
        << "Genuine duplicate s1 input-reload allocation must still restore s0 ahead of s1:\n"
        << inv.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest,
       EqualPriorityLocalAllocInversionHoistWithInterveningMidRegAndSched1RoundRobinGuard) {
  // Mirrors `local-alloc.c:1598-1623` (`qty_compare_1` equal-priority tie-break
  // `*q1 - *q2`) and `sched.c:2385-2429`: when `sched2` places an equal-priority
  // local quantity `$f6 (38)` ahead of `$f4 (36)` (with intervening `$f0 (32)`
  // hoisted ahead of `$f4` as well, and a `const_double` input reload prefixing
  // `$f0`'s def), `InvertScheduleBlock` hoists `$f0` and restores ascending
  // hard-reg birth order (`$f0 < $f4 < $f6`) while preserving `kSched2` replay
  // and `kSched1` achievability (positive), whereas under `-O1` (`!RunsSched2`)
  // the block is left untouched (negative).
  const CompilationProfile mips1_o2{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };
  const CompilationProfile o1_prof{.optimize_level = 1, .c_flags = {"-O1", "-mips1"}};
  auto find_idx = [](const std::vector<std::string>& insns, absl::string_view needle) {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kGreg;
  pre.sideband.is_leaf_function = true;
  pre.sideband.frame_size_bytes = 16;
  pre.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
  pre.sideband.basic_block_live_at_start[0] = {40, 41, 44, 45, 46, 47, 48, 49, 50,
                                               51, 52, 53, 56, 57, 58, 59, 29, 31};
  pre.sideband.basic_block_live_at_start[1] = {40, 41, 44, 45, 46, 47, 48, 49, 50,
                                               51, 52, 53, 56, 57, 58, 59, 29, 31};
  pre.rpo_blocks.resize(2);
  pre.rpo_blocks[0].id = 0;
  pre.rpo_blocks[0].successors = {1};
  pre.rpo_blocks[0].AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -16)))");
  pre.rpo_blocks[0].AddPatternOnly(
      "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:DF 62 $f30))");
  pre.rpo_blocks[0].SyncRtlInsnsFromInstructions();

  RtlBasicBlock& b1 = pre.rpo_blocks[1];
  b1.id = 1;
  b1.has_label = true;
  b1.predecessors = {0};
  // Pre-`sched2` order has ascending equal-priority FP locals `$f0 (32) < $f4 (36) < $f6 (38)`,
  // with two `const_double` rematerializations into `$f30 (62)`. Because `$f6` feeds a longer
  // critical path (`f26 -= f6; f26 += f26; f26 += f24`), `kScheduleBlockSched2` hoists `$f6`
  // ahead of `$f4`, creating an equal-priority birth-order inversion that `InvertScheduleBlock`
  // resolves back to `$f4 < $f6` while passing right-inverse verification.
  b1.AddPatternOnly("(set (reg:DF 62 $f30) (const_double:DF (cc0) 0 1071644672))");
  b1.AddPatternOnly("(set (reg:DF 32 $f0) (mult:DF (reg:DF 40 $f8) (reg:DF 62 $f30)))");
  b1.AddPatternOnly("(set (reg:DF 36 $f4) (mult:DF (reg:DF 40 $f8) (reg:DF 44 $f12)))");
  b1.AddPatternOnly("(set (reg:DF 62 $f30) (const_double:DF (cc0) 0 1072168960))");
  b1.AddPatternOnly("(set (reg:DF 38 $f6) (mult:DF (reg:DF 40 $f8) (reg:DF 62 $f30)))");
  b1.AddPatternOnly(
      "(set (reg:DF 50 $f18) (minus:DF (reg:DF 50 $f18) (reg:DF 32 $f0))) "
      "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))");
  b1.AddPatternOnly(
      "(set (reg:DF 56 $f24) (minus:DF (reg:DF 56 $f24) (reg:DF 36 $f4))) "
      "(expr_list:REG_DEAD (reg:DF 36 $f4) (nil))");
  b1.AddPatternOnly(
      "(set (reg:DF 58 $f26) (minus:DF (reg:DF 58 $f26) (reg:DF 38 $f6))) "
      "(expr_list:REG_DEAD (reg:DF 38 $f6) (nil))");
  b1.AddPatternOnly("(set (reg:DF 58 $f26) (plus:DF (reg:DF 58 $f26) (reg:DF 58 $f26)))");
  b1.AddPatternOnly("(set (reg:DF 58 $f26) (plus:DF (reg:DF 58 $f26) (reg:DF 56 $f24)))");
  b1.AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 58 $f26) (reg:DF 50 $f18)))");
  b1.AddPatternOnly("(use (reg/i:DF 32 $f0))");
  b1.AddPatternOnly("(set (reg:DF 62 $f30) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 8))))");
  b1.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 16)))");
  b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
  b1.SyncRtlInsnsFromInstructions();

  hooks_.ApplyCompilationProfile(mips1_o2);
  const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
      gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, mips1_o2.c_flags);
  ASSERT_EQ(fwd.post_state.rpo_blocks.size(), 2u);
  const RtlControlFlowGraph pos = InvertScheduleBlock(fwd.post_state, mips1_o2);
  const auto& pi = pos.rpo_blocks[1].instructions;
  const int f0_def = find_idx(pi, "(set (reg:DF 32 $f0) (mult:DF");
  const int f4_def = find_idx(pi, "(set (reg:DF 36 $f4) (mult:DF");
  const int f6_def = find_idx(pi, "(set (reg:DF 38 $f6) (mult:DF");
  ASSERT_GE(f0_def, 0) << pos.FormatSummary();
  ASSERT_GE(f4_def, 0) << pos.FormatSummary();
  ASSERT_GE(f6_def, 0) << pos.FormatSummary();
  EXPECT_LT(f0_def, f6_def) << pos.FormatSummary();
  EXPECT_LT(f4_def, f6_def) << pos.FormatSummary();
  EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(fwd).matches) << pos.FormatSummary();

  const RtlControlFlowGraph neg = InvertScheduleBlock(fwd.post_state, o1_prof);
  EXPECT_EQ(neg.rpo_blocks[1].instructions, fwd.post_state.rpo_blocks[1].instructions);
}

TEST_F(InvertScheduleBlockTest,
       RestoresAndAlignsDisjointNoConflictRetvalWithStrippedPrologueAndClosestCoreOrder) {
  // Mirrors `optabs.c:2507-2523`, `sched.c:4803-4818`, and
  // `config/mips/mips.c:4465-4650`: when B0 has a prologue that
  // `InvertThreadPrologueAndEpilogueInsns` strips before invoking
  // `RestoreDisjointNoConflictRetvalNoopsIfNeededForSched1` and
  // `AlignRestoredNoConflictRetvalNoopsForSched1`, seeding `stack_layout` via
  // `stripped_prologue_layout` (`SeedStackLayoutFromStrippedPrologue`)
  // preserves spill-slot classification AND the
  // `ScheduleClosestSched1CoreOrder` fallback aligns synthetic `REG_RETVAL`
  // moves without perturbing real insns (positive), while `-O1` leaves the
  // block untouched without `REG_RETVAL` (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  const CompilationProfile o1_prof{.optimize_level = 1,
                                   .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}};

  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kSched2;
  cfg.sideband.frame_size_bytes = 64;
  cfg.sideband.outgoing_args_size = 16;
  cfg.sideband.saved_gpr_regnos = {16, 31};
  cfg.sideband.basic_block_live_at_start[0] = {4, 5, 16, 29, 31};
  cfg.sideband.basic_block_live_at_start[1] = {4, 5, 16, 29};
  cfg.rpo_blocks.resize(2);

  RtlBasicBlock& b0 = cfg.rpo_blocks[0];
  b0.id = 0;
  b0.successors = {1};
  b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 31 ra))");
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 16 s0))");
  b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 4 a0))");
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 5 a1))");
  b0.SyncRtlInsnsFromInstructions();

  RtlBasicBlock& b1 = cfg.rpo_blocks[1];
  b1.id = 1;
  b1.has_label = true;
  b1.predecessors = {0};
  b1.AddPatternOnly("(set (reg:SI 14 t6) (mem/s:SI (reg:SI 16 s0)))");
  b1.AddPatternOnly("(clobber (reg:DI 10 t2)) (insn_list:REG_LIBCALL (nil))");
  b1.AddPatternOnly("(set (subreg:SI (reg:DI 10 t2) 0) (const_int 0))");
  b1.AddPatternOnly(
      "(set (subreg:SI (reg:DI 10 t2) 1) (reg:SI 14 t6)) "
      "(expr_list:REG_DEAD (reg:SI 14 t6) (nil))");
  // Big-endian `alter_reg` `SImode` spill load (`sp+28`, `16 + 8*1 + 4`) is
  // folded by Stage 4 `InvertReload`, while incoming-arg load (`sp+80`,
  // `>= 64`) stays interleaved after `subreg 10 1` so `REG_RETVAL` must be
  // restored and aligned past it for `kSched1` achievability.
  b1.AddPatternOnly("(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
  b1.AddPatternOnly("(set (reg:SI 15 t7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
  b1.AddPatternOnly(
      "(set (reg:SI 13 t5) (plus:SI (subreg:SI (reg:DI 10 t2) 1) (const_int 1))) "
      "(expr_list:REG_DEAD (reg:DI 10 t2) (nil))");
  b1.AddPatternOnly(
      "(set (reg:SI 13 t5) (plus:SI (reg:SI 13 t5) (reg:SI 15 t7))) "
      "(expr_list:REG_DEAD (reg:SI 15 t7) (nil))");
  b1.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 13 t5) (reg:SI 12 t4))) "
      "(expr_list:REG_DEAD (reg:SI 13 t5) "
      "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (nil)))");
  b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
  b1.SyncRtlInsnsFromInstructions();

  // Positive: under `-O2`, B0 prologue is stripped, frame layout is preserved,
  // and Stages 3..6 search restores & aligns `REG_RETVAL` in B1.
  PipelineSearchResult pos_solved;
  const RtlControlFlowGraph pos = SolveStage3ThroughSched1(
      cfg, o2_prof, &pos_solved, /*verify_alloc_replay=*/false, /*verify_sched2_replay=*/false);
  ASSERT_TRUE(pos_solved.ok) << pos_solved.last_conflict.reason;
  ASSERT_EQ(pos.rpo_blocks.size(), 2u);
  const std::string pos_summary = pos.FormatSummary();
  EXPECT_EQ(pos_summary.find("(const_int -64)"), std::string::npos) << pos_summary;
  EXPECT_NE(pos_summary.find("(set (reg:DI 10 t2) (reg:DI 10 t2)) (insn_list:REG_RETVAL"),
            std::string::npos)
      << pos_summary;

  // Negative: under `-O1` (`!RunsSched1()`), no synthetic `REG_RETVAL` is inserted.
  PipelineSearchResult neg_solved;
  const RtlControlFlowGraph neg = SolveStage3ThroughSched1(
      cfg, o1_prof, &neg_solved, /*verify_alloc_replay=*/false, /*verify_sched2_replay=*/false);
  ASSERT_TRUE(neg_solved.ok) << neg_solved.last_conflict.reason;
  ASSERT_EQ(neg.rpo_blocks.size(), 2u);
  EXPECT_EQ(neg.FormatSummary().find("REG_RETVAL"), std::string::npos) << neg.FormatSummary();
}

TEST_F(InvertScheduleBlockTest, Block0DisplacedEntryArgCopyHoistsEvenWhenBaseIsSched1Achievable) {
  // Mirrors `sched.c:3191-3215` + `function.c:assign_parms`: when B0 has a
  // displaced entry-parameter copy `(set (reg:SI 16 s0) (reg:SI 4 a0))` after
  // an independent load while `Q_base` is already `sched1`-achievable,
  // `TrySelectSched1AchievablePreimageForBlock` must still hoist the entry-arg
  // copy to B0 head (positive) while keeping a data-dependent copy after its
  // defining instruction (negative) and preserving `kScheduleBlockSched2`
  // right-inverse on both.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto find_pos = [](const RtlControlFlowGraph& cfg, std::string_view sub) {
    for (size_t i = 0; i < cfg.rpo_blocks[0].instructions.size(); ++i) {
      if (cfg.rpo_blocks[0].instructions[i].find(sub) != std::string::npos) return i;
    }
    return cfg.rpo_blocks[0].instructions.size();
  };

  auto run_case = [&](bool arg_is_redefined_before_copy) {
    RtlControlFlowGraph sched2_cfg;
    sched2_cfg.pass = RtlPassKind::kSched2;
    sched2_cfg.sideband.frame_size_bytes = 32;
    sched2_cfg.sideband.saved_gpr_regnos = {16};
    sched2_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    if (arg_is_redefined_before_copy) {
      sched2_cfg.sideband.basic_block_live_at_start[1] = {5, 16, 29, 31};
    } else {
      sched2_cfg.sideband.basic_block_live_at_start[1] = {8, 9, 16, 29, 31};
    }
    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 16 s0))");
    if (arg_is_redefined_before_copy) {
      b0.AddPatternOnly("(set (reg:SI 4 a0) (mem:SI (reg:SI 5 a1)))");
      b0.AddPatternOnly(
          "(set (reg:SI 16 s0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 5 a1)))");
      b0.AddPatternOnly(
          "(set (reg:SI 16 s0) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
      b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 8 t0) (const_int 1)))");
    }
    b0.SyncRtlInsnsFromInstructions();
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly(arg_is_redefined_before_copy
                          ? "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 5 a1)))"
                          : "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 9 t1))) "
                            "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    if (!arg_is_redefined_before_copy) {
      b1.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 8 t0))) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    }
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b1.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 32)))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();
    sched2_cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return InvertScheduleBlock(sched2_cfg, o2_prof);
  };

  const RtlControlFlowGraph pos = run_case(/*arg_is_redefined_before_copy=*/false);
  ASSERT_EQ(pos.rpo_blocks.size(), 2u);
  EXPECT_LT(find_pos(pos, "(set (reg:SI 16 s0) (reg:SI 4 a0))"),
            find_pos(pos, "(set (reg:SI 8 t0) (mem:SI (reg:SI 5 a1)))"))
      << pos.FormatSummary();

  const RtlControlFlowGraph neg = run_case(/*arg_is_redefined_before_copy=*/true);
  ASSERT_EQ(neg.rpo_blocks.size(), 2u);
  EXPECT_LT(find_pos(neg, "(set (reg:SI 4 a0) (mem:SI (reg:SI 5 a1)))"),
            find_pos(neg, "(set (reg:SI 16 s0) (reg:SI 4 a0))"))
      << neg.FormatSummary();
}

TEST_F(InvertScheduleBlockTest, LiftSched1ViewTiersNonInputReloadExcludedInsnAheadOfInputReload) {
  // Mirrors `reload1.c:2928-2934, 5641-6160` (`LiftSched1ViewToPreferredTarget`):
  // when `before_core[ci]` holds both an `input_reload_before_core` spill load
  // (`mem[sp+36] -> t4`, tier 3) and a non-`input_reload_before_core` stack
  // store (`mem[sp+24] <- live-in s0`, tier 2) that `sched2` interleaved in the
  // load-delay slot (`[load t4, store s0, t0 = t4 + 5]`), lifting back into
  // `Im(F_sched1)` places tier-2 `store s0` ahead of tier-3 `load t4` so
  // `load t4` reunites immediately adjacent to its consumer `t0 = t4 + 5`
  // (positive), whereas under `-O1` (`!RunsSched2`) the block is untouched (negative).
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };
  const CompilationProfile o1_mips1{.optimize_level = 1, .c_flags = {"-O1", "-mips1"}};
  auto find_idx = [](const std::vector<std::string>& insns, absl::string_view needle) {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  RtlControlFlowGraph pre;
  pre.pass = RtlPassKind::kSched2;
  pre.sideband.is_leaf_function = true;
  pre.sideband.frame_size_bytes = 64;
  pre.sideband.outgoing_args_size = 16;
  pre.sideband.saved_gpr_regnos = {16};
  pre.sideband.basic_block_live_at_start[0] = {4, 5, 7, 16, 29, 31, 44, 45, 46, 47};
  pre.sideband.basic_block_live_at_start[1] = {5, 7, 16, 29, 31, 34, 35, 44, 45, 46, 47};
  pre.sideband.basic_block_live_at_start[2] = {8, 10, 29, 31, 34, 35};
  pre.sideband.basic_block_live_at_start[3] = {8, 10, 29, 31, 34, 35};
  pre.rpo_blocks.resize(4);

  RtlBasicBlock& b0 = pre.rpo_blocks[0];
  b0.id = 0;
  b0.successors = {1};
  b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
  b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 16 s0))");
  b0.AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 4 a0)) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
  b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 5 a1) (const_int 3)))");
  b0.AddPatternOnly("(set (reg:DF 34 $f2) (plus:DF (reg:DF 44 $f12) (reg:DF 46 $f14)))");
  b0.SyncRtlInsnsFromInstructions();

  RtlBasicBlock& b1 = pre.rpo_blocks[1];
  b1.id = 1;
  b1.has_label = true;
  b1.predecessors = {0};
  b1.successors = {3, 2};
  b1.AddPatternOnly(
      "(set (reg:DF 32 $f0) (mult:DF (reg:DF 44 $f12) (reg:DF 46 $f14))) "
      "(expr_list:REG_DEAD (reg:DF 44 $f12) (expr_list:REG_DEAD (reg:DF 46 $f14) (nil)))");
  b1.AddPatternOnly(
      "(set (reg:DF 34 $f2) (plus:DF (reg:DF 34 $f2) (reg:DF 32 $f0))) "
      "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))");
  b1.AddPatternOnly(
      "(set (reg:SI 10 t2) (plus:SI (reg:SI 5 a1) (const_int 7))) "
      "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
  b1.AddPatternOnly(
      "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 16 s0)) "
      "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
  b1.AddPatternOnly("(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
  b1.AddPatternOnly(
      "(set (reg:SI 8 t0) (plus:SI (reg:SI 12 t4) (const_int 5))) "
      "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (nil))");
  b1.AddPatternOnly(
      "(set (pc) (if_then_else (eq:SI (reg:SI 7 a3) (const_int 0)) (label_ref L3) (pc))) "
      "(expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
  b1.SyncRtlInsnsFromInstructions();

  RtlBasicBlock& b2 = pre.rpo_blocks[2];
  b2.id = 2;
  b2.predecessors = {1};
  b2.successors = {3};
  b2.AddPatternOnly("(set (reg:SI 15 t7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
  b2.AddPatternOnly(
      "(set (reg:SI 10 t2) (plus:SI (reg:SI 10 t2) (reg:SI 15 t7))) "
      "(expr_list:REG_DEAD (reg:SI 15 t7) (nil))");
  b2.SyncRtlInsnsFromInstructions();

  RtlBasicBlock& b3 = pre.rpo_blocks[3];
  b3.id = 3;
  b3.has_label = true;
  b3.predecessors = {1, 2};
  b3.AddPatternOnly(
      "(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 10 t2))) "
      "(expr_list:REG_DEAD (reg:SI 10 t2) (nil))");
  b3.AddPatternOnly(
      "(set (reg:SI 13 t5) (fix:SI (reg:DF 34 $f2))) "
      "(expr_list:REG_DEAD (reg:DF 34 $f2) (nil))");
  b3.AddPatternOnly(
      "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 13 t5))) "
      "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 13 t5) (nil)))");
  b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
  b3.SyncRtlInsnsFromInstructions();

  hooks_.ApplyCompilationProfile(o2_mips1);
  ctx_.MaterializeFromCfg(pre);
  hooks_.RunScheduleInsns();
  RtlControlFlowGraph post = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
  post.sideband = pre.sideband;
  const auto& post_b1 = post.rpo_blocks[1].instructions;
  ASSERT_LT(find_idx(post_b1, "(const_int 36))))"), find_idx(post_b1, "(const_int 24)))"))
      << post.FormatSummary();

  // Positive: Stages 3..6 search orders stack store `[sp+24]` ahead of input
  // reload `[sp+36] -> t4`, reuniting `load t4` immediately adjacent to its
  // consumer `t0 = t4 + 5` with exact `kSched2` replay.
  PipelineSearchResult pos_solved;
  const RtlControlFlowGraph pos =
      SolveStage3ThroughSched1(post, o2_mips1, &pos_solved, /*verify_alloc_replay=*/false);
  ASSERT_TRUE(pos_solved.ok) << pos_solved.last_conflict.reason;
  const auto& pos_b1 = pos.rpo_blocks[1].instructions;
  const int store_24 = find_idx(pos_b1, "(const_int 24)))");
  const int load_36 = find_idx(pos_b1, "(const_int 36))))");
  const int use_t4 = find_idx(pos_b1, "(set (reg:SI 8 t0) (plus:SI (reg:SI 12 t4)");
  ASSERT_GE(store_24, 0) << pos.FormatSummary();
  ASSERT_GE(load_36, 0) << pos.FormatSummary();
  ASSERT_GE(use_t4, 0) << pos.FormatSummary();
  EXPECT_LT(store_24, load_36) << pos.FormatSummary();
  EXPECT_EQ(load_36 + 1, use_t4) << pos.FormatSummary();
  RtlControlFlowGraph replay_in = post;
  replay_in.rpo_blocks[1] = pos.rpo_blocks[1];
  ctx_.MaterializeFromCfg(replay_in);
  hooks_.RunScheduleInsns();
  const RtlControlFlowGraph replayed = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
  EXPECT_EQ(replayed.rpo_blocks[1].instructions, post.rpo_blocks[1].instructions)
      << pos.FormatSummary();

  // Negative: `-O1` leaves `load [sp+36]` before `store [sp+24]` untouched.
  PipelineSearchResult neg_solved;
  const RtlControlFlowGraph neg =
      SolveStage3ThroughSched1(post, o1_mips1, &neg_solved, /*verify_alloc_replay=*/false);
  ASSERT_TRUE(neg_solved.ok) << neg_solved.last_conflict.reason;
  const auto& neg_b1 = neg.rpo_blocks[1].instructions;
  EXPECT_EQ(neg_b1.size(), post.rpo_blocks[1].instructions.size());
  EXPECT_LT(find_idx(neg_b1, "(const_int 36))))"), find_idx(neg_b1, "(const_int 24)))"))
      << neg.FormatSummary();
}

TEST_F(InvertScheduleBlockTest, AlignRestoredNoConflictRetvalDoesNotSplitFoldedInputReload) {
  // Mirrors `reload1.c:5641-6160` + `optabs.c:2507-2523`
  // (`AlignRestoredNoConflictRetvalNoopsForSched1`): when aligning a restored
  // `REG_RETVAL` self-move ahead of core consumer `next_non_rv_ci`
  // (`t5 = subreg(t2, 1) + t4`), clamping `next_non_rv_si` to precede any folded
  // `input_reload_before_core` keeps `[sp+24] -> t4` immediately adjacent to
  // `t5` (positive), whereas an ordinary incoming-arg load `[sp+84] -> t4` is
  // not in `input_reload_before_core` so `REG_RETVAL` sits between it and `t5`
  // (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  auto find_idx = [](const std::vector<std::string>& insns, absl::string_view needle) {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };
  auto run_case = [&](bool use_folded_spill_load) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 64;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 31};
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 16, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {4, 5, 16, 29};
    cfg.rpo_blocks.resize(2);

    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -64)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 5 a1))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (reg:SI 14 t6) (mem/s:SI (reg:SI 16 s0)))");
    b1.AddPatternOnly("(clobber (reg:DI 10 t2)) (insn_list:REG_LIBCALL (nil))");
    b1.AddPatternOnly("(set (subreg:SI (reg:DI 10 t2) 0) (const_int 0))");
    b1.AddPatternOnly(
        "(set (subreg:SI (reg:DI 10 t2) 1) (reg:SI 14 t6)) "
        "(expr_list:REG_DEAD (reg:SI 14 t6) (nil))");
    if (use_folded_spill_load) {
      b1.AddPatternOnly("(set (reg:SI 15 t7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
      b1.AddPatternOnly("(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b1.AddPatternOnly(
          "(set (reg:SI 13 t5) (plus:SI (subreg:SI (reg:DI 10 t2) 1) (reg:SI 12 t4))) "
          "(expr_list:REG_DEAD (reg:DI 10 t2) "
          "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (nil)))");
      b1.AddPatternOnly(
          "(set (reg:SI 15 t7) (plus:SI (reg:SI 15 t7) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:SI 15 t7) (nil))");
      b1.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 13 t5) (reg:SI 15 t7))) "
          "(expr_list:REG_DEAD (reg:SI 13 t5) (expr_list:REG_DEAD (reg:SI 15 t7) (nil)))");
    } else {
      b1.AddPatternOnly("(set (reg:SI 12 t4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))))");
      b1.AddPatternOnly(
          "(set (reg:SI 13 t5) (plus:SI (subreg:SI (reg:DI 10 t2) 1) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:DI 10 t2) (nil))");
      b1.AddPatternOnly(
          "(set (reg:SI 13 t5) (plus:SI (reg:SI 13 t5) (reg:SI 12 t4))) "
          "(expr_list:REG_DEAD (reg:SI 12 t4) (nil))");
      b1.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 13 t5) (reg:SI 5 a1))) "
          "(expr_list:REG_DEAD (reg:SI 13 t5) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    }
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.SyncRtlInsnsFromInstructions();
    PipelineSearchResult solved;
    RtlControlFlowGraph res = SolveStage3ThroughSched1(
        cfg, o2_prof, &solved, /*verify_alloc_replay=*/false, /*verify_sched2_replay=*/false);
    EXPECT_TRUE(solved.ok) << solved.last_conflict.reason;
    return res;
  };

  {
    const RtlControlFlowGraph pos = run_case(/*use_folded_spill_load=*/true);
    ASSERT_GE(pos.rpo_blocks.size(), 2u);
    const auto& b1 = pos.rpo_blocks[1].instructions;
    const int rv = find_idx(b1, "REG_RETVAL");
    const int load_28 = find_idx(b1, "(const_int 28))))");
    const int plus_t5 = find_idx(b1, "(set (reg:SI 13 t5) (plus:SI");
    ASSERT_GE(rv, 0) << pos.FormatSummary();
    ASSERT_GE(load_28, 0) << pos.FormatSummary();
    ASSERT_GE(plus_t5, 0) << pos.FormatSummary();
    EXPECT_LT(rv, load_28) << pos.FormatSummary();
    EXPECT_EQ(load_28 + 1, plus_t5) << pos.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg = run_case(/*use_folded_spill_load=*/false);
    ASSERT_GE(neg.rpo_blocks.size(), 2u);
    const auto& b1 = neg.rpo_blocks[1].instructions;
    const int rv = find_idx(b1, "REG_RETVAL");
    const int load_84 = find_idx(b1, "(const_int 84))))");
    const int plus_t5 = find_idx(b1, "(set (reg:SI 13 t5) (plus:SI");
    ASSERT_GE(rv, 0) << neg.FormatSummary();
    ASSERT_GE(load_84, 0) << neg.FormatSummary();
    ASSERT_GE(plus_t5, 0) << neg.FormatSummary();
    EXPECT_LT(load_84, rv) << neg.FormatSummary();
    EXPECT_LT(rv, plus_t5) << neg.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest, RoundRobinPostPassRepairsSched1WhilePreservingRestoredInversions) {
  // Mirrors `toplev.c:3028` + `reload1.c:4748-4860` (`RunVerifiedRoundRobinPostPass`):
  // under `-O2 -mips1`, `sched2` hoists `not:DI -> s6` into `t0 = mem:SI [t7]`'s
  // load-delay slot ahead of `a0 = t0 + a0` and `neg:DI -> s4`. When
  // `RestoreRoundRobinTwoRegSpillOrder` sinks `not:DI -> s6` past `neg:DI -> s4`,
  // it vacates `t0 = mem:SI [t7]`'s `-mips1` load-delay slot
  // (`!is_blk_sched1_achievable(blk)`):
  // - Positive (`with_independent_filler=true`): an independent ALU insn
  //   (`t4 = a1 + 1`) is available, so `RunVerifiedRoundRobinPostPass` repairs
  //   `blk` into `Im(F_sched1)` by moving `t4 = a1 + 1` into `t0 = mem:SI [t7]`'s
  //   delay slot (`use_t0 > load_t0 + 1`) while preserving `neg:DI < not:DI` and
  //   exact `kSched2` replay.
  // - Negative (`with_independent_filler=false`): no independent filler exists
  //   (only `not:DI` could fill the slot, which would undo `neg:DI < not:DI`),
  //   so `preserves_restored_order` rejects the repair and keeps `neg:DI < not:DI`
  //   with `use_t0 == load_t0 + 1`.
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };
  auto find_idx = [](const std::vector<std::string>& insns, absl::string_view needle) {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };
  auto run_case = [&](bool with_independent_filler) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.is_leaf_function = true;
    pre.sideband.frame_size_bytes = 96;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    pre.sideband.basic_block_live_at_start[0] = {4,  5,  6,  7,  16, 17, 18, 19,
                                                 20, 21, 22, 23, 29, 30, 31};
    pre.sideband.basic_block_live_at_start[1] = {4, 5, 6, 7, 29, 31};
    pre.sideband.basic_block_live_at_start[2] = {10, 11, 29, 31};
    if (with_independent_filler) {
      pre.sideband.basic_block_live_at_start[2].insert(12);
    }

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 92))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 88))) (reg:SI 30 $fp))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))) (reg:SI 23 s7))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))) (reg:SI 22 s6))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))) (reg:SI 21 s5))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))) (reg:SI 20 s4))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 68))) (reg:SI 19 s3))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 18 s2))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 16 s0))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.has_label = true;
    b1.AddPatternOnly(
        "(set (reg:DI 14 t6) (reg:DI 6 a2)) (expr_list:REG_DEAD (reg:DI 6 a2) (nil))");
    b1.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 15 t7)))");
    if (with_independent_filler) {
      b1.AddPatternOnly("(set (reg:SI 12 t4) (plus:SI (reg:SI 5 a1) (const_int 1)))");
    }
    b1.AddPatternOnly(
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 8 t0) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b1.AddPatternOnly("(set (reg:DI 6 a2) (mem/u:DI (reg:SI 4 a0)))");
    b1.AddPatternOnly(
        "(parallel[ (set (reg:DI 20 s4) (neg:DI (reg:DI 6 a2))) (clobber (reg:SI 2 v0)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 2 v0) (nil))");
    b1.AddPatternOnly("(set (mem:DI (reg:SI 29 sp)) (reg:DI 20 s4))");
    b1.AddPatternOnly("(set (reg:DI 22 s6) (not:DI (reg:DI 14 t6)))");
    b1.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 8))) (reg:DI 22 s6))");
    b1.AddPatternOnly("(set (reg:SI 2 v0) (const_int 3))");
    b1.AddPatternOnly("(set (reg:DI 22 s6) (reg:DI 6 a2))");
    b1.AddPatternOnly(
        "(parallel[ (set (reg:DI 20 s4) (lshiftrt:DI (reg:DI 22 s6) (reg:SI 2 v0))) "
        "(clobber (reg:SI 6 a2)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_UNUSED (reg:SI 6 a2) (nil)))");
    b1.AddPatternOnly("(set (reg:DI 2 v0) (reg:DI 20 s4))");
    b1.AddPatternOnly("(set (reg:DI 10 t2) (xor:DI (reg:DI 14 t6) (reg:DI 2 v0)))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.predecessors = {1};
    b2.has_label = true;
    b2.AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (lshiftrt:DI (reg:DI 10 t2) (const_int 7))) "
        "(clobber (reg:SI 6 a2)) ] ) "
        "(expr_list:REG_DEAD (reg:DI 10 t2) (expr_list:REG_UNUSED (reg:SI 6 a2) (nil)))");
    b2.AddPatternOnly("(set (reg:DI 22 s6) (mem:DI (reg:SI 29 sp)))");
    b2.AddPatternOnly("(set (reg:DI 20 s4) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 8))))");
    b2.AddPatternOnly(
        "(set (reg:DI 4 a0) (xor:DI (reg:DI 22 s6) (reg:DI 20 s4))) "
        "(expr_list:REG_DEAD (mem:DI (reg:SI 29 sp)) "
        "(expr_list:REG_DEAD (mem:DI (plus:SI (reg:SI 29 sp) (const_int 8))) (nil)))");
    b2.AddPatternOnly(
        "(parallel[ (set (reg/i:DI 2 v0) (plus:DI (reg:DI 4 a0) (reg:DI 2 v0))) "
        "(clobber (reg:SI 6 a2)) ] ) "
        "(expr_list:REG_DEAD (reg:DI 4 a0) (expr_list:REG_DEAD (reg:DI 2 v0) "
        "(expr_list:REG_UNUSED (reg:SI 6 a2) (nil))))");
    if (with_independent_filler) {
      b2.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 12 t4))) "
          "(expr_list:REG_DEAD (reg:SI 12 t4) (nil))");
    }
    b2.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b2.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 80))))");
    b2.AddPatternOnly("(set (reg:SI 23 s7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 84))))");
    b2.AddPatternOnly("(set (reg:SI 20 s4) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 72))))");
    b2.AddPatternOnly("(set (reg:SI 21 s5) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 76))))");
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();
    pre.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};

    hooks_.ApplyCompilationProfile(o2_mips1);
    ctx_.MaterializeFromCfg(pre);
    hooks_.RunScheduleInsns();
    RtlControlFlowGraph post = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
    post.sideband = pre.sideband;
    const RtlControlFlowGraph inv = InvertScheduleBlock(post, o2_mips1);
    ctx_.MaterializeFromCfg(inv);
    hooks_.RunScheduleInsns();
    const RtlControlFlowGraph replayed = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
    const bool ok = replayed.BlockCount() == post.BlockCount() &&
                    replayed.rpo_blocks[1].instructions == post.rpo_blocks[1].instructions;
    return std::make_tuple(post, inv, ok);
  };

  {
    const auto [post, inv, ok] = run_case(/*with_independent_filler=*/true);
    EXPECT_TRUE(ok) << inv.FormatSummary();
    ASSERT_LT(find_idx(post.rpo_blocks[1].instructions, "(not:DI (reg:DI 14 t6))"),
              find_idx(post.rpo_blocks[1].instructions, "(neg:DI (reg:DI 6 a2))"))
        << post.FormatSummary();
    const auto& b1 = inv.rpo_blocks[1].instructions;
    const int load_t0 = find_idx(b1, "(mem:SI (reg:SI 15 t7))");
    const int use_t0 = find_idx(b1, "(plus:SI (reg:SI 8 t0) (reg:SI 4 a0))");
    const int neg_s4 = find_idx(b1, "(neg:DI (reg:DI 6 a2))");
    const int not_s6 = find_idx(b1, "(not:DI (reg:DI 14 t6))");
    ASSERT_GE(load_t0, 0) << inv.FormatSummary();
    ASSERT_GE(use_t0, 0) << inv.FormatSummary();
    ASSERT_GE(neg_s4, 0) << inv.FormatSummary();
    ASSERT_GE(not_s6, 0) << inv.FormatSummary();
    EXPECT_LT(neg_s4, not_s6) << inv.FormatSummary();
    EXPECT_GT(use_t0, load_t0 + 1) << inv.FormatSummary();
  }
  {
    const auto [post, inv, ok] = run_case(/*with_independent_filler=*/false);
    EXPECT_TRUE(ok) << inv.FormatSummary();
    ASSERT_LT(find_idx(post.rpo_blocks[1].instructions, "(not:DI (reg:DI 14 t6))"),
              find_idx(post.rpo_blocks[1].instructions, "(neg:DI (reg:DI 6 a2))"))
        << post.FormatSummary();
    const auto& b1 = inv.rpo_blocks[1].instructions;
    const int load_t0 = find_idx(b1, "(mem:SI (reg:SI 15 t7))");
    const int use_t0 = find_idx(b1, "(plus:SI (reg:SI 8 t0) (reg:SI 4 a0))");
    const int neg_s4 = find_idx(b1, "(neg:DI (reg:DI 6 a2))");
    const int not_s6 = find_idx(b1, "(not:DI (reg:DI 14 t6))");
    ASSERT_GE(load_t0, 0) << inv.FormatSummary();
    ASSERT_GE(use_t0, 0) << inv.FormatSummary();
    ASSERT_GE(neg_s4, 0) << inv.FormatSummary();
    ASSERT_GE(not_s6, 0) << inv.FormatSummary();
    EXPECT_LT(neg_s4, not_s6) << inv.FormatSummary();
    EXPECT_EQ(use_t0, load_t0 + 1) << inv.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest,
       RestoreHoistedDyingUseSpanOrderRestoresMdGlobalSpilledSpanAndGuardsFreeReg) {
  // Mirrors `local-alloc.c:470-478` (`CLASS_LIKELY_SPILLED_P`),
  // `global.c:586-608, 951-988` (`allocno_compare` + `find_reg`), and
  // `reload1.c`: when two single-block `MD`-origin (`mult`/`mflo`) spans
  // overlap — `bs` allocated to `$t3 (11)` and later-defined `a` spilled to a
  // proven local stack slot `sp+44` — and `sched2` hoists `a`'s reload + dying
  // consumer ahead of `bs`'s dying consumer while every earlier allocatable
  // GPR `< $t3` is busy across `a`, `InvertScheduleBlock` sinks `a`'s reload
  // and consumer past `bs`'s consumer (positive) while preserving exact
  // `kSched2` replay. Contrast 1: leaving an earlier GPR `$t1 (9)` free across
  // `a` refuses the sink. Contrast 2: touching `sp+44` in another block
  // disqualifies it as a single-block local spill and refuses the sink.
  // Contrast 3: when an earlier GPR `$t0 (8)` (`< $t3`) is only occupied across
  // `a` by `a`'s own `mflo -> sw` spill ops, it could have held `a` before
  // reload and refuses the sink.
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-fno-schedule-insns", "-funsigned-char", "-Wa,-O2"},
  };
  auto find_idx = [](const std::vector<std::string>& insns, absl::string_view needle) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };
  auto run_case = [&](bool free_earlier_gpr, bool cross_block_slot_touch,
                      bool own_spill_uses_earlier_gpr) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.is_leaf_function = true;
    pre.sideband.frame_size_bytes = 96;
    pre.sideband.outgoing_args_size = 0;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.max_regno = 72;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30};
    pre.sideband.basic_block_live_at_start[0] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 29, 31};
    if (free_earlier_gpr) {
      pre.sideband.basic_block_live_at_start[0].erase(9);
      pre.sideband.basic_block_live_at_start[1].erase(9);
    }
    pre.sideband.basic_block_live_at_start[2] = {12, 14, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 4 a0))");
    if (cross_block_slot_touch) {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 5 a1))");
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    // Earlier `MD`-origin span `bs` (`$t3 = 11`).
    if (own_spill_uses_earlier_gpr) {
      // Kill live-in `$t0 (8)` before `a` so `$t0` is live at `body_start` (not
      // in `block_spill_regs`) yet free across `a` outside `a`'s own `mflo -> sw`.
      b1.AddPatternOnly(
          "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 4 a0) (reg:SI 8 t0))) "
          "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
          "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    } else {
      b1.AddPatternOnly(
          "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 4 a0) (reg:SI 10 t2))) "
          "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    }
    b1.AddPatternOnly("(set (reg:SI 11 t3) (reg:SI 65 lo))");
    // Later `MD`-origin spilled span `a` (`sp+44` via `$s0 = 16`, or `$t0 = 8` in Contrast 3).
    if (own_spill_uses_earlier_gpr) {
      b1.AddPatternOnly(
          "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 10 t2) (reg:SI 2 v0))) "
          "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
      b1.AddPatternOnly("(set (reg:SI 8 t0) (reg:SI 65 lo))");
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 8 t0))");
    } else {
      b1.AddPatternOnly(
          "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 8 t0) (reg:SI 2 v0))) "
          "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
      b1.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 65 lo))");
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 16 s0))");
    }
    // Deep chain on `$12` (`mult3 -> mflo $12 -> ALU ops reading $2..$10`)
    // BEFORE `$12 += $11`: `sched2` hoists `sw 44; lw $17, 44($sp); $14 += $17`
    // into `mult3`'s 10-cycle stall ahead of `$12 += $11` (inverting
    // `span(a) < span(bs)`) while `$2..$10` stay live across `a`'s span
    // (except `$9` in Contrast 1 and `$8` in Contrast 3).
    b1.AddPatternOnly(
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 3 v1) (reg:SI 5 a1))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    b1.AddPatternOnly("(set (reg:SI 12 t4) (reg:SI 65 lo))");
    b1.AddPatternOnly("(set (reg:SI 12 t4) (xor:SI (reg:SI 12 t4) (reg:SI 3 v1)))");
    b1.AddPatternOnly("(set (reg:SI 12 t4) (plus:SI (reg:SI 12 t4) (reg:SI 5 a1)))");
    b1.AddPatternOnly("(set (reg:SI 12 t4) (xor:SI (reg:SI 12 t4) (reg:SI 6 a2)))");
    b1.AddPatternOnly("(set (reg:SI 12 t4) (plus:SI (reg:SI 12 t4) (reg:SI 7 a3)))");
    if (!own_spill_uses_earlier_gpr) {
      b1.AddPatternOnly("(set (reg:SI 12 t4) (xor:SI (reg:SI 12 t4) (reg:SI 8 t0)))");
    }
    if (!free_earlier_gpr) {
      b1.AddPatternOnly("(set (reg:SI 12 t4) (plus:SI (reg:SI 12 t4) (reg:SI 9 t1)))");
    }
    b1.AddPatternOnly("(set (reg:SI 12 t4) (xor:SI (reg:SI 12 t4) (reg:SI 10 t2)))");
    b1.AddPatternOnly("(set (reg:SI 12 t4) (plus:SI (reg:SI 12 t4) (reg:SI 2 v0)))");
    b1.AddPatternOnly("(set (reg:SI 12 t4) (xor:SI (reg:SI 12 t4) (reg:SI 4 a0)))");
    b1.AddPatternOnly(
        "(set (reg:SI 12 t4) (plus:SI (reg:SI 12 t4) (reg:SI 11 t3))) "
        "(expr_list:REG_DEAD (reg:SI 11 t3) (nil))");
    b1.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    b1.AddPatternOnly(
        "(set (reg:SI 14 t6) (plus:SI (reg:SI 14 t6) (reg:SI 17 s1))) "
        "(expr_list:REG_DEAD (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (nil))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 12 t4) (reg:SI 14 t6)))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    b2.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();
    pre.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};

    hooks_.ApplyCompilationProfile(o2_mips1);
    ctx_.MaterializeFromCfg(pre);
    hooks_.RunScheduleInsns();
    RtlControlFlowGraph post = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
    post.sideband = pre.sideband;
    const RtlControlFlowGraph inv = InvertScheduleBlock(post, o2_mips1);
    ctx_.MaterializeFromCfg(inv);
    hooks_.RunScheduleInsns();
    const RtlControlFlowGraph replayed = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
    const bool ok = replayed.BlockCount() == post.BlockCount() &&
                    replayed.rpo_blocks[1].instructions == post.rpo_blocks[1].instructions;
    return std::make_tuple(post, inv, ok);
  };

  auto check_refused = [&](const RtlControlFlowGraph& post, const RtlControlFlowGraph& inv,
                           bool ok) {
    EXPECT_TRUE(ok) << inv.FormatSummary();
    const auto& pi = post.rpo_blocks[1].instructions;
    const int pi_a_use = find_idx(pi, "(plus:SI (reg:SI 14 t6) (reg:SI 17 s1))");
    const int pi_b_use = find_idx(pi, "(plus:SI (reg:SI 12 t4) (reg:SI 11 t3))");
    ASSERT_GE(pi_a_use, 0) << post.FormatSummary();
    ASSERT_GE(pi_b_use, 0) << post.FormatSummary();
    ASSERT_LT(pi_a_use, pi_b_use) << post.FormatSummary();
    const auto& ii = inv.rpo_blocks[1].instructions;
    const int inv_a_use = find_idx(ii, "(plus:SI (reg:SI 14 t6) (reg:SI 17 s1))");
    const int inv_b_use = find_idx(ii, "(plus:SI (reg:SI 12 t4) (reg:SI 11 t3))");
    ASSERT_GE(inv_a_use, 0) << inv.FormatSummary();
    ASSERT_GE(inv_b_use, 0) << inv.FormatSummary();
    EXPECT_LT(inv_a_use, inv_b_use) << inv.FormatSummary();
  };

  // Positive: all earlier GPRs `< $t3` busy & local slot -> sinks `sp+44` reload+use past `$t3`
  // use.
  {
    const auto [post, inv, ok] = run_case(
        /*free_earlier_gpr=*/false, /*cross_block_slot_touch=*/false,
        /*own_spill_uses_earlier_gpr=*/false);
    EXPECT_TRUE(ok) << inv.FormatSummary();
    const auto& pi = post.rpo_blocks[1].instructions;
    const int pi_a_use = find_idx(pi, "(plus:SI (reg:SI 14 t6) (reg:SI 17 s1))");
    const int pi_b_use = find_idx(pi, "(plus:SI (reg:SI 12 t4) (reg:SI 11 t3))");
    ASSERT_GE(pi_a_use, 0) << post.FormatSummary();
    ASSERT_GE(pi_b_use, 0) << post.FormatSummary();
    ASSERT_LT(pi_a_use, pi_b_use) << post.FormatSummary();
    const auto& ii = inv.rpo_blocks[1].instructions;
    const int inv_ld =
        find_idx(ii, "(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    const int inv_a_use = find_idx(ii, "(plus:SI (reg:SI 14 t6) (reg:SI 17 s1))");
    const int inv_b_use = find_idx(ii, "(plus:SI (reg:SI 12 t4) (reg:SI 11 t3))");
    ASSERT_GE(inv_ld, 0) << inv.FormatSummary();
    ASSERT_GE(inv_a_use, 0) << inv.FormatSummary();
    ASSERT_GE(inv_b_use, 0) << inv.FormatSummary();
    EXPECT_GT(inv_ld, inv_b_use) << inv.FormatSummary();
    EXPECT_GT(inv_a_use, inv_b_use) << inv.FormatSummary();
  }
  // Contrast 1: `$t1 (9)` free across `a` -> refuses to sink `a` past `bs`.
  {
    const auto [post, inv, ok] = run_case(
        /*free_earlier_gpr=*/true, /*cross_block_slot_touch=*/false,
        /*own_spill_uses_earlier_gpr=*/false);
    check_refused(post, inv, ok);
  }
  // Contrast 2: `sp+44` touched in `B0` -> cross-block slot disqualified, refuses sink.
  {
    const auto [post, inv, ok] = run_case(
        /*free_earlier_gpr=*/false, /*cross_block_slot_touch=*/true,
        /*own_spill_uses_earlier_gpr=*/false);
    check_refused(post, inv, ok);
  }
  // Contrast 3: `$t0 (8)` (`< $t3`) only occupied across `a` by `a`'s own `mflo -> sw` spill ops
  // -> refuses sink (`reload1.c` spill-reg false-busy guard).
  {
    const auto [post, inv, ok] = run_case(
        /*free_earlier_gpr=*/false, /*cross_block_slot_touch=*/false,
        /*own_spill_uses_earlier_gpr=*/true);
    check_refused(post, inv, ok);
  }
}

TEST_F(InvertScheduleBlockTest,
       RestoreRoundRobinTwoRegSpillOrderSinksMdBarrierAndRefillsLatencyGap) {
  // Mirrors `reload1.c:3716-3721, 3773-3778, 4757-4771, 4795-4835, 4860` +
  // `sched.c:2557-2609, 4803-4818`: when `sched2` hoists an `MD` pair
  // `(mult; mflo)` ahead of an `r_lo` (`$s0`) spill group followed by a
  // single-reg explicit `r_lo` input reload (`force_group == 0`),
  // `RestoreRoundRobinTwoRegSpillOrder` sinks `(mult; mflo)` between the two
  // `r_lo` groups AND `RefillSunkMdLatencyGap` refills hoisted independent
  // pure-register filler insns in restored order up to
  // `ResultReadyCost(mult, kSched1) - 1` (positive). Contrast 1: a 2-reg `DI`
  // `force_group` `g_lo2` (`reload1.c:4757-4771, 4795-4835, 4860`) keeps
  // `(mult; mflo)` ahead of `g_lo1`. Contrast 2: a filler reading `$t7` must
  // NOT sink past an intervening insn carrying `(REG_DEAD (reg:SI 15 t7))`
  // (while independent `s7 += 4` still refills). Contrast 3: when `mult`
  // consumes a spill reg `$s1` inside `g_hi`, B1.1 refuses to overlap `md_start`
  // into `g_hi` so `mult` is not torn from `lw $s1` or sunk past `g_lo1`.
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };
  auto find_idx = [](const std::vector<std::string>& insns, absl::string_view needle) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };
  auto run_case = [&](bool di_force_group_lo2, bool dead_t7_at_g1, bool mult_consumes_spill_reg) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.is_leaf_function = true;
    pre.sideband.frame_size_bytes = 96;
    pre.sideband.outgoing_args_size = 0;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.max_regno = 72;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30};
    pre.sideband.basic_block_live_at_start[0] = {3, 4, 6, 8, 9, 12, 14, 22, 23, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {3, 4, 6, 8, 9, 12, 14, 22, 23, 29, 31};
    pre.sideband.basic_block_live_at_start[2] = {12, 14, 22, 23, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 9 t1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 4 a0))");
    if (di_force_group_lo2) {
      b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:DI 8 t0))");
    } else {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 8 t0))");
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    if (mult_consumes_spill_reg) {
      // `g_hi` (`lw $s1, 28($sp)` + `mult $9, $s1 (REG_DEAD $s1)`) followed by
      // `mflo $8` ahead of `g_lo1` and `g_lo2`: `mflo $8` must NOT absorb
      // `mult $9, $s1` across `g_hi`.
      b1.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b1.AddPatternOnly(
          "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 9 t1) (reg:SI 17 s1))) "
          "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
          "(expr_list:REG_DEAD (reg:SI 17 s1) (nil))");
      b1.AddPatternOnly("(set (reg:SI 8 t0) (reg:SI 65 lo))");
    }
    // Two chained loads feeding `g_lo1` (`lw $15, ($a0); lw $3, ($15)`) whose
    // `-mips1` load-delay slots pull `s7 += 4` (slot 1, since `s6` waits on `$15`)
    // and `s6 = $15 + 4` (slot 2) ahead of `g_lo1`, while `mult`'s high `imul`
    // latency hoists `mult` ahead of `g_lo1`.
    b1.AddPatternOnly("(set (reg:SI 15 t7) (mem:SI (reg:SI 4 a0)))");
    b1.AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (reg:SI 15 t7)))");
    if (dead_t7_at_g1) {
      // `s6` reads `$t7` before `g_lo1` kills `$t7` with `REG_DEAD`; `$3 += $6`
      // keeps `clobber DI a2` anchored after `g_lo1`.
      b1.AddPatternOnly("(set (reg:SI 22 s6) (plus:SI (reg:SI 15 t7) (const_int 4)))");
      b1.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 6 a2)))");
      b1.AddPatternOnly(
          "(set (reg:SI 16 s0) (plus:SI (reg:SI 3 v1) (reg:SI 15 t7))) "
          "(expr_list:REG_DEAD (reg:SI 15 t7) (nil))");
    } else {
      // `g_lo1` (`$s0 = r_lo` output-reload group; reading `$a2` keeps the
      // `REG_LIBCALL` `DI` clobber of `$a2` anchored after `g_lo1`).
      b1.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 3 v1) (reg:SI 6 a2)))");
    }
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 16 s0))");
    if (!mult_consumes_spill_reg) {
      // `MD` barrier pair `(mult; mflo)` between `g_lo1` and `g_lo2`, followed by
      // pure-reg fillers filling `mult`'s `kSched1` latency gap.
      b1.AddPatternOnly(
          "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 9 t1) (reg:SI 8 t0))) "
          "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
      b1.AddPatternOnly("(set (reg:SI 8 t0) (reg:SI 65 lo))");
    }
    if (!dead_t7_at_g1) {
      b1.AddPatternOnly("(set (reg:SI 22 s6) (plus:SI (reg:SI 15 t7) (const_int 4)))");
    }
    b1.AddPatternOnly("(set (reg:SI 23 s7) (plus:SI (reg:SI 23 s7) (const_int 4)))");
    b1.AddPatternOnly("(clobber (reg:DI 6 a2)) (insn_list:REG_LIBCALL (nil))");
    // `g_lo2` (`$s0 = r_lo`): single-reg `SI` (`force_group == 0`) vs 2-reg `DI` (`force_group`).
    if (di_force_group_lo2) {
      b1.AddPatternOnly("(set (reg:DI 16 s0) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 40))))");
      b1.AddPatternOnly("(set (reg:SI 12 t4) (plus:SI (reg:SI 12 t4) (reg:SI 16 s0)))");
      b1.AddPatternOnly(
          "(set (reg:SI 12 t4) (plus:SI (reg:SI 12 t4) (reg:SI 17 s1))) "
          "(expr_list:REG_DEAD (reg:DI 16 s0) (nil))");
    } else {
      b1.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
      b1.AddPatternOnly(
          "(set (reg:SI 12 t4) (plus:SI (reg:SI 12 t4) (reg:SI 16 s0))) "
          "(expr_list:REG_DEAD (reg:SI 16 s0) (nil))");
    }
    b1.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 12 t4) (const_int 1)))");
    b1.AddPatternOnly("(set (reg:SI 6 a2) (xor:SI (reg:SI 12 t4) (const_int 3)))");
    b1.AddPatternOnly("(set (reg:SI 14 t6) (xor:SI (reg:SI 14 t6) (reg:SI 12 t4)))");
    b1.AddPatternOnly(
        "(set (reg:SI 14 t6) (plus:SI (reg:SI 14 t6) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b1.AddPatternOnly("(set (reg:SI 14 t6) (plus:SI (reg:SI 14 t6) (reg:SI 6 a2)))");
    b1.AddPatternOnly("(set (reg:SI 14 t6) (plus:SI (reg:SI 14 t6) (reg:SI 7 a3)))");
    if (!mult_consumes_spill_reg) {
      // Trailing `$s1` (`r_hi`) output-reload group so `spill_regs == {$s0, $s1}`
      // without introducing a load-delay slot that steals `s7 += 4`.
      b1.AddPatternOnly("(set (reg:SI 17 s1) (xor:SI (reg:SI 14 t6) (const_int 5)))");
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 17 s1))");
    }
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b2.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 12 t4) (reg:SI 14 t6)))");
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 17 s1)))");
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 16 s0)))");
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 22 s6)))");
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg/i:SI 2 v0) (reg:SI 23 s7)))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    b2.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();
    pre.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};

    hooks_.ApplyCompilationProfile(o2_mips1);
    ctx_.MaterializeFromCfg(pre);
    hooks_.RunScheduleInsns();
    RtlControlFlowGraph post = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
    post.sideband = pre.sideband;
    const RtlControlFlowGraph inv = InvertScheduleBlock(post, o2_mips1);
    ctx_.MaterializeFromCfg(inv);
    hooks_.RunScheduleInsns();
    const RtlControlFlowGraph replayed = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
    const bool ok = replayed.BlockCount() == post.BlockCount() &&
                    replayed.rpo_blocks[1].instructions == post.rpo_blocks[1].instructions;
    return std::make_tuple(post, inv, ok);
  };

  // Positive: single-reg `SI` `g_lo2` sinks `(mult; mflo)` past `g_lo1` and refills fillers.
  {
    const auto [post, inv, ok] = run_case(
        /*di_force_group_lo2=*/false, /*dead_t7_at_g1=*/false, /*mult_consumes_spill_reg=*/false);
    EXPECT_TRUE(ok) << inv.FormatSummary();
    const auto& pi = post.rpo_blocks[1].instructions;
    const int pi_mult = find_idx(pi, "(mult:SI (reg:SI 9 t1) (reg:SI 8 t0))");
    const int pi_g1_st =
        find_idx(pi, "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 16 s0))");
    const int pi_s6 = find_idx(pi, "(set (reg:SI 22 s6) (plus:SI");
    const int pi_s7 = find_idx(pi, "(set (reg:SI 23 s7) (plus:SI");
    ASSERT_GE(pi_mult, 0) << post.FormatSummary();
    ASSERT_GE(pi_g1_st, 0) << post.FormatSummary();
    ASSERT_GE(pi_s6, 0) << post.FormatSummary();
    ASSERT_GE(pi_s7, 0) << post.FormatSummary();
    ASSERT_LT(pi_mult, pi_g1_st) << post.FormatSummary();
    ASSERT_LT(pi_s6, pi_g1_st) << post.FormatSummary();
    ASSERT_LT(pi_s7, pi_g1_st) << post.FormatSummary();
    const auto& ii = inv.rpo_blocks[1].instructions;
    const int inv_g1_st =
        find_idx(ii, "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 16 s0))");
    const int inv_mult = find_idx(ii, "(mult:SI (reg:SI 9 t1) (reg:SI 8 t0))");
    const int inv_mflo = find_idx(ii, "(set (reg:SI 8 t0) (reg:SI 65 lo))");
    const int inv_g2_ld =
        find_idx(ii, "(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    const int inv_s7 = find_idx(ii, "(set (reg:SI 23 s7) (plus:SI");
    const int inv_s6 = find_idx(ii, "(set (reg:SI 22 s6) (plus:SI");
    ASSERT_GE(inv_g1_st, 0) << inv.FormatSummary();
    ASSERT_GE(inv_mult, 0) << inv.FormatSummary();
    ASSERT_GE(inv_mflo, 0) << inv.FormatSummary();
    ASSERT_GE(inv_g2_ld, 0) << inv.FormatSummary();
    ASSERT_GE(inv_s6, 0) << inv.FormatSummary();
    ASSERT_GE(inv_s7, 0) << inv.FormatSummary();
    EXPECT_GT(inv_mult, inv_g1_st) << inv.FormatSummary();
    EXPECT_EQ(inv_mflo, inv_mult + 1) << inv.FormatSummary();
    EXPECT_LT(inv_mflo, inv_g2_ld) << inv.FormatSummary();
    // Both hoisted pure-reg fillers refilled past `(mult; mflo)` in restored order (`s6` then
    // `s7`).
    EXPECT_GT(inv_s6, inv_mflo) << inv.FormatSummary();
    EXPECT_GT(inv_s7, inv_s6) << inv.FormatSummary();
  }
  // Contrast 1: 2-reg `DI` `force_group` `g_lo2` does NOT sink `(mult; mflo)` past `g_lo1`.
  {
    const auto [post, inv, ok] = run_case(
        /*di_force_group_lo2=*/true, /*dead_t7_at_g1=*/false, /*mult_consumes_spill_reg=*/false);
    EXPECT_TRUE(ok) << inv.FormatSummary();
    const auto& pi = post.rpo_blocks[1].instructions;
    const int pi_mult = find_idx(pi, "(mult:SI (reg:SI 9 t1) (reg:SI 8 t0))");
    const int pi_g1_st =
        find_idx(pi, "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 16 s0))");
    ASSERT_GE(pi_mult, 0) << post.FormatSummary();
    ASSERT_GE(pi_g1_st, 0) << post.FormatSummary();
    ASSERT_LT(pi_mult, pi_g1_st) << post.FormatSummary();
    const auto& ii = inv.rpo_blocks[1].instructions;
    const int inv_mult = find_idx(ii, "(mult:SI (reg:SI 9 t1) (reg:SI 8 t0))");
    const int inv_g1_st =
        find_idx(ii, "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 16 s0))");
    ASSERT_GE(inv_mult, 0) << inv.FormatSummary();
    ASSERT_GE(inv_g1_st, 0) << inv.FormatSummary();
    EXPECT_LT(inv_mult, inv_g1_st) << inv.FormatSummary();
  }
  // Contrast 2: `REG_DEAD $t7` on `g_lo1` prevents `RefillSunkMdLatencyGap` from sinking
  // `s6 = $t7 + 4` past `g_lo1` (while independent `s7 += 4` still refills past `(mult; mflo)`).
  {
    const auto [post, inv, ok] = run_case(
        /*di_force_group_lo2=*/false, /*dead_t7_at_g1=*/true, /*mult_consumes_spill_reg=*/false);
    EXPECT_TRUE(ok) << inv.FormatSummary();
    const auto& pi = post.rpo_blocks[1].instructions;
    const int pi_mult = find_idx(pi, "(mult:SI (reg:SI 9 t1) (reg:SI 8 t0))");
    const int pi_g1_st =
        find_idx(pi, "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 16 s0))");
    const int pi_s6 = find_idx(pi, "(set (reg:SI 22 s6) (plus:SI");
    const int pi_s7 = find_idx(pi, "(set (reg:SI 23 s7) (plus:SI");
    ASSERT_GE(pi_mult, 0) << post.FormatSummary();
    ASSERT_GE(pi_g1_st, 0) << post.FormatSummary();
    ASSERT_GE(pi_s6, 0) << post.FormatSummary();
    ASSERT_GE(pi_s7, 0) << post.FormatSummary();
    ASSERT_LT(pi_mult, pi_g1_st) << post.FormatSummary();
    ASSERT_LT(pi_s6, pi_g1_st) << post.FormatSummary();
    ASSERT_LT(pi_s7, pi_g1_st) << post.FormatSummary();
    const auto& ii = inv.rpo_blocks[1].instructions;
    const int inv_g1_st =
        find_idx(ii, "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 16 s0))");
    const int inv_mult = find_idx(ii, "(mult:SI (reg:SI 9 t1) (reg:SI 8 t0))");
    const int inv_mflo = find_idx(ii, "(set (reg:SI 8 t0) (reg:SI 65 lo))");
    const int inv_s6 = find_idx(ii, "(set (reg:SI 22 s6) (plus:SI");
    const int inv_s7 = find_idx(ii, "(set (reg:SI 23 s7) (plus:SI");
    ASSERT_GE(inv_g1_st, 0) << inv.FormatSummary();
    ASSERT_GE(inv_mult, 0) << inv.FormatSummary();
    ASSERT_GE(inv_mflo, 0) << inv.FormatSummary();
    ASSERT_GE(inv_s6, 0) << inv.FormatSummary();
    ASSERT_GE(inv_s7, 0) << inv.FormatSummary();
    EXPECT_GT(inv_mult, inv_g1_st) << inv.FormatSummary();
    EXPECT_GT(inv_s7, inv_mflo) << inv.FormatSummary();
    EXPECT_LT(inv_s6, inv_g1_st) << inv.FormatSummary();
  }
  // Contrast 3: `mult` consuming spill reg `$s1` inside `g_hi` must NOT be absorbed into
  // `mflo`'s `MD` barrier or torn past `g_lo1`.
  {
    const auto [post, inv, ok] = run_case(
        /*di_force_group_lo2=*/false, /*dead_t7_at_g1=*/false, /*mult_consumes_spill_reg=*/true);
    EXPECT_TRUE(ok) << inv.FormatSummary();
    const auto& pi = post.rpo_blocks[1].instructions;
    const int pi_mult = find_idx(pi, "(mult:SI (reg:SI 9 t1) (reg:SI 17 s1))");
    const int pi_g1_st =
        find_idx(pi, "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 16 s0))");
    ASSERT_GE(pi_mult, 0) << post.FormatSummary();
    ASSERT_GE(pi_g1_st, 0) << post.FormatSummary();
    ASSERT_LT(pi_mult, pi_g1_st) << post.FormatSummary();
    const auto& ii = inv.rpo_blocks[1].instructions;
    const int inv_lw_s1 =
        find_idx(ii, "(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    const int inv_mult = find_idx(ii, "(mult:SI (reg:SI 9 t1) (reg:SI 17 s1))");
    const int inv_mflo = find_idx(ii, "(set (reg:SI 8 t0) (reg:SI 65 lo))");
    const int inv_g1_st =
        find_idx(ii, "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 16 s0))");
    ASSERT_GE(inv_lw_s1, 0) << inv.FormatSummary();
    ASSERT_GE(inv_mult, 0) << inv.FormatSummary();
    ASSERT_GE(inv_mflo, 0) << inv.FormatSummary();
    ASSERT_GE(inv_g1_st, 0) << inv.FormatSummary();
    EXPECT_GT(inv_mult, inv_lw_s1) << inv.FormatSummary();
    EXPECT_LT(inv_mult, inv_g1_st) << inv.FormatSummary();
    EXPECT_GT(inv_mflo, inv_g1_st) << inv.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest,
       SpilledMdScratchClobberWrapsRoundRobinSpillOrderPositiveAndNegative) {
  // Mirrors `reload1.c:4084-4088` (`reload_reg_class_lower`),
  // `reload1.c:3716-3721, 3773-3778` (`compare_spill_regs`),
  // `config/mips/mips.h:1217-1238`, and `reload1.c:4757-4768, 4860`:
  // 1. Positive (`spilled_lo = true`): when `65 lo` is in `spill_regs[]` (proved
  //    by a note-less `(set dst (reg:SI 65 lo))` reload move in `B0`), a
  //    `divmodsi4` `PARALLEL` carrying `(clobber (reg:SI 65 lo))` advances
  //    `last_spill_reg` past `GR_REGS` BEFORE allocating its own output spill
  //    reg `$t0` (`r_lo`), so `[g0(t0), divmod(clobber lo)+t0_store, g2(t1)]`
  //    is a valid round-robin order and `InvertScheduleBlock` keeps `divmod`
  //    ahead of `g2(t1)`.
  // 2. Contrast 1 (`spilled_lo = false`): when `B0`'s `mflo` carries
  //    `(REG_DEAD 65 lo)`, `65 lo` is not in `spill_regs[]`, so consecutive
  //    `t0, t0, t1` triggers round-robin restoration and hoists `g2(t1)` ahead
  //    of `divmod`.
  // 3. Contrast 2 (`mul_sets_lo = true` with `spilled_hi = true`): a `PARALLEL`
  //    that itself sets `(reg:SI 65 lo)` while clobbering `(reg:SI 64 hi)` does
  //    NOT emit a duplicate wrap barrier at the `sched2`-hoisted `mult`, so
  //    consecutive `t0, mult, t0, t1` still restores `g2(t1)` ahead of `g1(t0)`.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"}};
  auto find_idx = [](const std::vector<std::string>& insns, absl::string_view needle) -> int {
    for (int i = 0; i < static_cast<int>(insns.size()); ++i) {
      if (insns[static_cast<size_t>(i)].find(needle) != std::string::npos) return i;
    }
    return -1;
  };

  auto run_divmod_case = [&](bool spilled_lo) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.frame_size_bytes = 96;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.max_regno = 72;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 16, 17, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {4, 5, 6, 7, 16, 17, 29, 31};
    pre.sideband.basic_block_live_at_start[2] = {16, 17, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 6 a2))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 5 a1))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    b0.AddPatternOnly(spilled_lo ? "(set (reg:SI 12 t4) (reg:SI 65 lo))"
                                 : "(set (reg:SI 12 t4) (reg:SI 65 lo)) "
                                   "(expr_list:REG_DEAD (reg:SI 65 lo) (nil))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 12 t4)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    // `g0` (`r_lo = 8 t0` input spill reload from big-endian slot `[sp+28]`).
    b1.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b1.AddPatternOnly(
        "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    // `g1`: input spill reload of `r_lo = 8 t0` consumed by `divmodsi4` clobbering `65 lo`.
    b1.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b1.AddPatternOnly(
        "(parallel[ (set (reg:SI 12 t4) (div:SI (reg:SI 8 t0) (reg:SI 7 a3))) "
        "(set (reg:SI 13 t5) (mod:SI (reg:SI 8 t0) (reg:SI 7 a3))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    // `g2`: independent `r_hi = 9 t1` input spill reload from `[sp+44]`.
    b1.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    b1.AddPatternOnly(
        "(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (reg:SI 9 t1))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    b1.AddPatternOnly("(set (reg:SI 16 s0) (xor:SI (reg:SI 16 s0) (reg:SI 12 t4)))");
    b1.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 13 t5)))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1)))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    b2.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();
    pre.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};

    hooks_.ApplyCompilationProfile(o2_prof);
    ctx_.MaterializeFromCfg(pre);
    hooks_.RunScheduleInsns();
    RtlControlFlowGraph post = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
    post.sideband = pre.sideband;
    const RtlControlFlowGraph inv = InvertScheduleBlock(post, o2_prof);
    ctx_.MaterializeFromCfg(inv);
    hooks_.RunScheduleInsns();
    const RtlControlFlowGraph replayed = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
    const bool ok = replayed.BlockCount() == post.BlockCount() &&
                    replayed.rpo_blocks[1].instructions == post.rpo_blocks[1].instructions;
    return std::make_tuple(post, inv, ok);
  };

  // Positive: spilled `65 lo` suppresses false rotation of `g2(t1)` ahead of `divmod`.
  {
    const auto [post, inv, ok] = run_divmod_case(/*spilled_lo=*/true);
    EXPECT_TRUE(ok) << inv.FormatSummary();
    const auto& ii = inv.rpo_blocks[1].instructions;
    const int inv_div = find_idx(ii, "(div:SI (reg:SI 8 t0) (reg:SI 7 a3))");
    const int inv_t1_ld =
        find_idx(ii, "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    ASSERT_GE(inv_div, 0) << inv.FormatSummary();
    ASSERT_GE(inv_t1_ld, 0) << inv.FormatSummary();
    EXPECT_LT(inv_div, inv_t1_ld) << inv.FormatSummary();
  }
  // Contrast 1: without spilled `65 lo`, round-robin restores `g2(t1)` ahead of `divmod`.
  {
    const auto [post, inv, ok] = run_divmod_case(/*spilled_lo=*/false);
    EXPECT_TRUE(ok) << inv.FormatSummary();
    const auto& ii = inv.rpo_blocks[1].instructions;
    const int inv_div = find_idx(ii, "(div:SI (reg:SI 8 t0) (reg:SI 7 a3))");
    const int inv_t1_ld =
        find_idx(ii, "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    ASSERT_GE(inv_div, 0) << inv.FormatSummary();
    ASSERT_GE(inv_t1_ld, 0) << inv.FormatSummary();
    EXPECT_LT(inv_t1_ld, inv_div) << inv.FormatSummary();
  }

  // Contrast 2: `mulsi3_internal` setting `65 lo` with `(clobber (reg:SI 64 hi))`
  // when `64 hi` is spilled does NOT emit a duplicate wrap barrier at the hoisted
  // `mult` separated from its `mflo`, so `[g0(t0), mult, g1(t0), g2(t1), mflo]`
  // still restores `g2(t1)` ahead of `g1(t0)`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.frame_size_bytes = 96;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.max_regno = 72;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 16, 17, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {4, 5, 6, 7, 16, 17, 29, 31};
    pre.sideband.basic_block_live_at_start[2] = {16, 17, 29, 31};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 17 s1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 6 a2))");
    // Prove `64 hi` is spilled via note-less `mfhi`.
    b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 64 hi) (mod:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] )");
    b0.AddPatternOnly("(set (reg:SI 12 t4) (reg:SI 64 hi))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 12 t4)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    // True pre-`sched2` order: `g0(t0)`, `g2(t1)`, `g1(t0)` (feeding high-latency chain),
    // and `mult; mflo` (which `sched2` hoists `mult` early while leaving `mflo` late).
    b1.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b1.AddPatternOnly(
        "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b1.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    b1.AddPatternOnly(
        "(set (reg:SI 17 s1) (plus:SI (reg:SI 17 s1) (reg:SI 9 t1))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    b1.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b1.AddPatternOnly(
        "(set (reg:SI 14 t6) (plus:SI (reg:SI 16 s0) (reg:SI 8 t0))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b1.AddPatternOnly("(set (reg:SI 15 t7) (xor:SI (reg:SI 14 t6) (const_int 3)))");
    b1.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 15 t7) (const_int 7)))");
    b1.AddPatternOnly(
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 6 a2) (reg:SI 7 a3))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    b1.AddPatternOnly(
        "(set (reg:SI 13 t5) (reg:SI 65 lo)) (expr_list:REG_DEAD (reg:SI 65 lo) (nil))");
    b1.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 13 t5)))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b2;
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 17 s1)))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 56))))");
    b2.AddPatternOnly("(set (reg:SI 17 s1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();
    pre.rpo_blocks = {std::move(b0), std::move(b1), std::move(b2)};

    hooks_.ApplyCompilationProfile(o2_prof);
    ctx_.MaterializeFromCfg(pre);
    hooks_.RunScheduleInsns();
    RtlControlFlowGraph post = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
    post.sideband = pre.sideband;
    const RtlControlFlowGraph inv = InvertScheduleBlock(post, o2_prof);
    ctx_.MaterializeFromCfg(inv);
    hooks_.RunScheduleInsns();
    const RtlControlFlowGraph replayed = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
    EXPECT_EQ(replayed.rpo_blocks[1].instructions, post.rpo_blocks[1].instructions);
    const auto& ii = inv.rpo_blocks[1].instructions;
    const int inv_t0_36 =
        find_idx(ii, "(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    const int inv_t1_44 =
        find_idx(ii, "(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    ASSERT_GE(inv_t0_36, 0) << inv.FormatSummary();
    ASSERT_GE(inv_t1_44, 0) << inv.FormatSummary();
    EXPECT_LT(inv_t1_44, inv_t0_36) << inv.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest,
       RestoreNestedUnpairedRegLibcallRetvalsAndRetvalAlignLibcallBoundaryGuard) {
  const CompilationProfile mips1_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  auto find_idx = [](const std::vector<std::string>& insns, absl::string_view needle) {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  auto build_cfg = [](bool nest_inner_inside_outer) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_size_bytes = 0;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    auto add_inner_unpaired = [&]() {
      b0.AddPatternOnly("(clobber (reg:DI 8 t0)) (insn_list:REG_LIBCALL (nil))");
      b0.AddPatternOnly(
          "(set (subreg:SI (reg:DI 8 t0) 1) (reg:SI 4 a0)) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
      b0.AddPatternOnly("(set (subreg:SI (reg:DI 8 t0) 0) (const_int 0))");
    };
    if (!nest_inner_inside_outer) {
      add_inner_unpaired();
    }
    // Outer paired `DImode` `REG_LIBCALL .. REG_RETVAL` on `$s0/$s1` (`16/17`).
    b0.AddPatternOnly("(clobber (reg:DI 16 s0)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 16 s0) 1) (xor:SI (reg:SI 5 a1) (const_int 1)))");
    if (nest_inner_inside_outer) {
      add_inner_unpaired();
    }
    b0.AddPatternOnly("(set (subreg:SI (reg:DI 16 s0) 0) (xor:SI (reg:SI 6 a2) (const_int 2)))");
    b0.AddPatternOnly("(set (reg:DI 16 s0) (reg:DI 16 s0)) (insn_list:REG_RETVAL (nil))");
    b0.AddPatternOnly("(set (reg:SI 12 t4) (plus:SI (reg:SI 7 a3) (const_int 5)))");
    b0.AddPatternOnly(
        "(set (reg:SI 10 t2) (plus:SI (subreg:SI (reg:DI 8 t0) 1) (subreg:SI (reg:DI 16 s0) 1))) "
        "(expr_list:REG_DEAD (reg:DI 8 t0) (expr_list:REG_DEAD (reg:DI 16 s0) (nil)))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 10 t2) (reg:SI 12 t4))) "
        "(expr_list:REG_DEAD (reg:SI 10 t2) (expr_list:REG_DEAD (reg:SI 12 t4) (nil)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  // Positive 1: an unpaired inner `(clobber (reg:DI 8 t0)) (REG_LIBCALL)`
  // nested strictly inside paired `(clobber (reg:DI 16 s0)) (REG_LIBCALL) ..
  // (set (reg:DI 16 s0) (reg:DI 16 s0)) (REG_RETVAL)` restores its deleted
  // `(set (reg:DI 8 t0) (reg:DI 8 t0)) (REG_RETVAL)` strictly BEFORE the outer
  // `REG_RETVAL` to preserve LIFO pairing, and no `stage3_retval_align_b0`
  // alternative slides it past the outer `REG_RETVAL`.
  {
    const RtlControlFlowGraph nested = build_cfg(/*nest_inner_inside_outer=*/true);
    std::vector<ChoicePoint> choices;
    const RtlControlFlowGraph out =
        InvertThreadPrologueAndEpilogueInsnsWithChoices(nested, mips1_o2, {}, &choices);
    const auto& insns = out.rpo_blocks[0].instructions;
    const int inner_lc = find_idx(insns, "(clobber (reg:DI 8 t0))");
    const int inner_rv = find_idx(insns, "(set (reg:DI 8 t0) (reg:DI 8 t0))");
    const int outer_rv = find_idx(insns, "(set (reg:DI 16 s0) (reg:DI 16 s0))");
    ASSERT_GE(inner_lc, 0) << out.FormatSummary();
    ASSERT_GE(inner_rv, 0) << out.FormatSummary();
    ASSERT_GE(outer_rv, 0) << out.FormatSummary();
    EXPECT_LT(inner_lc, inner_rv) << out.FormatSummary();
    EXPECT_LT(inner_rv, outer_rv) << out.FormatSummary();

    for (const ChoicePoint& cp : choices) {
      if (cp.debug_label.find("stage3_retval_align") == std::string::npos) continue;
      for (size_t alt = 1; alt < cp.num_alternatives; ++alt) {
        StageAssignments asgn;
        asgn[cp.choice_id] = alt;
        const RtlControlFlowGraph alt_out =
            InvertThreadPrologueAndEpilogueInsnsWithChoices(nested, mips1_o2, asgn, nullptr);
        const auto& ainsns = alt_out.rpo_blocks[0].instructions;
        const int a_inner_rv = find_idx(ainsns, "(set (reg:DI 8 t0) (reg:DI 8 t0))");
        const int a_outer_rv = find_idx(ainsns, "(set (reg:DI 16 s0) (reg:DI 16 s0))");
        ASSERT_GE(a_inner_rv, 0) << alt_out.FormatSummary();
        ASSERT_GE(a_outer_rv, 0) << alt_out.FormatSummary();
        EXPECT_LT(a_inner_rv, a_outer_rv) << alt_out.FormatSummary();
      }
    }
  }

  // Negative: when the exact same unpaired `(clobber (reg:DI 8 t0))` sits
  // outside the outer paired `REG_LIBCALL .. REG_RETVAL`, `alt = 0` must NOT
  // spuriously insert `(set (reg:DI 8 t0) (reg:DI 8 t0))`.
  {
    const RtlControlFlowGraph top_level = build_cfg(/*nest_inner_inside_outer=*/false);
    const RtlControlFlowGraph out =
        InvertThreadPrologueAndEpilogueInsnsWithChoices(top_level, mips1_o2, {}, nullptr);
    EXPECT_EQ(find_idx(out.rpo_blocks[0].instructions, "(set (reg:DI 8 t0) (reg:DI 8 t0))"), -1)
        << out.FormatSummary();
  }

  // Guided Stage 3 alignment libcall-boundary guard: requesting forward slide
  // of a synthetic `REG_RETVAL` across a plain ALU insn succeeds, whereas
  // requesting slide across an insn carrying `REG_RETVAL` (or `REG_LIBCALL`)
  // stops strictly before that boundary.
  auto run_guided = [&](bool crossed_has_libcall_note) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.is_leaf_function = true;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(clobber (reg:DI 8 t0)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (reg:SI 4 a0))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (const_int 0))");
    b0.AddPatternOnly("(set (reg:DI 8 t0) (reg:DI 8 t0)) (insn_list:REG_RETVAL (nil))");
    b0.AddPatternOnly(crossed_has_libcall_note
                          ? "(set (reg:DI 16 s0) (reg:DI 16 s0)) (insn_list:REG_RETVAL (nil))"
                          : "(set (reg:SI 12 t4) (plus:SI (reg:SI 5 a1) (const_int 1)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 9 t1) (reg:SI 12 t4)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};

    const size_t synth_tok = MakeStage3SynthRetvalToken(/*dh=*/8, /*occurrence=*/0);
    std::vector<std::vector<std::optional<size_t>>> prov = {{
        size_t{0},
        size_t{1},
        size_t{2},
        synth_tok,
        size_t{3},
        size_t{4},
        size_t{5},
    }};
    StageGuidance guidance;
    guidance.preferred_input_insn_order[0] = {0, 1, 2, 3, synth_tok, 4, 5};
    ApplyGuidedStage3SynthRetvalAlignment(&cfg, prov, mips1_o2, {}, guidance);
    return find_idx(cfg.rpo_blocks[0].instructions, "(set (reg:DI 8 t0) (reg:DI 8 t0))");
  };
  EXPECT_EQ(run_guided(/*crossed_has_libcall_note=*/false), 4);
  EXPECT_EQ(run_guided(/*crossed_has_libcall_note=*/true), 3);
}

TEST_F(InvertScheduleBlockTest, ReunitesSplitMdOutputMoveAndAttachedSpillStoreWithMultProducer) {
  // Mirrors `reload1.c:emit_reload_insns` + MIPS1 12-cycle `mult -> mflo`
  // latency shadow: GCC `schedule_insns` interleaves an independent pointer
  // increment (`s6 += 4`) between `mult` (`lo`) and its
  // `(mflo s0; sw s0, 52(sp))` output-reload spill cluster.
  // `InvertScheduleBlock` must reunite `(mult; mflo s0; sw s0, 52(sp))`
  // contiguously ahead of `s6 += 4` and replay identically under GCC
  // `schedule_insns`.
  const CompilationProfile mips1_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  auto make_pre_cfg = [](bool attach_spill_store) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 96;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.max_regno = 72;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30};
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.basic_block_live_at_start = {
        {0, {4, 5, 6, 16, 22, 29, 31}},
        {1, {4, 5, 22, 29, 31}},
        {2, {16, 22, 29, 31}},
    };
    cfg.rpo_blocks.resize(3);

    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -96)))");
    const std::vector<std::pair<int, std::string>> saved_gprs = {
        {16, "s0"}, {17, "s1"}, {18, "s2"}, {19, "s3"},  {20, "s4"},
        {21, "s5"}, {22, "s6"}, {23, "s7"}, {30, "$fp"},
    };
    for (size_t k = 0; k < saved_gprs.size(); ++k) {
      const int off = 56 + static_cast<int>(k) * 4;
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int " + std::to_string(off) +
                        "))) (reg:SI " + std::to_string(saved_gprs[k].first) + " " +
                        saved_gprs[k].second + "))");
    }
    b0.AddPatternOnly("(set (reg:SI 22 s6) (reg:SI 6 a2))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly(
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED (reg:SI 66 accum) (nil)))");
    b1.AddPatternOnly("(set (reg:SI 16 s0) (reg:SI 65 lo))");
    if (attach_spill_store) {
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 16 s0))");
    }
    b1.AddPatternOnly("(set (reg:SI 22 s6) (plus:SI (reg:SI 22 s6) (const_int 4)))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    if (attach_spill_store) {
      b2.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))))");
    }
    b2.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 22 s6))) "
        "(expr_list:REG_DEAD (reg:SI 16 s0) (expr_list:REG_DEAD (reg:SI 22 s6) (nil)))");
    for (size_t k = 0; k < saved_gprs.size(); ++k) {
      const int off = 56 + static_cast<int>(k) * 4;
      b2.AddPatternOnly("(set (reg:SI " + std::to_string(saved_gprs[k].first) + " " +
                        saved_gprs[k].second + ") (mem:SI (plus:SI (reg:SI 29 sp) (const_int " +
                        std::to_string(off) + "))))");
    }
    b2.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 96)))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();
    return cfg;
  };

  auto find_idx = [](const std::vector<std::string>& insns, std::string_view needle) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  auto run_sched2 = [&](const RtlControlFlowGraph& in_cfg) {
    hooks_.ApplyCompilationProfile(mips1_o2);
    ctx_.MaterializeFromCfg(in_cfg);
    hooks_.RunScheduleInsns();
    RtlControlFlowGraph post = ctx_.DematerializeToCfg(nullptr, RtlPassKind::kSched2);
    post.sideband = in_cfg.sideband;
    return post;
  };

  // Positive: GCC `sched2` splits `mult` from `(mflo s0; sw s0, 52(sp))` by
  // hoisting `s6 += 4` into the 12-cycle `mult -> mflo` shadow;
  // `InvertScheduleBlock` reunites `(mult; mflo s0; sw s0, 52(sp))` ahead of
  // `s6 += 4` and replays bit-for-bit under GCC `schedule_insns`.
  {
    const RtlControlFlowGraph pre = make_pre_cfg(/*attach_spill_store=*/true);
    const RtlControlFlowGraph post = run_sched2(pre);
    const auto& post_insns = post.rpo_blocks[1].instructions;
    ASSERT_LT(find_idx(post_insns, "(mult:SI"),
              find_idx(post_insns, "(set (reg:SI 22 s6) (plus:SI"))
        << post.FormatSummary();
    ASSERT_LT(find_idx(post_insns, "(set (reg:SI 22 s6) (plus:SI"),
              find_idx(post_insns, "(set (reg:SI 16 s0) (reg:SI 65 lo))"))
        << post.FormatSummary();

    const RtlControlFlowGraph out = InvertScheduleBlock(post, mips1_o2);
    ASSERT_EQ(out.rpo_blocks.size(), 3u);
    const auto& insns = out.rpo_blocks[1].instructions;
    const int p_mult = find_idx(insns, "(mult:SI");
    const int p_mflo = find_idx(insns, "(set (reg:SI 16 s0) (reg:SI 65 lo))");
    const int p_spill =
        find_idx(insns, "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 16 s0))");
    const int p_inc = find_idx(insns, "(set (reg:SI 22 s6) (plus:SI");
    ASSERT_GE(p_mult, 0);
    EXPECT_EQ(p_mflo, p_mult + 1) << out.FormatSummary();
    EXPECT_EQ(p_spill, p_mflo + 1) << out.FormatSummary();
    EXPECT_GT(p_inc, p_spill) << out.FormatSummary();

    const RtlControlFlowGraph replayed = run_sched2(out);
    EXPECT_EQ(replayed.rpo_blocks[1].instructions, post_insns);
  }

  // Negative contrast: without an attached spill store (`mflo` only), exact
  // `schedule_insns` replay is still preserved cleanly.
  {
    const RtlControlFlowGraph pre = make_pre_cfg(/*attach_spill_store=*/false);
    const RtlControlFlowGraph post = run_sched2(pre);
    const RtlControlFlowGraph out = InvertScheduleBlock(post, mips1_o2);
    ASSERT_EQ(out.rpo_blocks.size(), 3u);
    const RtlControlFlowGraph replayed = run_sched2(out);
    EXPECT_EQ(replayed.rpo_blocks[1].instructions, post.rpo_blocks[1].instructions);
  }
}

TEST_F(InvertScheduleBlockTest, Stage3RetvalAlignSkipsPostLibcallReturnSelfMoveWithRegDead) {
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  auto build_cfg = [&](bool attach_reg_dead) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"__divdi3\"))) "
        "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly(attach_reg_dead
                          ? "(set (reg:DI 2 v0) (reg:DI 2 v0)) "
                            "(expr_list:REG_DEAD (reg:DI 2 v0) (insn_list:REG_RETVAL (nil)))"
                          : "(set (reg:DI 2 v0) (reg:DI 2 v0)) (insn_list:REG_RETVAL (nil))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  auto has_retval_align_choice = [](const std::vector<ChoicePoint>& choices) {
    for (const ChoicePoint& cp : choices) {
      if (cp.debug_label.find("stage3_retval_align") != std::string::npos) return true;
    }
    return false;
  };

  // Positive: a post-libcall return self-move carrying BOTH `REG_DEAD` and
  // `REG_RETVAL` must NOT be misclassified as a synthetic `no_conflict`
  // `REG_RETVAL` self-move (no `stage3_retval_align` choice emitted).
  {
    std::vector<ChoicePoint> choices;
    const RtlControlFlowGraph out = InvertThreadPrologueAndEpilogueInsnsWithChoices(
        build_cfg(/*attach_reg_dead=*/true), mips1_o2, {}, &choices);
    EXPECT_FALSE(has_retval_align_choice(choices)) << out.FormatSummary();
  }

  // Negative contrast: a `no_conflict`-style `(set (reg:DI 2 v0) (reg:DI 2 v0))`
  // carrying `REG_RETVAL` WITHOUT `REG_DEAD` remains eligible for Stage 3
  // `stage3_retval_align` placement choices.
  {
    std::vector<ChoicePoint> choices;
    const RtlControlFlowGraph out = InvertThreadPrologueAndEpilogueInsnsWithChoices(
        build_cfg(/*attach_reg_dead=*/false), mips1_o2, {}, &choices);
    EXPECT_TRUE(has_retval_align_choice(choices)) << out.FormatSummary();
  }

  // Provenance parity (`BuildStage3OutputInsnProvenance`): a synthetic `DImode`
  // self-move carrying BOTH `REG_DEAD` and `REG_RETVAL` must NOT receive a
  // `Stage3SynthRetvalToken`, whereas a synthetic `no_conflict` `REG_RETVAL`
  // self-move without `REG_DEAD` DOES receive `MakeStage3SynthRetvalToken(2, 0)`.
  auto build_prov_out_cfg = [](bool attach_reg_dead) {
    RtlControlFlowGraph out_cfg;
    out_cfg.pass = RtlPassKind::kGreg;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"__divdi3\"))) "
        "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly(attach_reg_dead
                          ? "(set (reg:DI 2 v0) (reg:DI 2 v0)) "
                            "(expr_list:REG_DEAD (reg:DI 2 v0) (insn_list:REG_RETVAL (nil)))"
                          : "(set (reg:DI 2 v0) (reg:DI 2 v0)) (insn_list:REG_RETVAL (nil))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    b0.rtl_insns[1].is_synthetic_rtl_expansion = true;
    out_cfg.rpo_blocks = {std::move(b0)};
    return out_cfg;
  };
  RtlControlFlowGraph in_cfg;
  in_cfg.pass = RtlPassKind::kSched2;
  {
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"__divdi3\"))) "
        "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    in_cfg.rpo_blocks = {std::move(b0)};
  }
  {
    const auto prov_with_dead =
        BuildStage3OutputInsnProvenance(in_cfg, build_prov_out_cfg(/*attach_reg_dead=*/true));
    ASSERT_EQ(prov_with_dead.size(), 1u);
    ASSERT_EQ(prov_with_dead[0].size(), 3u);
    EXPECT_FALSE(prov_with_dead[0][1].has_value());
  }
  {
    const auto prov_no_dead =
        BuildStage3OutputInsnProvenance(in_cfg, build_prov_out_cfg(/*attach_reg_dead=*/false));
    ASSERT_EQ(prov_no_dead.size(), 1u);
    ASSERT_EQ(prov_no_dead[0].size(), 3u);
    ASSERT_TRUE(prov_no_dead[0][1].has_value());
    EXPECT_EQ(*prov_no_dead[0][1], MakeStage3SynthRetvalToken(/*dh=*/2, /*occurrence=*/0));
  }
}

TEST_F(InvertScheduleBlockTest, PerBlockMemoCacheColdVsWarmAndCrossBlockInvalidation) {
  const CompilationProfile mips1_o2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};

  // Build a 2-block `kSched2` CFG where block 0 has multiple independent ALU
  // instructions (exercising `Unschedule`, `Contig`, and `Enum` per-block memo
  // tables) and block 1 can be mutated independently or with changed live-in.
  auto build_cfg = [](bool mutate_b1_body, bool b1_reads_t1) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.max_regno = 68;

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 2)))");
    b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 6 a2) (const_int 3)))");
    b0.AddPatternOnly(
        "(set (reg:SI 11 t3) (xor:SI (reg:SI 8 t0) (reg:SI 10 t2))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 10 t2) (nil)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.AddPatternOnly("(code_label 1)");
    if (b1_reads_t1) {
      b1.AddPatternOnly(
          "(set (reg:SI 12 t4) (plus:SI (reg:SI 11 t3) (reg:SI 9 t1))) "
          "(expr_list:REG_DEAD (reg:SI 11 t3) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))");
    } else {
      b1.AddPatternOnly(
          "(set (reg:SI 12 t4) (plus:SI (reg:SI 11 t3) (const_int 7))) "
          "(expr_list:REG_DEAD (reg:SI 11 t3) (nil))");
    }
    if (mutate_b1_body) {
      b1.AddPatternOnly("(set (reg:SI 13 t5) (plus:SI (reg:SI 7 a3) (const_int 9)))");
      b1.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (xor:SI (reg:SI 12 t4) (reg:SI 13 t5))) "
          "(expr_list:REG_DEAD (reg:SI 12 t4) (expr_list:REG_DEAD (reg:SI 13 t5) (nil)))");
    } else {
      b1.AddPatternOnly("(set (reg:SI 13 t5) (plus:SI (reg:SI 7 a3) (const_int 5)))");
      b1.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 12 t4) (reg:SI 13 t5))) "
          "(expr_list:REG_DEAD (reg:SI 12 t4) (expr_list:REG_DEAD (reg:SI 13 t5) (nil)))");
    }
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return cfg;
  };

  auto check_choices_eq = [](const std::vector<ChoicePoint>& a, const std::vector<ChoicePoint>& b) {
    ASSERT_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); ++i) {
      EXPECT_EQ(a[i].choice_id, b[i].choice_id) << "i=" << i;
      EXPECT_EQ(a[i].num_alternatives, b[i].num_alternatives) << "i=" << i;
      EXPECT_EQ(a[i].debug_label, b[i].debug_label) << "i=" << i;
    }
  };

  // Positive: warm per-block memo hits on unchanged block 0 (when only block 1's
  // internal op changes) produce bit-identical output and ChoicePoints to cold.
  const RtlControlFlowGraph cfg_a = build_cfg(/*mutate_b1_body=*/false, /*b1_reads_t1=*/false);
  const RtlControlFlowGraph cfg_b = build_cfg(/*mutate_b1_body=*/true, /*b1_reads_t1=*/false);

  ClearStage3PerBlockMemoCaches();
  std::vector<ChoicePoint> choices_a;
  (void)InvertThreadPrologueAndEpilogueInsnsWithChoices(cfg_a, mips1_o2, {}, &choices_a);

  // Now run `cfg_b` warm (block 0 hits per-block caches, block 1 misses).
  std::vector<ChoicePoint> choices_b_warm;
  const RtlControlFlowGraph out_b_warm =
      InvertThreadPrologueAndEpilogueInsnsWithChoices(cfg_b, mips1_o2, {}, &choices_b_warm);

  // Clear caches and run `cfg_b` cold.
  ClearStage3PerBlockMemoCaches();
  std::vector<ChoicePoint> choices_b_cold;
  const RtlControlFlowGraph out_b_cold =
      InvertThreadPrologueAndEpilogueInsnsWithChoices(cfg_b, mips1_o2, {}, &choices_b_cold);

  ASSERT_EQ(out_b_warm.rpo_blocks.size(), out_b_cold.rpo_blocks.size());
  for (size_t bi = 0; bi < out_b_cold.rpo_blocks.size(); ++bi) {
    EXPECT_EQ(out_b_warm.rpo_blocks[bi].instructions, out_b_cold.rpo_blocks[bi].instructions)
        << "block " << bi;
  }
  check_choices_eq(choices_b_warm, choices_b_cold);

  // Negative: when block 1 changes `basic_block_live_at_start[1]` and
  // `other_blocks.touched_mask[1]` (reading `$9 t1` live-out from block 0),
  // block 0's per-block cache MUST invalidate and match a fresh cold run.
  const RtlControlFlowGraph cfg_c = build_cfg(/*mutate_b1_body=*/false, /*b1_reads_t1=*/true);
  std::vector<ChoicePoint> choices_c_warm;
  const RtlControlFlowGraph out_c_warm =
      InvertThreadPrologueAndEpilogueInsnsWithChoices(cfg_c, mips1_o2, {}, &choices_c_warm);

  ClearStage3PerBlockMemoCaches();
  std::vector<ChoicePoint> choices_c_cold;
  const RtlControlFlowGraph out_c_cold =
      InvertThreadPrologueAndEpilogueInsnsWithChoices(cfg_c, mips1_o2, {}, &choices_c_cold);

  ASSERT_EQ(out_c_warm.rpo_blocks.size(), out_c_cold.rpo_blocks.size());
  for (size_t bi = 0; bi < out_c_cold.rpo_blocks.size(); ++bi) {
    EXPECT_EQ(out_c_warm.rpo_blocks[bi].instructions, out_c_cold.rpo_blocks[bi].instructions)
        << "block " << bi;
  }
  check_choices_eq(choices_c_warm, choices_c_cold);
}

TEST_F(InvertScheduleBlockTest, MemoizedPreimagesInvalidateFrameBoundsOnReorderedCallStackBlock) {
  // Regression for Bug F3-5b-3 (`ApplyStage3Sched2WithMemoizedPreimages`):
  // when a guided or non-zero-choice Stage 3 run reorders a block containing
  // both a `CALL_INSN` and non-prologue stack accesses, `can_reuse_frame_and_bounds`
  // must be invalidated so `RunVerifiedRoundRobinPostPass` recomputes
  // `frame_slots` and `stack_bounds` instead of reusing stale base-order caches.
  // - Positive (`-O2 -mips2`): warm memoized non-zero `stage3_sched2_preimage`
  //   run produces bit-identical instructions and ChoicePoints to a fresh cold
  //   run and passes live GCC `VerifySubfunctionBoundaryRightInverse`.
  // - Negative (`-fno-schedule-insns`): emits no `stage3_sched2_preimage` choice
  //   and matches a fresh cold run.
  RoundTripTestCase tc;
  tc.test_name = "TestMemoCallStackBounds";
  tc.function_name = "TestMemoCallStackBounds";
  tc.original_c = R"(
extern int SinkCall6(int a0, int a1, int a2, int a3, int a4, int a5);
int TestMemoCallStackBounds(const int* p) {
  int v0 = p[0] + 1;
  int v1 = p[1] + 2;
  int v2 = p[2] + 3;
  int v3 = p[3] + 4;
  int v4 = p[4] ^ 5;
  int v5 = p[5] ^ 6;
  int v6 = p[6] - 7;
  int v7 = p[7] - 8;
  int v8 = p[8] + 9;
  int v9 = p[9] + 10;
  int r = SinkCall6(v0 + v1, v2 + v3, v4 + v5, v6, v7, v8 + v9);
  return r + (v0 ^ v5) + (v1 ^ v6) + (v2 ^ v7) + (v3 ^ v8) + (v4 ^ v9);
}
)";
  tc.options.c_flags = {"-O2", "-mips2"};
  const gcc_harness::FunctionCompilationTrace trace = hooks_.TraceForwardCompilation(tc);
  const CompilationProfile& o2_prof = trace.stage0_input.profile;

  const gcc_harness::SubfunctionBoundarySnapshot* sched2_snap = nullptr;
  for (const auto& snap : trace.subfunction_snapshots) {
    if (snap.subfunction_id == gcc_harness::SubfunctionId::kScheduleBlockSched2) {
      sched2_snap = &snap;
      break;
    }
  }
  ASSERT_NE(sched2_snap, nullptr);

  // Positive: populate warm memo cache, then reorder block 0 (which contains
  // both `CALL_INSN` and non-prologue `$sp` accesses) via `StageGuidance`
  // (or a non-zero `stage3_sched2_preimage` choice) so
  // `ApplyStage3Sched2WithMemoizedPreimages` enters `reordered_blocks` with
  // `rb_has_call && rb_has_non_prologue_stack_access == true`, invalidates
  // `can_reuse_frame_and_bounds`, and matches a fresh cold run bit-for-bit.
  {
    ClearStage3PerBlockMemoCaches();
    std::vector<ChoicePoint> base_choices;
    const RtlControlFlowGraph base_out =
        InvertScheduleBlockWithChoices(sched2_snap->post_state, o2_prof, {}, &base_choices);
    ASSERT_FALSE(base_out.rpo_blocks.empty());

    StageAssignments alt_assign;
    StageGuidance guidance;
    for (const ChoicePoint& cp : base_choices) {
      if (cp.num_alternatives > 1 &&
          cp.debug_label.find("stage3_sched2_preimage") != std::string::npos) {
        alt_assign[cp.choice_id] = 1;
        break;
      }
    }
    RtlControlFlowGraph warm_out;
    std::vector<ChoicePoint> warm_choices;
    if (!alt_assign.empty()) {
      warm_out = InvertScheduleBlockWithChoices(sched2_snap->post_state, o2_prof, alt_assign,
                                                &warm_choices);
    } else {
      const auto prov = BuildStage3OutputInsnProvenance(sched2_snap->post_state, base_out);
      ASSERT_FALSE(prov.empty());
      std::vector<size_t> base_ord;
      for (const auto& opt_idx : prov[0]) {
        if (opt_idx.has_value()) base_ord.push_back(*opt_idx);
      }
      ASSERT_GE(base_ord.size(), 4u);
      bool found_reordering = false;
      for (size_t i = 0; i + 1 < base_ord.size() && !found_reordering; ++i) {
        StageGuidance trial_g;
        std::vector<size_t> swapped = base_ord;
        std::swap(swapped[i], swapped[i + 1]);
        trial_g.preferred_input_insn_order[0] = std::move(swapped);
        std::vector<ChoicePoint> trial_choices;
        RtlControlFlowGraph trial_out = InvertScheduleBlockWithChoices(
            sched2_snap->post_state, o2_prof, {}, &trial_choices, trial_g);
        if (!trial_out.rpo_blocks.empty() &&
            trial_out.rpo_blocks[0].instructions != base_out.rpo_blocks[0].instructions) {
          guidance = std::move(trial_g);
          warm_out = std::move(trial_out);
          warm_choices = std::move(trial_choices);
          found_reordering = true;
        }
      }
      ASSERT_TRUE(found_reordering);
    }

    ClearStage3PerBlockMemoCaches();
    std::vector<ChoicePoint> cold_choices;
    const RtlControlFlowGraph cold_out = InvertScheduleBlockWithChoices(
        sched2_snap->post_state, o2_prof, alt_assign, &cold_choices, guidance);

    ASSERT_EQ(warm_out.rpo_blocks.size(), cold_out.rpo_blocks.size());
    for (size_t bi = 0; bi < cold_out.rpo_blocks.size(); ++bi) {
      EXPECT_EQ(warm_out.rpo_blocks[bi].instructions, cold_out.rpo_blocks[bi].instructions)
          << "block " << bi;
    }
    ASSERT_EQ(warm_choices.size(), cold_choices.size());
    for (size_t i = 0; i < cold_choices.size(); ++i) {
      EXPECT_EQ(warm_choices[i].choice_id, cold_choices[i].choice_id);
      EXPECT_EQ(warm_choices[i].num_alternatives, cold_choices[i].num_alternatives);
    }

    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(*sched2_snap);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative (`-fno-schedule-insns`): no `stage3_sched2_preimage` choice is emitted.
  {
    CompilationProfile no_s1_prof = o2_prof;
    no_s1_prof.c_flags.push_back("-fno-schedule-insns");
    ClearStage3PerBlockMemoCaches();
    std::vector<ChoicePoint> no_s1_choices;
    const RtlControlFlowGraph no_s1_warm =
        InvertScheduleBlockWithChoices(sched2_snap->post_state, no_s1_prof, {}, &no_s1_choices);
    for (const ChoicePoint& cp : no_s1_choices) {
      EXPECT_EQ(cp.debug_label.find("stage3_sched2_preimage"), std::string::npos) << cp.debug_label;
    }
    ClearStage3PerBlockMemoCaches();
    std::vector<ChoicePoint> no_s1_cold_choices;
    const RtlControlFlowGraph no_s1_cold = InvertScheduleBlockWithChoices(
        sched2_snap->post_state, no_s1_prof, {}, &no_s1_cold_choices);
    ASSERT_EQ(no_s1_warm.rpo_blocks.size(), no_s1_cold.rpo_blocks.size());
    for (size_t bi = 0; bi < no_s1_cold.rpo_blocks.size(); ++bi) {
      EXPECT_EQ(no_s1_warm.rpo_blocks[bi].instructions, no_s1_cold.rpo_blocks[bi].instructions);
    }
  }
}

TEST_F(InvertScheduleBlockTest,
       InputOrderGuidanceGluesUnrankedGprEarlyclobberOutputReloadPositiveAndNegative) {
  // Mirrors `reload1.c:6478-6583` (`emit_reload_insns` output reload):
  // when Stage 6 `preferred_input_insn_order` sinks an independent load past a
  // `PARALLEL` earlyclobber producer whose unranked GPR output reload copy
  // `(set (reg:DI 10 t2) (reg:DI 8 t0)) (REG_DEAD 8 t0)` immediately follows
  // it, `TryApplyInputOrderGuidanceForBlock` glues the output reload copy onto
  // its producer so the sunk load cannot wedge between them.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_guidance = [&](bool copy_reads_producer_dst) {
    ClearStage3PerBlockMemoCaches();
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    RtlBasicBlock b0;
    b0.id = 0;
    // 0: independent load (sunk past insn 1 by guidance)
    // 1: `adddi3` `PARALLEL` earlyclobber producer writing `$8:$9`
    // 2: unranked GPR output reload copy (positive: reads `$8:$9`; negative: reads `$12:$13`)
    // 3: consumer reading `$10:$11` and `$22`
    b0.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (reg:SI 16 s0)))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 8 t0) (plus:DI (reg:DI 4 a0) (reg:DI 6 a2))) "
        "(clobber (reg:SI 9 t1)) ] ) (expr_list:REG_UNUSED (reg:SI 9 t1) (nil))");
    if (copy_reads_producer_dst) {
      b0.AddPatternOnly(
          "(set (reg:DI 10 t2) (reg:DI 8 t0)) (expr_list:REG_DEAD (reg:DI 8 t0) (nil))");
    } else {
      b0.AddPatternOnly(
          "(set (reg:DI 10 t2) (reg:DI 12 t4)) "
          "(expr_list:REG_DEAD (reg:DI 12 t4) (expr_list:REG_EQUAL (reg:DI 12 t4) (nil)))");
    }
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 11 t3) (reg:SI 22 s6)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};

    // Rank `[1, 0, 3]` (sinking insn 0 past insn 1, leaving insn 2 unranked).
    StageGuidance g;
    g.preferred_input_insn_order[0] = {1, 0, 3};
    std::vector<ChoicePoint> choices;
    return InvertScheduleBlockWithChoices(cfg, o2_prof, {}, &choices, g);
  };

  auto find_indices = [](const RtlBasicBlock& blk) {
    int idx_load = -1;
    int idx_par = -1;
    int idx_copy = -1;
    for (int i = 0; i < static_cast<int>(blk.instructions.size()); ++i) {
      const std::string& insn = blk.instructions[static_cast<size_t>(i)];
      if (insn.find("(reg:SI 22 s6) (mem:SI") != std::string::npos) idx_load = i;
      if (insn.find("(plus:DI ") != std::string::npos) idx_par = i;
      if (insn.find("(set (reg:DI 10 t2) (reg:DI ") != std::string::npos) idx_copy = i;
    }
    return std::tuple<int, int, int>(idx_load, idx_par, idx_copy);
  };

  // Positive: GPR output reload `(set $10 $8) (REG_DEAD $8)` stays glued
  // immediately after `adddi3` (`idx_copy == idx_par + 1`) and the sunk load
  // lands AFTER the glued pair (`idx_load > idx_copy`).
  {
    const RtlControlFlowGraph pos = run_guidance(/*copy_reads_producer_dst=*/true);
    ASSERT_FALSE(pos.rpo_blocks.empty());
    const auto [idx_load, idx_par, idx_copy] = find_indices(pos.rpo_blocks[0]);
    ASSERT_GE(idx_load, 0) << pos.FormatSummary();
    ASSERT_GE(idx_par, 0) << pos.FormatSummary();
    ASSERT_GE(idx_copy, 0) << pos.FormatSummary();
    EXPECT_EQ(idx_copy, idx_par + 1) << pos.FormatSummary();
    EXPECT_GT(idx_load, idx_copy) << pos.FormatSummary();
  }

  // Negative: an unrelated unranked GPR copy `(set $10 $12) (REG_DEAD $12)`
  // whose source is NOT defined by `adddi3` is NOT glued to `adddi3`, so the
  // sunk load can sit between `adddi3` and the unrelated copy.
  {
    const RtlControlFlowGraph neg = run_guidance(/*copy_reads_producer_dst=*/false);
    ASSERT_FALSE(neg.rpo_blocks.empty());
    const auto [idx_load, idx_par, idx_copy] = find_indices(neg.rpo_blocks[0]);
    ASSERT_GE(idx_load, 0) << neg.FormatSummary();
    ASSERT_GE(idx_par, 0) << neg.FormatSummary();
    ASSERT_GE(idx_copy, 0) << neg.FormatSummary();
    EXPECT_LT(idx_par, idx_load) << neg.FormatSummary();
    EXPECT_LT(idx_load, idx_copy) << neg.FormatSummary();
  }

  // Positive + Negative (`config/mips/mips.h:1186-1200`, `reload1.c:2149`):
  // `$30/$fp` is allocatable ONLY when `!frame_pointer_needed`, and fixed
  // registers (`$28/$gp`) are never valid GPR output-reload destinations.
  auto run_si_dest_guidance = [&](const std::string& dst_reg_str, bool frame_pointer_needed) {
    ClearStage3PerBlockMemoCaches();
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_pointer_needed = frame_pointer_needed;
    RtlBasicBlock b0;
    b0.id = 0;
    // 0: independent load (ranked after insn 1 by guidance)
    // 1: producer writing `$8`
    // 2: unranked copy `(set <dst_reg_str> (reg:SI 8 t0)) (REG_DEAD 8 t0)`
    // 3: consumer reading `$22`
    b0.AddPatternOnly("(set (reg:SI 22 s6) (mem:SI (reg:SI 16 s0)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1)))");
    b0.AddPatternOnly("(set " + dst_reg_str +
                      " (reg:SI 8 t0)) (expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 22 s6) (const_int 1)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};

    StageGuidance g;
    g.preferred_input_insn_order[0] = {1, 0, 3};
    std::vector<ChoicePoint> choices;
    return InvertScheduleBlockWithChoices(cfg, o2_prof, {}, &choices, g);
  };
  auto find_si_indices = [](const RtlBasicBlock& blk, const std::string& dst_reg_str) {
    int idx_load = -1;
    int idx_prod = -1;
    int idx_copy = -1;
    for (int i = 0; i < static_cast<int>(blk.instructions.size()); ++i) {
      const std::string& insn = blk.instructions[static_cast<size_t>(i)];
      if (insn.find("(reg:SI 22 s6) (mem:SI") != std::string::npos) idx_load = i;
      if (insn.find("(plus:SI (reg:SI 4 a0) (reg:SI 5 a1))") != std::string::npos) idx_prod = i;
      if (insn.find("(set " + dst_reg_str + " (reg:SI 8 t0))") != std::string::npos) idx_copy = i;
    }
    return std::tuple<int, int, int>(idx_load, idx_prod, idx_copy);
  };
  {
    const RtlControlFlowGraph pos_fp_free =
        run_si_dest_guidance("(reg:SI 30 $fp)", /*frame_pointer_needed=*/false);
    ASSERT_FALSE(pos_fp_free.rpo_blocks.empty());
    const auto [idx_load, idx_prod, idx_copy] =
        find_si_indices(pos_fp_free.rpo_blocks[0], "(reg:SI 30 $fp)");
    ASSERT_GE(idx_load, 0) << pos_fp_free.FormatSummary();
    ASSERT_GE(idx_prod, 0) << pos_fp_free.FormatSummary();
    ASSERT_GE(idx_copy, 0) << pos_fp_free.FormatSummary();
    EXPECT_EQ(idx_copy, idx_prod + 1) << pos_fp_free.FormatSummary();
    EXPECT_GT(idx_load, idx_copy) << pos_fp_free.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg_fp_fixed =
        run_si_dest_guidance("(reg:SI 30 $fp)", /*frame_pointer_needed=*/true);
    ASSERT_FALSE(neg_fp_fixed.rpo_blocks.empty());
    const auto [idx_load, idx_prod, idx_copy] =
        find_si_indices(neg_fp_fixed.rpo_blocks[0], "(reg:SI 30 $fp)");
    ASSERT_GE(idx_load, 0) << neg_fp_fixed.FormatSummary();
    ASSERT_GE(idx_prod, 0) << neg_fp_fixed.FormatSummary();
    ASSERT_GE(idx_copy, 0) << neg_fp_fixed.FormatSummary();
    EXPECT_LT(idx_prod, idx_load) << neg_fp_fixed.FormatSummary();
    EXPECT_LT(idx_load, idx_copy) << neg_fp_fixed.FormatSummary();
  }
  {
    const RtlControlFlowGraph neg_gp_fixed =
        run_si_dest_guidance("(reg:SI 28 gp)", /*frame_pointer_needed=*/false);
    ASSERT_FALSE(neg_gp_fixed.rpo_blocks.empty());
    const auto [idx_load, idx_prod, idx_copy] =
        find_si_indices(neg_gp_fixed.rpo_blocks[0], "(reg:SI 28 gp)");
    ASSERT_GE(idx_load, 0) << neg_gp_fixed.FormatSummary();
    ASSERT_GE(idx_prod, 0) << neg_gp_fixed.FormatSummary();
    ASSERT_GE(idx_copy, 0) << neg_gp_fixed.FormatSummary();
    EXPECT_LT(idx_prod, idx_load) << neg_gp_fixed.FormatSummary();
    EXPECT_LT(idx_load, idx_copy) << neg_gp_fixed.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest, SinkPrologueSeparatedLargeIntHighPositiveAndNegative) {
  const CompilationProfile mips1_o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  auto build_two_block_cfg = [](bool interleave_prologue_save_between_lui_and_def,
                                bool consume_r_after_ori_in_b0 = false,
                                bool s2_def_depends_on_prior_body_def = false) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = true;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.saved_gpr_regnos = {18, 19};

    RtlBasicBlock b0;
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
    if (!interleave_prologue_save_between_lui_and_def) {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 18 s2))");
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 19 s3))");
    }
    b0.AddPatternOnly(
        "(set (reg:SI 15 t7) (reg:SI 6 a2)) (expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    b0.AddPatternOnly("(set (reg:SI 7 a3) (const_int 610795520))");
    if (interleave_prologue_save_between_lui_and_def) {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 18 s2))");
      if (s2_def_depends_on_prior_body_def) {
        b0.AddPatternOnly("(set (reg:SI 18 s2) (plus:SI (reg:SI 15 t7) (const_int 1)))");
      } else {
        b0.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))))");
      }
      b0.AddPatternOnly("(set (reg:SI 7 a3) (ior:SI (reg:SI 7 a3) (const_int 44257)))");
      if (consume_r_after_ori_in_b0) {
        b0.AddPatternOnly("(set (reg:SI 19 s3) (xor:SI (reg:SI 7 a3) (const_int 3)))");
      }
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 19 s3))");
    } else {
      b0.AddPatternOnly(
          "(set (reg:SI 18 s2) (plus:SI (reg:SI 4 a0) (const_int 1))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
      b0.AddPatternOnly("(set (reg:SI 7 a3) (ior:SI (reg:SI 7 a3) (const_int 44257)))");
    }
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (gt:SI (reg:SI 15 t7) (const_int 0)) (label_ref L1) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 15 t7) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 7 a3) (reg:SI 18 s2))) "
        "(expr_list:REG_DEAD (reg:SI 7 a3) (expr_list:REG_DEAD (reg:SI 18 s2) (nil)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    b1.AddPatternOnly("(set (reg:SI 19 s3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    b1.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 32)))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    cfg.sideband.basic_block_live_at_start[1] = {7, 18, 19, 29, 31};
    cfg.rpo_blocks = {std::move(b0), std::move(b1)};
    return cfg;
  };

  auto find_positions = [](const RtlBasicBlock& blk) {
    int idx_lui = -1;
    int idx_s2_def = -1;
    int idx_ori = -1;
    for (int i = 0; i < static_cast<int>(blk.instructions.size()); ++i) {
      const std::string& s = blk.instructions[static_cast<size_t>(i)];
      if (s.find("(set (reg:SI 7 a3) (const_int 610795520))") != std::string::npos) idx_lui = i;
      if (s.find("(set (reg:SI 18 s2) ") != std::string::npos) idx_s2_def = i;
      if (s.find("(ior:SI (reg:SI 7 a3) (const_int 44257))") != std::string::npos) idx_ori = i;
    }
    return std::tuple<int, int, int>(idx_lui, idx_s2_def, idx_ori);
  };

  // Positive: `.15.sched2` has `lui $7 < sw $18 < lw $18, 48($sp) < ori $7`;
  // Stage 3 reunites `(lui $7, ori $7)` ahead of `lw $18, 48($sp)` (or immediately
  // adjacent), matching pre-reload `-mips1` `sched1` order (`sched.c:1318-1356`).
  {
    ClearStage3PerBlockMemoCaches();
    const RtlControlFlowGraph in_cfg =
        build_two_block_cfg(/*interleave_prologue_save_between_lui_and_def=*/true);
    const RtlControlFlowGraph out = InvertScheduleBlock(in_cfg, mips1_o2);
    ASSERT_EQ(out.rpo_blocks.size(), 2u);
    const auto [idx_lui, idx_s2_def, idx_ori] = find_positions(out.rpo_blocks[0]);
    ASSERT_GE(idx_lui, 0) << out.FormatSummary();
    ASSERT_GE(idx_s2_def, 0) << out.FormatSummary();
    ASSERT_GE(idx_ori, 0) << out.FormatSummary();
    EXPECT_EQ(idx_ori, idx_lui + 1) << out.FormatSummary();
    EXPECT_LT(idx_ori, idx_s2_def) << out.FormatSummary();
  }

  // Negative 1: when no prologue callee-save store intervened between `lui $7`
  // and `ori $7` in `.15.sched2`, `lui $7` stays separated from `ori $7`.
  {
    ClearStage3PerBlockMemoCaches();
    const RtlControlFlowGraph in_cfg =
        build_two_block_cfg(/*interleave_prologue_save_between_lui_and_def=*/false);
    const RtlControlFlowGraph out = InvertScheduleBlock(in_cfg, mips1_o2);
    ASSERT_EQ(out.rpo_blocks.size(), 2u);
    const auto [idx_lui, idx_s2_def, idx_ori] = find_positions(out.rpo_blocks[0]);
    ASSERT_GE(idx_lui, 0) << out.FormatSummary();
    ASSERT_GE(idx_s2_def, 0) << out.FormatSummary();
    ASSERT_GE(idx_ori, 0) << out.FormatSummary();
    EXPECT_LT(idx_lui, idx_s2_def) << out.FormatSummary();
    EXPECT_LT(idx_s2_def, idx_ori) << out.FormatSummary();
  }

  // Negative 2: when `$7` has a downstream consumer after `ori $7` in `B0`
  // (`INSN_PRIORITY > 1` in `sched1`, `sched.c:1488`), `(lui $7, ori $7)` is
  // not rewritten.
  {
    ClearStage3PerBlockMemoCaches();
    const RtlControlFlowGraph in_cfg =
        build_two_block_cfg(/*interleave_prologue_save_between_lui_and_def=*/true,
                            /*consume_r_after_ori_in_b0=*/true);
    const RtlControlFlowGraph out = InvertScheduleBlock(in_cfg, mips1_o2);
    ASSERT_EQ(out.rpo_blocks.size(), 2u);
    const auto [idx_lui, idx_s2_def, idx_ori] = find_positions(out.rpo_blocks[0]);
    ASSERT_GE(idx_lui, 0) << out.FormatSummary();
    ASSERT_GE(idx_s2_def, 0) << out.FormatSummary();
    ASSERT_GE(idx_ori, 0) << out.FormatSummary();
    EXPECT_LT(idx_lui, idx_s2_def) << out.FormatSummary();
    EXPECT_LT(idx_s2_def, idx_ori) << out.FormatSummary();
  }

  // Negative 3: when `def($18)` depends on an earlier non-prologue body def
  // (`$15`) in `B0` (not cycle-0-ready in `sched1`), `(lui $7, ori $7)` is not
  // rewritten.
  {
    ClearStage3PerBlockMemoCaches();
    const RtlControlFlowGraph in_cfg =
        build_two_block_cfg(/*interleave_prologue_save_between_lui_and_def=*/true,
                            /*consume_r_after_ori_in_b0=*/false,
                            /*s2_def_depends_on_prior_body_def=*/true);
    const RtlControlFlowGraph out = InvertScheduleBlock(in_cfg, mips1_o2);
    ASSERT_EQ(out.rpo_blocks.size(), 2u);
    const auto [idx_lui, idx_s2_def, idx_ori] = find_positions(out.rpo_blocks[0]);
    ASSERT_GE(idx_lui, 0) << out.FormatSummary();
    ASSERT_GE(idx_s2_def, 0) << out.FormatSummary();
    ASSERT_GE(idx_ori, 0) << out.FormatSummary();
    EXPECT_LT(idx_lui, idx_s2_def) << out.FormatSummary();
    EXPECT_LT(idx_s2_def, idx_ori) << out.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest,
       SynthPreSched2CallArgSelfMoveProvenanceAndUpwardGuidedAlignmentPositiveAndNegative) {
  // Mirrors `calls.c:479` + `sched.c:4803-4821`: a synthetic pre-`sched2`
  // MIPS O32 call-arg self-move `(set (reg:SI 4 a0) (reg:SI 4 a0)) (REG_DEAD a0)`
  // receives a virtual `Stage3SynthRetvalToken` from `BuildStage3OutputInsnProvenance`
  // and can be hoisted upward across non-clobbering readers of `$4` by
  // `ApplyGuidedStage3SynthRetvalAlignment` (positive), but is blocked by an
  // intervening write to `$4` and excluded for non-call-arg registers (negative).
  const CompilationProfile o2_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  auto make_in_and_out = [](bool intervening_writes_a0, int self_move_hr, bool mark_synthetic) {
    RtlControlFlowGraph in_cfg;
    in_cfg.pass = RtlPassKind::kSched2;
    RtlBasicBlock in_b0;
    in_b0.id = 0;
    in_b0.AddPatternOnly(
        "(set (reg:SI 5 a1) (reg:SI 7 a3)) (expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
    in_b0.AddPatternOnly(intervening_writes_a0
                             ? "(set (reg:SI 4 a0) (minus:SI (reg:SI 8 t0) (reg:SI 4 a0)))"
                             : "(set (reg:SI 2 v0) (minus:SI (reg:SI 8 t0) (reg:SI 4 a0)))");
    in_b0.AddPatternOnly("(set (mem:SI (reg:SI 16 s0)) (reg:SI 2 v0))");
    in_b0.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    in_b0.SyncRtlInsnsFromInstructions();
    in_cfg.rpo_blocks = {in_b0};

    RtlControlFlowGraph out_cfg = in_cfg;
    out_cfg.pass = RtlPassKind::kGreg;
    RtlBasicBlock& out_b0 = out_cfg.rpo_blocks[0];
    const std::string reg_str = (self_move_hr == 4) ? "(reg:SI 4 a0)" : "(reg:SI 8 t0)";
    const std::string self_mv =
        "(set " + reg_str + " " + reg_str + ") (expr_list:REG_DEAD " + reg_str + " (nil))";
    out_b0.instructions.insert(out_b0.instructions.begin() + 3, self_mv);
    out_b0.SyncRtlInsnsFromInstructions();
    out_b0.rtl_insns[3].is_synthetic_rtl_expansion = mark_synthetic;
    return std::make_pair(std::move(in_cfg), std::move(out_cfg));
  };

  // Positive: synthetic `$4 a0` self-move receives `MakeStage3SynthRetvalToken(4, 0)`
  // and hoists from index 3 to index 1 across `(set v0 (minus t0 a0))`.
  {
    auto [in_cfg, out_cfg] = make_in_and_out(/*intervening_writes_a0=*/false, /*self_move_hr=*/4,
                                             /*mark_synthetic=*/true);
    const auto prov = BuildStage3OutputInsnProvenance(in_cfg, out_cfg);
    ASSERT_EQ(prov.size(), 1u);
    ASSERT_EQ(prov[0].size(), 5u);
    const size_t tok = MakeStage3SynthRetvalToken(/*dh=*/4, /*occurrence=*/0);
    ASSERT_TRUE(prov[0][3].has_value());
    EXPECT_EQ(*prov[0][3], tok);

    StageGuidance guidance;
    guidance.preferred_input_insn_order[0] = {0, tok, 1, 2, 3};
    ApplyGuidedStage3SynthRetvalAlignment(&out_cfg, prov, o2_prof, {}, guidance);
    EXPECT_NE(out_cfg.rpo_blocks[0].instructions[1].find("(set (reg:SI 4 a0) (reg:SI 4 a0))"),
              std::string::npos)
        << out_cfg.FormatSummary();
  }

  // Negative 1: an intervening write `(set a0 (minus t0 a0))` at index 1 blocks
  // hoisting above index 2.
  {
    auto [in_cfg, out_cfg] = make_in_and_out(/*intervening_writes_a0=*/true, /*self_move_hr=*/4,
                                             /*mark_synthetic=*/true);
    const auto prov = BuildStage3OutputInsnProvenance(in_cfg, out_cfg);
    const size_t tok = MakeStage3SynthRetvalToken(/*dh=*/4, /*occurrence=*/0);
    StageGuidance guidance;
    guidance.preferred_input_insn_order[0] = {0, tok, 1, 2, 3};
    ApplyGuidedStage3SynthRetvalAlignment(&out_cfg, prov, o2_prof, {}, guidance);
    EXPECT_NE(out_cfg.rpo_blocks[0].instructions[2].find("(set (reg:SI 4 a0) (reg:SI 4 a0))"),
              std::string::npos)
        << out_cfg.FormatSummary();
  }

  // Negative 2: non-ABI-arg `$8 t0` synthetic self-move gets `std::nullopt` provenance.
  {
    auto [in_cfg, out_cfg] = make_in_and_out(/*intervening_writes_a0=*/false, /*self_move_hr=*/8,
                                             /*mark_synthetic=*/true);
    const auto prov = BuildStage3OutputInsnProvenance(in_cfg, out_cfg);
    ASSERT_EQ(prov.size(), 1u);
    ASSERT_EQ(prov[0].size(), 5u);
    EXPECT_FALSE(prov[0][3].has_value());
  }
}

TEST_F(InvertScheduleBlockTest,
       RestoresSunkRmwOutputSpillOrderDisplacedCalleeLeavesAndReconcilesMemRegEquiv) {
  // Mirrors:
  // 1. `reload1.c:657-658, 2331-2361` + `sched.c:1425-1498, 2385-2429`: with
  //    only 2 proven reload spill slots (`4($sp)` and `12($sp)`, `< 4`), real
  //    GCC `sched2` delays the `mult`-dependent RMW output-spill pair
  //    `(plus $16, $16, $12 (REG_DEAD $12, $16); sw $16, 4($sp))` below the
  //    single higher-offset spill store `12($sp)` (`< 2` higher spills); when
  //    neither slot was born in an earlier RPO block, `RestoreSunkRmwOutputSpillOrder`
  //    hoists `(plus $16; sw $16, 4($sp))` back ahead of `12($sp)` (positive),
  //    whereas when `4($sp)` was already referenced in `B0`, it leaves
  //    `(plus $16; sw $16, 4($sp))` after `12($sp)` (structural negative).
  // 2. `global.c:384-424, 587-608, 962-988` + `flow.c:1679-1686`: even when
  //    downstream `B2` consumes `$21` BEFORE `$18` and `< 4` spill slots exist,
  //    real GCC `sched2` hoists cycle-0-ready `$18 = $4 + 18` into `lw $11`'s
  //    load-delay slot (inflating `$18`'s live length so `AllocnoKey($18) <
  //    AllocnoKey($19..$30)`), and `RestoreDisplacedLiveOutCalleeSavedLeafOrder`
  //    restores `$18` between `$17` and `$19` (positive). When `$18` already
  //    satisfies `allocno_compare` order post-`sched2`, no leaf is moved
  //    (negative).
  // 3. `local-alloc.c:559-603, 990-1000, 1051-1055`: when `StageGuidance`
  //    reorders a base-modifying add ahead of a load's `REG_DEAD`,
  //    `ReconcileMemRegEquivNotesForReorderedBlocks` strips the invalidated
  //    `sched2`-synthesized `(REG_EQUIV (mem ...))` note.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  auto build_pre_and_run_gcc_sched2 = [&](bool rmw_slot_born_in_b0,
                                          bool allocno_already_satisfied) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 16;
    pre.sideband.outgoing_args_size = 0;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {4, 6, 7, 16, 29, 31};
    pre.sideband.basic_block_live_at_start[2] = {17, 18, 19, 20, 21, 22, 23, 29, 30, 31};
    pre.sideband.basic_block_live_at_start[3] = {2, 29, 31};
    pre.rpo_blocks.resize(4);

    RtlBasicBlock& b0 = pre.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1, 3};
    b0.AddPatternOnly("(set (reg:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (plus:SI (reg:SI 4 a0) (const_int 100)))");
    if (rmw_slot_born_in_b0) {
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 16 s0))");
    }
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq (reg:SI 5 a1) (const_int 0)) (label_ref 3) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b1 = pre.rpo_blocks[1];
    b1.id = 1;
    b1.predecessors = {0};
    b1.successors = {2, 3};
    b1.AddPatternOnly(
        "(set (reg:SI 11 t3) (mem:SI (reg:SI 7 a3))) (expr_list:REG_DEAD (reg:SI 7 a3) (nil))");
    b1.AddPatternOnly(
        "(set (reg:SI 12 t4) (mult:SI (reg:SI 11 t3) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 6 a2) (nil))");
    if (!rmw_slot_born_in_b0) {
      b1.AddPatternOnly(
          "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 12 t4))) "
          "(expr_list:REG_DEAD (reg:SI 12 t4) (expr_list:REG_DEAD (reg:SI 16 s0) (nil)))");
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 16 s0))");
    }
    b1.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 11 t3) (const_int 1)))");
    b1.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))) (reg:SI 8 t0)) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    for (int hr : {21, 22, 23, 30}) {
      b1.AddPatternOnly("(set (reg:SI " + std::to_string(hr) +
                        ") (plus:SI (reg:SI 11 t3) (const_int " + std::to_string(hr) + ")))");
    }
    b1.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 11 t3) (const_int 5)))");
    b1.AddPatternOnly("(set (reg:SI 9 t1) (xor:SI (reg:SI 9 t1) (const_int 3)))");
    b1.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 9 t1) (const_int 7)))");
    b1.AddPatternOnly("(set (reg:SI 17 s1) (plus:SI (reg:SI 11 t3) (const_int 17)))");
    if (!allocno_already_satisfied) {
      b1.AddPatternOnly(
          "(set (reg:SI 18 s2) (plus:SI (reg:SI 4 a0) (const_int 18))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    } else {
      b1.AddPatternOnly("(set (reg:SI 18 s2) (plus:SI (reg:SI 11 t3) (const_int 18)))");
    }
    b1.AddPatternOnly("(set (reg:SI 19 s3) (plus:SI (reg:SI 11 t3) (const_int 19)))");
    b1.AddPatternOnly(
        "(set (reg:SI 20 s4) (plus:SI (reg:SI 11 t3) (const_int 20))) "
        "(expr_list:REG_DEAD (reg:SI 11 t3) (nil))");
    if (rmw_slot_born_in_b0) {
      b1.AddPatternOnly(
          "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 12 t4))) "
          "(expr_list:REG_DEAD (reg:SI 12 t4) (expr_list:REG_DEAD (reg:SI 16 s0) (nil)))");
      b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))) (reg:SI 16 s0))");
    }
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (eq (reg:SI 9 t1) (const_int 0)) (label_ref 3) (pc))) "
        "(expr_list:REG_DEAD (reg:SI 9 t1) (nil))");
    b1.SyncRtlInsnsFromInstructions();

    // B2: consumes `$21` BEFORE `$18` (`$21, $22, $23, $30`, then `$17..$20`,
    // then `12($sp)`), proving zero dependence on downstream consumer order.
    RtlBasicBlock& b2 = pre.rpo_blocks[2];
    b2.id = 2;
    b2.predecessors = {1};
    b2.successors = {3};
    b2.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 4))))");
    for (int hr : {21, 22, 23, 30, 17, 18, 19, 20}) {
      b2.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI " + std::to_string(hr) +
                        "))) (expr_list:REG_DEAD (reg:SI " + std::to_string(hr) + ") (nil))");
    }
    b2.AddPatternOnly("(set (reg:SI 3 v1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 12))))");
    b2.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 3 v1))) "
        "(expr_list:REG_DEAD (reg:SI 3 v1) (nil))");
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b3 = pre.rpo_blocks[3];
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {0, 1, 2};
    b3.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 2 v0))");
    b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b3.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b3.SyncRtlInsnsFromInstructions();

    gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
    fwd.post_state.sideband.frame_size_bytes = 16;
    fwd.post_state.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30};
    return fwd;
  };

  auto find_insn_pos = [](const RtlBasicBlock& blk, const std::string& needle) -> int {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  // Positive 1: with only 2 spill slots (`< 4`) and `$21` consumed before `$18`
  // in `B2`, real GCC `sched2` sinks `(plus $16; sw $16, 4($sp))` below the
  // single higher spill `12($sp)` and hoists `$18` into `lw $11`'s delay slot;
  // `InvertScheduleBlock` hoists `(plus $16; sw $16, 4($sp))` ahead of `12($sp)`,
  // restores `$18` between `$17` and `$19`, and passes exact right-inverse verification!
  {
    ClearStage3PerBlockMemoCaches();
    const auto fwd = build_pre_and_run_gcc_sched2(/*rmw_slot_born_in_b0=*/false,
                                                  /*allocno_already_satisfied=*/false);
    ASSERT_EQ(fwd.post_state.BlockCount(), 4u);
    const RtlBasicBlock& sched_b1 = fwd.post_state.rpo_blocks[1];
    ASSERT_GT(find_insn_pos(sched_b1, "(const_int 4))) (reg:SI 16 s0)"),
              find_insn_pos(sched_b1, "(const_int 12)))"))
        << fwd.post_state.FormatSummary();
    ASSERT_LT(find_insn_pos(sched_b1, "(set (reg:SI 18 s2)"),
              find_insn_pos(sched_b1, "(const_int 12)))"))
        << fwd.post_state.FormatSummary();

    const RtlControlFlowGraph out_cfg = InvertScheduleBlock(fwd.post_state, o2_prof);
    const RtlBasicBlock& out_b1 = out_cfg.rpo_blocks[1];
    const int pos_rmw =
        find_insn_pos(out_b1, "(set (reg:SI 16 s0) (plus:SI (reg:SI 16 s0) (reg:SI 12 t4)))");
    const int pos_st4 = find_insn_pos(out_b1, "(const_int 4))) (reg:SI 16 s0)");
    const int pos_st12 = find_insn_pos(out_b1, "(const_int 12)))");
    const int pos_s17 = find_insn_pos(out_b1, "(set (reg:SI 17 s1)");
    const int pos_s18 = find_insn_pos(out_b1, "(set (reg:SI 18 s2)");
    const int pos_s19 = find_insn_pos(out_b1, "(set (reg:SI 19 s3)");
    ASSERT_GE(pos_rmw, 0) << out_cfg.FormatSummary();
    EXPECT_EQ(pos_st4, pos_rmw + 1) << out_cfg.FormatSummary();
    EXPECT_LT(pos_st4, pos_st12) << out_cfg.FormatSummary();
    EXPECT_LT(pos_s17, pos_s18) << out_cfg.FormatSummary();
    EXPECT_LT(pos_s18, pos_s19) << out_cfg.FormatSummary();
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(fwd).matches)
        << out_cfg.FormatSummary();
  }

  // Negative 1a (`reload1.c:657-658` earlier-block birth guard): when `4($sp)`
  // is already referenced in `B0`, `RestoreSunkRmwOutputSpillOrder` does NOT
  // hoist `(plus $16; sw $16, 4($sp))` ahead of `12($sp)` in `B1`.
  {
    ClearStage3PerBlockMemoCaches();
    const auto fwd = build_pre_and_run_gcc_sched2(/*rmw_slot_born_in_b0=*/true,
                                                  /*allocno_already_satisfied=*/true);
    ASSERT_EQ(fwd.post_state.BlockCount(), 4u);
    const RtlControlFlowGraph out_cfg = InvertScheduleBlock(fwd.post_state, o2_prof);
    const RtlBasicBlock& out_b1 = out_cfg.rpo_blocks[1];
    const int pos_st12 = find_insn_pos(out_b1, "(const_int 12)))");
    const int pos_st4 = find_insn_pos(out_b1, "(const_int 4))) (reg:SI 16 s0)");
    ASSERT_GE(pos_st12, 0) << out_cfg.FormatSummary();
    ASSERT_GE(pos_st4, 0) << out_cfg.FormatSummary();
    EXPECT_LT(pos_st12, pos_st4) << out_cfg.FormatSummary();
  }

  // Negative 1b (`global.c:587-608` `allocno_compare` already satisfied): when
  // post-`sched2` callee-saved leaves already satisfy `AllocnoKey(hr_1) >
  // AllocnoKey(hr_2)` for all `hr_1 < hr_2`, no callee-saved leaf is moved.
  {
    ClearStage3PerBlockMemoCaches();
    const auto fwd = build_pre_and_run_gcc_sched2(/*rmw_slot_born_in_b0=*/false,
                                                  /*allocno_already_satisfied=*/true);
    ASSERT_EQ(fwd.post_state.BlockCount(), 4u);
    const RtlControlFlowGraph out_cfg = InvertScheduleBlock(fwd.post_state, o2_prof);
    const RtlBasicBlock& out_b1 = out_cfg.rpo_blocks[1];
    std::vector<int> leaf_order;
    for (int hr : {21, 22, 23, 30, 17, 18, 19, 20}) {
      leaf_order.push_back(find_insn_pos(out_b1, "(set (reg:SI " + std::to_string(hr)));
    }
    for (size_t k = 1; k < leaf_order.size(); ++k) {
      EXPECT_LT(leaf_order[k - 1], leaf_order[k]) << out_cfg.FormatSummary();
    }
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(fwd).matches)
        << out_cfg.FormatSummary();
  }

  // Positive 2 (`ReconcileMemRegEquivNotesForReorderedBlocks`): when `scheduled_cfg`
  // delayed `add $4, $4, $5` (waiting on a 2-load `$5` chain) until AFTER `$8`
  // died on `add $2, $8, 1 (REG_DEAD $8)` so `SynthesizePostReloadMemRegEquivNotes`
  // synthesized `(REG_EQUIV (mem:SI (reg:SI 4 a0)))` on `lw $8, 0($4)`
  // (`valid_in_sched_in`), and `StageGuidance` restores `add $4, $4, $5` ahead
  // of `$8`'s death (`[0, 2, 1, 4, 3, 5, 6]`), Stage 3 strips the invalidated
  // `sched2`-synthesized `REG_EQUIV` note.
  {
    ClearStage3PerBlockMemoCaches();
    RtlControlFlowGraph sched_cfg;
    sched_cfg.pass = RtlPassKind::kSched2;
    sched_cfg.sideband.is_leaf_function = true;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 5 a1) (mem:SI (reg:SI 6 a2)))");
    b0.AddPatternOnly(
        "(set (reg:SI 8 t0) (mem:SI (reg:SI 4 a0))) "
        "(expr_list:REG_EQUIV (mem:SI (reg:SI 4 a0)) (nil))");
    b0.AddPatternOnly("(set (reg:SI 5 a1) (mem:SI (reg:SI 5 a1)))");
    b0.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (const_int 1))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly(
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();
    sched_cfg.rpo_blocks = {b0};

    StageGuidance guidance;
    guidance.preferred_input_insn_order[0] = {0, 2, 1, 4, 3, 5, 6, 7};
    std::vector<ChoicePoint> choices;
    const RtlControlFlowGraph reordered =
        InvertScheduleBlockWithChoices(sched_cfg, o2_prof, {}, &choices, guidance);
    const int pos_lw8 = find_insn_pos(reordered.rpo_blocks[0], "(set (reg:SI 8 t0) (mem:SI");
    const int pos_mod4 = find_insn_pos(reordered.rpo_blocks[0], "(set (reg:SI 4 a0) (plus:SI");
    const int pos_dead8 = find_insn_pos(reordered.rpo_blocks[0], "(plus:SI (reg:SI 8 t0)");
    ASSERT_GE(pos_lw8, 0) << reordered.FormatSummary();
    ASSERT_GE(pos_mod4, 0) << reordered.FormatSummary();
    ASSERT_GE(pos_dead8, 0) << reordered.FormatSummary();
    EXPECT_LT(pos_lw8, pos_mod4) << reordered.FormatSummary();
    EXPECT_LT(pos_mod4, pos_dead8) << reordered.FormatSummary();
    EXPECT_EQ(reordered.rpo_blocks[0].instructions[static_cast<size_t>(pos_lw8)].find("REG_EQUIV"),
              std::string::npos)
        << reordered.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest, RestoreRoundRobinFpReloadGroupOrderSpillStorePositiveAndNegative) {
  // Mirrors `reload1.c:702, 2229, 4758-4766` (`allocate_reload_reg`): when
  // real GCC `sched2` hoists an independent `$f14` spill-store output-reload
  // group ahead of a `$f10` spill-store group before either spill reg is used
  // earlier in the function, `RestoreRoundRobinFpReloadGroupOrder` rotates the
  // `$f10` group back ahead of the `$f14` group and passes exact live-GCC
  // right-inverse verification (positive). When `$f10` stores to a non-spill
  // stack slot `[sp+16]` (never loaded as a spill slot) rather than proven
  // spill slot `[sp+20]`, it is not rotated (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool f10_stores_to_spill_slot) {
    ClearStage3PerBlockMemoCaches();
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.is_leaf_function = true;
    pre.sideband.frame_size_bytes = 64;
    pre.sideband.outgoing_args_size = 0;
    pre.sideband.saved_gpr_regnos = {31};
    pre.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 44, 48, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {5, 36, 29, 31};
    pre.rpo_blocks.resize(2);

    auto& b0 = pre.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    // Pre-`sched2` round-robin order (`$f10` group before `$f14` group):
    // 4-byte big-endian `SFmode` spill slots reside at `8n + 4` (`20`, `28`).
    // `$f14`'s spill store `[sp+28]` feeds `l.s $f4, 28($sp) -> div:SF -> plus:SF`
    // (giving the `$f14` group + store much higher priority than `$f10`), so real
    // GCC `sched2` hoists the entire contiguous `$f14` group `[minus $f14, s.s $f14]`
    // ahead of `[plus $f10, s.s $f10]`.
    b0.AddPatternOnly("(set (reg:SF 42 $f10) (plus:SF (reg:SF 44 $f12) (reg:SF 48 $f16)))");
    b0.AddPatternOnly(
        f10_stores_to_spill_slot
            ? "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SF 42 $f10))"
            : "(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SF 42 $f10))");
    b0.AddPatternOnly("(set (reg:SF 46 $f14) (minus:SF (reg:SF 44 $f12) (reg:SF 48 $f16)))");
    b0.AddPatternOnly("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SF 46 $f14))");
    b0.AddPatternOnly("(set (reg:SF 36 $f4) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b0.AddPatternOnly("(set (reg:SF 36 $f4) (div:SF (reg:SF 36 $f4) (reg:SF 44 $f12)))");
    b0.AddPatternOnly("(set (reg:SF 36 $f4) (plus:SF (reg:SF 36 $f4) (reg:SF 48 $f16)))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = pre.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly(f10_stores_to_spill_slot
                          ? "(set (reg:SF 34 $f2) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))))"
                          : "(set (reg:SF 34 $f2) (mem:SF (reg:SI 5 a1)))");
    b1.AddPatternOnly("(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 34 $f2) (reg:SF 36 $f4)))");
    b1.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
    fwd.post_state.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
    return fwd;
  };

  auto find_pos = [](const RtlBasicBlock& blk, std::string_view needle) -> int {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  // Positive: real GCC `sched2` puts `$f14` before `$f10`; `InvertScheduleBlock`
  // restores `$f10` before `$f14` and passes right-inverse replay.
  {
    const auto fwd = run_case(/*f10_stores_to_spill_slot=*/true);
    ASSERT_LT(find_pos(fwd.post_state.rpo_blocks[0], "(set (reg:SF 46 $f14)"),
              find_pos(fwd.post_state.rpo_blocks[0], "(set (reg:SF 42 $f10)"))
        << fwd.post_state.FormatSummary();
    const RtlControlFlowGraph pos = InvertScheduleBlock(fwd.post_state, o2_prof);
    ASSERT_EQ(pos.rpo_blocks.size(), 2u);
    const int pos_f10 = find_pos(pos.rpo_blocks[0], "(set (reg:SF 42 $f10)");
    const int pos_f14 = find_pos(pos.rpo_blocks[0], "(set (reg:SF 46 $f14)");
    ASSERT_GE(pos_f10, 0) << pos.FormatSummary();
    ASSERT_GE(pos_f14, 0) << pos.FormatSummary();
    EXPECT_LT(pos_f10, pos_f14) << pos.FormatSummary();
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(fwd).matches)
        << pos.FormatSummary();
  }
  // Negative: non-spill stack slot `(mem:SF (plus:SI (reg:SI 29 sp) (const_int 16)))`
  // does not rotate.
  {
    const auto fwd = run_case(/*f10_stores_to_spill_slot=*/false);
    ASSERT_LT(find_pos(fwd.post_state.rpo_blocks[0], "(set (reg:SF 46 $f14)"),
              find_pos(fwd.post_state.rpo_blocks[0], "(set (reg:SF 42 $f10)"))
        << fwd.post_state.FormatSummary();
    const RtlControlFlowGraph neg = InvertScheduleBlock(fwd.post_state, o2_prof);
    ASSERT_EQ(neg.rpo_blocks.size(), 2u);
    const int pos_f10 = find_pos(neg.rpo_blocks[0], "(set (reg:SF 42 $f10)");
    const int pos_f14 = find_pos(neg.rpo_blocks[0], "(set (reg:SF 46 $f14)");
    ASSERT_GE(pos_f10, 0) << neg.FormatSummary();
    ASSERT_GE(pos_f14, 0) << neg.FormatSummary();
    EXPECT_LT(pos_f14, pos_f10) << neg.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest,
       RestoreRoundRobinTwoRegSpillOrderUnlabeledFallthroughAndRmwPositiveAndNegative) {
  // Mirrors `reload1.c:3445-3508, 3965-3971, 4757-4870, 5186-5258, 5411`:
  // Part 1 (unlabeled fallthrough FP spill reg): when real GCC `sched2` in `B1`
  // hoists a `$f14` reload (which survives into unlabeled fallthrough `B2`) ahead
  // of a `$f10` reload, `B1` still recognizes both `{42, 46}` and restores `$f10`
  // ahead of `$f14` (positive); if `B2` has `has_label == true`, `$f14` is live-in
  // across a `CODE_LABEL` so it is excluded from `spill_regs` and `B1` does not
  // rotate (negative).
  // Part 2 (inherited FP RMW output reload): an RMW on an already-live spill FPR
  // `$f10` inherits via `reg_last_reload_reg[]` without advancing `last_spill_reg`,
  // so a subsequent `sched2`-reordered `($f14, $f10)` pair in the same block is
  // restored to `($f10, $f14)` (positive); when the earlier `$f10` output reload
  // is write-only (non-RMW), it advances `last_spill_reg` to `$f10`, so the next
  // group stays `$f14` first (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto find_pos = [](const RtlBasicBlock& blk, std::string_view needle) -> int {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  // Part 1: unlabeled fallthrough vs labeled successor for `$f14`.
  {
    auto run_part1 = [&](bool b2_has_label) {
      ClearStage3PerBlockMemoCaches();
      RtlControlFlowGraph pre;
      pre.pass = RtlPassKind::kSched2;
      pre.sideband.is_leaf_function = true;
      pre.sideband.frame_size_bytes = 64;
      pre.sideband.outgoing_args_size = 0;
      pre.sideband.saved_gpr_regnos = {31};
      pre.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
      pre.sideband.basic_block_live_at_start[0] = {4, 44, 48, 29, 31};
      pre.sideband.basic_block_live_at_start[1] = {4, 44, 48, 29, 31};
      pre.sideband.basic_block_live_at_start[2] = {34, 46, 52, 29, 31};
      pre.sideband.basic_block_live_at_start[3] = {34, 52, 29, 31};
      pre.rpo_blocks.resize(4);

      // B0 initializes 4-byte `SFmode` spill slots `[sp+20]`, `[sp+28]`, `[sp+36]`
      // and reloads `[sp+28]` into `$f14` (not live-out of B0) so `$f14` is in
      // `cfg_proven_fp_spill_regs` function-wide.
      auto& b0 = pre.rpo_blocks[0];
      b0.id = 0;
      b0.successors = {1};
      b0.AddPatternOnly("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SF 44 $f12))");
      b0.AddPatternOnly("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SF 48 $f16))");
      b0.AddPatternOnly("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SF 44 $f12))");
      b0.AddPatternOnly("(set (reg:SF 46 $f14) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b0.AddPatternOnly("(set (reg:SF 52 $f20) (plus:SF (reg:SF 46 $f14) (reg:SF 44 $f12)))");
      b0.SyncRtlInsnsFromInstructions();

      // Pre-`sched2` order in `B1`: 3-group round-robin sequence
      // `($f10, $f14, $f10)`; `$f14` feeds high-latency `div:SF` followed by a
      // consumer in `B1` (so real GCC `sched2` hoists `$f14` ahead of the first
      // `$f10` group, producing `($f14, $f10, $f10)`) AND survives across
      // fallthrough into `B2` past a cond jump to `B3`.
      auto& b1 = pre.rpo_blocks[1];
      b1.id = 1;
      b1.has_label = true;
      b1.predecessors = {0};
      b1.successors = {2, 3};
      b1.AddPatternOnly("(set (reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))))");
      b1.AddPatternOnly("(set (reg:SF 52 $f20) (plus:SF (reg:SF 42 $f10) (reg:SF 44 $f12)))");
      b1.AddPatternOnly("(set (reg:SF 46 $f14) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b1.AddPatternOnly("(set (reg:SF 34 $f2) (div:SF (reg:SF 46 $f14) (reg:SF 48 $f16)))");
      b1.AddPatternOnly("(set (reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 36))))");
      b1.AddPatternOnly("(set (reg:SF 52 $f20) (plus:SF (reg:SF 52 $f20) (reg:SF 42 $f10)))");
      b1.AddPatternOnly("(set (reg:SF 34 $f2) (plus:SF (reg:SF 34 $f2) (reg:SF 44 $f12)))");
      b1.AddPatternOnly(
          "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref 3) (pc))) "
          "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
      b1.SyncRtlInsnsFromInstructions();

      auto& b2 = pre.rpo_blocks[2];
      b2.id = 2;
      b2.has_label = b2_has_label;
      b2.predecessors = {1};
      b2.successors = {3};
      b2.AddPatternOnly("(set (reg:SF 34 $f2) (plus:SF (reg:SF 34 $f2) (reg:SF 46 $f14)))");
      b2.SyncRtlInsnsFromInstructions();

      auto& b3 = pre.rpo_blocks[3];
      b3.id = 3;
      b3.has_label = true;
      b3.predecessors = {1, 2};
      b3.AddPatternOnly("(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 52 $f20) (reg:SF 34 $f2)))");
      b3.AddPatternOnly("(use (reg/i:SF 32 $f0))");
      b3.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      b3.SyncRtlInsnsFromInstructions();

      gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
          gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
      fwd.post_state.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
      fwd.post_state.rpo_blocks[2].has_label = b2_has_label;
      return fwd;
    };

    const auto fwd_pos = run_part1(/*b2_has_label=*/false);
    ASSERT_EQ(fwd_pos.post_state.rpo_blocks.size(), 4u) << fwd_pos.post_state.FormatSummary();
    ASSERT_FALSE(fwd_pos.post_state.rpo_blocks[2].has_label);
    ASSERT_LT(find_pos(fwd_pos.post_state.rpo_blocks[1],
                       "(set (reg:SF 46 $f14) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))))"),
              find_pos(fwd_pos.post_state.rpo_blocks[1],
                       "(set (reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))))"))
        << fwd_pos.post_state.FormatSummary();
    const RtlControlFlowGraph pos = InvertScheduleBlock(fwd_pos.post_state, o2_prof);
    ASSERT_EQ(pos.rpo_blocks.size(), 4u);
    const int pos_f10 =
        find_pos(pos.rpo_blocks[1],
                 "(set (reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))))");
    const int pos_f14 =
        find_pos(pos.rpo_blocks[1],
                 "(set (reg:SF 46 $f14) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))))");
    ASSERT_GE(pos_f10, 0) << pos.FormatSummary();
    ASSERT_GE(pos_f14, 0) << pos.FormatSummary();
    EXPECT_LT(pos_f10, pos_f14) << pos.FormatSummary();
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(fwd_pos).matches)
        << pos.FormatSummary();

    const auto fwd_neg = run_part1(/*b2_has_label=*/true);
    ASSERT_EQ(fwd_neg.post_state.rpo_blocks.size(), 4u) << fwd_neg.post_state.FormatSummary();
    ASSERT_TRUE(fwd_neg.post_state.rpo_blocks[2].has_label);
    ASSERT_LT(find_pos(fwd_neg.post_state.rpo_blocks[1],
                       "(set (reg:SF 46 $f14) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))))"),
              find_pos(fwd_neg.post_state.rpo_blocks[1],
                       "(set (reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))))"))
        << fwd_neg.post_state.FormatSummary();
    const RtlControlFlowGraph neg = InvertScheduleBlock(fwd_neg.post_state, o2_prof);
    ASSERT_EQ(neg.rpo_blocks.size(), 4u);
    const int neg_f10 =
        find_pos(neg.rpo_blocks[1],
                 "(set (reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))))");
    const int neg_f14 =
        find_pos(neg.rpo_blocks[1],
                 "(set (reg:SF 46 $f14) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))))");
    ASSERT_GE(neg_f10, 0) << neg.FormatSummary();
    ASSERT_GE(neg_f14, 0) << neg.FormatSummary();
    EXPECT_LT(neg_f14, neg_f10) << neg.FormatSummary();
  }

  // Part 2: inherited FP RMW output reload does not advance `last_spill_reg`,
  // whereas a write-only output reload does.
  {
    auto run_part2 = [&](bool first_out_is_inherited_rmw) {
      ClearStage3PerBlockMemoCaches();
      RtlControlFlowGraph pre;
      pre.pass = RtlPassKind::kSched2;
      pre.sideband.is_leaf_function = true;
      pre.sideband.frame_size_bytes = 64;
      pre.sideband.outgoing_args_size = 0;
      pre.sideband.saved_gpr_regnos = {31};
      pre.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
      pre.sideband.basic_block_live_at_start[0] = {44, 48, 29, 31};
      pre.sideband.basic_block_live_at_start[1] = {44, 48, 52, 54, 29, 31};
      pre.rpo_blocks.resize(2);

      // B0: initialize 4-byte `SFmode` big-endian spill slots `[sp+20]`, `[sp+28]`, `[sp+36]`.
      auto& b0 = pre.rpo_blocks[0];
      b0.id = 0;
      b0.successors = {1};
      b0.AddPatternOnly("(set (reg:SF 52 $f20) (plus:SF (reg:SF 44 $f12) (reg:SF 48 $f16)))");
      b0.AddPatternOnly("(set (reg:SF 54 $f22) (minus:SF (reg:SF 44 $f12) (reg:SF 48 $f16)))");
      b0.AddPatternOnly("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SF 44 $f12))");
      b0.AddPatternOnly("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SF 48 $f16))");
      b0.AddPatternOnly("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SF 52 $f20))");
      b0.SyncRtlInsnsFromInstructions();

      // B1 (labeled): fresh round-robin sequence with Group 0 (`$f10`),
      // Group 1 (`$f14`), then inherited RMW vs write-only output reload on `$f10`
      // (reading `$f22` so it stays after Group 1), then `($f10, $f14)` pair
      // where `$f14` reloads `[sp+36]` and feeds `div:SF`.
      auto& b1 = pre.rpo_blocks[1];
      b1.id = 1;
      b1.has_label = true;
      b1.predecessors = {0};
      b1.AddPatternOnly("(set (reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 20))))");
      b1.AddPatternOnly("(set (reg:SF 54 $f22) (plus:SF (reg:SF 54 $f22) (reg:SF 42 $f10)))");
      b1.AddPatternOnly("(set (reg:SF 46 $f14) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b1.AddPatternOnly("(set (reg:SF 54 $f22) (plus:SF (reg:SF 54 $f22) (reg:SF 46 $f14)))");
      if (first_out_is_inherited_rmw) {
        b1.AddPatternOnly("(set (reg:SF 42 $f10) (plus:SF (reg:SF 42 $f10) (reg:SF 54 $f22)))");
      } else {
        b1.AddPatternOnly("(set (reg:SF 42 $f10) (plus:SF (reg:SF 54 $f22) (reg:SF 48 $f16)))");
      }
      b1.AddPatternOnly("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SF 42 $f10))");
      b1.AddPatternOnly("(set (reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b1.AddPatternOnly("(set (reg:SF 52 $f20) (plus:SF (reg:SF 52 $f20) (reg:SF 42 $f10)))");
      b1.AddPatternOnly("(set (reg:SF 46 $f14) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 36))))");
      b1.AddPatternOnly("(set (reg:SF 54 $f22) (div:SF (reg:SF 54 $f22) (reg:SF 46 $f14)))");
      b1.AddPatternOnly("(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 54 $f22) (reg:SF 52 $f20)))");
      b1.AddPatternOnly("(use (reg/i:SF 32 $f0))");
      b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      b1.SyncRtlInsnsFromInstructions();

      gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
          gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
      fwd.post_state.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
      return fwd;
    };

    const auto fwd_pos = run_part2(/*first_out_is_inherited_rmw=*/true);
    ASSERT_EQ(fwd_pos.post_state.rpo_blocks.size(), 2u);
    ASSERT_LT(find_pos(fwd_pos.post_state.rpo_blocks[1],
                       "(set (reg:SF 46 $f14) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 36))))"),
              find_pos(fwd_pos.post_state.rpo_blocks[1],
                       "(set (reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))))"))
        << fwd_pos.post_state.FormatSummary();
    const RtlControlFlowGraph pos = InvertScheduleBlock(fwd_pos.post_state, o2_prof);
    ASSERT_EQ(pos.rpo_blocks.size(), 2u);
    const int pos_28_f10 =
        find_pos(pos.rpo_blocks[1],
                 "(set (reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))))");
    const int pos_36_f14 =
        find_pos(pos.rpo_blocks[1],
                 "(set (reg:SF 46 $f14) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 36))))");
    ASSERT_GE(pos_28_f10, 0) << pos.FormatSummary();
    ASSERT_GE(pos_36_f14, 0) << pos.FormatSummary();
    EXPECT_LT(pos_28_f10, pos_36_f14) << pos.FormatSummary();
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(fwd_pos).matches)
        << pos.FormatSummary();

    const auto fwd_neg = run_part2(/*first_out_is_inherited_rmw=*/false);
    ASSERT_EQ(fwd_neg.post_state.rpo_blocks.size(), 2u);
    ASSERT_LT(find_pos(fwd_neg.post_state.rpo_blocks[1],
                       "(set (reg:SF 46 $f14) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 36))))"),
              find_pos(fwd_neg.post_state.rpo_blocks[1],
                       "(set (reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))))"))
        << fwd_neg.post_state.FormatSummary();
    const RtlControlFlowGraph neg = InvertScheduleBlock(fwd_neg.post_state, o2_prof);
    ASSERT_EQ(neg.rpo_blocks.size(), 2u);
    const int neg_28_f10 =
        find_pos(neg.rpo_blocks[1],
                 "(set (reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))))");
    const int neg_36_f14 =
        find_pos(neg.rpo_blocks[1],
                 "(set (reg:SF 46 $f14) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 36))))");
    ASSERT_GE(neg_28_f10, 0) << neg.FormatSummary();
    ASSERT_GE(neg_36_f14, 0) << neg.FormatSummary();
    EXPECT_LT(neg_36_f14, neg_28_f10) << neg.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest, ReuniteSplitInputReloadsIncomingArgRmwPositiveAndNegative) {
  // Mirrors `reload.c:1490-1560` + `reload1.c:5276-5356, 5641-6130, 6475-6486`:
  // when real GCC `sched2` on `-mips1` splits an incoming-arg reload
  // `(set (reg:SF 42 $f10) (mem:SF (+ sp 96)))` away from its RMW consumer
  // `(set (reg:SF 42 $f10) (neg:SF (reg:SF 42 $f10)))` (no `REG_DEAD $f10`) by
  // inserting the independent `$t0` integer chain between them,
  // `ReuniteSplitInputReloadsIfVerified` reunites the incoming-arg reload
  // immediately before its RMW consumer and passes live-GCC right-inverse
  // replay (positive). When the RMW consumer carries
  // `(REG_DEAD (reg:SF 42 $f10))`, the reload is not a note-less input reload
  // and stays separated (negative).
  const CompilationProfile mips1_o2{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };
  auto run_case = [&](bool rmw_has_reg_dead) {
    ClearStage3PerBlockMemoCaches();
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.is_leaf_function = true;
    pre.sideband.frame_size_bytes = 64;
    pre.sideband.outgoing_args_size = 0;
    pre.sideband.saved_gpr_regnos = {31};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 44, 48, 29, 31};
    pre.rpo_blocks.resize(1);

    auto& b0 = pre.rpo_blocks[0];
    b0.id = 0;
    // Frame size after GCC prologue emission is 72 (`64 + 8` for `$ra` alignment),
    // so incoming arg offset `96` (`>= 72 + 16`) is a valid incoming stack arg.
    // `lw $t0, 16($sp)` depends on `sp -= 72` and stalls its high-priority
    // integer chain by 1 cycle on `-mips1`, so real GCC `sched2` fills `lw`'s
    // load-delay slot with `l.s $f10, 96($sp)` and issues the higher-priority
    // `$t0` chain BETWEEN `l.s $f10, 96($sp)` and `neg:SF $f10`.
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (reg:SI 5 a1)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (reg:SI 5 a1)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 8 t0))");
    b0.AddPatternOnly("(set (reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 96))))");
    b0.AddPatternOnly(rmw_has_reg_dead ? "(set (reg:SF 42 $f10) (neg:SF (reg:SF 42 $f10))) "
                                         "(expr_list:REG_DEAD (reg:SF 42 $f10) (nil))"
                                       : "(set (reg:SF 42 $f10) (neg:SF (reg:SF 42 $f10)))");
    b0.AddPatternOnly("(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 42 $f10) (reg:SF 44 $f12)))");
    b0.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, mips1_o2.c_flags);
    return fwd;
  };

  auto find_pos = [](const RtlBasicBlock& blk, std::string_view needle) -> int {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  // Positive: real GCC `sched2` splits `l.s $f10, 96($sp)` from `neg.s $f10`
  // with the `$t0` chain; `InvertScheduleBlock` reunites them and passes replay.
  {
    const auto fwd = run_case(/*rmw_has_reg_dead=*/false);
    ASSERT_LT(
        find_pos(fwd.post_state.rpo_blocks[0], "(mem:SF (plus:SI (reg:SI 29 sp) (const_int 96)))") +
            1,
        find_pos(fwd.post_state.rpo_blocks[0], "(neg:SF (reg:SF 42 $f10))"))
        << fwd.post_state.FormatSummary();
    const RtlControlFlowGraph pos = InvertScheduleBlock(fwd.post_state, mips1_o2);
    ASSERT_EQ(pos.rpo_blocks.size(), 1u);
    const int pos_ld =
        find_pos(pos.rpo_blocks[0], "(mem:SF (plus:SI (reg:SI 29 sp) (const_int 96)))");
    const int pos_rmw = find_pos(pos.rpo_blocks[0], "(neg:SF (reg:SF 42 $f10))");
    ASSERT_GE(pos_ld, 0) << pos.FormatSummary();
    ASSERT_GE(pos_rmw, 0) << pos.FormatSummary();
    EXPECT_EQ(pos_ld + 1, pos_rmw) << pos.FormatSummary();
    EXPECT_TRUE(verifier_.VerifySubfunctionBoundaryRightInverse(fwd).matches)
        << pos.FormatSummary();
  }
  // Negative: explicit `(REG_DEAD $f10)` on `neg.s $f10` prevents reuniting.
  {
    const auto fwd = run_case(/*rmw_has_reg_dead=*/true);
    ASSERT_LT(
        find_pos(fwd.post_state.rpo_blocks[0], "(mem:SF (plus:SI (reg:SI 29 sp) (const_int 96)))") +
            1,
        find_pos(fwd.post_state.rpo_blocks[0], "(neg:SF (reg:SF 42 $f10))"))
        << fwd.post_state.FormatSummary();
    const RtlControlFlowGraph neg = InvertScheduleBlock(fwd.post_state, mips1_o2);
    ASSERT_EQ(neg.rpo_blocks.size(), 1u);
    const int pos_ld =
        find_pos(neg.rpo_blocks[0], "(mem:SF (plus:SI (reg:SI 29 sp) (const_int 96)))");
    const int pos_rmw = find_pos(neg.rpo_blocks[0], "(neg:SF (reg:SF 42 $f10))");
    ASSERT_GE(pos_ld, 0) << neg.FormatSummary();
    ASSERT_GE(pos_rmw, 0) << neg.FormatSummary();
    EXPECT_LT(pos_ld + 1, pos_rmw) << neg.FormatSummary();
  }
  // Negative (live-out guard, `reload1.c:2229, 3445-3508, 4757-4868`):
  // when the RMW consumer's overwritten register (`$f10`) reaches block exit
  // live (`basic_block_live_at_start[1]`), it is a cross-block allocated pseudo
  // rather than a block-local `combine_reloads` reload and stays separated.
  {
    ClearStage3PerBlockMemoCaches();
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.is_leaf_function = true;
    pre.sideband.frame_size_bytes = 64;
    pre.sideband.outgoing_args_size = 0;
    pre.sideband.saved_gpr_regnos = {31};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 44, 48, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {44, 29, 31};
    pre.sideband.basic_block_live_at_start[2] = {42, 44, 29, 31};
    pre.rpo_blocks.resize(3);

    auto& b0 = pre.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {2, 1};
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (reg:SI 5 a1)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 8 t0) (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (xor:SI (reg:SI 8 t0) (reg:SI 5 a1)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SI 8 t0))");
    b0.AddPatternOnly("(set (reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 96))))");
    b0.AddPatternOnly("(set (reg:SF 42 $f10) (neg:SF (reg:SF 42 $f10)))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (eq:SI (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))");
    b0.SyncRtlInsnsFromInstructions();

    auto& b1 = pre.rpo_blocks[1];
    b1.id = 1;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (reg/i:SF 32 $f0) (reg:SF 44 $f12))");
    b1.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    auto& b2 = pre.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {0};
    b2.AddPatternOnly("(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 42 $f10) (reg:SF 44 $f12)))");
    b2.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b2.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b2.SyncRtlInsnsFromInstructions();

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, mips1_o2.c_flags);
    ASSERT_LT(
        find_pos(fwd.post_state.rpo_blocks[0], "(mem:SF (plus:SI (reg:SI 29 sp) (const_int 96)))") +
            1,
        find_pos(fwd.post_state.rpo_blocks[0], "(neg:SF (reg:SF 42 $f10))"))
        << fwd.post_state.FormatSummary();
    const RtlControlFlowGraph neg = InvertScheduleBlock(fwd.post_state, mips1_o2);
    ASSERT_EQ(neg.rpo_blocks.size(), 3u);
    const int pos_ld =
        find_pos(neg.rpo_blocks[0], "(mem:SF (plus:SI (reg:SI 29 sp) (const_int 96)))");
    const int pos_rmw = find_pos(neg.rpo_blocks[0], "(neg:SF (reg:SF 42 $f10))");
    ASSERT_GE(pos_ld, 0) << neg.FormatSummary();
    ASSERT_GE(pos_rmw, 0) << neg.FormatSummary();
    EXPECT_LT(pos_ld + 1, pos_rmw) << neg.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest, RestoreAdjacentInputReloadOperandOrderNoteLessCallUsedGprConst) {
  // Mirrors `reload1.c:569, 6475-6486`: a note-less call-used GPR constant
  // reload (`$14 = 1`) reordered by `sched2` after a sibling spill-slot load
  // (`$15 = mem[sp+36]`) restores consumer operand order when the consumer has
  // no `REG_DEAD $14` (positive), and stays untouched when the consumer carries
  // `REG_DEAD $14` (negative).
  const CompilationProfile mips1_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  auto find_pos = [](const RtlBasicBlock& blk, absl::string_view needle) -> int {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  auto run_case = [&](bool const_has_reg_dead) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    // `min_prologue_save_off = 16 + 24 = 40` -> bucket 32 -> SI spill at `32 + 4 = 36`.
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.sideband.basic_block_live_at_start[0] = {5, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {29, 31};
    cfg.rpo_blocks.resize(2);

    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 5 a1)) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    // A trailing mid-block `NOTE_INSN_LOOP_BEG` disables
    // `UnscheduleSched2BlockWithOptions` while `RunVerifiedRoundRobinPostPass`
    // invokes `RestoreAdjacentInputReloadOperandOrder` with exact `kSched2` replay.
    b1.AddPatternOnly("(set (reg:SI 15 t7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b1.AddPatternOnly("(set (reg:SI 14 t6) (const_int 1))");
    b1.AddPatternOnly(const_has_reg_dead
                          ? "(set (reg:SI 2 v0) (ior:SI (reg:SI 14 t6) (reg:SI 15 t7))) "
                            "(expr_list:REG_DEAD (reg:SI 14 t6) "
                            "(expr_list:REG_DEAD (reg:SI 15 t7) (nil)))"
                          : "(set (reg:SI 2 v0) (ior:SI (reg:SI 14 t6) (reg:SI 15 t7)))");
    b1.AddPatternOnly("(note NOTE_INSN_LOOP_BEG)");
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 3)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    return InvertScheduleBlock(cfg, mips1_prof);
  };

  // Positive: `sched2` hoisted the spill load ahead of `(const_int 1)`;
  // `InvertScheduleBlock` restores `(const_int 1)` ahead of the spill load.
  {
    const RtlControlFlowGraph lifted = run_case(/*const_has_reg_dead=*/false);
    ASSERT_EQ(lifted.rpo_blocks.size(), 2u);
    EXPECT_LT(find_pos(lifted.rpo_blocks[1], "(reg:SI 14 t6) (const_int 1)"),
              find_pos(lifted.rpo_blocks[1], "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 36)))"))
        << lifted.FormatSummary();
  }

  // Negative: when the consumer has `(REG_DEAD (reg:SI 14 t6))`, it is not a
  // note-less reload rematerialization and the order is not swapped.
  {
    const RtlControlFlowGraph lifted = run_case(/*const_has_reg_dead=*/true);
    ASSERT_EQ(lifted.rpo_blocks.size(), 2u);
    EXPECT_LT(find_pos(lifted.rpo_blocks[1], "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 36)))"),
              find_pos(lifted.rpo_blocks[1], "(reg:SI 14 t6) (const_int 1)"))
        << lifted.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest,
       RestoreAdjacentInputReloadOperandOrderGprConstRmwGuardAndCalleeSaved) {
  // Mirrors `reload1.c:569, 2271, 6475-6486`:
  // - Negative: an RMW consumer overwriting a non-reload `const_int` register
  //   `r1` omits `REG_DEAD` in `flow.c`; `RestoreAdjacentInputReloadOperandOrder`
  //   must NOT swap `i` and `i + 1`.
  // - Positive: an allocatable callee-saved GPR (`$16 s0`) holding a note-less
  //   `const_int` input reload feeding a non-RMW consumer restores operand order.
  const CompilationProfile mips1_prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  auto find_pos = [](const RtlBasicBlock& blk, absl::string_view needle) -> int {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  auto run_case = [&](const std::string& const_reg, const std::string& cons_dst) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.frame_size_bytes = 24;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.sideband.basic_block_live_at_start[0] = {5, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {29, 31};
    cfg.rpo_blocks.resize(2);

    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 5 a1)) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (reg:SI 15 t7) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b1.AddPatternOnly(absl::StrCat("(set ", const_reg, " (const_int 1))"));
    b1.AddPatternOnly(absl::StrCat("(set ", cons_dst, " (ior:SI ", const_reg, " (reg:SI 15 t7)))"));
    b1.AddPatternOnly("(note NOTE_INSN_LOOP_BEG)");
    b1.AddPatternOnly(absl::StrCat("(set (reg/i:SI 2 v0) (plus:SI ", cons_dst, " (const_int 3)))"));
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    return InvertScheduleBlock(cfg, mips1_prof);
  };

  // Negative: RMW consumer overwrites `(reg:SI 14 t6)` (omitting `REG_DEAD` in
  // `flow.c`); must NOT swap spill load and `(const_int 1)`.
  {
    const RtlControlFlowGraph lifted = run_case("(reg:SI 14 t6)", "(reg:SI 14 t6)");
    ASSERT_EQ(lifted.rpo_blocks.size(), 2u);
    EXPECT_LT(find_pos(lifted.rpo_blocks[1], "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 36)))"),
              find_pos(lifted.rpo_blocks[1], "(reg:SI 14 t6) (const_int 1)"))
        << lifted.FormatSummary();
  }

  // Positive: allocatable callee-saved GPR `(reg:SI 16 s0)` with non-RMW
  // consumer restores `(const_int 1)` ahead of the sibling spill load.
  {
    const RtlControlFlowGraph lifted = run_case("(reg:SI 16 s0)", "(reg:SI 2 v0)");
    ASSERT_EQ(lifted.rpo_blocks.size(), 2u);
    EXPECT_LT(find_pos(lifted.rpo_blocks[1], "(reg:SI 16 s0) (const_int 1)"),
              find_pos(lifted.rpo_blocks[1], "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 36)))"))
        << lifted.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest, RestoreEntryBlockMultiRegGprRoundRobinOrderPositiveAndNegative) {
  // Mirrors `reload1.c:2229, 3716-3721, 4757-4868`: when `n_spills >= 3`
  // (`{14, 15, 24, 25}`) and `sched2` reorders block-0 spill groups (`$24/$25`
  // ahead of `$14/$15`), `RestoreEntryBlockMultiRegGprRoundRobinOrder` restores
  // `$14/$15` ahead of `$24/$25` in block 0 (positive), and leaves a non-entry
  // block (`b > 0`) untouched (negative).
  const CompilationProfile o2_prof{
      .optimize_level = 2, .c_flags = {"-O2", "-fno-schedule-insns", "-mips2", "-mcpu=r4000"}};

  auto find_pos = [](const RtlBasicBlock& blk, absl::string_view needle) -> int {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  auto run_case = [&](bool put_groups_in_b0) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    // `min_prologue_save_off = 16 + 40 = 56` -> contiguous 8-byte spill buckets:
    // 48 (`DI` at 48), 40 (`SI` at 44 = 40+4), 32 (`DI` at 32).
    cfg.sideband.frame_size_bytes = 40;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(put_groups_in_b0 ? 3 : 4);
    for (size_t i = 0; i < cfg.rpo_blocks.size(); ++i) {
      cfg.rpo_blocks[i].id = static_cast<uint32_t>(i);
      cfg.sideband.basic_block_live_at_start[static_cast<int>(i)] = {4, 5, 29, 31};
    }

    const size_t target_b = put_groups_in_b0 ? 0 : 1;
    const size_t use_b = target_b + 1;
    const size_t exit_b = target_b + 2;
    if (!put_groups_in_b0) {
      cfg.rpo_blocks[0].successors = {1};
      cfg.rpo_blocks[0].AddPatternOnly(
          "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 4 a0))");
      cfg.rpo_blocks[1].has_label = true;
      cfg.rpo_blocks[1].predecessors = {0};
    }
    // Exact `kSched2` output of `[t6=1, sd t6 32(sp), t8=7, sd t8 48(sp), lw t9 44(sp), bgtz t9]`:
    RtlBasicBlock& tb = cfg.rpo_blocks[target_b];
    tb.successors = {exit_b, use_b};
    tb.AddPatternOnly("(set (reg:DI 24 t8) (const_int 7))");
    tb.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:DI 24 t8))");
    tb.AddPatternOnly("(set (reg:SI 25 t9) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    tb.AddPatternOnly("(set (reg:DI 14 t6) (const_int 1))");
    tb.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:DI 14 t6))");
    tb.AddPatternOnly(
        absl::StrCat("(set (pc) (if_then_else (gt:SI (reg:SI 25 t9) (const_int 0)) "
                     "(label_ref ",
                     exit_b, ") (pc)))"));

    RtlBasicBlock& ub = cfg.rpo_blocks[use_b];
    ub.predecessors = {target_b};
    ub.successors = {exit_b};
    ub.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 4 a0))");
    ub.AddPatternOnly("(set (reg:DI 14 t6) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))))");
    ub.AddPatternOnly("(set (mem:DI (reg:SI 5 a1)) (reg:DI 14 t6))");
    ub.AddPatternOnly("(set (reg:DI 24 t8) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 48))))");
    ub.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 5 a1) (const_int 8))) (reg:DI 24 t8))");
    ub.AddPatternOnly("(set (reg:SI 25 t9) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    ub.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int 16))) (reg:SI 25 t9))");

    RtlBasicBlock& eb = cfg.rpo_blocks[exit_b];
    eb.has_label = true;
    eb.predecessors = {target_b, use_b};
    eb.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    eb.AddPatternOnly("(use (reg/i:SI 2 v0))");

    return InvertScheduleBlock(cfg, o2_prof);
  };

  // Positive: in entry block B0, `InvertScheduleBlock` restores `$14/$15`
  // ahead of `$24/$25` (verified by exact `kSched2` replay).
  {
    const RtlControlFlowGraph lifted = run_case(/*put_groups_in_b0=*/true);
    EXPECT_LT(find_pos(lifted.rpo_blocks[0], "(reg:DI 14 t6) (const_int 1)"),
              find_pos(lifted.rpo_blocks[0], "(reg:DI 24 t8) (const_int 7)"))
        << lifted.FormatSummary();
  }

  // Negative: in non-entry block B1 (`b > 0`), `RestoreEntryBlockMultiRegGprRoundRobinOrder`
  // does not run, so `$24/$25` stays ahead of `$14/$15`.
  {
    const RtlControlFlowGraph lifted = run_case(/*put_groups_in_b0=*/false);
    EXPECT_LT(find_pos(lifted.rpo_blocks[1], "(reg:DI 24 t8) (const_int 7)"),
              find_pos(lifted.rpo_blocks[1], "(reg:DI 14 t6) (const_int 1)"))
        << lifted.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest, RestoreEntryBlockMultiRegGprRoundRobinOrderCalleeSavedAndFpMdWrap) {
  const CompilationProfile o2_prof{
      .optimize_level = 2, .c_flags = {"-O2", "-fno-schedule-insns", "-mips2", "-mcpu=r4000"}};

  auto find_pos = [](const RtlBasicBlock& blk, absl::string_view needle) -> int {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };

  // Positive (`reload1.c:702, 2271`): callee-saved GPR `$16 s0` saved in B0's
  // prologue (`b0_prol.saved_regs`) is included in `spill_words = {16, 24}`
  // (`n_spills == 2`), restoring `$16` ahead of `$24` in B0.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    // `min_prologue_save_off = 16 + 32 = 48` -> contiguous 8-byte spill buckets
    // 40 (`SI` at 44 = 40+4) and 32 (`SI` at 36 = 32+4); prologue save of `$16 s0`
    // at 48 (`>= min_prologue_save_off`).
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.rpo_blocks.resize(3);
    for (size_t i = 0; i < cfg.rpo_blocks.size(); ++i) {
      cfg.rpo_blocks[i].id = static_cast<uint32_t>(i);
    }
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 16, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {4, 5, 29, 31};
    cfg.sideband.basic_block_live_at_start[2] = {4, 5, 29, 31};

    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.successors = {2, 1};
    // Exact `kSched2` output of:
    // `[sp-=56, sw s0 48(sp), sw a1 (a0), s0=1, sw s0 36(sp), lw t8 44(sp), bgtz t8]`.
    // The memory store `sw a1 (a0)` keeps the prologue save `sw s0 48(sp)`
    // contiguous after `sp-=56`, while `sched2` hoists critical-path `lw t8`
    // ahead of `s0=1; sw s0 36(sp)`.
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -56)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:SI 16 s0))");
    b0.AddPatternOnly("(set (mem:SI (reg:SI 4 a0)) (reg:SI 5 a1))");
    b0.AddPatternOnly("(set (reg:SI 24 t8) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (const_int 1))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 16 s0))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (gt:SI (reg:SI 24 t8) (const_int 0)) (label_ref 2) (pc)))");

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 4 a0))");
    b1.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b1.AddPatternOnly("(set (mem:SI (reg:SI 5 a1)) (reg:SI 16 s0))");
    b1.AddPatternOnly("(set (reg:SI 24 t8) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 5 a1) (const_int 4))) (reg:SI 24 t8))");

    RtlBasicBlock& b2 = cfg.rpo_blocks[2];
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");

    const RtlControlFlowGraph lifted = InvertScheduleBlock(cfg, o2_prof);
    EXPECT_LT(find_pos(lifted.rpo_blocks[0], "(reg:SI 16 s0) (const_int 1)"),
              find_pos(lifted.rpo_blocks[0], "(reg:SI 24 t8) (mem:SI"))
        << lifted.FormatSummary();
  }

  // Negative (`reload1.c:3716-3721, 3775, 4757-4768, 4860`) + positive control:
  // with a plain non-spill store between `$14/$15` and (`lw $14`, `$24/$25`),
  // B0 round-robin restores `$24/$25` ahead of `lw $14`; with an intervening FP
  // (`$f0` = 32) or MD (`LO` = 65) spill reload that wraps `last_spill_reg`
  // back to `sorted_spills[0]` (`$14`), `lw $14` stays strictly ahead of
  // `$24/$25`.
  enum class InterveningKind { kPlainStoreControl, kFpSpillWrap, kMdSpillWrap };
  for (InterveningKind kind : {InterveningKind::kPlainStoreControl, InterveningKind::kFpSpillWrap,
                               InterveningKind::kMdSpillWrap}) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_pointer_needed = false;
    // `min_prologue_save_off = 16 + 40 = 56` -> contiguous 8-byte spill buckets:
    // 48 (`DI` at 48), 40 (`SI` at 44), 32 (`DI` at 32), 24 (`SF` at 28).
    cfg.sideband.frame_size_bytes = 40;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    if (kind == InterveningKind::kFpSpillWrap) {
      cfg.sideband.saved_fpr_regnos = {52, 54, 56, 58, 60, 62};
    }
    cfg.rpo_blocks.resize(3);
    for (size_t i = 0; i < cfg.rpo_blocks.size(); ++i) {
      cfg.rpo_blocks[i].id = static_cast<uint32_t>(i);
      cfg.sideband.basic_block_live_at_start[static_cast<int>(i)] = {4, 5, 29, 31};
    }

    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.successors = {2, 1};
    b0.AddPatternOnly("(set (reg:DI 14 t6) (const_int 1))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:DI 14 t6))");
    if (kind == InterveningKind::kPlainStoreControl) {
      b0.AddPatternOnly("(set (mem:SI (reg:SI 5 a1)) (reg:SI 4 a0))");
    } else if (kind == InterveningKind::kMdSpillWrap) {
      b0.AddPatternOnly("(set (reg:SI 8 t0) (reg:SI 65 lo))");
      b0.AddPatternOnly("(set (mem:SI (reg:SI 5 a1)) (reg:SI 8 t0))");
    } else {
      b0.AddPatternOnly("(set (reg:SF 32 $f0) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b0.AddPatternOnly("(set (mem:SF (reg:SI 5 a1)) (reg:SF 32 $f0))");
    }
    b0.AddPatternOnly("(set (reg:SI 14 t6) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    b0.AddPatternOnly("(set (reg:DI 24 t8) (const_int 7))");
    b0.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:DI 24 t8))");
    b0.AddPatternOnly(
        "(set (pc) (if_then_else (gt:SI (reg:SI 14 t6) (const_int 0)) (label_ref 2) (pc)))");

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.predecessors = {0};
    b1.successors = {2};
    if (kind == InterveningKind::kFpSpillWrap) {
      b1.AddPatternOnly("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SF 44 $f12))");
    }
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 4 a0))");
    b1.AddPatternOnly("(set (reg:DI 14 t6) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 32))))");
    b1.AddPatternOnly("(set (mem:DI (reg:SI 5 a1)) (reg:DI 14 t6))");
    b1.AddPatternOnly("(set (reg:DI 24 t8) (mem:DI (plus:SI (reg:SI 29 sp) (const_int 48))))");
    b1.AddPatternOnly("(set (mem:DI (plus:SI (reg:SI 5 a1) (const_int 8))) (reg:DI 24 t8))");

    RtlBasicBlock& b2 = cfg.rpo_blocks[2];
    b2.has_label = true;
    b2.predecessors = {0, 1};
    b2.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");

    const RtlControlFlowGraph lifted = InvertScheduleBlock(cfg, o2_prof);
    const int pos_t6_ld = find_pos(lifted.rpo_blocks[0], "(reg:SI 14 t6) (mem:SI");
    const int pos_t8 = find_pos(lifted.rpo_blocks[0], "(reg:DI 24 t8) (const_int 7)");
    if (kind == InterveningKind::kPlainStoreControl) {
      EXPECT_LT(pos_t8, pos_t6_ld) << lifted.FormatSummary();
    } else {
      EXPECT_LT(pos_t6_ld, pos_t8) << "kind=" << static_cast<int>(kind) << "\n"
                                   << lifted.FormatSummary();
    }
  }
}

TEST_F(InvertScheduleBlockTest,
       RestoreNestedUnpairedRegLibcallRetvalsTriggeredByLaterCallAndGuardedWhenAlone) {
  // Mirrors `sched.c:4803-4818` (`schedule_block`): an unpaired
  // `(clobber (reg:DI dh)) (REG_LIBCALL)` whose `REG_RETVAL` self-move was
  // deleted by `sched2` is restored when a `CALL_INSN` appears later in the
  // block (positive), and is NOT fabricated when no later call or `REG_RETVAL`
  // exists anywhere in the CFG (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  auto run_case = [&](bool has_later_call) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(clobber (reg:DI 18 s2)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 18 s2) 1) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil)))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 18 s2) 0) (const_int 0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil))");
    if (has_later_call) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"__divdi3\"))) "
          "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
    } else {
      b0.AddPatternOnly("(set (reg:DI 2 v0) (reg:DI 18 s2))");
    }
    b0.AddPatternOnly("(set (mem:DI (reg:SI 5 a1)) (reg:DI 18 s2))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return InvertThreadPrologueAndEpilogueInsns(cfg, o2_prof);
  };

  const RtlControlFlowGraph pos = run_case(/*has_later_call=*/true);
  EXPECT_NE(pos.FormatSummary().find("(set (reg:DI 18 s2) (reg:DI 18 s2)) (insn_list:REG_RETVAL"),
            std::string::npos)
      << pos.FormatSummary();

  const RtlControlFlowGraph neg = run_case(/*has_later_call=*/false);
  EXPECT_EQ(neg.FormatSummary().find("REG_RETVAL"), std::string::npos) << neg.FormatSummary();

  // Positive (`optabs.c:2507-2524`, `expr.c:940-985`): restored `REG_RETVAL`
  // self-move carries `(expr_list:REG_EQUAL (zero_extend:DI (reg:SI 4 a0)) (nil))`
  // for zero-fill `word0`, `(sign_extend:DI (reg:SI 4 a0))` for `ashiftrt 31`,
  // and omits `REG_EQUAL` for a non-extend `word0` (negative).
  EXPECT_NE(pos.FormatSummary().find("(set (reg:DI 18 s2) (reg:DI 18 s2)) (insn_list:REG_RETVAL "
                                     "(expr_list:REG_EQUAL (zero_extend:DI (reg:SI 4 a0)) (nil)))"),
            std::string::npos)
      << pos.FormatSummary();
  auto run_word0_case = [&](std::string_view word0_insn) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(clobber (reg:DI 18 s2)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 18 s2) 1) (reg:SI 4 a0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly(std::string(word0_insn));
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"__divdi3\"))) "
        "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (mem:DI (reg:SI 5 a1)) (reg:DI 18 s2))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return InvertThreadPrologueAndEpilogueInsns(cfg, o2_prof);
  };
  const RtlControlFlowGraph sign_pos = run_word0_case(
      "(set (subreg:SI (reg:DI 18 s2) 0) (ashiftrt:SI (reg:SI 4 a0) (const_int 31))) "
      "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil)))");
  EXPECT_NE(
      sign_pos.FormatSummary().find("(set (reg:DI 18 s2) (reg:DI 18 s2)) (insn_list:REG_RETVAL "
                                    "(expr_list:REG_EQUAL (sign_extend:DI (reg:SI 4 a0)) (nil)))"),
      std::string::npos)
      << sign_pos.FormatSummary();
  const RtlControlFlowGraph non_ext_neg = run_word0_case(
      "(set (subreg:SI (reg:DI 18 s2) 0) (const_int 7)) "
      "(expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil))");
  EXPECT_NE(non_ext_neg.FormatSummary().find(
                "(set (reg:DI 18 s2) (reg:DI 18 s2)) (insn_list:REG_RETVAL (nil))"),
            std::string::npos)
      << non_ext_neg.FormatSummary();
  EXPECT_EQ(non_ext_neg.FormatSummary().find("REG_EQUAL"), std::string::npos)
      << non_ext_neg.FormatSummary();

  // Negative (F2 reaching-def guard, `optabs.c:2507-2524`): a plain unrelated
  // `SImode` register `word0_src` (`(reg:SI 6 a2)`) with no reaching `ashiftrt
  // 31` or `(const_int 0)` def in `block` MUST NOT fabricate a bogus
  // `(REG_EQUAL (sign_extend:DI (reg:SI 4 a0)))` note.
  const RtlControlFlowGraph plain_reg_neg = run_word0_case(
      "(set (subreg:SI (reg:DI 18 s2) 0) (reg:SI 6 a2)) "
      "(expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil))");
  EXPECT_NE(plain_reg_neg.FormatSummary().find(
                "(set (reg:DI 18 s2) (reg:DI 18 s2)) (insn_list:REG_RETVAL (nil))"),
            std::string::npos)
      << plain_reg_neg.FormatSummary();
  EXPECT_EQ(plain_reg_neg.FormatSummary().find("REG_EQUAL"), std::string::npos)
      << plain_reg_neg.FormatSummary();

  // Positive vs Negative (reaching-def tracing in `InferNoConflictDiRetvalRegEqual`):
  // when `word0_src` (`$t2`) is defined by `(ashiftrt:SI (reg:SI 4 a0) (const_int 31))`
  // or `(const_int 0)` earlier in the block without an intervening clobber,
  // `REG_EQUAL` is inferred (`sign_extend:DI` / `zero_extend:DI`); an intervening
  // clobber of `$t2` with an unrelated register suppresses `REG_EQUAL`.
  auto run_reaching_word0_case = [&](const std::vector<std::string>& prefix_insns) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31};
    cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    for (const std::string& p : prefix_insns) {
      b0.AddPatternOnly(p);
    }
    b0.AddPatternOnly("(clobber (reg:DI 18 s2)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 18 s2) 1) (reg:SI 4 a0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 18 s2) 0) (reg:SI 10 t2)) "
        "(expr_list:REG_DEAD (reg:SI 10 t2) (expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil)))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"__divdi3\"))) "
        "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(set (mem:DI (reg:SI 5 a1)) (reg:DI 18 s2))");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    return InvertThreadPrologueAndEpilogueInsns(cfg, o2_prof);
  };
  const RtlControlFlowGraph reach_sign_pos =
      run_reaching_word0_case({"(set (reg:SI 10 t2) (ashiftrt:SI (reg:SI 4 a0) (const_int 31)))"});
  EXPECT_NE(reach_sign_pos.FormatSummary().find(
                "(set (reg:DI 18 s2) (reg:DI 18 s2)) (insn_list:REG_RETVAL "
                "(expr_list:REG_EQUAL (sign_extend:DI (reg:SI 4 a0)) (nil)))"),
            std::string::npos)
      << reach_sign_pos.FormatSummary();
  const RtlControlFlowGraph reach_zero_pos =
      run_reaching_word0_case({"(set (reg:SI 10 t2) (const_int 0))"});
  EXPECT_NE(reach_zero_pos.FormatSummary().find(
                "(set (reg:DI 18 s2) (reg:DI 18 s2)) (insn_list:REG_RETVAL "
                "(expr_list:REG_EQUAL (zero_extend:DI (reg:SI 4 a0)) (nil)))"),
            std::string::npos)
      << reach_zero_pos.FormatSummary();
  const RtlControlFlowGraph reach_clobbered_neg =
      run_reaching_word0_case({"(set (reg:SI 10 t2) (ashiftrt:SI (reg:SI 4 a0) (const_int 31)))",
                               "(set (reg:SI 10 t2) (reg:SI 6 a2))"});
  EXPECT_EQ(reach_clobbered_neg.FormatSummary().find("REG_EQUAL"), std::string::npos)
      << reach_clobbered_neg.FormatSummary();

  // Positive (later block `REG_RETVAL` without any call): `later_block_has_retval`
  // propagates backwards across blocks so B0 closes its unpaired `REG_LIBCALL`
  // before B1's `REG_RETVAL` (`gcc_context.cc:3427-3450`).
  {
    RtlControlFlowGraph multi_cfg;
    multi_cfg.pass = RtlPassKind::kSched2;
    multi_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    multi_cfg.sideband.basic_block_live_at_start[1] = {4, 5, 18, 19, 29, 31};
    multi_cfg.rpo_blocks.resize(2);
    RtlBasicBlock& b0 = multi_cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(clobber (reg:DI 18 s2)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 18 s2) 1) (reg:SI 4 a0)) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil)))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 18 s2) 0) (const_int 0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil))");
    RtlBasicBlock& b1 = multi_cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (reg:DI 2 v0) (reg:DI 18 s2)) (insn_list:REG_RETVAL (nil))");
    b1.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    const RtlControlFlowGraph lifted = InvertThreadPrologueAndEpilogueInsns(multi_cfg, o2_prof);
    ASSERT_EQ(lifted.rpo_blocks.size(), 2u);
    const bool b0_has_retval =
        std::any_of(lifted.rpo_blocks[0].instructions.begin(),
                    lifted.rpo_blocks[0].instructions.end(), [](const std::string& s) {
                      return s.find("(set (reg:DI 18 s2) (reg:DI 18 s2)) (insn_list:REG_RETVAL") !=
                             std::string::npos;
                    });
    EXPECT_TRUE(b0_has_retval) << lifted.FormatSummary();
  }

  // Negative (no duplicate): when `src == dh` (`REG_NO_CONFLICT (reg:SI 4 a0)`)
  // and `RestoreSched2PreScheduleDeletedNoopMoves` already restores the
  // `REG_RETVAL (REG_EQUAL (sign_extend:DI ...))` self-move right after the
  // `subreg 0` shift that reads `reg:SI 4`, `RestoreNestedUnpairedRegLibcallRetvals`
  // must see that existing `REG_RETVAL` and emit zero duplicates.
  {
    RtlControlFlowGraph overlap_cfg;
    overlap_cfg.pass = RtlPassKind::kSched2;
    overlap_cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    overlap_cfg.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = overlap_cfg.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(clobber (reg:DI 4 a0)) (insn_list:REG_LIBCALL (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 4 a0) 1) (reg:SI 4 a0)) "
        "(expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil))");
    b0.AddPatternOnly(
        "(set (subreg:SI (reg:DI 4 a0) 0) (ashiftrt:SI (reg:SI 4 a0) (const_int 31))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_NO_CONFLICT (reg:SI 4 a0) (nil)))");
    b0.AddPatternOnly("(set (mem:DI (reg:SI 5 a1)) (reg:DI 4 a0))");
    b0.AddPatternOnly(
        "(parallel[ (set (reg:DI 2 v0) (call (mem:SI (symbol_ref:SI (\"__fixdfdi\"))) "
        "(const_int 0))) (clobber (reg:SI 31 ra)) ] )");
    b0.AddPatternOnly("(use (reg/i:DI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    const RtlControlFlowGraph lifted = InvertThreadPrologueAndEpilogueInsns(overlap_cfg, o2_prof);
    int retval_count = 0;
    for (const std::string& raw : lifted.rpo_blocks[0].instructions) {
      if (raw.find("REG_RETVAL") != std::string::npos) {
        ++retval_count;
      }
    }
    EXPECT_EQ(retval_count, 1) << lifted.FormatSummary();
    EXPECT_NE(lifted.FormatSummary().find("REG_EQUAL (sign_extend:DI"), std::string::npos)
        << lifted.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest,
       CrossBankSpillWrapBarrierAndDummyReloadExclusionRestoreRoundRobinOrder) {
  // Mirrors `reload1.c:3445-3508, 3716-3721, 3975-3981, 4757-4860`,
  // `reload.c:1313, 1451-1457, 1624-1740`, and `config/mips/mips.h:1217-1238`:
  // 1. A non-pinned, non-boundary FPR (`$f12` = 44) copied to a callee-saved
  //    GPR via `mfc1` `(set (reg:DF 18 s2) (reg:DF 44 $f12))` MUST be excluded
  //    from `CollectBlockProvenFpSpillRegs` whenever an earlier instruction in
  //    the block carries a `REG_DEAD` note overlapping its register span
  //    (`{44, 45}`, tested for both full `DFmode` `$f12` and upper-word
  //    `SFmode` `$f13`), leaving the true 2-reg FP spill bank `{$f14, $f16}`
  //    so `RestoreRoundRobinTwoRegSpillOrder` restores alternating
  //    `($f14, $f16, $f14)` round-robin order (positive) AND the contiguous FP
  //    wrap run resets the GPR round-robin pointer (`$t0` sinks cleanly past
  //    the wrap run).
  // 2. Negative: without any overlapping `REG_DEAD` note on `$f12`/`$f13`,
  //    `mfc1` adds `$f12` into `proven_fp_spill_regs` (`{$f12, $f14, $f16}`,
  //    size 3 != 2), so the 2-reg FP round-robin pass does NOT reorder the FP
  //    groups — producing a strictly distinct FP order from `pos` while still
  //    maintaining exact `kScheduleBlockSched2` right-inverse.
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto find_pos = [](const RtlBasicBlock& blk, std::string_view sub) {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(sub) != std::string::npos) {
        return i;
      }
    }
    return blk.instructions.size();
  };

  enum class F12DeadMode { kFullDf, kUpperWordSf, kNone };
  auto run_dummy_reload_case = [&](F12DeadMode dead_mode) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 24;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.basic_block_live_at_start[0] = {4, 16, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {4, 16, 29, 31, 52, 54, 56, 58, 60, 62};
    pre.rpo_blocks.resize(2);
    // B0: use all 6 callee-saved FP pairs (`$f20..$f30`) so
    // `thread_prologue_and_epilogue_insns` saves all of them above the 24-byte
    // local spill frame (`[sp+16]`, `[sp+24]`, `[sp+32]`), proving all three
    // buckets as FP reload spill slots (`stack_frame_slot_classifier.cc`).
    RtlBasicBlock& b0 = pre.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:DF 52 $f20) (mem/u:DF (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:DF 54 $f22) (mem/u:DF (plus:SI (reg:SI 4 a0) (const_int 8))))");
    b0.AddPatternOnly("(set (reg:DF 56 $f24) (mem/u:DF (plus:SI (reg:SI 4 a0) (const_int 16))))");
    b0.AddPatternOnly("(set (reg:DF 58 $f26) (mem/u:DF (plus:SI (reg:SI 4 a0) (const_int 24))))");
    b0.AddPatternOnly("(set (reg:DF 60 $f28) (mem/u:DF (plus:SI (reg:SI 4 a0) (const_int 32))))");
    b0.AddPatternOnly("(set (reg:DF 62 $f30) (mem/u:DF (plus:SI (reg:SI 4 a0) (const_int 40))))");
    b0.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:DF 52 $f20))");
    b0.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DF 54 $f22))");
    b0.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:DF 56 $f24))");

    // B1: contains the early `$f12`/`$f13` use (controlling `reg_dead_fprs`),
    // the cross-bank `mfc1` dummy-reload `(set (reg:DF 18 s2) (reg:DF 44 $f12))`,
    // and three FP reload groups where Group 3 (`[sp+24]`, `$f14`) feeds
    // 36-cycle `div:DF` so `sched2` schedules `[sp+16]($f14) < [sp+24]($f14) <
    // [sp+32]($f16)`.
    RtlBasicBlock& b1 = pre.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    if (dead_mode == F12DeadMode::kUpperWordSf) {
      b1.AddPatternOnly("(set (reg:SF 45 $f13) (mem/u:SF (plus:SI (reg:SI 4 a0) (const_int 48))))");
      b1.AddPatternOnly(
          "(set (reg:SF 36 $f4) (plus:SF (reg:SF 45 $f13) (reg:SF 45 $f13))) "
          "(expr_list:REG_DEAD (reg:SF 45 $f13) (nil))");
    } else {
      b1.AddPatternOnly("(set (reg:DF 44 $f12) (mem/u:DF (plus:SI (reg:SI 4 a0) (const_int 48))))");
      b1.AddPatternOnly(dead_mode == F12DeadMode::kFullDf
                            ? "(set (reg:DF 36 $f4) (plus:DF (reg:DF 52 $f20) (reg:DF 44 $f12))) "
                              "(expr_list:REG_DEAD (reg:DF 44 $f12) (nil))"
                            : "(set (reg:DF 36 $f4) (plus:DF (reg:DF 52 $f20) (reg:DF 44 $f12)))");
    }
    b1.AddPatternOnly("(set (reg:DF 44 $f12) (plus:DF (reg:DF 58 $f26) (reg:DF 60 $f28)))");
    b1.AddPatternOnly("(set (reg:DF 18 s2) (reg:DF 44 $f12))");
    b1.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 16 s0) (const_int 24))) (reg:DF 18 s2))");
    b1.AddPatternOnly("(set (reg:DF 46 $f14) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16))))");
    b1.AddPatternOnly("(set (reg:DF 38 $f6) (plus:DF (reg:DF 46 $f14) (reg:DF 52 $f20)))");
    b1.AddPatternOnly("(set (reg:DF 48 $f16) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 32))))");
    b1.AddPatternOnly("(set (reg:DF 40 $f8) (plus:DF (reg:DF 48 $f16) (reg:DF 62 $f30)))");
    b1.AddPatternOnly("(set (reg:DF 46 $f14) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b1.AddPatternOnly("(set (reg:DF 42 $f10) (div:DF (reg:DF 46 $f14) (reg:DF 54 $f22)))");
    b1.AddPatternOnly("(set (reg:DF 32 $f0) (plus:DF (reg:DF 38 $f6) (reg:DF 40 $f8)))");
    b1.AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 42 $f10)))");
    b1.AddPatternOnly("(use (reg/i:DF 32 $f0))");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_prof);
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySched2StageRightInverse(fwd.post_state);
    EXPECT_TRUE(res.matches) << res.diff_detail;
    return lifted;
  };

  for (F12DeadMode pos_mode : {F12DeadMode::kFullDf, F12DeadMode::kUpperWordSf}) {
    const RtlControlFlowGraph pos = run_dummy_reload_case(pos_mode);
    ASSERT_EQ(pos.rpo_blocks.size(), 2u);
    // True 2-reg FP bank `{$f14, $f16}` restores alternating round-robin order
    // `[sp+16]($f14) < [sp+32]($f16) < [sp+24]($f14)`.
    const size_t pos_fp16 = find_pos(
        pos.rpo_blocks[1], "(reg:DF 46 $f14) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16)");
    const size_t pos_fp24 = find_pos(
        pos.rpo_blocks[1], "(reg:DF 46 $f14) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24)");
    const size_t pos_fp32 = find_pos(
        pos.rpo_blocks[1], "(reg:DF 48 $f16) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 32)");
    EXPECT_LT(pos_fp16, pos_fp32) << pos.FormatSummary();
    EXPECT_LT(pos_fp32, pos_fp24) << pos.FormatSummary();
  }

  // Negative: with NO `REG_DEAD` overlapping `$f12`/`$f13`, `$f12` enters
  // `proven_fp_spill_regs` (3 regs != 2), so the 2-reg FP round-robin pass does
  // NOT swap `[sp+32]($f16)` ahead of `[sp+24]($f14)`.
  const RtlControlFlowGraph neg = run_dummy_reload_case(F12DeadMode::kNone);
  ASSERT_EQ(neg.rpo_blocks.size(), 2u);
  const size_t neg_fp16 = find_pos(
      neg.rpo_blocks[1], "(reg:DF 46 $f14) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 16)");
  const size_t neg_fp24 = find_pos(
      neg.rpo_blocks[1], "(reg:DF 46 $f14) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24)");
  const size_t neg_fp32 = find_pos(
      neg.rpo_blocks[1], "(reg:DF 48 $f16) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 32)");
  EXPECT_LT(neg_fp16, neg_fp24) << neg.FormatSummary();
  EXPECT_LT(neg_fp24, neg_fp32) << neg.FormatSummary();

  // Part 2: Cross-bank contiguous FP wrap run (`$f14`, `$f16`) resets the GPR
  // round-robin pointer so post-wrap `[sp+36]` `$t0` stays after both FP wrap
  // stores without splitting `($f14, $f16)`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 64;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 16, 29, 31};
    pre.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = pre.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 16 s0)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 8 t0))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 16 s0) (const_int 4))))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 9 t1))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 16 s0) (const_int 8))))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:SI 8 t0))");
    b0.AddPatternOnly("(set (reg:DF 46 $f14) (mem/u:DF (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:DF 46 $f14))");
    b0.AddPatternOnly("(set (reg:DF 48 $f16) (mem/u:DF (plus:SI (reg:SI 4 a0) (const_int 8))))");
    b0.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 48))) (reg:DF 48 $f16))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 16 s0) (const_int 12))))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 8 t0))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 8 t0) (reg:SI 9 t1)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 32))))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 8 t0)))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 9 t1)))");
    b0.AddPatternOnly("(set (mem:SI (reg:SI 5 a1)) (reg:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:DF 46 $f14) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 40))))");
    b0.AddPatternOnly("(set (reg:DF 48 $f16) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 48))))");
    b0.AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 46 $f14) (reg:DF 48 $f16)))");
    b0.AddPatternOnly("(use (reg/i:DF 32 $f0))");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_prof);
    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
    const size_t wrap_fp40 = find_pos(lifted.rpo_blocks[0], "(const_int 40))) (reg:DF 46 $f14)");
    const size_t wrap_fp48 = find_pos(lifted.rpo_blocks[0], "(const_int 48))) (reg:DF 48 $f16)");
    const size_t wrap_sp36 = find_pos(lifted.rpo_blocks[0], "(const_int 36))) (reg:SI 8 t0)");
    EXPECT_LT(wrap_fp40, wrap_fp48) << lifted.FormatSummary();
    EXPECT_LT(wrap_fp48, wrap_sp36) << lifted.FormatSummary();
  }
}

TEST_F(InvertScheduleBlockTest,
       RoundRobinLocalSameBankSwapPrecedesDistantWrapAndUseMemReunionAndCallRetStoreHoist) {
  // Mirrors `reload1.c:2910-2970, 4757-4860, 5276-5356` + `sched.c`:
  // 1. Positive (same-bank local swap precedence over distant cross-bank wrap):
  //    In `($f14 [sp+24], $f14 [sp+32], $f16 [sp+40], $t0 [sp+48], $t1 [sp+52])`,
  //    `TryApplyTwoRegRoundRobinGroupStep` prefers the minimal-displacement
  //    adjacent same-bank swap `($f16 [sp+40], $f14 [sp+32])` ahead of
  //    `($t0, $t1)` rather than hoisting `$t0, $t1` ahead of `$f14 [sp+32]`,
  //    preserving exact `kScheduleBlockSched2` right-inverse.
  // 2. Positive (`ReuniteSeparatedUseMemSpillReloads`): when `sched2` separates
  //    `(use (mem:SI [sp+44]))` from `(set (reg:SF 40 $f8) (mem:SF [sp+44]))`,
  //    `InvertScheduleBlock` reunites `(use (mem:SI [sp+44]))` immediately
  //    before its matching spill reload while preserving exact `kSched2`.
  // 3. Positive + Negative (`RestoreSunkCallRetSpillStoreBeforeInheritedRead`):
  //    when `sched2` hoists an inherited `div:DF` reader of `$f0` ahead of
  //    call-return spill store `s.d $f0, 40($sp) (REG_DEAD $f0)`, Stage 3
  //    hoists the spill store back ahead of `div:DF`; negatively, when `$f0`
  //    was NOT defined by a preceding `CALL_INSN`, the store is not hoisted
  //    ahead of an earlier reader.
  const CompilationProfile o2_r4000{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"}};
  auto find_pos = [](const RtlBasicBlock& blk, std::string_view sub) {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(sub) != std::string::npos) {
        return i;
      }
    }
    return blk.instructions.size();
  };

  // Subtest 1: same-bank `($f14, $f16)` local swap takes priority over distant
  // `($t0, $t1)` cross-bank wrap hoist under `InvertScheduleBlock`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 128;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    pre.sideband.saved_fpr_regnos = {52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 16, 17, 29, 31, 52, 54, 56};
    pre.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = pre.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -128)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 124))) (reg:SI 31 ra))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))) (reg:SI 16 s0))");
    // Store proven spill slots `[sp+24, 32, 40]` (FP) and `[sp+48, 56]` (GPR).
    b0.AddPatternOnly("(set (reg:DF 46 $f14) (mem/u:DF (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:DF 46 $f14))");
    b0.AddPatternOnly("(set (reg:DF 48 $f16) (mem/u:DF (plus:SI (reg:SI 4 a0) (const_int 8))))");
    b0.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 32))) (reg:DF 48 $f16))");
    b0.AddPatternOnly("(set (reg:DF 46 $f14) (mem/u:DF (plus:SI (reg:SI 4 a0) (const_int 16))))");
    b0.AddPatternOnly("(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 40))) (reg:DF 46 $f14))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 5 a1)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 8 t0))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 5 a1) (const_int 4))))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))) (reg:SI 9 t1))");
    // Sequence with `prev=$f14 [24]`, `g1=$f14 [32]`, `g2=$f16 [40]`, followed
    // by cross-bank GPR wrap `t0 [52]`, `t1 [60]`.
    b0.AddPatternOnly("(set (reg:DF 46 $f14) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 24))))");
    b0.AddPatternOnly("(set (reg:DF 52 $f20) (plus:DF (reg:DF 52 $f20) (reg:DF 46 $f14)))");
    b0.AddPatternOnly("(set (reg:DF 48 $f16) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 40))))");
    b0.AddPatternOnly("(set (reg:DF 56 $f24) (plus:DF (reg:DF 56 $f24) (reg:DF 48 $f16)))");
    b0.AddPatternOnly("(set (reg:DF 46 $f14) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 32))))");
    b0.AddPatternOnly("(set (reg:DF 54 $f22) (plus:DF (reg:DF 54 $f22) (reg:DF 46 $f14)))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 8 t0)))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 60))))");
    b0.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 9 t1)))");
    b0.AddPatternOnly("(set (mem:SI (reg:SI 5 a1)) (reg:SI 2 v0))");
    b0.AddPatternOnly("(set (reg:DF 32 $f0) (plus:DF (reg:DF 52 $f20) (reg:DF 54 $f22)))");
    b0.AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 32 $f0) (reg:DF 56 $f24)))");
    b0.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b0.AddPatternOnly("(set (reg:SI 31 ra) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 124))))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 64))))");
    b0.AddPatternOnly("(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int 128)))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_r4000.c_flags);
    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_r4000);
    hooks_.ApplyCompilationProfile(o2_r4000);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
    const size_t p_f16 = find_pos(lifted.rpo_blocks[0],
                                  "(reg:DF 48 $f16) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 40");
    const size_t p_f14 = find_pos(lifted.rpo_blocks[0],
                                  "(reg:DF 46 $f14) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 32");
    const size_t p_t0 = find_pos(lifted.rpo_blocks[0],
                                 "(reg:SI 8 t0) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52");
    EXPECT_LT(p_f16, p_f14) << lifted.FormatSummary();
    EXPECT_LT(p_f14, p_t0) << lifted.FormatSummary();
  }

  // Subtest 2: `(use (mem:SI [sp+108]))` separated by `sched2` from its
  // cross-bank `SFmode` spill load `[sp+108]` is reunited adjacent before the
  // load while passing exact live GCC `VerifySubfunctionBoundaryRightInverse`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 200;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    pre.sideband.saved_fpr_regnos = {52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 16, 29, 31};
    pre.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = pre.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 2 v0) (xor:SI (reg:SI 16 s0) (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 108))) (reg:SI 2 v0))");
    b0.AddPatternOnly("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 108))))");
    b0.AddPatternOnly("(set (reg:SF 40 $f8) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 108))))");
    b0.AddPatternOnly("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SF 40 $f8))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (lshiftrt:SI (reg:SI 16 s0) (const_int 23)))");
    b0.AddPatternOnly("(set (reg:SI 16 s0) (and:SI (reg:SI 16 s0) (const_int 255)))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 16 s0) (reg:SI 5 a1)))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_mips1.c_flags);
    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_mips1);
    hooks_.ApplyCompilationProfile(o2_mips1);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
    const size_t p_use =
        find_pos(lifted.rpo_blocks[0], "(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 108");
    const size_t p_ld = find_pos(lifted.rpo_blocks[0],
                                 "(reg:SF 40 $f8) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 108");
    ASSERT_LT(p_use, lifted.rpo_blocks[0].instructions.size());
    EXPECT_EQ(p_use + 1, p_ld) << lifted.FormatSummary();
  }

  // Subtest 2b (`ReuniteSeparatedUseMemSpillReloads` sink-`u`-before-`r`
  // fallback): when `sched2` separates `(use (mem:SI [sp+108]))` from its
  // cross-bank reload `(set (reg:SF 40 $f8) (mem:SF [sp+108]))` across an
  // intervening disjoint stack store `(set (mem:SF [sp+24]) (reg:SF 40 $f8))`
  // that reads `$f8`, hoisting the reload ahead of that store is blocked by the
  // `$f8` anti-dependence, so Stage 3 falls back to sinking `(use (mem:SI
  // [sp+108]))` immediately before the reload while passing exact live GCC
  // `VerifySubfunctionBoundaryRightInverse`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 200;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    pre.sideband.saved_fpr_regnos = {52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 16, 17, 29, 31};
    pre.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = pre.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SI 8 t0) (xor:SI (reg:SI 16 s0) (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 108))) (reg:SI 8 t0))");
    b0.AddPatternOnly("(set (reg:SF 40 $f8) (mem:SF (reg:SI 5 a1)))");
    b0.AddPatternOnly("(set (reg:SI 10 t2) (mem:SI (plus:SI (reg:SI 5 a1) (const_int 4))))");
    b0.AddPatternOnly("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SF 40 $f8))");
    b0.AddPatternOnly("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 108))))");
    b0.AddPatternOnly("(set (reg:SF 40 $f8) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 108))))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 10 t2) (const_int 1)))");
    b0.AddPatternOnly("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 16))) (reg:SF 40 $f8))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_mips1.c_flags);
    const size_t post_use = find_pos(fwd.post_state.rpo_blocks[0],
                                     "(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 108");
    const size_t post_mid =
        find_pos(fwd.post_state.rpo_blocks[0], "(const_int 24))) (reg:SF 40 $f8)");
    const size_t post_ld =
        find_pos(fwd.post_state.rpo_blocks[0],
                 "(reg:SF 40 $f8) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 108");
    ASSERT_LT(post_use, post_mid) << fwd.post_state.FormatSummary();
    ASSERT_LT(post_mid, post_ld) << fwd.post_state.FormatSummary();

    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_mips1);
    hooks_.ApplyCompilationProfile(o2_mips1);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
    const size_t p_mid = find_pos(lifted.rpo_blocks[0], "(const_int 24))) (reg:SF 40 $f8)");
    const size_t p_use =
        find_pos(lifted.rpo_blocks[0], "(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 108");
    const size_t p_ld = find_pos(lifted.rpo_blocks[0],
                                 "(reg:SF 40 $f8) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 108");
    ASSERT_LT(p_use, lifted.rpo_blocks[0].instructions.size());
    EXPECT_LT(p_mid, p_use) << lifted.FormatSummary();
    EXPECT_EQ(p_use + 1, p_ld) << lifted.FormatSummary();
  }

  // Subtest 2c (`ReuniteSeparatedUseMemSpillReloads` negative sibling-reload
  // guard): per `reload1.c:2932-2933, 6475-6485`, `(use (mem:SI [sp+108]))`
  // emitted before a 2-operand `plus:SF` precedes ALL sibling input reloads of
  // that `plus:SF` (`$f8 <- [sp+100]`, `$f10 <- [sp+108]`). Stage 3 must NOT
  // sink `(use (mem:SI [sp+108]))` past sibling reload `$f8 <- [sp+100]`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 200;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    pre.sideband.saved_fpr_regnos = {52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};
    pre.sideband.basic_block_live_at_start[0] = {4, 16, 29, 31, 44};
    pre.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = pre.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly("(set (mem:SF (plus:SI (reg:SI 29 sp) (const_int 100))) (reg:SF 44 $f12))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (xor:SI (reg:SI 16 s0) (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 108))) (reg:SI 8 t0))");
    b0.AddPatternOnly("(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 108))))");
    b0.AddPatternOnly("(set (reg:SF 40 $f8) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 100))))");
    b0.AddPatternOnly("(set (reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 108))))");
    b0.AddPatternOnly("(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 40 $f8) (reg:SF 42 $f10)))");
    b0.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_mips1.c_flags);
    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_mips1);
    hooks_.ApplyCompilationProfile(o2_mips1);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
    const size_t p_use =
        find_pos(lifted.rpo_blocks[0], "(use (mem:SI (plus:SI (reg:SI 29 sp) (const_int 108");
    const size_t p_sib = find_pos(lifted.rpo_blocks[0],
                                  "(reg:SF 40 $f8) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 100");
    const size_t p_ld = find_pos(lifted.rpo_blocks[0],
                                 "(reg:SF 42 $f10) (mem:SF (plus:SI (reg:SI 29 sp) (const_int 108");
    ASSERT_LT(p_use, lifted.rpo_blocks[0].instructions.size());
    EXPECT_LT(p_use, p_sib) << lifted.FormatSummary();
    EXPECT_LT(p_sib, p_ld) << lifted.FormatSummary();
  }

  // Subtest 3 (Positive + Negatives): call-return spill store `s.d $f0,
  // 104($sp)` hoisted back ahead of reload-inherited `div:DF` reader when `$f0`
  // came from a preceding `CALL_INSN` defining `$f0`, but NOT when `$f0` came
  // from a non-call ALU op or a preceding `CALL_INSN` returning a GPR (`v0`).
  enum class CallDefKind { kFpRetCall, kNonCallAlu, kGprRetCall };
  auto run_call_ret_hoist = [&](CallDefKind kind) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 200;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    pre.sideband.saved_fpr_regnos = {52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};
    pre.sideband.basic_block_live_at_start[0] = {29, 31, 44, 52, 54};
    pre.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = pre.rpo_blocks[0];
    b0.id = 0;
    if (kind == CallDefKind::kFpRetCall) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:DF 32 $f0) (call (mem:SI (symbol_ref:SI "
          "(\"sqrt\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    } else if (kind == CallDefKind::kGprRetCall) {
      b0.AddPatternOnly(
          "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI "
          "(\"helper_int\"))) (const_int 16))) (clobber (reg:SI 31 ra)) ] )");
    } else {
      b0.AddPatternOnly("(set (reg:DF 32 $f0) (plus:DF (reg:DF 52 $f20) (reg:DF 52 $f20)))");
    }
    b0.AddPatternOnly("(set (reg:DF 54 $f22) (div:DF (reg:DF 54 $f22) (reg:DF 32 $f0)))");
    b0.AddPatternOnly(
        "(set (mem:DF (plus:SI (reg:SI 29 sp) (const_int 104))) (reg:DF 32 $f0)) "
        "(expr_list:REG_DEAD (reg:DF 32 $f0) (nil))");
    b0.AddPatternOnly("(set (reg:DF 42 $f10) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 104))))");
    b0.AddPatternOnly("(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 54 $f22) (reg:DF 42 $f10)))");
    b0.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_mips1.c_flags);
    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_mips1);
    hooks_.ApplyCompilationProfile(o2_mips1);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
    return lifted;
  };

  const RtlControlFlowGraph pos_hoist = run_call_ret_hoist(CallDefKind::kFpRetCall);
  EXPECT_LT(find_pos(pos_hoist.rpo_blocks[0], "(const_int 104))) (reg:DF 32 $f0)"),
            find_pos(pos_hoist.rpo_blocks[0], "(div:DF (reg:DF 54 $f22) (reg:DF 32 $f0))"))
      << pos_hoist.FormatSummary();

  const RtlControlFlowGraph neg_hoist = run_call_ret_hoist(CallDefKind::kNonCallAlu);
  EXPECT_GT(find_pos(neg_hoist.rpo_blocks[0], "(const_int 104))) (reg:DF 32 $f0)"),
            find_pos(neg_hoist.rpo_blocks[0], "(div:DF (reg:DF 54 $f22) (reg:DF 32 $f0))"))
      << neg_hoist.FormatSummary();

  const RtlControlFlowGraph neg_gpr_call = run_call_ret_hoist(CallDefKind::kGprRetCall);
  EXPECT_GT(find_pos(neg_gpr_call.rpo_blocks[0], "(const_int 104))) (reg:DF 32 $f0)"),
            find_pos(neg_gpr_call.rpo_blocks[0], "(div:DF (reg:DF 54 $f22) (reg:DF 32 $f0))"))
      << neg_gpr_call.FormatSummary();
}

TEST_F(InvertScheduleBlockTest,
       TryApplyInputOrderGuidanceRematConstDoubleClusterAndPrimaryRankPositiveAndNegative) {
  // Mirrors `reload1.c:566-583, 1917-1929, 6478-6486`:
  // - Positive: a note-free rematerialized `const_double` input reload glued to
  //   its consumer in `TryApplyInputOrderGuidanceForBlock` ranks the cluster by
  //   its primary consumer insn (`primary_best_r`), keeping `[const_double,
  //   consumer]` AFTER an independent insn `X` even when guidance gives the
  //   rematerialized `const_double` an earlier rank than `X`.
  // - Negative: when the `const_double` carries `(REG_EQUIV (const_double ...))`
  //   (not a note-free reload input), it is NOT glued to the consumer and honors
  //   its earlier rank ahead of `X`.
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  auto find_pos = [](const RtlBasicBlock& blk, std::string_view needle) -> size_t {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(needle) != std::string::npos) return i;
    }
    return blk.instructions.size();
  };

  auto run_case = [&](bool note_free_remat) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 64;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31, 44, 46};
    pre.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = pre.rpo_blocks[0];
    b0.id = 0;
    // 0: `X` (independent GPR op)
    b0.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) (nil)))");
    // 1: `const_double` into call-used FP `$f8` (note-free remat vs REG_EQUIV)
    if (note_free_remat) {
      b0.AddPatternOnly("(set (reg:DF 40 $f8) (const_double:DF 0 [0x0] 0 [0x0] [0]))");
    } else {
      b0.AddPatternOnly(
          "(set (reg:DF 40 $f8) (const_double:DF 0 [0x0] 0 [0x0] [0])) "
          "(expr_list:REG_EQUIV (const_double:DF 0 [0x0] 0 [0x0] [0]) (nil))");
    }
    // 2: consumer of `$f8`
    b0.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 44 $f12) (reg:DF 40 $f8))) "
        "(expr_list:REG_DEAD (reg:DF 44 $f12) (nil))");
    // 3: store of `v0` so `X` is live
    b0.AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 24))) (reg:SI 2 v0)) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b0.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_mips1.c_flags);
    // Build a guidance order ranking `const_double` BEFORE `X`, and `X` BEFORE
    // consumer (`const_double < X < consumer`).
    const RtlBasicBlock& post_b0 = fwd.post_state.rpo_blocks[0];
    const size_t i_cd = find_pos(post_b0, "const_double");
    const size_t i_x = find_pos(post_b0, "(plus:SI (reg:SI 4 a0)");
    const size_t i_cons = find_pos(post_b0, "(plus:DF (reg:DF 44 $f12)");
    const size_t i_st = find_pos(post_b0, "(const_int 24))) (reg:SI 2 v0)");
    StageGuidance guidance;
    guidance.preferred_input_insn_order[0] = {i_cd, i_x, i_cons, i_st};
    return InvertScheduleBlockWithChoices(fwd.post_state, o2_mips1, {}, nullptr, guidance);
  };

  // Positive: note-free rematerialized `const_double` glues to its consumer and
  // uses `primary_best_r` (consumer's rank > X's rank), so `X` stays BEFORE
  // `[const_double, consumer]` and `const_double` stays adjacent to consumer.
  const RtlControlFlowGraph pos = run_case(/*note_free_remat=*/true);
  const size_t pos_x = find_pos(pos.rpo_blocks[0], "(plus:SI (reg:SI 4 a0)");
  const size_t pos_cd = find_pos(pos.rpo_blocks[0], "const_double");
  const size_t pos_cons = find_pos(pos.rpo_blocks[0], "(plus:DF (reg:DF 44 $f12)");
  EXPECT_LT(pos_x, pos_cd) << pos.FormatSummary();
  EXPECT_EQ(pos_cd + 1, pos_cons) << pos.FormatSummary();

  // Negative: `REG_EQUIV (const_double ...)` is NOT a note-free input reload,
  // so guidance hoists `const_double` ahead of `X`.
  const RtlControlFlowGraph neg = run_case(/*note_free_remat=*/false);
  const size_t neg_x = find_pos(neg.rpo_blocks[0], "(plus:SI (reg:SI 4 a0)");
  const size_t neg_cd = find_pos(neg.rpo_blocks[0], "const_double");
  EXPECT_LT(neg_cd, neg_x) << neg.FormatSummary();
}

TEST_F(InvertScheduleBlockTest,
       ReuniteSplitInputReloadSiblingSpanAndFprBarrierSkipPositiveAndNegative) {
  // Mirrors `reload1.c:6475-6486` (`emit_reload_insns` sibling input-reload
  // contiguity) and `sched.c:2385-2429` (`FixInvertedRegDeadAndB0ArgsPureSched2`
  // direct `pref` ordering):
  // - Positive (Sibling span hoist): when `sched2` splits a 2-input-reload
  //   consumer by moving a `mult` overwriting `$a0` (`mid`, which has a
  //   register anti-dependence from cross-bank `mtc1` `ld0` reading `$a0`)
  //   between `ld0` and `ld1`/`add`, `try_sink_input_reload` is blocked by
  //   `ld0 -> mid` so `try_hoist_span(sibling_lo, cons + 1)` hoists `[ld1, add]`
  //   ahead of `mid` immediately after `ld0` while preserving exact `kSched2`
  //   replay.
  // - Positive & Negative (`FixInvertedRegDeadAndB0ArgsPureSched2` direct
  //   `pref`): a displaced block-0 entry arg copy `s4 = a1` hoists ahead of an
  //   independent load (Positive), and stays after when dependent (Negative).
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  auto find_pos = [](const RtlBasicBlock& blk, std::string_view needle) -> size_t {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(needle) != std::string::npos) return i;
    }
    return blk.instructions.size();
  };

  // Positive: `sched2` interleaves a high-priority `a0 = a0 + a1; mul; mflo`
  // chain (`mid`, anti-dependent on cross-bank `mtc1` `ld0` reading `$a0`)
  // between `ld0` (`$f4 = $a0`) and sibling input reload `ld1` (`$f2 = $t1`) /
  // `add` (`$f4 + $f2`). Because `ld0 -> mid` is a register anti-dependence on
  // `$a0`, sinking `ld0` past `mid` is illegal; `ReuniteSplitInputReload` must
  // exercise its `try_hoist_span(sibling_lo, cons + 1)` fallback to hoist
  // `[ld1, add]` ahead of `mid`.
  {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 64;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {4, 5, 6, 7, 9, 29, 31};
    pre.rpo_blocks.resize(2);
    RtlBasicBlock& b0 = pre.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 3)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b1 = pre.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.AddPatternOnly("(set (reg:SF 36 $f4) (reg:SF 4 a0))");
    b1.AddPatternOnly("(set (reg:SF 34 $f2) (reg:SF 9 t1))");
    b1.AddPatternOnly("(set (reg/i:SF 32 $f0) (plus:SF (reg:SF 36 $f4) (reg:SF 34 $f2)))");
    // Anti-dependent on `ld0` via `$a0` (`4`), feeding a valid `-mips1`
    // `mulsi3_internal` chain so `sched2` schedules
    // `[ld0, mid, mul, mflo, ld1, add, store]`.
    b1.AddPatternOnly(
        "(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    b1.AddPatternOnly(
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 4 a0) (reg:SI 7 a3))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 7 a3) "
        "(expr_list:REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED (reg:SI 66 accum) (nil)))))");
    b1.AddPatternOnly(
        "(set (reg:SI 8 t0) (reg:SI 65 lo)) (expr_list:REG_DEAD (reg:SI 65 lo) (nil))");
    b1.AddPatternOnly(
        "(set (mem:SI (reg:SI 6 a2)) (reg:SI 8 t0)) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))");
    b1.AddPatternOnly("(use (reg/i:SF 32 $f0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_mips1.c_flags);
    // Explicitly verify `fwd.post_state` splits `ld0` from `ld1`/`add` with
    // `mid` (`a0 = a0 + a1`) interleaved in between.
    const size_t post_ld0 = find_pos(fwd.post_state.rpo_blocks[1], "(reg:SF 36 $f4) (reg:SF 4 a0)");
    const size_t post_mid =
        find_pos(fwd.post_state.rpo_blocks[1], "(plus:SI (reg:SI 4 a0) (reg:SI 5 a1))");
    const size_t post_ld1 = find_pos(fwd.post_state.rpo_blocks[1], "(reg:SF 34 $f2) (reg:SF 9 t1)");
    const size_t post_add =
        find_pos(fwd.post_state.rpo_blocks[1], "(plus:SF (reg:SF 36 $f4) (reg:SF 34 $f2))");
    ASSERT_LT(post_ld0, post_mid) << fwd.post_state.FormatSummary();
    ASSERT_LT(post_mid, post_ld1) << fwd.post_state.FormatSummary();
    ASSERT_EQ(post_ld1 + 1, post_add) << fwd.post_state.FormatSummary();

    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_mips1);
    hooks_.ApplyCompilationProfile(o2_mips1);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
    const size_t p_ld0 = find_pos(lifted.rpo_blocks[1], "(reg:SF 36 $f4) (reg:SF 4 a0)");
    const size_t p_mid = find_pos(lifted.rpo_blocks[1], "(plus:SI (reg:SI 4 a0) (reg:SI 5 a1))");
    const size_t p_ld1 = find_pos(lifted.rpo_blocks[1], "(reg:SF 34 $f2) (reg:SF 9 t1)");
    const size_t p_add =
        find_pos(lifted.rpo_blocks[1], "(plus:SF (reg:SF 36 $f4) (reg:SF 34 $f2))");
    ASSERT_LT(p_add, lifted.rpo_blocks[1].instructions.size());
    EXPECT_EQ(p_ld0 + 1, p_ld1) << lifted.FormatSummary();
    EXPECT_EQ(p_ld1 + 1, p_add) << lifted.FormatSummary();
    EXPECT_LT(p_add, p_mid) << lifted.FormatSummary();
  }

  // Negative & Positive (`FixInvertedRegDeadAndB0ArgsPureSched2` direct `pref`):
  // block-0 displaced entry arg copy `s4 = a1` hoists ahead of an independent
  // body load when valid (Positive), and stays after when a dependence blocks
  // hoisting (Negative).
  auto run_b0_arg_case = [&](bool independent_mid) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 64;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.saved_gpr_regnos = {19, 20, 31};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    pre.rpo_blocks.resize(1);
    RtlBasicBlock& b0 = pre.rpo_blocks[0];
    b0.id = 0;
    b0.AddPatternOnly(
        "(set (reg/v:SI 19 s3) (reg:SI 4 a0)) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    if (independent_mid) {
      b0.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg/v:SI 19 s3)))");
      b0.AddPatternOnly(
          "(set (reg/v:SI 20 s4) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    } else {
      b0.AddPatternOnly("(set (reg:SI 2 v0) (mem:SI (reg:SI 5 a1)))");
      b0.AddPatternOnly(
          "(set (reg/v:SI 20 s4) (reg:SI 5 a1)) (expr_list:REG_DEAD (reg:SI 5 a1) (nil))");
    }
    b0.AddPatternOnly(
        "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg/v:SI 20 s4))) "
        "(expr_list:REG_DEAD (reg/v:SI 20 s4) (nil))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b0.SyncRtlInsnsFromInstructions();

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_mips1.c_flags);
    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_mips1);
    hooks_.ApplyCompilationProfile(o2_mips1);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
    return lifted;
  };
  const RtlControlFlowGraph b0_pos = run_b0_arg_case(/*independent_mid=*/true);
  EXPECT_LT(find_pos(b0_pos.rpo_blocks[0], "(reg/v:SI 20 s4) (reg:SI 5 a1)"),
            find_pos(b0_pos.rpo_blocks[0], "(mem:SI (reg/v:SI 19 s3))"))
      << b0_pos.FormatSummary();
  const RtlControlFlowGraph b0_neg = run_b0_arg_case(/*independent_mid=*/false);
  EXPECT_GT(find_pos(b0_neg.rpo_blocks[0], "(reg/v:SI 20 s4) (reg:SI 5 a1)"),
            find_pos(b0_neg.rpo_blocks[0], "(mem:SI (reg:SI 5 a1))"))
      << b0_neg.FormatSummary();
}

TEST_F(InvertScheduleBlockTest,
       RestoreMissingLowerHardRegBarriersFprAndUnNotedSpillLoadSkipPositiveAndNegative) {
  // Mirrors `local-alloc.c:2158-2182` (`find_free_reg` ascending scan),
  // `local-alloc.c:1598-1623` (`qty_compare_1` birth-order tie break),
  // `config/mips/mips.c:3448-3453` (`mips_hard_regno_mode_ok` FP step 2 in
  // `!TARGET_FLOAT64`), and `reload1.c:4757-4768` (un-noted stack-slot reload
  // loads skipped):
  // - Positive: in `fwd.post_state`, `$f2` (`hr=34`, ALU def) is born AND dies
  //   strictly before an unrelated `$f0` (`hr=32`) def, leaving `busy[$f0] == 0`
  //   across `$f2`'s entire lifetime; `RestoreMissingLowerHardRegBarriersIfVerified`
  //   hoists the `$f0` def ahead of `$f2` while preserving exact `kSched2` replay.
  // - Negative: identical `fwd.post_state` where `$f2` dies strictly before the
  //   unrelated `$f0` def, EXCEPT `$f2` is born from an un-noted stack-slot
  //   reload load `(set (reg:DF 34 $f2) (mem:DF [sp+32]))`: skipped as a
  //   `reload1.c` spill reg so the unrelated `$f0` def stays AFTER `$f2`'s death.
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips1", "-funsigned-char"}};
  auto find_pos = [](const RtlBasicBlock& blk, std::string_view needle) -> size_t {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(needle) != std::string::npos) return i;
    }
    return blk.instructions.size();
  };

  auto run_fpr_barrier_case = [&](bool f2_is_unnoted_spill_load) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 96;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31, 44, 46};
    pre.sideband.basic_block_live_at_start[1] = {4, 5, 6, 29, 31, 44, 46};
    pre.rpo_blocks.resize(2);
    // Keep the prologue stack adjustment in `b0` so `b1` has `prologue_end == 0`.
    RtlBasicBlock& b0 = pre.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 4 a0) (const_int 1)))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b1 = pre.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    // Unrelated low-priority `$f0` (`hr=32`) def placed BEFORE `$f2` in `pre`,
    // so `sched2` sinks `$f0` past `$f2`'s entire high-priority `div:DF` chain
    // (with an independent GPR `mult:SI` filling `$f2`'s latency gap).
    b1.AddPatternOnly(
        "(set (reg:DF 32 $f0) (plus:DF (reg:DF 44 $f12) (reg:DF 44 $f12))) "
        "(expr_list:REG_DEAD (reg:DF 44 $f12) (nil))");
    if (f2_is_unnoted_spill_load) {
      b1.AddPatternOnly("(set (reg:DF 34 $f2) (mem:DF (plus:SI (reg:SI 29 sp) (const_int 32))))");
    } else {
      b1.AddPatternOnly("(set (reg:DF 34 $f2) (plus:DF (reg:DF 46 $f14) (reg:DF 46 $f14)))");
    }
    // `$f2` dies here (`div:DF`, high priority) strictly BEFORE `$f0` is born
    // in `fwd.post_state`.
    b1.AddPatternOnly(
        "(set (reg:DF 36 $f4) (div:DF (reg:DF 34 $f2) (reg:DF 46 $f14))) "
        "(expr_list:REG_DEAD (reg:DF 34 $f2) (expr_list:REG_DEAD (reg:DF 46 $f14) (nil)))");
    // Independent valid `-mips1` `mulsi3_internal` filler with higher priority
    // than `$f0 = plus:DF` so `sched2` schedules
    // `[f2_def, mult, f2_death (div:DF), f0_def, mflo, st, final]`.
    b1.AddPatternOnly(
        "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 4 a0) (reg:SI 5 a1))) "
        "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_DEAD (reg:SI 5 a1) "
        "(expr_list:REG_UNUSED (reg:SI 64 hi) (expr_list:REG_UNUSED (reg:SI 66 accum) (nil)))))");
    b1.AddPatternOnly(
        "(set (reg:SI 8 t0) (reg:SI 65 lo)) (expr_list:REG_DEAD (reg:SI 65 lo) (nil))");
    b1.AddPatternOnly(
        "(set (mem:SI (reg:SI 6 a2)) (reg:SI 8 t0)) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (expr_list:REG_DEAD (reg:SI 6 a2) (nil)))");
    b1.AddPatternOnly(
        "(set (reg/i:DF 32 $f0) (plus:DF (reg:DF 36 $f4) (reg:DF 32 $f0))) "
        "(expr_list:REG_DEAD (reg:DF 36 $f4) (expr_list:REG_DEAD (reg:DF 32 $f0) (nil)))");
    b1.AddPatternOnly("(use (reg/i:DF 32 $f0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_mips1.c_flags);
    // Explicitly assert `fwd.post_state` kills `$f2` BEFORE `$f0` is born so
    // `busy[$f0] == 0` across `$f2`'s entire lifetime.
    const std::string_view f2_def_needle =
        f2_is_unnoted_spill_load ? "(reg:DF 34 $f2) (mem:DF" : "(reg:DF 34 $f2) (plus:DF";
    const size_t post_f2_def = find_pos(fwd.post_state.rpo_blocks[1], f2_def_needle);
    const size_t post_f2_death = find_pos(fwd.post_state.rpo_blocks[1], "(div:DF (reg:DF 34 $f2)");
    const size_t post_f0_def = find_pos(fwd.post_state.rpo_blocks[1], "(reg:DF 32 $f0) (plus:DF");
    EXPECT_LT(post_f2_def, post_f2_death) << fwd.post_state.FormatSummary();
    EXPECT_LT(post_f2_death, post_f0_def) << fwd.post_state.FormatSummary();

    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_mips1);
    hooks_.ApplyCompilationProfile(o2_mips1);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
    return lifted;
  };

  // Positive: `$f0` (`plus:DF`) is restored ahead of `$f2` (`plus:DF`) so `$f2`
  // has an active lower `$f0` barrier at birth and `$f0` wins birth-order tie.
  const RtlControlFlowGraph pos = run_fpr_barrier_case(/*f2_is_unnoted_spill_load=*/false);
  EXPECT_LT(find_pos(pos.rpo_blocks[1], "(reg:DF 32 $f0) (plus:DF"),
            find_pos(pos.rpo_blocks[1], "(reg:DF 34 $f2) (plus:DF"))
      << pos.FormatSummary();

  // Negative: un-noted stack-slot reload load into `$f2` is skipped by the
  // `reload1.c:4757-4768` guard, leaving the UNRELATED `$f0` (`plus:DF`) def
  // strictly AFTER `$f2`'s death (`div:DF`).
  const RtlControlFlowGraph neg = run_fpr_barrier_case(/*f2_is_unnoted_spill_load=*/true);
  EXPECT_LT(find_pos(neg.rpo_blocks[1], "(div:DF (reg:DF 34 $f2)"),
            find_pos(neg.rpo_blocks[1], "(reg:DF 32 $f0) (plus:DF"))
      << neg.FormatSummary();
}

TEST_F(InvertScheduleBlockTest, ProvenGprSpillRegsExcludeGlobalPseudoEscapingToLabeledSuccessor) {
  // Mirrors `reload1.c:3445-3508, 3965-3971, 5641-6150` (`spill_hard_reg`,
  // `reload_as_needed`, `emit_reload_insns`):
  // - Positive: when B2 loads `(set (reg:SI 6 a2) [sp+12])` with zero
  //   intra-block readers and `6 a2` escapes live into labeled B3, `6 a2` is a
  //   global-pseudo home copy rather than a reload spill reg. `CollectBlockProvenGprSpillRegs`
  //   excludes `6 a2` so B1 sees exactly `{18 s2, 19 s3}` and places the `64 hi`
  //   MD barrier strictly BETWEEN the two consecutive `18 s2` output spills
  //   (`[sp+36] < mfhi < [sp+44]`).
  // - Negative: when B2 actually consumes and kills `6 a2` inside B2 (so
  //   `{6, 18, 19}` are genuinely 3 spill regs), the 2-reg round-robin pass
  //   skips B1, leaving `mfhi < [sp+36] < [sp+44]`.
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };
  auto find_idx = [](const RtlBasicBlock& blk, absl::string_view needle) {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };
  auto run_case = [&](bool a2_escapes_unread) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 200;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 7, 12, 18, 19, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {4, 5, 7, 12, 29, 31};
    pre.sideband.basic_block_live_at_start[2] = {7, 29, 31};
    if (a2_escapes_unread) {
      pre.sideband.basic_block_live_at_start[3] = {6, 7, 29, 31};
    } else {
      pre.sideband.basic_block_live_at_start[3] = {7, 29, 31};
    }
    pre.rpo_blocks.resize(4);

    RtlBasicBlock& b0 = pre.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 4 a0) (const_int 7)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 6 a2))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b1 = pre.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    b1.successors = {2};
    b1.AddPatternOnly("(set (reg:SI 18 s2) (lshiftrt:SI (reg:SI 7 a3) (const_int 5)))");
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 18 s2))");
    b1.AddPatternOnly(
        "(parallel[ (set (reg:SI 64 hi) (truncate:SI (lshiftrt:DI (mult:DI "
        "(zero_extend:DI (reg:SI 7 a3)) (zero_extend:DI (reg:SI 4 a0))) (const_int 32)))) "
        "(clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (expr_list:REG_UNUSED (reg:SI 66 accum) "
        "(expr_list:REG_UNUSED (reg:SI 65 lo) (nil))))");
    b1.AddPatternOnly("(set (reg:SI 4 a0) (reg:SI 64 hi))");
    b1.AddPatternOnly("(set (reg:SI 18 s2) (and:SI (reg:SI 12 t4) (const_int 63)))");
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 18 s2))");
    b1.AddPatternOnly("(set (reg:SI 6 a2) (plus:SI (reg:SI 4 a0) (reg:SI 5 a1)))");
    b1.AddPatternOnly("(set (reg:SI 19 s3) (and:SI (reg:SI 6 a2) (const_int 15)))");
    b1.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 19 s3))");
    b1.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 7 a3) (reg:SI 6 a2)))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b2 = pre.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.predecessors = {1};
    b2.successors = {3};
    b2.AddPatternOnly("(set (reg:SI 6 a2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
    if (!a2_escapes_unread) {
      b2.AddPatternOnly("(set (reg:SI 7 a3) (plus:SI (reg:SI 7 a3) (reg:SI 6 a2)))");
    }
    b2.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b3 = pre.rpo_blocks[3];
    b3.id = 3;
    b3.has_label = true;
    b3.predecessors = {2};
    b3.AddPatternOnly("(set (reg:SI 18 s2) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b3.AddPatternOnly("(set (reg:SI 19 s3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    b3.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 18 s2) (reg:SI 19 s3)))");
    b3.AddPatternOnly("(set (reg:SI 19 s3) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
    b3.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 19 s3)))");
    b3.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 7 a3)))");
    if (a2_escapes_unread) {
      b3.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 6 a2)))");
    } else {
      b3.AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 2 v0))");
    }
    b3.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b3.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b3.SyncRtlInsnsFromInstructions();

    hooks_.ApplyCompilationProfile(o2_mips1);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_mips1.c_flags);
    // Confirm `sched2` hoisted the second `18 s2` spill (`const_int 44`) ahead of `mfhi`.
    EXPECT_LT(find_idx(fwd.post_state.rpo_blocks[1], "(const_int 44)))"),
              find_idx(fwd.post_state.rpo_blocks[1], "(set (reg:SI 4 a0) (reg:SI 64 hi))"))
        << fwd.post_state.FormatSummary();
    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_mips1);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
    return lifted;
  };

  // Positive: `6 a2` excluded as non-spill -> B1 places `mfhi` strictly between `[sp+36]` and
  // `[sp+44]` (`[sp+36] < mfhi < [sp+44]`).
  const RtlControlFlowGraph pos = run_case(/*a2_escapes_unread=*/true);
  ASSERT_EQ(pos.rpo_blocks.size(), 4u);
  const int pos_st36 = find_idx(pos.rpo_blocks[1], "(const_int 36)))");
  const int pos_mfhi = find_idx(pos.rpo_blocks[1], "(set (reg:SI 4 a0) (reg:SI 64 hi))");
  const int pos_st44 = find_idx(pos.rpo_blocks[1], "(const_int 44)))");
  EXPECT_LT(pos_st36, pos_mfhi) << pos.FormatSummary();
  EXPECT_LT(pos_mfhi, pos_st44) << pos.FormatSummary();

  // Negative: `6 a2` genuinely consumed as a 3rd spill reg in B2 -> 2-reg pass skips B1,
  // leaving `[sp+36]` and `[sp+44]` consecutive after `mfhi`.
  const RtlControlFlowGraph neg = run_case(/*a2_escapes_unread=*/false);
  ASSERT_EQ(neg.rpo_blocks.size(), 4u);
  const int neg_st36 = find_idx(neg.rpo_blocks[1], "(const_int 36)))");
  const int neg_mfhi = find_idx(neg.rpo_blocks[1], "(set (reg:SI 4 a0) (reg:SI 64 hi))");
  const int neg_st44 = find_idx(neg.rpo_blocks[1], "(const_int 44)))");
  EXPECT_LT(neg_mfhi, neg_st36) << neg.FormatSummary();
  EXPECT_LT(neg_st36, neg_st44) << neg.FormatSummary();
}

TEST_F(InvertScheduleBlockTest, InheritedMultiConsumerConstIntGprSpillReloadSinksToFirstConsumer) {
  // Mirrors `reload1.c:517-524, 5186-5258, 5641-6130`:
  // - Positive: a rematerialized `(set (reg:SI 9 t1) (const_int -16))` into
  //   proven GPR spill reg `9 t1` hoisted by `sched2` and inherited across two
  //   pure-reader consumers (with no `REG_DEAD` on `9 t1`, then overwritten by
  //   a later spill load) is sunk immediately ahead of its FIRST consumer.
  // - Negative: when the second consumer carries `(REG_DEAD (reg:SI 9 t1))`,
  //   `9 t1` is an allocated pseudo rather than a reload spill reg and the
  //   `const_int` def is NOT sunk to the first consumer.
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };
  auto find_idx = [](const RtlBasicBlock& blk, absl::string_view needle) {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };
  auto run_case = [&](bool with_reg_dead_on_last_reader) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kSched2;
    pre.sideband.frame_size_bytes = 200;
    pre.sideband.outgoing_args_size = 16;
    pre.sideband.frame_pointer_needed = false;
    pre.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 29, 31};
    pre.sideband.basic_block_live_at_start[1] = {4, 5, 6, 7, 29, 31};
    pre.rpo_blocks.resize(2);

    RtlBasicBlock& b0 = pre.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 4 a0) (const_int 4)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 9 t1))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 8)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))) (reg:SI 9 t1))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b1 = pre.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    // Prove `9 t1` is a GPR spill reg in B1 via `[sp+44]` load; `8 t0 = mem[9 t1]`
    // frees `9 t1` while stalling `8 t0` consumers for 1 cycle under `-mips1`, so
    // `sched2` hoists `(set (reg:SI 9 t1) (const_int -16))` into `8 t0`'s load-delay
    // slot ahead of the longer-path `8 t0 -> 10 t2 -> 11 t3 -> 12 t4 -> 15 t7` chain.
    b1.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    b1.AddPatternOnly("(set (reg:SI 8 t0) (mem:SI (reg:SI 9 t1)))");
    b1.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 8 t0) (const_int 1)))");
    b1.AddPatternOnly("(set (reg:SI 11 t3) (plus:SI (reg:SI 10 t2) (const_int 3)))");
    b1.AddPatternOnly("(set (reg:SI 12 t4) (ashift:SI (reg:SI 11 t3) (const_int 2)))");
    b1.AddPatternOnly("(set (reg:SI 15 t7) (plus:SI (reg:SI 12 t4) (const_int 7)))");
    b1.AddPatternOnly("(set (reg:SI 9 t1) (const_int -16))");
    b1.AddPatternOnly("(set (reg:SI 2 v0) (and:SI (reg:SI 8 t0) (reg:SI 9 t1)))");
    b1.AddPatternOnly(
        "(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (const_int 19))) "
        "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b1.AddPatternOnly(
        with_reg_dead_on_last_reader
            ? "(set (reg:SI 13 t5) (and:SI (reg:SI 2 v0) (reg:SI 9 t1))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))"
            : "(set (reg:SI 13 t5) (and:SI (reg:SI 2 v0) (reg:SI 9 t1))) "
              "(expr_list:REG_DEAD (reg:SI 2 v0) (nil))");
    b1.AddPatternOnly("(set (reg:SI 9 t1) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 52))))");
    b1.AddPatternOnly("(set (reg:SI 14 t6) (mem:SI (reg:SI 9 t1)))");
    b1.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 15 t7) (reg:SI 13 t5)))");
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 14 t6)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();

    hooks_.ApplyCompilationProfile(o2_mips1);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_mips1.c_flags);
    // Confirm `sched2` actually split `(const_int -16)` away from its first consumer.
    EXPECT_LT(find_idx(fwd.post_state.rpo_blocks[1], "(const_int -16))") + 1,
              find_idx(fwd.post_state.rpo_blocks[1], "(and:SI (reg:SI 8 t0) (reg:SI 9 t1))"))
        << fwd.post_state.FormatSummary();
    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_mips1);
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
    return lifted;
  };

  // Positive: un-noted inherited `const_int -16` sinks immediately before its first consumer.
  const RtlControlFlowGraph pos = run_case(/*with_reg_dead_on_last_reader=*/false);
  ASSERT_EQ(pos.rpo_blocks.size(), 2u);
  const int pos_ci = find_idx(pos.rpo_blocks[1], "(const_int -16))");
  const int pos_c1 = find_idx(pos.rpo_blocks[1], "(and:SI (reg:SI 8 t0) (reg:SI 9 t1))");
  ASSERT_GE(pos_ci, 0) << pos.FormatSummary();
  ASSERT_GE(pos_c1, 0) << pos.FormatSummary();
  EXPECT_EQ(pos_ci + 1, pos_c1) << pos.FormatSummary();

  // Negative: `(REG_DEAD (reg:SI 9 t1))` on last consumer disqualifies spill rematerialization.
  const RtlControlFlowGraph neg = run_case(/*with_reg_dead_on_last_reader=*/true);
  ASSERT_EQ(neg.rpo_blocks.size(), 2u);
  const int neg_ci = find_idx(neg.rpo_blocks[1], "(const_int -16))");
  const int neg_c1 = find_idx(neg.rpo_blocks[1], "(and:SI (reg:SI 8 t0) (reg:SI 9 t1))");
  ASSERT_GE(neg_ci, 0) << neg.FormatSummary();
  ASSERT_GE(neg_c1, 0) << neg.FormatSummary();
  EXPECT_LT(neg_ci + 1, neg_c1) << neg.FormatSummary();
}

TEST_F(InvertScheduleBlockTest, RegClobberScopedTwoRegRoundRobinOrderAndPreimageChoice) {
  // Mirrors `sched.c:1658-1735, 2026-2027` (`sched_analyze_insn` ->
  // `sched_analyze_1`), `rtlanal.c:1035-1070` (`note_stores`),
  // `optabs.c:2485-2525` (`emit_no_conflict_block`), and `reload1.c:4812-4848`
  // (`allocate_reload_reg` round-robin 2-register spill pool):
  // - Positive: a disjoint bare `(clobber (reg:DI 10 t2)) (REG_LIBCALL)` between
  //   an inverted 2-reg GPR spill pair (`$t9` `[sp+20]` before `$t8` `[sp+28]`,
  //   followed by `$t8` `[sp+36]`) is register-scoped, so `alt=0` swaps `$t8`
  //   ahead of `$t9` AND `EnumerateVerifiedSched2PreimagesForBlock` exposes the
  //   distinct verified clobber-barrier order as a `ChoicePoint` alternative.
  // - Negative A: a non-register `(clobber (mem:BLK (scratch)))` remains a full
  //   barrier and blocks the swap.
  // - Negative B: an overlapping `(clobber (reg:DI 24 t8))` collides with `$t8`
  //   (`sched.c:1658-1735`) and blocks the swap.
  const CompilationProfile o2_mips1{
      .optimize_level = 2,
      .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
  };
  auto find_idx = [](const RtlBasicBlock& blk, absl::string_view needle) {
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (blk.instructions[i].find(needle) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };
  auto build_pre_sched2_cfg = [&](std::string_view middle_clobber, bool inverted_order) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.sideband.basic_block_live_at_start[0] = {2, 3, 4, 5, 6, 7, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {2, 3, 4, 5, 6, 7, 10, 11, 29, 31};
    cfg.rpo_blocks.resize(2);

    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 4 a0) (const_int 4)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 9 t1))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 8)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 9 t1))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 6 a2) (const_int 12)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 9 t1))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 7 a3) (const_int 16)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 9 t1))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    // True pre-`sched2` reload sequence alternates `$t9 -> $t8 -> $t9 -> $t8`
    // (`[sp+44] -> [sp+28] -> [sp+20] -> [sp+36]`, `reload1.c:4757-4860`).
    // Because `g1` (`$t9`, `[sp+20]`) feeds a 12-cycle MIPS1 `mulsi3_internal`
    // (`mult` -> `mflo`), GCC 2.7.2 `sched2` (`sched.c:2601-2604`) hoists `g1`
    // ahead of `middle_clobber` and `g2` (`$t8`, `[sp+28]`), creating a
    // `$t9 -> $t9 -> $t8 -> $t8` round-robin parity violation across
    // `middle_clobber`.
    // Read `v0` before `g0` so `(clobber (reg:DI 2 v0))` stays attached to
    // `g1` (`[sp+20]`) and `middle_clobber` stays strictly between `g1` and
    // `g2` (`[sp+28]`).
    b1.AddPatternOnly("(set (reg:SI 14 t6) (xor:SI (reg:SI 4 a0) (reg:SI 2 v0)))");
    b1.AddPatternOnly("(set (reg:SI 25 t9) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    b1.AddPatternOnly(
        "(set (reg:SI 14 t6) (plus:SI (reg:SI 14 t6) (reg:SI 25 t9))) "
        "(expr_list:REG_DEAD (reg:SI 25 t9) (nil))");
    if (inverted_order) {
      // Inverted `$t9 -> $t9 -> $t8 -> $t8` order separated by `middle_clobber`.
      b1.AddPatternOnly("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))");
      b1.AddPatternOnly("(set (reg:SI 25 t9) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
      b1.AddPatternOnly(
          "(set (reg:SI 3 v1) (zero_extend:SI (mem:QI (reg:SI 25 t9)))) "
          "(expr_list:REG_DEAD (reg:SI 25 t9) (nil))");
      b1.AddPatternOnly("(set (reg:SI 2 v0) (const_int 0))");
      b1.AddPatternOnly(
          "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 3 v1) (reg:SI 6 a2))) "
          "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
      b1.AddPatternOnly(std::string(middle_clobber));
      b1.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 5 a1) (const_int 7)))");
      b1.AddPatternOnly("(set (reg:SI 24 t8) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b1.AddPatternOnly(
          "(set (reg:SI 8 t0) (plus:SI (reg:SI 24 t8) (reg:SI 7 a3))) "
          "(expr_list:REG_DEAD (reg:SI 24 t8) (nil))");
    } else {
      // True pre-`sched2` alternating `$t9 -> $t8 -> $t9 -> $t8` order.
      b1.AddPatternOnly(std::string(middle_clobber));
      b1.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 5 a1) (const_int 7)))");
      b1.AddPatternOnly("(set (reg:SI 24 t8) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b1.AddPatternOnly(
          "(set (reg:SI 8 t0) (plus:SI (reg:SI 24 t8) (reg:SI 7 a3))) "
          "(expr_list:REG_DEAD (reg:SI 24 t8) (nil))");
      b1.AddPatternOnly("(clobber (reg:DI 2 v0)) (insn_list:REG_LIBCALL (nil))");
      b1.AddPatternOnly("(set (reg:SI 25 t9) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
      b1.AddPatternOnly(
          "(set (reg:SI 3 v1) (zero_extend:SI (mem:QI (reg:SI 25 t9)))) "
          "(expr_list:REG_DEAD (reg:SI 25 t9) (nil))");
      b1.AddPatternOnly("(set (reg:SI 2 v0) (const_int 0))");
      b1.AddPatternOnly(
          "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 3 v1) (reg:SI 6 a2))) "
          "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] )");
    }
    b1.AddPatternOnly("(set (reg:SI 24 t8) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b1.AddPatternOnly(
        "(set (reg:SI 12 t4) (plus:SI (reg:SI 24 t8) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 24 t8) (nil))");
    b1.AddPatternOnly("(set (reg:SI 3 v1) (reg:SI 65 lo))");
    b1.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 2 v0)))");
    b1.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 14 t6)))");
    b1.AddPatternOnly("(set (reg:SI 3 v1) (xor:SI (reg:SI 3 v1) (reg:SI 10 t2)))");
    b1.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 8 t0)))");
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 12 t4)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();
    return cfg;
  };

  auto replay_sched2_via_gcc = [&](const RtlControlFlowGraph& pre) {
    hooks_.ApplyCompilationProfile(o2_mips1);
    return hooks_.ExecuteSubfunctionBoundary(gcc_harness::SubfunctionId::kScheduleBlockSched2, pre,
                                             {}, 2, o2_mips1.c_flags);
  };

  // Positive: disjoint `(clobber (reg:DI 10 t2)) (REG_LIBCALL)` allows the swap
  // (`[sp+28]` before `(clobber (reg:DI 2 v0))` and `[sp+20]`), AND emits a
  // verified clobber-barrier `ChoicePoint` alternative preserving `[sp+20]` first.
  {
    const RtlControlFlowGraph sched_cfg = build_pre_sched2_cfg(
        "(clobber (reg:DI 10 t2)) (insn_list:REG_LIBCALL (nil))", /*inverted_order=*/false);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = replay_sched2_via_gcc(sched_cfg);
    const RtlControlFlowGraph& target = fwd.post_state;
    // Confirm `sched2` scheduled `$t9` (`[sp+20]`) ahead of `(clobber (reg:DI 10 t2))`,
    // and `(clobber (reg:DI 10 t2))` ahead of `$t8` (`[sp+28]`).
    ASSERT_LT(find_idx(target.rpo_blocks[1], "(const_int 20)))"),
              find_idx(target.rpo_blocks[1], "(clobber (reg:DI 10 t2))"))
        << target.FormatSummary();
    ASSERT_LT(find_idx(target.rpo_blocks[1], "(clobber (reg:DI 10 t2))"),
              find_idx(target.rpo_blocks[1], "(const_int 28)))"))
        << target.FormatSummary();
    std::vector<ChoicePoint> choices;
    const RtlControlFlowGraph alt0 =
        InvertScheduleBlockWithChoices(target, o2_mips1, /*assignments=*/{}, &choices);
    ASSERT_EQ(alt0.rpo_blocks.size(), 2u);
    const int sp28 = find_idx(alt0.rpo_blocks[1], "(const_int 28)))");
    const int clob_v0 = find_idx(alt0.rpo_blocks[1], "(clobber (reg:DI 2 v0))");
    const int sp20 = find_idx(alt0.rpo_blocks[1], "(const_int 20)))");
    ASSERT_GE(sp28, 0) << alt0.FormatSummary();
    ASSERT_GE(clob_v0, 0) << alt0.FormatSummary();
    ASSERT_GE(sp20, 0) << alt0.FormatSummary();
    EXPECT_LT(sp28, clob_v0) << alt0.FormatSummary();
    EXPECT_LT(sp28, sp20) << alt0.FormatSummary();
    const gcc_harness::RightInverseResult res0 =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res0.matches) << res0.diff_detail;

    const ChoicePoint* b1_preimage_cp = nullptr;
    for (const ChoicePoint& cp : choices) {
      if (cp.debug_label == "stage3_sched2_preimage_b1") {
        b1_preimage_cp = &cp;
        break;
      }
    }
    ASSERT_NE(b1_preimage_cp, nullptr);
    ASSERT_GE(b1_preimage_cp->num_alternatives, 2u);

    const StageAssignments pick_alt1 = {{b1_preimage_cp->choice_id, 1u}};
    const RtlControlFlowGraph alt1 =
        InvertScheduleBlockWithChoices(target, o2_mips1, pick_alt1, /*out_choices=*/nullptr);
    ASSERT_EQ(alt1.rpo_blocks.size(), 2u);
    EXPECT_NE(alt1.rpo_blocks[1].instructions, alt0.rpo_blocks[1].instructions);
    EXPECT_LT(find_idx(alt1.rpo_blocks[1], "(const_int 20)))"),
              find_idx(alt1.rpo_blocks[1], "(const_int 28)))"))
        << alt1.FormatSummary();
    const gcc_harness::SubfunctionBoundarySnapshot alt1_replay = replay_sched2_via_gcc(alt1);
    EXPECT_EQ(alt1_replay.post_state.rpo_blocks[1].instructions, target.rpo_blocks[1].instructions);

    // Positive (guided `alt = 1`): passing a non-trivial
    // `StageGuidance::preferred_input_insn_order` that genuinely reorders
    // block 1 alongside selecting `alt = 1` (`rr_clobber_barrier_blk`) must
    // preserve the clobber-barrier order (`sp20 < sp28`) instead of re-applying
    // clobber-bypass round-robin during post-guidance reconciliation.
    {
      const int tgt_t2 = find_idx(target.rpo_blocks[1], "(const_int 7)))");
      const int tgt_sp28 = find_idx(target.rpo_blocks[1], "(const_int 28)))");
      const int tgt_t0 = find_idx(target.rpo_blocks[1], "(reg:SI 8 t0) (plus:SI (reg:SI 24 t8)");
      ASSERT_GE(tgt_t2, 0) << target.FormatSummary();
      ASSERT_GE(tgt_sp28, 0) << target.FormatSummary();
      ASSERT_GE(tgt_t0, 0) << target.FormatSummary();
      ASSERT_LT(find_idx(alt1.rpo_blocks[1], "(const_int 7)))"),
                find_idx(alt1.rpo_blocks[1], "(const_int 28)))"))
          << alt1.FormatSummary();

      // Build `preferred_input_insn_order[1]` by taking `alt1`'s order mapped
      // into `target` indices and moving `t2 = a1 + 7` immediately after `g2`
      // (`t0 = t8 + a3`).
      absl::btree_map<std::string, std::vector<size_t>> target_indices_by_insn;
      for (size_t i = 0; i < target.rpo_blocks[1].instructions.size(); ++i) {
        target_indices_by_insn[target.rpo_blocks[1].instructions[i]].push_back(i);
      }
      std::vector<size_t> guided_order;
      guided_order.reserve(alt1.rpo_blocks[1].instructions.size());
      for (const std::string& insn : alt1.rpo_blocks[1].instructions) {
        auto it = target_indices_by_insn.find(insn);
        ASSERT_NE(it, target_indices_by_insn.end());
        ASSERT_FALSE(it->second.empty());
        const size_t t_idx = it->second.front();
        it->second.erase(it->second.begin());
        if (static_cast<int>(t_idx) == tgt_t2) {
          continue;
        }
        guided_order.push_back(t_idx);
        if (static_cast<int>(t_idx) == tgt_t0) {
          guided_order.push_back(static_cast<size_t>(tgt_t2));
        }
      }
      ASSERT_EQ(guided_order.size(), target.rpo_blocks[1].instructions.size());

      StageGuidance guidance;
      guidance.preferred_input_insn_order[1] = std::move(guided_order);
      const RtlControlFlowGraph guided_alt1 = InvertScheduleBlockWithChoices(
          target, o2_mips1, pick_alt1, /*out_choices=*/nullptr, guidance);
      ASSERT_EQ(guided_alt1.rpo_blocks.size(), 2u);
      EXPECT_NE(guided_alt1.rpo_blocks[1].instructions, alt1.rpo_blocks[1].instructions)
          << guided_alt1.FormatSummary();
      EXPECT_LT(find_idx(guided_alt1.rpo_blocks[1], "(const_int 28)))"),
                find_idx(guided_alt1.rpo_blocks[1], "(const_int 7)))"))
          << guided_alt1.FormatSummary();
      EXPECT_LT(find_idx(guided_alt1.rpo_blocks[1], "(const_int 20)))"),
                find_idx(guided_alt1.rpo_blocks[1], "(const_int 28)))"))
          << guided_alt1.FormatSummary();
      const gcc_harness::SubfunctionBoundarySnapshot guided_replay =
          replay_sched2_via_gcc(guided_alt1);
      EXPECT_EQ(guided_replay.post_state.rpo_blocks[1].instructions,
                target.rpo_blocks[1].instructions);
    }
  }

  // Solo-sinkable `g1` (no intervening consumer between `g1` and `g2`, and
  // every insn in `[g1.start, g2.end)` is a register/stack-slot op):
  // - Positive: separated by `(clobber (reg:DI 10 t2))`, conservative
  //   `!allow_reg_clobber_bypass` must NOT bypass the clobber via `solo_ok`,
  //   preserving `rr_clobber_barrier_blk` (`sp20 < sp28`) as a distinct
  //   `stage3_sched2_preimage_b1` alternative (`>= 2` alts) while `alt = 0`
  //   swaps (`sp28 < sp20`).
  // - Negative C: separated by `(clobber (scratch:SI))`, neither conservative
  //   nor register-clobber-bypass RR may sink `g1` across the non-register
  //   clobber (preserving `sp20 < (clobber (scratch:SI)) < sp28`).
  auto build_solo_sinkable_cfg = [&](std::string_view middle_clobber, bool inverted_order) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.frame_size_bytes = 32;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = false;
    cfg.sideband.saved_gpr_regnos = {16, 17, 18, 19, 20, 21, 22, 23, 30, 31};
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 6, 7, 10, 11, 29, 31};
    cfg.sideband.basic_block_live_at_start[1] = {4, 5, 6, 7, 10, 11, 29, 31};
    cfg.rpo_blocks.resize(2);

    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 4 a0) (const_int 4)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))) (reg:SI 9 t1))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 5 a1) (const_int 8)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))) (reg:SI 9 t1))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 6 a2) (const_int 12)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 9 t1))");
    b0.AddPatternOnly("(set (reg:SI 9 t1) (plus:SI (reg:SI 7 a3) (const_int 16)))");
    b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))) (reg:SI 9 t1))");
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    // `g1` (`[sp+20]` load + `mult`) has no non-stack mem and no intervening
    // consumer between `g1` and `g2` (`mflo` is after `g3`), making `g1`
    // solo-sinkable unless `check_and_extract_mem` rejects `kClobber`.
    b1.AddPatternOnly("(set (reg:SI 25 t9) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 44))))");
    b1.AddPatternOnly(
        "(set (reg:SI 14 t6) (plus:SI (reg:SI 4 a0) (reg:SI 25 t9))) "
        "(expr_list:REG_DEAD (reg:SI 25 t9) (nil))");
    if (inverted_order) {
      b1.AddPatternOnly("(set (reg:SI 25 t9) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
      b1.AddPatternOnly(
          "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 25 t9) (reg:SI 6 a2))) "
          "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
          "(expr_list:REG_DEAD (reg:SI 25 t9) (nil))");
      b1.AddPatternOnly(std::string(middle_clobber));
      b1.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 5 a1) (const_int 7)))");
      b1.AddPatternOnly("(set (reg:SI 10 t2) (xor:SI (reg:SI 10 t2) (const_int 1)))");
      b1.AddPatternOnly("(set (reg:SI 24 t8) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b1.AddPatternOnly(
          "(set (reg:SI 8 t0) (plus:SI (reg:SI 24 t8) (reg:SI 7 a3))) "
          "(expr_list:REG_DEAD (reg:SI 24 t8) (nil))");
    } else {
      b1.AddPatternOnly(std::string(middle_clobber));
      b1.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 5 a1) (const_int 7)))");
      b1.AddPatternOnly("(set (reg:SI 10 t2) (xor:SI (reg:SI 10 t2) (const_int 1)))");
      b1.AddPatternOnly("(set (reg:SI 24 t8) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))))");
      b1.AddPatternOnly(
          "(set (reg:SI 8 t0) (plus:SI (reg:SI 24 t8) (reg:SI 7 a3))) "
          "(expr_list:REG_DEAD (reg:SI 24 t8) (nil))");
      b1.AddPatternOnly("(set (reg:SI 25 t9) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))");
      b1.AddPatternOnly(
          "(parallel[ (set (reg:SI 65 lo) (mult:SI (reg:SI 25 t9) (reg:SI 6 a2))) "
          "(clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum)) ] ) "
          "(expr_list:REG_DEAD (reg:SI 25 t9) (nil))");
    }
    b1.AddPatternOnly("(set (reg:SI 24 t8) (mem:SI (plus:SI (reg:SI 29 sp) (const_int 36))))");
    b1.AddPatternOnly(
        "(set (reg:SI 12 t4) (plus:SI (reg:SI 24 t8) (reg:SI 4 a0))) "
        "(expr_list:REG_DEAD (reg:SI 24 t8) (nil))");
    b1.AddPatternOnly("(set (reg:SI 3 v1) (reg:SI 65 lo))");
    b1.AddPatternOnly("(set (reg:SI 3 v1) (xor:SI (reg:SI 3 v1) (reg:SI 10 t2)))");
    b1.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 14 t6)))");
    b1.AddPatternOnly("(set (reg:SI 3 v1) (plus:SI (reg:SI 3 v1) (reg:SI 8 t0)))");
    b1.AddPatternOnly("(set (reg/i:SI 2 v0) (plus:SI (reg:SI 3 v1) (reg:SI 12 t4)))");
    b1.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    b1.SyncRtlInsnsFromInstructions();
    return cfg;
  };

  {
    const RtlControlFlowGraph sched_cfg = build_solo_sinkable_cfg(
        "(clobber (reg:DI 10 t2)) (insn_list:REG_LIBCALL (nil))", /*inverted_order=*/false);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = replay_sched2_via_gcc(sched_cfg);
    const RtlControlFlowGraph& target = fwd.post_state;
    ASSERT_LT(find_idx(target.rpo_blocks[1], "(const_int 20)))"),
              find_idx(target.rpo_blocks[1], "(clobber (reg:DI 10 t2))"))
        << target.FormatSummary();
    ASSERT_LT(find_idx(target.rpo_blocks[1], "(clobber (reg:DI 10 t2))"),
              find_idx(target.rpo_blocks[1], "(const_int 28)))"))
        << target.FormatSummary();
    std::vector<ChoicePoint> choices;
    const RtlControlFlowGraph alt0 =
        InvertScheduleBlockWithChoices(target, o2_mips1, /*assignments=*/{}, &choices);
    ASSERT_EQ(alt0.rpo_blocks.size(), 2u);
    EXPECT_LT(find_idx(alt0.rpo_blocks[1], "(const_int 28)))"),
              find_idx(alt0.rpo_blocks[1], "(const_int 20)))"))
        << alt0.FormatSummary();
    const ChoicePoint* b1_preimage_cp = nullptr;
    for (const ChoicePoint& cp : choices) {
      if (cp.debug_label == "stage3_sched2_preimage_b1") {
        b1_preimage_cp = &cp;
        break;
      }
    }
    ASSERT_NE(b1_preimage_cp, nullptr) << alt0.FormatSummary();
    ASSERT_GE(b1_preimage_cp->num_alternatives, 2u);
    const StageAssignments pick_alt1 = {{b1_preimage_cp->choice_id, 1u}};
    const RtlControlFlowGraph alt1 =
        InvertScheduleBlockWithChoices(target, o2_mips1, pick_alt1, /*out_choices=*/nullptr);
    ASSERT_EQ(alt1.rpo_blocks.size(), 2u);
    EXPECT_LT(find_idx(alt1.rpo_blocks[1], "(const_int 20)))"),
              find_idx(alt1.rpo_blocks[1], "(clobber (reg:DI 10 t2))"))
        << alt1.FormatSummary();
    EXPECT_LT(find_idx(alt1.rpo_blocks[1], "(clobber (reg:DI 10 t2))"),
              find_idx(alt1.rpo_blocks[1], "(const_int 28)))"))
        << alt1.FormatSummary();
    const gcc_harness::SubfunctionBoundarySnapshot alt1_replay = replay_sched2_via_gcc(alt1);
    EXPECT_EQ(alt1_replay.post_state.rpo_blocks[1].instructions, target.rpo_blocks[1].instructions);
  }

  // Negative C: solo-sinkable `g1` separated from `g2` by `(clobber (scratch:SI))`
  // must stay a barrier (no swap across the non-register clobber).
  {
    const RtlControlFlowGraph sched_cfg =
        build_solo_sinkable_cfg("(clobber (scratch:SI))", /*inverted_order=*/true);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = replay_sched2_via_gcc(sched_cfg);
    const RtlControlFlowGraph& target = fwd.post_state;
    ASSERT_LT(find_idx(target.rpo_blocks[1], "(const_int 20)))"),
              find_idx(target.rpo_blocks[1], "(clobber (scratch:SI))"))
        << target.FormatSummary();
    ASSERT_LT(find_idx(target.rpo_blocks[1], "(clobber (scratch:SI))"),
              find_idx(target.rpo_blocks[1], "(const_int 28)))"))
        << target.FormatSummary();
    const RtlControlFlowGraph lifted = InvertScheduleBlock(target, o2_mips1);
    ASSERT_EQ(lifted.rpo_blocks.size(), 2u);
    EXPECT_LT(find_idx(lifted.rpo_blocks[1], "(const_int 20)))"),
              find_idx(lifted.rpo_blocks[1], "(clobber (scratch:SI))"))
        << lifted.FormatSummary();
    EXPECT_LT(find_idx(lifted.rpo_blocks[1], "(clobber (scratch:SI))"),
              find_idx(lifted.rpo_blocks[1], "(const_int 28)))"))
        << lifted.FormatSummary();
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative A: `(clobber (mem:BLK (scratch)))` is a non-register barrier and
  // blocks swapping `[sp+28]` across it.
  {
    const RtlControlFlowGraph sched_cfg =
        build_pre_sched2_cfg("(clobber (mem:BLK (scratch)))", /*inverted_order=*/true);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = replay_sched2_via_gcc(sched_cfg);
    ASSERT_LT(find_idx(fwd.post_state.rpo_blocks[1], "(const_int 20)))"),
              find_idx(fwd.post_state.rpo_blocks[1], "(clobber (mem:BLK (scratch)))"))
        << fwd.post_state.FormatSummary();
    ASSERT_LT(find_idx(fwd.post_state.rpo_blocks[1], "(clobber (mem:BLK (scratch)))"),
              find_idx(fwd.post_state.rpo_blocks[1], "(const_int 28)))"))
        << fwd.post_state.FormatSummary();
    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_mips1);
    ASSERT_EQ(lifted.rpo_blocks.size(), 2u);
    EXPECT_LT(find_idx(lifted.rpo_blocks[1], "(const_int 20)))"),
              find_idx(lifted.rpo_blocks[1], "(const_int 28)))"))
        << lifted.FormatSummary();
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }

  // Negative B: `(clobber (reg:DI 24 t8))` collides with `$t8` (`[sp+28]`) and
  // blocks swapping `[sp+28]` across it.
  {
    const RtlControlFlowGraph sched_cfg = build_pre_sched2_cfg(
        "(clobber (reg:DI 24 t8)) (insn_list:REG_LIBCALL (nil))", /*inverted_order=*/true);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = replay_sched2_via_gcc(sched_cfg);
    ASSERT_LT(find_idx(fwd.post_state.rpo_blocks[1], "(const_int 20)))"),
              find_idx(fwd.post_state.rpo_blocks[1], "(clobber (reg:DI 24 t8))"))
        << fwd.post_state.FormatSummary();
    ASSERT_LT(find_idx(fwd.post_state.rpo_blocks[1], "(clobber (reg:DI 24 t8))"),
              find_idx(fwd.post_state.rpo_blocks[1], "(const_int 28)))"))
        << fwd.post_state.FormatSummary();
    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_mips1);
    ASSERT_EQ(lifted.rpo_blocks.size(), 2u);
    EXPECT_LT(find_idx(lifted.rpo_blocks[1], "(const_int 20)))"),
              find_idx(lifted.rpo_blocks[1], "(const_int 28)))"))
        << lifted.FormatSummary();
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << res.diff_detail;
  }
}

TEST_F(InvertScheduleBlockTest,
       Sched2UnschedulePreservesCleanLargeFrameBlock0PrologueOver32MemOps) {
  // Mirrors `function.c:5516-5611`, `config/mips/mips.c:4891-5063`, and
  // `sched.c:1740-1748` (`pending_lists_length > 32`): on a `> 32`-memory-op
  // Block 0 with a large-frame `$t4/$t5` prologue whose saves were interleaved
  // by `sched2`, `UnscheduleSched2BlockWithOptions` preserves a cleanly hoisted
  // top-of-block prologue (`TryPreserveCleanBlock0PrologueInTargetPerm`) instead
  // of overwriting it with an unhoistable re-interleaved order (positive), while
  // a non-Block-0 large-frame sequence without prologue hoisting still replays
  // exact `sched2` right-inverse cleanly (negative).
  const CompilationProfile o2_mips2{.optimize_level = 2,
                                    .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto build_large_frame_cfg = [&](bool with_large_prologue) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kGreg;
    cfg.sideband.frame_size_bytes = with_large_prologue ? 36096 : 0;
    cfg.sideband.outgoing_args_size = 0;
    cfg.sideband.saved_gpr_regnos =
        with_large_prologue ? std::vector<int>{16, 17, 31} : std::vector<int>{};
    cfg.sideband.is_leaf_function = true;
    cfg.rpo_blocks.resize(with_large_prologue ? 1 : 2);
    size_t work_b = with_large_prologue ? 0 : 1;
    if (!with_large_prologue) {
      cfg.rpo_blocks[0].id = 0;
      cfg.rpo_blocks[0].successors = {1};
      cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 8 t0) (const_int 0))");
      cfg.rpo_blocks[1].has_label = true;
      cfg.rpo_blocks[1].predecessors = {0};
    }
    RtlBasicBlock& blk = cfg.rpo_blocks[work_b];
    blk.id = static_cast<uint32_t>(work_b);
    // 34 independent memory loads + store to exceed `pending_lists_length > 32`.
    // Under `with_large_prologue = true`, `kScheduleBlockSched2` runs GCC's
    // `thread_prologue_and_epilogue_insns` first (emitting the real MIPS large-
    // frame `$t4/$t5` prologue and epilogue) before `schedule_insns` interleaves
    // the prologue across the `> 32` loads.
    blk.AddPatternOnly("(set (reg:SI 2 v0) (const_int 0))");
    for (int i = 0; i < 34; ++i) {
      blk.AddPatternOnly("(set (reg:SI 9 t1) (mem/u:SI (plus:SI (reg:SI 4 a0) (const_int " +
                         std::to_string(i * 4) + "))))");
      blk.AddPatternOnly("(set (reg:SI 2 v0) (plus:SI (reg:SI 2 v0) (reg:SI 9 t1)))");
    }
    blk.AddPatternOnly("(set (mem:SI (reg:SI 5 a1)) (reg:SI 2 v0))");
    blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
    blk.SyncRtlInsnsFromInstructions();
    return cfg;
  };

  for (bool with_large_prologue : {true, false}) {
    const RtlControlFlowGraph pre_cfg = build_large_frame_cfg(with_large_prologue);
    ctx_.BeginFunction(with_large_prologue ? "large_frame_b0_pos" : "large_frame_b1_neg");
    hooks_.ApplyCompilationProfile(o2_mips2);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre_cfg, /*pre_asm_lines=*/{},
        o2_mips2.optimize_level, o2_mips2.c_flags);
    const RtlControlFlowGraph lifted = InvertScheduleBlock(fwd.post_state, o2_mips2);
    ASSERT_EQ(lifted.rpo_blocks.size(), pre_cfg.rpo_blocks.size());
    if (with_large_prologue) {
      // Positive: all 3 callee-saved prologue stores (`$ra`, `$s1`, `$s0`) via
      // `$t5` are cleanly hoisted at the top of Block 0 ahead of the first body load.
      const auto& insns = lifted.rpo_blocks[0].instructions;
      int last_save_idx = -1;
      int first_body_load_idx = -1;
      for (int i = 0; i < static_cast<int>(insns.size()); ++i) {
        if (insns[static_cast<size_t>(i)].find("(mem:SI (plus:SI (reg:SI 13 t5)") !=
            std::string::npos) {
          last_save_idx = i;
        }
        if (first_body_load_idx < 0 &&
            insns[static_cast<size_t>(i)].find("(mem/u:SI (plus:SI (reg:SI 4 a0)") !=
                std::string::npos) {
          first_body_load_idx = i;
        }
      }
      ASSERT_GE(last_save_idx, 0) << lifted.FormatSummary();
      ASSERT_GE(first_body_load_idx, 0) << lifted.FormatSummary();
      EXPECT_LT(last_save_idx, first_body_load_idx) << lifted.FormatSummary();
    }
    const gcc_harness::RightInverseResult res =
        verifier_.VerifySubfunctionBoundaryRightInverse(fwd);
    EXPECT_TRUE(res.matches) << (with_large_prologue ? "with_large_prologue=true: "
                                                     : "with_large_prologue=false: ")
                             << res.diff_detail;
  }
}

TEST_F(InvertScheduleBlockTest, Sched1UnscheduleModelsTrySplitEmptyLogLinksAndDeadInsnRegNSets) {
  // Mirrors `sched.c:4825-4848` (`try_split` creates fresh split insns with
  // empty `LOG_LINKS`, so a partial-word `SUBREG` `lui` has `REG_DEP_OUTPUT`
  // cost 1 from a prior full-register load rather than a `flow.c:2076-2092`
  // `kTrue` link with load latency 3) and `flow.c:1478-1518, 1705-1796`
  // (`insn_dead_p`: dead pseudos whose consumers are dead have `reg_n_sets == 0`,
  // preventing `birthing_insn_p` at `sched.c:2492`).
  const CompilationProfile o2_mips1{.optimize_level = 2,
                                    .c_flags = {"-O2", "-G", "8", "-mips1", "-mcpu=r4000"}};

  class Pass06ReplayProvider final : public gcc_harness::SubfunctionInverseProvider {
   public:
    RtlControlFlowGraph InvertScheduleBlock(const RtlControlFlowGraph& scheduled_cfg_x,
                                            const CompilationProfile& profile) const override {
      RtlControlFlowGraph unsched = lifter::InvertScheduleBlock(scheduled_cfg_x, profile);
      return InvertUpdateFlowInfoForSched1Replay(unsched, scheduled_cfg_x, profile);
    }
  };
  Pass06ReplayProvider pass06_provider;
  gcc_harness::RightInverseVerifier pass06_verifier(&ctx_, &hooks_, &pass06_provider);

  // Positive 1 & Negative 1 (A1: `try_split` partial-word `SUBREG` `large_int`
  // vs non-`large_int` single-word move):
  // A `> 32`-memory-op block with `(set (reg:DI 82) (mem:DI ...))` followed by
  // `(set (subreg:SI (reg:DI 82) 0) (const_int -305419897))` (`large_int`)
  // splits in GCC `sched1` with `LOG_LINKS == NULL` (`kOutput` cost 1), whereas
  // replacing the constant with a small 16-bit int (`42`) does NOT split (`flow`
  // attaches `kTrue` load-latency 3). Both must pass live GCC `VerifySched1StageRightInverse`.
  auto build_subreg_sched1_cfg = [](bool use_large_int) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kCombine;
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 29, 31};
    cfg.sideband.max_regno = 90;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:DI 82) (mem:DI (symbol_ref:SI (\"g_src64\"))))");
    b0.AddPatternOnly(use_large_int ? "(set (subreg:SI (reg:DI 82) 0) (const_int -305419897))"
                                    : "(set (subreg:SI (reg:DI 82) 0) (const_int 42))");
    b0.AddPatternOnly("(set (mem:DI (symbol_ref:SI (\"g_sink64\"))) (reg:DI 82))");
    b0.AddPatternOnly("(set (reg:SI 85) (mem/u:SI (symbol_ref:SI (\"g_arr\"))))");
    for (int i = 1; i <= 34; ++i) {
      b0.AddPatternOnly(
          "(set (reg:SI 86) (mem/u:SI (const:SI (plus:SI "
          "(symbol_ref:SI (\"g_arr\")) (const_int " +
          std::to_string(i * 4) + ")))))");
      b0.AddPatternOnly("(set (reg:SI 85) (plus:SI (reg:SI 85) (reg:SI 86)))");
    }
    b0.AddPatternOnly("(set (reg:SI 87) (mem:SI (plus:SI (reg:SI 30 $fp) (const_int 4))))");
    b0.AddPatternOnly("(set (mem/s:SI (symbol_ref:SI (\"g_sym1\"))) (reg:SI 87))");
    b0.AddPatternOnly("(set (reg:SI 88) (mem/s:SI (plus:SI (reg:SI 30 $fp) (const_int 8))))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_sym2\"))) (reg:SI 88))");
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_sink\"))) (reg:SI 85))");
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  for (bool use_large_int : {true, false}) {
    const RtlControlFlowGraph pre_cfg = build_subreg_sched1_cfg(use_large_int);
    ctx_.BeginFunction(use_large_int ? "sched1_subreg_split_pos" : "sched1_subreg_small_neg");
    hooks_.ApplyCompilationProfile(o2_mips1);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched1, pre_cfg, /*pre_asm_lines=*/{},
        o2_mips1.optimize_level, o2_mips1.c_flags);
    const gcc_harness::RightInverseResult res =
        pass06_verifier.VerifySched1StageRightInverse(fwd.post_state);
    EXPECT_TRUE(res.matches) << (use_large_int ? "large_int=true: " : "large_int=false: ")
                             << res.diff_detail;
  }

  // Positive 2 & Negative 2 (A2: dead pseudo chain whose consumer writes an
  // unused hard reg vs live consumer with `(use (reg:SF 5 a1))`):
  auto build_dead_pseudo_sched1_cfg = [](bool keep_a1_live) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kCombine;
    cfg.sideband.basic_block_live_at_start[0] = {4, 6, 7, 29, 31};
    cfg.sideband.max_regno = 90;
    RtlBasicBlock b0;
    b0.id = 0;
    b0.AddPatternOnly("(set (reg:SF 77) (float:SF (mem:SI (reg:SI 4 a0))))");
    b0.AddPatternOnly("(set (reg:SF 5 a1) (mult:SF (reg:SF 77) (reg:SF 6 a2)))");
    b0.AddPatternOnly("(set (reg:SI 85) (mem/u:SI (symbol_ref:SI (\"g_arr\"))))");
    for (int i = 1; i <= 33; ++i) {
      b0.AddPatternOnly(
          "(set (reg:SI 86) (mem/u:SI (const:SI (plus:SI "
          "(symbol_ref:SI (\"g_arr\")) (const_int " +
          std::to_string(i * 4) + ")))))");
      b0.AddPatternOnly("(set (reg:SI 85) (plus:SI (reg:SI 85) (reg:SI 86)))");
    }
    b0.AddPatternOnly("(set (mem:SI (symbol_ref:SI (\"g_sink\"))) (reg:SI 85))");
    if (keep_a1_live) {
      b0.AddPatternOnly("(use (reg:SF 5 a1))");
    }
    b0.AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return cfg;
  };

  for (bool keep_a1_live : {false, true}) {
    const RtlControlFlowGraph pre_cfg = build_dead_pseudo_sched1_cfg(keep_a1_live);
    ctx_.BeginFunction(keep_a1_live ? "sched1_live_pseudo_neg" : "sched1_dead_pseudo_pos");
    hooks_.ApplyCompilationProfile(o2_mips1);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched1, pre_cfg, /*pre_asm_lines=*/{},
        o2_mips1.optimize_level, o2_mips1.c_flags);
    const gcc_harness::RightInverseResult res =
        pass06_verifier.VerifySched1StageRightInverse(fwd.post_state);
    EXPECT_TRUE(res.matches) << (keep_a1_live ? "keep_a1_live=true: " : "keep_a1_live=false: ")
                             << res.diff_detail;
  }
}

TEST_F(InvertScheduleBlockTest,
       Sched1RestoresReversedScratchUnusedBeforeDeadForHardDestParallelPositiveAndNegative) {
  // Mirrors `combine.c:2134-2160` (`i3_subst_into_i2`) + `sched.c:2779-3018`:
  // when `kSched` contains a hard-reg-dest `PARALLEL` with distinct-mode
  // `(clobber (scratch:M))` arms whose `REG_UNUSED (scratch:M)` notes are
  // reversed and follow `REG_DEAD`, `InvertScheduleBlock` restores the
  // pre-`sched1` `[REG_UNUSED(rev scratch), REG_DEAD]` order (positive),
  // whereas already-forward `REG_UNUSED` stays after `REG_DEAD` (negative).
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto run_case = [&](bool reversed_scratch) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched;
    cfg.sideband.basic_block_live_at_start[0] = {29, 31, 44, 45};
    cfg.sideband.max_regno = 76;
    RtlBasicBlock b0;
    b0.id = 0;
    const std::string notes =
        reversed_scratch
            ? "(expr_list:REG_DEAD (reg:DF 44 $f12) (expr_list:REG_UNUSED (scratch:DF) "
              "(expr_list:REG_UNUSED (scratch:SI) (nil))))"
            : "(expr_list:REG_DEAD (reg:DF 44 $f12) (expr_list:REG_UNUSED (scratch:SI) "
              "(expr_list:REG_UNUSED (scratch:DF) (nil))))";
    b0.AddPatternOnly(
        "(parallel[ (set (reg/i:SI 2 v0) (fix:SI (reg:DF 44 $f12))) "
        "(clobber (scratch:SI)) (clobber (scratch:DF)) ] ) " +
        notes);
    b0.AddPatternOnly("(use (reg/i:SI 2 v0)) (expr_list:REG_DEAD (reg/i:SI 2 v0) (nil))");
    b0.SyncRtlInsnsFromInstructions();
    cfg.rpo_blocks = {std::move(b0)};
    return InvertScheduleBlock(cfg, o2_mips2).rpo_blocks[0].instructions[0];
  };

  const std::string pos = run_case(/*reversed_scratch=*/true);
  EXPECT_LT(pos.find("REG_UNUSED (scratch:DF)"), pos.find("REG_DEAD (reg:DF 44 $f12)")) << pos;
  EXPECT_LT(pos.find("REG_UNUSED (scratch:SI)"), pos.find("REG_DEAD (reg:DF 44 $f12)")) << pos;

  const std::string neg = run_case(/*reversed_scratch=*/false);
  EXPECT_LT(neg.find("REG_DEAD (reg:DF 44 $f12)"), neg.find("REG_UNUSED (scratch:SI)")) << neg;
}

TEST_F(InvertScheduleBlockTest,
       RestoresLoopHoistedDiSignExtendRegEqualAcrossPreheaderPositiveAndNegative) {
  // Mirrors `loop.c` (`move_movables`) + `optabs.c:2507-2524` + `flow.c:957-969`:
  // when a loop-invariant `(ashiftrt:SI src 31)` sign-fill for an unpaired
  // `!gp64` `no_conflict` `REG_LIBCALL` extend is hoisted into a dominating
  // preheader block (either register-carried or reloaded from a non-aliased
  // `$sp` spill slot past a disjoint `$sp` store or call), `InvertScheduleBlock`
  // attaches `(REG_EQUAL (sign_extend:DI word1_src))` to the restored
  // `REG_RETVAL` self-move (positive); when the loop body overwrites the
  // carrier, `frame_pointer_needed` aliases `$sp` slots, or a call clobbers an
  // outgoing call-arg home-area `$sp` slot, no bogus `REG_EQUAL` is attached
  // (negative).
  const CompilationProfile o2_mips2{.optimize_level = 2, .c_flags = {"-O2", "-mips2"}};
  auto run_case = [&](bool spill_word1, bool clobber_fp_in_loop, bool frame_pointer_needed = false,
                      int spill_off = 20, bool call_in_loop = false) {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kSched2;
    cfg.sideband.is_leaf_function = false;
    cfg.sideband.frame_size_bytes = 40;
    cfg.sideband.outgoing_args_size = 16;
    cfg.sideband.frame_pointer_needed = frame_pointer_needed;
    cfg.sideband.saved_gpr_regnos = {20, 21, 30, 31};
    cfg.sideband.basic_block_live_at_start[0] = {4, 5, 20, 21, 29, 30, 31};
    cfg.sideband.basic_block_live_at_start[1] = {4, 5, 20, 29, 30};
    cfg.sideband.basic_block_live_at_start[2] = {29};
    cfg.rpo_blocks.resize(3);

    const std::string spill_mem =
        absl::StrCat("(mem:SI (plus:SI (reg:SI 29 sp) (const_int ", spill_off, ")))");

    RtlBasicBlock& b0 = cfg.rpo_blocks[0];
    b0.id = 0;
    b0.successors = {1};
    b0.AddPatternOnly("(set (reg:SI 20 s4) (mem/u:SI (reg:SI 4 a0)))");
    b0.AddPatternOnly("(set (reg:SI 30 fp) (ashiftrt:SI (reg:SI 20 s4) (const_int 31)))");
    if (spill_word1) {
      b0.AddPatternOnly(absl::StrCat("(set ", spill_mem, " (reg:SI 20 s4))"));
      b0.AddPatternOnly("(set (mem:SI (plus:SI (reg:SI 29 sp) (const_int 28))) (reg:SI 21 s5))");
    }
    b0.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b1 = cfg.rpo_blocks[1];
    b1.id = 1;
    b1.has_label = true;
    b1.successors = {1, 2};
    b1.AddPatternOnly("(clobber (reg:DI 8 t0)) (insn_list:REG_LIBCALL (nil))");
    if (spill_word1) {
      b1.AddPatternOnly(absl::StrCat("(set (subreg:SI (reg:DI 8 t0) 1) ", spill_mem, ")"));
    } else {
      b1.AddPatternOnly("(set (subreg:SI (reg:DI 8 t0) 1) (reg:SI 20 s4))");
    }
    b1.AddPatternOnly("(set (subreg:SI (reg:DI 8 t0) 0) (reg:SI 30 fp))");
    b1.AddPatternOnly(
        "(set (mem:DI (reg:SI 5 a1)) (reg:DI 8 t0)) (expr_list:REG_DEAD (reg:DI 8 t0) (nil))");
    if (clobber_fp_in_loop) {
      b1.AddPatternOnly("(set (reg:SI 30 fp) (const_int 7))");
    }
    if (call_in_loop) {
      b1.AddPatternOnly(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"ping\"))) (const_int 16)) "
          "(clobber (reg:SI 31 ra)) ] )");
    }
    b1.AddPatternOnly("(set (reg:SI 4 a0) (plus:SI (reg:SI 4 a0) (const_int -1)))");
    b1.AddPatternOnly(
        "(set (pc) (if_then_else (ne:SI (reg:SI 4 a0) (const_int 0)) (label_ref L1) (pc)))");
    b1.SyncRtlInsnsFromInstructions();

    RtlBasicBlock& b2 = cfg.rpo_blocks[2];
    b2.id = 2;
    b2.has_label = true;
    b2.AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"sink\"))) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] )");
    b2.AddPatternOnly("(use (reg/i:SI 2 v0))");
    b2.SyncRtlInsnsFromInstructions();

    const RtlControlFlowGraph out = InvertThreadPrologueAndEpilogueInsns(cfg, o2_mips2);
    return out.FormatSummary();
  };

  // Positive 1: direct register-carried sign-fill hoisted into preheader `B0`.
  const std::string pos_reg = run_case(/*spill_word1=*/false, /*clobber_fp_in_loop=*/false);
  EXPECT_NE(pos_reg.find("REG_RETVAL (expr_list:REG_EQUAL (sign_extend:DI (reg:SI 20 s4))"),
            std::string::npos)
      << pos_reg;

  // Positive 2: `word1` reloaded from local spill slot `$sp+20` past disjoint
  // `$sp+28` store and a loop call (`20 >= max(16, outgoing_args_size)`).
  const std::string pos_spill =
      run_case(/*spill_word1=*/true, /*clobber_fp_in_loop=*/false, /*frame_pointer_needed=*/false,
               /*spill_off=*/20, /*call_in_loop=*/true);
  EXPECT_NE(pos_spill.find("REG_RETVAL (expr_list:REG_EQUAL (sign_extend:DI "
                           "(mem:SI (plus:SI (reg:SI 29 sp) (const_int 20))))"),
            std::string::npos)
      << pos_spill;

  // Negative 1: overwriting `$fp` in the loop body invalidates loop-invariance.
  const std::string neg_clobber = run_case(/*spill_word1=*/false, /*clobber_fp_in_loop=*/true);
  EXPECT_NE(neg_clobber.find("REG_RETVAL"), std::string::npos) << neg_clobber;
  EXPECT_EQ(neg_clobber.find("REG_EQUAL"), std::string::npos) << neg_clobber;

  // Negative 2: `frame_pointer_needed == true` treats `$sp` slots as aliased,
  // blocking resolution past the `$sp+28` store.
  const std::string neg_fp = run_case(/*spill_word1=*/true, /*clobber_fp_in_loop=*/false,
                                      /*frame_pointer_needed=*/true, /*spill_off=*/20,
                                      /*call_in_loop=*/false);
  EXPECT_NE(neg_fp.find("REG_RETVAL"), std::string::npos) << neg_fp;
  EXPECT_EQ(neg_fp.find("REG_EQUAL"), std::string::npos) << neg_fp;

  // Negative 3: `$sp+8` inside the outgoing call-arg home area (`< 16`) is
  // treated as call-clobberable across the loop call.
  const std::string neg_call_arg =
      run_case(/*spill_word1=*/true, /*clobber_fp_in_loop=*/false, /*frame_pointer_needed=*/false,
               /*spill_off=*/8, /*call_in_loop=*/true);
  EXPECT_NE(neg_call_arg.find("REG_RETVAL"), std::string::npos) << neg_call_arg;
  EXPECT_EQ(neg_call_arg.find("REG_EQUAL"), std::string::npos) << neg_call_arg;
}

TEST_F(InvertScheduleBlockTest, B0CrossBankLiveOutFprIncomingArgCopyHoistPositiveAndNegative) {
  // Mirrors `function.c:assign_parms` + `sched.c:3191-3215`: on `B0`, a
  // displaced live-out cross-bank FPR incoming-arg copy `(set (reg:SF 52 $f20)
  // (reg:SF 4 a0))` deferred by real GCC `sched2` behind a higher-priority GPR
  // ALU chain is hoisted back to `B0[0]` (positive). When `$f20` is NOT
  // live-out of `B0` (dies inside `B0`), it is NOT hoisted to `B0[0]`
  // (negative).
  const CompilationProfile o2_prof{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}};
  auto run_case = [&](bool fpr_live_out) {
    RtlControlFlowGraph pre;
    pre.pass = RtlPassKind::kGreg;
    pre.sideband.is_leaf_function = true;
    pre.sideband.basic_block_live_at_start[0] = {4, 5, 6, 29, 31};
    pre.rpo_blocks.resize(fpr_live_out ? 2 : 1);

    RtlBasicBlock& b0 = pre.rpo_blocks[0];
    b0.id = 0;
    if (fpr_live_out) {
      b0.successors = {1};
    }
    b0.AddPatternOnly(
        "(set (reg:SF 52 $f20) (reg:SF 4 a0)) (expr_list:REG_DEAD (reg:SF 4 a0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 8 t0) (plus:SI (reg:SI 5 a1) (const_int 7)))");
    b0.AddPatternOnly(
        "(set (reg:SI 9 t1) (xor:SI (reg:SI 8 t0) (reg:SI 6 a2))) "
        "(expr_list:REG_DEAD (reg:SI 8 t0) (nil))");
    b0.AddPatternOnly("(set (reg:SI 10 t2) (plus:SI (reg:SI 9 t1) (const_int 3)))");
    if (fpr_live_out) {
      b0.AddPatternOnly(
          "(set (mem:SI (reg:SI 6 a2)) (reg:SI 10 t2)) "
          "(expr_list:REG_DEAD (reg:SI 10 t2) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))");
    } else {
      b0.AddPatternOnly(
          "(set (mem:SF (reg:SI 6 a2)) (reg:SF 52 $f20)) "
          "(expr_list:REG_DEAD (reg:SF 52 $f20) (nil))");
      b0.AddPatternOnly(
          "(set (reg/i:SI 2 v0) (plus:SI (reg:SI 10 t2) (reg:SI 9 t1))) "
          "(expr_list:REG_DEAD (reg:SI 10 t2) (expr_list:REG_DEAD (reg:SI 9 t1) (nil)))");
      b0.AddPatternOnly("(use (reg/i:SI 2 v0))");
      b0.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    }
    b0.SyncRtlInsnsFromInstructions();

    if (fpr_live_out) {
      pre.sideband.basic_block_live_at_start[1] = {29, 31, 52};
      RtlBasicBlock& b1 = pre.rpo_blocks[1];
      b1.id = 1;
      b1.has_label = true;
      b1.predecessors = {0};
      b1.AddPatternOnly(
          "(set (reg/i:SF 32 $f0) (reg:SF 52 $f20)) (expr_list:REG_DEAD (reg:SF 52 $f20) (nil))");
      b1.AddPatternOnly("(use (reg/i:SF 32 $f0))");
      b1.AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
      b1.SyncRtlInsnsFromInstructions();
    }

    hooks_.ApplyCompilationProfile(o2_prof);
    const gcc_harness::SubfunctionBoundarySnapshot fwd = hooks_.ExecuteSubfunctionBoundary(
        gcc_harness::SubfunctionId::kScheduleBlockSched2, pre, {}, 2, o2_prof.c_flags);
    RtlControlFlowGraph post = fwd.post_state;
    post.sideband = pre.sideband;
    const RtlControlFlowGraph inv = InvertScheduleBlock(post, o2_prof);
    return std::make_pair(post.rpo_blocks[0].instructions, inv.rpo_blocks[0].instructions);
  };

  auto find_idx = [](const std::vector<std::string>& insns, std::string_view sub) -> int {
    for (size_t i = 0; i < insns.size(); ++i) {
      if (insns[i].find(sub) != std::string::npos) return static_cast<int>(i);
    }
    return -1;
  };
  constexpr std::string_view kFprCopy = "(set (reg:SF 52 $f20) (reg:SF 4 a0))";
  constexpr std::string_view kAluHead = "(set (reg:SI 8 t0)";

  const auto [pos_post, pos_inv] = run_case(/*fpr_live_out=*/true);
  ASSERT_GE(find_idx(pos_post, kFprCopy), 0);
  ASSERT_GE(find_idx(pos_post, kAluHead), 0);
  ASSERT_GT(find_idx(pos_post, kFprCopy), find_idx(pos_post, kAluHead));
  EXPECT_LT(find_idx(pos_inv, kFprCopy), find_idx(pos_inv, kAluHead));

  const auto [neg_post, neg_inv] = run_case(/*fpr_live_out=*/false);
  ASSERT_GE(find_idx(neg_post, kFprCopy), 0);
  ASSERT_GE(find_idx(neg_post, kAluHead), 0);
  ASSERT_GT(find_idx(neg_post, kFprCopy), find_idx(neg_post, kAluHead));
  EXPECT_GT(find_idx(neg_inv, kFprCopy), find_idx(neg_inv, kAluHead));
}

INSTANTIATE_TEST_SUITE_P(AllRoundTripCases, InvertScheduleBlockCorpusTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

}  // namespace
}  // namespace rom_nom_nom::lifter
