#include "lifter/stages_0_6_pipeline.h"

#include <memory>
#include <utility>
#include <vector>

#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/pass00_final_and_gas.h"
#include "lifter/pass01_dbr_schedule.h"
#include "lifter/pass02_jump2_cross_jump.h"
#include "lifter/pass03_sched2_post_reload.h"
#include "lifter/pass04_greg_reload.h"
#include "lifter/pass05_lreg_local_alloc.h"
#include "lifter/pass06_sched1_pre_alloc.h"
#include "lifter/pipeline_search.h"

namespace rom_nom_nom::lifter {

PipelineSolver MakeStages0To6PipelineSolver(const CompilationProfile& profile) {
  const ParsedCompilerFlags flags = ParseProfileFlags(profile);
  const bool opt_enabled = flags.RunsOptimizerPasses();
  const bool dbr_enabled = flags.RunsDbrSchedule();
  const bool sched1_enabled = flags.RunsSched1();

  auto stage0 = MakeSingleCandidateStage0Adapter(
      [](const Stage0FunctionInput& input) -> RtlControlFlowGraph {
        if (input.machine_words.empty()) {
          return RtlControlFlowGraph{};
        }
        RtlControlFlowGraph y = InvertFinalAndGasFunction(input);
        if (!y.rpo_blocks.empty()) {
          y.pass = RtlPassKind::kDbr;
        }
        return y;
      },
      "Pass00 (kDbr) failed");

  std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
  stages.reserve(6);

  stages.push_back(MakeSingleCandidateStageAdapter(
      PipelineStage::kStage1DbrSchedule,
      [profile, dbr_enabled](const RtlControlFlowGraph& in) -> RtlControlFlowGraph {
        RtlControlFlowGraph y = dbr_enabled ? InvertPass01DbrSchedule(in, profile) : in;
        if (!y.rpo_blocks.empty()) {
          y.pass = RtlPassKind::kJump2;
        }
        return y;
      },
      "Pass01 (kJump2) failed"));

  stages.push_back(MakeSingleCandidateStageAdapter(
      PipelineStage::kStage2Jump2CrossJump,
      [profile, opt_enabled](const RtlControlFlowGraph& in) -> RtlControlFlowGraph {
        RtlControlFlowGraph y = opt_enabled ? InvertPass02Jump2CrossJump(in, profile) : in;
        if (!y.rpo_blocks.empty()) {
          y.pass = RtlPassKind::kSched2;
        }
        return y;
      },
      "Pass02 (kSched2) failed"));

  stages.push_back(MakeSingleCandidateStageAdapter(
      PipelineStage::kStage3Sched2PostReload,
      [profile](const RtlControlFlowGraph& in) -> RtlControlFlowGraph {
        RtlControlFlowGraph y = InvertPass03Sched2PostReload(in, profile);
        if (!y.rpo_blocks.empty()) {
          y.pass = RtlPassKind::kGreg;
        }
        return y;
      },
      "Pass03 (kGreg) failed"));

  stages.push_back(MakeSingleCandidateStageAdapter(
      PipelineStage::kStage4GregReload,
      [profile](const RtlControlFlowGraph& in) -> RtlControlFlowGraph {
        RtlControlFlowGraph y = InvertPass04GregReload(in, profile);
        if (!y.rpo_blocks.empty()) {
          y.pass = RtlPassKind::kLreg;
        }
        return y;
      },
      "Pass04 (kLreg) failed"));

  stages.push_back(MakeSingleCandidateStageAdapter(
      PipelineStage::kStage5LregLocalAlloc,
      [profile, opt_enabled](const RtlControlFlowGraph& in) -> RtlControlFlowGraph {
        RtlControlFlowGraph y = opt_enabled ? InvertPass05LregLocalAlloc(in, profile) : in;
        if (!y.rpo_blocks.empty()) {
          y.pass = RtlPassKind::kSched;
        }
        return y;
      },
      "Pass05 (kSched) failed"));

  stages.push_back(MakeSingleCandidateStageAdapter(
      PipelineStage::kStage6Sched1PreAlloc,
      [profile, sched1_enabled](const RtlControlFlowGraph& in) -> RtlControlFlowGraph {
        RtlControlFlowGraph y = sched1_enabled ? InvertPass06Sched1PreAlloc(in, profile) : in;
        if (!y.rpo_blocks.empty()) {
          y.pass = RtlPassKind::kCombine;
        }
        return y;
      },
      "Pass06 (kCombine) failed"));

  return PipelineSolver(std::move(stage0), std::move(stages));
}

}  // namespace rom_nom_nom::lifter
