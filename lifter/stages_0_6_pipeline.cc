#include "lifter/stages_0_6_pipeline.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/strings/ascii.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/invert_schedule_block.h"
#include "lifter/mips_idiom_utils.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/pass00_final_and_gas.h"
#include "lifter/pass01_dbr_schedule.h"
#include "lifter/pass02_jump2_cross_jump.h"
#include "lifter/pass03_sched2_post_reload.h"
#include "lifter/pass04_greg_reload.h"
#include "lifter/pass05_lreg_local_alloc.h"
#include "lifter/pass06_sched1_pre_alloc.h"
#include "lifter/pipeline_search.h"
#include "lifter/reconstruct_hard_reg_liveness.h"
#include "lifter/rtl_cfg_utils.h"
#include "lifter/rtl_liveness.h"
#include "lifter/sched_model.h"
#include "lifter/sched_stage0_attribution.h"

namespace rom_nom_nom::lifter {
namespace {

std::string CollapseWhitespace(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    if (absl::ascii_isspace(s[i])) {
      if (!out.empty() && out.back() != ' ') {
        out.push_back(' ');
      }
      while (i < s.size() && absl::ascii_isspace(s[i])) {
        ++i;
      }
      continue;
    }
    out.push_back(s[i++]);
  }
  return out;
}

bool IsJumpLikePattern(const RtlExpr& pat) {
  if (pat.op == RtlOp::kReturn) {
    return true;
  }
  if (pat.IsSet() && pat.SetDest().op == RtlOp::kPc) {
    return true;
  }
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : pat.children) {
      if (ch.op == RtlOp::kReturn || (ch.IsSet() && ch.SetDest().op == RtlOp::kPc)) {
        return true;
      }
    }
  }
  return false;
}

bool ReplayInsnsMatch(std::string_view act, std::string_view exp, bool check_reg_dead_on_non_jump) {
  if (act == exp) {
    return true;
  }
  const auto act_pn = ParsePatternAndNotes(act);
  const auto exp_pn = ParsePatternAndNotes(exp);
  if (act_pn.ok() && exp_pn.ok()) {
    if (act_pn->pattern != exp_pn->pattern) {
      return false;
    }
    if (!check_reg_dead_on_non_jump || IsJumpLikePattern(act_pn->pattern)) {
      return true;
    }
    // Every `REG_DEAD` carried by `exp` on a non-jump insn must be confirmed
    // dead by `sched1` dataflow in `act`; an unconfirmed `REG_DEAD` in `exp`
    // indicates a live-after register (e.g. an un-transferred `reorg.c`
    // `update_reg_dead_notes` death from Stage 1) that would mislead `lreg`/`greg`.
    std::vector<const RtlExpr*> act_deads;
    act_deads.reserve(act_pn->reg_notes.size());
    for (const RtlRegNote& n : act_pn->reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead) {
        act_deads.push_back(&n.datum);
      }
    }
    for (const RtlRegNote& n : exp_pn->reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead &&
          std::none_of(act_deads.begin(), act_deads.end(),
                       [&](const RtlExpr* act_datum) { return *act_datum == n.datum; })) {
        return false;
      }
    }
    return true;
  }
  return CollapseWhitespace(act) == CollapseWhitespace(exp);
}

// Collects every RPO block index where `replayed` fails to match `expected`'s
// scheduled instruction sequence (and, for `kSched1`, non-jump `REG_DEAD` notes,
// since `sched1` rebuilds `REG_DEAD` notes from scratch).
absl::btree_set<size_t> CollectReplayMismatchedBlocks(const RtlControlFlowGraph& replayed,
                                                      const RtlControlFlowGraph& expected,
                                                      bool check_reg_dead_on_non_jump = false) {
  absl::btree_set<size_t> mismatched;
  const size_t n = expected.rpo_blocks.size();
  if (replayed.rpo_blocks.size() != n) {
    for (size_t b = 0; b < n; ++b) {
      mismatched.insert(b);
    }
    return mismatched;
  }
  for (size_t b = 0; b < n; ++b) {
    const auto& act = replayed.rpo_blocks[b].instructions;
    const auto& exp = expected.rpo_blocks[b].instructions;
    if (act.size() != exp.size()) {
      mismatched.insert(b);
      continue;
    }
    for (size_t i = 0; i < act.size(); ++i) {
      if (!ReplayInsnsMatch(act[i], exp[i], check_reg_dead_on_non_jump)) {
        mismatched.insert(b);
        break;
      }
    }
  }
  return mismatched;
}

int StagePassRank(RtlPassKind pass) {
  switch (pass) {
    case RtlPassKind::kRtl:
      return 0;
    case RtlPassKind::kJump:
      return 1;
    case RtlPassKind::kCse:
      return 2;
    case RtlPassKind::kLoop:
      return 3;
    case RtlPassKind::kCse2:
      return 4;
    case RtlPassKind::kFlow:
      return 5;
    case RtlPassKind::kCombine:
      return 6;
    case RtlPassKind::kSched:
      return 7;
    case RtlPassKind::kLreg:
      return 8;
    case RtlPassKind::kGreg:
      return 9;
    case RtlPassKind::kSched2:
      return 10;
    case RtlPassKind::kJump2:
      return 11;
    case RtlPassKind::kDbr:
      return 12;
  }
  return 12;
}

}  // namespace

PipelineSolver MakeStages0To6PipelineSolver(const CompilationProfile& profile,
                                            RtlPassKind target_pass,
                                            Stages0To6PipelineOptions options) {
  const ParsedCompilerFlags flags = ParseProfileFlags(profile);
  const bool opt_enabled = flags.RunsOptimizerPasses();
  const bool dbr_enabled = flags.RunsDbrSchedule();
  const bool sched1_enabled = flags.RunsSched1();
  const bool sched2_enabled = flags.RunsSched2();
  const bool verify_sched_replay = options.verify_sched_replay;
  const int target_rank = StagePassRank(target_pass);

  auto stage0 = MakeStage0Adapter([profile, sched1_enabled, sched2_enabled](
                                      const Stage0FunctionInput& input,
                                      const StageAssignments& assignments) -> StageStepOutput {
    StageStepOutput step;
    if (input.machine_words.empty()) {
      step.ok = false;
      step.conflict.failing_stage = PipelineStage::kStage0FinalAndGas;
      step.conflict.is_global_conflict = true;
      step.conflict.reason = "Pass00 (kDbr) failed";
      return step;
    }
    RtlControlFlowGraph y = InvertFinalAndGasFunction(input);
    if (y.rpo_blocks.empty()) {
      step.ok = false;
      step.conflict.failing_stage = PipelineStage::kStage0FinalAndGas;
      step.conflict.is_global_conflict = true;
      step.conflict.reason = "Pass00 (kDbr) failed";
      return step;
    }
    y.pass = RtlPassKind::kDbr;
    if (sched1_enabled || sched2_enabled) {
      sched_model::ApplyStage0VolatileBaseChoices(&y, profile, assignments, &step.choice_points);
    }
    step.ok = true;
    step.cfg = std::move(y);
    return step;
  });

  std::vector<std::unique_ptr<PipelineStageAdapter>> stages;
  stages.reserve(6);

  if (target_rank <= StagePassRank(RtlPassKind::kJump2)) {
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage1DbrSchedule,
        [profile, dbr_enabled](const RtlControlFlowGraph& in,
                               const StageAssignments& assignments) -> StageStepOutput {
          if (!dbr_enabled) {
            StageStepOutput step;
            step.cfg = in;
            if (step.cfg.rpo_blocks.empty()) {
              step.ok = false;
              step.conflict.failing_stage = PipelineStage::kStage1DbrSchedule;
              step.conflict.is_global_conflict = true;
              step.conflict.reason = "Pass01 (kJump2) failed";
              return step;
            }
            step.cfg.pass = RtlPassKind::kJump2;
            step.ok = true;
            return step;
          }
          StageStepOutput step = InvertPass01DbrScheduleWithChoices(in, profile, assignments);
          if (step.ok && !step.cfg.rpo_blocks.empty()) {
            step.cfg.pass = RtlPassKind::kJump2;
          } else {
            step.ok = false;
            step.conflict.failing_stage = PipelineStage::kStage1DbrSchedule;
            if (step.conflict.reason.empty()) {
              step.conflict.reason = "Pass01 (kJump2) failed";
            }
          }
          return step;
        }));
  }

  if (target_rank <= StagePassRank(RtlPassKind::kSched2)) {
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage2Jump2CrossJump,
        [profile, opt_enabled, sched1_enabled, sched2_enabled](
            const RtlControlFlowGraph& in,
            const StageAssignments& /*assignments*/) -> StageStepOutput {
          StageStepOutput step;
          BlockProvenance prov;
          RtlControlFlowGraph y = opt_enabled ? InvertPass02Jump2CrossJump(in, profile, &prov) : in;
          if (y.rpo_blocks.empty()) {
            step.ok = false;
            step.conflict.failing_stage = PipelineStage::kStage2Jump2CrossJump;
            step.conflict.is_global_conflict = true;
            step.conflict.reason = "Pass02 (kSched2) failed";
            return step;
          }
          y.pass = RtlPassKind::kSched2;
          if (sched1_enabled && sched2_enabled) {
            bool gp64 = false;
            bool fp64 = false;
            DetectMipsRegisterWidthFlags(y, &profile, &gp64, &fp64);
            auto on_alias_update = [&]() {
              if (!gp64) {
                RealignNoConflictClobbersForSched2(&y, gp64, fp64, &profile);
              }
              SynthesizePostReloadMemRegEquivNotes(&y, profile);
            };
            sched_model::CollapseSched1UnsplitConstDoubleLoads(&y, profile);
            const bool alias_ch = sched_model::AttributeSched2ErasedMemAliasFlags(&y, profile);
            if (alias_ch) {
              on_alias_update();
            }
            sched_model::AttributeSched2PureReaderWithAliasRetry(&y, profile, on_alias_update);
            CanonicalizeCfgLivenessNoteOrder(&y, profile, /*sched_note_order=*/true,
                                             /*reload_completed=*/true);
          }
          step.ok = true;
          step.cfg = std::move(y);
          step.output_block_to_input_blocks = std::move(prov);
          return step;
        }));
  }

  if (target_rank <= StagePassRank(RtlPassKind::kGreg)) {
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage3Sched2PostReload,
        [profile, sched2_enabled, verify_sched_replay](
            const RtlControlFlowGraph& in,
            const StageAssignments& /*assignments*/) -> StageStepOutput {
          StageStepOutput step;
          if (in.rpo_blocks.empty()) {
            step.ok = false;
            step.conflict.failing_stage = PipelineStage::kStage3Sched2PostReload;
            step.conflict.is_global_conflict = true;
            step.conflict.reason = "Pass03 (kGreg) received empty CFG";
            return step;
          }
          if (!sched2_enabled) {
            RtlControlFlowGraph y = InvertPass03Sched2PostReload(in, profile);
            if (y.rpo_blocks.empty()) {
              step.ok = false;
              step.conflict.failing_stage = PipelineStage::kStage3Sched2PostReload;
              step.conflict.is_global_conflict = true;
              step.conflict.reason = "Pass03 (kGreg) failed";
              return step;
            }
            y.pass = RtlPassKind::kGreg;
            step.ok = true;
            step.cfg = std::move(y);
            return step;
          }
          RtlControlFlowGraph prep = in;
          ReconstructRtlLiveness(&prep, profile,
                                 {.reload_completed = true, .update_reg_notes = false});
          RtlControlFlowGraph unsched = InvertScheduleBlock(prep, profile);
          if (unsched.rpo_blocks.empty()) {
            step.ok = false;
            step.conflict.failing_stage = PipelineStage::kStage3Sched2PostReload;
            step.conflict.is_global_conflict = true;
            step.conflict.reason = "Pass03 InvertScheduleBlock failed";
            return step;
          }
          if (verify_sched_replay) {
            const RtlControlFlowGraph replayed =
                sched_model::RunScheduleInsns(unsched, profile, sched_model::Phase::kSched2);
            absl::btree_set<size_t> blamed = CollectReplayMismatchedBlocks(replayed, in);
            if (!blamed.empty()) {
              step.ok = false;
              step.conflict.failing_stage = PipelineStage::kStage3Sched2PostReload;
              step.conflict.blamed_blocks = std::move(blamed);
              step.conflict.reason = "Pass03 (kSched2) forward replay mismatch";
              return step;
            }
          }
          RtlControlFlowGraph y = InvertThreadPrologueAndEpilogueInsns(unsched, profile);
          if (y.rpo_blocks.empty()) {
            step.ok = false;
            step.conflict.failing_stage = PipelineStage::kStage3Sched2PostReload;
            step.conflict.is_global_conflict = true;
            step.conflict.reason = "Pass03 InvertThreadPrologueAndEpilogueInsns failed";
            return step;
          }
          y.pass = RtlPassKind::kGreg;
          ReconstructRtlLiveness(&y, profile,
                                 {.reload_completed = true, .update_reg_notes = false});
          step.ok = true;
          step.cfg = std::move(y);
          return step;
        }));
  }

  if (target_rank <= StagePassRank(RtlPassKind::kLreg)) {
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
  }

  if (target_rank <= StagePassRank(RtlPassKind::kSched)) {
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
  }

  if (target_rank <= StagePassRank(RtlPassKind::kCombine)) {
    stages.push_back(MakePipelineStageAdapter(
        PipelineStage::kStage6Sched1PreAlloc,
        [profile, sched1_enabled, verify_sched_replay](
            const RtlControlFlowGraph& in,
            const StageAssignments& /*assignments*/) -> StageStepOutput {
          StageStepOutput step;
          RtlControlFlowGraph y = sched1_enabled ? InvertPass06Sched1PreAlloc(in, profile) : in;
          if (y.rpo_blocks.empty()) {
            step.ok = false;
            step.conflict.failing_stage = PipelineStage::kStage6Sched1PreAlloc;
            step.conflict.is_global_conflict = true;
            step.conflict.reason = "Pass06 (kCombine) failed";
            return step;
          }
          if (sched1_enabled && verify_sched_replay) {
            const RtlControlFlowGraph replayed =
                sched_model::RunScheduleInsns(y, profile, sched_model::Phase::kSched1);
            absl::btree_set<size_t> blamed =
                CollectReplayMismatchedBlocks(replayed, in, /*check_reg_dead_on_non_jump=*/true);
            if (!blamed.empty()) {
              step.ok = false;
              step.conflict.failing_stage = PipelineStage::kStage6Sched1PreAlloc;
              step.conflict.blamed_blocks = std::move(blamed);
              step.conflict.reason = "Pass06 (kSched1) forward replay mismatch";
              return step;
            }
          }
          y.pass = RtlPassKind::kCombine;
          step.ok = true;
          step.cfg = std::move(y);
          return step;
        }));
  }

  return PipelineSolver(std::move(stage0), std::move(stages));
}

}  // namespace rom_nom_nom::lifter
