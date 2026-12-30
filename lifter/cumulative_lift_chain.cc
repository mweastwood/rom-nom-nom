#include "lifter/cumulative_lift_chain.h"

#include <string>
#include <utility>

#include "core/rtl_cfg.h"
#include "lifter/pipeline_search.h"
#include "lifter/stages_0_6_pipeline.h"

namespace rom_nom_nom::lifter {
namespace {

int PipelineRank(RtlPassKind pass) {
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

RtlPassKind OutputPassForStage(PipelineStage stage) {
  switch (stage) {
    case PipelineStage::kStage0FinalAndGas:
      return RtlPassKind::kDbr;
    case PipelineStage::kStage1DbrSchedule:
      return RtlPassKind::kJump2;
    case PipelineStage::kStage2Jump2CrossJump:
      return RtlPassKind::kSched2;
    case PipelineStage::kStage3Sched2PostReload:
      return RtlPassKind::kGreg;
    case PipelineStage::kStage4GregReload:
      return RtlPassKind::kLreg;
    case PipelineStage::kStage5LregLocalAlloc:
      return RtlPassKind::kSched;
    case PipelineStage::kStage6Sched1PreAlloc:
      return RtlPassKind::kCombine;
    case PipelineStage::kStage7Combine:
      return RtlPassKind::kFlow;
    case PipelineStage::kStage8Flow:
      return RtlPassKind::kCse2;
    default:
      return RtlPassKind::kCse2;
  }
}

std::string FailureLabelForStage(PipelineStage stage) {
  switch (stage) {
    case PipelineStage::kStage0FinalAndGas:
      return "Pass00 (kDbr)";
    case PipelineStage::kStage1DbrSchedule:
      return "Pass01 (kJump2)";
    case PipelineStage::kStage2Jump2CrossJump:
      return "Pass02 (kSched2)";
    case PipelineStage::kStage3Sched2PostReload:
      return "Pass03 (kGreg)";
    case PipelineStage::kStage4GregReload:
      return "Pass04 (kLreg)";
    case PipelineStage::kStage5LregLocalAlloc:
      return "Pass05 (kSched)";
    case PipelineStage::kStage6Sched1PreAlloc:
      return "Pass06 (kCombine)";
    case PipelineStage::kStage7Combine:
      return "Pass07 (kFlow)";
    case PipelineStage::kStage8Flow:
      return "Pass08 (kCse2)";
    default:
      return std::string(PipelineStageName(stage));
  }
}

}  // namespace

CompilationProfile BuildEffectiveStage0Profile(const Stage0FunctionInput& input_x) {
  CompilationProfile effective_profile = input_x.profile;
  if (input_x.base_vram != 0 && input_x.relocations.empty()) {
    for (const auto& [vram, sym] : input_x.vram_to_symbol) {
      if (sym.empty()) {
        continue;
      }
      const auto sz_it = input_x.vram_to_symbol_size.find(vram);
      if (sz_it != input_x.vram_to_symbol_size.end() && sz_it->second > 0) {
        effective_profile.gp_symbol_sizes.try_emplace(sym, sz_it->second);
      }
    }
  }
  return effective_profile;
}

CumulativeLiftChain LiftCumulativeChain(const Stage0FunctionInput& input_x, RtlPassKind target_pass,
                                        const PipelineSearchOptions& search_options) {
  CumulativeLiftChain chain;
  chain.effective_profile = BuildEffectiveStage0Profile(input_x);

  if (input_x.machine_words.empty()) {
    chain.failure_stage = "Pass00 (kDbr)";
    return chain;
  }

  // Reclaim thread-local stage memo memory between distinct functions while
  // preserving intra-function memo reuse across back-to-back relocatable `.o`
  // and linked-ROM lifts of the same function (whose `effective_profile`
  // differs only in `gp_symbol_sizes`, ignored by Stages 1..8 memo keys).
  thread_local size_t last_word_count = 0;
  thread_local int last_opt_level = -1;
  thread_local std::vector<std::string> last_c_flags;
  thread_local int same_key_calls = 0;
  if (input_x.machine_words.size() != last_word_count ||
      input_x.profile.optimize_level != last_opt_level || input_x.profile.c_flags != last_c_flags ||
      same_key_calls >= 2) {
    ClearStages0To6MemoCaches();
    last_word_count = input_x.machine_words.size();
    last_opt_level = input_x.profile.optimize_level;
    last_c_flags = input_x.profile.c_flags;
    same_key_calls = 1;
  } else {
    ++same_key_calls;
  }

  const int target_rank = PipelineRank(target_pass);
  const RtlPassKind solver_target =
      (target_rank < PipelineRank(RtlPassKind::kCse2)) ? RtlPassKind::kCse2 : target_pass;

  const PipelineSolver solver =
      MakeStages0To6PipelineSolver(chain.effective_profile, solver_target);
  PipelineSearchResult solved = solver.SolveFromStage0(input_x, search_options);
  chain.search_stats = solved.stats;
  if (!solved.ok && (solved.last_conflict.failing_stage != PipelineStage::kStage0FinalAndGas ||
                     solved.stats.budget_exhausted)) {
    // On search budget exhaustion or unresolvable replay conflict (not a hard
    // Stage 0 failure), fall back to a single-pass fast path with replay
    // rejection and backtracking disabled so callers still receive populated
    // stage CFGs without repeating the search budget.
    const PipelineSolver fallback_solver =
        MakeStages0To6PipelineSolver(chain.effective_profile, solver_target,
                                     {.verify_sched_replay = false,
                                      .verify_sched2_replay = false,
                                      .verify_alloc_replay = false,
                                      .verify_combine_replay = false,
                                      .verify_flow_replay = false});
    const PipelineSearchOptions no_backtrack_opts{
        .max_backtracks = 0,
        .enable_discrepancy_first_probe = false,
    };
    PipelineSearchResult fallback = fallback_solver.SolveFromStage0(input_x, no_backtrack_opts);
    if (fallback.ok) {
      solved = std::move(fallback);
    }
  }

  if (!solved.ok) {
    chain.failure_stage = FailureLabelForStage(solved.last_conflict.failing_stage);
    return chain;
  }

  for (auto& [stage, cfg] : solved.stage_cfgs) {
    const RtlPassKind pass = OutputPassForStage(stage);
    chain.stages[pass] = std::move(cfg);
    chain.deepest_pass = pass;
  }

  // Future stages 9..13 (`kLoop`, `kCse`, `kJump`, `kRtl`)
  // extend directly via `MakeStages0To6PipelineSolver` as each pass comes online.
  if (target_rank < PipelineRank(RtlPassKind::kCse2)) {
    chain.failure_stage = "Unsupported target_pass deeper than kCse2";
  }
  return chain;
}

}  // namespace rom_nom_nom::lifter
