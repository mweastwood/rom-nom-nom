#include "lifter/pass01_dbr_schedule.h"

#include <cstdint>
#include <utility>
#include <vector>

#include "core/rtl_cfg.h"
#include "lifter/invert_fill_eager_delay_slots.h"
#include "lifter/invert_fill_simple_delay_slots.h"
#include "lifter/invert_make_return_insns.h"
#include "lifter/invert_relax_delay_slots.h"
#include "lifter/pipeline_search.h"
#include "lifter/rtl_cfg_utils.h"

namespace rom_nom_nom::lifter {
namespace {

uint64_t MakeStage1ChoicePrefix(int pass, uint64_t subpass_tag) {
  return (static_cast<uint64_t>(pass) << 48) | (subpass_tag << 40);
}

void RemapChoiceScopesForward(std::vector<ChoicePoint>* choices, const BlockProvenance& prov) {
  for (ChoicePoint& cp : *choices) {
    if (!cp.scope.block_indices.empty()) {
      cp.scope.block_indices = MapBlocksForward(cp.scope.block_indices, prov);
    }
  }
}

StageStepOutput MakeStage1Failure(const char* reason) {
  StageStepOutput step;
  step.ok = false;
  step.conflict.failing_stage = PipelineStage::kStage1DbrSchedule;
  step.conflict.is_global_conflict = true;
  step.conflict.reason = reason;
  return step;
}

}  // namespace

// Stage 1 (`reorg.c:dbr_schedule`, `reorg.c:1090, 4326-4355`) right-inverse
// stitcher inverting `make_return_insns` once (`reorg.c:4350-4355`) followed by
// up to `MAX_REORG_PASSES` (`reorg.c:1090`, 2) reverse passes of:
//   1. `InvertRelaxDelaySlots` (`reorg.c:4333`)
//   2. `InvertFillEagerDelaySlots` (`reorg.c:4332`)
//   3. `InvertFillSimpleDelaySlots` (`reorg.c:4330-4331`)
StageStepOutput InvertPass01DbrScheduleWithChoices(const RtlControlFlowGraph& dbr_cfg_x,
                                                   const CompilationProfile& profile,
                                                   const StageAssignments& assignments) {
  BlockProvenance prov;
  RtlControlFlowGraph cfg = InvertMakeReturnInsns(dbr_cfg_x, profile, &prov);
  if (cfg.rpo_blocks.empty()) {
    return MakeStage1Failure("Pass01 InvertMakeReturnInsns failed");
  }
  if (dbr_cfg_x.pass == RtlPassKind::kJump2 && cfg.CompareAgainst(dbr_cfg_x).MatchesExactly()) {
    cfg.pass = RtlPassKind::kJump2;
  }
  std::vector<ChoicePoint> choices;
  constexpr int kMaxReorgPasses = 2;  // `reorg.c:1090` (`MAX_REORG_PASSES`).
  for (int pass = 0; pass < kMaxReorgPasses; ++pass) {
    const RtlControlFlowGraph prev = cfg;
    BlockProvenance relax_prov;
    cfg = InvertRelaxDelaySlots(cfg, profile, &relax_prov);
    if (cfg.rpo_blocks.empty()) {
      return MakeStage1Failure("Pass01 InvertRelaxDelaySlots failed");
    }
    // On pass 2, `prev` is already an unpacked `.11.jump2` CFG with zero
    // `SEQUENCE` wrappers left from pass 1. Stop early when
    // `InvertRelaxDelaySlots` finds no second-pass relaxation to unwind so
    // already-unpacked `.11.jump2` blocks are preserved verbatim.
    if (pass > 0 && cfg.CompareAgainst(prev).MatchesExactly()) {
      cfg = prev;
      break;
    }
    prov = ComposeBlockProvenance(prov, relax_prov);
    RemapChoiceScopesForward(&choices, relax_prov);

    BlockProvenance eager_prov;
    std::vector<ChoicePoint> eager_choices;
    cfg = InvertFillEagerDelaySlotsWithChoices(
        cfg, profile, assignments, MakeStage1ChoicePrefix(pass, 1), &eager_choices, &eager_prov);
    if (cfg.rpo_blocks.empty()) {
      return MakeStage1Failure("Pass01 InvertFillEagerDelaySlots failed");
    }
    prov = ComposeBlockProvenance(prov, eager_prov);
    RemapChoiceScopesForward(&choices, eager_prov);
    choices.insert(choices.end(), std::make_move_iterator(eager_choices.begin()),
                   std::make_move_iterator(eager_choices.end()));

    // `reorg.c:1090, 1710-1765, 3633-3742, 4332`: if pass 2's
    // `steal_delay_list_from_fallthrough` uncovered an `INSN_FROM_TARGET_P`
    // unconditional-jump `SEQUENCE` that pass 1's `fill_eager_delay_slots` had
    // stolen from its target, unwind that pass-1 eager steal before
    // `InvertFillSimpleDelaySlots` unpacks non-eager `SEQUENCE`s.
    if (pass == 0 && HasSimpleUncondTargetStealSequence(cfg)) {
      BlockProvenance eager2_prov;
      std::vector<ChoicePoint> eager2_choices;
      cfg = InvertFillEagerDelaySlotsWithChoices(cfg, profile, assignments,
                                                 MakeStage1ChoicePrefix(pass, 2), &eager2_choices,
                                                 &eager2_prov);
      if (cfg.rpo_blocks.empty()) {
        return MakeStage1Failure("Pass01 InvertFillEagerDelaySlots (pass 2 unwind) failed");
      }
      prov = ComposeBlockProvenance(prov, eager2_prov);
      RemapChoiceScopesForward(&choices, eager2_prov);
      choices.insert(choices.end(), std::make_move_iterator(eager2_choices.begin()),
                     std::make_move_iterator(eager2_choices.end()));
    }

    BlockProvenance simple_prov;
    std::vector<ChoicePoint> simple_choices;
    cfg = InvertFillSimpleDelaySlotsWithChoices(
        cfg, profile, assignments, MakeStage1ChoicePrefix(pass, 3), &simple_choices, &simple_prov);
    if (cfg.rpo_blocks.empty()) {
      return MakeStage1Failure("Pass01 InvertFillSimpleDelaySlots failed");
    }
    prov = ComposeBlockProvenance(prov, simple_prov);
    RemapChoiceScopesForward(&choices, simple_prov);
    choices.insert(choices.end(), std::make_move_iterator(simple_choices.begin()),
                   std::make_move_iterator(simple_choices.end()));

    if (cfg.CompareAgainst(prev).MatchesExactly()) {
      break;
    }
  }
  StageStepOutput step;
  step.ok = true;
  step.cfg = std::move(cfg);
  step.choice_points = std::move(choices);
  step.output_block_to_input_blocks = std::move(prov);
  return step;
}

RtlControlFlowGraph InvertPass01DbrSchedule(const RtlControlFlowGraph& dbr_cfg_x,
                                            const CompilationProfile& profile) {
  StageStepOutput step = InvertPass01DbrScheduleWithChoices(dbr_cfg_x, profile, /*assignments=*/{});
  return step.ok ? std::move(step.cfg) : RtlControlFlowGraph{};
}

RtlControlFlowGraph InvertPass01DbrSchedule(const RtlControlFlowGraph& dbr_cfg_x) {
  return InvertPass01DbrSchedule(dbr_cfg_x, CompilationProfile{.optimize_level = 2});
}

}  // namespace rom_nom_nom::lifter
