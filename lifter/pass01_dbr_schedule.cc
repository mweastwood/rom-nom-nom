#include "lifter/pass01_dbr_schedule.h"

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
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

bool IsReturnJumpTopExpr(const RtlExpr& pat) {
  if (pat.op == RtlOp::kReturn) return true;
  if (pat.IsParallel() && !pat.children.empty() && pat.children[0].op == RtlOp::kReturn) {
    return true;
  }
  if (pat.op == RtlOp::kSequence && !pat.children.empty() &&
      pat.children[0].op == RtlOp::kJumpInsn && !pat.children[0].children.empty()) {
    return IsReturnJumpTopExpr(pat.children[0].children[0]);
  }
  return false;
}

bool RegReferencedInSlotPattern(const RtlExpr& reg, const RtlExpr& expr) {
  if (expr.op == RtlOp::kSet && expr.children.size() >= 2) {
    const RtlExpr& dst = expr.children[0];
    if (dst.op == RtlOp::kMem || dst.op == RtlOp::kSubreg || dst.op == RtlOp::kZeroExtract ||
        dst.op == RtlOp::kSignExtract || dst.op == RtlOp::kStrictLowPart) {
      if (RegReferencedInSlotPattern(reg, dst)) return true;
    }
    return RegReferencedInSlotPattern(reg, expr.children[1]);
  }
  if (expr.op == RtlOp::kClobber) return false;
  if (expr.IsHardReg() && !expr.IsArgPointerReg()) {
    return expr.RegNo() == reg.RegNo();
  }
  for (const RtlExpr& ch : expr.children) {
    if (RegReferencedInSlotPattern(reg, ch)) return true;
  }
  return false;
}

// Mirrors `reorg.c:2283-2306` (`update_reg_dead_notes`): detects a bare
// `(use (reg/i:M ret_reg))` immediately preceding a trailing `(return)`
// `SEQUENCE` whose delay slot references `ret_reg` and carries a `(REG_DEAD
// (const_int 0))` note. If `InvertFillEagerDelaySlots` deletes a
// `reorg`-synthesized compensation delay slot (e.g. `DoWhileSum`), the stolen
// `(REG_DEAD (reg/i:M ret_reg))` must be restored onto the `USE` in `.11.jump2`.
std::optional<RtlExpr> DetectStolenReturnUseRegInDbr(const RtlControlFlowGraph& dbr_cfg) {
  if (dbr_cfg.rpo_blocks.empty()) return std::nullopt;
  const auto& last_insns = dbr_cfg.rpo_blocks.back().instructions;
  if (last_insns.size() < 2) return std::nullopt;
  auto seq_pn = ParsePatternAndNotes(last_insns.back());
  if (!seq_pn.ok() || seq_pn->pattern.op != RtlOp::kSequence ||
      !IsReturnJumpTopExpr(seq_pn->pattern) || seq_pn->pattern.children.size() < 2) {
    return std::nullopt;
  }
  auto use_pn = ParsePatternAndNotes(last_insns[last_insns.size() - 2]);
  if (!use_pn.ok() || use_pn->pattern.op != RtlOp::kUse || use_pn->pattern.children.size() != 1 ||
      !use_pn->pattern.children[0].IsHardReg() || !use_pn->pattern.children[0].flags.integrated ||
      !use_pn->reg_notes.empty()) {
    return std::nullopt;
  }
  const RtlExpr& ret_reg = use_pn->pattern.children[0];
  auto slot_pn = RtlPatternAndNotes::FromSequenceSubInsn(seq_pn->pattern.children[1]);
  if (!slot_pn.ok()) return std::nullopt;
  bool has_const_zero_dead = false;
  for (const RtlRegNote& n : slot_pn->reg_notes) {
    if (n.kind == RtlMachineMode::kRegDead && n.datum.op == RtlOp::kConstInt &&
        n.datum.int_val == 0) {
      has_const_zero_dead = true;
      break;
    }
  }
  if (!has_const_zero_dead) return std::nullopt;
  return RegReferencedInSlotPattern(ret_reg, slot_pn->pattern) ? std::optional<RtlExpr>(ret_reg)
                                                               : std::nullopt;
}

void RestoreStolenReturnUseDeadNote(RtlControlFlowGraph* cfg, const RtlExpr& ret_reg) {
  if (cfg == nullptr || cfg->rpo_blocks.empty()) return;
  for (RtlBasicBlock& blk : cfg->rpo_blocks) {
    bool changed = false;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto pn = ParsePatternAndNotes(blk.instructions[i]);
      if (!pn.ok() || pn->pattern.op != RtlOp::kUse || pn->pattern.children.size() != 1 ||
          !(pn->pattern.children[0] == ret_reg) || !pn->reg_notes.empty()) {
        continue;
      }
      // Only restore if no later non-note instruction in the same block references `ret_reg`.
      bool later_uses_ret = false;
      for (size_t j = i + 1; j < blk.instructions.size(); ++j) {
        auto jpn = ParsePatternAndNotes(blk.instructions[j]);
        if (!jpn.ok() || jpn->pattern.op == RtlOp::kNote || IsReturnJumpTopExpr(jpn->pattern)) {
          continue;
        }
        jpn->pattern.Visit([&](const RtlExpr& n) {
          if (n.IsHardReg() && !n.IsArgPointerReg() && n.RegNo() == ret_reg.RegNo()) {
            later_uses_ret = true;
          }
        });
      }
      if (later_uses_ret) continue;
      pn->reg_notes.push_back(RtlRegNote{
          .kind = RtlMachineMode::kRegDead,
          .list_op = RtlOp::kExprList,
          .datum = ret_reg,
      });
      blk.instructions[i] = FormatGccPrintRtlPatternAndNotes(
          pn->pattern, pn->reg_notes, pn->bracketed_notes, /*call_fusage=*/{});
      if (blk.rtl_insns.size() == blk.instructions.size()) {
        blk.rtl_insns[i].canonical_pattern = blk.instructions[i];
      } else {
        changed = true;
      }
    }
    if (changed) blk.SyncRtlInsnsFromInstructions();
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
  const bool opt_enabled = ParsedCompilerFlags::Parse([&]() {
                             std::vector<std::string> eff;
                             eff.reserve(profile.c_flags.size() + 1);
                             eff.push_back("-O" + std::to_string(profile.optimize_level));
                             eff.insert(eff.end(), profile.c_flags.begin(), profile.c_flags.end());
                             return eff;
                           }())
                               .RunsOptimizerPasses();
  const std::optional<RtlExpr> stolen_ret_use =
      opt_enabled ? DetectStolenReturnUseRegInDbr(dbr_cfg_x) : std::nullopt;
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
  if (stolen_ret_use.has_value()) {
    RestoreStolenReturnUseDeadNote(&cfg, *stolen_ret_use);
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
