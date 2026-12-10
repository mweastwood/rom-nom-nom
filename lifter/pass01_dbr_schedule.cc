#include "lifter/pass01_dbr_schedule.h"

#include "core/rtl_cfg.h"
#include "lifter/invert_fill_eager_delay_slots.h"
#include "lifter/invert_fill_simple_delay_slots.h"
#include "lifter/invert_make_return_insns.h"
#include "lifter/invert_relax_delay_slots.h"

namespace rom_nom_nom::lifter {

// Stage 1 (`reorg.c:dbr_schedule`, `reorg.c:1090, 4326-4355`) right-inverse
// stitcher inverting `make_return_insns` once (`reorg.c:4350-4355`) followed by
// up to `MAX_REORG_PASSES` (`reorg.c:1090`, 2) reverse passes of:
//   1. `InvertRelaxDelaySlots` (`reorg.c:4333`)
//   2. `InvertFillEagerDelaySlots` (`reorg.c:4332`)
//   3. `InvertFillSimpleDelaySlots` (`reorg.c:4330-4331`)
RtlControlFlowGraph InvertPass01DbrSchedule(const RtlControlFlowGraph& dbr_cfg_x,
                                            const CompilationProfile& profile) {
  RtlControlFlowGraph cfg = InvertMakeReturnInsns(dbr_cfg_x, profile);
  if (cfg.rpo_blocks.empty()) {
    return {};
  }
  if (dbr_cfg_x.pass == RtlPassKind::kJump2 && cfg.CompareAgainst(dbr_cfg_x).MatchesExactly()) {
    cfg.pass = RtlPassKind::kJump2;
  }
  constexpr int kMaxReorgPasses = 2;  // `reorg.c:1090` (`MAX_REORG_PASSES`).
  for (int pass = 0; pass < kMaxReorgPasses; ++pass) {
    const RtlControlFlowGraph prev = cfg;
    cfg = InvertRelaxDelaySlots(cfg, profile);
    if (cfg.rpo_blocks.empty()) {
      return {};
    }
    // On pass 2, `prev` is already an unpacked `.11.jump2` CFG with zero
    // `SEQUENCE` wrappers left from pass 1. Stop early when
    // `InvertRelaxDelaySlots` finds no second-pass relaxation to unwind so
    // already-unpacked `.11.jump2` blocks are preserved verbatim.
    if (pass > 0 && cfg.CompareAgainst(prev).MatchesExactly()) {
      cfg = prev;
      break;
    }
    cfg = InvertFillEagerDelaySlots(cfg, profile);
    if (cfg.rpo_blocks.empty()) {
      return {};
    }
    // `reorg.c:1090, 1710-1765, 3633-3742, 4332`: if pass 2's
    // `steal_delay_list_from_fallthrough` uncovered an `INSN_FROM_TARGET_P`
    // unconditional-jump `SEQUENCE` that pass 1's `fill_eager_delay_slots` had
    // stolen from its target, unwind that pass-1 eager steal before
    // `InvertFillSimpleDelaySlots` unpacks non-eager `SEQUENCE`s.
    if (pass == 0 && HasSimpleUncondTargetStealSequence(cfg)) {
      cfg = InvertFillEagerDelaySlots(cfg, profile);
      if (cfg.rpo_blocks.empty()) {
        return {};
      }
    }
    cfg = InvertFillSimpleDelaySlots(cfg, profile);
    if (cfg.rpo_blocks.empty()) {
      return {};
    }
    if (cfg.CompareAgainst(prev).MatchesExactly()) {
      break;
    }
  }
  return cfg;
}

RtlControlFlowGraph InvertPass01DbrSchedule(const RtlControlFlowGraph& dbr_cfg_x) {
  return InvertPass01DbrSchedule(dbr_cfg_x, CompilationProfile{.optimize_level = 2});
}

}  // namespace rom_nom_nom::lifter
