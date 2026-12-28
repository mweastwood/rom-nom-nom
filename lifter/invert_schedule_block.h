#ifndef ROM_NOM_NOM_LIFTER_INVERT_SCHEDULE_BLOCK_H_
#define ROM_NOM_NOM_LIFTER_INVERT_SCHEDULE_BLOCK_H_

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "absl/container/btree_set.h"
#include "core/rtl_cfg.h"
#include "lifter/pipeline_search.h"

namespace rom_nom_nom::lifter {

// Inverts `sched.c:schedule_block` (and `sched.c:schedule_insns`) for both
// post-reload instruction scheduling (Stage 3, `RtlPassKind::kSched2` ->
// `RtlPassKind::kGreg`) and pre-allocation instruction scheduling (Stage 6,
// `RtlPassKind::kSched` -> `RtlPassKind::kCombine`).
//
// Within each basic block, identifies high-latency producers (such as memory
// loads) that `schedule_block` hoisted ahead of independent single-cycle ALU or
// frame-setup instructions to fill latency slots before a shared consumer, and
// restores them to their pre-schedule positions while preserving `REG_NOTES`
// (`REG_DEAD`, `REG_UNUSED`, `REG_EQUAL`, `REG_EQUIV`).
//
// Returns an empty `RtlControlFlowGraph` if `scheduled_cfg` is empty or
// structurally invalid.
RtlControlFlowGraph InvertScheduleBlock(const RtlControlFlowGraph& scheduled_cfg);
RtlControlFlowGraph InvertScheduleBlock(const RtlControlFlowGraph& scheduled_cfg,
                                        const CompilationProfile& profile);

// Choice-aware Stage 3 entry point used by `EvaluateStages0To6Stage3Step`.
// Emits bounded, priority-encoded per-block `ChoicePoint`s for pure `kSched2`
// preimage alternatives, early-return noop-move alignment, and `COND_EXPR`
// diamond noop restoration/alignment.
RtlControlFlowGraph InvertScheduleBlockWithChoices(const RtlControlFlowGraph& scheduled_cfg,
                                                   const CompilationProfile& profile,
                                                   const StageAssignments& assignments,
                                                   std::vector<ChoicePoint>* out_choices,
                                                   const StageGuidance& guidance = {});

// Inverts `function.c:thread_prologue_and_epilogue_insns` /
// `mips.c:mips_expand_prologue` in post-reload Stage 3 (`RtlPassKind::kSched2`):
// recovers `< 4`-byte by-value struct shift specs (`prologue_args`), variadic
// GP argument home stores (`is_variadic`, `prologue_args`), stack frame size
// (including `> 32KB` `$12`/`$13` large-frame sequences), saved GPR/FPR sets,
// leaf status, and hard-frame-pointer usage into `sideband`, and strips all
// prologue instructions from the entry basic block.
RtlControlFlowGraph InvertThreadPrologueAndEpilogueInsns(const RtlControlFlowGraph& scheduled_cfg);
RtlControlFlowGraph InvertThreadPrologueAndEpilogueInsns(const RtlControlFlowGraph& scheduled_cfg,
                                                         const CompilationProfile& profile);

// Choice-aware Stage 3 prologue/epilogue inversion entry point. Emits bounded,
// priority-encoded per-block `ChoicePoint`s for disjoint `no_conflict`
// `REG_RETVAL` restoration and synthetic `REG_RETVAL` alignment.
RtlControlFlowGraph InvertThreadPrologueAndEpilogueInsnsWithChoices(
    const RtlControlFlowGraph& scheduled_cfg, const CompilationProfile& profile,
    const StageAssignments& assignments, std::vector<ChoicePoint>* out_choices);

// Virtual provenance token prefix used by Stage 3 to carry synthetic
// `(set (reg:DI dh) (reg:DI dh)) (REG_RETVAL)` self-moves through pass-agnostic
// `StageGuidance::preferred_input_insn_order` back-propagation.
inline constexpr size_t kStage3SynthRetvalTokenBase = size_t{1} << 30;

inline size_t MakeStage3SynthRetvalToken(int dh, size_t occurrence) {
  return kStage3SynthRetvalTokenBase | ((static_cast<size_t>(dh) & 0xFFu) << 12) |
         (occurrence & 0xFFFu);
}

inline bool IsStage3SynthRetvalToken(size_t token) {
  return token >= kStage3SynthRetvalTokenBase;
}

// Aligns synthetic `(set (reg:DI dh) (reg:DI dh)) (REG_RETVAL)` self-moves in
// `out` to the exact legal positions requested by `guidance` when no explicit
// non-zero `stage3_retval_align` choice overrides block `b`.
void ApplyGuidedStage3SynthRetvalAlignment(
    RtlControlFlowGraph* out, const std::vector<std::vector<std::optional<size_t>>>& out_to_in_prov,
    const CompilationProfile& profile, const StageAssignments& assignments,
    const StageGuidance& guidance);

// Restores non-block-end post-reload noop self-moves `(set r r)` (and shared /
// early-return register moves) deleted by `sched2` (`sched.c:4803-4821` when
// `reload_completed != 0` and `insn != basic_block_end[b]`).
void RestoreSched2DeletedNoopMoves(RtlControlFlowGraph* cfg, const CompilationProfile& profile);

// Restores post-reload noop self-moves `(set r r)` deleted by `sched2` prior to
// `schedule_block` (`sched.c:4803-4821`), including multi-cycle entry blocks,
// non-entry pre-call argument self-moves, post-call return-value self-moves,
// and `emit_no_conflict_block` (`optabs.c:2485-2526`) extend `REG_RETVAL` moves.
void RestoreSched2PreScheduleDeletedNoopMoves(RtlControlFlowGraph* cfg,
                                              const CompilationProfile& profile);

// Maps each output instruction in `out_cfg` back to its originating input
// instruction index in `in_cfg` (or synthetic `REG_RETVAL` provenance token),
// used for pass-agnostic `StageGuidance` back-propagation across Stage 3.
std::vector<std::vector<std::optional<size_t>>> BuildStage3OutputInsnProvenance(
    const RtlControlFlowGraph& in_cfg, const RtlControlFlowGraph& out_cfg);

// Extracts per-block partial-order `(u, v)` constraints on `out_cfg` that
// Stage 3 (`sched2`) cannot invert relative to `sched2_cfg_x`.
std::vector<std::vector<std::pair<size_t, size_t>>> BuildStage3OutputMustPrecede(
    const RtlControlFlowGraph& sched2_cfg_x, const RtlControlFlowGraph& out_cfg,
    const std::vector<std::vector<std::optional<size_t>>>& prov, const CompilationProfile& profile);

// Returns a copy of `cfg` with any remaining `sched2`-interleaved block-0
// prologue saves hoisted into `mips_expand_prologue`'s canonical order so
// forward `kSched2` replay verification catches un-hoistable prologue errors.
RtlControlFlowGraph CanonicalizeBlock0PrologueForSched2Replay(const RtlControlFlowGraph& cfg,
                                                              const CompilationProfile& profile);

// Clears thread-local Stage 3 per-block and whole-CFG memo caches (for
// deterministic cold-vs-warm semantic-equivalence testing).
void ClearStage3PerBlockMemoCaches();

}  // namespace rom_nom_nom::lifter

#endif  // ROM_NOM_NOM_LIFTER_INVERT_SCHEDULE_BLOCK_H_
