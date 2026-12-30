#ifndef ROM_NOM_NOM_LIFTER_REORG_MODEL_H_
#define ROM_NOM_NOM_LIFTER_REORG_MODEL_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/types/span.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/rtl_cfg_utils.h"

namespace rom_nom_nom::lifter {

// MIPS delay-slot bearing instruction categories (`config/mips/mips.md:125-138`).
enum class MipsDelaySlotKind {
  // Conditional branch (`define_delay (eq_attr "type" "branch")`, `mips.md:125-128`).
  kBranch,
  // Unconditional jump or return (`define_delay (eq_attr "type" "jump")`, `mips.md:130-133`).
  kJump,
  // Function call (`define_delay (and (eq_attr "type" "call") (eq_attr "abicalls" "no"))`,
  // `mips.md:135-138`).
  kCall,
};

// Delay-slot annulling mode (`reorg.c:140-143, 1524-1566`, `config/mips/mips.md:125-138`).
enum class MipsDelaySlotAnnulMode {
  // Non-annulled delay slot (`eligible_for_delay`, slot 0 predicate).
  kNormal,
  // Annul when branch taken (`eligible_for_annul_true`, slot 1 predicate: always `(nil)` on MIPS).
  kAnnulTrue,
  // Annul when branch not taken (`eligible_for_annul_false`, slot 2 predicate:
  // `branch_likely == "yes"` on MIPS2+ branches only).
  kAnnulFalse,
};

// Target and slot-context configuration for `IsEligibleForMipsDelaySlot`.
struct MipsDelaySlotOptions {
  bool gp64 = false;
  bool fp64 = false;
  // MIPS ISA level (`-mips1` => 1, `-mips2` => 2; controls `branch_likely` at
  // `config/mips/mips.md:102-106`).
  int mips_isa = 1;
  // True under `-mabicalls` (`config/mips/mips.md:114-115, 135`).
  bool abicalls = false;
  MipsDelaySlotKind kind = MipsDelaySlotKind::kBranch;
  MipsDelaySlotAnnulMode annul_mode = MipsDelaySlotAnnulMode::kNormal;
};

// Mirrors `toplev.c:3165-3167` (`if (optimize > 0 && flag_delayed_branch)`):
// returns true iff GCC 2.7.2 executes `reorg.c:dbr_schedule` under `profile`.
bool RunsDbrSchedule(const CompilationProfile& profile);

// Builds `MipsDelaySlotOptions` from `profile` (`config/mips/mips.md:102-138`:
// `mips_isa`, `abicalls`, and optional 64-bit widths).
MipsDelaySlotOptions MakeMipsDelaySlotOptions(
    const CompilationProfile& profile, MipsDelaySlotKind kind = MipsDelaySlotKind::kBranch,
    MipsDelaySlotAnnulMode annul_mode = MipsDelaySlotAnnulMode::kNormal, bool gp64 = false,
    bool fp64 = false);

// Computes the canonical RPO label token (`L<k>`) for block `target_b` in `cfg`
// (counting blocks `0..target_b-1` with `has_label == true`).
std::string CanonicalLabelTokenForBlock(const RtlControlFlowGraph& cfg, size_t target_b);

// Models GCC 2.7.2 MIPS `define_delay` eligibility (`config/mips/mips.md:79-82,
// 102-106, 125-138`, `dslot == "no" && length == 1`, plus `branch_likely` /
// `abicalls` slot-kind predicates).
bool IsEligibleForMipsDelaySlot(const RtlExpr& pat, const MipsDelaySlotOptions& options = {});

// Models GCC 2.7.2 `reorg.c:1336-1429` (`mostly_true_jump`) + `reorg.c:1437-1474`
// (`get_branch_condition`) condition and branch-direction heuristic:
// returns `1` for likely-taken branches (`CONST_INT`, `NE`, `GE/GT` vs `0`, or
// backward branches `target_b <= block_b`) and `0` for unlikely-taken branches
// (`EQ`, `LE/LT` vs `0`, or forward branches).
int MostlyTrueJumpScore(const RtlExpr& jump_pat, size_t block_b, size_t target_b);

// Full CFG-aware model of GCC 2.7.2 `reorg.c:1287-1429` (`rare_destination` +
// `mostly_true_jump`), additionally scoring `NOTE_INSN_LOOP_BEG` (`2`),
// `NOTE_INSN_LOOP_VTOP` (`1`), and `rare_fallthrough - rare_dest` (`-1..2`)
// before falling back to `MostlyTrueJumpScore(jump_pat, block_b, target_b)`.
int MostlyTrueJumpScore(const RtlControlFlowGraph& cfg, size_t block_b, const RtlExpr& jump_pat,
                        size_t target_b);

// Mirrors GCC 2.7.2 `rtlanal.c:121-156` (`rtx_addr_can_trap_p`): returns false
// for static symbols, labels, stack/frame/arg pointer addresses (plus constant
// offset or `lo_sum`), and true for general addresses that may trap.
bool RtxAddrCanTrapForReorg(const RtlExpr& addr);

// Mirrors GCC 2.7.2 `rtlanal.c:1563-1634` (`may_trap_p`) used by
// `reorg.c:3376-3377` (`fill_slots_from_thread`): returns true if evaluating
// `pat` may trap (trapping `MEM`, `UNSPEC_VOLATILE`, integer division/mod by
// non-constant or zero, or floating-point arithmetic).
bool PatternMayTrapForReorg(const RtlExpr& pat);

// Returns true if `pat_notes` carries a `reorg.c:918-920` (`emit_delay_sequence`)
// placeholder `(expr_list:REG_DEAD (const_int 0) ...)` note.
bool HasRegDeadConstZeroNote(const RtlPatternAndNotes& pat_notes);

// Mirrors `reorg.c:790-795` (`find_end_label`): returns true if `blk` contains
// at least one `(use ...)` / `(clobber ...)` insn and no other non-note insns
// (when `skip_notes` is false, notes are also rejected).
bool BlockHasOnlyUseOrClobberInsns(const RtlBasicBlock& blk, bool skip_notes = true);

// Mirrors `reorg.c:790-795`: returns true if the first non-note instruction in
// `blk` is `(use ...)` or `(clobber ...)`.
bool BlockStartsWithUseOrClobberInsn(const RtlBasicBlock& blk);

// Mirrors `reorg.c:676-706` (`stop_search_p`): returns true if `pat` stops
// delay-slot forward/backward scans (jump/return, `BARRIER`, `SEQUENCE`, or
// `ASM_INPUT` / `ASM_OPERANDS`).
bool IsReorgStopSearchPattern(const RtlExpr& pat);

// Mirrors `reorg.c:790-795, 3594-3617, 3775-3780, 3940-3974`: returns
// `bridge_b = pred_b + 1` when `pred_b` falls through to a labeled
// `(use ...)`/`(clobber ...)`-only bridge block `bridge_b` falling through to
// `bridge_b + 1`, and conditional `SEQUENCE` jumpers targeting `bridge_b` and
// `bridge_b + 1` share an identical `INSN_FROM_TARGET_P` (`insn/s`) stolen slot
// (proving `relax_delay_slots` unwrapped/deleted `pred_b`'s explicit jump to
// `bridge_b`).
std::optional<size_t> FindSharedUseBridgeTarget(const RtlControlFlowGraph& cfg,
                                                absl::Span<const std::vector<size_t>> preds,
                                                size_t pred_b);

// Mirrors `reorg.c:712-732` (`resource_conflicts_p`): conservatively checks
// register RAW/WAR/WAW, memory read/write/volatile, and call-clobber conflicts.
bool PatternsConflictForReorg(const RtlExpr& a, const RtlExpr& b);

// Mirrors `reorg.c:2905-2906`: checks backward delay-slot conflict between
// `trial` and delay-slot `bearer` with `include_delayed_effects = 0` on
// `bearer` (for `CALL_INSN`, only call target addr, operand 1, explicit
// `CLOBBER`s, volatiles, and nested calls conflict).
bool PatternsConflictWithDelayBearer(const RtlExpr& trial, const RtlExpr& bearer);

// Mirrors `reorg.c:2901-2955` (`fill_simple_delay_slots` backward scan):
// returns true if `blk` contains an eligible delay-slot instruction before
// index `bearer_idx` with no register, memory, or call-clobber conflict
// against `delay_bearer_pat` or intervening instructions.
bool HasBackwardSimpleDelaySlotCandidateBefore(const RtlBasicBlock& blk, size_t bearer_idx,
                                               const RtlExpr& delay_bearer_pat,
                                               const MipsDelaySlotOptions& options);

// Mirrors `reorg.c:2901-2955` (`fill_simple_delay_slots` backward scan):
// returns true if `blk` contains an eligible delay-slot instruction before its
// trailing `delay_bearer_pat` with no register, memory, or call-clobber
// conflict against `delay_bearer_pat` or intervening instructions.
bool HasBackwardSimpleDelaySlotCandidate(const RtlBasicBlock& blk, const RtlExpr& delay_bearer_pat,
                                         const MipsDelaySlotOptions& options);

// Mirrors `reorg.c:2901-2955` (`fill_simple_delay_slots`) backward-scan
// uniqueness: verifies that placing `slot_pn` at `cand_blk_pos` in
// `without_slot` (where the delay bearer sits at `orig_head_blk`) ensures
// `fill_simple_delay_slots` skips all intervening insns
// `[cand_blk_pos .. orig_head_blk - 1]` and selects `slot_pn` without altering
// `update_reg_dead_notes` (`reorg.c:2283-2306`) unless
// `allow_update_reg_dead_notes` is true.
bool CanBackwardSimpleDelayScanPickSlotAt(absl::Span<const std::string> without_slot,
                                          size_t cand_blk_pos, size_t orig_head_blk,
                                          const RtlPatternAndNotes& slot_pn,
                                          const RtlExpr& delay_bearer_pat,
                                          const MipsDelaySlotOptions& options,
                                          bool allow_update_reg_dead_notes = false);

// Mirrors `reorg.c:2152-2187` (`own_thread_p`), `reorg.c:3674-3697`
// (`fill_eager_delay_slots`), and `reorg.c:3258-3620`
// (`fill_slots_from_thread`): returns true if scanning active instructions from
// `start_b` (reached from `jumper_b`) finds a delay-slot candidate eligible
// under `options` (and optionally `kAnnulFalse` when `allow_annul_false` is
// true).
bool CanThreadSupplyDelaySlot(const RtlControlFlowGraph& cfg,
                              absl::Span<const std::vector<size_t>> preds, size_t start_b,
                              size_t jumper_b, const MipsDelaySlotOptions& options,
                              bool allow_annul_false = false);

// Mirrors `reorg.c:2901-2955` (`fill_simple_delay_slots`): returns true if any
// block in `cfg` ends with an unfilled jump, return, or call that has an
// eligible non-conflicting backward delay-slot candidate in the same block.
bool HasAnyUnfilledTrivialSimpleDelaySlot(const RtlControlFlowGraph& cfg,
                                          const CompilationProfile& profile);

// Resolves `reorg.c:918-920` `(expr_list:REG_DEAD (const_int 0) ...)`
// delay-slot markers on unpacked post-reload top-level instructions back into
// `(expr_list:REG_DEAD (reg:<mode> <regno>) ...)` or `(mem [sp+off])` notes
// and restores notes shifted by `reorg.c:2282-2306` (`update_reg_dead_notes`).
// Returns immediately when `profile.optimize_level <= 0` or no `(REG_DEAD
// (const_int 0))` notes are present.
void ResolvePostReloadConstZeroRegDeadNotes(RtlControlFlowGraph* cfg,
                                            const CompilationProfile& profile);
void ResolvePostReloadConstZeroRegDeadNotes(RtlControlFlowGraph* cfg);

// Mirrors `reorg.c:1090, 2282-2306, 3903-3915` + `flow.c:2485-2534`:
// reconciles `REG_DEAD` notes after Stage 1 restores stolen delay-slot,
// relaxed target, and epilogue-delay instructions into the `.11.jump2` CFG.
// Touches ONLY instructions newly restored/moved by Stage 1 and hard-register
// words whose block-exit or block-entry liveness flipped between `pre_cfg` and
// `post_cfg`.
void RepairPostStage1ChangedLivenessDeadNotes(const RtlControlFlowGraph& pre_cfg,
                                              const CompilationProfile& profile,
                                              const BlockProvenance& prov,
                                              RtlControlFlowGraph* post_cfg);

// Mirrors `reorg.c:3349-3368` (`fill_slots_from_thread` calling
// `redundant_insn`): in a self-loop polling block
// `[<reg> = <load>(<mem>), ..., <cond_branch_to_self>]` with no memory stores,
// calls, or modifications to the load's address registers, `reorg.c` would
// redirect the backedge past `<load>` unless `<mem>` carried `MEM_VOLATILE_P`
// (`mem/v`). Restores `/v` on the polling load at the Stage 0/1 boundary.
void MarkSelfLoopSpinWaitLoadsVolatile(RtlControlFlowGraph* cfg);

// Mirrors `reorg.c:1796-1848, 3349-3368, 3508-3586, 4039-4044`
// (`INSN_FROM_TARGET_P`, `steal_delay_list_from_target`,
// `try_merge_delay_insns`, `redundant_insn`): recovers `insn/s`
// (`flags.in_struct = true`) flags erased from MIPS assembly on non-annulled
// conditional (I1–I3c) and unconditional (I4/I4b) `SEQUENCE` delay slots.
// Updates `cfg->rpo_blocks[b].instructions.back()` in place and returns the
// sorted RPO block indices whose trailing `SEQUENCE` slot was newly marked `/s`.
std::vector<size_t> RecoverStage0TargetStealInStructFlags(
    RtlControlFlowGraph* cfg, absl::Span<const unsigned __int128> live_in,
    absl::Span<const unsigned __int128> exit_live, bool gp64, bool fp64);

}  // namespace rom_nom_nom::lifter

#endif  // ROM_NOM_NOM_LIFTER_REORG_MODEL_H_
