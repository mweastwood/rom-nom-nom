#ifndef LIFTER_RTL_LIVENESS_H_
#define LIFTER_RTL_LIVENESS_H_

#include <cstdint>
#include <vector>

#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"

namespace rom_nom_nom::lifter {

struct RtlLivenessOptions {
  // Mirrors GCC 2.7.2 `reload_completed` (`reload1.c` / `sched.c`):
  // - When `false` (pre-reload RTL, e.g., `.05.flow`..`.08.lreg`), `$30`
  //   (`FRAME_POINTER_REGNUM`) is always exit-live and fixed, and `(reg:SI 0)`
  //   acts as `ARG_POINTER_REGNUM`.
  // - When `true` (post-reload RTL, e.g., `.09.greg`..`.12.dbr`), `$0` is
  //   hardwired zero, `$30` is fixed/exit-live only when
  //   `cfg->sideband.frame_pointer_needed == true` (otherwise allocated as
  //   ordinary callee-saved `s8`), and `(return)` exit blocks are honored.
  bool reload_completed = false;

  // When `true` (default, and ONLY honored when `reload_completed == true` and
  // `cfg->pass == RtlPassKind::kDbr`), models `cfg->sideband.epilogue_delay_pattern`
  // (`reorg.c:3156-3222`, `current_function_epilogue_delay_list`) as executing at
  // non-`(return)` function exits. Pre-reload (`reload_completed == false`) and
  // pre-`reorg` passes (`kGreg`/`kSched2`/`kJump2`) never parse or consult
  // `epilogue_delay_pattern`.
  bool include_epilogue_delay_slot = true;

  // When `true`, synthesizes per-instruction `REG_DEAD` and `REG_UNUSED` notes
  // (at `profile.optimize_level > 0`, mirroring `flow.c:propagate_block` with
  // `final = 1`) or strips liveness notes (at `profile.optimize_level == 0`,
  // mirroring `stupid.c:stupid_life_analysis`), while preserving non-liveness
  // notes (`REG_EQUAL`, `REG_EQUIV`, `REG_LIBCALL`, `REG_RETVAL`, `REG_WAS_0`,
  // `REG_LABEL`, `REG_NONNEG`, `REG_INC`, `REG_NO_CONFLICT`) and never writing
  // `REG_NOTES` onto `CALL_INSN` pattern strings.
  // When `false`, leaves instruction `REG_NOTES` untouched while still
  // reconstructing missing `call_fusage`, `basic_block_live_at_start`, and
  // `RtlSidebandState` flow statistics.
  bool update_reg_notes = true;

  // When `false` (default, matching `flow.c:life_analysis` at `.05.flow`), any
  // pseudo register with zero RTL occurrences has its `reg_n_refs`,
  // `reg_n_deaths`, and `reg_live_length` cleared to `0` (absent).
  // When `true` (for post-`combine` stages `.06.combine`..`.08.lreg` where
  // `combine.c:56` eliminated all RTL occurrences of a temporary after
  // `flow_analysis`), deterministically preserves incoming unallocated phantom
  // pseudos (`r >= kMipsFirstPseudoRegister`, `reg_renumber` absent,
  // `reg_n_refs > 0`, `reg_n_sets == 0`, zero RTL occurrences) along with their
  // `reg_n_refs`, `reg_n_deaths`, `reg_live_length`, and `max_regno` bound.
  bool preserve_phantom_pseudos = false;

  // Post-`flow` `reg_live_length` overlays (applied only when
  // `profile.optimize_level > 0` and `reload_completed == false`):
  // - `apply_sched1_live_length`: recomputes `reg_live_length` via
  //   `sched.c:3191-3228, 3855-3872, 4915-4947` (`sched_reg_live_length`) when
  //   `ParsedCompilerFlags::RunsSched1()` is true.
  // - `apply_local_alloc_equiv_live_length`: applies `local-alloc.c:990-1000,
  //   1019-1064` (`update_equiv_regs` `reg_live_length[r] *= 2` on single-set
  //   `REG_EQUIV` definitions, excluding retroactive same-block store notes).
  // - `apply_post_sched_and_equiv_live_length`: shorthand enabling both overlays
  //   (for `.08.lreg` entering `global_alloc`).
  bool apply_sched1_live_length = false;
  bool apply_local_alloc_equiv_live_length = false;
  bool apply_post_sched_and_equiv_live_length = false;

  // When `true` (with `update_reg_notes == true` at `profile.optimize_level > 0`),
  // also commits `flow.c`-synthesized `REG_DEAD` and `REG_UNUSED` notes onto
  // `CALL_INSN` instructions (e.g. for internal `global_alloc` / `local_alloc`
  // conflict modeling). Leave `false` (default) for serialized RTL outputs, as
  // `GccContext` omits `REG_NOTES` on `CALL_INSN` strings.
  bool include_call_reg_notes = false;

  // When `true` (at `profile.optimize_level > 0` and `reload_completed == false`),
  // models `flow.c:950-1018, 1478-1595, 1705-1796` (`insn_dead_p` + no-op
  // self-move deletion) so dead-store chains neither keep their source operands
  // live nor contribute to `reg_n_sets` / `reg_live_length`.
  bool model_dead_insn_elimination = false;

  // When `true` (at `profile.optimize_level > 0`), and `cfg` carries no
  // `NOTE_INSN_LOOP_BEG`/`NOTE_INSN_LOOP_END` notes (e.g. a CFG freshly lifted
  // from post-`final` machine code where loop notes were discarded), infers
  // `flow.c:434-472, 1385, 2067, 2501` `basic_block_loop_depth` (`1 +` count of
  // enclosing natural loops defined by dominator back-edges) so `reg_n_refs`
  // reflects natural loop nesting. No-op when explicit loop notes are present.
  bool infer_natural_loop_depth_if_no_notes = false;

  // Optional pre-parsed per-block patterns/notes aligned 1:1 with
  // `cfg->rpo_blocks[b].instructions`. When non-null, `ReconstructRtlLiveness`
  // uses these ASTs directly instead of re-parsing instruction strings.
  const std::vector<std::vector<RtlPatternAndNotes>>* pre_parsed_blocks = nullptr;

  // Optional output buffers populated with the final post-liveness per-block
  // ASTs (and per-insn parse-validity flags `0`/`1`) when `ReconstructRtlLiveness`
  // completes, avoiding a redundant `ParsePatternAndNotes` pass by callers.
  std::vector<std::vector<RtlPatternAndNotes>>* out_parsed_blocks = nullptr;
  std::vector<std::vector<uint8_t>>* out_parsed_valid = nullptr;

  // When `true`, skips formatting updated `REG_NOTES` back into
  // `cfg->rpo_blocks[b].instructions` strings (useful for throwaway in-memory
  // probes that consume `out_parsed_blocks` directly).
  bool skip_instruction_string_formatting = false;
};

// Reconstructs GCC 2.7.2 dataflow liveness and `RtlSidebandState` flow
// statistics (`max_regno`, `basic_block_live_at_start`, `reg_n_refs`,
// `reg_n_sets`, `reg_n_deaths`, `reg_live_length`, `reg_n_calls_crossed`, and
// missing `CALL_INSN` `call_fusage`) on `cfg` using structured `RtlExpr` ASTs.
//
// Selects between `flow.c:life_analysis` (`profile.optimize_level > 0`) and
// `stupid.c:stupid_life_analysis` (`profile.optimize_level == 0`) strictly via
// `profile`.
void ReconstructRtlLiveness(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                            const RtlLivenessOptions& options = {});

// Restores `flow.c:2063-2067, 2501` (`mark_set_1`, `mark_used_regs`)
// `reg_n_refs` counts for `optabs.c:2485-2526` (`emit_no_conflict_block`)
// pseudos whose trailing no-op `(set (reg:M P) (reg:M P)) (REG_RETVAL)`
// self-move was deleted post-reload (`sched.c:4803-4821` / `final.c`), while
// leaving pseudos that retain their self-move (e.g. spilled slots or ground-
// truth pre-`sched2` RTL) untouched.
void RestoreDeletedNoConflictRetvalRefCounts(RtlControlFlowGraph* cfg,
                                             const CompilationProfile& profile);

// Reorders liveness notes (`REG_DEAD` and `REG_UNUSED`) on `*pn` into either
// `sched.c:attach_deaths_insn` order (`sched_note_order == true`, `sched.c:2779-3018`)
// or `flow.c:mark_used_regs` / `mark_set_regs` order (`sched_note_order == false`,
// `flow.c:1907-2676`), while preserving `REG_UNUSED` order (`sched.c:3573`) and
// non-liveness notes before and after the liveness note span.
bool CanonicalizeInsnLivenessNoteOrder(RtlPatternAndNotes* pn, bool sched_note_order,
                                       bool gp64 = false, bool fp64 = false,
                                       bool reload_completed = false);

// Applies `CanonicalizeInsnLivenessNoteOrder` across every instruction (and
// `SEQUENCE` sub-instruction) of `cfg`.
void CanonicalizeCfgLivenessNoteOrder(RtlControlFlowGraph* cfg, bool sched_note_order,
                                      bool gp64 = false, bool fp64 = false,
                                      bool reload_completed = false);
void CanonicalizeCfgLivenessNoteOrder(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                      bool sched_note_order, bool reload_completed = false);

// Computes `flow.c:434-472, 1385, 2067, 2501` natural-loop block depths
// (`1 +` count of enclosing natural loops defined by dominator back-edges over
// reachable blocks, including tablejump `addr_vec_targets`).
std::vector<int> ComputeNaturalLoopBlockDepths(const RtlControlFlowGraph& cfg);

// Computes `[header, max_body]` block intervals for natural loops defined by
// dominator back-edges over reachable blocks (covering both top-header loops
// and contiguous bottom-tested rotated loops) where `header` is the minimum
// block index in the loop body, sorted by `(header asc, max_body desc)`.
std::vector<std::pair<size_t, size_t>> ComputeNaturalLoopBlockIntervals(
    const RtlControlFlowGraph& cfg);

}  // namespace rom_nom_nom::lifter

#endif  // LIFTER_RTL_LIVENESS_H_
