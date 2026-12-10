#ifndef LIFTER_RECONSTRUCT_HARD_REG_LIVENESS_H_
#define LIFTER_RECONSTRUCT_HARD_REG_LIVENESS_H_

#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/hard_reg_dataflow.h"

namespace rom_nom_nom::lifter {

// Reconstructs post-reload MIPS hard-register liveness and return-value uses on
// a Stage 0 (`kDbr`) CFG lifted from machine words / assembly:
//   1. Identifies non-void scalar return registers (`$2`/`$3` or `$f0`/`$f1`)
//      reaching function exit without an intervening read, re-def, or void-call
//      clobber, marks exit-reaching `SET` destinations with
//      `REG_FUNCTION_VALUE_P` (`reg/i`), and inserts the trailing
//      `(use (reg/i:<mode> <regno>))` pseudo-instruction when absent.
//   2. When `profile.optimize_level > 0`, populates
//      `cfg->sideband.basic_block_live_at_start` across all RPO blocks and
//      attaches `REG_DEAD` and `REG_UNUSED` notes to non-call instructions and
//      `SEQUENCE` sub-instructions; when `profile.optimize_level == 0`, leaves
//      `basic_block_live_at_start` empty and suppresses `REG_DEAD`/`REG_UNUSED`
//      notes.
void ReconstructPostDbrHardRegLivenessAndReturnUse(RtlControlFlowGraph* cfg,
                                                   const CompilationProfile& profile,
                                                   bool strip_jump2_consumed_deaths = true,
                                                   bool rewrite_at_fix_clobbers = true);

// Rewrites any deferred Stage-0 `(clobber (reg:SI 1 at))` placeholders inside
// `fix_trunc*` `PARALLEL`s using `local-alloc.c:2158-2182` (`find_free_reg`)
// after `RestoreStage0DbrNoConflictExtendClobbers` has restored `(clobber
// (reg:DI dh)) (REG_LIBCALL)` / `REG_NO_CONFLICT` blocks (`local-alloc.c:
// 1317-1352, 1855-1881`).
void RewriteStage0AtFixScratchClobbers(RtlControlFlowGraph* cfg, const CompilationProfile& profile);

// Normalizes post-reload hard-register `REG_DEAD` / `REG_UNUSED` notes on an
// unpacked post-reload CFG (e.g. after `InvertFillSimpleDelaySlots` folds
// delay-slot-split multi-insn idioms at `-O1` where `sched2` does not run)
// back to `.09.greg` / pre-`dbr_schedule` invariants.
void NormalizePostReloadHardRegNotes(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                     bool strip_jump2_consumed_deaths = true);

// Strips `REG_DEAD` notes consumed by subsequent same-run register-to-register
// moves during `jump2` (`toplev.c:3140-3142`, `jump.c:427-465`). Must be called
// strictly once per CFG after `sched2` pure-reader `REG_DEAD` attribution when
// `strip_jump2_consumed_deaths = false` was passed earlier.
void StripJump2NoopMoveConsumedDeaths(RtlControlFlowGraph* cfg, const CompilationProfile& profile);

// Refreshes `update_equiv_regs`-synthesized `(expr_list:REG_EQUIV (mem ...) ...)`
// notes (`local-alloc.c:540-587, 947-1055`, `function.c:3817-3833`) on a
// post-reload CFG after final Stage 0 / Stage 1 `MEM` flag (`mem/u`, `mem/v`),
// `REG_LIBCALL`/`REG_RETVAL`, and outgoing-argument updates.
void SynthesizePostReloadMemRegEquivNotes(RtlControlFlowGraph* cfg,
                                          const CompilationProfile& profile);

// Returns true when `cfg` contains a multi-block caller-saved register web (or
// two-hop preference bridge) in a strictly higher register slot of the same
// class as `(ret_hr, ret_mode)` that is neither entry-live at Block 0 nor
// call-crossing / call-argument-bound and never conflicts with `ret_hr`
// (`global.c:834-883` `prune_preferences`/`regs_someone_prefers`,
// `global.c:951-975` `find_reg`, `jump.c:427-465`).
bool HasDeletedSharedReturnMoveWitness(const RtlControlFlowGraph& cfg,
                                       const CompilationProfile& profile, int ret_hr,
                                       RtlMachineMode ret_mode);

}  // namespace rom_nom_nom::lifter

#endif  // LIFTER_RECONSTRUCT_HARD_REG_LIVENESS_H_
