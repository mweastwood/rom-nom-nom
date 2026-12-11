#ifndef ROM_NOM_NOM_LIFTER_SCHED_STAGE0_ATTRIBUTION_H_
#define ROM_NOM_NOM_LIFTER_SCHED_STAGE0_ATTRIBUTION_H_

#include <functional>
#include <vector>

#include "absl/container/btree_set.h"
#include "core/rtl_cfg.h"
#include "lifter/hard_reg_dataflow.h"
#include "lifter/pipeline_search.h"

namespace rom_nom_nom::lifter::sched_model {

// Stage 0 pre-`REG_EQUIV` `sched2` erased memory alias (`/u`, `/s`) and MMIO
// volatile (`/v`) flag attribution (`expr.c:4569-4578, 4881-4890`,
// `sched.c:817-864, 1425-1500, 1740-1756, 2385-2429`, `reload1.c:6389-6400`,
// `rtlanal.c:96-103`): recovers prologue-hoisted `mem/u` pointers (plus
// `pending_lists_length > 32` flush dead-note transfer), indexed array/struct
// `mem/s` accesses, priority-inverted `mem/u` loads, `mult:DI`/sunk
// output-reload spill-crossed `mem/u` loads, and MMIO `mem/v` bases.
void AttributeStage0PreEquivMemAliasAndVolatileFlags(RtlControlFlowGraph* cfg,
                                                     const CompilationProfile& profile);

// Stage 0 `sched1`-unsplit `SImode` `(const_double:VOID ...)` constant-load
// recovery (`varasm.c:1857-1895`, `config/mips/mips.md:3208-3221`,
// `config/mips/mips.c:1047-1057`): `large_int` (`mips.md:3208`) splits
// `CONST_INT` during `sched1` (`reg_n_sets == 2`) but never splits
// `CONST_DOUBLE` (`reg_n_sets == 1`, `birthing_insn_p == true`), while
// `mips_move_1word` emits `li` macros that GAS expands into `lui; ori`
// machine words identical to split `CONST_INT`s. For any `-O2+`
// (`RunsSched1 && RunsSched2 && !TARGET_64BIT`) block not already
// `kSched1`-achievable, greedily collapses the minimal subset of eligible
// bit-31-set `SI` (`lui; ori`) constant-load spans into `(const_double:VOID ...)`
// iff the collapsed block is both `kSched2`- and `kSched1`-achievable.
void CollapseSched1UnsplitConstDoubleLoads(RtlControlFlowGraph* cfg,
                                           const CompilationProfile& profile);

// Stage 0 `.12.dbr` unmodified non-delay-slot pointer `MEM_VOLATILE_P` (`/v`)
// factored choice generator (`reorg.c:320, 625, 712-718, 1143-1213, 2961-2969`,
// `sched.c:807-882`): for each unmodified general pointer GPR `r` never
// dereferenced inside a non-annulled non-return `SEQUENCE` delay slot (unless
// GAS reorders instructions) with a non-volatile dereference in a block
// containing `>= 2` non-stack memory/call/barrier insns, emits a 2-alternative
// `ChoicePoint` scoped to all `.12.dbr` blocks dereferencing `r` (`alt = 0`:
// non-volatile fast path; `alt = 1`: mark `mem/v` across all dereferences of
// `r`) and applies any non-zero `assignments`.
void ApplyStage0VolatileBaseChoices(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                    const StageAssignments& assignments,
                                    std::vector<ChoicePoint>* out_choices);

// Post-`jump2` erased non-volatile `MEM_UNCHANGING_P` (`/u`) and
// `MEM_IN_STRUCT_P` (`/s`) alias flag attribution (`varasm.c:601-604`,
// `expr.c:4534, 4571-4586, 4889`, `sched.c:817-882`): `final.c` erases `MEM`
// alias qualifiers from emitted assembly, which can reintroduce spurious
// `true_dependence`/`anti_dependence` edges in `sched2` and `sched1` when
// `sched2` hoisted read-only or aggregate loads across non-aliasing stores.
// For any `-O2+` (`RunsSched1 && RunsSched2`) block not already
// `kSched1`-achievable, recovers the minimal subset of GCC-valid non-volatile
// semantic alias groups iff the attributed block remains in `Im(F_sched2)` and
// admits a `kSched1`-achievable preimage.
// Returns true if any instruction's `MEM` alias flags were updated.
bool AttributeSched2ErasedMemAliasFlags(RtlControlFlowGraph* cfg,
                                        const CompilationProfile& profile);

// Post-`jump2` / post-`sched2` stale `REG_DEAD` / `REG_EQUIV` note attribution
// (`sched.c:3415-3611, 3764-3830`, `local-alloc.c:540-665, 990-1000, 1049-1055`):
// post-reload `sched2` (`reload_completed == 1`) never updates `REG_DEAD` or
// `REG_EQUIV` notes when reordering pure readers or moving independent memory
// operations across a `MEM`-equivalent register's live range, and `final.c`
// erases all notes. For any `-O2+` (`RunsSched1 && RunsSched2`) block whose
// post-`sched2` order is not `kSched1`-achievable, transfers pure-reader
// `REG_DEAD` notes and synthesizes `sched2`-obstructed `REG_EQUIV (mem ...)`
// notes iff the attributed block passes exact forward `kSched2` replay,
// `PreservesPostReloadOrderSafety`, and `IsAchievable(kSched1)`.
void AttributeSched2PureReaderRegDeadNotes(RtlControlFlowGraph* cfg,
                                           const CompilationProfile& profile);

// Runs `AttributeSched2PureReaderRegDeadNotes` with speculative RMW-chain
// fallback, retries `AttributeSched2ErasedMemAliasFlags`, rolls back unsolved
// fallback blocks, and runs a final non-speculative pass if any solved.
void AttributeSched2PureReaderWithAliasRetry(RtlControlFlowGraph* cfg,
                                             const CompilationProfile& profile,
                                             const std::function<void()>& on_alias_update = {});

// Recovers `combine.c:10831-10846` (`distribute_notes`) `(use (reg:M r))`
// death-marker insns emitted at natural loop-header `CODE_LABEL`s when an
// earlier register died without a carrier insn, placing the `USE` using
// `sched_model::MachineModel::ResultReadyCost` under `-fschedule-insns2`.
bool MaybeInsertStage0DeadLoopCombineUse(RtlControlFlowGraph* cfg, const HardRegDataflowResult& df,
                                         const CompilationProfile& profile);

// Normalizes Stage 0 post-reload `REG_DEAD`/`REG_UNUSED`/`REG_EQUIV` notes
// across `MD_REGS`/FPR/earlyclobber/caller-save/spill reloads, split
// local-to-global RMW webs, `local-alloc.c:947-1055` memory equivalences, and
// optional `jump.c:427-465` noop-move death consumption.
void NormalizeStage0PostReloadRegNotes(RtlControlFlowGraph* cfg, const HardRegDataflowResult& df,
                                       const CompilationProfile& profile,
                                       bool strip_jump2_consumed_deaths = true);

// Strips `REG_DEAD` notes consumed by subsequent same-run reg-to-reg moves
// during `jump2` (`toplev.c:3140-3142`, `jump.c:427-465`, `reorg.c:918-920`).
void StripStage0Jump2NoopMoveConsumedDeaths(RtlControlFlowGraph* cfg,
                                            const HardRegDataflowResult& df,
                                            const CompilationProfile& profile);

// Refreshes `update_equiv_regs`-synthesized `(expr_list:REG_EQUIV (mem ...) ...)`
// notes (`local-alloc.c:540-587, 947-1055`, `function.c:3817-3833`) on `cfg`.
void SynthesizeStage0PostReloadMemRegEquivNotes(RtlControlFlowGraph* cfg,
                                                const HardRegDataflowResult& df,
                                                const CompilationProfile& profile);

// Recovers `final.c:1548-1550`-erased `reload1.c:2910-2970` (`eliminate_regs` `case
// SUBREG`) `(use (mem:M (+ sp wide_off)))` insns emitted when a narrowed
// big-endian `SUBREG` accesses a wider 8-byte `alter_reg` spill slot under
// `!frame_pointer_needed`. Under `-fschedule-insns2`, places each `(use ...)`
// at its forward-verified `.10.sched2` slot (preserving `sched.c:1740-1748`
// `pending_lists_length > 32` flush boundaries and `Stage 4` exactness).
void ReconstructStage0ReloadSubregSpillMemUses(RtlControlFlowGraph* cfg,
                                               const CompilationProfile& profile);

// Pure-forward `global_alloc_model` (`SimulateGlobalAlloc` H0-vs-H1) shared-
// return witness query for Stage 0 CFGs (unpacks `SEQUENCE` delay slots and
// normalizes the exit block before delegating to
// `post_reload_noop_model::RequiresSharedReturnNoopMove`).
bool HasStage0DeletedSharedReturnMoveWitness(const RtlControlFlowGraph& cfg,
                                             const CompilationProfile& profile, int ret_hr,
                                             RtlMachineMode ret_mode);

}  // namespace rom_nom_nom::lifter::sched_model

#endif  // ROM_NOM_NOM_LIFTER_SCHED_STAGE0_ATTRIBUTION_H_
