#ifndef ROM_NOM_NOM_LIFTER_SCHED_STAGE0_ATTRIBUTION_H_
#define ROM_NOM_NOM_LIFTER_SCHED_STAGE0_ATTRIBUTION_H_

#include <cstddef>
#include <functional>
#include <vector>

#include "absl/container/btree_map.h"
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

// Stage 0 `.12.dbr` (post-`final.c`) `REG_LIBCALL`/`REG_RETVAL` note
// attribution choices (`optabs.c`, `calls.c`): emits per-block `ChoicePoint`s
// (`alt = 0` preserving the fast-path default) for `REG_LIBCALL`/`REG_RETVAL`
// notes around compiler `__*` libcalls.
void ApplyStage0FinalNoteChoices(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                 const StageAssignments& assignments,
                                 std::vector<ChoicePoint>* out_choices,
                                 bool emit_combine_use_anchors = true);

// Stage 2 per-block `emit_no_conflict_block` `REG_NO_CONFLICT` note choices
// (`optabs.c:2485-2526`, `local-alloc.c:2282-2312`; prefix `0x53320800 << 32`).
// Owned uniformly at Stage 2 (after Stage 1 `reorg` delay-slot unpacking has
// restored delay-slot-stolen `(subreg:SI (reg:DI dh) 0)` writes).
void ApplyStage2NoConflictNotesChoices(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                       const StageAssignments& assignments,
                                       std::vector<ChoicePoint>* out_choices);

// Stage 2 `.10.jump2` (post-`dbr`/post-`jump2`) acyclic global-to-global RMW
// `birthing_insn_p` split factored choice generator (`flow.c:2506-2515`,
// `global.c:950-1120`, `sched.c:2469-2501`): for each remaining acyclic
// global-to-global RMW in block `b` whose input web has a unique fresh
// defining block `b_def != b`, emits a 2-alternative `ChoicePoint` scoped to
// `{b, b_def}` (`alt = 0`: keep merged fast path; `alt = 1`: attach
// `(REG_DEAD r)` to split the web) and applies any non-zero `assignments`.
// Runs after Stage 1 delay-slot unpacking / `DImode` fusion and Stage 2
// un-cross-jumping so split-slot `DImode` RMWs are visible as unified insns.
void ApplyStage2BirthingSplitChoices(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                     const StageAssignments& assignments,
                                     std::vector<ChoicePoint>* out_choices);

// Stage 2 per-block `sched1`-unsplit `SImode` `(const_double:VOID ...)`
// constant-load collapse choices (`varasm.c:1857-1895`, `mips.md:3208-3221`,
// `mips.c:1047-1057`; prefix `0x53320100 << 32`, executed 1st, flipped 6th).
// Every candidate is gated strictly on `Phase::kSched2` achievability.
void ApplyStage2ConstDoubleChoices(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                   const StageAssignments& assignments,
                                   std::vector<ChoicePoint>* out_choices);

// Stage 2 per-block speculative self-set RMW `(REG_DEAD r)` retraction choices
// (`flow.c:2506-2515`, `sched.c:2490`; prefix `0x53320200 << 32`, executed 2nd,
// flipped 5th). Records retracted `orig_idx`s per block when non-null.
void ApplyStage2RmwRetractChoices(
    RtlControlFlowGraph* cfg, const CompilationProfile& profile,
    const StageAssignments& assignments, std::vector<ChoicePoint>* out_choices,
    absl::btree_map<size_t, absl::btree_set<size_t>>* retracted_orig_idxs_out = nullptr);

// Stage 2 per-block subword `zero_extend:SI` `andi 255|65535` narrowing choices
// (`config/mips/mips.md`, `flow.c:2504-2534`; prefix `0x53320300 << 32`,
// executed 3rd, flipped 4th).
void ApplyStage2SubwordAndiChoices(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                   const StageAssignments& assignments,
                                   std::vector<ChoicePoint>* out_choices);

// Stage 2 per-block `local-alloc.c:1266-1300, 1851-1886` (`combine_regs`) RMW
// `(REG_DEAD r)` split choices (prefix `0x53320400 << 32`, executed 4th,
// flipped 3rd). Skips any `orig_idx` listed in `retracted_orig_idxs` and
// records applied split `orig_idx`s per block when non-null.
void ApplyStage2CombineRmwChoices(
    RtlControlFlowGraph* cfg, const CompilationProfile& profile,
    const StageAssignments& assignments, std::vector<ChoicePoint>* out_choices,
    const absl::btree_map<size_t, absl::btree_set<size_t>>& retracted_orig_idxs = {},
    absl::btree_map<size_t, absl::btree_set<size_t>>* split_rmw_orig_idxs_out = nullptr);

// Stage 2 per-block erased non-volatile `MEM_UNCHANGING_P` (`/u`) and
// `MEM_IN_STRUCT_P` (`/s`) alias flag choices (`varasm.c:601-604`,
// `expr.c:4534, 4571-4586, 4889`, `sched.c:817-882`; prefix `0x53320500 << 32`,
// executed 5th, flipped 2nd). Returns true iff any block selected `alt > 0`.
bool ApplyStage2MemAliasChoices(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                const StageAssignments& assignments,
                                std::vector<ChoicePoint>* out_choices);

// Stage 2 per-block pure-reader `(REG_DEAD r)` transfer and `sched2`-obstructed
// or spurious `(REG_EQUIV (mem ...))` choices (`sched.c:3415-3611`,
// `local-alloc.c:540-665, 990-1055`; prefix `0x53320600 << 32`, executed 6th,
// flipped 1st). Runs pure post-reload `local-alloc` lower-order conflict repair
// on `alt = 0` and enumerates `kSched2`-verified edits on `alt > 0`.
void ApplyStage2PureReaderChoices(
    RtlControlFlowGraph* cfg, const CompilationProfile& profile,
    const StageAssignments& assignments, std::vector<ChoicePoint>* out_choices,
    const absl::btree_map<size_t, absl::btree_set<size_t>>& split_rmw_orig_idxs = {});

// Executes unified per-block `kSched2`-verified Stage 2 attribution choices
// across all six families (`S2CD`, `S2RR`, `S2SW`, `S2AL`, `S2RM`, `S2PR`, plus
// targeted cross-family pairs) behind a single memoized per-block `ChoicePoint`
// (`stage2_attr_b{b}`, prefix `0x53320000 << 32`), eliminating Cartesian blowup
// across attribution families on the same block while strictly guaranteeing
// `num_alternatives` invariance. When `out_choices == nullptr` and
// `assignments.empty()`, runs only the pure-`kSched2` `alt = 0` fast path.
void ApplyStage2Sched2AttributionChoices(
    RtlControlFlowGraph* cfg, const CompilationProfile& profile,
    const StageAssignments& assignments,
    const std::function<void(RtlControlFlowGraph*)>& on_alias_update,
    std::vector<ChoicePoint>* out_choices);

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
