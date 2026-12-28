#ifndef ROM_NOM_NOM_LIFTER_GLOBAL_ALLOC_MODEL_H_
#define ROM_NOM_NOM_LIFTER_GLOBAL_ALLOC_MODEL_H_

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "core/rtl_cfg.h"
#include "lifter/mips_reg_alloc_common.h"

namespace rom_nom_nom::lifter {

struct BlockMdPseudoNeed {
  int regno = -1;
  HardRegSet required_md;
};

// Complete deterministic forward model of GCC 2.7.2 `global.c:global_alloc`
// (plus optional post-global `reload1.c` GR/MD spill + `retry_global_alloc`).
struct GlobalAllocModel {
  MipsTargetConfig mips_cfg;
  int max_regno = kFirstPseudoRegister;
  int max_allocno = 0;
  int num_blocks = 0;
  std::vector<int> reg_allocno;
  std::vector<int> local_reg_renumber;
  std::vector<RegModeInfo> pseudo_modes;
  std::vector<int> allocno_reg;
  std::vector<int> allocno_size;
  std::vector<int> allocno_calls_crossed;
  std::vector<int> allocno_n_refs;
  std::vector<int> allocno_live_length;
  std::vector<int> allocno_single_block;
  std::vector<MipsRegClass> pref_class;
  std::vector<MipsRegClass> alt_class;
  // Optional Stage 4 target post-pass `reg_renumber` per allocno and per pseudo
  // (`-1` when `greg_cfg` is empty; zero pre-pass peeking), used only for
  // mismatch scoring and reload-MD-spill gating in `SimulateGlobalAlloc` (never
  // consulted during `regclass.c` class selection).
  bool has_target_greg = false;
  std::vector<int> target_reg_renumber;
  std::vector<int> target_hr;

  HardRegSet fixed_regs;
  HardRegSet call_fixed_regs;
  HardRegSet call_used_regs;
  HardRegSet no_global_alloc_regs;
  HardRegSet bad_spill_regs;
  HardRegSet base_regs_used_so_far;
  std::vector<int> reg_n_refs;
  std::vector<int> base_local_reg_n_refs;
  std::vector<int> base_local_reg_live_length;

  std::vector<HardRegSet> base_hard_reg_conflicts;
  std::vector<HardRegSet> base_hard_reg_preferences;
  std::vector<HardRegSet> base_hard_reg_copy_preferences;
  std::vector<HardRegSet> base_hard_reg_full_preferences;
  std::vector<absl::btree_set<int>> allocno_md_clobber_blocks;
  std::vector<std::vector<BlockMdPseudoNeed>> block_md_pseudos;
  std::vector<HardRegSet> block_hard_md_needs;
  std::vector<std::vector<int>> non_move_read_pseudo_groups;
  // Parallel per-use bitmask of MIPS `CONST_OK_FOR_LETTER_P` immediate
  // intervals (`config/mips/mips.h:1507-1525`, `config/mips/mips.md`) accepted
  // at each read operand in `non_move_read_pseudo_groups`:
  //   bit 0 (`0x01`): `c == 0` (`'J'`)
  //   bit 1 (`0x02`): `c in [1, 32767]`
  //   bit 2 (`0x04`): `c in [-32768, -1]` (`'I'` = `0x07`)
  //   bit 3 (`0x08`): `c in [32768, 65535]` (`'K'` = `0x0b`)
  //   bit 4 (`0x10`): `c < -32768 || c > 65535` (direct `movsi`/`movdi` reg RHS)
  std::vector<std::vector<uint8_t>> non_move_read_pseudo_const_masks;
  // Maps pseudos carrying `(REG_EQUIV (const_int C))` (`reload1.c:550-573`) to
  // their exact constant value `C` for per-use constraint verification.
  absl::btree_map<int, int64_t> const_int_equiv_values;
  // When true (post-reload `retry_global_alloc` verification), count
  // unallocated non-FP/non-FPCC spilled GPR operands toward `max_gr_need`
  // alongside `MD_REGS` operands (`reload1.c:1169-1225`).
  bool count_unallocated_gpr_needs = false;
  // Asymmetric conflict table `conflicts[i * max_allocno + j]` matching
  // `CONFLICTP(i, j)` (`global.c:123`), with compact 64-bit bitmatrix
  // `conflict_bits` populated by `BuildGlobalAllocModel` for O(words) conflict
  // recording and `prune_preferences` intersections.
  std::vector<uint8_t> conflicts;
  int conflict_words = 0;
  std::vector<uint64_t> conflict_bits;
  // Precomputed symmetric conflict adjacency (`ConflictP(i, j) || ConflictP(j, i)`),
  // per-allocno `HARD_REGNO_MODE_OK` masks, order-invariant pre-pruned
  // preference sets (`global.c:845-859`), invariant `find_reg` base masks, and
  // fast-path flags for `SimulateGlobalAlloc` hot loops.
  std::vector<std::vector<int>> sym_conflict_neighbors;
  std::vector<HardRegSet> allocno_mode_ok;
  std::vector<uint8_t> allocno_uniform_nregs_1;
  std::vector<HardRegSet> pruned_hard_reg_preferences;
  std::vector<HardRegSet> pruned_hard_reg_copy_preferences;
  std::vector<HardRegSet> pruned_hard_reg_full_preferences;
  std::vector<HardRegSet> allocno_pref_base_used;
  std::vector<uint8_t> allocno_has_pruned_full_pref;
  std::vector<int> local_renumbered_pseudos;
  // Unallocated pseudos with `reg_n_refs[p] != 0` and `reg_live_length[p] == -1`
  // skipped at `global.c:388`, tracked so partition-invariant lower bounds
  // account for `TryJointMultiRegLocalEviction` resurrection or unsuppression.
  std::vector<int> suppressed_negative_live_pseudos;
  bool pruned_prefs_ready = false;
  bool any_pruned_full_pref = false;
  bool has_any_local_reg = false;
  bool has_any_md_activity = false;

  bool ConflictP(int i, int j) const {
    if (conflict_words > 0) {
      return (conflict_bits[static_cast<size_t>(i) * conflict_words + (j >> 6)] &
              (uint64_t{1} << (j & 63))) != 0;
    }
    return conflicts[i * max_allocno + j] != 0;
  }
  void SetConflict(int i, int j) {
    if (conflict_words > 0) {
      conflict_bits[static_cast<size_t>(i) * conflict_words + (j >> 6)] |=
          (uint64_t{1} << (j & 63));
      return;
    }
    conflicts[i * max_allocno + j] = 1;
  }
};

struct SimResult {
  std::vector<int> allocno_hr;
  std::vector<int> reg_renumber;
  int primary_mismatches = 0;
  int secondary_mismatches = 0;
};

// Reusable scratch buffers for allocation-free repeated `SimulateGlobalAlloc`
// calls inside `SearchBestGlobalAllocOrder`.
struct GlobalAllocSimScratch {
  std::vector<int> reg_renumber;
  std::vector<int> local_reg_n_refs;
  std::vector<HardRegSet> hard_reg_conflicts;
  std::vector<HardRegSet> hard_reg_preferences;
  std::vector<HardRegSet> hard_reg_copy_preferences;
  std::vector<HardRegSet> hard_reg_full_preferences;
  std::vector<HardRegSet> regs_someone_prefers;
  std::vector<int> nonempty_pref_pos;
  std::vector<uint64_t> nonempty_pref_bits;
  std::vector<int> allocno_hr;
};

// Precompiled invariant per-instruction event tape derived solely from
// `ParsedGlobalAllocCfg::blocks` and `mips_cfg`, eliminating repeated AST
// traversals (`NoteStores`, `SingleSet`, `RegOverlapMentionedP`, MD scans, and
// `alloca` scans) across repeated `BuildGlobalAllocModel` calls.
struct CompiledGlobalAllocTape {
  struct RegEvent {
    int regno = -1;
    uint16_t mode_idx = 0;
  };
  struct StoreEvent {
    int regno = -1;
    uint16_t mode_idx = 0;
    int pref_src_regno = -1;
    uint16_t pref_src_mode_idx = 0;
    int16_t pref_offset = 0;
    uint8_t pref_copy = 0;
    uint8_t is_clobber = 0;
  };
  struct InsnSlice {
    uint32_t clobber_begin = 0;
    uint32_t clobber_end = 0;
    uint32_t reg_dead_begin = 0;
    uint32_t reg_dead_end = 0;
    uint32_t store_begin = 0;
    uint32_t store_end = 0;
    uint32_t par_out_death_begin = 0;
    uint32_t par_out_death_end = 0;
    uint32_t unused_death_begin = 0;
    uint32_t unused_death_end = 0;
    uint8_t touches_md_non_call = 0;
  };
  struct ExpandPrefPair {
    int dst_regno = -1;
    int dead_regno = -1;
    uint8_t is_copy = 0;
  };
  struct ModeInfo {
    RegModeInfo mode;
    HardRegSet mode_ok;
    uint8_t uniform_nregs_1 = 1;
    std::array<uint8_t, kFirstPseudoRegister> nregs_by_hr{};
  };
  struct BlockTape {
    std::vector<InsnSlice> insns;
    std::vector<RegEvent> clobbers;
    std::vector<RegEvent> reg_deads;
    std::vector<StoreEvent> stores;
    std::vector<RegEvent> par_out_deaths;
    std::vector<RegEvent> unused_deaths;
    std::vector<ExpandPrefPair> expand_pref_pairs;
    HardRegSet hard_md_needs;
    std::vector<BlockMdPseudoNeed> md_pseudos;
    bool has_any_md_insn = false;
    bool calls_alloca = false;
  };

  bool valid = false;
  bool calls_alloca = false;
  MipsTargetConfig mips_cfg;
  std::vector<ModeInfo> mode_table;
  std::vector<BlockTape> blocks;
};

// Pre-parsed CFG instruction representation cached across repeated
// `BuildGlobalAllocModel` calls on an unchanging RTL CFG (eliminating redundant
// `ParsePatternAndNotes` string parsing inside `InvertGlobalAlloc`).
struct ParsedGlobalAllocCfg {
  struct BlockInsns {
    std::vector<RtlPatternAndNotes> out_insns;
    std::vector<bool> out_valid;
    std::vector<RtlPatternAndNotes> live_insns;
    std::vector<bool> live_valid;
    HardRegSet block_regs_ever_live;
    std::vector<std::vector<int>> block_non_move_read_pseudo_groups;
    std::vector<std::vector<uint8_t>> block_non_move_read_pseudo_const_masks;
    absl::btree_map<int, int64_t> block_const_int_equiv_values;
  };
  std::vector<BlockInsns> blocks;
  std::vector<uint8_t> reachable_blocks;
  HardRegSet regs_ever_live;
  std::vector<std::vector<int>> non_move_read_pseudo_groups;
  // Parallel per-use bitmask of MIPS `CONST_OK_FOR_LETTER_P` immediate
  // intervals (`config/mips/mips.h:1507-1525`, `config/mips/mips.md`) accepted
  // at each read operand in `non_move_read_pseudo_groups`:
  //   bit 0 (`0x01`): `c == 0` (`'J'`)
  //   bit 1 (`0x02`): `c in [1, 32767]`
  //   bit 2 (`0x04`): `c in [-32768, -1]` (`'I'` = `0x07`)
  //   bit 3 (`0x08`): `c in [32768, 65535]` (`'K'` = `0x0b`)
  //   bit 4 (`0x10`): `c < -32768 || c > 65535` (direct `movsi`/`movdi` reg RHS)
  std::vector<std::vector<uint8_t>> non_move_read_pseudo_const_masks;
  // Maps pseudos carrying `(REG_EQUIV (const_int C))` (`reload1.c:550-573`) to
  // their exact constant value `C` for per-use constraint verification.
  absl::btree_map<int, int64_t> const_int_equiv_values;
  CompiledGlobalAllocTape compiled_tape;
};

ParsedGlobalAllocCfg ParseCfgForGlobalAllocModel(const RtlControlFlowGraph& out,
                                                 const RtlControlFlowGraph& liveness_cfg,
                                                 const MipsTargetConfig& mips_cfg,
                                                 const HardRegSet& scratch_hard_regs);

// Builds a `ParsedGlobalAllocCfg` directly from already-parsed `live_blocks`
// (when `out` and `liveness_cfg` share identical block instructions, avoiding
// redundant `ParsePatternAndNotes` string parsing inside `InvertAlterReg`).
ParsedGlobalAllocCfg BuildParsedGlobalAllocCfgFromPreParsed(
    const RtlControlFlowGraph& liveness_cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& live_blocks,
    const std::vector<std::vector<uint8_t>>& live_valid, const MipsTargetConfig& mips_cfg,
    const HardRegSet& scratch_hard_regs);

// Recomputes `regs_ever_live` and `non_move_read_pseudo_groups` on an already-
// parsed `ParsedGlobalAllocCfg` after in-place AST mutations that preserve CFG
// reachability. When `compile_tape` is false, invalidates `compiled_tape`
// without recompiling the whole CFG (useful when callers may not invoke
// `BuildGlobalAllocModel` on the mutated cache).
void RecomputeParsedGlobalAllocCfgSummaries(const MipsTargetConfig& mips_cfg,
                                            const HardRegSet& scratch_hard_regs,
                                            ParsedGlobalAllocCfg* parsed_cfg,
                                            bool compile_tape = true);

// Incrementally recomputes block `block_idx`'s `regs_ever_live`,
// `non_move_read_pseudo_groups`, and (when `compiled_tape` is valid for
// `mips_cfg`) `compiled_tape.blocks[block_idx]` after an in-place mutation
// restricted to block `block_idx`, yielding bit-identical summaries and tape
// to `RecomputeParsedGlobalAllocCfgSummaries` in O(|insns in block_idx|).
void RecomputeParsedGlobalAllocCfgBlock(size_t block_idx, const MipsTargetConfig& mips_cfg,
                                        const HardRegSet& scratch_hard_regs,
                                        ParsedGlobalAllocCfg* parsed_cfg);

// Simulates GCC 2.7.2 `global.c:834-886` (`prune_preferences`) +
// `global.c:904-1195` (`find_reg`, scanning hard registers in natural MIPS
// order `0 .. 67` because `REG_ALLOC_ORDER` is undefined on MIPS at
// `global.c:964-990, 1107-1118`) and, when `simulate_reload_spills` is true,
// the subsequent `reload()` GR/MD `spill_hard_reg` + `retry_global_alloc` pass
// (`global.c:580, 1203`, `reload1.c:709, 1611, 3445`). Pure forward callers
// build `m` with an empty `greg_cfg` (`target_hr[a] == -1` for all allocnos).
SimResult SimulateGlobalAlloc(const GlobalAllocModel& m, const std::vector<int>& order,
                              bool simulate_reload_spills = true,
                              GlobalAllocSimScratch* scratch = nullptr);

// Fast score-only simulation reusing `scratch` (zero heap allocations per call)
// for inner hill-climbing loops in `SearchBestGlobalAllocOrder`.
std::pair<int, int> SimulateGlobalAllocScoreOnly(const GlobalAllocModel& m,
                                                 const std::vector<int>& order,
                                                 GlobalAllocSimScratch* scratch,
                                                 bool simulate_reload_spills = true);

// Mirrors `global.c:834-863` (`prune_preferences`) and `global.c:1551-1618`
// (`set_preference`): returns true iff at least one hard-register bit that
// local-allocated pseudo `p_loc` (assigned `hr_loc`) can inject into `allocno`
// survives `prune_preferences` in `pruned_hard_reg_preferences[allocno]` or
// `pruned_hard_reg_full_preferences[allocno]`. When `allocno` conflicts with
// `hr_loc` (e.g., a live base pointer in `(set local (mem global))`), or when
// `hr_loc` is fixed / call-clobbered across a call / outside `pref_class`,
// `prune_preferences` clears the bit before `find_reg` and
// `regs_someone_prefers` ever consult it.
bool HasSurvivingLocalPreference(const GlobalAllocModel& m, int allocno, int p_loc, int hr_loc);

// Returns allocnos sorted in GCC `global.c:589-610` (`allocno_compare`) order
// (decreasing priority, breaking ties by ascending allocno index).
std::vector<int> SortAllocnoOrder(const GlobalAllocModel& m);

// Builds the deterministic `GlobalAllocModel` mirroring `global.c:277-524`
// (`global_alloc`), `global.c:614-775` (`global_conflicts`),
// `global.c:1535-1605` (`set_preference`), and `global.c:781-824`
// (`expand_preferences`). Pure forward callers pass an empty `greg_cfg` so
// `target_hr` stays `-1` (zero target peeking).
GlobalAllocModel BuildGlobalAllocModel(
    const RtlControlFlowGraph& out, const RtlControlFlowGraph& liveness_cfg,
    const RtlControlFlowGraph& greg_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_map<int, PseudoLivenessSummary>& pseudo_summaries,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    const absl::btree_map<int, PseudoRegClassChoice>& float_pseudo_reg_classes,
    const HardRegSet& scratch_hard_regs, const ParsedGlobalAllocCfg* parsed_cache = nullptr);

}  // namespace rom_nom_nom::lifter

#endif  // ROM_NOM_NOM_LIFTER_GLOBAL_ALLOC_MODEL_H_
