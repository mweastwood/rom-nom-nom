#ifndef CORE_RTL_CFG_H_
#define CORE_RTL_CFG_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "core/mips.h"
#include "core/rtl_expr.h"

namespace rom_nom_nom {

// KMC GCC 2.7.2 MIPS register numbering constants (`config/mips/mips.h` & `rtl.h`).
inline constexpr int kMipsStatusRegnum = 67;             // `ST_REG_FIRST` (`$fcr31`)
inline constexpr int kMipsFirstPseudoRegister = 68;      // `FIRST_PSEUDO_REGISTER`
inline constexpr int kMipsFirstVirtualRegister = 68;     // `FIRST_VIRTUAL_REGISTER`
inline constexpr int kMipsLastVirtualRegister = 71;      // `LAST_VIRTUAL_REGISTER`
inline constexpr int kMipsFirstUserPseudoRegister = 72;  // `LAST_VIRTUAL_REGISTER + 1`

// Frame parameters recovered by `InvertFunctionPrologueEpilogue` for
// `mips.c:function_prologue` and `mips.c:function_epilogue`.
struct PrologueEpilogueFrameSpec {
  int var_size = 0;
  uint32_t saved_gpr_mask = 0;
  uint32_t saved_fpr_mask = 0;

  bool operator==(const PrologueEpilogueFrameSpec& other) const {
    return var_size == other.var_size && saved_gpr_mask == other.saved_gpr_mask &&
           saved_fpr_mask == other.saved_fpr_mask;
  }
  bool operator!=(const PrologueEpilogueFrameSpec& other) const { return !(*this == other); }
};

// Module-level compiler and assembler flag profile (e.g., from `config/<game>.textproto`
// or compilation trace invocation). Carries zero per-function oracle state.
struct CompilationProfile {
  int optimize_level = 2;
  std::vector<std::string> c_flags;
  absl::flat_hash_map<std::string, uint32_t> gp_symbol_sizes;

  bool operator==(const CompilationProfile& other) const {
    return optimize_level == other.optimize_level && c_flags == other.c_flags &&
           gp_symbol_sizes == other.gp_symbol_sizes;
  }
  bool operator!=(const CompilationProfile& other) const { return !(*this == other); }
};

// Stage 0 relocation kinds produced by GAS 2.6 (`fixS`) or object-file readers.
enum class Stage0RelocKind {
  kMips26,       // R_MIPS_26 (`jal` / external `j`)
  kMipsHi16,     // R_MIPS_HI16 (`lui %hi(sym + addend)`)
  kMipsLo16,     // R_MIPS_LO16 (`addiu` / load / store `%lo(sym + addend)`)
  kMipsGpRel16,  // R_MIPS_GPREL16 (`$gp`-relative small data)
  kMips32,       // R_MIPS_32 (`.word` data / jump-table entries)
  kMipsLiteral,  // R_MIPS_LITERAL (`.lit4` / `.lit8` float literal section)
};

// Relocation targeting a 32-bit instruction word in `Stage0FunctionInput::machine_words`.
struct Stage0Relocation {
  size_t word_index = 0;
  Stage0RelocKind kind = Stage0RelocKind::kMips32;
  std::string symbol_name;
  int64_t addend = 0;

  bool operator==(const Stage0Relocation& other) const {
    return word_index == other.word_index && kind == other.kind &&
           symbol_name == other.symbol_name && addend == other.addend;
  }
  bool operator!=(const Stage0Relocation& other) const { return !(*this == other); }
};

// `.rodata`/`.rdata` switch jump table referencing word indices in `.text`.
struct Stage0JumpTable {
  std::string label_name;
  std::vector<size_t> target_word_indices;
  uint32_t table_vram = 0;

  bool operator==(const Stage0JumpTable& other) const {
    return label_name == other.label_name && target_word_indices == other.target_word_indices &&
           table_vram == other.table_vram;
  }
  bool operator!=(const Stage0JumpTable& other) const { return !(*this == other); }
};

// Resolved `.rodata` switch jump table mapping its `.text` table-reference token
// (e.g., `"L100000"`) to the ordered target local-label tokens (`"L2"`, `"L5"`, ...).
struct Stage0ResolvedJumpTable {
  std::string table_label_token;
  std::vector<std::string> target_labels;
};

// Constant-pool entry in `.rdata`/`.rodata`/`.sdata`/`.lit4`/`.lit8` (e.g., `$LC*` or
// `li.s`/`li.d`).
struct Stage0ConstantPoolEntry {
  std::string label_name;
  std::string section_name;
  size_t byte_size = 0;
  std::vector<uint32_t> words;
  uint32_t entry_vram = 0;

  bool operator==(const Stage0ConstantPoolEntry& other) const {
    return label_name == other.label_name && section_name == other.section_name &&
           byte_size == other.byte_size && words == other.words && entry_vram == other.entry_vram;
  }
  bool operator!=(const Stage0ConstantPoolEntry& other) const { return !(*this == other); }
};

// Full Stage 0 function input supporting both relocatable `.o` compilation traces
// and linked N64 ROM binaries (`base_vram` + `vram_to_symbol` + `.rodata` slices).
struct Stage0FunctionInput {
  std::vector<uint32_t> machine_words;
  uint32_t base_vram = 0;
  std::vector<Stage0Relocation> relocations;
  std::vector<Stage0JumpTable> jump_tables;
  std::vector<Stage0ConstantPoolEntry> constant_pool;
  absl::flat_hash_map<uint32_t, std::string> vram_to_symbol;
  absl::flat_hash_map<uint32_t, uint32_t> vram_to_symbol_size;
  uint32_t gp_vram = 0;
  CompilationProfile profile;

  bool operator==(const Stage0FunctionInput& other) const {
    return machine_words == other.machine_words && base_vram == other.base_vram &&
           relocations == other.relocations && jump_tables == other.jump_tables &&
           constant_pool == other.constant_pool && vram_to_symbol == other.vram_to_symbol &&
           vram_to_symbol_size == other.vram_to_symbol_size && gp_vram == other.gp_vram &&
           profile == other.profile;
  }
  bool operator!=(const Stage0FunctionInput& other) const { return !(*this == other); }
};

// Pre-substitution arguments `(target_expr, from_reg, to_expr)` recovered by
// `InvertSubst` for `combine.c:subst`.
struct SubstInverseSpec {
  std::string target_expr;
  std::string from_reg;
  std::string to_expr;

  bool operator==(const SubstInverseSpec& other) const {
    return target_expr == other.target_expr && from_reg == other.from_reg &&
           to_expr == other.to_expr;
  }
  bool operator!=(const SubstInverseSpec& other) const { return !(*this == other); }
};

using SubstPreImage = SubstInverseSpec;

// Identifies each RTL dump pass emitted by KMC GCC 2.7.2 (`toplev.c:rest_of_compilation`)
// when invoked with `-da`, ordered chronologically along the forward compilation pipeline.
enum class RtlPassKind {
  kRtl,      // .rtl     - Initial RTL generation (stmt.c / expr.c)
  kJump,     // .jump    - First jump optimization pass (jump.c)
  kCse,      // .cse     - First common subexpression elimination pass (cse.c)
  kLoop,     // .loop    - Loop optimization pass (loop.c)
  kCse2,     // .cse2    - Second CSE pass (cse.c)
  kFlow,     // .flow    - Dataflow and life analysis pass (flow.c)
  kCombine,  // .combine - Instruction combination pass (combine.c)
  kSched,    // .sched   - Pre-allocation instruction scheduling pass (sched.c)
  kLreg,     // .lreg    - Local register allocation pass (local-alloc.c)
  kGreg,     // .greg    - Global register allocation & reload pass (global.c / reload1.c)
  kSched2,   // .sched2  - Post-reload instruction scheduling pass (sched.c)
  kJump2,    // .jump2   - Post-reload jump optimization pass (jump.c)
  kDbr,      // .dbr     - Delayed-branch scheduling pass (reorg.c)
};

// Returns the ordered list of all RTL passes in GCC 2.7.2's compilation pipeline.
absl::Span<const RtlPassKind> AllRtlPasses();

// Returns the file extension (including leading dot, e.g. `".rtl"`, `".dbr"`) for `pass`.
std::string_view RtlPassExtension(RtlPassKind pass);

// Identifies which GCC 2.7.2 `mips.md` pattern or `gas` macro expansion produced an `RtlInsn`.
enum class RtlFusedIdiomKind {
  kSingleInstruction,
  kMulSi3,
  kFloatSiSf2,
  kFloatSiDf2,
  kFixTruncSfSi2,
  kFixTruncDfSi2,
  kMove2Words,
  kMovstrsiBlockMove,
  kGasFloatImmediate,
  kGasMagicMultiplier,
  kGasAddressHiLo,
  kGasSymbolIndexedAccess,
  kGasSymbolDirectAccess,
  kDivisionWithTrap,
  kSplitLargeIntHiLo,
};

// Identifies GCC 2.7.2 loop marker `NOTE` kinds (`rtl.h:NOTE_INSN_LOOP_*`).
enum class RtlLoopNoteKind {
  kLoopBeg,   // NOTE_INSN_LOOP_BEG
  kLoopVtop,  // NOTE_INSN_LOOP_VTOP
  kLoopCont,  // NOTE_INSN_LOOP_CONT
  kLoopEnd,   // NOTE_INSN_LOOP_END
};

std::optional<RtlLoopNoteKind> ParseRtlLoopNoteKind(std::string_view pattern_or_note_name);
std::string_view RtlLoopNoteKindToName(RtlLoopNoteKind kind);
std::string_view RtlLoopNoteKindToSexpr(RtlLoopNoteKind kind);

// Represents a single atomic RTL instruction in the RTL Control Flow Graph.
// Preserves both the canonical GCC 2.7.2 RTL pattern and the underlying machine instruction span
// (including symbol relocations, register operands, and immediate values).
struct RtlInsn {
  std::string canonical_pattern;
  std::string rtl_sexpr_pattern;
  RtlFusedIdiomKind idiom_kind = RtlFusedIdiomKind::kSingleInstruction;
  uint32_t vram = 0;
  bool is_prologue_insn = false;
  bool is_synthetic_rtl_expansion = false;
  std::optional<RtlLoopNoteKind> loop_note_kind;
  bool has_explicit_call_fusage = false;
  std::vector<RtlExpr> call_fusage;
  std::vector<Instruction> machine_instructions;

  // Parses the core instruction pattern (stripping any trailing `REG_NOTES`)
  // into a structured `RtlExpr`.
  absl::StatusOr<RtlExpr> ParseExpr() const;

  // Parses both the core instruction pattern, any trailing `REG_NOTES`, and
  // any explicit `call_fusage`.
  absl::StatusOr<RtlPatternAndNotes> ParseExprAndNotes() const;

  // Updates `canonical_pattern` from a structured `RtlExpr` and optional
  // `REG_NOTES` list.
  void SetFromExpr(const RtlExpr& expr, absl::Span<const RtlRegNote> notes = {});
  void SetFromExprAndNotes(const RtlPatternAndNotes& expr_and_notes);
};

// Represents a basic block in Reverse-Post-Order (RPO) in the `RtlControlFlowGraph`.
struct RtlBasicBlock {
  uint32_t id = 0;
  uint32_t start_vram = 0;
  uint32_t end_vram = 0;
  std::vector<RtlInsn> rtl_insns;
  std::vector<std::string> instructions;
  std::vector<size_t> successors;
  std::vector<size_t> predecessors;
  std::vector<size_t> addr_vec_targets;
  bool has_label = false;
  bool has_trailing_barrier = false;
  bool has_unreachable_entry_label = false;

  void AddInsn(RtlInsn insn) {
    if (!insn.loop_note_kind.has_value()) {
      insn.loop_note_kind = ParseRtlLoopNoteKind(insn.canonical_pattern);
    }
    instructions.push_back(insn.canonical_pattern);
    rtl_insns.push_back(std::move(insn));
  }

  void AddPatternOnly(std::string pattern) {
    RtlInsn insn;
    insn.canonical_pattern = pattern;
    insn.is_synthetic_rtl_expansion = true;
    insn.loop_note_kind = ParseRtlLoopNoteKind(pattern);
    rtl_insns.push_back(std::move(insn));
    instructions.push_back(std::move(pattern));
  }

  void AddLoopNote(RtlLoopNoteKind kind) {
    RtlInsn insn;
    insn.canonical_pattern = std::string(RtlLoopNoteKindToSexpr(kind));
    insn.is_synthetic_rtl_expansion = true;
    insn.loop_note_kind = kind;
    instructions.push_back(insn.canonical_pattern);
    rtl_insns.push_back(std::move(insn));
  }

  bool HasLoopNotes() const;
  std::vector<RtlLoopNoteKind> LoopNotes() const;

  // Synchronizes `rtl_insns` with `instructions` while preserving existing `machine_instructions`
  // payloads and `RtlInsn` metadata.
  void SyncRtlInsnsFromInstructions();
};

// Result of comparing an actual `RtlControlFlowGraph` against an expected GCC 2.7.2 RTL pass dump.
struct RtlCfgPassComparison {
  bool pass_present = false;
  bool block_count_matches = false;
  bool successors_match = false;
  bool insn_counts_match = false;
  bool instructions_match = false;
  bool loop_notes_match = false;
  bool call_fusage_match = false;
  bool pointer_regnos_match = false;
  size_t actual_block_count = 0;
  size_t expected_block_count = 0;
  size_t actual_insn_count = 0;
  size_t expected_insn_count = 0;
  std::string mismatch_detail;

  // Returns true if basic block count, RPO successor edges, and per-block instruction counts match.
  bool MatchesTopologyAndInsnCounts() const {
    return pass_present && block_count_matches && successors_match && insn_counts_match;
  }

  // Returns true if topology, instruction counts, every instruction pattern string, loop notes,
  // explicit CALL_INSN_FUNCTION_USAGE metadata, and sideband pointer_regnos match verbatim.
  bool MatchesExactly() const {
    return pass_present && block_count_matches && successors_match && insn_counts_match &&
           instructions_match && loop_notes_match && call_fusage_match && pointer_regnos_match;
  }
};

// Per-loop sideband metadata reconstructed by InverseScanLoop.
struct RtlLoopInfo {
  int header_label_id = -1;
  int latch_block_id = -1;
  int preheader_block_id = -1;
  std::vector<int> body_block_ids;
  std::vector<int> hoisted_invariant_regnos;

  bool operator==(const RtlLoopInfo& other) const {
    return header_label_id == other.header_label_id && latch_block_id == other.latch_block_id &&
           preheader_block_id == other.preheader_block_id &&
           body_block_ids == other.body_block_ids &&
           hoisted_invariant_regnos == other.hoisted_invariant_regnos;
  }
  bool operator!=(const RtlLoopInfo& other) const { return !(*this == other); }
};

// Spill slot descriptor recovered by InverseReload.
struct RtlSpillSlotInfo {
  int frame_offset = 0;
  int byte_size = 4;
  int recovered_pseudo_regno = -1;
  RtlMachineMode mode = RtlMachineMode::kSI;

  bool operator==(const RtlSpillSlotInfo& other) const {
    return frame_offset == other.frame_offset && byte_size == other.byte_size &&
           recovered_pseudo_regno == other.recovered_pseudo_regno && mode == other.mode;
  }
  bool operator!=(const RtlSpillSlotInfo& other) const { return !(*this == other); }
};

// Argument register-passing descriptor consumed by `mips.c:mips_expand_prologue`
// prior to `sched2` when a function is variadic (`...`) or passes `< 4`-byte
// structs/unions by value in registers.
enum class MipsPrologueArgKind {
  kGeneralWord,
  kInt64,
  kFloat32,
  kFloat64,
  kStructOrUnion,
};

struct MipsPrologueArgSpec {
  MipsPrologueArgKind kind = MipsPrologueArgKind::kGeneralWord;
  int byte_size = 4;
  int align_bits = 32;
  int gcc_mode = 4;

  bool operator==(const MipsPrologueArgSpec& other) const {
    return kind == other.kind && byte_size == other.byte_size && align_bits == other.align_bits &&
           gcc_mode == other.gcc_mode;
  }
  bool operator!=(const MipsPrologueArgSpec& other) const { return !(*this == other); }
};

// Explicit representation of the GCC 2.7.2 global side-band arrays that
// accompany an RTL instruction stream between optimization stages.
struct RtlSidebandState {
  // Next available pseudo-register number (`max_regno` in GCC).
  int max_regno = kMipsFirstPseudoRegister;

  // Pseudo-register -> hard-register assignment map (`reg_renumber` in GCC).
  // Unallocated pseudos map to -1 or are absent.
  absl::flat_hash_map<int, int> reg_renumber;

  // Per-register flow analysis statistics (`reg_n_refs`, `reg_n_sets`,
  // `reg_n_deaths`, `reg_live_length`, `reg_n_calls_crossed` in GCC).
  absl::flat_hash_map<int, int> reg_n_refs;
  absl::flat_hash_map<int, int> reg_n_sets;
  absl::flat_hash_map<int, int> reg_n_deaths;
  absl::flat_hash_map<int, int> reg_live_length;
  absl::flat_hash_map<int, int> reg_n_calls_crossed;

  // Per-basic-block live-in register sets (`basic_block_live_at_start`).
  // Keyed by basic block index (`0 .. rpo_blocks.size() - 1`).
  absl::flat_hash_map<int, absl::flat_hash_set<int>> basic_block_live_at_start;

  // Stack frame and prologue/epilogue metadata (`frame_offset`, leaf status,
  // saved general/FP registers, epilogue delay list).
  int frame_size_bytes = 0;
  int outgoing_args_size = 0;
  bool is_leaf_function = false;
  bool frame_pointer_needed = false;
  std::vector<int> saved_gpr_regnos;
  std::vector<int> saved_fpr_regnos;
  std::optional<std::string> epilogue_delay_pattern;

  // Pre-`sched2` argument metadata consumed by `mips_expand_prologue` when
  // `is_variadic` is true or a `< 4`-byte struct/union is passed by value.
  bool is_variadic = false;
  bool returns_aggregate_in_memory = false;
  std::vector<MipsPrologueArgSpec> prologue_args;

  // Spill slots recovered by InverseReload.
  std::vector<RtlSpillSlotInfo> spill_slots;

  // Natural loop metadata recovered by InverseScanLoop.
  std::vector<RtlLoopInfo> loops;

  // Function-scoped `.rdata`/`.rodata`/`.sdata` constant-pool entries (`$LC*`)
  // carried alongside `/u` `SYMBOL_REF`s (`CONSTANT_POOL_ADDRESS_P`).
  std::vector<Stage0ConstantPoolEntry> constant_pool;

  // Sorted pseudo-register numbers (`>= kMipsFirstPseudoRegister`) marked with
  // `REGNO_POINTER_FLAG` (`mark_reg_pointer` in `emit-rtl.c`).
  std::vector<int> pointer_regnos;

  // Tracks whether atomic `cse_main` altered jumps (`tem != 0` in `toplev.c`)
  // so the subsequent `jump_optimize` sub-boundary reproduces `toplev.c`'s
  // exact gating (`if (tem || optimize > 1)` in `cse1`, `if (tem)` in `cse2`).
  bool cse_jumps_altered = false;

  bool operator==(const RtlSidebandState& other) const {
    return max_regno == other.max_regno && reg_renumber == other.reg_renumber &&
           reg_n_refs == other.reg_n_refs && reg_n_sets == other.reg_n_sets &&
           reg_n_deaths == other.reg_n_deaths && reg_live_length == other.reg_live_length &&
           reg_n_calls_crossed == other.reg_n_calls_crossed &&
           basic_block_live_at_start == other.basic_block_live_at_start &&
           frame_size_bytes == other.frame_size_bytes &&
           outgoing_args_size == other.outgoing_args_size &&
           is_leaf_function == other.is_leaf_function &&
           frame_pointer_needed == other.frame_pointer_needed &&
           saved_gpr_regnos == other.saved_gpr_regnos &&
           saved_fpr_regnos == other.saved_fpr_regnos &&
           epilogue_delay_pattern == other.epilogue_delay_pattern &&
           is_variadic == other.is_variadic &&
           returns_aggregate_in_memory == other.returns_aggregate_in_memory &&
           prologue_args == other.prologue_args && spill_slots == other.spill_slots &&
           loops == other.loops && constant_pool == other.constant_pool &&
           pointer_regnos == other.pointer_regnos && cse_jumps_altered == other.cse_jumps_altered;
  }
  bool operator!=(const RtlSidebandState& other) const { return !(*this == other); }
};

// First-class Reverse-Post-Order (RPO) RTL Control Flow Graph representation shared across `core/`,
// `lifter/`, and `gcc_harness/`.
struct RtlControlFlowGraph {
  RtlPassKind pass = RtlPassKind::kDbr;
  std::vector<RtlBasicBlock> rpo_blocks;
  RtlSidebandState sideband;

  // Semantic recovery metadata populated across Track B (`Stages 0..12`) and consumed by Stage 13
  // (`InverseRtlToCAstStage`).
  bool has_explicit_trailing_void_return = false;
  size_t local_alloc_pseudo_reg_count = 0;
  size_t global_alloc_pseudo_reg_count = 0;

  size_t BlockCount() const { return rpo_blocks.size(); }

  size_t TotalInsnCount() const {
    size_t total = 0;
    for (const auto& blk : rpo_blocks) {
      total += blk.instructions.size();
    }
    return total;
  }

  // Returns the total number of preserved `Instruction` objects across all `RtlInsn`s in
  // `rpo_blocks`.
  size_t TotalMachineInsnCount() const {
    size_t total = 0;
    for (const auto& blk : rpo_blocks) {
      for (const auto& rinsn : blk.rtl_insns) {
        total += rinsn.machine_instructions.size();
      }
    }
    return total;
  }

  // Synchronizes `rtl_insns` with `instructions` across all `rpo_blocks` and preserves all real
  // `machine_instructions` from `prev_blocks` even when blocks were split or reconstructed.
  void SyncAllBlocksPreservingMachineInsns(const std::vector<RtlBasicBlock>& prev_blocks = {});

  // Compares `this` against `expected` for RPO block count, successor edges, and instruction count.
  RtlCfgPassComparison CompareAgainst(const RtlControlFlowGraph& expected) const;

  // Strictly opt-in `.00.rtl` (Stage 13) comparator enforcing order-preserving
  // (strictly increasing) user pseudo-register alpha-equivalence (`regno >= 72`).
  // Never weakens or replaces `CompareAgainst` for Stages 0..12.
  RtlCfgPassComparison CompareAgainstAlphaEquivalent(const RtlControlFlowGraph& expected) const;

  // Formats a human-readable multi-line summary of all RPO basic blocks, successor edges, and
  // instruction patterns (`"B0 (-> [1]): pat1 ; pat2\n..."`).
  std::string FormatSummary() const;
};

using RtlCfgBlock = RtlBasicBlock;
using RtlCanonicalCfg = RtlControlFlowGraph;

// Collapses whitespace in a raw RTL pattern string while preserving all tokens verbatim.
std::string CanonicalizeRtlPattern(std::string_view pattern);

// Returns a copy of `cfg` in which the sorted set of referenced user pseudo-registers
// (`regno >= kMipsFirstUserPseudoRegister`, excluding `argp`) `{p_0 < p_1 < ... < p_{m-1}}` is
// mapped strictly monotonically onto `{72, 73, ..., 72 + m - 1}` across instruction patterns,
// `REG_NOTES`, and `call_fusage`. Hard registers (`0..67`), `argp`, and virtual registers
// (`68..71`) are never renamed. `sideband.pointer_regnos` preserves virtual registers (`68..71`)
// verbatim, maps referenced user pseudos via the same bijection, and drops unreferenced dead
// user-pseudo entries (`>= 72`).
RtlControlFlowGraph CanonicalizeUserPseudosOrderPreserving(
    const RtlControlFlowGraph& cfg, absl::flat_hash_map<int, int>* out_reg_map = nullptr);

// Strictly opt-in `.00.rtl` order-preserving pseudo-register alpha-equivalence comparator:
// enforces exact identity on CFG topology (`rpo_blocks`, `successors`, `addr_vec_targets`,
// `has_label`, `has_trailing_barrier`), loop notes, `call_fusage`, opcodes, modes, flags,
// constants, canonical labels, hard registers (`0..67`), `argp`, virtual registers (`68..71`),
// and a strictly increasing bijection over referenced user pseudos (`>= 72`) and their induced
// `sideband.pointer_regnos` membership.
RtlCfgPassComparison CompareRtlCfgsOrderPreservingAlphaEquiv(const RtlControlFlowGraph& actual,
                                                             const RtlControlFlowGraph& expected);

// Recomputes Reverse Post-Order (RPO) from entry block 0, prunes unreachable blocks, and updates
// `id`, `successors`, and `predecessors` across `cfg->rpo_blocks`.
void RecomputeRtlCfgRpo(RtlControlFlowGraph* cfg);

}  // namespace rom_nom_nom

#endif  // CORE_RTL_CFG_H_
