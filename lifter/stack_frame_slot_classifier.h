#ifndef ROM_NOM_NOM_LIFTER_STACK_FRAME_SLOT_CLASSIFIER_H_
#define ROM_NOM_NOM_LIFTER_STACK_FRAME_SLOT_CLASSIFIER_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/types/span.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"

namespace rom_nom_nom::lifter {

// MIPS prologue/epilogue large-frame scratch temporaries
// (`config/mips/mips.h:1221-1222`, `config/mips/mips.c:4639-4676, 4750-4773`).
inline constexpr int kMipsTemp1Regno = 12;  // `$t4`
inline constexpr int kMipsTemp2Regno = 13;  // `$t5`

// GCC 2.7.2 MIPS `BIGGEST_ALIGNMENT` in bytes (`config/mips/mips.h:1080`,
// `BIGGEST_ALIGNMENT = 64` bits = 8 bytes). Both `reload1.c:2352, 2384`
// (`alter_reg` calling `assign_stack_local(..., -1)`, `function.c:682-686`) and
// `reload1.c:663` (`assign_stack_local(BLKmode, 0, 0)` before
// `setup_save_areas`, `function.c:679-680`) align spill-slot buckets to 8 bytes.
inline constexpr int64_t kMipsSpillSlotBucketBytes = 8;

// Byte interval `[offset, offset + byte_size)` for a stack-frame slot relative
// to the active frame elimination register (`$sp` = 29 or `$fp` = 30).
struct StackSlotBound {
  int64_t offset = 0;
  int byte_size = 0;

  bool operator==(const StackSlotBound& other) const {
    return offset == other.offset && byte_size == other.byte_size;
  }
  bool operator!=(const StackSlotBound& other) const { return !(*this == other); }
};

// High-level stack-frame region classification within a MIPS O32/N32 frame.
enum class StackFrameSlotKind {
  kUnknown,
  kOutgoingArg,
  kCallerSave,
  kSpillOrLocal,
};

// Returns the byte width of `mode` under GCC 2.7.2 MIPS (`machmode.def`).
int StackSlotModeByteSize(RtlMachineMode mode);

// Mirrors GCC 2.7.2 `HARD_REGNO_NREGS(regno, mode)`
// (`config/mips/mips.h:1255-1258`).
int StackSlotHardRegNregs(int regno, RtlMachineMode mode, bool gp64, bool fp64);

// Returns true for MIPS hard registers eligible for `caller-save.c`
// (`call_used_regs[hr] && !call_fixed_regs[hr]`, `config/mips/mips.h:1186-1210`,
// `caller-save.c:456`): `$2..$15`, `$24..$25`, and `$f0..$f19` (`32..51`).
bool IsMipsCallerSavableHardReg(int hr);

// Mirrors `global.c:917-988` (`find_reg`), `local-alloc.c:2158-2182`
// (`find_free_reg`), `reload1.c:3681-3712` (`order_regs_for_reload`), and
// `config/mips/mips.h:1255-1273` (`HARD_REGNO_NREGS`, `HARD_REGNO_MODE_OK`):
// returns true when at least one callee-saved register in `mode`'s primary
// MIPS register bank (`$s0..$s7` for GPR modes with even pairs for `!gp64`
// `DImode`; `$f20..$f30` even pairs for FP modes) has all of its word bits
// clear in `used_hard_regs_mask`.
bool HasUnusedMipsCalleeSavedRegForMode(RtlMachineMode mode, bool gp64, bool fp64,
                                        uint64_t used_hard_regs_mask);

// Mirrors GCC 2.7.2 `calls.c:855-888` (`returns_twice`): returns true when
// `pat` calls a `setjmp`/`vfork`-family function (`global.c:388` leaves
// call-crossing pseudos unallocated even when callee-saved regs are unused).
bool IsMipsReturnsTwiceCallPattern(const RtlExpr& pat);

// Extracts the constant byte offset `off` from `base_reg` or
// `(plus base_reg (const_int off))` (`base_reg` must not be `argp`).
std::optional<int64_t> ExtractStackBaseOffset(const RtlExpr& addr, int base_regno);

// Extracts a non-volatile scalar stack `MEM` (`QI`/`HI`/`SI`/`SF`/`DI`/`DF`)
// anchored at `expected_base_reg` (bare register or `(plus base const_int)`),
// rejecting `argp` and (unless `allow_negative` is true) negative offsets.
bool ExtractNonVolatileStackMem(const RtlExpr& mem, int expected_base_reg, int64_t* out_off,
                                int64_t* out_sz, bool allow_negative = false);

// Extracts a non-volatile scalar stack `MEM` (`QI`/`HI`/`SI`/`SF`/`DI`/`DF`)
// anchored at `$sp` (`29`) or `$fp` (`30`) with non-negative offset.
bool ExtractStackBaseDispMem(const RtlExpr& mem, int* out_base, int64_t* out_off, int64_t* out_sz);

// Returns true for MIPS O32/N32 callee-saved GPRs (`$16..$23`, `$fp=30`,
// `$ra=31`) and callee-saved FPRs (`$f20..$f31`, regnos `52..63`).
bool IsCalleeSavedPrologueReg(int regno);

// Matches a single-instruction constant load or second-half `ori` low-16-bit
// merge into `temp_regno` (`kMipsTemp1Regno` / `kMipsTemp2Regno`) emitted by
// MIPS large-frame prologues (`config/mips/mips.c:4662, 4773, 5032`).
bool MatchLargeFrameTempConstLoad(const RtlExpr& pat, int temp_regno, bool* is_ior_lo,
                                  int64_t* out_val);

// Matches a small-frame `$sp` decrement (`$sp = $sp - tsize` or
// `$sp = $sp + (-tsize)` with `tsize > 0`; `config/mips/mips.c:5037-5041`).
bool IsSmallPrologueSpDecrement(const RtlExpr& pat, int* out_tsize = nullptr);

// Matches a large-frame `$sp` decrement (`$sp = $sp - $t4`;
// `config/mips/mips.c:5029-5042`).
bool IsLargePrologueSpDecrement(const RtlExpr& pat);

// Matches `save_restore_insns` large-frame `$t5` (`$13`) save-base setup
// (`$t5 = $t4 + $sp` or `$t5 = $t5 + $sp`, either operand order;
// `config/mips/mips.c:4644-4666, 4755-4777`).
bool IsLargePrologueT5BaseAdd(const RtlExpr& pat, bool has_t4, bool has_t5_const,
                              bool* used_t5_const);

// Matches a large-frame `$t5`-based callee-saved prologue store
// `(set (mem ($t5 | (plus $t5 disp))) (reg callee_saved))`.
bool IsPrologueT5CalleeSaveStore(const RtlExpr& pat, int* out_saved_reg);

// Matches a frame-pointer setup `(set (reg:M 30) (reg:M 29))`
// (`config/mips/mips.c:5049-5053`).
bool IsPrologueFpSetup(const RtlExpr& pat);

// Identifies both contiguous and `sched2`-interleaved MIPS small/large-frame
// prologue instruction indices in block 0 (`config/mips/mips.c:4614-4821,
// 5022-5053`).
absl::btree_set<size_t> CollectBlock0PrologueInsnIndices(
    absl::Span<const RtlPatternAndNotes> b0_parsed, bool gp64 = false, bool fp64 = false);

// Extracts the constant byte offset `>= min_offset` from an unflagged `SImode`
// MIPS frame-slot address anchored at `$fp` (when `frame_pointer_needed`) or
// `$sp`/`$fp` (when `!frame_pointer_needed`, covering both eliminated and
// un-eliminated stack slots).
std::optional<int64_t> ExtractMipsStackSlotOffset(const RtlExpr& addr, bool frame_pointer_needed,
                                                  int64_t min_offset);

// Rounds `offset` down to the nearest `kMipsSpillSlotBucketBytes` (8-byte)
// boundary relative to `frame_base` (`reload1.c:663`, `function.c:679-699`).
int64_t AlignDownToSpillBucket(int64_t offset, int64_t frame_base);

// Mirrors GCC 2.7.2 `reload1.c:2959-2969` (`eliminate_regs` `case SUBREG` on
// `BYTES_BIG_ENDIAN` MIPS): returns true iff a narrowed integral access of
// `sub_sz` bytes at `sub_off` lies at a valid big-endian `SUBREG` offset inside
// a `wide_sz`-byte spill slot starting at `wide_off`.
bool IsValidBigEndianReloadSubregOffset(int64_t wide_off, int64_t wide_sz, int64_t sub_off,
                                        int64_t sub_sz, bool gp64);

// Mirrors `reload1.c:2352-2358, 2941-2970`: resolves `(off, sz)` directly if
// `off` is in `proven_spill_offsets`, or otherwise to its containing 8-byte
// big-endian `alter_reg` wide spill slot in `proven_spill_offsets`.
std::optional<int64_t> ResolveProvenBigEndianSpillOffset(
    int64_t off, int64_t sz, const absl::btree_set<int64_t>& proven_spill_offsets, bool gp64);

// Mirrors GCC 2.7.2 `MIPS_STACK_ALIGN(LOC)` (`config/mips/mips.h:2061`).
int AlignMipsStackBytes(int bytes);

// Mirrors GCC 2.7.2 `REG_PARM_STACK_SPACE` (`config/mips/mips.h:1820-1828`) and
// `compute_frame_size` (`config/mips/mips.c:4464-4465`): aligns an observed
// outgoing-arg high-water mark to an 8-byte boundary, enforces the ABI
// register-parm floor (`16` for 32-bit GPRs, `32` for 64-bit GPRs), and clamps
// to `non_reg_size` when `non_reg_size >= min_reg_parm_bytes`.
int ComputeMipsOutgoingArgsBytes(int observed_arg_end, bool gp64, int non_reg_size);

// Splits a combined `non_reg_size = outgoing_args_size + frame_size_bytes`
// region (`config/mips/mips.c:4464-4475`) into aligned `outgoing_args_size`
// (clamped to `non_reg_size`) and remaining local `frame_size_bytes`.
void SplitMipsNonRegFrameSize(int non_reg_size, int observed_arg_end, bool gp64,
                              int* out_outgoing_args_size, int* out_frame_size_bytes);

// Returns true if any `MEM` or address-taken expression inside `root` anchored
// at `base_regno` overlaps `[interval_lo, interval_hi)`.
bool ExprOverlapsStackInterval(const RtlExpr& root, int base_regno, int64_t interval_lo,
                               int64_t interval_hi);

// MIPS-aware overlap predicate checking both direct `$fp`/`$sp` stack `MEM`
// accesses (`ExtractMipsStackSlotOffset`) and outside-`MEM` address-taken
// expressions anchored at `elim_to_reg` (including indexed `(plus (plus reg
// idx) const_int)` forms).
bool ExprOverlapsMipsStackInterval(const RtlExpr& root, bool frame_pointer_needed, int elim_to_reg,
                                   int64_t interval_lo, int64_t interval_hi);

// Verifies GCC 2.7.2 `caller-save.c:282-331` (`setup_save_areas`) monotonic
// allocation invariant: scanning hard registers in ascending order
// `0 .. FIRST_PSEUDO_REGISTER - 1` produces non-overlapping ascending stack
// offsets (`hr_a < hr_b => off_a + sz_a <= off_b`).
bool VerifyMonotonicCallerSaveLayout(const absl::btree_map<int, StackSlotBound>& hr_bounds);

// Classifies a stack offset relative to `$sp`/`$fp` given `outgoing_args_size`,
// `frame_size_bytes`, and any proven `caller_save_bounds`.
StackFrameSlotKind ClassifyStackFrameOffset(
    int64_t offset, int outgoing_args_size, int frame_size_bytes,
    const absl::btree_map<int, StackSlotBound>& caller_save_bounds);

// Configuration for `ClassifyCallerSavePairsAcrossCfg`.
struct CallerSaveMatchOptions {
  bool frame_pointer_needed = false;
  int frame_size_bytes = 0;
  int outgoing_args_size = 0;
  bool gp64 = false;
  bool fp64 = false;
  bool opt_caller_saves_enabled = true;
  // Optional pre-`alter_reg` (`invert_reload`) mode: when `reg_renumber != nullptr`,
  // resolves pseudo registers via `*reg_renumber`, accepts optional `REG_DEAD`
  // notes on saves, checks `rtl_cross_call_hrs` and flagged hard-web lifting
  // eligibility, and rejects flagged `MEM`s (`!mem.flags.Any()`).
  const absl::btree_map<int, int>* reg_renumber = nullptr;
  const absl::btree_set<int>* rtl_cross_call_hrs = nullptr;
  bool allow_uneliminated_fp_slots = false;
};

struct MatchedCallerSaveRestore {
  size_t restore_idx = 0;
  int restore_span = 0;
  int restore_regno = -1;
  RtlMachineMode mode = RtlMachineMode::kSi;
  bool lift_both_hard_webs = false;
};

struct MatchedCallerSaveGroup {
  size_t save_idx = 0;
  size_t call_idx = 0;
  int save_span = 0;
  int save_regno = -1;
  RtlMachineMode mode = RtlMachineMode::kSi;
  std::vector<MatchedCallerSaveRestore> restores;
  std::vector<std::pair<int, StackSlotBound>> word_bounds;
};

struct CallerSaveCfgClassification {
  // Per-block matched caller-save groups in deterministic ascending `save_idx` order.
  std::vector<std::vector<MatchedCallerSaveGroup>> block_matches;
  // Deterministic hard-reg -> stack-slot interval map (`caller-save.c:282-331`).
  absl::btree_map<int, StackSlotBound> hr_slot_bounds;
  // Per-block, per-instruction save/restore hard-reg word span (`0` if not caller-save).
  std::vector<std::vector<int>> save_span;
  std::vector<std::vector<int>> restore_span;
  // 8-byte aligned pre-caller-save frame offset (`reload1.c:663`), or `0` if none matched.
  int64_t aligned_caller_save_base = 0;
  // True when two matched saves for the same hard register disagree on stack bounds.
  bool had_bound_conflict = false;
};

// Deterministically identifies intra-block `caller-save` save/restore pairs
// (`caller-save.c:261-340` `setup_save_areas`, `caller-save.c:349-509`
// `save_call_clobbered_regs`, `caller-save.c:517-542` `set_reg_live`,
// `caller-save.c:646-770` `insert_save_restore`, `reload1.c:663`) across
// post-`reload` or post-`alter_reg` `parsed_blocks`.
CallerSaveCfgClassification ClassifyCallerSavePairsAcrossCfg(
    const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks,
    const CallerSaveMatchOptions& options);

// Optional Stage 0 / dataflow overrides for `ClassifyPostReloadFrameSlots`.
struct PostReloadFrameSlotOptions {
  // Optional per-block hard-register live-in bitmasks (`0 .. 63`). When
  // non-null and sized to `parsed_blocks.size()`, consulted instead of
  // `cfg.sideband.basic_block_live_at_start`.
  const std::vector<uint64_t>* live_in_masks = nullptr;
  // Optional block-0 per-step delay-slot markers so a callee-saved prologue
  // store placed in a non-annulled delay slot is still recognized.
  const std::vector<bool>* b0_step_in_slot = nullptr;
  const std::vector<bool>* b0_step_is_annulled_head = nullptr;
  // Optional explicit outgoing-args floor (`>= 0` overrides sideband/call scan
  // when computing `min_spill_bucket`).
  int64_t min_outgoing_args_override = -1;
  // Mirrors `reload1.c:5092, 5746`: reload inheritance (`choose_reload_regs` /
  // `find_equiv_reg`) is disabled at `-O0`, so write-only inherited output
  // reload spill slots can only occur when `optimize > 0`.
  bool allow_write_only_inherited_output_reloads = true;
};

// Deterministic post-reload MIPS stack-frame partition (`config/mips/mips.c:4587, 4891`,
// `caller-save.c:249-340, 349-509, 646-770`, `reload1.c:663, 1446, 2352, 2384`,
// `function.c:667-728`): separates block-0 prologue save area (`>= min_prologue_save_off`),
// Zone-2 `caller-save` save-area offsets, and Zone-1/Zone-3 8-byte aligned big-endian
// `alter_reg` reload spill-slot offsets (`off == bk + (8 - sz)`).
struct PostReloadFrameSlotClassification {
  bool found_sp_dec = false;
  size_t sp_dec_idx = 0;
  int min_prologue_save_off = 0;
  absl::btree_set<size_t> prologue_save_indices;
  absl::btree_set<int64_t> prologue_save_offsets;
  absl::btree_set<int64_t> read_back_sp_offsets;
  absl::btree_set<int64_t> caller_save_offsets;
  absl::btree_set<int64_t> proven_reload_spill_offsets;
  CallerSaveCfgClassification caller_save_classification;
};

PostReloadFrameSlotClassification ClassifyPostReloadFrameSlots(
    const RtlControlFlowGraph& cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks, bool gp64, bool fp64,
    const PostReloadFrameSlotOptions& options = {});

// Returns true iff `pat` stores to a `$sp + off` slot that is neither a block-0
// prologue callee-saved save (`slots.prologue_save_offsets`) nor a big-endian
// 8-byte-bucket spill candidate (`slots.read_back_sp_offsets` or
// `slots.proven_reload_spill_offsets`, `reload1.c:2352`, `function.c:682-704`).
bool IsNonPrologueNonSpillSpStore(const RtlExpr& pat,
                                  const PostReloadFrameSlotClassification& slots);

// Identifies MIPS O32/N32 argument registers (`$4..$7`, `$f12..$f15`) that are
// caller-saved and restored across each unannotated `CALL_INSN` (`caller-save.c`),
// returning a per-block, per-top-level-insn bitmask (`0 .. 63`) of caller-saved
// argument hard registers so call-fusage dataflow does not confuse them with
// outgoing arguments.
std::vector<std::vector<uint64_t>> ComputeCallerSavedArgMasksForCallFusage(
    const std::vector<std::vector<RtlPatternAndNotes>>& top_level_blocks, bool caller_saves_enabled,
    bool gp64, bool fp64);

// Identifies `$sp + off` stack slots proven to be `reload1.c:2352` GPR pseudo
// spill slots (`function.c:667-728` 8-byte aligned big-endian `bk + (8 - sz)`
// accessed by `>= 2` distinct registers when all callee-saved GPRs `16..23, 30`
// are in use), so output-reload scratch stores to those slots do not synthesize
// spurious outgoing call arguments.
absl::btree_set<int64_t> CollectProvenGprSpillOffsetsForCallFusage(
    const RtlControlFlowGraph& cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& top_level_blocks, bool gp64,
    int64_t effective_sp_local_limit, const absl::btree_set<int64_t>& addr_taken_sp_offsets);

}  // namespace rom_nom_nom::lifter

#endif  // ROM_NOM_NOM_LIFTER_STACK_FRAME_SLOT_CLASSIFIER_H_
