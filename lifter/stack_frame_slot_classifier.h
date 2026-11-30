#ifndef ROM_NOM_NOM_LIFTER_STACK_FRAME_SLOT_CLASSIFIER_H_
#define ROM_NOM_NOM_LIFTER_STACK_FRAME_SLOT_CLASSIFIER_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"

namespace rom_nom_nom::lifter {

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

// Extracts the constant byte offset `off` from `base_reg` or
// `(plus base_reg (const_int off))` (`base_reg` must not be `argp`).
std::optional<int64_t> ExtractStackBaseOffset(const RtlExpr& addr, int base_regno);

// Extracts the constant byte offset `>= min_offset` from an unflagged `SImode`
// MIPS frame-slot address anchored at `$fp` (when `frame_pointer_needed`) or
// `$sp`/`$fp` (when `!frame_pointer_needed`, covering both eliminated and
// un-eliminated stack slots).
std::optional<int64_t> ExtractMipsStackSlotOffset(const RtlExpr& addr, bool frame_pointer_needed,
                                                  int64_t min_offset);

// Rounds `offset` down to the nearest `kMipsSpillSlotBucketBytes` (8-byte)
// boundary relative to `frame_base` (`reload1.c:663`, `function.c:679-699`).
int64_t AlignDownToSpillBucket(int64_t offset, int64_t frame_base);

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

// Deterministic post-reload MIPS stack-frame partition (`config/mips/mips.c:4587, 4891`,
// `caller-save.c:249-340, 349-509, 646-770`, `reload1.c:663, 1446, 2352, 2384`,
// `function.c:676-704`): separates block-0 prologue save area (`>= min_prologue_save_off`),
// Zone-2 `caller-save` save-area offsets, and Zone-1/Zone-3 8-byte aligned big-endian
// `alter_reg` reload spill-slot offsets (`off == bk + (8 - sz)`).
struct PostReloadFrameSlotClassification {
  int min_prologue_save_off = 0;
  absl::btree_set<int64_t> caller_save_offsets;
  absl::btree_set<int64_t> proven_reload_spill_offsets;
  CallerSaveCfgClassification caller_save_classification;
};

PostReloadFrameSlotClassification ClassifyPostReloadFrameSlots(
    const RtlControlFlowGraph& cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks, bool gp64, bool fp64);

}  // namespace rom_nom_nom::lifter

#endif  // ROM_NOM_NOM_LIFTER_STACK_FRAME_SLOT_CLASSIFIER_H_
