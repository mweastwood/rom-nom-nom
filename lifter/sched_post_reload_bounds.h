#ifndef ROM_NOM_NOM_LIFTER_SCHED_POST_RELOAD_BOUNDS_H_
#define ROM_NOM_NOM_LIFTER_SCHED_POST_RELOAD_BOUNDS_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/types/span.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/sched_model.h"

namespace rom_nom_nom::lifter::sched_model {

// Lightweight post-reload MIPS stack-frame bounds derived from
// `ClassifyPostReloadFrameSlots` and `AnalyzeBlock0ProloguePlan` for Stage 1,
// Stage 2, and Stage 3 reload contiguity and `kSched2` order-safety checks.
struct PostReloadStackBounds {
  bool valid = false;
  bool frame_pointer_needed = false;
  int64_t starting_frame_offset = 0;
  int64_t frame_size = 0;
  bool has_stack_slot_access_info = false;
  absl::btree_set<int64_t> stack_slot_load_offsets;
  absl::btree_set<int64_t> stack_slot_store_offsets;
  absl::btree_set<int64_t> caller_save_slot_offsets;
  int64_t min_valid_reload_spill_offset = 0;
  int64_t callee_saved_area_offset = -1;
  absl::btree_set<int> saved_callee_saved_regs;
  absl::btree_set<std::pair<int, int>> cfg_copy_pairs;
  absl::btree_set<int> cfg_call_crossing_regs;
};

// Computes lightweight post-reload stack-frame bounds, copy-tie pairs, and
// call-crossing registers across `cfg` using `ClassifyPostReloadFrameSlots`
// and block-0 prologue analysis (using `live_cfg`'s block liveness when given).
PostReloadStackBounds ComputePostReloadStackBounds(const RtlControlFlowGraph& cfg,
                                                   const MachineModel& mm,
                                                   const RtlControlFlowGraph* live_cfg = nullptr);

// Half-open slice `[prologue_end, epilogue_begin)` inside a post-reload
// `sched_block` excluding prologue saves (block 0) and epilogue restores that
// `thread_prologue_and_epilogue_insns` emits after `reload`.
struct PostReloadBodyBounds {
  int prologue_end = 0;
  int epilogue_begin = 0;
};

PostReloadBodyBounds FindPostReloadBodyBounds(absl::Span<const Insn> sched_block, size_t block_idx);

// Canonical MIPS block-0 prologue structure (`config/mips/mips.c:4587-4822`,
// `4976-5053`) extracted from a post-reload `sched_block`. Covers both small
// (`tsize <= 32767`, `$sp`-based) and large (`tsize > 32767`, `$12`/`$13`-based)
// frames, including `sched2`-interleaved prologue instructions.
struct Block0ProloguePlan {
  // Block-0 indices of all prologue insns from `$12` const load / `sp -= ...`
  // onward (excludes leading struct-arg shifts and variadic arg home stores).
  absl::btree_set<int> prologue_indices;
  // Block-0 indices of callee-saved register save stores (`$sp`/`$13`-based)
  // and large-frame `$13` base-setup insns (`mips.c:4614-4822`).
  absl::btree_set<int> save_or_base_indices;
  // Index in `sched_block` where `canonical_order` should be inserted (right
  // after leading struct-arg shifts and variadic arg home stores).
  int insert_pos = 0;
  // Canonical pre-`sched2` order of `prologue_indices` (`$12` const load ->
  // `sp -= ...` -> `$13` setup & GP saves descending by effective `$sp` offset
  // -> optional `$13` setup & FP saves descending -> `$fp = $sp`).
  std::vector<int> canonical_order;
  // Subset of `canonical_order` containing only the callee-saved register save
  // stores in canonical descending GP-then-FP order (`mips.c:4679, 4790`).
  std::vector<int> canonical_save_order;
  // Recovered frame size (`> 0` if `sp -= ...` found), or `0` if none.
  int64_t frame_size = 0;
  // Lowest effective `$sp` offset of any callee-saved prologue store, or `-1`.
  int64_t callee_saved_area_offset = -1;
  // Callee-saved hard registers saved by the prologue (`mips.c:4614-4821`).
  absl::btree_set<int> saved_callee_saved_regs;
};

// Analyzes block 0's leading and `sched2`-interleaved prologue instructions
// (`config/mips/mips.c:4587-4822, 4976-5053`) for canonical pre-`sched2`
// hoisting, frame-layout recovery, and achievability verification.
Block0ProloguePlan AnalyzeBlock0ProloguePlan(absl::Span<const Insn> sched_block,
                                             const PostReloadBodyBounds& bounds,
                                             const MachineModel& mm);

// Returns body-relative indices (`i - bounds.prologue_end`) within
// `[bounds.prologue_end, bounds.epilogue_begin)` of block-0 prologue
// callee-save stores, large-frame `$12`/`$13` setup, `$sp` decrement, and
// `$fp <- $sp` setup that post-reload `sched2` interleaved past leading body
// instructions (`toplev.c:3103`, `function.c:5516`, `config/mips/mips.c:4587-4822`).
absl::btree_set<int> FindInterleavedPrologueSaveBodyIndices(absl::Span<const Insn> sched_block,
                                                            const PostReloadBodyBounds& bounds,
                                                            size_t block_idx,
                                                            const MachineModel& mm);

// Verifies `Phase::kSched2` achievability of `seq` on `block_idx`, enforcing
// on block 0 (`toplev.c:3103`, `config/mips/mips.c:4614-4822, 5022-5053`) that
// all leading and interleaved prologue instructions precede all non-prologue
// body instructions before `sched2`, and (when `require_canonical_save_order`)
// that callee-saved stores appear in canonical descending GP-then-FP order.
bool IsSched2AchievableWithCanonicalPrologue(absl::Span<const Insn> seq, size_t block_idx,
                                             const RegFacts& facts_s2, const MachineModel& mm,
                                             const absl::btree_set<int>& live_at_end_s2,
                                             bool require_canonical_save_order = true);

// True iff `(first_insn, second_insn)` is an adjacent `reload1.c:emit_reload_insns`
// `hi`/`lo` (`64`/`65`) output-reload pair: `second_insn` reads `hi`/`lo` into a
// GPR AND `first_insn` either sets that `hi`/`lo` register or is an adjacent
// sibling `mflo`/`mfhi` output reload (or `first_insn` is `mfhi`/`mflo` followed
// by a consumer carrying `(REG_DEAD hi|lo)`).
bool IsAdjacentMdOutputReloadPair(const Insn& first_insn, const Insn& second_insn);

// True iff `(first_insn, second_insn)` is an adjacent `reload1.c:emit_reload_insns`
// input-reload (`stack -> reg` or GPR->FPR `mtc1`) or output-spill (`def -> stack`
// or FPR->GPR `mfc1`) pair that must remain contiguous for `Pass04`/`Pass05` recovery.
bool IsAdjacentReloadContiguityPair(const Insn& first_insn, const Insn& second_insn,
                                    const MachineModel& mm,
                                    const PostReloadStackBounds& stack_bounds = {});

// Post-reload `Phase::kSched2` reordering safety gate shared by Stage 1,
// Stage 2, and Stage 3: verifies that reordering `base_block` to `cand_in_base`
// preserves prologue/epilogue pinning, `AnalyzeWithoutPendingListFlushCap(kSched2)`
// dependences (exempting pure `sched.c:1704` post-call artifact edges), adjacent
// MD/reload contiguity, `REG_DEAD` reader order, `live_at_entry`,
// `call_crossing_regs`, `local-alloc.c:540-603, 990-1055` (`validate_equiv_mem`),
// copy-tie / `hi`-`lo` interference monotonicity, and per-live-range
// `local-alloc.c:2158-2182` (`find_free_reg`) interferences.
bool PreservesSched2OrderSafety(absl::Span<const Insn> base_block,
                                absl::Span<const int> cand_in_base, int prologue_end,
                                int epilogue_begin, const absl::btree_set<int>& live_at_end_s2,
                                const RegFacts& facts_s2, const MachineModel& mm,
                                bool allow_pure_reader_reg_dead_transfer = false,
                                const PostReloadStackBounds& stack_bounds = {},
                                const absl::btree_set<int>& excluded_prologue_body_indices = {},
                                bool allow_moved_store_load_equiv_invalidation = false);

// Seed-generation strategies for `BuildInvertedRegDeadSeedOrderInBase` when
// post-reload `sched2` (`reload_completed == 1`, `sched.c:3415-3611`) moved a
// pure reader after the pre-`sched2` last reader carrying `(REG_DEAD r)`.
enum class InvertedRegDeadSeedMode {
  kHoistEarliest,
  kPullBeforeDead,
  kDeferAfterReaders,
  kDeferAfterReadersPullEquiv,
};

std::optional<std::vector<int>> BuildInvertedRegDeadSeedOrderInBase(
    absl::Span<const Insn> base_block, int prologue_end, int epilogue_begin,
    const RegFacts& facts_s2, const MachineModel& mm,
    InvertedRegDeadSeedMode mode = InvertedRegDeadSeedMode::kHoistEarliest,
    const absl::btree_set<int>& excluded_prologue_body_indices = {},
    bool allow_outgoing_call_arg_copy = false);

// Returns true iff any pure-reader body insn in `[prologue_end, epilogue_begin)`
// carries `(REG_DEAD r)` for a hard register `r` that is still read by a later
// body insn before `r` is redefined (`sched.c:3532-3610`).
bool HasInvertedPureReaderRegDeadInBody(absl::Span<const Insn> block, int prologue_end,
                                        int epilogue_begin, const MachineModel& mm,
                                        bool allow_outgoing_call_arg_copy = false);

// Returns true iff `block` already contains an outgoing ABI register-parameter
// FPR->GPR move (`$a0..$a3`) carrying `(REG_DEAD r)` ahead of a pure FP reader
// of `r` in `[prologue_end, epilogue_begin)`.
bool HasInvertedOutgoingCallArgFprToGprCopyInBody(absl::Span<const Insn> block, int prologue_end,
                                                  int epilogue_begin, const MachineModel& mm);

// Collects every RPO block index where `replayed` fails to match `expected`'s
// scheduled instruction sequence (and, when `check_reg_dead_on_non_jump` is
// true for `kSched1`, non-jump `REG_DEAD` notes).
absl::btree_set<size_t> CollectSchedReplayMismatchedBlocks(const RtlControlFlowGraph& replayed,
                                                           const RtlControlFlowGraph& expected,
                                                           bool check_reg_dead_on_non_jump = false);

namespace detail {

struct StackSlotKey {
  int base_regno = -1;
  int64_t offset = 0;
  RtlMachineMode mode = RtlMachineMode::kVoid;

  bool operator<(const StackSlotKey& o) const {
    if (base_regno != o.base_regno) return base_regno < o.base_regno;
    if (offset != o.offset) return offset < o.offset;
    return static_cast<int>(mode) < static_cast<int>(o.mode);
  }
};

struct StackSlotAccess {
  bool is_store = false;
  int regno = -1;
  StackSlotKey key;
};

struct InsnRegReadDefDeaths {
  absl::btree_set<int> reads;
  absl::btree_set<int> defs;
  absl::btree_set<int> deaths;
  bool is_call_or_use = false;
};

std::optional<StackSlotAccess> TryParsePlainStackSlotMove(const Insn& insn,
                                                          bool allow_fp_base = true);
bool IsAbiCallInterfaceHardReg(int r);
void CollectRegReads(const RtlExpr& x, absl::btree_set<int>* reads);
void CollectFullRegDefs(const RtlExpr& x, absl::btree_set<int>* full_defs,
                        absl::btree_set<int>* partial_defs);
bool HasRegDeadNoteCovering(absl::Span<const RtlRegNote> notes, int r, const MachineModel& mm);
bool TryExtractPlainStackSlotOffset(const RtlExpr& addr, int64_t* off_out);
bool PatternReadsHardRegSpan(const RtlExpr& pattern, int r, int nr, const MachineModel& mm);
bool PatternDefinesHardRegSpan(const RtlExpr& pattern, int r, int nr, const MachineModel& mm);
InsnRegReadDefDeaths CollectInsnRegReadDefDeaths(const Insn& insn, const MachineModel& mm);
bool IsOutgoingCallArgFprToGprCopy(absl::Span<const Insn> block,
                                   absl::Span<const int> order_in_block, int copy_pos, int read_pos,
                                   int r, const MachineModel& mm);
bool IsCrossClassFprToGprCopyReloadInheritedRead(absl::Span<const Insn> block,
                                                 absl::Span<const int> order_in_block, int copy_pos,
                                                 int read_pos, int r, const MachineModel& mm,
                                                 bool allow_outgoing_call_arg_copy = false);
bool IsSpillStoreCopyReloadInheritedRead(absl::Span<const Insn> block,
                                         absl::Span<const int> order_in_block, int store_pos,
                                         int copy_pos, int r, const MachineModel& mm);
bool SameAddrIgnoringRegNames(const RtlExpr& a, const RtlExpr& b);
RtlExpr NormalizeMemForRegEquivMatchBounds(const RtlExpr& mem, const PostReloadStackBounds& bounds);
bool SameMemSlotIgnoringRegNamesBounds(const RtlExpr& a, const RtlExpr& b,
                                       const PostReloadStackBounds& bounds);
bool ValidateEquivMemForPostReloadGate(absl::Span<const Insn> seq, absl::Span<const int> orig_ids,
                                       int start_idx, int target_reg, const RtlExpr& mem_expr,
                                       const RegFacts& facts_s2, const MachineModel& mm,
                                       const PostReloadStackBounds& stack_bounds,
                                       const absl::btree_set<int>& excluded_prologue_orig_ids,
                                       bool track_spilled_output_reload = false);
bool MemrefUsedBetweenForPostReloadGate(absl::Span<const Insn> seq, absl::Span<const int> orig_ids,
                                        int start_idx, int end_idx, const RtlExpr& mem_expr,
                                        const RegFacts& facts_s2,
                                        const PostReloadStackBounds& stack_bounds,
                                        const absl::btree_set<int>& excluded_prologue_orig_ids);
bool HasMatchingMemRegEquivNote(const Insn& insn, const RtlExpr& target_mem,
                                const PostReloadStackBounds& stack_bounds);
int FindUniqueInitPosForStoreInSeq(absl::Span<const Insn> seq, int store_pos, int target_reg,
                                   const MachineModel& mm);
bool HasLoadEquivInvalidatorMovedIntoWindow(
    int oid, const RtlExpr& mem_src, int dst_r, int prologue_end, int epilogue_begin,
    absl::Span<const Insn> base_block, absl::Span<const int> cand_in_base,
    absl::Span<const int> pos_in_cand, absl::Span<const InsnRegReadDefDeaths> insn_info,
    const RegFacts& facts_s2, const MachineModel& mm, const PostReloadStackBounds& stack_bounds,
    const absl::btree_set<int>& excluded_orig_ids, bool allow_moved_store_invalidator = false);
bool HasStoreEquivInvalidatorMovedIntoWindow(
    int store_oid, int init_pos, const RtlExpr& mem_dst, int prologue_end, int epilogue_begin,
    absl::Span<const Insn> base_block, absl::Span<const int> cand_in_base,
    absl::Span<const int> pos_in_cand, absl::Span<const InsnRegReadDefDeaths> insn_info,
    const RegFacts& facts_s2, const MachineModel& mm, const PostReloadStackBounds& stack_bounds,
    const absl::btree_set<int>& excluded_orig_ids);

struct Stage0MemEquivAddition {
  int target_sched_idx = -1;
  RtlRegNote note;
};

std::vector<Stage0MemEquivAddition> CollectSched2ObstructedMemRegEquivAdditions(
    absl::Span<const Insn> base_block, absl::Span<const Insn> cand_seq,
    absl::Span<const int> cand_in_base, int prologue_end, int epilogue_begin,
    const absl::btree_set<int>& live_at_end_s2, const RegFacts& facts_s2, const MachineModel& mm,
    const PostReloadStackBounds& stack_bounds,
    const absl::btree_set<int>& excluded_prologue_body_indices,
    const absl::btree_set<int>& split_rmw_orig_ids = {});

}  // namespace detail

}  // namespace rom_nom_nom::lifter::sched_model

#endif  // ROM_NOM_NOM_LIFTER_SCHED_POST_RELOAD_BOUNDS_H_
