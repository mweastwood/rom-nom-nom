#ifndef ROM_NOM_NOM_LIFTER_MIPS_IDIOM_UTILS_H_
#define ROM_NOM_NOM_LIFTER_MIPS_IDIOM_UTILS_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/functional/function_ref.h"
#include "absl/types/span.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"

namespace rom_nom_nom::lifter {

// 128-bit hard-register bitset covering MIPS GPRs (`$0..$31`), FPRs
// (`$f0..$f31` = `32..63`), and HI/LO/HILO/FCC (`64..67`,
// `config/mips/mips.h:1179`).
struct MipsHardRegSet {
  uint64_t lo = 0;
  uint64_t hi = 0;

  bool Test(int r) const {
    if (r < 0 || r >= 128) {
      return false;
    }
    return r < 64 ? ((lo & (uint64_t{1} << r)) != 0) : ((hi & (uint64_t{1} << (r - 64))) != 0);
  }
  void Set(int r) {
    if (r >= 0 && r < 64) {
      lo |= (uint64_t{1} << r);
    } else if (r >= 64 && r < 128) {
      hi |= (uint64_t{1} << (r - 64));
    }
  }
  void Clear(int r) {
    if (r >= 0 && r < 64) {
      lo &= ~(uint64_t{1} << r);
    } else if (r >= 64 && r < 128) {
      hi &= ~(uint64_t{1} << (r - 64));
    }
  }
  void Or(const MipsHardRegSet& o) {
    lo |= o.lo;
    hi |= o.hi;
  }
  void AndNot(const MipsHardRegSet& o) {
    lo &= ~o.lo;
    hi &= ~o.hi;
  }
  bool operator==(const MipsHardRegSet& o) const { return lo == o.lo && hi == o.hi; }
  bool operator!=(const MipsHardRegSet& o) const { return !(*this == o); }
};

// Shared low-level MIPS hard-register, mode-size, address, and block-liveness
// helpers (`config/mips/mips.h:1186-1210, 1255-1258`).
bool IsSavedGprOrRaRegno(int r);
bool IsValidGp32DiPair(int reg_hi);
bool IsPlainSiGpr(const RtlExpr& expr, int* out_reg = nullptr);
// Per `rtl.h:499, 536-538, 549`, `flags.volatil` denotes volatility only on
// `MEM` (`MEM_VOLATILE_P`) and `ASM_OPERANDS` (not `REG_USERVAR_P` on `REG` or
// `LABEL_REF_NONLOCAL_P` on `LABEL_REF`); `ASM_INPUT` and `UNSPEC_VOLATILE` are
// always volatile (`reorg.c:330-334`).
bool ExprHasVolatileOrAsm(const RtlExpr& expr);
int DetectStackFrameSize(const RtlControlFlowGraph& cfg);
int ModeAccessByteSize(RtlMachineMode mode);
int HardRegModeSpan(int regno, RtlMachineMode mode, bool gp64, bool fp64);

bool ExtractBasePlusConstAddr(const RtlExpr& addr, int* out_base, int64_t* out_off);
bool ExtractMovstrsiAddrsAndBytes(const RtlExpr& pat, int* out_dst_reg, int64_t* out_dst_off,
                                  int* out_src_reg, int64_t* out_src_off, int* out_bytes);
struct ParsedMovstrsiInsn {
  int dst_base = -1;
  int64_t dst_off = 0;
  int src_base = -1;
  int64_t src_off = 0;
  int clobbers[4] = {-1, -1, -1, -1};
  int64_t bytes = 0;
  int64_t align = 0;
  int64_t kind = -1;
};

bool ParseMovstrsiInsn(const RtlExpr& pat, ParsedMovstrsiInsn* out);
bool MatchMovstrStore(const RtlExpr& pat, int* out_reg, int* out_base, int64_t* out_off,
                      int* out_width);
bool IsMovstrsiSplitPart(const RtlExpr& pat, int64_t expected_split_kind);

void CollectHardRegReads(const RtlExpr& expr, bool gp64, bool fp64, MipsHardRegSet* uses);
void CollectHardRegDefsAndUses(const RtlExpr& pat, bool gp64, bool fp64, MipsHardRegSet* defs,
                               MipsHardRegSet* uses);
void ApplyCallClobbersAndUses(const RtlPatternAndNotes& call_pn, bool gp64, bool fp64,
                              MipsHardRegSet* defs, MipsHardRegSet* uses,
                              bool include_call_arg_uses = true);

// Computes deterministic per-block live-in hard-register sets across
// `cfg.rpo_blocks` via backward fixed-point dataflow (`flow.c:1907, 2337`).
std::vector<MipsHardRegSet> ComputeHardRegLiveInFromParsedBlocks(
    const RtlControlFlowGraph& cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>& parsed_blocks, bool gp64, bool fp64,
    bool include_call_arg_uses = true);
std::vector<MipsHardRegSet> ComputeHardRegLiveIn(const RtlControlFlowGraph& cfg, bool gp64,
                                                 bool fp64);

void CollectCompareDiamondDiPairs(const std::vector<std::vector<RtlPatternAndNotes>>& blocks,
                                  absl::btree_set<int>* out_di_even_regs);
void CollectExistingDiEvenRegs(const std::vector<std::vector<RtlPatternAndNotes>>& blocks,
                               absl::btree_set<int>* out_di_even_regs, bool* out_has_any_di);

// Folds `mips.md` `!TARGET_64BIT` multi-instruction `DImode` arithmetic, shift,
// and widening multiply templates (`mulsidi3_internal`, `umulsidi3_internal`,
// `adddi3_internal_1`, `adddi3_internal_2`, `subdi3_internal`,
// `ashldi3_internal2/3`, `ashrdi3_internal2/3`, `lshrdi3_internal2/3`).
bool TryFoldGp32DiMultiInsnIdiomsInBlock(
    const RtlControlFlowGraph& cfg, size_t b, bool mark_newly_folded_sentinel,
    std::vector<RtlPatternAndNotes>* insns, bool compute_live_in_when_sideband_empty = false,
    bool require_explicit_di_subreg = false, bool* out_folded_bare_si = nullptr,
    const std::vector<MipsHardRegSet>* scratch_live_in_override = nullptr);

struct MipsWitnessedDiFoldOptions {
  // True in Stage 1 (`reorg.c:try_split` after delay-slot unpacking) where the
  // two halves of a `movdi` register/HILO move may be separated by non-conflicting
  // instructions in the same block; false in Stage 0 (`final_scan_insn`) where
  // `mips_move_2words` emits contiguous instruction pairs.
  bool allow_noncontiguous_reg_move = false;
  bool mark_newly_folded_sentinel = false;
};

// Folds `mips.md` `!TARGET_64BIT` witnessed `DImode` bitwise, memory, register/HILO
// move, 64-bit constant load, and `$2` `DImode` return `(use ...)` patterns.
bool TryFoldGp32DiWitnessedIdioms(const RtlControlFlowGraph& cfg, int frame_size,
                                  const absl::btree_set<int>& compare_di_pairs,
                                  const absl::btree_set<int>& existing_di_regs,
                                  const MipsWitnessedDiFoldOptions& options,
                                  std::vector<std::vector<RtlPatternAndNotes>>* blocks,
                                  std::vector<bool>* out_block_folded_bare_si = nullptr);

// Folds contiguous 2-word `SImode` memory load/store pairs (`mips_move_2words`)
// into `DFmode` for GPR pairs `r` (`r < 32`, even) that already appear as
// `(reg:DF r)` in `blocks` (and are not `DImode`-witnessed).
bool TryFoldGp32DfInGprPairMoves(const RtlControlFlowGraph& cfg, int frame_size,
                                 const absl::btree_set<int>& compare_di_pairs,
                                 const absl::btree_set<int>& existing_di_regs,
                                 bool mark_newly_folded_sentinel,
                                 std::vector<std::vector<RtlPatternAndNotes>>* blocks);

struct MipsMovstrsiFoldOptions {
  bool gp64 = false;
  bool fp64 = false;
  bool has_di_witness = false;
  bool skip_unfilled_dbr_jump_tail = false;
  bool allow_delay_slot_split_movstrsi = false;
  bool mark_newly_folded_sentinel = false;
  bool compute_live_in_when_sideband_empty = false;
  bool allow_speculative_call_arg_clobber = false;
  bool allow_constant_addr_movstrsi = false;
};

// Returns the number of load/store chunks `output_block_move`
// (`config/mips/mips.c:2540-2639`) emits for `bytes` with alignment `align`.
int CountOutputBlockMoveChunks(int64_t bytes, int64_t align, bool gp64);

// Folds `mips_expand_block_move` / `output_block_move` (`mips.md:3573,3609`)
// load-then-store bursts into `movstrsi_internal` (and, when enabled,
// `movstrsi_internal2` + `movstrsi_internal3` split across a trailing delay slot).
bool TryFoldMovstrsiBlockMovesInBlock(
    const RtlControlFlowGraph& cfg, size_t b, const MipsMovstrsiFoldOptions& options,
    std::vector<RtlPatternAndNotes>* insns,
    std::optional<RtlPatternAndNotes>* epilogue_delay_pn = nullptr);

// Coalesces adjacent `movstrsi_internal` (`split_kind = 0`) batches emitted by
// `output_block_move` (`config/mips/mips.c:2217, 2361-2378`,
// `bytes_a == MAX_MOVE_BYTES`, `bytes_a + bytes_b <= 2 * MAX_MOVE_BYTES`) back
// into a single instruction (`config/mips/mips.md:3587-3601`).
bool TryCoalesceMultiBatchMovstrsiInBlock(std::vector<RtlPatternAndNotes>* insns, bool gp64,
                                          bool mark_newly_folded_sentinel);

// Recombines `movstrsi_internal2` (`split_kind = 1`, `config/mips/mips.md:3646`)
// + `movstrsi_internal3` (`split_kind = 2`, `mips.md:3662`, or unpacked
// delay-slot `swr`/`sb`) pairs back into unsplit `movstrsi_internal`
// (`split_kind = 0`, `mips.md:3587-3644`), and coalesces adjacent multi-batch
// `movstrsi_internal` chunks (`mips.c:2361`).
bool TryRecombineAdjacentSplitMovstrsiInBlock(std::vector<RtlPatternAndNotes>* insns,
                                              bool mark_newly_folded_sentinel, bool gp64 = false);

// Recombines adjacent `(subreg:SI (reg:DI dst) 0/1) <- (subreg:SI (reg:DI src) 0/1)`
// pairs split by `reorg.c:try_split` (`config/mips/mips.md:3050-3059`, `movdi`
// splitter) back into `(set (reg:DI dst) (reg:DI src))` preserving `REG_DEAD src`.
bool TryFoldAdjacentDiSubregCopyPairInBlock(std::vector<std::string>* instructions);

// Optional Stage-0 callback for checking whether a `DImode` pair `dh` is
// consumed after recombining a trailing `(sequence ...)` delay slot or
// `epilogue_delay_pattern` (`config/mips/mips.md` multi-insn idioms).
using TailDelaySlotDiConsumerFn = absl::FunctionRef<bool(
    const RtlControlFlowGraph& cfg, size_t b, absl::Span<const RtlPatternAndNotes> tail_insns,
    int dh, bool gp64, bool fp64)>;

// Restores `!TARGET_64BIT` `emit_no_conflict_block` (`optabs.c:2429-2526`)
// standalone `(clobber (reg:DI dh)) (insn_list:REG_LIBCALL (nil))` markers,
// `alter_subreg`-collapsed `(subreg:SI (reg:DI dh) 0/1)` destinations
// (`final.c:1928-1946, 2095-2107`), `REG_NO_CONFLICT` / `REG_DEAD` notes
// (`local-alloc.c:1317-1352`), and `muldi3` 3-multiply `SUBREG` operands.
// Idempotent when the `CLOBBER` marker is already present.
void RestoreNoConflictExtendClobbers(RtlControlFlowGraph* cfg, bool gp64, bool fp64,
                                     bool runs_sched2 = false,
                                     const CompilationProfile* profile = nullptr);

// Overload accepting a Stage-0 tail delay-slot `DImode` consumer check for
// `.12.dbr` CFGs that still contain `(sequence ...)` or `epilogue_delay_pattern`.
void RestoreNoConflictExtendClobbersWithTailCheck(RtlControlFlowGraph* cfg, bool gp64, bool fp64,
                                                  bool runs_sched2,
                                                  TailDelaySlotDiConsumerFn tail_di_consumer_check,
                                                  const CompilationProfile* profile = nullptr);

// Aligns invisible `!TARGET_64BIT` `(clobber (reg:DI hr)) (REG_LIBCALL)` markers
// (`optabs.c:2487-2523`, zero-emission in `final.c:1548-1550`) to exact
// `kSched2`-achievable positions once delay-slot `(sequence ...)` wrappers are
// absent, preserving the exact relative order of every visible instruction.
void RealignNoConflictClobbersForSched2(RtlControlFlowGraph* cfg, bool gp64, bool fp64,
                                        const CompilationProfile* profile = nullptr,
                                        const absl::btree_set<size_t>* only_blocks = nullptr);

// Returns true iff `sym` is a GCC 2.7.2 `optabs.c:init_optabs` compiler libcall
// symbol (`optabs.c:3923-3997, 4103-4298`; `machmode.def:72-84`; `tm.h` ->
// `config/mips/gnu.h` -> `config/mips/mips.h` + `config/svr4.h` define no
// `*_LIBCALL` or `INIT_TARGET_OPTABS` overrides). Excludes standard libc block
// helpers (`memcpy`, `bcopy`, `memcmp`, `memset`, `bzero`, `optabs.c:4209-4214`)
// which are emitted via `emit_library_call` without `emit_libcall_block`
// (`REG_LIBCALL`/`REG_RETVAL`) and may be direct user calls.
bool IsGcc272OptabsLibcallSymbol(std::string_view sym);

// Returns true iff `pat` contains a direct `(call (mem (symbol_ref sym)) ...)`
// targeting a GCC 2.7.2 `optabs.c` libcall symbol (`IsGcc272OptabsLibcallSymbol`).
bool IsGcc272OptabsLibcallPattern(const RtlExpr& pat);

}  // namespace rom_nom_nom::lifter

#endif  // ROM_NOM_NOM_LIFTER_MIPS_IDIOM_UTILS_H_
