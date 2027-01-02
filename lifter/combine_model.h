#ifndef ROM_NOM_NOM_LIFTER_COMBINE_MODEL_H_
#define ROM_NOM_NOM_LIFTER_COMBINE_MODEL_H_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/types/span.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/mips_reg_alloc_common.h"

namespace rom_nom_nom::lifter::combine_model {

// Matches `libgcc272_harness.a` (`gcc_harness/setup_sources.sh:177`
// `--host=i386-pc-linux`, `config/i386/xm-i386.h:32-33`, `machmode.h:48-56`).
using HostWideInt = int32_t;
using UHostWideInt = uint32_t;
inline constexpr int kHostBitsPerWideInt = 32;

// Selects the outer dispatch loop order modeled by `RunCombinePass`.
enum class DispatchMode {
  // Exact `gcc_harness/function_hooks.cc:4360-4514` (`ExecuteCombinePassGranular`).
  kGranularPass,
  // Exact `combine.c:453-662` (`combine_instructions`).
  kGccCombineInstructions,
};

// MIPS target and optimization configuration governing `combine.c` and
// `config/mips/mips.md` recognition.
struct CombineTargetConfig {
  MipsTargetConfig mips_cfg;
  int optimize_level = 2;
  bool flag_expensive_optimizations = true;
  int mips_isa = 1;
  bool target_64bit = false;
  bool target_float64 = false;
  bool target_hard_float = true;
  bool target_double_float = true;
  bool target_mad = false;
  bool target_long64 = false;
  bool target_abicalls = false;
  bool target_long_calls = false;
  bool target_embedded_pic = false;
  bool target_big_endian = true;
  bool flag_pic = false;
  bool target_debug_a = false;
  bool target_debug_c = false;
  bool target_debug_d = false;
  bool target_debug_g = false;
  bool target_debug_h = false;
  bool is_r4000 = false;
  bool is_r4650 = false;
  // Mirrors `recog.c` `volatile_ok`: `0` in `combine.c:491` (`init_recog_no_volatile`),
  // `1` in `function.c:2468` (`init_recog`).
  bool volatile_ok = false;
  // Mirrors `toplev.c:3395` (`flag_force_mem`, default `optimize_level >= 2`,
  // overridden by `-fforce-mem` / `-fno-force-mem`).
  bool flag_force_mem = true;

  int UnitsPerWord() const { return target_64bit ? 8 : 4; }
  int BitsPerWord() const { return target_64bit ? 64 : 32; }
  RtlMachineMode Pmode() const { return target_long64 ? RtlMachineMode::kDi : RtlMachineMode::kSi; }

  // Reuses `ParseProfileFlags` and `ExtractMipsTargetConfig`
  // (`lifter/mips_reg_alloc_common.h:46-52`), parsing extra MIPS flags locally.
  static CombineTargetConfig FromProfile(const CompilationProfile& profile);
};

// Result of `RecogMipsInsnForCombine` (`combine.c:8368-8455`, `volatile_ok = 0`,
// `reload_completed = 0`).
struct RecognizedInsn {
  // >= 0 iff matched a MIPS `define_insn`; -1 on rejection.
  int insn_code = -1;
  // True iff `recog_for_combine` (`combine.c:8399-8418`) succeeded only after
  // stripping `CLOBBER` elements from a `PARALLEL`.
  bool stripped_clobbers = false;
  // Trailing `(clobber ...)` patterns added by `add_clobbers`
  // (`combine.c:8422-8449`, `insn-emit.c:7881-8010`).
  std::vector<RtlExpr> added_clobbers;
};

struct CombineSuccessEvent {
  size_t block_idx = 0;
  int i1_orig_idx = -1;
  int i2_orig_idx = -1;
  int i3_orig_idx = -1;
  bool produced_newi2 = false;
  bool used_i3_subst_into_i2 = false;
};

struct CombinePassResult {
  RtlControlFlowGraph post_cfg;
  std::vector<CombineSuccessEvent> successes;
  // Newly flagged `REGNO_POINTER_FLAG` pseudos (`regclass.c:1805-1832`).
  absl::btree_set<int> added_pointer_regnos;
};

struct CombineReplayResult {
  bool exact_match = false;
  absl::btree_set<size_t> mismatched_blocks;
  bool pointer_regnos_match = true;
  std::vector<CombineSuccessEvent> successes;
  std::string first_diff_detail;
};

// Working instruction node used by the forward `combine.c` model.
struct CombineInsn {
  RtlExpr pattern;
  std::vector<RtlRegNote> reg_notes;
  std::vector<RtlExpr> call_fusage;
  bool is_deleted_note = false;
  bool is_loop_note = false;
  bool is_label = false;
  bool is_barrier = false;
  bool is_jump = false;
  bool is_call = false;
  int cuid = 0;
  size_t block_idx = 0;
  // Optional doubly-linked arena links used by `RunCombinePass` when inserting
  // new `(use ...)` / `(barrier)` nodes without invalidating node indices.
  bool linked_stream = false;
  int prev_idx = -1;
  int next_idx = -1;
  // Earliest-producer-first indices into the flat instruction stream, matching
  // `flow.c:2087-2091` backward-scan prepend order.
  std::vector<int> log_links;

  bool IsRealInsn() const { return !is_deleted_note && !is_loop_note && !is_label && !is_barrier; }
  bool IsActiveInsn() const {
    return IsRealInsn() && pattern.op != RtlOp::kUse && pattern.op != RtlOp::kClobber &&
           pattern.op != RtlOp::kAddrVec && pattern.op != RtlOp::kAddrDiffVec;
  }
};

// -----------------------------------------------------------------------------
// Part 1: Mode Helpers, MIPS Predicates, `RecogMipsInsnForCombine`, & Splits
// (`lifter/combine_model_recog.cc`)
// -----------------------------------------------------------------------------

int ModeBitSize(RtlMachineMode mode);
int ModeByteSizeForCombine(RtlMachineMode mode);
UHostWideInt ModeMask32(RtlMachineMode mode);
bool IsIntModeForCombine(RtlMachineMode mode);
bool IsFloatModeForCombine(RtlMachineMode mode);
bool IsCcFpMode(const RtlExpr& expr);
bool IsCcRevFpMode(const RtlExpr& expr);

// Mirrors `SMALL_INT`, `SMALL_INT_UNSIGNED` (`config/mips/mips.h:1507-1508`),
// and `large_int` (`config/mips/mips.c:416-436`) with 32-bit `HOST_WIDE_INT`.
bool IsSmallInt(int64_t val);
bool IsSmallIntUnsigned(int64_t val);
bool IsLargeInt(int64_t val);

// Mirrors `CONSTANT_ADDRESS_P` and `GO_IF_LEGITIMATE_ADDRESS` (non-strict,
// pre-reload, `config/mips/mips.h:2284-2372`).
bool IsConstantAddressP(const RtlExpr& expr, const CombineTargetConfig& cfg);
bool IsLegitimateAddress(RtlMachineMode mem_mode, const RtlExpr& addr,
                         const CombineTargetConfig& cfg);

// Mirrors `rtl.h:CONSTANT_P`, `CONST0_RTX`, `mips.c:pic_address_needs_scratch`,
// `mips.c:mips_const_double_ok`, and `recog.c` / `mips.c` operand predicates
// (honoring `cfg.volatile_ok` with `reload_completed = 0`).
bool IsConstantP(const RtlExpr& expr);
bool IsConstZero(const RtlExpr& expr, RtlMachineMode mode);
bool PicAddressNeedsScratch(const RtlExpr& x);
bool MipsConstDoubleOk(const RtlExpr& op, RtlMachineMode mode);
bool IsGeneralOperand(const RtlExpr& op, RtlMachineMode mode, const CombineTargetConfig& cfg);
bool IsRegisterOperand(const RtlExpr& op, RtlMachineMode mode, const CombineTargetConfig& cfg);
bool IsRegOr0Operand(const RtlExpr& op, RtlMachineMode mode, const CombineTargetConfig& cfg);
bool IsArithOperand(const RtlExpr& op, RtlMachineMode mode, const CombineTargetConfig& cfg);

// Verbatim MIPS `define_insn` recognizer for `combine.c:recog_for_combine`
// (`combine.c:8368-8455`) with `cfg.volatile_ok` (`false` in `combine.c:491`,
// `true` in `function.c:2468`) and `reload_completed = 0`.
RecognizedInsn RecogMipsInsnForCombine(const RtlExpr& pat, const CombineTargetConfig& cfg);

// Recursive semantic equality mirroring `rtlanal.c:rtx_equal_p` while also
// distinguishing `arg_pointer_rtx` (`argp`) from `$0` at every AST depth.
bool StrictRtxEqualP(const RtlExpr& a, const RtlExpr& b);

// Structured view of the template string, input operand vector (`XVEC(x, 3)`),
// and input-constraint vector (`XVEC(x, 4)`) of a `kAsmOperands` `RtlExpr`
// (`rtl.def:417`, format `"ssiEEsi"`).
struct AsmOperandsParts {
  std::string_view template_str;
  size_t input_start = 0;
  size_t input_count = 0;
  size_t constraint_start = 0;
  size_t constraint_count = 0;
};

// Extracts the template string (`generic_items[0]`), input operand slice (first
// `kBracketedChildSlice`), and input-constraint slice (second
// `kBracketedChildSlice`) from a `kAsmOperands` expression.
std::optional<AsmOperandsParts> ExtractAsmOperandsParts(const RtlExpr& asm_op);

// Checks full 3-way sharing equivalence between two `kAsmOperands` arms of a
// multi-output `PARALLEL` (`stmt.c:1500`, `recog.c:1179-1180`):
// 1. Identical template string (`generic_items[0].text`),
// 2. Identical input vector under `IsArgPointerReg()`-aware `StrictRtxEqualP`,
// 3. Identical input-constraint vector (count, mode, `str_val`/`generic_items`).
bool SameSharedAsmOperands(const RtlExpr& a, const RtlExpr& b);

// Verbatim pre-reload (`reload_completed = 0`) validation for `validate_change`
// / `apply_change_group` (`recog.c:108-128, 236-286`): accepts strict `recog`
// matches (`added_clobbers.empty()`), `ASM_OPERANDS` via `check_asm_operands`,
// `USE`/`CLOBBER` insns, and iterative trailing-`CLOBBER` stripping on non-asm
// `PARALLEL` patterns (mutating `*pat` only on acceptance).
bool ValidateMipsInsnForChange(RtlExpr* pat, const CombineTargetConfig& cfg);

// Verbatim pre-reload (`reload_completed == 0`) MIPS `define_split` patterns:
// - `large_int` `movsi` (`config/mips/mips.md:3208-3221`, `!TARGET_DEBUG_D_MODE`)
// - 12 SCC `define_split`s (`config/mips/mips.md:4912-5564`,
//   `TARGET_DEBUG_C_MODE && !TARGET_DEBUG_D_MODE`).
std::optional<std::vector<RtlExpr>> SplitInsnsForCombine(const RtlExpr& pat,
                                                         const CombineTargetConfig& cfg);

// -----------------------------------------------------------------------------
// Part 1: Flow Links, `reg_scan`, Value/Bit Tracking, & Legality Checks
// (`lifter/combine_model_value.cc`)
// -----------------------------------------------------------------------------

// Mirrors `CaptureExistingFlowState`'s validity predicate
// (`gcc_harness/function_hooks.cc:3228-3230`: `has_reg_dead || has_live_lengths`).
bool HasExistingFlowState(const RtlControlFlowGraph& cfg);

// Builds intra-block `LOG_LINKS` matching `flow.c:2030-2127` (`propagate_block`
// backward scan + `mark_set_1` prepend -> earliest-producer-first order).
std::vector<std::vector<int>> BuildBlockLogLinks(absl::Span<const CombineInsn> block_insns,
                                                 const CombineTargetConfig& cfg = {},
                                                 const absl::btree_set<int>* live_out = nullptr);

// Simulates `regclass.c:1805-1832` (`reg_scan_mark_refs`) pointer-flag
// propagation starting from `cfg.sideband.pointer_regnos`, returning the
// complete post-`reg_scan` sorted set of `REGNO_POINTER_FLAG` pseudos.
// When `include_restore_reg_data` is true, first runs `emit-rtl.c:3095-3197`
// (`restore_reg_data` marking bare `REG` inside `MEM` as pointer), matching
// `function_hooks.cc:4332-4335, 4382-4385`.
absl::btree_set<int> SimulateRegScanPointerRegnos(const RtlControlFlowGraph& cfg,
                                                  bool include_restore_reg_data = false);

// Verbatim `rtlanal.c` predicates (`1366-1555`, `309-340`, `780`).
bool IsVolatileInsnP(const RtlExpr& expr);
bool IsVolatileRefsP(const RtlExpr& expr);
bool IsSideEffectsP(const RtlExpr& expr);
bool RefersToRegnoP(int regno, int endregno, const RtlExpr& in, const CombineTargetConfig& cfg);
bool RegOverlapMentionedP(const RtlExpr& reg, const RtlExpr& expr, const CombineTargetConfig& cfg);
bool RegReferencedP(const RtlExpr& reg, const RtlExpr& expr, const CombineTargetConfig& cfg);
bool RegSetP(const RtlExpr& reg, const RtlExpr& expr, const CombineTargetConfig& cfg);
bool RegSetInInsnP(const RtlExpr& reg, const CombineInsn& insn, const CombineTargetConfig& cfg);
bool DeadOrSetRegnoP(const CombineInsn& insn, int test_regno, const CombineTargetConfig& cfg);
bool DeadOrSetP(const CombineInsn& insn, const RtlExpr& reg, const CombineTargetConfig& cfg);
bool FindRegNote(absl::Span<const RtlRegNote> notes, RtlMachineMode kind,
                 const RtlExpr* datum = nullptr);

// Mirrors `recog.c:575-730` (`find_single_use` + `find_single_use_1`), locating
// the innermost expression containing a unique intra-block use of `dest`
// produced by `insns[insn_idx]`.
RtlExpr* FindSingleUse(const RtlExpr& dest, absl::Span<CombineInsn> insns, int insn_idx,
                       const CombineTargetConfig& cfg, int* ploc_idx = nullptr,
                       int pending_other_idx = -1, RtlExpr* pending_other_pat = nullptr);

// Optional instruction-stream context passed into `Subst` / `SimplifyRtx` /
// `SimplifySet` / `FindSplitPoint` during `TryCombine`, supporting verbatim
// `find_single_use` (`combine.c:2595, 4240`), `SELECT_CC_MODE` (`4262`), and
// transactional `undobuf.other_insn` rollback (`2035-2078, 4241-4329`).
struct CombineStreamContext {
  absl::Span<CombineInsn> insns;
  int subst_insn_idx = -1;
  int other_insn_idx = -1;
  std::optional<RtlExpr> pending_other_pat;
  const absl::btree_map<int, RtlExpr>* regno_reg_rtx = nullptr;
  absl::btree_map<int, RtlExpr> pending_regno_reg_rtx;
};

// Mirrors `combine.c:4906-4995` (`expand_field_assignment`) for `SUBREG`,
// `STRICT_LOW_PART`, and `ZERO_EXTRACT` destinations.
RtlExpr ExpandFieldAssignment(const RtlExpr& set_expr, const CombineTargetConfig& cfg);

// Tracks `combine.c` per-register value, `nonzero_bits`, `num_sign_bit_copies`,
// `mem_last_set`, `last_call_cuid`, and `label_tick` state with exact 32-bit
// `HOST_BITS_PER_WIDE_INT == 32` semantics.
struct CombineValueState {
  int label_tick = 1;
  int last_call_cuid = 0;
  int mem_last_set = 0;
  int subst_low_cuid = 0;
  bool nonzero_sign_valid = false;

  absl::btree_map<int, int> reg_n_sets;
  absl::btree_map<int, int> reg_basic_block;
  absl::btree_map<size_t, absl::btree_set<int>> basic_block_live_at_start;

  absl::btree_map<int, int> reg_last_set_cuid;
  absl::btree_map<int, RtlExpr> reg_last_set_value;
  absl::btree_map<int, RtlMachineMode> reg_last_set_mode;
  absl::btree_map<int, UHostWideInt> reg_last_set_nonzero_bits;
  absl::btree_map<int, int> reg_last_set_sign_bit_copies;
  absl::btree_map<int, int> reg_last_set_label;
  absl::btree_map<int, int> reg_last_set_table_tick;
  absl::btree_map<int, bool> reg_last_set_invalid;
  absl::btree_map<int, int> reg_last_death_cuid;
  // Mirrors `reg_last_death[regno]` insn pointer (`combine.c:9924, 10392, 10867`).
  absl::btree_map<int, int> reg_last_death_idx;

  // Optional active stream pointers mirroring `subst_insn` / `subst_prev_insn`
  // globals during `RunCombinePass` so indirect `GetLastValue` calls inside
  // `NonzeroBits` / `NumSignBitCopies` see the active stream (`combine.c:10045-10087`).
  // Stored as a pointer to the arena vector so `push_back` reallocations during
  // `InsertBefore`/`InsertAfter` never dangle.
  const std::vector<CombineInsn>* active_insns = nullptr;
  int active_subst_insn_idx = -1;
  bool active_subst_prev_insn_off_chain = false;

  // Global cross-block summaries populated by `SetNonzeroBitsAndSignCopies`
  // (`combine.c:718-790`).
  absl::btree_map<int, UHostWideInt> reg_nonzero_bits;
  absl::btree_map<int, int> reg_sign_bit_copies;

  // Initializes `reg_n_sets`, `reg_basic_block`, and `basic_block_live_at_start`
  // from a CFG before the pre-pass.
  void InitFromCfg(const RtlControlFlowGraph& cfg, const CombineTargetConfig& cfg_target);

  // Resets per-pass transient `reg_last_*` arrays (`combine.c:544-553`) while
  // preserving `reg_nonzero_bits`/`reg_sign_bit_copies` and setting
  // `nonzero_sign_valid = true`.
  void ResetForMainPass();

  void AdvanceLabelTick() { ++label_tick; }

  // Mirrors `combine.c:9772-9856` (`record_value_for_reg`).
  void RecordValueForReg(const RtlExpr& reg, int insn_cuid, const RtlExpr* value,
                         const CombineTargetConfig& cfg);

  // Mirrors `combine.c:9906-9947` (`record_dead_and_set_regs`).
  void RecordDeadAndSetRegs(const CombineInsn& insn, const CombineTargetConfig& cfg);
  void RecordDeadAndSetRegsAt(const CombineInsn& insn, int insn_idx,
                              const CombineTargetConfig& cfg);

  // Mirrors `combine.c:718-790` (`set_nonzero_bits_and_sign_copies`).
  void SetNonzeroBitsAndSignCopies(const RtlExpr& pat, const CombineTargetConfig& cfg);

  // Mirrors `combine.c:10008-10101` (`get_last_value` + `get_last_value_validate`).
  std::optional<RtlExpr> GetLastValue(const RtlExpr& x, const CombineTargetConfig& cfg,
                                      absl::Span<const CombineInsn> insns = {},
                                      int subst_insn_idx = -1,
                                      bool subst_prev_insn_absent = false) const;

  // Mirrors `combine.c:6803-7170` (`nonzero_bits`) with exact
  // `HOST_BITS_PER_WIDE_INT == 32` (`DImode` short-circuits to `0xffffffffU`)
  // and `STACK_BOUNDARY == 64` (`$sp` -> `~7U`).
  UHostWideInt NonzeroBits(const RtlExpr& x, RtlMachineMode mode,
                           const CombineTargetConfig& cfg) const;

  // Mirrors `combine.c:7178-7465` (`num_sign_bit_copies`).
  int NumSignBitCopies(const RtlExpr& x, RtlMachineMode mode, const CombineTargetConfig& cfg) const;

  // Mirrors `combine.c:10107-10153` (`use_crosses_set_p`).
  bool UseCrossesSetP(const RtlExpr& x, int from_cuid, const CombineTargetConfig& cfg) const;

  // Mirrors `combine.c:10193-10248` (`reg_dead_at_p`).
  bool RegDeadAtP(const RtlExpr& reg, absl::Span<const CombineInsn> insns, int insn_idx,
                  const HardRegSet& newpat_used_regs, const CombineTargetConfig& cfg) const;
};

struct CanCombineResult {
  bool ok = false;
  RtlExpr dest;
  RtlExpr src;
};

// Mirrors `combine.c:803-1029` (`can_combine_p`). Pass `pred_idx = -1` /
// `succ_idx = -1` when absent.
CanCombineResult CanCombineP(absl::Span<const CombineInsn> insns, int insn_idx, int i3_idx,
                             int pred_idx, int succ_idx, const CombineValueState& value_state,
                             const CombineTargetConfig& cfg);

// Mirrors `combine.c:1073-1175` (`combinable_i3pat`), including `SUBST(*loc, set)`
// write-back of `ExpandFieldAssignment` results.
bool CombinableI3Pat(const CombineInsn& i3, RtlExpr* loc, const RtlExpr& i2dest,
                     const RtlExpr* i1dest, bool i1_not_in_src,
                     std::optional<RtlExpr>* pi3dest_killed, const CombineTargetConfig& cfg);

// Convenience check testing whether instruction pair `(i2_idx, i3_idx)` in
// `blk` satisfies `CanCombineP` and `CombinableI3Pat`.
bool CanCombinePairInBlock(const RtlBasicBlock& blk, size_t i2_idx, size_t i3_idx,
                           const CombineTargetConfig& cfg);

// -----------------------------------------------------------------------------
// Part 2A: Lowpart, Folding, Compound/Bit-Field Ops, Split Point, & Simplify
// (`lifter/combine_model_compound.cc`, `lifter/combine_model_simplify.cc`)
// -----------------------------------------------------------------------------

// Mirrors `rtlanal.c:216-295` (`rtx_equal_p`): semantic RTL equality ignoring
// formatting metadata (`str_val` register aliases, `REG_USERVAR_P` flags, etc.).
bool RtxEqualP(const RtlExpr& a, const RtlExpr& b);

// Mirrors `config/mips/mips.h:1280-1284` (`MODES_TIEABLE_P`) and `2623-2624`
// (`TRULY_NOOP_TRUNCATION`).
bool ModesTieableP(RtlMachineMode m1, RtlMachineMode m2);
bool TrulyNoopTruncation(int outprec, int inprec, const CombineTargetConfig& cfg);

// Mirrors `jump.c:swap_condition`, `reverse_condition`, `unsigned_condition`,
// and `combine.c:9704` (`reversible_comparison_p`).
RtlOp SwapCondition(RtlOp op);
RtlOp ReverseCondition(RtlOp op);
RtlOp UnsignedCondition(RtlOp op);
bool ReversibleComparisonP(const RtlExpr& expr);

// Mirrors `explow.c:55-150` (`plus_constant`) for address offset arithmetic.
RtlExpr PlusConstant(const RtlExpr& x, int64_t delta);

// Mirrors `cse.c` constant folding + algebraic identities (`simplify_*_operation`)
// and `combine.c:8641-8702` (`gen_binary`, `gen_unary`).
std::optional<RtlExpr> SimplifyUnaryOperation(RtlOp op, RtlMachineMode mode, const RtlExpr& op0,
                                              RtlMachineMode op0_mode);
std::optional<RtlExpr> SimplifyBinaryOperation(RtlOp op, RtlMachineMode mode, const RtlExpr& op0,
                                               const RtlExpr& op1);
std::optional<RtlExpr> SimplifyRelationalOperation(RtlOp op, RtlMachineMode mode,
                                                   const RtlExpr& op0, const RtlExpr& op1);
std::optional<RtlExpr> SimplifyTernaryOperation(RtlOp op, RtlMachineMode mode,
                                                RtlMachineMode op0_mode, const RtlExpr& op0,
                                                const RtlExpr& op1, const RtlExpr& op2);
RtlExpr GenUnaryCombine(RtlOp op, RtlMachineMode mode, RtlMachineMode op0_mode, const RtlExpr& op0);
RtlExpr GenBinaryCombine(RtlOp op, RtlMachineMode mode, const RtlExpr& op0, const RtlExpr& op1);

// Mirrors `combine.c:8469-8561` (`gen_lowpart_for_combine`) + `emit-rtl.c:576-745`
// (`gen_lowpart_common`), including big-endian `MEM` offset & `SUBREG` word rules.
RtlExpr GenLowpartForCombine(RtlMachineMode mode, const RtlExpr& x, const CombineTargetConfig& cfg);

// Mirrors `combine.c:4778-4895` (`expand_compound_operation`, `BITS_BIG_ENDIAN == 0`).
RtlExpr ExpandCompoundOperation(const RtlExpr& x, const CombineValueState& state,
                                const CombineTargetConfig& cfg);

// Mirrors `combine.c:5033-5334` (`make_extraction`, `STRICT_ALIGNMENT == 1`,
// `HAVE_extv/extzv/insv` `QImode`/`SImode` on MIPS). Returns `std::nullopt` on 0.
std::optional<RtlExpr> MakeExtraction(RtlMachineMode mode, const RtlExpr& inner, int pos,
                                      const RtlExpr* pos_rtx, int len, bool unsignedp, bool in_dest,
                                      bool in_compare, const CombineValueState& state,
                                      const CombineTargetConfig& cfg);

// Mirrors `combine.c:5400-5635` (`make_compound_operation`).
RtlExpr MakeCompoundOperation(const RtlExpr& x, RtlOp in_code, const CombineValueState& state,
                              const CombineTargetConfig& cfg);

// Mirrors `combine.c:5682-6183` (`force_to_mode`, `WORD_REGISTER_OPERATIONS == 1`,
// `HOST_BITS_PER_WIDE_INT == 32`).
RtlExpr ForceToMode(const RtlExpr& x, RtlMachineMode mode, UHostWideInt mask, const RtlExpr* reg,
                    bool just_select, const CombineValueState& state,
                    const CombineTargetConfig& cfg);

// Mirrors `combine.c:6566-6683` (`apply_distributive_law`).
RtlExpr ApplyDistributiveLaw(const RtlExpr& x, const CombineValueState& state,
                             const CombineTargetConfig& cfg);

// Mirrors `combine.c:6692-6794` (`simplify_and_const_int`).
RtlExpr SimplifyAndConstInt(const RtlExpr* x, RtlMachineMode mode, const RtlExpr& varop,
                            UHostWideInt constop, const CombineValueState& state,
                            const CombineTargetConfig& cfg);

// Mirrors `combine.c:7644-8349` (`simplify_shift_const`, `SHIFT_COUNT_TRUNCATED == 1`).
RtlExpr SimplifyShiftConst(const RtlExpr* x, RtlOp code, RtlMachineMode result_mode,
                           const RtlExpr& varop, int count, const CombineValueState& state,
                           const CombineTargetConfig& cfg);

// Mirrors `combine.c:2410-2757` (`find_split_point`), including `2581-2606`
// single-use bit extraction via `find_single_use` and `2704-2713` De Morgan
// reversal (`(and (not A) (not B))` -> `(not (ior A B))`).
// Returns a pointer inside `*loc` at which a 3->2 split may occur, or `nullptr`.
RtlExpr* FindSplitPoint(RtlExpr* loc, const CombineValueState& state,
                        const CombineTargetConfig& cfg, CombineStreamContext* stream_ctx = nullptr);

// Mirrors `combine.c:4494-4762` (`simplify_logical`, `STORE_FLAG_VALUE == 1`).
RtlExpr SimplifyLogical(const RtlExpr& x, bool last, const CombineValueState& state,
                        const CombineTargetConfig& cfg);

// Mirrors `combine.c:3919-4206` (`simplify_if_then_else`).
RtlExpr SimplifyIfThenElse(const RtlExpr& x, const CombineValueState& state,
                           const CombineTargetConfig& cfg);

// Mirrors `combine.c:8716-9697` (`simplify_comparison`). Mutates `*op0`/`*op1`
// and returns the simplified comparison opcode.
RtlOp SimplifyComparison(RtlOp code, RtlExpr* op0, RtlExpr* op1, const CombineValueState& state,
                         const CombineTargetConfig& cfg);

// Mirrors `combine.c:6454-6560` (`make_field_assignment`).
RtlExpr MakeFieldAssignment(const RtlExpr& x, const CombineValueState& state,
                            const CombineTargetConfig& cfg);

// Mirrors `combine.c:4211-4488` (`simplify_set`, `LOAD_EXTEND_OP == ZERO_EXTEND`,
// `WORD_REGISTER_OPERATIONS == 1`, `COMPARE` / `SELECT_CC_MODE` / `undobuf.other_insn`).
RtlExpr SimplifySet(const RtlExpr& x, const CombineValueState& state,
                    const CombineTargetConfig& cfg, CombineStreamContext* stream_ctx = nullptr);

// Mirrors `combine.c:2962-3914` (`simplify_rtx`), including verbatim `3379-3404`
// De Morgan `NOT(IOR)`/`NOT(AND)`, `3623-3626` `PLUS -> IOR`, and `3713-3760`
// `STORE_FLAG_VALUE == 1` collapses.
RtlExpr SimplifyRtx(const RtlExpr& x, RtlMachineMode op0_mode, bool last, bool in_dest,
                    const CombineValueState& state, const CombineTargetConfig& cfg,
                    CombineStreamContext* stream_ctx = nullptr);

// Mirrors `combine.c:2779-2951` (`subst`, up to 4 simplification passes while
// `GET_CODE(x)` changes, `MODES_TIEABLE_P` `2885-2895`, `in_dest`/`unique_copy`).
RtlExpr Subst(const RtlExpr& x, const RtlExpr& from, const RtlExpr& to, bool in_dest,
              bool unique_copy, const CombineValueState& state, const CombineTargetConfig& cfg,
              int* n_occurrences = nullptr, CombineStreamContext* stream_ctx = nullptr);

// Detaches `src` by value before move-assigning into `*dst`, preventing
// `std::vector<RtlExpr>::operator=` in-place aliasing UB whenever `src` is a
// descendant of `*dst` (e.g., `varop = varop.children[0]`).
inline void AssignDetached(RtlExpr* dst, RtlExpr src) {
  *dst = std::move(src);
}

// -----------------------------------------------------------------------------
// Part 2B: Full `combine.c` Forward Pass & Replay Verifiers
// (`lifter/combine_model.cc`)
// -----------------------------------------------------------------------------

// Executes the deterministic GCC 2.7.2 instruction-combination forward pass
// (`ExecuteCombinePassGranular` under `kGranularPass` or
// `combine.c:combine_instructions` under `kGccCombineInstructions`) on
// `pre_cfg` under `profile`.
CombinePassResult RunCombinePass(const RtlControlFlowGraph& pre_cfg,
                                 const CompilationProfile& profile,
                                 DispatchMode mode = DispatchMode::kGranularPass);

// Runs `RunCombinePass(pre_cfg, profile, mode)` and compares the resulting
// `.06.combine` CFG bit-for-bit against `expected_post_cfg` via
// `CompareAgainst().MatchesExactly()`.
CombineReplayResult VerifyCombineReplay(const RtlControlFlowGraph& pre_cfg,
                                        const RtlControlFlowGraph& expected_post_cfg,
                                        const CompilationProfile& profile,
                                        DispatchMode mode = DispatchMode::kGranularPass);

// Block-local convenience verifier wrapping a single basic block pair in a
// 1-block CFG with optional sideband metadata.
CombineReplayResult VerifyBlockLocalCombine(const RtlBasicBlock& pre_blk,
                                            const RtlBasicBlock& expected_post_blk,
                                            const CompilationProfile& profile,
                                            const RtlSidebandState* sideband = nullptr,
                                            DispatchMode mode = DispatchMode::kGranularPass);

}  // namespace rom_nom_nom::lifter::combine_model

#endif  // ROM_NOM_NOM_LIFTER_COMBINE_MODEL_H_
