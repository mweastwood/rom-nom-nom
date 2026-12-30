#ifndef ROM_NOM_NOM_LIFTER_HARD_REG_DATAFLOW_H_
#define ROM_NOM_NOM_LIFTER_HARD_REG_DATAFLOW_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_set.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/mips_reg_alloc_common.h"

namespace rom_nom_nom::lifter {

// 68-bit MIPS hard-register bitmask covering GPRs `0..31`, FPRs `32..63`,
// `HI=64`, `LO=65`, `HILO=66`, and `FPSW=67` (`config/mips/mips.h:1179`).
using HardRegMask = unsigned __int128;

inline constexpr HardRegMask kRetCandMask =
    (HardRegMask{1} << 2) | (HardRegMask{1} << 3) | (HardRegMask{1} << 32) | (HardRegMask{1} << 33);

constexpr HardRegMask BuildMipsCallClobberedMask() {
  HardRegMask m = 0;
  for (int r = 1; r <= 15; ++r) m |= (HardRegMask{1} << r);
  for (int r = 24; r <= 27; ++r) m |= (HardRegMask{1} << r);
  m |= (HardRegMask{1} << 31);
  for (int r = 32; r <= 51; ++r) m |= (HardRegMask{1} << r);
  for (int r = 64; r <= 67; ++r) m |= (HardRegMask{1} << r);
  return m;
}

inline constexpr HardRegMask kCallClobberedMask = BuildMipsCallClobberedMask();

constexpr HardRegMask BuildMipsArgRegMask() {
  HardRegMask m = 0;
  for (int r = 4; r <= 7; ++r) m |= (HardRegMask{1} << r);
  for (int r = 44; r <= 47; ++r) m |= (HardRegMask{1} << r);
  return m;
}

inline constexpr HardRegMask kArgRegMask = BuildMipsArgRegMask();

struct HardRegElemSummary {
  HardRegMask uses = 0;
  HardRegMask arg_fusage_uses = 0;
  HardRegMask defs = 0;
  HardRegMask explicit_sets = 0;
  HardRegMask integrated_ret_regs = 0;
  bool is_call = false;
  bool is_note_or_pseudo = false;
  std::array<RtlMachineMode, kMipsFirstPseudoRegister> use_modes{};
  std::array<std::string, kMipsFirstPseudoRegister> use_raw_modes{};
  std::array<RtlMachineMode, kMipsFirstPseudoRegister> def_modes{};
  std::array<std::string, kMipsFirstPseudoRegister> def_raw_modes{};
};

struct HardRegInsnSummary {
  bool valid = false;
  bool is_sequence = false;
  bool is_call_seq = false;
  bool is_annulled_target_seq = false;
  RtlPatternAndNotes top_pn;
  RtlExpr seq_head_wrap;
  RtlExpr seq_slot_wrap;
  RtlPatternAndNotes head_pn;
  RtlPatternAndNotes slot_pn;
  HardRegElemSummary single;
  HardRegElemSummary head;
  HardRegElemSummary slot;
};

struct HardRegDataflowResult {
  bool gp64 = false;
  bool fp64 = false;
  HardRegMask live_at_exit = 0;
  HardRegElemSummary epilogue_delay;
  bool has_epilogue_delay = false;
  std::vector<bool> can_exit;
  std::vector<bool> uses_epilogue_delay_at_exit;
  std::vector<HardRegMask> live_in;
  std::vector<HardRegMask> live_out;
  std::vector<uint32_t> live_di_pairs_in;
  std::vector<uint32_t> live_di_pairs_out;
  std::vector<std::vector<HardRegInsnSummary>> block_summaries;
};

// `MipsModeByteSize`, `MipsHardRegNregs`, `HardRegSpanMask64`, and
// `HardRegSpanMask64FromCount` are declared in `lifter/mips_reg_alloc_common.h`.

// Returns the bitmask of hard registers covered by `(regno, mode)`.
HardRegMask HardRegBitMask(int regno, RtlMachineMode mode, bool gp64, bool fp64);

// Mirrors `toolchain/gcc-2.7.2-src/rtlanal.c:332-383` (`reg_referenced_p`):
// returns true iff `body` reads any hard register overlapping `reg_x`
// (respecting multi-word hard-reg spans via `HardRegBitMask`/`MipsHardRegNregs`
// and excluding `CC0`/`PC`/`REG` and full-width `(subreg (reg ...) ...)`
// `SET_DEST` writes).
bool HardRegReferencedInBody(const RtlExpr& reg_x, const RtlExpr& body, bool gp64, bool fp64);

// Returns bit `(r / 2)` for every 32-bit even GPR `DImode` hard register
// (`r in [2, 24]`, even) referenced anywhere in `expr` (0 when `gp64`).
uint32_t CollectDiGprPairsInExpr(const RtlExpr& expr, bool gp64);

// Returns bit `(r / 2)` for every 32-bit even GPR `DImode` hard register
// (`r in [2, 24]`, even) read by `pn` (including `call_fusage`, `USE`, and
// non-`REG_NO_CONFLICT` narrowing `SUBREG` destinations; 0 when `gp64`).
uint32_t CollectDiGprPairReadsInPattern(const RtlPatternAndNotes& pn, bool gp64);

// Returns the bitmask of 32-bit even GPR `DImode` hard-register pairs
// (`bit (r / 2)`) whose two words `(r, r + 1)` are both set in `live`.
uint32_t DiPairMaskFromLiveHardRegs(HardRegMask live);

// Steps a 32-bit `DImode` live-pair bitmask backward across `pn` given the
// hard-register bits killed (`defs_to_kill`) and live before `pn` (`live_before`).
uint32_t StepDiPairsBackward(const RtlPatternAndNotes& pn, bool gp64, HardRegMask defs_to_kill,
                             HardRegMask live_before, uint32_t live_di_pairs_after);

// Returns the bitmask of 32-bit even GPR `DImode` hard-register pairs
// (`bit (r / 2)`) referenced anywhere in `df.block_summaries` (0 when `df.gp64`).
uint32_t CollectDiGprPairsInDf(const HardRegDataflowResult& df);

// Returns the bitmask of 32-bit even GPR `DImode` hard-register pairs
// (`bit (r / 2)`) referenced anywhere in `cfg` (including any
// `epilogue_delay_pattern`; 0 when `gp64`).
uint32_t CollectDiGprPairsInCfg(const RtlControlFlowGraph& cfg, bool gp64);

// Mirrors `flow.c:1943-1958, 2599-2625` (`mark_set_1`/`mark_used_regs`),
// `sched.c:2293-2325, 3764` (`sched_note_set`, `subreg_p = 1`,
// `attach_deaths_insn` skipped when `reload_completed`), and
// `reload1.c:6243-6450, 6688-6714` (`emit_reload_insns`/`gen_reload`):
// returns the hard-register bitmask of a partial multi-word write in `pn`
// that does NOT kill its word in backward liveness:
//   1) Narrowing multi-word `SUBREG` set without `REG_NO_CONFLICT` when every
//      word of the enclosing multi-word hard register is live in `live_after`.
//   2) Post-reload cross-bank `SFmode` GPR<-FPR output reload into one word of
//      a 32-bit `DImode` GPR pair active in `live_di_pairs` when both words
//      are live in `live_after`.
HardRegMask NonKillPartialMultiWordWriteMask(const RtlPatternAndNotes& pn, bool gp64, bool fp64,
                                             uint32_t live_di_pairs, HardRegMask live_after);

// Determines MIPS 64-bit GPR (`gp64`) and FPR (`fp64`) width flags from
// `profile` (when non-null) or by inspecting `cfg`'s structured RTL.
void DetectMipsRegisterWidthFlags(const RtlControlFlowGraph& cfg, const CompilationProfile* profile,
                                  bool* gp64, bool* fp64);

// Parses `profile.optimize_level` and `profile.c_flags` into `ParsedCompilerFlags`.
ParsedCompilerFlags ParseCompilationProfileFlags(const CompilationProfile& profile);

// Returns true iff `profile` compiles at `-O0`.
bool IsUnoptimizedProfile(const CompilationProfile* profile);

bool IsReturnJumpPattern(const RtlExpr& pat);
bool IsConditionalJumpPattern(const RtlExpr& pat);
bool IsAnyControlTransferPattern(const RtlExpr& pat);
bool HasExistingReturnUse(const RtlControlFlowGraph& cfg);
bool HasRegNote(const std::vector<RtlRegNote>& notes, RtlMachineMode kind, int regno);
RtlExpr MakeGccHardRegWithRawMode(RtlMachineMode mode, int regno, RtlFlags flags = {},
                                  std::string_view raw_mode = "");
size_t CountConstZeroRegDeadNotes(const std::vector<RtlRegNote>& notes);

std::string ExtractCalleeSymbolRef(const RtlExpr& pat);

// Returns the exact `CALL_INSN_FUNCTION_USAGE` argument register mask emitted
// by GCC 2.7.2 (`optabs.c:1509-1525, 4104-4138`, `expr.c:7239-7285`,
// `config/mips/mips.c:function_arg`) for compiler-generated `libgcc`/`libm`
// runtime calls, or `std::nullopt` for general symbols.
std::optional<HardRegMask> LookupKnownGccLibcallArgMask(std::string_view sym, bool gp64, bool fp64,
                                                        const CompilationProfile* profile);

void AnalyzeHardRegPatternAst(const RtlExpr& pat, bool gp64, bool fp64, HardRegElemSummary* out);

HardRegElemSummary SummarizeHardRegSingleElem(const RtlPatternAndNotes& pn, bool force_call,
                                              bool gp64, bool fp64, bool is_unoptimized,
                                              const absl::btree_set<std::string>& jt_table_labels,
                                              HardRegMask* pending_arg_defs,
                                              HardRegMask* pending_di_pair_even = nullptr);

bool MarkExitReachingReturnSetsInExpr(RtlExpr* pat, HardRegMask needed_ret, bool gp64, bool fp64);

bool AttachHardRegNotesToElem(RtlPatternAndNotes* pn, const HardRegElemSummary& esum,
                              HardRegMask live_after, HardRegMask fixed_mask, bool gp64, bool fp64,
                              bool in_delay_slot = false, HardRegMask call_arg_need_after = 0,
                              bool force_reverse_clobbers = false, bool runs_sched2 = true);

HardRegDataflowResult RunHardRegDataflow(const RtlControlFlowGraph& cfg,
                                         const CompilationProfile* profile,
                                         bool dbr_post_simple_markers = false);

void WriteLiveInToSideband(const HardRegDataflowResult& df, RtlControlFlowGraph* cfg);
void ApplyMissingCallFusageFromDataflow(const HardRegDataflowResult& df, RtlControlFlowGraph* cfg);

// Populates `RtlInsn::call_fusage` and `has_explicit_call_fusage = true` via
// inter-block MIPS O32/N32 argument dataflow for any `CALL_INSN` (or `SEQUENCE`
// call head) in `cfg` that lacks explicit `CALL_INSN_FUNCTION_USAGE`.
void ReconstructMissingCallFusage(RtlControlFlowGraph* cfg, const CompilationProfile& profile);

// Recomputes `cfg->sideband.basic_block_live_at_start` for a post-reload
// (`cfg->pass > RtlPassKind::kGreg`, no pseudo-registers) CFG under `profile`
// without mutating any instruction patterns or `REG_NOTES`.
void RecomputePostReloadLiveAtStart(RtlControlFlowGraph* cfg, const CompilationProfile& profile);
void RecomputePostReloadLiveAtStart(RtlControlFlowGraph* cfg);

// Computes post-reload hard-register live-in sets purely from `cfg`'s
// instructions, control-flow edges, and frame/epilogue metadata (ignoring
// `cfg.sideband.basic_block_live_at_start`), returning true if any hard
// register defined by `def_pat` is live at entry to `block_idx`.
bool IsAnyDefinedHardRegLiveAtBlockEntry(const RtlControlFlowGraph& cfg, const RtlExpr& def_pat,
                                         size_t block_idx);

// Computes post-reload hard-register live-in sets per RPO block purely from
// `cfg`'s instructions, control-flow edges, and frame/epilogue metadata.
std::vector<std::vector<int>> ComputePostReloadHardRegLiveIn(const RtlControlFlowGraph& cfg);

// Computes per-instruction `(head_or_single_suppressed_uses, slot_suppressed_uses)`
// hard-register bitmasks for B0 prologue saves of callee-saved registers and `$31`
// (`$ra`). Because GCC 2.7.2 computes `basic_block_live_at_start[0]` in
// `flow_analysis` (`toplev.c:2983`) BEFORE `thread_prologue_and_epilogue_insns`
// (`toplev.c:3103`), prologue saves never mark saved registers live at B0 entry.
std::vector<std::pair<HardRegMask, HardRegMask>> ComputeB0PrologueSaveSuppressedUses(
    const RtlControlFlowGraph& cfg, bool gp64, bool fp64);

}  // namespace rom_nom_nom::lifter

#endif  // ROM_NOM_NOM_LIFTER_HARD_REG_DATAFLOW_H_
