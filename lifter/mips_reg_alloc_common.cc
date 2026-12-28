#include "lifter/mips_reg_alloc_common.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/container/flat_hash_map.h"
#include "absl/functional/function_ref.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/strip.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"

namespace rom_nom_nom::lifter {
namespace {

enum class MipsMatchScratchRuleKind {
  kSrcOp,
  kSrcOpContainingMult,
  kBlkMemCopy,
};

struct MipsMatchScratchRule {
  MipsMatchScratchRuleKind kind;
  RtlOp src_op;
  const char* mips_md_citation;
};

// Exhaustive table of GCC 2.7.2 `config/mips/mips.md` `define_insn` `PARALLEL`
// families carrying `(clobber (match_scratch ...))` operands.
// Note: `define_expand "casesi"` (`config/mips/mips.md:5946-5986`,
// `TARGET_EMBEDDED_PIC`) lists `(clobber (match_scratch:SI 6 ""))` at line 5963
// in its template, but unconditionally expands via
// `gen_casesi_internal(..., gen_reg_rtx(SImode))` (line 5982) into
// `define_insn "casesi_internal"` (`config/mips/mips.md:6001-6018`), which uses
// `(clobber (match_operand:SI 2 "register_operand" "d"))` (line 6006) rather
// than `match_scratch`. It is therefore excluded from this table.
constexpr std::array<MipsMatchScratchRule, 10> kMipsMatchScratchRules = {{
    // `mulsi3_internal` (848-853), `mulsi3_r4000` (860-866), `mulsi3_r4650`
    // (883-889), `muldi3_internal` (912-917), `muldi3_r4000` (924-930),
    // `mulsidi3_internal` (963-967), `mulsidi3_64bit` (974-979),
    // `umulsidi3_internal` (1014-1018), `umulsidi3_64bit` (1025-1030).
    {MipsMatchScratchRuleKind::kSrcOp, RtlOp::kMult, "config/mips/mips.md:848-1030"},
    // `smulsi3_highpart` (986-993), `umulsi3_highpart` (1037-1044),
    // `smuldi3_highpart` (1051-1058), `umuldi3_highpart` (1065-1072).
    {MipsMatchScratchRuleKind::kSrcOpContainingMult, RtlOp::kTruncate,
     "config/mips/mips.md:986-1072"},
    // `madsi` (1082-1088), `maddi` (1095-1102), `maddi_64bit` (1109-1117),
    // `umaddi` (1124-1131), `umaddi_64bit` (1138-1146).
    {MipsMatchScratchRuleKind::kSrcOpContainingMult, RtlOp::kPlus, "config/mips/mips.md:1082-1146"},
    // `divmodsi4` (1285-1294), `divmoddi4` (1310-1319), `divsi3` (1385-1391),
    // `divdi3` (1398-1404).
    {MipsMatchScratchRuleKind::kSrcOp, RtlOp::kDiv, "config/mips/mips.md:1285-1404"},
    // `modsi3` (1411-1417), `moddi3` (1424-1430).
    {MipsMatchScratchRuleKind::kSrcOp, RtlOp::kMod, "config/mips/mips.md:1411-1430"},
    // `udivmodsi4` (1335-1344), `udivmoddi4` (1360-1369), `udivsi3`
    // (1437-1443), `udivdi3` (1450-1456).
    {MipsMatchScratchRuleKind::kSrcOp, RtlOp::kUdiv, "config/mips/mips.md:1335-1456"},
    // `umodsi3` (1463-1469), `umoddi3` (1476-1482).
    {MipsMatchScratchRuleKind::kSrcOp, RtlOp::kUmod, "config/mips/mips.md:1463-1482"},
    // `ffssi2` (1596-1600), `ffsdi2` (1632-1636).
    {MipsMatchScratchRuleKind::kSrcOp, RtlOp::kFfs, "config/mips/mips.md:1596-1636"},
    // `fix_truncdfsi2` (2485-2489), `fix_truncsfsi2` (2510-2514),
    // `fix_truncdfdi2` (2544-2547), `fix_truncsfdi2` (2571-2574).
    {MipsMatchScratchRuleKind::kSrcOp, RtlOp::kFix, "config/mips/mips.md:2485-2574"},
    // `movstrsi_internal` (3587-3593), `movstrsi_internal2` (3646-3652),
    // `movstrsi_internal3` (3662-3668).
    {MipsMatchScratchRuleKind::kBlkMemCopy, RtlOp::kMem, "config/mips/mips.md:3587-3668"},
}};

bool SetMatchesScratchRule(const RtlExpr& dst, const RtlExpr& src,
                           const MipsMatchScratchRule& rule) {
  switch (rule.kind) {
    case MipsMatchScratchRuleKind::kSrcOp:
      return src.op == rule.src_op;
    case MipsMatchScratchRuleKind::kSrcOpContainingMult:
      return src.op == rule.src_op && ExprContainsOp(src, RtlOp::kMult);
    case MipsMatchScratchRuleKind::kBlkMemCopy:
      return dst.op == RtlOp::kMem && dst.mode == RtlMachineMode::kBlk && src.op == RtlOp::kMem &&
             src.mode == RtlMachineMode::kBlk;
  }
  return false;
}

}  // namespace

ParsedCompilerFlags ParseProfileFlags(const CompilationProfile& profile) {
  std::vector<std::string> effective_flags;
  effective_flags.reserve(profile.c_flags.size() + 1);
  effective_flags.push_back(absl::StrCat("-O", profile.optimize_level));
  effective_flags.insert(effective_flags.end(), profile.c_flags.begin(), profile.c_flags.end());
  return ParsedCompilerFlags::Parse(effective_flags);
}

MipsTargetConfig ExtractMipsTargetConfig(const ParsedCompilerFlags& flags) {
  MipsTargetConfig cfg;
  cfg.single_float = flags.flag_single_float;
  cfg.omit_frame_pointer = flags.flag_omit_frame_pointer;
  cfg.caller_saves = flags.flag_caller_saves;
  // Mirrors `toplev.c:3028-3034` and `sched.c:4911-4966`: when `sched1` runs,
  // `schedule_insns` overwrites positive `reg_live_length[r]` with
  // `sched_reg_live_length[r]` while preserving `reg_n_refs[r]`.
  cfg.runs_sched1 = flags.RunsSched1();
  cfg.expensive_optimizations = flags.flag_expensive_optimizations;
  int mips_isa = 1;
  std::string cpu_str;
  for (const std::string& tok : flags.raw_tokens) {
    if (tok == "-mgp64") {
      cfg.gp_64bit = true;
    } else if (tok == "-mgp32") {
      cfg.gp_64bit = false;
    } else if (tok == "-mfp64") {
      cfg.float_64bit = true;
    } else if (tok == "-mfp32") {
      cfg.float_64bit = false;
    } else if (tok == "-msoft-float") {
      cfg.soft_float = true;
    } else if (tok == "-mhard-float") {
      cfg.soft_float = false;
    } else if (tok == "-mips1") {
      mips_isa = 1;
    } else if (tok == "-mips2") {
      mips_isa = 2;
    } else if (tok == "-mips3") {
      mips_isa = 3;
    } else if (tok == "-mips4") {
      mips_isa = 4;
    } else if (tok == "-m4650") {
      cpu_str = "r4650";
    } else if (absl::StartsWith(tok, "-mcpu=")) {
      cpu_str = std::string(absl::StripPrefix(tok, "-mcpu="));
    }
  }
  // Mirror `config/mips/mips.c:3146-3270` (`override_options`) and
  // `config/mips/mips.h:2928-2929` (`MEMORY_MOVE_COST`): `MEMORY_MOVE_COST` is
  // `6` for `PROCESSOR_R4000` / `PROCESSOR_R6000` and `4` otherwise.
  if (cpu_str.empty() || cpu_str == "default" || cpu_str == "DEFAULT") {
    cfg.mem_move_cost_6 = (mips_isa == 2 || mips_isa == 3);
  } else {
    std::string p = cpu_str;
    if (!p.empty() && (p[0] == 'r' || p[0] == 'R')) {
      p.erase(0, 1);
    }
    cfg.mem_move_cost_6 = (p == "4000" || p == "4k" || p == "4K" || p == "4400" || p == "6000" ||
                           p == "6k" || p == "6K");
  }
  return cfg;
}

HardRegSet RegClassContents(MipsRegClass cls) {
  switch (cls) {
    case MipsRegClass::kNoRegs:
      return {0, 0};
    case MipsRegClass::kGrRegs:
      return {0xffffffffULL, 0};
    case MipsRegClass::kFpRegs:
      return {0xffffffff00000000ULL, 0};
    case MipsRegClass::kHiReg:
      return {0, 0x1ULL};
    case MipsRegClass::kLoReg:
      return {0, 0x2ULL};
    case MipsRegClass::kHiloReg:
      return {0, 0x4ULL};
    case MipsRegClass::kMdRegs:
      return {0, 0x3ULL};
    case MipsRegClass::kStRegs:
      return {0, 0x8ULL};
    case MipsRegClass::kAllRegs:
      return {0xffffffffffffffffULL, 0xfULL};
  }
  return {0, 0};
}

MipsRegClass RegNoRegClass(int regno) {
  if (regno >= 0 && regno < kFirstFprRegnum) {
    return MipsRegClass::kGrRegs;
  }
  if (regno >= kFirstFprRegnum && regno <= kLastFprRegnum) {
    return MipsRegClass::kFpRegs;
  }
  if (regno == kHiRegnum) {
    return MipsRegClass::kHiReg;
  }
  if (regno == kLoRegnum) {
    return MipsRegClass::kLoReg;
  }
  if (regno == kHiloRegnum) {
    return MipsRegClass::kHiloReg;
  }
  if (regno == kFpswRegnum) {
    return MipsRegClass::kStRegs;
  }
  return MipsRegClass::kNoRegs;
}

bool RegClassSubsetP(MipsRegClass c1, MipsRegClass c2) {
  const HardRegSet s1 = RegClassContents(c1);
  const HardRegSet s2 = RegClassContents(c2);
  return (s1.lo & ~s2.lo) == 0 && ((s1.hi & 0xfULL) & ~(s2.hi & 0xfULL)) == 0;
}

bool RegClassRelatedP(MipsRegClass c1, MipsRegClass c2) {
  return c1 == c2 || RegClassSubsetP(c1, c2) || RegClassSubsetP(c2, c1);
}

int MipsModeByteSize(RtlMachineMode mode) {
  switch (mode) {
    case RtlMachineMode::kQi:
      return 1;
    case RtlMachineMode::kHi:
      return 2;
    case RtlMachineMode::kSi:
    case RtlMachineMode::kSf:
    case RtlMachineMode::kCc:
      return 4;
    case RtlMachineMode::kDi:
    case RtlMachineMode::kDf:
      return 8;
    case RtlMachineMode::kTi:
    case RtlMachineMode::kTf:
      return 16;
    default:
      return 4;
  }
}

int MipsHardRegNregs(int regno, RtlMachineMode mode, bool gp64, bool fp64) {
  const bool is_fp = (regno >= kFirstFprRegnum && regno <= kLastFprRegnum);
  const int unit_bytes = is_fp ? (fp64 ? 8 : 4) : (gp64 ? 8 : 4);
  return std::max(1, (MipsModeByteSize(mode) + unit_bytes - 1) / unit_bytes);
}

uint64_t HardRegSpanMask64FromCount(int regno, int nw) {
  if (regno < 0 || regno >= 64 || nw <= 0) {
    return 0;
  }
  uint64_t mask = 0;
  for (int w = 0; w < nw && regno + w < 64; ++w) {
    mask |= (uint64_t{1} << (regno + w));
  }
  return mask;
}

uint64_t HardRegSpanMask64(int regno, RtlMachineMode mode, bool gp64, bool fp64) {
  if (regno < 0 || regno >= 64) {
    return 0;
  }
  return HardRegSpanMask64FromCount(regno, MipsHardRegNregs(regno, mode, gp64, fp64));
}

int ModeByteSize(const RegModeInfo& info) {
  if (info.mode == RtlMachineMode::kUnknown) {
    if (info.raw_mode == "SC" || info.raw_mode == "CDI") {
      return 8;
    }
    if (info.raw_mode == "DC" || info.raw_mode == "CTI") {
      return 16;
    }
    if (info.raw_mode == "CC_FP" || info.raw_mode == "CC_REV_FP") {
      return 4;
    }
  }
  return MipsModeByteSize(info.mode);
}

bool IsFpCcMode(const RegModeInfo& info) {
  return info.mode == RtlMachineMode::kCc || info.raw_mode == "CC_FP" ||
         info.raw_mode == "CC_REV_FP";
}

bool IsFloatOrComplexFloatMode(const RegModeInfo& info) {
  return info.mode == RtlMachineMode::kSf || info.mode == RtlMachineMode::kDf ||
         info.mode == RtlMachineMode::kTf || info.raw_mode == "SC" || info.raw_mode == "DC";
}

bool IsIntMode(const RegModeInfo& info) {
  return info.mode == RtlMachineMode::kQi || info.mode == RtlMachineMode::kHi ||
         info.mode == RtlMachineMode::kSi || info.mode == RtlMachineMode::kDi ||
         info.mode == RtlMachineMode::kTi;
}

int HardRegnoNregs(int regno, const RegModeInfo& info, const MipsTargetConfig& cfg) {
  const int size = ModeByteSize(info);
  if (regno >= kFirstFprRegnum && regno <= kLastFprRegnum) {
    const int units_per_fpreg = cfg.float_64bit ? 8 : 4;
    return std::max(1, (size + units_per_fpreg - 1) / units_per_fpreg);
  }
  const int units_per_word = cfg.gp_64bit ? 8 : 4;
  return std::max(1, (size + units_per_word - 1) / units_per_word);
}

int PseudoRegnoSize(const RegModeInfo& info, const MipsTargetConfig& cfg) {
  const int size = ModeByteSize(info);
  const int units_per_word = cfg.gp_64bit ? 8 : 4;
  return std::max(1, (size + units_per_word - 1) / units_per_word);
}

bool HardRegnoModeOk(int regno, const RegModeInfo& info, const MipsTargetConfig& cfg) {
  const int size = ModeByteSize(info);
  const int units_per_word = cfg.gp_64bit ? 8 : 4;
  if (IsFpCcMode(info)) {
    return regno == kFpswRegnum;
  }
  if (regno >= 0 && regno < kFirstFprRegnum) {
    return (regno & 1) == 0 || size <= units_per_word;
  }
  if (regno >= kFirstFprRegnum && regno <= kLastFprRegnum) {
    return !cfg.soft_float && (cfg.float_64bit || (regno & 1) == 0) &&
           IsFloatOrComplexFloatMode(info) && (!cfg.single_float || size <= 4);
  }
  if (regno >= kHiRegnum && regno <= kHiloRegnum) {
    return IsIntMode(info) &&
           (size <= units_per_word || (regno == kHiRegnum && size == 2 * units_per_word));
  }
  return false;
}

HardRegSet FixedRegSet(const MipsTargetConfig& cfg) {
  HardRegSet s;
  for (int r : {0, 1, 26, 27, 28, 29, 31, 67}) {
    s.SetBit(r);
  }
  if (cfg.soft_float) {
    for (int r = kFirstFprRegnum; r <= kLastFprRegnum; ++r) {
      s.SetBit(r);
    }
  }
  return s;
}

HardRegSet CallUsedRegSet(const MipsTargetConfig& cfg) {
  HardRegSet s = FixedRegSet(cfg);
  for (int r = 2; r <= 15; ++r) {
    s.SetBit(r);
  }
  s.SetBit(24);
  s.SetBit(25);
  for (int r = 32; r <= 51; ++r) {
    s.SetBit(r);
  }
  for (int r = 64; r <= 67; ++r) {
    s.SetBit(r);
  }
  return s;
}

HardRegSet CallFixedRegSet(const MipsTargetConfig& cfg) {
  // Mirrors `regclass.c:376-393` (`init_reg_sets_1`: initializes
  // `call_fixed_regs` from `fixed_regs`) followed by `toplev.c:2030-2031` ->
  // `caller-save.c:98-209` (`init_caller_save`). When `flag_caller_saves` is
  // active:
  //   - Odd `-mfp32` caller-saved FPRs (`33, 35, ..., 51`) fail
  //     `choose_hard_reg_mode(r, 1)` (`HARD_REGNO_MODE_OK == 0`,
  //     `caller-save.c:116-121`).
  //   - `HI`/`LO`/`HILO` (`64..66`) have no direct register<->memory `movsi`/
  //     `movdi` constraint in `config/mips/mips.md` (`caller-save.c:186-203`).
  // (`FPSW = 67` is already set in `FixedRegSet(cfg)`.)
  HardRegSet s = FixedRegSet(cfg);
  if (!cfg.caller_saves) {
    return s;
  }
  if (!cfg.soft_float && !cfg.float_64bit) {
    for (int r = 33; r <= 51; r += 2) {
      s.SetBit(r);
    }
  }
  s.SetBit(kHiRegnum);
  s.SetBit(kLoRegnum);
  s.SetBit(kHiloRegnum);
  return s;
}

HardRegSet EliminableRegSet() {
  HardRegSet s;
  s.SetBit(kArgPointerRegnum);
  s.SetBit(kFramePointerRegnum);
  return s;
}

int FloorLog2(int x) {
  if (x <= 0) {
    return -1;
  }
  return 31 - __builtin_clz(static_cast<unsigned int>(x));
}

int ComputeAllocnoPriority(int n_refs, int live_length, int size) {
  if (size == 0) {
    size = 1;
  }
  if (live_length == 0) {
    live_length = -1;
  }
  return static_cast<int>((static_cast<double>(FloorLog2(n_refs) * n_refs) / live_length) *
                          10000.0 * size);
}

bool IsMipsMatchScratchParallel(const RtlExpr& parallel_expr) {
  if (parallel_expr.op != RtlOp::kParallel || ExprContainsOp(parallel_expr, RtlOp::kCall) ||
      ExprContainsOp(parallel_expr, RtlOp::kUnspecVolatile) ||
      ExprContainsOp(parallel_expr, RtlOp::kAsmOperands)) {
    return false;
  }
  bool has_clobber = false;
  for (const RtlExpr& elem : parallel_expr.children) {
    if (elem.op == RtlOp::kClobber) {
      has_clobber = true;
      break;
    }
  }
  if (!has_clobber) {
    return false;
  }
  for (const RtlExpr& elem : parallel_expr.children) {
    if (elem.op != RtlOp::kSet || elem.children.size() != 2) {
      continue;
    }
    const RtlExpr& dst = elem.children[0];
    const RtlExpr& src = elem.children[1];
    for (const MipsMatchScratchRule& rule : kMipsMatchScratchRules) {
      if (SetMatchesScratchRule(dst, src, rule)) {
        return true;
      }
    }
  }
  return false;
}

bool IsMipsRegClassLikelySpilled(MipsRegClass cls) {
  switch (cls) {
    case MipsRegClass::kHiReg:
    case MipsRegClass::kLoReg:
    case MipsRegClass::kHiloReg:
    case MipsRegClass::kStRegs:
      return true;
    default:
      return false;
  }
}

std::vector<MipsMatchScratchSpec> CollectMipsMatchScratchSpecs(const RtlExpr& parallel_expr,
                                                               const MipsTargetConfig& mips_cfg) {
  std::vector<MipsMatchScratchSpec> specs;
  if (!IsMipsMatchScratchParallel(parallel_expr)) {
    return specs;
  }

  // Determine the ordered per-clobber `match_scratch` constraint classes for
  // pre-`block_alloc` `(clobber (scratch:M))` operands from `config/mips/mips.md`.
  // `std::nullopt` marks `*X` (skipped by `local-alloc.c:353-355`).
  std::vector<std::optional<MipsRegClass>> scratch_classes;
  std::vector<bool> scratch_earlyclobbers;
  int total_clobbers = 0;
  for (const RtlExpr& elem : parallel_expr.children) {
    if (elem.op == RtlOp::kClobber && elem.children.size() == 1) {
      ++total_clobbers;
    }
  }
  const RtlExpr* first_set = nullptr;
  for (const RtlExpr& elem : parallel_expr.children) {
    if (elem.op == RtlOp::kSet && elem.children.size() == 2) {
      first_set = &elem;
      break;
    }
  }
  if (first_set != nullptr) {
    const RtlExpr& dst = first_set->children[0];
    const RtlExpr& src = first_set->children[1];
    if (dst.op == RtlOp::kMem && dst.mode == RtlMachineMode::kBlk && src.op == RtlOp::kMem &&
        src.mode == RtlMachineMode::kBlk) {
      // `movstrsi_internal*` (`config/mips/mips.md:3587-3668`): 4x `"=&d"`.
      scratch_classes = {MipsRegClass::kGrRegs, MipsRegClass::kGrRegs, MipsRegClass::kGrRegs,
                         MipsRegClass::kGrRegs};
      scratch_earlyclobbers = {true, true, true, true};
    } else if (src.op == RtlOp::kFfs) {
      // `ffssi2` / `ffsdi2` (`config/mips/mips.md:1596-1636`): 2x `"=&d"`.
      scratch_classes = {MipsRegClass::kGrRegs, MipsRegClass::kGrRegs};
      scratch_earlyclobbers = {true, true};
    } else if (src.op == RtlOp::kFix) {
      // `fix_trunc{df,sf}{si,di}2` (`config/mips/mips.md:2485-2574`):
      // alt 1 (`*f`) uses `*X` for the FP scratch when op0 is an FP hard reg
      // (`local-alloc.c:320-322, 353-355`), and alts 2-3 (`R,o` `MEM` dest)
      // mark operand 2 earlyclobber (`"&d"`).
      const bool dst_is_fp_hard = dst.op == RtlOp::kReg && !dst.IsArgPointerReg() &&
                                  dst.RegNo() >= kFirstFprRegnum && dst.RegNo() <= kLastFprRegnum;
      const std::optional<MipsRegClass> fp_scr =
          (dst_is_fp_hard || mips_cfg.soft_float)
              ? std::nullopt
              : std::optional<MipsRegClass>(MipsRegClass::kFpRegs);
      if (dst.mode == RtlMachineMode::kDi) {
        scratch_classes = {fp_scr};
        scratch_earlyclobbers = {false};
      } else {
        scratch_classes = {MipsRegClass::kGrRegs, fp_scr};
        scratch_earlyclobbers = {dst.op == RtlOp::kMem, false};
      }
    } else if (src.op == RtlOp::kDiv || src.op == RtlOp::kMod || src.op == RtlOp::kUdiv ||
               src.op == RtlOp::kUmod) {
      // `divmod*`/`udivmod*`/`div*`/`mod*`/`udiv*`/`umod*`
      // (`config/mips/mips.md:1285-1482`): `"=l"`, `"=h"`, `"=a"`.
      scratch_classes = {MipsRegClass::kLoReg, MipsRegClass::kHiReg, MipsRegClass::kHiloReg};
    } else if (src.op == RtlOp::kTruncate && ExprContainsOp(src, RtlOp::kMult)) {
      // `smul*3_highpart` / `umul*3_highpart` (`config/mips/mips.md:986-1072`):
      // `"=l"`, `"=a"`.
      scratch_classes = {MipsRegClass::kLoReg, MipsRegClass::kHiloReg};
    } else if (src.op == RtlOp::kPlus && ExprContainsOp(src, RtlOp::kMult)) {
      if (dst.mode == RtlMachineMode::kSi) {
        // `madsi` (`config/mips/mips.md:1082-1088`): `"=h"`, `"=a"`.
        scratch_classes = {MipsRegClass::kHiReg, MipsRegClass::kHiloReg};
      } else if (total_clobbers == 1) {
        // `maddi` / `umaddi` (`config/mips/mips.md:1095-1102, 1124-1131`): `"=a"`.
        scratch_classes = {MipsRegClass::kHiloReg};
      } else {
        // `maddi_64bit` / `umaddi_64bit` (`config/mips/mips.md:1109-1117, 1138-1146`):
        // `"=l"`, `"=h"`.
        scratch_classes = {MipsRegClass::kLoReg, MipsRegClass::kHiReg};
      }
    } else if (src.op == RtlOp::kMult) {
      const bool is_widening =
          dst.mode == RtlMachineMode::kDi && src.children.size() == 2 &&
          (src.children[0].op == RtlOp::kSignExtend || src.children[0].op == RtlOp::kZeroExtend);
      if (is_widening && total_clobbers == 1) {
        // `mulsidi3_internal` / `umulsidi3_internal`
        // (`config/mips/mips.md:963-967, 1014-1018`): `"=a"`.
        scratch_classes = {MipsRegClass::kHiloReg};
      } else if (is_widening && total_clobbers == 2) {
        // `mulsidi3_64bit` / `umulsidi3_64bit`
        // (`config/mips/mips.md:974-979, 1025-1030`): `"=l"`, `"=h"`.
        scratch_classes = {MipsRegClass::kLoReg, MipsRegClass::kHiReg};
      } else if (total_clobbers == 2) {
        // `mulsi3_internal` / `muldi3_internal`
        // (`config/mips/mips.md:848-853, 912-917`): `"=h"`, `"=a"`.
        scratch_classes = {MipsRegClass::kHiReg, MipsRegClass::kHiloReg};
      } else if (total_clobbers >= 3) {
        // `mulsi3_r4000` (`860-866`), `mulsi3_r4650` (`883-889`),
        // `muldi3_r4000` (`924-930`): `"=h"`, `"=l"`, `"=a"`.
        scratch_classes = {MipsRegClass::kHiReg, MipsRegClass::kLoReg, MipsRegClass::kHiloReg};
      }
    }
  }

  size_t clobber_idx = 0;
  for (size_t child_idx = 0; child_idx < parallel_expr.children.size(); ++child_idx) {
    const RtlExpr& elem = parallel_expr.children[child_idx];
    if (elem.op != RtlOp::kClobber || elem.children.size() != 1) {
      continue;
    }
    const RtlExpr& inner = elem.children[0];
    const RegModeInfo mode{inner.mode, inner.raw_mode};
    const bool is_earlyclobber =
        clobber_idx < scratch_earlyclobbers.size() && scratch_earlyclobbers[clobber_idx];
    if (inner.op == RtlOp::kReg && !inner.IsArgPointerReg()) {
      const int hr = inner.RegNo();
      const bool is_fixed = (hr == 0 || hr == 1 || hr == 26 || hr == 27 || hr == 28 || hr == 29 ||
                             hr == 31 || hr == 67);
      if (hr >= 0 && hr < kFirstPseudoRegister && !is_fixed) {
        specs.push_back(MipsMatchScratchSpec{
            .reg_class = RegNoRegClass(hr),
            .mode = mode,
            .allocated_hard_reg = hr,
            .earlyclobber = is_earlyclobber,
            .parallel_child_idx = child_idx,
        });
      }
    } else if (inner.op == RtlOp::kScratch && clobber_idx < scratch_classes.size() &&
               scratch_classes[clobber_idx].has_value()) {
      specs.push_back(MipsMatchScratchSpec{
          .reg_class = *scratch_classes[clobber_idx],
          .mode = mode,
          .allocated_hard_reg = -1,
          .earlyclobber = is_earlyclobber,
          .parallel_child_idx = child_idx,
      });
    }
    ++clobber_idx;
  }
  return specs;
}

void CollectUsedPseudoRegsInExpr(const RtlExpr& expr, bool in_mem_addr,
                                 absl::btree_set<int>* used_pseudos,
                                 absl::btree_map<int, int>* read_counts,
                                 absl::btree_set<int>* mem_addr_pseudos) {
  if (expr.op == RtlOp::kReg) {
    if (!expr.IsArgPointerReg() && expr.RegNo() >= kFirstPseudoRegister) {
      const int regno = expr.RegNo();
      used_pseudos->insert(regno);
      if (read_counts != nullptr) {
        ++(*read_counts)[regno];
      }
      if (in_mem_addr && mem_addr_pseudos != nullptr) {
        mem_addr_pseudos->insert(regno);
      }
    }
    return;
  }
  const bool child_in_mem_addr = in_mem_addr || expr.op == RtlOp::kMem;
  for (const RtlExpr& child : expr.children) {
    CollectUsedPseudoRegsInExpr(child, child_in_mem_addr, used_pseudos, read_counts,
                                mem_addr_pseudos);
  }
}

void CollectInsnElementUsesAndDefs(const RtlExpr& elem, absl::btree_set<int>* used_pseudos,
                                   absl::btree_set<int>* defined_pseudos,
                                   absl::btree_map<int, int>* read_counts,
                                   absl::btree_set<int>* mem_addr_pseudos) {
  if ((elem.op == RtlOp::kSet || elem.op == RtlOp::kClobber) && !elem.children.empty()) {
    const RtlExpr& dst = elem.children[0];
    const RtlExpr* inner_dst = &dst;
    bool is_bitfield_extract = false;
    while (inner_dst->op == RtlOp::kSubreg || inner_dst->op == RtlOp::kStrictLowPart ||
           inner_dst->op == RtlOp::kZeroExtract || inner_dst->op == RtlOp::kSignExtract) {
      if (inner_dst->op == RtlOp::kZeroExtract || inner_dst->op == RtlOp::kSignExtract) {
        is_bitfield_extract = true;
        for (size_t i = 1; i < inner_dst->children.size(); ++i) {
          CollectUsedPseudoRegsInExpr(inner_dst->children[i], false, used_pseudos, read_counts,
                                      mem_addr_pseudos);
        }
      }
      if (inner_dst->children.empty()) {
        break;
      }
      inner_dst = &inner_dst->children[0];
    }

    if (inner_dst->op == RtlOp::kReg) {
      if (!inner_dst->IsArgPointerReg() && inner_dst->RegNo() >= kFirstPseudoRegister) {
        defined_pseudos->insert(inner_dst->RegNo());
        if (is_bitfield_extract) {
          used_pseudos->insert(inner_dst->RegNo());
          if (read_counts != nullptr) {
            ++(*read_counts)[inner_dst->RegNo()];
          }
        }
      }
    } else {
      CollectUsedPseudoRegsInExpr(dst, false, used_pseudos, read_counts, mem_addr_pseudos);
    }

    // Mirrors `regclass.c:839-908` + `config/mips/mips.md:1082-1151`
    // (`madsi`/`maddi`/`maddi_64bit`/`umaddi`/`umaddi_64bit`): operand 0 has
    // constraint `"+l"`/`"+x"`/`"+a"` and its RHS accumulator is `(match_dup 0)`,
    // which `regclass()` skips when summing `0..noperands-1` operand costs.
    if (elem.op == RtlOp::kSet && elem.children.size() == 2 && dst.op == RtlOp::kReg &&
        !dst.IsArgPointerReg() && dst.RegNo() >= kFirstPseudoRegister &&
        elem.children[1].op == RtlOp::kPlus && elem.children[1].children.size() == 2 &&
        elem.children[1].children[0].op == RtlOp::kMult && elem.children[1].children[1] == dst) {
      CollectUsedPseudoRegsInExpr(elem.children[1].children[0], false, used_pseudos, read_counts,
                                  mem_addr_pseudos);
      CollectUsedPseudoRegsInExpr(elem.children[1].children[1], false, used_pseudos,
                                  /*read_counts=*/nullptr, mem_addr_pseudos);
      return;
    }

    for (size_t i = 1; i < elem.children.size(); ++i) {
      CollectUsedPseudoRegsInExpr(elem.children[i], false, used_pseudos, read_counts,
                                  mem_addr_pseudos);
    }
    return;
  }

  if (elem.op == RtlOp::kParallel) {
    // Mirrors `regclass.c:839-908` + `config/mips/mips.md:1285-1369`
    // (`divmodsi4`/`divmoddi4`/`udivmodsi4`/`udivmoddi4`): the second `SET`'s
    // `(mod/umod (match_dup 1) (match_dup 2))` duplicates operands 1 and 2 of
    // the sibling `(div/udiv op1 op2)` `SET` and must not double-count
    // `read_counts`.
    const RtlExpr* div_src = nullptr;
    for (const RtlExpr& sub : elem.children) {
      if (sub.op == RtlOp::kSet && sub.children.size() == 2 &&
          (sub.children[1].op == RtlOp::kDiv || sub.children[1].op == RtlOp::kUdiv) &&
          sub.children[1].children.size() == 2) {
        div_src = &sub.children[1];
        break;
      }
    }
    for (const RtlExpr& sub : elem.children) {
      const bool is_dup_mod_set =
          div_src != nullptr && sub.op == RtlOp::kSet && sub.children.size() == 2 &&
          sub.children[1].children.size() == 2 && sub.children[1].mode == div_src->mode &&
          ((div_src->op == RtlOp::kDiv && sub.children[1].op == RtlOp::kMod) ||
           (div_src->op == RtlOp::kUdiv && sub.children[1].op == RtlOp::kUmod)) &&
          sub.children[1].children[0] == div_src->children[0] &&
          sub.children[1].children[1] == div_src->children[1];
      CollectInsnElementUsesAndDefs(sub, used_pseudos, defined_pseudos,
                                    is_dup_mod_set ? nullptr : read_counts, mem_addr_pseudos);
    }
    return;
  }

  CollectUsedPseudoRegsInExpr(elem, false, used_pseudos, read_counts, mem_addr_pseudos);
}

void CollectSingleRegMdOutputClasses(const RtlExpr& pat, const MipsTargetConfig& mips_cfg,
                                     absl::btree_map<int, MipsRegClass>* single_md_dests) {
  auto check_highpart_or_64bit_mulsidi = [&](const RtlExpr& elem) {
    if (elem.op != RtlOp::kSet || elem.children.size() != 2 || elem.children[0].op != RtlOp::kReg ||
        elem.children[0].IsArgPointerReg() || elem.children[0].RegNo() < kFirstPseudoRegister) {
      return;
    }
    const int dst_regno = elem.children[0].RegNo();
    const RtlExpr& src = elem.children[1];
    // `smulsi3_highpart` / `umulsi3_highpart`: `(truncate:SI (lshiftrt:DI (mult:DI ...) 32))`
    // has output constraint `"=h"` (`HI_REG`, size 1, `config/mips/mips.md:986-1072`).
    if (src.op == RtlOp::kTruncate && src.children.size() == 1 &&
        src.children[0].op == RtlOp::kLshiftrt && src.children[0].children.size() == 2 &&
        src.children[0].children[0].op == RtlOp::kMult) {
      (*single_md_dests)[dst_regno] = MipsRegClass::kHiReg;
      return;
    }
    // `mulsidi3_64bit` / `umulsidi3_64bit` (`TARGET_64BIT`): output constraint
    // `"=a"` (`HILO_REG`, size 1, `config/mips/mips.md:974-979, 1025-1030`).
    if (mips_cfg.gp_64bit && elem.children[0].mode == RtlMachineMode::kDi &&
        src.op == RtlOp::kMult && src.mode == RtlMachineMode::kDi) {
      (*single_md_dests)[dst_regno] = MipsRegClass::kHiloReg;
      return;
    }
  };

  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& sub : pat.children) {
      check_highpart_or_64bit_mulsidi(sub);
    }
    // `mulsi3_internal` / `muldi3_internal` (`mips_cpu != R4000`): 3-element
    // `parallel [(set (reg p) (mult:SI/DI ...)) (clobber hi) (clobber lo)]`
    // has output constraint `"=l"` (`LO_REG`, size 1,
    // `config/mips/mips.md:848-853, 912-917`). By contrast, `mulsi3_r4000`
    // (`config/mips/mips.md:860-866`) has 4 elements and `"=d"`.
    if (pat.children.size() == 3 && pat.children[0].op == RtlOp::kSet &&
        pat.children[0].children.size() == 2 && pat.children[0].children[0].op == RtlOp::kReg &&
        !pat.children[0].children[0].IsArgPointerReg() &&
        pat.children[0].children[0].RegNo() >= kFirstPseudoRegister &&
        pat.children[0].children[1].op == RtlOp::kMult && pat.children[1].op == RtlOp::kClobber &&
        pat.children[2].op == RtlOp::kClobber &&
        (pat.children[0].children[0].mode != RtlMachineMode::kDi || mips_cfg.gp_64bit)) {
      (*single_md_dests)[pat.children[0].children[0].RegNo()] = MipsRegClass::kLoReg;
    }
  } else {
    check_highpart_or_64bit_mulsidi(pat);
  }
}

void CollectDiMultDestRegs(const RtlExpr& pat, absl::btree_set<int>* mult_di_dests,
                           bool* has_hard_non_hi_dest) {
  auto check_elem = [&](const RtlExpr& elem) {
    if (elem.op == RtlOp::kSet && elem.children.size() == 2 && elem.children[0].op == RtlOp::kReg &&
        elem.children[0].mode == RtlMachineMode::kDi && elem.children[1].op == RtlOp::kMult &&
        elem.children[1].mode == RtlMachineMode::kDi && !elem.children[0].IsArgPointerReg()) {
      if (elem.children[0].RegNo() >= kFirstPseudoRegister) {
        mult_di_dests->insert(elem.children[0].RegNo());
      } else if (has_hard_non_hi_dest != nullptr && elem.children[0].RegNo() != kHiRegnum) {
        *has_hard_non_hi_dest = true;
      }
    }
  };
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& sub : pat.children) {
      check_elem(sub);
    }
  } else {
    check_elem(pat);
  }
}

bool ExprContainsOp(const RtlExpr& root, RtlOp target_op) {
  bool found = false;
  root.Visit([&](const RtlExpr& n) {
    if (n.op == target_op) {
      found = true;
    }
  });
  return found;
}

void CollectHardAndScratchMdNeeds(const RtlExpr& pat, const MipsTargetConfig& mips_cfg,
                                  HardRegSet* needs) {
  if (pat.op != RtlOp::kParallel || pat.children.size() < 2 ||
      ExprContainsOp(pat, RtlOp::kAsmOperands)) {
    return;
  }
  auto is_clobber_scratch = [](const RtlExpr& e) {
    return e.op == RtlOp::kClobber && e.children.size() == 1 && e.children[0].op == RtlOp::kScratch;
  };
  const RtlExpr& e0 = pat.children[0];
  if (e0.op == RtlOp::kSet && e0.children.size() == 2) {
    const RtlExpr& dst = e0.children[0];
    const RtlExpr& src = e0.children[1];
    const int dst_hr =
        (dst.op == RtlOp::kReg && !dst.IsArgPointerReg() && dst.RegNo() < kFirstPseudoRegister)
            ? dst.RegNo()
            : -1;
    // `smulsi3_highpart` / `umulsi3_highpart` / `smuldi3_highpart` / `umuldi3_highpart`:
    // op0 `"=h"` (`64`), op3 `"=l"` (`65`), op4 `"=a"` (`66`) (`config/mips/mips.md:986-1072`).
    if (src.op == RtlOp::kTruncate && src.children.size() == 1 &&
        src.children[0].op == RtlOp::kLshiftrt && src.children[0].children.size() == 2 &&
        src.children[0].children[0].op == RtlOp::kMult) {
      if (dst_hr >= 0 && dst_hr != kHiRegnum) {
        needs->SetBit(kHiRegnum);
      }
      if (pat.children.size() >= 2 && is_clobber_scratch(pat.children[1])) {
        needs->SetBit(kLoRegnum);
      }
      if (pat.children.size() >= 3 && is_clobber_scratch(pat.children[2])) {
        needs->SetBit(kHiloRegnum);
      }
      return;
    }
    // `mulsidi3` / `umulsidi3` (`config/mips/mips.md:963-979, 1014-1030`):
    if (dst.mode == RtlMachineMode::kDi && src.op == RtlOp::kMult &&
        src.mode == RtlMachineMode::kDi) {
      if (!mips_cfg.gp_64bit) {
        if (dst_hr >= 0 && dst_hr != kHiRegnum) {
          needs->SetBit(kHiRegnum);
          needs->SetBit(kLoRegnum);
        }
        if (pat.children.size() >= 2 && is_clobber_scratch(pat.children[1])) {
          needs->SetBit(kHiloRegnum);
        }
      } else {
        if (dst_hr >= 0 && dst_hr != kHiloRegnum) {
          needs->SetBit(kHiloRegnum);
        }
        if (pat.children.size() >= 2 && is_clobber_scratch(pat.children[1])) {
          needs->SetBit(kLoRegnum);
        }
        if (pat.children.size() >= 3 && is_clobber_scratch(pat.children[2])) {
          needs->SetBit(kHiRegnum);
        }
      }
      return;
    }
    // `mulsi3_internal` / `muldi3_internal` (3-element) vs `mulsi3_r4000` (4-element)
    // (`config/mips/mips.md:848-930`):
    if (src.op == RtlOp::kMult) {
      if (pat.children.size() == 3) {
        if (dst_hr >= 0 && dst_hr != kLoRegnum) {
          needs->SetBit(kLoRegnum);
        }
        if (is_clobber_scratch(pat.children[1])) {
          needs->SetBit(kHiRegnum);
        }
        if (is_clobber_scratch(pat.children[2])) {
          needs->SetBit(kHiloRegnum);
        }
      } else if (pat.children.size() >= 4) {
        if (is_clobber_scratch(pat.children[1])) {
          needs->SetBit(kHiRegnum);
        }
        if (is_clobber_scratch(pat.children[2])) {
          needs->SetBit(kLoRegnum);
        }
        if (is_clobber_scratch(pat.children[3])) {
          needs->SetBit(kHiloRegnum);
        }
      }
      return;
    }
    // `divmodsi4` / `udivmodsi4` / `divmoddi4` / `udivmoddi4` (5-element)
    // (`config/mips/mips.md:1285-1369`):
    if ((src.op == RtlOp::kDiv || src.op == RtlOp::kUdiv) && pat.children.size() >= 5) {
      if (is_clobber_scratch(pat.children[2])) {
        needs->SetBit(kLoRegnum);
      }
      if (is_clobber_scratch(pat.children[3])) {
        needs->SetBit(kHiRegnum);
      }
      if (is_clobber_scratch(pat.children[4])) {
        needs->SetBit(kHiloRegnum);
      }
      return;
    }
  }
}

bool InsnHardClobbersHiLoForLocalAlloc(const RtlExpr& pat) {
  bool clobbers = false;
  pat.Visit([&](const RtlExpr& expr) {
    if (clobbers) {
      return;
    }
    if (expr.op == RtlOp::kCall || expr.op == RtlOp::kCallInsn) {
      clobbers = true;
      return;
    }
    if (expr.op == RtlOp::kReg && !expr.IsArgPointerReg() &&
        (expr.RegNo() == kHiRegnum || expr.RegNo() == kLoRegnum)) {
      clobbers = true;
    }
  });
  return clobbers;
}

bool InsnTouchesMdRegsOrCall(const RtlExpr& pat) {
  bool touches = false;
  pat.Visit([&](const RtlExpr& expr) {
    if (touches) {
      return;
    }
    if (expr.op == RtlOp::kCall || expr.op == RtlOp::kMult || expr.op == RtlOp::kDiv ||
        expr.op == RtlOp::kMod || expr.op == RtlOp::kUdiv || expr.op == RtlOp::kUmod) {
      touches = true;
      return;
    }
    if (expr.op == RtlOp::kReg && !expr.IsArgPointerReg() && expr.RegNo() >= kHiRegnum &&
        expr.RegNo() <= kHiRegnum + 2) {
      touches = true;
    }
  });
  return touches;
}

bool HasSideEffects(const RtlExpr& expr) {
  if (expr.flags.volatil || expr.op == RtlOp::kCall || expr.op == RtlOp::kUnspecVolatile ||
      expr.op == RtlOp::kAsmOperands || expr.op == RtlOp::kAsmInput) {
    return true;
  }
  for (const RtlExpr& child : expr.children) {
    if (HasSideEffects(child)) {
      return true;
    }
  }
  return false;
}

bool HasRegUnusedNote(const std::vector<RtlRegNote>& notes, const RtlExpr& dest) {
  for (const RtlRegNote& note : notes) {
    if (note.kind == RtlMachineMode::kRegUnused && note.datum == dest) {
      return true;
    }
  }
  return false;
}

bool HasRegUnusedNoteForRegno(const std::vector<RtlRegNote>& notes, int regno) {
  for (const RtlRegNote& note : notes) {
    if (note.kind == RtlMachineMode::kRegUnused && note.datum.op == RtlOp::kReg &&
        !note.datum.IsArgPointerReg() && note.datum.RegNo() == regno) {
      return true;
    }
  }
  return false;
}

const RtlExpr* SingleSet(const RtlPatternAndNotes& parsed) {
  if (parsed.pattern.op == RtlOp::kSet) {
    return &parsed.pattern;
  }
  if (parsed.pattern.op == RtlOp::kParallel) {
    const RtlExpr* found = nullptr;
    for (const RtlExpr& sub : parsed.pattern.children) {
      if (sub.op == RtlOp::kSet && !sub.children.empty() &&
          (!HasRegUnusedNote(parsed.reg_notes, sub.children[0]) || HasSideEffects(sub))) {
        if (found != nullptr) {
          return nullptr;
        }
        found = &sub;
      }
    }
    return found;
  }
  return nullptr;
}

const RtlExpr* UnwrapNoteStoresDest(const RtlExpr& orig_dest) {
  const RtlExpr* dest = &orig_dest;
  while ((dest->op == RtlOp::kSubreg && !dest->children.empty() &&
          (dest->children[0].op != RtlOp::kReg || dest->children[0].IsArgPointerReg() ||
           dest->children[0].RegNo() >= kFirstPseudoRegister)) ||
         dest->op == RtlOp::kZeroExtract || dest->op == RtlOp::kSignExtract ||
         dest->op == RtlOp::kStrictLowPart) {
    if (dest->children.empty()) {
      break;
    }
    dest = &dest->children[0];
  }
  return dest;
}

void NoteStores(const RtlExpr& pat,
                absl::FunctionRef<void(const RtlExpr& dest, const RtlExpr& setter)> fn) {
  if ((pat.op == RtlOp::kSet || pat.op == RtlOp::kClobber) && !pat.children.empty()) {
    fn(*UnwrapNoteStoresDest(pat.children[0]), pat);
    return;
  }
  if (pat.op == RtlOp::kParallel) {
    for (int i = static_cast<int>(pat.children.size()) - 1; i >= 0; --i) {
      const RtlExpr& y = pat.children[i];
      if ((y.op == RtlOp::kSet || y.op == RtlOp::kClobber) && !y.children.empty()) {
        fn(*UnwrapNoteStoresDest(y.children[0]), y);
      }
    }
  }
}

bool FirstFormatCharIsExpr(RtlOp op) {
  switch (op) {
    case RtlOp::kUnknown:
    case RtlOp::kNil:
    case RtlOp::kPc:
    case RtlOp::kCc0:
    case RtlOp::kReturn:
    case RtlOp::kParallel:
    case RtlOp::kSequence:
    case RtlOp::kCond:
    case RtlOp::kInsn:
    case RtlOp::kJumpInsn:
    case RtlOp::kCallInsn:
    case RtlOp::kCodeLabel:
    case RtlOp::kBarrier:
    case RtlOp::kNote:
    case RtlOp::kAddrVec:
    case RtlOp::kAsmInput:
    case RtlOp::kAsmOperands:
    case RtlOp::kUnspec:
    case RtlOp::kUnspecVolatile:
    case RtlOp::kReg:
    case RtlOp::kScratch:
    case RtlOp::kConstInt:
    case RtlOp::kConstDouble:
    case RtlOp::kConstString:
    case RtlOp::kSymbolRef:
    case RtlOp::kLabelRef:
      return false;
    default:
      return true;
  }
}

void VisitSetPreferenceEdges(const RtlExpr& pat,
                             absl::FunctionRef<void(int dest_pseudo, int src_pseudo)> fn) {
  auto extract_pseudo = [](const RtlExpr& e) -> int {
    if (e.IsPseudoReg()) {
      return e.RegNo();
    }
    if (e.op == RtlOp::kSubreg && !e.children.empty() && e.children[0].IsPseudoReg()) {
      return e.children[0].RegNo();
    }
    return -1;
  };
  NoteStores(pat, [&](const RtlExpr& orig_dest, const RtlExpr& setter) {
    if (setter.op != RtlOp::kSet || setter.children.size() < 2) {
      return;
    }
    const int d_p = extract_pseudo(orig_dest);
    if (d_p < kFirstPseudoRegister) {
      return;
    }
    const RtlExpr* src = &setter.children[1];
    if (FirstFormatCharIsExpr(src->op) && !src->children.empty()) {
      src = &src->children[0];
    }
    const int s_p = extract_pseudo(*src);
    if (s_p >= kFirstPseudoRegister && d_p != s_p) {
      fn(d_p, s_p);
    }
  });
}

bool ExprRefersToRegRange(int regno, int endregno, const RtlExpr& expr,
                          const MipsTargetConfig& mips_cfg) {
  if (expr.op == RtlOp::kReg) {
    const int r = expr.IsArgPointerReg() ? kArgPointerRegnum : expr.RegNo();
    const int nregs =
        r < kFirstPseudoRegister ? HardRegnoNregs(r, {expr.mode, expr.raw_mode}, mips_cfg) : 1;
    return endregno > r && regno < r + nregs;
  }
  if (expr.op == RtlOp::kSubreg && !expr.children.empty() && expr.children[0].op == RtlOp::kReg &&
      !expr.children[0].IsArgPointerReg() && expr.children[0].RegNo() < kFirstPseudoRegister) {
    const int inner_regno = expr.children[0].RegNo() + static_cast<int>(expr.int_val);
    const int inner_endregno =
        inner_regno + (inner_regno < kFirstPseudoRegister
                           ? HardRegnoNregs(regno, {expr.mode, expr.raw_mode}, mips_cfg)
                           : 1);
    return endregno > inner_regno && regno < inner_endregno;
  }
  for (const RtlExpr& child : expr.children) {
    if (ExprRefersToRegRange(regno, endregno, child, mips_cfg)) {
      return true;
    }
  }
  return false;
}

bool RegOverlapMentionedP(const RtlExpr& x, const RtlExpr& in, const MipsTargetConfig& mips_cfg) {
  int regno = -1;
  if (x.op == RtlOp::kSubreg && !x.children.empty() && x.children[0].op == RtlOp::kReg) {
    regno = x.children[0].IsArgPointerReg() ? kArgPointerRegnum : x.children[0].RegNo();
    if (regno < kFirstPseudoRegister) {
      regno += static_cast<int>(x.int_val);
    }
  } else if (x.op == RtlOp::kReg) {
    regno = x.IsArgPointerReg() ? kArgPointerRegnum : x.RegNo();
  } else {
    return false;
  }
  const int endregno =
      regno +
      (regno < kFirstPseudoRegister ? HardRegnoNregs(regno, {x.mode, x.raw_mode}, mips_cfg) : 1);
  return ExprRefersToRegRange(regno, endregno, in, mips_cfg);
}

namespace {

constexpr int kNumMipsRegClasses = 9;
constexpr int kInitRegClassCost = 10000;

constexpr std::array<int, kNumMipsRegClasses> kMipsRegClassSize = {
    0,   // NO_REGS
    32,  // GR_REGS
    32,  // FP_REGS
    1,   // HI_REG
    1,   // LO_REG
    1,   // HILO_REG
    2,   // MD_REGS
    1,   // ST_REGS
    68,  // ALL_REGS
};

// Mirrors `CLASS_MAX_NREGS(CLASS, MODE)` (`config/mips/mips.h:1606-1613`).
int ClassMaxNregs(int cls, const RegModeInfo& info, const MipsTargetConfig& cfg) {
  const int size = ModeByteSize(info);
  if (static_cast<MipsRegClass>(cls) == MipsRegClass::kFpRegs) {
    const int units8 = std::max(1, (size + 7) / 8);
    return cfg.float_64bit ? units8 : 2 * units8;
  }
  const int units_per_word = cfg.gp_64bit ? 8 : 4;
  return std::max(1, (size + units_per_word - 1) / units_per_word);
}

// Mirrors `REGISTER_MOVE_COST(FROM, TO)` (`config/mips/mips.h:2914-2925`),
// preserving GCC 2.7.2's exact line 2923 condition `(FROM) == HILO_REG`.
int MipsRegisterMoveCost(int from_cls, int to_cls) {
  const auto f = static_cast<MipsRegClass>(from_cls);
  const auto t = static_cast<MipsRegClass>(to_cls);
  if (f == MipsRegClass::kGrRegs && t == MipsRegClass::kGrRegs) {
    return 2;
  }
  if (f == MipsRegClass::kFpRegs && t == MipsRegClass::kFpRegs) {
    return 2;
  }
  if ((f == MipsRegClass::kGrRegs && t == MipsRegClass::kFpRegs) ||
      (f == MipsRegClass::kFpRegs && t == MipsRegClass::kGrRegs)) {
    return 4;
  }
  if ((f == MipsRegClass::kHiReg || f == MipsRegClass::kLoReg || f == MipsRegClass::kMdRegs ||
       f == MipsRegClass::kHiloReg) &&
      t == MipsRegClass::kGrRegs) {
    return 6;
  }
  if ((t == MipsRegClass::kHiReg || t == MipsRegClass::kLoReg || t == MipsRegClass::kMdRegs ||
       f == MipsRegClass::kHiloReg) &&
      f == MipsRegClass::kGrRegs) {
    return 6;
  }
  return 12;
}

struct MipsRegClassTables {
  std::array<std::array<int, kNumMipsRegClasses>, kNumMipsRegClasses> subunion{};
  std::array<std::array<int, kNumMipsRegClasses>, kNumMipsRegClasses> move_cost{};
  std::array<std::array<int, kNumMipsRegClasses>, kNumMipsRegClasses> may_move_cost{};
};

// Mirrors `regclass.c:236-354` (`init_reg_sets_1`).
const MipsRegClassTables& GetMipsRegClassTables() {
  static const MipsRegClassTables* tables = []() {
    auto* t = new MipsRegClassTables();
    std::array<HardRegSet, kNumMipsRegClasses> contents{};
    for (int i = 0; i < kNumMipsRegClasses; ++i) {
      contents[i] = RegClassContents(static_cast<MipsRegClass>(i));
    }
    auto is_subset = [](const HardRegSet& a, const HardRegSet& b) {
      return (a.lo & ~b.lo) == 0 && ((a.hi & 0xfULL) & ~(b.hi & 0xfULL)) == 0;
    };

    for (int i = 0; i < kNumMipsRegClasses; ++i) {
      for (int j = 0; j < kNumMipsRegClasses; ++j) {
        HardRegSet uni = contents[i];
        uni.Ior(contents[j]);
        int best_k = 0;
        for (int k = 0; k < kNumMipsRegClasses; ++k) {
          if (is_subset(contents[k], uni) && !is_subset(contents[k], contents[best_k])) {
            best_k = k;
          }
        }
        t->subunion[i][j] = best_k;
      }
    }

    std::array<std::vector<int>, kNumMipsRegClasses> subclasses;
    for (int i = 1; i < kNumMipsRegClasses; ++i) {
      for (int j = i + 1; j < kNumMipsRegClasses; ++j) {
        if (is_subset(contents[i], contents[j])) {
          subclasses[j].push_back(i);
        }
      }
    }

    for (int i = 0; i < kNumMipsRegClasses; ++i) {
      for (int j = 0; j < kNumMipsRegClasses; ++j) {
        int cost = (i == j) ? 2 : MipsRegisterMoveCost(i, j);
        for (int p2 : subclasses[j]) {
          if (p2 != i) {
            cost = std::max(cost, MipsRegisterMoveCost(i, p2));
          }
        }
        for (int p1 : subclasses[i]) {
          if (p1 != j) {
            cost = std::max(cost, MipsRegisterMoveCost(p1, j));
          }
          for (int p2 : subclasses[j]) {
            if (p1 != p2) {
              cost = std::max(cost, MipsRegisterMoveCost(p1, p2));
            }
          }
        }
        t->move_cost[i][j] = cost;
        t->may_move_cost[i][j] = is_subset(contents[i], contents[j]) ? 0 : cost;
      }
    }
    return t;
  }();
  return *tables;
}

// Mirrors `mips_char_to_class` (`config/mips/mips.c:3400-3408`).
int MipsCharToRegClass(char c, const MipsTargetConfig& cfg) {
  switch (c) {
    case 'd':
    case 'y':
      return static_cast<int>(MipsRegClass::kGrRegs);
    case 'f':
      return cfg.soft_float ? static_cast<int>(MipsRegClass::kNoRegs)
                            : static_cast<int>(MipsRegClass::kFpRegs);
    case 'h':
      return static_cast<int>(MipsRegClass::kHiReg);
    case 'l':
      return static_cast<int>(MipsRegClass::kLoReg);
    case 'a':
      return static_cast<int>(MipsRegClass::kHiloReg);
    case 'x':
      return static_cast<int>(MipsRegClass::kMdRegs);
    case 'z':
      return static_cast<int>(MipsRegClass::kStRegs);
    case 'b':
      return static_cast<int>(MipsRegClass::kAllRegs);
    default:
      return static_cast<int>(MipsRegClass::kNoRegs);
  }
}

bool IsConstantExpr(const RtlExpr& expr) {
  switch (expr.op) {
    case RtlOp::kConstInt:
    case RtlOp::kConstDouble:
    case RtlOp::kSymbolRef:
    case RtlOp::kLabelRef:
    case RtlOp::kConst:
    case RtlOp::kHigh:
      return true;
    default:
      return false;
  }
}

// Mirrors `CONST_OK_FOR_LETTER_P` (`config/mips/mips.h:1510-1525`).
bool MipsConstOkForLetterP(int64_t val, char c) {
  const uint64_t uval = static_cast<uint64_t>(val);
  switch (c) {
    case 'I':
      return static_cast<uint64_t>(val + 0x8000) < 0x10000ULL;
    case 'J':
      return val == 0;
    case 'K':
      return uval < 0x10000ULL;
    case 'L':
      return (val & 0x0000ffffLL) == 0 && ((val & ~int64_t{2147483647}) == 0 ||
                                           (val & ~int64_t{2147483647}) == ~int64_t{2147483647});
    case 'M':
      return !MipsConstOkForLetterP(val, 'I') && !MipsConstOkForLetterP(val, 'K') &&
             !MipsConstOkForLetterP(val, 'L');
    case 'N':
      return (val & ~int64_t{0x0000ffff}) == ~int64_t{0x0000ffff};
    case 'O':
      return val > 0 && (uval & (uval - 1)) == 0;
    case 'P':
      return val != 0 && (val & ~int64_t{0x0000ffff}) == 0;
    default:
      return false;
  }
}

// Mirrors `simple_memory_operand` (`config/mips/mips.c:520-559`) for `'R'` / `'Q'`.
bool IsSimpleMemoryOperand(const RtlExpr& op, const MipsTargetConfig& cfg) {
  if (op.op != RtlOp::kMem || op.children.empty()) {
    return false;
  }
  const int units_per_word = cfg.gp_64bit ? 8 : 4;
  if (ModeByteSize({op.mode, op.raw_mode}) > units_per_word) {
    return false;
  }
  const RtlExpr& addr = op.children[0];
  if (addr.op == RtlOp::kReg) {
    return true;
  }
  if (addr.op == RtlOp::kConstInt) {
    return MipsConstOkForLetterP(addr.int_val, 'I');
  }
  if (addr.op == RtlOp::kPlus && addr.children.size() == 2) {
    const RtlExpr& a0 = addr.children[0];
    const RtlExpr& a1 = addr.children[1];
    if (a0.op == RtlOp::kReg && a1.op == RtlOp::kConstInt &&
        MipsConstOkForLetterP(a1.int_val, 'I')) {
      return true;
    }
    if (a1.op == RtlOp::kReg && a0.op == RtlOp::kConstInt &&
        MipsConstOkForLetterP(a0.int_val, 'I')) {
      return true;
    }
  }
  return false;
}

// Mirrors `PREFERRED_RELOAD_CLASS` (`config/mips/mips.h:1561-1570`).
int MipsPreferredReloadClass(const RegModeInfo& mode, int cls, const MipsTargetConfig& cfg) {
  if (static_cast<MipsRegClass>(cls) != MipsRegClass::kAllRegs) {
    return cls;
  }
  if (IsFloatOrComplexFloatMode(mode)) {
    return cfg.soft_float ? static_cast<int>(MipsRegClass::kGrRegs)
                          : static_cast<int>(MipsRegClass::kFpRegs);
  }
  if (IsIntMode(mode) || mode.mode == RtlMachineMode::kNone) {
    return static_cast<int>(MipsRegClass::kGrRegs);
  }
  return cls;
}

// Mirrors `mips_secondary_reload_class` (`config/mips/mips.c:5582-5629`).
int MipsSecondaryReloadClass(int cls, const RegModeInfo& mode, const RtlExpr& x, bool in_p) {
  int regno = -1;
  if (x.op == RtlOp::kReg) {
    regno = x.IsArgPointerReg() ? kArgPointerRegnum : x.RegNo();
  } else if (x.op == RtlOp::kSubreg && !x.children.empty() && x.children[0].op == RtlOp::kReg) {
    regno = x.children[0].IsArgPointerReg() ? kArgPointerRegnum : x.children[0].RegNo();
  }
  const auto c = static_cast<MipsRegClass>(cls);
  const bool is_gp = (regno >= 0 && regno < kFirstFprRegnum);
  if (c == MipsRegClass::kHiloReg && regno != 0) {
    if (!in_p && is_gp && ModeByteSize(mode) <= 4) {
      return static_cast<int>(MipsRegClass::kNoRegs);
    }
    return static_cast<int>(MipsRegClass::kGrRegs);
  }
  if (regno == kHiloRegnum) {
    if (in_p && c == MipsRegClass::kGrRegs && ModeByteSize(mode) <= 4) {
      return static_cast<int>(MipsRegClass::kNoRegs);
    }
    return static_cast<int>(MipsRegClass::kGrRegs);
  }
  if (c == MipsRegClass::kHiReg || c == MipsRegClass::kLoReg || c == MipsRegClass::kMdRegs) {
    return is_gp ? static_cast<int>(MipsRegClass::kNoRegs)
                 : static_cast<int>(MipsRegClass::kGrRegs);
  }
  if (regno == kHiRegnum || regno == kLoRegnum) {
    return (c == MipsRegClass::kGrRegs) ? static_cast<int>(MipsRegClass::kNoRegs)
                                        : static_cast<int>(MipsRegClass::kGrRegs);
  }
  return static_cast<int>(MipsRegClass::kNoRegs);
}

// Mirrors `regclass.c:1404-1455` (`copy_cost`).
int RegclassCopyCost(const RtlExpr& x, const RegModeInfo& mode, int cls, int to_p,
                     const MipsTargetConfig& cfg, const MipsRegClassTables& tables) {
  if (x.op == RtlOp::kScratch) {
    return 0;
  }
  cls = MipsPreferredReloadClass(mode, cls, cfg);
  int sec_cls = static_cast<int>(MipsRegClass::kNoRegs);
  if (to_p == 1) {
    sec_cls = MipsSecondaryReloadClass(cls, mode, x, /*in_p=*/true);
  } else if (to_p == 0) {
    sec_cls = MipsSecondaryReloadClass(cls, mode, x, /*in_p=*/false);
  }
  if (sec_cls != static_cast<int>(MipsRegClass::kNoRegs)) {
    return tables.move_cost[sec_cls][cls] +
           RegclassCopyCost(x, mode, sec_cls, /*to_p=*/2, cfg, tables);
  }
  const int mem_move_cost = cfg.mem_move_cost_6 ? 6 : 4;
  if (x.op == RtlOp::kMem || cls == static_cast<int>(MipsRegClass::kNoRegs)) {
    return mem_move_cost;
  }
  if (x.op == RtlOp::kReg) {
    const int regno = x.IsArgPointerReg() ? kArgPointerRegnum : x.RegNo();
    return tables.move_cost[static_cast<int>(RegNoRegClass(regno))][cls];
  }
  return 2;
}

struct RegclassCosts {
  std::array<int, kNumMipsRegClasses> cost{};
  int mem_cost = 0;
};

// Mirrors `regclass.c:1467-1613` (`record_address_regs`) on MIPS
// (`MAX_REGS_PER_ADDRESS == 1`, `BASE_REG_CLASS == GR_REGS`, `INDEX_REG_CLASS == NO_REGS`).
void RecordAddressRegs(const RtlExpr& x, int cls, int scale, const MipsTargetConfig& cfg,
                       const MipsRegClassTables& tables,
                       absl::btree_map<int, RegclassCosts>* costs) {
  switch (x.op) {
    case RtlOp::kConstInt:
    case RtlOp::kConst:
    case RtlOp::kCc0:
    case RtlOp::kPc:
    case RtlOp::kSymbolRef:
    case RtlOp::kLabelRef:
      return;
    case RtlOp::kPlus:
      if (!x.children.empty()) {
        const RtlExpr* arg0 = &x.children[0];
        if (arg0->op == RtlOp::kSubreg && !arg0->children.empty()) {
          arg0 = &arg0->children[0];
        }
        RecordAddressRegs(*arg0, cls, scale, cfg, tables, costs);
      }
      return;
    case RtlOp::kReg:
      if (!x.IsArgPointerReg() && x.RegNo() >= kFirstPseudoRegister) {
        const int mem_move_cost = cfg.mem_move_cost_6 ? 6 : 4;
        RegclassCosts& pp = (*costs)[x.RegNo()];
        pp.mem_cost += (mem_move_cost * scale) / 2;
        for (int c = 0; c < kNumMipsRegClasses; ++c) {
          pp.cost[c] += (tables.may_move_cost[c][cls] * scale) / 2;
        }
      }
      return;
    default:
      for (const RtlExpr& ch : x.children) {
        RecordAddressRegs(ch, cls, scale, cfg, tables, costs);
      }
      return;
  }
}

struct RegclassInsnDesc {
  int n_alts = 0;
  std::vector<const RtlExpr*> ops;
  std::vector<RegModeInfo> modes;
  std::vector<std::string> constraints;
};

int CountConstraintAlternatives(const std::string& c) {
  int alts = 1;
  for (char ch : c) {
    if (ch == ',') {
      ++alts;
    }
  }
  return alts;
}

// Extracts operand expressions and GCC 2.7.2 `config/mips/mips.md` constraint
// strings for any instruction touching a float/complex-float pseudo (directly
// or via `SUBREG`).
bool ExtractMipsInsnRegclassDesc(const RtlPatternAndNotes& pn, const MipsTargetConfig& cfg,
                                 RegclassInsnDesc* desc) {
  const RtlExpr& pat = pn.pattern;
  const RtlExpr* sset = SingleSet(pn);

  if (sset != nullptr && sset->children.size() == 2) {
    const RtlExpr& dst = sset->children[0];
    const RtlExpr& src = sset->children[1];
    const RegModeInfo dst_mode{dst.mode, dst.raw_mode};
    const RegModeInfo src_mode{src.mode, src.raw_mode};

    // Plain moves (`movsf_internal*`, `movdf_internal*`, `movsi_internal2`,
    // `movdi`/`movhi`/`movqi`).
    const bool is_move_rhs = src.op == RtlOp::kReg || src.op == RtlOp::kSubreg ||
                             src.op == RtlOp::kMem || IsConstantExpr(src);
    if (is_move_rhs) {
      desc->ops = {&dst, &src};
      desc->modes = {dst_mode, dst_mode};
      if (dst.mode == RtlMachineMode::kSf) {
        if (!cfg.soft_float) {
          // `movsf_internal1` (`config/mips/mips.md:3449-3451`).
          desc->constraints = {"=f,f,f,f,R,m,*f,*d,*d,*d,*d,*R,*m",
                               "f,G,R,Fm,fG,fG,*d,*f,*G*d,*R,*F*m,*d,*d"};
        } else {
          // `movsf_internal2` (`config/mips/mips.md:3463-3465`).
          desc->constraints = {"=d,d,d,R,m", "Gd,R,Fm,d,d"};
        }
      } else if (dst.mode == RtlMachineMode::kDf) {
        if (!cfg.soft_float && !cfg.single_float) {
          if (cfg.float_64bit && !cfg.gp_64bit) {
            // `movdf_internal1a` (`config/mips/mips.md:3511-3513`).
            desc->constraints = {"=f,f,R,R,o,o,f,*d,*d,*d,*o,*R", "f,o,f,G,f,G,F,*F,*o,*R,*d,*d"};
          } else {
            // `movdf_internal1` (`config/mips/mips.md:3497-3499`).
            desc->constraints = {"=f,f,f,R,o,f,*f,*d,*d,*d,*d,*R,*o",
                                 "f,R,o,fG,fG,F,*d,*f,*d*G,*R,*o*F,*d,*d"};
          }
        } else {
          // `movdf_internal2` (`config/mips/mips.md:3527-3529`).
          desc->constraints = {"=d,d,d,R,o", "dG,R,oF,d,d"};
        }
      } else if (dst.mode == RtlMachineMode::kDi) {
        if (!cfg.gp_64bit) {
          // `movdi_internal` (`config/mips/mips.md:3037-3039`).
          desc->constraints = {"=d,d,d,d,R,o,*d,*x", "d,iF,R,o,d,d,*x,*d"};
        } else {
          // `movdi_internal2` (`config/mips/mips.md:3061-3063`).
          desc->constraints = {"=d,d,d,d,d,d,R,m,*d,*x,*a", "d,S,IKL,Mnis,R,m,dJ,dJ,*x,*d,*I"};
        }
      } else if (IsIntMode(dst_mode)) {
        // `movsi_internal2` (`config/mips/mips.md:3290-3292`) and equivalent
        // `QI`/`HI` move constraints (all non-`*` reg alternatives are `GR_REGS`).
        desc->constraints = {"=d,d,d,d,d,d,R,m,*d,*z,*x,*d,*x,*d",
                             "d,S,IKL,Mnis,R,m,dJ,dJ,*z,*d,I,*x,*d,*a"};
      } else {
        return false;
      }
      desc->n_alts = CountConstraintAlternatives(desc->constraints[0]);
      return true;
    }

    // `fix_trunc{df,sf}{si,di}2` (`config/mips/mips.md:2485-2574`).
    if ((src.op == RtlOp::kFix || src.op == RtlOp::kUnsignedFix) && src.children.size() == 1) {
      desc->ops = {&dst, &src.children[0]};
      desc->modes = {dst_mode, {src.children[0].mode, src.children[0].raw_mode}};
      desc->constraints = {"=d,*f,R,o", "f,*f,f,f"};
      desc->n_alts = 4;
      return true;
    }

    // `float{si,di}{sf,df}2` (`config/mips/mips.md:2595-2649`).
    if ((src.op == RtlOp::kFloat || src.op == RtlOp::kUnsignedFloat) && src.children.size() == 1) {
      desc->ops = {&dst, &src.children[0]};
      desc->modes = {dst_mode, {src.children[0].mode, src.children[0].raw_mode}};
      desc->constraints = {"=f,f,f", "d,R,m"};
      desc->n_alts = 3;
      return true;
    }

    // Pure FP unary (`abs`, `neg`, `sqrt`, `float_extend`, `float_truncate`).
    if ((src.op == RtlOp::kFloatExtend || src.op == RtlOp::kFloatTruncate ||
         src.op == RtlOp::kSqrt ||
         ((src.op == RtlOp::kAbs || src.op == RtlOp::kNeg) &&
          IsFloatOrComplexFloatMode(dst_mode))) &&
        src.children.size() == 1) {
      desc->ops = {&dst, &src.children[0]};
      desc->modes = {dst_mode, {src.children[0].mode, src.children[0].raw_mode}};
      desc->constraints = {"=f", "f"};
      desc->n_alts = 1;
      return true;
    }

    // Pure FP binary (`add`, `sub`, `mul`, `div` in float mode).
    if (IsFloatOrComplexFloatMode(dst_mode) &&
        (src.op == RtlOp::kPlus || src.op == RtlOp::kMinus || src.op == RtlOp::kMult ||
         src.op == RtlOp::kDiv) &&
        src.children.size() == 2) {
      desc->ops = {&dst, &src.children[0], &src.children[1]};
      desc->modes = {dst_mode,
                     {src.children[0].mode, src.children[0].raw_mode},
                     {src.children[1].mode, src.children[1].raw_mode}};
      desc->constraints = {"=f", "f", "f"};
      desc->n_alts = 1;
      return true;
    }

    // FP compare (`seq_df`..`sge_sf`, `config/mips/mips.md:5574-5776`).
    if ((src.op == RtlOp::kEq || src.op == RtlOp::kNe || src.op == RtlOp::kLt ||
         src.op == RtlOp::kLe || src.op == RtlOp::kGt || src.op == RtlOp::kGe) &&
        src.children.size() == 2 &&
        (IsFpCcMode(src_mode) ||
         IsFloatOrComplexFloatMode({src.children[0].mode, src.children[0].raw_mode}))) {
      desc->ops = {&src.children[0], &src.children[1]};
      desc->modes = {{src.children[0].mode, src.children[0].raw_mode},
                     {src.children[1].mode, src.children[1].raw_mode}};
      desc->constraints = {"f", "f"};
      desc->n_alts = 1;
      return true;
    }

    // MIPS IV FP conditional move (`config/mips/mips.md:6521-6570`).
    if (IsFloatOrComplexFloatMode(dst_mode) && src.op == RtlOp::kIfThenElse &&
        src.children.size() == 3) {
      desc->ops = {&dst, &src.children[1], &src.children[2]};
      desc->modes = {dst_mode, dst_mode, dst_mode};
      desc->constraints = {"=f,f", "f,0", "0,f"};
      desc->n_alts = 2;
      return true;
    }

    // MD-class output patterns (`config/mips/mips.md:848-1146`):
    // - `smul{si,di}3_highpart` / `umul{si,di}3_highpart` (`986-1072`): `"=h"`.
    // - `mulsidi3_internal` / `umulsidi3_internal` (`963-968, 1014-1019`): `"=x"`.
    // - `mulsidi3_64bit` / `umulsidi3_64bit` (`974-980, 1025-1031`): `"=a"`.
    // - `mul{si,di}3_internal` (`848-854, 912-918`, 3-element `PARALLEL`): `"=l"`.
    // - `madsi` (`1082-1088`): `"+l"`, `maddi`/`umaddi` (`1095-1146`): `"+x"`/`"+a"`.
    auto unwrap_extend = [](const RtlExpr& e) -> const RtlExpr& {
      if ((e.op == RtlOp::kSignExtend || e.op == RtlOp::kZeroExtend) && !e.children.empty()) {
        return e.children[0];
      }
      return e;
    };
    if (src.op == RtlOp::kTruncate && src.children.size() == 1 &&
        src.children[0].op == RtlOp::kLshiftrt && src.children[0].children.size() == 2 &&
        src.children[0].children[0].op == RtlOp::kMult &&
        src.children[0].children[0].children.size() == 2) {
      const RtlExpr& m0 = unwrap_extend(src.children[0].children[0].children[0]);
      const RtlExpr& m1 = unwrap_extend(src.children[0].children[0].children[1]);
      desc->ops = {&dst, &m0, &m1};
      desc->modes = {dst_mode, {m0.mode, m0.raw_mode}, {m1.mode, m1.raw_mode}};
      desc->constraints = {"=h", "d", "d"};
      desc->n_alts = 1;
      return true;
    }
    if (dst.mode == RtlMachineMode::kDi && src.op == RtlOp::kMult &&
        src.mode == RtlMachineMode::kDi && src.children.size() == 2 &&
        (src.children[0].op == RtlOp::kSignExtend || src.children[0].op == RtlOp::kZeroExtend)) {
      const RtlExpr& m0 = unwrap_extend(src.children[0]);
      const RtlExpr& m1 = unwrap_extend(src.children[1]);
      desc->ops = {&dst, &m0, &m1};
      desc->modes = {dst_mode, {m0.mode, m0.raw_mode}, {m1.mode, m1.raw_mode}};
      desc->constraints = {cfg.gp_64bit ? "=a" : "=x", "d", "d"};
      desc->n_alts = 1;
      return true;
    }
    if (pat.op == RtlOp::kParallel && pat.children.size() == 3 && src.op == RtlOp::kMult &&
        src.children.size() == 2 && pat.children[1].op == RtlOp::kClobber &&
        pat.children[2].op == RtlOp::kClobber &&
        (dst.mode != RtlMachineMode::kDi || cfg.gp_64bit)) {
      desc->ops = {&dst, &src.children[0], &src.children[1]};
      desc->modes = {dst_mode,
                     {src.children[0].mode, src.children[0].raw_mode},
                     {src.children[1].mode, src.children[1].raw_mode}};
      desc->constraints = {"=l", "d", "d"};
      desc->n_alts = 1;
      return true;
    }
    if (pat.op == RtlOp::kParallel && src.op == RtlOp::kPlus && src.children.size() == 2 &&
        src.children[0].op == RtlOp::kMult && src.children[0].children.size() == 2) {
      const RtlExpr& m0 = unwrap_extend(src.children[0].children[0]);
      const RtlExpr& m1 = unwrap_extend(src.children[0].children[1]);
      desc->ops = {&dst, &m0, &m1};
      desc->modes = {dst_mode, {m0.mode, m0.raw_mode}, {m1.mode, m1.raw_mode}};
      const char* dst_c = (dst.mode == RtlMachineMode::kSi) ? "+l" : (cfg.gp_64bit ? "+a" : "+x");
      desc->constraints = {dst_c, "d", "d"};
      desc->n_alts = 1;
      return true;
    }

    // General integer ALU / shift / compare / extend / bitfield instruction
    // (relevant whenever a float or MD pseudo appears directly or via `SUBREG`):
    // every register operand in MIPS integer patterns uses `"d"` (`GR_REGS`).
    if (!IsFloatOrComplexFloatMode(dst_mode)) {
      if (dst.op == RtlOp::kReg || dst.op == RtlOp::kSubreg) {
        desc->ops.push_back(&dst);
        desc->modes.push_back(dst_mode);
        desc->constraints.push_back("=d");
      }
      auto collect_int_inputs = [&](const auto& self, const RtlExpr& e) -> void {
        if (e.op == RtlOp::kReg || e.op == RtlOp::kSubreg) {
          desc->ops.push_back(&e);
          desc->modes.push_back({e.mode, e.raw_mode});
          desc->constraints.push_back("d");
          return;
        }
        if (e.op == RtlOp::kMem) {
          desc->ops.push_back(&e);
          desc->modes.push_back({e.mode, e.raw_mode});
          desc->constraints.push_back("m");
          return;
        }
        for (const RtlExpr& ch : e.children) {
          self(self, ch);
        }
      };
      collect_int_inputs(collect_int_inputs, src);
      if (!desc->ops.empty()) {
        desc->n_alts = 1;
        return true;
      }
    }
  }

  // Fallback for multi-SET `PARALLEL` or compare-and-branch touching a float
  // pseudo via integer `SUBREG`: register operands default to `"d"` (`GR_REGS`)
  // for integer modes and `"f"` (`FP_REGS`) for float modes.
  auto collect_fallback = [&](const auto& self, const RtlExpr& e, bool is_dst) -> void {
    if (e.op == RtlOp::kSet && e.children.size() == 2) {
      self(self, e.children[0], /*is_dst=*/true);
      self(self, e.children[1], /*is_dst=*/false);
      return;
    }
    if (e.op == RtlOp::kClobber) {
      return;
    }
    if (e.op == RtlOp::kReg || e.op == RtlOp::kSubreg) {
      const RegModeInfo m{e.mode, e.raw_mode};
      const bool use_fp = IsFloatOrComplexFloatMode(m) && !cfg.soft_float &&
                          (!cfg.single_float || m.mode != RtlMachineMode::kDf);
      desc->ops.push_back(&e);
      desc->modes.push_back(m);
      desc->constraints.push_back(is_dst ? (use_fp ? "=f" : "=d") : (use_fp ? "f" : "d"));
      return;
    }
    if (e.op == RtlOp::kMem) {
      desc->ops.push_back(&e);
      desc->modes.push_back({e.mode, e.raw_mode});
      desc->constraints.push_back(is_dst ? "=m" : "m");
      return;
    }
    for (const RtlExpr& ch : e.children) {
      self(self, ch, /*is_dst=*/false);
    }
  };
  collect_fallback(collect_fallback, pat, /*is_dst=*/false);
  if (!desc->ops.empty()) {
    desc->n_alts = 1;
    return true;
  }
  return false;
}

// Mirrors `regclass.c:1008-1355` (`record_reg_classes`) + `regclass.c:853-907`.
void RecordRegClassesForInsn(const RegclassInsnDesc& desc, const RtlPatternAndNotes& pn,
                             int loop_cost, const MipsTargetConfig& cfg,
                             const MipsRegClassTables& tables,
                             const absl::btree_map<int, int>* pref_pass0,
                             absl::btree_map<int, RegclassCosts>* costs) {
  const size_t n_ops = desc.ops.size();
  if (n_ops == 0 || desc.n_alts <= 0) {
    return;
  }

  std::vector<const RtlExpr*> ops(n_ops);
  std::vector<RegclassCosts> op_costs(n_ops);
  for (size_t i = 0; i < n_ops; ++i) {
    op_costs[i].mem_cost = kInitRegClassCost;
    op_costs[i].cost.fill(kInitRegClassCost);
    const RtlExpr* op = desc.ops[i];
    // `regclass.c:857-858`: unwrap `SUBREG` to inner `REG`.
    if (op->op == RtlOp::kSubreg && !op->children.empty()) {
      op = &op->children[0];
    }
    ops[i] = op;
    // `regclass.c:860-862`: record `MEM` address registers in `BASE_REG_CLASS`.
    if (op->op == RtlOp::kMem && !op->children.empty()) {
      RecordAddressRegs(op->children[0], static_cast<int>(MipsRegClass::kGrRegs), loop_cost * 2,
                        cfg, tables, costs);
    }
  }

  enum class OpType { kRead, kWrite, kReadWrite };
  std::vector<OpType> op_types(n_ops, OpType::kRead);
  std::vector<size_t> c_pos(n_ops, 0);
  const int mem_move_cost = cfg.mem_move_cost_6 ? 6 : 4;

  auto is_pseudo = [](const RtlExpr* e) {
    return e->op == RtlOp::kReg && !e->IsArgPointerReg() && e->RegNo() >= kFirstPseudoRegister;
  };
  auto hard_reg_fits_class = [&](const RtlExpr* e, int cls) {
    if (e->op != RtlOp::kReg || is_pseudo(e)) {
      return false;
    }
    const int regno = e->IsArgPointerReg() ? kArgPointerRegnum : e->RegNo();
    const HardRegSet cls_bits = RegClassContents(static_cast<MipsRegClass>(cls));
    const int nregs = HardRegnoNregs(regno, {e->mode, e->raw_mode}, cfg);
    for (int k = 0; k < nregs; ++k) {
      if (!cls_bits.TestBit(regno + k)) {
        return false;
      }
    }
    return true;
  };

  for (int alt = 0; alt < desc.n_alts; ++alt) {
    std::vector<RegclassCosts> this_op_costs(n_ops);
    std::vector<int> classes(n_ops, static_cast<int>(MipsRegClass::kNoRegs));
    bool alt_fail = false;
    int alt_cost = 0;

    for (size_t i = 0; i < n_ops; ++i) {
      const std::string& cstr = desc.constraints[i];
      size_t p = c_pos[i];
      const RtlExpr* op = ops[i];
      const RegModeInfo& mode = desc.modes[i];
      int allows_mem = 0;
      bool win = false;

      if (p >= cstr.size()) {
        if (is_pseudo(op)) {
          this_op_costs[i] = RegclassCosts{};
        }
        continue;
      }
      if (cstr[p] == '%') {
        ++p;
      }

      // Matching-operand constraint (`regclass.c:1064-1122`).
      if (p < cstr.size() && cstr[p] >= '0' && cstr[p] < static_cast<char>('0' + i) &&
          (p + 1 >= cstr.size() || cstr[p + 1] == ',')) {
        const size_t j = static_cast<size_t>(cstr[p] - '0');
        classes[i] = classes[j];
        if (!is_pseudo(op)) {
          if (*ops[j] == *op) {
            win = true;
          } else if (classes[j] != static_cast<int>(MipsRegClass::kNoRegs)) {
            alt_cost += RegclassCopyCost(*op, mode, classes[j], /*to_p=*/1, cfg, tables);
            win = true;
          }
        } else if (!is_pseudo(ops[j])) {
          if (classes[j] == static_cast<int>(MipsRegClass::kNoRegs)) {
            alt_fail = true;
          } else {
            alt_cost += RegclassCopyCost(*ops[j], mode, classes[j], /*to_p=*/1, cfg, tables);
          }
        } else {
          this_op_costs[i] = this_op_costs[j];
          bool has_dead = false;
          for (const RtlRegNote& note : pn.reg_notes) {
            if (note.kind == RtlMachineMode::kRegDead && note.datum.op == RtlOp::kReg &&
                !note.datum.IsArgPointerReg() && note.datum.RegNo() == op->RegNo()) {
              has_dead = true;
              break;
            }
          }
          if (op->RegNo() != ops[j]->RegNo() && !has_dead) {
            alt_cost += 2;
          }
          while (p < cstr.size() && cstr[p++] != ',') {
          }
          c_pos[i] = p;
          continue;
        }
      }

      classes[i] = static_cast<int>(MipsRegClass::kNoRegs);
      while (p < cstr.size()) {
        const char c = cstr[p++];
        if (c == ',') {
          break;
        }
        switch (c) {
          case '=':
            op_types[i] = OpType::kWrite;
            break;
          case '+':
            op_types[i] = OpType::kReadWrite;
            break;
          case '*':
            // `regclass.c:1140-1143`: ignore next constraint letter for regclass!
            if (p < cstr.size()) {
              ++p;
            }
            break;
          case '%':
          case '?':
          case '!':
          case '#':
          case '&':
          case '0':
          case '1':
          case '2':
          case '3':
          case '4':
          case 'p':
            break;
          case 'm':
          case 'o':
          case 'V':
            allows_mem = 1;
            if (op->op == RtlOp::kMem) {
              win = true;
            }
            break;
          case 'E':
          case 'F':
            if (op->op == RtlOp::kConstDouble) {
              win = true;
            }
            break;
          case 'G':
            // `CONST_DOUBLE_OK_FOR_LETTER_P`: floating-point 0
            // (`config/mips/mips.h:1534-1536`).
            if (op->op == RtlOp::kConstDouble && !op->extra_ints.empty() &&
                std::all_of(op->extra_ints.begin(), op->extra_ints.end(),
                            [](int64_t w) { return w == 0; })) {
              win = true;
            }
            break;
          case 's':
            if (op->op == RtlOp::kConstInt ||
                (op->op == RtlOp::kConstDouble && op->mode == RtlMachineMode::kNone)) {
              break;
            }
            if (IsConstantExpr(*op)) {
              win = true;
            }
            break;
          case 'i':
            if (IsConstantExpr(*op)) {
              win = true;
            }
            break;
          case 'n':
            if (op->op == RtlOp::kConstInt ||
                (op->op == RtlOp::kConstDouble && op->mode == RtlMachineMode::kNone)) {
              win = true;
            }
            break;
          case 'I':
          case 'J':
          case 'K':
          case 'L':
          case 'M':
          case 'N':
          case 'O':
          case 'P':
            if (op->op == RtlOp::kConstInt && MipsConstOkForLetterP(op->int_val, c)) {
              win = true;
            }
            break;
          case 'X':
            win = true;
            break;
          case 'Q':
            if (op->op == RtlOp::kMem && !IsSimpleMemoryOperand(*op, cfg)) {
              win = true;
            }
            break;
          case 'R':
            if (IsSimpleMemoryOperand(*op, cfg)) {
              win = true;
            }
            break;
          case 'S':
            break;
          case 'g':
            if (op->op == RtlOp::kMem || IsConstantExpr(*op)) {
              win = true;
            }
            allows_mem = 1;
            classes[i] = tables.subunion[classes[i]][static_cast<int>(MipsRegClass::kGrRegs)];
            break;
          case 'r':
            classes[i] = tables.subunion[classes[i]][static_cast<int>(MipsRegClass::kGrRegs)];
            break;
          default:
            classes[i] = tables.subunion[classes[i]][MipsCharToRegClass(c, cfg)];
            break;
        }
      }
      c_pos[i] = p;

      if (is_pseudo(op)) {
        if (classes[i] == static_cast<int>(MipsRegClass::kNoRegs)) {
          alt_fail = true;
        } else {
          for (int c = 0; c < kNumMipsRegClasses; ++c) {
            this_op_costs[i].cost[c] = tables.may_move_cost[c][classes[i]];
          }
          this_op_costs[i].mem_cost = mem_move_cost - allows_mem;
          if (pref_pass0 != nullptr) {
            const auto pref_it = pref_pass0->find(op->RegNo());
            const int pcls = (pref_it != pref_pass0->end())
                                 ? pref_it->second
                                 : static_cast<int>(MipsRegClass::kGrRegs);
            alt_cost += tables.may_move_cost[pcls][classes[i]];
          }
        }
      } else if (win || hard_reg_fits_class(op, classes[i])) {
        // Zero cost for this operand in this alternative.
      } else if (classes[i] != static_cast<int>(MipsRegClass::kNoRegs)) {
        if (op_types[i] != OpType::kWrite) {
          alt_cost += RegclassCopyCost(*op, mode, classes[i], /*to_p=*/1, cfg, tables);
        }
        if (op_types[i] != OpType::kRead) {
          alt_cost += RegclassCopyCost(*op, mode, classes[i], /*to_p=*/0, cfg, tables);
        }
      } else if (IsConstantExpr(*op) && allows_mem != 0) {
        alt_cost += mem_move_cost;
      } else {
        alt_fail = true;
      }
    }

    if (alt_fail) {
      continue;
    }

    for (size_t i = 0; i < n_ops; ++i) {
      if (is_pseudo(ops[i])) {
        const int scale = 1 + (op_types[i] == OpType::kReadWrite ? 1 : 0);
        op_costs[i].mem_cost =
            std::min(op_costs[i].mem_cost, (this_op_costs[i].mem_cost + alt_cost) * scale);
        for (int c = 0; c < kNumMipsRegClasses; ++c) {
          op_costs[i].cost[c] =
              std::min(op_costs[i].cost[c], (this_op_costs[i].cost[c] + alt_cost) * scale);
        }
      }
    }
  }

  // `regclass.c:1361-1395`: if this insn is a single set copying operand 1 to
  // operand 0 and one is a pseudo while the other is a hard reg (or pass-0
  // pseudo) whose register class size equals `CLASS_MAX_NREGS(cls, mode)`,
  // give that class cost `-1`.
  const RtlExpr* sset = SingleSet(pn);
  if (sset != nullptr && sset->children.size() == 2 && n_ops >= 2 && ops[0] == &sset->children[0] &&
      ops[1] == &sset->children[1] && ops[0]->op == RtlOp::kReg && ops[1]->op == RtlOp::kReg) {
    for (size_t i = 0; i <= 1; ++i) {
      if (!is_pseudo(ops[i])) {
        continue;
      }
      const RtlExpr* other = ops[1 - i];
      const int other_regno = other->IsArgPointerReg() ? kArgPointerRegnum : other->RegNo();
      const RegModeInfo other_mode{other->mode, other->raw_mode};
      if (other_regno >= kFirstPseudoRegister) {
        if (pref_pass0 != nullptr) {
          if (auto pref_it = pref_pass0->find(other_regno); pref_it != pref_pass0->end()) {
            const int pcls = pref_it->second;
            if (pcls > 0 && pcls < kNumMipsRegClasses &&
                kMipsRegClassSize[pcls] == ClassMaxNregs(pcls, other_mode, cfg)) {
              op_costs[i].cost[pcls] = -1;
            }
          }
        }
      } else if (other_regno >= 0) {
        const int nregs = HardRegnoNregs(other_regno, other_mode, cfg);
        for (int c = 1; c < kNumMipsRegClasses; ++c) {
          const HardRegSet cbits = RegClassContents(static_cast<MipsRegClass>(c));
          if (!cbits.TestBit(other_regno) ||
              kMipsRegClassSize[c] != ClassMaxNregs(c, other_mode, cfg)) {
            continue;
          }
          if (kMipsRegClassSize[c] == 1) {
            op_costs[i].cost[c] = -1;
          } else {
            bool all_in = true;
            for (int nr = 0; nr < nregs; ++nr) {
              if (!cbits.TestBit(other_regno + nr)) {
                all_in = false;
                break;
              }
            }
            if (all_in) {
              op_costs[i].cost[c] = -1;
            }
          }
        }
      }
    }
  }

  for (size_t i = 0; i < n_ops; ++i) {
    if (is_pseudo(ops[i])) {
      RegclassCosts& acc = (*costs)[ops[i]->RegNo()];
      acc.mem_cost += op_costs[i].mem_cost * loop_cost;
      for (int c = 0; c < kNumMipsRegClasses; ++c) {
        acc.cost[c] += op_costs[i].cost[c] * loop_cost;
      }
    }
  }
}

}  // namespace

absl::btree_map<int, PseudoRegClassChoice> ComputeMipsFloatPseudoRegClassesImpl(
    const RtlControlFlowGraph& liveness_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes,
    std::vector<std::vector<std::optional<RtlPatternAndNotes>>>* pre_parsed_blocks) {
  absl::btree_map<int, RegModeInfo> tracked_pseudos;
  for (const auto& [regno, info] : pseudo_modes) {
    if (regno >= kFirstPseudoRegister && IsFloatOrComplexFloatMode(info)) {
      tracked_pseudos.emplace(regno, info);
    }
  }

  auto track_pseudo = [&](int regno, const RegModeInfo& fallback_mode) {
    if (regno < kFirstPseudoRegister) {
      return;
    }
    auto it = pseudo_modes.find(regno);
    const RegModeInfo& info = (it != pseudo_modes.end()) ? it->second : fallback_mode;
    if (!IsFpCcMode(info)) {
      tracked_pseudos.try_emplace(regno, info);
    }
  };

  struct ParsedInsnEntry {
    RtlPatternAndNotes pn;
    std::optional<RtlLoopNoteKind> loop_note;
    bool touches_tracked_pseudo = false;
  };
  std::vector<ParsedInsnEntry> parsed_insns;
  for (size_t b = 0; b < liveness_cfg.rpo_blocks.size(); ++b) {
    const RtlBasicBlock& blk = liveness_cfg.rpo_blocks[b];
    const bool use_pre = (pre_parsed_blocks != nullptr && b < pre_parsed_blocks->size() &&
                          (*pre_parsed_blocks)[b].size() == blk.instructions.size());
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      const std::string& insn_str = blk.instructions[i];
      ParsedInsnEntry entry;
      entry.loop_note = ParseRtlLoopNoteKind(insn_str);
      if (use_pre) {
        if (!(*pre_parsed_blocks)[b][i].has_value()) {
          if (entry.loop_note.has_value()) {
            parsed_insns.push_back(std::move(entry));
          }
          continue;
        }
        entry.pn = std::move(*(*pre_parsed_blocks)[b][i]);
      } else {
        absl::StatusOr<RtlPatternAndNotes> parsed = ParsePatternAndNotes(insn_str);
        if (!parsed.ok()) {
          if (entry.loop_note.has_value()) {
            parsed_insns.push_back(std::move(entry));
          }
          continue;
        }
        entry.pn = *std::move(parsed);
      }

      // Discover integer pseudos competing with non-`GR_REGS` constraints:
      // 1. Float-mode `SUBREG`s (e.g. `(subreg:SF (reg:SI p) 0)` in `movsf_internal1`).
      // 2. MD-class outputs (`smul*highpart`, `mul*3_internal`, `mulsidi3*`, `mad*`).
      // 3. Direct copies to/from `$hi`/`$lo`/`$hilo` (`64..66`).
      entry.pn.pattern.Visit([&](const RtlExpr& e) {
        if (e.op == RtlOp::kSubreg && !e.children.empty() && e.children[0].op == RtlOp::kReg &&
            !e.children[0].IsArgPointerReg() && IsFloatOrComplexFloatMode({e.mode, e.raw_mode})) {
          track_pseudo(e.children[0].RegNo(), {e.children[0].mode, e.children[0].raw_mode});
        }
      });
      absl::btree_map<int, MipsRegClass> single_md;
      CollectSingleRegMdOutputClasses(entry.pn.pattern, mips_cfg, &single_md);
      for (const auto& [regno, _] : single_md) {
        track_pseudo(regno, {RtlMachineMode::kSi, ""});
      }
      absl::btree_set<int> di_mult_dests;
      CollectDiMultDestRegs(entry.pn.pattern, &di_mult_dests, nullptr);
      for (int regno : di_mult_dests) {
        track_pseudo(regno, {RtlMachineMode::kDi, ""});
      }
      if (const RtlExpr* sset = SingleSet(entry.pn);
          sset != nullptr && sset->children.size() == 2) {
        const RtlExpr& d = sset->children[0];
        const RtlExpr& s = sset->children[1];
        if (entry.pn.pattern.op == RtlOp::kParallel && s.op == RtlOp::kPlus &&
            !s.children.empty() && s.children[0].op == RtlOp::kMult && d.op == RtlOp::kReg &&
            !d.IsArgPointerReg()) {
          track_pseudo(d.RegNo(), {d.mode, d.raw_mode});
        }
        if (d.op == RtlOp::kReg && s.op == RtlOp::kReg && !d.IsArgPointerReg() &&
            !s.IsArgPointerReg()) {
          const int dr = d.RegNo();
          const int sr = s.RegNo();
          if (dr >= kFirstPseudoRegister && sr >= kHiRegnum && sr <= kHiloRegnum) {
            track_pseudo(dr, {d.mode, d.raw_mode});
          } else if (sr >= kFirstPseudoRegister && dr >= kHiRegnum && dr <= kHiloRegnum) {
            track_pseudo(sr, {s.mode, s.raw_mode});
          }
        }
      }

      parsed_insns.push_back(std::move(entry));
    }
  }

  absl::btree_map<int, PseudoRegClassChoice> result;
  if (tracked_pseudos.empty()) {
    return result;
  }

  std::vector<ParsedInsnEntry> flat_insns;
  for (ParsedInsnEntry& entry : parsed_insns) {
    if (!entry.loop_note.has_value()) {
      entry.pn.pattern.Visit([&](const RtlExpr& e) {
        if (e.op == RtlOp::kReg && !e.IsArgPointerReg() && tracked_pseudos.contains(e.RegNo())) {
          entry.touches_tracked_pseudo = true;
        }
      });
    }
    if (entry.loop_note.has_value() || entry.touches_tracked_pseudo) {
      flat_insns.push_back(std::move(entry));
    }
  }

  const MipsRegClassTables& tables = GetMipsRegClassTables();
  const int mem_move_cost = mips_cfg.mem_move_cost_6 ? 6 : 4;
  const int num_passes = mips_cfg.expensive_optimizations ? 2 : 1;

  absl::btree_map<int, int> pref_pass0;
  for (int pass = 0; pass < num_passes; ++pass) {
    absl::btree_map<int, RegclassCosts> costs;
    for (const auto& [regno, _] : tracked_pseudos) {
      costs[regno] = RegclassCosts{};
    }

    int loop_depth = 0;
    int loop_cost = 1;
    for (const ParsedInsnEntry& entry : flat_insns) {
      if (entry.loop_note.has_value()) {
        // `regclass.c:729-735`: loop nesting cost weight `1 << (2 * MIN(loop_depth, 5))`.
        if (*entry.loop_note == RtlLoopNoteKind::kLoopBeg) {
          ++loop_depth;
        } else if (*entry.loop_note == RtlLoopNoteKind::kLoopEnd) {
          --loop_depth;
        }
        const int clamped = std::clamp(loop_depth, 0, 5);
        loop_cost = 1 << (2 * clamped);
        continue;
      }
      if (!entry.touches_tracked_pseudo) {
        continue;
      }
      const RtlOp top_op = entry.pn.pattern.op;
      if (top_op == RtlOp::kNote || top_op == RtlOp::kCodeLabel || top_op == RtlOp::kBarrier ||
          top_op == RtlOp::kUse || top_op == RtlOp::kClobber || top_op == RtlOp::kAsmInput ||
          top_op == RtlOp::kAddrVec || top_op == RtlOp::kAddrDiffVec) {
        continue;
      }

      // `regclass.c:768-780`: stack-parameter `REG_EQUIV (MEM)` load represents
      // a savings if the pseudo is placed in memory.
      const RtlExpr* sset = SingleSet(entry.pn);
      if (sset != nullptr && sset->children.size() == 2 && sset->children[0].op == RtlOp::kReg &&
          !sset->children[0].IsArgPointerReg() &&
          sset->children[0].RegNo() >= kFirstPseudoRegister &&
          sset->children[1].op == RtlOp::kMem) {
        bool has_mem_equiv = false;
        for (const RtlRegNote& note : entry.pn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegEquiv && note.datum.op == RtlOp::kMem) {
            has_mem_equiv = true;
            break;
          }
        }
        if (has_mem_equiv) {
          costs[sset->children[0].RegNo()].mem_cost -= mem_move_cost * loop_cost;
          if (!sset->children[1].children.empty()) {
            RecordAddressRegs(sset->children[1].children[0],
                              static_cast<int>(MipsRegClass::kGrRegs), loop_cost * 2, mips_cfg,
                              tables, &costs);
          }
          continue;
        }
      }

      RegclassInsnDesc desc;
      if (ExtractMipsInsnRegclassDesc(entry.pn, mips_cfg, &desc)) {
        RecordRegClassesForInsn(desc, entry.pn, loop_cost, mips_cfg, tables,
                                (pass > 0) ? &pref_pass0 : nullptr, &costs);
      }
    }

    // `regclass.c:922-976`: choose `best` (preferred) and `alt` (alternate) class.
    for (const auto& [regno, pmode] : tracked_pseudos) {
      const RegclassCosts& p = costs[regno];
      int best_cost = (1 << 30) - 1;
      int best = static_cast<int>(MipsRegClass::kAllRegs);
      int alt = static_cast<int>(MipsRegClass::kNoRegs);

      for (int cls = static_cast<int>(MipsRegClass::kAllRegs) - 1; cls > 0; --cls) {
        if (ClassMaxNregs(cls, pmode, mips_cfg) > kMipsRegClassSize[cls]) {
          continue;
        }
        if (p.cost[cls] < best_cost) {
          best_cost = p.cost[cls];
          best = cls;
        } else if (p.cost[cls] == best_cost) {
          best = tables.subunion[best][cls];
        }
      }

      if (pass == num_passes - 1) {
        for (int cls = 0; cls < kNumMipsRegClasses; ++cls) {
          if (p.cost[cls] < p.mem_cost &&
              kMipsRegClassSize[tables.subunion[alt][cls]] > kMipsRegClassSize[alt]) {
            alt = tables.subunion[alt][cls];
          }
        }
        if (alt == best) {
          alt = static_cast<int>(MipsRegClass::kNoRegs);
        }
        result[regno] = PseudoRegClassChoice{
            .pref_class = static_cast<MipsRegClass>(best),
            .alt_class = static_cast<MipsRegClass>(alt),
        };
      }
      pref_pass0[regno] = best;
    }
  }

  return result;
}

absl::btree_map<int, PseudoRegClassChoice> ComputeMipsFloatPseudoRegClasses(
    const RtlControlFlowGraph& liveness_cfg, const MipsTargetConfig& mips_cfg,
    const absl::btree_map<int, RegModeInfo>& pseudo_modes) {
  return ComputeMipsFloatPseudoRegClassesImpl(liveness_cfg, mips_cfg, pseudo_modes,
                                              /*pre_parsed_blocks=*/nullptr);
}

MipsCfgRegAllocSummary AnalyzeCfgForMipsRegAlloc(
    const RtlControlFlowGraph& out, const RtlControlFlowGraph& liveness_cfg,
    const MipsTargetConfig& mips_cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>* pre_parsed_live_blocks,
    const std::vector<std::vector<uint8_t>>* pre_parsed_live_valid) {
  MipsCfgRegAllocSummary res;
  const size_t num_blocks = out.rpo_blocks.size();
  for (const auto& [bb_idx, live_set] : out.sideband.basic_block_live_at_start) {
    if (bb_idx >= 0 && static_cast<size_t>(bb_idx) < num_blocks) {
      for (int regno : live_set) {
        if (regno >= kFirstPseudoRegister) {
          res.live_at_any_block_start.insert(regno);
        }
      }
    }
  }

  res.block_insn_clobbers_md.resize(liveness_cfg.rpo_blocks.size());
  std::vector<std::vector<std::optional<RtlPatternAndNotes>>> pre_parsed_blocks(
      liveness_cfg.rpo_blocks.size());
  for (size_t b = 0; b < liveness_cfg.rpo_blocks.size(); ++b) {
    const RtlBasicBlock& blk = liveness_cfg.rpo_blocks[b];
    absl::btree_set<int> defined_so_far_in_block;
    absl::btree_set<int> died_in_block;
    res.block_insn_clobbers_md[b].resize(blk.instructions.size(), false);
    pre_parsed_blocks[b].resize(blk.instructions.size());
    const bool use_pre = (pre_parsed_live_blocks != nullptr && b < pre_parsed_live_blocks->size() &&
                          (*pre_parsed_live_blocks)[b].size() == blk.instructions.size());
    const bool has_valid = (pre_parsed_live_valid != nullptr && b < pre_parsed_live_valid->size() &&
                            (*pre_parsed_live_valid)[b].size() == blk.instructions.size());

    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      RtlPatternAndNotes owned_parsed;
      const RtlPatternAndNotes* parsed = nullptr;
      if (use_pre) {
        if (has_valid && !(*pre_parsed_live_valid)[b][i]) {
          continue;
        }
        parsed = &(*pre_parsed_live_blocks)[b][i];
      } else {
        absl::StatusOr<RtlPatternAndNotes> parsed_or = ParsePatternAndNotes(blk.instructions[i]);
        if (!parsed_or.ok()) {
          continue;
        }
        owned_parsed = *std::move(parsed_or);
        parsed = &owned_parsed;
      }

      // Mirrors `local-alloc.c:1399, 1557`, `global.c:451`, `reload1.c:504-506`,
      // and `config/mips/mips.md`: only `match_scratch` clobbers (`hi`/`lo`/
      // `accum` on `mult`/`div`/`mod` at `mips.md:834-1482`, `ffs` at
      // `1599-1636`, `fix` at `2488-2574`, and `movstrsi_internal` `BLKmode`
      // moves at `3590-3668`) enter `scratch_list`; `match_operand` clobbers
      // (e.g. `adddi3`/`subdi3` at `mips.md:411-747`) and `CALL_INSN`
      // `(clobber ra)` are ordinary explicit hard-register clobbers that set
      // `regs_ever_live`.
      bool insn_has_gpr_or_fpr_match_scratch = false;
      if (parsed->pattern.op == RtlOp::kParallel && !parsed->pattern.children.empty() &&
          parsed->pattern.children[0].op == RtlOp::kSet &&
          parsed->pattern.children[0].children.size() == 2) {
        const RtlExpr& dst0 = parsed->pattern.children[0].children[0];
        const RtlExpr& src0 = parsed->pattern.children[0].children[1];
        if (src0.op == RtlOp::kFfs || src0.op == RtlOp::kFix || src0.op == RtlOp::kUnsignedFix ||
            (dst0.op == RtlOp::kMem && dst0.mode == RtlMachineMode::kBLK &&
             src0.op == RtlOp::kMem && src0.mode == RtlMachineMode::kBLK)) {
          insn_has_gpr_or_fpr_match_scratch = true;
        }
      }
      parsed->pattern.Visit([&](const RtlExpr& expr) {
        if (expr.op == RtlOp::kReg && !expr.IsArgPointerReg() &&
            expr.RegNo() >= kFirstPseudoRegister) {
          res.pseudo_modes.try_emplace(expr.RegNo(), RegModeInfo{expr.mode, expr.raw_mode});
        }
        if (expr.op == RtlOp::kClobber && !expr.children.empty() &&
            expr.children[0].op == RtlOp::kReg && !expr.children[0].IsArgPointerReg() &&
            expr.children[0].RegNo() < kFirstPseudoRegister) {
          const int hr = expr.children[0].RegNo();
          const bool is_md_scratch = (hr == kHiRegnum || hr == kLoRegnum || hr == 66);
          if (is_md_scratch || insn_has_gpr_or_fpr_match_scratch) {
            const int nregs =
                HardRegnoNregs(hr, {expr.children[0].mode, expr.children[0].raw_mode}, mips_cfg);
            for (int k = hr; k < hr + nregs && k < kFirstPseudoRegister; ++k) {
              res.scratch_hard_regs.SetBit(k);
            }
          }
        }
      });

      res.block_insn_clobbers_md[b][i] = InsnHardClobbersHiLoForLocalAlloc(parsed->pattern);
      absl::btree_set<int> insn_di_mult_dests;
      bool insn_has_hard_non_hi_di_mult = false;
      CollectDiMultDestRegs(parsed->pattern, &insn_di_mult_dests, &insn_has_hard_non_hi_di_mult);
      if (insn_has_hard_non_hi_di_mult) {
        ++res.num_hard_non_hi_di_mults;
      }
      for (int p : insn_di_mult_dests) {
        res.all_di_mult_pseudos.insert(p);
      }

      absl::btree_map<int, MipsRegClass> insn_single_md_dests;
      CollectSingleRegMdOutputClasses(parsed->pattern, mips_cfg, &insn_single_md_dests);

      absl::btree_set<int> insn_used_pseudos;
      absl::btree_set<int> insn_defined_pseudos;
      absl::btree_map<int, int> insn_read_counts;
      absl::btree_set<int> insn_mem_addr_pseudos;
      CollectInsnElementUsesAndDefs(parsed->pattern, &insn_used_pseudos, &insn_defined_pseudos,
                                    &insn_read_counts, &insn_mem_addr_pseudos);

      // Mirrors `regclass.c:736-743`: `USE`, `CLOBBER`, `ASM_INPUT`, `ADDR_VEC`,
      // and `ADDR_DIFF_VEC` patterns are skipped by `regclass()`, leaving pseudos
      // referenced solely by them with zero costs across all register classes.
      const bool counted_by_regclass =
          parsed->pattern.op != RtlOp::kUse && parsed->pattern.op != RtlOp::kClobber &&
          parsed->pattern.op != RtlOp::kAsmInput && parsed->pattern.op != RtlOp::kAddrVec &&
          parsed->pattern.op != RtlOp::kAddrDiffVec;

      for (int regno : insn_used_pseudos) {
        PseudoLivenessSummary& summary = res.pseudo_summaries[regno];
        summary.blocks_referenced.insert(b);
        summary.total_read_count += insn_read_counts[regno];
        if (counted_by_regclass) {
          summary.has_regclass_insn_ref = true;
        }
        if (insn_mem_addr_pseudos.contains(regno)) {
          summary.used_in_mem_address = true;
        }
        if (!defined_so_far_in_block.contains(regno)) {
          summary.used_before_set = true;
        }
      }

      for (int regno : insn_defined_pseudos) {
        PseudoLivenessSummary& summary = res.pseudo_summaries[regno];
        summary.blocks_referenced.insert(b);
        summary.has_set_in_block = true;
        if (counted_by_regclass) {
          summary.has_regclass_insn_ref = true;
        }
        ++summary.def_count_in_block;
        ++summary.total_def_count;
        summary.def_insn_idx = i;
        if (insn_di_mult_dests.contains(regno)) {
          summary.defined_by_di_mult = true;
        }
        if (auto md_it = insn_single_md_dests.find(regno); md_it != insn_single_md_dests.end()) {
          summary.single_reg_md_class = md_it->second;
        }
        defined_so_far_in_block.insert(regno);
        if (died_in_block.contains(regno)) {
          summary.alive_after_redef = true;
        }
      }

      absl::btree_set<int> insn_note_dead_pseudos;
      for (const RtlRegNote& note : parsed->reg_notes) {
        note.datum.Visit([&](const RtlExpr& expr) {
          if (expr.op == RtlOp::kReg && !expr.IsArgPointerReg() &&
              expr.RegNo() >= kFirstPseudoRegister) {
            res.pseudo_summaries[expr.RegNo()].blocks_referenced.insert(b);
            res.pseudo_modes.try_emplace(expr.RegNo(), RegModeInfo{expr.mode, expr.raw_mode});
          }
        });
        if ((note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegUnused) &&
            note.datum.op == RtlOp::kReg && !note.datum.IsArgPointerReg() &&
            note.datum.RegNo() >= kFirstPseudoRegister) {
          const int dead_regno = note.datum.RegNo();
          PseudoLivenessSummary& summary = res.pseudo_summaries[dead_regno];
          if (insn_note_dead_pseudos.insert(dead_regno).second) {
            ++summary.note_deaths;
          }
          summary.death_insn_idx = i;
          died_in_block.insert(dead_regno);
          summary.alive_after_redef = false;
        }
      }
      if (use_pre) {
        pre_parsed_blocks[b][i] = *parsed;
      } else {
        pre_parsed_blocks[b][i] = std::move(owned_parsed);
      }
    }
  }
  res.float_pseudo_reg_classes = ComputeMipsFloatPseudoRegClassesImpl(
      liveness_cfg, mips_cfg, res.pseudo_modes, &pre_parsed_blocks);
  return res;
}

absl::btree_set<int> CollectDedicatedParallelClobberPseudos(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks,
    bool require_single_unused) {
  absl::btree_map<int, int> clobber_count;
  absl::btree_set<int> disqualified;
  for (const auto& blk : all_parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk) {
      for (const RtlExpr& fu : pn.call_fusage) {
        fu.Visit([&](const RtlExpr& n) {
          if (n.IsPseudoReg()) disqualified.insert(n.RegNo());
        });
      }
      if (pn.pattern.op != RtlOp::kParallel || ExprContainsOp(pn.pattern, RtlOp::kCall)) {
        pn.pattern.Visit([&](const RtlExpr& n) {
          if (n.IsPseudoReg()) disqualified.insert(n.RegNo());
        });
        continue;
      }
      for (const RtlExpr& elem : pn.pattern.children) {
        if (elem.op == RtlOp::kClobber && elem.children.size() == 1 &&
            elem.children[0].IsPseudoReg()) {
          const int r = elem.children[0].RegNo();
          ++clobber_count[r];
          if (require_single_unused && !HasRegUnusedNoteForRegno(pn.reg_notes, r)) {
            disqualified.insert(r);
          }
        } else {
          elem.Visit([&](const RtlExpr& n) {
            if (n.IsPseudoReg()) disqualified.insert(n.RegNo());
          });
        }
      }
    }
  }
  absl::btree_set<int> result;
  for (const auto& [r, cnt] : clobber_count) {
    if (!disqualified.contains(r) && (!require_single_unused || cnt == 1)) {
      result.insert(r);
    }
  }
  return result;
}

bool IsDedicatedParallelClobberPseudo(
    const std::vector<std::vector<RtlPatternAndNotes>>& all_parsed_blocks, int regno,
    bool require_single_unused) {
  int clobber_count = 0;
  for (const auto& blk : all_parsed_blocks) {
    for (const RtlPatternAndNotes& pn : blk) {
      for (const RtlExpr& fu : pn.call_fusage) {
        if (fu.ContainsReg(regno)) {
          return false;
        }
      }
      if (!pn.pattern.ContainsReg(regno)) {
        continue;
      }
      if (pn.pattern.op != RtlOp::kParallel || ExprContainsOp(pn.pattern, RtlOp::kCall)) {
        return false;
      }
      bool matched_in_insn = false;
      for (const RtlExpr& elem : pn.pattern.children) {
        if (elem.op == RtlOp::kClobber && elem.children.size() == 1 &&
            elem.children[0].IsPseudoReg() && elem.children[0].RegNo() == regno) {
          ++clobber_count;
          matched_in_insn = true;
        } else if (elem.ContainsReg(regno)) {
          return false;
        }
      }
      if (!matched_in_insn) {
        return false;
      }
      if (require_single_unused &&
          (clobber_count > 1 || !HasRegUnusedNoteForRegno(pn.reg_notes, regno))) {
        return false;
      }
    }
  }
  return require_single_unused ? (clobber_count == 1) : (clobber_count > 0);
}

std::optional<RtlExpr> TryReconstructAlteredGprSubregInBlock(
    const std::vector<RtlPatternAndNotes>& insns, size_t site_idx, bool is_write,
    const absl::flat_hash_map<int, int>& reg_renumber, const RtlExpr& bare_gpr_expr, int opt_level,
    bool gp64, bool fp64, bool frame_pointer_needed,
    const std::vector<std::vector<RtlPatternAndNotes>>* all_parsed_blocks,
    const std::vector<RtlBasicBlock>* rpo_blocks, size_t block_idx) {
  if (site_idx >= insns.size() || !bare_gpr_expr.IsHardReg() || bare_gpr_expr.IsArgPointerReg() ||
      bare_gpr_expr.flags.Any() ||
      (bare_gpr_expr.mode != RtlMachineMode::kSf && bare_gpr_expr.mode != RtlMachineMode::kDf)) {
    return std::nullopt;
  }
  const int gpr_hr = bare_gpr_expr.RegNo();
  const int gpr_nw = std::max(1, MipsHardRegNregs(gpr_hr, bare_gpr_expr.mode, gp64, fp64));
  if (gpr_hr < 2 || gpr_hr + gpr_nw > 32 ||
      (frame_pointer_needed && gpr_hr <= kFramePointerRegnum &&
       kFramePointerRegnum < gpr_hr + gpr_nw)) {
    return std::nullopt;
  }
  const bool use_cfg = all_parsed_blocks != nullptr && rpo_blocks != nullptr &&
                       all_parsed_blocks->size() == rpo_blocks->size() &&
                       block_idx < all_parsed_blocks->size();
  const size_t num_blocks = use_cfg ? all_parsed_blocks->size() : 0;
  std::vector<absl::btree_set<size_t>> preds;
  if (use_cfg) {
    preds.resize(num_blocks);
    for (size_t b = 0; b < num_blocks; ++b) {
      for (size_t succ : (*rpo_blocks)[b].successors) {
        if (succ < num_blocks) {
          preds[succ].insert(b);
        }
      }
      for (size_t succ : (*rpo_blocks)[b].addr_vec_targets) {
        if (succ < num_blocks) {
          preds[succ].insert(b);
        }
      }
    }
  }
  auto block_insns = [&](size_t b) -> const std::vector<RtlPatternAndNotes>& {
    return (b == block_idx) ? insns : (*all_parsed_blocks)[b];
  };
  // Mirrors `toplev.c:2954-2984`: at `-O0`, `obey_regdecls` runs
  // `stupid_life_analysis` instead of `flow_analysis`, so `REG_DEAD` /
  // `REG_UNUSED` notes are never emitted.
  const bool has_flow_reg_notes = (opt_level > 0);

  auto insn_writes_gpr_slice = [&](const RtlExpr& pat) -> bool {
    bool hit = false;
    auto check_elem = [&](const RtlExpr& elem) {
      if (hit || (elem.op != RtlOp::kSet && elem.op != RtlOp::kClobber) || elem.children.empty()) {
        return;
      }
      const RtlExpr* dst = &elem.children[0];
      int word_off = 0;
      std::optional<RtlMachineMode> subreg_mode;
      while (dst->op == RtlOp::kStrictLowPart || dst->op == RtlOp::kZeroExtract ||
             dst->op == RtlOp::kSignExtract || dst->op == RtlOp::kSubreg) {
        if (dst->children.empty()) {
          return;
        }
        if (dst->op == RtlOp::kSubreg && !subreg_mode.has_value()) {
          word_off = static_cast<int>(dst->int_val);
          subreg_mode = dst->mode;
        }
        dst = &dst->children[0];
      }
      if (!dst->IsReg() || dst->IsArgPointerReg()) {
        return;
      }
      int base_hr = -1;
      if (dst->IsPseudoReg()) {
        const auto rit = reg_renumber.find(dst->RegNo());
        if (rit == reg_renumber.end() || rit->second < 0) {
          return;
        }
        base_hr = rit->second;
      } else {
        base_hr = dst->RegNo();
      }
      const int start_hr = subreg_mode.has_value() ? (base_hr + word_off) : base_hr;
      const RtlMachineMode eff_mode = subreg_mode.has_value() ? *subreg_mode : dst->mode;
      const int nw = std::max(1, MipsHardRegNregs(start_hr, eff_mode, gp64, fp64));
      if (start_hr < gpr_hr + gpr_nw && gpr_hr < start_hr + nw) {
        hit = true;
      }
    };
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& elem : pat.children) {
        check_elem(elem);
      }
    } else {
      check_elem(pat);
    }
    return hit;
  };
  auto insn_has_pseudo_note = [](const RtlPatternAndNotes& pn, RtlMachineMode kind, int p) {
    for (const RtlRegNote& note : pn.reg_notes) {
      if (note.kind == kind && note.datum.IsPseudoReg() && note.datum.RegNo() == p) {
        return true;
      }
    }
    return false;
  };
  auto insn_reads_pseudo = [](const RtlExpr& pat, int p) {
    bool reads = false;
    auto check_elem = [&](const RtlExpr& elem) {
      if (reads) {
        return;
      }
      if (elem.op == RtlOp::kClobber) {
        if (!elem.children.empty() && elem.children[0].op == RtlOp::kMem &&
            elem.children[0].ContainsReg(p)) {
          reads = true;
        }
        return;
      }
      if (elem.op == RtlOp::kSet && elem.children.size() == 2) {
        if (elem.children[1].ContainsReg(p)) {
          reads = true;
          return;
        }
        const RtlExpr& dst = elem.children[0];
        if (dst.op == RtlOp::kMem || dst.op == RtlOp::kStrictLowPart ||
            dst.op == RtlOp::kZeroExtract || dst.op == RtlOp::kSignExtract) {
          if (dst.ContainsReg(p)) {
            reads = true;
          }
        }
        return;
      }
      if (elem.ContainsReg(p)) {
        reads = true;
      }
    };
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& elem : pat.children) {
        check_elem(elem);
      }
    } else {
      check_elem(pat);
    }
    return reads;
  };
  auto insn_writes_pseudo_slice = [&](const RtlExpr& pat, int p, int base_hr, int outer_nw,
                                      bool* overwrites_slice, bool* writes_other_slice,
                                      bool* any_set_write) {
    *overwrites_slice = false;
    *writes_other_slice = false;
    *any_set_write = false;
    auto check_elem = [&](const RtlExpr& elem) {
      if ((elem.op != RtlOp::kSet && elem.op != RtlOp::kClobber) || elem.children.empty()) {
        return;
      }
      const RtlExpr* inner = &elem.children[0];
      int w_start = base_hr;
      int w_nw = outer_nw;
      bool saw_subreg = false;
      while (inner->op == RtlOp::kStrictLowPart || inner->op == RtlOp::kZeroExtract ||
             inner->op == RtlOp::kSignExtract || inner->op == RtlOp::kSubreg) {
        if (inner->children.empty()) {
          return;
        }
        if (inner->op == RtlOp::kSubreg && !saw_subreg) {
          w_start = base_hr + static_cast<int>(inner->int_val);
          w_nw = std::max(1, MipsHardRegNregs(w_start, inner->mode, gp64, fp64));
          saw_subreg = true;
        }
        inner = &inner->children[0];
      }
      if (!inner->IsPseudoReg() || inner->RegNo() != p) {
        return;
      }
      if (elem.op == RtlOp::kSet) {
        *any_set_write = true;
      }
      if (w_start < gpr_hr + gpr_nw && w_start + w_nw > gpr_hr) {
        *overwrites_slice = true;
      } else if (elem.op == RtlOp::kSet) {
        *writes_other_slice = true;
      }
    };
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& elem : pat.children) {
        check_elem(elem);
      }
    } else {
      check_elem(pat);
    }
  };
  auto pseudo_live_at_site = [&](int p, int base_hr, int outer_nw) -> bool {
    if (!is_write && has_flow_reg_notes &&
        insn_has_pseudo_note(insns[site_idx], RtlMachineMode::kRegDead, p)) {
      return true;
    }
    const bool call_used = (base_hr <= 15 || base_hr == 24 || base_hr == 25);
    bool saw_before = false;
    bool live_from_before = false;
    auto scan_backward_range = [&](const std::vector<RtlPatternAndNotes>& blk, size_t hi_excl,
                                   size_t lo_incl) -> bool {
      for (size_t k = hi_excl; k-- > lo_incl;) {
        if (blk[k].pattern.op == RtlOp::kNote) {
          continue;
        }
        if (call_used && ExprContainsOp(blk[k].pattern, RtlOp::kCall)) {
          return false;
        }
        if (blk[k].pattern.ContainsReg(p)) {
          saw_before = true;
          bool overwrites_slice = false;
          bool writes_other_slice = false;
          bool any_set_write = false;
          insn_writes_pseudo_slice(blk[k].pattern, p, base_hr, outer_nw, &overwrites_slice,
                                   &writes_other_slice, &any_set_write);
          if (has_flow_reg_notes) {
            if (any_set_write) {
              if (!insn_has_pseudo_note(blk[k], RtlMachineMode::kRegUnused, p) &&
                  (!is_write || writes_other_slice)) {
                live_from_before = true;
              }
            } else if (insn_reads_pseudo(blk[k].pattern, p) &&
                       !insn_has_pseudo_note(blk[k], RtlMachineMode::kRegDead, p) &&
                       (!is_write || outer_nw > gpr_nw)) {
              live_from_before = true;
            }
          } else if (any_set_write) {
            // At `-O0`, never infer liveness from absent `REG_DEAD` / `REG_UNUSED`
            // notes: only a direct defining `SET` of the read slice (for `!is_write`)
            // or sibling-word `SET` (for multi-word `is_write`) proves liveness
            // without a later read in the block.
            if (is_write ? writes_other_slice : overwrites_slice) {
              live_from_before = true;
            }
          }
          return false;
        }
        if (has_flow_reg_notes && insn_has_pseudo_note(blk[k], RtlMachineMode::kRegDead, p)) {
          saw_before = true;
          return false;
        }
        if (insn_writes_gpr_slice(blk[k].pattern)) {
          return false;
        }
      }
      return true;
    };
    const bool open_before = scan_backward_range(insns, site_idx, 0);
    if (use_cfg && open_before && !live_from_before) {
      absl::btree_set<size_t> visited;
      std::vector<size_t> worklist;
      for (size_t pb : preds[block_idx]) {
        if (visited.insert(pb).second) {
          worklist.push_back(pb);
        }
      }
      while (!worklist.empty() && !live_from_before) {
        const size_t pb = worklist.back();
        worklist.pop_back();
        const std::vector<RtlPatternAndNotes>& pb_insns = block_insns(pb);
        const size_t lo_incl = (pb == block_idx) ? (site_idx + 1) : 0;
        const bool still_open =
            scan_backward_range(pb_insns, pb_insns.size(), lo_incl) && (pb != block_idx);
        if (still_open && !live_from_before) {
          for (size_t prev_b : preds[pb]) {
            if (visited.insert(prev_b).second) {
              worklist.push_back(prev_b);
            }
          }
        }
      }
    }

    bool used_after = false;
    auto scan_forward_range = [&](const std::vector<RtlPatternAndNotes>& blk, size_t lo_incl,
                                  size_t hi_excl) -> bool {
      for (size_t k = lo_incl; k < hi_excl; ++k) {
        if (blk[k].pattern.op == RtlOp::kNote) {
          continue;
        }
        if (call_used && ExprContainsOp(blk[k].pattern, RtlOp::kCall)) {
          return false;
        }
        if (blk[k].pattern.ContainsReg(p)) {
          if (insn_reads_pseudo(blk[k].pattern, p)) {
            used_after = true;
            return false;
          }
          bool overwrites_slice = false;
          bool writes_other_slice = false;
          bool any_set_write = false;
          insn_writes_pseudo_slice(blk[k].pattern, p, base_hr, outer_nw, &overwrites_slice,
                                   &writes_other_slice, &any_set_write);
          if (overwrites_slice) {
            return false;
          }
          if (writes_other_slice) {
            used_after = true;
            return false;
          }
        } else if (has_flow_reg_notes &&
                   insn_has_pseudo_note(blk[k], RtlMachineMode::kRegDead, p)) {
          used_after = true;
          return false;
        } else if (insn_writes_gpr_slice(blk[k].pattern)) {
          return false;
        }
      }
      return true;
    };
    const bool open_after = scan_forward_range(insns, site_idx + 1, insns.size());
    if (use_cfg && open_after && !used_after) {
      absl::btree_set<size_t> visited;
      std::vector<size_t> worklist;
      auto push_succs = [&](size_t b) {
        for (size_t sb : (*rpo_blocks)[b].successors) {
          if (sb < num_blocks && visited.insert(sb).second) {
            worklist.push_back(sb);
          }
        }
        for (size_t sb : (*rpo_blocks)[b].addr_vec_targets) {
          if (sb < num_blocks && visited.insert(sb).second) {
            worklist.push_back(sb);
          }
        }
      };
      push_succs(block_idx);
      while (!worklist.empty() && !used_after) {
        const size_t sb = worklist.back();
        worklist.pop_back();
        const std::vector<RtlPatternAndNotes>& sb_insns = block_insns(sb);
        const size_t hi_excl = (sb == block_idx) ? site_idx : sb_insns.size();
        const bool still_open = scan_forward_range(sb_insns, 0, hi_excl) && (sb != block_idx);
        if (still_open && !used_after) {
          push_succs(sb);
        }
      }
    }
    if (is_write) {
      if (outer_nw == gpr_nw) {
        return used_after || (has_flow_reg_notes &&
                              insn_has_pseudo_note(insns[site_idx], RtlMachineMode::kRegUnused, p));
      }
      return used_after || live_from_before;
    }
    return has_flow_reg_notes ? (live_from_before || (!saw_before && used_after))
                              : (live_from_before || used_after);
  };

  int matched_pseudo = -1;
  std::optional<RtlExpr> matched_expr;
  bool ambiguous = false;
  absl::btree_set<int> checked_pseudos;
  auto consider_candidate = [&](const RtlExpr& n) {
    if (ambiguous || !n.IsPseudoReg() ||
        !(n.mode == RtlMachineMode::kDi ||
          (n.mode == RtlMachineMode::kSi && bare_gpr_expr.mode == RtlMachineMode::kSf))) {
      return;
    }
    if (!checked_pseudos.insert(n.RegNo()).second) {
      return;
    }
    const auto it = reg_renumber.find(n.RegNo());
    if (it == reg_renumber.end() || it->second < 2 || it->second >= 32) {
      return;
    }
    const int base_hr = it->second;
    const int outer_nw = std::max(1, MipsHardRegNregs(base_hr, n.mode, gp64, fp64));
    if (base_hr + outer_nw > 32 || (frame_pointer_needed && base_hr <= kFramePointerRegnum &&
                                    kFramePointerRegnum < base_hr + outer_nw)) {
      return;
    }
    if (gpr_hr >= base_hr && gpr_hr + gpr_nw <= base_hr + outer_nw &&
        pseudo_live_at_site(n.RegNo(), base_hr, outer_nw)) {
      if (matched_pseudo < 0) {
        matched_pseudo = n.RegNo();
        matched_expr = n;
      } else {
        ambiguous = true;
      }
    }
  };
  auto scan_block_candidates = [&](const std::vector<RtlPatternAndNotes>& blk) {
    for (const RtlPatternAndNotes& pn : blk) {
      if (pn.pattern.op == RtlOp::kNote) {
        continue;
      }
      pn.pattern.Visit(consider_candidate);
      if (has_flow_reg_notes) {
        for (const RtlRegNote& note : pn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegDead) {
            consider_candidate(note.datum);
          }
        }
      }
      if (ambiguous) {
        return;
      }
    }
  };
  scan_block_candidates(insns);
  if (ambiguous) {
    return std::nullopt;
  }
  if (use_cfg) {
    for (size_t b = 0; b < num_blocks; ++b) {
      if (b == block_idx) {
        continue;
      }
      scan_block_candidates((*all_parsed_blocks)[b]);
      if (ambiguous) {
        return std::nullopt;
      }
    }
  }
  if (!matched_expr.has_value()) {
    return std::nullopt;
  }
  const int base_hr = reg_renumber.at(matched_pseudo);
  return RtlExpr::MakeSubreg(bare_gpr_expr.mode, *matched_expr, gpr_hr - base_hr);
}

}  // namespace rom_nom_nom::lifter
