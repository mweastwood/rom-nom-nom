#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "absl/strings/match.h"
#include "absl/strings/strip.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/combine_model.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/rtl_match.h"

namespace rom_nom_nom::lifter::combine_model {
namespace {

bool IsGpRegOrPseudoNonStrict(const RtlExpr& expr) {
  return expr.op == RtlOp::kReg &&
         (expr.RegNo() >= kFirstPseudoRegister || (expr.RegNo() >= 0 && expr.RegNo() < 32));
}

bool IsFpModeSupported(RtlMachineMode m, const CombineTargetConfig& cfg) {
  return cfg.target_hard_float &&
         (m == RtlMachineMode::kSf || (m == RtlMachineMode::kDf && cfg.target_double_float));
}

bool IsMemoryOperand(const RtlExpr& op, RtlMachineMode mode, const CombineTargetConfig& cfg) {
  return op.op == RtlOp::kMem && IsGeneralOperand(op, mode, cfg);
}

bool IsNonImmediateOperand(const RtlExpr& op, RtlMachineMode mode, const CombineTargetConfig& cfg) {
  return !IsConstantP(op) && IsGeneralOperand(op, mode, cfg);
}

bool IsUnsArithOperand(const RtlExpr& op, RtlMachineMode mode, const CombineTargetConfig& cfg) {
  return (op.op == RtlOp::kConstInt && IsSmallIntUnsigned(op.int_val)) ||
         IsRegisterOperand(op, mode, cfg);
}

bool IsEqualityOp(const RtlExpr& op) {
  return op.op == RtlOp::kEq || op.op == RtlOp::kNe;
}

bool IsFpCcReg(const RtlExpr& expr, bool rev_fp) {
  return expr.op == RtlOp::kReg && expr.RegNo() == kFpswRegnum &&
         (rev_fp ? IsCcRevFpMode(expr) : IsCcFpMode(expr));
}

bool IsCallInsnOperand(const RtlExpr& op, const CombineTargetConfig& cfg) {
  if (op.op != RtlOp::kMem || op.children.empty()) {
    return false;
  }
  const RtlExpr& addr = op.children[0];
  if (IsConstantAddressP(addr, cfg)) {
    return true;
  }
  return addr.op == RtlOp::kReg && !addr.IsArgPointerReg() &&
         (addr.RegNo() < kMipsFirstVirtualRegister || addr.RegNo() > kMipsLastVirtualRegister);
}

// Mirrors `call_internal{1,2,3a,3b,4a,4b}` / `call_value_internal*` call target
// memory operand (`mips.md:6133-6405`).
bool IsCallTargetMem(const RtlExpr& op, const CombineTargetConfig& cfg) {
  if (!cfg.target_long_calls) {
    return IsCallInsnOperand(op, cfg);
  }
  return op.op == RtlOp::kMem && op.mode == cfg.Pmode() && !op.children.empty() &&
         IsRegisterOperand(op.children[0], cfg.Pmode(), cfg);
}

// Mirrors `recog.c:892-900` (`scratch_operand`).
bool IsScratchOperand(const RtlExpr& op, RtlMachineMode mode) {
  return op.mode == mode &&
         (op.op == RtlOp::kScratch || (op.op == RtlOp::kReg && op.RegNo() < kFirstPseudoRegister));
}

bool MatchesClobberScratchList(const RtlExpr& pat, size_t start_idx,
                               absl::Span<const RtlMachineMode> modes,
                               std::vector<RtlExpr>* added_clobbers) {
  if (pat.op != RtlOp::kParallel || pat.children.size() == start_idx) {
    for (RtlMachineMode m : modes) {
      added_clobbers->push_back(RtlExpr::MakeClobber(RtlExpr::MakeScratch(m)));
    }
    return true;
  }
  if (pat.children.size() != start_idx + modes.size()) {
    return false;
  }
  for (size_t i = 0; i < modes.size(); ++i) {
    const RtlExpr* target = nullptr;
    if (!MatchClobber(pat.children[start_idx + i], &target) ||
        !IsScratchOperand(*target, modes[i])) {
      return false;
    }
  }
  return true;
}

bool MatchesClobberFixedReg(const RtlExpr& pat, size_t idx, RtlMachineMode mode, int regno) {
  const RtlExpr* target = nullptr;
  return pat.op == RtlOp::kParallel && pat.children.size() == idx + 1 &&
         MatchClobber(pat.children[idx], &target) && target->op == RtlOp::kReg &&
         target->mode == mode && target->RegNo() == regno;
}

bool MatchesClobberReg(const RtlExpr& pat, size_t idx, RtlMachineMode mode,
                       const CombineTargetConfig& cfg) {
  const RtlExpr* target = nullptr;
  return pat.op == RtlOp::kParallel && pat.children.size() == idx + 1 &&
         MatchClobber(pat.children[idx], &target) && IsRegisterOperand(*target, mode, cfg);
}

bool IsFpMulExpr(const RtlExpr& e, RtlMachineMode m, const CombineTargetConfig& cfg) {
  return e.op == RtlOp::kMult && e.mode == m && e.children.size() == 2 &&
         IsRegisterOperand(e.children[0], m, cfg) && IsRegisterOperand(e.children[1], m, cfg);
}

// Matches `(mult:OUT (ext:OUT reg:IN) (ext:OUT reg:IN))` where both `ext`s are
// `kSignExtend` or both `kZeroExtend`.
bool IsExtMulExpr(const RtlExpr& e, RtlMachineMode out_mode, RtlMachineMode in_mode,
                  const CombineTargetConfig& cfg, bool* is_signed) {
  if (e.op != RtlOp::kMult || e.mode != out_mode || e.children.size() != 2) {
    return false;
  }
  const RtlExpr& a = e.children[0];
  const RtlExpr& b = e.children[1];
  const bool both_sext = a.op == RtlOp::kSignExtend && b.op == RtlOp::kSignExtend;
  const bool both_zext = a.op == RtlOp::kZeroExtend && b.op == RtlOp::kZeroExtend;
  if ((!both_sext && !both_zext) || a.mode != out_mode || b.mode != out_mode ||
      a.children.size() != 1 || b.children.size() != 1) {
    return false;
  }
  if (!IsRegisterOperand(a.children[0], in_mode, cfg) ||
      !IsRegisterOperand(b.children[0], in_mode, cfg)) {
    return false;
  }
  if (is_signed != nullptr) {
    *is_signed = both_sext;
  }
  return true;
}

// Recognizes `(set (pc) ...)` (`mips.md:4489-4681, 5800-5860`).
int RecogSetPc(const RtlExpr& src, const CombineTargetConfig& cfg) {
  if (src.op == RtlOp::kLabelRef) {
    return 299;
  }
  if (IsRegisterOperand(src, cfg.Pmode(), cfg)) {
    return cfg.target_long64 ? 301 : 300;
  }
  if (src.op != RtlOp::kIfThenElse || src.children.size() != 3) {
    return -1;
  }
  const RtlExpr& cond = src.children[0];
  auto is_pc_or_lbl = [](const RtlExpr& e) {
    return e.op == RtlOp::kPc || e.op == RtlOp::kLabelRef;
  };
  if (!is_pc_or_lbl(src.children[1]) || !is_pc_or_lbl(src.children[2]) ||
      cond.children.size() != 2) {
    return -1;
  }
  if ((IsCcFpMode(cond) || IsCcRevFpMode(cond)) && IsEqualityOp(cond) &&
      IsFpCcReg(cond.children[0], IsCcRevFpMode(cond)) && cond.children[1].op == RtlOp::kConstInt &&
      cond.children[1].int_val == 0 && cfg.target_hard_float) {
    return 240;
  }
  if ((cond.mode == RtlMachineMode::kSi || cond.mode == RtlMachineMode::kDi) &&
      cond.IsComparison() && IsRegisterOperand(cond.children[0], cond.mode, cfg)) {
    if (cond.children[1].op == RtlOp::kConstInt && cond.children[1].int_val == 0) {
      return cond.mode == RtlMachineMode::kSi ? 244 : 245;
    }
    if (IsEqualityOp(cond) && IsRegisterOperand(cond.children[1], cond.mode, cfg)) {
      return cond.mode == RtlMachineMode::kSi ? 246 : 247;
    }
  }
  return -1;
}

// Recognizes `mov{qi,hi,si,di,sf,df}_internal*` (`mips.md:3037-3538`).
int RecogMove(const RtlExpr& dst, const RtlExpr& src, const CombineTargetConfig& cfg) {
  const RtlMachineMode m = dst.mode;
  if (m != RtlMachineMode::kQi && m != RtlMachineMode::kHi && m != RtlMachineMode::kSi &&
      m != RtlMachineMode::kDi && m != RtlMachineMode::kSf && m != RtlMachineMode::kDf) {
    return -1;
  }
  if (!IsNonImmediateOperand(dst, m, cfg) || !IsGeneralOperand(src, m, cfg)) {
    return -1;
  }
  const bool reg_or_zero =
      IsRegisterOperand(dst, m, cfg) || IsRegisterOperand(src, m, cfg) ||
      (src.op == RtlOp::kConstInt && src.int_val == 0) ||
      ((m == RtlMachineMode::kDi || m == RtlMachineMode::kSf || m == RtlMachineMode::kDf) &&
       IsConstZero(src, m));
  if (!reg_or_zero) {
    return -1;
  }
  if (m == RtlMachineMode::kSi) return cfg.target_debug_h ? 161 : 162;
  if (m == RtlMachineMode::kHi) return cfg.target_debug_h ? 164 : 165;
  if (m == RtlMachineMode::kQi) return cfg.target_debug_h ? 167 : 168;
  if (m == RtlMachineMode::kDi) return cfg.target_64bit ? 158 : 156;
  if (m == RtlMachineMode::kSf) return cfg.target_hard_float ? 170 : 171;
  return IsFpModeSupported(m, cfg) ? ((cfg.target_float64 && !cfg.target_64bit) ? 173 : 172) : 174;
}

// Recognizes binary arithmetic, bitwise, shift, and SCC `SET` sources.
int RecogBinaryOp(const RtlExpr& pat, const RtlExpr& dst, RtlMachineMode m, const RtlExpr& src,
                  const CombineTargetConfig& cfg, std::vector<RtlExpr>* added_clobbers) {
  const RtlExpr& op1 = src.children[0];
  const RtlExpr& op2 = src.children[1];
  const bool non_par = pat.op != RtlOp::kParallel;

  if (src.op == RtlOp::kPlus || src.op == RtlOp::kMinus) {
    if (m == RtlMachineMode::kSf || m == RtlMachineMode::kDf) {
      if (!non_par) {
        return -1;
      }
      if (IsFpModeSupported(m, cfg) && IsRegisterOperand(op1, m, cfg) &&
          IsRegisterOperand(op2, m, cfg)) {
        return 1;
      }
      // MIPS4 `madd.{s,d}`, `msub.{s,d}`, and `nmsub.{s,d}` (`mips.md:1155-1242`):
      // condition is `mips_isa >= 4 && TARGET_HARD_FLOAT` (not gated on `TARGET_DOUBLE_FLOAT`).
      if (cfg.mips_isa >= 4 && cfg.target_hard_float) {
        if (IsFpMulExpr(op1, m, cfg) && IsRegisterOperand(op2, m, cfg)) {
          return 50;
        }
        if (src.op == RtlOp::kMinus && IsRegisterOperand(op1, m, cfg) && IsFpMulExpr(op2, m, cfg)) {
          return 56;
        }
      }
      return -1;
    }
    if (src.op == RtlOp::kPlus && cfg.target_mad && RtxEqualP(op2, dst)) {
      // `madsi` (`mips.md:1082-1093`): `(plus:SI (mult:SI reg reg) (match_dup 0))`.
      if (m == RtlMachineMode::kSi && IsFpMulExpr(op1, m, cfg) &&
          MatchesClobberScratchList(pat, 1, {m, m}, added_clobbers)) {
        return 45;
      }
      // `maddi`/`maddi_64bit`/`umaddi`/`umaddi_64bit` (`mips.md:1095-1151`).
      bool is_signed = false;
      if (m == RtlMachineMode::kDi &&
          IsExtMulExpr(op1, RtlMachineMode::kDi, RtlMachineMode::kSi, cfg, &is_signed)) {
        if (!cfg.target_64bit &&
            MatchesClobberScratchList(pat, 1, {RtlMachineMode::kSi}, added_clobbers)) {
          return is_signed ? 46 : 48;
        }
        if (cfg.target_64bit &&
            MatchesClobberScratchList(pat, 1, {RtlMachineMode::kDi, RtlMachineMode::kDi},
                                      added_clobbers)) {
          return is_signed ? 47 : 49;
        }
      }
    }
    const bool ok_imm = op2.op != RtlOp::kConstInt || op2.int_val != -32768;
    if ((m == RtlMachineMode::kSi || (m == RtlMachineMode::kDi && cfg.target_64bit)) && non_par &&
        IsRegOr0Operand(op1, m, cfg) && IsArithOperand(op2, m, cfg) && ok_imm) {
      return src.op == RtlOp::kPlus ? (m == RtlMachineMode::kSi ? 3 : 8)
                                    : (m == RtlMachineMode::kSi ? 12 : 17);
    }
    if (m == RtlMachineMode::kDi && !cfg.target_64bit && !cfg.target_debug_g &&
        IsRegisterOperand(op1, m, cfg) && IsArithOperand(op2, m, cfg) && ok_imm &&
        MatchesClobberReg(pat, 1, RtlMachineMode::kSi, cfg)) {
      return src.op == RtlOp::kPlus ? 4 : 13;
    }
    return -1;
  }
  if (src.op == RtlOp::kMult) {
    if (IsFpModeSupported(m, cfg) && non_par && IsRegisterOperand(op1, m, cfg) &&
        IsRegisterOperand(op2, m, cfg)) {
      return 25;
    }
    if (m == RtlMachineMode::kSi && IsRegisterOperand(op1, m, cfg) &&
        IsRegisterOperand(op2, m, cfg)) {
      // `mips.md:848-895`: `mulsi3_internal` (`!is_r4000`, 2 scratches) precedes
      // `mulsi3_r4650` (`target_mad`, 3 scratches), so 0-clobber matches `mulsi3_internal`
      // while 3-clobber `PARALLEL` under `-mmad` falls through to `mulsi3_r4650`.
      if (!cfg.is_r4000 && MatchesClobberScratchList(pat, 1, {m, m}, added_clobbers)) {
        return 29;
      }
      if (cfg.is_r4000 && MatchesClobberScratchList(pat, 1, {m, m, m}, added_clobbers)) {
        return 30;
      }
      if (cfg.target_mad && MatchesClobberScratchList(pat, 1, {m, m, m}, added_clobbers)) {
        return 31;
      }
    }
    if (m == RtlMachineMode::kDi && cfg.target_64bit && IsRegisterOperand(op1, m, cfg) &&
        IsRegisterOperand(op2, m, cfg)) {
      if (!cfg.is_r4000 && MatchesClobberScratchList(pat, 1, {m, m}, added_clobbers)) {
        return 33;
      }
      if (cfg.is_r4000 && MatchesClobberScratchList(pat, 1, {m, m, m}, added_clobbers)) {
        return 34;
      }
    }
    bool is_signed = false;
    if (m == RtlMachineMode::kDi &&
        IsExtMulExpr(src, RtlMachineMode::kDi, RtlMachineMode::kSi, cfg, &is_signed)) {
      const bool ok = cfg.target_64bit ? MatchesClobberScratchList(pat, 1, {m, m}, added_clobbers)
                                       : MatchesClobberScratchList(pat, 1, {RtlMachineMode::kSi},
                                                                   added_clobbers);
      return ok ? (is_signed ? 36 : 40) : -1;
    }
    return -1;
  }
  if (src.op == RtlOp::kDiv || src.op == RtlOp::kUdiv || src.op == RtlOp::kMod ||
      src.op == RtlOp::kUmod) {
    if (src.op == RtlOp::kDiv && IsFpModeSupported(m, cfg) && non_par &&
        IsRegisterOperand(op1, m, cfg) && IsRegisterOperand(op2, m, cfg)) {
      return 58;
    }
    // `div{si,di}3`/`mod{si,di}3`/`udiv*`/`umod*` (`mips.md:1385-1488`): `!optimize` and
    // `nonmemory_operand` for `op2`.
    const bool op2_nonmem =
        IsRegisterOperand(op2, m, cfg) || (IsConstantP(op2) && IsGeneralOperand(op2, m, cfg));
    if (cfg.optimize_level == 0 &&
        (m == RtlMachineMode::kSi || (m == RtlMachineMode::kDi && cfg.target_64bit)) &&
        IsRegisterOperand(op1, m, cfg) && op2_nonmem &&
        MatchesClobberScratchList(pat, 1, {m, m, m}, added_clobbers)) {
      return m == RtlMachineMode::kSi ? 64 : 65;
    }
    return -1;
  }
  if (src.op == RtlOp::kAnd || src.op == RtlOp::kIor || src.op == RtlOp::kXor) {
    if (!non_par) return -1;
    if (m == RtlMachineMode::kSi && IsUnsArithOperand(op1, m, cfg) &&
        IsUnsArithOperand(op2, m, cfg)) {
      return 90;
    }
    if (m == RtlMachineMode::kDi && (cfg.target_64bit || !cfg.target_debug_g)) {
      if (IsRegisterOperand(op1, m, cfg) && IsRegisterOperand(op2, m, cfg)) return 91;
      // `anddi3_internal1` (`1889`), `xordi3_immed` (`1992`); `iordi3` has no `K` pattern (`1913`).
      if (cfg.target_64bit && src.op != RtlOp::kIor && IsRegisterOperand(op1, m, cfg) &&
          IsUnsArithOperand(op2, m, cfg)) {
        return 92;
      }
    }
    return -1;
  }
  if (src.op == RtlOp::kAshift || src.op == RtlOp::kAshiftrt || src.op == RtlOp::kLshiftrt) {
    if ((m == RtlMachineMode::kSi || (m == RtlMachineMode::kDi && cfg.target_64bit)) && non_par &&
        IsRegisterOperand(op1, m, cfg) && IsArithOperand(op2, RtlMachineMode::kSi, cfg)) {
      return m == RtlMachineMode::kSi ? 180 : 184;
    }
    if (m == RtlMachineMode::kDi && !cfg.target_64bit && !cfg.target_debug_g &&
        IsRegisterOperand(op1, m, cfg) && MatchesClobberReg(pat, 1, RtlMachineMode::kSi, cfg)) {
      if (op2.op == RtlOp::kConstInt && IsSmallInt(op2.int_val) && (op2.int_val & 63) != 0) {
        return 182;
      }
      if (IsRegisterOperand(op2, RtlMachineMode::kSi, cfg)) {
        return 181;
      }
    }
    return -1;
  }
  if (src.IsComparison() && non_par &&
      (m == RtlMachineMode::kSi || (m == RtlMachineMode::kDi && cfg.target_64bit)) &&
      IsRegisterOperand(op1, m, cfg)) {
    if (src.op == RtlOp::kEq || src.op == RtlOp::kNe) {
      if (op2.op == RtlOp::kConstInt && op2.int_val == 0) return 250;
      return (cfg.target_debug_c && IsUnsArithOperand(op2, m, cfg)) ? 251 : -1;
    }
    if (src.op == RtlOp::kLt || src.op == RtlOp::kLtu) {
      return IsArithOperand(op2, m, cfg) ? 260 : -1;
    }
    if (src.op == RtlOp::kGt || src.op == RtlOp::kGtu) {
      return IsRegOr0Operand(op2, m, cfg) ? 262 : -1;
    }
    if (src.op == RtlOp::kLe || src.op == RtlOp::kLeu) {
      if (op2.op == RtlOp::kConstInt && IsSmallInt(op2.int_val) && op2.int_val < 32767) return 270;
      return (cfg.target_debug_c && IsRegisterOperand(op2, m, cfg)) ? 271 : -1;
    }
    return (cfg.target_debug_c && IsArithOperand(op2, m, cfg)) ? 275 : -1;
  }
  return -1;
}

// Recognizes unary arithmetic, bitwise `not`/`nor`, extends, truncates, floats.
int RecogUnaryOrConvertOp(const RtlExpr& pat, RtlMachineMode m, const RtlExpr& src,
                          const CombineTargetConfig& cfg, std::vector<RtlExpr>* added_clobbers) {
  const RtlExpr& op1 = src.children[0];
  const bool non_par = pat.op != RtlOp::kParallel;

  switch (src.op) {
    case RtlOp::kNeg:
      if (non_par &&
          (m == RtlMachineMode::kSi || (m == RtlMachineMode::kDi && cfg.target_64bit) ||
           IsFpModeSupported(m, cfg)) &&
          IsRegisterOperand(op1, m, cfg)) {
        return 80;
      }
      if (m == RtlMachineMode::kDi && !cfg.target_64bit && !cfg.target_debug_g &&
          IsRegisterOperand(op1, m, cfg) && MatchesClobberReg(pat, 1, RtlMachineMode::kSi, cfg)) {
        return 81;
      }
      if (non_par && cfg.mips_isa >= 4 && cfg.target_hard_float &&
          (m == RtlMachineMode::kSf || m == RtlMachineMode::kDf) && op1.op == RtlOp::kPlus &&
          op1.mode == m && op1.children.size() == 2 && IsFpMulExpr(op1.children[0], m, cfg) &&
          IsRegisterOperand(op1.children[1], m, cfg)) {
        return 54;  // MIPS4 `nmadd.{s,d}` (`mips.md:1200-1220`)
      }
      return -1;
    case RtlOp::kNot:
      if (!non_par || (m != RtlMachineMode::kSi && m != RtlMachineMode::kDi)) return -1;
      if (IsRegisterOperand(op1, m, cfg)) return 85;
      if (op1.op == RtlOp::kIor && op1.mode == m && op1.children.size() == 2 &&
          (m == RtlMachineMode::kSi ? (IsRegOr0Operand(op1.children[0], m, cfg) &&
                                       IsRegOr0Operand(op1.children[1], m, cfg))
                                    : (IsRegisterOperand(op1.children[0], m, cfg) &&
                                       IsRegisterOperand(op1.children[1], m, cfg)))) {
        return m == RtlMachineMode::kSi ? 87 : 88;  // `norsi3` / `nordi3` (`mips.md:1796-1822`)
      }
      return -1;
    case RtlOp::kAbs:
      return (non_par && IsRegisterOperand(op1, m, cfg) &&
              (m == RtlMachineMode::kSi || (m == RtlMachineMode::kDi && cfg.target_64bit) ||
               IsFpModeSupported(m, cfg)))
                 ? 75
                 : -1;
    case RtlOp::kSqrt:
      return (non_par && cfg.mips_isa >= 2 && IsFpModeSupported(m, cfg) &&
              IsRegisterOperand(op1, m, cfg))
                 ? 73
                 : -1;
    case RtlOp::kFfs:
      return ((m == RtlMachineMode::kSi || (m == RtlMachineMode::kDi && cfg.target_64bit)) &&
              IsRegisterOperand(op1, m, cfg) &&
              MatchesClobberScratchList(pat, 1, {m, m}, added_clobbers))
                 ? (m == RtlMachineMode::kSi ? 78 : 79)
                 : -1;
    case RtlOp::kSignExtend:
      if (!non_par) return -1;
      if (m == RtlMachineMode::kDi && cfg.target_64bit &&
          (op1.op == RtlOp::kPlus || op1.op == RtlOp::kMinus) && op1.mode == RtlMachineMode::kSi &&
          op1.children.size() == 2 && IsRegOr0Operand(op1.children[0], RtlMachineMode::kSi, cfg) &&
          IsArithOperand(op1.children[1], RtlMachineMode::kSi, cfg) &&
          (op1.children[1].op != RtlOp::kConstInt || op1.children[1].int_val != -32768)) {
        return op1.op == RtlOp::kPlus ? 9 : 18;  // `addsi3_internal_2` / `subsi3_internal_2`
      }
      if (m == RtlMachineMode::kDi && cfg.target_64bit && op1.mode == RtlMachineMode::kSi &&
          IsMemoryOperand(op1, RtlMachineMode::kSi, cfg)) {
        return 125;  // `extendsidi2_internal` (`mips.md:2297`: `memory_operand`)
      }
      if (((m == RtlMachineMode::kSi &&
            (op1.mode == RtlMachineMode::kQi || op1.mode == RtlMachineMode::kHi)) ||
           (m == RtlMachineMode::kHi && op1.mode == RtlMachineMode::kQi) ||
           (m == RtlMachineMode::kDi && cfg.target_64bit &&
            (op1.mode == RtlMachineMode::kQi || op1.mode == RtlMachineMode::kHi))) &&
          IsMemoryOperand(op1, op1.mode, cfg)) {
        return 126;
      }
      return -1;
    case RtlOp::kZeroExtend:
      if (!non_par) return -1;
      if (cfg.target_64bit && op1.op == RtlOp::kTruncate && op1.children.size() == 1 &&
          IsRegisterOperand(op1.children[0], RtlMachineMode::kDi, cfg) &&
          ((m == RtlMachineMode::kSi &&
            (op1.mode == RtlMachineMode::kHi || op1.mode == RtlMachineMode::kQi)) ||
           (m == RtlMachineMode::kHi && op1.mode == RtlMachineMode::kQi))) {
        return 115;
      }
      if (m == RtlMachineMode::kDi && cfg.target_64bit && op1.mode == RtlMachineMode::kSi &&
          IsMemoryOperand(op1, RtlMachineMode::kSi, cfg)) {
        return 118;
      }
      if (((m == RtlMachineMode::kSi &&
            (op1.mode == RtlMachineMode::kQi || op1.mode == RtlMachineMode::kHi)) ||
           (m == RtlMachineMode::kHi && op1.mode == RtlMachineMode::kQi) ||
           (m == RtlMachineMode::kDi && cfg.target_64bit &&
            (op1.mode == RtlMachineMode::kQi || op1.mode == RtlMachineMode::kHi))) &&
          IsNonImmediateOperand(op1, op1.mode, cfg)) {
        return 119;
      }
      return -1;
    case RtlOp::kTruncate: {
      // `smulsi3_highpart`/`umulsi3_highpart` (`mips.md:986-998, 1037-1049`, all ISAs).
      bool is_signed = false;
      if (m == RtlMachineMode::kSi && op1.op == RtlOp::kLshiftrt &&
          op1.mode == RtlMachineMode::kDi && op1.children.size() == 2 &&
          op1.children[1].op == RtlOp::kConstInt && op1.children[1].int_val == 32 &&
          IsExtMulExpr(op1.children[0], RtlMachineMode::kDi, RtlMachineMode::kSi, cfg,
                       &is_signed) &&
          MatchesClobberScratchList(pat, 1, {RtlMachineMode::kSi, RtlMachineMode::kSi},
                                    added_clobbers)) {
        return is_signed ? 38 : 42;
      }
      // `smuldi3_highpart`/`umuldi3_highpart` (`mips.md:1051-1077`, `TARGET_64BIT`).
      if (m == RtlMachineMode::kDi && cfg.target_64bit && op1.op == RtlOp::kLshiftrt &&
          op1.mode == RtlMachineMode::kTi && op1.children.size() == 2 &&
          op1.children[1].op == RtlOp::kConstInt && op1.children[1].int_val == 64 &&
          IsExtMulExpr(op1.children[0], RtlMachineMode::kTi, RtlMachineMode::kDi, cfg,
                       &is_signed) &&
          MatchesClobberScratchList(pat, 1, {RtlMachineMode::kDi, RtlMachineMode::kDi},
                                    added_clobbers)) {
        return is_signed ? 43 : 44;
      }
      if (!non_par || !cfg.target_64bit) {
        return -1;
      }
      if ((m == RtlMachineMode::kSi || m == RtlMachineMode::kHi || m == RtlMachineMode::kQi) &&
          IsRegisterOperand(op1, RtlMachineMode::kDi, cfg)) {
        return 108;
      }
      if (m == RtlMachineMode::kSi &&
          (op1.op == RtlOp::kAshiftrt || op1.op == RtlOp::kLshiftrt || op1.op == RtlOp::kAshift) &&
          op1.mode == RtlMachineMode::kDi && op1.children.size() == 2 &&
          IsRegisterOperand(op1.children[0], RtlMachineMode::kDi, cfg) &&
          op1.children[1].op == RtlOp::kConstInt && IsSmallInt(op1.children[1].int_val)) {
        return 111;
      }
      return -1;
    }
    case RtlOp::kFloatTruncate:
      return (non_par && IsFpModeSupported(RtlMachineMode::kDf, cfg) && m == RtlMachineMode::kSf &&
              IsRegisterOperand(op1, RtlMachineMode::kDf, cfg))
                 ? 107
                 : -1;
    case RtlOp::kFloatExtend:
      return (non_par && IsFpModeSupported(RtlMachineMode::kDf, cfg) && m == RtlMachineMode::kDf &&
              IsRegisterOperand(op1, RtlMachineMode::kSf, cfg))
                 ? 132
                 : -1;
    case RtlOp::kFloat:
      return (non_par && IsFpModeSupported(m, cfg) &&
              (op1.mode == RtlMachineMode::kSi ||
               (op1.mode == RtlMachineMode::kDi && cfg.target_64bit && cfg.target_double_float)) &&
              IsNonImmediateOperand(op1, op1.mode, cfg))
                 ? 137
                 : -1;
    default:
      return -1;
  }
}

int RecogSingleSetCore(const RtlExpr& pat, const RtlExpr& set_expr, const CombineTargetConfig& cfg,
                       std::vector<RtlExpr>* added_clobbers) {
  const RtlExpr& dst = set_expr.SetDest();
  const RtlExpr& src = set_expr.SetSrc();
  if (dst.op == RtlOp::kPc) {
    return pat.op == RtlOp::kParallel ? -1 : RecogSetPc(src, cfg);
  }
  const RtlMachineMode m = dst.mode;
  // `fix_trunc{df,sf}{si,di}2` (`mips.md:2485-2592`): dest is `general_operand`.
  if (src.op == RtlOp::kFix && src.children.size() == 1 && cfg.target_hard_float &&
      IsGeneralOperand(dst, m, cfg) && !IsConstantP(dst)) {
    const RtlExpr& op1 = src.children[0];
    if (m == RtlMachineMode::kSi && IsFpModeSupported(op1.mode, cfg) &&
        IsRegisterOperand(op1, op1.mode, cfg) &&
        MatchesClobberScratchList(pat, 1, {RtlMachineMode::kSi, op1.mode}, added_clobbers)) {
      return op1.mode == RtlMachineMode::kDf ? 133 : 134;
    }
    if (m == RtlMachineMode::kDi && cfg.target_64bit && cfg.target_double_float &&
        (op1.mode == RtlMachineMode::kDf || op1.mode == RtlMachineMode::kSf) &&
        IsRegisterOperand(op1, op1.mode, cfg) &&
        MatchesClobberScratchList(pat, 1, {RtlMachineMode::kDf}, added_clobbers)) {
      return op1.mode == RtlMachineMode::kDf ? 135 : 136;
    }
    return -1;
  }
  // FP compares targeting `(reg:CC_FP/CC_REV_FP 67)` (`mips.md:5574-5785`,
  // `mips.h:3032-3035` `SELECT_CC_MODE`): only `NE` (`sne_df`/`sne_sf`) uses
  // `CC_REV_FP`; `EQ`, `LT`, `LE`, `GT`, and `GE` all use `CC_FP`.
  if ((IsCcFpMode(dst) || IsCcRevFpMode(dst)) && IsFpCcReg(dst, IsCcRevFpMode(dst)) &&
      pat.op != RtlOp::kParallel && src.IsComparison() && src.children.size() == 2) {
    const RtlMachineMode cm = src.children[0].mode;
    const bool wants_rev = (src.op == RtlOp::kNe);
    if (IsFpModeSupported(cm, cfg) && IsRegisterOperand(src.children[0], cm, cfg) &&
        IsRegisterOperand(src.children[1], cm, cfg) &&
        (src.op == RtlOp::kEq || src.op == RtlOp::kNe || src.op == RtlOp::kLt ||
         src.op == RtlOp::kLe || src.op == RtlOp::kGt || src.op == RtlOp::kGe) &&
        wants_rev == IsCcRevFpMode(dst) && wants_rev == IsCcRevFpMode(src)) {
      return 285;
    }
    return -1;
  }
  // `movsi_ulw` (`mips.md:2927-2954`) & `movsi_usw` (`mips.md:2956-2980`).
  if (pat.op != RtlOp::kParallel && src.op == RtlOp::kUnspec && src.children.size() == 1) {
    if (src.int_val == 0 && IsRegisterOperand(dst, RtlMachineMode::kSi, cfg) &&
        IsGeneralOperand(src.children[0], RtlMachineMode::kQi, cfg)) {
      return 150;
    }
    if (src.int_val == 1 && IsMemoryOperand(dst, RtlMachineMode::kQi, cfg) &&
        IsRegOr0Operand(src.children[0], RtlMachineMode::kSi, cfg)) {
      return 151;
    }
  }
  // `loadgp` (`mips.md:3554-3561`, `insn-emit.c:7901-7905`).
  if (dst.op == RtlOp::kReg && dst.mode == RtlMachineMode::kDi && dst.RegNo() == 28 &&
      src.op == RtlOp::kUnspecVolatile && src.int_val == 2 && src.children.size() == 1 &&
      (src.children[0].mode == RtlMachineMode::kDi ||
       src.children[0].mode == RtlMachineMode::kVoid ||
       src.children[0].mode == RtlMachineMode::kNone) &&
      IsLegitimateAddress(RtlMachineMode::kDi, src.children[0], cfg)) {
    if (pat.op != RtlOp::kParallel) {
      added_clobbers->push_back(RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kDi, 1)));
      return 175;
    }
    if (MatchesClobberFixedReg(pat, 1, RtlMachineMode::kDi, 1)) {
      return 175;
    }
    return -1;
  }
  // `get_fnaddr` (`mips.md:6071-6080`, `insn-emit.c:7889-7893`).
  if (cfg.target_embedded_pic && IsRegisterOperand(dst, RtlMachineMode::kVoid, cfg) &&
      src.op == RtlOp::kUnspec && src.int_val == 1 && src.children.size() == 1 &&
      src.children[0].op == RtlOp::kSymbolRef) {
    if (pat.op != RtlOp::kParallel) {
      added_clobbers->push_back(RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, 31)));
      return 310;
    }
    if (MatchesClobberFixedReg(pat, 1, RtlMachineMode::kSi, 31)) {
      return 310;
    }
    return -1;
  }
  if (pat.op != RtlOp::kParallel && (src.op == RtlOp::kReg || src.op == RtlOp::kSubreg ||
                                     src.op == RtlOp::kMem || IsConstantP(src))) {
    return RecogMove(dst, src, cfg);
  }
  if (!IsRegisterOperand(dst, m, cfg) || src.mode != m) {
    return -1;
  }
  if (src.children.size() == 2) {
    return RecogBinaryOp(pat, dst, m, src, cfg, added_clobbers);
  }
  if (src.children.size() == 1) {
    return RecogUnaryOrConvertOp(pat, m, src, cfg, added_clobbers);
  }
  // MIPS4 conditional move (`mips.md:6465-6575`).
  if (src.op == RtlOp::kIfThenElse && src.children.size() == 3 && cfg.mips_isa >= 4 &&
      pat.op != RtlOp::kParallel) {
    const RtlExpr& cond = src.children[0];
    if (IsEqualityOp(cond) && cond.children.size() == 2 &&
        (cond.mode == RtlMachineMode::kVoid || cond.mode == RtlMachineMode::kNone) &&
        cond.children[1].op == RtlOp::kConstInt && cond.children[1].int_val == 0 &&
        (IsFpCcReg(cond.children[0], false) ||
         IsRegisterOperand(cond.children[0],
                           m == RtlMachineMode::kDi ? RtlMachineMode::kDi : RtlMachineMode::kSi,
                           cfg)) &&
        ((m == RtlMachineMode::kSi || m == RtlMachineMode::kDi)
             ? (IsRegOr0Operand(src.children[1], m, cfg) &&
                IsRegOr0Operand(src.children[2], m, cfg))
             : (IsFpModeSupported(m, cfg) && IsRegisterOperand(src.children[1], m, cfg) &&
                IsRegisterOperand(src.children[2], m, cfg)))) {
      return 330;
    }
  }
  return -1;
}

int RecogPatternOnce(const RtlExpr& pat, const CombineTargetConfig& cfg,
                     std::vector<RtlExpr>* added_clobbers) {
  added_clobbers->clear();
  if (pat.op == RtlOp::kConstInt && pat.int_val == 0) {
    return 329;
  }
  if (pat.op == RtlOp::kUnspecVolatile) {
    return 308;
  }
  if (pat.IsSet()) {
    return RecogSingleSetCore(pat, pat, cfg, added_clobbers);
  }
  if (pat.op != RtlOp::kParallel || pat.children.empty()) {
    return -1;
  }

  const RtlExpr& e0 = pat.children[0];
  // `return_internal` (`mips.md:5934-5941`): strictly `[(return), (use reg:SI)]`.
  if (e0.op == RtlOp::kReturn) {
    if (pat.children.size() == 2 && pat.children[1].op == RtlOp::kUse &&
        pat.children[1].children.size() == 1 &&
        IsRegisterOperand(pat.children[1].children[0], RtlMachineMode::kSi, cfg)) {
      return 305;
    }
    return -1;
  }
  // `call_internal{1,2,3a,3b,4a,4b}` (`mips.md:6133-6230`): strictly 2-elem `PARALLEL`
  // with `(clobber register_operand:SI)`.
  if (e0.op == RtlOp::kCall) {
    if (pat.children.size() == 2 && e0.children.size() == 2 &&
        IsCallTargetMem(e0.children[0], cfg) &&
        MatchesClobberReg(pat, 1, RtlMachineMode::kSi, cfg)) {
      return 312;
    }
    return -1;
  }
  if (!e0.IsSet()) {
    return -1;
  }
  // `call_value_internal*` (`mips.md:6280-6405`): strictly 2-elem `PARALLEL`.
  if (e0.SetSrc().op == RtlOp::kCall) {
    if (pat.children.size() == 2 && e0.SetSrc().children.size() == 2 &&
        IsRegisterOperand(e0.SetDest(), RtlMachineMode::kVoid, cfg) &&
        IsCallTargetMem(e0.SetSrc().children[0], cfg) &&
        MatchesClobberReg(pat, 1, RtlMachineMode::kSi, cfg)) {
      return 320;
    }
    return -1;
  }
  // `divmod{si,di}4` / `udivmod{si,di}4` (`mips.md:1285-1370`): requires `optimize`.
  if (cfg.optimize_level > 0 && pat.children.size() >= 2 && pat.children[1].IsSet()) {
    const RtlExpr& e1 = pat.children[1];
    const RtlMachineMode m = e0.SetDest().mode;
    if ((m == RtlMachineMode::kSi || (m == RtlMachineMode::kDi && cfg.target_64bit)) &&
        IsRegisterOperand(e0.SetDest(), m, cfg) && IsRegisterOperand(e1.SetDest(), m, cfg) &&
        ((e0.SetSrc().op == RtlOp::kDiv && e1.SetSrc().op == RtlOp::kMod) ||
         (e0.SetSrc().op == RtlOp::kUdiv && e1.SetSrc().op == RtlOp::kUmod)) &&
        e0.SetSrc().children.size() == 2 && e1.SetSrc().children.size() == 2 &&
        RtxEqualP(e0.SetSrc().children[0], e1.SetSrc().children[0]) &&
        RtxEqualP(e0.SetSrc().children[1], e1.SetSrc().children[1]) &&
        IsRegisterOperand(e0.SetSrc().children[0], m, cfg) &&
        IsRegisterOperand(e0.SetSrc().children[1], m, cfg) &&
        MatchesClobberScratchList(pat, 2, {m, m, m}, added_clobbers)) {
      return m == RtlMachineMode::kSi ? 60 : 61;
    }
  }
  // `tablejump_internal{1,2}` (`mips.md:5881-5918`) & `casesi_internal` (`mips.md:6001-6018`).
  if (e0.SetDest().op == RtlOp::kPc) {
    if (pat.children.size() == 2 && IsRegisterOperand(e0.SetSrc(), cfg.Pmode(), cfg) &&
        pat.children[1].op == RtlOp::kUse && pat.children[1].children.size() == 1 &&
        pat.children[1].children[0].op == RtlOp::kLabelRef) {
      return cfg.target_long64 ? 304 : 303;
    }
    const RtlExpr& src = e0.SetSrc();
    if (cfg.target_embedded_pic && src.op == RtlOp::kMem && src.mode == RtlMachineMode::kSi &&
        src.children.size() == 1 && src.children[0].op == RtlOp::kPlus &&
        src.children[0].mode == RtlMachineMode::kSi && src.children[0].children.size() == 2 &&
        src.children[0].children[0].op == RtlOp::kMult &&
        src.children[0].children[0].mode == RtlMachineMode::kSi &&
        src.children[0].children[0].children.size() == 2 &&
        IsRegisterOperand(src.children[0].children[0].children[0], RtlMachineMode::kSi, cfg) &&
        src.children[0].children[0].children[1].op == RtlOp::kConstInt &&
        src.children[0].children[0].children[1].int_val == 4 &&
        src.children[0].children[1].op == RtlOp::kLabelRef && pat.children.size() >= 2) {
      const RtlExpr* clob1 = nullptr;
      if (MatchClobber(pat.children[1], &clob1) &&
          IsRegisterOperand(*clob1, RtlMachineMode::kSi, cfg)) {
        if (pat.children.size() == 2) {
          added_clobbers->push_back(
              RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, 31)));
          return 307;
        }
        if (MatchesClobberFixedReg(pat, 2, RtlMachineMode::kSi, 31)) {
          return 307;
        }
      }
    }
    return -1;
  }
  // `movstrsi_internal{,2,3}` (`mips.md:3587-3676`): strictly 8-elem `PARALLEL`.
  if (e0.SetDest().op == RtlOp::kMem && e0.SetDest().mode == RtlMachineMode::kBlk) {
    if (pat.children.size() != 8 || !IsMemoryOperand(e0.SetDest(), RtlMachineMode::kBlk, cfg) ||
        !IsMemoryOperand(e0.SetSrc(), RtlMachineMode::kBlk, cfg)) {
      return -1;
    }
    for (size_t i = 1; i <= 4; ++i) {
      const RtlExpr* target = nullptr;
      if (!MatchClobber(pat.children[i], &target) ||
          !IsScratchOperand(*target, RtlMachineMode::kSi)) {
        return -1;
      }
    }
    auto is_use_small_int = [](const RtlExpr& u) {
      return u.op == RtlOp::kUse && u.children.size() == 1 &&
             u.children[0].op == RtlOp::kConstInt && IsSmallInt(u.children[0].int_val);
    };
    if (!is_use_small_int(pat.children[5]) || !is_use_small_int(pat.children[6]) ||
        pat.children[7].op != RtlOp::kUse || pat.children[7].children.size() != 1 ||
        pat.children[7].children[0].op != RtlOp::kConstInt) {
      return -1;
    }
    const int64_t kind = pat.children[7].children[0].int_val;
    return (kind == 0 || kind == 1 || kind == 2) ? (176 + static_cast<int>(kind)) : -1;
  }
  return RecogSingleSetCore(pat, e0, cfg, added_clobbers);
}

// Mirrors `recog.c:1137-1202` (`asm_noperands`).
int AsmNOperands(const RtlExpr& body) {
  if (body.op == RtlOp::kAsmOperands) {
    const std::optional<AsmOperandsParts> parts = ExtractAsmOperandsParts(body);
    return parts.has_value() ? static_cast<int>(parts->input_count) : -1;
  }
  if (body.IsSet() && body.SetSrc().op == RtlOp::kAsmOperands) {
    const std::optional<AsmOperandsParts> parts = ExtractAsmOperandsParts(body.SetSrc());
    return parts.has_value() ? static_cast<int>(parts->input_count + 1) : -1;
  }
  if (body.op == RtlOp::kParallel && !body.children.empty() && body.children[0].IsSet() &&
      body.children[0].SetSrc().op == RtlOp::kAsmOperands) {
    size_t i = body.children.size();
    for (; i > 0; --i) {
      if (body.children[i - 1].IsSet()) {
        break;
      }
      if (body.children[i - 1].op != RtlOp::kClobber) {
        return -1;
      }
    }
    const size_t n_sets = i;
    const RtlExpr& first_asm = body.children[0].SetSrc();
    const std::optional<AsmOperandsParts> first_parts = ExtractAsmOperandsParts(first_asm);
    if (!first_parts.has_value()) {
      return -1;
    }
    for (size_t k = 1; k < n_sets; ++k) {
      const RtlExpr& elt = body.children[k];
      if (!elt.IsSet() || elt.SetSrc().op != RtlOp::kAsmOperands ||
          !SameSharedAsmOperands(elt.SetSrc(), first_asm)) {
        return -1;
      }
    }
    return static_cast<int>(first_parts->input_count + n_sets);
  }
  if (body.op == RtlOp::kParallel && !body.children.empty() &&
      body.children[0].op == RtlOp::kAsmOperands) {
    for (size_t i = body.children.size() - 1; i > 0; --i) {
      if (body.children[i].op != RtlOp::kClobber) {
        return -1;
      }
    }
    const std::optional<AsmOperandsParts> parts = ExtractAsmOperandsParts(body.children[0]);
    return parts.has_value() ? static_cast<int>(parts->input_count) : -1;
  }
  return -1;
}

// Mirrors `recog.c:108-128, 1215-1345` (`check_asm_operands` + `decode_asm_operands`).
bool CheckAsmOperands(const RtlExpr& body, const CombineTargetConfig& cfg) {
  const int noperands = AsmNOperands(body);
  if (noperands < 0) {
    return false;
  }
  if (noperands == 0) {
    return true;
  }
  auto check_inputs = [&](const RtlExpr& asm_op) {
    const std::optional<AsmOperandsParts> parts = ExtractAsmOperandsParts(asm_op);
    if (!parts.has_value()) {
      return false;
    }
    for (size_t i = 0; i < parts->input_count; ++i) {
      if (!IsGeneralOperand(asm_op.children[parts->input_start + i], RtlMachineMode::kVoid, cfg)) {
        return false;
      }
    }
    return true;
  };
  if (body.op == RtlOp::kAsmOperands) {
    return check_inputs(body);
  }
  if (body.IsSet() && body.SetSrc().op == RtlOp::kAsmOperands) {
    return IsGeneralOperand(body.SetDest(), RtlMachineMode::kVoid, cfg) &&
           check_inputs(body.SetSrc());
  }
  if (body.op == RtlOp::kParallel && !body.children.empty() && body.children[0].IsSet()) {
    for (const RtlExpr& elt : body.children) {
      if (elt.op == RtlOp::kClobber) {
        break;
      }
      if (!IsGeneralOperand(elt.SetDest(), RtlMachineMode::kVoid, cfg)) {
        return false;
      }
    }
    return check_inputs(body.children[0].SetSrc());
  }
  if (body.op == RtlOp::kParallel && !body.children.empty() &&
      body.children[0].op == RtlOp::kAsmOperands) {
    return check_inputs(body.children[0]);
  }
  return false;
}

bool StrictRtxEqualPImpl(const RtlExpr& a, const RtlExpr& b, bool check_flags) {
  if (a.op != b.op) {
    return false;
  }
  if (check_flags && a.flags != b.flags) {
    return false;
  }
  if (a.op == RtlOp::kScratch) {
    return false;
  }
  auto norm_mode = [](RtlMachineMode m) {
    return m == RtlMachineMode::kVoid ? RtlMachineMode::kNone : m;
  };
  if (a.op == RtlOp::kReg) {
    return a.RegNo() == b.RegNo() && norm_mode(a.mode) == norm_mode(b.mode) &&
           a.raw_mode == b.raw_mode && a.IsArgPointerReg() == b.IsArgPointerReg();
  }
  if (a.op == RtlOp::kConstInt) {
    return static_cast<HostWideInt>(a.int_val) == static_cast<HostWideInt>(b.int_val);
  }
  if (a.op == RtlOp::kConstDouble) {
    return norm_mode(a.mode) == norm_mode(b.mode) && a.raw_mode == b.raw_mode &&
           a.int_val == b.int_val && a.int_val_high == b.int_val_high;
  }
  if (a.op == RtlOp::kSymbolRef || a.op == RtlOp::kConstString || a.op == RtlOp::kAsmInput) {
    return norm_mode(a.mode) == norm_mode(b.mode) && a.raw_mode == b.raw_mode &&
           a.str_val == b.str_val;
  }
  if (a.op == RtlOp::kLabelRef) {
    if (norm_mode(a.mode) != norm_mode(b.mode) || a.raw_mode != b.raw_mode ||
        a.int_val != b.int_val || a.str_val != b.str_val ||
        a.children.size() != b.children.size()) {
      return false;
    }
    for (size_t i = 0; i < a.children.size(); ++i) {
      if (!StrictRtxEqualPImpl(a.children[i], b.children[i], check_flags)) {
        return false;
      }
    }
    return true;
  }
  if (a.op == RtlOp::kSubreg) {
    return norm_mode(a.mode) == norm_mode(b.mode) && a.raw_mode == b.raw_mode &&
           a.int_val == b.int_val && a.children.size() == b.children.size() &&
           (a.children.empty() || StrictRtxEqualPImpl(a.children[0], b.children[0], check_flags));
  }
  if (a.op == RtlOp::kUnspec || a.op == RtlOp::kUnspecVolatile) {
    if (norm_mode(a.mode) != norm_mode(b.mode) || a.raw_mode != b.raw_mode ||
        a.int_val != b.int_val || a.children.size() != b.children.size()) {
      return false;
    }
    for (size_t i = 0; i < a.children.size(); ++i) {
      if (!StrictRtxEqualPImpl(a.children[i], b.children[i], check_flags)) {
        return false;
      }
    }
    return true;
  }
  if (norm_mode(a.mode) != norm_mode(b.mode) || a.raw_mode != b.raw_mode ||
      (a.op == RtlOp::kUnknown && a.raw_op != b.raw_op) || a.children.size() != b.children.size()) {
    return false;
  }
  if ((a.op == RtlOp::kAsmOperands || a.op == RtlOp::kUnknown || !a.generic_items.empty() ||
       !b.generic_items.empty()) &&
      a.generic_items != b.generic_items) {
    return false;
  }
  for (size_t i = 0; i < a.children.size(); ++i) {
    if (!StrictRtxEqualPImpl(a.children[i], b.children[i], check_flags)) {
      return false;
    }
  }
  return true;
}

}  // namespace

bool StrictRtxEqualP(const RtlExpr& a, const RtlExpr& b) {
  return StrictRtxEqualPImpl(a, b, /*check_flags=*/false);
}

std::optional<AsmOperandsParts> ExtractAsmOperandsParts(const RtlExpr& asm_op) {
  if (asm_op.op != RtlOp::kAsmOperands || asm_op.generic_items.empty()) {
    return std::nullopt;
  }
  const RtlExpr::GenericItem& tmpl = asm_op.generic_items[0];
  if (tmpl.kind != RtlExpr::GenericItem::Kind::kQuotedString &&
      tmpl.kind != RtlExpr::GenericItem::Kind::kParenQuotedString) {
    return std::nullopt;
  }
  AsmOperandsParts parts;
  parts.template_str = tmpl.text;
  int found_slices = 0;
  for (const RtlExpr::GenericItem& item : asm_op.generic_items) {
    if (item.kind != RtlExpr::GenericItem::Kind::kBracketedChildSlice) {
      continue;
    }
    if (item.child_index + item.child_count > asm_op.children.size()) {
      return std::nullopt;
    }
    if (found_slices == 0) {
      parts.input_start = item.child_index;
      parts.input_count = item.child_count;
      ++found_slices;
    } else if (found_slices == 1) {
      parts.constraint_start = item.child_index;
      parts.constraint_count = item.child_count;
      ++found_slices;
      break;
    }
  }
  if (found_slices < 2 || parts.input_count != parts.constraint_count) {
    return std::nullopt;
  }
  return parts;
}

bool SameSharedAsmOperands(const RtlExpr& a, const RtlExpr& b) {
  const std::optional<AsmOperandsParts> pa = ExtractAsmOperandsParts(a);
  const std::optional<AsmOperandsParts> pb = ExtractAsmOperandsParts(b);
  if (!pa.has_value() || !pb.has_value()) {
    return false;
  }
  if (pa->template_str != pb->template_str || pa->input_count != pb->input_count ||
      pa->constraint_count != pb->constraint_count) {
    return false;
  }
  // Match `gcc_context.cc:2671` (`FormatRtx` equality on `ASM_OPERANDS_INPUT_VEC`
  // and `ASM_OPERANDS_INPUT_CONSTRAINT_VEC`), including RTL header flags (`/v`,
  // `/u`, `/s`, `/i`, `/f`).
  for (size_t i = 0; i < pa->input_count; ++i) {
    if (!StrictRtxEqualPImpl(a.children[pa->input_start + i], b.children[pb->input_start + i],
                             /*check_flags=*/true)) {
      return false;
    }
  }
  auto norm_mode = [](RtlMachineMode m) {
    return m == RtlMachineMode::kVoid ? RtlMachineMode::kNone : m;
  };
  for (size_t i = 0; i < pa->constraint_count; ++i) {
    const RtlExpr& ca = a.children[pa->constraint_start + i];
    const RtlExpr& cb = b.children[pb->constraint_start + i];
    if (ca.op != cb.op || ca.flags != cb.flags || norm_mode(ca.mode) != norm_mode(cb.mode) ||
        ca.raw_mode != cb.raw_mode || ca.str_val != cb.str_val ||
        ca.generic_items != cb.generic_items) {
      return false;
    }
    if (ca.op != RtlOp::kAsmInput && !StrictRtxEqualPImpl(ca, cb, /*check_flags=*/true)) {
      return false;
    }
  }
  return true;
}

CombineTargetConfig CombineTargetConfig::FromProfile(const CompilationProfile& profile) {
  const ParsedCompilerFlags flags = ParseProfileFlags(profile);
  CombineTargetConfig cfg;
  cfg.mips_cfg = ExtractMipsTargetConfig(flags);
  cfg.optimize_level = flags.opt_level;
  cfg.flag_expensive_optimizations = flags.flag_expensive_optimizations;
  cfg.flag_force_mem = (cfg.optimize_level >= 2);

  int cc1_isa = 0;
  bool has_single_float = false;
  bool has_m4650 = false;
  for (const std::string& tok : flags.raw_tokens) {
    if (tok == "-mips1" || tok == "-mips2" || tok == "-mips3" || tok == "-mips4") {
      cc1_isa = tok[5] - '0';
    } else if (tok == "-msingle-float" || tok == "-mdouble-float") {
      has_single_float = (tok == "-msingle-float");
    } else if (tok == "-m4650" || tok == "-mno-4650") {
      has_m4650 = (tok == "-m4650");
    }
  }
  cfg.mips_isa = (cc1_isa != 0) ? cc1_isa : 1;
  if (cc1_isa >= 3) {
    cfg.target_64bit = true;
    if (!has_single_float && !has_m4650) {
      cfg.target_float64 = true;
    }
  }

  struct BoolSwitch {
    std::string_view flag;
    bool CombineTargetConfig::*member;
    bool value;
  };
  static constexpr BoolSwitch kSwitches[] = {
      {"-mgp64", &CombineTargetConfig::target_64bit, true},
      {"-mgp32", &CombineTargetConfig::target_64bit, false},
      {"-mfp64", &CombineTargetConfig::target_float64, true},
      {"-mfp32", &CombineTargetConfig::target_float64, false},
      {"-msoft-float", &CombineTargetConfig::target_hard_float, false},
      {"-mhard-float", &CombineTargetConfig::target_hard_float, true},
      {"-msingle-float", &CombineTargetConfig::target_double_float, false},
      {"-mdouble-float", &CombineTargetConfig::target_double_float, true},
      {"-mmad", &CombineTargetConfig::target_mad, true},
      {"-mno-mad", &CombineTargetConfig::target_mad, false},
      {"-mlong64", &CombineTargetConfig::target_long64, true},
      {"-mint64", &CombineTargetConfig::target_long64, true},
      {"-mabicalls", &CombineTargetConfig::target_abicalls, true},
      {"-mno-abicalls", &CombineTargetConfig::target_abicalls, false},
      {"-mlong-calls", &CombineTargetConfig::target_long_calls, true},
      {"-mno-long-calls", &CombineTargetConfig::target_long_calls, false},
      {"-membedded-pic", &CombineTargetConfig::target_embedded_pic, true},
      {"-mno-embedded-pic", &CombineTargetConfig::target_embedded_pic, false},
      {"-meb", &CombineTargetConfig::target_big_endian, true},
      {"-mel", &CombineTargetConfig::target_big_endian, false},
      {"-fpic", &CombineTargetConfig::flag_pic, true},
      {"-fPIC", &CombineTargetConfig::flag_pic, true},
      {"-fno-pic", &CombineTargetConfig::flag_pic, false},
      {"-fno-PIC", &CombineTargetConfig::flag_pic, false},
      {"-fforce-mem", &CombineTargetConfig::flag_force_mem, true},
      {"-fno-force-mem", &CombineTargetConfig::flag_force_mem, false},
      {"-mdebuga", &CombineTargetConfig::target_debug_a, true},
      {"-mdebugc", &CombineTargetConfig::target_debug_c, true},
      {"-mdebugd", &CombineTargetConfig::target_debug_d, true},
      {"-mdebugg", &CombineTargetConfig::target_debug_g, true},
      {"-mdebugh", &CombineTargetConfig::target_debug_h, true},
  };
  std::string cpu_str = has_m4650 ? "r4650" : "";
  for (const std::string& tok : flags.raw_tokens) {
    if (tok == "-m4650") {
      cfg.target_mad = true;
      cfg.target_double_float = false;
    } else if (absl::StartsWith(tok, "-mcpu=")) {
      cpu_str = std::string(absl::StripPrefix(tok, "-mcpu="));
    } else {
      for (const BoolSwitch& sw : kSwitches) {
        if (tok == sw.flag) {
          cfg.*(sw.member) = sw.value;
          break;
        }
      }
    }
  }
  cfg.flag_pic = cfg.flag_pic || cfg.target_abicalls || cfg.target_embedded_pic;
  if (cpu_str.empty() || cpu_str == "default" || cpu_str == "DEFAULT") {
    cfg.is_r4000 = (cfg.mips_isa == 3);
  } else {
    std::string p = cpu_str;
    if (!p.empty() && (p[0] == 'r' || p[0] == 'R')) {
      p.erase(0, 1);
    }
    cfg.is_r4000 = (p == "4000" || p == "4k" || p == "4K" || p == "4400");
    cfg.is_r4650 = (p == "4650");
  }
  cfg.mips_cfg.gp_64bit = cfg.target_64bit;
  cfg.mips_cfg.float_64bit = cfg.target_float64;
  cfg.mips_cfg.soft_float = !cfg.target_hard_float;
  cfg.mips_cfg.single_float = !cfg.target_double_float;
  return cfg;
}

int ModeBitSize(RtlMachineMode mode) {
  switch (mode) {
    case RtlMachineMode::kQi:
      return 8;
    case RtlMachineMode::kHi:
      return 16;
    case RtlMachineMode::kSi:
    case RtlMachineMode::kSf:
      return 32;
    case RtlMachineMode::kDi:
    case RtlMachineMode::kDf:
      return 64;
    case RtlMachineMode::kTi:
    case RtlMachineMode::kTf:
      return 128;
    default:
      return 0;
  }
}

int ModeByteSizeForCombine(RtlMachineMode mode) {
  return ModeBitSize(mode) / 8;
}

UHostWideInt ModeMask32(RtlMachineMode mode) {
  const int bits = ModeBitSize(mode);
  return (bits <= 0 || bits >= kHostBitsPerWideInt) ? ~UHostWideInt{0}
                                                    : ((UHostWideInt{1} << bits) - 1U);
}

bool IsIntModeForCombine(RtlMachineMode mode) {
  return mode == RtlMachineMode::kQi || mode == RtlMachineMode::kHi ||
         mode == RtlMachineMode::kSi || mode == RtlMachineMode::kDi || mode == RtlMachineMode::kTi;
}

bool IsFloatModeForCombine(RtlMachineMode mode) {
  return mode == RtlMachineMode::kSf || mode == RtlMachineMode::kDf || mode == RtlMachineMode::kTf;
}

bool IsCcFpMode(const RtlExpr& expr) {
  return expr.mode == RtlMachineMode::kUnknown && expr.raw_mode == "CC_FP";
}

bool IsCcRevFpMode(const RtlExpr& expr) {
  return expr.mode == RtlMachineMode::kUnknown && expr.raw_mode == "CC_REV_FP";
}

bool IsSmallInt(int64_t val) {
  const UHostWideInt uv = static_cast<UHostWideInt>(static_cast<HostWideInt>(val));
  return static_cast<UHostWideInt>(uv + 0x8000U) < 0x10000U;
}

bool IsSmallIntUnsigned(int64_t val) {
  return static_cast<UHostWideInt>(static_cast<HostWideInt>(val)) < 0x10000U;
}

bool IsLargeInt(int64_t val) {
  const UHostWideInt uv = static_cast<UHostWideInt>(static_cast<HostWideInt>(val));
  return (uv & ~UHostWideInt{0x0000ffffU}) != 0 &&
         static_cast<UHostWideInt>(uv + 32768U) > 32767U && (uv & UHostWideInt{0x0000ffffU}) != 0;
}

bool IsConstantAddressP(const RtlExpr& expr, const CombineTargetConfig& cfg) {
  if (expr.op == RtlOp::kLabelRef || expr.op == RtlOp::kSymbolRef || expr.op == RtlOp::kConstInt ||
      expr.op == RtlOp::kHigh) {
    return true;
  }
  if (expr.op == RtlOp::kConst) {
    return !(cfg.flag_pic && PicAddressNeedsScratch(expr));
  }
  return false;
}

bool IsLegitimateAddress(RtlMachineMode mem_mode, const RtlExpr& addr,
                         const CombineTargetConfig& cfg) {
  if (IsGpRegOrPseudoNonStrict(addr) || IsConstantAddressP(addr, cfg)) {
    return true;
  }
  if (addr.op == RtlOp::kPlus && addr.children.size() == 2) {
    const RtlExpr* x0 = &addr.children[0];
    const RtlExpr* x1 = &addr.children[1];
    if (x0->op != RtlOp::kReg && x1->op == RtlOp::kReg) {
      x0 = &addr.children[1];
      x1 = &addr.children[0];
    }
    if (IsGpRegOrPseudoNonStrict(*x0)) {
      if (x1->op == RtlOp::kConstInt) {
        const int64_t off = static_cast<HostWideInt>(x1->int_val);
        const int size = ModeByteSizeForCombine(mem_mode);
        // Verbatim `config/mips/mips.h:2319-2320` (`GET_MODE_SIZE(BLKmode) == 0`).
        if (off >= -32768 && off + size - 1 <= 32767) return true;
      }
      if (!cfg.target_debug_a && IsConstantAddressP(*x1, cfg) &&
          (!cfg.target_embedded_pic || x1->op != RtlOp::kConst || x1->children.empty() ||
           x1->children[0].op != RtlOp::kMinus)) {
        return true;
      }
    }
  }
  return false;
}

bool IsConstantP(const RtlExpr& expr) {
  return expr.op == RtlOp::kConstInt || expr.op == RtlOp::kConstDouble ||
         expr.op == RtlOp::kSymbolRef || expr.op == RtlOp::kLabelRef || expr.op == RtlOp::kConst ||
         expr.op == RtlOp::kHigh;
}

bool IsConstZero(const RtlExpr& expr, RtlMachineMode mode) {
  if (expr.op == RtlOp::kConstInt) {
    return expr.int_val == 0;
  }
  return expr.op == RtlOp::kConstDouble && expr.int_val == 0 && expr.int_val_high == 0 &&
         (mode == RtlMachineMode::kVoid || expr.mode == RtlMachineMode::kVoid ||
          expr.mode == RtlMachineMode::kNone || expr.mode == mode);
}

// Mirrors `config/mips/mips.c:1672-1682` (`pic_address_needs_scratch`).
bool PicAddressNeedsScratch(const RtlExpr& x) {
  return x.op == RtlOp::kConst && !x.children.empty() && x.children[0].op == RtlOp::kPlus &&
         x.children[0].children.size() == 2 && x.children[0].children[0].op == RtlOp::kSymbolRef &&
         x.children[0].children[1].op == RtlOp::kConstInt &&
         !IsSmallInt(x.children[0].children[1].int_val);
}

// Mirrors `config/mips/mips.c:470-514` (`mips_const_double_ok`, `ABI_64BIT == 0`).
bool MipsConstDoubleOk(const RtlExpr& op, RtlMachineMode mode) {
  if (op.op != RtlOp::kConstDouble) {
    return false;
  }
  if (mode == RtlMachineMode::kVoid || mode == RtlMachineMode::kNone) {
    return true;
  }
  if (mode != RtlMachineMode::kSf && mode != RtlMachineMode::kDf) {
    return false;
  }
  const uint32_t lo = static_cast<uint32_t>(static_cast<HostWideInt>(op.int_val));
  const uint32_t hi = static_cast<uint32_t>(static_cast<HostWideInt>(op.int_val_high));
  if (lo == 0 && hi == 0) {
    return true;
  }
  const uint64_t bits = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
  double d = 0.0;
  std::memcpy(&d, &bits, sizeof(d));
  if (std::isnan(d)) {
    return false;
  }
  if (d < 0.0) {
    d = -d;
  }
  if (mode == RtlMachineMode::kDf) {
    return d < 1.0e300 && 1.0e-300 < d;
  }
  return d < 1.0e38 && 1.0e-38 < d;
}

// Mirrors `recog.c:755-819` (`general_operand`, honoring `cfg.volatile_ok`,
// `reload_completed = 0`).
bool IsGeneralOperand(const RtlExpr& op, RtlMachineMode mode, const CombineTargetConfig& cfg) {
  const bool mode_void = (mode == RtlMachineMode::kVoid || mode == RtlMachineMode::kNone);
  const bool op_void = (op.mode == RtlMachineMode::kVoid || op.mode == RtlMachineMode::kNone);
  // `recog.c:762-765`: reject any `VOIDmode` constant (`CONST_INT`, `VOIDmode`
  // `CONST_DOUBLE`, `LABEL_REF`, `VOIDmode` `CONST`, etc.) when caller requires
  // a non-integer mode (e.g. `SFmode`/`DFmode`).
  if (op_void && !mode_void && !IsIntModeForCombine(mode)) {
    return false;
  }
  if (IsConstantP(op)) {
    if (!mode_void && !op_void && op.mode != mode) {
      return false;
    }
    if (cfg.flag_pic && PicAddressNeedsScratch(op)) {
      return false;
    }
    if (op.op == RtlOp::kConstDouble && !MipsConstDoubleOk(op, op.mode)) {
      return false;
    }
    return true;
  }
  if (!mode_void && op.mode != mode) {
    return false;
  }
  const RtlExpr* cur = &op;
  if (cur->op == RtlOp::kSubreg) {
    if (cur->children.empty()) {
      return false;
    }
    const RtlExpr& inner = cur->children[0];
    // `recog.c:785-787` (`INSN_SCHEDULING`): reject paradoxical `SUBREG(MEM)`.
    if (inner.op == RtlOp::kMem && ModeByteSizeForCombine(!mode_void ? mode : cur->mode) >
                                       ModeByteSizeForCombine(inner.mode)) {
      return false;
    }
    cur = &inner;
  }
  if (cur->op == RtlOp::kReg) {
    return cur->RegNo() >= kFirstPseudoRegister ||
           RegNoRegClass(cur->RegNo()) != MipsRegClass::kNoRegs;
  }
  // `recog.c:807`: `if (! volatile_ok && MEM_VOLATILE_P (op)) return 0;`
  // (`volatile_ok = 0` in `combine.c:491`, `1` in `function.c:2468`).
  if (cur->op == RtlOp::kMem) {
    return (cfg.volatile_ok || !cur->flags.volatil) && !cur->children.empty() &&
           IsLegitimateAddress(cur->mode, cur->children[0], cfg);
  }
  return false;
}

bool IsRegisterOperand(const RtlExpr& op, RtlMachineMode mode, const CombineTargetConfig& cfg) {
  const bool mode_void = (mode == RtlMachineMode::kVoid || mode == RtlMachineMode::kNone);
  if (!mode_void && op.mode != mode) {
    return false;
  }
  const RtlExpr* cur = &op;
  if (cur->op == RtlOp::kSubreg) {
    if (cur->children.empty()) {
      return false;
    }
    if (cur->children[0].op == RtlOp::kMem) {
      return IsGeneralOperand(op, mode, cfg);
    }
    cur = &cur->children[0];
  }
  return cur->op == RtlOp::kReg && (cur->RegNo() >= kFirstPseudoRegister ||
                                    RegNoRegClass(cur->RegNo()) != MipsRegClass::kNoRegs);
}

bool IsRegOr0Operand(const RtlExpr& op, RtlMachineMode mode, const CombineTargetConfig& cfg) {
  if (op.op == RtlOp::kConstInt || op.op == RtlOp::kConstDouble) {
    return IsConstZero(op, mode);
  }
  return (op.op == RtlOp::kReg || op.op == RtlOp::kSubreg) && IsRegisterOperand(op, mode, cfg);
}

bool IsArithOperand(const RtlExpr& op, RtlMachineMode mode, const CombineTargetConfig& cfg) {
  return (op.op == RtlOp::kConstInt && IsSmallInt(op.int_val)) || IsRegisterOperand(op, mode, cfg);
}

RecognizedInsn RecogMipsInsnForCombine(const RtlExpr& pat, const CombineTargetConfig& cfg) {
  RecognizedInsn out;
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& elem : pat.children) {
      const RtlExpr* target = nullptr;
      if (MatchClobber(elem, &target) && target->op == RtlOp::kConstInt && target->int_val == 0) {
        return out;
      }
    }
  }
  out.insn_code = RecogPatternOnce(pat, cfg, &out.added_clobbers);
  if (out.insn_code >= 0 || pat.op != RtlOp::kParallel) return out;
  std::vector<RtlExpr> stripped;
  for (const RtlExpr& elem : pat.children) {
    if (elem.op == RtlOp::kAsmOperands ||
        (elem.IsSet() && elem.SetSrc().op == RtlOp::kAsmOperands)) {
      return out;
    }
    if (elem.op != RtlOp::kClobber) stripped.push_back(elem);
  }
  if (!stripped.empty() && stripped.size() < pat.children.size()) {
    const RtlExpr retry =
        stripped.size() == 1 ? stripped[0] : RtlExpr::MakeParallel(std::move(stripped));
    out.insn_code = RecogPatternOnce(retry, cfg, &out.added_clobbers);
    if (out.insn_code >= 0) {
      out.stripped_clobbers = true;
    }
  }
  return out;
}

bool ValidateMipsInsnForChange(RtlExpr* pat, const CombineTargetConfig& cfg) {
  if (pat == nullptr) {
    return false;
  }
  std::vector<RtlExpr> added_clobbers;
  auto is_accepted_directly = [&](const RtlExpr& expr) {
    added_clobbers.clear();
    if (RecogPatternOnce(expr, cfg, &added_clobbers) >= 0 && added_clobbers.empty()) {
      return true;
    }
    if (AsmNOperands(expr) >= 0 && CheckAsmOperands(expr, cfg)) {
      return true;
    }
    return expr.op == RtlOp::kUse || expr.op == RtlOp::kClobber;
  };
  if (is_accepted_directly(*pat)) {
    return true;
  }
  // Mirrors `recog.c:251-279`: strip trailing `CLOBBER` elements from non-asm
  // `PARALLEL` patterns one by one, committing the stripped pattern only if
  // re-validation succeeds.
  if (pat->op != RtlOp::kParallel || pat->children.size() < 2 ||
      pat->children.back().op != RtlOp::kClobber || AsmNOperands(*pat) >= 0) {
    return false;
  }
  RtlExpr cand = *pat;
  while (cand.op == RtlOp::kParallel && cand.children.size() >= 2 &&
         cand.children.back().op == RtlOp::kClobber && AsmNOperands(cand) < 0) {
    if (cand.children.size() == 2) {
      RtlExpr single = std::move(cand.children[0]);
      cand = std::move(single);
    } else {
      cand.children.pop_back();
    }
    if (is_accepted_directly(cand)) {
      *pat = std::move(cand);
      return true;
    }
  }
  return false;
}

std::optional<std::vector<RtlExpr>> SplitInsnsForCombine(const RtlExpr& pat,
                                                         const CombineTargetConfig& cfg) {
  if (cfg.target_debug_d || !pat.IsSet()) return std::nullopt;
  const RtlExpr& dst = pat.SetDest();
  const RtlExpr& src = pat.SetSrc();
  // `config/mips/mips.md:3208-3221`: `!TARGET_DEBUG_D_MODE` `large_int` `movsi`.
  if (dst.mode == RtlMachineMode::kSi && IsRegisterOperand(dst, RtlMachineMode::kSi, cfg) &&
      src.op == RtlOp::kConstInt && IsLargeInt(src.int_val)) {
    const UHostWideInt uv = static_cast<UHostWideInt>(static_cast<HostWideInt>(src.int_val));
    return std::vector<RtlExpr>{
        RtlExpr::MakeSet(dst, RtlExpr::MakeConstInt(static_cast<HostWideInt>(uv & 0xffff0000U))),
        RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(
                                  RtlOp::kIor, RtlMachineMode::kSi, dst,
                                  RtlExpr::MakeConstInt(static_cast<HostWideInt>(uv & 0xffffU)))),
    };
  }
  // 12 pre-reload SCC `define_split`s (`mips.md:4912-5564`, `TARGET_DEBUG_C_MODE &&
  // !TARGET_DEBUG_D_MODE`).
  const RtlMachineMode m = dst.mode;
  if (!cfg.target_debug_c || src.children.size() != 2 ||
      (m != RtlMachineMode::kSi && (m != RtlMachineMode::kDi || !cfg.target_64bit)) ||
      !IsRegisterOperand(dst, m, cfg) || src.mode != m ||
      !IsRegisterOperand(src.children[0], m, cfg)) {
    return std::nullopt;
  }
  const RtlExpr& op1 = src.children[0];
  const RtlExpr& op2 = src.children[1];
  if ((src.op == RtlOp::kEq || src.op == RtlOp::kNe) && IsUnsArithOperand(op2, m, cfg) &&
      (op2.op != RtlOp::kConstInt || op2.int_val != 0)) {
    return std::vector<RtlExpr>{
        RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(RtlOp::kXor, m, op1, op2)),
        RtlExpr::MakeSet(
            dst, RtlExpr::MakeBinary(src.op == RtlOp::kEq ? RtlOp::kLtu : RtlOp::kGtu, m, dst,
                                     RtlExpr::MakeConstInt(src.op == RtlOp::kEq ? 1 : 0))),
    };
  }
  if ((src.op == RtlOp::kGe || src.op == RtlOp::kGeu) && IsArithOperand(op2, m, cfg)) {
    return std::vector<RtlExpr>{
        RtlExpr::MakeSet(
            dst, RtlExpr::MakeBinary(src.op == RtlOp::kGe ? RtlOp::kLt : RtlOp::kLtu, m, op1, op2)),
        RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(RtlOp::kXor, m, dst, RtlExpr::MakeConstInt(1))),
    };
  }
  if ((src.op == RtlOp::kLe || src.op == RtlOp::kLeu) && IsRegisterOperand(op2, m, cfg)) {
    return std::vector<RtlExpr>{
        RtlExpr::MakeSet(
            dst, RtlExpr::MakeBinary(src.op == RtlOp::kLe ? RtlOp::kLt : RtlOp::kLtu, m, op2, op1)),
        RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(RtlOp::kXor, m, dst, RtlExpr::MakeConstInt(1))),
    };
  }
  return std::nullopt;
}

}  // namespace rom_nom_nom::lifter::combine_model
