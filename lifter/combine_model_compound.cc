#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "core/rtl_expr.h"
#include "lifter/combine_model.h"
#include "lifter/mips_reg_alloc_common.h"

namespace rom_nom_nom::lifter::combine_model {
namespace {

inline constexpr int kStackPointerRegnum = 29;

// Verbatim `cse.c:3161-3165`, `4229-4233`, `4734-4737`: clear bits outside
// `width` unless they and the mode's sign bit are all 1.
HostWideInt NormalizeConstForMode(UHostWideInt val, int width) {
  if (width > 0 && width < kHostBitsPerWideInt) {
    const UHostWideInt upper_and_sign = (~UHostWideInt{0}) << (width - 1);
    if ((val & upper_and_sign) != upper_and_sign) {
      val &= (UHostWideInt{1} << width) - 1U;
    }
  }
  return static_cast<HostWideInt>(val);
}

bool IsCcModeVal(RtlMachineMode mode) {
  return mode == RtlMachineMode::kCc;
}

// Verbatim GCC 2.7.2 RTX pointer-sharing (`emit-rtl.c:516, 3131, 3261`,
// `cse.c:3919, 3930`): `op0 == op1` holds unconditionally for pseudo regs
// (`regno_reg_rtx[]`), fixed pointer hard regs (`$sp`/`$fp`/`$argp`), and
// `CONST_INT` nodes. Non-shared compound RTX nodes (e.g., `NOT`, `PLUS`,
// `MEM`) have `op0 != op1` unless shared by `subst(..., unique_copy=0)`
// (`combine.c:2897`).
bool IsCanonicallySharedRtx(const RtlExpr& e) {
  if (e.op == RtlOp::kConstInt || e.IsPseudoReg()) {
    return true;
  }
  if (e.op == RtlOp::kReg) {
    const int r = e.RegNo();
    return r == kStackPointerRegnum || r == kFramePointerRegnum || r == kArgPointerRegnum;
  }
  return false;
}

bool IsCcModeExpr(const RtlExpr& expr) {
  return expr.mode == RtlMachineMode::kCc || IsCcFpMode(expr) || IsCcRevFpMode(expr);
}

// Mirrors `cse.c:593-610` (`NONZERO_BASE_PLUS_P`, excluding bare `arg_pointer_rtx`
// per `cse.c:4609`).
bool IsNonzeroBasePlusP(const RtlExpr& x) {
  if (x.op == RtlOp::kReg) {
    const int r = x.RegNo();
    return r == kFramePointerRegnum || r == kStackPointerRegnum;
  }
  if (x.op == RtlOp::kPlus && x.children.size() == 2 && x.children[0].op == RtlOp::kReg &&
      x.children[1].op == RtlOp::kConstInt) {
    const int r = x.children[0].RegNo();
    return r == kFramePointerRegnum || r == kStackPointerRegnum || r == kArgPointerRegnum;
  }
  return false;
}

RtlExpr MakeClobberZero(RtlMachineMode mode) {
  RtlExpr clob = RtlExpr::MakeClobber(RtlExpr::MakeConstInt(0));
  clob.mode = (mode == RtlMachineMode::kVoid) ? RtlMachineMode::kNone : mode;
  return clob;
}

bool IsConstIntVal(const RtlExpr& expr, int64_t val) {
  return expr.op == RtlOp::kConstInt &&
         static_cast<HostWideInt>(expr.int_val) == static_cast<HostWideInt>(val);
}

// Mirrors `emit-rtl.c:3339-3372` (`CONST1_RTX(mode)`): `const1_rtx` for
// non-float modes and exact IEEE `+1.0` `CONST_DOUBLE` for `SFmode`/`DFmode`.
bool IsConstOneRtx(const RtlExpr& expr, RtlMachineMode mode) {
  if (IsFloatModeForCombine(mode)) {
    const uint32_t lo = static_cast<uint32_t>(static_cast<HostWideInt>(expr.int_val));
    const uint32_t hi = static_cast<uint32_t>(static_cast<HostWideInt>(expr.int_val_high));
    return expr.op == RtlOp::kConstDouble && expr.mode == mode && lo == 0u && hi == 0x3ff00000u;
  }
  return IsConstIntVal(expr, 1);
}

bool IsConstantP(const RtlExpr& expr) {
  return expr.op == RtlOp::kConstInt || expr.op == RtlOp::kConstDouble ||
         expr.op == RtlOp::kSymbolRef || expr.op == RtlOp::kLabelRef || expr.op == RtlOp::kConst ||
         expr.op == RtlOp::kHigh;
}

bool IsCompareOp(const RtlExpr& expr) {
  return expr.op == RtlOp::kUnknown && expr.raw_op == "compare";
}

char RtxClassOf(RtlOp op) {
  switch (op) {
    case RtlOp::kConstInt:
    case RtlOp::kConstDouble:
    case RtlOp::kConstString:
    case RtlOp::kConst:
    case RtlOp::kPc:
    case RtlOp::kReg:
    case RtlOp::kScratch:
    case RtlOp::kMem:
    case RtlOp::kLabelRef:
    case RtlOp::kSymbolRef:
    case RtlOp::kCc0:
    case RtlOp::kHigh:
    case RtlOp::kLoSum:
      return 'o';
    case RtlOp::kPlus:
    case RtlOp::kMult:
    case RtlOp::kAnd:
    case RtlOp::kIor:
    case RtlOp::kXor:
    case RtlOp::kSmin:
    case RtlOp::kSmax:
    case RtlOp::kUmin:
    case RtlOp::kUmax:
      return 'c';
    case RtlOp::kMinus:
    case RtlOp::kDiv:
    case RtlOp::kUdiv:
    case RtlOp::kMod:
    case RtlOp::kUmod:
    case RtlOp::kAshift:
    case RtlOp::kAshiftrt:
    case RtlOp::kLshiftrt:
    case RtlOp::kRotate:
    case RtlOp::kRotatert:
      return '2';
    case RtlOp::kEq:
    case RtlOp::kNe:
    case RtlOp::kGt:
    case RtlOp::kGtu:
    case RtlOp::kLt:
    case RtlOp::kLtu:
    case RtlOp::kGe:
    case RtlOp::kGeu:
    case RtlOp::kLe:
    case RtlOp::kLeu:
      return '<';
    case RtlOp::kNeg:
    case RtlOp::kNot:
    case RtlOp::kAbs:
    case RtlOp::kSqrt:
    case RtlOp::kFfs:
    case RtlOp::kSignExtend:
    case RtlOp::kZeroExtend:
    case RtlOp::kTruncate:
    case RtlOp::kFloatExtend:
    case RtlOp::kFloatTruncate:
    case RtlOp::kFloat:
    case RtlOp::kFix:
    case RtlOp::kUnsignedFloat:
    case RtlOp::kUnsignedFix:
      return '1';
    case RtlOp::kZeroExtract:
    case RtlOp::kSignExtract:
      return 'b';
    case RtlOp::kIfThenElse:
      return '3';
    default:
      return 'x';
  }
}

int FloorLog2U32(UHostWideInt x) {
  if (x == 0) {
    return -1;
  }
  int log = 0;
  while ((x >>= 1U) != 0) {
    ++log;
  }
  return log;
}

int ExactLog2U32(UHostWideInt x) {
  if (x == 0 || (x & (x - 1U)) != 0) {
    return -1;
  }
  return FloorLog2U32(x);
}

HostWideInt TruncIntForMode(int64_t val, RtlMachineMode mode) {
  const int bits = ModeBitSize(mode);
  const UHostWideInt uv = static_cast<UHostWideInt>(static_cast<HostWideInt>(val));
  if (bits <= 0 || bits >= kHostBitsPerWideInt) {
    return static_cast<HostWideInt>(uv);
  }
  const UHostWideInt mask = (UHostWideInt{1} << bits) - 1U;
  const UHostWideInt masked = uv & mask;
  if ((masked & (UHostWideInt{1} << (bits - 1))) != 0) {
    return static_cast<HostWideInt>(masked | ~mask);
  }
  return static_cast<HostWideInt>(masked);
}

RtlMachineMode ModeForSizeInt(int bits) {
  switch (bits) {
    case 8:
      return RtlMachineMode::kQi;
    case 16:
      return RtlMachineMode::kHi;
    case 32:
      return RtlMachineMode::kSi;
    case 64:
      return RtlMachineMode::kDi;
    case 128:
      return RtlMachineMode::kTi;
    default:
      return RtlMachineMode::kBlk;
  }
}

int RegWordCount(RtlMachineMode mode, const CombineTargetConfig& cfg) {
  const int unit = cfg.UnitsPerWord();
  return (ModeByteSizeForCombine(mode) + unit - 1) / unit;
}

bool IsSubregLowpartP(const RtlExpr& subreg, const CombineTargetConfig& cfg) {
  if (subreg.op != RtlOp::kSubreg || subreg.children.empty()) {
    return false;
  }
  const int inner_bytes = ModeByteSizeForCombine(subreg.children[0].mode);
  const int outer_bytes = ModeByteSizeForCombine(subreg.mode);
  const int unit = cfg.UnitsPerWord();
  if (!cfg.target_big_endian || outer_bytes >= inner_bytes || inner_bytes <= unit) {
    return subreg.int_val == 0;
  }
  const int expected_word = (inner_bytes - std::max(outer_bytes, unit)) / unit;
  return subreg.int_val == expected_word;
}

bool HasMipsOptabForMode(RtlOp op, RtlMachineMode mode, const CombineTargetConfig& cfg) {
  if (!IsIntModeForCombine(mode)) {
    return false;
  }
  if (mode == RtlMachineMode::kSi) {
    switch (op) {
      case RtlOp::kPlus:
      case RtlOp::kMinus:
      case RtlOp::kMult:
      case RtlOp::kDiv:
      case RtlOp::kUdiv:
      case RtlOp::kMod:
      case RtlOp::kUmod:
      case RtlOp::kAnd:
      case RtlOp::kIor:
      case RtlOp::kXor:
      case RtlOp::kNeg:
      case RtlOp::kNot:
      case RtlOp::kAbs:
      case RtlOp::kFfs:
      case RtlOp::kAshift:
      case RtlOp::kAshiftrt:
      case RtlOp::kLshiftrt:
        return true;
      default:
        return false;
    }
  }
  if (mode == RtlMachineMode::kDi) {
    switch (op) {
      case RtlOp::kPlus:
      case RtlOp::kMinus:
      case RtlOp::kAnd:
      case RtlOp::kIor:
      case RtlOp::kXor:
      case RtlOp::kNeg:
      case RtlOp::kNot:
      case RtlOp::kAshift:
      case RtlOp::kAshiftrt:
      case RtlOp::kLshiftrt:
        return cfg.target_64bit || !cfg.target_debug_g;
      case RtlOp::kMult:
      case RtlOp::kDiv:
      case RtlOp::kUdiv:
      case RtlOp::kMod:
      case RtlOp::kUmod:
      case RtlOp::kAbs:
      case RtlOp::kFfs:
        return cfg.target_64bit;
      default:
        return false;
    }
  }
  return false;
}

// Mirrors `emit-rtl.c:575-678` (`gen_lowpart_common`) for `EXTEND`, `SUBREG`,
// `REG`, and integer `CONST_INT`/`CONST_DOUBLE`.
std::optional<RtlExpr> GenLowpartCommon(RtlMachineMode mode, const RtlExpr& x,
                                        const CombineTargetConfig& cfg) {
  const bool x_void = x.mode == RtlMachineMode::kVoid || x.mode == RtlMachineMode::kNone;
  const int unit = cfg.UnitsPerWord();
  if (!x_void && RegWordCount(mode, cfg) > RegWordCount(x.mode, cfg)) {
    return std::nullopt;
  }
  int word = 0;
  const int x_bytes = ModeByteSizeForCombine(x.mode);
  const int m_bytes = ModeByteSizeForCombine(mode);
  if (cfg.target_big_endian && x_bytes > unit) {
    word = (x_bytes - std::max(m_bytes, unit)) / unit;
  }
  if ((x.op == RtlOp::kZeroExtend || x.op == RtlOp::kSignExtend) && IsIntModeForCombine(mode) &&
      !x.children.empty()) {
    const RtlExpr& inner = x.children[0];
    if (inner.mode == mode) {
      return inner;
    }
    if (m_bytes < ModeByteSizeForCombine(inner.mode)) {
      return GenLowpartCommon(mode, inner, cfg);
    }
    if (m_bytes < x_bytes) {
      return RtlExpr::MakeUnary(x.op, mode, inner);
    }
  } else if (x.op == RtlOp::kSubreg && !x.children.empty() &&
             (m_bytes <= unit || m_bytes == x_bytes)) {
    if (x.children[0].mode == mode && x.int_val == 0) {
      return x.children[0];
    }
    return RtlExpr::MakeSubreg(mode, x.children[0], static_cast<int>(x.int_val));
  } else if (x.op == RtlOp::kReg) {
    const int regno = x.RegNo();
    if (regno < kFirstPseudoRegister) {
      const bool target_ok = HardRegnoModeOk(regno + word, {mode, ""}, cfg.mips_cfg);
      const bool src_ok = HardRegnoModeOk(regno, {x.mode, x.raw_mode}, cfg.mips_cfg);
      if (!target_ok && src_ok) {
        return std::nullopt;
      }
      if (regno != kFramePointerRegnum && regno != kArgPointerRegnum &&
          regno != kStackPointerRegnum) {
        return RtlExpr::MakeReg(mode, regno + word);
      }
    }
    return RtlExpr::MakeSubreg(mode, x, word);
  } else if (IsIntModeForCombine(mode) && x_void &&
             (x.op == RtlOp::kConstInt || x.op == RtlOp::kConstDouble)) {
    const int width = ModeBitSize(mode);
    if (width >= 2 * kHostBitsPerWideInt) {
      return x;
    }
    if (width > kHostBitsPerWideInt) {
      return std::nullopt;
    }
    const HostWideInt raw = static_cast<HostWideInt>(x.int_val);
    if (width == kHostBitsPerWideInt) {
      return x.op == RtlOp::kConstInt ? x : RtlExpr::MakeConstInt(raw);
    }
    // Verbatim `emit-rtl.c:670-677`: preserve negative values whose high bits
    // are all 1, otherwise mask to unsigned `[0, (1 << width) - 1]`.
    const UHostWideInt hi_mask = ~((UHostWideInt{1} << (width - 1)) - 1U);
    UHostWideInt uv = static_cast<UHostWideInt>(raw);
    if ((uv & hi_mask) != hi_mask) {
      uv &= (UHostWideInt{1} << width) - 1U;
    }
    return RtlExpr::MakeConstInt(static_cast<HostWideInt>(uv));
  }
  return std::nullopt;
}

// Mirrors `combine.c:5340-5379` (`extract_left_shift`).
std::optional<RtlExpr> ExtractLeftShift(const RtlExpr& x, int count, const CombineValueState& state,
                                        const CombineTargetConfig& cfg) {
  switch (x.op) {
    case RtlOp::kAshift:
      if (x.children.size() == 2 && x.children[1].op == RtlOp::kConstInt &&
          x.children[1].int_val >= count) {
        return SimplifyShiftConst(nullptr, RtlOp::kAshift, x.mode, x.children[0],
                                  static_cast<int>(x.children[1].int_val) - count, state, cfg);
      }
      return std::nullopt;
    case RtlOp::kNeg:
    case RtlOp::kNot:
      if (!x.children.empty()) {
        if (std::optional<RtlExpr> tem = ExtractLeftShift(x.children[0], count, state, cfg);
            tem.has_value()) {
          return GenUnaryCombine(x.op, x.mode, x.mode, *tem);
        }
      }
      return std::nullopt;
    case RtlOp::kPlus:
    case RtlOp::kIor:
    case RtlOp::kXor:
    case RtlOp::kAnd:
      if (x.children.size() == 2 && x.children[1].op == RtlOp::kConstInt && count >= 0 &&
          count < kHostBitsPerWideInt) {
        const HostWideInt c = static_cast<HostWideInt>(x.children[1].int_val);
        const UHostWideInt low_mask = (UHostWideInt{1} << count) - 1U;
        if ((static_cast<UHostWideInt>(c) & low_mask) == 0) {
          if (std::optional<RtlExpr> tem = ExtractLeftShift(x.children[0], count, state, cfg);
              tem.has_value()) {
            return GenBinaryCombine(x.op, x.mode, *tem, RtlExpr::MakeConstInt(c >> count));
          }
        }
      }
      return std::nullopt;
    default:
      return std::nullopt;
  }
}

// Mirrors `combine.c:7516-7633` (`merge_outer_ops`).
bool MergeOuterOps(RtlOp* pop0, HostWideInt* pconst0, RtlOp op1, HostWideInt const1,
                   RtlMachineMode mode, bool* pcomp_p) {
  RtlOp op0 = *pop0;
  const UHostWideInt mm = ModeMask32(mode);
  UHostWideInt c0 = static_cast<UHostWideInt>(*pconst0) & mm;
  UHostWideInt c1 = static_cast<UHostWideInt>(const1) & mm;
  if (op0 == RtlOp::kAnd) {
    c1 &= c0;
  }
  if (op1 == RtlOp::kNil || op0 == RtlOp::kSet) {
    return true;
  }
  if (op0 == RtlOp::kNil) {
    op0 = op1;
    c0 = c1;
  } else if (op0 == op1) {
    switch (op0) {
      case RtlOp::kAnd:
        c0 &= c1;
        break;
      case RtlOp::kIor:
        c0 |= c1;
        break;
      case RtlOp::kXor:
        c0 ^= c1;
        break;
      case RtlOp::kPlus:
        c0 += c1;
        break;
      case RtlOp::kNeg:
        op0 = RtlOp::kNil;
        break;
      default:
        return false;
    }
  } else if (op0 == RtlOp::kPlus || op1 == RtlOp::kPlus || op0 == RtlOp::kNeg ||
             op1 == RtlOp::kNeg) {
    return false;
  } else if (c0 != c1) {
    return false;
  } else {
    switch (op0) {
      case RtlOp::kIor:
        if (op1 == RtlOp::kAnd) {
          op0 = RtlOp::kSet;
        }
        break;
      case RtlOp::kXor:
        if (op1 == RtlOp::kAnd) {
          op0 = RtlOp::kAnd;
          *pcomp_p = true;
        } else {
          // Verbatim `combine.c:7593, 7630`: GCC 2.7.2 stores `*pconst0 = ~const0`
          // and then overwrites `*pconst0 = const0` at line 7630 without inverting
          // the local `const0`.
          op0 = RtlOp::kAnd;
        }
        break;
      case RtlOp::kAnd:
        if (op1 == RtlOp::kIor) {
          op0 = RtlOp::kSet;
        } else {
          *pcomp_p = true;
        }
        break;
      default:
        return false;
    }
  }
  c0 &= mm;
  if (c0 == 0 && (op0 == RtlOp::kIor || op0 == RtlOp::kXor || op0 == RtlOp::kPlus)) {
    op0 = RtlOp::kNil;
  } else if (c0 == 0 && op0 == RtlOp::kAnd) {
    op0 = RtlOp::kSet;
  } else if (c0 == mm && op0 == RtlOp::kAnd) {
    op0 = RtlOp::kNil;
  }
  *pop0 = op0;
  *pconst0 = static_cast<HostWideInt>(c0);
  return true;
}

// Verbatim `cse.c:4258-4422` (`simplify_plus_minus`).
std::optional<RtlExpr> SimplifyPlusMinus(RtlOp code, RtlMachineMode mode, const RtlExpr& op0,
                                         const RtlExpr& op1) {
  if (!IsIntModeForCombine(mode)) {
    return std::nullopt;
  }
  std::array<std::optional<RtlExpr>, 8> ops;
  std::array<bool, 8> negs{};
  int n_ops = 2;
  int input_ops = 2;
  int input_consts = 0;
  int n_consts = 0;
  ops[0] = op0;
  ops[1] = op1;
  negs[0] = false;
  negs[1] = (code == RtlOp::kMinus);

  auto neg_const_int = [](int64_t val) {
    return RtlExpr::MakeConstInt(static_cast<HostWideInt>(
        UHostWideInt{0} - static_cast<UHostWideInt>(static_cast<HostWideInt>(val))));
  };

  // `cse.c:4278-4327`: flatten PLUS/MINUS/NEG/CONST/NOT/CONST_INT up to 7 slots.
  bool changed = true;
  while (changed) {
    changed = false;
    for (int i = 0; i < n_ops; ++i) {
      if (!ops[i].has_value()) {
        continue;
      }
      switch (ops[i]->op) {
        case RtlOp::kPlus:
        case RtlOp::kMinus:
          if (ops[i]->children.size() != 2) {
            break;
          }
          if (n_ops == 7) {
            return std::nullopt;
          }
          ops[n_ops] = ops[i]->children[1];
          negs[n_ops] = (ops[i]->op == RtlOp::kMinus) ? !negs[i] : negs[i];
          ++n_ops;
          AssignDetached(&*ops[i], std::move(ops[i]->children[0]));
          ++input_ops;
          changed = true;
          break;
        case RtlOp::kNeg:
          if (ops[i]->children.size() == 1) {
            AssignDetached(&*ops[i], std::move(ops[i]->children[0]));
            negs[i] = !negs[i];
            changed = true;
          }
          break;
        case RtlOp::kConst:
          if (ops[i]->children.size() == 1) {
            AssignDetached(&*ops[i], std::move(ops[i]->children[0]));
            ++input_consts;
            changed = true;
          }
          break;
        case RtlOp::kNot:
          // `~a -> (-a - 1)` (`cse.c:4310-4320`).
          if (ops[i]->children.size() == 1 && n_ops != 7) {
            ops[n_ops] = RtlExpr::MakeConstInt(-1);
            negs[n_ops] = negs[i];
            ++n_ops;
            AssignDetached(&*ops[i], std::move(ops[i]->children[0]));
            negs[i] = !negs[i];
            changed = true;
          }
          break;
        case RtlOp::kConstInt:
          if (negs[i]) {
            ops[i] = neg_const_int(ops[i]->int_val);
            negs[i] = false;
            changed = true;
          }
          break;
        default:
          break;
      }
    }
  }

  if (n_ops <= 2) {
    return std::nullopt;
  }

  // `cse.c:4336-4369`: pairwise simplify constants first, then all pairs.
  bool first = true;
  changed = true;
  while (changed) {
    changed = first;
    for (int i = 0; i < n_ops - 1; ++i) {
      for (int j = i + 1; j < n_ops; ++j) {
        if (ops[i].has_value() && ops[j].has_value() &&
            (!first || (IsConstantP(*ops[i]) && IsConstantP(*ops[j])))) {
          const RtlExpr* lhs = &*ops[i];
          const RtlExpr* rhs = &*ops[j];
          RtlOp ncode = RtlOp::kPlus;
          if (negs[i] && !negs[j]) {
            lhs = &*ops[j];
            rhs = &*ops[i];
            ncode = RtlOp::kMinus;
          } else if (!negs[i] && negs[j]) {
            ncode = RtlOp::kMinus;
          }
          if (std::optional<RtlExpr> tem = SimplifyBinaryOperation(ncode, mode, *lhs, *rhs);
              tem.has_value()) {
            ops[i] = std::move(*tem);
            ops[j].reset();
            negs[i] = negs[i] && negs[j];
            if (ops[i]->op == RtlOp::kNeg && ops[i]->children.size() == 1) {
              AssignDetached(&*ops[i], std::move(ops[i]->children[0]));
              negs[i] = !negs[i];
            }
            if (ops[i]->op == RtlOp::kConstInt && negs[i]) {
              ops[i] = neg_const_int(ops[i]->int_val);
              negs[i] = false;
            }
            changed = true;
          }
        }
      }
    }
    first = false;
  }

  // `cse.c:4377-4389`: pack surviving operands and accept iff strictly simpler.
  int packed = 0;
  for (int j = 0; j < n_ops; ++j) {
    if (ops[j].has_value()) {
      if (ops[j]->op == RtlOp::kConst) {
        ++n_consts;
      }
      if (packed != j) {
        ops[packed] = std::move(ops[j]);
        negs[packed] = negs[j];
      }
      ++packed;
    }
  }
  if (packed + n_consts > input_ops ||
      (packed + n_consts == input_ops && n_consts <= input_consts)) {
    return std::nullopt;
  }
  n_ops = packed;

  // `cse.c:4392-4397`: move any `CONST_INT` last.
  for (int i = 0; i < n_ops - 1; ++i) {
    if (ops[i]->op == RtlOp::kConstInt) {
      std::swap(ops[i], ops[n_ops - 1]);
      std::swap(negs[i], negs[n_ops - 1]);
    }
  }

  // `cse.c:4401-4421`: put a non-negated term first, or negate the positive sum.
  int first_pos = 0;
  while (first_pos < n_ops && negs[first_pos]) {
    ++first_pos;
  }
  bool negate = false;
  if (first_pos == n_ops) {
    for (int i = 0; i < n_ops; ++i) {
      negs[i] = false;
    }
    negate = true;
  } else if (first_pos != 0) {
    std::swap(ops[0], ops[first_pos]);
    std::swap(negs[0], negs[first_pos]);
  }
  RtlExpr result = *ops[0];
  for (int i = 1; i < n_ops; ++i) {
    result = GenBinaryCombine(negs[i] ? RtlOp::kMinus : RtlOp::kPlus, mode, result, *ops[i]);
  }
  return negate ? RtlExpr::MakeUnary(RtlOp::kNeg, mode, std::move(result)) : result;
}

bool IsSimpleOperandOrSubreg(const RtlExpr& e) {
  return RtxClassOf(e.op) == 'o' ||
         (e.op == RtlOp::kSubreg && !e.children.empty() && RtxClassOf(e.children[0].op) == 'o');
}

bool IsRegisterOperandSimple(const RtlExpr& e) {
  if (e.op == RtlOp::kReg) {
    return true;
  }
  return e.op == RtlOp::kSubreg && !e.children.empty() && e.children[0].op == RtlOp::kReg;
}

void ReplaceExactExprRec(RtlExpr* root, const RtlExpr& from, const RtlExpr& to) {
  if (RtxEqualP(*root, from)) {
    *root = to;
    return;
  }
  for (RtlExpr& ch : root->children) {
    ReplaceExactExprRec(&ch, from, to);
  }
}

// Verbatim `cse.c:3655-3701` (`PLUS`) and `cse.c:3765-3812` (`MINUS`):
// combine matching linear terms (`X*C +/- X`, `(ashift X k) +/- X`, etc.)
// without introducing a new `MULT`.
std::optional<RtlExpr> TryCombineLinearTerms(RtlOp op, RtlMachineMode mode, const RtlExpr& op0,
                                             const RtlExpr& op1) {
  if (IsFloatModeForCombine(mode)) {
    return std::nullopt;
  }
  auto peel = [](const RtlExpr& e, bool* had_mult) -> std::pair<HostWideInt, const RtlExpr*> {
    if (e.op == RtlOp::kNeg && !e.children.empty()) {
      return {-1, &e.children[0]};
    }
    if (e.op == RtlOp::kMult && e.children.size() == 2 && e.children[1].op == RtlOp::kConstInt) {
      *had_mult = true;
      return {static_cast<HostWideInt>(e.children[1].int_val), &e.children[0]};
    }
    if (e.op == RtlOp::kAshift && e.children.size() == 2 && e.children[1].op == RtlOp::kConstInt &&
        e.children[1].int_val >= 0 && e.children[1].int_val < kHostBitsPerWideInt) {
      return {static_cast<HostWideInt>(UHostWideInt{1} << e.children[1].int_val), &e.children[0]};
    }
    return {1, &e};
  };
  bool had_mult = false;
  const auto [c0, lhs] = peel(op0, &had_mult);
  const auto [c1, rhs] = peel(op1, &had_mult);
  if (!RtxEqualP(*lhs, *rhs) || IsSideEffectsP(*lhs)) {
    return std::nullopt;
  }
  const UHostWideInt combined =
      (op == RtlOp::kPlus) ? (static_cast<UHostWideInt>(c0) + static_cast<UHostWideInt>(c1))
                           : (static_cast<UHostWideInt>(c0) - static_cast<UHostWideInt>(c1));
  const RtlExpr tem = GenBinaryCombine(RtlOp::kMult, mode, *lhs,
                                       RtlExpr::MakeConstInt(static_cast<HostWideInt>(combined)));
  if (tem.op == RtlOp::kMult && !had_mult) {
    return std::nullopt;
  }
  return tem;
}

}  // namespace

bool RtxEqualP(const RtlExpr& a, const RtlExpr& b) {
  if (a.op != b.op) {
    return false;
  }
  if (a.op == RtlOp::kScratch) {
    return false;
  }
  if (a.op == RtlOp::kReg) {
    return a.RegNo() == b.RegNo() && a.mode == b.mode && a.raw_mode == b.raw_mode;
  }
  if (a.op == RtlOp::kConstInt) {
    return static_cast<HostWideInt>(a.int_val) == static_cast<HostWideInt>(b.int_val);
  }
  if (a.op == RtlOp::kConstDouble) {
    return a.mode == b.mode && a.int_val == b.int_val && a.int_val_high == b.int_val_high;
  }
  if (a.op == RtlOp::kSymbolRef) {
    return a.mode == b.mode && a.str_val == b.str_val;
  }
  if (a.op == RtlOp::kLabelRef) {
    return a.int_val == b.int_val && a.str_val == b.str_val;
  }
  if (a.op == RtlOp::kSubreg) {
    return a.mode == b.mode && a.int_val == b.int_val && a.children.size() == b.children.size() &&
           (a.children.empty() || RtxEqualP(a.children[0], b.children[0]));
  }
  if (a.op == RtlOp::kUnspec || a.op == RtlOp::kUnspecVolatile) {
    if (a.mode != b.mode || a.int_val != b.int_val || a.children.size() != b.children.size()) {
      return false;
    }
    for (size_t i = 0; i < a.children.size(); ++i) {
      if (!RtxEqualP(a.children[i], b.children[i])) {
        return false;
      }
    }
    return true;
  }
  auto norm_mode = [](RtlMachineMode m) {
    return m == RtlMachineMode::kVoid ? RtlMachineMode::kNone : m;
  };
  if (norm_mode(a.mode) != norm_mode(b.mode) || a.raw_mode != b.raw_mode ||
      a.children.size() != b.children.size()) {
    return false;
  }
  for (size_t i = 0; i < a.children.size(); ++i) {
    if (!RtxEqualP(a.children[i], b.children[i])) {
      return false;
    }
  }
  return true;
}

bool ModesTieableP(RtlMachineMode m1, RtlMachineMode m2) {
  return IsFloatModeForCombine(m1) == IsFloatModeForCombine(m2);
}

bool TrulyNoopTruncation(int outprec, int inprec, const CombineTargetConfig& cfg) {
  return cfg.target_64bit ? (inprec <= 32 || outprec > 32) : true;
}

RtlOp SwapCondition(RtlOp op) {
  switch (op) {
    case RtlOp::kEq:
    case RtlOp::kNe:
      return op;
    case RtlOp::kGt:
      return RtlOp::kLt;
    case RtlOp::kGe:
      return RtlOp::kLe;
    case RtlOp::kLt:
      return RtlOp::kGt;
    case RtlOp::kLe:
      return RtlOp::kGe;
    case RtlOp::kGtu:
      return RtlOp::kLtu;
    case RtlOp::kGeu:
      return RtlOp::kLeu;
    case RtlOp::kLtu:
      return RtlOp::kGtu;
    case RtlOp::kLeu:
      return RtlOp::kGeu;
    default:
      return op;
  }
}

RtlOp ReverseCondition(RtlOp op) {
  switch (op) {
    case RtlOp::kEq:
      return RtlOp::kNe;
    case RtlOp::kNe:
      return RtlOp::kEq;
    case RtlOp::kGt:
      return RtlOp::kLe;
    case RtlOp::kGe:
      return RtlOp::kLt;
    case RtlOp::kLt:
      return RtlOp::kGe;
    case RtlOp::kLe:
      return RtlOp::kGt;
    case RtlOp::kGtu:
      return RtlOp::kLeu;
    case RtlOp::kGeu:
      return RtlOp::kLtu;
    case RtlOp::kLtu:
      return RtlOp::kGeu;
    case RtlOp::kLeu:
      return RtlOp::kGtu;
    default:
      return op;
  }
}

RtlOp UnsignedCondition(RtlOp op) {
  switch (op) {
    case RtlOp::kGt:
      return RtlOp::kGtu;
    case RtlOp::kGe:
      return RtlOp::kGeu;
    case RtlOp::kLt:
      return RtlOp::kLtu;
    case RtlOp::kLe:
      return RtlOp::kLeu;
    default:
      return op;
  }
}

bool ReversibleComparisonP(const RtlExpr& expr) {
  if (expr.op == RtlOp::kEq || expr.op == RtlOp::kNe) {
    return true;
  }
  if (expr.children.empty()) {
    return false;
  }
  return IsIntModeForCombine(expr.children[0].mode);
}

RtlExpr PlusConstant(const RtlExpr& x, int64_t delta) {
  const HostWideInt d = static_cast<HostWideInt>(delta);
  if (d == 0) {
    return x;
  }
  if (x.op == RtlOp::kConstInt) {
    return RtlExpr::MakeConstInt(
        static_cast<HostWideInt>(static_cast<UHostWideInt>(static_cast<HostWideInt>(x.int_val)) +
                                 static_cast<UHostWideInt>(d)));
  }
  if (x.op == RtlOp::kConst && !x.children.empty()) {
    RtlExpr inner = PlusConstant(x.children[0], d);
    return RtlExpr::MakeUnary(RtlOp::kConst, x.mode, std::move(inner));
  }
  if (x.op == RtlOp::kPlus && x.children.size() == 2 && x.children[1].op == RtlOp::kConstInt) {
    const HostWideInt sum = static_cast<HostWideInt>(
        static_cast<UHostWideInt>(static_cast<HostWideInt>(x.children[1].int_val)) +
        static_cast<UHostWideInt>(d));
    if (sum == 0) {
      return x.children[0];
    }
    return RtlExpr::MakeBinary(RtlOp::kPlus, x.mode, x.children[0], RtlExpr::MakeConstInt(sum));
  }
  const RtlMachineMode m = (x.mode != RtlMachineMode::kNone && x.mode != RtlMachineMode::kVoid)
                               ? x.mode
                               : RtlMachineMode::kSi;
  if (x.op == RtlOp::kSymbolRef || x.op == RtlOp::kLabelRef) {
    return RtlExpr::MakeUnary(RtlOp::kConst, m,
                              RtlExpr::MakeBinary(RtlOp::kPlus, m, x, RtlExpr::MakeConstInt(d)));
  }
  return RtlExpr::MakeBinary(RtlOp::kPlus, m, x, RtlExpr::MakeConstInt(d));
}

std::optional<RtlExpr> SimplifyUnaryOperation(RtlOp op, RtlMachineMode mode, const RtlExpr& op0,
                                              RtlMachineMode op0_mode) {
  const int width = ModeBitSize(mode);
  if (op0.op == RtlOp::kConstInt && IsIntModeForCombine(mode) && width > 0 &&
      width <= kHostBitsPerWideInt) {
    const UHostWideInt v = static_cast<UHostWideInt>(static_cast<HostWideInt>(op0.int_val));
    UHostWideInt res = 0;
    switch (op) {
      case RtlOp::kNot:
        res = ~v;
        break;
      case RtlOp::kNeg:
        res = UHostWideInt{0} - v;
        break;
      case RtlOp::kAbs: {
        const HostWideInt sv = static_cast<HostWideInt>(v);
        res = sv >= 0 ? v : (UHostWideInt{0} - v);
        break;
      }
      case RtlOp::kFfs: {
        // Verbatim `cse.c:3097-3102`.
        const UHostWideInt masked = v & ModeMask32(mode);
        const UHostWideInt low_bit = masked & (UHostWideInt{0} - masked);
        res = static_cast<UHostWideInt>(ExactLog2U32(low_bit) + 1);
        break;
      }
      case RtlOp::kTruncate:
        res = v;
        break;
      case RtlOp::kZeroExtend: {
        const RtlMachineMode im =
            (op0_mode == RtlMachineMode::kVoid || op0_mode == RtlMachineMode::kNone) ? mode
                                                                                     : op0_mode;
        const int im_bits = ModeBitSize(im);
        if (im_bits == kHostBitsPerWideInt) {
          if (width != im_bits) {
            return std::nullopt;
          }
          res = v;
        } else if (im_bits > 0 && im_bits < kHostBitsPerWideInt) {
          res = v & ModeMask32(im);
        } else {
          return std::nullopt;
        }
        break;
      }
      case RtlOp::kSignExtend: {
        const RtlMachineMode im =
            (op0_mode == RtlMachineMode::kVoid || op0_mode == RtlMachineMode::kNone) ? mode
                                                                                     : op0_mode;
        const int im_bits = ModeBitSize(im);
        if (im_bits == kHostBitsPerWideInt) {
          if (width != im_bits) {
            return std::nullopt;
          }
          res = v;
        } else if (im_bits > 0 && im_bits < kHostBitsPerWideInt) {
          res = v & ModeMask32(im);
          if ((res & (UHostWideInt{1} << (im_bits - 1))) != 0U) {
            res -= (UHostWideInt{1} << im_bits);
          }
        } else {
          return std::nullopt;
        }
        break;
      }
      default:
        return std::nullopt;
    }
    return RtlExpr::MakeConstInt(NormalizeConstForMode(res, width));
  }
  if (op == RtlOp::kNot && op0.op == RtlOp::kNot && !op0.children.empty()) {
    return op0.children[0];
  }
  if (op == RtlOp::kNeg && op0.op == RtlOp::kNeg && !op0.children.empty()) {
    return op0.children[0];
  }
  return std::nullopt;
}

std::optional<RtlExpr> SimplifyBinaryOperation(RtlOp op, RtlMachineMode mode, const RtlExpr& op0,
                                               const RtlExpr& op1) {
  const int width = ModeBitSize(mode);
  const UHostWideInt mm = ModeMask32(mode);
  // Constant folding for integer modes `<= 32` bits (`cse.c:4064-4247`).
  if (op0.op == RtlOp::kConstInt && op1.op == RtlOp::kConstInt && IsIntModeForCombine(mode) &&
      width > 0 && width <= kHostBitsPerWideInt) {
    UHostWideInt arg0 = static_cast<UHostWideInt>(static_cast<HostWideInt>(op0.int_val));
    UHostWideInt arg1 = static_cast<UHostWideInt>(static_cast<HostWideInt>(op1.int_val));
    HostWideInt arg0s = static_cast<HostWideInt>(arg0);
    HostWideInt arg1s = static_cast<HostWideInt>(arg1);
    if (width < kHostBitsPerWideInt) {
      arg0 &= mm;
      arg1 &= mm;
      arg0s = TruncIntForMode(static_cast<HostWideInt>(arg0), mode);
      arg1s = TruncIntForMode(static_cast<HostWideInt>(arg1), mode);
    }
    UHostWideInt res = 0;
    switch (op) {
      case RtlOp::kPlus:
        res = static_cast<UHostWideInt>(arg0s) + static_cast<UHostWideInt>(arg1s);
        break;
      case RtlOp::kMinus:
        res = static_cast<UHostWideInt>(arg0s) - static_cast<UHostWideInt>(arg1s);
        break;
      case RtlOp::kMult:
        res = static_cast<UHostWideInt>(arg0s) * static_cast<UHostWideInt>(arg1s);
        break;
      case RtlOp::kAnd:
        res = arg0 & arg1;
        break;
      case RtlOp::kIor:
        res = arg0 | arg1;
        break;
      case RtlOp::kXor:
        res = arg0 ^ arg1;
        break;
      case RtlOp::kSmin:
        res = static_cast<UHostWideInt>(std::min(arg0s, arg1s));
        break;
      case RtlOp::kSmax:
        res = static_cast<UHostWideInt>(std::max(arg0s, arg1s));
        break;
      case RtlOp::kUmin:
        res = std::min(arg0, arg1);
        break;
      case RtlOp::kUmax:
        res = std::max(arg0, arg1);
        break;
      case RtlOp::kAshift: {
        if (static_cast<HostWideInt>(arg1) < 0) {
          return std::nullopt;
        }
        const int c = static_cast<int>(arg1 % static_cast<UHostWideInt>(width));
        res = arg0 << c;
        break;
      }
      case RtlOp::kLshiftrt: {
        if (static_cast<HostWideInt>(arg1) < 0) {
          return std::nullopt;
        }
        const int c = static_cast<int>(arg1 % static_cast<UHostWideInt>(width));
        res = arg0 >> c;
        break;
      }
      case RtlOp::kAshiftrt: {
        if (static_cast<HostWideInt>(arg1) < 0) {
          return std::nullopt;
        }
        const int c = static_cast<int>(arg1 % static_cast<UHostWideInt>(width));
        res = static_cast<UHostWideInt>(arg0s) >> c;
        if (arg0s < 0 && c > 0) {
          res |= (~UHostWideInt{0}) << (kHostBitsPerWideInt - c);
        }
        break;
      }
      case RtlOp::kRotate: {
        if (static_cast<HostWideInt>(arg1) < 0) {
          return std::nullopt;
        }
        const int c = static_cast<int>(arg1 % static_cast<UHostWideInt>(width));
        res = (c == 0) ? arg0 : ((arg0 << c) | (arg0 >> (width - c)));
        break;
      }
      case RtlOp::kRotatert: {
        if (static_cast<HostWideInt>(arg1) < 0) {
          return std::nullopt;
        }
        const int c = static_cast<int>(arg1 % static_cast<UHostWideInt>(width));
        res = (c == 0) ? arg0 : ((arg0 << (width - c)) | (arg0 >> c));
        break;
      }
      case RtlOp::kUdiv:
        if (arg1 == 0) {
          return std::nullopt;
        }
        res = arg0 / arg1;
        break;
      case RtlOp::kUmod:
        if (arg1 == 0) {
          return std::nullopt;
        }
        res = arg0 % arg1;
        break;
      case RtlOp::kDiv:
        if (arg1s == 0 || (arg0s == INT32_MIN && arg1s == -1)) {
          return std::nullopt;
        }
        res = static_cast<UHostWideInt>(arg0s / arg1s);
        break;
      case RtlOp::kMod:
        if (arg1s == 0 || (arg0s == INT32_MIN && arg1s == -1)) {
          return std::nullopt;
        }
        res = static_cast<UHostWideInt>(arg0s % arg1s);
        break;
      default:
        return std::nullopt;
    }
    return RtlExpr::MakeConstInt(NormalizeConstForMode(res, width));
  }

  // Non-constant algebraic identities (`cse.c:3618-4058`).
  switch (op) {
    case RtlOp::kPlus:
      if (IsFloatModeForCombine(mode)) {
        break;
      }
      if (IsConstIntVal(op1, 0)) {
        return op0;
      }
      if (op0.op == RtlOp::kNeg && !op0.children.empty()) {
        return GenBinaryCombine(RtlOp::kMinus, mode, op1, op0.children[0]);
      }
      if (op1.op == RtlOp::kNeg && !op1.children.empty()) {
        return GenBinaryCombine(RtlOp::kMinus, mode, op0, op1.children[0]);
      }
      if (IsConstantP(op0) && op0.mode != RtlMachineMode::kVoid &&
          op0.mode != RtlMachineMode::kNone && op1.op == RtlOp::kConstInt) {
        return PlusConstant(op0, op1.int_val);
      }
      if (IsConstantP(op1) && op1.mode != RtlMachineMode::kVoid &&
          op1.mode != RtlMachineMode::kNone && op0.op == RtlOp::kConstInt) {
        return PlusConstant(op1, op0.int_val);
      }
      if (std::optional<RtlExpr> lin = TryCombineLinearTerms(op, mode, op0, op1); lin.has_value()) {
        return lin;
      }
      if (IsIntModeForCombine(mode) && (op0.op == RtlOp::kPlus || op0.op == RtlOp::kMinus ||
                                        op1.op == RtlOp::kPlus || op1.op == RtlOp::kMinus)) {
        if (std::optional<RtlExpr> pm = SimplifyPlusMinus(op, mode, op0, op1); pm.has_value()) {
          return pm;
        }
      }
      break;
    case RtlOp::kMinus:
      if (IsFloatModeForCombine(mode)) {
        break;
      }
      if (RtxEqualP(op0, op1) && !IsSideEffectsP(op0)) {
        return RtlExpr::MakeConstInt(0);
      }
      if (IsConstIntVal(op0, 0)) {
        return RtlExpr::MakeUnary(RtlOp::kNeg, mode, op1);
      }
      if (IsConstIntVal(op0, -1)) {
        return RtlExpr::MakeUnary(RtlOp::kNot, mode, op1);
      }
      if (IsConstIntVal(op1, 0)) {
        return op0;
      }
      if (std::optional<RtlExpr> lin = TryCombineLinearTerms(op, mode, op0, op1); lin.has_value()) {
        return lin;
      }
      if (op1.op == RtlOp::kNeg && !op1.children.empty()) {
        return GenBinaryCombine(RtlOp::kPlus, mode, op0, op1.children[0]);
      }
      if (IsIntModeForCombine(mode) && (op0.op == RtlOp::kPlus || op0.op == RtlOp::kMinus ||
                                        op1.op == RtlOp::kPlus || op1.op == RtlOp::kMinus)) {
        if (std::optional<RtlExpr> pm = SimplifyPlusMinus(op, mode, op0, op1); pm.has_value()) {
          return pm;
        }
      }
      if (op1.op == RtlOp::kConstInt && op0.mode != RtlMachineMode::kVoid &&
          op0.mode != RtlMachineMode::kNone) {
        const HostWideInt neg_c = static_cast<HostWideInt>(
            UHostWideInt{0} - static_cast<UHostWideInt>(static_cast<HostWideInt>(op1.int_val)));
        return PlusConstant(op0, neg_c);
      }
      if (op1.op == RtlOp::kAnd && op1.children.size() == 2) {
        if (RtxEqualP(op0, op1.children[0])) {
          return GenBinaryCombine(RtlOp::kAnd, mode, op0,
                                  RtlExpr::MakeUnary(RtlOp::kNot, mode, op1.children[1]));
        }
        if (RtxEqualP(op0, op1.children[1])) {
          return GenBinaryCombine(RtlOp::kAnd, mode, op0,
                                  RtlExpr::MakeUnary(RtlOp::kNot, mode, op1.children[0]));
        }
      }
      break;
    case RtlOp::kMult:
      if (IsConstIntVal(op1, -1)) {
        return GenUnaryCombine(RtlOp::kNeg, mode, mode, op0);
      }
      if (!IsFloatModeForCombine(mode) && IsConstIntVal(op1, 0) && !IsSideEffectsP(op0)) {
        return op1;
      }
      // Verbatim `cse.c:3862-3863`: `x * CONST1_RTX(mode) -> x` (including IEEE float `1.0`).
      if (IsConstOneRtx(op1, mode)) {
        return op0;
      }
      if (op1.op == RtlOp::kConstInt) {
        const int log2 =
            ExactLog2U32(static_cast<UHostWideInt>(static_cast<HostWideInt>(op1.int_val)));
        if (log2 >= 0) {
          return RtlExpr::MakeBinary(RtlOp::kAshift, mode, op0, RtlExpr::MakeConstInt(log2));
        }
      }
      // Verbatim `cse.c:3872-3894`: float `x * 2.0 -> x + x` and `x * -1.0 -> -x`.
      if (op1.op == RtlOp::kConstDouble && IsFloatModeForCombine(op1.mode) && op0.mode == mode) {
        const uint32_t lo = static_cast<uint32_t>(static_cast<HostWideInt>(op1.int_val));
        const uint32_t hi = static_cast<uint32_t>(static_cast<HostWideInt>(op1.int_val_high));
        if (lo == 0u && hi == 0x40000000u) {
          return RtlExpr::MakeBinary(RtlOp::kPlus, mode, op0, op0);
        }
        if (lo == 0u && hi == 0xbff00000u) {
          return RtlExpr::MakeUnary(RtlOp::kNeg, mode, op0);
        }
      }
      break;
    case RtlOp::kIor:
      if (IsConstIntVal(op1, 0)) {
        return op0;
      }
      if (op1.op == RtlOp::kConstInt && width > 0 && width <= kHostBitsPerWideInt &&
          (static_cast<UHostWideInt>(static_cast<HostWideInt>(op1.int_val)) & mm) == mm) {
        return op1;
      }
      if (RtxEqualP(op0, op1) && !IsSideEffectsP(op0)) {
        return op0;
      }
      if (((op0.op == RtlOp::kNot && !op0.children.empty() && RtxEqualP(op0.children[0], op1)) ||
           (op1.op == RtlOp::kNot && !op1.children.empty() && RtxEqualP(op1.children[0], op0))) &&
          !IsSideEffectsP(op0) && !IsCcModeVal(mode)) {
        return RtlExpr::MakeConstInt(-1);
      }
      break;
    case RtlOp::kXor:
      if (IsConstIntVal(op1, 0)) {
        return op0;
      }
      if (op1.op == RtlOp::kConstInt && width > 0 && width <= kHostBitsPerWideInt &&
          (static_cast<UHostWideInt>(static_cast<HostWideInt>(op1.int_val)) & mm) == mm) {
        return RtlExpr::MakeUnary(RtlOp::kNot, mode, op0);
      }
      // Verbatim `cse.c:3919`: `op0 == op1` pointer equality (shared-`to`
      // compound nodes under `subst(..., unique_copy=0)` are folded in `Subst`).
      if (IsCanonicallySharedRtx(op0) && RtxEqualP(op0, op1) && !IsSideEffectsP(op0) &&
          !IsCcModeVal(mode)) {
        return RtlExpr::MakeConstInt(0);
      }
      break;
    case RtlOp::kAnd:
      if (IsConstIntVal(op1, 0) && !IsSideEffectsP(op0)) {
        return RtlExpr::MakeConstInt(0);
      }
      if (op1.op == RtlOp::kConstInt && width > 0 && width <= kHostBitsPerWideInt &&
          (static_cast<UHostWideInt>(static_cast<HostWideInt>(op1.int_val)) & mm) == mm) {
        return op0;
      }
      // Verbatim `cse.c:3930`: `op0 == op1` pointer equality (shared-`to`
      // compound nodes under `subst(..., unique_copy=0)` are folded in `Subst`).
      if (IsCanonicallySharedRtx(op0) && RtxEqualP(op0, op1) && !IsSideEffectsP(op0) &&
          !IsCcModeVal(mode)) {
        return op0;
      }
      if (((op0.op == RtlOp::kNot && !op0.children.empty() && RtxEqualP(op0.children[0], op1)) ||
           (op1.op == RtlOp::kNot && !op1.children.empty() && RtxEqualP(op1.children[0], op0))) &&
          !IsSideEffectsP(op0) && !IsCcModeVal(mode)) {
        return RtlExpr::MakeConstInt(0);
      }
      break;
    case RtlOp::kUdiv:
      if (op1.op == RtlOp::kConstInt) {
        const int log2 =
            ExactLog2U32(static_cast<UHostWideInt>(static_cast<HostWideInt>(op1.int_val)));
        if (log2 > 0) {
          return RtlExpr::MakeBinary(RtlOp::kLshiftrt, mode, op0, RtlExpr::MakeConstInt(log2));
        }
      }
      [[fallthrough]];
    case RtlOp::kDiv:
      if (IsConstOneRtx(op1, mode)) {
        return op0;
      }
      if (!IsFloatModeForCombine(mode) && IsConstIntVal(op0, 0) && !IsSideEffectsP(op1)) {
        return op0;
      }
      break;
    case RtlOp::kUmod:
      if (op1.op == RtlOp::kConstInt &&
          ExactLog2U32(static_cast<UHostWideInt>(static_cast<HostWideInt>(op1.int_val))) > 0) {
        return RtlExpr::MakeBinary(
            RtlOp::kAnd, mode, op0,
            RtlExpr::MakeConstInt(static_cast<HostWideInt>(
                static_cast<UHostWideInt>(static_cast<HostWideInt>(op1.int_val)) - 1U)));
      }
      [[fallthrough]];
    case RtlOp::kMod:
      if ((IsConstIntVal(op0, 0) || IsConstIntVal(op1, 1)) && !IsSideEffectsP(op0) &&
          !IsSideEffectsP(op1)) {
        return RtlExpr::MakeConstInt(0);
      }
      break;
    case RtlOp::kRotate:
    case RtlOp::kRotatert:
      if (op0.op == RtlOp::kConstInt && width > 0 && width <= kHostBitsPerWideInt &&
          static_cast<UHostWideInt>(static_cast<HostWideInt>(op0.int_val)) == mm &&
          !IsSideEffectsP(op1)) {
        return op0;
      }
      [[fallthrough]];
    case RtlOp::kAshift:
    case RtlOp::kAshiftrt:
    case RtlOp::kLshiftrt:
      if (IsConstIntVal(op1, 0)) {
        return op0;
      }
      if (IsConstIntVal(op0, 0) && !IsSideEffectsP(op1)) {
        return op0;
      }
      break;
    case RtlOp::kSmin:
      if (width > 0 && width <= kHostBitsPerWideInt && op1.op == RtlOp::kConstInt &&
          static_cast<UHostWideInt>(static_cast<HostWideInt>(op1.int_val)) ==
              (UHostWideInt{1} << (width - 1)) &&
          !IsSideEffectsP(op0)) {
        return op1;
      }
      if (RtxEqualP(op0, op1) && !IsSideEffectsP(op0)) {
        return op0;
      }
      break;
    case RtlOp::kSmax:
      if (width > 0 && width <= kHostBitsPerWideInt && op1.op == RtlOp::kConstInt &&
          static_cast<UHostWideInt>(static_cast<HostWideInt>(op1.int_val)) == (mm >> 1U) &&
          !IsSideEffectsP(op0)) {
        return op1;
      }
      if (RtxEqualP(op0, op1) && !IsSideEffectsP(op0)) {
        return op0;
      }
      break;
    case RtlOp::kUmin:
      if (IsConstIntVal(op1, 0) && !IsSideEffectsP(op0)) {
        return op1;
      }
      if (RtxEqualP(op0, op1) && !IsSideEffectsP(op0)) {
        return op0;
      }
      break;
    case RtlOp::kUmax:
      if (IsConstIntVal(op1, -1) && !IsSideEffectsP(op0)) {
        return op1;
      }
      if (RtxEqualP(op0, op1) && !IsSideEffectsP(op0)) {
        return op0;
      }
      break;
    default:
      break;
  }
  return std::nullopt;
}

std::optional<RtlExpr> SimplifyRelationalOperation(RtlOp op, RtlMachineMode mode,
                                                   const RtlExpr& op0_in, const RtlExpr& op1_in) {
  // Verbatim `cse.c:4482-4682`.
  RtlExpr op0 = op0_in;
  RtlExpr op1 = op1_in;
  if (IsCompareOp(op0) && op0.children.size() == 2 && IsConstIntVal(op1, 0)) {
    op1 = op0.children[1];
    AssignDetached(&op0, std::move(op0.children[0]));
  }
  if (IsCcModeExpr(op0)) {
    return std::nullopt;
  }
  if (IsIntModeForCombine(mode) && !IsConstIntVal(op1, 0) &&
      !((op0.op == RtlOp::kReg || op0.op == RtlOp::kConstInt) &&
        (op1.op == RtlOp::kReg || op1.op == RtlOp::kConstInt)) &&
      op != RtlOp::kGtu && op != RtlOp::kGeu && op != RtlOp::kLtu && op != RtlOp::kLeu) {
    if (std::optional<RtlExpr> tem = SimplifyBinaryOperation(RtlOp::kMinus, mode, op0, op1);
        tem.has_value()) {
      return SimplifyRelationalOperation(op, mode, *tem, RtlExpr::MakeConstInt(0));
    }
  }

  bool equal = false;
  bool op0lt = false;
  bool op0ltu = false;
  bool op1lt = false;
  bool op1ltu = false;
  const bool mode_int_or_void =
      IsIntModeForCombine(mode) || mode == RtlMachineMode::kVoid || mode == RtlMachineMode::kNone;
  const int width = ModeBitSize(mode);

  if (RtxEqualP(op0, op1) && !IsSideEffectsP(op0) && !IsFloatModeForCombine(op0.mode)) {
    equal = true;
  } else if (mode_int_or_void && (op0.op == RtlOp::kConstDouble || op0.op == RtlOp::kConstInt) &&
             (op1.op == RtlOp::kConstDouble || op1.op == RtlOp::kConstInt)) {
    HostWideInt l0s = 0;
    HostWideInt h0s = 0;
    HostWideInt l1s = 0;
    HostWideInt h1s = 0;
    UHostWideInt l0u = 0;
    UHostWideInt h0u = 0;
    UHostWideInt l1u = 0;
    UHostWideInt h1u = 0;
    if (op0.op == RtlOp::kConstDouble) {
      l0s = static_cast<HostWideInt>(op0.int_val);
      h0s = static_cast<HostWideInt>(op0.int_val_high);
      l0u = static_cast<UHostWideInt>(l0s);
      h0u = static_cast<UHostWideInt>(h0s);
    } else {
      l0s = static_cast<HostWideInt>(op0.int_val);
      l0u = static_cast<UHostWideInt>(l0s);
      h0u = 0;
      h0s = (l0s < 0) ? -1 : 0;
    }
    if (op1.op == RtlOp::kConstDouble) {
      l1s = static_cast<HostWideInt>(op1.int_val);
      h1s = static_cast<HostWideInt>(op1.int_val_high);
      l1u = static_cast<UHostWideInt>(l1s);
      h1u = static_cast<UHostWideInt>(h1s);
    } else {
      l1s = static_cast<HostWideInt>(op1.int_val);
      l1u = static_cast<UHostWideInt>(l1s);
      h1u = 0;
      h1s = (l1s < 0) ? -1 : 0;
    }
    if (width != 0 && width <= kHostBitsPerWideInt) {
      h0u = 0;
      h1u = 0;
      h0s = (l0s < 0) ? -1 : 0;
      h1s = (l1s < 0) ? -1 : 0;
    }
    if (width != 0 && width < kHostBitsPerWideInt) {
      const UHostWideInt mm = ModeMask32(mode);
      l0u &= mm;
      l1u &= mm;
      l0s = TruncIntForMode(l0s, mode);
      l1s = TruncIntForMode(l1s, mode);
    }
    equal = (h0u == h1u && l0u == l1u);
    op0lt = (h0s < h1s || (h0s == h1s && l0s < l1s));
    op1lt = (h1s < h0s || (h1s == h0s && l1s < l0s));
    op0ltu = (h0u < h1u || (h0u == h1u && l0u < l1u));
    op1ltu = (h1u < h0u || (h1u == h0u && l1u < l0u));
  } else {
    switch (op) {
      case RtlOp::kEq:
        if ((IsNonzeroBasePlusP(op0) && IsConstIntVal(op1, 0)) || op0.op == RtlOp::kLabelRef) {
          return RtlExpr::MakeConstInt(0);
        }
        break;
      case RtlOp::kNe:
        if ((IsNonzeroBasePlusP(op0) && IsConstIntVal(op1, 0)) || op0.op == RtlOp::kLabelRef) {
          return RtlExpr::MakeConstInt(1);
        }
        break;
      case RtlOp::kGeu:
        if (IsConstIntVal(op1, 0)) {
          return RtlExpr::MakeConstInt(1);
        }
        break;
      case RtlOp::kLtu:
        if (IsConstIntVal(op1, 0)) {
          return RtlExpr::MakeConstInt(0);
        }
        break;
      case RtlOp::kLeu:
        if (op1.op == RtlOp::kConstInt && IsIntModeForCombine(mode) && width > 0 &&
            width <= kHostBitsPerWideInt &&
            static_cast<UHostWideInt>(static_cast<HostWideInt>(op1.int_val)) == ModeMask32(mode)) {
          return RtlExpr::MakeConstInt(1);
        }
        break;
      case RtlOp::kGtu:
        if (op1.op == RtlOp::kConstInt && IsIntModeForCombine(mode) && width > 0 &&
            width <= kHostBitsPerWideInt &&
            static_cast<UHostWideInt>(static_cast<HostWideInt>(op1.int_val)) == ModeMask32(mode)) {
          return RtlExpr::MakeConstInt(0);
        }
        break;
      default:
        break;
    }
    return std::nullopt;
  }

  switch (op) {
    case RtlOp::kEq:
      return RtlExpr::MakeConstInt(equal ? 1 : 0);
    case RtlOp::kNe:
      return RtlExpr::MakeConstInt(!equal ? 1 : 0);
    case RtlOp::kLt:
      return RtlExpr::MakeConstInt(op0lt ? 1 : 0);
    case RtlOp::kGt:
      return RtlExpr::MakeConstInt(op1lt ? 1 : 0);
    case RtlOp::kLtu:
      return RtlExpr::MakeConstInt(op0ltu ? 1 : 0);
    case RtlOp::kGtu:
      return RtlExpr::MakeConstInt(op1ltu ? 1 : 0);
    case RtlOp::kLe:
      return RtlExpr::MakeConstInt((equal || op0lt) ? 1 : 0);
    case RtlOp::kGe:
      return RtlExpr::MakeConstInt((equal || op1lt) ? 1 : 0);
    case RtlOp::kLeu:
      return RtlExpr::MakeConstInt((equal || op0ltu) ? 1 : 0);
    case RtlOp::kGeu:
      return RtlExpr::MakeConstInt((equal || op1ltu) ? 1 : 0);
    default:
      return std::nullopt;
  }
}

std::optional<RtlExpr> SimplifyTernaryOperation(RtlOp op, RtlMachineMode mode,
                                                RtlMachineMode op0_mode, const RtlExpr& op0,
                                                const RtlExpr& op1, const RtlExpr& op2) {
  // Verbatim `cse.c:4690-4753` (`BITS_BIG_ENDIAN == 0` on MIPS).
  int width = ModeBitSize(mode);
  if (width == 0) {
    width = kHostBitsPerWideInt;
  }
  switch (op) {
    case RtlOp::kSignExtract:
    case RtlOp::kZeroExtract:
      if (op0.op == RtlOp::kConstInt && op1.op == RtlOp::kConstInt && op2.op == RtlOp::kConstInt &&
          op1.int_val > 0 && op2.int_val >= 0 &&
          op1.int_val + op2.int_val <= ModeBitSize(op0_mode) && width <= kHostBitsPerWideInt &&
          op1.int_val <= kHostBitsPerWideInt && op2.int_val < kHostBitsPerWideInt) {
        const int len = static_cast<int>(op1.int_val);
        const int pos = static_cast<int>(op2.int_val);
        const HostWideInt s0 = static_cast<HostWideInt>(op0.int_val);
        UHostWideInt val = static_cast<UHostWideInt>(s0) >> pos;
        if (s0 < 0 && pos > 0) {
          val |= (~UHostWideInt{0}) << (kHostBitsPerWideInt - pos);
        }
        if (len != kHostBitsPerWideInt) {
          const UHostWideInt field_mask = (UHostWideInt{1} << len) - 1U;
          val &= field_mask;
          if (op == RtlOp::kSignExtract && (val & (UHostWideInt{1} << (len - 1))) != 0U) {
            val |= ~field_mask;
          }
        }
        return RtlExpr::MakeConstInt(NormalizeConstForMode(val, width));
      }
      break;
    case RtlOp::kIfThenElse:
      if (op0.op == RtlOp::kConstInt) {
        return !IsConstIntVal(op0, 0) ? op1 : op2;
      }
      break;
    default:
      break;
  }
  return std::nullopt;
}

RtlExpr GenUnaryCombine(RtlOp op, RtlMachineMode mode, RtlMachineMode op0_mode,
                        const RtlExpr& op0) {
  if (std::optional<RtlExpr> folded = SimplifyUnaryOperation(op, mode, op0, op0_mode);
      folded.has_value()) {
    return *folded;
  }
  return RtlExpr::MakeUnary(op, mode, op0);
}

RtlExpr GenBinaryCombine(RtlOp op, RtlMachineMode mode, const RtlExpr& op0_in,
                         const RtlExpr& op1_in) {
  const RtlExpr* op0 = &op0_in;
  const RtlExpr* op1 = &op1_in;
  if (RtxClassOf(op) == 'c' &&
      (op0->op == RtlOp::kConstInt || (IsConstantP(*op0) && op1->op != RtlOp::kConstInt))) {
    std::swap(op0, op1);
  }
  if (RtxClassOf(op) == '<') {
    const RtlExpr* lhs = op0;
    const RtlExpr* rhs = op1;
    RtlMachineMode op_mode = lhs->mode;
    if (IsCompareOp(*lhs) && lhs->children.size() == 2 && IsConstIntVal(*rhs, 0)) {
      rhs = &lhs->children[1];
      lhs = &lhs->children[0];
      op_mode = lhs->mode;
    }
    if (op_mode == RtlMachineMode::kVoid || op_mode == RtlMachineMode::kNone) {
      op_mode = rhs->mode;
    }
    if (std::optional<RtlExpr> folded = SimplifyRelationalOperation(op, op_mode, *lhs, *rhs);
        folded.has_value()) {
      return *folded;
    }
    return RtlExpr::MakeBinary(op, mode, *lhs, *rhs);
  }
  if (std::optional<RtlExpr> folded = SimplifyBinaryOperation(op, mode, *op0, *op1);
      folded.has_value()) {
    return *folded;
  }
  // Verbatim `combine.c:8678-8685`: put complex operands first and constants second.
  if (RtxClassOf(op) == 'c' &&
      ((IsConstantP(*op0) && op1->op != RtlOp::kConstInt) ||
       (RtxClassOf(op0->op) == 'o' && RtxClassOf(op1->op) != 'o') ||
       (op0->op == RtlOp::kSubreg && !op0->children.empty() &&
        RtxClassOf(op0->children[0].op) == 'o' && RtxClassOf(op1->op) != 'o'))) {
    return RtlExpr::MakeBinary(op, mode, *op1, *op0);
  }
  return RtlExpr::MakeBinary(op, mode, *op0, *op1);
}

RtlExpr GenLowpartForCombine(RtlMachineMode mode, const RtlExpr& x_in,
                             const CombineTargetConfig& cfg) {
  if (x_in.mode == mode) {
    return x_in;
  }
  const int unit = cfg.UnitsPerWord();
  const bool x_void = x_in.mode == RtlMachineMode::kVoid || x_in.mode == RtlMachineMode::kNone;
  if (ModeByteSizeForCombine(mode) > unit &&
      !((x_void && (x_in.op == RtlOp::kConstInt || x_in.op == RtlOp::kConstDouble)) ||
        ModeByteSizeForCombine(x_in.mode) == ModeByteSizeForCombine(mode))) {
    return MakeClobberZero(x_in.mode);
  }
  const RtlExpr* x = &x_in;
  if (x->op == RtlOp::kSubreg && !x->children.empty() && x->children[0].op == RtlOp::kMem) {
    x = &x->children[0];
    if (x->mode == mode) {
      return *x;
    }
  }
  if (std::optional<RtlExpr> common = GenLowpartCommon(mode, *x, cfg); common.has_value()) {
    return *common;
  }
  if (x->op == RtlOp::kMem && !x->children.empty()) {
    if (x->flags.volatil) {
      return MakeClobberZero(x->mode);
    }
    const int x_bytes = ModeByteSizeForCombine(x->mode);
    const int m_bytes = ModeByteSizeForCombine(mode);
    if (x_bytes < m_bytes) {
      return RtlExpr::MakeSubreg(mode, *x, 0);
    }
    int offset = 0;
    if (cfg.target_big_endian) {
      offset = std::max(x_bytes, unit) - std::max(m_bytes, unit);
      offset -= std::min(unit, m_bytes) - std::min(unit, x_bytes);
    }
    return RtlExpr::MakeMem(mode, PlusConstant(x->children[0], offset), x->flags);
  }
  if (RtxClassOf(x->op) == '<' && x->children.size() == 2) {
    return RtlExpr::MakeBinary(x->op, mode, x->children[0], x->children[1]);
  }
  int word = 0;
  const int x_bytes = ModeByteSizeForCombine(x->mode);
  if (cfg.target_big_endian && x_bytes > unit) {
    word = (x_bytes - std::max(ModeByteSizeForCombine(mode), unit)) / unit;
  }
  return RtlExpr::MakeSubreg(mode, *x, word);
}

RtlExpr ExpandCompoundOperation(const RtlExpr& x, const CombineValueState& state,
                                const CombineTargetConfig& cfg) {
  int pos = 0;
  int len = 0;
  bool unsignedp = false;
  RtlExpr inner;
  switch (x.op) {
    case RtlOp::kZeroExtend:
      unsignedp = true;
      [[fallthrough]];
    case RtlOp::kSignExtend:
      if (x.children.empty() || x.children[0].op == RtlOp::kConstInt ||
          ModeByteSizeForCombine(x.children[0].mode) > cfg.UnitsPerWord()) {
        return x;
      }
      len = ModeBitSize(x.children[0].mode);
      if (len == 0) {
        return x;
      }
      inner = x.children[0];
      break;
    case RtlOp::kZeroExtract:
      unsignedp = true;
      [[fallthrough]];
    case RtlOp::kSignExtract:
      if (x.children.size() != 3) {
        return x;
      }
      if (x.children[0].op == RtlOp::kClobber) {
        return x.children[0];
      }
      if (x.children[1].op != RtlOp::kConstInt || x.children[2].op != RtlOp::kConstInt ||
          x.children[0].mode == RtlMachineMode::kVoid ||
          x.children[0].mode == RtlMachineMode::kNone) {
        return x;
      }
      len = static_cast<int>(x.children[1].int_val);
      pos = static_cast<int>(x.children[2].int_val);
      inner = x.children[0];
      if (len + pos > ModeBitSize(inner.mode)) {
        RtlExpr use_wrap;
        use_wrap.op = RtlOp::kUse;
        use_wrap.mode = x.mode;
        use_wrap.children.push_back(std::move(inner));
        inner = std::move(use_wrap);
      }
      break;
    default:
      return x;
  }
  const int modewidth = ModeBitSize(x.mode);
  RtlExpr tem;
  if (modewidth >= pos + len) {
    tem = SimplifyShiftConst(nullptr, unsignedp ? RtlOp::kLshiftrt : RtlOp::kAshiftrt, x.mode,
                             SimplifyShiftConst(nullptr, RtlOp::kAshift, x.mode, inner,
                                                modewidth - pos - len, state, cfg),
                             modewidth - len, state, cfg);
  } else if (unsignedp && len > 0 && len < kHostBitsPerWideInt) {
    tem = SimplifyAndConstInt(
        nullptr, x.mode,
        SimplifyShiftConst(nullptr, RtlOp::kLshiftrt, x.mode, inner, pos, state, cfg),
        (UHostWideInt{1} << len) - 1U, state, cfg);
  } else {
    return x;
  }
  return tem.op == RtlOp::kClobber ? x : tem;
}

std::optional<RtlExpr> MakeExtraction(RtlMachineMode mode, const RtlExpr& inner_in, int pos,
                                      const RtlExpr* pos_rtx, int len, bool unsignedp, bool in_dest,
                                      bool in_compare, const CombineValueState& state,
                                      const CombineTargetConfig& cfg) {
  if (len <= 0 || (pos_rtx == nullptr && pos < 0)) {
    return std::nullopt;
  }
  RtlMachineMode is_mode = inner_in.mode;
  bool spans_byte = false;
  RtlExpr inner = inner_in;
  if (inner.op == RtlOp::kUse && !inner.children.empty()) {
    spans_byte = true;
    AssignDetached(&inner, std::move(inner.children[0]));
  } else if (inner.op == RtlOp::kSubreg && !inner.children.empty() &&
             IsSubregLowpartP(inner, cfg)) {
    if (inner.children[0].op == RtlOp::kMem) {
      is_mode = inner.children[0].mode;
    }
    AssignDetached(&inner, std::move(inner.children[0]));
  }
  const RtlMachineMode inner_mode = inner.mode;
  const RtlExpr* orig_pos_rtx = pos_rtx;
  if (pos_rtx != nullptr && pos_rtx->op == RtlOp::kConstInt) {
    if (pos_rtx->int_val < 0 || pos_rtx->int_val > std::numeric_limits<int>::max() / 2) {
      return std::nullopt;
    }
    pos = static_cast<int>(pos_rtx->int_val);
    pos_rtx = nullptr;
  }
  const RtlMachineMode tmode = ModeForSizeInt(len);

  // `combine.c:5093-5169`: avoid bit-field extraction when field matches a
  // full integer mode (note `movstrict` is absent on MIPS, `STRICT_ALIGNMENT == 1`).
  const bool mem_aligned = inner.op == RtlOp::kMem && pos_rtx == nullptr &&
                           tmode != RtlMachineMode::kBlk && ModeBitSize(tmode) > 0 &&
                           (pos % ModeBitSize(tmode)) == 0 &&
                           ModeBitSize(inner_mode) >= ModeBitSize(tmode) &&
                           (inner_mode == tmode || !inner.flags.volatil);
  if (tmode != RtlMachineMode::kBlk && !(spans_byte && inner_mode != tmode) &&
      ((pos_rtx == nullptr && pos == 0 && inner.op != RtlOp::kMem && !in_dest) || mem_aligned)) {
    RtlExpr res;
    if (inner.op == RtlOp::kMem && !inner.children.empty()) {
      const int offset =
          cfg.target_big_endian ? ((ModeBitSize(is_mode) - len - pos) / 8) : (pos / 8);
      res = RtlExpr::MakeMem(tmode, PlusConstant(inner.children[0], offset), inner.flags);
    } else if (inner.op == RtlOp::kReg) {
      if (tmode != inner_mode) {
        const int unit = cfg.UnitsPerWord();
        const int word =
            (cfg.target_big_endian && ModeByteSizeForCombine(inner_mode) > unit)
                ? ((ModeByteSizeForCombine(inner_mode) - ModeByteSizeForCombine(tmode)) / unit)
                : 0;
        res = RtlExpr::MakeSubreg(tmode, inner, word);
      } else {
        res = inner;
      }
    } else {
      const UHostWideInt m =
          len >= kHostBitsPerWideInt ? ModeMask32(tmode) : ((UHostWideInt{1} << len) - 1U);
      res = ForceToMode(inner, tmode, m, nullptr, false, state, cfg);
    }
    if (in_dest) {
      if (res.op == RtlOp::kMem) {
        return res;
      }
      if (res.op != RtlOp::kSubreg) {
        return MakeClobberZero(tmode);
      }
      return RtlExpr::MakeUnary(RtlOp::kStrictLowPart, RtlMachineMode::kVoid, std::move(res));
    }
    if (mode == tmode) {
      return res;
    }
    return RtlExpr::MakeUnary(unsignedp ? RtlOp::kZeroExtend : RtlOp::kSignExtend, mode,
                              std::move(res));
  }

  if (pos_rtx == nullptr && pos == 0 && !in_dest && !in_compare && !spans_byte && unsignedp) {
    return std::nullopt;
  }
  if (!spans_byte && ((pos_rtx == nullptr && pos + len > ModeBitSize(is_mode)) ||
                      (pos_rtx != nullptr && len != 1))) {
    return std::nullopt;
  }

  // MIPS `extv`/`extzv`/`insv` (`mips.md:2853-2913`): `wanted_mem_mode = QI`,
  // `pos_mode = SI`, `extraction_mode = SI`.
  RtlMachineMode wanted_mem_mode = RtlMachineMode::kQi;
  RtlMachineMode pos_mode = RtlMachineMode::kSi;
  RtlMachineMode extraction_mode = RtlMachineMode::kSi;
  if (mode != RtlMachineMode::kVoid && mode != RtlMachineMode::kNone &&
      ModeByteSizeForCombine(extraction_mode) < ModeByteSizeForCombine(mode)) {
    extraction_mode = mode;
  }
  if (pos_rtx != nullptr && pos_rtx->mode != RtlMachineMode::kVoid &&
      pos_rtx->mode != RtlMachineMode::kNone &&
      ModeByteSizeForCombine(pos_mode) < ModeByteSizeForCombine(pos_rtx->mode)) {
    pos_mode = pos_rtx->mode;
  }
  if (inner.op != RtlOp::kMem || (inner_mode != wanted_mem_mode && inner.flags.volatil)) {
    wanted_mem_mode = extraction_mode;
  }
  const int orig_pos = pos;
  if (ModeByteSizeForCombine(wanted_mem_mode) < ModeByteSizeForCombine(is_mode) &&
      inner.op == RtlOp::kMem && !inner.children.empty() &&
      (inner_mode == wanted_mem_mode || !inner.flags.volatil)) {
    int offset = 0;
    if (cfg.target_big_endian && !spans_byte &&
        ModeByteSizeForCombine(inner_mode) < ModeByteSizeForCombine(is_mode)) {
      offset -= ModeByteSizeForCombine(is_mode) - ModeByteSizeForCombine(inner_mode);
    }
    if (pos_rtx == nullptr) {
      offset += pos / 8;
      pos %= ModeBitSize(wanted_mem_mode);
    }
    if (cfg.target_big_endian && !spans_byte && is_mode != wanted_mem_mode) {
      offset = ModeByteSizeForCombine(is_mode) - ModeByteSizeForCombine(wanted_mem_mode) - offset;
    }
    if (offset != 0 || inner_mode != wanted_mem_mode) {
      inner =
          RtlExpr::MakeMem(wanted_mem_mode, PlusConstant(inner.children[0], offset), inner.flags);
    }
  } else if (inner.op != RtlOp::kMem) {
    const UHostWideInt mask =
        (pos_rtx != nullptr || len >= kHostBitsPerWideInt || orig_pos >= kHostBitsPerWideInt ||
         len + orig_pos >= kHostBitsPerWideInt)
            ? ModeMask32(extraction_mode)
            : (((UHostWideInt{1} << len) - 1U) << orig_pos);
    inner = ForceToMode(inner, extraction_mode, mask, nullptr, false, state, cfg);
  }
  RtlExpr final_pos;
  if (pos_rtx != nullptr) {
    if (ModeByteSizeForCombine(pos_mode) > ModeByteSizeForCombine(pos_rtx->mode)) {
      final_pos = RtlExpr::MakeUnary(RtlOp::kZeroExtend, pos_mode, *pos_rtx);
    } else if (ModeByteSizeForCombine(pos_mode) < ModeByteSizeForCombine(pos_rtx->mode)) {
      final_pos = GenLowpartForCombine(pos_mode, *pos_rtx, cfg);
    } else {
      final_pos = *pos_rtx;
    }
  } else if (orig_pos_rtx != nullptr && orig_pos_rtx->int_val == pos) {
    final_pos = *orig_pos_rtx;
  } else {
    final_pos = RtlExpr::MakeConstInt(pos);
  }
  RtlExpr res;
  res.op = unsignedp ? RtlOp::kZeroExtract : RtlOp::kSignExtract;
  res.mode = extraction_mode;
  res.children = {std::move(inner), RtlExpr::MakeConstInt(len), std::move(final_pos)};
  if (!in_dest && mode != RtlMachineMode::kVoid && mode != RtlMachineMode::kNone) {
    res = GenLowpartForCombine(mode, res, cfg);
  }
  return res;
}

RtlExpr MakeCompoundOperation(const RtlExpr& x_in, RtlOp in_code, const CombineValueState& state,
                              const CombineTargetConfig& cfg) {
  RtlExpr x = x_in;
  const RtlOp code = x.op;
  const RtlMachineMode mode = x.mode;
  const int mode_width = ModeBitSize(mode);
  const bool in_compare = RtxClassOf(in_code) == '<';
  const RtlOp next_code = (code == RtlOp::kMem || code == RtlOp::kPlus || code == RtlOp::kMinus)
                              ? RtlOp::kMem
                              : (((IsCompareOp(x) || RtxClassOf(code) == '<') &&
                                  x.children.size() == 2 && IsConstIntVal(x.children[1], 0))
                                     ? RtlOp::kEq
                                     : (in_compare ? RtlOp::kSet : in_code));
  std::optional<RtlExpr> replacement;
  switch (code) {
    case RtlOp::kAshift:
      if (in_code == RtlOp::kMem && x.children.size() == 2 &&
          x.children[1].op == RtlOp::kConstInt && x.children[1].int_val >= 0 &&
          x.children[1].int_val < kHostBitsPerWideInt) {
        RtlExpr lhs = MakeCompoundOperation(x.children[0], next_code, state, cfg);
        replacement = RtlExpr::MakeBinary(RtlOp::kMult, mode, std::move(lhs),
                                          RtlExpr::MakeConstInt(static_cast<HostWideInt>(
                                              UHostWideInt{1} << x.children[1].int_val)));
      }
      break;
    case RtlOp::kAnd:
      if (x.children.size() == 2 && x.children[1].op == RtlOp::kConstInt) {
        const UHostWideInt c1 =
            static_cast<UHostWideInt>(static_cast<HostWideInt>(x.children[1].int_val));
        const int log_p1 = ExactLog2U32(c1 + 1U);
        const RtlExpr& op0 = x.children[0];
        if (op0.op == RtlOp::kLshiftrt && op0.children.size() == 2 && log_p1 >= 0) {
          RtlExpr inner = MakeCompoundOperation(op0.children[0], next_code, state, cfg);
          replacement = MakeExtraction(mode, inner, 0, &op0.children[1], log_p1, true, false,
                                       in_compare, state, cfg);
        } else if (op0.op == RtlOp::kSubreg && !op0.children.empty() &&
                   IsSubregLowpartP(op0, cfg) && op0.children[0].op == RtlOp::kLshiftrt &&
                   op0.children[0].children.size() == 2 && log_p1 >= 0) {
          const RtlExpr& lshr = op0.children[0];
          RtlExpr inner = MakeCompoundOperation(lshr.children[0], next_code, state, cfg);
          replacement = MakeExtraction(lshr.mode, inner, 0, &lshr.children[1], log_p1, true, false,
                                       in_compare, state, cfg);
        } else if ((op0.op == RtlOp::kXor || op0.op == RtlOp::kIor) && op0.children.size() == 2 &&
                   op0.children[0].op == RtlOp::kLshiftrt &&
                   op0.children[1].op == RtlOp::kLshiftrt && log_p1 >= 0) {
          RtlExpr dist = RtlExpr::MakeBinary(
              op0.op, mode, RtlExpr::MakeBinary(RtlOp::kAnd, mode, op0.children[0], x.children[1]),
              RtlExpr::MakeBinary(RtlOp::kAnd, mode, op0.children[1], x.children[1]));
          replacement = MakeCompoundOperation(dist, in_code, state, cfg);
        } else if (op0.op == RtlOp::kRotate && op0.children.size() == 2 &&
                   op0.children[1].op == RtlOp::kConstInt && log_p1 > 0 &&
                   op0.children[1].int_val > 0 && op0.children[1].int_val < mode_width &&
                   log_p1 <= op0.children[1].int_val) {
          RtlExpr inner = MakeCompoundOperation(op0.children[0], next_code, state, cfg);
          replacement =
              MakeExtraction(mode, inner, mode_width - static_cast<int>(op0.children[1].int_val),
                             nullptr, log_p1, true, false, in_compare, state, cfg);
        } else if (log_p1 >= 0) {
          RtlExpr inner = MakeCompoundOperation(op0, next_code, state, cfg);
          replacement =
              MakeExtraction(mode, inner, 0, nullptr, log_p1, true, false, in_compare, state, cfg);
        } else if (in_compare) {
          const int bit = ExactLog2U32(c1);
          if (bit >= 0) {
            RtlExpr inner = MakeCompoundOperation(op0, next_code, state, cfg);
            replacement =
                MakeExtraction(mode, inner, bit, nullptr, 1, true, false, true, state, cfg);
          }
        }
      }
      break;
    case RtlOp::kLshiftrt:
    case RtlOp::kAshiftrt:
      if (x.children.size() == 2 && x.children[1].op == RtlOp::kConstInt &&
          x.children[1].int_val > 0 && x.children[1].int_val < mode_width) {
        const RtlExpr& lhs = x.children[0];
        const int rcnt = static_cast<int>(x.children[1].int_val);
        if (lhs.op == RtlOp::kAshift && lhs.children.size() == 2 &&
            lhs.children[1].op == RtlOp::kConstInt && lhs.children[1].int_val >= 0 &&
            rcnt >= lhs.children[1].int_val) {
          RtlExpr inner = MakeCompoundOperation(lhs.children[0], next_code, state, cfg);
          replacement = MakeExtraction(
              mode, inner, rcnt - static_cast<int>(lhs.children[1].int_val), nullptr,
              mode_width - rcnt, code == RtlOp::kLshiftrt, false, in_compare, state, cfg);
        }
        if (!replacement.has_value() && !IsSimpleOperandOrSubreg(lhs) &&
            rcnt < kHostBitsPerWideInt) {
          if (std::optional<RtlExpr> shifted = ExtractLeftShift(lhs, rcnt, state, cfg);
              shifted.has_value()) {
            RtlExpr inner = MakeCompoundOperation(*shifted, next_code, state, cfg);
            replacement = MakeExtraction(mode, inner, 0, nullptr, mode_width - rcnt,
                                         code == RtlOp::kLshiftrt, false, in_compare, state, cfg);
          }
        }
      }
      break;
    case RtlOp::kSubreg:
      if (!x.children.empty()) {
        RtlExpr tem = MakeCompoundOperation(x.children[0], in_code, state, cfg);
        if (tem.op != x.children[0].op &&
            ModeByteSizeForCombine(mode) < ModeByteSizeForCombine(tem.mode) &&
            IsSubregLowpartP(x, cfg)) {
          RtlExpr newer = ForceToMode(tem, mode, ModeMask32(mode), nullptr, false, state, cfg);
          if (newer.op != RtlOp::kSubreg) {
            newer = MakeCompoundOperation(newer, in_code, state, cfg);
          }
          return newer;
        }
      }
      break;
    default:
      break;
  }
  if (replacement.has_value()) {
    x = GenLowpartForCombine(mode, *replacement, cfg);
  }
  if (x.op != RtlOp::kConstInt && x.op != RtlOp::kConstDouble && x.op != RtlOp::kReg &&
      x.op != RtlOp::kSymbolRef && x.op != RtlOp::kLabelRef && x.op != RtlOp::kScratch) {
    for (RtlExpr& ch : x.children) {
      ch = MakeCompoundOperation(ch, next_code, state, cfg);
    }
  }
  return x;
}

RtlExpr ForceToMode(const RtlExpr& x_in, RtlMachineMode mode, UHostWideInt mask, const RtlExpr* reg,
                    bool just_select, const CombineValueState& state,
                    const CombineTargetConfig& cfg) {
  RtlExpr x = x_in;
  const RtlOp code = x.op;
  if (code == RtlOp::kCall) {
    return x;
  }
  const bool next_select =
      just_select || code == RtlOp::kXor || code == RtlOp::kNot || code == RtlOp::kNeg;
  RtlMachineMode op_mode = (IsIntModeForCombine(mode) == IsIntModeForCombine(x.mode) &&
                            HasMipsOptabForMode(code, mode, cfg))
                               ? mode
                               : x.mode;
  if ((code == RtlOp::kLshiftrt || code == RtlOp::kAshiftrt) &&
      ModeBitSize(mode) < ModeBitSize(x.mode)) {
    op_mode = x.mode;
  }
  if (op_mode != RtlMachineMode::kVoid && op_mode != RtlMachineMode::kNone) {
    mask &= ModeMask32(op_mode);
  }
  UHostWideInt fuller_mask = ~UHostWideInt{0};
  if (op_mode != RtlMachineMode::kVoid && op_mode != RtlMachineMode::kNone) {
    if (ModeBitSize(op_mode) >= kHostBitsPerWideInt) {
      fuller_mask = ModeMask32(op_mode);
    } else {
      const int top = FloorLog2U32(mask) + 1;
      fuller_mask =
          (top >= kHostBitsPerWideInt) ? ~UHostWideInt{0} : ((UHostWideInt{1} << top) - 1U);
    }
  }
  const UHostWideInt nonzero = state.NonzeroBits(x, mode, cfg);
  if (!just_select && (nonzero & mask) == 0) {
    return RtlExpr::MakeConstInt(0);
  }
  if (code == RtlOp::kConstInt) {
    const UHostWideInt cval = static_cast<UHostWideInt>(static_cast<HostWideInt>(x.int_val)) & mask;
    return RtlExpr::MakeConstInt(TruncIntForMode(static_cast<HostWideInt>(cval), mode));
  }
  if (x.mode != RtlMachineMode::kVoid && x.mode != RtlMachineMode::kNone &&
      ModeByteSizeForCombine(x.mode) < ModeByteSizeForCombine(mode) &&
      (ModeMask32(x.mode) & ~mask) == 0) {
    return GenLowpartForCombine(mode, x, cfg);
  }
  if (x.mode == mode && code != RtlOp::kSubreg && (~mask & nonzero) == 0) {
    return x;
  }

  switch (code) {
    case RtlOp::kClobber:
      return x;
    case RtlOp::kUse:
      if (!x.children.empty() && (mask & ~ModeMask32(x.children[0].mode)) == 0) {
        return ForceToMode(x.children[0], mode, mask, reg, next_select, state, cfg);
      }
      break;
    case RtlOp::kSignExtend:
    case RtlOp::kZeroExtend:
    case RtlOp::kZeroExtract:
    case RtlOp::kSignExtract: {
      RtlExpr exp = ExpandCompoundOperation(x, state, cfg);
      if (exp.op != code) {
        return ForceToMode(exp, mode, mask, reg, next_select, state, cfg);
      }
      break;
    }
    case RtlOp::kReg:
      if (reg != nullptr) {
        const std::optional<RtlExpr> lv_reg = state.GetLastValue(*reg, cfg);
        const std::optional<RtlExpr> lv_x = state.GetLastValue(x, cfg);
        if ((lv_reg.has_value() && RtxEqualP(*lv_reg, x)) ||
            (lv_x.has_value() && RtxEqualP(*reg, *lv_x))) {
          x = *reg;
        }
      }
      break;
    case RtlOp::kSubreg:
      if (!x.children.empty() && IsSubregLowpartP(x, cfg) &&
          (ModeByteSizeForCombine(x.mode) < ModeByteSizeForCombine(x.children[0].mode) ||
           (mask & ModeMask32(x.mode) & ~ModeMask32(x.children[0].mode)) == 0)) {
        return ForceToMode(x.children[0], mode, mask, reg, next_select, state, cfg);
      }
      break;
    case RtlOp::kAnd:
      if (x.children.size() == 2 && x.children[1].op == RtlOp::kConstInt) {
        const UHostWideInt c1 =
            static_cast<UHostWideInt>(static_cast<HostWideInt>(x.children[1].int_val));
        x = SimplifyAndConstInt(&x, op_mode, x.children[0], mask & c1, state, cfg);
        if (x.op == RtlOp::kAnd && x.children.size() == 2 && x.children[1].op == RtlOp::kConstInt &&
            static_cast<UHostWideInt>(static_cast<HostWideInt>(x.children[1].int_val)) == mask) {
          AssignDetached(&x, std::move(x.children[0]));
        }
        if (x.op == RtlOp::kAnd && x.children.size() == 2 && x.children[1].op == RtlOp::kConstInt &&
            ModeMask32(x.mode) != mask && ModeBitSize(x.mode) <= kHostBitsPerWideInt) {
          const UHostWideInt old_c =
              static_cast<UHostWideInt>(static_cast<HostWideInt>(x.children[1].int_val));
          const UHostWideInt cval = old_c | (ModeMask32(x.mode) & ~mask);
          const HostWideInt scval = TruncIntForMode(static_cast<HostWideInt>(cval), x.mode);
          const RtlExpr y =
              GenBinaryCombine(RtlOp::kAnd, x.mode, x.children[0], RtlExpr::MakeConstInt(scval));
          // Verbatim `combine.c:5845-5847` + `mips.h:2670, 2739-2745`: `AND`
          // costs `COSTS_N_INSNS(1)` for any `CONST_INT`, so `rtx_cost(y, SET) <
          // rtx_cost(x, SET)` iff `AND` collapses.
          if (y.op != RtlOp::kAnd) {
            x = y;
          }
        }
        break;
      }
      goto force_binop;
    case RtlOp::kPlus:
      if (x.children.size() == 2 && x.children[1].op == RtlOp::kConstInt) {
        const HostWideInt smask = TruncIntForMode(static_cast<HostWideInt>(mask), mode);
        if (ExactLog2U32(UHostWideInt{0} - static_cast<UHostWideInt>(smask)) >= 0 &&
            (state.NonzeroBits(x.children[0], mode, cfg) & ~mask) == 0 &&
            (static_cast<UHostWideInt>(static_cast<HostWideInt>(x.children[1].int_val)) & ~mask) !=
                0) {
          const HostWideInt masked_c = static_cast<HostWideInt>(
              static_cast<UHostWideInt>(static_cast<HostWideInt>(x.children[1].int_val)) & mask);
          return ForceToMode(PlusConstant(x.children[0], masked_c), mode, mask, reg, next_select,
                             state, cfg);
        }
      }
      [[fallthrough]];
    case RtlOp::kMinus:
    case RtlOp::kMult:
      mask = fuller_mask;
      [[fallthrough]];
    case RtlOp::kIor:
    case RtlOp::kXor:
    force_binop:
      if (x.children.size() == 2) {
        const RtlExpr op0 = GenLowpartForCombine(
            op_mode, ForceToMode(x.children[0], mode, mask, reg, next_select, state, cfg), cfg);
        RtlExpr op1 = GenLowpartForCombine(
            op_mode, ForceToMode(x.children[1], mode, mask, reg, next_select, state, cfg), cfg);
        if (op1.op == RtlOp::kConstInt && (code == RtlOp::kIor || code == RtlOp::kXor)) {
          const UHostWideInt masked =
              static_cast<UHostWideInt>(static_cast<HostWideInt>(op1.int_val)) & mask;
          if (masked != 0) {
            op1 = RtlExpr::MakeConstInt(static_cast<HostWideInt>(masked));
          }
        }
        if (op_mode != x.mode || !RtxEqualP(op0, x.children[0]) || !RtxEqualP(op1, x.children[1])) {
          x = GenBinaryCombine(code, op_mode, op0, op1);
        }
      }
      break;
    case RtlOp::kAshift:
      if (x.children.size() == 2) {
        const bool ok_cnt = (x.children[1].op == RtlOp::kConstInt && x.children[1].int_val >= 0 &&
                             x.children[1].int_val < ModeBitSize(mode)) ||
                            (x.children[1].mode != RtlMachineMode::kVoid &&
                             x.children[1].mode != RtlMachineMode::kNone &&
                             state.NonzeroBits(x.children[1], x.children[1].mode, cfg) <
                                 static_cast<UHostWideInt>(ModeBitSize(mode)));
        if (!ok_cnt) {
          break;
        }
        UHostWideInt sub_mask = fuller_mask;
        if (x.children[1].op == RtlOp::kConstInt && x.children[1].int_val >= 0 &&
            x.children[1].int_val < ModeBitSize(op_mode) &&
            ModeBitSize(op_mode) <= kHostBitsPerWideInt) {
          sub_mask = mask >> x.children[1].int_val;
        }
        const RtlExpr op0 = GenLowpartForCombine(
            op_mode, ForceToMode(x.children[0], op_mode, sub_mask, reg, next_select, state, cfg),
            cfg);
        if (op_mode != x.mode || !RtxEqualP(op0, x.children[0])) {
          x = GenBinaryCombine(code, op_mode, op0, x.children[1]);
        }
      }
      break;
    case RtlOp::kLshiftrt:
      if (x.children.size() == 2 && x.children[1].op == RtlOp::kConstInt &&
          x.children[1].int_val >= 0 && x.children[1].int_val < kHostBitsPerWideInt &&
          ModeBitSize(op_mode) <= kHostBitsPerWideInt) {
        const int cnt = static_cast<int>(x.children[1].int_val);
        // Verbatim `combine.c:5986`: update `mask` in place before lines `6005-6015`.
        mask <<= cnt;
        RtlMachineMode sm = op_mode;
        if (ModeBitSize(sm) > kHostBitsPerWideInt || (mask & ~ModeMask32(sm)) != 0) {
          sm = x.mode;
        }
        const RtlExpr inner = ForceToMode(x.children[0], sm, mask, reg, next_select, state, cfg);
        if (x.mode != sm || !RtxEqualP(inner, x.children[0])) {
          x = GenBinaryCombine(RtlOp::kLshiftrt, sm, inner, x.children[1]);
        }
      }
      // `combine.c:6005-6015`: `(and (lshiftrt FOO C1) C2)` yielding only sign-bit copies.
      if (x.op == RtlOp::kLshiftrt && x.children.size() == 2 &&
          x.children[1].op == RtlOp::kConstInt) {
        const int sb = state.NumSignBitCopies(x.children[0], x.children[0].mode, cfg);
        const int log_p1 = ExactLog2U32(mask + 1U);
        if (x.children[1].int_val + sb >= ModeBitSize(x.mode) && log_p1 >= 0 && sb >= log_p1) {
          x = GenBinaryCombine(RtlOp::kLshiftrt, x.mode, x.children[0],
                               RtlExpr::MakeConstInt(ModeBitSize(x.mode) - log_p1));
        }
      }
      break;
    case RtlOp::kAshiftrt:
      if (x.children.size() == 2) {
        const int xbits = ModeBitSize(x.mode);
        if (xbits > 0 && xbits <= kHostBitsPerWideInt && mask == (UHostWideInt{1} << (xbits - 1))) {
          return ForceToMode(x.children[0], mode, mask, reg, next_select, state, cfg);
        }
        if (xbits > 0 && x.children[1].op == RtlOp::kConstInt && x.children[1].int_val >= 0 &&
            x.children[1].int_val < kHostBitsPerWideInt) {
          const int cnt = static_cast<int>(x.children[1].int_val);
          UHostWideInt nz = ~UHostWideInt{0};
          if (xbits > kHostBitsPerWideInt) {
            if (xbits - cnt < kHostBitsPerWideInt) {
              nz >>= (cnt + kHostBitsPerWideInt - xbits);
            }
          } else {
            nz = ModeMask32(x.mode) >> cnt;
          }
          int bit = -1;
          if ((mask & ~nz) == 0 || (bit = ExactLog2U32(mask)) >= 0) {
            RtlExpr shifted = SimplifyShiftConst(&x, RtlOp::kLshiftrt, x.mode, x.children[0],
                                                 bit < 0 ? cnt : (xbits - 1 - bit), state, cfg);
            if (shifted.op != RtlOp::kAshiftrt) {
              return ForceToMode(shifted, mode, mask, reg, next_select, state, cfg);
            }
          }
        }
        if (mask == 1U) {
          x = GenBinaryCombine(RtlOp::kLshiftrt, x.mode, x.children[0], x.children[1]);
        }
        if ((x.op == RtlOp::kLshiftrt || x.op == RtlOp::kAshiftrt) && x.children.size() == 2 &&
            x.children[1].op == RtlOp::kConstInt && x.children[1].int_val >= 0 &&
            x.children[1].int_val <= ModeBitSize(x.mode) - (FloorLog2U32(mask) + 1) &&
            x.children[0].op == RtlOp::kAshift && x.children[0].children.size() == 2 &&
            x.children[0].children[1].op == RtlOp::kConstInt &&
            x.children[0].children[1].int_val == x.children[1].int_val) {
          return ForceToMode(x.children[0].children[0], mode, mask, reg, next_select, state, cfg);
        }
      }
      break;
    case RtlOp::kRotate:
    case RtlOp::kRotatert:
      // `combine.c:6098-6115`: rotate mask inversely and propagate into operand 0.
      if (x.children.size() == 2 && x.children[1].op == RtlOp::kConstInt &&
          x.children[1].int_val >= 0) {
        const std::optional<RtlExpr> rot_mask = SimplifyBinaryOperation(
            code == RtlOp::kRotate ? RtlOp::kRotatert : RtlOp::kRotate, x.mode,
            RtlExpr::MakeConstInt(static_cast<HostWideInt>(mask)), x.children[1]);
        if (rot_mask.has_value() && rot_mask->op == RtlOp::kConstInt) {
          x.children[0] =
              ForceToMode(x.children[0], x.mode,
                          static_cast<UHostWideInt>(static_cast<HostWideInt>(rot_mask->int_val)),
                          reg, next_select, state, cfg);
        }
      }
      break;
    case RtlOp::kNeg:
      if (!x.children.empty()) {
        if (mask == 1U) {
          return ForceToMode(x.children[0], mode, mask, reg, just_select, state, cfg);
        }
        const RtlExpr op0 = GenLowpartForCombine(
            op_mode, ForceToMode(x.children[0], mode, fuller_mask, reg, next_select, state, cfg),
            cfg);
        if (op_mode != x.mode || !RtxEqualP(op0, x.children[0])) {
          x = GenUnaryCombine(code, op_mode, op_mode, op0);
        }
      }
      break;
    case RtlOp::kNot:
      if (!x.children.empty()) {
        // `combine.c:6134-6146`: `(not (lshiftrt FOO C))` -> `(lshiftrt (xor FOO (mask << C)) C)`.
        if (x.children[0].op == RtlOp::kLshiftrt && x.children[0].children.size() == 2 &&
            x.children[0].children[1].op == RtlOp::kConstInt &&
            x.children[0].children[1].int_val >= 0 &&
            x.children[0].children[1].int_val < kHostBitsPerWideInt &&
            x.children[0].children[1].int_val + FloorLog2U32(mask) < ModeBitSize(x.mode)) {
          const int cnt = static_cast<int>(x.children[0].children[1].int_val);
          const RtlExpr shifted_m = RtlExpr::MakeConstInt(static_cast<HostWideInt>(mask << cnt));
          const RtlExpr xored =
              GenBinaryCombine(RtlOp::kXor, x.mode, x.children[0].children[0], shifted_m);
          return ForceToMode(
              GenBinaryCombine(RtlOp::kLshiftrt, x.mode, xored, x.children[0].children[1]), mode,
              mask, reg, next_select, state, cfg);
        }
        const RtlExpr op0 = GenLowpartForCombine(
            op_mode, ForceToMode(x.children[0], mode, mask, reg, next_select, state, cfg), cfg);
        if (op_mode != x.mode || !RtxEqualP(op0, x.children[0])) {
          x = GenUnaryCombine(code, op_mode, op_mode, op0);
        }
      }
      break;
    case RtlOp::kIfThenElse:
      if (x.children.size() == 3) {
        x.children[1] = GenLowpartForCombine(
            x.mode, ForceToMode(x.children[1], mode, mask, reg, next_select, state, cfg), cfg);
        x.children[2] = GenLowpartForCombine(
            x.mode, ForceToMode(x.children[2], mode, mask, reg, next_select, state, cfg), cfg);
      }
      break;
    default:
      break;
  }
  return GenLowpartForCombine(mode, x, cfg);
}

RtlExpr ApplyDistributiveLaw(const RtlExpr& x, const CombineValueState& state,
                             const CombineTargetConfig& cfg) {
  if (IsFloatModeForCombine(x.mode) || x.children.size() != 2) {
    return x;
  }
  const RtlOp code = x.op;
  if (code != RtlOp::kIor && code != RtlOp::kAnd && code != RtlOp::kXor && code != RtlOp::kPlus &&
      code != RtlOp::kMinus) {
    return x;
  }
  if (RtxClassOf(x.children[0].op) == 'o' || RtxClassOf(x.children[1].op) == 'o') {
    return x;
  }
  const RtlExpr lhs = ExpandCompoundOperation(x.children[0], state, cfg);
  const RtlExpr rhs = ExpandCompoundOperation(x.children[1], state, cfg);
  RtlOp inner_code = lhs.op;
  if (inner_code != rhs.op) {
    return x;
  }
  switch (inner_code) {
    case RtlOp::kLshiftrt:
    case RtlOp::kAshiftrt:
    case RtlOp::kAnd:
    case RtlOp::kIor:
      if (code == RtlOp::kPlus || code == RtlOp::kMinus) {
        return x;
      }
      break;
    case RtlOp::kMult:
      if (code != RtlOp::kPlus && code != RtlOp::kMinus) {
        return x;
      }
      break;
    case RtlOp::kAshift:
      break;
    case RtlOp::kSubreg:
      if (lhs.children.empty() || rhs.children.empty() ||
          lhs.children[0].mode != rhs.children[0].mode || lhs.int_val != rhs.int_val ||
          !IsSubregLowpartP(lhs, cfg) ||
          IsFloatModeForCombine(lhs.mode) != IsFloatModeForCombine(lhs.children[0].mode) ||
          ModeByteSizeForCombine(lhs.mode) > ModeByteSizeForCombine(lhs.children[0].mode) ||
          ModeByteSizeForCombine(lhs.children[0].mode) > cfg.UnitsPerWord()) {
        return x;
      }
      return GenLowpartForCombine(
          x.mode, GenBinaryCombine(code, lhs.children[0].mode, lhs.children[0], rhs.children[0]),
          cfg);
    default:
      return x;
  }
  if (lhs.children.size() != 2 || rhs.children.size() != 2) {
    return x;
  }
  const RtlExpr* a = nullptr;
  const RtlExpr* b = nullptr;
  RtlExpr other;
  if (RtxClassOf(inner_code) == 'c' && RtxEqualP(lhs.children[0], rhs.children[0])) {
    other = lhs.children[0];
    a = &lhs.children[1];
    b = &rhs.children[1];
  } else if (RtxClassOf(inner_code) == 'c' && RtxEqualP(lhs.children[0], rhs.children[1])) {
    other = lhs.children[0];
    a = &lhs.children[1];
    b = &rhs.children[0];
  } else if (RtxClassOf(inner_code) == 'c' && RtxEqualP(lhs.children[1], rhs.children[0])) {
    other = lhs.children[1];
    a = &lhs.children[0];
    b = &rhs.children[1];
  } else if (RtxEqualP(lhs.children[1], rhs.children[1])) {
    other = lhs.children[1];
    a = &lhs.children[0];
    b = &rhs.children[0];
  } else {
    return x;
  }
  const RtlExpr tem = GenBinaryCombine(code, x.mode, *a, *b);
  if (code == RtlOp::kXor && inner_code == RtlOp::kIor) {
    inner_code = RtlOp::kAnd;
    other = GenUnaryCombine(RtlOp::kNot, x.mode, x.mode, other);
  }
  return GenBinaryCombine(inner_code, x.mode, ApplyDistributiveLaw(tem, state, cfg), other);
}

RtlExpr SimplifyAndConstInt(const RtlExpr* x, RtlMachineMode mode, const RtlExpr& varop_in,
                            UHostWideInt constop, const CombineValueState& state,
                            const CombineTargetConfig& cfg) {
  RtlExpr varop = ForceToMode(varop_in, mode, constop, nullptr, false, state, cfg);
  if (varop.op == RtlOp::kClobber || varop.op == RtlOp::kConstInt) {
    return varop;
  }
  const UHostWideInt nonzero = state.NonzeroBits(varop, mode, cfg) & ModeMask32(mode);
  constop &= nonzero;
  if (constop == 0) {
    return RtlExpr::MakeConstInt(0);
  }
  if (varop.op == RtlOp::kNeg && !varop.children.empty() &&
      state.NonzeroBits(varop.children[0], mode, cfg) == 1U) {
    const int bit = ExactLog2U32(constop);
    if (bit >= 0) {
      return SimplifyShiftConst(nullptr, RtlOp::kAshift, mode, varop.children[0], bit, state, cfg);
    }
  }
  if ((varop.op == RtlOp::kIor || varop.op == RtlOp::kXor) && varop.children.size() == 2) {
    const RtlExpr lhs =
        SimplifyAndConstInt(nullptr, varop.mode, varop.children[0], constop, state, cfg);
    const RtlExpr rhs =
        SimplifyAndConstInt(nullptr, varop.mode, varop.children[1], constop, state, cfg);
    return GenLowpartForCombine(
        mode, ApplyDistributiveLaw(GenBinaryCombine(varop.op, varop.mode, lhs, rhs), state, cfg),
        cfg);
  }
  if (x != nullptr && !x->children.empty() && x->children[0].op == RtlOp::kSubreg &&
      x->children[0].mode == mode && !x->children[0].children.empty() &&
      RtxEqualP(x->children[0].children[0], varop)) {
    varop = x->children[0];
  } else {
    varop = GenLowpartForCombine(mode, varop, cfg);
  }
  if (varop.op == RtlOp::kClobber) {
    return x != nullptr ? *x : varop;
  }
  if (constop == nonzero) {
    return varop;
  }
  return GenBinaryCombine(RtlOp::kAnd, mode, varop,
                          RtlExpr::MakeConstInt(static_cast<HostWideInt>(constop)));
}

RtlExpr SimplifyShiftConst(const RtlExpr* x_in, RtlOp code, RtlMachineMode result_mode,
                           const RtlExpr& varop_in, int count, const CombineValueState& state,
                           const CombineTargetConfig& cfg) {
  const RtlOp orig_code = code;
  const int orig_count = count;
  RtlMachineMode mode = result_mode;
  const int mode_words = RegWordCount(mode, cfg);
  RtlOp outer_op = RtlOp::kNil;
  HostWideInt outer_const = 0;
  bool complement_p = false;
  RtlExpr varop = varop_in;

  if (count < 0 || count > ModeBitSize(mode)) {
    if (x_in != nullptr) {
      return *x_in;
    }
    return RtlExpr::MakeBinary(code, mode, varop, RtlExpr::MakeConstInt(count));
  }

  while (count != 0) {
    if (varop.op == RtlOp::kClobber) {
      return varop;
    }
    if (complement_p) {
      break;
    }
    if (code == RtlOp::kRotatert) {
      code = RtlOp::kRotate;
      count = ModeBitSize(result_mode) - count;
    }
    const RtlMachineMode shift_mode =
        (code == RtlOp::kAshiftrt || code == RtlOp::kLshiftrt || code == RtlOp::kRotate)
            ? result_mode
            : mode;
    const int sm_bits = ModeBitSize(shift_mode);
    if (count > sm_bits - 1) {
      if (code == RtlOp::kAshiftrt) {
        count = sm_bits - 1;
      } else if (code == RtlOp::kRotate || code == RtlOp::kRotatert) {
        count %= sm_bits;
      } else {
        varop = RtlExpr::MakeConstInt(0);
        count = 0;
        break;
      }
    }
    if (code == RtlOp::kAshiftrt && state.NumSignBitCopies(varop, shift_mode, cfg) == sm_bits) {
      count = 0;
      break;
    }
    if (code == RtlOp::kAshiftrt &&
        count + state.NumSignBitCopies(varop, shift_mode, cfg) >= sm_bits) {
      count = sm_bits - 1;
    }
    if (sm_bits <= kHostBitsPerWideInt && code == RtlOp::kAshiftrt &&
        (state.NonzeroBits(varop, shift_mode, cfg) & (UHostWideInt{1} << (sm_bits - 1))) == 0) {
      code = RtlOp::kLshiftrt;
    }

    if (varop.op == RtlOp::kSignExtend || varop.op == RtlOp::kZeroExtend ||
        varop.op == RtlOp::kSignExtract || varop.op == RtlOp::kZeroExtract) {
      RtlExpr exp = ExpandCompoundOperation(varop, state, cfg);
      if (!RtxEqualP(exp, varop)) {
        varop = std::move(exp);
        continue;
      }
      break;
    }
    if (varop.op == RtlOp::kMem && !varop.children.empty() &&
        (code == RtlOp::kAshiftrt || code == RtlOp::kLshiftrt) && !varop.flags.volatil) {
      const RtlMachineMode tmode = ModeForSizeInt(ModeBitSize(mode) - count);
      if (tmode != RtlMachineMode::kBlk) {
        const RtlExpr mem_addr =
            cfg.target_big_endian ? varop.children[0] : PlusConstant(varop.children[0], count / 8);
        varop =
            RtlExpr::MakeUnary(code == RtlOp::kAshiftrt ? RtlOp::kSignExtend : RtlOp::kZeroExtend,
                               mode, RtlExpr::MakeMem(tmode, mem_addr, varop.flags));
        count = 0;
        continue;
      }
      break;
    }
    if (varop.op == RtlOp::kUse && !varop.children.empty() &&
        (code == RtlOp::kAshiftrt || code == RtlOp::kLshiftrt)) {
      // `combine.c:7805-7830` (`BITS_BIG_ENDIAN == 0` on MIPS).
      const RtlMachineMode tmode = ModeForSizeInt(ModeBitSize(mode) - count);
      if (tmode != RtlMachineMode::kBlk && tmode == varop.children[0].mode &&
          varop.children[0].op == RtlOp::kMem && !varop.children[0].children.empty()) {
        const RtlExpr shifted_mem = RtlExpr::MakeMem(
            tmode, PlusConstant(varop.children[0].children[0], count / 8), varop.children[0].flags);
        varop = RtlExpr::MakeUnary(
            code == RtlOp::kAshiftrt ? RtlOp::kSignExtend : RtlOp::kZeroExtend, mode, shifted_mem);
        count = 0;
        continue;
      }
      break;
    }
    if (varop.op == RtlOp::kSubreg && !varop.children.empty() && IsSubregLowpartP(varop, cfg) &&
        ModeByteSizeForCombine(varop.children[0].mode) > ModeByteSizeForCombine(varop.mode) &&
        RegWordCount(varop.children[0].mode, cfg) == mode_words) {
      AssignDetached(&varop, std::move(varop.children[0]));
      if (ModeByteSizeForCombine(varop.mode) > ModeByteSizeForCombine(mode)) {
        mode = varop.mode;
      }
      continue;
    }
    if (varop.op == RtlOp::kMult && varop.children.size() == 2 &&
        varop.children[1].op == RtlOp::kConstInt) {
      const int log2 = ExactLog2U32(
          static_cast<UHostWideInt>(static_cast<HostWideInt>(varop.children[1].int_val)));
      if (log2 >= 0) {
        varop = GenBinaryCombine(RtlOp::kAshift, varop.mode, varop.children[0],
                                 RtlExpr::MakeConstInt(log2));
        continue;
      }
      break;
    }
    if (varop.op == RtlOp::kUdiv && varop.children.size() == 2 &&
        varop.children[1].op == RtlOp::kConstInt) {
      // Verbatim `combine.c:7863-7872`.
      const int log2 = ExactLog2U32(
          static_cast<UHostWideInt>(static_cast<HostWideInt>(varop.children[1].int_val)));
      if (log2 >= 0) {
        varop = GenBinaryCombine(RtlOp::kLshiftrt, varop.mode, varop.children[0],
                                 RtlExpr::MakeConstInt(log2));
        continue;
      }
      break;
    }
    if (varop.op == RtlOp::kAshiftrt && !varop.children.empty() && code == RtlOp::kLshiftrt &&
        count == ModeBitSize(result_mode) - 1) {
      AssignDetached(&varop, std::move(varop.children[0]));
      continue;
    }
    if ((varop.op == RtlOp::kAshiftrt || varop.op == RtlOp::kLshiftrt ||
         varop.op == RtlOp::kAshift || varop.op == RtlOp::kRotate) &&
        varop.children.size() == 2 && varop.children[1].op == RtlOp::kConstInt &&
        varop.children[1].int_val >= 0 && varop.children[1].int_val < ModeBitSize(varop.mode) &&
        ModeBitSize(result_mode) <= kHostBitsPerWideInt &&
        ModeBitSize(mode) <= kHostBitsPerWideInt) {
      const RtlOp first_code = varop.op;
      const int first_count = static_cast<int>(varop.children[1].int_val);
      // `combine.c:7908-7924`: `(ashift:M1 (subreg:M1 (ashiftrt:M2 FOO C1) 0) C2)`.
      if (code == RtlOp::kAshift && first_code == RtlOp::kAshiftrt &&
          ModeBitSize(result_mode) - ModeBitSize(varop.mode) == count &&
          first_count < kHostBitsPerWideInt) {
        const UHostWideInt mask = ModeMask32(mode) & ~((UHostWideInt{1} << first_count) - 1U);
        varop = SimplifyAndConstInt(nullptr, result_mode, varop.children[0], mask, state, cfg);
        varop = SimplifyShiftConst(nullptr, RtlOp::kAshift, result_mode, varop, count, state, cfg);
        count = first_count;
        code = RtlOp::kAshiftrt;
        continue;
      }
      if (code == RtlOp::kAshiftrt && first_code == RtlOp::kAshift && varop.mode == shift_mode &&
          state.NumSignBitCopies(varop.children[0], shift_mode, cfg) > first_count) {
        count -= first_count;
        if (count < 0) {
          count = -count;
          code = RtlOp::kAshift;
        }
        AssignDetached(&varop, std::move(varop.children[0]));
        continue;
      }
      if (code == first_code) {
        if (varop.mode != result_mode &&
            (code == RtlOp::kAshiftrt || code == RtlOp::kLshiftrt || code == RtlOp::kRotate)) {
          break;
        }
        count += first_count;
        AssignDetached(&varop, std::move(varop.children[0]));
        continue;
      }
      if (code != RtlOp::kAshiftrt && !(code == RtlOp::kRotate && first_code == RtlOp::kAshiftrt) &&
          !(varop.mode != result_mode &&
            (first_code == RtlOp::kAshiftrt || first_code == RtlOp::kLshiftrt ||
             first_code == RtlOp::kRotate || code == RtlOp::kRotate))) {
        const RtlExpr nz_rtx = RtlExpr::MakeConstInt(
            static_cast<HostWideInt>(state.NonzeroBits(varop, varop.mode, cfg)));
        const std::optional<RtlExpr> mask_rtx =
            SimplifyBinaryOperation(code, result_mode, nz_rtx, RtlExpr::MakeConstInt(count));
        if (mask_rtx.has_value() && mask_rtx->op == RtlOp::kConstInt &&
            MergeOuterOps(&outer_op, &outer_const, RtlOp::kAnd,
                          static_cast<HostWideInt>(mask_rtx->int_val), result_mode,
                          &complement_p)) {
          const bool same_dir = (code == RtlOp::kAshiftrt || code == RtlOp::kLshiftrt) ==
                                (first_code == RtlOp::kAshiftrt || first_code == RtlOp::kLshiftrt);
          count = same_dir ? (count + first_count) : (count - first_count);
          if (count > 0 && ((first_code == RtlOp::kRotate && code == RtlOp::kAshift) ||
                            (first_code == RtlOp::kAshiftrt && code == RtlOp::kLshiftrt))) {
            code = first_code;
          } else if (count < 0) {
            code = first_code;
            count = -count;
          }
          AssignDetached(&varop, std::move(varop.children[0]));
          continue;
        }
      }
      break;
    }
    if (varop.op == code && varop.children.size() == 2 &&
        varop.children[1].op != RtlOp::kConstInt) {
      // `combine.c:8026-8036`: `(A << B << C)` -> `(A << C << B)` when `A << C` folds.
      if (std::optional<RtlExpr> folded =
              SimplifyBinaryOperation(code, mode, varop.children[0], RtlExpr::MakeConstInt(count));
          folded.has_value()) {
        varop = RtlExpr::MakeBinary(code, mode, *folded, varop.children[1]);
        count = 0;
        continue;
      }
      break;
    }
    if (varop.op == RtlOp::kNot && !varop.children.empty()) {
      varop =
          RtlExpr::MakeBinary(RtlOp::kXor, mode, varop.children[0],
                              RtlExpr::MakeConstInt(static_cast<HostWideInt>(ModeMask32(mode))));
      continue;
    }
    if ((varop.op == RtlOp::kIor || varop.op == RtlOp::kAnd || varop.op == RtlOp::kXor) &&
        varop.children.size() == 2) {
      if (varop.op == RtlOp::kIor && varop.children[0].op == RtlOp::kPlus &&
          varop.children[0].children.size() == 2 &&
          IsConstIntVal(varop.children[0].children[1], -1) &&
          (code == RtlOp::kLshiftrt || code == RtlOp::kAshiftrt) &&
          count == ModeBitSize(varop.mode) - 1 &&
          RtxEqualP(varop.children[0].children[0], varop.children[1])) {
        count = 0;
        varop = RtlExpr::MakeBinary(RtlOp::kLe, varop.mode, varop.children[1],
                                    RtlExpr::MakeConstInt(0));
        if (code == RtlOp::kAshiftrt) {
          varop = RtlExpr::MakeUnary(RtlOp::kNeg, varop.mode, std::move(varop));
        }
        continue;
      }
      if (varop.children[1].op == RtlOp::kConstInt) {
        const std::optional<RtlExpr> shifted_c = SimplifyBinaryOperation(
            code, result_mode, varop.children[1], RtlExpr::MakeConstInt(count));
        if (shifted_c.has_value() && shifted_c->op == RtlOp::kConstInt &&
            MergeOuterOps(&outer_op, &outer_const, varop.op,
                          static_cast<HostWideInt>(shifted_c->int_val), result_mode,
                          &complement_p)) {
          AssignDetached(&varop, std::move(varop.children[0]));
          continue;
        }
      }
      const RtlExpr lhs =
          SimplifyShiftConst(nullptr, code, shift_mode, varop.children[0], count, state, cfg);
      const RtlExpr rhs =
          SimplifyShiftConst(nullptr, code, shift_mode, varop.children[1], count, state, cfg);
      varop = ApplyDistributiveLaw(GenBinaryCombine(varop.op, shift_mode, lhs, rhs), state, cfg);
      count = 0;
      break;
    }
    if (varop.op == RtlOp::kNeg && !varop.children.empty()) {
      if (code == RtlOp::kLshiftrt && count == ModeBitSize(result_mode) - 1 &&
          state.NonzeroBits(varop.children[0], result_mode, cfg) == 1U) {
        AssignDetached(&varop, std::move(varop.children[0]));
        count = 0;
        continue;
      }
      if (code == RtlOp::kAshift &&
          MergeOuterOps(&outer_op, &outer_const, RtlOp::kNeg, 0, result_mode, &complement_p)) {
        AssignDetached(&varop, std::move(varop.children[0]));
        continue;
      }
      break;
    }
    if (varop.op == RtlOp::kPlus && varop.children.size() == 2) {
      if (code == RtlOp::kLshiftrt && count == ModeBitSize(result_mode) - 1 &&
          IsConstIntVal(varop.children[1], -1) &&
          state.NonzeroBits(varop.children[0], result_mode, cfg) == 1U &&
          MergeOuterOps(&outer_op, &outer_const, RtlOp::kXor, 1, result_mode, &complement_p)) {
        count = 0;
        AssignDetached(&varop, std::move(varop.children[0]));
        continue;
      }
      if ((code == RtlOp::kAshiftrt || code == RtlOp::kLshiftrt) && count < kHostBitsPerWideInt) {
        // Verbatim `combine.c:8174-8194`: only the second operand-order check
        // gates on `GET_MODE_BITSIZE(result_mode) <= HOST_BITS_PER_WIDE_INT`.
        const UHostWideInt nz0 = state.NonzeroBits(varop.children[0], result_mode, cfg);
        const UHostWideInt nz1 = state.NonzeroBits(varop.children[1], result_mode, cfg);
        if ((nz1 >> count) == 0 && (nz1 & nz0) == 0) {
          AssignDetached(&varop, std::move(varop.children[0]));
          continue;
        }
        if (ModeBitSize(result_mode) <= kHostBitsPerWideInt && (nz0 >> count) == 0 &&
            (nz0 & nz1) == 0) {
          AssignDetached(&varop, std::move(varop.children[1]));
          continue;
        }
      }
      if (code == RtlOp::kAshift && varop.children[1].op == RtlOp::kConstInt) {
        const std::optional<RtlExpr> sc = SimplifyBinaryOperation(
            RtlOp::kAshift, result_mode, varop.children[1], RtlExpr::MakeConstInt(count));
        if (sc.has_value() && sc->op == RtlOp::kConstInt &&
            MergeOuterOps(&outer_op, &outer_const, RtlOp::kPlus,
                          static_cast<HostWideInt>(sc->int_val), result_mode, &complement_p)) {
          AssignDetached(&varop, std::move(varop.children[0]));
          continue;
        }
      }
      break;
    }
    if (varop.op == RtlOp::kMinus && varop.children.size() == 2 &&
        varop.children[0].op == RtlOp::kAshiftrt && varop.children[0].children.size() == 2 &&
        count == ModeBitSize(varop.mode) - 1 &&
        (code == RtlOp::kLshiftrt || code == RtlOp::kAshiftrt) &&
        IsConstIntVal(varop.children[0].children[1], count) &&
        RtxEqualP(varop.children[0].children[0], varop.children[1])) {
      // `combine.c:8211-8236` (`STORE_FLAG_VALUE == 1`): `(gt X 0)` or `(neg (gt X 0))`.
      count = 0;
      varop =
          RtlExpr::MakeBinary(RtlOp::kGt, varop.mode, varop.children[1], RtlExpr::MakeConstInt(0));
      if (code == RtlOp::kAshiftrt) {
        varop = RtlExpr::MakeUnary(RtlOp::kNeg, varop.mode, std::move(varop));
      }
      continue;
    }
    break;
  }

  const RtlMachineMode shift_mode =
      (code == RtlOp::kAshiftrt || code == RtlOp::kLshiftrt || code == RtlOp::kRotate) ? result_mode
                                                                                       : mode;
  const RtlExpr const_rtx = RtlExpr::MakeConstInt(count);
  if (x_in != nullptr && !x_in->children.empty() && x_in->children[0].op == RtlOp::kSubreg &&
      x_in->children[0].mode == shift_mode && !x_in->children[0].children.empty() &&
      RtxEqualP(x_in->children[0].children[0], varop)) {
    varop = x_in->children[0];
  } else if (varop.mode != shift_mode) {
    varop = GenLowpartForCombine(shift_mode, varop, cfg);
  }
  if (varop.op == RtlOp::kClobber) {
    return x_in != nullptr ? *x_in : varop;
  }
  RtlExpr x;
  if (std::optional<RtlExpr> folded = SimplifyBinaryOperation(code, shift_mode, varop, const_rtx);
      folded.has_value()) {
    x = std::move(*folded);
  } else {
    x = RtlExpr::MakeBinary(code, shift_mode, std::move(varop), const_rtx);
  }
  if (outer_op != RtlOp::kNil && x.op == code && x.children.size() == 2 &&
      x.children[1].op == RtlOp::kConstInt) {
    x = SimplifyShiftConst(&x, code, shift_mode, x.children[0],
                           static_cast<int>(x.children[1].int_val), state, cfg);
  }
  if (orig_code == RtlOp::kLshiftrt && result_mode != shift_mode &&
      orig_count < kHostBitsPerWideInt) {
    x = SimplifyAndConstInt(nullptr, shift_mode, x, ModeMask32(result_mode) >> orig_count, state,
                            cfg);
  }
  x = GenLowpartForCombine(result_mode, x, cfg);
  if (complement_p) {
    x = GenUnaryCombine(RtlOp::kNot, result_mode, result_mode, x);
  }
  if (outer_op != RtlOp::kNil) {
    if (ModeBitSize(result_mode) < kHostBitsPerWideInt) {
      outer_const = static_cast<HostWideInt>(static_cast<UHostWideInt>(outer_const) &
                                             ModeMask32(result_mode));
    }
    if (outer_op == RtlOp::kAnd) {
      x = SimplifyAndConstInt(nullptr, result_mode, x, static_cast<UHostWideInt>(outer_const),
                              state, cfg);
    } else if (outer_op == RtlOp::kSet) {
      x = RtlExpr::MakeConstInt(outer_const);
    } else if (RtxClassOf(outer_op) == '1') {
      x = GenUnaryCombine(outer_op, result_mode, result_mode, x);
    } else {
      x = GenBinaryCombine(outer_op, result_mode, x, RtlExpr::MakeConstInt(outer_const));
    }
  }
  return x;
}

RtlExpr* FindSplitPoint(RtlExpr* loc, const CombineValueState& state,
                        const CombineTargetConfig& cfg, CombineStreamContext* stream_ctx) {
  if (loc == nullptr) {
    return nullptr;
  }
  RtlExpr& x = *loc;
  const RtlOp code = x.op;
  switch (code) {
    case RtlOp::kSubreg:
      if (x.children.empty()) {
        return nullptr;
      }
      // `INSN_SCHEDULING` is defined on MIPS (`combine.c:2424-2429`).
      if (x.children[0].op == RtlOp::kMem) {
        return loc;
      }
      return FindSplitPoint(&x.children[0], state, cfg, stream_ctx);
    case RtlOp::kMem:
      if (!x.children.empty() && x.children[0].op == RtlOp::kPlus &&
          x.children[0].children.size() == 2 && x.children[0].children[1].op == RtlOp::kConstInt &&
          !IsLegitimateAddress(x.mode, x.children[0], cfg)) {
        const RtlExpr placeholder = RtlExpr::MakeReg(x.children[0].mode, kFirstPseudoRegister);
        const RtlExpr probe = RtlExpr::MakeSet(placeholder, x.children[0]);
        if (std::optional<std::vector<RtlExpr>> seq = SplitInsnsForCombine(probe, cfg);
            seq.has_value() && seq->size() == 2 && (*seq)[0].IsSet() && (*seq)[1].IsSet() &&
            RtxEqualP((*seq)[0].SetDest(), placeholder) &&
            !RegOverlapMentionedP(placeholder, (*seq)[0].SetSrc(), cfg) &&
            RtxEqualP((*seq)[1].SetDest(), placeholder) &&
            IsLegitimateAddress(x.mode, (*seq)[1].SetSrc(), cfg)) {
          const RtlExpr src1 = (*seq)[0].SetSrc();
          RtlExpr src2 = (*seq)[1].SetSrc();
          ReplaceExactExprRec(&src2, placeholder, src1);
          x.children[0] = std::move(src2);
          if (!x.children[0].children.empty() && RtxEqualP(x.children[0].children[0], src1)) {
            return &x.children[0].children[0];
          }
          if (!x.children[0].children.empty() && !x.children[0].children[0].children.empty() &&
              RtxEqualP(x.children[0].children[0].children[0], src1)) {
            return &x.children[0].children[0].children[0];
          }
        } else if (!IsSimpleOperandOrSubreg(x.children[0].children[0])) {
          return &x.children[0].children[0];
        }
      }
      break;
    case RtlOp::kSet: {
      if (x.children.size() != 2) {
        return nullptr;
      }
      if (RtlExpr* split = FindSplitPoint(&x.children[1], state, cfg, stream_ctx);
          split != nullptr && split != &x.children[1]) {
        return split;
      }
      // `combine.c:2536-2573`: constant `ZERO_EXTRACT` bitfield assignment.
      if (x.children[0].op == RtlOp::kZeroExtract && x.children[0].children.size() == 3 &&
          ModeBitSize(x.children[0].children[0].mode) <= kHostBitsPerWideInt &&
          x.children[0].children[1].op == RtlOp::kConstInt &&
          x.children[0].children[2].op == RtlOp::kConstInt &&
          x.children[1].op == RtlOp::kConstInt && !IsSideEffectsP(x.children[0].children[0])) {
        const int len = static_cast<int>(x.children[0].children[1].int_val);
        const int pos = static_cast<int>(x.children[0].children[2].int_val);
        const RtlExpr dest = x.children[0].children[0];
        const RtlMachineMode dm = dest.mode;
        if (len > 0 && len < kHostBitsPerWideInt && pos >= 0 && pos + len <= ModeBitSize(dm)) {
          const UHostWideInt mask = (UHostWideInt{1} << len) - 1U;
          const UHostWideInt sval =
              static_cast<UHostWideInt>(static_cast<HostWideInt>(x.children[1].int_val));
          if (sval == mask) {
            x.children[1] =
                GenBinaryCombine(RtlOp::kIor, dm, dest,
                                 RtlExpr::MakeConstInt(static_cast<HostWideInt>(sval << pos)));
          } else {
            x.children[1] = GenBinaryCombine(
                RtlOp::kIor, dm,
                GenBinaryCombine(RtlOp::kAnd, dm, dest,
                                 RtlExpr::MakeConstInt(
                                     static_cast<HostWideInt>(~(mask << pos) & ModeMask32(dm)))),
                RtlExpr::MakeConstInt(static_cast<HostWideInt>(sval << pos)));
          }
          x.children[0] = dest;
          if (RtlExpr* split = FindSplitPoint(&x.children[1], state, cfg, stream_ctx);
              split != nullptr && split != &x.children[1]) {
            return split;
          }
        }
      }
      // Verbatim `combine.c:2581-2606`: `case AND:` single-use bit extraction
      // via `find_single_use` when ANDing a `REG` with a power-of-two `>= 128`
      // whose sole consumer tests `(eq/ne dest 0)`.
      if (x.children[1].op == RtlOp::kAnd && x.children[1].children.size() == 2 &&
          x.children[1].children[1].op == RtlOp::kConstInt &&
          x.children[1].children[0].op == RtlOp::kReg && x.children[0].op == RtlOp::kReg &&
          stream_ctx != nullptr) {
        const int bit_pos = ExactLog2U32(
            static_cast<UHostWideInt>(static_cast<HostWideInt>(x.children[1].children[1].int_val)));
        if (bit_pos >= 7) {
          RtlExpr* pending_ptr =
              stream_ctx->pending_other_pat.has_value() ? &*stream_ctx->pending_other_pat : nullptr;
          RtlExpr* single =
              FindSingleUse(x.children[0], stream_ctx->insns, stream_ctx->subst_insn_idx, cfg,
                            /*ploc_idx=*/nullptr, stream_ctx->other_insn_idx, pending_ptr);
          // Verbatim `combine.c:2597` pointer-identity check `XEXP(*split, 0) == SET_DEST(x)`:
          // pseudos share `regno_reg_rtx[regno]`, whereas hard regs (`emit-rtl.c:353`) are
          // distinct `gen_rtx` allocations except for fixed `$sp` / `$fp` / `$argp`.
          auto same_reg_rtx_identity = [](const RtlExpr& a, const RtlExpr& b) {
            if (a.op != RtlOp::kReg || b.op != RtlOp::kReg || a.RegNo() != b.RegNo()) {
              return false;
            }
            if (a.RegNo() >= kFirstPseudoRegister) {
              return true;
            }
            return a.mode == b.mode &&
                   (a.RegNo() == kStackPointerRegnum || a.RegNo() == kFramePointerRegnum ||
                    a.RegNo() == kArgPointerRegnum);
          };
          if (single != nullptr && (single->op == RtlOp::kEq || single->op == RtlOp::kNe) &&
              single->children.size() == 2 &&
              same_reg_rtx_identity(single->children[0], x.children[0]) &&
              single->children[1].op == RtlOp::kConstInt && single->children[1].int_val == 0) {
            if (std::optional<RtlExpr> ext = MakeExtraction(
                    x.children[0].mode, x.children[1].children[0], bit_pos, nullptr, 1,
                    /*unsignedp=*/true, /*in_dest=*/false, /*in_compare=*/false, state, cfg);
                ext.has_value()) {
              x.children[1] = std::move(*ext);
              return FindSplitPoint(loc, state, cfg, stream_ctx);
            }
          }
        }
      }
      // `combine.c:2608-2670`: rewrite `SIGN_EXTEND`/`SIGN_EXTRACT`/`ZERO_EXTRACT`
      // into shift+AND or two shifts so the inner op becomes a split point.
      int len = 0;
      int pos = 0;
      bool unsignedp = false;
      RtlExpr inner;
      const RtlOp sc = x.children[1].op;
      if (sc == RtlOp::kSignExtend && !x.children[1].children.empty()) {
        inner = x.children[1].children[0];
        len = ModeBitSize(inner.mode);
      } else if ((sc == RtlOp::kSignExtract || sc == RtlOp::kZeroExtract) &&
                 x.children[1].children.size() == 3 &&
                 x.children[1].children[1].op == RtlOp::kConstInt &&
                 x.children[1].children[2].op == RtlOp::kConstInt) {
        inner = x.children[1].children[0];
        len = static_cast<int>(x.children[1].children[1].int_val);
        pos = static_cast<int>(x.children[1].children[2].int_val);
        unsignedp = (sc == RtlOp::kZeroExtract);
      }
      if (len > 0 && pos >= 0 && pos + len <= ModeBitSize(inner.mode)) {
        const RtlMachineMode sm = x.children[1].mode;
        if (unsignedp && len <= 8) {
          x.children[1] = RtlExpr::MakeBinary(
              RtlOp::kAnd, sm,
              RtlExpr::MakeBinary(RtlOp::kLshiftrt, sm, GenLowpartForCombine(sm, inner, cfg),
                                  RtlExpr::MakeConstInt(pos)),
              RtlExpr::MakeConstInt(static_cast<HostWideInt>((UHostWideInt{1} << len) - 1U)));
        } else {
          x.children[1] = RtlExpr::MakeBinary(
              unsignedp ? RtlOp::kLshiftrt : RtlOp::kAshiftrt, sm,
              RtlExpr::MakeBinary(RtlOp::kAshift, sm, GenLowpartForCombine(sm, inner, cfg),
                                  RtlExpr::MakeConstInt(ModeBitSize(sm) - len - pos)),
              RtlExpr::MakeConstInt(ModeBitSize(sm) - len));
        }
        if (RtlExpr* split = FindSplitPoint(&x.children[1], state, cfg, stream_ctx);
            split != nullptr && split != &x.children[1]) {
          return split;
        }
      }
      const char sc_cls = RtxClassOf(x.children[1].op);
      if ((sc_cls == '2' || sc_cls == 'c' || sc_cls == '<') && x.children[1].children.size() == 2 &&
          IsConstantP(x.children[1].children[1]) &&
          IsSimpleOperandOrSubreg(x.children[1].children[0])) {
        return &x.children[1].children[1];
      }
      if ((sc_cls == '2' || sc_cls == 'c' || sc_cls == '<' || sc_cls == '1') &&
          !x.children[1].children.empty() && !IsRegisterOperandSimple(x.children[1].children[0])) {
        return &x.children[1].children[0];
      }
      return nullptr;
    }
    case RtlOp::kAnd:
    case RtlOp::kIor:
      if (x.children.size() == 2) {
        // Verbatim `combine.c:2704-2713`: reverse De Morgan `(and (not A) (not B))`
        // -> `(not (ior A B))` and `(ior (not A) (not B))` -> `(not (and A B))`.
        if (x.children[0].op == RtlOp::kNot && !x.children[0].children.empty() &&
            x.children[1].op == RtlOp::kNot && !x.children[1].children.empty()) {
          x = RtlExpr::MakeUnary(
              RtlOp::kNot, x.mode,
              RtlExpr::MakeBinary(code == RtlOp::kIor ? RtlOp::kAnd : RtlOp::kIor, x.mode,
                                  x.children[0].children[0], x.children[1].children[0]));
          return FindSplitPoint(loc, state, cfg, stream_ctx);
        }
        if (x.children[1].op == RtlOp::kNot) {
          std::swap(x.children[0], x.children[1]);
        }
      }
      break;
    default:
      break;
  }

  const char cls = RtxClassOf(x.op);
  if ((cls == 'b' || cls == '3') && x.children.size() >= 3) {
    if (RtlExpr* split = FindSplitPoint(&x.children[2], state, cfg, stream_ctx); split != nullptr) {
      return split;
    }
  }
  if ((cls == 'b' || cls == '3' || cls == '2' || cls == 'c' || cls == '<') &&
      x.children.size() >= 2) {
    if (RtlExpr* split = FindSplitPoint(&x.children[1], state, cfg, stream_ctx); split != nullptr) {
      return split;
    }
  }
  if ((cls == 'b' || cls == '3' || cls == '2' || cls == 'c' || cls == '<' || cls == '1') &&
      !x.children.empty()) {
    if (x.op != RtlOp::kAnd && x.children[0].op == RtlOp::kAnd) {
      return &x.children[0];
    }
    if (RtlExpr* split = FindSplitPoint(&x.children[0], state, cfg, stream_ctx); split != nullptr) {
      return split;
    }
    return loc;
  }
  return nullptr;
}

}  // namespace rom_nom_nom::lifter::combine_model
