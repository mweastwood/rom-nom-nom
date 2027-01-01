#include "lifter/sched_model.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <functional>
#include <limits>
#include <optional>
#include <queue>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "core/compiler_flags.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "lifter/rtl_liveness.h"

namespace rom_nom_nom::lifter::sched_model {
using detail::AnalyzeWithoutPendingListFlushCap;
using detail::ClassifyInsnKind;
using detail::ForcedReplayResult;
using detail::IsBlock0PinnedParamCopy;
using detail::IsPureSched1704CallArtifactEdge;
using detail::kMipsArgPointerRegno;
using detail::kMipsArgRegFirst;
using detail::kMipsArgRegLast;
using detail::kMipsAtRegno;
using detail::kMipsCalleeSavedFprFirst;
using detail::kMipsCalleeSavedGprFirst;
using detail::kMipsCalleeSavedGprLast;
using detail::kMipsFpArgRegFirst;
using detail::kMipsFpArgRegLast;
using detail::kMipsFpRegFirst;
using detail::kMipsFpRegLast;
using detail::kMipsFpRetRegLast;
using detail::kMipsFramePointerRegno;
using detail::kMipsKernelRegFirst;
using detail::kMipsMdRegFirst;
using detail::kMipsMdRegLast;
using detail::kMipsRetRegFirst;
using detail::kMipsRetRegLast;
using detail::kMipsReturnAddrRegno;
using detail::kMipsStackPointerRegno;
using detail::kMipsTemp1Regno;
using detail::ModeByteSize;
using detail::RunForcedReplay;
using detail::SingleSetOf;
using detail::SolveSupernodeKahn;
using detail::TryExpandUnpairedNoConflictRetvalForSched1;

namespace {

constexpr int kUnitNone = -1;
constexpr int kUnitMemory = 0;
constexpr int kUnitImuldiv = 1;
constexpr int kUnitAdder = 2;
constexpr int kUnitMult = 3;
constexpr int kUnitDivide = 4;
constexpr int kNumFunctionUnits = 5;

constexpr int kInsnQueueSize = 128;  // `insn-attr.h:88`
constexpr int kTailPriority = 0x7ffffffe;
constexpr int kLaunchPriority = 0x7f000001;
constexpr int kDonePriority = -1;

}  // namespace

namespace detail {

// Mirrors `GET_MODE_SIZE` (`machmode.def`) for MIPS scheduling modes.
int ModeByteSize(RtlMachineMode mode) {
  switch (mode) {
    case RtlMachineMode::kQi:
      return 1;
    case RtlMachineMode::kHi:
      return 2;
    case RtlMachineMode::kSi:
    case RtlMachineMode::kSf:
      return 4;
    case RtlMachineMode::kDi:
    case RtlMachineMode::kDf:
      return 8;
    case RtlMachineMode::kTi:
    case RtlMachineMode::kTf:
      return 16;
    case RtlMachineMode::kBlk:
    default:
      return 0;
  }
}

}  // namespace detail

namespace {

bool IsVectorFormattedOp(RtlOp op) {
  return op == RtlOp::kParallel || op == RtlOp::kSequence || op == RtlOp::kAddrVec ||
         op == RtlOp::kAddrDiffVec || op == RtlOp::kAsmOperands || op == RtlOp::kUnspec ||
         op == RtlOp::kUnspecVolatile;
}

bool IsConstantP(const RtlExpr& x) {
  return x.op == RtlOp::kConstInt || x.op == RtlOp::kConstDouble || x.op == RtlOp::kSymbolRef ||
         x.op == RtlOp::kLabelRef || x.op == RtlOp::kConst;
}

bool IsConstDoubleZero(const RtlExpr& x) {
  if (x.op != RtlOp::kConstDouble) {
    return false;
  }
  if (x.extra_ints.empty()) {
    return x.int_val == 0 && x.int_val_high == 0;
  }
  for (int64_t w : x.extra_ints) {
    if (w != 0) {
      return false;
    }
  }
  return true;
}

// Mirrors `config/mips/mips.c:416` (`large_int`).
bool IsMipsLargeInt(int64_t val) {
  const uint32_t u32 = static_cast<uint32_t>(val);
  const bool fits_signed16 = (val >= -32768 && val <= 32767);
  const bool fits_unsigned16 = (val >= 0 && val <= 65535);
  const bool fits_lui = ((u32 & 0x0000ffffu) == 0u);
  return !fits_signed16 && !fits_unsigned16 && !fits_lui;
}

// Pointer-identity checks mirroring `emit-rtl.c:335-350` and `gcc_context.cc:1915-1936`.
bool IsStackPointerRtx(const RtlExpr& x) {
  return x.op == RtlOp::kReg && x.RegNo() == kMipsStackPointerRegno &&
         x.mode == RtlMachineMode::kSi && !x.flags.volatil && !x.flags.integrated &&
         !x.flags.unchanging && !x.flags.in_struct;
}

bool IsFramePointerRtx(const RtlExpr& x) {
  return x.op == RtlOp::kReg && x.RegNo() == kMipsFramePointerRegno &&
         x.mode == RtlMachineMode::kSi && !x.flags.volatil && !x.flags.integrated &&
         !x.flags.unchanging && !x.flags.in_struct;
}

bool IsArgPointerRtx(const RtlExpr& x) {
  return x.IsArgPointerReg() && x.mode == RtlMachineMode::kSi && !x.flags.volatil &&
         !x.flags.integrated && !x.flags.unchanging && !x.flags.in_struct;
}

bool IsStackOrFramePointerRtx(const RtlExpr& x) {
  return IsFramePointerRtx(x) || IsStackPointerRtx(x);
}

bool IsCommutativeOp(RtlOp op) {
  // Mirrors `GET_RTX_CLASS(code) == 'c'` plus `EQ`/`NE` (`sched.c:487`).
  switch (op) {
    case RtlOp::kEq:
    case RtlOp::kNe:
    case RtlOp::kPlus:
    case RtlOp::kMult:
    case RtlOp::kAnd:
    case RtlOp::kIor:
    case RtlOp::kXor:
    case RtlOp::kSmin:
    case RtlOp::kSmax:
    case RtlOp::kUmin:
    case RtlOp::kUmax:
      return true;
    default:
      return false;
  }
}

bool IsComparisonOp(RtlOp op) {
  switch (op) {
    case RtlOp::kEq:
    case RtlOp::kNe:
    case RtlOp::kLt:
    case RtlOp::kLe:
    case RtlOp::kGt:
    case RtlOp::kGe:
    case RtlOp::kLtu:
    case RtlOp::kLeu:
    case RtlOp::kGtu:
    case RtlOp::kGeu:
      return true;
    default:
      return false;
  }
}

}  // namespace

namespace detail {

// Mirrors `rtlanal.c:single_set` on an instruction pattern.
const RtlExpr* SingleSetOf(const RtlExpr& pat) {
  if (pat.op == RtlOp::kSet && pat.children.size() >= 2) {
    return &pat;
  }
  if (pat.op == RtlOp::kParallel) {
    const RtlExpr* found = nullptr;
    for (const RtlExpr& ch : pat.children) {
      if (ch.op == RtlOp::kSet && ch.children.size() >= 2) {
        if (found != nullptr) {
          return nullptr;
        }
        found = &ch;
      }
    }
    return found;
  }
  return nullptr;
}

}  // namespace detail

namespace {

bool IsJumpPattern(const RtlExpr& pat) {
  if (pat.op == RtlOp::kReturn) {
    return true;
  }
  if (pat.op == RtlOp::kSet && !pat.children.empty() && pat.children[0].op == RtlOp::kPc) {
    return true;
  }
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : pat.children) {
      if (IsJumpPattern(ch)) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace

namespace detail {

Insn::Kind ClassifyInsnKind(const RtlExpr& pat) {
  if (IsCallPattern(pat)) {
    return Insn::Kind::kCall;
  }
  if (IsJumpPattern(pat)) {
    return Insn::Kind::kJump;
  }
  return Insn::Kind::kInsn;
}

}  // namespace detail

namespace {

bool IsTrapIfExpr(const RtlExpr& x) {
  return x.op == RtlOp::kUnknown && x.raw_op == "trap_if";
}

// Mirrors `explow.c:plus_constant_for_output` for `canon_rtx` (`sched.c:387, 389`).
RtlExpr PlusConstantForOutput(const RtlExpr& x, int64_t c) {
  if (c == 0) {
    return x;
  }
  if (x.op == RtlOp::kConstInt) {
    return RtlExpr::MakeConstInt(x.int_val + c);
  }
  if (x.op == RtlOp::kConst && !x.children.empty()) {
    RtlExpr inner = PlusConstantForOutput(x.children[0], c);
    RtlExpr res = x;
    res.children[0] = std::move(inner);
    return res;
  }
  if (x.op == RtlOp::kPlus && x.children.size() == 2 && x.children[1].op == RtlOp::kConstInt) {
    const int64_t sum = x.children[1].int_val + c;
    if (sum == 0) {
      return x.children[0];
    }
    RtlExpr res = x;
    res.children[1] = RtlExpr::MakeConstInt(sum);
    return res;
  }
  if (x.op == RtlOp::kLoSum && x.children.size() == 2) {
    RtlExpr res = x;
    res.children[1] = PlusConstantForOutput(x.children[1], c);
    return res;
  }
  if (x.op == RtlOp::kSymbolRef || x.op == RtlOp::kLabelRef) {
    RtlExpr plus;
    plus.op = RtlOp::kPlus;
    plus.mode = x.mode != RtlMachineMode::kNone ? x.mode : RtlMachineMode::kSi;
    plus.children = {x, RtlExpr::MakeConstInt(c)};
    RtlExpr wrapped;
    wrapped.op = RtlOp::kConst;
    wrapped.mode = plus.mode;
    wrapped.children = {std::move(plus)};
    return wrapped;
  }
  RtlExpr plus;
  plus.op = RtlOp::kPlus;
  plus.mode = x.mode != RtlMachineMode::kNone ? x.mode : RtlMachineMode::kSi;
  plus.children = {x, RtlExpr::MakeConstInt(c)};
  return plus;
}

// Mirrors `sched.c:560-589` (`find_symbolic_term`).
std::optional<RtlExpr> FindSymbolicTerm(const RtlExpr& x) {
  if (x.op == RtlOp::kSymbolRef || x.op == RtlOp::kLabelRef) {
    return x;
  }
  if (x.op == RtlOp::kReg || x.op == RtlOp::kSubreg || x.op == RtlOp::kMem ||
      x.op == RtlOp::kScratch || x.op == RtlOp::kConstInt || x.op == RtlOp::kConstDouble ||
      x.op == RtlOp::kPc || x.op == RtlOp::kCc0) {
    return std::nullopt;
  }
  if (IsVectorFormattedOp(x.op)) {
    return std::nullopt;
  }
  for (size_t i = x.children.size(); i > 0; --i) {
    if (auto found = FindSymbolicTerm(x.children[i - 1]); found.has_value()) {
      return found;
    }
  }
  return std::nullopt;
}

// Helper for `MachineModel::TypeOf`: unwraps `(subreg (reg ...))` to inspect hard-reg class.
enum class RegClassKind { kNonReg, kGpr, kFpr, kMd, kSt, kPseudo };

RegClassKind ClassifyRegOperand(const RtlExpr& x) {
  const RtlExpr* cur = &x;
  if (cur->op == RtlOp::kSubreg && !cur->children.empty()) {
    cur = &cur->children[0];
  }
  if (cur->op != RtlOp::kReg) {
    return RegClassKind::kNonReg;
  }
  const int r = cur->RegNo();
  if (r >= kMipsFirstPseudoRegister) {
    return RegClassKind::kPseudo;
  }
  if (r >= 0 && r <= 31) {
    return RegClassKind::kGpr;
  }
  if (r >= kMipsFpRegFirst && r <= kMipsFpRegLast) {
    return RegClassKind::kFpr;
  }
  if (r >= kMipsMdRegFirst && r <= kMipsMdRegLast) {
    return RegClassKind::kMd;
  }
  if (r == kMipsStatusRegnum) {
    return RegClassKind::kSt;
  }
  return RegClassKind::kNonReg;
}

bool ContainsAsmExpr(const RtlExpr& x) {
  bool found = false;
  x.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kAsmInput || n.op == RtlOp::kAsmOperands) {
      found = true;
    }
  });
  return found;
}

// Classifies a single `(set dst src)` pattern into `mips.md` `"type"`.
InsnType ClassifySetPattern(const RtlExpr& set_expr, Phase /*phase*/) {
  const RtlExpr& dst = set_expr.SetDest();
  const RtlExpr& src = set_expr.SetSrc();

  if (dst.op == RtlOp::kPc) {
    return src.op == RtlOp::kIfThenElse ? InsnType::kBranch : InsnType::kJump;
  }
  if (src.op == RtlOp::kCall) {
    return InsnType::kCall;
  }

  // Floating-point comparisons writing `$fcr31` (`mips.md:5588-5786`).
  if (dst.op == RtlOp::kReg &&
      (dst.RegNo() == kMipsStatusRegnum || dst.mode == RtlMachineMode::kCc)) {
    return InsnType::kFcmp;
  }

  const bool is_fp_mode = (dst.mode == RtlMachineMode::kSf || dst.mode == RtlMachineMode::kDf ||
                           src.mode == RtlMachineMode::kSf || src.mode == RtlMachineMode::kDf);

  switch (src.op) {
    case RtlOp::kPlus:
    case RtlOp::kMinus:
      if (is_fp_mode) {
        if ((!src.children.empty() && src.children[0].op == RtlOp::kMult) ||
            (src.children.size() >= 2 && src.children[1].op == RtlOp::kMult)) {
          return InsnType::kFmadd;
        }
        return InsnType::kFadd;
      }
      if ((!src.children.empty() && src.children[0].op == RtlOp::kMult) ||
          (src.children.size() >= 2 && src.children[1].op == RtlOp::kMult)) {
        return InsnType::kImul;  // `madsi`/`maddi`/`umaddi` (`mips.md:1071-1180`)
      }
      return dst.mode == RtlMachineMode::kDi ? InsnType::kDarith : InsnType::kArith;
    case RtlOp::kMult:
      return is_fp_mode ? InsnType::kFmul : InsnType::kImul;
    case RtlOp::kTruncate:
      if (!src.children.empty() && src.children[0].op == RtlOp::kLshiftrt &&
          !src.children[0].children.empty() && src.children[0].children[0].op == RtlOp::kMult) {
        // `smulsi3_highpart`/`umulsi3_highpart`/`smuldi3_highpart`/`umuldi3_highpart`
        // (`mips.md:986-1070`).
        return InsnType::kImul;
      }
      return InsnType::kDarith;  // `truncdisi2`/`truncdihi2`/`truncdiqi2` (`mips.md:2084-2177`)
    case RtlOp::kDiv:
    case RtlOp::kUdiv:
    case RtlOp::kMod:
    case RtlOp::kUmod:
      return is_fp_mode ? InsnType::kFdiv : InsnType::kIdiv;
    case RtlOp::kSqrt:
      return InsnType::kFsqrt;
    case RtlOp::kAbs:
      return is_fp_mode ? InsnType::kFabs : InsnType::kArith;
    case RtlOp::kNeg:
      return is_fp_mode ? InsnType::kFneg : InsnType::kArith;
    case RtlOp::kFloat:
    case RtlOp::kUnsignedFloat:
    case RtlOp::kFix:
    case RtlOp::kUnsignedFix:
    case RtlOp::kFloatExtend:
    case RtlOp::kFloatTruncate:
      return InsnType::kFcvt;
    case RtlOp::kZeroExtend:
    case RtlOp::kSignExtend:
      if (!src.children.empty() && src.children[0].op == RtlOp::kMem) {
        return InsnType::kLoad;  // `mips.md:2186-2458`
      }
      return InsnType::kArith;
    case RtlOp::kUnalignedLoad:
      return InsnType::kLoad;
    case RtlOp::kUnalignedStore:
      return InsnType::kStore;
    case RtlOp::kUnspec:
      if (src.int_val == 0) {
        return InsnType::kLoad;  // `movsi_ulw`, `mips.md:2952`
      }
      if (src.int_val == 1 && dst.op == RtlOp::kMem) {
        return InsnType::kStore;  // `movsi_usw`, `mips.md:2978`
      }
      return InsnType::kUnknown;
    default:
      break;
  }

  // Move instructions (`movqi`/`movhi`/`movsi`/`movdi`/`movsf`/`movdf`).
  if (dst.op == RtlOp::kMem) {
    return InsnType::kStore;
  }
  if (src.op == RtlOp::kMem) {
    return InsnType::kLoad;
  }
  const RegClassKind dst_cls = ClassifyRegOperand(dst);
  const RegClassKind src_cls = ClassifyRegOperand(src);

  if (src.op == RtlOp::kConstDouble) {
    if (dst.mode == RtlMachineMode::kSf) {
      // `movsf_internal1` (`mips.md:3449-3460`):
      // alt 1: `=f <- G` (`xfer`), alt 3: `=f <- Fm` (`load`),
      // alt 8: `*d <- *G*d` (`move`), alt 10: `*d <- *F*m` (`load`).
      if (IsConstDoubleZero(src)) {
        return dst_cls == RegClassKind::kGpr ? InsnType::kMove : InsnType::kXfer;
      }
      return InsnType::kLoad;
    }
    if (dst.mode == RtlMachineMode::kDf) {
      // `movdf_internal1` (`mips.md:3497-3509`):
      // alt 5: `=f <- F` (`load`), alt 8: `*d <- *d*G` (`move`), alt 10: `*d <- *o*F` (`load`).
      if (IsConstDoubleZero(src) && dst_cls == RegClassKind::kGpr) {
        return InsnType::kMove;
      }
      return InsnType::kLoad;
    }
    return InsnType::kArith;  // `movdi_internal` alt 1 (`=d <- iF`)
  }

  if (IsConstantP(src) || src.op == RtlOp::kHigh || src.op == RtlOp::kLoSum) {
    if (dst_cls == RegClassKind::kMd) {
      return InsnType::kHilo;
    }
    if (dst.mode == RtlMachineMode::kSf && src.op == RtlOp::kConstInt && src.int_val == 0) {
      return dst_cls == RegClassKind::kGpr ? InsnType::kMove : InsnType::kXfer;
    }
    return InsnType::kArith;
  }

  if (dst_cls != RegClassKind::kNonReg && src_cls != RegClassKind::kNonReg) {
    if (dst_cls == RegClassKind::kMd || src_cls == RegClassKind::kMd) {
      return InsnType::kHilo;
    }
    if (dst_cls == RegClassKind::kSt || src_cls == RegClassKind::kSt) {
      return InsnType::kXfer;  // `movsi_internal2` / `movhi_internal2` `*z`
    }
    if (is_fp_mode) {
      // `movsf_internal1` / `movdf_internal1` (`mips.md:3450-3508`):
      // In `constrain_operands`, a pseudo matches `=f`/`f` first; a hard GPR forces
      // alt 6 (`*f <- *d`) or alt 7 (`*d <- *f`), both of which have `type = xfer`.
      const bool dst_is_gpr = (dst_cls == RegClassKind::kGpr);
      const bool src_is_gpr = (src_cls == RegClassKind::kGpr);
      if (dst_is_gpr != src_is_gpr) {
        return InsnType::kXfer;
      }
      return InsnType::kMove;
    }
    const bool dst_is_fpr = (dst_cls == RegClassKind::kFpr);
    const bool src_is_fpr = (src_cls == RegClassKind::kFpr);
    if (dst_is_fpr != src_is_fpr) {
      return InsnType::kXfer;
    }
    return InsnType::kMove;
  }

  if (IsComparisonOp(src.op)) {
    return InsnType::kArith;
  }
  return InsnType::kArith;
}

// Extracts `REG_DEAD` / `REG_UNUSED` presence on a parsed instruction.
bool HasRegNoteFor(const RtlPatternAndNotes& pn, RtlMachineMode kind, int regno) {
  for (const RtlRegNote& note : pn.reg_notes) {
    if (note.kind == kind && note.datum.op == RtlOp::kReg && note.datum.RegNo() == regno) {
      return true;
    }
  }
  return false;
}

// Mirrors `regs.h:29-30` (`REG_SIZE`): number of machine words required for `mode`.
int RegSizeWords(RtlMachineMode mode, const MachineModel& mm) {
  const int units_per_word = mm.Target64Bit() ? 8 : 4;
  const int bytes = ModeByteSize(mode);
  return (bytes + units_per_word - 1) / units_per_word;
}

// Mirrors `rtlanal.c:dead_or_set_regno_p` for `attach_deaths` (`sched.c:2872, 2882, 2901`).
bool DeadOrSetRegnoInInsn(const RtlPatternAndNotes& pn, int regno,
                          const absl::btree_set<int>& newly_attached_dead, const MachineModel& mm) {
  if (newly_attached_dead.contains(regno)) {
    return true;
  }
  auto sets_regno = [&](const RtlExpr& elem) -> bool {
    if ((elem.op != RtlOp::kSet && elem.op != RtlOp::kClobber) || elem.children.empty()) {
      return false;
    }
    const RtlExpr& dest = elem.children[0];
    if (dest.op == RtlOp::kReg) {
      const int d = dest.RegNo();
      if (d < kMipsFirstPseudoRegister) {
        const int n = mm.HardRegNRegs(d, dest.mode);
        return regno >= d && regno < d + n;
      }
      return d == regno;
    }
    if (dest.op == RtlOp::kSubreg && !dest.children.empty() && dest.children[0].op == RtlOp::kReg) {
      const RtlExpr& inner = dest.children[0];
      // Mirrors `rtlanal.c:1154-1159, 1182-1187` (`dead_or_set_regno_p`).
      if (RegSizeWords(inner.mode, mm) == RegSizeWords(dest.mode, mm)) {
        const int d = inner.RegNo();
        if (d < kMipsFirstPseudoRegister) {
          const int n = mm.HardRegNRegs(d, inner.mode);
          return regno >= d && regno < d + n;
        }
        return d == regno;
      }
    }
    return false;
  };
  if (pn.pattern.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : pn.pattern.children) {
      if (sets_regno(ch)) {
        return true;
      }
    }
  } else if (sets_regno(pn.pattern)) {
    return true;
  }
  for (const RtlExpr& fu : pn.call_fusage) {
    if (fu.op == RtlOp::kClobber && sets_regno(fu)) {
      return true;
    }
  }
  return false;
}

bool DeadOrSetExprInInsn(const RtlPatternAndNotes& pn, const RtlExpr& reg_expr,
                         const absl::btree_set<int>& newly_attached_dead, const MachineModel& mm) {
  const int regno = reg_expr.RegNo();
  if (regno >= kMipsFirstPseudoRegister) {
    return DeadOrSetRegnoInInsn(pn, regno, newly_attached_dead, mm);
  }
  const int n = mm.HardRegNRegs(regno, reg_expr.mode);
  for (int i = 0; i < n; ++i) {
    if (!DeadOrSetRegnoInInsn(pn, regno + i, newly_attached_dead, mm)) {
      return false;
    }
  }
  return true;
}

// Mirrors `sched.c:2280-2368` (`sched_note_set`).
void SchedNoteSet(const RtlExpr& x, bool death, const MachineModel& mm,
                  absl::btree_set<int>* bb_live_regs) {
  if (x.children.empty()) {
    return;
  }
  const RtlExpr* reg = &x.children[0];
  bool subreg_p = false;
  while (reg->op == RtlOp::kSubreg || reg->op == RtlOp::kStrictLowPart ||
         reg->op == RtlOp::kSignExtract || reg->op == RtlOp::kZeroExtract) {
    if (reg->children.empty()) {
      return;
    }
    // Mirrors `sched.c:2300-2302` (`REG_SIZE (SUBREG_REG (reg)) > REG_SIZE (reg)`,
    // `regs.h:29-30`).
    if (reg->op != RtlOp::kSubreg ||
        RegSizeWords(reg->children[0].mode, mm) > RegSizeWords(reg->mode, mm)) {
      subreg_p = true;
    }
    reg = &reg->children[0];
  }
  if (reg->op != RtlOp::kReg) {
    return;
  }
  const int regno = reg->RegNo();
  if (death && subreg_p) {
    return;
  }
  if (regno < kMipsFirstPseudoRegister) {
    const int n = mm.HardRegNRegs(regno, reg->mode);
    for (int j = 0; j < n; ++j) {
      if (death) {
        bb_live_regs->erase(regno + j);
      } else {
        bb_live_regs->insert(regno + j);
      }
    }
  } else {
    if (death) {
      bb_live_regs->erase(regno);
    } else {
      bb_live_regs->insert(regno);
    }
  }
}

void ApplyForwardInsnLivenessStep(const Insn& insn, const MachineModel& mm,
                                  absl::btree_set<int>* bb_live_regs) {
  // Mirrors `sched.c:3440-3491, 3541-3609`: birth from SET/CLOBBER, then kill REG_DEAD/REG_UNUSED.
  const RtlExpr& pat = insn.pn.pattern;
  if (pat.op == RtlOp::kSet || pat.op == RtlOp::kClobber) {
    SchedNoteSet(pat, /*death=*/false, mm, bb_live_regs);
  } else if (pat.op == RtlOp::kParallel) {
    for (size_t j = pat.children.size(); j > 0; --j) {
      const RtlExpr& ch = pat.children[j - 1];
      if (ch.op == RtlOp::kSet || ch.op == RtlOp::kClobber) {
        SchedNoteSet(ch, /*death=*/false, mm, bb_live_regs);
      }
    }
    for (size_t j = pat.children.size(); j > 0; --j) {
      const RtlExpr& ch = pat.children[j - 1];
      if (ch.op == RtlOp::kUse) {
        SchedNoteSet(ch, /*death=*/false, mm, bb_live_regs);
      }
    }
  }
  for (const RtlRegNote& note : insn.pn.reg_notes) {
    if ((note.kind == RtlMachineMode::kRegDead || note.kind == RtlMachineMode::kRegUnused) &&
        note.datum.op == RtlOp::kReg) {
      const int regno = note.datum.RegNo();
      if (regno < kMipsFirstPseudoRegister) {
        const int n = mm.HardRegNRegs(regno, note.datum.mode);
        for (int j = 0; j < n; ++j) {
          bb_live_regs->erase(regno + j);
        }
      } else {
        bb_live_regs->erase(regno);
      }
    }
  }
}

RtlMachineMode RawModeForMipsHardReg(int regno, bool gp64, bool fp64) {
  if (regno >= kMipsFpRegFirst && regno <= kMipsFpRegLast) {
    return fp64 ? RtlMachineMode::kDf : RtlMachineMode::kSf;
  }
  if (regno == kMipsStatusRegnum) {
    return RtlMachineMode::kCc;
  }
  return gp64 ? RtlMachineMode::kDi : RtlMachineMode::kSi;
}

// Mirrors `sched.c:2779-2965` (`attach_deaths`).
void AttachDeathsExpr(const RtlExpr& x, const RtlPatternAndNotes& pn, bool set_p,
                      const MachineModel& mm, const absl::btree_set<int>& old_live_regs,
                      absl::btree_set<int>* bb_live_regs, absl::btree_set<int>* newly_attached_dead,
                      std::vector<RtlRegNote>* prepended_dead) {
  switch (x.op) {
    case RtlOp::kConstInt:
    case RtlOp::kConstDouble:
    case RtlOp::kLabelRef:
    case RtlOp::kSymbolRef:
    case RtlOp::kConst:
    case RtlOp::kCodeLabel:
    case RtlOp::kPc:
    case RtlOp::kCc0:
    case RtlOp::kScratch:
    case RtlOp::kAsmInput:
    case RtlOp::kAddrVec:
    case RtlOp::kAddrDiffVec:
    case RtlOp::kNote:
      return;
    case RtlOp::kReg: {
      if (set_p) {
        return;
      }
      const int regno = x.RegNo();
      bool all_needed = old_live_regs.contains(regno);
      bool some_needed = all_needed;
      int n_regs = 1;
      if (regno < kMipsFirstPseudoRegister) {
        n_regs = mm.HardRegNRegs(regno, x.mode);
        for (int n = n_regs - 1; n > 0; --n) {
          const bool live_n = old_live_regs.contains(regno + n);
          some_needed = some_needed || live_n;
          all_needed = all_needed && live_n;
        }
      }
      // `sched.c:2859-2866`: never attach `REG_DEAD` for `$fp`, `$sp`, or fixed `argp` (`$0`).
      const bool never_dead = (regno == kMipsFramePointerRegno || regno == kMipsStackPointerRegno ||
                               regno == kMipsArgPointerRegno);
      if (!never_dead && !all_needed && !DeadOrSetExprInInsn(pn, x, *newly_attached_dead, mm) &&
          !HasRegNoteFor(pn, RtlMachineMode::kRegUnused, regno)) {
        if (regno < kMipsFirstPseudoRegister && n_regs > 1) {
          for (int n = n_regs - 1; n >= 0; --n) {
            if (DeadOrSetRegnoInInsn(pn, regno + n, *newly_attached_dead, mm)) {
              some_needed = true;
            }
          }
        }
        if (!some_needed) {
          prepended_dead->insert(
              prepended_dead->begin(),
              RtlRegNote{
                  .kind = RtlMachineMode::kRegDead, .list_op = RtlOp::kExprList, .datum = x});
          for (int n = 0; n < n_regs; ++n) {
            newly_attached_dead->insert(regno + n);
          }
        } else {
          for (int i = n_regs - 1; i >= 0; --i) {
            if (!old_live_regs.contains(regno + i) &&
                !DeadOrSetRegnoInInsn(pn, regno + i, *newly_attached_dead, mm)) {
              const RtlMachineMode raw_m =
                  RawModeForMipsHardReg(regno + i, mm.Target64Bit(), mm.TargetFloat64());
              prepended_dead->insert(prepended_dead->begin(),
                                     RtlRegNote{.kind = RtlMachineMode::kRegDead,
                                                .list_op = RtlOp::kExprList,
                                                .datum = RtlExpr::MakeReg(raw_m, regno + i)});
              newly_attached_dead->insert(regno + i);
            }
          }
        }
      }
      if (regno < kMipsFirstPseudoRegister) {
        for (int j = 0; j < n_regs; ++j) {
          bb_live_regs->insert(regno + j);
        }
      } else {
        bb_live_regs->insert(regno);
      }
      return;
    }
    case RtlOp::kMem:
      if (!x.children.empty()) {
        AttachDeathsExpr(x.children[0], pn, /*set_p=*/false, mm, old_live_regs, bb_live_regs,
                         newly_attached_dead, prepended_dead);
      }
      return;
    case RtlOp::kSubreg:
    case RtlOp::kStrictLowPart:
      if (!x.children.empty()) {
        AttachDeathsExpr(x.children[0], pn, set_p, mm, old_live_regs, bb_live_regs,
                         newly_attached_dead, prepended_dead);
      }
      return;
    case RtlOp::kZeroExtract:
    case RtlOp::kSignExtract:
      if (x.children.size() >= 1) {
        AttachDeathsExpr(x.children[0], pn, set_p, mm, old_live_regs, bb_live_regs,
                         newly_attached_dead, prepended_dead);
      }
      if (x.children.size() >= 2) {
        AttachDeathsExpr(x.children[1], pn, /*set_p=*/false, mm, old_live_regs, bb_live_regs,
                         newly_attached_dead, prepended_dead);
      }
      if (x.children.size() >= 3) {
        AttachDeathsExpr(x.children[2], pn, /*set_p=*/false, mm, old_live_regs, bb_live_regs,
                         newly_attached_dead, prepended_dead);
      }
      return;
    default:
      if (IsVectorFormattedOp(x.op)) {
        for (const RtlExpr& ch : x.children) {
          AttachDeathsExpr(ch, pn, /*set_p=*/false, mm, old_live_regs, bb_live_regs,
                           newly_attached_dead, prepended_dead);
        }
      } else {
        for (size_t i = x.children.size(); i > 0; --i) {
          AttachDeathsExpr(x.children[i - 1], pn, /*set_p=*/false, mm, old_live_regs, bb_live_regs,
                           newly_attached_dead, prepended_dead);
        }
      }
      return;
  }
}

// Mirrors `sched.c:2971-3018` (`attach_deaths_insn`).
void AttachDeathsInsn(const Insn& insn, const MachineModel& mm,
                      const absl::btree_set<int>& old_live_regs, absl::btree_set<int>* bb_live_regs,
                      std::vector<RtlRegNote>* out_notes) {
  absl::btree_set<int> newly_attached_dead;
  std::vector<RtlRegNote> prepended_dead;

  const RtlExpr& x = insn.pn.pattern;
  if (x.op == RtlOp::kSet && x.children.size() >= 2) {
    AttachDeathsExpr(x.SetSrc(), insn.pn, /*set_p=*/false, mm, old_live_regs, bb_live_regs,
                     &newly_attached_dead, &prepended_dead);
    AttachDeathsExpr(x.SetDest(), insn.pn, /*set_p=*/true, mm, old_live_regs, bb_live_regs,
                     &newly_attached_dead, &prepended_dead);
  } else if (x.op == RtlOp::kParallel) {
    for (size_t i = x.children.size(); i > 0; --i) {
      const RtlExpr& elem = x.children[i - 1];
      if (elem.op == RtlOp::kSet && elem.children.size() >= 2) {
        AttachDeathsExpr(elem.SetSrc(), insn.pn, /*set_p=*/false, mm, old_live_regs, bb_live_regs,
                         &newly_attached_dead, &prepended_dead);
        AttachDeathsExpr(elem.SetDest(), insn.pn, /*set_p=*/true, mm, old_live_regs, bb_live_regs,
                         &newly_attached_dead, &prepended_dead);
      } else if (elem.op != RtlOp::kClobber) {
        AttachDeathsExpr(elem, insn.pn, /*set_p=*/false, mm, old_live_regs, bb_live_regs,
                         &newly_attached_dead, &prepended_dead);
      }
    }
  } else if (x.op == RtlOp::kClobber && !x.children.empty() && x.children[0].op == RtlOp::kMem &&
             !x.children[0].children.empty()) {
    AttachDeathsExpr(x.children[0].children[0], insn.pn, /*set_p=*/false, mm, old_live_regs,
                     bb_live_regs, &newly_attached_dead, &prepended_dead);
  } else if (x.op != RtlOp::kClobber) {
    AttachDeathsExpr(x, insn.pn, /*set_p=*/false, mm, old_live_regs, bb_live_regs,
                     &newly_attached_dead, &prepended_dead);
  }

  if (insn.kind == Insn::Kind::kCall) {
    for (const RtlExpr& fu : insn.pn.call_fusage) {
      if (!fu.children.empty()) {
        AttachDeathsExpr(fu.children[0], insn.pn, /*set_p=*/fu.op == RtlOp::kClobber, mm,
                         old_live_regs, bb_live_regs, &newly_attached_dead, &prepended_dead);
      }
    }
  }

  // `create_reg_dead_note` (`sched.c:2770-2772`) prepends newly attached `REG_DEAD` notes
  // ahead of all surviving non-`REG_DEAD` notes (`REG_UNUSED`, `REG_EQUIV`, `REG_EQUAL`, etc.).
  if (out_notes != nullptr) {
    out_notes->clear();
    out_notes->reserve(prepended_dead.size() + insn.pn.reg_notes.size());
    for (RtlRegNote& n : prepended_dead) {
      out_notes->push_back(std::move(n));
    }
    for (const RtlRegNote& n : insn.pn.reg_notes) {
      if (n.kind == RtlMachineMode::kRegDead && n.datum.op == RtlOp::kReg) {
        continue;
      }
      out_notes->push_back(n);
    }
  }
}

// Dense O(1) register-liveness set for `ListScheduler` (`bb_live_regs_`),
// avoiding `btree_set` copies and note-generation allocations during `Schedule`.
class FastRegSet {
 public:
  explicit FastRegSet(int initial_cap = 128)
      : bits_(static_cast<size_t>(std::max(1, initial_cap)), 0) {}

  void Insert(int r) {
    if (r < 0) {
      return;
    }
    if (static_cast<size_t>(r) >= bits_.size()) {
      bits_.resize(static_cast<size_t>(r) + 64, 0);
    }
    bits_[static_cast<size_t>(r)] = 1;
  }

  void Erase(int r) {
    if (r >= 0 && static_cast<size_t>(r) < bits_.size()) {
      bits_[static_cast<size_t>(r)] = 0;
    }
  }

  bool Contains(int r) const {
    return r >= 0 && static_cast<size_t>(r) < bits_.size() && bits_[static_cast<size_t>(r)] != 0;
  }

 private:
  std::vector<uint8_t> bits_;
};

// Mirrors `sched.c:2280-2368` (`sched_note_set(..., /*death=*/1)`) on `FastRegSet`.
void SchedNoteSetDeathFast(const RtlExpr& x, const MachineModel& mm, FastRegSet* bb_live_regs) {
  if (x.children.empty()) {
    return;
  }
  const RtlExpr* reg = &x.children[0];
  bool subreg_p = false;
  while (reg->op == RtlOp::kSubreg || reg->op == RtlOp::kStrictLowPart ||
         reg->op == RtlOp::kSignExtract || reg->op == RtlOp::kZeroExtract) {
    if (reg->children.empty()) {
      return;
    }
    // Mirrors `sched.c:2300-2302` (`REG_SIZE (SUBREG_REG (reg)) > REG_SIZE (reg)`,
    // `regs.h:29-30`).
    if (reg->op != RtlOp::kSubreg ||
        RegSizeWords(reg->children[0].mode, mm) > RegSizeWords(reg->mode, mm)) {
      subreg_p = true;
    }
    reg = &reg->children[0];
  }
  if (reg->op != RtlOp::kReg || subreg_p) {
    return;
  }
  const int regno = reg->RegNo();
  if (regno < kMipsFirstPseudoRegister) {
    const int n = mm.HardRegNRegs(regno, reg->mode);
    for (int j = 0; j < n; ++j) {
      bb_live_regs->Erase(regno + j);
    }
  } else {
    bb_live_regs->Erase(regno);
  }
}

// Mirrors the `bb_live_regs` mutation of `AttachDeathsExpr` (`sched.c:2779-2965`)
// when no `REG_DEAD` notes are requested (`out_notes == nullptr`).
void MarkReadRegsLiveExpr(const RtlExpr& x, bool set_p, const MachineModel& mm,
                          FastRegSet* bb_live_regs) {
  switch (x.op) {
    case RtlOp::kConstInt:
    case RtlOp::kConstDouble:
    case RtlOp::kLabelRef:
    case RtlOp::kSymbolRef:
    case RtlOp::kConst:
    case RtlOp::kCodeLabel:
    case RtlOp::kPc:
    case RtlOp::kCc0:
    case RtlOp::kScratch:
    case RtlOp::kAsmInput:
    case RtlOp::kAddrVec:
    case RtlOp::kAddrDiffVec:
    case RtlOp::kNote:
      return;
    case RtlOp::kReg: {
      if (set_p) {
        return;
      }
      const int regno = x.RegNo();
      if (regno < kMipsFirstPseudoRegister) {
        const int n_regs = mm.HardRegNRegs(regno, x.mode);
        for (int j = 0; j < n_regs; ++j) {
          bb_live_regs->Insert(regno + j);
        }
      } else {
        bb_live_regs->Insert(regno);
      }
      return;
    }
    case RtlOp::kMem:
      if (!x.children.empty()) {
        MarkReadRegsLiveExpr(x.children[0], /*set_p=*/false, mm, bb_live_regs);
      }
      return;
    case RtlOp::kSubreg:
    case RtlOp::kStrictLowPart:
      if (!x.children.empty()) {
        MarkReadRegsLiveExpr(x.children[0], set_p, mm, bb_live_regs);
      }
      return;
    case RtlOp::kZeroExtract:
    case RtlOp::kSignExtract:
      if (x.children.size() >= 1) {
        MarkReadRegsLiveExpr(x.children[0], set_p, mm, bb_live_regs);
      }
      if (x.children.size() >= 2) {
        MarkReadRegsLiveExpr(x.children[1], /*set_p=*/false, mm, bb_live_regs);
      }
      if (x.children.size() >= 3) {
        MarkReadRegsLiveExpr(x.children[2], /*set_p=*/false, mm, bb_live_regs);
      }
      return;
    default:
      for (const RtlExpr& ch : x.children) {
        MarkReadRegsLiveExpr(ch, /*set_p=*/false, mm, bb_live_regs);
      }
      return;
  }
}

void MarkReadRegsLiveInsn(const Insn& insn, const MachineModel& mm, FastRegSet* bb_live_regs) {
  const RtlExpr& x = insn.pn.pattern;
  if (x.op == RtlOp::kSet && x.children.size() >= 2) {
    MarkReadRegsLiveExpr(x.SetSrc(), /*set_p=*/false, mm, bb_live_regs);
    MarkReadRegsLiveExpr(x.SetDest(), /*set_p=*/true, mm, bb_live_regs);
  } else if (x.op == RtlOp::kParallel) {
    for (size_t i = x.children.size(); i > 0; --i) {
      const RtlExpr& elem = x.children[i - 1];
      if (elem.op == RtlOp::kSet && elem.children.size() >= 2) {
        MarkReadRegsLiveExpr(elem.SetSrc(), /*set_p=*/false, mm, bb_live_regs);
        MarkReadRegsLiveExpr(elem.SetDest(), /*set_p=*/true, mm, bb_live_regs);
      } else if (elem.op != RtlOp::kClobber) {
        MarkReadRegsLiveExpr(elem, /*set_p=*/false, mm, bb_live_regs);
      }
    }
  } else if (x.op == RtlOp::kClobber && !x.children.empty() && x.children[0].op == RtlOp::kMem &&
             !x.children[0].children.empty()) {
    MarkReadRegsLiveExpr(x.children[0].children[0], /*set_p=*/false, mm, bb_live_regs);
  } else if (x.op != RtlOp::kClobber) {
    MarkReadRegsLiveExpr(x, /*set_p=*/false, mm, bb_live_regs);
  }

  if (insn.kind == Insn::Kind::kCall) {
    for (const RtlExpr& fu : insn.pn.call_fusage) {
      if (!fu.children.empty()) {
        MarkReadRegsLiveExpr(fu.children[0], /*set_p=*/fu.op == RtlOp::kClobber, mm, bb_live_regs);
      }
    }
  }
}

// Mirrors `sched.c:2469-2501` (`birthing_insn_p`).
bool BirthingInsnP(const RtlExpr& pat, const FastRegSet& bb_live_regs, const RegFacts& facts,
                   Phase phase) {
  if (phase == Phase::kSched2) {
    return false;
  }
  if (pat.op == RtlOp::kSet && pat.children.size() >= 2 && pat.SetDest().op == RtlOp::kReg) {
    const int regno = pat.SetDest().RegNo();
    if (bb_live_regs.Contains(regno)) {
      const auto it = facts.reg_n_sets.find(regno);
      return it != facts.reg_n_sets.end() && it->second == 1;
    }
    return false;
  }
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : pat.children) {
      if (BirthingInsnP(ch, bb_live_regs, facts, phase)) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace

namespace detail {

// Mirrors `sched.c:3197-3214` (block-0 leading hard-reg-source copy pinning).
bool IsBlock0PinnedParamCopy(const Insn& insn) {
  if (insn.kind != Insn::Kind::kInsn || insn.pn.pattern.op != RtlOp::kSet ||
      insn.pn.pattern.children.size() < 2) {
    return false;
  }
  const RtlExpr* src = &insn.pn.pattern.SetSrc();
  while ((src->op == RtlOp::kSubreg || src->op == RtlOp::kSignExtend ||
          src->op == RtlOp::kZeroExtend || src->op == RtlOp::kSignExtract ||
          src->op == RtlOp::kZeroExtract) &&
         !src->children.empty()) {
    src = &src->children[0];
  }
  return src->op == RtlOp::kReg && src->RegNo() < kMipsFirstPseudoRegister;
}

}  // namespace detail

namespace {

bool IsUseOfRegInsn(const Insn& insn) {
  return insn.kind == Insn::Kind::kInsn && insn.pn.pattern.op == RtlOp::kUse &&
         !insn.pn.pattern.children.empty() && insn.pn.pattern.children[0].op == RtlOp::kReg;
}

bool IsTailPinnedInsn(const Insn& insn) {
  return insn.kind == Insn::Kind::kCall || insn.kind == Insn::Kind::kJump ||
         (insn.kind == Insn::Kind::kInsn && insn.pn.pattern.op == RtlOp::kUse);
}

// Mirrors `sched.c:4825-4848` + `mips.md:3208-3221`: splits `(set OP0 (const_int LARGE))`
// where `OP0` is an `SImode` `register_operand` (`REG` or `SUBREG` of `REG`).
bool TrySplitLargeIntInsn(const RtlPatternAndNotes& orig, RtlPatternAndNotes* out_first,
                          RtlPatternAndNotes* out_second, int* out_dest_regno) {
  if (orig.pattern.op != RtlOp::kSet || orig.pattern.children.size() != 2) {
    return false;
  }
  const RtlExpr& dst = orig.pattern.SetDest();
  const RtlExpr& src = orig.pattern.SetSrc();
  if (dst.mode != RtlMachineMode::kSi || src.op != RtlOp::kConstInt ||
      !IsMipsLargeInt(src.int_val)) {
    return false;
  }
  int regno = -1;
  if (dst.op == RtlOp::kReg) {
    regno = dst.RegNo();
  } else if (dst.op == RtlOp::kSubreg && !dst.children.empty() &&
             dst.children[0].op == RtlOp::kReg) {
    regno = dst.children[0].RegNo();
  } else {
    return false;
  }

  const uint32_t u32 = static_cast<uint32_t>(src.int_val);
  const int64_t hi = static_cast<int32_t>(u32 & 0xffff0000u);
  const int64_t lo = static_cast<int64_t>(u32 & 0x0000ffffu);

  out_first->bracketed_notes = orig.bracketed_notes;
  out_first->pattern = RtlExpr::MakeSet(dst, RtlExpr::MakeConstInt(hi));
  out_first->reg_notes.clear();

  RtlExpr ior_expr;
  ior_expr.op = RtlOp::kIor;
  ior_expr.mode = RtlMachineMode::kSi;
  ior_expr.children = {dst, RtlExpr::MakeConstInt(lo)};

  out_second->bracketed_notes = orig.bracketed_notes;
  out_second->pattern = RtlExpr::MakeSet(dst, std::move(ior_expr));
  out_second->reg_notes.clear();

  // Mirrors `sched.c:4289-4469` (`update_flow_info`):
  // `REG_WAS_0` and `REG_LIBCALL` move to `first`; `REG_DEAD`, `REG_UNUSED`,
  // `REG_EQUAL`, `REG_EQUIV`, `REG_NO_CONFLICT`, `REG_RETVAL` move to `last`.
  // Note: `update_flow_info` iterates forward and prepends each note onto target's `REG_NOTES`!
  for (const RtlRegNote& note : orig.reg_notes) {
    switch (note.kind) {
      case RtlMachineMode::kRegWas0:
      case RtlMachineMode::kRegLibcall:
        out_first->reg_notes.insert(out_first->reg_notes.begin(), note);
        break;
      case RtlMachineMode::kRegDead:
      case RtlMachineMode::kRegUnused:
      case RtlMachineMode::kRegEqual:
      case RtlMachineMode::kRegEquiv:
      case RtlMachineMode::kRegNoConflict:
      case RtlMachineMode::kRegRetval:
        out_second->reg_notes.insert(out_second->reg_notes.begin(), note);
        break;
      default:
        out_second->reg_notes.insert(out_second->reg_notes.begin(), note);
        break;
    }
  }
  *out_dest_regno = regno;
  return true;
}

}  // namespace

// =============================================================================
// 1. MachineModel
// =============================================================================

MachineModel MachineModel::FromProfile(const CompilationProfile& profile) {
  MachineModel mm;
  mm.optimize_ = profile.optimize_level;
  int cc1_isa = 0;
  bool has_msingle_float = false;
  bool has_m4650 = false;
  for (std::string_view flag : profile.c_flags) {
    if (flag == "-O0") {
      mm.optimize_ = 0;
    } else if (flag == "-O" || flag == "-O1") {
      mm.optimize_ = 1;
    } else if (flag == "-O2") {
      mm.optimize_ = 2;
    } else if (flag == "-O3") {
      mm.optimize_ = 3;
    } else if (flag == "-mips1") {
      cc1_isa = 1;
    } else if (flag == "-mips2") {
      cc1_isa = 2;
    } else if (flag == "-mips3") {
      cc1_isa = 3;
    } else if (flag == "-mips4") {
      cc1_isa = 4;
    } else if (flag == "-msingle-float") {
      has_msingle_float = true;
    } else if (flag == "-mdouble-float") {
      has_msingle_float = false;
    } else if (flag == "-m4650") {
      has_m4650 = true;
    } else if (flag == "-mno-4650") {
      has_m4650 = false;
    }
  }

  // KMC GCC 2.7.2 (`tm.h:7` -> `config/mips/gnu.h`) does not define
  // `MIPS_ISA_DEFAULT`, so `config/mips/mips.c:3160-3166` defaults `mips_isa`
  // to `1` (`PROCESSOR_R3000` at `mips.c:3195-3204`) when `-mips*` is omitted.
  mm.mips_isa_ = (cc1_isa != 0) ? cc1_isa : 1;
  if (cc1_isa == 3 || cc1_isa == 4) {
    mm.target_64bit_ = true;
    mm.target_float64_ = (!has_msingle_float && !has_m4650);
  } else {
    mm.target_64bit_ = false;
    mm.target_float64_ = false;
  }

  std::string cpu_str = has_m4650 ? "r4650" : "";
  for (std::string_view flag : profile.c_flags) {
    if (flag == "-mgp64") {
      mm.target_64bit_ = true;
    } else if (flag == "-mgp32") {
      mm.target_64bit_ = false;
    } else if (flag == "-mfp64") {
      mm.target_float64_ = true;
    } else if (flag == "-mfp32") {
      mm.target_float64_ = false;
    } else if (flag.size() > 6 && flag.substr(0, 6) == "-mcpu=") {
      cpu_str = std::string(flag.substr(6));
    }
  }

  // `config/mips/mips.c:3195-3277`.
  if (cpu_str.empty() || cpu_str == "default" || cpu_str == "DEFAULT") {
    switch (mm.mips_isa_) {
      case 2:
        mm.cpu_ = MipsCpu::kR6000;
        break;
      case 3:
        mm.cpu_ = MipsCpu::kR4000;
        break;
      case 4:
        mm.cpu_ = MipsCpu::kR8000;
        break;
      default:
        mm.cpu_ = MipsCpu::kR3000;
        break;
    }
  } else {
    std::string_view p = cpu_str;
    if (!p.empty() && (p[0] == 'r' || p[0] == 'R')) {
      p.remove_prefix(1);
    }
    if (p == "2000" || p == "2k" || p == "2K" || p == "3000" || p == "3k" || p == "3K") {
      mm.cpu_ = MipsCpu::kR3000;
    } else if (p == "4000" || p == "4k" || p == "4K" || p == "4400" || p == "4300" ||
               p == "vr4300") {
      mm.cpu_ = MipsCpu::kR4000;
    } else if (p == "4600" || p == "orion") {
      mm.cpu_ = MipsCpu::kR4600;
    } else if (p == "4650") {
      mm.cpu_ = MipsCpu::kR4650;
    } else if (p == "6000" || p == "6k" || p == "6K") {
      mm.cpu_ = MipsCpu::kR6000;
    } else if (p == "8000") {
      mm.cpu_ = MipsCpu::kR8000;
    } else {
      mm.cpu_ = MipsCpu::kDefault;
    }
  }
  return mm;
}

bool MachineModel::IsRecognized(const RtlPatternAndNotes& insn) const {
  const RtlExpr& pat = insn.pattern;
  if (pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber || pat.op == RtlOp::kAsmInput ||
      pat.op == RtlOp::kAsmOperands || pat.op == RtlOp::kAddrVec || pat.op == RtlOp::kAddrDiffVec ||
      pat.op == RtlOp::kNote || pat.op == RtlOp::kUnknown) {
    return false;
  }
  if (ContainsAsmExpr(pat)) {
    return false;
  }
  // `config/mips/mips.md:1285-1486` (`divmod{si,di}4` / `udivmod{si,di}4` gated
  // on `optimize` and `div{si,di}3` / `mod{si,di}3` / `udiv{si,di}3` /
  // `umod{si,di}3` gated on `!optimize`, with `DI` variants additionally gated
  // on `TARGET_64BIT`): these 12 `PARALLEL` templates are the only
  // `optimize`-conditioned `define_insn`s in `mips.md`, and `sched.c:1374`
  // treats `recog_memoized(insn) < 0` as unit `-1`, cost `1`.
  if (pat.op == RtlOp::kParallel && !pat.children.empty()) {
    int div_set_count = 0;
    RtlMachineMode div_mode = RtlMachineMode::kVoid;
    for (const RtlExpr& ch : pat.children) {
      if (ch.op == RtlOp::kSet && ch.children.size() >= 2) {
        const RtlOp sop = ch.SetSrc().op;
        if (sop == RtlOp::kDiv || sop == RtlOp::kMod || sop == RtlOp::kUdiv ||
            sop == RtlOp::kUmod) {
          ++div_set_count;
          div_mode = ch.SetSrc().mode;
        }
      }
    }
    if (div_set_count == 1 &&
        (div_mode == RtlMachineMode::kSi || div_mode == RtlMachineMode::kDi)) {
      if (optimize_ != 0) {
        return false;
      }
      if (div_mode == RtlMachineMode::kDi && !target_64bit_) {
        return false;
      }
    } else if (div_set_count == 2 &&
               (div_mode == RtlMachineMode::kSi || div_mode == RtlMachineMode::kDi)) {
      if (optimize_ == 0) {
        return false;
      }
      if (div_mode == RtlMachineMode::kDi && !target_64bit_) {
        return false;
      }
    }
  }
  return true;
}

InsnType MachineModel::TypeOf(const RtlPatternAndNotes& insn, Phase phase) const {
  if (!IsRecognized(insn)) {
    return InsnType::kUnknown;
  }
  const RtlExpr& pat = insn.pattern;
  if (pat.op == RtlOp::kReturn) {
    return InsnType::kJump;
  }
  if (pat.op == RtlOp::kCall) {
    return InsnType::kCall;
  }
  if (pat.op == RtlOp::kSet && pat.children.size() >= 2) {
    return ClassifySetPattern(pat, phase);
  }
  if (pat.op == RtlOp::kParallel && !pat.children.empty()) {
    for (const RtlExpr& ch : pat.children) {
      if (ch.op == RtlOp::kReturn) {
        return InsnType::kJump;
      }
      if (IsCallPattern(ch)) {
        return InsnType::kCall;
      }
    }
    const RtlExpr& first = pat.children[0];
    if (first.op == RtlOp::kSet && first.children.size() >= 2) {
      if (first.SetDest().op == RtlOp::kMem && first.SetDest().mode == RtlMachineMode::kBlk &&
          first.SetSrc().op == RtlOp::kMem && first.SetSrc().mode == RtlMachineMode::kBlk) {
        // `movstrsi_internal3` (`mips.md:3662-3676`) places `(use (const_int 2))`
        // in the final `PARALLEL` element (`[7]`); `movstrsi_internal` /
        // `movstrsi_internal2` (`mips.md:3587-3660`) put alignment in `[6]`
        // (which may equal `2`) and split-kind `0`/`1` in `[7]` (`type = multi`).
        const RtlExpr& kind_op = pat.children.back();
        if (pat.children.size() >= 2 && kind_op.op == RtlOp::kUse && !kind_op.children.empty() &&
            kind_op.children[0].op == RtlOp::kConstInt && kind_op.children[0].int_val == 2) {
          return InsnType::kStore;
        }
        return InsnType::kMulti;
      }
      return ClassifySetPattern(first, phase);
    }
  }
  return InsnType::kUnknown;
}

RtlMachineMode MachineModel::AttrModeOf(const RtlPatternAndNotes& insn) const {
  const RtlExpr* set = SingleSetOf(insn.pattern);
  if (set == nullptr && insn.pattern.op == RtlOp::kParallel && !insn.pattern.children.empty() &&
      insn.pattern.children[0].op == RtlOp::kSet) {
    set = &insn.pattern.children[0];
  }
  if (set != nullptr && set->children.size() >= 2) {
    if (set->SetDest().mode != RtlMachineMode::kNone &&
        set->SetDest().mode != RtlMachineMode::kVoid) {
      return set->SetDest().mode;
    }
    return set->SetSrc().mode;
  }
  return RtlMachineMode::kNone;
}

UnitUse MachineModel::UnitOf(InsnType type, RtlMachineMode mode) const {
  UnitUse u;
  const bool is_r3000 = (cpu_ == MipsCpu::kR3000);
  const bool is_r4000 = (cpu_ == MipsCpu::kR4000);
  const bool is_r4600 = (cpu_ == MipsCpu::kR4600);
  const bool is_r4650 = (cpu_ == MipsCpu::kR4650);
  const bool is_r6000 = (cpu_ == MipsCpu::kR6000);

  switch (type) {
    case InsnType::kLoad:
      u.unit = kUnitMemory;
      u.simultaneity = 0;
      u.issue = 0;
      u.ready = (is_r3000 || is_r4600 || is_r4650) ? 2 : 3;
      // `insn-attrtab.c:1831-1891`: `memory_unit_blockage_range`:
      // `ready==3` -> `[1,1]`, `ready==2` -> `[1,2]`, `ready==1` -> `[1,3]`.
      u.min_blockage = 1;
      u.max_blockage = (u.ready == 3) ? 1 : 2;
      return u;
    case InsnType::kStore:
      u.unit = kUnitMemory;
      u.simultaneity = 0;
      u.issue = 0;
      u.ready = 1;
      u.min_blockage = 1;
      u.max_blockage = 3;
      return u;
    case InsnType::kXfer:
      u.unit = kUnitMemory;
      u.simultaneity = 0;
      u.issue = 0;
      u.ready = 2;
      u.min_blockage = 1;
      u.max_blockage = 2;
      return u;
    case InsnType::kHilo:
      u.unit = kUnitImuldiv;
      u.simultaneity = 0;
      u.ready = 1;
      u.issue = 3;
      u.min_blockage = 3;
      u.max_blockage = 69;
      return u;
    case InsnType::kImul:
      u.unit = kUnitImuldiv;
      u.simultaneity = 0;
      u.ready = is_r3000 ? 12 : (is_r4000 || is_r4600) ? 10 : is_r4650 ? 4 : 17;
      u.issue = u.ready;
      u.min_blockage = 3;
      u.max_blockage = 69;
      return u;
    case InsnType::kIdiv:
      u.unit = kUnitImuldiv;
      u.simultaneity = 0;
      u.ready = is_r3000 ? 35 : is_r4600 ? 42 : is_r4650 ? 36 : is_r4000 ? 69 : 38;
      u.issue = u.ready;
      u.min_blockage = 3;
      u.max_blockage = 69;
      return u;
    case InsnType::kFcmp:
      u.unit = kUnitAdder;
      u.simultaneity = 1;
      u.issue = 0;
      u.ready = (is_r3000 || is_r6000) ? 2 : 3;
      u.min_blockage = 1;
      u.max_blockage = 4;
      return u;
    case InsnType::kFadd:
      u.unit = kUnitAdder;
      u.simultaneity = 1;
      u.issue = 0;
      u.ready = is_r3000 ? 2 : is_r6000 ? 3 : 4;
      u.min_blockage = 1;
      u.max_blockage = 4;
      return u;
    case InsnType::kFabs:
    case InsnType::kFneg:
      u.unit = kUnitAdder;
      u.simultaneity = 1;
      u.issue = 0;
      u.ready = (is_r3000 || is_r4600 || is_r4650) ? 1 : 2;
      u.min_blockage = 1;
      u.max_blockage = 4;
      return u;
    case InsnType::kFmul:
      u.unit = kUnitMult;
      u.simultaneity = 1;
      u.issue = 0;
      if (mode == RtlMachineMode::kDf) {
        u.ready = is_r3000 ? 5 : is_r6000 ? 6 : 8;
      } else {
        u.ready = is_r3000 ? 4 : is_r6000 ? 5 : (is_r4600 || is_r4650) ? 8 : 7;
      }
      u.min_blockage = 4;
      u.max_blockage = 8;
      return u;
    case InsnType::kFdiv:
      u.unit = kUnitDivide;
      u.simultaneity = 1;
      u.issue = 0;
      if (mode == RtlMachineMode::kDf) {
        u.ready = is_r3000 ? 19 : is_r6000 ? 16 : (is_r4600 || is_r4650) ? 61 : 36;
      } else {
        u.ready = is_r3000 ? 12 : is_r6000 ? 15 : (is_r4600 || is_r4650) ? 32 : 23;
      }
      u.min_blockage = 12;
      u.max_blockage = 112;
      return u;
    case InsnType::kFsqrt:
      u.unit = kUnitDivide;
      u.simultaneity = 1;
      u.issue = 0;
      if (mode == RtlMachineMode::kDf) {
        u.ready = (is_r4600 || is_r4650) ? 60 : 112;
      } else {
        u.ready = (is_r4600 || is_r4650) ? 31 : 54;
      }
      u.min_blockage = 12;
      u.max_blockage = 112;
      return u;
    default:
      return u;
  }
}

int MachineModel::ResultReadyCost(const RtlPatternAndNotes& insn, Phase phase) const {
  if (!IsRecognized(insn)) {
    return 1;
  }
  const UnitUse u = UnitOf(TypeOf(insn, phase), AttrModeOf(insn));
  return std::max(1, u.ready);
}

int MachineModel::Blockage(const UnitUse& executing, const UnitUse& candidate) const {
  // Mirrors `genattrtab.c:1986-1996`:
  // - `simultaneity == 0`: `max(issue(E, C), ready(E) - (ready(C) - 1))` (floored at 1).
  // - `simultaneity == 1`: `filltime == 0`, so `max(issue(E, C), ready(E))`.
  const int eff_issue = std::max(1, executing.issue);
  if (executing.simultaneity != 0) {
    return std::max(eff_issue, executing.ready);
  }
  const int pipe = executing.ready - std::max(0, candidate.ready - 1);
  return std::max(eff_issue, pipe);
}

int MachineModel::MaxBlockage(int unit) const {
  // `insn-attrtab.c:6298-6302`.
  switch (unit) {
    case kUnitMemory:
      return 3;
    case kUnitImuldiv:
      return 69;
    case kUnitAdder:
      return 4;
    case kUnitMult:
      return 8;
    case kUnitDivide:
      return 112;
    default:
      return 1;
  }
}

bool MachineModel::CallUsed(int hard_regno) const {
  // Exact `CALL_USED_REGISTERS` (`config/mips/mips.h:1203-1210`).
  if (hard_regno < 0 || hard_regno >= kMipsFirstPseudoRegister) {
    return false;
  }
  return (hard_regno <= 15) || (hard_regno >= 24 && hard_regno <= 29) || (hard_regno == 31) ||
         (hard_regno >= 32 && hard_regno <= 51) || (hard_regno >= 64 && hard_regno <= 67);
}

int MachineModel::HardRegNRegs(int hard_regno, RtlMachineMode mode) const {
  // `config/mips/mips.h:1255-1258`.
  const int size = ModeByteSize(mode);
  if (size <= 0) {
    return 1;
  }
  const int unit_bytes = (hard_regno >= kMipsFpRegFirst && hard_regno <= kMipsFpRegLast)
                             ? (target_float64_ ? 8 : 4)
                             : (target_64bit_ ? 8 : 4);
  return std::max(1, (size + unit_bytes - 1) / unit_bytes);
}

// =============================================================================
// 2. RegFacts::FromCfg (deterministic, zero B4 sideband-presence branching)
// =============================================================================

namespace {

RegFacts BuildRegFactsFromFlowCfg(
    const RtlControlFlowGraph& cfg, const RtlControlFlowGraph& flow_cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>* parsed_blocks) {
  RegFacts facts;
  facts.frame_pointer_needed = cfg.sideband.frame_pointer_needed;
  facts.max_reg_num =
      std::max({kMipsFirstPseudoRegister, cfg.sideband.max_regno, flow_cfg.sideband.max_regno});

  for (const auto& [r, v] : flow_cfg.sideband.reg_n_sets) {
    facts.reg_n_sets[r] = v;
  }
  for (const auto& [r, v] : flow_cfg.sideband.reg_n_calls_crossed) {
    facts.reg_n_calls_crossed[r] = v;
  }
  for (const auto& [r, v] : flow_cfg.sideband.reg_live_length) {
    facts.reg_live_length[r] = v;
  }

  // Honor explicit sideband stats (including negative `reg_live_length` sentinels
  // per `sched.c:4946` and preserved pre-sched `reg_n_calls_crossed` / `reg_n_sets`).
  for (const auto& [r, v] : cfg.sideband.reg_n_sets) {
    if (v > 0) {
      facts.reg_n_sets[r] = v;
    }
  }
  for (const auto& [r, v] : cfg.sideband.reg_n_calls_crossed) {
    facts.reg_n_calls_crossed[r] = v;
  }
  for (const auto& [r, v] : cfg.sideband.reg_live_length) {
    if (v != 0) {
      facts.reg_live_length[r] = v;
    }
  }

  // Track `reg_basic_block[r] == REG_BLOCK_GLOBAL` (used in multiple blocks or live-in).
  absl::btree_map<int, int> seen_block;
  auto process_parsed = [&](size_t b, const RtlPatternAndNotes& pn) {
    auto record_reg = [&](const RtlExpr& e) {
      if (e.op == RtlOp::kReg) {
        const int r = e.RegNo();
        if (r >= facts.max_reg_num) {
          facts.max_reg_num = r + 1;
        }
        auto [it, inserted] = seen_block.emplace(r, static_cast<int>(b));
        if (!inserted && it->second != static_cast<int>(b)) {
          facts.reg_block_global.insert(r);
        }
      }
    };
    pn.pattern.Visit(record_reg);
    for (const RtlRegNote& note : pn.reg_notes) {
      note.datum.Visit(record_reg);
    }

    // `init_alias_analysis` (`sched.c:421-433`).
    const RtlExpr* set = SingleSetOf(pn.pattern);
    if (set != nullptr && set->SetDest().op == RtlOp::kReg &&
        set->SetDest().RegNo() >= kMipsFirstPseudoRegister) {
      const int regno = set->SetDest().RegNo();
      const int n_sets = facts.reg_n_sets.contains(regno) ? facts.reg_n_sets.at(regno) : 0;
      const RtlRegNote* chosen = nullptr;
      for (const RtlRegNote& note : pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegEqual && n_sets == 1) {
          chosen = &note;
          break;
        }
      }
      if (chosen == nullptr) {
        for (const RtlRegNote& note : pn.reg_notes) {
          if (note.kind == RtlMachineMode::kRegEquiv) {
            chosen = &note;
            break;
          }
        }
      }
      if (chosen != nullptr && chosen->datum.op != RtlOp::kExprList) {
        facts.reg_known_value[regno] = chosen->datum;
        if (chosen->kind == RtlMachineMode::kRegEquiv) {
          facts.reg_known_equiv_p.insert(regno);
        } else {
          facts.reg_known_equiv_p.erase(regno);
        }
      }
    }
  };

  for (size_t b = 0; b < cfg.rpo_blocks.size(); ++b) {
    const auto live_it = flow_cfg.sideband.basic_block_live_at_start.find(static_cast<int>(b));
    if (live_it != flow_cfg.sideband.basic_block_live_at_start.end()) {
      for (int r : live_it->second) {
        // Mirrors `flow.c:1200-1204`: pseudos live at entry of block 0 (as well
        // as registers live across block boundaries `b > 0`) receive
        // `reg_basic_block[r] = REG_BLOCK_GLOBAL`, so `sched.c:4962-4964` never
        // clears a positive `reg_n_calls_crossed[r]` to zero.
        if (b > 0 || r >= kMipsFirstPseudoRegister) {
          facts.reg_block_global.insert(r);
        }
      }
    }
    if (parsed_blocks != nullptr && b < parsed_blocks->size() &&
        (*parsed_blocks)[b].size() == cfg.rpo_blocks[b].instructions.size()) {
      for (const RtlPatternAndNotes& pn : (*parsed_blocks)[b]) {
        process_parsed(b, pn);
      }
    } else {
      for (const std::string& pat_str : cfg.rpo_blocks[b].instructions) {
        auto parsed = ParsePatternAndNotes(pat_str);
        if (!parsed.ok()) {
          continue;
        }
        process_parsed(b, *parsed);
      }
    }
  }

  return facts;
}

}  // namespace

RegFacts RegFacts::FromCfg(const RtlControlFlowGraph& cfg, const CompilationProfile& profile,
                           Phase phase) {
  // Derive uniform baseline liveness facts from the CFG without branching on whether
  // `cfg.sideband.basic_block_live_at_start` was pre-populated (resolving B4).
  RtlControlFlowGraph flow_cfg = cfg;
  ReconstructRtlLiveness(&flow_cfg, profile,
                         {.reload_completed = (phase == Phase::kSched2),
                          .update_reg_notes = false,
                          .preserve_phantom_pseudos = true});
  return BuildRegFactsFromFlowCfg(cfg, flow_cfg, /*parsed_blocks=*/nullptr);
}

RegFacts RegFacts::FromPrecomputedLiveness(
    const RtlControlFlowGraph& live_cfg,
    const std::vector<std::vector<RtlPatternAndNotes>>* parsed_blocks) {
  return BuildRegFactsFromFlowCfg(live_cfg, live_cfg, parsed_blocks);
}

// =============================================================================
// 3. Alias Analysis (`sched.c:370-882`, `rtlanal.c:76-183`)
// =============================================================================

namespace {

// Zero-copy canonicalization helper matching `sched.c:370-394` (`canon_rtx`):
// returns a reference directly to `x` or `facts.reg_known_value` whenever no
// new `PLUS` node needs to be synthesized (the 99.9% common case), storing a
// newly constructed node in `*owned` only when an operand actually changes.
const RtlExpr& CanonRtxRef(const RtlExpr& x, const RegFacts& facts, std::optional<RtlExpr>* owned) {
  if (facts.reg_known_value.empty()) {
    return x;
  }
  if (x.op == RtlOp::kReg && x.RegNo() >= kMipsFirstPseudoRegister &&
      x.RegNo() <= facts.max_reg_num) {
    const auto it = facts.reg_known_value.find(x.RegNo());
    if (it != facts.reg_known_value.end()) {
      return it->second;
    }
    return x;
  }
  if (x.op == RtlOp::kPlus && x.children.size() == 2) {
    std::optional<RtlExpr> o0;
    std::optional<RtlExpr> o1;
    const RtlExpr& x0 = CanonRtxRef(x.children[0], facts, &o0);
    const RtlExpr& x1 = CanonRtxRef(x.children[1], facts, &o1);
    if ((&x0 != &x.children[0] && x0 != x.children[0]) ||
        (&x1 != &x.children[1] && x1 != x.children[1])) {
      if (x0.op == RtlOp::kConstInt) {
        owned->emplace(PlusConstantForOutput(x1, x0.int_val));
        return **owned;
      }
      if (x1.op == RtlOp::kConstInt) {
        owned->emplace(PlusConstantForOutput(x0, x1.int_val));
        return **owned;
      }
      RtlExpr res = x;
      res.children[0] = o0.has_value() ? std::move(*o0) : x0;
      res.children[1] = o1.has_value() ? std::move(*o1) : x1;
      owned->emplace(std::move(res));
      return **owned;
    }
  }
  return x;
}

}  // namespace

RtlExpr CanonRtx(const RtlExpr& x, const RegFacts& facts) {
  std::optional<RtlExpr> owned;
  const RtlExpr& ref = CanonRtxRef(x, facts, &owned);
  return owned.has_value() ? std::move(*owned) : ref;
}

bool RtxEqualForMemrefP(const RtlExpr& x_in, const RtlExpr& y_in, const RegFacts& facts) {
  // Mirrors `sched.c:446-555`.
  std::optional<RtlExpr> owned_x;
  std::optional<RtlExpr> owned_y;
  const RtlExpr& x = CanonRtxRef(x_in, facts, &owned_x);
  const RtlExpr& y = CanonRtxRef(y_in, facts, &owned_y);

  if (x.op != y.op || x.mode != y.mode) {
    return false;
  }
  if (x.op == RtlOp::kReg) {
    return x.RegNo() == y.RegNo() && x.IsArgPointerReg() == y.IsArgPointerReg();
  }
  if (x.op == RtlOp::kLabelRef) {
    return x.str_val == y.str_val && x.int_val == y.int_val;
  }
  if (x.op == RtlOp::kSymbolRef) {
    return x.str_val == y.str_val;
  }
  if (x.op == RtlOp::kConstInt) {
    return x.int_val == y.int_val;
  }
  if (x.op == RtlOp::kConstDouble) {
    return x.int_val == y.int_val && x.int_val_high == y.int_val_high &&
           x.extra_ints == y.extra_ints;
  }
  if (IsCommutativeOp(x.op) && x.children.size() == 2 && y.children.size() == 2) {
    return (RtxEqualForMemrefP(x.children[0], y.children[0], facts) &&
            RtxEqualForMemrefP(x.children[1], y.children[1], facts)) ||
           (RtxEqualForMemrefP(x.children[0], y.children[1], facts) &&
            RtxEqualForMemrefP(x.children[1], y.children[0], facts));
  }
  if (x.int_val != y.int_val || x.int_val_high != y.int_val_high || x.str_val != y.str_val ||
      x.children.size() != y.children.size()) {
    return false;
  }
  for (size_t i = 0; i < x.children.size(); ++i) {
    if (!RtxEqualForMemrefP(x.children[i], y.children[i], facts)) {
      return false;
    }
  }
  return true;
}

bool RtxVariesP(const RtlExpr& x, const RegFacts& facts, Phase phase) {
  // Mirrors `rtlanal.c:76-116`:
  // - `MEM` always varies.
  // - `CONST`/`CONST_INT`/`CONST_DOUBLE`/`SYMBOL_REF`/`LABEL_REF` never vary.
  // - `REG` exempts ONLY `frame_pointer_rtx`, `hard_frame_pointer_rtx`, `arg_pointer_rtx`
  //   (`stack_pointer_rtx` `$sp` IS varying!).
  // - `LO_SUM` checks operand 1 ONLY (`rtlanal.c:104-107`).
  switch (x.op) {
    case RtlOp::kMem:
      return true;
    case RtlOp::kConst:
    case RtlOp::kConstInt:
    case RtlOp::kConstDouble:
    case RtlOp::kSymbolRef:
    case RtlOp::kLabelRef:
      return false;
    case RtlOp::kReg:
      return !(IsFramePointerRtx(x) || IsArgPointerRtx(x));
    case RtlOp::kLoSum:
      return x.children.size() >= 2 ? RtxVariesP(x.children[1], facts, phase) : false;
    default:
      for (size_t i = x.children.size(); i > 0; --i) {
        if (RtxVariesP(x.children[i - 1], facts, phase)) {
          return true;
        }
      }
      return false;
  }
}

bool RtxAddrVariesP(const RtlExpr& x, const RegFacts& facts, Phase phase) {
  // Mirrors `rtlanal.c:163-183`.
  if (x.op == RtlOp::kMem) {
    if (x.mode == RtlMachineMode::kBlk) {
      return true;
    }
    return !x.children.empty() && RtxVariesP(x.children[0], facts, phase);
  }
  for (size_t i = x.children.size(); i > 0; --i) {
    if (RtxAddrVariesP(x.children[i - 1], facts, phase)) {
      return true;
    }
  }
  return false;
}

bool MemrefsConflictP(int xsize, const RtlExpr& x_in, int ysize, const RtlExpr& y_in, int64_t c,
                      const RegFacts& facts, Phase phase) {
  // Mirrors `sched.c:614-783` verbatim (including exact swap-without-negating-`c` at
  // `sched.c:636-643`, `MULT` division at `sched.c:727-750`, and `CONST` unwrapping gated on
  // `CONSTANT_P(x)` at `sched.c:753-774`).
  std::optional<RtlExpr> owned_x;
  std::optional<RtlExpr> owned_y;
  const RtlExpr* px = (x_in.op == RtlOp::kHigh && !x_in.children.empty()) ? &x_in.children[0]
                      : (x_in.op == RtlOp::kLoSum && x_in.children.size() >= 2)
                          ? &x_in.children[1]
                          : &CanonRtxRef(x_in, facts, &owned_x);
  const RtlExpr* py = (y_in.op == RtlOp::kHigh && !y_in.children.empty()) ? &y_in.children[0]
                      : (y_in.op == RtlOp::kLoSum && y_in.children.size() >= 2)
                          ? &y_in.children[1]
                          : &CanonRtxRef(y_in, facts, &owned_y);

  auto overlap = [&](int xs, int ys, int64_t off) -> bool {
    return xs == 0 || ys == 0 || (off >= 0 && xs > off) || (off < 0 && ys + off > 0);
  };

  if (RtxEqualForMemrefP(*px, *py, facts)) {
    return overlap(xsize, ysize, c);
  }

  // `sched.c:636-643`: intentionally leaves `c` unchanged when swapping `x` and `y`!
  if (IsStackOrFramePointerRtx(*py)) {
    std::swap(px, py);
    std::swap(xsize, ysize);
  }

  const RtlExpr& x = *px;
  const RtlExpr& y = *py;

  if (IsStackOrFramePointerRtx(x)) {
    if (IsConstantP(y)) {
      return false;
    }
    if (y.op == RtlOp::kPlus && y.children.size() == 2) {
      std::optional<RtlExpr> oy0;
      std::optional<RtlExpr> oy1;
      const RtlExpr& y0 = CanonRtxRef(y.children[0], facts, &oy0);
      const RtlExpr& y1 = CanonRtxRef(y.children[1], facts, &oy1);
      if (RtxEqualForMemrefP(y0, x, facts) && y1.op == RtlOp::kConstInt) {
        return overlap(xsize, ysize, c + y1.int_val);
      }
      if (IsConstantP(y0)) {
        return false;
      }
    }
    return true;
  }

  if (x.op == RtlOp::kPlus && x.children.size() == 2) {
    const RtlExpr& x0 = x.children[0];
    const RtlExpr& x1 = x.children[1];
    if (y.op == RtlOp::kPlus && y.children.size() == 2) {
      const RtlExpr& y0 = y.children[0];
      const RtlExpr& y1 = y.children[1];
      if (RtxEqualForMemrefP(x1, y1, facts)) {
        return MemrefsConflictP(xsize, x0, ysize, y0, c, facts, phase);
      }
      if (RtxEqualForMemrefP(x0, y0, facts)) {
        return MemrefsConflictP(xsize, x1, ysize, y1, c, facts, phase);
      }
      if (x1.op == RtlOp::kConstInt) {
        if (y1.op == RtlOp::kConstInt) {
          return MemrefsConflictP(xsize, x0, ysize, y0, c - x1.int_val + y1.int_val, facts, phase);
        }
        return MemrefsConflictP(xsize, x0, ysize, y, c - x1.int_val, facts, phase);
      }
      if (y1.op == RtlOp::kConstInt) {
        return MemrefsConflictP(xsize, x, ysize, y0, c + y1.int_val, facts, phase);
      }
      const auto sx = FindSymbolicTerm(x);
      if (!sx.has_value()) {
        return true;
      }
      const auto sy = FindSymbolicTerm(y);
      if (!sy.has_value()) {
        return true;
      }
      return RtxEqualForMemrefP(*sx, *sy, facts);
    }
    if (x1.op == RtlOp::kConstInt) {
      return MemrefsConflictP(xsize, x0, ysize, y, c - x1.int_val, facts, phase);
    }
  } else if (y.op == RtlOp::kPlus && y.children.size() == 2) {
    const RtlExpr& y0 = y.children[0];
    const RtlExpr& y1 = y.children[1];
    if (y1.op == RtlOp::kConstInt) {
      return MemrefsConflictP(xsize, x, ysize, y0, c + y1.int_val, facts, phase);
    }
    return true;
  }

  // `sched.c:724-751`: `MULT` case.
  if (x.op == RtlOp::kMult && y.op == RtlOp::kMult && x.children.size() == 2 &&
      y.children.size() == 2) {
    std::optional<RtlExpr> ox1;
    std::optional<RtlExpr> oy1;
    const RtlExpr& x1 = CanonRtxRef(x.children[1], facts, &ox1);
    const RtlExpr& y1 = CanonRtxRef(y.children[1], facts, &oy1);
    if (!RtxEqualForMemrefP(x1, y1, facts)) {
      return true;
    }
    std::optional<RtlExpr> ox0;
    std::optional<RtlExpr> oy0;
    const RtlExpr& x0 = CanonRtxRef(x.children[0], facts, &ox0);
    const RtlExpr& y0 = CanonRtxRef(y.children[0], facts, &oy0);
    if (RtxEqualForMemrefP(x0, y0, facts)) {
      return overlap(xsize, ysize, c);
    }
    if (x1.op != RtlOp::kConstInt || x1.int_val == 0) {
      return true;
    }
    return MemrefsConflictP(static_cast<int>(xsize / x1.int_val), x0,
                            static_cast<int>(ysize / x1.int_val), y0, c / x1.int_val, facts, phase);
  }

  // `sched.c:753-781`: entered strictly when `CONSTANT_P(x)`.
  if (IsConstantP(x)) {
    if (x.op == RtlOp::kConstInt && y.op == RtlOp::kConstInt) {
      return overlap(xsize, ysize, c + (y.int_val - x.int_val));
    }
    if (x.op == RtlOp::kConst && !x.children.empty()) {
      std::optional<RtlExpr> ocx;
      const RtlExpr& cx = CanonRtxRef(x.children[0], facts, &ocx);
      if (y.op == RtlOp::kConst && !y.children.empty()) {
        std::optional<RtlExpr> ocy;
        return MemrefsConflictP(xsize, cx, ysize, CanonRtxRef(y.children[0], facts, &ocy), c, facts,
                                phase);
      }
      return MemrefsConflictP(xsize, cx, ysize, y, c, facts, phase);
    }
    if (y.op == RtlOp::kConst && !y.children.empty()) {
      std::optional<RtlExpr> ocy;
      return MemrefsConflictP(xsize, x, ysize, CanonRtxRef(y.children[0], facts, &ocy), c, facts,
                              phase);
    }
    if (IsConstantP(y)) {
      return RtxEqualForMemrefP(x, y, facts) && overlap(xsize, ysize, c);
    }
    return true;
  }
  return true;
}

bool ReadDependence(const RtlExpr& r1_mem, const RtlExpr& r2_mem) {
  return r1_mem.flags.volatil && r2_mem.flags.volatil;  // `sched.c:807-812`
}

namespace {

bool BaseMemDependence(const RtlExpr& mem, const RtlExpr& x, const RegFacts& facts, Phase phase) {
  if (x.flags.volatil && mem.flags.volatil) {
    return true;
  }
  if (mem.children.empty() || x.children.empty()) {
    return true;
  }
  if (!MemrefsConflictP(ModeByteSize(mem.mode), mem.children[0], ModeByteSize(x.mode),
                        x.children[0], 0, facts, phase)) {
    return false;
  }
  const bool mem_varies = RtxAddrVariesP(mem, facts, phase);
  const bool x_varies = RtxAddrVariesP(x, facts, phase);
  if (mem.flags.in_struct && mem_varies && mem.mode != RtlMachineMode::kQi && !x.flags.in_struct &&
      !x_varies) {
    return false;
  }
  if (x.flags.in_struct && x_varies && x.mode != RtlMachineMode::kQi && !mem.flags.in_struct &&
      !mem_varies) {
    return false;
  }
  return true;
}

}  // namespace

bool TrueDependence(const RtlExpr& write_mem, const RtlExpr& read_mem, const RegFacts& facts,
                    Phase phase) {
  // `sched.c:817-840`
  if (read_mem.flags.unchanging && !write_mem.flags.unchanging) {
    return false;
  }
  return BaseMemDependence(write_mem, read_mem, facts, phase);
}

bool AntiDependence(const RtlExpr& read_mem, const RtlExpr& write_mem, const RegFacts& facts,
                    Phase phase) {
  // `sched.c:845-864`
  if (read_mem.flags.unchanging) {
    return false;
  }
  return BaseMemDependence(read_mem, write_mem, facts, phase);
}

bool OutputDependence(const RtlExpr& w1_mem, const RtlExpr& w2_mem, const RegFacts& facts,
                      Phase phase) {
  // `sched.c:869-882`
  return BaseMemDependence(w1_mem, w2_mem, facts, phase);
}

// =============================================================================
// 4. Analyze (`sched.c:891-954, 1614-2273`)
// =============================================================================

namespace {

class DepAnalyzer {
 public:
  DepAnalyzer(absl::Span<const Insn> block, const RegFacts& facts, const MachineModel& mm,
              Phase phase, bool enable_pending_list_flush_cap = true)
      : facts_(facts),
        mm_(mm),
        phase_(phase),
        enable_pending_list_flush_cap_(enable_pending_list_flush_cap),
        n_(static_cast<int>(block.size())),
        max_reg_(std::max(kMipsFirstPseudoRegister, facts.max_reg_num)),
        reg_last_uses_(static_cast<size_t>(max_reg_)),
        reg_last_sets_(static_cast<size_t>(max_reg_), -1),
        link_stamp_(block.size(), 0),
        link_pos_(block.size(), -1),
        sched_before_next_call_stamp_(block.size(), 0) {
    owned_ptrs_.resize(block.size());
    for (size_t i = 0; i < block.size(); ++i) {
      owned_ptrs_[i] = &block[i];
    }
    graph_.log_links.resize(block.size());
    graph_.sched_group_p.assign(block.size(), false);
  }

  DepAnalyzer(absl::Span<const Insn* const> block_ptrs, const RegFacts& facts,
              const MachineModel& mm, Phase phase, bool enable_pending_list_flush_cap = true)
      : block_ptrs_(block_ptrs),
        facts_(facts),
        mm_(mm),
        phase_(phase),
        enable_pending_list_flush_cap_(enable_pending_list_flush_cap),
        n_(static_cast<int>(block_ptrs.size())),
        max_reg_(std::max(kMipsFirstPseudoRegister, facts.max_reg_num)),
        reg_last_uses_(static_cast<size_t>(max_reg_)),
        reg_last_sets_(static_cast<size_t>(max_reg_), -1),
        link_stamp_(block_ptrs.size(), 0),
        link_pos_(block_ptrs.size(), -1),
        sched_before_next_call_stamp_(block_ptrs.size(), 0) {
    graph_.log_links.resize(block_ptrs.size());
    graph_.sched_group_p.assign(block_ptrs.size(), false);
  }

  DepGraph Run() {
    last_call_idx_ = -1;
    for (int idx = n_ - 1; idx >= 0; --idx) {
      if (InsnAt(idx).kind == Insn::Kind::kCall) {
        last_call_idx_ = idx;
        break;
      }
    }
    if (phase_ == Phase::kSched1) {
      SeedPreSched1FlowLogLinks();
    }
    for (int idx = 0; idx < n_; ++idx) {
      cur_link_owner_ = idx;
      ++cur_link_stamp_;
      const auto& seeded = graph_.log_links[static_cast<size_t>(idx)];
      for (size_t k = 0; k < seeded.size(); ++k) {
        const int t = seeded[k].target;
        if (t >= 0 && t < n_) {
          link_stamp_[static_cast<size_t>(t)] = cur_link_stamp_;
          link_pos_[static_cast<size_t>(t)] = static_cast<int>(k);
        }
      }
      const Insn& insn = InsnAt(idx);
      const bool has_loop_notes = !insn.leading_loop_notes.empty();
      if (insn.kind == Insn::Kind::kInsn || insn.kind == Insn::Kind::kJump) {
        AnalyzeInsn(insn.pn.pattern, idx, has_loop_notes);
      } else {
        // `CALL_INSN` (`sched.c:2183-2263`):
        // 1. `SETJMP` or `call_used_regs` clobbers (`sched.c:2201-2234`).
        if (insn.setjmp_follows) {
          for (int r = 0; r < max_reg_; ++r) {
            auto& uses = reg_last_uses_[static_cast<size_t>(r)];
            for (auto it = uses.rbegin(); it != uses.rend(); ++it) {
              AddDependence(idx, *it, DepKind::kAnti);
            }
            uses.clear();
            if (reg_last_sets_[static_cast<size_t>(r)] >= 0) {
              // `sched.c:2211`: TRUE dependence `0`!
              AddDependence(idx, reg_last_sets_[static_cast<size_t>(r)], DepKind::kTrue);
            }
          }
          reg_pending_sets_all_ = true;
        } else {
          for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
            if (mm_.CallUsed(r)) {
              auto& uses = reg_last_uses_[static_cast<size_t>(r)];
              for (auto it = uses.rbegin(); it != uses.rend(); ++it) {
                AddDependence(idx, *it, DepKind::kAnti);
              }
              uses.clear();
              if (reg_last_sets_[static_cast<size_t>(r)] >= 0) {
                AddDependence(idx, reg_last_sets_[static_cast<size_t>(r)], DepKind::kAnti);
              }
              reg_pending_sets_.push_back(r);
            }
          }
        }

        // 2. Flush `sched_before_next_call` (`sched.c:2238-2244`).
        for (auto it = sched_before_next_call_.rbegin(); it != sched_before_next_call_.rend();
             ++it) {
          AddDependence(idx, *it, DepKind::kAnti);
        }
        sched_before_next_call_.clear();
        ++cur_sched_before_next_call_stamp_;

        // 3. `sched_analyze_insn` BEFORE `last_function_call = insn` (`sched.c:2246`).
        AnalyzeInsn(insn.pn.pattern, idx, has_loop_notes);

        // 4. Flush pending memory if `!CONST_CALL_P(insn)` (`sched.c:2251-2257`).
        if (!insn.is_const_call) {
          FlushPendingLists(idx);
        }

        // 5. Update `last_function_call` (`sched.c:2261`).
        last_function_call_ = idx;
      }
    }
    for (auto& links : graph_.log_links) {
      std::reverse(links.begin(), links.end());
    }
    return std::move(graph_);
  }

 private:
  const Insn& InsnAt(int idx) const {
    return owned_ptrs_.empty() ? *block_ptrs_[static_cast<size_t>(idx)]
                               : *owned_ptrs_[static_cast<size_t>(idx)];
  }

  static bool HasAsmOperands(const RtlExpr& pat) {
    if (pat.op == RtlOp::kAsmOperands) {
      return true;
    }
    if (pat.op == RtlOp::kSet && pat.children.size() >= 2 &&
        pat.SetSrc().op == RtlOp::kAsmOperands) {
      return true;
    }
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pat.children) {
        if (HasAsmOperands(ch)) {
          return true;
        }
      }
    }
    return false;
  }

  // Mirrors `flow.c:1575-1638, 1907-2092, 2337-2675` (`propagate_block` /
  // `mark_set_1` / `mark_used_regs`): pre-`sched1` insns retain `flow`-built
  // `VOIDmode` (`kTrue`) `LOG_LINKS` into `sched_analyze` (`sched.c:937-945`).
  // In particular, partial-register writes (`STRICT_LOW_PART`, `ZERO_EXTRACT`,
  // `SIGN_EXTRACT`, or `SUBREG` with `REG_SIZE(inner) > REG_SIZE(subreg)`,
  // `regs.h:29-30`) mark the destination register as used, creating `kTrue`
  // links between sequential partial sets that `add_dependence(...,
  // REG_DEP_OUTPUT)` preserves.
  void SeedPreSched1FlowLogLinks() {
    if (n_ <= 1) {
      return;
    }
    const auto reg_size_words = [this](RtlMachineMode mode) -> int {
      return RegSizeWords(mode, mm_);
    };
    const auto is_flow_ignored_reg = [](const RtlExpr& reg) -> bool {
      if (reg.IsArgPointerReg()) {
        return true;
      }
      const int r = reg.RegNo();
      // Ignore `r <= 0` (`ARG_POINTER_REGNUM == GP_REG_FIRST == 0`,
      // `fixed_regs[0] == 1`; `flow.c:1982, 2432, 2617`).
      return r <= 0 || r == kMipsFramePointerRegno || r == kMipsStackPointerRegno;
    };

    int cap = max_reg_;
    std::vector<int> reg_next_use(static_cast<size_t>(cap), -1);
    std::vector<uint8_t> live(static_cast<size_t>(cap), 0);
    const auto ensure_cap = [&](int r) {
      if (r >= cap) {
        cap = r + 1;
        reg_next_use.resize(static_cast<size_t>(cap), -1);
        live.resize(static_cast<size_t>(cap), 0);
      }
    };

    std::vector<int> dead_here;
    std::vector<int> live_here;
    for (int idx = n_ - 1; idx >= 0; --idx) {
      const Insn& insn = InsnAt(idx);
      dead_here.clear();
      live_here.clear();

      auto mark_set_1 = [&](const RtlExpr& x) {
        if (x.children.empty()) {
          return;
        }
        const RtlExpr* dest = &x.children[0];
        while ((dest->op == RtlOp::kSubreg || dest->op == RtlOp::kZeroExtract ||
                dest->op == RtlOp::kSignExtract || dest->op == RtlOp::kStrictLowPart) &&
               !dest->children.empty()) {
          dest = &dest->children[0];
        }
        if (dest->op != RtlOp::kReg || is_flow_ignored_reg(*dest)) {
          return;
        }
        const int r = dest->RegNo();
        if (r < kMipsFirstPseudoRegister) {
          const int nr = std::max(1, mm_.HardRegNRegs(r, dest->mode));
          ensure_cap(r + nr - 1);
          const int y = reg_next_use[static_cast<size_t>(r)];
          bool all_needed = true;
          for (int k = 0; k < nr; ++k) {
            all_needed = all_needed && (live[static_cast<size_t>(r + k)] != 0);
            reg_next_use[static_cast<size_t>(r + k)] = -1;
            dead_here.push_back(r + k);
          }
          if (all_needed && y > idx && !insn.created_by_sched1_split &&
              !InsnAt(y).created_by_sched1_split && !HasAsmOperands(InsnAt(y).pn.pattern) &&
              !HasLink(y, idx)) {
            graph_.log_links[static_cast<size_t>(y)].push_back(
                Link{.target = idx, .kind = DepKind::kTrue});
          }
        } else {
          ensure_cap(r);
          const int y = reg_next_use[static_cast<size_t>(r)];
          const bool needed = (live[static_cast<size_t>(r)] != 0);
          reg_next_use[static_cast<size_t>(r)] = -1;
          dead_here.push_back(r);
          if (needed && y > idx && !insn.created_by_sched1_split &&
              !InsnAt(y).created_by_sched1_split && !HasLink(y, idx)) {
            graph_.log_links[static_cast<size_t>(y)].push_back(
                Link{.target = idx, .kind = DepKind::kTrue});
          }
        }
      };

      const RtlExpr& pat = insn.pn.pattern;
      if (pat.op == RtlOp::kSet || pat.op == RtlOp::kClobber) {
        mark_set_1(pat);
      } else if (pat.op == RtlOp::kParallel) {
        for (size_t i = pat.children.size(); i > 0; --i) {
          const RtlExpr& ch = pat.children[i - 1];
          if (ch.op == RtlOp::kSet || ch.op == RtlOp::kClobber) {
            mark_set_1(ch);
          }
        }
      }

      auto mark_used = [&](const auto& self, const RtlExpr& x) -> void {
        switch (x.op) {
          case RtlOp::kLabelRef:
          case RtlOp::kSymbolRef:
          case RtlOp::kConstInt:
          case RtlOp::kConst:
          case RtlOp::kConstDouble:
          case RtlOp::kPc:
          case RtlOp::kAsmInput:
            return;
          case RtlOp::kClobber:
            if (!x.children.empty() && x.children[0].op == RtlOp::kMem &&
                !x.children[0].children.empty()) {
              self(self, x.children[0].children[0]);
            }
            return;
          case RtlOp::kSubreg:
            if (!x.children.empty()) {
              self(self, x.children[0]);
            }
            return;
          case RtlOp::kReg: {
            if (is_flow_ignored_reg(x)) {
              return;
            }
            const int r = x.RegNo();
            if (r < kMipsFirstPseudoRegister) {
              const int nr = std::max(1, mm_.HardRegNRegs(r, x.mode));
              ensure_cap(r + nr - 1);
              reg_next_use[static_cast<size_t>(r)] = idx;
              for (int k = 0; k < nr; ++k) {
                live_here.push_back(r + k);
              }
            } else {
              ensure_cap(r);
              reg_next_use[static_cast<size_t>(r)] = idx;
              live_here.push_back(r);
            }
            return;
          }
          case RtlOp::kSet: {
            if (x.children.size() < 2) {
              return;
            }
            const RtlExpr* testreg = &x.children[0];
            if (testreg->op == RtlOp::kMem) {
              if (!testreg->children.empty()) {
                self(self, testreg->children[0]);
              }
              self(self, x.children[1]);
              return;
            }
            bool mark_dest = false;
            while ((testreg->op == RtlOp::kStrictLowPart || testreg->op == RtlOp::kZeroExtract ||
                    testreg->op == RtlOp::kSignExtract || testreg->op == RtlOp::kSubreg) &&
                   !testreg->children.empty()) {
              if (testreg->op == RtlOp::kSubreg &&
                  !(reg_size_words(testreg->children[0].mode) > reg_size_words(testreg->mode))) {
                // Single-word subreg write does not read the old register value (`flow.c:2599`).
              } else {
                mark_dest = true;
              }
              testreg = &testreg->children[0];
            }
            if (testreg->op == RtlOp::kReg && !testreg->IsArgPointerReg() && testreg->RegNo() > 0 &&
                testreg->RegNo() != kMipsFramePointerRegno) {
              self(self, x.children[1]);
              if (mark_dest) {
                self(self, x.children[0]);
              }
              return;
            }
            break;
          }
          default:
            break;
        }
        if (IsVectorFormattedOp(x.op)) {
          for (const RtlExpr& ch : x.children) {
            self(self, ch);
          }
        } else {
          for (size_t i = x.children.size(); i > 0; --i) {
            self(self, x.children[i - 1]);
          }
        }
      };

      mark_used(mark_used, pat);
      if (insn.kind == Insn::Kind::kCall) {
        for (const RtlExpr& fu : insn.pn.call_fusage) {
          if (fu.op == RtlOp::kUse && !fu.children.empty()) {
            mark_used(mark_used, fu.children[0]);
          }
        }
        for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
          if (mm_.CallUsed(r)) {
            dead_here.push_back(r);
          }
        }
      }
      for (int r : dead_here) {
        live[static_cast<size_t>(r)] = 0;
      }
      for (int r : live_here) {
        live[static_cast<size_t>(r)] = 1;
      }
    }
  }

  void EnsureRegCapacity(int regno) {
    if (regno >= max_reg_) {
      max_reg_ = regno + 1;
      reg_last_uses_.resize(static_cast<size_t>(max_reg_));
      reg_last_sets_.resize(static_cast<size_t>(max_reg_), -1);
    }
  }

  bool HasLink(int insn_idx, int elem_idx) const {
    if (insn_idx == cur_link_owner_ && elem_idx >= 0 && elem_idx < n_) {
      return link_stamp_[static_cast<size_t>(elem_idx)] == cur_link_stamp_;
    }
    for (const Link& l : graph_.log_links[static_cast<size_t>(insn_idx)]) {
      if (l.target == elem_idx) {
        return true;
      }
    }
    return false;
  }

  void AddDependence(int insn_idx, int elem_idx, DepKind dep_type) {
    // Mirrors `sched.c:891-954`.
    if (insn_idx == elem_idx || elem_idx < 0) {
      return;
    }
    int next = elem_idx + 1;
    if (next < n_ && graph_.sched_group_p[static_cast<size_t>(next)]) {
      while (next + 1 < n_ && graph_.sched_group_p[static_cast<size_t>(next + 1)]) {
        ++next;
      }
      if (insn_idx == next) {
        return;
      }
      elem_idx = next;
    }
    auto& links = graph_.log_links[static_cast<size_t>(insn_idx)];
    if (insn_idx == cur_link_owner_ && elem_idx >= 0 && elem_idx < n_) {
      if (link_stamp_[static_cast<size_t>(elem_idx)] == cur_link_stamp_) {
        Link& l = links[static_cast<size_t>(link_pos_[static_cast<size_t>(elem_idx)])];
        if (static_cast<int>(dep_type) < static_cast<int>(l.kind)) {
          l.kind = dep_type;
        }
        return;
      }
      link_stamp_[static_cast<size_t>(elem_idx)] = cur_link_stamp_;
      link_pos_[static_cast<size_t>(elem_idx)] = static_cast<int>(links.size());
      links.push_back(Link{.target = elem_idx, .kind = dep_type});
      return;
    }
    for (Link& l : links) {
      if (l.target == elem_idx) {
        if (static_cast<int>(dep_type) < static_cast<int>(l.kind)) {
          l.kind = dep_type;
        }
        return;
      }
    }
    // Appended during `Run()` and reversed once at the end to match exact GCC
    // prepend order (`sched.c:948-953`) in O(1) amortized time.
    links.push_back(Link{.target = elem_idx, .kind = dep_type});
  }

  void AddSchedBeforeNextCall(int elem_idx) {
    // Mirrors `add_dependence(sched_before_next_call, insn, REG_DEP_ANTI)` (prepend, dedupe);
    // stored in append order and flushed in reverse to match exact prepend order in O(1).
    if (elem_idx < 0 || elem_idx >= n_) {
      return;
    }
    if (sched_before_next_call_stamp_[static_cast<size_t>(elem_idx)] ==
        cur_sched_before_next_call_stamp_) {
      return;
    }
    sched_before_next_call_stamp_[static_cast<size_t>(elem_idx)] =
        cur_sched_before_next_call_stamp_;
    sched_before_next_call_.push_back(elem_idx);
  }

  void FlushPendingLists(int insn_idx) {
    // Mirrors `sched.c:1614-1653`.
    for (auto it = pending_reads_.rbegin(); it != pending_reads_.rend(); ++it) {
      AddDependence(insn_idx, it->first, DepKind::kAnti);
    }
    pending_reads_.clear();
    for (auto it = pending_writes_.rbegin(); it != pending_writes_.rend(); ++it) {
      AddDependence(insn_idx, it->first, DepKind::kAnti);
    }
    pending_writes_.clear();
    pending_lists_length_ = 0;
    if (last_pending_memory_flush_ >= 0) {
      AddDependence(insn_idx, last_pending_memory_flush_, DepKind::kAnti);
    }
    last_pending_memory_flush_ = insn_idx;
  }

  void Analyze1(const RtlExpr& x, int insn_idx) {
    // Mirrors `sched.c:1659-1792` (`sched_analyze_1`).
    if (x.children.empty()) {
      return;
    }
    const RtlExpr* dest = &x.children[0];
    while (dest->op == RtlOp::kStrictLowPart || dest->op == RtlOp::kSubreg ||
           dest->op == RtlOp::kZeroExtract || dest->op == RtlOp::kSignExtract) {
      if (dest->op == RtlOp::kZeroExtract || dest->op == RtlOp::kSignExtract) {
        if (dest->children.size() >= 2) {
          Analyze2(dest->children[1], insn_idx);
        }
        if (dest->children.size() >= 3) {
          Analyze2(dest->children[2], insn_idx);
        }
      }
      if (dest->children.empty()) {
        return;
      }
      dest = &dest->children[0];
    }

    if (dest->op == RtlOp::kReg) {
      const int regno = dest->RegNo();
      if (regno < 0) {
        return;
      }
      if (regno < kMipsFirstPseudoRegister) {
        int i = mm_.HardRegNRegs(regno, dest->mode);
        while (--i >= 0) {
          const int r = regno + i;
          EnsureRegCapacity(r);
          auto& uses = reg_last_uses_[static_cast<size_t>(r)];
          for (auto it = uses.rbegin(); it != uses.rend(); ++it) {
            AddDependence(insn_idx, *it, DepKind::kAnti);
          }
          uses.clear();
          if (reg_last_sets_[static_cast<size_t>(r)] >= 0) {
            AddDependence(insn_idx, reg_last_sets_[static_cast<size_t>(r)], DepKind::kOutput);
          }
          reg_pending_sets_.push_back(r);
          // Reproduces exact GCC 2.7.2 bug at `sched.c:1704`: indexes `call_used_regs[i]`
          // by word offset `i` instead of `regno + i` (hitting `call_used_regs[0] == 1` on MIPS)!
          if (mm_.CallUsed(i) && last_function_call_ >= 0) {
            AddDependence(insn_idx, last_function_call_, DepKind::kAnti);
          }
        }
      } else {
        EnsureRegCapacity(regno);
        auto& uses = reg_last_uses_[static_cast<size_t>(regno)];
        for (auto it = uses.rbegin(); it != uses.rend(); ++it) {
          AddDependence(insn_idx, *it, DepKind::kAnti);
        }
        uses.clear();
        if (reg_last_sets_[static_cast<size_t>(regno)] >= 0) {
          AddDependence(insn_idx, reg_last_sets_[static_cast<size_t>(regno)], DepKind::kOutput);
        }
        reg_pending_sets_.push_back(regno);
        if (phase_ == Phase::kSched1 && !facts_.reg_known_equiv_p.empty() &&
            facts_.reg_known_equiv_p.contains(regno)) {
          const auto kv = facts_.reg_known_value.find(regno);
          if (kv != facts_.reg_known_value.end() && kv->second.op == RtlOp::kMem &&
              !kv->second.children.empty()) {
            Analyze2(kv->second.children[0], insn_idx);
          }
        }
        if (last_function_call_ >= 0) {
          const auto cc_it = facts_.reg_n_calls_crossed.find(regno);
          const int calls_crossed = (cc_it != facts_.reg_n_calls_crossed.end()) ? cc_it->second : 0;
          if (calls_crossed == 0) {
            AddDependence(insn_idx, last_function_call_, DepKind::kAnti);
          }
        }
      }
    } else if (dest->op == RtlOp::kMem) {
      if (enable_pending_list_flush_cap_ && pending_lists_length_ > 32) {
        FlushPendingLists(insn_idx);
      } else {
        for (auto it = pending_reads_.rbegin(); it != pending_reads_.rend(); ++it) {
          if (!HasLink(insn_idx, it->first) && AntiDependence(*it->second, *dest, facts_, phase_)) {
            AddDependence(insn_idx, it->first, DepKind::kAnti);
          }
        }
        for (auto it = pending_writes_.rbegin(); it != pending_writes_.rend(); ++it) {
          if (!HasLink(insn_idx, it->first) &&
              OutputDependence(*it->second, *dest, facts_, phase_)) {
            AddDependence(insn_idx, it->first, DepKind::kOutput);
          }
        }
        if (last_pending_memory_flush_ >= 0) {
          AddDependence(insn_idx, last_pending_memory_flush_, DepKind::kAnti);
        }
        pending_writes_.push_back({insn_idx, dest});
        ++pending_lists_length_;
      }
      if (!dest->children.empty()) {
        Analyze2(dest->children[0], insn_idx);
      }
    }

    if (x.op == RtlOp::kSet && x.children.size() >= 2) {
      Analyze2(x.SetSrc(), insn_idx);
    }
  }

  void Analyze2(const RtlExpr& x, int insn_idx) {
    // Mirrors `sched.c:1797-2012` (`sched_analyze_2`).
    switch (x.op) {
      case RtlOp::kConstInt:
      case RtlOp::kConstDouble:
      case RtlOp::kSymbolRef:
      case RtlOp::kConst:
      case RtlOp::kLabelRef:
        return;
      case RtlOp::kReg: {
        const int regno = x.RegNo();
        if (regno < 0) {
          return;
        }
        if (regno < kMipsFirstPseudoRegister) {
          int i = mm_.HardRegNRegs(regno, x.mode);
          while (--i >= 0) {
            const int r = regno + i;
            EnsureRegCapacity(r);
            reg_last_uses_[static_cast<size_t>(r)].push_back(insn_idx);
            if (reg_last_sets_[static_cast<size_t>(r)] >= 0) {
              AddDependence(insn_idx, reg_last_sets_[static_cast<size_t>(r)], DepKind::kTrue);
            }
            if (mm_.CallUsed(r) && last_function_call_ >= 0) {
              AddDependence(insn_idx, last_function_call_, DepKind::kAnti);
            }
          }
        } else {
          EnsureRegCapacity(regno);
          reg_last_uses_[static_cast<size_t>(regno)].push_back(insn_idx);
          if (reg_last_sets_[static_cast<size_t>(regno)] >= 0) {
            AddDependence(insn_idx, reg_last_sets_[static_cast<size_t>(regno)], DepKind::kTrue);
          }
          if (phase_ == Phase::kSched1 && !facts_.reg_known_equiv_p.empty() &&
              facts_.reg_known_equiv_p.contains(regno)) {
            const auto kv = facts_.reg_known_value.find(regno);
            if (kv != facts_.reg_known_value.end() && kv->second.op == RtlOp::kMem &&
                !kv->second.children.empty()) {
              Analyze2(kv->second.children[0], insn_idx);
            }
          }
          if (insn_idx < last_call_idx_) {
            const auto cc_it = facts_.reg_n_calls_crossed.find(regno);
            const int calls_crossed =
                (cc_it != facts_.reg_n_calls_crossed.end()) ? cc_it->second : 0;
            if (calls_crossed == 0) {
              AddSchedBeforeNextCall(insn_idx);
            }
          }
        }
        return;
      }
      case RtlOp::kMem: {
        for (auto it = pending_reads_.rbegin(); it != pending_reads_.rend(); ++it) {
          if (!HasLink(insn_idx, it->first) && ReadDependence(*it->second, x)) {
            AddDependence(insn_idx, it->first, DepKind::kAnti);
          }
        }
        for (auto it = pending_writes_.rbegin(); it != pending_writes_.rend(); ++it) {
          if (!HasLink(insn_idx, it->first) && TrueDependence(*it->second, x, facts_, phase_)) {
            AddDependence(insn_idx, it->first, DepKind::kTrue);
          }
        }
        if (last_pending_memory_flush_ >= 0) {
          AddDependence(insn_idx, last_pending_memory_flush_, DepKind::kAnti);
        }
        pending_reads_.push_back({insn_idx, &x});
        ++pending_lists_length_;
        if (!x.children.empty()) {
          Analyze2(x.children[0], insn_idx);
        }
        return;
      }
      case RtlOp::kAsmOperands:
      case RtlOp::kAsmInput:
      case RtlOp::kUnspecVolatile:
        if (x.op != RtlOp::kAsmOperands || x.flags.volatil) {
          ApplyFullBarrier(insn_idx);
        }
        if (x.op == RtlOp::kAsmOperands) {
          // `sched.c:1978-1983`: traverse input operands for ALL `ASM_OPERANDS` (including
          // non-volatile ones), skipping `ASM_INPUT` constraints vector!
          for (const RtlExpr& ch : x.children) {
            if (ch.op != RtlOp::kAsmInput) {
              Analyze2(ch, insn_idx);
            }
          }
          return;
        }
        break;
      default:
        if (IsTrapIfExpr(x)) {
          ApplyFullBarrier(insn_idx);
        }
        break;
    }

    if (IsVectorFormattedOp(x.op)) {
      for (const RtlExpr& ch : x.children) {
        Analyze2(ch, insn_idx);
      }
    } else {
      for (size_t i = x.children.size(); i > 0; --i) {
        Analyze2(x.children[i - 1], insn_idx);
      }
    }
  }

  void ApplyFullBarrier(int insn_idx) {
    // Mirrors `sched.c:1959-1970, 2060-2074`.
    for (int r = 0; r < max_reg_; ++r) {
      auto& uses = reg_last_uses_[static_cast<size_t>(r)];
      for (auto it = uses.rbegin(); it != uses.rend(); ++it) {
        AddDependence(insn_idx, *it, DepKind::kAnti);
      }
      uses.clear();
      if (reg_last_sets_[static_cast<size_t>(r)] >= 0) {
        AddDependence(insn_idx, reg_last_sets_[static_cast<size_t>(r)], DepKind::kTrue);
      }
    }
    reg_pending_sets_all_ = true;
    FlushPendingLists(insn_idx);
  }

  void AnalyzeInsn(const RtlExpr& pat, int insn_idx, bool has_loop_notes) {
    // Mirrors `sched.c:2017-2158` (`sched_analyze_insn`).
    if (pat.op == RtlOp::kSet || pat.op == RtlOp::kClobber) {
      Analyze1(pat, insn_idx);
    } else if (pat.op == RtlOp::kParallel) {
      for (size_t i = pat.children.size(); i > 0; --i) {
        const RtlExpr& ch = pat.children[i - 1];
        if (ch.op == RtlOp::kSet || ch.op == RtlOp::kClobber) {
          Analyze1(ch, insn_idx);
        } else {
          Analyze2(ch, insn_idx);
        }
      }
    } else {
      Analyze2(pat, insn_idx);
    }

    const Insn& insn = InsnAt(insn_idx);
    // `CALL_INSN_FUNCTION_USAGE` (`sched.c:2044-2051`) runs BEFORE committing `reg_pending_sets`!
    if (insn.kind == Insn::Kind::kCall) {
      for (const RtlExpr& fu : insn.pn.call_fusage) {
        if (fu.op == RtlOp::kClobber) {
          Analyze1(fu, insn_idx);
        } else {
          Analyze2(fu, insn_idx);
        }
      }
    }

    if (has_loop_notes) {
      ApplyFullBarrier(insn_idx);
    }

    // Post-reload `REG_DEAD` analysis (`sched.c:2095-2102`).
    if (phase_ == Phase::kSched2) {
      for (const RtlRegNote& note : insn.pn.reg_notes) {
        if (note.kind == RtlMachineMode::kRegDead) {
          Analyze2(note.datum, insn_idx);
        }
      }
    }

    // Commit `reg_pending_sets` (`sched.c:2104-2121`).
    for (int r : reg_pending_sets_) {
      EnsureRegCapacity(r);
      reg_last_sets_[static_cast<size_t>(r)] = insn_idx;
    }
    reg_pending_sets_.clear();
    if (reg_pending_sets_all_) {
      for (int r = 0; r < max_reg_; ++r) {
        reg_last_sets_[static_cast<size_t>(r)] = insn_idx;
      }
      reg_pending_sets_all_ = false;
    }

    // `SCHED_GROUP_P` for `(use (reg ...))` preceding `CALL_INSN`/`JUMP_INSN`
    // (`sched.c:2125-2157`).
    if (insn.kind == Insn::Kind::kCall || insn.kind == Insn::Kind::kJump) {
      int prev_dep = insn_idx;
      int dep = insn_idx - 1;
      while (dep >= 0 && IsUseOfRegInsn(InsnAt(dep))) {
        graph_.sched_group_p[static_cast<size_t>(prev_dep)] = true;
        // Copy links in forward traversal order of `LOG_LINKS(dep)` (stored reversed during `Run`).
        const std::vector<Link> dep_links = graph_.log_links[static_cast<size_t>(dep)];
        for (auto it = dep_links.rbegin(); it != dep_links.rend(); ++it) {
          AddDependence(insn_idx, it->target, it->kind);
        }
        prev_dep = dep;
        --dep;
      }
    }
  }

  std::vector<const Insn*> owned_ptrs_;
  absl::Span<const Insn* const> block_ptrs_;
  const RegFacts& facts_;
  const MachineModel& mm_;
  Phase phase_;
  bool enable_pending_list_flush_cap_ = true;
  int n_ = 0;
  int max_reg_ = kMipsFirstPseudoRegister;
  std::vector<std::vector<int>> reg_last_uses_;
  std::vector<int> reg_last_sets_;
  std::vector<uint32_t> link_stamp_;
  std::vector<int> link_pos_;
  std::vector<uint32_t> sched_before_next_call_stamp_;
  int cur_link_owner_ = -1;
  uint32_t cur_link_stamp_ = 0;
  uint32_t cur_sched_before_next_call_stamp_ = 1;
  int last_call_idx_ = -1;
  std::vector<int> reg_pending_sets_;
  bool reg_pending_sets_all_ = false;
  std::vector<std::pair<int, const RtlExpr*>> pending_reads_;
  std::vector<std::pair<int, const RtlExpr*>> pending_writes_;
  int pending_lists_length_ = 0;
  int last_pending_memory_flush_ = -1;
  int last_function_call_ = -1;
  std::vector<int> sched_before_next_call_;
  DepGraph graph_;
};

DepGraph AnalyzePtrs(absl::Span<const Insn* const> block_ptrs, const RegFacts& facts,
                     const MachineModel& mm, Phase phase) {
  return DepAnalyzer(block_ptrs, facts, mm, phase).Run();
}

}  // namespace

namespace detail {

// Computes the semantic dependency graph without GCC 2.7.2's position-dependent
// `pending_lists_length > 32` cap (`sched.c:1740`), preserving all register,
// true/anti/output memory, call-barrier, and volatile-barrier dependencies.
// Used solely during inverse search to distinguish genuine dependencies from
// `sched2`-order-dependent pending-list-flush artifacts; forward verification
// always uses exact `Analyze()`.
DepGraph AnalyzeWithoutPendingListFlushCap(absl::Span<const Insn> block, const RegFacts& facts,
                                           const MachineModel& mm, Phase phase) {
  return DepAnalyzer(block, facts, mm, phase, /*enable_pending_list_flush_cap=*/false).Run();
}

}  // namespace detail

DepGraph Analyze(absl::Span<const Insn> block, const RegFacts& facts, const MachineModel& mm,
                 Phase phase) {
  return DepAnalyzer(block, facts, mm, phase).Run();
}

// =============================================================================
// 5. Schedule (`sched.c:1100-1500, 2373-2704, 3144-3939`)
// =============================================================================

namespace {

struct PrecomputedUnitInfo {
  bool recognized = false;
  UnitUse unit_use;
};

class ListScheduler {
 public:
  ListScheduler(absl::Span<const Insn> block, const DepGraph& graph, const RegFacts& facts,
                const MachineModel& mm, Phase phase, const absl::btree_set<int>& live_at_end)
      : log_links_(graph.log_links),
        sched_group_p_(graph.sched_group_p),
        facts_(facts),
        mm_(mm),
        phase_(phase),
        n_(static_cast<int>(block.size())),
        insn_priority_(static_cast<size_t>(n_), 0),
        insn_ref_count_(static_cast<size_t>(n_), 0),
        insn_tick_(static_cast<size_t>(n_), 0),
        insn_cost_cache_(static_cast<size_t>(n_), 0),
        insn_unit_use_(static_cast<size_t>(n_)),
        insn_recognized_(static_cast<size_t>(n_), false),
        bb_live_regs_(std::max(kMipsFirstPseudoRegister, facts.max_reg_num)) {
    owned_ptrs_.resize(static_cast<size_t>(n_));
    for (int i = 0; i < n_; ++i) {
      owned_ptrs_[static_cast<size_t>(i)] = &block[static_cast<size_t>(i)];
      const auto& pn = block[static_cast<size_t>(i)].pn;
      insn_recognized_[static_cast<size_t>(i)] = mm_.IsRecognized(pn);
      if (insn_recognized_[static_cast<size_t>(i)]) {
        insn_unit_use_[static_cast<size_t>(i)] =
            mm_.UnitOf(mm_.TypeOf(pn, phase_), mm_.AttrModeOf(pn));
      }
    }
    for (int r : live_at_end) {
      bb_live_regs_.Insert(r);
    }
  }

  ListScheduler(absl::Span<const Insn* const> block_ptrs, const DepGraph& graph,
                absl::Span<const PrecomputedUnitInfo> unit_info, const RegFacts& facts,
                const MachineModel& mm, Phase phase, const absl::btree_set<int>& live_at_end,
                bool use_pos_as_luid)
      : block_ptrs_(block_ptrs),
        use_pos_as_luid_(use_pos_as_luid),
        log_links_(graph.log_links),
        sched_group_p_(graph.sched_group_p),
        facts_(facts),
        mm_(mm),
        phase_(phase),
        n_(static_cast<int>(block_ptrs.size())),
        insn_priority_(static_cast<size_t>(n_), 0),
        insn_ref_count_(static_cast<size_t>(n_), 0),
        insn_tick_(static_cast<size_t>(n_), 0),
        insn_cost_cache_(static_cast<size_t>(n_), 0),
        insn_unit_use_(static_cast<size_t>(n_)),
        insn_recognized_(static_cast<size_t>(n_), false),
        bb_live_regs_(std::max(kMipsFirstPseudoRegister, facts.max_reg_num)) {
    for (int i = 0; i < n_; ++i) {
      insn_recognized_[static_cast<size_t>(i)] = unit_info[static_cast<size_t>(i)].recognized;
      insn_unit_use_[static_cast<size_t>(i)] = unit_info[static_cast<size_t>(i)].unit_use;
    }
    for (int r : live_at_end) {
      bb_live_regs_.Insert(r);
    }
  }

  // Tail pinning & priority computation (`sched.c:3293-3377`). Returns `last_tail`.
  int InitTailPinningAndPriorities(std::vector<int>* ready) {
    InitActivePrefixFlowLinks();
    ready->reserve(static_cast<size_t>(n_));
    int last_tail = -1;
    int idx = n_ - 1;
    while (idx >= 0 && IsTailPinnedInsn(InsnAt(idx))) {
      ComputePriority(idx);
      if (last_tail < 0) {
        ready->push_back(idx);
        insn_priority_[static_cast<size_t>(idx)] = kTailPriority - facts_.max_reg_num;
        insn_ref_count_[static_cast<size_t>(idx)] = 0;
      } else if (!HasLink(last_tail, idx)) {
        AddLink(last_tail, idx, DepKind::kAnti);
        insn_ref_count_[static_cast<size_t>(idx)] += 1;
      }
      last_tail = idx;
      while (idx > 0 && sched_group_p_[static_cast<size_t>(idx)]) {
        --idx;
        ComputePriority(idx);
      }
      --idx;
    }
    for (; idx >= 0; --idx) {
      ComputePriority(idx);
      if (insn_ref_count_[static_cast<size_t>(idx)] == 0) {
        if (last_tail < 0) {
          ready->push_back(idx);
        } else {
          AddLink(last_tail, idx, DepKind::kAnti);
          insn_ref_count_[static_cast<size_t>(idx)] = 1;
        }
      }
      if (sched_group_p_[static_cast<size_t>(idx)]) {
        while (idx > 0 && sched_group_p_[static_cast<size_t>(idx)]) {
          --idx;
          ComputePriority(idx);
        }
      }
    }
    return last_tail;
  }

  // Advances `clock` and `q_ptr`, popping LIFO `insn_queue` buckets (`sched.c:3678-3686`).
  bool AdvanceClockAndPopQueue(std::vector<int>* ready, int* clock, int* q_ptr) {
    *q_ptr = (*q_ptr + 1) & (kInsnQueueSize - 1);
    ++(*clock);

    for (int q_insn : insn_queue_[static_cast<size_t>(*q_ptr)]) {
      ready->push_back(q_insn);
    }
    insn_queue_[static_cast<size_t>(*q_ptr)].clear();

    if (ready->empty()) {
      int stalls = 1;
      for (; stalls < kInsnQueueSize; ++stalls) {
        const int bucket = (*q_ptr + stalls) & (kInsnQueueSize - 1);
        if (!insn_queue_[static_cast<size_t>(bucket)].empty()) {
          for (int q_insn : insn_queue_[static_cast<size_t>(bucket)]) {
            ready->push_back(q_insn);
          }
          insn_queue_[static_cast<size_t>(bucket)].clear();
          break;
        }
      }
      *q_ptr = (*q_ptr + stalls) & (kInsnQueueSize - 1);
      *clock += stalls;
    }
    return !ready->empty();
  }

  // Advances `clock` / `q_ptr` up to `kInsnQueueSize - 1` ticks to pull a
  // dependency-free `target_insn` from `insn_queue_` into `ready` (returns
  // false if `target_insn` is neither ready nor queued).
  bool TryAdvanceQueueUntilInsnReady(int target_insn, std::vector<int>* ready, int* clock,
                                     int* q_ptr) {
    if (std::find(ready->begin(), ready->end(), target_insn) != ready->end()) {
      return true;
    }
    for (int stalls = 1; stalls < kInsnQueueSize; ++stalls) {
      const int bucket = (*q_ptr + stalls) & (kInsnQueueSize - 1);
      const auto& q_bucket = insn_queue_[static_cast<size_t>(bucket)];
      if (std::find(q_bucket.begin(), q_bucket.end(), target_insn) != q_bucket.end()) {
        for (int s = 1; s <= stalls; ++s) {
          const int b = (*q_ptr + s) & (kInsnQueueSize - 1);
          for (int q_insn : insn_queue_[static_cast<size_t>(b)]) {
            ready->push_back(q_insn);
          }
          insn_queue_[static_cast<size_t>(b)].clear();
        }
        *q_ptr = (*q_ptr + stalls) & (kInsnQueueSize - 1);
        *clock += stalls;
        return true;
      }
    }
    return false;
  }

  // Updates backward `bb_live_regs` for `birthing_insn_p` across `chosen` and its
  // `SCHED_GROUP_P` chain (`sched.c:3764-3882`).
  void UpdateBbLiveRegsForGroup(int chosen) {
    if (phase_ != Phase::kSched1) {
      return;
    }
    int cur = chosen;
    while (true) {
      UpdateBbLiveRegsBackward(cur);
      if (!sched_group_p_[static_cast<size_t>(cur)] || cur == 0) {
        break;
      }
      --cur;
    }
  }

  ScheduleResult Run(bool record_trace = true) {
    ScheduleResult res;
    if (n_ == 0) {
      return res;
    }

    std::vector<int> ready;
    InitTailPinningAndPriorities(&ready);

    // Initial `SCHED_SORT(ready, n_ready, 1)` (`sched.c:3637`).
    SchedSort(&ready, /*old_ready=*/1);

    // Main reverse list-scheduling loop (`sched.c:3658-3940`).
    int q_ptr = 0;
    int clock = 0;
    int sched_n_insns = 0;
    int n_ready = static_cast<int>(ready.size());
    std::vector<int> reverse_order;
    reverse_order.reserve(static_cast<size_t>(n_));

    while (sched_n_insns < n_) {
      if (!AdvanceClockAndPopQueue(&ready, &clock, &q_ptr)) {
        break;
      }

      SchedSort(&ready, n_ready);
      StepTrace step;
      if (record_trace) {
        step.clock = clock;
        step.ready_before_select = ready;
        step.priorities.reserve(ready.size());
        for (int r : ready) {
          step.priorities.push_back(insn_priority_[static_cast<size_t>(r)]);
        }
      }

      if (!ScheduleSelect(&ready, clock, q_ptr)) {
        n_ready = 0;
        continue;
      }

      n_ready = static_cast<int>(ready.size());
      const int chosen = ready[0];
      last_scheduled_insn_ = chosen;
      if (record_trace) {
        step.chosen = chosen;
        res.trace.push_back(std::move(step));
      }

      UpdateBbLiveRegsForGroup(chosen);

      // Pop `ready[0]` (`sched.c:3885-3891`).
      ready.erase(ready.begin());
      --n_ready;
      ++sched_n_insns;
      reverse_order.push_back(chosen);

      // Launch predecessors (`sched.c:3902-3904`).
      insn_priority_[static_cast<size_t>(chosen)] = kLaunchPriority;
      ScheduleInsn(chosen, &ready, clock, q_ptr);
      insn_priority_[static_cast<size_t>(chosen)] = kDonePriority;

      // Schedule `SCHED_GROUP_P` chain atomically (`sched.c:3907-3936`).
      if (sched_group_p_[static_cast<size_t>(chosen)]) {
        int link = chosen;
        while (sched_group_p_[static_cast<size_t>(link)] && link > 0) {
          --link;
          insn_ref_count_[static_cast<size_t>(link)] = 0;
        }
        int g = chosen;
        while (sched_group_p_[static_cast<size_t>(g)] && g > 0) {
          --g;
          ++sched_n_insns;
          reverse_order.push_back(g);
          // `sched.c:3932`: intentionally does NOT set `LAUNCH_PRIORITY`!
          ScheduleInsn(g, &ready, clock, q_ptr);
          insn_priority_[static_cast<size_t>(g)] = kDonePriority;
        }
      }
    }

    res.order.assign(reverse_order.rbegin(), reverse_order.rend());
    return res;
  }

  int Size() const { return n_; }
  int Priority(int idx) const { return insn_priority_[static_cast<size_t>(idx)]; }
  void SetPriority(int idx, int pri) { insn_priority_[static_cast<size_t>(idx)] = pri; }
  void SetRefCount(int idx, int ref_count) {
    insn_ref_count_[static_cast<size_t>(idx)] = ref_count;
  }
  const std::vector<Link>& LogLinks(int idx) const { return log_links_[static_cast<size_t>(idx)]; }
  bool SchedGroupP(int idx) const { return sched_group_p_[static_cast<size_t>(idx)]; }
  int LastScheduledInsn() const { return last_scheduled_insn_; }
  void SetLastScheduledInsn(int idx) { last_scheduled_insn_ = idx; }

  int InsnCost(int prod, DepKind kind, int cons) {
    // Mirrors `sched.c:1363-1420` + `mips.h:2944-2946` (`ADJUST_COST`).
    int& cached = insn_cost_cache_[static_cast<size_t>(prod)];
    if (cached == 0) {
      if (!insn_recognized_[static_cast<size_t>(prod)]) {
        cached = 1;
      } else {
        cached = std::max(1, insn_unit_use_[static_cast<size_t>(prod)].ready);
      }
    }
    if (!insn_recognized_[static_cast<size_t>(cons)]) {
      return 1;
    }
    if (kind != DepKind::kTrue) {
      return 1;  // `ADJUST_COST` sets anti/output cost to 0 -> clamped to `LINK_COST_FREE` (1).
    }
    return cached;
  }

  void QueueInsn(int insn_idx, int n_cycles, int q_ptr) {
    // LIFO prepend (`sched.c:2455-2463`).
    const int next_q = (q_ptr + n_cycles) & (kInsnQueueSize - 1);
    auto& bucket = insn_queue_[static_cast<size_t>(next_q)];
    bucket.insert(bucket.begin(), insn_idx);
  }

  int ActualHazard(int insn_idx, int clock) const {
    // Mirrors `sched.c:1200-1231, 1269-1308`.
    const UnitUse& u = insn_unit_use_[static_cast<size_t>(insn_idx)];
    if (u.unit < 0) {
      return 0;
    }
    int tick = unit_tick_[static_cast<size_t>(u.unit)];
    if (tick - clock > 0) {
      const int last_insn = unit_last_insn_[static_cast<size_t>(u.unit)];
      const int blk = mm_.Blockage(u, insn_unit_use_[static_cast<size_t>(last_insn)]);
      tick += blk - mm_.MaxBlockage(u.unit);
      if (tick - clock > 0) {
        return tick - clock;
      }
    }
    return 0;
  }

  int PotentialHazard(int insn_idx) const {
    // Mirrors `sched.c:1318-1356`.
    const UnitUse& u = insn_unit_use_[static_cast<size_t>(insn_idx)];
    if (u.unit < 0 || mm_.MaxBlockage(u.unit) <= 1 || u.max_blockage <= 1) {
      return 0;
    }
    const int ncost = (u.min_blockage * 0x40 + u.max_blockage) *
                      ((unit_n_insns_[static_cast<size_t>(u.unit)] - 1) * 0x1000 + u.unit);
    return std::max(0, ncost);
  }

  void ScheduleInsn(int insn_idx, std::vector<int>* ready, int clock, int q_ptr) {
    // Mirrors `sched.c:2557-2609`.
    const UnitUse& u = insn_unit_use_[static_cast<size_t>(insn_idx)];
    if (u.unit >= 0) {
      unit_last_insn_[static_cast<size_t>(u.unit)] = insn_idx;
      unit_tick_[static_cast<size_t>(u.unit)] = clock + mm_.MaxBlockage(u.unit);
    }
    const auto& links = log_links_[static_cast<size_t>(insn_idx)];
    if (links.empty()) {
      return;
    }
    // Mirrors `sched.c:2573-2576`: `max_priority` inspects only `ready[0]`
    // when `n_ready > 0`, never scanning the rest of an unsorted ready list
    // (critical on `SCHED_GROUP_P` followers at `sched.c:3933`).
    int max_pri = insn_priority_[static_cast<size_t>(insn_idx)];
    if (!ready->empty()) {
      max_pri = std::max(max_pri, insn_priority_[static_cast<size_t>((*ready)[0])]);
    }

    for (const Link& l : links) {
      const int prev = l.target;
      int cost = InsnCost(prev, l.kind, insn_idx);
      insn_ref_count_[static_cast<size_t>(prev)] -= 1;
      if (insn_ref_count_[static_cast<size_t>(prev)] != 0) {
        if (cost > 1) {
          insn_tick_[static_cast<size_t>(prev)] =
              std::max(insn_tick_[static_cast<size_t>(prev)], clock + cost);
        }
      } else {
        if (insn_tick_[static_cast<size_t>(prev)] - clock > cost) {
          cost = insn_tick_[static_cast<size_t>(prev)] - clock;
        }
        // `adjust_priority` (`sched.c:2507-2549`): `REG_DEAD` notes were stripped before
        // scheduling, so only the `birthing_insn_p` promotion applies.
        if (phase_ == Phase::kSched1 &&
            BirthingInsnP(InsnAt(prev).pn.pattern, bb_live_regs_, facts_, phase_)) {
          if (max_pri > insn_priority_[static_cast<size_t>(prev)]) {
            insn_priority_[static_cast<size_t>(prev)] = max_pri;
          }
        }
        if (cost <= 1) {
          ready->push_back(prev);
        } else {
          QueueInsn(prev, cost, q_ptr);
        }
      }
    }
  }

 private:
  bool HasLink(int insn_idx, int elem_idx) const {
    for (const Link& l : log_links_[static_cast<size_t>(insn_idx)]) {
      if (l.target == elem_idx) {
        return true;
      }
    }
    return false;
  }

  void AddLink(int insn_idx, int elem_idx, DepKind kind) {
    log_links_[static_cast<size_t>(insn_idx)].insert(
        log_links_[static_cast<size_t>(insn_idx)].begin(), Link{.target = elem_idx, .kind = kind});
  }

  // Dynamically binds each skipped block-0 prefix definition (`sched.c:3197-3214`)
  // to its exact `flow.c:2076-2092` first following consumer in `block_ptrs_`
  // (candidate order), stopping at any intervening write or call clobber.
  void InitActivePrefixFlowLinks() {
    active_prefix_links_.clear();
    if (phase_ != Phase::kSched1) {
      return;
    }
    bool any_prefix = false;
    for (int i = 0; i < n_; ++i) {
      if (!InsnAt(i).prefix_flow_links.empty()) {
        any_prefix = true;
        break;
      }
    }
    if (!any_prefix) {
      return;
    }
    active_prefix_links_.resize(static_cast<size_t>(n_));
    absl::btree_set<int> resolved_prefix_indices;
    absl::btree_set<int> killed_regs;
    for (int i = 0; i < n_; ++i) {
      const Insn& insn = InsnAt(i);
      for (const Insn::PrefixFlowLink& pl : insn.prefix_flow_links) {
        if (pl.prefix_idx >= 0 && pl.def_reg >= 0 && !killed_regs.contains(pl.def_reg) &&
            resolved_prefix_indices.insert(pl.prefix_idx).second) {
          active_prefix_links_[static_cast<size_t>(i)].push_back(&pl);
        }
      }
      auto kill_def = [&](const RtlExpr& elem) {
        if ((elem.op != RtlOp::kSet && elem.op != RtlOp::kClobber) || elem.children.empty()) {
          return;
        }
        const RtlExpr* d = &elem.children[0];
        if (d->op == RtlOp::kMem) {
          return;
        }
        while ((d->op == RtlOp::kSubreg || d->op == RtlOp::kStrictLowPart ||
                d->op == RtlOp::kZeroExtract || d->op == RtlOp::kSignExtract) &&
               !d->children.empty()) {
          d = &d->children[0];
        }
        if (d->op == RtlOp::kReg && !d->IsArgPointerReg() && d->RegNo() >= 0) {
          const int r = d->RegNo();
          if (r < kMipsFirstPseudoRegister) {
            const int nr = std::max(1, mm_.HardRegNRegs(r, d->mode));
            for (int k = 0; k < nr; ++k) {
              killed_regs.insert(r + k);
            }
          } else {
            killed_regs.insert(r);
          }
        }
      };
      const RtlExpr& pat = insn.pn.pattern;
      if (pat.op == RtlOp::kParallel) {
        for (const RtlExpr& ch : pat.children) {
          kill_def(ch);
        }
      } else {
        kill_def(pat);
      }
      if (insn.kind == Insn::Kind::kCall) {
        for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
          if (mm_.CallUsed(r)) {
            killed_regs.insert(r);
          }
        }
      }
    }
  }

  int ComputePriority(int insn_idx) {
    // Mirrors `sched.c:1424-1500`.
    if (insn_priority_[static_cast<size_t>(insn_idx)] > 0) {
      return insn_priority_[static_cast<size_t>(insn_idx)];
    }
    int max_pri = 1;
    if (sched_group_p_[static_cast<size_t>(insn_idx)]) {
      int prev = insn_idx;
      while (sched_group_p_[static_cast<size_t>(prev)] && prev > 0) {
        --prev;
        insn_ref_count_[static_cast<size_t>(prev)] += 1;
      }
    }
    for (const Link& l : log_links_[static_cast<size_t>(insn_idx)]) {
      const int prev_pri = ComputePriority(l.target) + InsnCost(l.target, l.kind, insn_idx) - 1;
      if (prev_pri > max_pri) {
        max_pri = prev_pri;
      }
      insn_ref_count_[static_cast<size_t>(l.target)] += 1;
    }
    // `flow.c:2076-2092`, `sched.c:1435, 1488-1495, 3191-3215`: pre-existing
    // `flow` `LOG_LINKS` pointing to skipped block-0 parameter-copy prefix
    // insns contribute `priority(prefix) + insn_cost(prefix, kTrue, insn) - 1`
    // and `prepare_unit(insn_unit(prefix))` (once per unique prefix insn).
    if (phase_ == Phase::kSched1 && !active_prefix_links_.empty()) {
      for (const Insn::PrefixFlowLink* pl : active_prefix_links_[static_cast<size_t>(insn_idx)]) {
        if (!mm_.IsRecognized(pl->pn)) {
          continue;
        }
        const int p_cost = insn_recognized_[static_cast<size_t>(insn_idx)]
                               ? std::max(1, mm_.ResultReadyCost(pl->pn, phase_))
                               : 1;
        const int prev_pri = 1 + p_cost - 1;
        if (prev_pri > max_pri) {
          max_pri = prev_pri;
        }
        if (pl->prefix_idx >= 0 && prepared_prefix_indices_.insert(pl->prefix_idx).second) {
          const UnitUse pu = mm_.UnitOf(mm_.TypeOf(pl->pn, phase_), mm_.AttrModeOf(pl->pn));
          if (pu.unit >= 0 && pu.unit < kNumFunctionUnits) {
            unit_n_insns_[static_cast<size_t>(pu.unit)] += 1;
          }
        }
      }
    }
    const int unit = insn_unit_use_[static_cast<size_t>(insn_idx)].unit;
    if (unit >= 0 && unit < kNumFunctionUnits) {
      unit_n_insns_[static_cast<size_t>(unit)] += 1;
    }
    insn_priority_[static_cast<size_t>(insn_idx)] = max_pri;
    return max_pri;
  }

  // Mirrors `sched.c:2385-2429`: > 0 means `y` preferred over `x`; < 0 means `x` preferred.
  int RankForSchedule(int x, int y) {
    const int pri_diff =
        insn_priority_[static_cast<size_t>(y)] - insn_priority_[static_cast<size_t>(x)];
    if (pri_diff != 0) {
      return pri_diff;
    }
    if (last_scheduled_insn_ >= 0) {
      auto dep_class = [&](int cand) -> int {
        for (const Link& l : log_links_[static_cast<size_t>(last_scheduled_insn_)]) {
          if (l.target == cand) {
            if (InsnCost(cand, l.kind, last_scheduled_insn_) == 1) {
              return 3;
            }
            return (l.kind == DepKind::kTrue) ? 1 : 2;
          }
        }
        return 3;
      };
      const int cls_diff = dep_class(y) - dep_class(x);
      if (cls_diff != 0) {
        return cls_diff;
      }
    }
    return use_pos_as_luid_ ? (y - x) : (InsnAt(y).luid - InsnAt(x).luid);
  }

  void SchedSort(std::vector<int>* ready, int old_ready) {
    // Exact `SCHED_SORT` (`sched.c:2373-2378, 2434-2447`).
    const int new_ready = static_cast<int>(ready->size());
    if (new_ready - old_ready == 1 && new_ready >= 2) {
      const int insn = (*ready)[static_cast<size_t>(new_ready - 1)];
      int i = new_ready - 2;
      while (i >= 0 && RankForSchedule((*ready)[static_cast<size_t>(i)], insn) >= 0) {
        (*ready)[static_cast<size_t>(i + 1)] = (*ready)[static_cast<size_t>(i)];
        --i;
      }
      (*ready)[static_cast<size_t>(i + 1)] = insn;
    } else if (new_ready - old_ready > 1) {
      std::sort(ready->begin(), ready->end(),
                [this](int a, int b) { return RankForSchedule(a, b) < 0; });
    }
  }

  bool ScheduleSelect(std::vector<int>* ready, int clock, int q_ptr) {
    // Mirrors `sched.c:2616-2704`.
    const int n_ready = static_cast<int>(ready->size());
    if (n_ready == 0) {
      return false;
    }
    int pri = insn_priority_[static_cast<size_t>((*ready)[0])];
    int best_insn = 0;
    int new_ready = n_ready;

    for (int i = 0; i < n_ready;) {
      const int opri = pri;
      int j = i + 1;
      for (; j < n_ready; ++j) {
        pri = insn_priority_[static_cast<size_t>((*ready)[static_cast<size_t>(j)])];
        if (pri != opri) {
          break;
        }
      }
      int q = 0;
      for (int k = i; k < j; ++k) {
        const int insn_idx = (*ready)[static_cast<size_t>(k)];
        const int cost = ActualHazard(insn_idx, clock);
        if (cost != 0) {
          ++q;
          (*ready)[static_cast<size_t>(k)] = -1;
          QueueInsn(insn_idx, cost, q_ptr);
        }
      }
      new_ready -= q;
      if (j - i - q == 0) {
        i = j;
        continue;
      }
      if (j - i - q > 1) {
        int best_cost = -1;
        for (int k = i; k < j; ++k) {
          const int insn_idx = (*ready)[static_cast<size_t>(k)];
          if (insn_idx < 0) {
            continue;
          }
          const int cost = PotentialHazard(insn_idx);
          if (cost > best_cost) {
            best_cost = cost;
            best_insn = k;
          }
        }
      }
      break;
    }

    if (best_insn != 0) {
      for (int i = best_insn; i > 0; --i) {
        std::swap((*ready)[static_cast<size_t>(i - 1)], (*ready)[static_cast<size_t>(i)]);
      }
    }
    if (new_ready < n_ready) {
      std::vector<int> compacted;
      compacted.reserve(static_cast<size_t>(new_ready));
      for (int insn_idx : *ready) {
        if (insn_idx >= 0) {
          compacted.push_back(insn_idx);
        }
      }
      *ready = std::move(compacted);
    }
    return !ready->empty();
  }

  void UpdateBbLiveRegsBackward(int insn_idx) {
    const Insn& insn = InsnAt(insn_idx);
    const RtlExpr& pat = insn.pn.pattern;
    if (pat.op == RtlOp::kSet || pat.op == RtlOp::kClobber) {
      SchedNoteSetDeathFast(pat, mm_, &bb_live_regs_);
    } else if (pat.op == RtlOp::kParallel) {
      for (size_t j = pat.children.size(); j > 0; --j) {
        const RtlExpr& ch = pat.children[j - 1];
        if (ch.op == RtlOp::kSet || ch.op == RtlOp::kClobber) {
          SchedNoteSetDeathFast(ch, mm_, &bb_live_regs_);
        }
      }
    }
    if (insn.kind == Insn::Kind::kCall) {
      for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
        if (mm_.CallUsed(r)) {
          bb_live_regs_.Erase(r);
        }
      }
    }
    MarkReadRegsLiveInsn(insn, mm_, &bb_live_regs_);
  }

  const Insn& InsnAt(int idx) const {
    return owned_ptrs_.empty() ? *block_ptrs_[static_cast<size_t>(idx)]
                               : *owned_ptrs_[static_cast<size_t>(idx)];
  }

  std::vector<const Insn*> owned_ptrs_;
  absl::Span<const Insn* const> block_ptrs_;
  bool use_pos_as_luid_ = false;
  std::vector<std::vector<Link>> log_links_;
  std::vector<bool> sched_group_p_;
  const RegFacts& facts_;
  const MachineModel& mm_;
  Phase phase_;
  int n_ = 0;
  std::vector<int> insn_priority_;
  std::vector<int> insn_ref_count_;
  std::vector<int> insn_tick_;
  std::vector<int> insn_cost_cache_;
  std::vector<UnitUse> insn_unit_use_;
  std::vector<bool> insn_recognized_;
  std::array<int, kNumFunctionUnits> unit_last_insn_ = {-1, -1, -1, -1, -1};
  std::array<int, kNumFunctionUnits> unit_tick_ = {0, 0, 0, 0, 0};
  std::array<int, kNumFunctionUnits> unit_n_insns_ = {0, 0, 0, 0, 0};
  std::array<std::vector<int>, kInsnQueueSize> insn_queue_;
  int last_scheduled_insn_ = -1;
  FastRegSet bb_live_regs_;
  std::vector<std::vector<const Insn::PrefixFlowLink*>> active_prefix_links_;
  absl::btree_set<int> prepared_prefix_indices_;
};

// Phase 2 of `InvertBlockOrder`: forced reverse replay tracking `last_cmp[u][v]`
// across `qsort` (>1), `swap_sort` (==1), and no-sort (==0) steps (`sched.c:2373-2378,
// 2425-2447, 2616-2704`).
bool SelectWinningGroupFromReady(ListScheduler* sched, std::vector<int>* ready, int clock,
                                 int q_ptr, std::vector<int>* winning_group) {
  absl::btree_set<int> distinct_pris;
  for (int r : *ready) {
    distinct_pris.insert(sched->Priority(r));
  }
  for (auto it = distinct_pris.rbegin(); it != distinct_pris.rend(); ++it) {
    const int grp_pri = *it;
    std::vector<int> unblocked;
    std::vector<int> next_ready;
    next_ready.reserve(ready->size());
    for (int r : *ready) {
      if (sched->Priority(r) == grp_pri) {
        const int cost = sched->ActualHazard(r, clock);
        if (cost != 0) {
          sched->QueueInsn(r, cost, q_ptr);
          continue;
        }
        unblocked.push_back(r);
      }
      next_ready.push_back(r);
    }
    *ready = std::move(next_ready);
    if (!unblocked.empty()) {
      *winning_group = std::move(unblocked);
      return true;
    }
  }
  return false;
}

bool CommitScheduledGroup(ListScheduler* sched, int chosen, std::vector<int>* ready, int clock,
                          int q_ptr, std::vector<bool>* scheduled, std::vector<int>* rev_order_out,
                          int* cursor_opt, bool require_cursor_match) {
  sched->SetLastScheduledInsn(chosen);
  sched->UpdateBbLiveRegsForGroup(chosen);
  ready->erase(std::remove(ready->begin(), ready->end(), chosen), ready->end());
  if (ready->size() > 1) {
    auto best_it = std::max_element(ready->begin(), ready->end(), [sched](int a, int b) {
      return sched->Priority(a) < sched->Priority(b);
    });
    std::iter_swap(ready->begin(), best_it);
  }
  (*scheduled)[static_cast<size_t>(chosen)] = true;
  if (rev_order_out != nullptr) {
    rev_order_out->push_back(chosen);
  }
  if (cursor_opt != nullptr && chosen == *cursor_opt) {
    --(*cursor_opt);
  }
  sched->SetPriority(chosen, kLaunchPriority);
  sched->ScheduleInsn(chosen, ready, clock, q_ptr);
  sched->SetPriority(chosen, kDonePriority);
  if (sched->SchedGroupP(chosen)) {
    for (int link = chosen; sched->SchedGroupP(link) && link > 0;) {
      sched->SetRefCount(--link, 0);
    }
    for (int g = chosen; sched->SchedGroupP(g) && g > 0;) {
      --g;
      if ((require_cursor_match && cursor_opt != nullptr && *cursor_opt != g) ||
          (*scheduled)[static_cast<size_t>(g)]) {
        return false;
      }
      (*scheduled)[static_cast<size_t>(g)] = true;
      if (rev_order_out != nullptr) {
        rev_order_out->push_back(g);
      }
      if (cursor_opt != nullptr && *cursor_opt == g) {
        --(*cursor_opt);
      }
      sched->ScheduleInsn(g, ready, clock, q_ptr);
      sched->SetPriority(g, kDonePriority);
    }
  }
  return true;
}

class ForcedReplayTracker {
 public:
  ForcedReplayTracker(absl::Span<const Insn> block, const DepGraph& graph, const RegFacts& facts,
                      const MachineModel& mm, Phase phase, const absl::btree_set<int>& live_at_end)
      : sched_(block, graph, facts, mm, phase, live_at_end),
        n_(sched_.Size()),
        last_cmp_(static_cast<size_t>(n_) * static_cast<size_t>(n_)) {}

  ForcedReplayResult Run(bool continue_on_conflict) {
    ForcedReplayResult res;
    if (n_ == 0) {
      return res;
    }

    std::vector<int> ready;
    res.last_tail = sched_.InitTailPinningAndPriorities(&ready);

    // Initial `SCHED_SORT(ready, n_ready, 1)` (`sched.c:3637`).
    RecordSchedSort(ready, /*old_ready=*/1, /*last_sched=*/-1);

    int q_ptr = 0;
    int clock = 0;
    int n_ready = static_cast<int>(ready.size());
    int cursor = n_ - 1;
    std::vector<bool> scheduled(static_cast<size_t>(n_), false);

    while (cursor >= 0) {
      while (cursor >= 0 && scheduled[static_cast<size_t>(cursor)]) {
        --cursor;
      }
      if (cursor < 0) {
        break;
      }
      if (!sched_.AdvanceClockAndPopQueue(&ready, &clock, &q_ptr)) {
        if (!res.had_conflict) {
          res.first_conflict_target = cursor;
          res.first_conflict_competitor = -1;
        }
        res.had_conflict = true;
        break;
      }

      RecordSchedSort(ready, n_ready, sched_.LastScheduledInsn());

      // Simulate `ScheduleSelect` priority groups & `ActualHazard` queueing (`sched.c:2629-2703`).
      std::vector<int> winning_group;
      if (!SelectWinningGroupFromReady(&sched_, &ready, clock, q_ptr, &winning_group)) {
        n_ready = 0;
        continue;
      }

      const int target = cursor;
      const int chosen = ChooseReplayInsn(winning_group, target, continue_on_conflict, &res);
      if (chosen < 0) {
        break;
      }
      const int pre_schedule_ready = static_cast<int>(ready.size()) - 1;
      if (!CommitScheduledGroup(&sched_, chosen, &ready, clock, q_ptr, &scheduled,
                                /*rev_order_out=*/nullptr, &cursor,
                                /*require_cursor_match=*/!continue_on_conflict)) {
        if (!res.had_conflict) {
          res.first_conflict_target = target;
          res.first_conflict_competitor = chosen;
        }
        res.had_conflict = true;
        return res;
      }
      n_ready = std::max(0, pre_schedule_ready);
    }
    return res;
  }

 private:
  struct CmpRecord {
    bool valid = false;
    int pri_u = 0;
    int pri_v = 0;
    int cls_u = 3;
    int cls_v = 3;
  };

  CmpRecord& CmpAt(int u, int v) {
    return last_cmp_[static_cast<size_t>(u) * static_cast<size_t>(n_) + static_cast<size_t>(v)];
  }

  int DepClass(int cand, int last_sched) {
    if (last_sched < 0) {
      return 3;
    }
    for (const Link& l : sched_.LogLinks(last_sched)) {
      if (l.target == cand) {
        if (sched_.InsnCost(cand, l.kind, last_sched) == 1) {
          return 3;
        }
        return (l.kind == DepKind::kTrue) ? 1 : 2;
      }
    }
    return 3;
  }

  void RecordPair(int u, int v, int last_sched) {
    const int pu = sched_.Priority(u);
    const int pv = sched_.Priority(v);
    const int cu = DepClass(u, last_sched);
    const int cv = DepClass(v, last_sched);
    CmpAt(u, v) = CmpRecord{.valid = true, .pri_u = pu, .pri_v = pv, .cls_u = cu, .cls_v = cv};
    CmpAt(v, u) = CmpRecord{.valid = true, .pri_u = pv, .pri_v = pu, .cls_u = cv, .cls_v = cu};
  }

  void RecordSchedSort(const std::vector<int>& r, int old_ready, int last_sched) {
    const int new_ready = static_cast<int>(r.size());
    if (new_ready - old_ready == 1 && new_ready >= 2) {
      // `swap_sort` (`sched.c:2434-2447`): only the newly appended element is compared
      // against existing ready elements; prior relative comparisons remain intact!
      const int w = r[static_cast<size_t>(new_ready - 1)];
      for (int i = 0; i < new_ready - 1; ++i) {
        RecordPair(w, r[static_cast<size_t>(i)], last_sched);
      }
    } else if (new_ready - old_ready > 1) {
      // `qsort` (`sched.c:2377`): all pairs in `ready` are re-compared under `last_sched`.
      for (int i = 0; i < new_ready; ++i) {
        for (int j = i + 1; j < new_ready; ++j) {
          RecordPair(r[static_cast<size_t>(i)], r[static_cast<size_t>(j)], last_sched);
        }
      }
    }
  }

  int ChooseReplayInsn(const std::vector<int>& winning_group, int target, bool continue_on_conflict,
                       ForcedReplayResult* res) {
    bool target_in_group = false;
    for (int r : winning_group) {
      if (r == target) {
        target_in_group = true;
        break;
      }
    }
    if (!target_in_group) {
      if (!res->had_conflict) {
        res->first_conflict_target = target;
        res->first_conflict_competitor = winning_group.empty() ? -1 : winning_group[0];
      }
      res->had_conflict = true;
      if (!continue_on_conflict) {
        return -1;
      }
      int chosen = winning_group[0];
      int best_ph = sched_.PotentialHazard(chosen);
      for (size_t wi = 1; wi < winning_group.size(); ++wi) {
        const int c = winning_group[wi];
        const int c_ph = sched_.PotentialHazard(c);
        if (c_ph > best_ph || (c_ph == best_ph && c > chosen)) {
          best_ph = c_ph;
          chosen = c;
        }
      }
      return chosen;
    }
    const int target_ph = sched_.PotentialHazard(target);
    for (int c : winning_group) {
      if (c == target) {
        continue;
      }
      const int c_ph = sched_.PotentialHazard(c);
      if (c_ph > target_ph) {
        if (!res->had_conflict) {
          res->first_conflict_target = target;
          res->first_conflict_competitor = c;
        }
        res->had_conflict = true;
      } else if (c_ph == target_ph) {
        const CmpRecord& rec = CmpAt(target, c);
        if (!rec.valid || (rec.pri_u == rec.pri_v && rec.cls_u == rec.cls_v)) {
          res->constraints.push_back(Constraint{.must_have_greater_luid = target, .than = c});
        } else if (rec.pri_u < rec.pri_v || (rec.pri_u == rec.pri_v && rec.cls_u < rec.cls_v)) {
          if (!res->had_conflict) {
            res->first_conflict_target = target;
            res->first_conflict_competitor = c;
          }
          res->had_conflict = true;
        }
      }
    }
    return target;
  }

  ListScheduler sched_;
  int n_ = 0;
  std::vector<CmpRecord> last_cmp_;
};

}  // namespace

namespace detail {

ForcedReplayResult RunForcedReplay(absl::Span<const Insn> block, const DepGraph& graph,
                                   const RegFacts& facts, const MachineModel& mm, Phase phase,
                                   const absl::btree_set<int>& live_at_end,
                                   bool continue_on_conflict) {
  return ForcedReplayTracker(block, graph, facts, mm, phase, live_at_end).Run(continue_on_conflict);
}

// Mirrors `function.c:assign_parms` + `sched.c:3191-3215` +
// `config/mips/mips.c:4891-5063`: in block 0, leading hard-reg-source incoming
// parameter copies (`t = a0..a3 / $f12..$f14`, optionally wrapped in
// `subreg`/`sign_extend`/`zero_extend`/`sign_extract`/`zero_extract`) are
// emitted before every body insn and pinned ahead of `sched1`, so their
// pre-`sched2` LUID is strictly smaller than any body `(clobber ...)` marker.
std::vector<uint8_t> ComputeEntryParamCopyMaskForSched2(
    absl::Span<const Insn> block, absl::Span<const uint8_t> is_invisible_clobber,
    const MachineModel& mm) {
  const int n = static_cast<int>(block.size());
  std::vector<uint8_t> mask(static_cast<size_t>(n), 0);
  std::vector<uint8_t> written(kMipsFirstPseudoRegister, 0);
  auto is_sp_stack_addr = [](const RtlExpr& addr) {
    if (addr.IsHardReg() && addr.RegNo() == kMipsStackPointerRegno) return true;
    return addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].IsHardReg() &&
           addr.children[0].RegNo() == kMipsStackPointerRegno &&
           addr.children[1].op == RtlOp::kConstInt;
  };
  auto mark_parallel_clobbers = [&](const RtlExpr& pat) {
    if (pat.op != RtlOp::kParallel) {
      return;
    }
    for (const RtlExpr& elem : pat.children) {
      if (elem.op == RtlOp::kClobber && elem.children.size() == 1 && elem.children[0].IsHardReg()) {
        const int cr = elem.children[0].RegNo();
        if (cr >= 0 && cr < kMipsFirstPseudoRegister) {
          const int c_nr = std::max(1, mm.HardRegNRegs(cr, elem.children[0].mode));
          for (int w = 0; w < c_nr && cr + w < kMipsFirstPseudoRegister; ++w) {
            written[static_cast<size_t>(cr + w)] = 1;
          }
        }
      }
    }
  };
  for (int i = 0; i < n; ++i) {
    if (is_invisible_clobber[static_cast<size_t>(i)]) continue;
    const RtlExpr& pat = block[static_cast<size_t>(i)].pn.pattern;
    const RtlExpr* set = SingleSetOf(pat);
    if (set == nullptr) break;
    const RtlExpr& dst = set->SetDest();
    const RtlExpr& src = set->SetSrc();
    // Skip prologue `sp -= frame`, `fp = sp`, and callee-save stack stores.
    if (dst.IsHardReg() && dst.RegNo() == kMipsStackPointerRegno) {
      mark_parallel_clobbers(pat);
      continue;
    }
    if (dst.IsHardReg() && dst.RegNo() == kMipsFramePointerRegno && src.IsHardReg() &&
        src.RegNo() == kMipsStackPointerRegno) {
      mark_parallel_clobbers(pat);
      continue;
    }
    if (dst.op == RtlOp::kMem && !dst.children.empty() && is_sp_stack_addr(dst.children[0]) &&
        src.IsHardReg()) {
      const int sr = src.RegNo();
      const bool is_callee_save =
          (sr >= 16 && sr <= 23) || sr == 30 || sr == 31 || (sr >= 52 && sr <= 63);
      if (is_callee_save) {
        mark_parallel_clobbers(pat);
        continue;
      }
    }
    if (!dst.IsHardReg()) break;
    const int dst_r = dst.RegNo();
    if (dst_r <= 0 || dst_r == 28 || dst_r == kMipsStackPointerRegno || dst_r == 31 ||
        dst_r >= kMipsFirstPseudoRegister) {
      break;
    }
    const RtlExpr* unwrapped = &src;
    while (!unwrapped->children.empty() &&
           (unwrapped->op == RtlOp::kSubreg || unwrapped->op == RtlOp::kSignExtend ||
            unwrapped->op == RtlOp::kZeroExtend || unwrapped->op == RtlOp::kSignExtract ||
            unwrapped->op == RtlOp::kZeroExtract)) {
      unwrapped = &unwrapped->children[0];
    }
    if (!unwrapped->IsHardReg()) break;
    const int src_r = unwrapped->RegNo();
    const bool is_o32_arg_reg = (src_r >= 4 && src_r <= 7) || (src_r >= 44 && src_r <= 47);
    if (!is_o32_arg_reg || src_r == dst_r) break;
    const int src_nr = std::max(1, mm.HardRegNRegs(src_r, unwrapped->mode));
    bool src_clobbered = false;
    for (int w = 0; w < src_nr && src_r + w < kMipsFirstPseudoRegister; ++w) {
      if (written[static_cast<size_t>(src_r + w)]) src_clobbered = true;
    }
    if (src_clobbered) break;
    mask[static_cast<size_t>(i)] = 1;
    const int dst_nr = std::max(1, mm.HardRegNRegs(dst_r, dst.mode));
    for (int w = 0; w < dst_nr && dst_r + w < kMipsFirstPseudoRegister; ++w) {
      written[static_cast<size_t>(dst_r + w)] = 1;
    }
    mark_parallel_clobbers(pat);
  }
  return mask;
}

// Mirrors `optabs.c:2445-2488` (`emit_no_conflict_block`), `sched.c:1375-1388`
// (`insn_cost`), `sched.c:2581-2605` (`schedule_insn` / `queue_insn`),
// `config/mips/mips.md:153-159`, and `sched.c:2428` (`rank_for_schedule`
// `INSN_LUID` tie-break): `optabs.c:2445-2488` emits a pre-`sched1` `MEM` load
// `vis_idx` producing the `src_r` operand of `(clobber (reg:DI dh))`'s `SUBREG`
// word writes ahead of `clob_idx` (`clob_idx > vis_idx` because
// `ComputeClobberInsertPos` did not classify `vis_idx` as a `reload1.c:5641`
// spill-slot reload). In backward `sched1` scheduling, `vis_idx` has load
// latency `cost > 1` and queues in `insn_queue` while `clob_idx` has `cost == 1`
// and can commit first in reverse order, keeping `LUID(vis_idx) < LUID(clob_idx)`
// entering `sched2` so `rank_for_schedule` preserves `vis_idx` ahead of
// `clob_idx` in `sched2` output.
bool IsPreClobberExtendSrcLoadInsn(absl::Span<const Insn> block, int vis_idx, int clob_idx,
                                   const MachineModel& mm) {
  const int n = static_cast<int>(block.size());
  if (vis_idx < 0 || clob_idx <= vis_idx || clob_idx >= n) {
    return false;
  }
  const RtlExpr& cpat = block[static_cast<size_t>(clob_idx)].pn.pattern;
  if (cpat.op != RtlOp::kClobber || cpat.children.size() != 1 || !cpat.children[0].IsHardReg() ||
      cpat.children[0].mode != RtlMachineMode::kDi) {
    return false;
  }
  const int dh = cpat.children[0].RegNo();
  const int dl = dh + 1;
  const RtlExpr* vset = SingleSetOf(block[static_cast<size_t>(vis_idx)].pn.pattern);
  if (vset == nullptr || !vset->SetDest().IsHardReg() || vset->SetDest().IsArgPointerReg()) {
    return false;
  }
  const RtlExpr* vsrc = &vset->SetSrc();
  if ((vsrc->op == RtlOp::kSignExtend || vsrc->op == RtlOp::kZeroExtend) &&
      vsrc->children.size() == 1) {
    vsrc = &vsrc->children[0];
  }
  if (vsrc->op != RtlOp::kMem ||
      mm.TypeOf(block[static_cast<size_t>(vis_idx)].pn, Phase::kSched2) != InsnType::kLoad) {
    return false;
  }
  int src_r = vset->SetDest().RegNo();
  if (src_r <= 0 || src_r >= kMipsFirstPseudoRegister ||
      mm.HardRegNRegs(src_r, vset->SetDest().mode) != 1 || src_r == dh || src_r == dl) {
    return false;
  }
  auto elem_writes_reg = [&](const RtlExpr& elem, int target_r, bool allow_dh_subreg) {
    if ((elem.op != RtlOp::kSet && elem.op != RtlOp::kClobber) || elem.children.empty()) {
      return false;
    }
    const RtlExpr& d = elem.children[0];
    if (allow_dh_subreg && elem.op == RtlOp::kSet && d.op == RtlOp::kSubreg &&
        d.mode == RtlMachineMode::kSi && !d.children.empty() && d.children[0].IsHardReg() &&
        d.children[0].mode == RtlMachineMode::kDi && d.children[0].RegNo() == dh) {
      return false;
    }
    const RtlExpr* cur = &d;
    while ((cur->op == RtlOp::kSubreg || cur->op == RtlOp::kStrictLowPart ||
            cur->op == RtlOp::kZeroExtract || cur->op == RtlOp::kSignExtract) &&
           !cur->children.empty()) {
      cur = &cur->children[0];
    }
    if (!cur->IsHardReg() || cur->IsArgPointerReg()) {
      return false;
    }
    const int hr = cur->RegNo();
    const int hnr = std::max(1, mm.HardRegNRegs(hr, cur->mode));
    return hr <= target_r && target_r < hr + hnr;
  };
  auto pat_writes_reg = [&](const RtlExpr& pat, int target_r, bool allow_dh_subreg) {
    if (pat.op == RtlOp::kParallel) {
      return std::any_of(pat.children.begin(), pat.children.end(), [&](const RtlExpr& ch) {
        return elem_writes_reg(ch, target_r, allow_dh_subreg);
      });
    }
    return elem_writes_reg(pat, target_r, allow_dh_subreg);
  };
  for (int k = vis_idx + 1; k < n; ++k) {
    if (k == clob_idx) {
      continue;
    }
    const Insn& kin = block[static_cast<size_t>(k)];
    if (kin.kind == Insn::Kind::kCall || kin.kind == Insn::Kind::kJump) {
      return false;
    }
    const RtlExpr& kpat = kin.pn.pattern;
    if (kpat.op == RtlOp::kSet && kpat.children.size() == 2 &&
        kpat.SetDest().op == RtlOp::kSubreg && kpat.SetDest().mode == RtlMachineMode::kSi &&
        !kpat.SetDest().children.empty() && kpat.SetDest().children[0].IsHardReg() &&
        kpat.SetDest().children[0].mode == RtlMachineMode::kDi &&
        kpat.SetDest().children[0].RegNo() == dh && kpat.SetSrc().ContainsReg(src_r)) {
      return true;
    }
    if (kpat.op == RtlOp::kSet && kpat.children.size() == 2 && kpat.SetDest().IsHardReg() &&
        !kpat.SetDest().IsArgPointerReg() && kpat.SetSrc().op == RtlOp::kAshift &&
        kpat.SetSrc().children.size() == 2 && kpat.SetSrc().children[1].IsConstInt() &&
        (kpat.SetSrc().children[1].int_val == 16 || kpat.SetSrc().children[1].int_val == 24) &&
        kpat.SetSrc().children[0].ContainsReg(src_r)) {
      const int sh_r = kpat.SetDest().RegNo();
      if (sh_r > 0 && sh_r < kMipsFirstPseudoRegister && sh_r != dh && sh_r != dl) {
        src_r = sh_r;
        continue;
      }
    }
    if (pat_writes_reg(kpat, src_r, /*allow_dh_subreg=*/false)) {
      return false;
    }
    if (k > clob_idx && (pat_writes_reg(kpat, dh, /*allow_dh_subreg=*/true) ||
                         pat_writes_reg(kpat, dl, /*allow_dh_subreg=*/true))) {
      return false;
    }
  }
  return false;
}

std::optional<std::vector<int>> AlignInvisibleNoConflictClobbersForSched2(
    absl::Span<const Insn> block, absl::Span<const uint8_t> is_invisible_clobber,
    const RegFacts& facts, const MachineModel& mm, const absl::btree_set<int>& live_at_end,
    bool is_entry_block) {
  const int n = static_cast<int>(block.size());
  if (n == 0 || static_cast<int>(is_invisible_clobber.size()) != n) {
    return std::nullopt;
  }
  bool any_clobber = false;
  int first_visible_idx = -1;
  int total_mem_ops = 0;
  for (int i = 0; i < n; ++i) {
    if (is_invisible_clobber[static_cast<size_t>(i)]) {
      any_clobber = true;
    } else if (first_visible_idx < 0) {
      first_visible_idx = i;
    }
    block[static_cast<size_t>(i)].pn.pattern.Visit([&](const RtlExpr& e) {
      if (e.op == RtlOp::kMem) {
        ++total_mem_ops;
      }
    });
  }
  if (!any_clobber || first_visible_idx < 0) {
    return std::nullopt;
  }
  if (IsAchievable(block, facts, mm, Phase::kSched2, live_at_end)) {
    return std::nullopt;
  }

  // Mirrors `config/mips/mips.c:4891-5063` (`mips_expand_prologue`): the
  // prologue stack allocation (`sp -= frame_size`) is always emitted before
  // every body insn and every `(clobber/use ...)` marker, so its pre-`sched2`
  // LUID is strictly smaller even when `sched2` hoists non-stack loads ahead
  // of `sp -= frame_size` (`idx > first_visible_idx`).
  const auto is_prologue_sp_alloc = [&](int idx) -> bool {
    if (idx < 0 || idx >= n) {
      return false;
    }
    const RtlExpr* set = SingleSetOf(block[static_cast<size_t>(idx)].pn.pattern);
    if (set == nullptr || !set->SetDest().IsHardReg() ||
        set->SetDest().RegNo() != kMipsStackPointerRegno) {
      return false;
    }
    const RtlExpr& src = set->SetSrc();
    if (src.children.size() != 2 || !src.children[0].IsHardReg() ||
        src.children[0].RegNo() != kMipsStackPointerRegno) {
      return false;
    }
    if (src.op == RtlOp::kPlus) {
      return src.children[1].IsConstInt() ? (src.children[1].int_val < 0)
                                          : (idx == first_visible_idx);
    }
    if (src.op == RtlOp::kMinus) {
      return src.children[1].IsConstInt() ? (src.children[1].int_val > 0)
                                          : (idx == first_visible_idx);
    }
    return false;
  };
  const bool may_have_pending_flush_shift = (total_mem_ops > 32);

  const DepGraph graph = Analyze(block, facts, mm, Phase::kSched2);
  // Mirrors `sched.c:2223-2257` (`sched_analyze` for `CALL_INSN` /
  // `flush_pending_lists`), `optabs.c:2485-2498` (`emit_no_conflict_block`),
  // and `reload1.c:2928-2934` (`eliminate_regs` `case SUBREG`): `(use (mem ...))`
  // and spilled `(clobber (mem ...))` markers sit together late at their first
  // `SUBREG` access in `.09.greg` (`LUID > LUID(earlier_vis)`), whereas
  // pre-`sched1` `(clobber (reg ...))` markers whose `LOG_LINKS` depend only on
  // a `CALL_INSN` (or another invisible marker) are unconstrained after the
  // call and hoist immediately after the call rather than sitting behind
  // hoisted post-call caller-save restores.
  const auto has_call_only_deps = [&](int idx) -> bool {
    const auto& links = graph.log_links[static_cast<size_t>(idx)];
    return !links.empty() && std::all_of(links.begin(), links.end(), [&](const Link& l) {
      return l.target >= 0 && l.target < n &&
             (block[static_cast<size_t>(l.target)].kind == Insn::Kind::kCall ||
              is_invisible_clobber[static_cast<size_t>(l.target)]);
    });
  };
  const auto is_mem_invisible = [&](int idx) -> bool {
    const RtlExpr& pat = block[static_cast<size_t>(idx)].pn.pattern;
    return pat.op == RtlOp::kUse ||
           (pat.op == RtlOp::kClobber && pat.children.size() == 1 && pat.children[0].IsMem());
  };
  const auto is_sp_load_vis = [&](int idx) -> bool {
    if (idx < 0 || idx >= n || is_invisible_clobber[static_cast<size_t>(idx)]) {
      return false;
    }
    const RtlExpr* set = SingleSetOf(block[static_cast<size_t>(idx)].pn.pattern);
    if (set == nullptr || !set->SetDest().IsHardReg() || set->SetSrc().op != RtlOp::kMem ||
        set->SetSrc().children.empty()) {
      return false;
    }
    const RtlExpr& addr = set->SetSrc().children[0];
    const auto is_stack_base = [&](int regno) {
      return regno == kMipsStackPointerRegno ||
             (facts.frame_pointer_needed && regno == kMipsFramePointerRegno);
    };
    if (addr.IsHardReg() && is_stack_base(addr.RegNo())) {
      return true;
    }
    return addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].IsHardReg() &&
           is_stack_base(addr.children[0].RegNo()) && addr.children[1].op == RtlOp::kConstInt;
  };
  const auto is_noncall_bounded_reg_clobber = [&](int idx) -> bool {
    return !is_mem_invisible(idx) && !has_call_only_deps(idx) &&
           !graph.log_links[static_cast<size_t>(idx)].empty();
  };
  bool has_mem_invisible = false;
  bool has_noncall_bounded_reg_clobber = false;
  for (int i = 0; i < n; ++i) {
    if (!is_invisible_clobber[static_cast<size_t>(i)]) continue;
    if (is_mem_invisible(i)) has_mem_invisible = true;
    if (is_noncall_bounded_reg_clobber(i)) has_noncall_bounded_reg_clobber = true;
  }
  const std::vector<uint8_t> entry_param_mask =
      is_entry_block ? ComputeEntryParamCopyMaskForSched2(block, is_invisible_clobber, mm)
                     : std::vector<uint8_t>(static_cast<size_t>(n), 0);
  const bool has_entry_param_copy =
      std::any_of(entry_param_mask.begin(), entry_param_mask.end(), [](uint8_t v) { return v; });
  enum class LateInvisibleMode { kNone, kMemOnly, kBoundedAll, kAllInvisible };
  auto run_align = [&](LateInvisibleMode late_mode,
                       bool defer_entry_params) -> std::optional<std::vector<int>> {
    ListScheduler sched(block, graph, facts, mm, Phase::kSched2, live_at_end);
    std::vector<int> ready;
    sched.InitTailPinningAndPriorities(&ready);

    int q_ptr = 0;
    int clock = 0;
    std::vector<bool> scheduled(static_cast<size_t>(n), false);
    std::vector<int> rev_order;
    rev_order.reserve(static_cast<size_t>(n));
    int vis_cursor = n - 1;
    int steps = 0;
    const int max_steps = n * 4 + 64;

    while (static_cast<int>(rev_order.size()) < n && steps++ < max_steps) {
      while (vis_cursor >= 0 && (scheduled[static_cast<size_t>(vis_cursor)] ||
                                 is_invisible_clobber[static_cast<size_t>(vis_cursor)])) {
        --vis_cursor;
      }
      if (!sched.AdvanceClockAndPopQueue(&ready, &clock, &q_ptr)) {
        return std::nullopt;
      }
      std::vector<int> winning_group;
      if (!SelectWinningGroupFromReady(&sched, &ready, clock, q_ptr, &winning_group)) {
        continue;
      }

      std::vector<int> clobbers_in_group;
      bool vis_in_group = false;
      int max_ph = -1;
      for (int r : winning_group) {
        max_ph = std::max(max_ph, sched.PotentialHazard(r));
        if (is_invisible_clobber[static_cast<size_t>(r)]) {
          clobbers_in_group.push_back(r);
        } else if (r == vis_cursor) {
          vis_in_group = true;
        }
      }

      // Mirrors `reload1.c:2928-2934` (`eliminate_regs` `case SUBREG`),
      // `optabs.c:2487-2493, 2520-2523` (`emit_no_conflict_block`), and
      // `sched.c:2385-2429` (`rank_for_schedule`): when `reload`-synthesized
      // `(use/clobber (mem ...))` markers are present (`has_mem_invisible`), try
      // `kBoundedAll` first so co-located spilled-`SUBREG` markers stay late at
      // their post-reload accesses before falling back to `kMemOnly`/`kNone`;
      // otherwise pure register `(clobber (reg:DI ...)) (REG_LIBCALL)` markers
      // existed on fresh pseudos before `sched1` and hoist early (respecting any
      // post-reload `LOG_LINKS` anti-deps) in `kNone`, falling back to
      // `kBoundedAll` and `kAllInvisible` only if needed for `kSched2`.
      int ready_late_invis = -1;
      const bool vis_is_sp_load = vis_in_group && is_sp_load_vis(vis_cursor);
      for (int c : clobbers_in_group) {
        if (c <= vis_cursor || sched.PotentialHazard(c) != max_ph) {
          continue;
        }
        // Mirrors `optabs.c:2445-2488`, `sched.c:1375-1388, 1438, 1732,
        // 2469-2548, 2581-2605`, and `config/mips/mips.md:153-159`: when `c`
        // has a predecessor in `graph.log_links[c]` (so `c` is bounded at the
        // same priority as `vis_cursor` rather than floating unconstrained at
        // minimum `priority == 1` behind `birthing_insn_p`-promoted loads),
        // `vis_cursor`'s `cost > 1` load queues in `insn_queue` while `c`
        // (`cost == 1`) commits first in reverse order during `sched1`,
        // keeping `LUID(vis_cursor) < LUID(c)` entering `sched2`.
        if (vis_in_group && !graph.log_links[static_cast<size_t>(c)].empty() &&
            IsPreClobberExtendSrcLoadInsn(block, vis_cursor, c, mm)) {
          ready_late_invis = std::max(ready_late_invis, c);
          continue;
        }
        if (late_mode != LateInvisibleMode::kNone) {
          const bool mem_late = is_mem_invisible(c) && !(vis_is_sp_load && has_call_only_deps(c));
          const bool allow_late = (late_mode == LateInvisibleMode::kAllInvisible) ||
                                  (late_mode == LateInvisibleMode::kMemOnly && mem_late) ||
                                  (late_mode == LateInvisibleMode::kBoundedAll &&
                                   (mem_late || is_noncall_bounded_reg_clobber(c)));
          if (allow_late) {
            ready_late_invis = std::max(ready_late_invis, c);
          }
        }
      }

      int chosen = -1;
      const bool is_entry_prefix_vis = is_prologue_sp_alloc(vis_cursor) ||
                                       (defer_entry_params && vis_cursor >= 0 && vis_cursor < n &&
                                        entry_param_mask[static_cast<size_t>(vis_cursor)] != 0);
      const bool defer_sp_for_clobber = is_entry_prefix_vis && !clobbers_in_group.empty() &&
                                        sched.PotentialHazard(vis_cursor) == 0;
      if (ready_late_invis >= 0) {
        chosen = ready_late_invis;
      } else if (vis_in_group && !defer_sp_for_clobber &&
                 sched.PotentialHazard(vis_cursor) == max_ph) {
        chosen = vis_cursor;
      } else if (!clobbers_in_group.empty()) {
        for (int c : clobbers_in_group) {
          for (const Link& l : sched.LogLinks(c)) {
            if (vis_cursor >= 0 && l.target == vis_cursor) {
              if (chosen < 0 || (block[static_cast<size_t>(c)].pn.pattern.op == RtlOp::kUse &&
                                 block[static_cast<size_t>(chosen)].pn.pattern.op != RtlOp::kUse)) {
                chosen = c;
              }
              break;
            }
          }
        }
        if (chosen < 0) {
          for (int c : clobbers_in_group) {
            const bool blocks_vis =
                std::any_of(sched.LogLinks(c).begin(), sched.LogLinks(c).end(), [&](const Link& l) {
                  return l.target >= 0 && l.target < n &&
                         !scheduled[static_cast<size_t>(l.target)] &&
                         !is_invisible_clobber[static_cast<size_t>(l.target)] &&
                         entry_param_mask[static_cast<size_t>(l.target)] == 0;
                });
            if (!blocks_vis && c > chosen) {
              chosen = c;
            }
          }
        }
        if (chosen < 0) {
          chosen = *std::max_element(clobbers_in_group.begin(), clobbers_in_group.end());
        }
      } else if (may_have_pending_flush_shift && vis_cursor >= 0 &&
                 sched.TryAdvanceQueueUntilInsnReady(vis_cursor, &ready, &clock, &q_ptr)) {
        // `sched.c:1740-1748` (`pending_lists_length > 32`): a post-`sched2`
        // flush-boundary shift can artificially free an earlier visible store
        // ahead of `vis_cursor` before `InvertBlockOrder` dissolves the flush.
        // Force-commit the ready/queued `vis_cursor` so invisible clobbers still
        // reach their exact `sched2` slots, then verify via `IsAchievable` below.
        chosen = vis_cursor;
      } else {
        return std::nullopt;
      }

      if (!CommitScheduledGroup(&sched, chosen, &ready, clock, q_ptr, &scheduled, &rev_order,
                                /*cursor_opt=*/nullptr, /*require_cursor_match=*/false)) {
        return std::nullopt;
      }
    }

    if (static_cast<int>(rev_order.size()) != n) {
      return std::nullopt;
    }
    std::vector<int> new_order(rev_order.rbegin(), rev_order.rend());
    std::vector<Insn> reordered;
    reordered.reserve(static_cast<size_t>(n));
    for (int pos = 0; pos < n; ++pos) {
      Insn copy = block[static_cast<size_t>(new_order[static_cast<size_t>(pos)])];
      copy.luid = pos;
      reordered.push_back(std::move(copy));
    }
    if (!IsAchievable(reordered, facts, mm, Phase::kSched2, live_at_end)) {
      return std::nullopt;
    }
    return new_order;
  };
  auto run_align_prefer_entry =
      [&](LateInvisibleMode late_mode) -> std::optional<std::vector<int>> {
    if (has_entry_param_copy) {
      if (auto res = run_align(late_mode, /*defer_entry_params=*/true); res.has_value()) {
        return res;
      }
    }
    return run_align(late_mode, /*defer_entry_params=*/false);
  };
  if (has_mem_invisible) {
    if (auto late_bounded = run_align_prefer_entry(LateInvisibleMode::kBoundedAll);
        late_bounded.has_value()) {
      return late_bounded;
    }
    if (auto late_mem = run_align_prefer_entry(LateInvisibleMode::kMemOnly); late_mem.has_value()) {
      return late_mem;
    }
  }
  if (auto early_all = run_align_prefer_entry(LateInvisibleMode::kNone); early_all.has_value()) {
    return early_all;
  }
  if (!has_mem_invisible && has_noncall_bounded_reg_clobber) {
    if (auto late_bounded = run_align_prefer_entry(LateInvisibleMode::kBoundedAll);
        late_bounded.has_value()) {
      return late_bounded;
    }
  }
  return run_align_prefer_entry(LateInvisibleMode::kAllInvisible);
}

}  // namespace detail

namespace {

ScheduleResult SchedulePtrs(absl::Span<const Insn* const> block_ptrs, const DepGraph& graph,
                            absl::Span<const PrecomputedUnitInfo> unit_info, const RegFacts& facts,
                            const MachineModel& mm, Phase phase,
                            const absl::btree_set<int>& live_at_end, bool use_pos_as_luid,
                            bool record_trace) {
  return ListScheduler(block_ptrs, graph, unit_info, facts, mm, phase, live_at_end, use_pos_as_luid)
      .Run(record_trace);
}

}  // namespace

ScheduleResult Schedule(absl::Span<const Insn> block, const DepGraph& graph, const RegFacts& facts,
                        const MachineModel& mm, Phase phase,
                        const absl::btree_set<int>& live_at_end) {
  return ListScheduler(block, graph, facts, mm, phase, live_at_end).Run(/*record_trace=*/true);
}

// =============================================================================
// 6. UpdateLife (`sched.c:3415-3942`)
// =============================================================================

namespace {

LifeResult UpdateLifeFromLiveAtEnd(absl::Span<const Insn> scheduled,
                                   const absl::btree_set<int>& live_at_end, const MachineModel& mm,
                                   Phase phase) {
  LifeResult res;
  res.notes.resize(scheduled.size());
  if (phase == Phase::kSched2) {
    for (size_t i = 0; i < scheduled.size(); ++i) {
      res.notes[i] = scheduled[i].pn.reg_notes;
    }
    return res;
  }

  absl::btree_set<int> bb_live = live_at_end;
  struct SometimesEntry {
    int regno = 0;
    int live_length = 0;
    int calls_crossed = 0;
  };
  absl::btree_set<int> old_live = bb_live;
  std::vector<SometimesEntry> sometimes;
  for (int r : bb_live) {
    sometimes.push_back(SometimesEntry{.regno = r});
  }

  // Backward scan mirroring `sched.c:3764-3882`.
  for (size_t idx = scheduled.size(); idx > 0; --idx) {
    const Insn& insn = scheduled[idx - 1];
    const RtlExpr& pat = insn.pn.pattern;
    if (pat.op == RtlOp::kSet || pat.op == RtlOp::kClobber) {
      SchedNoteSet(pat, /*death=*/true, mm, &bb_live);
    } else if (pat.op == RtlOp::kParallel) {
      for (size_t j = pat.children.size(); j > 0; --j) {
        const RtlExpr& ch = pat.children[j - 1];
        if (ch.op == RtlOp::kSet || ch.op == RtlOp::kClobber) {
          SchedNoteSet(ch, /*death=*/true, mm, &bb_live);
        }
      }
    }

    if (insn.kind == Insn::Kind::kCall) {
      for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
        if (mm.CallUsed(r)) {
          bb_live.erase(r);
        }
      }
      for (SometimesEntry& p : sometimes) {
        if (bb_live.contains(p.regno)) {
          p.calls_crossed += 1;
        }
      }
    }

    AttachDeathsInsn(insn, mm, old_live, &bb_live, &res.notes[idx - 1]);

    for (int r : bb_live) {
      if (!old_live.contains(r)) {
        old_live.insert(r);
        sometimes.push_back(SometimesEntry{.regno = r});
      }
    }

    for (size_t i = 0; i < sometimes.size();) {
      SometimesEntry& p = sometimes[i];
      p.live_length += 1;
      if (!bb_live.contains(p.regno)) {
        res.sched_live_length[p.regno] += p.live_length;
        res.sched_calls_crossed[p.regno] += p.calls_crossed;
        old_live.erase(p.regno);
        sometimes[i] = sometimes.back();
        sometimes.pop_back();
      } else {
        ++i;
      }
    }
  }

  // `finish_sometimes_live` (`sched.c:3941-3942`).
  for (const SometimesEntry& p : sometimes) {
    res.sched_live_length[p.regno] += p.live_length;
    res.sched_calls_crossed[p.regno] += p.calls_crossed;
  }
  return res;
}

}  // namespace

LifeResult UpdateLife(absl::Span<const Insn> scheduled, const absl::btree_set<int>& live_at_start,
                      absl::Span<const Insn> block0_pinned_prefix, const RegFacts& /*facts*/,
                      const MachineModel& mm, Phase phase) {
  if (phase == Phase::kSched2) {
    return UpdateLifeFromLiveAtEnd(scheduled, {}, mm, phase);
  }
  // Forward pass to reconstruct `bb_live_regs` at end of block (`sched.c:3417-3611`).
  absl::btree_set<int> bb_live = live_at_start;
  for (const Insn& pref : block0_pinned_prefix) {
    ApplyForwardInsnLivenessStep(pref, mm, &bb_live);
  }
  for (const Insn& insn : scheduled) {
    ApplyForwardInsnLivenessStep(insn, mm, &bb_live);
  }
  return UpdateLifeFromLiveAtEnd(scheduled, bb_live, mm, phase);
}

// =============================================================================
// 7. RunScheduleInsns (full forward CFG pass, `sched.c:4665-4967`)
// =============================================================================

namespace {

// Mirrors `rtlanal.c:rtx_equal_p`: compares RTL expressions ignoring per-rtx
// metadata flags (`/v`, `/u`, `/i`, `/s`, `/f`) so `(reg/v:SI 4 a0)` equals
// `(reg:SI 4 a0)` for post-reload no-op move deletion (`sched.c:4804`).
bool RtxEqualP(const RtlExpr& a, const RtlExpr& b) {
  if (a.op != b.op || a.mode != b.mode) {
    return false;
  }
  switch (a.op) {
    case RtlOp::kReg:
      return a.RegNo() == b.RegNo();
    case RtlOp::kConstInt:
      return a.int_val == b.int_val;
    case RtlOp::kSymbolRef:
    case RtlOp::kLabelRef:
    case RtlOp::kCodeLabel:
      return a.str_val == b.str_val;
    case RtlOp::kScratch:
      return false;
    default:
      break;
  }
  if (a.int_val != b.int_val || a.str_val != b.str_val || a.children.size() != b.children.size()) {
    return false;
  }
  for (size_t i = 0; i < a.children.size(); ++i) {
    if (!RtxEqualP(a.children[i], b.children[i])) {
      return false;
    }
  }
  return true;
}

void InitializeSched1FlowSideband(const RtlControlFlowGraph& in,
                                  const RtlControlFlowGraph& live_cfg, RtlControlFlowGraph* out) {
  // Mirrors `FunctionHooks::RunScheduleInsns` (`flow_analysis` + `RestoreExistingFlowState`):
  // rebuild `reg_n_sets`, `reg_live_length`, and `reg_n_calls_crossed` from active RTL
  // flow stats (computed with `flow.c:1478-1518, 1705-1796` `insn_dead_p`), preserving
  // positive `saved_live_length` on phantom pseudos that still carry `saved_n_refs > 0`
  // (`function_hooks.cc:3277-3348`).
  auto active_in_gcc_flow = [&](int r) -> bool {
    const auto active_it = live_cfg.sideband.reg_live_length.find(r);
    return active_it != live_cfg.sideband.reg_live_length.end() && active_it->second > 0;
  };

  out->sideband.reg_n_sets.clear();
  for (const auto& [r, sets] : live_cfg.sideband.reg_n_sets) {
    if (active_in_gcc_flow(r)) {
      out->sideband.reg_n_sets[r] = sets;
    }
  }
  for (const auto& [r, sets] : in.sideband.reg_n_sets) {
    if (sets > 0 && active_in_gcc_flow(r)) {
      out->sideband.reg_n_sets[r] = sets;
    }
  }
  out->sideband.reg_live_length.clear();
  for (const auto& [r, len] : live_cfg.sideband.reg_live_length) {
    if (active_in_gcc_flow(r)) {
      out->sideband.reg_live_length[r] = len;
    }
  }
  out->sideband.reg_n_calls_crossed.clear();
  for (const auto& [r, cc] : live_cfg.sideband.reg_n_calls_crossed) {
    if (active_in_gcc_flow(r)) {
      out->sideband.reg_n_calls_crossed[r] = cc;
    }
  }
  for (const auto& [r, len] : in.sideband.reg_live_length) {
    if (len == 0) {
      continue;
    }
    const auto ref_it = in.sideband.reg_n_refs.find(r);
    const bool has_saved_refs = (ref_it != in.sideband.reg_n_refs.end() && ref_it->second > 0);
    if (active_in_gcc_flow(r) || has_saved_refs) {
      out->sideband.reg_live_length[r] = len;
    }
  }
  for (const auto& [r, cc] : in.sideband.reg_n_calls_crossed) {
    if (active_in_gcc_flow(r)) {
      out->sideband.reg_n_calls_crossed[r] = cc;
    }
  }
}

// Mirrors `flow.c:2076-2092`, `sched.c:1451-1497, 3191-3215`: attaches each
// skipped block-0 parameter-copy prefix definition reaching the end of the
// prefix onto every `sched_block` reader of `def_reg` so `ListScheduler` can
// bind exact first-reader `LOG_LINKS` dynamically in candidate order.
void AttachBlock0PrefixFlowLinks(absl::Span<const Insn> prefix_insns,
                                 std::vector<Insn>* sched_block) {
  if (prefix_insns.empty() || sched_block->empty()) {
    return;
  }
  auto has_asm_operands = [](const auto& self, const RtlExpr& e) -> bool {
    if (e.op == RtlOp::kAsmOperands) {
      return true;
    }
    for (const RtlExpr& ch : e.children) {
      if (self(self, ch)) {
        return true;
      }
    }
    return false;
  };
  absl::btree_map<int, Insn::PrefixFlowLink> live_prefix_defs;
  absl::btree_set<int> consumed_or_killed_in_prefix;
  for (size_t rev = prefix_insns.size(); rev > 0; --rev) {
    const size_t p = rev - 1;
    const RtlExpr& pat = prefix_insns[p].pn.pattern;
    if (pat.op != RtlOp::kSet || pat.children.size() < 2) {
      continue;
    }
    const RtlExpr* dst = &pat.SetDest();
    while (dst->op == RtlOp::kSubreg && !dst->children.empty()) {
      dst = &dst->children[0];
    }
    if (dst->op == RtlOp::kReg && !dst->IsArgPointerReg() && dst->RegNo() >= 0) {
      const int r = dst->RegNo();
      if (!consumed_or_killed_in_prefix.contains(r)) {
        live_prefix_defs[r] = Insn::PrefixFlowLink{
            .prefix_idx = static_cast<int>(p), .def_reg = r, .pn = prefix_insns[p].pn};
        consumed_or_killed_in_prefix.insert(r);
      }
    }
    auto mark_src_consumed = [&](const auto& self, const RtlExpr& e) -> void {
      if (e.op == RtlOp::kReg && !e.IsArgPointerReg() && e.RegNo() >= 0) {
        consumed_or_killed_in_prefix.insert(e.RegNo());
        return;
      }
      for (const RtlExpr& ch : e.children) {
        self(self, ch);
      }
    };
    mark_src_consumed(mark_src_consumed, pat.SetSrc());
  }

  if (live_prefix_defs.empty()) {
    return;
  }
  for (Insn& insn : *sched_block) {
    absl::btree_set<int> read_regs;
    auto mark_reads = [&](const auto& self, const RtlExpr& e) -> void {
      if (e.op == RtlOp::kSet && e.children.size() == 2) {
        if (e.SetDest().op == RtlOp::kMem && !e.SetDest().children.empty()) {
          self(self, e.SetDest().children[0]);
        } else if (e.SetDest().op != RtlOp::kReg && e.SetDest().op != RtlOp::kPc) {
          self(self, e.SetDest());
        }
        self(self, e.SetSrc());
        return;
      }
      if (e.op == RtlOp::kClobber) {
        return;
      }
      if (e.op == RtlOp::kReg && !e.IsArgPointerReg() && e.RegNo() >= 0) {
        read_regs.insert(e.RegNo());
        return;
      }
      for (const RtlExpr& ch : e.children) {
        self(self, ch);
      }
    };
    mark_reads(mark_reads, insn.pn.pattern);
    if (insn.kind == Insn::Kind::kCall) {
      for (const RtlExpr& fu : insn.pn.call_fusage) {
        if (fu.op == RtlOp::kUse) {
          mark_reads(mark_reads, fu);
        }
      }
    }
    const bool is_asm = has_asm_operands(has_asm_operands, insn.pn.pattern);
    for (int r : read_regs) {
      if (r < kMipsFirstPseudoRegister && is_asm) {
        continue;
      }
      if (const auto it = live_prefix_defs.find(r); it != live_prefix_defs.end()) {
        insn.prefix_flow_links.push_back(it->second);
      }
    }
  }
}

}  // namespace

// Mirrors `calls.c:436-437, 2225-2236`, `optabs.c:2485-2526, 2554-2618`, and
// `sched.c:2251-2257, 4803-4821`: tracks open `REG_LIBCALL`..`REG_RETVAL`
// scopes distinguishing `emit_libcall_block` (`is_const_call = true`) from
// `emit_no_conflict_block` (`is_const_call = false`, whose closing self-move
// `REG_RETVAL` is deleted by `sched2` at `sched.c:4803-4821`).
void UpdateConstCallAndLibcallStack(Insn* insn, std::vector<LibcallScopeEntry>* open_libcalls) {
  if (insn == nullptr || open_libcalls == nullptr) {
    return;
  }
  bool has_no_conflict = false;
  int libcall_notes = 0;
  int retval_notes = 0;
  for (const RtlRegNote& note : insn->pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegNoConflict) {
      has_no_conflict = true;
    } else if (note.kind == RtlMachineMode::kRegLibcall) {
      ++libcall_notes;
    } else if (note.kind == RtlMachineMode::kRegRetval) {
      ++retval_notes;
    }
  }
  const bool is_no_conflict_opener = (insn->pn.pattern.op == RtlOp::kClobber) || has_no_conflict;
  for (int k = 0; k < libcall_notes; ++k) {
    open_libcalls->push_back(LibcallScopeEntry{.is_const_call = !is_no_conflict_opener});
  }
  const bool in_const_libcall =
      std::any_of(open_libcalls->begin(), open_libcalls->end(),
                  [](const LibcallScopeEntry& entry) { return entry.is_const_call; });
  if (insn->kind == Insn::Kind::kCall) {
    if (insn->pn.pattern.flags.unchanging || in_const_libcall) {
      insn->is_const_call = true;
    }
    for (auto it = open_libcalls->rbegin(); it != open_libcalls->rend(); ++it) {
      if (it->is_const_call && !it->saw_call) {
        it->saw_call = true;
        break;
      }
    }
  }
  if (retval_notes > 0 && !open_libcalls->empty()) {
    const RtlExpr* single_set = SingleSetOf(insn->pn.pattern);
    const bool is_no_conflict_closer =
        has_no_conflict ||
        (single_set != nullptr && RtxEqualP(single_set->SetSrc(), single_set->SetDest()));
    const bool target_entry = !is_no_conflict_closer;
    for (int k = 0; k < retval_notes && !open_libcalls->empty(); ++k) {
      auto match_it = open_libcalls->end();
      if (!has_no_conflict) {
        for (auto it = open_libcalls->end(); it != open_libcalls->begin();) {
          --it;
          if (it->is_const_call && it->saw_call) {
            match_it = it;
            break;
          }
        }
      }
      if (match_it == open_libcalls->end()) {
        for (auto it = open_libcalls->end(); it != open_libcalls->begin();) {
          --it;
          if (it->is_const_call == target_entry) {
            match_it = it;
            break;
          }
        }
      }
      if (match_it != open_libcalls->end()) {
        open_libcalls->erase(match_it);
      } else {
        open_libcalls->pop_back();
      }
    }
  }
}

RtlControlFlowGraph RunScheduleInsns(const RtlControlFlowGraph& in,
                                     const CompilationProfile& profile, Phase phase) {
  if (in.rpo_blocks.empty()) {
    return in;
  }
  std::vector<std::string> effective_flags;
  effective_flags.reserve(profile.c_flags.size() + 1);
  effective_flags.push_back(absl::StrCat("-O", profile.optimize_level));
  effective_flags.insert(effective_flags.end(), profile.c_flags.begin(), profile.c_flags.end());
  const ParsedCompilerFlags flags = ParsedCompilerFlags::Parse(effective_flags);

  RtlControlFlowGraph out = in;
  out.pass = (phase == Phase::kSched1) ? RtlPassKind::kSched : RtlPassKind::kSched2;
  const bool active = (phase == Phase::kSched1) ? flags.RunsSched1() : flags.RunsSched2();
  if (!active) {
    return out;
  }

  const MachineModel mm = MachineModel::FromProfile(profile);
  // Pre-compute baseline `basic_block_live_at_start` and fresh flow stats uniformly
  // (zero B4 branching).
  RtlControlFlowGraph live_cfg = in;
  ReconstructRtlLiveness(&live_cfg, profile,
                         {.reload_completed = (phase == Phase::kSched2),
                          .update_reg_notes = false,
                          .preserve_phantom_pseudos = false,
                          .model_dead_insn_elimination = (phase == Phase::kSched1)});
  RegFacts facts = RegFacts::FromCfg(in, profile, phase);

  if (phase == Phase::kSched1) {
    InitializeSched1FlowSideband(in, live_cfg, &out);
    facts.reg_n_sets.clear();
    for (const auto& [r, sets] : out.sideband.reg_n_sets) {
      facts.reg_n_sets[r] = sets;
    }
  }

  absl::btree_map<int, int> total_sched_live_length;
  absl::btree_map<int, int> total_sched_calls_crossed;

  std::vector<LibcallScopeEntry> open_libcall_is_const_call;

  for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = out.rpo_blocks[b];
    if (blk.rtl_insns.size() != blk.instructions.size()) {
      blk.SyncRtlInsnsFromInstructions();
    }
    if (blk.instructions.empty()) {
      continue;
    }

    // Parse raw block items, preserving loop notes and `call_fusage`.
    struct RawItem {
      bool is_note = false;
      RtlLoopNoteKind note_kind = RtlLoopNoteKind::kLoopBeg;
      Insn insn;
      std::string raw_text;
      bool valid = false;
    };
    std::vector<RawItem> items;
    items.reserve(blk.instructions.size());
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      RawItem item;
      item.raw_text = blk.instructions[i];
      const auto loop_k = (i < blk.rtl_insns.size() && blk.rtl_insns[i].loop_note_kind.has_value())
                              ? blk.rtl_insns[i].loop_note_kind
                              : ParseRtlLoopNoteKind(blk.instructions[i]);
      if (loop_k.has_value()) {
        item.is_note = true;
        item.note_kind = *loop_k;
        item.valid = true;
        items.push_back(std::move(item));
        continue;
      }
      auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        items.push_back(std::move(item));
        continue;
      }
      if (i < blk.rtl_insns.size() && blk.rtl_insns[i].has_explicit_call_fusage &&
          !parsed->has_explicit_call_fusage) {
        parsed->has_explicit_call_fusage = true;
        parsed->call_fusage = blk.rtl_insns[i].call_fusage;
      }
      item.valid = true;
      item.insn.pn = std::move(*parsed);
      item.insn.kind = ClassifyInsnKind(item.insn.pn.pattern);
      UpdateConstCallAndLibcallStack(&item.insn, &open_libcall_is_const_call);
      items.push_back(std::move(item));
    }

    // Per-block pre-pass (`sched.c:4784-4852`):
    // - `kSched2`: delete non-block-ending no-op self-moves (`sched.c:4803-4821`).
    // - `kSched1`: `try_split` + `update_flow_info` for `large_int` (`sched.c:4825-4848`).
    size_t last_real_insn_idx = items.size();
    for (size_t i = items.size(); i > 0; --i) {
      if (!items[i - 1].is_note) {
        last_real_insn_idx = i - 1;
        break;
      }
    }
    std::vector<RawItem> expanded;
    expanded.reserve(items.size());
    for (size_t i = 0; i < items.size(); ++i) {
      if (items[i].is_note || !items[i].valid || items[i].insn.kind != Insn::Kind::kInsn) {
        expanded.push_back(std::move(items[i]));
        continue;
      }
      const RtlExpr* set = SingleSetOf(items[i].insn.pn.pattern);
      if (set != nullptr && RtxEqualP(set->SetSrc(), set->SetDest())) {
        const bool is_block_end = (i == last_real_insn_idx);
        if (phase == Phase::kSched2 && !is_block_end) {
          continue;  // Deleted no-op move (`sched.c:4813-4818`).
        }
        expanded.push_back(std::move(items[i]));
        continue;
      }
      if (phase == Phase::kSched1) {
        RtlPatternAndNotes s1;
        RtlPatternAndNotes s2;
        int dest_regno = -1;
        if (TrySplitLargeIntInsn(items[i].insn.pn, &s1, &s2, &dest_regno)) {
          out.sideband.reg_n_sets[dest_regno] += 1;
          facts.reg_n_sets[dest_regno] = out.sideband.reg_n_sets[dest_regno];
          RawItem r1;
          r1.valid = true;
          r1.insn.pn = std::move(s1);
          r1.insn.kind = Insn::Kind::kInsn;
          r1.insn.created_by_sched1_split = true;
          RawItem r2;
          r2.valid = true;
          r2.insn.pn = std::move(s2);
          r2.insn.kind = Insn::Kind::kInsn;
          r2.insn.created_by_sched1_split = true;
          expanded.push_back(std::move(r1));
          expanded.push_back(std::move(r2));
          continue;
        }
      }
      expanded.push_back(std::move(items[i]));
    }

    // Separate leading/trailing notes & block-0 pinned param copies (`sched.c:3191-3233`).
    // Strip trailing notes BEFORE `b0_pinned_insns` so `tail` matches `basic_block_end[b]`
    // (`flow.c:468-472`), preventing a sole block-0 param copy followed by `LOOP_BEG` from
    // being skipped (`sched.c:3197`).
    std::vector<RawItem> prefix_items;
    std::vector<Insn> b0_pinned_insns;
    size_t head = 0;
    size_t tail = expanded.size();
    std::vector<RawItem> suffix_notes;
    while (tail > head && expanded[tail - 1].is_note) {
      suffix_notes.push_back(std::move(expanded[tail - 1]));
      --tail;
    }
    std::reverse(suffix_notes.begin(), suffix_notes.end());

    if (phase == Phase::kSched1 && b == 0) {
      // Mirrors `sched.c:3197-3214` + `combine.c` `NOTE_INSN_DELETED` left before
      // a narrow `QI`/`HI` `$a0-$a3` parameter copy whose full-word copy was folded
      // away (`gcc_context.cc:3094-3119`): stop advancing `head` right before it.
      absl::btree_set<int> entry_word_copied_arg_regs;
      while (head + 1 < tail && !expanded[head].is_note && expanded[head].valid &&
             IsBlock0PinnedParamCopy(expanded[head].insn)) {
        const RtlExpr& pat = expanded[head].insn.pn.pattern;
        if (in.pass == RtlPassKind::kCombine && pat.op == RtlOp::kSet &&
            pat.SetDest().op == RtlOp::kReg && pat.SetSrc().op == RtlOp::kReg) {
          const RtlExpr& dst = pat.SetDest();
          const RtlExpr& src = pat.SetSrc();
          const int src_r = src.RegNo();
          if ((src.mode == RtlMachineMode::kSi || src.mode == RtlMachineMode::kDi) &&
              src_r >= kMipsArgRegFirst && src_r <= kMipsArgRegLast) {
            entry_word_copied_arg_regs.insert(src_r);
          } else if ((dst.mode == RtlMachineMode::kQi || dst.mode == RtlMachineMode::kHi) &&
                     (src.mode == RtlMachineMode::kQi || src.mode == RtlMachineMode::kHi) &&
                     src_r >= kMipsArgRegFirst && src_r <= kMipsArgRegLast &&
                     !entry_word_copied_arg_regs.contains(src_r)) {
            break;
          }
        }
        b0_pinned_insns.push_back(expanded[head].insn);
        prefix_items.push_back(std::move(expanded[head]));
        ++head;
      }
    }
    while (head < tail && expanded[head].is_note) {
      prefix_items.push_back(std::move(expanded[head]));
      ++head;
    }

    // Build schedulable insn list, capturing `LOOP_BEG`/`LOOP_END` barriers vs
    // `LOOP_CONT`/`LOOP_VTOP` non-barrier `note_list` (`sched.c:3047-3056, 3951-3960`).
    std::vector<Insn> sched_block;
    std::vector<RtlLoopNoteKind> region_note_list;
    std::vector<RtlLoopNoteKind> pending_barriers;
    int luid = 0;
    for (size_t i = head; i < tail; ++i) {
      if (expanded[i].is_note) {
        const RtlLoopNoteKind k = expanded[i].note_kind;
        if (k == RtlLoopNoteKind::kLoopBeg || k == RtlLoopNoteKind::kLoopEnd) {
          pending_barriers.push_back(k);
        } else {
          region_note_list.push_back(k);
        }
        ++luid;
        continue;
      }
      Insn cur = std::move(expanded[i].insn);
      cur.luid = luid++;
      cur.leading_loop_notes = std::move(pending_barriers);
      pending_barriers.clear();
      sched_block.push_back(std::move(cur));
    }

    if (sched_block.empty()) {
      continue;
    }
    if (phase == Phase::kSched1 && b == 0 && !b0_pinned_insns.empty()) {
      AttachBlock0PrefixFlowLinks(b0_pinned_insns, &sched_block);
    }

    absl::btree_set<int> live_at_start;
    if (const auto it = live_cfg.sideband.basic_block_live_at_start.find(static_cast<int>(b));
        it != live_cfg.sideband.basic_block_live_at_start.end()) {
      for (int r : it->second) {
        live_at_start.insert(r);
      }
    }
    absl::btree_set<int> succ_live_union;
    if (phase == Phase::kSched1) {
      for (int succ : blk.successors) {
        if (const auto it = live_cfg.sideband.basic_block_live_at_start.find(succ);
            it != live_cfg.sideband.basic_block_live_at_start.end()) {
          succ_live_union.insert(it->second.begin(), it->second.end());
        }
      }
    }
    absl::btree_set<int> live_at_end = live_at_start;
    if (phase == Phase::kSched1) {
      for (const Insn& pref : b0_pinned_insns) {
        ApplyForwardInsnLivenessStep(pref, mm, &live_at_end);
      }
      for (size_t i = 0; i < sched_block.size(); ++i) {
        const Insn& insn = sched_block[i];
        ApplyForwardInsnLivenessStep(insn, mm, &live_at_end);
        // `GccContext::DematerializeToCfg` (`gcc_context.cc:3877`) omits `REG_NOTES` on
        // `CALL_INSN` strings, so reconstruct any `REG_DEAD` deaths on `CALL_INSN` operands
        // (e.g. indirect call target registers) that are neither used later in the block nor
        // live into any successor.
        if (insn.kind == Insn::Kind::kCall) {
          absl::btree_set<int> call_reads;
          insn.pn.pattern.Visit([&](const RtlExpr& node) {
            if (node.op == RtlOp::kReg) {
              call_reads.insert(node.RegNo());
            }
          });
          for (const RtlExpr& fu : insn.pn.call_fusage) {
            fu.Visit([&](const RtlExpr& node) {
              if (node.op == RtlOp::kReg) {
                call_reads.insert(node.RegNo());
              }
            });
          }
          for (int r : call_reads) {
            if (r == kMipsArgPointerRegno || r == kMipsStackPointerRegno ||
                r == kMipsFramePointerRegno || !live_at_end.contains(r)) {
              continue;
            }
            if (r < kMipsFirstPseudoRegister && mm.CallUsed(r)) {
              live_at_end.erase(r);
              continue;
            }
            bool needed_later = succ_live_union.contains(r);
            for (size_t k = i + 1; !needed_later && k < sched_block.size(); ++k) {
              sched_block[k].pn.pattern.Visit([&](const RtlExpr& node) {
                if (node.op == RtlOp::kReg && node.RegNo() == r) {
                  needed_later = true;
                }
              });
            }
            if (!needed_later) {
              live_at_end.erase(r);
            }
          }
        }
      }
    }

    const DepGraph graph = Analyze(sched_block, facts, mm, phase);
    const ScheduleResult sched_res = Schedule(sched_block, graph, facts, mm, phase, live_at_end);

    std::vector<Insn> reordered;
    reordered.reserve(sched_res.order.size());
    for (int idx : sched_res.order) {
      reordered.push_back(sched_block[static_cast<size_t>(idx)]);
    }

    const LifeResult life = UpdateLifeFromLiveAtEnd(reordered, live_at_end, mm, phase);
    if (phase == Phase::kSched1) {
      for (const auto& [r, len] : life.sched_live_length) {
        total_sched_live_length[r] += len;
      }
      for (const auto& [r, cc] : life.sched_calls_crossed) {
        total_sched_calls_crossed[r] += cc;
      }
      // Tablejump blocks are followed in GCC RTL by a 1-insn `(jump_insn (addr_vec ...))`
      // basic block (`flow.c:447-480`, `sched.c:3830`) that contributes +1 live_length to
      // every register live across the switch dispatch.
      if (!reordered.empty() && reordered.back().kind == Insn::Kind::kJump &&
          reordered.back().pn.pattern.op == RtlOp::kParallel &&
          reordered.back().pn.pattern.children.size() >= 2 &&
          reordered.back().pn.pattern.children[0].op == RtlOp::kSet &&
          reordered.back().pn.pattern.children[0].SetDest().op == RtlOp::kPc &&
          reordered.back().pn.pattern.children[0].SetSrc().op == RtlOp::kReg) {
        for (int r : live_at_end) {
          total_sched_live_length[r] += 1;
        }
      }
    }

    // Re-emit block instructions, preserving `note_list` at region head (`sched.c:3951-3960`),
    // re-emitted `LOOP_BEG`/`LOOP_END` notes (`sched.c:3132`), and `call_fusage`.
    std::vector<std::string> new_insns;
    std::vector<std::optional<std::vector<RtlExpr>>> new_fusage;
    const std::vector<RtlRegNote> empty_reg_notes;
    auto push_raw_item = [&](const RawItem& item) {
      if (item.is_note) {
        new_insns.push_back(std::string(RtlLoopNoteKindToSexpr(item.note_kind)));
        new_fusage.push_back(std::nullopt);
      } else if (item.valid) {
        // `GccContext::DematerializeToCfg` (`gcc_context.cc:3877`) omits `REG_NOTES` on
        // `CALL_INSN` instruction strings.
        const auto& emitted_notes =
            (item.insn.kind == Insn::Kind::kCall) ? empty_reg_notes : item.insn.pn.reg_notes;
        new_insns.push_back(FormatGccPrintRtlPatternAndNotes(item.insn.pn.pattern, emitted_notes,
                                                             item.insn.pn.bracketed_notes,
                                                             /*call_fusage=*/{}));
        if (item.insn.pn.has_explicit_call_fusage) {
          new_fusage.push_back(item.insn.pn.call_fusage);
        } else {
          new_fusage.push_back(std::nullopt);
        }
      } else {
        new_insns.push_back(item.raw_text);
        new_fusage.push_back(std::nullopt);
      }
    };

    for (const RawItem& pref : prefix_items) {
      push_raw_item(pref);
    }
    for (RtlLoopNoteKind nk : region_note_list) {
      new_insns.push_back(std::string(RtlLoopNoteKindToSexpr(nk)));
      new_fusage.push_back(std::nullopt);
    }
    for (size_t i = 0; i < reordered.size(); ++i) {
      // `reemit_notes` (`sched.c:3132`) emits attached `LOOP_BEG`/`LOOP_END` before `insn`
      // in reverse of link prepend order (which restores original relative order).
      for (RtlLoopNoteKind nk : reordered[i].leading_loop_notes) {
        new_insns.push_back(std::string(RtlLoopNoteKindToSexpr(nk)));
        new_fusage.push_back(std::nullopt);
      }
      const auto& emitted_notes =
          (reordered[i].kind == Insn::Kind::kCall) ? empty_reg_notes : life.notes[i];
      new_insns.push_back(FormatGccPrintRtlPatternAndNotes(reordered[i].pn.pattern, emitted_notes,
                                                           reordered[i].pn.bracketed_notes,
                                                           /*call_fusage=*/{}));
      if (reordered[i].pn.has_explicit_call_fusage) {
        new_fusage.push_back(reordered[i].pn.call_fusage);
      } else {
        new_fusage.push_back(std::nullopt);
      }
    }
    for (const RawItem& suf : suffix_notes) {
      push_raw_item(suf);
    }

    blk.instructions = std::move(new_insns);
    blk.SyncRtlInsnsFromInstructions();
    for (size_t i = 0; i < blk.rtl_insns.size() && i < new_fusage.size(); ++i) {
      if (new_fusage[i].has_value() && !blk.rtl_insns[i].has_explicit_call_fusage) {
        blk.rtl_insns[i].has_explicit_call_fusage = true;
        blk.rtl_insns[i].call_fusage = std::move(*new_fusage[i]);
      }
    }
  }

  // Final `sched_reg_live_length` / `sched_reg_n_calls_crossed` write-back (`sched.c:4911-4966`).
  if (phase == Phase::kSched1) {
    for (const auto& [regno, sched_len] : total_sched_live_length) {
      if (sched_len == 0) {
        continue;
      }
      const auto cur_len_it = out.sideband.reg_live_length.find(regno);
      const int cur_len =
          (cur_len_it != out.sideband.reg_live_length.end()) ? cur_len_it->second : 0;
      if (cur_len >= 0) {
        out.sideband.reg_live_length[regno] = sched_len;
      }
      const auto sched_cc_it = total_sched_calls_crossed.find(regno);
      const int sched_cc =
          (sched_cc_it != total_sched_calls_crossed.end()) ? sched_cc_it->second : 0;
      if (sched_cc != 0 || !facts.reg_block_global.contains(regno)) {
        if (sched_cc != 0) {
          out.sideband.reg_n_calls_crossed[regno] = sched_cc;
        } else {
          out.sideband.reg_n_calls_crossed.erase(regno);
        }
      }
    }
  }

  return out;
}

// =============================================================================
// 8. InvertBlockOrder & IsAchievable (4-Phase Deterministic Search)
// =============================================================================

namespace {

constexpr int kMaxConflictRefinements = 32;
constexpr int kMaxSearchStates = 64;

bool IsValidPermutation(absl::Span<const int> perm, int n) {
  if (static_cast<int>(perm.size()) != n) {
    return false;
  }
  std::vector<bool> seen(static_cast<size_t>(n), false);
  for (int v : perm) {
    if (v < 0 || v >= n || seen[static_cast<size_t>(v)]) {
      return false;
    }
    seen[static_cast<size_t>(v)] = true;
  }
  return true;
}

bool HasMemOperand(const RtlExpr& x) {
  bool found = false;
  x.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kMem) {
      found = true;
    }
  });
  return found;
}

// Mirrors `sched.c:1735-1740` (`sched_analyze_1`): returns true iff `pat` writes
// to a `MEM` destination (which checks `pending_lists_length > 32`).
bool HasMemWriteDest(const RtlExpr& pat) {
  auto is_mem_set = [](const RtlExpr& s) {
    if (s.op != RtlOp::kSet || s.children.empty()) {
      return false;
    }
    const RtlExpr* dest = &s.children[0];
    while (dest->op == RtlOp::kStrictLowPart || dest->op == RtlOp::kSubreg ||
           dest->op == RtlOp::kZeroExtract || dest->op == RtlOp::kSignExtract) {
      if (dest->children.empty()) {
        break;
      }
      dest = &dest->children[0];
    }
    return dest->op == RtlOp::kMem;
  };
  if (is_mem_set(pat)) {
    return true;
  }
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : pat.children) {
      if (is_mem_set(ch)) {
        return true;
      }
    }
  }
  return false;
}

int CountPendingListMemOps(const RtlExpr& pat) {
  int count = 0;
  pat.Visit([&](const RtlExpr& n) {
    if (n.op == RtlOp::kMem) {
      ++count;
    }
  });
  return count;
}

// Mirrors `sched.c:4803-4821`: returns true iff `insn` is an `INSN` whose
// `single_set` satisfies `rtx_equal_p(SET_SRC(set), SET_DEST(set))`.
bool IsNoopSelfMoveInsn(const Insn& insn) {
  if (insn.kind != Insn::Kind::kInsn) {
    return false;
  }
  const RtlExpr* set = SingleSetOf(insn.pn.pattern);
  return set != nullptr && RtxEqualP(set->SetSrc(), set->SetDest());
}

// Mirrors `sched.c:4803-4818`: in `kSched2` (`reload_completed != 0`), GCC
// deletes every no-op self-move before `schedule_block` EXCEPT the instruction
// at `basic_block_end[b]`. Any surviving no-op self-move in `scheduled_block`
// therefore MUST occupy `cand[n - 1]` in any valid pre-`kSched2` permutation.
bool HasMidBlockSched2NoopSelfMove(absl::Span<const Insn> scheduled_block,
                                   absl::Span<const int> cand) {
  const int n = static_cast<int>(scheduled_block.size());
  for (int pos = 0; pos + 1 < n; ++pos) {
    if (IsNoopSelfMoveInsn(scheduled_block[static_cast<size_t>(cand[static_cast<size_t>(pos)])])) {
      return true;
    }
  }
  return false;
}

// Pins any surviving `kSched2` no-op self-move `m` to `basic_block_end[b]`
// (`sched.c:4806-4818`) by adding acyclic edges `{u, m}` for every `u != m`
// not already reachable from `m` in `*dag_edges`.
void AddSched2NoopEndPinEdges(absl::Span<const Insn> scheduled_block,
                              absl::btree_set<std::pair<int, int>>* dag_edges) {
  const int n = static_cast<int>(scheduled_block.size());
  std::vector<int> noop_indices;
  for (int i = 0; i < n; ++i) {
    if (IsNoopSelfMoveInsn(scheduled_block[static_cast<size_t>(i)])) {
      noop_indices.push_back(i);
    }
  }
  if (noop_indices.size() != 1) {
    return;
  }
  const int m = noop_indices[0];
  std::vector<std::vector<int>> adj(static_cast<size_t>(n));
  for (const auto& [u, v] : *dag_edges) {
    adj[static_cast<size_t>(u)].push_back(v);
  }
  std::vector<bool> reachable_from_m(static_cast<size_t>(n), false);
  std::vector<int> stack = {m};
  reachable_from_m[static_cast<size_t>(m)] = true;
  while (!stack.empty()) {
    const int cur = stack.back();
    stack.pop_back();
    for (int nxt : adj[static_cast<size_t>(cur)]) {
      if (!reachable_from_m[static_cast<size_t>(nxt)]) {
        reachable_from_m[static_cast<size_t>(nxt)] = true;
        stack.push_back(nxt);
      }
    }
  }
  for (int u = 0; u < n; ++u) {
    if (!reachable_from_m[static_cast<size_t>(u)]) {
      dag_edges->insert({u, m});
    }
  }
}

struct VerifyOutcome {
  bool matches = false;
  bool dag_differs = false;
  int target = -1;
  int competitor = -1;
};

// Exact forward verification: builds `pre_block[pos] = scheduled_block[cand[pos]]` with
// `luid = pos`, runs `Analyze` + `Schedule`, and checks bit-exact reproduction of `0..n-1`.
VerifyOutcome VerifyCandidateOrder(absl::Span<const Insn> scheduled_block,
                                   absl::Span<const int> cand,
                                   absl::Span<const PrecomputedUnitInfo> unit_info,
                                   const absl::btree_set<std::pair<int, int>>* target_log_edges,
                                   const RegFacts& facts, const MachineModel& mm, Phase phase,
                                   const absl::btree_set<int>& live_at_end) {
  const int n = static_cast<int>(scheduled_block.size());
  if (phase == Phase::kSched2 && HasMidBlockSched2NoopSelfMove(scheduled_block, cand)) {
    return {};
  }
  // `flow.c:447-452`: a `JUMP_INSN` always ends its basic block; placing any
  // instruction after it splits the block on forward replay.
  if (n > 0 && scheduled_block.back().kind == Insn::Kind::kJump && cand.back() != n - 1) {
    return {};
  }
  std::vector<const Insn*> pre_ptrs(static_cast<size_t>(n));
  std::vector<PrecomputedUnitInfo> pre_units(static_cast<size_t>(n));
  for (int pos = 0; pos < n; ++pos) {
    const size_t orig = static_cast<size_t>(cand[static_cast<size_t>(pos)]);
    pre_ptrs[static_cast<size_t>(pos)] = &scheduled_block[orig];
    pre_units[static_cast<size_t>(pos)] = unit_info[orig];
  }
  const DepGraph pre_graph = AnalyzePtrs(pre_ptrs, facts, mm, phase);
  const ScheduleResult sched_res =
      SchedulePtrs(pre_ptrs, pre_graph, pre_units, facts, mm, phase, live_at_end,
                   /*use_pos_as_luid=*/true, /*record_trace=*/false);

  VerifyOutcome out;
  if (static_cast<int>(sched_res.order.size()) == n) {
    bool all_match = true;
    for (int i = n - 1; i >= 0; --i) {
      const int actual_orig = cand[static_cast<size_t>(sched_res.order[static_cast<size_t>(i)])];
      if (actual_orig != i) {
        all_match = false;
        out.target = i;
        out.competitor = actual_orig;
        break;
      }
    }
    if (all_match) {
      out.matches = true;
      return out;
    }
  }

  // Compare directed edge sets in `scheduled_block` coordinates only when
  // `pending_lists_length > 32` flush-boundary shifts are possible.
  if (target_log_edges != nullptr) {
    size_t cand_edge_count = 0;
    for (int cons_pos = 0; cons_pos < n; ++cons_pos) {
      cand_edge_count += pre_graph.log_links[static_cast<size_t>(cons_pos)].size();
    }
    if (cand_edge_count != target_log_edges->size()) {
      out.dag_differs = true;
    } else {
      bool differs = false;
      for (int cons_pos = 0; cons_pos < n && !differs; ++cons_pos) {
        const int cons_orig = cand[static_cast<size_t>(cons_pos)];
        for (const Link& l : pre_graph.log_links[static_cast<size_t>(cons_pos)]) {
          if (!target_log_edges->contains({cand[static_cast<size_t>(l.target)], cons_orig})) {
            differs = true;
            break;
          }
        }
      }
      out.dag_differs = differs;
    }
  }
  return out;
}

}  // namespace

namespace detail {

// Checks whether a directed graph on `0..n-1` with edge set `edges` and optional
// contracted chains (`next_in_chain`) is acyclic, and if so runs preference-biased
// Kahn's topological sort keyed by `pref_rank[chain_head]`.
std::optional<std::vector<int>> SolveSupernodeKahn(
    int n, const absl::btree_set<std::pair<int, int>>& edges, const std::vector<int>& next_in_chain,
    const std::vector<int>& prev_in_chain, const std::vector<int>& pref_rank) {
  std::vector<int> node_to_super(static_cast<size_t>(n), -1);
  std::vector<int> pos_in_chain(static_cast<size_t>(n), 0);
  std::vector<int> chain_head;
  chain_head.reserve(static_cast<size_t>(n));
  for (int v = 0; v < n; ++v) {
    if (prev_in_chain[static_cast<size_t>(v)] != -1) {
      continue;
    }
    const int sid = static_cast<int>(chain_head.size());
    chain_head.push_back(v);
    int cur = v;
    int pos = 0;
    while (cur != -1) {
      if (node_to_super[static_cast<size_t>(cur)] != -1) {
        return std::nullopt;  // Chain cycle.
      }
      node_to_super[static_cast<size_t>(cur)] = sid;
      pos_in_chain[static_cast<size_t>(cur)] = pos++;
      cur = next_in_chain[static_cast<size_t>(cur)];
    }
  }
  for (int v = 0; v < n; ++v) {
    if (node_to_super[static_cast<size_t>(v)] == -1) {
      return std::nullopt;
    }
  }

  const int num_super = static_cast<int>(chain_head.size());
  std::vector<int> indeg(static_cast<size_t>(num_super), 0);
  std::vector<int> adj_head(static_cast<size_t>(num_super), -1);
  std::vector<int> adj_to;
  std::vector<int> adj_next;
  if (num_super <= 2048) {
    const size_t words = (static_cast<size_t>(num_super) + 63) / 64;
    std::vector<uint64_t> has_edge(static_cast<size_t>(num_super) * words, 0);
    adj_to.reserve(edges.size());
    adj_next.reserve(edges.size());
    for (const auto& [u, v] : edges) {
      const int su = node_to_super[static_cast<size_t>(u)];
      const int sv = node_to_super[static_cast<size_t>(v)];
      if (su == sv) {
        if (pos_in_chain[static_cast<size_t>(u)] > pos_in_chain[static_cast<size_t>(v)]) {
          return std::nullopt;  // Edge goes backwards inside a contracted chain.
        }
        continue;
      }
      uint64_t& w = has_edge[static_cast<size_t>(su) * words + static_cast<size_t>(sv >> 6)];
      const uint64_t bit = uint64_t{1} << (sv & 63);
      if ((w & bit) == 0) {
        w |= bit;
        const int ei = static_cast<int>(adj_to.size());
        adj_to.push_back(sv);
        adj_next.push_back(adj_head[static_cast<size_t>(su)]);
        adj_head[static_cast<size_t>(su)] = ei;
        indeg[static_cast<size_t>(sv)] += 1;
      }
    }
  } else {
    std::vector<std::pair<int, int>> super_edges;
    super_edges.reserve(edges.size());
    for (const auto& [u, v] : edges) {
      const int su = node_to_super[static_cast<size_t>(u)];
      const int sv = node_to_super[static_cast<size_t>(v)];
      if (su == sv) {
        if (pos_in_chain[static_cast<size_t>(u)] > pos_in_chain[static_cast<size_t>(v)]) {
          return std::nullopt;
        }
        continue;
      }
      super_edges.emplace_back(su, sv);
    }
    std::sort(super_edges.begin(), super_edges.end());
    super_edges.erase(std::unique(super_edges.begin(), super_edges.end()), super_edges.end());
    adj_to.reserve(super_edges.size());
    adj_next.reserve(super_edges.size());
    for (const auto& [su, sv] : super_edges) {
      const int ei = static_cast<int>(adj_to.size());
      adj_to.push_back(sv);
      adj_next.push_back(adj_head[static_cast<size_t>(su)]);
      adj_head[static_cast<size_t>(su)] = ei;
      indeg[static_cast<size_t>(sv)] += 1;
    }
  }

  using HeapEntry = std::pair<int, int>;  // (pref_rank[chain_head], supernode_id)
  std::vector<HeapEntry> heap_buf;
  heap_buf.reserve(static_cast<size_t>(num_super));
  std::priority_queue<HeapEntry, std::vector<HeapEntry>, std::greater<HeapEntry>> pq(
      std::greater<HeapEntry>{}, std::move(heap_buf));
  for (int s = 0; s < num_super; ++s) {
    if (indeg[static_cast<size_t>(s)] == 0) {
      pq.push({pref_rank[static_cast<size_t>(chain_head[static_cast<size_t>(s)])], s});
    }
  }

  std::vector<int> order;
  order.reserve(static_cast<size_t>(n));
  int popped_super = 0;
  while (!pq.empty()) {
    const int s = pq.top().second;
    pq.pop();
    ++popped_super;
    for (int v = chain_head[static_cast<size_t>(s)]; v != -1;
         v = next_in_chain[static_cast<size_t>(v)]) {
      order.push_back(v);
    }
    for (int ei = adj_head[static_cast<size_t>(s)]; ei != -1;
         ei = adj_next[static_cast<size_t>(ei)]) {
      const int nxt = adj_to[static_cast<size_t>(ei)];
      if (--indeg[static_cast<size_t>(nxt)] == 0) {
        pq.push({pref_rank[static_cast<size_t>(chain_head[static_cast<size_t>(nxt)])], nxt});
      }
    }
  }
  if (popped_super != num_super || static_cast<int>(order.size()) != n) {
    return std::nullopt;
  }
  return order;
}

}  // namespace detail

namespace {

bool TryMergeChainPair(int first, int second, int n,
                       const absl::btree_set<std::pair<int, int>>& edges,
                       std::vector<int>* next_in_chain, std::vector<int>* prev_in_chain,
                       const std::vector<int>& pref_rank) {
  if (first < 0 || first >= n || second < 0 || second >= n || first == second) {
    return false;
  }
  if ((*next_in_chain)[static_cast<size_t>(first)] != -1 ||
      (*prev_in_chain)[static_cast<size_t>(second)] != -1) {
    return false;
  }
  // Reject if `second` is already an ancestor of `first` in the same chain.
  int cur = second;
  while (cur != -1) {
    if (cur == first) {
      return false;
    }
    cur = (*next_in_chain)[static_cast<size_t>(cur)];
  }
  (*next_in_chain)[static_cast<size_t>(first)] = second;
  (*prev_in_chain)[static_cast<size_t>(second)] = first;
  if (SolveSupernodeKahn(n, edges, *next_in_chain, *prev_in_chain, pref_rank).has_value()) {
    return true;
  }
  (*next_in_chain)[static_cast<size_t>(first)] = -1;
  (*prev_in_chain)[static_cast<size_t>(second)] = -1;
  return false;
}

bool SatisfiesAdjacentPairs(absl::Span<const int> order, absl::Span<const AdjacentPair> pairs) {
  if (pairs.empty()) {
    return true;
  }
  std::vector<int> pos(order.size(), -1);
  for (size_t i = 0; i < order.size(); ++i) {
    pos[static_cast<size_t>(order[i])] = static_cast<int>(i);
  }
  for (const AdjacentPair& p : pairs) {
    if (p.first < 0 || p.second < 0 || static_cast<size_t>(p.first) >= order.size() ||
        static_cast<size_t>(p.second) >= order.size()) {
      continue;
    }
    if (pos[static_cast<size_t>(p.second)] != pos[static_cast<size_t>(p.first)] + 1) {
      return false;
    }
  }
  return true;
}

}  // namespace

namespace detail {

// Identifies `sched.c:1704` (`call_used_regs[i]` indexed by word offset `i == 0`
// instead of `regno + i`, hitting `call_used_regs[0] == 1` on MIPS) post-call
// anti-dependence artifact edges: a callee-saved hard-reg `SET` that originally
// preceded a `CALL_INSN` in `Q` has no edge `(insn -> call)` in `Analyze(Q)` and
// can legally sink after `CALL_INSN` in `P`, where `Analyze(P)` adds a
// non-invertible `REG_DEP_ANTI` edge `(call -> insn)`.
bool IsPureSched1704CallArtifactEdge(absl::Span<const Insn> block, const DepGraph& graph,
                                     int call_idx, int insn_idx, const MachineModel& mm) {
  const int n = static_cast<int>(block.size());
  if (call_idx < 0 || call_idx >= n || insn_idx < 0 || insn_idx >= n || call_idx == insn_idx) {
    return false;
  }
  const Insn& call_insn = block[static_cast<size_t>(call_idx)];
  const Insn& insn = block[static_cast<size_t>(insn_idx)];
  if (call_insn.kind != Insn::Kind::kCall || insn.kind != Insn::Kind::kInsn ||
      !insn.leading_loop_notes.empty() || HasMemOperand(insn.pn.pattern) ||
      insn.pn.pattern.op == RtlOp::kUse || insn.pn.pattern.op == RtlOp::kClobber ||
      insn.pn.pattern.op == RtlOp::kNote) {
    return false;
  }
  bool touches_call_used = false;
  absl::btree_set<int> insn_regs;
  auto scan_expr = [&](const RtlExpr& root) {
    root.Visit([&](const RtlExpr& node) {
      if (node.op == RtlOp::kReg && node.RegNo() >= 0 && node.RegNo() < kMipsFirstPseudoRegister) {
        const int r0 = node.RegNo();
        const int nr = std::max(1, mm.HardRegNRegs(r0, node.mode));
        for (int k = 0; k < nr; ++k) {
          const int r = r0 + k;
          if (mm.CallUsed(r) || r == 0 || r == 28 || r == kMipsStackPointerRegno ||
              r == kMipsReturnAddrRegno || r >= kMipsMdRegFirst) {
            touches_call_used = true;
          }
          insn_regs.insert(r);
        }
      }
    });
  };
  scan_expr(insn.pn.pattern);
  for (const RtlRegNote& note : insn.pn.reg_notes) {
    if (note.kind == RtlMachineMode::kRegDead) {
      scan_expr(note.datum);
    }
  }
  if (touches_call_used || insn_regs.empty()) {
    return false;
  }
  for (const RtlExpr& fu : call_insn.pn.call_fusage) {
    bool conflicts_fusage = false;
    fu.Visit([&](const RtlExpr& node) {
      if (node.op == RtlOp::kReg && node.RegNo() >= 0 && node.RegNo() < kMipsFirstPseudoRegister) {
        const int r0 = node.RegNo();
        const int nr = std::max(1, mm.HardRegNRegs(r0, node.mode));
        for (int k = 0; k < nr; ++k) {
          if (insn_regs.contains(r0 + k)) {
            conflicts_fusage = true;
          }
        }
      }
    });
    if (conflicts_fusage) {
      return false;
    }
  }
  bool has_anti = false;
  for (const Link& l : graph.log_links[static_cast<size_t>(insn_idx)]) {
    if (l.target == call_idx) {
      if (l.kind == DepKind::kAnti) {
        has_anti = true;
      } else {
        return false;
      }
    }
  }
  return has_anti;
}

}  // namespace detail

namespace {

int CountPendingListMemOpsForInsn(const Insn& insn, Phase phase) {
  int count = CountPendingListMemOps(insn.pn.pattern);
  if (phase == Phase::kSched2) {
    for (const RtlRegNote& note : insn.pn.reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead) {
        count += CountPendingListMemOps(note.datum);
      }
    }
  }
  return count;
}

// Mirrors `sched.c:1957, 1970, 2058-2074` (`sched_analyze_2` / `sched_analyze_insn`):
// volatile `ASM_OPERANDS`, standalone `ASM_INPUT`, `UNSPEC_VOLATILE`, calls,
// and instructions with leading loop notes flush all pending memory lists.
// Non-volatile `ASM_OPERANDS` do NOT flush (their `ASM_INPUT` children are
// constraint vectors, skipped by `sched.c:1978-1983`).
bool ExprHasPendingFlushBarrier(const RtlExpr& x) {
  if (x.op == RtlOp::kAsmInput || x.op == RtlOp::kUnspecVolatile) {
    return true;
  }
  if (x.op == RtlOp::kAsmOperands) {
    if (x.flags.volatil) {
      return true;
    }
    for (const RtlExpr& ch : x.children) {
      if (ch.op != RtlOp::kAsmInput && ExprHasPendingFlushBarrier(ch)) {
        return true;
      }
    }
    return false;
  }
  for (const RtlExpr& ch : x.children) {
    if (ExprHasPendingFlushBarrier(ch)) {
      return true;
    }
  }
  return false;
}

bool IsPendingFlushBarrier(const Insn& insn) {
  return (insn.kind == Insn::Kind::kCall && !insn.is_const_call) ||
         !insn.leading_loop_notes.empty() || ExprHasPendingFlushBarrier(insn.pn.pattern);
}

// Mirrors `sched.c:1740, 1748` (`sched_analyze_1` / `flush_pending_lists`):
// given a candidate order `cand` whose first `MEM` write at `flush_pos` trips
// `pending_lists_length > 32`, computes refined `extra_edges` sets that either:
//  1a. Defer the minimum number of semantically independent pre-hub `MEM` loads
//      (highest `ranks` first) past `hub` (`{hub, m}`), dissolving the cap
//      overflow at `hub`;
//  1b. Move `hub` before the earliest semantically independent pre-hub `MEM`
//      load in the segment (`{hub, earliest_load}`), lifting `hub` ahead of a
//      serial `> 32`-load chain; or
//  2.  Move an independent post-hub `MEM` write `w` in the same call/asm-free
//      segment ahead of `hub` (`{w, hub}`) so `w` absorbs the `> 32` flush and
//      resets `pending_lists_length` before `hub`.
std::vector<absl::btree_set<std::pair<int, int>>> ComputePendingFlushDissolutionExtraEdges(
    absl::Span<const Insn> scheduled_block, Phase phase,
    const absl::btree_set<std::pair<int, int>>& base_extra_edges,
    const absl::btree_set<std::pair<int, int>>& edges, absl::Span<const int> cand,
    const std::vector<int>& ranks, absl::Span<const AdjacentPair> preferred_adjacent,
    bool use_soft_adj, bool gate_load_defer_by_pref, int preferred_flush_sink = -1,
    std::vector<absl::btree_set<std::pair<int, int>>>* fallback_out = nullptr) {
  const int n = static_cast<int>(scheduled_block.size());
  if (static_cast<int>(cand.size()) != n) {
    return {};
  }
  int pending_count = 0;
  int segment_start = 0;
  int flush_pos = -1;
  int flush_excess = 0;
  for (int pos = 0; pos < n; ++pos) {
    const Insn& insn = scheduled_block[static_cast<size_t>(cand[static_cast<size_t>(pos)])];
    if (IsPendingFlushBarrier(insn)) {
      pending_count = 0;
      segment_start = pos + 1;
      continue;
    }
    if (HasMemWriteDest(insn.pn.pattern) && pending_count > 32) {
      flush_pos = pos;
      flush_excess = pending_count - 32;
      break;
    }
    pending_count += CountPendingListMemOpsForInsn(insn, phase);
  }
  if (flush_pos < 0 || flush_excess <= 0) {
    return {};
  }
  const int hub = cand[static_cast<size_t>(flush_pos)];
  std::vector<std::vector<int>> rev_adj(static_cast<size_t>(n));
  std::vector<std::vector<int>> fwd_adj(static_cast<size_t>(n));
  for (const auto& [u, v] : edges) {
    rev_adj[static_cast<size_t>(v)].push_back(u);
    fwd_adj[static_cast<size_t>(u)].push_back(v);
  }
  if (use_soft_adj) {
    for (const AdjacentPair& p : preferred_adjacent) {
      if (p.first >= 0 && p.first < n && p.second >= 0 && p.second < n) {
        rev_adj[static_cast<size_t>(p.first)].push_back(p.second);
        rev_adj[static_cast<size_t>(p.second)].push_back(p.first);
        fwd_adj[static_cast<size_t>(p.first)].push_back(p.second);
        fwd_adj[static_cast<size_t>(p.second)].push_back(p.first);
      }
    }
  }
  auto bfs_reachable_from = [&](const std::vector<std::vector<int>>& graph, int start) {
    std::vector<bool> vis(static_cast<size_t>(n), false);
    std::vector<int> stack = {start};
    vis[static_cast<size_t>(start)] = true;
    while (!stack.empty()) {
      const int cur = stack.back();
      stack.pop_back();
      for (int nxt : graph[static_cast<size_t>(cur)]) {
        if (!vis[static_cast<size_t>(nxt)]) {
          vis[static_cast<size_t>(nxt)] = true;
          stack.push_back(nxt);
        }
      }
    }
    return vis;
  };
  const std::vector<bool> is_ancestor = bfs_reachable_from(rev_adj, hub);
  const std::vector<bool> is_descendant = bfs_reachable_from(fwd_adj, hub);

  std::vector<absl::btree_set<std::pair<int, int>>> out;

  // Strategy 0: when a post-hub `MEM` write `preferred_flush_sink` in the same
  // segment prematurely jumps ahead during replay (`outcome.competitor`), it
  // originally triggered `pending_lists_length > 32` (`sched.c:1740, 1748`)
  // before `schedule_block` hoisted loads ahead of earlier stores (`hub .. prev`),
  // stealing the flush. Layer independent pre-sink loads past all non-dependent
  // stores in `[flush_pos, sink_pos)` while keeping them before
  // `preferred_flush_sink` so the `> 32` flush transfers cleanly to it.
  if (preferred_flush_sink >= 0 && preferred_flush_sink < n &&
      HasMemWriteDest(scheduled_block[static_cast<size_t>(preferred_flush_sink)].pn.pattern)) {
    int sink_pos = -1;
    for (int q = flush_pos + 1; q < n; ++q) {
      const int w = cand[static_cast<size_t>(q)];
      if (IsPendingFlushBarrier(scheduled_block[static_cast<size_t>(w)])) {
        break;
      }
      if (w == preferred_flush_sink) {
        sink_pos = q;
        break;
      }
    }
    if (sink_pos > flush_pos) {
      std::vector<int> pre_stores;
      std::vector<int> pre_store_pos;
      for (int q = flush_pos; q < sink_pos; ++q) {
        const int w = cand[static_cast<size_t>(q)];
        if (HasMemWriteDest(scheduled_block[static_cast<size_t>(w)].pn.pattern)) {
          pre_stores.push_back(w);
          pre_store_pos.push_back(q);
        }
      }
      if (!pre_stores.empty()) {
        std::vector<std::vector<bool>> is_anc_of_store;
        is_anc_of_store.reserve(pre_stores.size());
        for (int s : pre_stores) {
          is_anc_of_store.push_back(bfs_reachable_from(rev_adj, s));
        }
        std::vector<int> pre_store_pending(pre_stores.size(), 0);
        int running_pending = 0;
        size_t store_cursor = 0;
        for (int q = segment_start; q < sink_pos; ++q) {
          const int u = cand[static_cast<size_t>(q)];
          const Insn& uinsn = scheduled_block[static_cast<size_t>(u)];
          if (store_cursor < pre_stores.size() && u == pre_stores[store_cursor]) {
            pre_store_pending[store_cursor] = running_pending;
            ++store_cursor;
          }
          running_pending += CountPendingListMemOpsForInsn(uinsn, phase);
        }
        struct DeferCandidate {
          int insn = -1;
          int pos = -1;
          size_t first_dep = 0;
          int ops = 0;
        };
        std::vector<DeferCandidate> defer_cands;
        for (int q = segment_start; q < sink_pos; ++q) {
          const int m = cand[static_cast<size_t>(q)];
          const Insn& minsn = scheduled_block[static_cast<size_t>(m)];
          const int ops = CountPendingListMemOpsForInsn(minsn, phase);
          if (ops <= 0 || HasMemWriteDest(minsn.pn.pattern)) {
            continue;
          }
          size_t first_dep = pre_stores.size();
          for (size_t i = 0; i < pre_stores.size(); ++i) {
            if (is_anc_of_store[i][static_cast<size_t>(m)]) {
              first_dep = i;
              break;
            }
          }
          if (first_dep > 0) {
            defer_cands.push_back(
                DeferCandidate{.insn = m, .pos = q, .first_dep = first_dep, .ops = ops});
          }
        }
        // Prefer deferring pre-hub loads (`pos < flush_pos`) before post-hub loads
        // so relative LUID ties among post-hub loads/ALU insns stay undisturbed,
        // breaking ties by highest `first_dep` and highest preference rank.
        std::sort(defer_cands.begin(), defer_cands.end(),
                  [&](const DeferCandidate& a, const DeferCandidate& b) {
                    const bool a_pre = (a.pos < flush_pos);
                    const bool b_pre = (b.pos < flush_pos);
                    if (a_pre != b_pre) {
                      return a_pre > b_pre;
                    }
                    if (a.first_dep != b.first_dep) {
                      return a.first_dep > b.first_dep;
                    }
                    if (ranks[static_cast<size_t>(a.insn)] != ranks[static_cast<size_t>(b.insn)]) {
                      return ranks[static_cast<size_t>(a.insn)] >
                             ranks[static_cast<size_t>(b.insn)];
                    }
                    return a.pos > b.pos;
                  });
        auto build_transfer = [&](bool minimal_excess_only) {
          absl::btree_set<std::pair<int, int>> transfer_extra = base_extra_edges;
          for (size_t i = 0; i < pre_stores.size(); ++i) {
            if (i + 1 < pre_stores.size()) {
              transfer_extra.erase({pre_stores[i + 1], pre_stores[i]});
              transfer_extra.insert({pre_stores[i], pre_stores[i + 1]});
            }
            transfer_extra.erase({preferred_flush_sink, pre_stores[i]});
          }
          transfer_extra.insert({pre_stores.back(), preferred_flush_sink});
          std::vector<int> rem_pending = pre_store_pending;
          for (const DeferCandidate& dc : defer_cands) {
            size_t defer_past_end = dc.first_dep;
            if (minimal_excess_only) {
              // Find the latest `pre_stores[i]` (`i < dc.first_dep`) that still
              // exceeds 32 pending mem ops and currently follows `dc.pos`.
              defer_past_end = 0;
              for (size_t i = dc.first_dep; i > 0; --i) {
                if (dc.pos < pre_store_pos[i - 1] && rem_pending[i - 1] > 32) {
                  defer_past_end = i;
                  break;
                }
              }
            }
            if (defer_past_end > 0) {
              for (size_t j = 0; j < defer_past_end; ++j) {
                transfer_extra.erase({dc.insn, pre_stores[j]});
                if (dc.pos < pre_store_pos[j]) {
                  rem_pending[j] -= dc.ops;
                }
              }
              transfer_extra.insert({pre_stores[defer_past_end - 1], dc.insn});
            }
            transfer_extra.erase({preferred_flush_sink, dc.insn});
            transfer_extra.insert({dc.insn, preferred_flush_sink});
          }
          return transfer_extra;
        };
        out.push_back(build_transfer(/*minimal_excess_only=*/true));
        out.push_back(build_transfer(/*minimal_excess_only=*/false));
      }
    }
  }

  // Strategy 1a & 1b: defer independent pre-hub `MEM` loads past `hub` (`{hub, m}`).
  std::vector<int> movable_loads;
  int earliest_movable_load = -1;
  bool any_pref_after_hub = !gate_load_defer_by_pref;
  for (int q = segment_start; q < flush_pos; ++q) {
    const int m = cand[static_cast<size_t>(q)];
    if (is_ancestor[static_cast<size_t>(m)]) {
      continue;
    }
    const Insn& minsn = scheduled_block[static_cast<size_t>(m)];
    if (CountPendingListMemOpsForInsn(minsn, phase) > 0 && !HasMemWriteDest(minsn.pn.pattern)) {
      if (earliest_movable_load < 0) {
        earliest_movable_load = m;
      }
      movable_loads.push_back(m);
      if (ranks[static_cast<size_t>(m)] > ranks[static_cast<size_t>(hub)]) {
        any_pref_after_hub = true;
      }
    }
  }
  for (int q = flush_pos + 1; q < n && !any_pref_after_hub; ++q) {
    const int m = cand[static_cast<size_t>(q)];
    const Insn& minsn = scheduled_block[static_cast<size_t>(m)];
    if (IsPendingFlushBarrier(minsn)) {
      break;
    }
    if (CountPendingListMemOpsForInsn(minsn, phase) > 0 && !HasMemWriteDest(minsn.pn.pattern) &&
        ranks[static_cast<size_t>(m)] > ranks[static_cast<size_t>(hub)]) {
      any_pref_after_hub = true;
    }
  }
  if (!movable_loads.empty() && any_pref_after_hub) {
    std::sort(movable_loads.begin(), movable_loads.end(), [&](int a, int b) {
      if (ranks[static_cast<size_t>(a)] != ranks[static_cast<size_t>(b)]) {
        return ranks[static_cast<size_t>(a)] > ranks[static_cast<size_t>(b)];
      }
      return a > b;
    });
    absl::btree_set<std::pair<int, int>> next_extra = base_extra_edges;
    int deferred_ops = 0;
    for (int m : movable_loads) {
      next_extra.erase({m, hub});
      next_extra.insert({hub, m});
      deferred_ops += CountPendingListMemOpsForInsn(scheduled_block[static_cast<size_t>(m)], phase);
      if (deferred_ops >= flush_excess) {
        break;
      }
    }
    out.push_back(std::move(next_extra));
    if (earliest_movable_load >= 0 && !gate_load_defer_by_pref) {
      // Strategy 1c: batch-lift `MEM` writes in the same segment that do not
      // depend on `earliest_movable_load` ahead of `earliest_movable_load`.
      // When a `> 32`-load chain (e.g., `mem/u` loads) was hoisted ahead of
      // multiple independent stores, lifting only `hub` causes the next store
      // to immediately become a new `> 32` flush hub; batch-lifting dissolves
      // the entire flush cascade in one step. Emit the prefix batch (stopping
      // at the first `load_desc` store, which is the true flush sink) first so
      // stores originally following that sink stay after it, then emit the full
      // segment batch when additional independent stores appear after the sink.
      std::vector<bool> load_desc(static_cast<size_t>(n), false);
      {
        std::vector<int> stack = {earliest_movable_load};
        load_desc[static_cast<size_t>(earliest_movable_load)] = true;
        while (!stack.empty()) {
          const int cur = stack.back();
          stack.pop_back();
          for (int nxt : fwd_adj[static_cast<size_t>(cur)]) {
            if (!load_desc[static_cast<size_t>(nxt)]) {
              load_desc[static_cast<size_t>(nxt)] = true;
              stack.push_back(nxt);
            }
          }
        }
      }
      absl::btree_set<std::pair<int, int>> prefix_batch_hoist = base_extra_edges;
      absl::btree_set<std::pair<int, int>> full_batch_hoist = base_extra_edges;
      int lifted_prefix = 0;
      int lifted_full = 0;
      bool seen_load_desc_write = false;
      for (int q = segment_start; q < n; ++q) {
        const int w = cand[static_cast<size_t>(q)];
        const Insn& winsn = scheduled_block[static_cast<size_t>(w)];
        if (IsPendingFlushBarrier(winsn)) {
          break;
        }
        if (!HasMemWriteDest(winsn.pn.pattern)) {
          continue;
        }
        if (load_desc[static_cast<size_t>(w)]) {
          seen_load_desc_write = true;
          continue;
        }
        full_batch_hoist.erase({earliest_movable_load, w});
        full_batch_hoist.insert({w, earliest_movable_load});
        ++lifted_full;
        if (!seen_load_desc_write) {
          prefix_batch_hoist.erase({earliest_movable_load, w});
          prefix_batch_hoist.insert({w, earliest_movable_load});
          ++lifted_prefix;
        }
      }
      if (lifted_prefix > 1) {
        out.push_back(std::move(prefix_batch_hoist));
      }
      if (lifted_full > 1 && lifted_full != lifted_prefix) {
        out.push_back(std::move(full_batch_hoist));
      }
      // Strategy 1b: lift `hub` ahead of `earliest_movable_load`.
      absl::btree_set<std::pair<int, int>> hoist_extra = base_extra_edges;
      hoist_extra.erase({earliest_movable_load, hub});
      hoist_extra.insert({hub, earliest_movable_load});
      out.push_back(std::move(hoist_extra));
    }
  }

  // Strategy 1d (`sched.c:1735-1748`, `kSched2`): `pending_lists_length` counts
  // BOTH `pending_read_mems` and `pending_write_mems`, so deferring an
  // independent pre-hub `MEM` write past `hub` (`{hub, w}`) dissolves a `> 32`
  // flush overflow at `hub` just like deferring pre-hub loads. Respect
  // `gate_load_defer_by_pref` so preference-guided BFS never fights caller
  // prologue/body preferences or inflates branching on `> 32` blocks.
  if (phase == Phase::kSched2) {
    std::vector<int> movable_pre_writes;
    for (int q = segment_start; q < flush_pos; ++q) {
      const int w = cand[static_cast<size_t>(q)];
      if (is_ancestor[static_cast<size_t>(w)]) {
        continue;
      }
      if (gate_load_defer_by_pref &&
          ranks[static_cast<size_t>(w)] <= ranks[static_cast<size_t>(hub)]) {
        continue;
      }
      const Insn& winsn = scheduled_block[static_cast<size_t>(w)];
      if (HasMemWriteDest(winsn.pn.pattern)) {
        movable_pre_writes.push_back(w);
      }
    }
    if (!movable_pre_writes.empty()) {
      std::sort(movable_pre_writes.begin(), movable_pre_writes.end(), [&](int a, int b) {
        if (ranks[static_cast<size_t>(a)] != ranks[static_cast<size_t>(b)]) {
          return ranks[static_cast<size_t>(a)] > ranks[static_cast<size_t>(b)];
        }
        return a > b;
      });
      const size_t limit = std::min<size_t>(movable_pre_writes.size(), 3);
      for (size_t i = 0; i < limit; ++i) {
        const int w = movable_pre_writes[i];
        absl::btree_set<std::pair<int, int>> next_extra = base_extra_edges;
        next_extra.erase({w, hub});
        next_extra.insert({hub, w});
        out.push_back(std::move(next_extra));
      }
    }
  }

  // Strategy 2: transfer the `> 32` flush hub back to an independent post-hub
  // `MEM` write `w` in the same segment (`{w, hub}`), e.g., when `schedule_block`
  // hoisted an independent store `hub` ahead of the original flushing store `w`.
  std::vector<int> post_writes;
  for (int q = flush_pos + 1; q < n; ++q) {
    const int w = cand[static_cast<size_t>(q)];
    const Insn& winsn = scheduled_block[static_cast<size_t>(w)];
    if (IsPendingFlushBarrier(winsn)) {
      break;
    }
    if (!HasMemWriteDest(winsn.pn.pattern) || is_descendant[static_cast<size_t>(w)]) {
      continue;
    }
    post_writes.push_back(w);
  }
  std::vector<int> chosen_writes;
  for (size_t i = 0; i < post_writes.size() && i < 2; ++i) {
    chosen_writes.push_back(post_writes[i]);
  }
  if (post_writes.size() > 2) {
    chosen_writes.push_back(post_writes.back());
  }
  for (int w : chosen_writes) {
    absl::btree_set<std::pair<int, int>> next_extra = base_extra_edges;
    next_extra.erase({hub, w});
    next_extra.insert({w, hub});
    out.push_back(std::move(next_extra));
  }

  // Strategy 3 (`sched.c:1735-1748` `flush_pending_lists`): when `cand` hits
  // `pending_lists_length > 32` at `hub`, `Analyze(cand)` emits a hard barrier
  // edge `hub -> m` to every subsequent memory op `m` in the same segment. Any
  // independent post-hub memory op `m` that executed before `hub` in the target
  // schedule (`m < hub`) cannot replay ahead of `hub` while trapped behind that
  // barrier; as a fallback after Strategies 0..2, lift all such `m` ahead of
  // `hub` (`{m, hub}`).
  if (phase == Phase::kSched2) {
    auto emit_lift_trapped = [&](bool respect_pref,
                                 std::vector<absl::btree_set<std::pair<int, int>>>* dest) {
      absl::btree_set<std::pair<int, int>> lift_trapped = base_extra_edges;
      bool any_trapped = false;
      for (int q = flush_pos + 1; q < n; ++q) {
        const int m = cand[static_cast<size_t>(q)];
        const Insn& minsn = scheduled_block[static_cast<size_t>(m)];
        if (IsPendingFlushBarrier(minsn)) {
          break;
        }
        if (m < hub && CountPendingListMemOpsForInsn(minsn, phase) > 0 &&
            !is_descendant[static_cast<size_t>(m)] &&
            (!respect_pref || ranks[static_cast<size_t>(m)] < ranks[static_cast<size_t>(hub)])) {
          lift_trapped.erase({hub, m});
          lift_trapped.insert({m, hub});
          any_trapped = true;
        }
      }
      if (any_trapped) {
        dest->push_back(std::move(lift_trapped));
      }
    };
    emit_lift_trapped(/*respect_pref=*/gate_load_defer_by_pref, &out);
    if (gate_load_defer_by_pref && fallback_out != nullptr) {
      emit_lift_trapped(/*respect_pref=*/false, fallback_out);
    }
  }
  return out;
}

// Mirrors `sched.c:2125-2157` (`SCHED_GROUP_P` for `(use (reg ...))` preceding
// `CALL_INSN`/`JUMP_INSN`): if `schedule_block` accidentally landed an
// independent instruction `mid` ahead of `(use (reg ...))` so `(use ...)` became
// adjacent to `CALL`/`JUMP` in `scheduled_block`, `target_graph.sched_group_p`
// locks them together even though they were separated in the pre-schedule block.
// Returns candidate extra-edge sets placing an independent `mid < use_idx`
// between `use_idx` and `call_idx` (`{use_idx, mid}`, `{mid, call_idx}`).
std::vector<absl::btree_set<std::pair<int, int>>> CollectUnpinSchedGroupEdgeSets(
    int n, const DepGraph& target_graph, const absl::btree_set<std::pair<int, int>>& dag_edges) {
  std::vector<std::vector<int>> rev_adj(static_cast<size_t>(n));
  for (const auto& [u, v] : dag_edges) {
    rev_adj[static_cast<size_t>(v)].push_back(u);
  }
  std::vector<absl::btree_set<std::pair<int, int>>> out;
  for (int i = 1; i < n && out.size() < 4; ++i) {
    if (!target_graph.sched_group_p[static_cast<size_t>(i)]) {
      continue;
    }
    int use_idx = i - 1;
    while (use_idx > 0 && target_graph.sched_group_p[static_cast<size_t>(use_idx)]) {
      --use_idx;
    }
    std::vector<bool> is_ancestor(static_cast<size_t>(n), false);
    std::vector<int> stack = {use_idx};
    is_ancestor[static_cast<size_t>(use_idx)] = true;
    while (!stack.empty()) {
      const int cur = stack.back();
      stack.pop_back();
      for (int pred : rev_adj[static_cast<size_t>(cur)]) {
        if (!is_ancestor[static_cast<size_t>(pred)]) {
          is_ancestor[static_cast<size_t>(pred)] = true;
          stack.push_back(pred);
        }
      }
    }
    for (int mid = use_idx - 1; mid >= 0 && out.size() < 4; --mid) {
      if (is_ancestor[static_cast<size_t>(mid)]) {
        continue;
      }
      absl::btree_set<std::pair<int, int>> extra;
      extra.insert({use_idx, mid});
      extra.insert({mid, i});
      out.push_back(std::move(extra));
    }
  }
  return out;
}

// Phase 1 of `InvertBlockOrder`: preference-respecting fast check.
// Never short-circuit to identity `P` before checking `preferred_order` or `preferred_adjacent`.
std::optional<std::vector<int>> TryFastCheckPreferenceOrder(
    absl::Span<const Insn> scheduled_block, const DepGraph& target_graph,
    absl::Span<const PrecomputedUnitInfo> unit_info, const RegFacts& facts, const MachineModel& mm,
    Phase phase, const absl::btree_set<int>& live_at_end, absl::Span<const int> preferred_order,
    absl::Span<const AdjacentPair> preferred_adjacent, bool has_valid_pref,
    std::optional<std::vector<int>>* fallback_verified_pref) {
  const int n = static_cast<int>(scheduled_block.size());
  if (has_valid_pref) {
    const VerifyOutcome pref_check =
        VerifyCandidateOrder(scheduled_block, preferred_order, unit_info,
                             /*target_log_edges=*/nullptr, facts, mm, phase, live_at_end);
    if (pref_check.matches) {
      std::vector<int> pref_vec(preferred_order.begin(), preferred_order.end());
      if (SatisfiesAdjacentPairs(pref_vec, preferred_adjacent)) {
        return pref_vec;
      }
      *fallback_verified_pref = std::move(pref_vec);
    }
    return std::nullopt;
  }
  if (preferred_adjacent.empty()) {
    std::vector<int> identity(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      identity[static_cast<size_t>(i)] = i;
    }
    if (phase == Phase::kSched2 && HasMidBlockSched2NoopSelfMove(scheduled_block, identity)) {
      return std::nullopt;
    }
    std::vector<const Insn*> id_ptrs(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      id_ptrs[static_cast<size_t>(i)] = &scheduled_block[static_cast<size_t>(i)];
    }
    const ScheduleResult sched_res =
        SchedulePtrs(id_ptrs, target_graph, unit_info, facts, mm, phase, live_at_end,
                     /*use_pos_as_luid=*/true, /*record_trace=*/false);
    bool all_match = (static_cast<int>(sched_res.order.size()) == n);
    for (int i = n - 1; all_match && i >= 0; --i) {
      if (sched_res.order[static_cast<size_t>(i)] != i) {
        all_match = false;
      }
    }
    if (all_match) {
      return identity;
    }
  }
  return std::nullopt;
}

// Immutable per-block state shared across Phases 2–4 of `InvertBlockOrder`.
struct InvertBlockOrderContext {
  absl::Span<const Insn> scheduled_block;
  const DepGraph& target_graph;
  absl::Span<const PrecomputedUnitInfo> unit_info;
  const RegFacts& facts;
  const MachineModel& mm;
  Phase phase = Phase::kSched1;
  const absl::btree_set<int>& live_at_end;
  absl::Span<const AdjacentPair> preferred_adjacent;
  int n = 0;
  bool has_valid_pref = false;
  int last_tail = -1;
  absl::btree_set<std::pair<int, int>> dag_edges;
  absl::btree_set<std::pair<int, int>> target_log_edges;
  std::vector<int> hard_next;
  std::vector<int> hard_prev;
  std::vector<int> pref_rank;
  std::vector<int> identity_rank;
  std::vector<int> mem_insns;
  int total_pending_mem_ops = 0;
  bool check_pending_flush_artifacts = false;
  std::optional<DepGraph> no_cap_graph;
  absl::btree_set<std::pair<int, int>> semantic_no_flush_cap_edges;

  bool IsPurePendingFlushArtifact(int u, int v) const {
    return check_pending_flush_artifacts && !semantic_no_flush_cap_edges.contains({u, v}) &&
           (last_tail < 0 || v < last_tail);
  }
};

// Combines `base_edges` with the maximal acyclic prefix of Phase-2 forced-replay
// LUID tie-break constraints (`sched.c:2428` `rank_for_schedule`).
absl::btree_set<std::pair<int, int>> BuildForcedReplayEdgeSet(
    int n, const absl::btree_set<std::pair<int, int>>& base_edges,
    absl::Span<const Constraint> constraints, const std::vector<int>& hard_next,
    const std::vector<int>& hard_prev, const std::vector<int>& ranks,
    absl::btree_set<std::pair<int, int>>* added_extra_out = nullptr) {
  absl::btree_set<std::pair<int, int>> edges = base_edges;
  if (constraints.empty() || n <= 1) {
    return edges;
  }

  // Contract `hard_next` / `hard_prev` chains identically to `SolveSupernodeKahn`.
  std::vector<int> node_to_super(static_cast<size_t>(n), -1);
  std::vector<int> pos_in_chain(static_cast<size_t>(n), 0);
  int num_super = 0;
  for (int v = 0; v < n; ++v) {
    if (hard_prev[static_cast<size_t>(v)] != -1) {
      continue;
    }
    const int sid = num_super++;
    int cur = v;
    int pos = 0;
    while (cur != -1) {
      if (node_to_super[static_cast<size_t>(cur)] != -1) {
        return edges;  // Chain cycle: no edge addition can make it acyclic.
      }
      node_to_super[static_cast<size_t>(cur)] = sid;
      pos_in_chain[static_cast<size_t>(cur)] = pos++;
      cur = hard_next[static_cast<size_t>(cur)];
    }
  }
  for (int v = 0; v < n; ++v) {
    if (node_to_super[static_cast<size_t>(v)] == -1) {
      return edges;
    }
  }

  // Fallback for huge blocks (never hit in practice): run `SolveSupernodeKahn`.
  if (num_super > 2048) {
    for (const Constraint& c : constraints) {
      if (c.than < 0 || c.than >= n || c.must_have_greater_luid < 0 ||
          c.must_have_greater_luid >= n || c.than == c.must_have_greater_luid) {
        continue;
      }
      const std::pair<int, int> edge = {c.than, c.must_have_greater_luid};
      if (edges.contains(edge)) {
        continue;
      }
      edges.insert(edge);
      if (!SolveSupernodeKahn(n, edges, hard_next, hard_prev, ranks).has_value()) {
        edges.erase(edge);
      } else if (added_extra_out != nullptr) {
        added_extra_out->insert(edge);
      }
    }
    return edges;
  }

  // Build supernode adjacency for `base_edges`, check acyclicity via Kahn, and
  // compute exact transitive reachability bitset in reverse topological order.
  const size_t words = (static_cast<size_t>(num_super) + 63) / 64;
  std::vector<int> adj_head(static_cast<size_t>(num_super), -1);
  std::vector<int> adj_to;
  std::vector<int> adj_next;
  adj_to.reserve(base_edges.size());
  adj_next.reserve(base_edges.size());
  std::vector<int> indeg(static_cast<size_t>(num_super), 0);
  std::vector<uint64_t> has_edge(static_cast<size_t>(num_super) * words, 0);
  for (const auto& [u, v] : base_edges) {
    const int su = node_to_super[static_cast<size_t>(u)];
    const int sv = node_to_super[static_cast<size_t>(v)];
    if (su == sv) {
      if (pos_in_chain[static_cast<size_t>(u)] > pos_in_chain[static_cast<size_t>(v)]) {
        return edges;  // Already invalid.
      }
      continue;
    }
    uint64_t& w = has_edge[static_cast<size_t>(su) * words + static_cast<size_t>(sv >> 6)];
    const uint64_t bit = uint64_t{1} << (sv & 63);
    if ((w & bit) == 0) {
      w |= bit;
      const int ei = static_cast<int>(adj_to.size());
      adj_to.push_back(sv);
      adj_next.push_back(adj_head[static_cast<size_t>(su)]);
      adj_head[static_cast<size_t>(su)] = ei;
      indeg[static_cast<size_t>(sv)] += 1;
    }
  }
  std::vector<int> topo;
  topo.reserve(static_cast<size_t>(num_super));
  for (int s = 0; s < num_super; ++s) {
    if (indeg[static_cast<size_t>(s)] == 0) {
      topo.push_back(s);
    }
  }
  for (size_t head = 0; head < topo.size(); ++head) {
    const int s = topo[head];
    for (int ei = adj_head[static_cast<size_t>(s)]; ei != -1;
         ei = adj_next[static_cast<size_t>(ei)]) {
      const int nxt = adj_to[static_cast<size_t>(ei)];
      if (--indeg[static_cast<size_t>(nxt)] == 0) {
        topo.push_back(nxt);
      }
    }
  }
  if (static_cast<int>(topo.size()) != num_super) {
    return edges;  // Base graph is cyclic: no edge addition can succeed.
  }

  std::vector<uint64_t> reach(static_cast<size_t>(num_super) * words, 0);
  for (int ti = num_super - 1; ti >= 0; --ti) {
    const int s = topo[static_cast<size_t>(ti)];
    uint64_t* rs = &reach[static_cast<size_t>(s) * words];
    rs[static_cast<size_t>(s >> 6)] |= uint64_t{1} << (s & 63);
    for (int ei = adj_head[static_cast<size_t>(s)]; ei != -1;
         ei = adj_next[static_cast<size_t>(ei)]) {
      const int nxt = adj_to[static_cast<size_t>(ei)];
      const uint64_t* rn = &reach[static_cast<size_t>(nxt) * words];
      for (size_t wi = 0; wi < words; ++wi) {
        rs[wi] |= rn[wi];
      }
    }
  }

  for (const Constraint& c : constraints) {
    if (c.than < 0 || c.than >= n || c.must_have_greater_luid < 0 ||
        c.must_have_greater_luid >= n || c.than == c.must_have_greater_luid) {
      continue;
    }
    const std::pair<int, int> edge = {c.than, c.must_have_greater_luid};
    if (edges.contains(edge)) {
      continue;
    }
    const int su = node_to_super[static_cast<size_t>(edge.first)];
    const int sv = node_to_super[static_cast<size_t>(edge.second)];
    if (su == sv) {
      if (pos_in_chain[static_cast<size_t>(edge.first)] >
          pos_in_chain[static_cast<size_t>(edge.second)]) {
        continue;
      }
      edges.insert(edge);
      if (added_extra_out != nullptr) {
        added_extra_out->insert(edge);
      }
      continue;
    }
    // Adding `su -> sv` introduces a cycle iff `su` is reachable from `sv`.
    if ((reach[static_cast<size_t>(sv) * words + static_cast<size_t>(su >> 6)] &
         (uint64_t{1} << (su & 63))) != 0) {
      continue;
    }
    edges.insert(edge);
    if (added_extra_out != nullptr) {
      added_extra_out->insert(edge);
    }
    if ((reach[static_cast<size_t>(su) * words + static_cast<size_t>(sv >> 6)] &
         (uint64_t{1} << (sv & 63))) == 0) {
      const uint64_t* rsv = &reach[static_cast<size_t>(sv) * words];
      const size_t su_word = static_cast<size_t>(su >> 6);
      const uint64_t su_bit = uint64_t{1} << (su & 63);
      for (int x = 0; x < num_super; ++x) {
        uint64_t* rx = &reach[static_cast<size_t>(x) * words];
        if ((rx[su_word] & su_bit) != 0) {
          for (size_t wi = 0; wi < words; ++wi) {
            rx[wi] |= rsv[wi];
          }
        }
      }
    }
  }
  return edges;
}

// Phase 3 primitive: preference-biased supernode Kahn + exact forward verification.
std::optional<std::vector<int>> TrySupernodeKahnAndVerify(
    const InvertBlockOrderContext& ctx, const absl::btree_set<std::pair<int, int>>& edges,
    bool use_soft_adj, const std::vector<int>& ranks, VerifyOutcome* out_outcome,
    std::vector<int>* out_cand = nullptr, bool unpin_sched_group = false) {
  std::vector<int> nxt =
      unpin_sched_group ? std::vector<int>(static_cast<size_t>(ctx.n), -1) : ctx.hard_next;
  std::vector<int> prv =
      unpin_sched_group ? std::vector<int>(static_cast<size_t>(ctx.n), -1) : ctx.hard_prev;
  if (use_soft_adj) {
    for (const AdjacentPair& p : ctx.preferred_adjacent) {
      TryMergeChainPair(p.first, p.second, ctx.n, edges, &nxt, &prv, ranks);
    }
  }
  std::optional<std::vector<int>> cand = SolveSupernodeKahn(ctx.n, edges, nxt, prv, ranks);
  if (!cand.has_value()) {
    return std::nullopt;
  }
  if (out_cand != nullptr) {
    *out_cand = *cand;
  }
  VerifyOutcome outcome =
      VerifyCandidateOrder(ctx.scheduled_block, *cand, ctx.unit_info,
                           ctx.check_pending_flush_artifacts ? &ctx.target_log_edges : nullptr,
                           ctx.facts, ctx.mm, ctx.phase, ctx.live_at_end);
  if (out_outcome != nullptr) {
    *out_outcome = outcome;
  }
  if (outcome.matches) {
    return cand;
  }
  return std::nullopt;
}

struct PendingFlushRelaxState {
  absl::btree_set<std::pair<int, int>> pref_relaxed_call_edges;
  absl::btree_set<std::pair<int, int>> pref_relaxed_flush_edges;
  absl::btree_set<std::pair<int, int>> pref_relaxed_all_edges;
  VerifyOutcome relaxed_outcome;
  std::vector<int> relaxed_cand;
  absl::btree_set<std::pair<int, int>> no_cap_replay_extra;
  VerifyOutcome no_cap_relaxed_outcome;
  std::vector<int> no_cap_relaxed_cand;
  bool has_no_cap_relaxed = false;
  absl::btree_set<std::pair<int, int>> flush_only_replay_extra;
  VerifyOutcome flush_only_outcome;
  std::vector<int> flush_only_cand;
  bool has_flush_only_relaxed = false;
};

// Phase 3 relaxation for preference-requested `sched.c:1704` call-artifact and
// `sched.c:1740, 1748` (`pending_lists_length > 32`) flush-cap artifact edges.
std::optional<std::vector<int>> TryPendingFlushDissolutionFallback(
    const InvertBlockOrderContext& ctx,
    const absl::btree_set<std::pair<int, int>>& constrained_edges,
    std::optional<std::vector<int>>* fallback_verified_pref, PendingFlushRelaxState* state) {
  if (!ctx.has_valid_pref) {
    return std::nullopt;
  }
  bool wants_pending_flush_relax = false;
  for (const auto& [u, v] : ctx.dag_edges) {
    if (ctx.pref_rank[static_cast<size_t>(v)] < ctx.pref_rank[static_cast<size_t>(u)]) {
      if (ctx.phase == Phase::kSched2 &&
          IsPureSched1704CallArtifactEdge(ctx.scheduled_block, ctx.target_graph, u, v, ctx.mm)) {
        state->pref_relaxed_call_edges.insert({u, v});
      } else if (ctx.IsPurePendingFlushArtifact(u, v)) {
        state->pref_relaxed_flush_edges.insert({u, v});
        wants_pending_flush_relax = true;
      }
    }
  }
  if (wants_pending_flush_relax) {
    // `sched.c:1740, 1748` (`flush_pending_lists`): `pending_lists_length > 32`
    // is all-or-nothing. When `preferred_order` moves memory ops across a
    // post-`sched2` flush hub to dissolve the cap overflow, all pure flush-cap
    // artifact edges vanish together and `rank_for_schedule` (`sched.c:2428`)
    // LUID tie-break constraints follow the unflushed `no_cap_graph` priorities;
    // `VerifyCandidateOrder` still verifies exact `Analyze(cand)` WITH `> 32`.
    // Keep `pref_relaxed_flush_edges` separate from `sched.c:1704` call artifact
    // edges so `no_cap_edges` matches `*no_cap_graph` exactly.
    for (const auto& [u, v] : ctx.dag_edges) {
      if (ctx.IsPurePendingFlushArtifact(u, v)) {
        state->pref_relaxed_flush_edges.insert({u, v});
      }
    }
    if (ctx.no_cap_graph.has_value()) {
      const ForcedReplayResult no_cap_replay = RunForcedReplay(
          ctx.scheduled_block, *ctx.no_cap_graph, ctx.facts, ctx.mm, ctx.phase, ctx.live_at_end);
      absl::btree_set<std::pair<int, int>> pref_relaxed_union = state->pref_relaxed_call_edges;
      pref_relaxed_union.insert(state->pref_relaxed_flush_edges.begin(),
                                state->pref_relaxed_flush_edges.end());
      absl::btree_set<std::pair<int, int>> base_no_cap_edges;
      for (const auto& e : ctx.dag_edges) {
        if (!pref_relaxed_union.contains(e)) {
          base_no_cap_edges.insert(e);
        }
      }
      const absl::btree_set<std::pair<int, int>> no_cap_edges = BuildForcedReplayEdgeSet(
          ctx.n, base_no_cap_edges, no_cap_replay.constraints, ctx.hard_next, ctx.hard_prev,
          ctx.pref_rank, &state->no_cap_replay_extra);
      state->has_no_cap_relaxed = true;
      if (auto verified = TrySupernodeKahnAndVerify(ctx, no_cap_edges, /*use_soft_adj=*/true,
                                                    ctx.pref_rank, &state->no_cap_relaxed_outcome,
                                                    &state->no_cap_relaxed_cand);
          verified.has_value()) {
        if (SatisfiesAdjacentPairs(*verified, ctx.preferred_adjacent)) {
          return verified;
        }
        if (!fallback_verified_pref->has_value()) {
          *fallback_verified_pref = std::move(verified);
        }
      }
      // When `preferred_order` also requested relaxing `sched.c:1704` call edges,
      // `no_cap_graph` still contains those call edges; also test dropping ONLY
      // `pref_relaxed_flush_edges` so an unsolvable call hoist cannot mask flush dissolution.
      if (!state->pref_relaxed_call_edges.empty()) {
        absl::btree_set<std::pair<int, int>> flush_only_edges;
        for (const auto& e : ctx.dag_edges) {
          if (!state->pref_relaxed_flush_edges.contains(e)) {
            flush_only_edges.insert(e);
          }
        }
        for (const auto& e : state->no_cap_replay_extra) {
          if (!flush_only_edges.contains(e)) {
            flush_only_edges.insert(e);
            if (!SolveSupernodeKahn(ctx.n, flush_only_edges, ctx.hard_next, ctx.hard_prev,
                                    ctx.pref_rank)
                     .has_value()) {
              flush_only_edges.erase(e);
            } else {
              state->flush_only_replay_extra.insert(e);
            }
          }
        }
        state->has_flush_only_relaxed = true;
        if (auto verified = TrySupernodeKahnAndVerify(ctx, flush_only_edges, /*use_soft_adj=*/true,
                                                      ctx.pref_rank, &state->flush_only_outcome,
                                                      &state->flush_only_cand);
            verified.has_value()) {
          if (SatisfiesAdjacentPairs(*verified, ctx.preferred_adjacent)) {
            return verified;
          }
          if (!fallback_verified_pref->has_value()) {
            *fallback_verified_pref = std::move(verified);
          }
        }
      }
    }
  }
  state->pref_relaxed_all_edges = state->pref_relaxed_call_edges;
  state->pref_relaxed_all_edges.insert(state->pref_relaxed_flush_edges.begin(),
                                       state->pref_relaxed_flush_edges.end());
  if (!state->pref_relaxed_all_edges.empty()) {
    absl::btree_set<std::pair<int, int>> relaxed_edges = constrained_edges;
    for (const auto& edge : state->pref_relaxed_all_edges) {
      relaxed_edges.erase(edge);
    }
    if (auto verified =
            TrySupernodeKahnAndVerify(ctx, relaxed_edges, /*use_soft_adj=*/true, ctx.pref_rank,
                                      &state->relaxed_outcome, &state->relaxed_cand);
        verified.has_value()) {
      if (SatisfiesAdjacentPairs(*verified, ctx.preferred_adjacent)) {
        return verified;
      }
      if (!fallback_verified_pref->has_value()) {
        *fallback_verified_pref = std::move(verified);
      }
    }
  }
  return std::nullopt;
}

struct ConflictSearchState {
  absl::btree_set<std::pair<int, int>> extra_edges;
  absl::btree_set<std::pair<int, int>> dropped_dag_edges;
  bool use_soft_adj = true;
  bool use_pref_rank = true;
  bool unpin_sched_group = false;
};

struct ConflictRefinementQueues {
  using StateKey = std::tuple<absl::btree_set<std::pair<int, int>>,
                              absl::btree_set<std::pair<int, int>>, bool, bool, bool>;
  absl::btree_set<StateKey> visited;
  // Keep preference-guided (`use_pref_rank == true`) search states strictly
  // ahead of `identity_rank` (`use_pref_rank == false`) fallback states so an
  // early `identity_rank` match never preempts multi-conflict refinement of
  // `preferred_order` (`sched.c:schedule_block`).
  std::deque<ConflictSearchState> pref_worklist;
  std::deque<ConflictSearchState> fallback_worklist;

  void Enqueue(const InvertBlockOrderContext& ctx, ConflictSearchState st,
               bool force_fallback = false) {
    const bool is_primary_pref = !force_fallback && st.use_pref_rank && !st.unpin_sched_group &&
                                 (ctx.preferred_adjacent.empty() || st.use_soft_adj);
    if (is_primary_pref && static_cast<int>(visited.size()) >= kMaxSearchStates) {
      return;
    }
    StateKey key{st.extra_edges, st.dropped_dag_edges, st.use_soft_adj, st.use_pref_rank,
                 st.unpin_sched_group};
    if (visited.insert(std::move(key)).second) {
      if (is_primary_pref) {
        pref_worklist.push_back(std::move(st));
      } else {
        fallback_worklist.push_back(std::move(st));
      }
    }
  }

  void EnqueueCallBugRelaxations(const InvertBlockOrderContext& ctx,
                                 const ConflictSearchState& base, int focus_insn,
                                 bool walk_priority_ancestors = false) {
    if (focus_insn < 0 || focus_insn >= ctx.n) {
      return;
    }
    auto enqueue_edge = [&](int call_idx, int insn_idx) {
      const std::pair<int, int> art_edge = {call_idx, insn_idx};
      if (!base.dropped_dag_edges.contains(art_edge)) {
        ConflictSearchState nxt = base;
        nxt.dropped_dag_edges.insert(art_edge);
        nxt.extra_edges.erase(art_edge);
        nxt.extra_edges.insert({insn_idx, call_idx});
        Enqueue(ctx, std::move(nxt));
      }
    };
    for (const Link& l : ctx.target_graph.log_links[static_cast<size_t>(focus_insn)]) {
      if (IsPureSched1704CallArtifactEdge(ctx.scheduled_block, ctx.target_graph, l.target,
                                          focus_insn, ctx.mm)) {
        enqueue_edge(l.target, focus_insn);
      }
    }
    if (!walk_priority_ancestors) {
      return;
    }
    // Walk critical-priority `LOG_LINKS` ancestors of `competitor`
    // (`sched.c:1424-1500`): a pure `sched.c:1704` anti-edge `(c -> v)`
    // (`cost == 1`) can strictly lower `priority(competitor)` only if `pri(c) > 1`
    // and `(c -> v -> ... -> competitor)` lies on a tight maximum-priority path.
    bool has_call_before_focus = false;
    for (int i = 0; i < focus_insn; ++i) {
      if (ctx.scheduled_block[static_cast<size_t>(i)].kind == Insn::Kind::kCall) {
        has_call_before_focus = true;
        break;
      }
    }
    if (!has_call_before_focus) {
      return;
    }
    const int lim = focus_insn + 1;
    std::vector<uint8_t> rec(static_cast<size_t>(lim), 0);
    std::vector<int> rcost(static_cast<size_t>(lim), 1);
    std::vector<int> pri(static_cast<size_t>(lim), 1);
    for (int i = 0; i < lim; ++i) {
      rec[static_cast<size_t>(i)] = ctx.mm.IsRecognized(ctx.scheduled_block[i].pn) ? 1 : 0;
      rcost[static_cast<size_t>(i)] =
          rec[static_cast<size_t>(i)] != 0
              ? std::max(1, ctx.mm.ResultReadyCost(ctx.scheduled_block[i].pn, ctx.phase))
              : 1;
      int p = 1;
      for (const Link& l : ctx.target_graph.log_links[static_cast<size_t>(i)]) {
        if (l.target < 0 || l.target >= i) continue;
        const int c = (rec[static_cast<size_t>(i)] == 0 || l.kind != DepKind::kTrue)
                          ? 1
                          : rcost[static_cast<size_t>(l.target)];
        p = std::max(p, pri[static_cast<size_t>(l.target)] + c - 1);
      }
      pri[static_cast<size_t>(i)] = p;
    }
    if (pri[static_cast<size_t>(focus_insn)] <= 1) {
      return;
    }
    absl::btree_set<int> visited_anc;
    std::deque<int> bfs;
    visited_anc.insert(focus_insn);
    bfs.push_back(focus_insn);
    while (!bfs.empty()) {
      const int cur = bfs.front();
      bfs.pop_front();
      const int p_cur = pri[static_cast<size_t>(cur)];
      if (p_cur <= 1) continue;
      for (const Link& l : ctx.target_graph.log_links[static_cast<size_t>(cur)]) {
        if (l.target < 0 || l.target >= cur) continue;
        const int c = (rec[static_cast<size_t>(cur)] == 0 || l.kind != DepKind::kTrue)
                          ? 1
                          : rcost[static_cast<size_t>(l.target)];
        if (pri[static_cast<size_t>(l.target)] + c - 1 != p_cur) {
          continue;
        }
        if (cur != focus_insn && pri[static_cast<size_t>(l.target)] > 1 &&
            IsPureSched1704CallArtifactEdge(ctx.scheduled_block, ctx.target_graph, l.target, cur,
                                            ctx.mm)) {
          enqueue_edge(l.target, cur);
        }
        if (visited_anc.insert(l.target).second) {
          bfs.push_back(l.target);
        }
      }
    }
  }

  void EnqueuePendingFlushDissolution(const InvertBlockOrderContext& ctx,
                                      const ConflictSearchState& base,
                                      const absl::btree_set<std::pair<int, int>>& edges,
                                      absl::Span<const int> cand, const std::vector<int>& ranks,
                                      int preferred_flush_sink = -1) {
    if (!ctx.check_pending_flush_artifacts || base.dropped_dag_edges.empty() ||
        static_cast<int>(cand.size()) != ctx.n) {
      return;
    }
    const bool gate_by_pref = ctx.has_valid_pref && base.use_pref_rank;
    std::vector<absl::btree_set<std::pair<int, int>>> fallback_extras;
    for (auto& extra : ComputePendingFlushDissolutionExtraEdges(
             ctx.scheduled_block, ctx.phase, base.extra_edges, edges, cand, ranks,
             ctx.preferred_adjacent, base.use_soft_adj, gate_by_pref, preferred_flush_sink,
             &fallback_extras)) {
      ConflictSearchState nxt = base;
      nxt.extra_edges = std::move(extra);
      Enqueue(ctx, std::move(nxt));
    }
    for (auto& extra : fallback_extras) {
      ConflictSearchState nxt = base;
      nxt.extra_edges = std::move(extra);
      Enqueue(ctx, std::move(nxt), /*force_fallback=*/true);
    }
  }
};

absl::btree_set<std::pair<int, int>> BuildEffectiveEdges(
    const absl::btree_set<std::pair<int, int>>& dag_edges, const ConflictSearchState& st) {
  absl::btree_set<std::pair<int, int>> edges = dag_edges;
  for (const auto& e : st.dropped_dag_edges) {
    edges.erase(e);
  }
  for (const auto& e : st.extra_edges) {
    edges.insert(e);
  }
  return edges;
}

// Seeds Phase 4 conflict-driven refinement worklists from Phase 2/3 outcomes.
void SeedConflictRefinementWorklists(const InvertBlockOrderContext& ctx,
                                     const PendingFlushRelaxState& relax,
                                     const absl::btree_set<std::pair<int, int>>& replay_extra,
                                     const VerifyOutcome& phase3_outcome,
                                     absl::Span<const int> phase3_cand,
                                     bool only_refine_pref_relaxed,
                                     ConflictRefinementQueues* queues) {
  // Seed worklist: (1) Phase-2 root + first conflict edge / call-bug relaxation,
  // (2) clean `E_dag` root, (3) uncontracted soft-adj root if `preferred_adjacent` was non-empty.
  if (!relax.pref_relaxed_all_edges.empty()) {
    if (relax.has_no_cap_relaxed) {
      if (relax.no_cap_relaxed_outcome.dag_differs && !relax.no_cap_relaxed_cand.empty()) {
        ConflictSearchState st;
        st.extra_edges = relax.no_cap_replay_extra;
        st.dropped_dag_edges = relax.pref_relaxed_all_edges;
        st.use_soft_adj = true;
        st.use_pref_rank = true;
        queues->EnqueuePendingFlushDissolution(ctx, st, BuildEffectiveEdges(ctx.dag_edges, st),
                                               relax.no_cap_relaxed_cand, ctx.pref_rank);
      }
      if (!only_refine_pref_relaxed && !relax.no_cap_relaxed_cand.empty()) {
        // When no verified preimage exists yet, seed `fallback_worklist`
        // (`use_pref_rank = false`) with un-gated flush dissolution from the
        // clean dropped-flush DAG so multi-store cascades dissolve without
        // disturbing `pref_worklist` preference alignment.
        ConflictSearchState st_clean_id;
        st_clean_id.dropped_dag_edges = relax.pref_relaxed_all_edges;
        st_clean_id.use_soft_adj = true;
        st_clean_id.use_pref_rank = false;
        queues->EnqueuePendingFlushDissolution(ctx, st_clean_id,
                                               BuildEffectiveEdges(ctx.dag_edges, st_clean_id),
                                               relax.no_cap_relaxed_cand, ctx.identity_rank);
        queues->Enqueue(ctx, st_clean_id);
      }
      if (relax.no_cap_relaxed_outcome.target >= 0 &&
          relax.no_cap_relaxed_outcome.competitor >= 0) {
        ConflictSearchState st;
        st.extra_edges = relax.no_cap_replay_extra;
        st.dropped_dag_edges = relax.pref_relaxed_all_edges;
        st.extra_edges.insert(
            {relax.no_cap_relaxed_outcome.competitor, relax.no_cap_relaxed_outcome.target});
        st.use_soft_adj = true;
        st.use_pref_rank = true;
        queues->Enqueue(ctx, std::move(st));
      }
      if (relax.has_flush_only_relaxed && !relax.pref_relaxed_flush_edges.empty()) {
        if (relax.flush_only_outcome.dag_differs && !relax.flush_only_cand.empty()) {
          ConflictSearchState st;
          st.extra_edges = relax.flush_only_replay_extra;
          st.dropped_dag_edges = relax.pref_relaxed_flush_edges;
          st.use_soft_adj = true;
          st.use_pref_rank = true;
          queues->EnqueuePendingFlushDissolution(ctx, st, BuildEffectiveEdges(ctx.dag_edges, st),
                                                 relax.flush_only_cand, ctx.pref_rank);
        }
        if (relax.flush_only_outcome.target >= 0 && relax.flush_only_outcome.competitor >= 0) {
          ConflictSearchState st;
          st.extra_edges = relax.flush_only_replay_extra;
          st.dropped_dag_edges = relax.pref_relaxed_flush_edges;
          st.extra_edges.insert(
              {relax.flush_only_outcome.competitor, relax.flush_only_outcome.target});
          st.use_soft_adj = true;
          st.use_pref_rank = true;
          queues->Enqueue(ctx, std::move(st));
        }
        ConflictSearchState clean_flush_relaxed;
        clean_flush_relaxed.dropped_dag_edges = relax.pref_relaxed_flush_edges;
        clean_flush_relaxed.use_soft_adj = true;
        clean_flush_relaxed.use_pref_rank = true;
        queues->Enqueue(ctx, std::move(clean_flush_relaxed));
      }
    }
    if (relax.relaxed_outcome.target >= 0 && relax.relaxed_outcome.competitor >= 0) {
      ConflictSearchState st;
      st.extra_edges = replay_extra;
      for (const auto& edge : relax.pref_relaxed_all_edges) {
        st.extra_edges.erase(edge);
      }
      st.dropped_dag_edges = relax.pref_relaxed_all_edges;
      st.extra_edges.insert({relax.relaxed_outcome.competitor, relax.relaxed_outcome.target});
      st.use_soft_adj = true;
      st.use_pref_rank = true;
      queues->Enqueue(ctx, std::move(st));
    }
    ConflictSearchState clean_relaxed;
    clean_relaxed.dropped_dag_edges = relax.pref_relaxed_all_edges;
    clean_relaxed.use_soft_adj = true;
    clean_relaxed.use_pref_rank = true;
    queues->Enqueue(ctx, std::move(clean_relaxed));
    if (!ctx.preferred_adjacent.empty()) {
      ConflictSearchState no_adj_relaxed;
      no_adj_relaxed.dropped_dag_edges = relax.pref_relaxed_all_edges;
      no_adj_relaxed.use_soft_adj = false;
      no_adj_relaxed.use_pref_rank = true;
      queues->Enqueue(ctx, std::move(no_adj_relaxed));
    }
  }
  if (only_refine_pref_relaxed) {
    return;
  }
  if (phase3_outcome.target >= 0 && phase3_outcome.competitor >= 0) {
    ConflictSearchState st;
    st.extra_edges = replay_extra;
    st.extra_edges.insert({phase3_outcome.competitor, phase3_outcome.target});
    st.use_soft_adj = true;
    st.use_pref_rank = true;
    queues->Enqueue(ctx, std::move(st));
    ConflictSearchState base_replay{
        .extra_edges = replay_extra, .use_soft_adj = true, .use_pref_rank = true};
    queues->EnqueueCallBugRelaxations(ctx, base_replay, phase3_outcome.competitor,
                                      /*walk_priority_ancestors=*/true);
    queues->EnqueueCallBugRelaxations(ctx, base_replay, phase3_outcome.target);
    ConflictSearchState base_clean{.extra_edges = {}, .use_soft_adj = true, .use_pref_rank = true};
    queues->EnqueueCallBugRelaxations(ctx, base_clean, phase3_outcome.competitor,
                                      /*walk_priority_ancestors=*/true);
    queues->EnqueueCallBugRelaxations(ctx, base_clean, phase3_outcome.target);
  }
  if (phase3_outcome.dag_differs && ctx.total_pending_mem_ops > 32) {
    ConflictSearchState st;
    st.extra_edges = replay_extra;
    for (size_t j = 0; j + 1 < ctx.mem_insns.size(); ++j) {
      st.extra_edges.insert({ctx.mem_insns[j], ctx.mem_insns[j + 1]});
    }
    st.use_soft_adj = true;
    st.use_pref_rank = true;
    queues->Enqueue(ctx, std::move(st));
  }
  // Mirrors `sched.c:1740-1748` (`pending_lists_length > 32`) for BOTH
  // `kSched1` and `kSched2` regardless of whether `preferred_order` relaxed
  // flush edges: when Phase 3 failed on a `> 32`-memory block containing pure
  // flush-cap artifact edges, seed `fallback_worklist` with identity-ranked
  // `no_cap` states (dropping all pure flush edges) and flush-dissolution
  // candidates so a conflicting soft preference cannot hide a valid preimage.
  if (ctx.check_pending_flush_artifacts && ctx.no_cap_graph.has_value()) {
    absl::btree_set<std::pair<int, int>> all_pending_flush_edges;
    for (const auto& [u, v] : ctx.dag_edges) {
      if (ctx.IsPurePendingFlushArtifact(u, v)) {
        all_pending_flush_edges.insert({u, v});
      }
    }
    if (!all_pending_flush_edges.empty()) {
      const ForcedReplayResult nc_replay = RunForcedReplay(
          ctx.scheduled_block, *ctx.no_cap_graph, ctx.facts, ctx.mm, ctx.phase, ctx.live_at_end);
      absl::btree_set<std::pair<int, int>> clean_edges;
      for (const auto& e : ctx.dag_edges) {
        if (!all_pending_flush_edges.contains(e)) {
          clean_edges.insert(e);
        }
      }
      absl::btree_set<std::pair<int, int>> nc_extra;
      const absl::btree_set<std::pair<int, int>> nc_edges =
          BuildForcedReplayEdgeSet(ctx.n, clean_edges, nc_replay.constraints, ctx.hard_next,
                                   ctx.hard_prev, ctx.identity_rank, &nc_extra);
      ConflictSearchState nc_clean;
      nc_clean.dropped_dag_edges = all_pending_flush_edges;
      nc_clean.use_soft_adj = true;
      // Keep identity-ranked no-cap flush-dissolution states in
      // `fallback_worklist` (`use_pref_rank = false`) whenever `preferred_order`
      // is valid so they never preempt preference-guided conflict refinement
      // when a preference-preserving preimage exists.
      nc_clean.use_pref_rank = !ctx.has_valid_pref;
      const std::vector<int>& nc_ranks = nc_clean.use_pref_rank ? ctx.pref_rank : ctx.identity_rank;
      if (!phase3_cand.empty()) {
        queues->EnqueuePendingFlushDissolution(ctx, nc_clean, clean_edges, phase3_cand, nc_ranks,
                                               phase3_outcome.competitor);
      }
      queues->Enqueue(ctx, nc_clean);
      ConflictSearchState nc_base;
      nc_base.extra_edges = nc_extra;
      nc_base.dropped_dag_edges = all_pending_flush_edges;
      nc_base.use_soft_adj = true;
      nc_base.use_pref_rank = !ctx.has_valid_pref;
      if (!phase3_cand.empty()) {
        queues->EnqueuePendingFlushDissolution(ctx, nc_base, nc_edges, phase3_cand, nc_ranks,
                                               phase3_outcome.competitor);
      }
      queues->Enqueue(ctx, nc_base);
    }
  }
  for (auto& unpin_extra : CollectUnpinSchedGroupEdgeSets(ctx.n, ctx.target_graph, ctx.dag_edges)) {
    ConflictSearchState st;
    st.extra_edges = std::move(unpin_extra);
    st.use_soft_adj = true;
    st.use_pref_rank = false;
    st.unpin_sched_group = true;
    queues->Enqueue(ctx, std::move(st));
  }
  queues->Enqueue(
      ctx, ConflictSearchState{.extra_edges = {}, .use_soft_adj = true, .use_pref_rank = true});
  if (!ctx.preferred_adjacent.empty()) {
    queues->Enqueue(ctx, ConflictSearchState{
                             .extra_edges = replay_extra,
                             .use_soft_adj = false,
                             .use_pref_rank = true,
                         });
    queues->Enqueue(
        ctx, ConflictSearchState{.extra_edges = {}, .use_soft_adj = false, .use_pref_rank = true});
  }
  if (ctx.has_valid_pref) {
    queues->Enqueue(ctx, ConflictSearchState{
                             .extra_edges = replay_extra,
                             .use_soft_adj = true,
                             .use_pref_rank = false,
                         });
    queues->Enqueue(
        ctx, ConflictSearchState{.extra_edges = {}, .use_soft_adj = false, .use_pref_rank = false});
  }
}

// Mirrors `flow.c:2076-2092`, `sched.c:1488, 3191-3215`: when `competitor` (or
// one of its `LOG_LINKS` ancestors `u`) currently holds a skipped block-0
// prefix `LOG_LINK` in `cur_cand` order, placing another reader `w` of that
// prefix definition ahead of `u` transfers the `flow` `LOG_LINK` priority
// boost off `u`'s chain.
void EnqueuePrefixFlowLinkTransfers(const InvertBlockOrderContext& ctx,
                                    const ConflictSearchState& cur,
                                    const absl::btree_set<std::pair<int, int>>& edges,
                                    absl::Span<const int> cur_cand, int competitor,
                                    ConflictRefinementQueues* queues) {
  if (ctx.phase != Phase::kSched1 || cur_cand.empty() || competitor < 0) {
    return;
  }
  absl::btree_map<int, int> first_owner;
  absl::btree_map<int, std::vector<int>> readers_by_prefix;
  for (int idx : cur_cand) {
    for (const auto& pl : ctx.scheduled_block[static_cast<size_t>(idx)].prefix_flow_links) {
      if (pl.prefix_idx < 0) {
        continue;
      }
      first_owner.try_emplace(pl.prefix_idx, idx);
      readers_by_prefix[pl.prefix_idx].push_back(idx);
    }
  }
  if (first_owner.empty()) {
    return;
  }
  // Collect `competitor` and its `LOG_LINKS` ancestors in `ctx.target_graph`.
  absl::btree_set<int> ancestors;
  std::deque<int> bfs;
  ancestors.insert(competitor);
  bfs.push_back(competitor);
  while (!bfs.empty()) {
    const int v = bfs.front();
    bfs.pop_front();
    for (const Link& l : ctx.target_graph.log_links[static_cast<size_t>(v)]) {
      if (l.target >= 0 && l.target < ctx.n && ancestors.insert(l.target).second) {
        bfs.push_back(l.target);
      }
    }
  }
  for (int u : ancestors) {
    for (const auto& pl : ctx.scheduled_block[static_cast<size_t>(u)].prefix_flow_links) {
      const auto it = first_owner.find(pl.prefix_idx);
      if (it == first_owner.end() || it->second != u) {
        continue;
      }
      const auto rit = readers_by_prefix.find(pl.prefix_idx);
      if (rit == readers_by_prefix.end()) {
        continue;
      }
      for (int w : rit->second) {
        if (w == u) {
          continue;
        }
        const std::pair<int, int> fwd = {w, u};
        const std::pair<int, int> rev = {u, w};
        if (edges.contains(fwd) || ctx.dag_edges.contains(rev)) {
          continue;
        }
        ConflictSearchState nxt = cur;
        nxt.extra_edges.erase(rev);
        nxt.extra_edges.insert(fwd);
        queues->Enqueue(ctx, std::move(nxt));
      }
    }
  }
}

// Phase 4: Bounded deterministic conflict-driven refinement (`<= 32` refinements, `<= 64` states).
// Note: `pending_lists_length > 32` (`sched.c:1740, 1748`) is all-or-nothing and handled
// as a group via `all_pending_flush_edges` / `ComputePendingFlushDissolutionExtraEdges`
// rather than single-edge drops (which would exhaust `kMaxSearchStates` on a 35-edge flush hub).
std::optional<std::vector<int>> RunConflictDrivenRefinementBfs(
    const InvertBlockOrderContext& ctx, const PendingFlushRelaxState& relax,
    const absl::btree_set<std::pair<int, int>>& replay_extra, const VerifyOutcome& phase3_outcome,
    absl::Span<const int> phase3_cand, bool only_refine_pref_relaxed,
    std::optional<std::vector<int>>* fallback_verified_pref) {
  ConflictRefinementQueues queues;
  SeedConflictRefinementWorklists(ctx, relax, replay_extra, phase3_outcome, phase3_cand,
                                  only_refine_pref_relaxed, &queues);

  int refinements = 0;
  int pref_refinements = 0;
  constexpr int kMaxPrefRefinements = kMaxConflictRefinements - 6;
  while (refinements < kMaxConflictRefinements) {
    ConflictSearchState cur;
    if (!queues.pref_worklist.empty() &&
        (queues.fallback_worklist.empty() || pref_refinements < kMaxPrefRefinements)) {
      cur = std::move(queues.pref_worklist.front());
      queues.pref_worklist.pop_front();
      ++pref_refinements;
    } else if (!queues.fallback_worklist.empty()) {
      cur = std::move(queues.fallback_worklist.front());
      queues.fallback_worklist.pop_front();
    } else {
      break;
    }
    ++refinements;

    const absl::btree_set<std::pair<int, int>> edges = BuildEffectiveEdges(ctx.dag_edges, cur);
    const std::vector<int>& ranks = cur.use_pref_rank ? ctx.pref_rank : ctx.identity_rank;
    VerifyOutcome outcome;
    std::vector<int> cur_cand;
    if (auto verified = TrySupernodeKahnAndVerify(ctx, edges, cur.use_soft_adj, ranks, &outcome,
                                                  &cur_cand, cur.unpin_sched_group);
        verified.has_value()) {
      if (SatisfiesAdjacentPairs(*verified, ctx.preferred_adjacent) ||
          (queues.pref_worklist.empty() && !cur.use_soft_adj)) {
        return verified;
      }
      if (!fallback_verified_pref->has_value()) {
        *fallback_verified_pref = std::move(verified);
      }
    }

    if (ctx.total_pending_mem_ops > 32) {
      if (cur.dropped_dag_edges.empty() && outcome.dag_differs) {
        ConflictSearchState nxt = cur;
        for (size_t j = 0; j + 1 < ctx.mem_insns.size(); ++j) {
          nxt.extra_edges.insert({ctx.mem_insns[j], ctx.mem_insns[j + 1]});
        }
        queues.Enqueue(ctx, std::move(nxt));
      } else if (!cur.dropped_dag_edges.empty()) {
        queues.EnqueuePendingFlushDissolution(ctx, cur, edges, cur_cand, ranks, outcome.competitor);
      }
    }
    if (outcome.target >= 0 && outcome.competitor >= 0) {
      const std::pair<int, int> conflict_edge = {outcome.competitor, outcome.target};
      const std::pair<int, int> reverse_edge = {outcome.target, outcome.competitor};
      if (cur.extra_edges.contains(reverse_edge)) {
        ConflictSearchState nxt = cur;
        nxt.extra_edges.erase(reverse_edge);
        nxt.extra_edges.insert(conflict_edge);
        queues.Enqueue(ctx, std::move(nxt));
      } else if (!edges.contains(conflict_edge)) {
        ConflictSearchState nxt = cur;
        nxt.extra_edges.insert(conflict_edge);
        queues.Enqueue(ctx, std::move(nxt));
      }
      EnqueuePrefixFlowLinkTransfers(ctx, cur, edges, cur_cand, outcome.competitor, &queues);
      queues.EnqueueCallBugRelaxations(ctx, cur, outcome.competitor,
                                       /*walk_priority_ancestors=*/true);
      queues.EnqueueCallBugRelaxations(ctx, cur, outcome.target);
    }
  }
  return std::nullopt;
}

// Mirrors `function.c:5516-5611` (`thread_prologue_and_epilogue_insns`) and
// `config/mips/mips.c:4614-4821, 4891-5063` (`save_restore_insns` /
// `mips_expand_prologue`): when `sched2` interleaves callee-saved prologue
// stores across a `> 32`-memory-op block (`sched.c:1740-1748`
// `pending_lists_length > 32`), constructs a soft preference hoisting the `$sp`
// allocation and untouched callee-saved prologue saves in canonical descending
// GP-then-FP frame-offset order back to block entry so `InvertBlockOrder`
// without caller-supplied preferences (e.g. `IsAchievable` and
// invisible-clobber realignment) can dissolve post-`sched2` flush shifts.
std::vector<int> BuildSched2PrologueTopPreferredOrder(absl::Span<const Insn> block,
                                                      const MachineModel& mm) {
  const int n = static_cast<int>(block.size());
  int sp_dec_idx = -1;
  for (int i = 0; i < n; ++i) {
    if (block[static_cast<size_t>(i)].kind == Insn::Kind::kCall ||
        block[static_cast<size_t>(i)].kind == Insn::Kind::kJump) {
      break;
    }
    const RtlExpr* set = SingleSetOf(block[static_cast<size_t>(i)].pn.pattern);
    if (set == nullptr || !set->SetDest().IsHardReg() ||
        set->SetDest().RegNo() != kMipsStackPointerRegno) {
      continue;
    }
    const RtlExpr& src = set->SetSrc();
    if (src.children.size() == 2 && src.children[0].IsHardReg() &&
        src.children[0].RegNo() == kMipsStackPointerRegno && src.children[1].IsConstInt() &&
        ((src.op == RtlOp::kPlus && src.children[1].int_val < 0) ||
         (src.op == RtlOp::kMinus && src.children[1].int_val > 0))) {
      sp_dec_idx = i;
      break;
    }
  }
  if (sp_dec_idx < 0) {
    return {};
  }
  auto extract_sp_const_off = [](const RtlExpr& e, int64_t* out_off) -> bool {
    if (e.op != RtlOp::kMem || e.flags.volatil || e.children.size() != 1) {
      return false;
    }
    const RtlExpr& addr = e.children[0];
    if (addr.IsHardReg() && addr.RegNo() == kMipsStackPointerRegno) {
      *out_off = 0;
      return true;
    }
    if (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].IsHardReg() &&
        addr.children[0].RegNo() == kMipsStackPointerRegno && addr.children[1].IsConstInt() &&
        addr.children[1].int_val >= 0) {
      *out_off = addr.children[1].int_val;
      return true;
    }
    return false;
  };
  auto is_callee_saved_reg = [](int r) {
    return (r >= 16 && r <= 23) || r == 30 || r == 31 || (r >= 52 && r <= 63);
  };
  struct PrologueSave {
    bool is_fpr = false;
    int64_t eff_off = 0;
    int idx = -1;
  };
  std::vector<PrologueSave> prologue_saves;
  std::vector<bool> saved_reg(static_cast<size_t>(kMipsFirstPseudoRegister), false);
  std::vector<bool> written_reg(static_cast<size_t>(kMipsFirstPseudoRegister), false);
  std::vector<bool> is_prologue(static_cast<size_t>(n), false);
  is_prologue[static_cast<size_t>(sp_dec_idx)] = true;
  for (int i = 0; i < n; ++i) {
    if (i == sp_dec_idx) {
      continue;
    }
    const Insn& insn = block[static_cast<size_t>(i)];
    if (insn.kind == Insn::Kind::kCall || insn.kind == Insn::Kind::kJump) {
      break;
    }
    const RtlExpr* set = SingleSetOf(insn.pn.pattern);
    int64_t mem_off = 0;
    if (i > sp_dec_idx && set != nullptr && extract_sp_const_off(set->SetDest(), &mem_off) &&
        set->SetSrc().IsHardReg() && !set->SetSrc().IsArgPointerReg()) {
      const int sr = set->SetSrc().RegNo();
      const int nregs = std::max(1, mm.HardRegNRegs(sr, set->SetSrc().mode));
      bool all_callee_saved_and_unwritten = true;
      for (int w = 0; w < nregs && sr + w < kMipsFirstPseudoRegister; ++w) {
        if (!is_callee_saved_reg(sr + w) || written_reg[static_cast<size_t>(sr + w)] ||
            saved_reg[static_cast<size_t>(sr + w)]) {
          all_callee_saved_and_unwritten = false;
          break;
        }
      }
      if (all_callee_saved_and_unwritten) {
        is_prologue[static_cast<size_t>(i)] = true;
        for (int w = 0; w < nregs && sr + w < kMipsFirstPseudoRegister; ++w) {
          saved_reg[static_cast<size_t>(sr + w)] = true;
        }
        prologue_saves.push_back(PrologueSave{.is_fpr = (sr >= 32), .eff_off = mem_off, .idx = i});
        continue;
      }
    }
    auto mark_def = [&](const RtlExpr& d) {
      const RtlExpr* inner = &d;
      while (inner->op == RtlOp::kSubreg || inner->op == RtlOp::kStrictLowPart ||
             inner->op == RtlOp::kZeroExtract || inner->op == RtlOp::kSignExtract) {
        if (inner->children.empty()) {
          return;
        }
        inner = &inner->children[0];
      }
      if (inner->IsHardReg() && !inner->IsArgPointerReg()) {
        const int r = inner->RegNo();
        const int nregs = std::max(1, mm.HardRegNRegs(r, inner->mode));
        for (int w = 0; w < nregs && r + w < kMipsFirstPseudoRegister; ++w) {
          written_reg[static_cast<size_t>(r + w)] = true;
        }
      }
    };
    if (insn.pn.pattern.IsSet()) {
      mark_def(insn.pn.pattern.SetDest());
    } else if (insn.pn.pattern.op == RtlOp::kClobber && !insn.pn.pattern.children.empty()) {
      mark_def(insn.pn.pattern.children[0]);
    } else if (insn.pn.pattern.IsParallel()) {
      for (const RtlExpr& ch : insn.pn.pattern.children) {
        if (ch.IsSet()) {
          mark_def(ch.SetDest());
        } else if (ch.op == RtlOp::kClobber && !ch.children.empty()) {
          mark_def(ch.children[0]);
        }
      }
    }
  }
  if (prologue_saves.empty()) {
    return {};
  }
  // `config/mips/mips.c:4614-4821` (`save_restore_insns`): GP saves descending
  // by frame offset followed by FP saves descending by frame offset.
  std::stable_sort(prologue_saves.begin(), prologue_saves.end(),
                   [](const PrologueSave& a, const PrologueSave& b) {
                     if (a.is_fpr != b.is_fpr) {
                       return !a.is_fpr && b.is_fpr;
                     }
                     return a.eff_off > b.eff_off;
                   });
  std::vector<int> pref;
  pref.reserve(static_cast<size_t>(n));
  pref.push_back(sp_dec_idx);
  for (const PrologueSave& ps : prologue_saves) {
    pref.push_back(ps.idx);
  }
  for (int i = 0; i < n; ++i) {
    if (!is_prologue[static_cast<size_t>(i)]) {
      pref.push_back(i);
    }
  }
  if (static_cast<int>(pref.size()) != n) {
    return {};
  }
  bool differs = false;
  for (int i = 0; i < n; ++i) {
    if (pref[static_cast<size_t>(i)] != i) {
      differs = true;
      break;
    }
  }
  return differs ? pref : std::vector<int>{};
}

std::optional<std::vector<int>> InvertBlockOrderImpl(
    absl::Span<const Insn> scheduled_block, const RegFacts& facts, const MachineModel& mm,
    Phase phase, const absl::btree_set<int>& live_at_end, absl::Span<const int> preferred_order,
    absl::Span<const AdjacentPair> preferred_adjacent, bool allow_prologue_pref_fallback,
    bool allow_unseeded_fallback = true);

}  // namespace

std::optional<std::vector<int>> InvertBlockOrder(
    absl::Span<const Insn> scheduled_block, const RegFacts& facts, const MachineModel& mm,
    Phase phase, const absl::btree_set<int>& live_at_end, absl::Span<const int> preferred_order,
    absl::Span<const AdjacentPair> preferred_adjacent) {
  return InvertBlockOrderImpl(scheduled_block, facts, mm, phase, live_at_end, preferred_order,
                              preferred_adjacent, /*allow_prologue_pref_fallback=*/false);
}

namespace {

std::optional<std::vector<int>> InvertBlockOrderImpl(
    absl::Span<const Insn> scheduled_block, const RegFacts& facts, const MachineModel& mm,
    Phase phase, const absl::btree_set<int>& live_at_end, absl::Span<const int> preferred_order,
    absl::Span<const AdjacentPair> preferred_adjacent, bool allow_prologue_pref_fallback,
    bool allow_unseeded_fallback) {
  const int n = static_cast<int>(scheduled_block.size());
  if (n == 0) {
    return std::vector<int>{};
  }
  if (n == 1) {
    return std::vector<int>{0};
  }

  const DepGraph target_graph = Analyze(scheduled_block, facts, mm, phase);
  const bool has_valid_pref = IsValidPermutation(preferred_order, n);
  std::vector<PrecomputedUnitInfo> unit_info(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    const auto& pn = scheduled_block[static_cast<size_t>(i)].pn;
    unit_info[static_cast<size_t>(i)].recognized = mm.IsRecognized(pn);
    if (unit_info[static_cast<size_t>(i)].recognized) {
      unit_info[static_cast<size_t>(i)].unit_use =
          mm.UnitOf(mm.TypeOf(pn, phase), mm.AttrModeOf(pn));
    }
  }

  // Phase 1: Preference-respecting fast check.
  std::optional<std::vector<int>> fallback_verified_pref;
  if (auto fast = TryFastCheckPreferenceOrder(
          scheduled_block, target_graph, unit_info, facts, mm, phase, live_at_end, preferred_order,
          preferred_adjacent, has_valid_pref, &fallback_verified_pref);
      fast.has_value()) {
    return fast;
  }

  // Phase 2: Forced reverse replay tracking `last_cmp[u][v]` across `qsort`, `swap_sort`,
  // and no-sort steps (`sched.c:2373-2378, 2425-2447, 2616-2704`).
  const ForcedReplayResult replay =
      RunForcedReplay(scheduled_block, target_graph, facts, mm, phase, live_at_end);

  InvertBlockOrderContext ctx{
      .scheduled_block = scheduled_block,
      .target_graph = target_graph,
      .unit_info = unit_info,
      .facts = facts,
      .mm = mm,
      .phase = phase,
      .live_at_end = live_at_end,
      .preferred_adjacent = preferred_adjacent,
      .n = n,
      .has_valid_pref = has_valid_pref,
      .last_tail = replay.last_tail,
      .hard_next = std::vector<int>(static_cast<size_t>(n), -1),
      .hard_prev = std::vector<int>(static_cast<size_t>(n), -1),
      .pref_rank = std::vector<int>(static_cast<size_t>(n)),
      .identity_rank = std::vector<int>(static_cast<size_t>(n)),
  };
  for (int cons = 0; cons < n; ++cons) {
    for (const Link& l : target_graph.log_links[static_cast<size_t>(cons)]) {
      ctx.dag_edges.insert({l.target, cons});
    }
  }
  for (int i = 0; i < n; ++i) {
    ctx.identity_rank[static_cast<size_t>(i)] = i;
  }
  if (has_valid_pref) {
    for (int pos = 0; pos < n; ++pos) {
      ctx.pref_rank[static_cast<size_t>(preferred_order[static_cast<size_t>(pos)])] = pos;
    }
  } else {
    ctx.pref_rank = ctx.identity_rank;
  }
  auto is_dead_user_pseudo_use = [&](int idx) -> bool {
    if (phase != Phase::kSched1 || idx < 0 || idx >= n) return false;
    const Insn& insn = scheduled_block[static_cast<size_t>(idx)];
    if (insn.kind != Insn::Kind::kInsn || insn.pn.pattern.op != RtlOp::kUse ||
        insn.pn.pattern.children.size() != 1 || !insn.pn.pattern.children[0].IsPseudoReg()) {
      return false;
    }
    const int p = insn.pn.pattern.children[0].RegNo();
    return p >= kMipsFirstUserPseudoRegister &&
           std::any_of(insn.pn.reg_notes.begin(), insn.pn.reg_notes.end(),
                       [p](const RtlRegNote& note) {
                         return note.kind == RtlMachineMode::kRegDead && note.datum.IsPseudoReg() &&
                                note.datum.RegNo() == p;
                       });
  };
  int effective_last_tail = replay.last_tail;
  while (effective_last_tail >= 0 && effective_last_tail + 1 < n &&
         is_dead_user_pseudo_use(effective_last_tail) && has_valid_pref &&
         ctx.pref_rank[static_cast<size_t>(effective_last_tail)] < effective_last_tail) {
    ++effective_last_tail;
  }
  ctx.last_tail = effective_last_tail;
  if (effective_last_tail >= 0) {
    for (int u = 0; u < effective_last_tail; ++u) {
      ctx.dag_edges.insert({u, effective_last_tail});
    }
    for (int k = effective_last_tail; k + 1 < n; ++k) {
      ctx.dag_edges.insert({k, k + 1});
    }
  }
  if (phase == Phase::kSched2) {
    AddSched2NoopEndPinEdges(scheduled_block, &ctx.dag_edges);
  }
  for (int i = 1; i < n; ++i) {
    if (target_graph.sched_group_p[static_cast<size_t>(i)]) {
      if (is_dead_user_pseudo_use(i - 1) && has_valid_pref &&
          ctx.pref_rank[static_cast<size_t>(i - 1)] + 1 != ctx.pref_rank[static_cast<size_t>(i)]) {
        continue;
      }
      ctx.hard_next[static_cast<size_t>(i - 1)] = i;
      ctx.hard_prev[static_cast<size_t>(i)] = i - 1;
    }
  }

  // Precompute memory-order indices and semantic (no-cap) memory edges for
  // `pending_lists_length > 32` (`sched.c:1740`) DAG-shift detection/relaxation.
  // Track `total_pending_mem_ops` (not just `mem_insns.size()`) because a
  // single `kSched2` instruction with `REG_DEAD (mem ...)` (`sched.c:2095-2102`)
  // or multi-`MEM` pattern contributes multiple entries to `pending_lists_length`.
  for (int i = 0; i < n; ++i) {
    const int ops = CountPendingListMemOpsForInsn(scheduled_block[static_cast<size_t>(i)], phase);
    if (ops > 0) {
      ctx.mem_insns.push_back(i);
      ctx.total_pending_mem_ops += ops;
    }
  }
  ctx.check_pending_flush_artifacts = ctx.total_pending_mem_ops > 32;
  if (ctx.check_pending_flush_artifacts) {
    for (int cons = 0; cons < n; ++cons) {
      for (const Link& l : target_graph.log_links[static_cast<size_t>(cons)]) {
        ctx.target_log_edges.insert({l.target, cons});
      }
    }
    ctx.no_cap_graph = AnalyzeWithoutPendingListFlushCap(scheduled_block, facts, mm, phase);
    for (int cons = 0; cons < n; ++cons) {
      for (const Link& l : ctx.no_cap_graph->log_links[static_cast<size_t>(cons)]) {
        ctx.semantic_no_flush_cap_edges.insert({l.target, cons});
      }
    }
  }

  // Combine `E_dag` with acyclic Phase-2 LUID constraints (`c -> target`).
  absl::btree_set<std::pair<int, int>> replay_extra;
  const absl::btree_set<std::pair<int, int>> constrained_edges =
      BuildForcedReplayEdgeSet(n, ctx.dag_edges, replay.constraints, ctx.hard_next, ctx.hard_prev,
                               ctx.pref_rank, &replay_extra);

  // Phase 3: Preference-biased supernode Kahn + call/pending-flush relaxation.
  PendingFlushRelaxState relax;
  if (auto verified = TryPendingFlushDissolutionFallback(ctx, constrained_edges,
                                                         &fallback_verified_pref, &relax);
      verified.has_value()) {
    return verified;
  }

  VerifyOutcome phase3_outcome;
  std::vector<int> phase3_cand;
  bool only_refine_pref_relaxed = false;
  if (auto verified = TrySupernodeKahnAndVerify(ctx, constrained_edges, /*use_soft_adj=*/true,
                                                ctx.pref_rank, &phase3_outcome, &phase3_cand);
      verified.has_value()) {
    if (relax.pref_relaxed_all_edges.empty() &&
        SatisfiesAdjacentPairs(*verified, preferred_adjacent)) {
      return verified;
    }
    // `preferred_order` explicitly requested inverting one or more pure
    // `sched.c:1704` / `sched.c:1740` (`pending_lists_length > 32`) artifact
    // edges, or `constrained_edges` prevented merging a `preferred_adjacent`
    // pair (`reload1.c:emit_reload_insns`). Keep the verified preimage as a
    // guaranteed fallback and allow bounded Phase-4 refinement first.
    if (!fallback_verified_pref.has_value() ||
        SatisfiesAdjacentPairs(*verified, preferred_adjacent)) {
      fallback_verified_pref = std::move(verified);
    }
    if (!relax.pref_relaxed_all_edges.empty()) {
      only_refine_pref_relaxed = true;
    }
  }

  // Phase 4: Bounded deterministic conflict-driven refinement BFS.
  if (auto refined =
          RunConflictDrivenRefinementBfs(ctx, relax, replay_extra, phase3_outcome, phase3_cand,
                                         only_refine_pref_relaxed, &fallback_verified_pref);
      refined.has_value()) {
    return refined;
  }
  if (fallback_verified_pref.has_value()) {
    return fallback_verified_pref;
  }
  // `preferred_order` and `preferred_adjacent` are soft biases; never let a
  // conflicting soft preference exhaust `kMaxConflictRefinements` and mask a
  // valid right-inverse (`sched.c:3144-3939`).
  if (has_valid_pref && allow_unseeded_fallback) {
    return InvertBlockOrderImpl(scheduled_block, facts, mm, phase, live_at_end,
                                /*preferred_order=*/{}, preferred_adjacent,
                                /*allow_prologue_pref_fallback=*/false,
                                /*allow_unseeded_fallback=*/false);
  }
  if (!preferred_adjacent.empty()) {
    return InvertBlockOrderImpl(scheduled_block, facts, mm, phase, live_at_end,
                                /*preferred_order=*/{}, /*preferred_adjacent=*/{},
                                /*allow_prologue_pref_fallback=*/false);
  }
  if (allow_prologue_pref_fallback && phase == Phase::kSched2 && ctx.total_pending_mem_ops > 32) {
    const std::vector<int> prologue_pref =
        BuildSched2PrologueTopPreferredOrder(scheduled_block, mm);
    if (!prologue_pref.empty()) {
      return InvertBlockOrderImpl(scheduled_block, facts, mm, phase, live_at_end, prologue_pref,
                                  /*preferred_adjacent=*/{},
                                  /*allow_prologue_pref_fallback=*/false);
    }
  }
  return std::nullopt;
}

}  // namespace

namespace detail {

std::vector<int> ScheduleClosestSched1Order(absl::Span<const Insn> insns, const RegFacts& facts,
                                            const MachineModel& mm,
                                            const absl::btree_set<int>& live_at_end) {
  const int n = static_cast<int>(insns.size());
  if (n <= 1) {
    return n == 1 ? std::vector<int>{0} : std::vector<int>{};
  }
  const DepGraph target_graph = Analyze(insns, facts, mm, Phase::kSched1);
  const ForcedReplayResult replay =
      RunForcedReplay(insns, target_graph, facts, mm, Phase::kSched1, live_at_end,
                      /*continue_on_conflict=*/true);

  absl::btree_set<std::pair<int, int>> dag_edges;
  for (int cons = 0; cons < n; ++cons) {
    for (const Link& l : target_graph.log_links[static_cast<size_t>(cons)]) {
      dag_edges.insert({l.target, cons});
    }
  }
  if (replay.last_tail >= 0) {
    for (int u = 0; u < replay.last_tail; ++u) {
      dag_edges.insert({u, replay.last_tail});
    }
    for (int k = replay.last_tail; k + 1 < n; ++k) {
      dag_edges.insert({k, k + 1});
    }
  }
  std::vector<int> hard_next(static_cast<size_t>(n), -1);
  std::vector<int> hard_prev(static_cast<size_t>(n), -1);
  for (int i = 1; i < n; ++i) {
    if (target_graph.sched_group_p[static_cast<size_t>(i)]) {
      hard_next[static_cast<size_t>(i - 1)] = i;
      hard_prev[static_cast<size_t>(i)] = i - 1;
    }
  }
  std::vector<int> identity_rank(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    identity_rank[static_cast<size_t>(i)] = i;
  }

  const absl::btree_set<std::pair<int, int>> constrained_edges = BuildForcedReplayEdgeSet(
      n, dag_edges, replay.constraints, hard_next, hard_prev, identity_rank);
  const std::optional<std::vector<int>> best_pre =
      SolveSupernodeKahn(n, constrained_edges, hard_next, hard_prev, identity_rank);
  if (!best_pre.has_value()) {
    return Schedule(insns, target_graph, facts, mm, Phase::kSched1, live_at_end).order;
  }
  std::vector<Insn> permuted;
  permuted.reserve(static_cast<size_t>(n));
  for (int pos = 0; pos < n; ++pos) {
    Insn copy = insns[static_cast<size_t>((*best_pre)[static_cast<size_t>(pos)])];
    copy.luid = pos;
    permuted.push_back(std::move(copy));
  }
  const DepGraph g_pre = Analyze(permuted, facts, mm, Phase::kSched1);
  const ScheduleResult res = Schedule(permuted, g_pre, facts, mm, Phase::kSched1, live_at_end);
  std::vector<int> mapped;
  mapped.reserve(static_cast<size_t>(n));
  for (int idx : res.order) {
    mapped.push_back((*best_pre)[static_cast<size_t>(idx)]);
  }
  return mapped;
}

namespace {

int CountOrderDistanceFromIdentity(absl::Span<const int> order) {
  const int n = static_cast<int>(order.size());
  int inversions = 0;
  int pos_diffs = 0;
  for (int i = 0; i < n; ++i) {
    if (order[static_cast<size_t>(i)] != i) {
      ++pos_diffs;
    }
    for (int j = i + 1; j < n; ++j) {
      if (order[static_cast<size_t>(i)] > order[static_cast<size_t>(j)]) {
        ++inversions;
      }
    }
  }
  return inversions * 4 + pos_diffs;
}

std::optional<std::pair<std::vector<int>, ScheduleResult>> EvaluateSched1SeedEdges(
    absl::Span<const Insn> insns, const RegFacts& facts, const MachineModel& mm,
    const absl::btree_set<int>& live_at_end, const absl::btree_set<std::pair<int, int>>& edges,
    const std::vector<int>& hard_next, const std::vector<int>& hard_prev,
    const std::vector<int>& rank_vec, std::vector<int>* seed_input_out = nullptr) {
  const int n = static_cast<int>(insns.size());
  const std::optional<std::vector<int>> seed_input =
      SolveSupernodeKahn(n, edges, hard_next, hard_prev, rank_vec);
  if (!seed_input.has_value()) {
    return std::nullopt;
  }
  std::vector<Insn> permuted;
  permuted.reserve(static_cast<size_t>(n));
  for (int pos = 0; pos < n; ++pos) {
    Insn copy = insns[static_cast<size_t>((*seed_input)[static_cast<size_t>(pos)])];
    copy.luid = pos;
    permuted.push_back(std::move(copy));
  }
  const DepGraph g_pre = Analyze(permuted, facts, mm, Phase::kSched1);
  ScheduleResult res = Schedule(permuted, g_pre, facts, mm, Phase::kSched1, live_at_end);
  if (static_cast<int>(res.order.size()) != n) {
    return std::nullopt;
  }
  std::vector<int> mapped(static_cast<size_t>(n));
  for (int pos = 0; pos < n; ++pos) {
    mapped[static_cast<size_t>(pos)] =
        (*seed_input)[static_cast<size_t>(res.order[static_cast<size_t>(pos)])];
  }
  if (seed_input_out != nullptr) {
    *seed_input_out = *seed_input;
  }
  return std::make_pair(std::move(mapped), std::move(res));
}

std::vector<std::pair<int, int>> ExtractSched1PriorityTies(const ScheduleResult& res,
                                                           absl::Span<const int> input_to_orig,
                                                           int branch_limit) {
  const int m = static_cast<int>(input_to_orig.size());
  int first_bwd_div = static_cast<int>(res.trace.size());
  for (int step_idx = 0; step_idx < static_cast<int>(res.trace.size()); ++step_idx) {
    const int chosen_orig =
        input_to_orig[static_cast<size_t>(res.trace[static_cast<size_t>(step_idx)].chosen)];
    if (chosen_orig != m - 1 - step_idx) {
      first_bwd_div = step_idx;
      break;
    }
  }
  int first_fwd_div = 0;
  for (int pos = 0; pos < m && pos < static_cast<int>(res.order.size()); ++pos) {
    if (input_to_orig[static_cast<size_t>(res.order[static_cast<size_t>(pos)])] != pos) {
      first_fwd_div = pos;
      break;
    }
  }
  const int fwd_div_step = std::max(0, m - 1 - first_fwd_div);

  struct TieCand {
    int matches_block_dir = 1;  // 0 when `other_orig < chosen_orig` (preferred)
    int min_dist = 0;
    int step_idx = 0;
    int chosen_orig = -1;
    int other_orig = -1;
    bool operator<(const TieCand& rhs) const {
      return std::tie(matches_block_dir, min_dist, step_idx, chosen_orig, other_orig) <
             std::tie(rhs.matches_block_dir, rhs.min_dist, rhs.step_idx, rhs.chosen_orig,
                      rhs.other_orig);
    }
  };
  std::vector<TieCand> ties;
  absl::btree_set<std::pair<int, int>> seen_pairs;
  for (int step_idx = 0; step_idx < static_cast<int>(res.trace.size()); ++step_idx) {
    const StepTrace& st = res.trace[static_cast<size_t>(step_idx)];
    if (st.ready_before_select.size() < 2 ||
        st.ready_before_select.size() != st.priorities.size()) {
      continue;
    }
    int chosen_pri = 0;
    bool found_chosen = false;
    for (size_t k = 0; k < st.ready_before_select.size(); ++k) {
      if (st.ready_before_select[k] == st.chosen) {
        chosen_pri = st.priorities[k];
        found_chosen = true;
        break;
      }
    }
    if (!found_chosen) {
      continue;
    }
    const int chosen_orig = input_to_orig[static_cast<size_t>(st.chosen)];
    for (size_t k = 0; k < st.ready_before_select.size(); ++k) {
      const int other = st.ready_before_select[k];
      if (other == st.chosen || st.priorities[k] != chosen_pri) {
        continue;
      }
      const int other_orig = input_to_orig[static_cast<size_t>(other)];
      if (!seen_pairs.insert({chosen_orig, other_orig}).second) {
        continue;
      }
      ties.push_back(TieCand{
          .matches_block_dir = (other_orig < chosen_orig) ? 0 : 1,
          .min_dist =
              std::min(std::abs(step_idx - first_bwd_div), std::abs(step_idx - fwd_div_step)),
          .step_idx = step_idx,
          .chosen_orig = chosen_orig,
          .other_orig = other_orig,
      });
    }
  }
  std::sort(ties.begin(), ties.end());
  std::vector<std::pair<int, int>> result;
  for (const TieCand& tc : ties) {
    if (static_cast<int>(result.size()) >= branch_limit) {
      break;
    }
    result.emplace_back(tc.chosen_orig, tc.other_orig);
  }
  return result;
}

void CollectCanonicalSched1SeedRanks(const DepGraph& g_s1, int m,
                                     std::vector<std::vector<int>>* out_ranks) {
  std::vector<bool> has_consumer(static_cast<size_t>(m), false);
  std::vector<bool> has_true_consumer(static_cast<size_t>(m), false);
  std::vector<int> true_indeg(static_cast<size_t>(m), 0);
  for (int u = 0; u < m; ++u) {
    for (const Link& l : g_s1.log_links[static_cast<size_t>(u)]) {
      if (l.target < 0 || l.target >= m || l.target == u) {
        continue;
      }
      has_consumer[static_cast<size_t>(l.target)] = true;
      if (l.kind == DepKind::kTrue) {
        has_true_consumer[static_cast<size_t>(l.target)] = true;
        ++true_indeg[static_cast<size_t>(u)];
      }
    }
  }
  auto build_dfs = [&](bool reverse_roots, bool consumer_clustered) {
    std::vector<int> finish_rank(static_cast<size_t>(m), m);
    std::vector<bool> visited(static_cast<size_t>(m), false);
    int next_rank = 0;
    auto dfs = [&](auto& self, int u) -> void {
      if (visited[static_cast<size_t>(u)]) return;
      visited[static_cast<size_t>(u)] = true;
      std::vector<int> true_preds, other_preds;
      for (const Link& l : g_s1.log_links[static_cast<size_t>(u)]) {
        if (l.target < 0 || l.target >= m || l.target == u) continue;
        if (l.kind == DepKind::kTrue) {
          true_preds.push_back(l.target);
        } else {
          other_preds.push_back(l.target);
        }
      }
      std::sort(true_preds.begin(), true_preds.end());
      std::sort(other_preds.begin(), other_preds.end());
      for (int p : true_preds) self(self, p);
      for (int p : other_preds) self(self, p);
      finish_rank[static_cast<size_t>(u)] = next_rank++;
    };
    if (consumer_clustered) {
      for (int u = 0; u < m; ++u) {
        if (true_indeg[static_cast<size_t>(u)] > 0 || !has_true_consumer[static_cast<size_t>(u)]) {
          dfs(dfs, u);
        }
      }
      for (int u = 0; u < m; ++u) dfs(dfs, u);
    } else if (reverse_roots) {
      for (int u = m - 1; u >= 0; --u) {
        if (!has_consumer[static_cast<size_t>(u)]) dfs(dfs, u);
      }
      for (int u = m - 1; u >= 0; --u) dfs(dfs, u);
    } else {
      for (int u = 0; u < m; ++u) {
        if (!has_consumer[static_cast<size_t>(u)]) dfs(dfs, u);
      }
      for (int u = 0; u < m; ++u) dfs(dfs, u);
    }
    return finish_rank;
  };
  out_ranks->push_back(build_dfs(/*reverse_roots=*/false, /*consumer_clustered=*/true));
  out_ranks->push_back(build_dfs(/*reverse_roots=*/false, /*consumer_clustered=*/false));
  out_ranks->push_back(build_dfs(/*reverse_roots=*/true, /*consumer_clustered=*/false));

  std::vector<int> asap(static_cast<size_t>(m), 0);
  for (int u = 0; u < m; ++u) {
    for (const Link& l : g_s1.log_links[static_cast<size_t>(u)]) {
      if (l.target >= 0 && l.target < u) {
        asap[static_cast<size_t>(u)] =
            std::max(asap[static_cast<size_t>(u)], asap[static_cast<size_t>(l.target)] + 1);
      }
    }
  }
  std::vector<int> ord(static_cast<size_t>(m));
  for (int i = 0; i < m; ++i) ord[static_cast<size_t>(i)] = i;
  std::sort(ord.begin(), ord.end(), [&](int a, int b) {
    return (asap[static_cast<size_t>(a)] != asap[static_cast<size_t>(b)])
               ? (asap[static_cast<size_t>(a)] < asap[static_cast<size_t>(b)])
               : (a < b);
  });
  std::vector<int> asap_rank(static_cast<size_t>(m));
  for (int pos = 0; pos < m; ++pos) {
    asap_rank[static_cast<size_t>(ord[static_cast<size_t>(pos)])] = pos;
  }
  out_ranks->push_back(std::move(asap_rank));

  std::vector<int> dist_to_sink(static_cast<size_t>(m), 0);
  for (int u = m - 1; u >= 0; --u) {
    for (const Link& l : g_s1.log_links[static_cast<size_t>(u)]) {
      if (l.target >= 0 && l.target < u) {
        dist_to_sink[static_cast<size_t>(l.target)] = std::max(
            dist_to_sink[static_cast<size_t>(l.target)], dist_to_sink[static_cast<size_t>(u)] + 1);
      }
    }
  }
  for (int i = 0; i < m; ++i) ord[static_cast<size_t>(i)] = i;
  std::sort(ord.begin(), ord.end(), [&](int a, int b) {
    return (dist_to_sink[static_cast<size_t>(a)] != dist_to_sink[static_cast<size_t>(b)])
               ? (dist_to_sink[static_cast<size_t>(a)] > dist_to_sink[static_cast<size_t>(b)])
               : (a < b);
  });
  std::vector<int> crit_rank(static_cast<size_t>(m));
  for (int pos = 0; pos < m; ++pos) {
    crit_rank[static_cast<size_t>(ord[static_cast<size_t>(pos)])] = pos;
  }
  out_ranks->push_back(std::move(crit_rank));
}

// Mirrors `sched.c:1425-1498, 2468-2549, 2578-2608`: in post-reload `sched2`
// (`reload_completed == 1`), `adjust_priority` is disabled and `priority()`
// accumulates top-down critical-path height, which can sink a high-height
// consumer `c_p` of a multi-cycle producer `p` (such as `mult`/`div` or memory
// load) below independent lower-height instructions. In bottom-up `sched1`
// (`reload_completed == 0`), `LAUNCH_PRIORITY` (`0x7f000001`) schedules those
// single-def live-out instructions before `c_p` reaches `p`, pulling `p`
// downward unless `c_p`'s closure is hoisted back toward `p + link_cost - 1`.
void CollectSunkConsumerHoistGuidance(absl::Span<const Insn> insns, const DepGraph& dg,
                                      const MachineModel& mm, const ScheduleResult& sr,
                                      int max_hoists,
                                      absl::btree_set<std::vector<int>>* seen_orders,
                                      std::vector<std::vector<int>>* out_hoists) {
  const int m = static_cast<int>(insns.size());
  if (m <= 2 || static_cast<int>(sr.order.size()) != m) return;
  std::vector<int> sched_pos(static_cast<size_t>(m), -1);
  for (int pos = 0; pos < m; ++pos) {
    if (sr.order[static_cast<size_t>(pos)] >= 0 && sr.order[static_cast<size_t>(pos)] < m) {
      sched_pos[static_cast<size_t>(sr.order[static_cast<size_t>(pos)])] = pos;
    }
  }
  std::vector<int> prod_ready(static_cast<size_t>(m), 1);
  for (int i = 0; i < m; ++i) {
    prod_ready[static_cast<size_t>(i)] =
        std::max(1, mm.UnitOf(mm.TypeOf(insns[static_cast<size_t>(i)].pn, Phase::kSched1),
                              mm.AttrModeOf(insns[static_cast<size_t>(i)].pn))
                        .ready);
  }
  std::vector<int> min_true_cons(static_cast<size_t>(m), -1);
  std::vector<int> min_true_cost(static_cast<size_t>(m), 1);
  std::vector<int> min_any_cons(static_cast<size_t>(m), -1);
  std::vector<int> min_any_cost(static_cast<size_t>(m), 1);
  for (int c = 0; c < m; ++c) {
    const bool is_ctrl = (insns[static_cast<size_t>(c)].kind == Insn::Kind::kJump ||
                          insns[static_cast<size_t>(c)].kind == Insn::Kind::kCall);
    for (const Link& lk : dg.log_links[static_cast<size_t>(c)]) {
      if (lk.target < 0 || lk.target >= c) continue;
      const int lk_cost =
          (lk.kind == DepKind::kTrue) ? prod_ready[static_cast<size_t>(lk.target)] : 1;
      if (!is_ctrl && min_any_cons[static_cast<size_t>(lk.target)] < 0) {
        min_any_cons[static_cast<size_t>(lk.target)] = c;
        min_any_cost[static_cast<size_t>(lk.target)] = lk_cost;
      }
      if (!is_ctrl && lk.kind == DepKind::kTrue &&
          min_true_cons[static_cast<size_t>(lk.target)] < 0) {
        min_true_cons[static_cast<size_t>(lk.target)] = c;
        min_true_cost[static_cast<size_t>(lk.target)] = lk_cost;
      }
    }
  }
  int emitted = 0;
  auto emit = [&](int consumer, int target_pos) {
    if (emitted >= max_hoists || target_pos < 0 || target_pos >= consumer || consumer >= m) return;
    if (insns[static_cast<size_t>(consumer)].kind == Insn::Kind::kJump ||
        insns[static_cast<size_t>(consumer)].kind == Insn::Kind::kCall) {
      return;
    }
    std::vector<bool> in_closure(static_cast<size_t>(m), false);
    in_closure[static_cast<size_t>(consumer)] = true;
    for (int u = consumer; u > target_pos; --u) {
      if (!in_closure[static_cast<size_t>(u)]) continue;
      for (const Link& lk : dg.log_links[static_cast<size_t>(u)]) {
        if (lk.target >= target_pos && lk.target < u) {
          in_closure[static_cast<size_t>(lk.target)] = true;
        }
      }
    }
    if (in_closure[static_cast<size_t>(target_pos)]) return;
    std::vector<int> hoist_in;
    hoist_in.reserve(static_cast<size_t>(m));
    for (int u = 0; u < target_pos; ++u) hoist_in.push_back(u);
    for (int u = target_pos; u <= consumer; ++u) {
      if (in_closure[static_cast<size_t>(u)]) hoist_in.push_back(u);
    }
    for (int u = target_pos; u <= consumer; ++u) {
      if (!in_closure[static_cast<size_t>(u)]) hoist_in.push_back(u);
    }
    for (int u = consumer + 1; u < m; ++u) hoist_in.push_back(u);
    // Emit the hoisted consumer-closure order directly (matching pre-`sched2`
    // consumer placement rather than re-sinking it through `Schedule(..., kSched1)`).
    if (seen_orders->insert(hoist_in).second) {
      out_hoists->push_back(std::move(hoist_in));
      ++emitted;
    }
  };
  struct CandidateProducer {
    int p = -1;
    int sp = -1;
    int c_p = -1;
    int link_cost = 1;
    int g_min = -1;
    int min_c_g = -1;
  };
  std::vector<CandidateProducer> cands;
  for (int p = 0; p < m; ++p) {
    const int sp = sched_pos[static_cast<size_t>(p)];
    if (sp < 0) continue;
    const bool has_true = min_true_cons[static_cast<size_t>(p)] >= 0;
    const int c_p =
        has_true ? min_true_cons[static_cast<size_t>(p)] : min_any_cons[static_cast<size_t>(p)];
    const int link_cost =
        has_true ? min_true_cost[static_cast<size_t>(p)] : min_any_cost[static_cast<size_t>(p)];
    if (c_p < 0) continue;
    int g_min = -1;
    int min_c_g = -1;
    for (int g = p + 1; g < m; ++g) {
      if (sched_pos[static_cast<size_t>(g)] >= 0 && sched_pos[static_cast<size_t>(g)] < sp) {
        if (g_min < 0) g_min = g;
        const int c_g = min_true_cons[static_cast<size_t>(g)] >= 0
                            ? min_true_cons[static_cast<size_t>(g)]
                            : min_any_cons[static_cast<size_t>(g)];
        if (c_g >= 0 && (min_c_g < 0 || c_g < min_c_g)) min_c_g = c_g;
      }
    }
    if (g_min < 0) continue;
    cands.push_back(CandidateProducer{
        .p = p,
        .sp = sp,
        .c_p = c_p,
        .link_cost = link_cost,
        .g_min = g_min,
        .min_c_g = min_c_g,
    });
  }
  std::stable_sort(cands.begin(), cands.end(),
                   [](const CandidateProducer& a, const CandidateProducer& b) {
                     const bool a_lat = (a.sp > a.p && a.link_cost > 1);
                     const bool b_lat = (b.sp > b.p && b.link_cost > 1);
                     if (a_lat != b_lat) return a_lat;
                     const int a_pull = std::max(0, a.sp - a.p);
                     const int b_pull = std::max(0, b.sp - b.p);
                     if (a_pull != b_pull) return a_pull > b_pull;
                     return a.p < b.p;
                   });
  for (const CandidateProducer& cand : cands) {
    if (emitted >= max_hoists) break;
    if (cand.sp > cand.p && cand.link_cost > 1) {
      const int min_pos = std::max(cand.p + 1, cand.g_min);
      for (int delta : {-1, 0, -2, 1}) {
        const int lat_pos = cand.p + cand.link_cost + delta;
        if (lat_pos >= min_pos && lat_pos < cand.c_p) {
          emit(cand.c_p, lat_pos);
        }
      }
    }
    if (cand.min_c_g >= 0 && cand.c_p > cand.min_c_g) {
      emit(cand.c_p, cand.min_c_g);
      if (cand.g_min > cand.p && cand.g_min < cand.min_c_g) emit(cand.c_p, cand.g_min);
    } else if (cand.c_p > cand.g_min) {
      emit(cand.c_p, cand.g_min);
    }
  }
}

std::vector<std::tuple<int, int, int, int>> CollectSched1OrderInversions(
    const ScheduleResult& res, absl::Span<const int> input_to_orig,
    absl::Span<const int> step_of_orig, int m, int max_per_dir) {
  std::vector<std::tuple<int, int, int, int>> invs;
  absl::btree_set<std::pair<int, int>> seen;
  const int n_steps = static_cast<int>(res.trace.size());
  // Earliest backward inversions (`su < sv` with `u < v`).
  int added_bwd = 0;
  for (int su = 0; su < n_steps && added_bwd < max_per_dir; ++su) {
    const int u = input_to_orig[static_cast<size_t>(res.trace[static_cast<size_t>(su)].chosen)];
    for (int v = m - 1; v > u; --v) {
      const int sv = step_of_orig[static_cast<size_t>(v)];
      if (sv > su && seen.insert({u, v}).second) {
        invs.emplace_back(su, sv, u, v);
        ++added_bwd;
        break;
      }
    }
  }
  // Earliest forward inversions (smallest `pos` where `mapped[pos]` beats an
  // earlier-in-block `u < mapped[pos]`).
  int added_fwd = 0;
  for (int pos = 0; pos < m && pos < static_cast<int>(res.order.size()) && added_fwd < max_per_dir;
       ++pos) {
    const int v = input_to_orig[static_cast<size_t>(res.order[static_cast<size_t>(pos)])];
    const int sv = step_of_orig[static_cast<size_t>(v)];
    for (int u = 0; u < v; ++u) {
      const int su = step_of_orig[static_cast<size_t>(u)];
      if (su >= 0 && sv > su && seen.insert({u, v}).second) {
        invs.emplace_back(su, sv, u, v);
        ++added_fwd;
        break;
      }
    }
  }
  return invs;
}

// Identifies the most recent earlier-scheduled instruction on the same
// functional unit that evicted `cur_v` from `ready_before_select` via
// `ActualHazard` (`sched.c:2629-2703`), or `-1` if `cur_v` was not hazard-stalled.
int FindHazardBlocker(int cur_v, int scur, const ScheduleResult& res,
                      absl::Span<const int> input_to_orig, absl::Span<const int> insn_units) {
  const int unit = insn_units[static_cast<size_t>(cur_v)];
  if (unit < 0 || scur <= 0 || scur > static_cast<int>(res.trace.size())) return -1;
  auto in_ready = [&](int t) {
    for (int r_in : res.trace[static_cast<size_t>(t)].ready_before_select) {
      if (input_to_orig[static_cast<size_t>(r_in)] == cur_v) return true;
    }
    return false;
  };
  const int lo = std::max(0, scur - 16);
  for (int t = scur - 1; t >= lo; --t) {
    if (t + 1 < scur && in_ready(t) && !in_ready(t + 1)) {
      const int s_lo = std::max(0, t - 12);
      for (int s = t; s >= s_lo; --s) {
        const int cand =
            input_to_orig[static_cast<size_t>(res.trace[static_cast<size_t>(s)].chosen)];
        if (cand != cur_v && insn_units[static_cast<size_t>(cand)] == unit) {
          return cand;
        }
      }
      break;
    }
  }
  return -1;
}

std::vector<absl::btree_set<std::pair<int, int>>> ExtractInversionPromotionSets(
    const ScheduleResult& res, absl::Span<const int> input_to_orig,
    const std::vector<std::vector<int>>& consumers_of, absl::Span<const int> insn_units, int m,
    absl::Span<const std::pair<int, int>> must_precede, bool include_u_demote) {
  std::vector<int> step_of_orig(static_cast<size_t>(m), -1);
  for (int s = 0; s < static_cast<int>(res.trace.size()); ++s) {
    const int orig = input_to_orig[static_cast<size_t>(res.trace[static_cast<size_t>(s)].chosen)];
    step_of_orig[static_cast<size_t>(orig)] = s;
  }
  std::vector<std::tuple<int, int, int, int>> viols;
  for (const auto& [u, v] : must_precede) {
    if (u < 0 || u >= m || v < 0 || v >= m || u == v) continue;
    const int su = step_of_orig[static_cast<size_t>(u)];
    const int sv = step_of_orig[static_cast<size_t>(v)];
    if (su >= 0 && sv >= 0 && su < sv) {
      viols.emplace_back(su, sv, u, v);
    }
  }
  std::sort(viols.begin(), viols.end());
  if (viols.size() > 3) {
    viols.resize(3);
  }
  if (viols.empty()) {
    viols = CollectSched1OrderInversions(res, input_to_orig, step_of_orig, m, /*max_per_dir=*/2);
  }

  std::vector<absl::btree_set<std::pair<int, int>>> edge_sets;
  absl::btree_set<absl::btree_set<std::pair<int, int>>> dedup;
  auto push_set = [&](absl::btree_set<std::pair<int, int>> es) {
    if (!es.empty() && dedup.insert(es).second) {
      edge_sets.push_back(std::move(es));
    }
  };
  auto emit_promote_node = [&](int target_orig, int max_shift) {
    const int st_target = step_of_orig[static_cast<size_t>(target_orig)];
    if (st_target <= 0) return;
    absl::btree_set<std::pair<int, int>> accum;
    const int low_step = std::max(0, st_target - max_shift);
    for (int t = st_target - 1; t >= low_step; --t) {
      const StepTrace& st = res.trace[static_cast<size_t>(t)];
      if (st.ready_before_select.size() != st.priorities.size()) continue;
      int chosen_pri = 0, target_pri = 0;
      bool found_chosen = false, found_target = false;
      for (size_t k = 0; k < st.ready_before_select.size(); ++k) {
        const int r_in = st.ready_before_select[k];
        if (r_in == st.chosen) {
          chosen_pri = st.priorities[k];
          found_chosen = true;
        }
        if (input_to_orig[static_cast<size_t>(r_in)] == target_orig) {
          target_pri = st.priorities[k];
          found_target = true;
        }
      }
      if (found_chosen && found_target && target_pri == chosen_pri) {
        const int chosen_orig = input_to_orig[static_cast<size_t>(st.chosen)];
        if (chosen_orig != target_orig) {
          accum.insert({chosen_orig, target_orig});
          push_set(accum);
        }
      }
    }
  };
  auto emit_demote_node = [&](int target_orig, bool single_only) {
    const int st_target = step_of_orig[static_cast<size_t>(target_orig)];
    if (st_target < 0 || st_target >= static_cast<int>(res.trace.size())) return;
    const StepTrace& st = res.trace[static_cast<size_t>(st_target)];
    if (st.ready_before_select.size() != st.priorities.size()) return;
    int target_pri = 0;
    bool found_target = false;
    for (size_t k = 0; k < st.ready_before_select.size(); ++k) {
      if (st.ready_before_select[k] == st.chosen) {
        target_pri = st.priorities[k];
        found_target = true;
        break;
      }
    }
    if (!found_target) return;
    absl::btree_set<std::pair<int, int>> accum;
    for (size_t k = 0; k < st.ready_before_select.size(); ++k) {
      const int other_orig = input_to_orig[static_cast<size_t>(st.ready_before_select[k])];
      if (other_orig != target_orig && st.priorities[k] == target_pri) {
        push_set({{target_orig, other_orig}});
        accum.insert({target_orig, other_orig});
      }
    }
    if (!single_only && accum.size() > 1) {
      push_set(std::move(accum));
    }
  };

  for (const auto& [su, sv, u, v] : viols) {
    const int shift = std::max(1, sv - su) + 3;
    emit_promote_node(v, shift);
    std::vector<int> v_frontier = {v};
    absl::btree_set<int> v_seen = {v};
    for (int depth = 0; depth < 5 && !v_frontier.empty(); ++depth) {
      std::vector<std::pair<int, int>> next_cons;
      for (int cur_v : v_frontier) {
        const int scur = step_of_orig[static_cast<size_t>(cur_v)];
        for (int c : consumers_of[static_cast<size_t>(cur_v)]) {
          const int sc = step_of_orig[static_cast<size_t>(c)];
          if (sc >= 0 && sc < scur && !v_seen.contains(c)) {
            next_cons.emplace_back(-sc, c);
          }
        }
        const int hb = FindHazardBlocker(cur_v, scur, res, input_to_orig, insn_units);
        if (hb >= 0 && !v_seen.contains(hb)) {
          const int shb = step_of_orig[static_cast<size_t>(hb)];
          if (shb >= 0 && shb < scur) {
            next_cons.emplace_back(-shb, hb);
          }
        }
      }
      std::sort(next_cons.begin(), next_cons.end());
      v_frontier.clear();
      for (size_t ci = 0; ci < next_cons.size() && v_frontier.size() < 2; ++ci) {
        const int c = next_cons[ci].second;
        if (v_seen.insert(c).second) {
          emit_promote_node(c, std::max(shift, sv - step_of_orig[static_cast<size_t>(c)] + 3));
          v_frontier.push_back(c);
        }
      }
    }
    if (!include_u_demote) {
      emit_demote_node(u, /*single_only=*/true);
    } else {
      emit_demote_node(u, /*single_only=*/false);
      std::vector<int> u_frontier = {u};
      absl::btree_set<int> u_seen = {u};
      for (int depth = 0; depth < 4 && !u_frontier.empty(); ++depth) {
        std::vector<std::pair<int, int>> next_cons;
        for (int cur_u : u_frontier) {
          const int scur = step_of_orig[static_cast<size_t>(cur_u)];
          for (int c : consumers_of[static_cast<size_t>(cur_u)]) {
            const int sc = step_of_orig[static_cast<size_t>(c)];
            if (sc >= 0 && sc < scur && !u_seen.contains(c)) {
              next_cons.emplace_back(-sc, c);
            }
          }
        }
        std::sort(next_cons.begin(), next_cons.end());
        u_frontier.clear();
        for (size_t ci = 0; ci < next_cons.size() && u_frontier.size() < 2; ++ci) {
          const int c = next_cons[ci].second;
          if (u_seen.insert(c).second) {
            emit_demote_node(c, /*single_only=*/false);
            u_frontier.push_back(c);
          }
        }
      }
    }
  }
  return edge_sets;
}

struct GuidanceScore {
  int must_viol = 0;
  int neg_first_viol_step = 0;
  int dist = 0;
  bool operator<(const GuidanceScore& rhs) const {
    return std::tie(must_viol, neg_first_viol_step, dist) <
           std::tie(rhs.must_viol, rhs.neg_first_viol_step, rhs.dist);
  }
};

GuidanceScore ScoreGuidanceOrder(absl::Span<const int> mapped,
                                 absl::Span<const std::pair<int, int>> must_precede) {
  const int m = static_cast<int>(mapped.size());
  int viol = 0;
  int first_v = m;
  if (!must_precede.empty()) {
    std::vector<int> pos_of(static_cast<size_t>(m), -1);
    for (int pos = 0; pos < m; ++pos) {
      if (mapped[static_cast<size_t>(pos)] >= 0 && mapped[static_cast<size_t>(pos)] < m) {
        pos_of[static_cast<size_t>(mapped[static_cast<size_t>(pos)])] = pos;
      }
    }
    for (const auto& [u, v] : must_precede) {
      if (u < 0 || u >= m || v < 0 || v >= m) continue;
      if (pos_of[static_cast<size_t>(v)] >= 0 && pos_of[static_cast<size_t>(u)] >= 0 &&
          pos_of[static_cast<size_t>(v)] < pos_of[static_cast<size_t>(u)]) {
        ++viol;
        first_v = std::min(first_v, m - 1 - pos_of[static_cast<size_t>(u)]);
      }
    }
  }
  return GuidanceScore{
      .must_viol = viol,
      .neg_first_viol_step = -first_v,
      .dist = CountOrderDistanceFromIdentity(mapped),
  };
}

int ComputeFirstViolationCriticalChainCost(const ScheduleResult& res,
                                           absl::Span<const int> input_to_orig,
                                           const std::vector<std::vector<int>>& consumers_of,
                                           absl::Span<const int> insn_units, int m,
                                           absl::Span<const std::pair<int, int>> must_precede) {
  if (must_precede.empty()) return 0;
  std::vector<int> step_of_orig(static_cast<size_t>(m), -1);
  for (int s = 0; s < static_cast<int>(res.trace.size()); ++s) {
    const int orig = input_to_orig[static_cast<size_t>(res.trace[static_cast<size_t>(s)].chosen)];
    step_of_orig[static_cast<size_t>(orig)] = s;
  }
  int best_su = m;
  int best_sv = m;
  int best_u = -1;
  int best_v = -1;
  for (const auto& [u, v] : must_precede) {
    if (u < 0 || u >= m || v < 0 || v >= m || u == v) continue;
    const int su = step_of_orig[static_cast<size_t>(u)];
    const int sv = step_of_orig[static_cast<size_t>(v)];
    if (su >= 0 && sv >= 0 && su < sv &&
        std::tie(su, sv, u, v) < std::tie(best_su, best_sv, best_u, best_v)) {
      best_su = su;
      best_sv = sv;
      best_u = u;
      best_v = v;
    }
  }
  if (best_v < 0) return 0;
  // Walk the critical (latest-scheduled, i.e., max reverse-step) blocking
  // consumer / functional-unit hazard chain of `best_v` up to depth 5.
  // Promoting any bottleneck along this chain strictly decreases the sum even
  // before `must_viol` drops.
  int cost = best_sv - best_su;
  int cur = best_v;
  absl::btree_set<int> visited = {best_v};
  for (int depth = 0; depth < 5; ++depth) {
    const int scur = step_of_orig[static_cast<size_t>(cur)];
    int next_c = -1;
    int next_sc = -1;
    auto consider = [&](int cand) {
      if (cand < 0 || visited.contains(cand)) return;
      const int sc = step_of_orig[static_cast<size_t>(cand)];
      if (sc >= 0 && sc < scur &&
          (next_c < 0 || sc > next_sc || (sc == next_sc && cand < next_c))) {
        next_c = cand;
        next_sc = sc;
      }
    };
    for (int c : consumers_of[static_cast<size_t>(cur)]) {
      consider(c);
    }
    consider(FindHazardBlocker(cur, scur, res, input_to_orig, insn_units));
    if (next_c < 0) break;
    visited.insert(next_c);
    cost += next_sc;
    cur = next_c;
  }
  return cost;
}

// Pure `Phase::kSched1` conflict-driven inversion hill-climb: walks blocking
// `g_s1` consumer chains (depth <= 5) of violated `must_precede` pairs (or
// inverted `(u < v)` pairs) where `Schedule` emitted `v` ahead of `u`,
// resolving equal-priority LUID ties via `SolveSupernodeKahn`.
bool CollectConflictDrivenSched1InversionOrders(
    absl::Span<const Insn> insns, const DepGraph& g_s1, const ScheduleResult& seed_res,
    const absl::btree_set<std::pair<int, int>>& base_edges,
    const absl::btree_set<std::pair<int, int>>& dag_edges, const std::vector<int>& hard_next,
    const std::vector<int>& hard_prev, const std::vector<int>& seed_input, const RegFacts& facts,
    const MachineModel& mm, const absl::btree_set<int>& live_at_end,
    absl::Span<const std::pair<int, int>> must_precede,
    absl::btree_set<std::vector<int>>* seen_orders,
    std::vector<std::pair<GuidanceScore, std::vector<int>>>* scored_out,
    std::vector<std::vector<int>>* priority_resolved_out = nullptr) {
  const int m = static_cast<int>(insns.size());
  if (m <= 1 || static_cast<int>(seed_res.order.size()) != m) return false;
  std::vector<int> base_rank(static_cast<size_t>(m), 0);
  for (int pos = 0; pos < m; ++pos) {
    base_rank[static_cast<size_t>(seed_input[static_cast<size_t>(pos)])] = pos;
  }
  std::vector<std::vector<int>> consumers_of(static_cast<size_t>(m));
  for (int cons = 0; cons < m; ++cons) {
    for (const Link& l : g_s1.log_links[static_cast<size_t>(cons)]) {
      if (l.target >= 0 && l.target < m && l.target != cons) {
        consumers_of[static_cast<size_t>(l.target)].push_back(cons);
      }
    }
  }
  std::vector<int> insn_units(static_cast<size_t>(m), -1);
  for (int i = 0; i < m; ++i) {
    insn_units[static_cast<size_t>(i)] =
        mm.UnitOf(mm.TypeOf(insns[static_cast<size_t>(i)].pn, Phase::kSched1),
                  mm.AttrModeOf(insns[static_cast<size_t>(i)].pn))
            .unit;
  }
  struct EvalState {
    absl::btree_set<std::pair<int, int>> extra_edges;
    std::vector<int> input_to_orig;
    ScheduleResult res;
    std::vector<int> mapped;
    GuidanceScore score;
    int chain_cost = 0;
    bool resolved_first = false;
    int resolved_seed_invs = 0;
  };
  auto build_mapped = [&](const ScheduleResult& r, absl::Span<const int> in_to_orig) {
    std::vector<int> mapped(static_cast<size_t>(m));
    for (int pos = 0; pos < m; ++pos) {
      mapped[static_cast<size_t>(pos)] =
          in_to_orig[static_cast<size_t>(r.order[static_cast<size_t>(pos)])];
    }
    return mapped;
  };
  EvalState base_st;
  base_st.input_to_orig = seed_input;
  base_st.res = seed_res;
  base_st.mapped = build_mapped(seed_res, seed_input);
  base_st.score = ScoreGuidanceOrder(base_st.mapped, must_precede);
  base_st.chain_cost = ComputeFirstViolationCriticalChainCost(
      base_st.res, base_st.input_to_orig, consumers_of, insn_units, m, must_precede);
  if (base_st.score.must_viol == 0 && base_st.score.dist == 0) return true;

  // Mirrors `sched.c:2385-2433, 3144-3345` (`rank_for_schedule` /
  // `schedule_block`): a block can contain multiple independent equal-priority
  // LUID inversions in `Phase::kSched1`. Track all seed inversions reported by
  // `CollectSched1OrderInversions` (`max_per_dir = 2`, at most 4 pairs) so the
  // hill-climb resolves multiple independent inversions jointly in one round
  // while retaining partial-resolution fallbacks if not all can be resolved.
  const bool s1_inversion_mode = (base_st.score.must_viol == 0);
  std::vector<std::pair<int, int>> seed_invs;
  if (s1_inversion_mode) {
    std::vector<int> base_step(static_cast<size_t>(m), -1);
    for (int s = 0; s < static_cast<int>(base_st.res.trace.size()); ++s) {
      base_step[static_cast<size_t>(base_st.input_to_orig[static_cast<size_t>(
          base_st.res.trace[static_cast<size_t>(s)].chosen)])] = s;
    }
    const auto invs =
        CollectSched1OrderInversions(base_st.res, base_st.input_to_orig, base_step, m, 2);
    seed_invs.reserve(invs.size());
    for (const auto& [su, sv, u, v] : invs) {
      seed_invs.emplace_back(u, v);
    }
  }
  auto count_resolved_seed_invs = [&](absl::Span<const int> mapped,
                                      bool* resolved_first_out) -> int {
    if (resolved_first_out != nullptr) *resolved_first_out = false;
    if (!s1_inversion_mode || seed_invs.empty()) return 0;
    std::vector<int> pos_of(static_cast<size_t>(m), -1);
    for (int pos = 0; pos < m; ++pos) {
      if (mapped[static_cast<size_t>(pos)] >= 0 && mapped[static_cast<size_t>(pos)] < m) {
        pos_of[static_cast<size_t>(mapped[static_cast<size_t>(pos)])] = pos;
      }
    }
    int resolved = 0;
    for (size_t idx = 0; idx < seed_invs.size(); ++idx) {
      const auto [u, v] = seed_invs[idx];
      const int pu = pos_of[static_cast<size_t>(u)];
      const int pv = pos_of[static_cast<size_t>(v)];
      if (pu >= 0 && pv >= 0 && pu < pv) {
        ++resolved;
        if (idx == 0 && resolved_first_out != nullptr) *resolved_first_out = true;
      }
    }
    return resolved;
  };
  // Climb strictly on `(must_viol, chain_cost, neg_first_viol_step, dist)`
  // until the primary seed inversion `seed_invs[0]` (`resolved_first`) is
  // resolved, and only prioritize joint `-resolved_seed_invs` once
  // `resolved_first` is achieved so later independent inversions never hijack
  // the critical-chain climb for the first inversion.
  auto climb_key = [&](const EvalState& st) {
    const int joint_inv_rank =
        (s1_inversion_mode && st.resolved_first) ? -st.resolved_seed_invs : 0;
    return std::tuple<int, int, int, int, int>(st.score.must_viol, joint_inv_rank, st.chain_cost,
                                               st.score.neg_first_viol_step, st.score.dist);
  };

  bool found_target = false;
  std::vector<std::vector<int>> full_resolved;
  std::vector<std::vector<int>> first_resolved;
  std::vector<std::pair<int, std::vector<int>>> partial_resolved;
  constexpr int kMaxSteps = 16;
  constexpr int kMaxExtraMultiInvSteps = 2;
  for (const bool include_u_demote : {false, true}) {
    if (found_target) break;
    EvalState cur = base_st;
    int steps_since_first_resolved = 0;
    absl::btree_set<absl::btree_set<std::pair<int, int>>> visited;
    visited.insert({});
    for (int step = 0; step < kMaxSteps; ++step) {
      if (s1_inversion_mode && cur.resolved_first &&
          steps_since_first_resolved >= kMaxExtraMultiInvSteps) {
        break;
      }
      const std::vector<absl::btree_set<std::pair<int, int>>> promos =
          ExtractInversionPromotionSets(cur.res, cur.input_to_orig, consumers_of, insn_units, m,
                                        must_precede, include_u_demote);
      if (promos.empty()) break;
      bool has_best = false;
      EvalState best;
      for (const auto& add_edges : promos) {
        absl::btree_set<std::pair<int, int>> next_extra = cur.extra_edges;
        bool conflict = false;
        for (const auto& [a, b] : add_edges) {
          if (next_extra.contains({b, a})) {
            conflict = true;
            break;
          }
          next_extra.insert({a, b});
        }
        if (conflict || !visited.insert(next_extra).second) continue;
        absl::btree_set<std::pair<int, int>> edges = base_edges;
        for (const auto& e : next_extra) {
          if (!dag_edges.contains({e.second, e.first})) {
            edges.erase({e.second, e.first});
          }
          edges.insert(e);
        }
        std::vector<int> flip_in;
        auto eval = EvaluateSched1SeedEdges(insns, facts, mm, live_at_end, edges, hard_next,
                                            hard_prev, base_rank, &flip_in);
        if (!eval.has_value()) continue;
        const GuidanceScore cand_score = ScoreGuidanceOrder(eval->first, must_precede);
        bool resolved_first = false;
        const int cand_resolved = (s1_inversion_mode && cand_score.must_viol == 0)
                                      ? count_resolved_seed_invs(eval->first, &resolved_first)
                                      : 0;
        const bool resolved_all = s1_inversion_mode && !seed_invs.empty() &&
                                  cand_resolved == static_cast<int>(seed_invs.size());
        if (seen_orders->insert(eval->first).second) {
          if (priority_resolved_out != nullptr) {
            if (resolved_all) {
              full_resolved.push_back(eval->first);
            } else if (resolved_first) {
              first_resolved.push_back(eval->first);
            } else if (cand_resolved > cur.resolved_seed_invs) {
              partial_resolved.emplace_back(cand_resolved, eval->first);
            }
          }
          scored_out->emplace_back(cand_score, eval->first);
        }
        if (s1_inversion_mode) {
          if (resolved_all) found_target = true;
        } else if (!must_precede.empty() && cand_score.must_viol == 0) {
          found_target = true;
        }
        const int cand_chain_cost = ComputeFirstViolationCriticalChainCost(
            eval->second, flip_in, consumers_of, insn_units, m, must_precede);
        EvalState cand{
            .extra_edges = std::move(next_extra),
            .input_to_orig = std::move(flip_in),
            .res = std::move(eval->second),
            .mapped = std::move(eval->first),
            .score = cand_score,
            .chain_cost = cand_chain_cost,
            .resolved_first = resolved_first,
            .resolved_seed_invs = cand_resolved,
        };
        if (climb_key(cand) < climb_key(cur) && (!has_best || climb_key(cand) < climb_key(best))) {
          best = std::move(cand);
          has_best = true;
        }
      }
      if (found_target || !has_best) break;
      cur = std::move(best);
      if (s1_inversion_mode && cur.resolved_first) {
        ++steps_since_first_resolved;
      }
      if (cur.score.must_viol == 0 && cur.score.dist == 0) break;
    }
  }
  if (priority_resolved_out != nullptr) {
    if (!full_resolved.empty()) {
      priority_resolved_out->push_back(std::move(full_resolved[0]));
    }
    if (!first_resolved.empty()) {
      priority_resolved_out->push_back(std::move(first_resolved[0]));
    }
    for (size_t i = 1; i < full_resolved.size(); ++i) {
      priority_resolved_out->push_back(std::move(full_resolved[i]));
    }
    for (size_t i = 1; i < first_resolved.size(); ++i) {
      priority_resolved_out->push_back(std::move(first_resolved[i]));
    }
    std::stable_sort(partial_resolved.begin(), partial_resolved.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    for (auto& [_, ord] : partial_resolved) {
      priority_resolved_out->push_back(std::move(ord));
    }
  }
  return found_target || !first_resolved.empty() || !partial_resolved.empty();
}

struct ScoredHoist {
  GuidanceScore gs;
  int s1_diffs = 0;
  int first_diff = 0;
  int discovery_idx = 0;
  std::vector<int> ord;
  std::optional<std::vector<int>> mapped_s1;
  GuidanceScore mapped_gs;
};

// Mirrors `sched.c:636-669` (`memrefs_conflict_p`), `sched.c:852`
// (`anti_dependence`), `reload1.c:2480-2960` (`eliminate_regs`), and
// `config/mips/mips.h:1734-1750` (`ELIMINABLE_REGS` / `CAN_ELIMINATE`):
// before `reload` (`Phase::kSched1`), distinct frame bases (`argp` = 0,
// `$fp` = 30, `$sp` = 29) alias in `memrefs_conflict_p`, whereas after
// `eliminate_regs` rewrites eliminable bases to a shared target base at
// disjoint constant offsets, `Phase::kSched2` dissolves that anti-dependence
// edge and can sink a low-priority store `s` past a cross-frame-base load `u`.
// Generates pre-`sched1` hoist seeds placing `s` (and its non-cross-frame-base
// predecessors) ahead of preceding cross-frame-base loads `u < s`.
void CollectEliminatedFrameBaseStoreHoists(absl::Span<const Insn> insns, const DepGraph& dg,
                                           const RegFacts& facts, const MachineModel& mm,
                                           int max_hoists,
                                           absl::btree_set<std::vector<int>>* seen_orders,
                                           std::vector<std::vector<int>>* out_hoists) {
  const int m = static_cast<int>(insns.size());
  if (m <= 2 || max_hoists <= 0) {
    return;
  }
  auto extract_frame_base_kind = [](const RtlExpr& mem, bool is_load) -> int {
    if (mem.op != RtlOp::kMem || mem.flags.volatil || (is_load && mem.flags.unchanging) ||
        mem.children.empty()) {
      return 0;
    }
    const RtlExpr& addr = mem.children[0];
    const RtlExpr* base = nullptr;
    if (addr.op == RtlOp::kReg) {
      base = &addr;
    } else if (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
               addr.children[0].op == RtlOp::kReg && addr.children[1].IsConstInt()) {
      base = &addr.children[0];
    }
    if (base == nullptr) {
      return 0;
    }
    if (base->IsArgPointerReg()) {
      return 1;
    }
    if (base->RegNo() == kMipsFramePointerRegno) {
      return 2;
    }
    if (base->RegNo() == kMipsStackPointerRegno) {
      return 3;
    }
    return 0;
  };
  auto is_cross_frame_load_to_store_anti = [&](int u, int v) -> bool {
    if (u < 0 || v <= u || v >= m) {
      return false;
    }
    if (insns[static_cast<size_t>(u)].kind != Insn::Kind::kInsn ||
        insns[static_cast<size_t>(v)].kind != Insn::Kind::kInsn) {
      return false;
    }
    const RtlExpr* su = SingleSetOf(insns[static_cast<size_t>(u)].pn.pattern);
    const RtlExpr* sv = SingleSetOf(insns[static_cast<size_t>(v)].pn.pattern);
    if (su == nullptr || sv == nullptr || su->SetDest().op != RtlOp::kReg ||
        su->SetDest().IsArgPointerReg()) {
      return false;
    }
    const int bu = extract_frame_base_kind(su->SetSrc(), /*is_load=*/true);
    const int bv = extract_frame_base_kind(sv->SetDest(), /*is_load=*/false);
    // `config/mips/mips.h:1734-1750` (`ELIMINABLE_REGS` / `CAN_ELIMINATE`):
    // when `frame_pointer_needed`, only `argp -> $fp` eliminates (`{1, 2}`);
    // otherwise `argp`, `$fp`, and `$sp` all unify on `$sp` (`{1, 2, 3}`).
    const bool pair_eliminates = facts.frame_pointer_needed
                                     ? ((bu == 1 && bv == 2) || (bu == 2 && bv == 1))
                                     : (bu != 0 && bv != 0 && bu != bv);
    if (!pair_eliminates) {
      return false;
    }
    const int ru = su->SetDest().RegNo();
    const int ru_nr =
        (ru < kMipsFirstPseudoRegister) ? std::max(1, mm.HardRegNRegs(ru, su->SetDest().mode)) : 1;
    for (int w = 0; w < ru_nr; ++w) {
      if (insns[static_cast<size_t>(v)].pn.pattern.ContainsReg(ru + w)) {
        return false;
      }
    }
    return true;
  };

  int emitted = 0;
  for (int s = 1; s < m && emitted < max_hoists; ++s) {
    if (insns[static_cast<size_t>(s)].kind != Insn::Kind::kInsn) {
      continue;
    }
    const RtlExpr* ss = SingleSetOf(insns[static_cast<size_t>(s)].pn.pattern);
    if (ss == nullptr || extract_frame_base_kind(ss->SetDest(), /*is_load=*/false) == 0) {
      continue;
    }
    std::vector<int> cross_loads;
    for (const Link& lk : dg.log_links[static_cast<size_t>(s)]) {
      if (lk.kind == DepKind::kAnti && lk.target >= 0 && lk.target < s &&
          is_cross_frame_load_to_store_anti(lk.target, s)) {
        cross_loads.push_back(lk.target);
      }
    }
    if (cross_loads.empty()) {
      continue;
    }
    std::sort(cross_loads.begin(), cross_loads.end(), std::greater<int>());
    cross_loads.erase(std::unique(cross_loads.begin(), cross_loads.end()), cross_loads.end());
    for (int target_pos : cross_loads) {
      if (emitted >= max_hoists) {
        break;
      }
      bool crossed_ctrl = false;
      for (int k = target_pos; k < s; ++k) {
        if (insns[static_cast<size_t>(k)].kind == Insn::Kind::kCall ||
            insns[static_cast<size_t>(k)].kind == Insn::Kind::kJump) {
          crossed_ctrl = true;
          break;
        }
      }
      if (crossed_ctrl) {
        break;
      }
      std::vector<bool> in_closure(static_cast<size_t>(m), false);
      in_closure[static_cast<size_t>(s)] = true;
      for (int u = s; u > target_pos; --u) {
        if (!in_closure[static_cast<size_t>(u)]) {
          continue;
        }
        for (const Link& lk : dg.log_links[static_cast<size_t>(u)]) {
          if (lk.target < target_pos || lk.target >= u) {
            continue;
          }
          if (u == s && lk.kind == DepKind::kAnti &&
              is_cross_frame_load_to_store_anti(lk.target, s)) {
            continue;
          }
          in_closure[static_cast<size_t>(lk.target)] = true;
        }
      }
      if (in_closure[static_cast<size_t>(target_pos)]) {
        continue;
      }
      std::vector<int> hoist_in;
      hoist_in.reserve(static_cast<size_t>(m));
      for (int u = 0; u < target_pos; ++u) {
        hoist_in.push_back(u);
      }
      for (int u = target_pos; u <= s; ++u) {
        if (in_closure[static_cast<size_t>(u)]) {
          hoist_in.push_back(u);
        }
      }
      for (int u = target_pos; u <= s; ++u) {
        if (!in_closure[static_cast<size_t>(u)]) {
          hoist_in.push_back(u);
        }
      }
      for (int u = s + 1; u < m; ++u) {
        hoist_in.push_back(u);
      }
      if (seen_orders->insert(hoist_in).second) {
        out_hoists->push_back(std::move(hoist_in));
        ++emitted;
      }
    }
  }
}

std::vector<ScoredHoist> EvaluateAndSortSunkConsumerHoists(
    absl::Span<const Insn> insns, const DepGraph& target_graph, const ScheduleResult& base_res,
    bool base_valid, const RegFacts& facts, const MachineModel& mm,
    const absl::btree_set<int>& live_at_end, absl::Span<const std::pair<int, int>> must_precede,
    absl::btree_set<std::vector<int>>* seen_orders,
    std::vector<std::pair<GuidanceScore, std::vector<int>>>* scored_conflict, bool* solved_must,
    int* base_s1_diffs_out, int* base_first_diff_out) {
  const int n = static_cast<int>(insns.size());
  std::vector<std::vector<int>> hoist_raw;
  CollectSunkConsumerHoistGuidance(insns, target_graph, mm, base_res, /*max_hoists=*/8, seen_orders,
                                   &hoist_raw);
  const size_t sunk_hoist_count = hoist_raw.size();
  CollectEliminatedFrameBaseStoreHoists(insns, target_graph, facts, mm, /*max_hoists=*/8,
                                        seen_orders, &hoist_raw);
  int base_s1_diffs = 0;
  int base_first_diff = n;
  if (base_valid && !hoist_raw.empty()) {
    for (int k = 0; k < n; ++k) {
      if (base_res.order[static_cast<size_t>(k)] != k) {
        if (base_first_diff == n) base_first_diff = k;
        ++base_s1_diffs;
      }
    }
  }
  *base_s1_diffs_out = base_s1_diffs;
  *base_first_diff_out = base_first_diff;

  std::vector<ScoredHoist> scored_hoists;
  scored_hoists.reserve(hoist_raw.size());
  const bool init_solved_must = *solved_must;
  const int max_evals = init_solved_must ? 2 : 8;
  int sunk_eval_count = 0;
  int elim_eval_count = 0;
  for (int hi = 0; hi < static_cast<int>(hoist_raw.size()); ++hi) {
    const bool is_elim_hoist = static_cast<size_t>(hi) >= sunk_hoist_count;
    if (!is_elim_hoist && sunk_eval_count >= max_evals) {
      continue;
    }
    if (is_elim_hoist && elim_eval_count >= max_evals) {
      break;
    }
    std::vector<int>& h_ord = hoist_raw[static_cast<size_t>(hi)];
    const GuidanceScore h_gs = ScoreGuidanceOrder(h_ord, must_precede);
    if (init_solved_must && h_gs.must_viol > 0) {
      continue;
    }
    if (is_elim_hoist) {
      ++elim_eval_count;
    } else {
      ++sunk_eval_count;
    }
    std::vector<Insn> h_insns;
    h_insns.reserve(static_cast<size_t>(n));
    for (int k = 0; k < n; ++k) {
      Insn copy = insns[static_cast<size_t>(h_ord[static_cast<size_t>(k)])];
      copy.luid = k;
      h_insns.push_back(std::move(copy));
    }
    const DepGraph h_dg = Analyze(h_insns, facts, mm, Phase::kSched1);
    const ScheduleResult h_res = Schedule(h_insns, h_dg, facts, mm, Phase::kSched1, live_at_end);
    int h_s1_diffs = n;
    int h_first_diff = 0;
    std::optional<std::vector<int>> mapped_s1;
    GuidanceScore mapped_gs;
    if (static_cast<int>(h_res.order.size()) == n) {
      h_s1_diffs = 0;
      h_first_diff = n;
      std::vector<int> mapped_h(static_cast<size_t>(n));
      for (int k = 0; k < n; ++k) {
        if (h_res.order[static_cast<size_t>(k)] != k) {
          if (h_first_diff == n) h_first_diff = k;
          ++h_s1_diffs;
        }
        mapped_h[static_cast<size_t>(k)] =
            h_ord[static_cast<size_t>(h_res.order[static_cast<size_t>(k)])];
      }
      if (seen_orders->insert(mapped_h).second) {
        mapped_gs = ScoreGuidanceOrder(mapped_h, must_precede);
        mapped_s1 = mapped_h;
        if (!must_precede.empty() && mapped_gs.must_viol == 0) {
          *solved_must = true;
          scored_conflict->emplace_back(mapped_gs, std::move(mapped_h));
        }
      }
    }
    scored_hoists.push_back(ScoredHoist{
        .gs = h_gs,
        .s1_diffs = h_s1_diffs,
        .first_diff = h_first_diff,
        .discovery_idx = hi,
        .ord = std::move(h_ord),
        .mapped_s1 = std::move(mapped_s1),
        .mapped_gs = mapped_gs,
    });
  }
  std::stable_sort(scored_hoists.begin(), scored_hoists.end(),
                   [base_s1_diffs, base_first_diff](const ScoredHoist& a, const ScoredHoist& b) {
                     if (a.gs.must_viol != b.gs.must_viol) return a.gs.must_viol < b.gs.must_viol;
                     const bool a_exact = (a.s1_diffs == 0);
                     const bool b_exact = (b.s1_diffs == 0);
                     if (a_exact != b_exact) return a_exact;
                     const bool a_adv = (a.first_diff > base_first_diff);
                     const bool b_adv = (b.first_diff > base_first_diff);
                     if (a_adv != b_adv) return a_adv;
                     const bool a_red = (a.s1_diffs < base_s1_diffs);
                     const bool b_red = (b.s1_diffs < base_s1_diffs);
                     if (a_red != b_red) return a_red;
                     if (a.first_diff != b.first_diff) return a.first_diff > b.first_diff;
                     if (a.s1_diffs != b.s1_diffs) return a.s1_diffs < b.s1_diffs;
                     return a.discovery_idx < b.discovery_idx;
                   });
  return scored_hoists;
}

std::vector<std::vector<int>> CollectSched1GuidanceOrdersImpl(
    absl::Span<const Insn> insns, const RegFacts& facts, const MachineModel& mm,
    const absl::btree_set<int>& live_at_end, int max_orders,
    absl::Span<const std::pair<int, int>> must_precede) {
  std::vector<std::vector<int>> out;
  const int n = static_cast<int>(insns.size());
  if (n <= 1 || max_orders <= 0) return out;

  const DepGraph target_graph = Analyze(insns, facts, mm, Phase::kSched1);
  const ForcedReplayResult replay =
      RunForcedReplay(insns, target_graph, facts, mm, Phase::kSched1, live_at_end,
                      /*continue_on_conflict=*/true);
  const ScheduleResult base_res =
      Schedule(insns, target_graph, facts, mm, Phase::kSched1, live_at_end);

  absl::btree_set<std::pair<int, int>> dag_edges;
  for (int cons = 0; cons < n; ++cons) {
    for (const Link& l : target_graph.log_links[static_cast<size_t>(cons)]) {
      dag_edges.insert({l.target, cons});
    }
  }
  if (replay.last_tail >= 0) {
    for (int u = 0; u < replay.last_tail; ++u) dag_edges.insert({u, replay.last_tail});
    for (int k = replay.last_tail; k + 1 < n; ++k) dag_edges.insert({k, k + 1});
  }
  std::vector<int> hard_next(static_cast<size_t>(n), -1);
  std::vector<int> hard_prev(static_cast<size_t>(n), -1);
  for (int i = 1; i < n; ++i) {
    if (target_graph.sched_group_p[static_cast<size_t>(i)]) {
      hard_next[static_cast<size_t>(i - 1)] = i;
      hard_prev[static_cast<size_t>(i)] = i - 1;
    }
  }
  std::vector<int> identity_rank(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) identity_rank[static_cast<size_t>(i)] = i;

  const absl::btree_set<std::pair<int, int>> constrained_edges = BuildForcedReplayEdgeSet(
      n, dag_edges, replay.constraints, hard_next, hard_prev, identity_rank);

  absl::btree_set<std::pair<int, int>> joint_must_edges = dag_edges;
  if (!must_precede.empty()) {
    for (const auto& [u, v] : must_precede) {
      if (u < 0 || u >= n || v < 0 || v >= n || u == v) continue;
      joint_must_edges.insert({u, v});
    }
    if (!SolveSupernodeKahn(n, joint_must_edges, hard_next, hard_prev, identity_rank).has_value()) {
      std::vector<Constraint> must_constraints;
      must_constraints.reserve(must_precede.size());
      for (const auto& [u, v] : must_precede) {
        must_constraints.push_back(Constraint{.must_have_greater_luid = v, .than = u});
      }
      joint_must_edges = BuildForcedReplayEdgeSet(n, dag_edges, must_constraints, hard_next,
                                                  hard_prev, identity_rank);
    }
  }

  absl::btree_set<std::vector<int>> seen_orders;
  seen_orders.insert(identity_rank);
  std::vector<std::pair<GuidanceScore, std::vector<int>>> scored_all;

  // 1. Primary minimal-edit `ScheduleClosestSched1Order`.
  std::vector<int> closest_input;
  std::optional<ScheduleResult> closest_res;
  std::optional<std::vector<int>> closest_mapped;
  GuidanceScore closest_score;
  if (auto eval = EvaluateSched1SeedEdges(insns, facts, mm, live_at_end, constrained_edges,
                                          hard_next, hard_prev, identity_rank, &closest_input);
      eval.has_value()) {
    closest_score = ScoreGuidanceOrder(eval->first, must_precede);
    if (seen_orders.insert(eval->first).second) {
      closest_mapped = eval->first;
      scored_all.emplace_back(closest_score, eval->first);
    }
    closest_res = std::move(eval->second);
  }
  // 2. Unconstrained default `Schedule(insns, kSched1)`.
  bool base_valid = false;
  GuidanceScore base_score;
  if (static_cast<int>(base_res.order.size()) == n && seen_orders.insert(base_res.order).second) {
    base_score = ScoreGuidanceOrder(base_res.order, must_precede);
    base_valid = true;
    scored_all.emplace_back(base_score, base_res.order);
  }

  // 3. Conflict-driven `must_precede` / inversion hill-climb + canonical
  //    pre-`sched1` topological seeds + local equal-priority tie-flip BFS.
  //    Keep buckets separate so small-distance local tie-flips never evict
  //    canonical `.combine` (`consumer_clustered` / DFS / ASAP / crit) seeds
  //    or conflict-driven climbs past `max_orders`.
  std::vector<std::vector<int>> priority_resolved;
  std::vector<std::pair<GuidanceScore, std::vector<int>>> scored_conflict;
  std::vector<std::pair<GuidanceScore, std::vector<int>>> scored_seeds;
  std::vector<std::pair<GuidanceScore, std::vector<int>>> scored_bfs;
  bool solved_must =
      !must_precede.empty() && ((closest_mapped.has_value() && closest_score.must_viol == 0) ||
                                (base_valid && base_score.must_viol == 0));
  if (closest_res.has_value()) {
    const bool hit = CollectConflictDrivenSched1InversionOrders(
        insns, target_graph, *closest_res, constrained_edges, dag_edges, hard_next, hard_prev,
        closest_input, facts, mm, live_at_end, must_precede, &seen_orders, &scored_conflict,
        &priority_resolved);
    if (!solved_must && hit) solved_must = true;
  }
  if (!solved_must || (base_valid && base_score.must_viol == 0 && priority_resolved.empty())) {
    const bool hit = CollectConflictDrivenSched1InversionOrders(
        insns, target_graph, base_res, dag_edges, dag_edges, hard_next, hard_prev, identity_rank,
        facts, mm, live_at_end, must_precede, &seen_orders, &scored_conflict, &priority_resolved);
    if (!solved_must && hit) solved_must = true;
  }

  std::vector<std::vector<int>> seed_ranks;
  CollectCanonicalSched1SeedRanks(target_graph, n, &seed_ranks);
  std::optional<std::tuple<GuidanceScore, std::vector<int>, ScheduleResult>> best_seed_for_climb;
  auto eval_seed = [&](const absl::btree_set<std::pair<int, int>>& se, const std::vector<int>& rk) {
    std::vector<int> sin;
    auto eval =
        EvaluateSched1SeedEdges(insns, facts, mm, live_at_end, se, hard_next, hard_prev, rk, &sin);
    if (!eval.has_value()) return;
    const GuidanceScore sc = ScoreGuidanceOrder(eval->first, must_precede);
    if (seen_orders.insert(eval->first).second) {
      scored_seeds.emplace_back(sc, eval->first);
    }
    if (!must_precede.empty() && sc.must_viol == 0) {
      solved_must = true;
    } else if (!must_precede.empty() &&
               (!best_seed_for_climb.has_value() || sc < std::get<0>(*best_seed_for_climb))) {
      best_seed_for_climb.emplace(sc, std::move(sin), std::move(eval->second));
    }
  };
  for (const std::vector<int>& rk : seed_ranks) {
    if (!must_precede.empty()) {
      eval_seed(joint_must_edges, rk);
    }
    eval_seed(constrained_edges, rk);
    eval_seed(dag_edges, rk);
  }
  if (!solved_must && best_seed_for_climb.has_value()) {
    const bool hit = CollectConflictDrivenSched1InversionOrders(
        insns, target_graph, std::get<2>(*best_seed_for_climb), dag_edges, dag_edges, hard_next,
        hard_prev, std::get<1>(*best_seed_for_climb), facts, mm, live_at_end, must_precede,
        &seen_orders, &scored_conflict);
    if (hit) solved_must = true;
  }

  auto run_tie_bfs = [&](const absl::btree_set<std::pair<int, int>>& base_edges,
                         const ScheduleResult& seed_res, absl::Span<const int> seed_in,
                         int max_visits) {
    struct BfsNode {
      absl::btree_set<std::pair<int, int>> extra;
      int depth = 0;
    };
    std::deque<BfsNode> worklist;
    absl::btree_set<absl::btree_set<std::pair<int, int>>> visited;
    visited.insert({});
    for (const auto& [u, v] : ExtractSched1PriorityTies(seed_res, seed_in, /*branch_limit=*/8)) {
      absl::btree_set<std::pair<int, int>> e = {{u, v}};
      if (visited.insert(e).second) {
        worklist.push_back(BfsNode{.extra = std::move(e), .depth = 1});
      }
    }
    int visits = 0;
    while (!worklist.empty() && visits < max_visits) {
      BfsNode node = std::move(worklist.front());
      worklist.pop_front();
      ++visits;
      absl::btree_set<std::pair<int, int>> edges = base_edges;
      for (const auto& e : node.extra) {
        if (!dag_edges.contains({e.second, e.first})) {
          edges.erase({e.second, e.first});
        }
        edges.insert(e);
      }
      std::vector<int> flip_in;
      auto eval = EvaluateSched1SeedEdges(insns, facts, mm, live_at_end, edges, hard_next,
                                          hard_prev, identity_rank, &flip_in);
      if (!eval.has_value()) continue;
      if (seen_orders.insert(eval->first).second) {
        scored_bfs.emplace_back(ScoreGuidanceOrder(eval->first, must_precede),
                                std::move(eval->first));
      }
      if (node.depth < 3) {
        for (const auto& [u, v] :
             ExtractSched1PriorityTies(eval->second, flip_in, /*branch_limit=*/4)) {
          if (node.extra.contains({u, v}) || node.extra.contains({v, u})) continue;
          absl::btree_set<std::pair<int, int>> nxt = node.extra;
          nxt.insert({u, v});
          if (visited.insert(nxt).second) {
            worklist.push_back(BfsNode{.extra = std::move(nxt), .depth = node.depth + 1});
          }
        }
      }
    }
  };
  if (closest_res.has_value()) {
    run_tie_bfs(constrained_edges, *closest_res, closest_input, /*max_visits=*/12);
  }
  run_tie_bfs(dag_edges, base_res, identity_rank, /*max_visits=*/12);

  int base_s1_diffs = 0;
  int base_first_diff = n;
  const std::vector<ScoredHoist> scored_hoists = EvaluateAndSortSunkConsumerHoists(
      insns, target_graph, base_res, base_valid, facts, mm, live_at_end, must_precede, &seen_orders,
      &scored_conflict, &solved_must, &base_s1_diffs, &base_first_diff);

  auto cmp_by_viol = [](const auto& a, const auto& b) {
    return a.first.must_viol < b.first.must_viol;
  };
  auto cmp_by_score = [](const auto& a, const auto& b) { return a.first < b.first; };
  std::stable_sort(scored_conflict.begin(), scored_conflict.end(), cmp_by_viol);
  std::stable_sort(scored_seeds.begin(), scored_seeds.end(), cmp_by_viol);
  std::stable_sort(scored_bfs.begin(), scored_bfs.end(), cmp_by_score);
  std::stable_sort(scored_all.begin(), scored_all.end(), cmp_by_score);

  auto push_unique = [&](const std::vector<int>& ord) {
    if (static_cast<int>(out.size()) >= max_orders) return;
    if (std::find(out.begin(), out.end(), ord) == out.end()) {
      out.push_back(ord);
    }
  };
  // 1. Zero-violation `base_res.order` / `closest_mapped` + top minimal
  //    `priority_resolved` fixes.
  const bool base_zero = base_valid && base_score.must_viol == 0;
  const bool closest_zero = closest_mapped.has_value() && closest_score.must_viol == 0;
  if (base_zero && (!closest_zero || base_score.dist <= closest_score.dist + 4)) {
    push_unique(base_res.order);
    if (closest_zero) push_unique(*closest_mapped);
  } else if (closest_zero) {
    push_unique(*closest_mapped);
    if (base_zero) push_unique(base_res.order);
  }
  for (size_t i = 0; i < priority_resolved.size() && i < 2; ++i) {
    push_unique(priority_resolved[i]);
  }
  const int bfs_reserve = std::min<int>(3, static_cast<int>(scored_bfs.size()));
  const int pre_bfs_cap = std::max<int>(5, max_orders - bfs_reserve);
  // 2. Zero-violation canonical `.combine` (`consumer_clustered`, DFS, ASAP,
  //    crit) seeds so un-sunk expression orders are never starved by local flips.
  for (const auto& [sc, ord] : scored_seeds) {
    if (sc.must_viol == 0) push_unique(ord);
  }
  for (size_t i = 2; i < priority_resolved.size() && static_cast<int>(out.size()) < pre_bfs_cap;
       ++i) {
    push_unique(priority_resolved[i]);
  }
  for (const auto& [sc, ord] : scored_conflict) {
    if (static_cast<int>(out.size()) >= pre_bfs_cap) break;
    if (sc.must_viol == 0) push_unique(ord);
  }
  // 3. Top zero-violation `kSched1`-achievable images (`mapped_s1`) and exact
  //    `kSched1` fixed points (`s1_diffs == 0`) from sunk-consumer hoists
  //    (`sched.c:1425-1498, 2578-2608`), after canonical seeds and bounded by
  //    `pre_bfs_cap` so equal-priority tie-flip BFS (`bfs_reserve`) is never
  //    starved.
  const bool has_must_precede = !must_precede.empty();
  const int early_mapped_cap = has_must_precede ? 3 : 1;
  int early_mapped_hoists = 0;
  for (const ScoredHoist& sh : scored_hoists) {
    if (early_mapped_hoists >= early_mapped_cap || static_cast<int>(out.size()) >= pre_bfs_cap) {
      break;
    }
    if (sh.mapped_s1.has_value() && sh.mapped_gs.must_viol == 0) {
      const size_t before = out.size();
      push_unique(*sh.mapped_s1);
      if (out.size() > before) ++early_mapped_hoists;
    }
    if (early_mapped_hoists < early_mapped_cap && static_cast<int>(out.size()) < pre_bfs_cap &&
        sh.gs.must_viol == 0 && sh.s1_diffs == 0) {
      const size_t before = out.size();
      push_unique(sh.ord);
      if (out.size() > before) ++early_mapped_hoists;
    }
  }
  // 4. Ranked non-zero conflict climbs & canonical seeds (leaving room for
  //    local tie-flip BFS and sunk-consumer hoists).
  std::vector<std::pair<int, std::vector<int>>> ranked_main;
  for (const auto& [sc, ord] : scored_all) {
    ranked_main.emplace_back(sc.must_viol, ord);
  }
  for (const auto& [sc, ord] : scored_conflict) {
    ranked_main.emplace_back(sc.must_viol, ord);
  }
  for (const auto& [sc, ord] : scored_seeds) {
    ranked_main.emplace_back(sc.must_viol, ord);
  }
  std::stable_sort(ranked_main.begin(), ranked_main.end(),
                   [](const auto& a, const auto& b) { return a.first < b.first; });
  if (!ranked_main.empty() && static_cast<int>(out.size()) < pre_bfs_cap) {
    push_unique(ranked_main[0].second);
  }
  const int early_raw_cap = has_must_precede ? 2 : 0;
  constexpr int kMaxRawNonExactHoists = 4;
  int raw_non_exact_hoists = 0;
  for (const ScoredHoist& sh : scored_hoists) {
    if (raw_non_exact_hoists >= early_raw_cap || static_cast<int>(out.size()) >= pre_bfs_cap) break;
    if (sh.gs.must_viol == 0 && sh.s1_diffs > 0 &&
        (sh.first_diff > base_first_diff || sh.s1_diffs < base_s1_diffs)) {
      const size_t before = out.size();
      push_unique(sh.ord);
      if (out.size() > before) ++raw_non_exact_hoists;
    }
  }
  const int hoist_reserve = std::min<int>(
      2, std::max<int>(0, static_cast<int>(scored_hoists.size()) - raw_non_exact_hoists));
  const int main_cap = std::max<int>(1, max_orders - bfs_reserve - hoist_reserve);
  for (const auto& [_, ord] : ranked_main) {
    if (static_cast<int>(out.size()) >= main_cap) break;
    push_unique(ord);
  }
  const int bfs_cap = std::max<int>(main_cap, max_orders - hoist_reserve);
  for (const auto& [_, ord] : scored_bfs) {
    if (static_cast<int>(out.size()) >= bfs_cap) break;
    push_unique(ord);
  }
  int trailing_mapped_hoists = 0;
  for (const ScoredHoist& sh : scored_hoists) {
    if (static_cast<int>(out.size()) >= max_orders) break;
    if (sh.mapped_s1.has_value() && (!solved_must || sh.mapped_gs.must_viol == 0) &&
        (has_must_precede || trailing_mapped_hoists < 1)) {
      const size_t before = out.size();
      push_unique(*sh.mapped_s1);
      if (out.size() > before) ++trailing_mapped_hoists;
    }
    if (static_cast<int>(out.size()) >= max_orders) break;
    if (solved_must && sh.gs.must_viol > 0) continue;
    if (sh.s1_diffs == 0) {
      push_unique(sh.ord);
    } else if (raw_non_exact_hoists < kMaxRawNonExactHoists) {
      const size_t before = out.size();
      push_unique(sh.ord);
      if (out.size() > before) ++raw_non_exact_hoists;
    }
  }
  return out;
}

}  // namespace

std::vector<std::vector<int>> CollectSched1GuidanceOrders(
    absl::Span<const Insn> block, const RegFacts& facts, const MachineModel& mm,
    const absl::btree_set<int>& live_at_end, int max_orders,
    absl::Span<const std::pair<int, int>> must_precede) {
  return CollectSched1GuidanceOrdersImpl(block, facts, mm, live_at_end, max_orders, must_precede);
}

std::vector<std::pair<int, int>> ExtractSched2OutputMustPrecede(
    absl::Span<const Insn> target_block, absl::Span<const Insn> out_block,
    absl::Span<const int> out_to_target, const RegFacts& facts_target, const RegFacts& facts_out,
    const MachineModel& mm, const absl::btree_set<int>& live_at_end_target,
    absl::Span<const std::pair<int, int>> reload_input_to_owner_in_target,
    absl::Span<const std::pair<int, int>> reload_output_to_owner_in_target) {
  std::vector<std::pair<int, int>> edges_out;
  const int m = static_cast<int>(out_block.size());
  const int nt = static_cast<int>(target_block.size());
  if (m <= 1 || static_cast<int>(out_to_target.size()) != m) return edges_out;

  absl::btree_set<std::pair<int, int>> merged;
  const DepGraph g_out =
      AnalyzeWithoutPendingListFlushCap(out_block, facts_out, mm, Phase::kSched2);
  const int out_words = (m + 63) / 64;
  std::vector<std::vector<uint64_t>> reach_out(
      static_cast<size_t>(m), std::vector<uint64_t>(static_cast<size_t>(out_words), 0));
  std::vector<std::vector<int>> out_succs(static_cast<size_t>(m));
  for (int cons = 0; cons < m; ++cons) {
    for (const Link& l : g_out.log_links[static_cast<size_t>(cons)]) {
      if (l.target < 0 || l.target >= cons) continue;
      if (out_block[static_cast<size_t>(l.target)].kind == Insn::Kind::kCall &&
          IsPureSched1704CallArtifactEdge(out_block, g_out, l.target, cons, mm)) {
        continue;
      }
      out_succs[static_cast<size_t>(l.target)].push_back(cons);
    }
  }
  // Include pure-reader `REG_DEAD` order edges on `out_block`.
  std::vector<absl::btree_set<int>> out_reads(static_cast<size_t>(m));
  std::vector<absl::btree_set<int>> out_defs(static_cast<size_t>(m));
  auto add_reg_span = [&](int r, RtlMachineMode mode, absl::btree_set<int>* dst) {
    if (r < 0) return;
    const int nr = (r < kMipsFirstPseudoRegister) ? std::max(1, mm.HardRegNRegs(r, mode)) : 1;
    for (int k = 0; k < nr; ++k) dst->insert(r + k);
  };
  for (int i = 0; i < m; ++i) {
    auto walk = [&](const auto& self, const RtlExpr& e, bool in_dst) -> void {
      if (e.op == RtlOp::kSet && e.children.size() == 2) {
        if (e.SetDest().op == RtlOp::kMem) {
          self(self, e.SetDest(), /*in_dst=*/false);
        } else if (e.SetDest().op != RtlOp::kPc) {
          self(self, e.SetDest(), /*in_dst=*/true);
        }
        self(self, e.SetSrc(), /*in_dst=*/false);
        return;
      }
      if (e.op == RtlOp::kClobber && !e.children.empty()) {
        self(self, e.children[0], /*in_dst=*/true);
        return;
      }
      if (e.op == RtlOp::kSubreg && !e.children.empty() && e.children[0].op == RtlOp::kReg &&
          !e.children[0].IsArgPointerReg()) {
        const int r = e.children[0].RegNo();
        add_reg_span(
            r < kMipsFirstPseudoRegister ? r + static_cast<int>(e.int_val) : r,
            r < kMipsFirstPseudoRegister ? e.mode : e.children[0].mode,
            in_dst ? &out_defs[static_cast<size_t>(i)] : &out_reads[static_cast<size_t>(i)]);
        return;
      }
      if (e.op == RtlOp::kReg && !e.IsArgPointerReg()) {
        add_reg_span(
            e.RegNo(), e.mode,
            in_dst ? &out_defs[static_cast<size_t>(i)] : &out_reads[static_cast<size_t>(i)]);
        return;
      }
      for (const RtlExpr& ch : e.children) self(self, ch, in_dst);
    };
    walk(walk, out_block[static_cast<size_t>(i)].pn.pattern, /*in_dst=*/false);
    for (const RtlExpr& fu : out_block[static_cast<size_t>(i)].pn.call_fusage) {
      if (fu.op == RtlOp::kUse) walk(walk, fu, /*in_dst=*/false);
    }
    if (out_block[static_cast<size_t>(i)].kind == Insn::Kind::kCall) {
      for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
        if (mm.CallUsed(r) && r != 0 && r != 28 && r != 29) {
          out_defs[static_cast<size_t>(i)].insert(r);
        }
      }
    }
  }
  for (int j = 0; j < m; ++j) {
    for (const RtlRegNote& note : out_block[static_cast<size_t>(j)].pn.reg_notes) {
      if (note.kind != RtlMachineMode::kRegDead || note.datum.op != RtlOp::kReg ||
          note.datum.IsArgPointerReg()) {
        continue;
      }
      absl::btree_set<int> dead_span;
      add_reg_span(note.datum.RegNo(), note.datum.mode, &dead_span);
      bool j_defs = false;
      for (int r : dead_span) {
        if (out_defs[static_cast<size_t>(j)].contains(r)) j_defs = true;
      }
      if (j_defs) continue;
      for (int i = j - 1; i >= 0; --i) {
        bool i_defs = false;
        bool i_reads = false;
        for (int r : dead_span) {
          if (out_defs[static_cast<size_t>(i)].contains(r)) i_defs = true;
          if (out_reads[static_cast<size_t>(i)].contains(r)) i_reads = true;
        }
        if (i_defs) break;
        if (i_reads) out_succs[static_cast<size_t>(i)].push_back(j);
      }
    }
  }
  for (int u = m - 1; u >= 0; --u) {
    reach_out[static_cast<size_t>(u)][static_cast<size_t>(u / 64)] |= (uint64_t{1} << (u % 64));
    for (int v : out_succs[static_cast<size_t>(u)]) {
      for (int w = 0; w < out_words; ++w) {
        reach_out[static_cast<size_t>(u)][static_cast<size_t>(w)] |=
            reach_out[static_cast<size_t>(v)][static_cast<size_t>(w)];
      }
    }
  }
  for (int u = 0; u < m; ++u) {
    for (int v = u + 1; v < m; ++v) {
      if ((reach_out[static_cast<size_t>(u)][static_cast<size_t>(v / 64)] &
           (uint64_t{1} << (v % 64))) != 0) {
        merged.insert({u, v});
      }
    }
  }

  // Project `target_block`'s `RunForcedReplay(..., Phase::kSched2)` constraints
  // onto `(o_u, o_v)` (`o_u < o_v`).
  if (nt > 1) {
    const DepGraph g_t =
        AnalyzeWithoutPendingListFlushCap(target_block, facts_target, mm, Phase::kSched2);
    const ForcedReplayResult replay =
        RunForcedReplay(target_block, g_t, facts_target, mm, Phase::kSched2, live_at_end_target,
                        /*continue_on_conflict=*/true);
    absl::btree_set<std::pair<int, int>> t_edges;
    for (int cons = 0; cons < nt; ++cons) {
      for (const Link& l : g_t.log_links[static_cast<size_t>(cons)]) {
        if (l.target < 0 || l.target >= cons) continue;
        if (target_block[static_cast<size_t>(l.target)].kind == Insn::Kind::kCall &&
            IsPureSched1704CallArtifactEdge(target_block, g_t, l.target, cons, mm)) {
          continue;
        }
        t_edges.insert({l.target, cons});
      }
    }
    std::vector<int> hard_next(static_cast<size_t>(nt), -1);
    std::vector<int> hard_prev(static_cast<size_t>(nt), -1);
    for (int i = 1; i < nt; ++i) {
      if (g_t.sched_group_p[static_cast<size_t>(i)]) {
        hard_next[static_cast<size_t>(i - 1)] = i;
        hard_prev[static_cast<size_t>(i)] = i - 1;
      }
    }
    std::vector<int> id_rank(static_cast<size_t>(nt));
    for (int i = 0; i < nt; ++i) id_rank[static_cast<size_t>(i)] = i;
    std::vector<Constraint> filtered_constraints;
    filtered_constraints.reserve(replay.constraints.size());
    for (const Constraint& c : replay.constraints) {
      if (c.than < 0 || c.than >= nt || c.must_have_greater_luid < 0 ||
          c.must_have_greater_luid >= nt || c.than == c.must_have_greater_luid) {
        continue;
      }
      if (target_block[static_cast<size_t>(c.than)].kind == Insn::Kind::kCall &&
          IsPureSched1704CallArtifactEdge(target_block, g_t, c.than, c.must_have_greater_luid,
                                          mm)) {
        continue;
      }
      filtered_constraints.push_back(c);
    }
    absl::btree_set<std::pair<int, int>> replay_extra;
    t_edges = BuildForcedReplayEdgeSet(nt, t_edges, filtered_constraints, hard_next, hard_prev,
                                       id_rank, &replay_extra);
    // Project `kSched2` forced-replay constraints on adjacent input/output reload
    // insns onto their owning core insn (`reload1.c:emit_reload_insns` places
    // input reloads immediately before and output reloads immediately after
    // their owner, with no other core insn intervening).
    if (!reload_input_to_owner_in_target.empty() || !reload_output_to_owner_in_target.empty()) {
      std::vector<int> target_reload_owner(static_cast<size_t>(nt), -1);
      for (const auto& [tr, tu] : reload_input_to_owner_in_target) {
        if (tr >= 0 && tr < nt && tu >= 0 && tu < nt) {
          target_reload_owner[static_cast<size_t>(tr)] = tu;
        }
      }
      for (const auto& [ts, tu] : reload_output_to_owner_in_target) {
        if (ts >= 0 && ts < nt && tu >= 0 && tu < nt) {
          target_reload_owner[static_cast<size_t>(ts)] = tu;
        }
      }
      const std::vector<std::pair<int, int>> base_t_edges(t_edges.begin(), t_edges.end());
      auto add_projected = [&](int from_t, int to_t) {
        if (from_t < 0 || from_t >= nt || to_t < 0 || to_t >= nt || from_t == to_t) return;
        const std::pair<int, int> edge = {from_t, to_t};
        if (t_edges.contains(edge)) return;
        t_edges.insert(edge);
        if (!SolveSupernodeKahn(nt, t_edges, hard_next, hard_prev, id_rank).has_value()) {
          t_edges.erase(edge);
        }
      };
      for (const auto& [tr, tu] : reload_input_to_owner_in_target) {
        if (tr < 0 || tr >= nt || tu < 0 || tu >= nt || tr == tu) continue;
        for (const auto& [u, v] : base_t_edges) {
          if (u == tr && v != tu && target_reload_owner[static_cast<size_t>(v)] != tu) {
            add_projected(tu, v);
          }
        }
      }
      for (const auto& [ts, tu] : reload_output_to_owner_in_target) {
        if (ts < 0 || ts >= nt || tu < 0 || tu >= nt || ts == tu) continue;
        for (const auto& [u, v] : base_t_edges) {
          if (v == ts && u != tu && target_reload_owner[static_cast<size_t>(u)] != tu) {
            add_projected(u, tu);
          }
        }
      }
    }
    const std::optional<std::vector<int>> topo =
        SolveSupernodeKahn(nt, t_edges, hard_next, hard_prev, id_rank);
    if (topo.has_value()) {
      std::vector<std::vector<int>> t_succs(static_cast<size_t>(nt));
      for (const auto& [u, v] : t_edges) t_succs[static_cast<size_t>(u)].push_back(v);
      const int t_words = (nt + 63) / 64;
      std::vector<std::vector<uint64_t>> reach_t(
          static_cast<size_t>(nt), std::vector<uint64_t>(static_cast<size_t>(t_words), 0));
      for (int idx = nt - 1; idx >= 0; --idx) {
        const int u = (*topo)[static_cast<size_t>(idx)];
        reach_t[static_cast<size_t>(u)][static_cast<size_t>(u / 64)] |= (uint64_t{1} << (u % 64));
        for (int v : t_succs[static_cast<size_t>(u)]) {
          for (int w = 0; w < t_words; ++w) {
            reach_t[static_cast<size_t>(u)][static_cast<size_t>(w)] |=
                reach_t[static_cast<size_t>(v)][static_cast<size_t>(w)];
          }
        }
      }
      for (int o_u = 0; o_u < m; ++o_u) {
        const int tu = out_to_target[static_cast<size_t>(o_u)];
        if (tu < 0 || tu >= nt) continue;
        for (int o_v = 0; o_v < m; ++o_v) {
          if (o_v == o_u) continue;
          const int tv = out_to_target[static_cast<size_t>(o_v)];
          if (tv < 0 || tv >= nt || tu == tv) continue;
          if ((reach_t[static_cast<size_t>(tu)][static_cast<size_t>(tv / 64)] &
               (uint64_t{1} << (tv % 64))) != 0) {
            merged.insert({o_u, o_v});
          }
        }
      }
    }
  }
  edges_out.assign(merged.begin(), merged.end());
  return edges_out;
}

// Mirrors `optabs.c:2507-2523` (`emit_no_conflict_block`) + `sched.c:4803-4818`
// (`schedule_insns` deleting post-reload no-op self-moves): when a post-reload
// `kSched1` view carries an unpaired `(clobber (reg:DI r)) (REG_LIBCALL)` plus
// its two `(set (subreg:SI (reg:DI r) 1/0) ...) (REG_NO_CONFLICT ...)` writes
// (whose closing `(set (reg:DI r) (reg:DI r))` `REG_RETVAL` move was deleted
// before `sched2`), materialize that closing self-move on a local copy so
// `IsAchievable(..., kSched1)` computes exact pre-`sched2` `sched1` priorities.
bool TryExpandUnpairedNoConflictRetvalForSched1(absl::Span<const Insn> block, const RegFacts& facts,
                                                std::vector<Insn>* expanded_out,
                                                RegFacts* expanded_facts_out,
                                                std::vector<int>* expanded_to_orig_out,
                                                bool include_disjoint_extends) {
  const int n = static_cast<int>(block.size());
  if (n < 3) {
    return false;
  }
  std::vector<std::pair<int, int>> insertions;  // (insert_pos, target_regno)
  for (int c = 0; c < n; ++c) {
    const RtlPatternAndNotes& cpn = block[static_cast<size_t>(c)].pn;
    if (cpn.pattern.op != RtlOp::kClobber || cpn.pattern.children.size() != 1 ||
        cpn.pattern.children[0].op != RtlOp::kReg ||
        cpn.pattern.children[0].mode != RtlMachineMode::kDi) {
      continue;
    }
    const bool has_libcall = std::any_of(
        cpn.reg_notes.begin(), cpn.reg_notes.end(),
        [](const RtlRegNote& note) { return note.kind == RtlMachineMode::kRegLibcall; });
    if (!has_libcall) {
      continue;
    }
    const int target_r = cpn.pattern.children[0].RegNo();
    int word1_idx = -1;
    int word0_idx = -1;
    int word1_src = -1;
    int word0_src = -1;
    bool word1_is_zero_extend_only = false;
    bool word0_is_zero = false;
    bool word0_is_hoisted_reg = false;
    bool has_retval = false;
    for (int k = c + 1; k < n; ++k) {
      const RtlPatternAndNotes& kpn = block[static_cast<size_t>(k)].pn;
      if (std::any_of(kpn.reg_notes.begin(), kpn.reg_notes.end(), [](const RtlRegNote& note) {
            return note.kind == RtlMachineMode::kRegRetval;
          })) {
        if (kpn.pattern.op == RtlOp::kSet && kpn.pattern.children.size() == 2 &&
            ((kpn.pattern.SetDest().op == RtlOp::kReg &&
              kpn.pattern.SetDest().RegNo() == target_r) ||
             (kpn.pattern.SetSrc().op == RtlOp::kReg &&
              kpn.pattern.SetSrc().RegNo() == target_r))) {
          has_retval = true;
          break;
        }
        if (!include_disjoint_extends) {
          has_retval = true;
          break;
        }
      }
      if (kpn.pattern.op == RtlOp::kSet && kpn.pattern.children.size() == 2 &&
          kpn.pattern.SetDest().op == RtlOp::kSubreg &&
          kpn.pattern.SetDest().mode == RtlMachineMode::kSi &&
          !kpn.pattern.SetDest().children.empty() &&
          kpn.pattern.SetDest().children[0].op == RtlOp::kReg &&
          kpn.pattern.SetDest().children[0].mode == RtlMachineMode::kDi &&
          kpn.pattern.SetDest().children[0].RegNo() == target_r) {
        const bool has_nc = std::any_of(
            kpn.reg_notes.begin(), kpn.reg_notes.end(),
            [](const RtlRegNote& note) { return note.kind == RtlMachineMode::kRegNoConflict; });
        if (has_nc) {
          if (kpn.pattern.SetDest().int_val == 1 && word1_idx < 0) {
            word1_idx = k;
          } else if (kpn.pattern.SetDest().int_val == 0 && word0_idx < 0) {
            word0_idx = k;
          }
        } else if (include_disjoint_extends) {
          const RtlExpr& src = kpn.pattern.SetSrc();
          if (kpn.pattern.SetDest().int_val == 1 && word1_idx < 0) {
            // Mirrors `optabs.c:2429-2526` (`emit_no_conflict_block`),
            // `expr.c:940-985` (`convert_move`), and `config/mips/mips.md:2160-2460`:
            // low-word `subreg 1` may be a plain `SImode` reg (`extendsidi2` /
            // `zero_extendsidi2`), a `combine`-folded `ashiftrt:SI (reg:SI s) 16|24`
            // (`extendhidi2` / `extendqidi2`), or a `zero_extend`/mask/`mem` load.
            if (src.op == RtlOp::kReg && src.mode == RtlMachineMode::kSi) {
              word1_idx = k;
              word1_src = src.RegNo();
            } else if (src.op == RtlOp::kAshiftrt && src.mode == RtlMachineMode::kSi &&
                       src.children.size() == 2 && src.children[0].op == RtlOp::kReg &&
                       src.children[0].mode == RtlMachineMode::kSi &&
                       src.children[1].IsConstInt() &&
                       (src.children[1].int_val == 16 || src.children[1].int_val == 24)) {
              word1_idx = k;
              word1_src = src.children[0].RegNo();
            } else if (src.op == RtlOp::kMem && src.mode == RtlMachineMode::kSi &&
                       !src.flags.volatil) {
              word1_idx = k;
            } else if ((src.op == RtlOp::kZeroExtend && src.mode == RtlMachineMode::kSi &&
                        src.children.size() == 1 &&
                        (src.children[0].op == RtlOp::kReg ||
                         (src.children[0].op == RtlOp::kMem && !src.children[0].flags.volatil)) &&
                        (src.children[0].mode == RtlMachineMode::kQi ||
                         src.children[0].mode == RtlMachineMode::kHi)) ||
                       (src.op == RtlOp::kAnd && src.mode == RtlMachineMode::kSi &&
                        src.children.size() == 2 && src.children[0].op == RtlOp::kReg &&
                        src.children[0].mode == RtlMachineMode::kSi &&
                        src.children[1].IsConstInt() &&
                        (src.children[1].int_val == 255 || src.children[1].int_val == 65535))) {
              word1_idx = k;
              word1_is_zero_extend_only = true;
            }
          } else if (kpn.pattern.SetDest().int_val == 0 && word0_idx < 0) {
            if (src.IsConstInt() && src.int_val == 0) {
              word0_idx = k;
              word0_is_zero = true;
            } else if (src.op == RtlOp::kAshiftrt && src.mode == RtlMachineMode::kSi &&
                       src.children.size() == 2 && src.children[0].op == RtlOp::kReg &&
                       src.children[0].mode == RtlMachineMode::kSi &&
                       src.children[1].IsConstInt() && src.children[1].int_val == 31) {
              word0_idx = k;
              word0_src = src.children[0].RegNo();
            } else if ((src.op == RtlOp::kReg && src.mode == RtlMachineMode::kSi) ||
                       (src.op == RtlOp::kMem && src.mode == RtlMachineMode::kSi &&
                        !src.flags.volatil)) {
              // Mirrors `loop.c` hoisting the sign-bit `(ashiftrt:SI s 31)`
              // out of a loop while leaving the `emit_no_conflict_block`
              // `(clobber (reg:DI r)) (REG_LIBCALL)` + word1/word0 inside the
              // loop body (`optabs.c:2485-2526`), including post-reload stack
              // spill loads of that hoisted sign-bit pseudo.
              word0_idx = k;
              word0_is_hoisted_reg = true;
            }
          }
        }
      }
      const RtlExpr* kset = SingleSetOf(kpn.pattern);
      const bool is_reclobber =
          kpn.pattern.op == RtlOp::kClobber && kpn.pattern.children.size() == 1 &&
          kpn.pattern.children[0].op == RtlOp::kReg && kpn.pattern.children[0].RegNo() == target_r;
      if (is_reclobber || (word1_idx >= 0 && word0_idx >= 0 && k != word1_idx && k != word0_idx &&
                           kset != nullptr && kset->SetSrc().ContainsReg(target_r))) {
        break;
      }
    }
    // Mirrors `optabs.c:2485-2526` (`emit_no_conflict_block`) + `cse.c` /
    // `combine.c`: inside an explicit `(clobber (reg:DI target_r))
    // (REG_LIBCALL)` block, `sign_extend:DI` of a `QI`/`HI` subword may reuse
    // CSE-split `SImode` registers (or stack-spill reloads) for `word1`
    // (`(ashiftrt s_hi 16|24)`) and `word0` (`(ashiftrt s_hi 31)`), so
    // `word0_src` need not equal `word1_src`.
    const bool disjoint_src_ok =
        !include_disjoint_extends || word0_is_zero ||
        (!word1_is_zero_extend_only && (word1_src < 0 || word0_src >= 0 || word0_is_hoisted_reg));
    if (!has_retval && word1_idx >= 0 && word0_idx >= 0 && disjoint_src_ok) {
      insertions.emplace_back(std::max(word1_idx, word0_idx) + 1, target_r);
    }
  }
  if (insertions.empty()) {
    return false;
  }
  std::stable_sort(insertions.begin(), insertions.end(),
                   [](const auto& a, const auto& b) { return a.first < b.first; });
  expanded_out->clear();
  expanded_out->reserve(static_cast<size_t>(n) + insertions.size());
  if (expanded_to_orig_out != nullptr) {
    expanded_to_orig_out->clear();
    expanded_to_orig_out->reserve(static_cast<size_t>(n) + insertions.size());
  }
  *expanded_facts_out = facts;
  size_t ins_cur = 0;
  for (int i = 0; i <= n; ++i) {
    while (ins_cur < insertions.size() && insertions[ins_cur].first == i) {
      const int target_r = insertions[ins_cur].second;
      Insn mv;
      mv.kind = Insn::Kind::kInsn;
      mv.luid = static_cast<int>(expanded_out->size());
      mv.pn.pattern = RtlExpr::MakeSet(RtlExpr::MakeReg(RtlMachineMode::kDi, target_r),
                                       RtlExpr::MakeReg(RtlMachineMode::kDi, target_r));
      mv.pn.reg_notes.push_back(RtlRegNote{
          .kind = RtlMachineMode::kRegRetval,
          .list_op = RtlOp::kInsnList,
          .datum = RtlExpr::MakeNil(),
      });
      expanded_out->push_back(std::move(mv));
      if (expanded_to_orig_out != nullptr) {
        expanded_to_orig_out->push_back(-1);
      }
      expanded_facts_out->reg_n_sets[target_r] += 1;
      ++ins_cur;
    }
    if (i < n) {
      Insn copy = block[static_cast<size_t>(i)];
      copy.luid = static_cast<int>(expanded_out->size());
      expanded_out->push_back(std::move(copy));
      if (expanded_to_orig_out != nullptr) {
        expanded_to_orig_out->push_back(i);
      }
    }
  }
  return true;
}

}  // namespace detail

bool IsSched1Block0PrefixAbsorbable(const Insn& insn) {
  if (insn.kind != Insn::Kind::kInsn || insn.pn.pattern.op != RtlOp::kSet ||
      insn.pn.pattern.children.size() < 2) {
    return false;
  }
  const RtlExpr* src = &insn.pn.pattern.SetSrc();
  while ((src->op == RtlOp::kSubreg || src->op == RtlOp::kSignExtend ||
          src->op == RtlOp::kZeroExtend || src->op == RtlOp::kSignExtract ||
          src->op == RtlOp::kZeroExtract) &&
         !src->children.empty()) {
    src = &src->children[0];
  }
  return src->op == RtlOp::kReg && !src->IsArgPointerReg() &&
         src->RegNo() < kMipsFirstPseudoRegister;
}

std::vector<int> BuildCanonicalPreSched1PreferenceOrder(
    absl::Span<const Insn> block, size_t block_idx, const RegFacts& facts, const MachineModel& mm,
    absl::Span<const AdjacentPair> split_pairs) {
  const int n = static_cast<int>(block.size());
  if (n <= 1) {
    return {};
  }
  const DepGraph g = Analyze(block, facts, mm, Phase::kSched1);

  // Mirrors `combine.c:10836-10846`: a `b > 0` dead-pseudo `(use (reg:M p))
  // (REG_DEAD (reg:M p))` anchor originates at block index 0 before `sched1`.
  auto is_combine_head_use_anchor = [block_idx](const Insn& insn) -> bool {
    if (block_idx == 0 || insn.kind != Insn::Kind::kInsn || insn.pn.pattern.op != RtlOp::kUse ||
        insn.pn.pattern.children.size() != 1 || !insn.pn.pattern.children[0].IsPseudoReg()) {
      return false;
    }
    const int p = insn.pn.pattern.children[0].RegNo();
    return p >= kMipsFirstUserPseudoRegister &&
           std::any_of(insn.pn.reg_notes.begin(), insn.pn.reg_notes.end(),
                       [p](const RtlRegNote& n) {
                         return n.kind == RtlMachineMode::kRegDead && n.datum.IsPseudoReg() &&
                                n.datum.RegNo() == p;
                       });
  };

  // Pin `sched.c:3293-3325` tail (`CALL_INSN`/`JUMP_INSN`/`USE` + `SCHED_GROUP_P`).
  int tail_start = n;
  {
    int idx = n - 1;
    while (idx >= 0) {
      const Insn& insn = block[static_cast<size_t>(idx)];
      const bool is_tail_insn =
          insn.kind == Insn::Kind::kCall || insn.kind == Insn::Kind::kJump ||
          (insn.kind == Insn::Kind::kInsn && insn.pn.pattern.op == RtlOp::kUse &&
           !is_combine_head_use_anchor(insn));
      if (!is_tail_insn) {
        break;
      }
      while (idx > 0 && g.sched_group_p[static_cast<size_t>(idx)] &&
             !is_combine_head_use_anchor(block[static_cast<size_t>(idx - 1)])) {
        --idx;
      }
      tail_start = idx;
      --idx;
    }
  }

  auto is_side_effect_sink = [](const Insn& insn) -> bool {
    if (insn.kind == Insn::Kind::kCall || insn.kind == Insn::Kind::kJump) {
      return true;
    }
    bool sink = false;
    auto check_stmt = [&](const RtlExpr& s) {
      if (s.op == RtlOp::kUse || s.op == RtlOp::kReturn || s.op == RtlOp::kCall ||
          s.op == RtlOp::kAsmInput || s.op == RtlOp::kAsmOperands ||
          s.op == RtlOp::kUnspecVolatile) {
        sink = true;
      } else if (s.op == RtlOp::kSet && s.children.size() == 2 &&
                 (s.SetDest().op == RtlOp::kMem || s.SetDest().op == RtlOp::kPc)) {
        sink = true;
      }
    };
    const RtlExpr& pat = insn.pn.pattern;
    if (pat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : pat.children) {
        check_stmt(ch);
      }
    } else {
      check_stmt(pat);
    }
    return sink;
  };

  std::vector<bool> is_sink(static_cast<size_t>(n), false);
  std::vector<int> anchor_sink(static_cast<size_t>(n), tail_start);
  std::vector<int> ready_cost(static_cast<size_t>(n), 1);
  for (int i = 0; i < n; ++i) {
    is_sink[static_cast<size_t>(i)] =
        (i >= tail_start) || is_side_effect_sink(block[static_cast<size_t>(i)]);
    if (is_combine_head_use_anchor(block[static_cast<size_t>(i)]) &&
        g.log_links[static_cast<size_t>(i)].empty()) {
      anchor_sink[static_cast<size_t>(i)] = -1;
    } else if (is_sink[static_cast<size_t>(i)]) {
      anchor_sink[static_cast<size_t>(i)] = i;
    }
    ready_cost[static_cast<size_t>(i)] =
        mm.ResultReadyCost(block[static_cast<size_t>(i)].pn, Phase::kSched1);
  }
  for (int cons = n - 1; cons >= 0; --cons) {
    for (const Link& l : g.log_links[static_cast<size_t>(cons)]) {
      if (l.kind == DepKind::kTrue && l.target >= 0 && l.target < cons &&
          !is_sink[static_cast<size_t>(l.target)]) {
        anchor_sink[static_cast<size_t>(l.target)] = std::min(
            anchor_sink[static_cast<size_t>(l.target)], anchor_sink[static_cast<size_t>(cons)]);
      }
    }
  }
  // Anchor direct call return-value copies (`calls.c:2039, 2114`) immediately to
  // their producing `CALL_INSN` without falsely anchoring unrelated
  // `REG_EQUIV (mem (+ argp ...))` pseudos.
  auto call_explicitly_sets_reg = [&](const Insn& call_insn, int regno) -> bool {
    if (regno < 0 || regno >= kMipsFirstPseudoRegister) {
      return false;
    }
    bool sets = false;
    auto check_elem = [&](const RtlExpr& elem) {
      if (elem.op == RtlOp::kSet && elem.children.size() == 2 && elem.SetDest().op == RtlOp::kReg) {
        const int dr = elem.SetDest().RegNo();
        const int dnr = std::max(1, mm.HardRegNRegs(dr, elem.SetDest().mode));
        if (regno >= dr && regno < dr + dnr) {
          sets = true;
        }
      }
    };
    const RtlExpr& cpat = call_insn.pn.pattern;
    if (cpat.op == RtlOp::kParallel) {
      for (const RtlExpr& ch : cpat.children) {
        check_elem(ch);
      }
    } else {
      check_elem(cpat);
    }
    return sets;
  };
  for (int u = 0; u < n; ++u) {
    if (is_sink[static_cast<size_t>(u)]) {
      continue;
    }
    const RtlExpr& upat = block[static_cast<size_t>(u)].pn.pattern;
    if (upat.op != RtlOp::kSet || upat.children.size() != 2 || upat.SetDest().op != RtlOp::kReg ||
        upat.SetSrc().op != RtlOp::kReg) {
      continue;
    }
    const int src_reg = upat.SetSrc().RegNo();
    if (src_reg < 0 || src_reg >= kMipsFirstPseudoRegister) {
      continue;
    }
    for (const Link& l : g.log_links[static_cast<size_t>(u)]) {
      if (l.kind == DepKind::kTrue && l.target >= 0 && l.target < u &&
          block[static_cast<size_t>(l.target)].kind == Insn::Kind::kCall &&
          call_explicitly_sets_reg(block[static_cast<size_t>(l.target)], src_reg)) {
        anchor_sink[static_cast<size_t>(u)] =
            std::min(anchor_sink[static_cast<size_t>(u)], l.target);
      }
    }
  }

  std::vector<int> indeg(static_cast<size_t>(n), 0);
  std::vector<std::vector<int>> succs(static_cast<size_t>(n));
  std::vector<absl::btree_set<int>> pred_sets(static_cast<size_t>(n));
  auto add_edge = [&](int u, int v) {
    if (u >= 0 && v >= 0 && u < v && pred_sets[static_cast<size_t>(v)].insert(u).second) {
      succs[static_cast<size_t>(u)].push_back(v);
      ++indeg[static_cast<size_t>(v)];
    }
  };
  for (int cons = 0; cons < n; ++cons) {
    for (const Link& l : g.log_links[static_cast<size_t>(cons)]) {
      add_edge(l.target, cons);
    }
  }
  if (tail_start < n) {
    for (int u = 0; u < tail_start; ++u) {
      add_edge(u, tail_start);
    }
    for (int k = tail_start; k + 1 < n; ++k) {
      add_edge(k, k + 1);
    }
  }
  // Preserve `REG_DEAD` reader order (`sched.c:3532-3611`) unless a multi-cycle
  // FP ALU producer (`ready_cost > 1`) was hoisted ahead of a `MEM` store
  // cluster (`sched.c:2385` `rank_for_schedule`).
  {
    std::vector<absl::btree_set<int>> reads(static_cast<size_t>(n));
    std::vector<absl::btree_set<int>> writes(static_cast<size_t>(n));
    auto add_reg_span = [&](int r, RtlMachineMode m, absl::btree_set<int>* out) {
      if (r < 0) {
        return;
      }
      if (r >= kMipsFirstPseudoRegister) {
        out->insert(r);
        return;
      }
      const int nr = std::max(1, mm.HardRegNRegs(r, m));
      for (int w = 0; w < nr; ++w) {
        out->insert(r + w);
      }
    };
    auto sets_disjoint = [](const absl::btree_set<int>& a, const absl::btree_set<int>& b) {
      for (int x : a) {
        if (b.contains(x)) {
          return false;
        }
      }
      return true;
    };
    for (int i = 0; i < n; ++i) {
      auto walk = [&](const auto& self, const RtlExpr& e, bool in_dst) -> void {
        if (e.op == RtlOp::kSet && e.children.size() == 2) {
          if (e.SetDest().op == RtlOp::kMem) {
            self(self, e.SetDest(), /*in_dst=*/false);
          } else if (e.SetDest().op != RtlOp::kPc) {
            self(self, e.SetDest(), /*in_dst=*/true);
          }
          self(self, e.SetSrc(), /*in_dst=*/false);
          return;
        }
        if (e.op == RtlOp::kClobber && !e.children.empty()) {
          self(self, e.children[0], /*in_dst=*/true);
          return;
        }
        if (e.op == RtlOp::kSubreg && !e.children.empty() && e.children[0].op == RtlOp::kReg &&
            !e.children[0].IsArgPointerReg()) {
          add_reg_span(
              e.children[0].RegNo(),
              e.children[0].RegNo() < kMipsFirstPseudoRegister ? e.mode : e.children[0].mode,
              in_dst ? &writes[static_cast<size_t>(i)] : &reads[static_cast<size_t>(i)]);
          return;
        }
        if (e.op == RtlOp::kReg && !e.IsArgPointerReg()) {
          add_reg_span(e.RegNo(), e.mode,
                       in_dst ? &writes[static_cast<size_t>(i)] : &reads[static_cast<size_t>(i)]);
          return;
        }
        for (const RtlExpr& ch : e.children) {
          self(self, ch, in_dst);
        }
      };
      walk(walk, block[static_cast<size_t>(i)].pn.pattern, /*in_dst=*/false);
      for (const RtlExpr& fu : block[static_cast<size_t>(i)].pn.call_fusage) {
        if (fu.op == RtlOp::kUse) {
          walk(walk, fu, /*in_dst=*/false);
        }
      }
    }
    auto is_fp_alu_insn = [&](int idx) {
      const InsnType t = mm.TypeOf(block[static_cast<size_t>(idx)].pn, Phase::kSched1);
      return ready_cost[static_cast<size_t>(idx)] > 1 &&
             (t == InsnType::kFadd || t == InsnType::kFmul || t == InsnType::kFmadd ||
              t == InsnType::kFdiv || t == InsnType::kFabs || t == InsnType::kFneg ||
              t == InsnType::kFcvt || t == InsnType::kFsqrt);
    };
    for (int v = 1; v < n; ++v) {
      const RtlExpr& vpat = block[static_cast<size_t>(v)].pn.pattern;
      const bool v_is_store =
          vpat.IsSet() && vpat.children.size() == 2 && vpat.SetDest().op == RtlOp::kMem;
      for (const RtlRegNote& note : block[static_cast<size_t>(v)].pn.reg_notes) {
        if (note.kind != RtlMachineMode::kRegDead || note.datum.op != RtlOp::kReg ||
            note.datum.IsArgPointerReg()) {
          continue;
        }
        absl::btree_set<int> span;
        add_reg_span(note.datum.RegNo(), note.datum.mode, &span);
        for (int u = v - 1; u >= 0; --u) {
          if (!sets_disjoint(writes[static_cast<size_t>(u)], span)) {
            break;
          }
          if (!sets_disjoint(reads[static_cast<size_t>(u)], span)) {
            if (!(v_is_store && is_fp_alu_insn(u))) {
              add_edge(u, v);
            }
          }
        }
      }
    }
  }
  // On block 0, keep `sched.c:3197-3214` hard-reg-source copies behind the first
  // non-absorbable instruction so GCC's head-skip loop does not absorb them.
  if (block_idx == 0) {
    int first_non_abs = -1;
    for (int i = 0; i < n; ++i) {
      if (!IsSched1Block0PrefixAbsorbable(block[static_cast<size_t>(i)])) {
        first_non_abs = i;
        break;
      }
    }
    if (first_non_abs >= 0) {
      for (int u = first_non_abs + 1; u < n; ++u) {
        if (IsSched1Block0PrefixAbsorbable(block[static_cast<size_t>(u)])) {
          add_edge(first_non_abs, u);
        }
      }
    }
  }

  auto key_of = [&](int u) {
    return std::tuple<int, int, int>(anchor_sink[static_cast<size_t>(u)],
                                     ready_cost[static_cast<size_t>(u)], u);
  };
  absl::btree_set<std::tuple<int, int, int>> ready;
  for (int i = 0; i < n; ++i) {
    if (indeg[static_cast<size_t>(i)] == 0) {
      ready.insert(key_of(i));
    }
  }
  std::vector<int> order;
  order.reserve(static_cast<size_t>(n));
  while (!ready.empty()) {
    const int u = std::get<2>(*ready.begin());
    ready.erase(ready.begin());
    order.push_back(u);
    for (int v : succs[static_cast<size_t>(u)]) {
      if (--indeg[static_cast<size_t>(v)] == 0) {
        ready.insert(key_of(v));
      }
    }
  }
  if (static_cast<int>(order.size()) != n) {
    order.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      order[static_cast<size_t>(i)] = i;
    }
  }
  for (const AdjacentPair& p : split_pairs) {
    auto it_second = std::find(order.begin(), order.end(), p.second);
    if (it_second != order.end()) {
      order.erase(it_second);
      auto it_first = std::find(order.begin(), order.end(), p.first);
      if (it_first != order.end()) {
        order.insert(it_first + 1, p.second);
      }
    }
  }
  return order;
}

namespace {

uint64_t MixHash64(uint64_t h, uint64_t v) {
  h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  return h;
}

void HashRtlExpr(const RtlExpr& e, uint64_t* h) {
  *h = MixHash64(*h, static_cast<uint64_t>(e.op));
  *h = MixHash64(*h, static_cast<uint64_t>(e.mode));
  *h = MixHash64(*h, static_cast<uint64_t>(e.int_val));
  *h = MixHash64(*h, static_cast<uint64_t>(e.int_val_high));
  const uint64_t fl = (e.flags.volatil ? 1ULL : 0ULL) | (e.flags.unchanging ? 2ULL : 0ULL) |
                      (e.flags.in_struct ? 4ULL : 0ULL) | (e.flags.integrated ? 8ULL : 0ULL) |
                      (e.flags.frame_related ? 16ULL : 0ULL);
  *h = MixHash64(*h, fl);
  for (unsigned char c : e.str_val) {
    *h = MixHash64(*h, c);
  }
  for (unsigned char c : e.raw_mode) {
    *h = MixHash64(*h, c);
  }
  *h = MixHash64(*h, e.children.size());
  for (const RtlExpr& ch : e.children) {
    HashRtlExpr(ch, h);
  }
}

void HashPatternAndNotes(const RtlPatternAndNotes& pn, uint64_t* h) {
  HashRtlExpr(pn.pattern, h);
  *h = MixHash64(*h, pn.reg_notes.size());
  for (const RtlRegNote& n : pn.reg_notes) {
    *h = MixHash64(*h, static_cast<uint64_t>(n.kind));
    *h = MixHash64(*h, static_cast<uint64_t>(n.list_op));
    HashRtlExpr(n.datum, h);
  }
  *h = MixHash64(*h, pn.call_fusage.size());
  for (const RtlExpr& fu : pn.call_fusage) {
    HashRtlExpr(fu, h);
  }
  *h = MixHash64(*h,
                 (pn.has_explicit_call_fusage ? 1ULL : 0ULL) | (pn.bracketed_notes ? 2ULL : 0ULL));
}

bool SamePrefixFlowLink(const Insn::PrefixFlowLink& a, const Insn::PrefixFlowLink& b) {
  return a.prefix_idx == b.prefix_idx && a.def_reg == b.def_reg && a.pn == b.pn;
}

bool SameSchedInsn(const Insn& a, const Insn& b) {
  if (a.luid != b.luid || a.kind != b.kind || a.is_const_call != b.is_const_call ||
      a.setjmp_follows != b.setjmp_follows ||
      a.created_by_sched1_split != b.created_by_sched1_split ||
      a.leading_loop_notes != b.leading_loop_notes ||
      a.prefix_flow_links.size() != b.prefix_flow_links.size() || a.pn != b.pn) {
    return false;
  }
  for (size_t i = 0; i < a.prefix_flow_links.size(); ++i) {
    if (!SamePrefixFlowLink(a.prefix_flow_links[i], b.prefix_flow_links[i])) {
      return false;
    }
  }
  return true;
}

struct IsAchievableFactsKey {
  Phase phase = Phase::kSched1;
  MipsCpu cpu = MipsCpu::kR3000;
  int mips_isa = 1;
  bool target_64bit = false;
  bool target_float64 = false;
  bool frame_pointer_needed = false;
  bool disable_pending_flush_cap = false;
  int max_reg_num = kMipsFirstPseudoRegister;
  std::vector<int> live_at_end;
  std::vector<std::pair<int, int>> reg_n_sets;
  std::vector<int> reg_crosses_call;
  std::vector<std::pair<int, RtlExpr>> reg_known_value;
  std::vector<int> reg_known_equiv_p;

  bool operator==(const IsAchievableFactsKey& o) const {
    return phase == o.phase && cpu == o.cpu && mips_isa == o.mips_isa &&
           target_64bit == o.target_64bit && target_float64 == o.target_float64 &&
           frame_pointer_needed == o.frame_pointer_needed &&
           disable_pending_flush_cap == o.disable_pending_flush_cap &&
           max_reg_num == o.max_reg_num && live_at_end == o.live_at_end &&
           reg_n_sets == o.reg_n_sets && reg_crosses_call == o.reg_crosses_call &&
           reg_known_equiv_p == o.reg_known_equiv_p && reg_known_value == o.reg_known_value;
  }
};

IsAchievableFactsKey BuildIsAchievableFactsKey(absl::Span<const Insn> block, const RegFacts& facts,
                                               const MachineModel& mm, Phase phase,
                                               const absl::btree_set<int>& live_at_end,
                                               bool disable_pending_flush_cap, uint64_t* hash_out) {
  IsAchievableFactsKey key;
  key.phase = phase;
  key.cpu = mm.Cpu();
  key.mips_isa = mm.MipsIsa();
  key.target_64bit = mm.Target64Bit();
  key.target_float64 = mm.TargetFloat64();
  key.frame_pointer_needed = facts.frame_pointer_needed;
  key.disable_pending_flush_cap = disable_pending_flush_cap;
  // `ListScheduler::InitTailPinningAndPriorities` (`sched.c:3293-3377`) sets
  // `insn_priority_[tail] = kTailPriority - facts.max_reg_num`, and
  // `DepAnalyzer`/`ListScheduler` size register bitsets to
  // `std::max(kMipsFirstPseudoRegister, facts.max_reg_num)`.
  key.max_reg_num = std::max(kMipsFirstPseudoRegister, facts.max_reg_num);

  std::vector<int> relevant_regs;
  relevant_regs.reserve(kMipsFirstPseudoRegister + block.size() * 3);
  for (int r = 0; r < kMipsFirstPseudoRegister; ++r) {
    relevant_regs.push_back(r);
  }
  auto visit_regs = [&](const RtlExpr& e, std::vector<int>* out_vec) {
    e.Visit([&](const RtlExpr& n) {
      if (n.op == RtlOp::kReg) {
        const int r = n.IsArgPointerReg() ? detail::kMipsArgPointerRegno : n.RegNo();
        if (r >= 0) {
          out_vec->push_back(r);
        }
      }
    });
  };
  for (const Insn& insn : block) {
    visit_regs(insn.pn.pattern, &relevant_regs);
    for (const RtlRegNote& n : insn.pn.reg_notes) {
      visit_regs(n.datum, &relevant_regs);
    }
    for (const RtlExpr& fu : insn.pn.call_fusage) {
      visit_regs(fu, &relevant_regs);
    }
    for (const Insn::PrefixFlowLink& pl : insn.prefix_flow_links) {
      if (pl.def_reg >= 0) {
        relevant_regs.push_back(pl.def_reg);
      }
      visit_regs(pl.pn.pattern, &relevant_regs);
    }
  }
  std::sort(relevant_regs.begin(), relevant_regs.end());
  relevant_regs.erase(std::unique(relevant_regs.begin(), relevant_regs.end()), relevant_regs.end());

  if (!facts.reg_known_value.empty()) {
    absl::btree_set<int> seen(relevant_regs.begin(), relevant_regs.end());
    std::vector<int> worklist = relevant_regs;
    std::vector<int> discovered;
    while (!worklist.empty()) {
      const int r = worklist.back();
      worklist.pop_back();
      if (r <= facts.max_reg_num) {
        if (const auto it = facts.reg_known_value.find(r); it != facts.reg_known_value.end()) {
          discovered.clear();
          visit_regs(it->second, &discovered);
          for (int nr : discovered) {
            if (seen.insert(nr).second) {
              relevant_regs.push_back(nr);
              worklist.push_back(nr);
            }
          }
        }
      }
    }
    if (seen.size() != relevant_regs.size() ||
        !std::is_sorted(relevant_regs.begin(), relevant_regs.end())) {
      relevant_regs.assign(seen.begin(), seen.end());
    }
  }
  for (int r : relevant_regs) {
    if (!live_at_end.empty() && live_at_end.contains(r)) {
      key.live_at_end.push_back(r);
    }
    if (const auto it = facts.reg_n_sets.find(r); it != facts.reg_n_sets.end() && it->second > 0) {
      // `BirthingInsnP` checks `reg_n_sets == 1` (`sched.c:2492`);
      // `TryExpandUnpairedNoConflictRetvalForSched1` adds `+1` (`0 -> 1`, `1 -> 2`).
      key.reg_n_sets.emplace_back(r, std::min(it->second, 2));
    }
    if (!facts.reg_n_calls_crossed.empty()) {
      if (const auto it = facts.reg_n_calls_crossed.find(r);
          it != facts.reg_n_calls_crossed.end() && it->second > 0) {
        key.reg_crosses_call.push_back(r);
      }
    }
    if (!facts.reg_known_value.empty() && r <= facts.max_reg_num) {
      if (const auto it = facts.reg_known_value.find(r); it != facts.reg_known_value.end()) {
        key.reg_known_value.emplace_back(r, it->second);
      }
    }
    if (!facts.reg_known_equiv_p.empty() && facts.reg_known_equiv_p.contains(r)) {
      key.reg_known_equiv_p.push_back(r);
    }
  }

  uint64_t h = 0xcbf29ce484222325ULL;
  h = MixHash64(h, static_cast<uint64_t>(key.phase));
  h = MixHash64(h, static_cast<uint64_t>(key.cpu));
  h = MixHash64(h, static_cast<uint64_t>(key.mips_isa));
  h = MixHash64(h, (key.target_64bit ? 1ULL : 0ULL) | (key.target_float64 ? 2ULL : 0ULL) |
                       (key.frame_pointer_needed ? 4ULL : 0ULL) |
                       (key.disable_pending_flush_cap ? 8ULL : 0ULL));
  h = MixHash64(h, static_cast<uint64_t>(key.max_reg_num));
  h = MixHash64(h, block.size());
  for (const Insn& insn : block) {
    HashPatternAndNotes(insn.pn, &h);
    h = MixHash64(h, static_cast<uint64_t>(insn.luid));
    h = MixHash64(h, static_cast<uint64_t>(insn.kind));
    h = MixHash64(h, (insn.is_const_call ? 1ULL : 0ULL) | (insn.setjmp_follows ? 2ULL : 0ULL) |
                         (insn.created_by_sched1_split ? 4ULL : 0ULL));
    for (RtlLoopNoteKind lk : insn.leading_loop_notes) {
      h = MixHash64(h, static_cast<uint64_t>(lk));
    }
    h = MixHash64(h, insn.prefix_flow_links.size());
    for (const Insn::PrefixFlowLink& pl : insn.prefix_flow_links) {
      h = MixHash64(h, static_cast<uint64_t>(pl.prefix_idx));
      h = MixHash64(h, static_cast<uint64_t>(pl.def_reg));
      HashPatternAndNotes(pl.pn, &h);
    }
  }
  h = MixHash64(h, key.live_at_end.size());
  for (int r : key.live_at_end) {
    h = MixHash64(h, static_cast<uint64_t>(r));
  }
  for (const auto& [r, v] : key.reg_n_sets) {
    h = MixHash64(h, (static_cast<uint64_t>(r) << 32) ^ static_cast<uint32_t>(v));
  }
  for (int r : key.reg_crosses_call) {
    h = MixHash64(h, static_cast<uint64_t>(r) ^ 0x33cc33ccULL);
  }
  for (const auto& [r, expr] : key.reg_known_value) {
    h = MixHash64(h, static_cast<uint64_t>(r));
    HashRtlExpr(expr, &h);
  }
  for (int r : key.reg_known_equiv_p) {
    h = MixHash64(h, static_cast<uint64_t>(r) ^ 0x55aa55aaULL);
  }
  *hash_out = h;
  return key;
}

template <typename ValueT, bool kRequireSecondHit = false>
struct ExactBlockMemoCache {
  static constexpr size_t kNumSets = 1024;
  static constexpr size_t kWays = 4;
  static constexpr size_t kAdmissionSlots = 4096;
  struct Entry {
    bool valid = false;
    uint64_t hash = 0;
    ValueT value{};
    IsAchievableFactsKey facts;
    std::vector<Insn> block;
  };
  struct Set {
    std::array<Entry, kWays> ways{};
    size_t next_evict = 0;
  };
  std::array<Set, kNumSets> sets{};
  std::array<uint64_t, kAdmissionSlots> seen_hashes{};

  const ValueT* Lookup(uint64_t hash, absl::Span<const Insn> block,
                       const IsAchievableFactsKey& facts) const {
    const Set& s = sets[hash & (kNumSets - 1)];
    for (const Entry& e : s.ways) {
      if (!e.valid || e.hash != hash || e.block.size() != block.size() || !(e.facts == facts)) {
        continue;
      }
      bool same = true;
      for (size_t i = 0; i < block.size(); ++i) {
        if (!SameSchedInsn(e.block[i], block[i])) {
          same = false;
          break;
        }
      }
      if (same) {
        return &e.value;
      }
    }
    return nullptr;
  }

  void Insert(uint64_t hash, absl::Span<const Insn> block, IsAchievableFactsKey facts,
              ValueT value) {
    if constexpr (kRequireSecondHit) {
      // Deterministic 2-hit admission avoids deep-copying large `Insn` ASTs
      // into the memo table on one-off blocks that never repeat.
      const uint64_t tag = (hash == 0) ? 1ULL : hash;
      uint64_t& slot = seen_hashes[hash & (kAdmissionSlots - 1)];
      if (slot != tag) {
        slot = tag;
        return;
      }
    }
    Set& s = sets[hash & (kNumSets - 1)];
    Entry* target = nullptr;
    for (Entry& e : s.ways) {
      if (!e.valid) {
        target = &e;
        break;
      }
    }
    if (target == nullptr) {
      target = &s.ways[s.next_evict];
      s.next_evict = (s.next_evict + 1) & (kWays - 1);
    }
    target->valid = true;
    target->hash = hash;
    target->value = std::move(value);
    target->facts = std::move(facts);
    target->block.assign(block.begin(), block.end());
  }

  void Clear() {
    for (Set& s : sets) {
      for (Entry& e : s.ways) {
        e.valid = false;
        e.facts = {};
        e.block.clear();
        e.value = {};
      }
      s.next_evict = 0;
    }
    seen_hashes.fill(0);
  }
};

ExactBlockMemoCache<bool, /*kRequireSecondHit=*/false>& ThreadLocalIsAchievableCache() {
  thread_local ExactBlockMemoCache<bool, /*kRequireSecondHit=*/false> cache;
  return cache;
}

ExactBlockMemoCache<detail::ForcedReplayResult, /*kRequireSecondHit=*/true>&
ThreadLocalForcedReplayCache() {
  thread_local ExactBlockMemoCache<detail::ForcedReplayResult, /*kRequireSecondHit=*/true> cache;
  return cache;
}

bool ComputeIsAchievableUncached(absl::Span<const Insn> block, const RegFacts& facts,
                                 const MachineModel& mm, Phase phase,
                                 const absl::btree_set<int>& live_at_end) {
  auto check_expanded = [&](const std::vector<Insn>& expanded, const RegFacts& expanded_facts,
                            const std::vector<int>& exp_to_orig) -> bool {
    auto is_expanded_invertible = [&](absl::Span<const Insn> cand) -> bool {
      if (InvertBlockOrder(cand, expanded_facts, mm, phase, live_at_end).has_value()) {
        return true;
      }
      if (phase == Phase::kSched1 && cand.size() > 16) {
        const std::vector<int> canonical_pref =
            BuildCanonicalPreSched1PreferenceOrder(cand, /*block_idx=*/1, expanded_facts, mm);
        if (!canonical_pref.empty() &&
            InvertBlockOrderImpl(cand, expanded_facts, mm, phase, live_at_end, canonical_pref,
                                 /*preferred_adjacent=*/{},
                                 /*allow_prologue_pref_fallback=*/false,
                                 /*allow_unseeded_fallback=*/false)
                .has_value()) {
          return true;
        }
      }
      return false;
    };
    if (is_expanded_invertible(expanded)) {
      return true;
    }
    // `sched.c:4803-4818` deletes the no-op `(set (reg:DI r) (reg:DI r))`
    // `REG_RETVAL` insn before `sched2`, so its relative position among
    // independent insns scheduled after the last extend subword set and before
    // `r`'s first consumer is unobservable post-reload (`sched.c:schedule_block`).
    // If `Schedule(expanded, kSched1)` (or constrained `ScheduleClosestSched1Order`
    // when real insns require a non-identity pre-`sched1` LUID order) preserves
    // every real insn in order and only shifts synthetic `REG_RETVAL` insns,
    // verify that exact placement.
    auto check_shifted_order = [&](const std::vector<int>& order) -> bool {
      if (order.size() != expanded.size()) {
        return false;
      }
      int next_real = 0;
      for (int idx : order) {
        if (exp_to_orig[static_cast<size_t>(idx)] >= 0) {
          if (exp_to_orig[static_cast<size_t>(idx)] != next_real++) {
            return false;
          }
        }
      }
      if (next_real != static_cast<int>(block.size())) {
        return false;
      }
      std::vector<Insn> repos;
      repos.reserve(expanded.size());
      for (int idx : order) {
        Insn copy = expanded[static_cast<size_t>(idx)];
        copy.luid = static_cast<int>(repos.size());
        repos.push_back(std::move(copy));
      }
      return is_expanded_invertible(repos);
    };
    const DepGraph g_s1 = Analyze(expanded, expanded_facts, mm, phase);
    const ScheduleResult s1_res = Schedule(expanded, g_s1, expanded_facts, mm, phase, live_at_end);
    if (check_shifted_order(s1_res.order)) {
      return true;
    }
    if (phase == Phase::kSched1) {
      const std::vector<int> closest =
          detail::ScheduleClosestSched1Order(expanded, expanded_facts, mm, live_at_end);
      if (check_shifted_order(closest)) {
        return true;
      }
    }
    return false;
  };
  if (phase == Phase::kSched1) {
    std::vector<Insn> expanded;
    RegFacts expanded_facts;
    std::vector<int> exp_to_orig;
    if (TryExpandUnpairedNoConflictRetvalForSched1(block, facts, &expanded, &expanded_facts,
                                                   &exp_to_orig,
                                                   /*include_disjoint_extends=*/false)) {
      return check_expanded(expanded, expanded_facts, exp_to_orig);
    }
  }
  if (InvertBlockOrderImpl(block, facts, mm, phase, live_at_end, /*preferred_order=*/{},
                           /*preferred_adjacent=*/{},
                           /*allow_prologue_pref_fallback=*/(phase == Phase::kSched2))
          .has_value()) {
    return true;
  }
  // On large `Phase::kSched1` blocks where unguided conflict-driven BFS exhausts
  // `kMaxConflictRefinements` (e.g., hoisted multi-load chains interleaved with
  // `> 32`-MEM-op chains under `sched.c:1740, 1748`), retry with the canonical
  // sink-anchored pre-`sched1` preference order; every returned preimage is
  // still exact-verified by `VerifyCandidateOrder` (`sched.c:schedule_block`).
  if (phase == Phase::kSched1 && block.size() > 16) {
    const std::vector<int> canonical_pref =
        BuildCanonicalPreSched1PreferenceOrder(block, /*block_idx=*/1, facts, mm);
    if (!canonical_pref.empty() &&
        InvertBlockOrderImpl(block, facts, mm, phase, live_at_end, canonical_pref,
                             /*preferred_adjacent=*/{}, /*allow_prologue_pref_fallback=*/false,
                             /*allow_unseeded_fallback=*/false)
            .has_value()) {
      return true;
    }
  }
  if (phase == Phase::kSched1) {
    std::vector<Insn> expanded;
    RegFacts expanded_facts;
    std::vector<int> exp_to_orig;
    if (TryExpandUnpairedNoConflictRetvalForSched1(block, facts, &expanded, &expanded_facts,
                                                   &exp_to_orig,
                                                   /*include_disjoint_extends=*/true)) {
      return check_expanded(expanded, expanded_facts, exp_to_orig);
    }
  }
  return false;
}

}  // namespace

void ClearIsAchievableCache() {
  ThreadLocalIsAchievableCache().Clear();
  ThreadLocalForcedReplayCache().Clear();
}

namespace detail {

ForcedReplayResult AnalyzeAndRunForcedReplayCached(absl::Span<const Insn> block,
                                                   const RegFacts& facts, const MachineModel& mm,
                                                   Phase phase,
                                                   const absl::btree_set<int>& live_at_end,
                                                   bool disable_pending_flush_cap) {
  auto compute = [&]() -> ForcedReplayResult {
    const DepGraph g = disable_pending_flush_cap
                           ? AnalyzeWithoutPendingListFlushCap(block, facts, mm, phase)
                           : Analyze(block, facts, mm, phase);
    return RunForcedReplay(block, g, facts, mm, phase, live_at_end,
                           /*continue_on_conflict=*/false);
  };
  if (block.size() <= 4) {
    return compute();
  }
  uint64_t hash = 0;
  IsAchievableFactsKey facts_key = BuildIsAchievableFactsKey(block, facts, mm, phase, live_at_end,
                                                             disable_pending_flush_cap, &hash);
  auto& cache = ThreadLocalForcedReplayCache();
  if (const ForcedReplayResult* hit = cache.Lookup(hash, block, facts_key); hit != nullptr) {
    return *hit;
  }
  ForcedReplayResult res = compute();
  cache.Insert(hash, block, std::move(facts_key), res);
  return res;
}

}  // namespace detail

bool IsAchievable(absl::Span<const Insn> block, const RegFacts& facts, const MachineModel& mm,
                  Phase phase, const absl::btree_set<int>& live_at_end) {
  if (block.size() <= 4) {
    return ComputeIsAchievableUncached(block, facts, mm, phase, live_at_end);
  }
  uint64_t hash = 0;
  IsAchievableFactsKey facts_key = BuildIsAchievableFactsKey(
      block, facts, mm, phase, live_at_end, /*disable_pending_flush_cap=*/false, &hash);
  auto& cache = ThreadLocalIsAchievableCache();
  if (const bool* hit = cache.Lookup(hash, block, facts_key); hit != nullptr) {
    return *hit;
  }
  const bool result = ComputeIsAchievableUncached(block, facts, mm, phase, live_at_end);
  cache.Insert(hash, block, std::move(facts_key), result);
  return result;
}

namespace {

Insn::Kind ClassifyModelInsnKind(const RtlExpr& pat) {
  auto is_call_expr = [](const RtlExpr& e) {
    return e.op == RtlOp::kCall || (e.op == RtlOp::kSet && e.SetSrc().op == RtlOp::kCall);
  };
  // `config/mips/mips.md:5928-5941` (`return` / `return_internal`),
  // `emit-rtl.c:2709` (`emit_jump_insn`), `flow.c:447-452`: `(return)` and
  // `(parallel [(return) (use (reg:SI 31))])` are `JUMP_INSN`s.
  auto is_jump_expr = [](const RtlExpr& e) {
    return e.op == RtlOp::kReturn || (e.op == RtlOp::kSet && e.SetDest().op == RtlOp::kPc);
  };
  if (is_call_expr(pat)) {
    return Insn::Kind::kCall;
  }
  if (is_jump_expr(pat)) {
    return Insn::Kind::kJump;
  }
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : pat.children) {
      if (is_call_expr(ch)) {
        return Insn::Kind::kCall;
      }
      if (is_jump_expr(ch)) {
        return Insn::Kind::kJump;
      }
    }
  }
  return Insn::Kind::kInsn;
}

ParsedSchedRegion ParseBlockForSchedModelImpl(
    const RtlBasicBlock& blk, const absl::Span<const RtlPatternAndNotes>* pre_parsed,
    size_t block_idx, Phase phase) {
  ParsedSchedRegion region;
  struct RawEntry {
    bool is_note = false;
    RtlLoopNoteKind note_kind = RtlLoopNoteKind::kLoopBeg;
    Insn insn;
    size_t orig_idx = 0;
  };
  const bool use_pre_parsed =
      (pre_parsed != nullptr && pre_parsed->size() == blk.instructions.size());
  std::vector<RawEntry> entries;
  entries.reserve(blk.instructions.size());
  std::vector<LibcallScopeEntry> open_libcall_is_const_call;
  for (size_t i = 0; i < blk.instructions.size(); ++i) {
    RawEntry e;
    e.orig_idx = i;
    std::optional<RtlLoopNoteKind> nk = ParseRtlLoopNoteKind(blk.instructions[i]);
    if (!nk.has_value() && use_pre_parsed) {
      if (i < blk.rtl_insns.size() && blk.rtl_insns[i].loop_note_kind.has_value()) {
        nk = blk.rtl_insns[i].loop_note_kind;
      } else if ((*pre_parsed)[i].pattern.op == RtlOp::kNote) {
        if (!(*pre_parsed)[i].pattern.str_val.empty()) {
          nk = ParseRtlLoopNoteKind((*pre_parsed)[i].pattern.str_val);
        } else if (!(*pre_parsed)[i].pattern.generic_items.empty()) {
          nk = ParseRtlLoopNoteKind((*pre_parsed)[i].pattern.generic_items[0].text);
        }
      }
    }
    if (nk.has_value()) {
      e.is_note = true;
      e.note_kind = *nk;
      entries.push_back(std::move(e));
      continue;
    }
    if (use_pre_parsed) {
      e.insn.pn = (*pre_parsed)[i];
    } else {
      auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        region.valid = false;
        return region;
      }
      e.insn.pn = std::move(*parsed);
    }
    if (i < blk.rtl_insns.size() && blk.rtl_insns[i].has_explicit_call_fusage &&
        !e.insn.pn.has_explicit_call_fusage) {
      e.insn.pn.has_explicit_call_fusage = true;
      e.insn.pn.call_fusage = blk.rtl_insns[i].call_fusage;
    }
    e.insn.kind = ClassifyModelInsnKind(e.insn.pn.pattern);
    UpdateConstCallAndLibcallStack(&e.insn, &open_libcall_is_const_call);
    entries.push_back(std::move(e));
  }

  size_t head = 0;
  size_t tail = entries.size();
  // Strip trailing notes BEFORE block-0 param-copy skip (`flow.c:468-472`, `sched.c:3197`).
  while (tail > head && entries[tail - 1].is_note) {
    region.suffix_orig_indices.push_back(entries[tail - 1].orig_idx);
    --tail;
  }
  std::reverse(region.suffix_orig_indices.begin(), region.suffix_orig_indices.end());

  if (phase == Phase::kSched1 && block_idx == 0) {
    // Mirrors `sched.c:3197-3214` + `combine.c` `NOTE_INSN_DELETED` stop before narrow
    // `QI`/`HI` `$a0-$a3` parameter copies (`gcc_context.cc:3094-3119`).
    absl::btree_set<int> word_copied_args;
    while (head + 1 < tail && !entries[head].is_note &&
           entries[head].insn.kind == Insn::Kind::kInsn &&
           entries[head].insn.pn.pattern.op == RtlOp::kSet &&
           entries[head].insn.pn.pattern.children.size() >= 2) {
      const RtlExpr& pat = entries[head].insn.pn.pattern;
      const RtlExpr* src = &pat.SetSrc();
      while ((src->op == RtlOp::kSubreg || src->op == RtlOp::kSignExtend ||
              src->op == RtlOp::kZeroExtend || src->op == RtlOp::kSignExtract ||
              src->op == RtlOp::kZeroExtract) &&
             !src->children.empty()) {
        src = &src->children[0];
      }
      if (src->op != RtlOp::kReg || src->RegNo() >= kMipsFirstPseudoRegister) {
        break;
      }
      if (pat.SetDest().op == RtlOp::kReg && pat.SetSrc().op == RtlOp::kReg) {
        const RtlExpr& dst = pat.SetDest();
        const RtlExpr& s = pat.SetSrc();
        const int sr = s.RegNo();
        if ((s.mode == RtlMachineMode::kSi || s.mode == RtlMachineMode::kDi) &&
            sr >= kMipsArgRegFirst && sr <= kMipsArgRegLast) {
          word_copied_args.insert(sr);
        } else if ((dst.mode == RtlMachineMode::kQi || dst.mode == RtlMachineMode::kHi) &&
                   (s.mode == RtlMachineMode::kQi || s.mode == RtlMachineMode::kHi) &&
                   sr >= kMipsArgRegFirst && sr <= kMipsArgRegLast &&
                   !word_copied_args.contains(sr)) {
          break;
        }
      }
      region.prefix_orig_indices.push_back(entries[head].orig_idx);
      ++head;
    }
  }
  while (head < tail && entries[head].is_note) {
    region.prefix_orig_indices.push_back(entries[head].orig_idx);
    ++head;
  }

  std::vector<RtlLoopNoteKind> pending_barriers;
  int luid = 0;
  for (size_t i = head; i < tail; ++i) {
    if (entries[i].is_note) {
      const RtlLoopNoteKind nk = entries[i].note_kind;
      if (nk == RtlLoopNoteKind::kLoopBeg || nk == RtlLoopNoteKind::kLoopEnd) {
        pending_barriers.push_back(nk);
        region.has_mid_block_loop_barrier = true;
      } else {
        region.region_note_list.push_back(nk);
      }
      ++luid;
      continue;
    }
    Insn cur = std::move(entries[i].insn);
    cur.luid = luid++;
    cur.leading_loop_notes = std::move(pending_barriers);
    pending_barriers.clear();
    region.sched_block.push_back(std::move(cur));
    region.sched_orig_indices.push_back(entries[i].orig_idx);
  }

  // `flow.c:2076-2092`, `sched.c:1451-1497, 3191-3215`: attach each block-0
  // skipped parameter-copy prefix definition reaching the end of the prefix
  // onto every `sched_block` reader of `def_reg` so `ListScheduler` can bind
  // exact first-reader `LOG_LINKS` dynamically in candidate order.
  if (phase == Phase::kSched1 && block_idx == 0 && head > 0 && !region.sched_block.empty()) {
    std::vector<Insn> prefix_insns;
    prefix_insns.reserve(head);
    for (size_t p = 0; p < head; ++p) {
      if (!entries[p].is_note) {
        prefix_insns.push_back(entries[p].insn);
      }
    }
    AttachBlock0PrefixFlowLinks(prefix_insns, &region.sched_block);
  }
  return region;
}

}  // namespace

ParsedSchedRegion ParseBlockForSchedModel(const RtlBasicBlock& blk, size_t block_idx, Phase phase) {
  return ParseBlockForSchedModelImpl(blk, /*pre_parsed=*/nullptr, block_idx, phase);
}

ParsedSchedRegion ParseBlockForSchedModelFromParsed(const RtlBasicBlock& blk,
                                                    absl::Span<const RtlPatternAndNotes> parsed_blk,
                                                    size_t block_idx, Phase phase) {
  return ParseBlockForSchedModelImpl(blk, &parsed_blk, block_idx, phase);
}

}  // namespace rom_nom_nom::lifter::sched_model
