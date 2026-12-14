#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "core/rtl_expr.h"
#include "lifter/combine_model.h"
#include "lifter/mips_reg_alloc_common.h"

namespace rom_nom_nom::lifter::combine_model {
namespace {

inline constexpr int kStackPointerRegnum = 29;

RtlExpr MakeClobberZero(RtlMachineMode mode) {
  RtlExpr clob = RtlExpr::MakeClobber(RtlExpr::MakeConstInt(0));
  clob.mode = (mode == RtlMachineMode::kVoid) ? RtlMachineMode::kNone : mode;
  return clob;
}

bool IsClobberZero(const RtlExpr& expr) {
  return expr.op == RtlOp::kClobber && !expr.children.empty() &&
         expr.children[0].op == RtlOp::kConstInt && expr.children[0].int_val == 0;
}

bool IsConstIntVal(const RtlExpr& expr, int64_t val) {
  return expr.op == RtlOp::kConstInt &&
         static_cast<HostWideInt>(expr.int_val) == static_cast<HostWideInt>(val);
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

RtlExpr MakeCompareExpr(RtlMachineMode mode, std::string raw_mode, RtlExpr op0, RtlExpr op1) {
  RtlExpr cmp;
  cmp.op = RtlOp::kUnknown;
  cmp.raw_op = "compare";
  cmp.mode = mode;
  cmp.raw_mode = std::move(raw_mode);
  cmp.children.push_back(std::move(op0));
  cmp.children.push_back(std::move(op1));
  cmp.generic_items.push_back(
      RtlExpr::GenericItem{.kind = RtlExpr::GenericItem::Kind::kChildExpr, .child_index = 0});
  cmp.generic_items.push_back(
      RtlExpr::GenericItem{.kind = RtlExpr::GenericItem::Kind::kChildExpr, .child_index = 1});
  return cmp;
}

// Mirrors `config/mips/mips.h:3032-3035` (`SELECT_CC_MODE`).
std::pair<RtlMachineMode, std::string> SelectCcModeMips(RtlOp op, const RtlExpr& x) {
  if (!IsFloatModeForCombine(x.mode)) {
    return {RtlMachineMode::kSi, ""};
  }
  if (op == RtlOp::kNe) {
    return {RtlMachineMode::kUnknown, "CC_REV_FP"};
  }
  return {RtlMachineMode::kUnknown, "CC_FP"};
}

bool SameModeInfo(RtlMachineMode m1, std::string_view raw1, RtlMachineMode m2,
                  std::string_view raw2) {
  return m1 == m2 && (m1 != RtlMachineMode::kUnknown || raw1 == raw2);
}

// Mirrors `combine.c:4235-4356`: simplify `(set dest (compare op0 op1))` by
// finding the single intra-block user of `dest`, applying `SimplifyComparison`
// + `SELECT_CC_MODE`, and recording transactional `other_insn` edits in
// `stream_ctx`. Returns true when the `COMPARE` branch handled `src`.
bool SimplifySetCompare(RtlExpr* dest_ptr, RtlExpr* src_ptr, const CombineValueState& state,
                        const CombineTargetConfig& cfg, CombineStreamContext* stream_ctx) {
  RtlExpr& dest = *dest_ptr;
  RtlExpr& src = *src_ptr;
  if (!IsCompareOp(src) || src.children.size() != 2 || stream_ctx == nullptr) {
    return false;
  }
  int other_idx = -1;
  RtlExpr* existing_pending =
      stream_ctx->pending_other_pat.has_value() ? &*stream_ctx->pending_other_pat : nullptr;
  RtlExpr* probe_use = FindSingleUse(dest, stream_ctx->insns, stream_ctx->subst_insn_idx, cfg,
                                     &other_idx, stream_ctx->other_insn_idx, existing_pending);
  if (probe_use == nullptr ||
      (stream_ctx->other_insn_idx >= 0 && other_idx != stream_ctx->other_insn_idx) ||
      RtxClassOf(probe_use->op) != '<' || probe_use->children.size() != 2 ||
      !RtxEqualP(probe_use->children[0], dest)) {
    return false;
  }

  // Work on a transactional copy of `other_insn`'s pattern so rollback never
  // mutates `stream_ctx->insns[other_idx]` until `TryCombine` commits.
  RtlExpr working_other = (stream_ctx->other_insn_idx == other_idx && existing_pending != nullptr)
                              ? *existing_pending
                              : stream_ctx->insns[other_idx].pattern;
  RtlExpr* cc_use = FindSingleUse(dest, stream_ctx->insns, stream_ctx->subst_insn_idx, cfg, nullptr,
                                  other_idx, &working_other);
  if (cc_use == nullptr || RtxClassOf(cc_use->op) != '<' || cc_use->children.size() != 2) {
    return false;
  }

  const RtlOp old_code = cc_use->op;
  RtlExpr op0 = src.children[0];
  RtlExpr op1 = src.children[1];
  const RtlOp new_code = SimplifyComparison(old_code, &op0, &op1, state, cfg);
  const auto [cmp_mode, cmp_raw] = SelectCcModeMips(new_code, op0);
  bool other_changed = false;

  if (!SameModeInfo(cmp_mode, cmp_raw, dest.mode, dest.raw_mode) && dest.op == RtlOp::kReg) {
    const int regno = dest.RegNo();
    const auto sets_it = state.reg_n_sets.find(regno);
    const bool single_non_user =
        sets_it != state.reg_n_sets.end() && sets_it->second == 1 && !dest.flags.volatil;
    if (regno < kFirstPseudoRegister || single_non_user) {
      RtlExpr new_dest = RtlExpr::MakeReg(cmp_mode, regno);
      new_dest.raw_mode = cmp_raw;
      if (regno >= kFirstPseudoRegister) {
        stream_ctx->pending_regno_reg_rtx[regno] = new_dest;
      }
      dest = new_dest;
      cc_use->children[0] = new_dest;
      other_changed = true;
    }
  }

  if (new_code != old_code) {
    // Mirrors `combine.c:4297-4298`: `gen_rtx_combine` (no extra simplification).
    *cc_use = RtlExpr::MakeBinary(new_code, cc_use->mode, dest, RtlExpr::MakeConstInt(0));
    if (((old_code == RtlOp::kNe && new_code == RtlOp::kEq) ||
         (old_code == RtlOp::kEq && new_code == RtlOp::kNe)) &&
        !other_changed && IsConstIntVal(op1, 0) && ModeBitSize(op0.mode) <= kHostBitsPerWideInt) {
      const UHostWideInt mask = state.NonzeroBits(op0, op0.mode, cfg);
      if (ExactLog2U32(mask) >= 0) {
        const RecognizedInsn rec = RecogMipsInsnForCombine(working_other, cfg);
        if (rec.insn_code < 0) {
          cc_use->op = old_code;
          other_idx = -1;
          op0 = GenBinaryCombine(RtlOp::kXor, op0.mode, op0,
                                 RtlExpr::MakeConstInt(static_cast<HostWideInt>(mask)));
        }
      }
    }
    other_changed = true;
  }

  if (other_changed) {
    stream_ctx->other_insn_idx = other_idx;
    if (other_idx >= 0) {
      stream_ctx->pending_other_pat = std::move(working_other);
    } else {
      stream_ctx->pending_other_pat.reset();
    }
  }

  if (!IsCompareOp(src) || !SameModeInfo(src.mode, src.raw_mode, cmp_mode, cmp_raw)) {
    src = MakeCompareExpr(cmp_mode, cmp_raw, std::move(op0), std::move(op1));
  } else {
    src.children[0] = std::move(op0);
    src.children[1] = std::move(op1);
  }
  return true;
}

int GetPosFromMask(UHostWideInt m, int* plen) {
  const int pos = ExactLog2U32(m & (UHostWideInt{0} - m));
  if (pos < 0) {
    return -1;
  }
  *plen = ExactLog2U32((m >> pos) + 1U);
  if (*plen <= 0) {
    return -1;
  }
  return pos;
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

bool IsSimpleOperandOrSubreg(const RtlExpr& e) {
  return RtxClassOf(e.op) == 'o' ||
         (e.op == RtlOp::kSubreg && !e.children.empty() && RtxClassOf(e.children[0].op) == 'o');
}

bool RegMentionedInExpr(const RtlExpr& reg, const RtlExpr& expr) {
  if (RtxEqualP(reg, expr)) {
    return true;
  }
  for (const RtlExpr& ch : expr.children) {
    if (RegMentionedInExpr(reg, ch)) {
      return true;
    }
  }
  return false;
}

// Mirrors `combine.c:2794-2797` (`COMBINE_RTX_EQUAL_P`).
bool CombineRtxEqualP(const RtlExpr& a, const RtlExpr& b) {
  if (a.op == RtlOp::kReg && b.op == RtlOp::kReg) {
    return a.RegNo() == b.RegNo() && a.mode == b.mode && a.raw_mode == b.raw_mode;
  }
  return RtxEqualP(a, b);
}

bool IsCcMode(const RtlExpr& expr) {
  return expr.mode == RtlMachineMode::kCc || IsCcFpMode(expr) || IsCcRevFpMode(expr);
}

bool ComparisonDominatesP(RtlOp c1, RtlOp c2) {
  if (c1 == c2) {
    return true;
  }
  switch (c1) {
    case RtlOp::kEq:
      return c2 == RtlOp::kLe || c2 == RtlOp::kLeu || c2 == RtlOp::kGe || c2 == RtlOp::kGeu;
    case RtlOp::kLt:
      return c2 == RtlOp::kLe || c2 == RtlOp::kNe;
    case RtlOp::kGt:
      return c2 == RtlOp::kGe || c2 == RtlOp::kNe;
    case RtlOp::kLtu:
      return c2 == RtlOp::kLeu || c2 == RtlOp::kNe;
    case RtlOp::kGtu:
      return c2 == RtlOp::kGeu || c2 == RtlOp::kNe;
    default:
      return false;
  }
}

// Mirrors `combine.c:6366-6446` (`known_cond`).
RtlExpr KnownCond(const RtlExpr& x_in, RtlOp cond, const RtlExpr& reg, const RtlExpr& val) {
  if (IsSideEffectsP(x_in)) {
    return x_in;
  }
  RtlExpr x = x_in;
  if (cond == RtlOp::kEq && RtxEqualP(x, reg)) {
    return val;
  }
  const RtlOp code = x.op;
  // Verbatim `combine.c:6385-6393`: `(abs reg)` with known sign against 0.
  if (code == RtlOp::kAbs && !x.children.empty() && RtxEqualP(x.children[0], reg) &&
      IsConstIntVal(val, 0)) {
    if (cond == RtlOp::kGe || cond == RtlOp::kGt || cond == RtlOp::kEq) {
      return x.children[0];
    }
    if (cond == RtlOp::kLt || cond == RtlOp::kLe) {
      return GenUnaryCombine(RtlOp::kNeg, x.children[0].mode, x.children[0].mode, x.children[0]);
    }
  } else if ((RtxClassOf(code) == '<' || code == RtlOp::kSmax || code == RtlOp::kSmin ||
              code == RtlOp::kUmax || code == RtlOp::kUmin) &&
             x.children.size() == 2) {
    RtlOp c = cond;
    const RtlExpr* r = &reg;
    const RtlExpr* v = &val;
    if (RtxEqualP(x.children[0], *v)) {
      c = SwapCondition(c);
      std::swap(r, v);
    }
    if (RtxEqualP(x.children[0], *r) && RtxEqualP(x.children[1], *v)) {
      if (RtxClassOf(code) == '<') {
        if (ComparisonDominatesP(c, code)) {
          return RtlExpr::MakeConstInt(1);
        }
        if (ComparisonDominatesP(c, ReverseCondition(code))) {
          return RtlExpr::MakeConstInt(0);
        }
        return x;
      }
      const bool unsignedp = (code == RtlOp::kUmin || code == RtlOp::kUmax);
      if (code == RtlOp::kSmax || code == RtlOp::kUmax) {
        c = ReverseCondition(c);
      }
      if ((c == RtlOp::kGe || c == RtlOp::kGt) && !unsignedp) {
        return x.children[1];
      }
      if ((c == RtlOp::kLe || c == RtlOp::kLt) && !unsignedp) {
        return x.children[0];
      }
      if ((c == RtlOp::kGeu || c == RtlOp::kGtu) && unsignedp) {
        return x.children[1];
      }
      if ((c == RtlOp::kLeu || c == RtlOp::kLtu) && unsignedp) {
        return x.children[0];
      }
    }
  }
  for (RtlExpr& ch : x.children) {
    ch = KnownCond(ch, cond, reg, val);
  }
  return x;
}

// Mirrors `combine.c:6193-6355` (`if_then_else_cond`), preserving the exact
// `if / else if` dispatch order so binary/comparison/COMPARE ops never fall
// through to the `num_sign_bit_copies` / `nonzero_bits` leaf clauses.
std::optional<RtlExpr> IfThenElseCond(const RtlExpr& x, RtlExpr* ptrue, RtlExpr* pfalse,
                                      const CombineValueState& state,
                                      const CombineTargetConfig& cfg) {
  const RtlMachineMode mode = x.mode;
  const RtlOp code = x.op;
  const char cls = RtxClassOf(code);
  const int size = ModeBitSize(mode);
  RtlExpr t0;
  RtlExpr f0;
  std::optional<RtlExpr> cond0;

  if (cls == '1' && x.children.size() == 1 &&
      (cond0 = IfThenElseCond(x.children[0], &t0, &f0, state, cfg)).has_value()) {
    *ptrue = GenUnaryCombine(code, mode, x.children[0].mode, t0);
    *pfalse = GenUnaryCombine(code, mode, x.children[0].mode, f0);
    return cond0;
  } else if (IsCompareOp(x)) {
    // Do nothing (`combine.c:6215`).
  } else if ((cls == '2' || cls == 'c' || cls == '<') && x.children.size() == 2) {
    RtlExpr t1;
    RtlExpr f1;
    cond0 = IfThenElseCond(x.children[0], &t0, &f0, state, cfg);
    const std::optional<RtlExpr> cond1 = IfThenElseCond(x.children[1], &t1, &f1, state, cfg);
    if ((cond0.has_value() || cond1.has_value()) &&
        !(cond0.has_value() && cond1.has_value() && !RtxEqualP(*cond0, *cond1))) {
      *ptrue = GenBinaryCombine(code, mode, t0, t1);
      *pfalse = GenBinaryCombine(code, mode, f0, f1);
      return cond0.has_value() ? cond0 : cond1;
    }
    // `combine.c:6240-6295` (`STORE_FLAG_VALUE == 1`).
    if ((code == RtlOp::kPlus || code == RtlOp::kIor || code == RtlOp::kXor ||
         code == RtlOp::kMinus || code == RtlOp::kUmax || code == RtlOp::kMult ||
         code == RtlOp::kAnd || code == RtlOp::kUmin) &&
        x.children[0].op == RtlOp::kMult && x.children[1].op == RtlOp::kMult &&
        x.children[0].children.size() == 2 && x.children[1].children.size() == 2 &&
        !IsSideEffectsP(x)) {
      const RtlExpr& c0 = x.children[0].children[0];
      const RtlExpr& c1 = x.children[1].children[0];
      if (RtxClassOf(c0.op) == '<' && RtxClassOf(c1.op) == '<' && c0.children.size() == 2 &&
          c1.children.size() == 2 && ReversibleComparisonP(c1) &&
          ((c0.op == ReverseCondition(c1.op) && RtxEqualP(c0.children[0], c1.children[0]) &&
            RtxEqualP(c0.children[1], c1.children[1])) ||
           (SwapCondition(c0.op) == ReverseCondition(c1.op) &&
            RtxEqualP(c0.children[0], c1.children[1]) &&
            RtxEqualP(c0.children[1], c1.children[0])))) {
        if (code == RtlOp::kMult || code == RtlOp::kAnd || code == RtlOp::kUmin) {
          *ptrue = RtlExpr::MakeConstInt(0);
          *pfalse = RtlExpr::MakeConstInt(0);
        } else {
          const RtlExpr& op1_arm = x.children[1].children[1];
          *ptrue = GenBinaryCombine(RtlOp::kMult, mode, x.children[0].children[1],
                                    RtlExpr::MakeConstInt(1));
          *pfalse = GenBinaryCombine(
              RtlOp::kMult, mode,
              code == RtlOp::kMinus ? GenUnaryCombine(RtlOp::kNeg, mode, mode, op1_arm) : op1_arm,
              RtlExpr::MakeConstInt(1));
        }
        return c0;
      }
    }
  } else if (code == RtlOp::kIfThenElse && x.children.size() == 3) {
    if (x.children[0].op == RtlOp::kNe && x.children[0].children.size() == 2 &&
        IsConstIntVal(x.children[0].children[1], 0)) {
      *ptrue = x.children[1];
      *pfalse = x.children[2];
      return x.children[0].children[0];
    }
    if (x.children[0].op == RtlOp::kEq && x.children[0].children.size() == 2 &&
        IsConstIntVal(x.children[0].children[1], 0)) {
      *ptrue = x.children[2];
      *pfalse = x.children[1];
      return x.children[0].children[0];
    }
    *ptrue = x.children[1];
    *pfalse = x.children[2];
    return x.children[0];
  } else if (code == RtlOp::kSubreg && !x.children.empty() && IsIntModeForCombine(mode) &&
             IsIntModeForCombine(x.children[0].mode) &&
             ModeByteSizeForCombine(mode) <= ModeByteSizeForCombine(x.children[0].mode) &&
             (cond0 = IfThenElseCond(x.children[0], &t0, &f0, state, cfg)).has_value()) {
    *ptrue = ForceToMode(t0, mode, ModeMask32(mode), nullptr, false, state, cfg);
    *pfalse = ForceToMode(f0, mode, ModeMask32(mode), nullptr, false, state, cfg);
    return cond0;
  } else if (IsConstantP(x) ||
             ((cond0 = state.GetLastValue(x, cfg)).has_value() && IsConstantP(*cond0))) {
    // Do nothing (`combine.c:6333-6335`).
  } else if (size > 0 && size <= kHostBitsPerWideInt &&
             state.NumSignBitCopies(x, mode, cfg) == size) {
    *ptrue = RtlExpr::MakeConstInt(-1);
    *pfalse = RtlExpr::MakeConstInt(0);
    return x;
  } else if (size > 0 && size <= kHostBitsPerWideInt) {
    const UHostWideInt nz = state.NonzeroBits(x, mode, cfg);
    if (ExactLog2U32(nz) >= 0) {
      *ptrue = RtlExpr::MakeConstInt(static_cast<HostWideInt>(nz));
      *pfalse = RtlExpr::MakeConstInt(0);
      return x;
    }
  }
  *ptrue = x;
  *pfalse = x;
  return std::nullopt;
}

// Mirrors `combine.c:8936-9063`: constant comparison canonicalization.
RtlOp CanonicalizeConstComparison(RtlOp code, const RtlExpr& op0, RtlMachineMode mode,
                                  int mode_width, HostWideInt* const_op_ptr, RtlExpr* op1_ptr,
                                  const CombineValueState& state, const CombineTargetConfig& cfg) {
  HostWideInt const_op = *const_op_ptr;
  switch (code) {
    case RtlOp::kLt:
      if (const_op > 0) {
        const_op -= 1;
        *op1_ptr = RtlExpr::MakeConstInt(const_op);
        code = RtlOp::kLe;
      } else {
        break;
      }
      [[fallthrough]];
    case RtlOp::kLe:
      if (const_op < 0) {
        const_op += 1;
        *op1_ptr = RtlExpr::MakeConstInt(const_op);
        code = RtlOp::kLt;
      } else if (const_op == 0 && mode_width > 0 && mode_width <= kHostBitsPerWideInt &&
                 (state.NonzeroBits(op0, mode, cfg) & (UHostWideInt{1} << (mode_width - 1))) == 0) {
        code = RtlOp::kEq;
      }
      break;
    case RtlOp::kGe:
      if (const_op > 0) {
        const_op -= 1;
        *op1_ptr = RtlExpr::MakeConstInt(const_op);
        code = RtlOp::kGt;
      } else {
        break;
      }
      [[fallthrough]];
    case RtlOp::kGt:
      if (const_op < 0) {
        const_op += 1;
        *op1_ptr = RtlExpr::MakeConstInt(const_op);
        code = RtlOp::kGe;
      } else if (const_op == 0 && mode_width > 0 && mode_width <= kHostBitsPerWideInt &&
                 (state.NonzeroBits(op0, mode, cfg) & (UHostWideInt{1} << (mode_width - 1))) == 0) {
        code = RtlOp::kNe;
      }
      break;
    case RtlOp::kLtu:
      if (const_op > 0) {
        const_op -= 1;
        *op1_ptr = RtlExpr::MakeConstInt(const_op);
        code = RtlOp::kLeu;
      } else if (mode_width > 0 && mode_width <= kHostBitsPerWideInt &&
                 static_cast<UHostWideInt>(const_op) == (UHostWideInt{1} << (mode_width - 1))) {
        const_op = 0;
        *op1_ptr = RtlExpr::MakeConstInt(0);
        code = RtlOp::kGe;
        break;
      } else {
        break;
      }
      [[fallthrough]];
    case RtlOp::kLeu:
      if (const_op == 0) {
        code = RtlOp::kEq;
      } else if (mode_width > 0 && mode_width <= kHostBitsPerWideInt &&
                 static_cast<UHostWideInt>(const_op) ==
                     ((UHostWideInt{1} << (mode_width - 1)) - 1U)) {
        const_op = 0;
        *op1_ptr = RtlExpr::MakeConstInt(0);
        code = RtlOp::kGe;
      }
      break;
    case RtlOp::kGeu:
      if (const_op > 1) {
        const_op -= 1;
        *op1_ptr = RtlExpr::MakeConstInt(const_op);
        code = RtlOp::kGtu;
      } else if (mode_width > 0 && mode_width <= kHostBitsPerWideInt &&
                 static_cast<UHostWideInt>(const_op) == (UHostWideInt{1} << (mode_width - 1))) {
        const_op = 0;
        *op1_ptr = RtlExpr::MakeConstInt(0);
        code = RtlOp::kLt;
        break;
      } else {
        break;
      }
      [[fallthrough]];
    case RtlOp::kGtu:
      if (const_op == 0) {
        code = RtlOp::kNe;
      } else if (mode_width > 0 && mode_width <= kHostBitsPerWideInt &&
                 static_cast<UHostWideInt>(const_op) ==
                     ((UHostWideInt{1} << (mode_width - 1)) - 1U)) {
        const_op = 0;
        *op1_ptr = RtlExpr::MakeConstInt(0);
        code = RtlOp::kLt;
      }
      break;
    default:
      break;
  }
  *const_op_ptr = const_op;
  return code;
}

// Single step of the `switch (GET_CODE (op0))` loop in `simplify_comparison`
// (`combine.c:9085-9600`). Returns `true` to continue the loop.
bool StepConstComparisonOp0(RtlOp* code_ptr, RtlExpr* op0_ptr, RtlExpr* op1_ptr,
                            RtlMachineMode mode, int mode_width, UHostWideInt mask,
                            HostWideInt const_op, const CombineValueState& state,
                            const CombineTargetConfig& cfg) {
  RtlOp& code = *code_ptr;
  RtlExpr& op0 = *op0_ptr;
  RtlExpr& op1 = *op1_ptr;
  const bool eq_p = (code == RtlOp::kEq || code == RtlOp::kNe);
  const bool sign_bit_p = ((code == RtlOp::kLt || code == RtlOp::kGe) && const_op == 0);
  // Verbatim `combine.c:9069-9070` (`GEU` omitted, `LEU` duplicated).
  const bool uns_p = (code == RtlOp::kLtu || code == RtlOp::kLeu || code == RtlOp::kGtu);

  switch (op0.op) {
    case RtlOp::kZeroExtract:
      if (op0.children.size() == 3 && op0.children[0].op == RtlOp::kConstInt &&
          IsConstIntVal(op0.children[1], 1) && eq_p && const_op == 0) {
        const int bit = ExactLog2U32(
            static_cast<UHostWideInt>(static_cast<HostWideInt>(op0.children[0].int_val)));
        if (bit >= 0) {
          AssignDetached(&op0, std::move(op0.children[2]));
          op1 = RtlExpr::MakeConstInt(bit);
          code = ReverseCondition(code);
          return true;
        }
      }
      [[fallthrough]];
    case RtlOp::kSignExtract: {
      RtlExpr exp = ExpandCompoundOperation(op0, state, cfg);
      if (!RtxEqualP(exp, op0)) {
        op0 = std::move(exp);
        return true;
      }
      return false;
    }
    case RtlOp::kNot:
      if (!op0.children.empty()) {
        if (eq_p) {
          if (std::optional<RtlExpr> t = SimplifyUnaryOperation(RtlOp::kNot, mode, op1, mode);
              t.has_value()) {
            AssignDetached(&op0, std::move(op0.children[0]));
            op1 = *t;
            return true;
          }
        }
        if (sign_bit_p) {
          AssignDetached(&op0, std::move(op0.children[0]));
          code = (code == RtlOp::kGe ? RtlOp::kLt : RtlOp::kGe);
          return true;
        }
      }
      return false;
    case RtlOp::kNeg:
      if (!op0.children.empty()) {
        if (eq_p) {
          if (std::optional<RtlExpr> t = SimplifyUnaryOperation(RtlOp::kNeg, mode, op1, mode);
              t.has_value()) {
            AssignDetached(&op0, std::move(op0.children[0]));
            op1 = *t;
            return true;
          }
        }
        if (const_op != 0) {
          return false;
        }
        if (sign_bit_p && (op0.children[0].op == RtlOp::kAbs ||
                           (mode_width > 0 && mode_width <= kHostBitsPerWideInt &&
                            (state.NonzeroBits(op0.children[0], mode, cfg) &
                             (UHostWideInt{1} << (mode_width - 1))) == 0))) {
          AssignDetached(&op0, std::move(op0.children[0]));
          code = (code == RtlOp::kLt ? RtlOp::kNe : RtlOp::kEq);
          return true;
        }
        if (state.NumSignBitCopies(op0, mode, cfg) >= 2) {
          AssignDetached(&op0, std::move(op0.children[0]));
          code = SwapCondition(code);
          return true;
        }
      }
      return false;
    case RtlOp::kRotate:
      if (op0.children.size() == 2 && op0.children[1].op == RtlOp::kConstInt) {
        if (eq_p) {
          if (std::optional<RtlExpr> t =
                  SimplifyBinaryOperation(RtlOp::kRotatert, mode, op1, op0.children[1]);
              t.has_value()) {
            AssignDetached(&op0, std::move(op0.children[0]));
            op1 = *t;
            return true;
          }
        }
        if (const_op == 0 && sign_bit_p && mode_width > 0 && mode_width <= kHostBitsPerWideInt &&
            op0.children[1].int_val >= -kHostBitsPerWideInt &&
            op0.children[1].int_val <= kHostBitsPerWideInt) {
          const int shift = mode_width - 1 - static_cast<int>(op0.children[1].int_val);
          if (shift >= 0 && shift < kHostBitsPerWideInt) {
            op0 = SimplifyAndConstInt(nullptr, mode, op0.children[0], UHostWideInt{1} << shift,
                                      state, cfg);
            code = (code == RtlOp::kLt ? RtlOp::kNe : RtlOp::kEq);
            return true;
          }
        }
      }
      return false;
    case RtlOp::kAbs:
      if (const_op == 0 && eq_p && !op0.children.empty()) {
        AssignDetached(&op0, std::move(op0.children[0]));
        return true;
      }
      return false;
    case RtlOp::kSignExtend:
      if (!uns_p && !op0.children.empty() && ModeBitSize(op0.children[0].mode) > 0 &&
          ModeBitSize(op0.children[0].mode) <= kHostBitsPerWideInt &&
          static_cast<UHostWideInt>(const_op) <
              (UHostWideInt{1} << (ModeBitSize(op0.children[0].mode) - 1))) {
        AssignDetached(&op0, std::move(op0.children[0]));
        return true;
      }
      return false;
    case RtlOp::kSubreg:
      if (!op0.children.empty() && IsSubregLowpartP(op0, cfg)) {
        const RtlExpr& inner = op0.children[0];
        if (mode_width > 0 && mode_width <= kHostBitsPerWideInt && inner.op == RtlOp::kPlus &&
            inner.children.size() == 2 && inner.children[1].op == RtlOp::kConstInt &&
            inner.children[1].int_val < 0 &&
            (UHostWideInt{0} - static_cast<UHostWideInt>(static_cast<HostWideInt>(
                                   inner.children[1].int_val))) < ModeMask32(mode) / 2 &&
            static_cast<UHostWideInt>(const_op) < ModeMask32(mode) / 2 &&
            ((state.NonzeroBits(inner.children[0], inner.mode, cfg) & ~ModeMask32(mode)) == 0 ||
             state.NumSignBitCopies(inner.children[0], inner.mode, cfg) >
                 ModeBitSize(inner.mode) - mode_width)) {
          AssignDetached(&op0, inner);
          return true;
        }
        if (ModeBitSize(inner.mode) < mode_width && (uns_p || eq_p) &&
            ModeBitSize(inner.mode) > 0 && ModeBitSize(inner.mode) <= kHostBitsPerWideInt &&
            static_cast<UHostWideInt>(const_op) < ModeMask32(inner.mode)) {
          AssignDetached(&op0, inner);
          return true;
        }
      }
      return false;
    case RtlOp::kZeroExtend:
      if ((uns_p || eq_p) && !op0.children.empty() && ModeBitSize(op0.children[0].mode) > 0 &&
          ModeBitSize(op0.children[0].mode) <= kHostBitsPerWideInt &&
          static_cast<UHostWideInt>(const_op) < ModeMask32(op0.children[0].mode)) {
        AssignDetached(&op0, std::move(op0.children[0]));
        return true;
      }
      return false;
    case RtlOp::kPlus:
      if (op0.children.size() == 2) {
        if (eq_p) {
          if (std::optional<RtlExpr> t =
                  SimplifyBinaryOperation(RtlOp::kMinus, mode, op1, op0.children[1]);
              t.has_value()) {
            AssignDetached(&op0, std::move(op0.children[0]));
            op1 = *t;
            return true;
          }
        }
        if (const_op == 0 && IsConstIntVal(op0.children[1], -1) &&
            op0.children[0].op == RtlOp::kAbs && !op0.children[0].children.empty() && sign_bit_p) {
          AssignDetached(&op0, std::move(op0.children[0].children[0]));
          code = (code == RtlOp::kLt ? RtlOp::kEq : RtlOp::kNe);
          return true;
        }
      }
      return false;
    case RtlOp::kMinus:
      if (op0.children.size() == 2) {
        if (eq_p) {
          if (std::optional<RtlExpr> t =
                  SimplifyBinaryOperation(RtlOp::kPlus, mode, op0.children[1], op1);
              t.has_value()) {
            AssignDetached(&op0, std::move(op0.children[0]));
            op1 = *t;
            return true;
          }
          if (std::optional<RtlExpr> t =
                  SimplifyBinaryOperation(RtlOp::kMinus, mode, op0.children[0], op1);
              t.has_value()) {
            AssignDetached(&op0, std::move(op0.children[1]));
            op1 = *t;
            return true;
          }
        }
        if (sign_bit_p && mode_width > 0 && op0.children[0].op == RtlOp::kAshiftrt &&
            op0.children[0].children.size() == 2 &&
            IsConstIntVal(op0.children[0].children[1], mode_width - 1) &&
            RtxEqualP(op0.children[0].children[0], op0.children[1])) {
          AssignDetached(&op0, std::move(op0.children[1]));
          code = (code == RtlOp::kGe ? RtlOp::kLe : RtlOp::kGt);
          return true;
        }
      }
      return false;
    case RtlOp::kXor:
      if (op0.children.size() == 2 && eq_p) {
        if (std::optional<RtlExpr> t =
                SimplifyBinaryOperation(RtlOp::kXor, mode, op0.children[1], op1);
            t.has_value()) {
          AssignDetached(&op0, std::move(op0.children[0]));
          op1 = *t;
          return true;
        }
      }
      return false;
    case RtlOp::kEq:
    case RtlOp::kNe:
    case RtlOp::kLt:
    case RtlOp::kLtu:
    case RtlOp::kLe:
    case RtlOp::kLeu:
    case RtlOp::kGt:
    case RtlOp::kGtu:
    case RtlOp::kGe:
    case RtlOp::kGeu:
      if (const_op != 0 || op0.children.size() != 2 || IsCcMode(op0.children[0])) {
        return false;
      }
      if (code == RtlOp::kNe || (code == RtlOp::kEq && ReversibleComparisonP(op0))) {
        const RtlExpr lhs = (IsCompareOp(op0.children[0]) && op0.children[0].children.size() == 2)
                                ? op0.children[0].children[0]
                                : op0.children[0];
        const RtlExpr rhs = (IsCompareOp(op0.children[0]) && op0.children[0].children.size() == 2)
                                ? op0.children[0].children[1]
                                : op0.children[1];
        code = (code == RtlOp::kNe) ? op0.op : ReverseCondition(op0.op);
        op0 = lhs;
        op1 = rhs;
        return true;
      }
      return false;
    case RtlOp::kIor:
      if (sign_bit_p && op0.children.size() == 2 && op0.children[0].op == RtlOp::kPlus &&
          op0.children[0].children.size() == 2 && IsConstIntVal(op0.children[0].children[1], -1) &&
          RtxEqualP(op0.children[0].children[0], op0.children[1])) {
        AssignDetached(&op0, std::move(op0.children[1]));
        code = (code == RtlOp::kGe ? RtlOp::kGt : RtlOp::kLe);
        return true;
      }
      return false;
    case RtlOp::kAnd:
      if (op0.children.size() == 2) {
        if (const_op == 0 && eq_p && op0.children[0].op == RtlOp::kAshift &&
            op0.children[0].children.size() == 2 && IsConstIntVal(op0.children[0].children[0], 1)) {
          op0 = SimplifyAndConstInt(&op0, mode,
                                    RtlExpr::MakeBinary(RtlOp::kLshiftrt, mode, op0.children[1],
                                                        op0.children[0].children[1]),
                                    1U, state, cfg);
          return true;
        }
        // `combine.c:9434-9455` (`STORE_FLAG_VALUE == 1`).
        if (const_op == 0 && eq_p && mode_width > 0 && mode_width <= kHostBitsPerWideInt &&
            op0.children[1].op == RtlOp::kConstInt && op0.children[0].op == RtlOp::kLshiftrt &&
            op0.children[0].children.size() == 2 &&
            op0.children[0].children[1].op == RtlOp::kConstInt &&
            op0.children[0].children[1].int_val >= 0 &&
            op0.children[0].children[1].int_val < kHostBitsPerWideInt) {
          const UHostWideInt smask =
              (static_cast<UHostWideInt>(static_cast<HostWideInt>(op0.children[1].int_val)) &
               ModeMask32(mode))
              << op0.children[0].children[1].int_val;
          if ((~UHostWideInt{1} & smask) == 0) {
            const RtlExpr& cand = op0.children[0].children[0];
            const std::optional<RtlExpr> lv = state.GetLastValue(cand, cfg);
            if (RtxClassOf(cand.op) == '<' || (lv.has_value() && RtxClassOf(lv->op) == '<')) {
              AssignDetached(&op0, cand);
              return true;
            }
          }
        }
        if (eq_p && const_op == 0 && op0.children[1].op == RtlOp::kConstInt && mode_width > 0 &&
            mode_width <= kHostBitsPerWideInt &&
            (static_cast<UHostWideInt>(static_cast<HostWideInt>(op0.children[1].int_val)) &
             ModeMask32(mode)) == (UHostWideInt{1} << (mode_width - 1))) {
          AssignDetached(&op0, std::move(op0.children[0]));
          code = (code == RtlOp::kEq ? RtlOp::kGe : RtlOp::kLt);
          return true;
        }
        if ((eq_p || uns_p) && op0.children[1].op == RtlOp::kConstInt && mode_width > 0 &&
            mode_width <= kHostBitsPerWideInt) {
          const UHostWideInt masked =
              static_cast<UHostWideInt>(static_cast<HostWideInt>(op0.children[1].int_val)) &
              ModeMask32(mode);
          const int bits = ExactLog2U32(masked + 1U);
          if (bits > 0 && bits < kHostBitsPerWideInt &&
              (static_cast<UHostWideInt>(const_op) >> bits) == 0) {
            const RtlMachineMode tmode = ModeForSizeInt(bits);
            if (tmode != RtlMachineMode::kBlk) {
              op0 = GenLowpartForCombine(tmode, op0.children[0], cfg);
              return true;
            }
          }
        }
      }
      return false;
    case RtlOp::kAshift:
      if (op0.children.size() == 2 && op0.children[1].op == RtlOp::kConstInt &&
          op0.children[1].int_val >= 0 && op0.children[1].int_val < kHostBitsPerWideInt &&
          mode_width > 0 && mode_width <= kHostBitsPerWideInt) {
        const int amt = static_cast<int>(op0.children[1].int_val);
        if (amt + (eq_p ? 0 : 1) < kHostBitsPerWideInt &&
            (static_cast<UHostWideInt>(const_op) & ((UHostWideInt{1} << amt) - 1U)) == 0 &&
            (state.NonzeroBits(op0.children[0], mode, cfg) & ~(mask >> (amt + (eq_p ? 0 : 1)))) ==
                0) {
          op1 = RtlExpr::MakeConstInt(const_op >> amt);
          AssignDetached(&op0, std::move(op0.children[0]));
          return true;
        }
        if (sign_bit_p && amt < mode_width) {
          op0 = SimplifyAndConstInt(nullptr, mode, op0.children[0],
                                    UHostWideInt{1} << (mode_width - 1 - amt), state, cfg);
          code = (code == RtlOp::kLt ? RtlOp::kNe : RtlOp::kEq);
          return true;
        }
        if (const_op == 0 && eq_p && amt == mode_width - 1) {
          op0 = SimplifyAndConstInt(nullptr, mode, op0.children[0], 1U, state, cfg);
          return true;
        }
      }
      return false;
    case RtlOp::kAshiftrt:
      if (op0.children.size() == 2 && op0.children[1].op == RtlOp::kConstInt) {
        const int amt = static_cast<int>(op0.children[1].int_val);
        if (eq_p && const_op == 0) {
          op0 =
              SimplifyShiftConst(nullptr, RtlOp::kLshiftrt, mode, op0.children[0], amt, state, cfg);
          return true;
        }
        if (!uns_p && op0.children[0].op == RtlOp::kAshift &&
            op0.children[0].children.size() == 2 &&
            RtxEqualP(op0.children[1], op0.children[0].children[1])) {
          const RtlMachineMode tmode = ModeForSizeInt(mode_width - amt);
          if (tmode != RtlMachineMode::kBlk &&
              (static_cast<UHostWideInt>(const_op) <= ModeMask32(tmode) ||
               (UHostWideInt{0} - static_cast<UHostWideInt>(const_op)) <= ModeMask32(tmode))) {
            op0 = GenLowpartForCombine(tmode, op0.children[0].children[0], cfg);
            return true;
          }
        }
      }
      [[fallthrough]];
    case RtlOp::kLshiftrt:
      if (op0.children.size() == 2 && op0.children[1].op == RtlOp::kConstInt &&
          op0.children[1].int_val >= 0 && op0.children[1].int_val < kHostBitsPerWideInt &&
          mode_width > 0 && mode_width <= kHostBitsPerWideInt) {
        const int amt = static_cast<int>(op0.children[1].int_val);
        if ((state.NonzeroBits(op0.children[0], mode, cfg) & ((UHostWideInt{1} << amt) - 1U)) ==
                0 &&
            (const_op == 0 ||
             (FloorLog2U32(static_cast<UHostWideInt>(const_op)) + amt < mode_width))) {
          op1 = RtlExpr::MakeConstInt(
              static_cast<HostWideInt>(static_cast<UHostWideInt>(const_op) << amt));
          AssignDetached(&op0, std::move(op0.children[0]));
          return true;
        }
        if (const_op == 0 && (eq_p || sign_bit_p) && amt == mode_width - 1) {
          AssignDetached(&op0, std::move(op0.children[0]));
          code = (code == RtlOp::kNe || code == RtlOp::kGt ? RtlOp::kLt : RtlOp::kGe);
          return true;
        }
      }
      return false;
    default:
      return false;
  }
}

// `combine.c:3192-3298`: `SUBREG` simplification in `simplify_rtx`.
RtlExpr SimplifyRtxSubreg(RtlExpr x, RtlMachineMode op0_mode, bool in_dest,
                          const CombineTargetConfig& cfg) {
  const RtlMachineMode mode = x.mode;
  if (x.children.empty()) {
    return x;
  }
  const RtlExpr& inner = x.children[0];
  if (inner.op == RtlOp::kMem && !inner.children.empty() &&
      ModeByteSizeForCombine(mode) <= ModeByteSizeForCombine(inner.mode)) {
    if (inner.flags.volatil) {
      return MakeClobberZero(mode);
    }
    int endian_offset = 0;
    const int unit = cfg.UnitsPerWord();
    if (cfg.target_big_endian) {
      if (ModeByteSizeForCombine(mode) < unit) {
        endian_offset += unit - ModeByteSizeForCombine(mode);
      }
      if (ModeByteSizeForCombine(inner.mode) < unit) {
        endian_offset -= unit - ModeByteSizeForCombine(inner.mode);
      }
    }
    return RtlExpr::MakeMem(
        mode, PlusConstant(inner.children[0], static_cast<int>(x.int_val) * unit + endian_offset),
        inner.flags);
  }
  if (in_dest) {
    return x;
  }
  if (inner.op == RtlOp::kSubreg && !inner.children.empty()) {
    if (mode == inner.children[0].mode && x.int_val == 0 && inner.int_val == 0) {
      return inner.children[0];
    }
    x.int_val += inner.int_val;
    AssignDetached(&x.children[0], inner.children[0]);
  }
  const RtlExpr& cur_in = x.children[0];
  if (cur_in.op == RtlOp::kReg && cur_in.RegNo() < kFirstPseudoRegister &&
      cur_in.RegNo() != kFramePointerRegnum && cur_in.RegNo() != kArgPointerRegnum &&
      cur_in.RegNo() != kStackPointerRegnum) {
    const int hr = cur_in.RegNo() + static_cast<int>(x.int_val);
    if (HardRegnoModeOk(hr, {mode, ""}, cfg.mips_cfg)) {
      return RtlExpr::MakeReg(mode, hr);
    }
    return MakeClobberZero(mode);
  }
  if (IsConstantP(cur_in) && IsSubregLowpartP(x, cfg) &&
      ModeByteSizeForCombine(mode) < ModeByteSizeForCombine(op0_mode) &&
      (!cfg.target_big_endian || ModeBitSize(op0_mode) <= cfg.BitsPerWord())) {
    return GenLowpartForCombine(mode, cur_in, cfg);
  }
  if (IsConstantP(cur_in) &&
      (cur_in.mode == RtlMachineMode::kVoid || cur_in.mode == RtlMachineMode::kNone) &&
      ModeByteSizeForCombine(mode) > ModeByteSizeForCombine(op0_mode)) {
    return cur_in;
  }
  return x;
}

// `combine.c:3300-3555`, `3838-3885`: unary & `CONST` cases in `simplify_rtx`.
RtlExpr SimplifyRtxUnaryAlu(RtlExpr x, const CombineValueState& state,
                            const CombineTargetConfig& cfg) {
  const RtlMachineMode mode = x.mode;
  if (x.children.empty()) {
    return x;
  }
  switch (x.op) {
    case RtlOp::kNot: {
      const RtlExpr& op0 = x.children[0];
      if (op0.op == RtlOp::kPlus && op0.children.size() == 2 &&
          IsConstIntVal(op0.children[1], -1)) {
        return RtlExpr::MakeUnary(RtlOp::kNeg, mode, op0.children[0]);
      }
      if (op0.op == RtlOp::kNeg && !op0.children.empty()) {
        return RtlExpr::MakeBinary(RtlOp::kPlus, mode, op0.children[0], RtlExpr::MakeConstInt(-1));
      }
      if (op0.op == RtlOp::kXor && op0.children.size() == 2 &&
          op0.children[1].op == RtlOp::kConstInt) {
        if (std::optional<RtlExpr> t =
                SimplifyUnaryOperation(RtlOp::kNot, mode, op0.children[1], mode);
            t.has_value()) {
          return GenBinaryCombine(RtlOp::kXor, mode, op0.children[0], *t);
        }
      }
      if (op0.op == RtlOp::kAshift && op0.children.size() == 2 &&
          IsConstIntVal(op0.children[0], 1)) {
        return RtlExpr::MakeBinary(
            RtlOp::kRotate, mode,
            GenUnaryCombine(RtlOp::kNot, mode, mode, RtlExpr::MakeConstInt(1)), op0.children[1]);
      }
      if (op0.op == RtlOp::kSubreg && !op0.children.empty() && IsSubregLowpartP(op0, cfg) &&
          ModeByteSizeForCombine(op0.mode) < ModeByteSizeForCombine(op0.children[0].mode) &&
          op0.children[0].op == RtlOp::kAshift && op0.children[0].children.size() == 2 &&
          IsConstIntVal(op0.children[0].children[0], 1)) {
        const RtlMachineMode im = op0.children[0].mode;
        return GenLowpartForCombine(
            mode,
            RtlExpr::MakeBinary(RtlOp::kRotate, im,
                                GenUnaryCombine(RtlOp::kNot, im, im, RtlExpr::MakeConstInt(1)),
                                op0.children[0].children[1]),
            cfg);
      }
      // Verbatim `combine.c:3379-3404`: De Morgan's law (always fires unconditionally
      // on `NOT(IOR)` / `NOT(AND)`!).
      if ((op0.op == RtlOp::kIor || op0.op == RtlOp::kAnd) && op0.children.size() == 2) {
        RtlExpr in1 = op0.children[0];
        RtlExpr in2 = op0.children[1];
        if (in1.op == RtlOp::kNot && !in1.children.empty()) {
          AssignDetached(&in1, std::move(in1.children[0]));
        } else {
          in1 = RtlExpr::MakeUnary(RtlOp::kNot, in1.mode, std::move(in1));
        }
        if (in2.op == RtlOp::kNot && !in2.children.empty()) {
          AssignDetached(&in2, std::move(in2.children[0]));
        } else if (in2.op == RtlOp::kConstInt && ModeBitSize(mode) <= kHostBitsPerWideInt) {
          const UHostWideInt inv =
              ModeMask32(mode) & ~static_cast<UHostWideInt>(static_cast<HostWideInt>(in2.int_val));
          in2 = RtlExpr::MakeConstInt(static_cast<HostWideInt>(inv));
        } else {
          in2 = RtlExpr::MakeUnary(RtlOp::kNot, in2.mode, std::move(in2));
        }
        if (in2.op == RtlOp::kNot) {
          std::swap(in1, in2);
        }
        return RtlExpr::MakeBinary(op0.op == RtlOp::kIor ? RtlOp::kAnd : RtlOp::kIor, mode,
                                   std::move(in1), std::move(in2));
      }
      return x;
    }
    case RtlOp::kNeg: {
      const RtlExpr& op0 = x.children[0];
      if (op0.op == RtlOp::kPlus && op0.children.size() == 2 && IsConstIntVal(op0.children[1], 1)) {
        return RtlExpr::MakeUnary(RtlOp::kNot, mode, op0.children[0]);
      }
      if (op0.op == RtlOp::kNot && !op0.children.empty()) {
        return PlusConstant(op0.children[0], 1);
      }
      if (op0.op == RtlOp::kMinus && op0.children.size() == 2 && !IsFloatModeForCombine(mode)) {
        return GenBinaryCombine(RtlOp::kMinus, mode, op0.children[1], op0.children[0]);
      }
      if (op0.op == RtlOp::kXor && op0.children.size() == 2 && IsConstIntVal(op0.children[1], 1) &&
          state.NonzeroBits(op0.children[0], mode, cfg) == 1U) {
        return GenBinaryCombine(RtlOp::kPlus, mode, op0.children[0], RtlExpr::MakeConstInt(-1));
      }
      if (op0.op == RtlOp::kAshift && op0.children.size() == 2) {
        if (std::optional<RtlExpr> t =
                SimplifyUnaryOperation(RtlOp::kNeg, mode, op0.children[0], mode);
            t.has_value()) {
          return RtlExpr::MakeBinary(RtlOp::kAshift, mode, *t, op0.children[1]);
        }
      }
      const RtlExpr exp = ExpandCompoundOperation(op0, state, cfg);
      if (exp.op == RtlOp::kAshiftrt && exp.children.size() == 2 &&
          IsConstIntVal(exp.children[1], ModeBitSize(mode) - 1)) {
        return SimplifyShiftConst(&exp, RtlOp::kLshiftrt, mode, exp.children[0],
                                  ModeBitSize(mode) - 1, state, cfg);
      }
      if (exp.op != RtlOp::kReg && !(exp.op == RtlOp::kSubreg && !exp.children.empty() &&
                                     exp.children[0].op == RtlOp::kReg)) {
        const int bit = ExactLog2U32(state.NonzeroBits(exp, mode, cfg));
        if (bit >= 0) {
          const int sh = ModeBitSize(mode) - 1 - bit;
          const RtlExpr t1 = SimplifyShiftConst(
              nullptr, RtlOp::kAshiftrt, mode,
              SimplifyShiftConst(nullptr, RtlOp::kAshift, mode, exp, sh, state, cfg), sh, state,
              cfg);
          if (!(t1.op == RtlOp::kAshiftrt && !t1.children.empty() &&
                t1.children[0].op == RtlOp::kAshift && !t1.children[0].children.empty() &&
                RtxEqualP(t1.children[0].children[0], exp))) {
            return t1;
          }
        }
      }
      return x;
    }
    case RtlOp::kTruncate:
      if (ModeBitSize(mode) <= kHostBitsPerWideInt) {
        x.children[0] = ForceToMode(x.children[0], x.children[0].mode, ModeMask32(mode), nullptr,
                                    false, state, cfg);
      }
      return x;
    case RtlOp::kFloatTruncate: {
      const RtlExpr& op0 = x.children[0];
      if (op0.op == RtlOp::kFloatExtend && !op0.children.empty() && op0.children[0].mode == mode) {
        return op0.children[0];
      }
      if ((op0.op == RtlOp::kAbs || op0.op == RtlOp::kNeg) && !op0.children.empty() &&
          op0.children[0].op == RtlOp::kFloatExtend && !op0.children[0].children.empty() &&
          op0.children[0].children[0].mode == mode) {
        return GenUnaryCombine(op0.op, mode, mode, op0.children[0].children[0]);
      }
      // Verbatim `combine.c:3510-3513`: `(float_truncate (subreg (float_truncate X) 0))`.
      if (op0.op == RtlOp::kSubreg && !op0.children.empty() && IsSubregLowpartP(op0, cfg) &&
          op0.children[0].op == RtlOp::kFloatTruncate) {
        return op0.children[0];
      }
      return x;
    }
    case RtlOp::kConst:
      if (x.children[0].op == RtlOp::kConst && !x.children[0].children.empty()) {
        AssignDetached(&x.children[0], std::move(x.children[0].children[0]));
      }
      return x;
    case RtlOp::kAbs: {
      if (x.children[0].op == RtlOp::kNeg && !x.children[0].children.empty()) {
        AssignDetached(&x.children[0], std::move(x.children[0].children[0]));
      }
      const RtlExpr& op0 = x.children[0];
      const int obits = ModeBitSize(op0.mode);
      if (op0.op == RtlOp::kFfs || op0.op == RtlOp::kAbs ||
          (obits > 0 && obits <= kHostBitsPerWideInt &&
           (state.NonzeroBits(op0, op0.mode, cfg) & (UHostWideInt{1} << (obits - 1))) == 0)) {
        return op0;
      }
      if (state.NumSignBitCopies(op0, mode, cfg) == ModeBitSize(mode)) {
        return RtlExpr::MakeUnary(RtlOp::kNeg, mode, op0);
      }
      return x;
    }
    case RtlOp::kFfs:
      if ((x.children[0].op == RtlOp::kSignExtend || x.children[0].op == RtlOp::kZeroExtend) &&
          !x.children[0].children.empty()) {
        AssignDetached(&x.children[0], std::move(x.children[0].children[0]));
      }
      return x;
    case RtlOp::kFloat:
      if (x.children[0].op == RtlOp::kSignExtend && !x.children[0].children.empty()) {
        AssignDetached(&x.children[0], std::move(x.children[0].children[0]));
      }
      return x;
    default:
      return x;
  }
}

// `combine.c:3558-3690`: binary arithmetic cases (`PLUS`, `MINUS`, `MULT`, `UDIV`) in
// `simplify_rtx`.
RtlExpr SimplifyRtxBinaryAlu(RtlExpr x, const CombineValueState& state,
                             const CombineTargetConfig& cfg) {
  const RtlMachineMode mode = x.mode;
  if (x.children.size() != 2) {
    return x;
  }
  const RtlExpr& op0 = x.children[0];
  const RtlExpr& op1 = x.children[1];
  switch (x.op) {
    case RtlOp::kPlus:
      if (op0.op == RtlOp::kPlus && op0.children.size() == 2 &&
          IsConstantAddressP(op0.children[1], cfg)) {
        return GenBinaryCombine(RtlOp::kPlus, mode,
                                GenBinaryCombine(RtlOp::kPlus, mode, op0.children[0], op1),
                                op0.children[1]);
      }
      // `combine.c:3568-3586`: `(plus (xor (and/zext X) C) -C)` -> sign-extend shifts.
      if (op0.op == RtlOp::kXor && op0.children.size() == 2 && op1.op == RtlOp::kConstInt &&
          op0.children[1].op == RtlOp::kConstInt &&
          static_cast<UHostWideInt>(static_cast<HostWideInt>(op1.int_val)) ==
              (UHostWideInt{0} -
               static_cast<UHostWideInt>(static_cast<HostWideInt>(op0.children[1].int_val))) &&
          ModeBitSize(mode) <= kHostBitsPerWideInt) {
        const int bit = ExactLog2U32(
            static_cast<UHostWideInt>(static_cast<HostWideInt>(op0.children[1].int_val)));
        if (bit >= 0 && bit + 1 < kHostBitsPerWideInt &&
            ((op0.children[0].op == RtlOp::kAnd && op0.children[0].children.size() == 2 &&
              op0.children[0].children[1].op == RtlOp::kConstInt &&
              static_cast<UHostWideInt>(static_cast<HostWideInt>(
                  op0.children[0].children[1].int_val)) == ((UHostWideInt{1} << (bit + 1)) - 1U)) ||
             (op0.children[0].op == RtlOp::kZeroExtend && !op0.children[0].children.empty() &&
              ModeBitSize(op0.children[0].children[0].mode) == bit + 1))) {
          const int sh = ModeBitSize(mode) - (bit + 1);
          return SimplifyShiftConst(nullptr, RtlOp::kAshiftrt, mode,
                                    SimplifyShiftConst(nullptr, RtlOp::kAshift, mode,
                                                       op0.children[0].children[0], sh, state, cfg),
                                    sh, state, cfg);
        }
      }
      // `STORE_FLAG_VALUE == 1` (`combine.c:3592-3600`).
      if (RtxClassOf(op0.op) == '<' && op0.children.size() == 2 && ReversibleComparisonP(op0) &&
          IsConstIntVal(op1, -1)) {
        return GenUnaryCombine(
            RtlOp::kNeg, mode, mode,
            GenBinaryCombine(ReverseCondition(op0.op), mode, op0.children[0], op0.children[1]));
      }
      if (IsConstIntVal(op1, -1) && op0.op != RtlOp::kReg &&
          !(op0.op == RtlOp::kSubreg && !op0.children.empty() &&
            op0.children[0].op == RtlOp::kReg) &&
          state.NonzeroBits(op0, mode, cfg) == 1U) {
        const int sh = ModeBitSize(mode) - 1;
        return SimplifyShiftConst(nullptr, RtlOp::kAshiftrt, mode,
                                  SimplifyShiftConst(nullptr, RtlOp::kAshift, mode,
                                                     RtlExpr::MakeBinary(RtlOp::kXor, mode, op0,
                                                                         RtlExpr::MakeConstInt(1)),
                                                     sh, state, cfg),
                                  sh, state, cfg);
      }
      // Verbatim `combine.c:3623-3626`: disjoint `PLUS -> IOR` (`<= 32` bits).
      if (ModeBitSize(mode) > 0 && ModeBitSize(mode) <= kHostBitsPerWideInt &&
          (state.NonzeroBits(op0, mode, cfg) & state.NonzeroBits(op1, mode, cfg)) == 0) {
        return GenBinaryCombine(RtlOp::kIor, mode, op0, op1);
      }
      return x;
    case RtlOp::kMinus:
      // `STORE_FLAG_VALUE == 1` (`combine.c:3630-3639`).
      if (IsConstIntVal(op0, 1) && RtxClassOf(op1.op) == '<' && op1.children.size() == 2 &&
          ReversibleComparisonP(op1)) {
        return GenBinaryCombine(ReverseCondition(op1.op), mode, op1.children[0], op1.children[1]);
      }
      if (op1.op == RtlOp::kAnd && op1.children.size() == 2 &&
          op1.children[1].op == RtlOp::kConstInt && RtxEqualP(op1.children[0], op0)) {
        const UHostWideInt neg_c =
            UHostWideInt{0} -
            static_cast<UHostWideInt>(static_cast<HostWideInt>(op1.children[1].int_val));
        if (ExactLog2U32(neg_c) >= 0) {
          return SimplifyAndConstInt(nullptr, mode, op0, neg_c - 1U, state, cfg);
        }
      }
      if (op1.op == RtlOp::kPlus && op1.children.size() == 2 && IsIntModeForCombine(mode)) {
        return GenBinaryCombine(RtlOp::kMinus, mode,
                                GenBinaryCombine(RtlOp::kMinus, mode, op0, op1.children[0]),
                                op1.children[1]);
      }
      return x;
    case RtlOp::kMult:
      if (op0.op == RtlOp::kPlus && op0.children.size() == 2) {
        RtlExpr dist = ApplyDistributiveLaw(
            GenBinaryCombine(RtlOp::kPlus, mode,
                             GenBinaryCombine(RtlOp::kMult, mode, op0.children[0], op1),
                             GenBinaryCombine(RtlOp::kMult, mode, op0.children[1], op1)),
            state, cfg);
        if (dist.op != RtlOp::kMult) {
          return dist;
        }
      }
      return x;
    case RtlOp::kUdiv:
      if (op1.op == RtlOp::kConstInt &&
          (op0.op == RtlOp::kAshift || op0.op == RtlOp::kLshiftrt || op0.op == RtlOp::kAshiftrt ||
           op0.op == RtlOp::kRotate || op0.op == RtlOp::kRotatert)) {
        const int log2 =
            ExactLog2U32(static_cast<UHostWideInt>(static_cast<HostWideInt>(op1.int_val)));
        if (log2 >= 0) {
          return SimplifyShiftConst(nullptr, RtlOp::kLshiftrt, mode, op0, log2, state, cfg);
        }
      }
      return x;
    default:
      return x;
  }
}

// `combine.c:3695-3775`: relational comparison cases in `simplify_rtx`.
RtlExpr SimplifyRtxComparison(RtlExpr x, const CombineValueState& state,
                              const CombineTargetConfig& cfg) {
  const RtlOp code = x.op;
  const RtlMachineMode mode = x.mode;
  if (x.children.size() != 2 || (!IsCompareOp(x.children[0]) && IsCcMode(x.children[0]))) {
    return x;
  }
  RtlExpr op0 = x.children[0];
  RtlExpr op1 = x.children[1];
  if (IsCompareOp(op0) && op0.children.size() == 2) {
    op1 = op0.children[1];
    AssignDetached(&op0, std::move(op0.children[0]));
  }
  const RtlOp new_code = SimplifyComparison(code, &op0, &op1, state, cfg);
  // Verbatim `combine.c:3713-3760` (`STORE_FLAG_VALUE == 1`).
  if (IsIntModeForCombine(mode) && IsConstIntVal(op1, 0)) {
    if (new_code == RtlOp::kNe && state.NonzeroBits(op0, mode, cfg) == 1U) {
      return GenLowpartForCombine(mode, ExpandCompoundOperation(op0, state, cfg), cfg);
    }
    if (new_code == RtlOp::kNe && state.NumSignBitCopies(op0, mode, cfg) == ModeBitSize(mode)) {
      return GenUnaryCombine(
          RtlOp::kNeg, mode, mode,
          GenLowpartForCombine(mode, ExpandCompoundOperation(op0, state, cfg), cfg));
    }
    if (new_code == RtlOp::kEq && state.NonzeroBits(op0, mode, cfg) == 1U) {
      return GenBinaryCombine(
          RtlOp::kXor, mode,
          GenLowpartForCombine(mode, ExpandCompoundOperation(op0, state, cfg), cfg),
          RtlExpr::MakeConstInt(1));
    }
    if (new_code == RtlOp::kEq && state.NumSignBitCopies(op0, mode, cfg) == ModeBitSize(mode)) {
      return PlusConstant(GenLowpartForCombine(mode, ExpandCompoundOperation(op0, state, cfg), cfg),
                          1);
    }
  }
  if (new_code != code) {
    return RtlExpr::MakeBinary(new_code, mode, std::move(op0), std::move(op1));
  }
  x.children[0] = std::move(op0);
  x.children[1] = std::move(op1);
  return x;
}

}  // namespace

RtlExpr SimplifyLogical(const RtlExpr& x_in, bool last, const CombineValueState& state,
                        const CombineTargetConfig& cfg) {
  if (x_in.children.size() != 2) {
    return x_in;
  }
  RtlExpr x = x_in;
  const RtlMachineMode mode = x.mode;
  RtlExpr op0 = x.children[0];
  RtlExpr op1 = x.children[1];

  switch (x.op) {
    case RtlOp::kAnd: {
      if (op0.op == RtlOp::kXor && op0.children.size() == 2 && !IsSideEffectsP(op1)) {
        if (RtxEqualP(op0.children[0], op1)) {
          x = GenBinaryCombine(RtlOp::kAnd, mode,
                               GenUnaryCombine(RtlOp::kNot, mode, mode, op0.children[1]), op1);
        } else if (RtxEqualP(op0.children[1], op1)) {
          x = GenBinaryCombine(RtlOp::kAnd, mode,
                               GenUnaryCombine(RtlOp::kNot, mode, mode, op0.children[0]), op1);
        }
      }
      if (op0.op == RtlOp::kNot && !op0.children.empty() && op0.children[0].op == RtlOp::kXor &&
          op0.children[0].children.size() == 2 && !IsSideEffectsP(op1)) {
        if (RtxEqualP(op0.children[0].children[0], op1)) {
          x = GenBinaryCombine(RtlOp::kAnd, mode, op0.children[0].children[1], op1);
        } else if (RtxEqualP(op0.children[0].children[1], op1)) {
          x = GenBinaryCombine(RtlOp::kAnd, mode, op0.children[0].children[0], op1);
        }
      }
      if (op1.op == RtlOp::kConstInt) {
        x = SimplifyAndConstInt(&x, mode, op0,
                                static_cast<UHostWideInt>(static_cast<HostWideInt>(op1.int_val)),
                                state, cfg);
        if (last && x.op == RtlOp::kIor && op0.op == RtlOp::kAnd && op0.children.size() == 2 &&
            op0.children[1].op == RtlOp::kConstInt) {
          const UHostWideInt new_c =
              static_cast<UHostWideInt>(static_cast<HostWideInt>(op0.children[1].int_val)) &
              ~static_cast<UHostWideInt>(static_cast<HostWideInt>(op1.int_val));
          return GenBinaryCombine(
              RtlOp::kIor, mode,
              GenBinaryCombine(RtlOp::kAnd, mode, op0.children[0],
                               RtlExpr::MakeConstInt(static_cast<HostWideInt>(new_c))),
              op1);
        }
        if (x.op != RtlOp::kAnd) {
          return x;
        }
        if (x.children.size() == 2) {
          op0 = x.children[0];
          op1 = x.children[1];
        }
      }
      if (op0.op == RtlOp::kIor && op0.children.size() == 2 &&
          (RtxEqualP(op0.children[0], op1) || RtxEqualP(op0.children[1], op1)) &&
          !IsSideEffectsP(op0.children[0]) && !IsSideEffectsP(op0.children[1])) {
        return op1;
      }
      if ((op0.op == RtlOp::kIor || op0.op == RtlOp::kXor) && op0.children.size() == 2) {
        RtlExpr dist = ApplyDistributiveLaw(
            GenBinaryCombine(op0.op, mode,
                             GenBinaryCombine(RtlOp::kAnd, mode, op0.children[0], op1),
                             GenBinaryCombine(RtlOp::kAnd, mode, op0.children[1], op1)),
            state, cfg);
        if (dist.op != RtlOp::kAnd) {
          return dist;
        }
        x = std::move(dist);
      }
      if ((op1.op == RtlOp::kIor || op1.op == RtlOp::kXor) && op1.children.size() == 2) {
        return ApplyDistributiveLaw(
            GenBinaryCombine(op1.op, mode,
                             GenBinaryCombine(RtlOp::kAnd, mode, op1.children[0], op0),
                             GenBinaryCombine(RtlOp::kAnd, mode, op1.children[1], op0)),
            state, cfg);
      }
      if (op0.op == RtlOp::kNot && !op0.children.empty() && op1.op == RtlOp::kXor &&
          op1.children.size() == 2) {
        return ApplyDistributiveLaw(
            GenBinaryCombine(RtlOp::kXor, mode,
                             GenBinaryCombine(RtlOp::kIor, mode, op0.children[0], op1.children[0]),
                             GenBinaryCombine(RtlOp::kIor, mode, op0.children[0], op1.children[1])),
            state, cfg);
      }
      if (op1.op == RtlOp::kNot && !op1.children.empty() && op0.op == RtlOp::kXor &&
          op0.children.size() == 2) {
        return ApplyDistributiveLaw(
            GenBinaryCombine(RtlOp::kXor, mode,
                             GenBinaryCombine(RtlOp::kIor, mode, op1.children[0], op0.children[0]),
                             GenBinaryCombine(RtlOp::kIor, mode, op1.children[0], op0.children[1])),
            state, cfg);
      }
      break;
    }
    case RtlOp::kIor:
      if (op1.op == RtlOp::kConstInt && ModeBitSize(mode) <= kHostBitsPerWideInt &&
          (state.NonzeroBits(op0, mode, cfg) &
           ~static_cast<UHostWideInt>(static_cast<HostWideInt>(op1.int_val))) == 0) {
        return op1;
      }
      if (op0.op == RtlOp::kAnd && op0.children.size() == 2 &&
          (RtxEqualP(op0.children[0], op1) || RtxEqualP(op0.children[1], op1)) &&
          !IsSideEffectsP(op0.children[0]) && !IsSideEffectsP(op0.children[1])) {
        return op1;
      }
      if (op0.op == RtlOp::kAnd && op0.children.size() == 2) {
        RtlExpr dist = ApplyDistributiveLaw(
            GenBinaryCombine(RtlOp::kAnd, mode,
                             GenBinaryCombine(RtlOp::kIor, mode, op0.children[0], op1),
                             GenBinaryCombine(RtlOp::kIor, mode, op0.children[1], op1)),
            state, cfg);
        if (dist.op != RtlOp::kIor) {
          return dist;
        }
        x = std::move(dist);
      }
      if (op1.op == RtlOp::kAnd && op1.children.size() == 2) {
        RtlExpr dist = ApplyDistributiveLaw(
            GenBinaryCombine(RtlOp::kAnd, mode,
                             GenBinaryCombine(RtlOp::kIor, mode, op1.children[0], op0),
                             GenBinaryCombine(RtlOp::kIor, mode, op1.children[1], op0)),
            state, cfg);
        if (dist.op != RtlOp::kIor) {
          return dist;
        }
        x = std::move(dist);
      }
      if (((op0.op == RtlOp::kAshift && op1.op == RtlOp::kLshiftrt) ||
           (op1.op == RtlOp::kAshift && op0.op == RtlOp::kLshiftrt)) &&
          op0.children.size() == 2 && op1.children.size() == 2 &&
          RtxEqualP(op0.children[0], op1.children[0]) && op0.children[1].op == RtlOp::kConstInt &&
          op1.children[1].op == RtlOp::kConstInt &&
          op0.children[1].int_val + op1.children[1].int_val == ModeBitSize(mode)) {
        return RtlExpr::MakeBinary(RtlOp::kRotate, mode, op0.children[0],
                                   op0.op == RtlOp::kAshift ? op0.children[1] : op1.children[1]);
      }
      // `combine.c:4670-4686`: fold `(ior (ashiftrt (plus X C1) C) C2)`.
      if (op1.op == RtlOp::kConstInt && op0.op == RtlOp::kAshiftrt && op0.children.size() == 2 &&
          op0.children[0].op == RtlOp::kPlus && op0.children[0].children.size() == 2 &&
          op0.children[0].children[1].op == RtlOp::kConstInt &&
          op0.children[1].op == RtlOp::kConstInt && op0.children[1].int_val >= 0 &&
          op0.children[1].int_val < kHostBitsPerWideInt) {
        const int cnt = static_cast<int>(op0.children[1].int_val);
        const HostWideInt c2 = static_cast<HostWideInt>(op1.int_val);
        const HostWideInt smask = static_cast<HostWideInt>(static_cast<UHostWideInt>(c2) << cnt);
        if ((smask >> cnt) == c2 && (static_cast<UHostWideInt>(smask) &
                                     state.NonzeroBits(op0.children[0], mode, cfg)) == 0) {
          RtlExpr res = op0;
          const UHostWideInt new_c1 = static_cast<UHostWideInt>(static_cast<HostWideInt>(
                                          op0.children[0].children[1].int_val)) |
                                      static_cast<UHostWideInt>(smask);
          res.children[0].children[1] = RtlExpr::MakeConstInt(static_cast<HostWideInt>(new_c1));
          return res;
        }
      }
      break;
    case RtlOp::kXor: {
      int num_neg = 0;
      if (op0.op == RtlOp::kNot && !op0.children.empty()) {
        ++num_neg;
        AssignDetached(&op0, std::move(op0.children[0]));
      }
      if (op1.op == RtlOp::kNot && !op1.children.empty()) {
        ++num_neg;
        AssignDetached(&op1, std::move(op1.children[0]));
      }
      if (num_neg == 2) {
        x.children[0] = op0;
        x.children[1] = op1;
      } else if (num_neg == 1) {
        return GenUnaryCombine(RtlOp::kNot, mode, mode,
                               GenBinaryCombine(RtlOp::kXor, mode, op0, op1));
      }
      if (op0.op == RtlOp::kAnd && op0.children.size() == 2 && !IsSideEffectsP(op1)) {
        if (RtxEqualP(op0.children[1], op1)) {
          return GenBinaryCombine(RtlOp::kAnd, mode,
                                  GenUnaryCombine(RtlOp::kNot, mode, mode, op0.children[0]), op1);
        }
        if (RtxEqualP(op0.children[0], op1)) {
          return GenBinaryCombine(RtlOp::kAnd, mode,
                                  GenUnaryCombine(RtlOp::kNot, mode, mode, op0.children[1]), op1);
        }
      }
      // `STORE_FLAG_VALUE == 1` (`combine.c:4728-4746`).
      if (IsConstIntVal(op1, 1) && RtxClassOf(op0.op) == '<' && op0.children.size() == 2 &&
          ReversibleComparisonP(op0)) {
        return RtlExpr::MakeBinary(ReverseCondition(op0.op), mode, op0.children[0],
                                   op0.children[1]);
      }
      if (IsConstIntVal(op1, 1) && op0.op == RtlOp::kLshiftrt && op0.children.size() == 2 &&
          IsConstIntVal(op0.children[1], ModeBitSize(mode) - 1)) {
        return RtlExpr::MakeBinary(RtlOp::kGe, mode, op0.children[0], RtlExpr::MakeConstInt(0));
      }
      break;
    }
    default:
      break;
  }
  return x;
}

RtlExpr SimplifyIfThenElse(const RtlExpr& x_in, const CombineValueState& state,
                           const CombineTargetConfig& cfg) {
  if (x_in.children.size() != 3) {
    return x_in;
  }
  RtlExpr x = x_in;
  const RtlMachineMode mode = x.mode;
  RtlExpr cond = x.children[0];
  RtlExpr true_arm = x.children[1];
  RtlExpr false_arm = x.children[2];
  RtlOp true_code = cond.op;
  const bool comparison_p = RtxClassOf(true_code) == '<' && cond.children.size() == 2;

  // `STORE_FLAG_VALUE == 1` (`combine.c:3932-3940`).
  if (comparison_p && IsConstIntVal(true_arm, 1) && IsConstIntVal(false_arm, 0)) {
    return GenBinaryCombine(true_code, mode, cond.children[0], cond.children[1]);
  }
  if (comparison_p && ReversibleComparisonP(cond) && IsConstIntVal(true_arm, 0) &&
      IsConstIntVal(false_arm, 1)) {
    return GenBinaryCombine(ReverseCondition(true_code), mode, cond.children[0], cond.children[1]);
  }

  // `combine.c:3945-3991`: simplify arms given branch condition.
  if (comparison_p && ReversibleComparisonP(cond) && cond.children[0].op == RtlOp::kReg) {
    const RtlExpr from = cond.children[0];
    RtlOp tcode = true_code;
    RtlOp fcode = ReverseCondition(tcode);
    RtlExpr tval = cond.children[1];
    RtlExpr fval = tval;
    bool swapped = false;
    if (fcode == RtlOp::kEq) {
      swapped = true;
      tcode = RtlOp::kEq;
      fcode = RtlOp::kNe;
      std::swap(true_arm, false_arm);
    }
    if (tcode == RtlOp::kEq && IsConstIntVal(tval, 0)) {
      const UHostWideInt nzb = state.NonzeroBits(from, from.mode, cfg);
      if (ExactLog2U32(nzb) >= 0) {
        fcode = RtlOp::kEq;
        fval = RtlExpr::MakeConstInt(static_cast<HostWideInt>(nzb));
      } else if (state.NumSignBitCopies(from, from.mode, cfg) == ModeBitSize(from.mode)) {
        fcode = RtlOp::kEq;
        fval = RtlExpr::MakeConstInt(-1);
      }
    }
    const RtlExpr pc = RtlExpr::MakePc();
    if (RegMentionedInExpr(from, true_arm)) {
      true_arm = Subst(KnownCond(true_arm, tcode, from, tval), pc, pc, false, false, state, cfg);
    }
    if (RegMentionedInExpr(from, false_arm)) {
      false_arm = Subst(KnownCond(false_arm, fcode, from, fval), pc, pc, false, false, state, cfg);
    }
    x.children[1] = swapped ? false_arm : true_arm;
    x.children[2] = swapped ? true_arm : false_arm;
    true_arm = x.children[1];
    false_arm = x.children[2];
    true_code = cond.op;
  }

  // `combine.c:3999-4021`: canonicalize arm order (e.g., `(pc)` into false arm).
  if (comparison_p && ReversibleComparisonP(cond) &&
      (true_arm.op == RtlOp::kPc ||
       (IsConstantP(true_arm) && false_arm.op != RtlOp::kConstInt && false_arm.op != RtlOp::kPc) ||
       IsConstIntVal(true_arm, 0) ||
       (IsSimpleOperandOrSubreg(true_arm) && RtxClassOf(false_arm.op) != 'o') ||
       RegMentionedInExpr(true_arm, false_arm) || RtxEqualP(false_arm, cond.children[0]))) {
    true_code = ReverseCondition(true_code);
    cond = GenBinaryCombine(true_code, cond.mode, cond.children[0], cond.children[1]);
    x.children[0] = cond;
    x.children[1] = false_arm;
    x.children[2] = true_arm;
    std::swap(true_arm, false_arm);
  }

  if (RtxEqualP(true_arm, false_arm) && !IsSideEffectsP(cond)) {
    return true_arm;
  }

  // `combine.c:4030-4067`: `ABS`, `NEG(ABS)`, `SMIN`/`SMAX`/`UMIN`/`UMAX`.
  if (IsIntModeForCombine(mode) && false_arm.op == RtlOp::kNeg && !false_arm.children.empty() &&
      RtxEqualP(true_arm, false_arm.children[0]) && comparison_p &&
      RtxEqualP(true_arm, cond.children[0]) && !IsSideEffectsP(true_arm)) {
    if (true_code == RtlOp::kGt || true_code == RtlOp::kGe) {
      return GenUnaryCombine(RtlOp::kAbs, mode, mode, true_arm);
    }
    if (true_code == RtlOp::kLt || true_code == RtlOp::kLe) {
      return GenUnaryCombine(RtlOp::kNeg, mode, mode,
                             GenUnaryCombine(RtlOp::kAbs, mode, mode, true_arm));
    }
  }
  if (!IsFloatModeForCombine(mode) && comparison_p && RtxEqualP(cond.children[0], true_arm) &&
      RtxEqualP(cond.children[1], false_arm) && !IsSideEffectsP(cond)) {
    switch (true_code) {
      case RtlOp::kGe:
      case RtlOp::kGt:
        return GenBinaryCombine(RtlOp::kSmax, mode, true_arm, false_arm);
      case RtlOp::kLe:
      case RtlOp::kLt:
        return GenBinaryCombine(RtlOp::kSmin, mode, true_arm, false_arm);
      case RtlOp::kGeu:
      case RtlOp::kGtu:
        return GenBinaryCombine(RtlOp::kUmax, mode, true_arm, false_arm);
      case RtlOp::kLeu:
      case RtlOp::kLtu:
        return GenBinaryCombine(RtlOp::kUmin, mode, true_arm, false_arm);
      default:
        break;
    }
  }

  // `combine.c:4078-4186` (`STORE_FLAG_VALUE == 1`): `(if_then_else COND (OP Z C1) Z)`.
  if (comparison_p && mode != RtlMachineMode::kVoid && mode != RtlMachineMode::kNone &&
      !IsSideEffectsP(x)) {
    const RtlExpr t = MakeCompoundOperation(true_arm, RtlOp::kSet, state, cfg);
    const RtlExpr f = MakeCompoundOperation(false_arm, RtlOp::kSet, state, cfg);
    RtlOp op = RtlOp::kNil;
    RtlOp extend_op = RtlOp::kNil;
    RtlMachineMode m = mode;
    std::optional<RtlExpr> c1;
    auto is_id_zero_op = [](RtlOp o) {
      return o == RtlOp::kPlus || o == RtlOp::kMinus || o == RtlOp::kIor || o == RtlOp::kXor ||
             o == RtlOp::kAshift || o == RtlOp::kLshiftrt || o == RtlOp::kAshiftrt;
    };
    auto is_comm_id_zero_op = [](RtlOp o) {
      return o == RtlOp::kPlus || o == RtlOp::kIor || o == RtlOp::kXor;
    };
    if (is_id_zero_op(t.op) && t.children.size() == 2 && RtxEqualP(t.children[0], f)) {
      op = t.op;
      c1 = t.children[1];
    } else if (is_comm_id_zero_op(t.op) && t.children.size() == 2 && RtxEqualP(t.children[1], f)) {
      op = t.op;
      c1 = t.children[0];
    } else if ((t.op == RtlOp::kSignExtend || t.op == RtlOp::kZeroExtend) && !t.children.empty() &&
               t.children[0].children.size() == 2) {
      // Verbatim `combine.c:4101-4170`: 4 `SIGN_EXTEND`/`ZERO_EXTEND` subreg arms.
      const RtlExpr& inner = t.children[0];
      const bool check_left = is_id_zero_op(inner.op) && inner.children[0].op == RtlOp::kSubreg &&
                              !inner.children[0].children.empty() &&
                              IsSubregLowpartP(inner.children[0], cfg) &&
                              RtxEqualP(inner.children[0].children[0], f);
      const bool check_right =
          !check_left && is_comm_id_zero_op(inner.op) && inner.children[1].op == RtlOp::kSubreg &&
          !inner.children[1].children.empty() && IsSubregLowpartP(inner.children[1], cfg) &&
          RtxEqualP(inner.children[1].children[0], f);
      if (check_left || check_right) {
        const RtlExpr& sub = check_left ? inner.children[0] : inner.children[1];
        const bool ok_ext =
            (t.op == RtlOp::kSignExtend)
                ? (state.NumSignBitCopies(f, f.mode, cfg) >
                   ModeBitSize(mode) - ModeBitSize(sub.mode))
                : (ModeBitSize(mode) <= kHostBitsPerWideInt &&
                   (state.NonzeroBits(f, f.mode, cfg) & ~ModeMask32(sub.mode)) == 0);
        if (ok_ext) {
          c1 = check_left ? inner.children[1] : inner.children[0];
          op = inner.op;
          extend_op = t.op;
          m = inner.mode;
        }
      }
    }
    if (c1.has_value()) {
      const RtlExpr pc = RtlExpr::MakePc();
      RtlExpr flag = Subst(GenBinaryCombine(true_code, m, cond.children[0], cond.children[1]), pc,
                           pc, false, false, state, cfg);
      RtlExpr scaled = GenBinaryCombine(
          RtlOp::kMult, m, flag, GenBinaryCombine(RtlOp::kMult, m, *c1, RtlExpr::MakeConstInt(1)));
      scaled = Subst(scaled, pc, pc, false, false, state, cfg);
      RtlExpr temp = GenBinaryCombine(op, m, GenLowpartForCombine(m, f, cfg), scaled);
      if (extend_op != RtlOp::kNil) {
        temp = GenUnaryCombine(extend_op, mode, m, temp);
      }
      return temp;
    }
  }

  // `combine.c:4194-4203`: `(if_then_else (ne A 0) C1 0)` -> `(ashift A log2(C1))`.
  if (true_code == RtlOp::kNe && cond.children.size() == 2 && IsConstIntVal(cond.children[1], 0) &&
      IsConstIntVal(false_arm, 0) && true_arm.op == RtlOp::kConstInt) {
    const UHostWideInt tv = static_cast<UHostWideInt>(static_cast<HostWideInt>(true_arm.int_val));
    int bit = -1;
    if (state.NonzeroBits(cond.children[0], mode, cfg) == 1U && (bit = ExactLog2U32(tv)) >= 0) {
      return SimplifyShiftConst(nullptr, RtlOp::kAshift, mode,
                                GenLowpartForCombine(mode, cond.children[0], cfg), bit, state, cfg);
    }
    if (state.NumSignBitCopies(cond.children[0], mode, cfg) == ModeBitSize(mode) &&
        (bit = ExactLog2U32(UHostWideInt{0} - tv)) >= 0) {
      return SimplifyShiftConst(nullptr, RtlOp::kAshift, mode,
                                GenLowpartForCombine(mode, cond.children[0], cfg), bit, state, cfg);
    }
  }
  return x;
}

RtlOp SimplifyComparison(RtlOp code, RtlExpr* pop0, RtlExpr* pop1, const CombineValueState& state,
                         const CombineTargetConfig& cfg) {
  RtlExpr op0 = *pop0;
  RtlExpr op1 = *pop1;

  // `combine.c:8728-8863`: symmetric reductions on both operands.
  while (true) {
    if (op0.op == op1.op && op0.children.size() == 2 && op1.children.size() == 2 &&
        ModeBitSize(op0.mode) > 0 && ModeBitSize(op0.mode) <= kHostBitsPerWideInt &&
        ((op0.op == RtlOp::kRotate && (code == RtlOp::kNe || code == RtlOp::kEq)) ||
         ((op0.op == RtlOp::kLshiftrt || op0.op == RtlOp::kAshift) && code != RtlOp::kGt &&
          code != RtlOp::kLt && code != RtlOp::kGe && code != RtlOp::kLe) ||
         (op0.op == RtlOp::kAshiftrt && code != RtlOp::kGtu && code != RtlOp::kLtu &&
          code != RtlOp::kGeu)) &&
        op0.children[1].op == RtlOp::kConstInt && op0.children[1].int_val >= 0 &&
        op0.children[1].int_val < kHostBitsPerWideInt &&
        RtxEqualP(op0.children[1], op1.children[1])) {
      const int amt = static_cast<int>(op0.children[1].int_val);
      UHostWideInt mask = ModeMask32(op0.mode);
      if (op0.op == RtlOp::kLshiftrt || op0.op == RtlOp::kAshiftrt) {
        mask &= (mask >> amt) << amt;
      } else if (op0.op == RtlOp::kAshift) {
        mask = (mask & (mask << amt)) >> amt;
      }
      if ((state.NonzeroBits(op0.children[0], op0.mode, cfg) & ~mask) == 0 &&
          (state.NonzeroBits(op1.children[0], op0.mode, cfg) & ~mask) == 0) {
        AssignDetached(&op0, std::move(op0.children[0]));
        AssignDetached(&op1, std::move(op1.children[0]));
        continue;
      }
      break;
    }
    if (op0.op == RtlOp::kAnd && op1.op == RtlOp::kAnd && op0.children.size() == 2 &&
        op1.children.size() == 2 && op0.children[1].op == RtlOp::kConstInt &&
        op1.children[1].op == RtlOp::kConstInt) {
      const RtlExpr& inner_op0 = op0.children[0];
      const RtlExpr& inner_op1 = op1.children[0];
      const UHostWideInt c0 =
          static_cast<UHostWideInt>(static_cast<HostWideInt>(op0.children[1].int_val));
      const UHostWideInt c1 =
          static_cast<UHostWideInt>(static_cast<HostWideInt>(op1.children[1].int_val));
      // Verbatim `combine.c:8814-8834` (preserving C operator precedence of
      // `(0 == (~c0)) & nonzero_bits(...)` and `GET_MODE (SUBREG_REG (op0))`).
      if (inner_op0.op == RtlOp::kSubreg && inner_op1.op == RtlOp::kSubreg &&
          !inner_op0.children.empty() && !inner_op1.children.empty() &&
          ModeByteSizeForCombine(inner_op0.mode) >
              ModeByteSizeForCombine(inner_op0.children[0].mode) &&
          inner_op0.children[0].mode == inner_op1.children[0].mode &&
          ModeBitSize(inner_op0.mode) <= kHostBitsPerWideInt &&
          (((~c0 == 0U ? UHostWideInt{1} : UHostWideInt{0}) &
            state.NonzeroBits(inner_op0.children[0], inner_op0.mode, cfg)) != 0U) &&
          (((~c1 == 0U ? UHostWideInt{1} : UHostWideInt{0}) &
            state.NonzeroBits(inner_op1.children[0], inner_op1.children[0].mode, cfg)) != 0U)) {
        AssignDetached(&op0, inner_op0.children[0]);
        AssignDetached(&op1, inner_op1.children[0]);
        code = UnsignedCondition(code);
        continue;
      }
      if (c0 == c1) {
        const int bits = ExactLog2U32(c0 + 1U);
        const RtlMachineMode tmode = ModeForSizeInt(bits);
        if (tmode != RtlMachineMode::kBlk &&
            ModeByteSizeForCombine(tmode) < ModeByteSizeForCombine(op0.mode)) {
          op0 = GenLowpartForCombine(tmode, inner_op0, cfg);
          op1 = GenLowpartForCombine(tmode, inner_op1, cfg);
          code = UnsignedCondition(code);
          continue;
        }
      }
      break;
    }
    if ((op0.op == RtlOp::kNot && op1.op == RtlOp::kNot && !op0.children.empty() &&
         !op1.children.empty()) ||
        (op0.op == RtlOp::kNeg && op1.op == RtlOp::kNeg && !op0.children.empty() &&
         !op1.children.empty() && (code == RtlOp::kEq || code == RtlOp::kNe))) {
      AssignDetached(&op0, std::move(op0.children[0]));
      AssignDetached(&op1, std::move(op1.children[0]));
      code = SwapCondition(code);
      continue;
    }
    break;
  }

  if (IsConstantP(op0)) {
    std::swap(op0, op1);
    code = SwapCondition(code);
  }

  // `combine.c:8878-9603`: simplify comparisons against `CONST_INT`.
  while (op1.op == RtlOp::kConstInt) {
    const RtlMachineMode mode = op0.mode;
    const bool mode_void = (mode == RtlMachineMode::kVoid || mode == RtlMachineMode::kNone);
    if (!IsIntModeForCombine(mode) &&
        !(mode_void && (IsCompareOp(op0) || RtxClassOf(op0.op) == '<'))) {
      break;
    }
    const int mode_width = ModeBitSize(mode);
    const UHostWideInt mask = ModeMask32(mode);
    HostWideInt const_op = static_cast<HostWideInt>(op1.int_val);
    if (mode_width > 0 && mode_width <= kHostBitsPerWideInt) {
      const_op = static_cast<HostWideInt>(static_cast<UHostWideInt>(const_op) & mask);
    }
    if (const_op != 0 &&
        (code == RtlOp::kEq || code == RtlOp::kNe || code == RtlOp::kGe || code == RtlOp::kGeu ||
         code == RtlOp::kLt || code == RtlOp::kLtu) &&
        mode_width > 0 && mode_width <= kHostBitsPerWideInt &&
        ExactLog2U32(static_cast<UHostWideInt>(const_op)) >= 0 &&
        state.NonzeroBits(op0, mode, cfg) == static_cast<UHostWideInt>(const_op)) {
      code = (code == RtlOp::kEq || code == RtlOp::kGe || code == RtlOp::kGeu) ? RtlOp::kNe
                                                                               : RtlOp::kEq;
      op1 = RtlExpr::MakeConstInt(0);
      const_op = 0;
    }
    if (const_op == -1 &&
        (code == RtlOp::kEq || code == RtlOp::kNe || code == RtlOp::kGt || code == RtlOp::kLe ||
         code == RtlOp::kGeu || code == RtlOp::kLtu) &&
        mode_width > 0 && state.NumSignBitCopies(op0, mode, cfg) == mode_width) {
      code = (code == RtlOp::kEq || code == RtlOp::kLe || code == RtlOp::kGeu) ? RtlOp::kNe
                                                                               : RtlOp::kEq;
      op1 = RtlExpr::MakeConstInt(0);
      const_op = 0;
    }
    code = CanonicalizeConstComparison(code, op0, mode, mode_width, &const_op, &op1, state, cfg);
    const bool sign_bit_p = ((code == RtlOp::kLt || code == RtlOp::kGe) && const_op == 0);
    if (sign_bit_p && mode_width > 0 && mode_width <= kHostBitsPerWideInt) {
      op0 = ForceToMode(op0, mode, UHostWideInt{1} << (mode_width - 1), nullptr, false, state, cfg);
    }
    if (!StepConstComparisonOp0(&code, &op0, &op1, mode, mode_width, mask, const_op, state, cfg)) {
      break;
    }
  }

  // `combine.c:9612-9686`: compound ops, SUBREG stripping, & `cmpsi` widening.
  op0 = MakeCompoundOperation(op0, IsConstIntVal(op1, 0) ? RtlOp::kEq : RtlOp::kSet, state, cfg);
  op1 = MakeCompoundOperation(op1, RtlOp::kSet, state, cfg);

  if (op0.op == RtlOp::kSubreg && !op0.children.empty() && IsSubregLowpartP(op0, cfg) &&
      IsIntModeForCombine(op0.mode) && (code == RtlOp::kNe || code == RtlOp::kEq)) {
    const RtlExpr& inner = op0.children[0];
    if (ModeByteSizeForCombine(op0.mode) > ModeByteSizeForCombine(inner.mode)) {
      AssignDetached(&op0, inner);
      op1 = GenLowpartForCombine(op0.mode, op1, cfg);
    } else if (ModeBitSize(inner.mode) <= kHostBitsPerWideInt &&
               (state.NonzeroBits(inner, inner.mode, cfg) & ~ModeMask32(op0.mode)) == 0) {
      const RtlExpr tem = GenLowpartForCombine(inner.mode, op1, cfg);
      if ((state.NonzeroBits(tem, inner.mode, cfg) & ~ModeMask32(op0.mode)) == 0) {
        AssignDetached(&op0, inner);
        op1 = tem;
      }
    }
  }

  // MIPS has `HAVE_cmpsi` (`SImode`) but not `QI`/`HI` (`combine.c:9644-9685`).
  const RtlMachineMode cur_mode = op0.mode;
  if (IsIntModeForCombine(cur_mode) && ModeByteSizeForCombine(cur_mode) < cfg.UnitsPerWord() &&
      ModeBitSize(cur_mode) < kHostBitsPerWideInt) {
    const RtlMachineMode tmode = RtlMachineMode::kSi;
    const bool eq_or_uns = (code == RtlOp::kEq || code == RtlOp::kNe || code == RtlOp::kGeu ||
                            code == RtlOp::kGtu || code == RtlOp::kLeu || code == RtlOp::kLtu);
    if ((eq_or_uns && (state.NonzeroBits(op0, tmode, cfg) & ~ModeMask32(cur_mode)) == 0 &&
         (state.NonzeroBits(op1, tmode, cfg) & ~ModeMask32(cur_mode)) == 0) ||
        (state.NumSignBitCopies(op0, tmode, cfg) > ModeBitSize(tmode) - ModeBitSize(cur_mode) &&
         state.NumSignBitCopies(op1, tmode, cfg) > ModeBitSize(tmode) - ModeBitSize(cur_mode))) {
      op0 = GenLowpartForCombine(tmode, op0, cfg);
      op1 = GenLowpartForCombine(tmode, op1, cfg);
    } else if (IsConstIntVal(op1, 0) && (code == RtlOp::kLt || code == RtlOp::kGe)) {
      op0 = GenBinaryCombine(RtlOp::kAnd, tmode, GenLowpartForCombine(tmode, op0, cfg),
                             RtlExpr::MakeConstInt(static_cast<HostWideInt>(
                                 UHostWideInt{1} << (ModeBitSize(cur_mode) - 1))));
      code = (code == RtlOp::kLt) ? RtlOp::kNe : RtlOp::kEq;
    }
  }

  *pop0 = std::move(op0);
  *pop1 = std::move(op1);
  return code;
}

RtlExpr MakeFieldAssignment(const RtlExpr& x, const CombineValueState& state,
                            const CombineTargetConfig& cfg) {
  if (!x.IsSet()) {
    return x;
  }
  const RtlExpr& dest = x.SetDest();
  const RtlExpr& src = x.SetSrc();
  auto matches_dest = [&](const RtlExpr& cand) {
    if (RtxEqualP(dest, cand)) {
      return true;
    }
    const std::optional<RtlExpr> lv_c = state.GetLastValue(cand, cfg);
    if (lv_c.has_value() && RtxEqualP(dest, *lv_c)) {
      return true;
    }
    const std::optional<RtlExpr> lv_d = state.GetLastValue(dest, cfg);
    return lv_d.has_value() && RtxEqualP(*lv_d, cand);
  };
  if (src.op == RtlOp::kAnd && src.children.size() == 2 && src.children[0].op == RtlOp::kRotate &&
      src.children[0].children.size() == 2 && IsConstIntVal(src.children[0].children[0], -2) &&
      matches_dest(src.children[1])) {
    if (std::optional<RtlExpr> assign =
            MakeExtraction(RtlMachineMode::kVoid, dest, 0, &src.children[0].children[1], 1, true,
                           true, false, state, cfg);
        assign.has_value()) {
      return RtlExpr::MakeSet(*assign, RtlExpr::MakeConstInt(0));
    }
  } else if (src.op == RtlOp::kAnd && src.children.size() == 2 &&
             src.children[0].op == RtlOp::kSubreg && !src.children[0].children.empty() &&
             IsSubregLowpartP(src.children[0], cfg) &&
             ModeByteSizeForCombine(src.children[0].mode) <
                 ModeByteSizeForCombine(src.children[0].children[0].mode) &&
             src.children[0].children[0].op == RtlOp::kRotate &&
             src.children[0].children[0].children.size() == 2 &&
             IsConstIntVal(src.children[0].children[0].children[0], -2) &&
             matches_dest(src.children[1])) {
    // Verbatim `combine.c:6482-6496`: narrowed `SUBREG(ROTATE(-2, pos))`.
    if (std::optional<RtlExpr> assign =
            MakeExtraction(RtlMachineMode::kVoid, dest, 0, &src.children[0].children[0].children[1],
                           1, true, true, false, state, cfg);
        assign.has_value()) {
      return RtlExpr::MakeSet(*assign, RtlExpr::MakeConstInt(0));
    }
  }
  if (src.op == RtlOp::kIor && src.children.size() == 2 && src.children[0].op == RtlOp::kAshift &&
      src.children[0].children.size() == 2 && IsConstIntVal(src.children[0].children[0], 1) &&
      matches_dest(src.children[1])) {
    if (std::optional<RtlExpr> assign =
            MakeExtraction(RtlMachineMode::kVoid, dest, 0, &src.children[0].children[1], 1, true,
                           true, false, state, cfg);
        assign.has_value()) {
      return RtlExpr::MakeSet(*assign, RtlExpr::MakeConstInt(1));
    }
  }
  HostWideInt c1 = 0;
  const RtlExpr* other = nullptr;
  if (src.op == RtlOp::kIor && src.children.size() == 2) {
    if (src.children[0].op == RtlOp::kAnd && src.children[0].children.size() == 2 &&
        src.children[0].children[1].op == RtlOp::kConstInt &&
        matches_dest(src.children[0].children[0])) {
      c1 = static_cast<HostWideInt>(src.children[0].children[1].int_val);
      other = &src.children[1];
    } else if (src.children[1].op == RtlOp::kAnd && src.children[1].children.size() == 2 &&
               src.children[1].children[1].op == RtlOp::kConstInt &&
               matches_dest(src.children[1].children[0])) {
      c1 = static_cast<HostWideInt>(src.children[1].children[1].int_val);
      other = &src.children[0];
    }
  }
  if (other == nullptr) {
    return x;
  }
  int len = 0;
  const int pos = GetPosFromMask(static_cast<UHostWideInt>(c1) ^ ModeMask32(dest.mode), &len);
  if (pos < 0 || pos + len > ModeBitSize(dest.mode) ||
      (ModeBitSize(other->mode) <= kHostBitsPerWideInt &&
       (static_cast<UHostWideInt>(c1) & state.NonzeroBits(*other, other->mode, cfg)) != 0)) {
    return x;
  }
  std::optional<RtlExpr> assign =
      MakeExtraction(RtlMachineMode::kVoid, dest, pos, nullptr, len, true, true, false, state, cfg);
  if (!assign.has_value()) {
    return x;
  }
  const RtlMachineMode amode = (assign->op == RtlOp::kStrictLowPart && !assign->children.empty())
                                   ? assign->children[0].mode
                                   : assign->mode;
  const UHostWideInt field_mask =
      (ModeBitSize(amode) >= kHostBitsPerWideInt || len >= kHostBitsPerWideInt)
          ? ModeMask32(amode)
          : ((UHostWideInt{1} << len) - 1U);
  const RtlExpr new_src =
      ForceToMode(SimplifyShiftConst(nullptr, RtlOp::kLshiftrt, src.mode, *other, pos, state, cfg),
                  amode, field_mask, &dest, false, state, cfg);
  return RtlExpr::MakeSet(*assign, new_src);
}

RtlExpr SimplifySet(const RtlExpr& x_in, const CombineValueState& state,
                    const CombineTargetConfig& cfg, CombineStreamContext* stream_ctx) {
  if (!x_in.IsSet()) {
    return x_in;
  }
  RtlExpr dest = x_in.SetDest();
  RtlExpr src = x_in.SetSrc();
  const RtlMachineMode mode =
      (src.mode != RtlMachineMode::kVoid && src.mode != RtlMachineMode::kNone) ? src.mode
                                                                               : dest.mode;
  if (dest.op == RtlOp::kPc && src.op == RtlOp::kReturn) {
    return src;
  }
  if (IsIntModeForCombine(mode)) {
    src = ForceToMode(src, mode, ModeMask32(mode), nullptr, false, state, cfg);
  }
  if (!SimplifySetCompare(&dest, &src, state, cfg, stream_ctx) && !IsCompareOp(src)) {
    src = MakeCompoundOperation(src, RtlOp::kSet, state, cfg);
  }

  // `combine.c:4377-4405` (`WORD_REGISTER_OPERATIONS` defined on MIPS):
  // `(set reg (subreg:M1 (op:M2 ...) 0))` -> `(set (subreg:M2 reg) (op:M2 ...))`
  // when M1 and M2 occupy the same number of words.
  if (src.op == RtlOp::kSubreg && !src.children.empty() && IsSubregLowpartP(src, cfg) &&
      RtxClassOf(src.children[0].op) != 'o' &&
      RegWordCount(src.mode, cfg) == RegWordCount(src.children[0].mode, cfg) &&
      (dest.op == RtlOp::kReg || (dest.op == RtlOp::kSubreg && !dest.children.empty() &&
                                  dest.children[0].op == RtlOp::kReg))) {
    dest = GenLowpartForCombine(src.children[0].mode, dest, cfg);
    AssignDetached(&src, std::move(src.children[0]));
  }

  // `combine.c:4412-4424` (`LOAD_EXTEND_OP == ZERO_EXTEND` on MIPS):
  // paradoxical `(subreg:M (mem:N addr) 0)` -> `(zero_extend:M (mem:N addr))`.
  if (src.op == RtlOp::kSubreg && !src.children.empty() && IsSubregLowpartP(src, cfg) &&
      src.int_val == 0 &&
      ModeByteSizeForCombine(src.mode) > ModeByteSizeForCombine(src.children[0].mode) &&
      src.children[0].op == RtlOp::kMem) {
    src = RtlExpr::MakeUnary(RtlOp::kZeroExtend, src.mode, src.children[0]);
  }

  // `combine.c:4433-4477`: conditional move vs logical branchless expand
  // (`optabs.c:3196-3203`, `mips.md:6579, 6673`: `HAVE_movsicc` only when
  // `mips_isa >= 4` and `src.mode == SImode`).
  const bool can_cmov = cfg.mips_isa >= 4 && src.mode == RtlMachineMode::kSi;
  if (dest.op != RtlOp::kPc && src.op == RtlOp::kIfThenElse && src.children.size() == 3 &&
      IsIntModeForCombine(src.mode) && !can_cmov &&
      (src.children[0].op == RtlOp::kEq || src.children[0].op == RtlOp::kNe) &&
      src.children[0].children.size() == 2 && IsConstIntVal(src.children[0].children[1], 0) &&
      src.mode == src.children[0].children[0].mode &&
      state.NumSignBitCopies(src.children[0].children[0], src.mode, cfg) == ModeBitSize(src.mode) &&
      !IsSideEffectsP(src)) {
    const RtlExpr& mask_reg = src.children[0].children[0];
    RtlExpr t = (src.children[0].op == RtlOp::kNe) ? src.children[1] : src.children[2];
    RtlExpr f = (src.children[0].op == RtlOp::kNe) ? src.children[2] : src.children[1];
    RtlExpr term1 = RtlExpr::MakeConstInt(0);
    if (t.op == RtlOp::kIor && t.children.size() == 2 && RtxEqualP(t.children[0], f)) {
      term1 = f;
      AssignDetached(&t, std::move(t.children[1]));
      f = RtlExpr::MakeConstInt(0);
    } else if (t.op == RtlOp::kIor && t.children.size() == 2 && RtxEqualP(t.children[1], f)) {
      term1 = f;
      AssignDetached(&t, std::move(t.children[0]));
      f = RtlExpr::MakeConstInt(0);
    } else if (f.op == RtlOp::kIor && f.children.size() == 2 && RtxEqualP(f.children[0], t)) {
      term1 = t;
      AssignDetached(&f, std::move(f.children[1]));
      t = RtlExpr::MakeConstInt(0);
    } else if (f.op == RtlOp::kIor && f.children.size() == 2 && RtxEqualP(f.children[1], t)) {
      term1 = t;
      AssignDetached(&f, std::move(f.children[0]));
      t = RtlExpr::MakeConstInt(0);
    }
    const RtlExpr term2 = GenBinaryCombine(RtlOp::kAnd, src.mode, mask_reg, t);
    const RtlExpr term3 = GenBinaryCombine(
        RtlOp::kAnd, src.mode, GenUnaryCombine(RtlOp::kNot, src.mode, src.mode, mask_reg), f);
    src = GenBinaryCombine(RtlOp::kIor, src.mode,
                           GenBinaryCombine(RtlOp::kIor, src.mode, term1, term2), term3);
  }

  if (IsClobberZero(src)) {
    return src;
  }
  if (IsClobberZero(dest)) {
    return dest;
  }
  return MakeFieldAssignment(RtlExpr::MakeSet(std::move(dest), std::move(src)), state, cfg);
}

RtlExpr SimplifyRtx(const RtlExpr& x_in, RtlMachineMode op0_mode, bool last, bool in_dest,
                    const CombineValueState& state, const CombineTargetConfig& cfg,
                    CombineStreamContext* stream_ctx) {
  RtlExpr x = x_in;
  RtlOp code = x.op;
  const RtlMachineMode mode = x.mode;

  // `combine.c:2975-2986`: canonicalize commutative operands.
  if (RtxClassOf(code) == 'c' && x.children.size() == 2 &&
      ((IsConstantP(x.children[0]) && x.children[1].op != RtlOp::kConstInt) ||
       (RtxClassOf(x.children[0].op) == 'o' && RtxClassOf(x.children[1].op) != 'o') ||
       (x.children[0].op == RtlOp::kSubreg && !x.children[0].children.empty() &&
        RtxClassOf(x.children[0].children[0].op) == 'o' && RtxClassOf(x.children[1].op) != 'o'))) {
    std::swap(x.children[0], x.children[1]);
  }

  // `combine.c:3006-3027`: swap `(ashiftrt (plus (ashift A C) C5) C)` in PLUS/MINUS/MULT.
  if ((code == RtlOp::kPlus || code == RtlOp::kMinus || code == RtlOp::kMult) &&
      x.children.size() == 2 && x.children[0].op == RtlOp::kAshiftrt &&
      x.children[0].children.size() == 2 && x.children[0].children[0].op == RtlOp::kPlus &&
      x.children[0].children[0].children.size() == 2 &&
      x.children[0].children[0].children[0].op == RtlOp::kAshift &&
      x.children[0].children[0].children[0].children.size() == 2 &&
      x.children[0].children[1].op == RtlOp::kConstInt &&
      RtxEqualP(x.children[0].children[0].children[0].children[1], x.children[0].children[1]) &&
      x.children[0].children[0].children[1].op == RtlOp::kConstInt) {
    if (std::optional<RtlExpr> shifted =
            SimplifyBinaryOperation(RtlOp::kAshiftrt, mode, x.children[0].children[0].children[1],
                                    x.children[0].children[1]);
        shifted.has_value()) {
      const int amt = static_cast<int>(x.children[0].children[1].int_val);
      RtlExpr inner = SimplifyShiftConst(
          nullptr, RtlOp::kAshiftrt, mode,
          SimplifyShiftConst(nullptr, RtlOp::kAshift, mode,
                             x.children[0].children[0].children[0].children[0], amt, state, cfg),
          amt, state, cfg);
      x.children[0] = GenBinaryCombine(RtlOp::kPlus, mode, inner, *shifted);
    }
  }

  // `combine.c:3036-3099`: apply simple op to arms of `IF_THEN_ELSE`.
  const char cls0 = RtxClassOf(code);
  const bool complex_arg =
      ((cls0 == '2' || cls0 == 'c' || cls0 == '<') && x.children.size() == 2 &&
       (!IsSimpleOperandOrSubreg(x.children[0]) || !IsSimpleOperandOrSubreg(x.children[1]))) ||
      (cls0 == '1' && x.children.size() == 1 && !IsSimpleOperandOrSubreg(x.children[0]));
  if (complex_arg) {
    RtlExpr t_arm;
    RtlExpr f_arm;
    if (std::optional<RtlExpr> cond = IfThenElseCond(x, &t_arm, &f_arm, state, cfg);
        cond.has_value()) {
      RtlExpr cop1 = RtlExpr::MakeConstInt(0);
      const RtlOp cond_code = SimplifyComparison(RtlOp::kNe, &*cond, &cop1, state, cfg);
      if (cond_code == RtlOp::kNe && RtxClassOf(cond->op) == '<') {
        return x;
      }
      const RtlExpr pc = RtlExpr::MakePc();
      t_arm = Subst(t_arm, pc, pc, false, false, state, cfg);
      f_arm = Subst(f_arm, pc, pc, false, false, state, cfg);
      if (IsConstIntVal(t_arm, 1) && IsConstIntVal(f_arm, 0)) {
        x = GenBinaryCombine(cond_code, mode, *cond, cop1);
      } else if (IsConstIntVal(t_arm, 0) && IsConstIntVal(f_arm, 1)) {
        x = GenBinaryCombine(ReverseCondition(cond_code), mode, *cond, cop1);
      } else if (IsConstIntVal(t_arm, -1) && IsConstIntVal(f_arm, 0)) {
        x = GenUnaryCombine(RtlOp::kNeg, mode, mode,
                            GenBinaryCombine(cond_code, mode, *cond, cop1));
      } else if (IsConstIntVal(f_arm, -1) && IsConstIntVal(t_arm, 0)) {
        x = GenUnaryCombine(RtlOp::kNeg, mode, mode,
                            GenBinaryCombine(ReverseCondition(cond_code), mode, *cond, cop1));
      } else {
        return RtlExpr::MakeIfThenElse(
            GenBinaryCombine(cond_code, RtlMachineMode::kVoid, *cond, cop1), t_arm, f_arm, mode);
      }
      code = x.op;
      op0_mode = RtlMachineMode::kVoid;
    }
  }

  // `combine.c:3103-3130`: constant folding & algebraic identities.
  std::optional<RtlExpr> folded;
  const char cls = RtxClassOf(code);
  if (cls == '1' && x.children.size() == 1) {
    folded = SimplifyUnaryOperation(code, mode, x.children[0], op0_mode);
  } else if (cls == '<' && x.children.size() == 2) {
    // Verbatim `combine.c:3110-3111`: pass `op0_mode` directly without fallback.
    folded = SimplifyRelationalOperation(code, op0_mode, x.children[0], x.children[1]);
  } else if ((cls == 'c' || cls == '2') && x.children.size() == 2) {
    folded = SimplifyBinaryOperation(code, mode, x.children[0], x.children[1]);
  } else if ((cls == 'b' || cls == '3') && x.children.size() == 3) {
    folded =
        SimplifyTernaryOperation(code, mode, op0_mode, x.children[0], x.children[1], x.children[2]);
  }
  if (folded.has_value()) {
    x = std::move(*folded);
    code = x.op;
  }

  // `combine.c:3133-3138`: inverse distributive law.
  if (code == RtlOp::kPlus || code == RtlOp::kMinus || code == RtlOp::kAnd || code == RtlOp::kIor ||
      code == RtlOp::kXor) {
    x = ApplyDistributiveLaw(x, state, cfg);
    code = x.op;
  }

  // `combine.c:3143-3183`: associative operand folding.
  if ((code == RtlOp::kPlus || code == RtlOp::kMinus || code == RtlOp::kMult ||
       code == RtlOp::kAnd || code == RtlOp::kIor || code == RtlOp::kXor || code == RtlOp::kDiv ||
       code == RtlOp::kUdiv || code == RtlOp::kSmax || code == RtlOp::kSmin ||
       code == RtlOp::kUmax || code == RtlOp::kUmin) &&
      IsIntModeForCombine(mode) && x.children.size() == 2 && x.children[0].op == code &&
      x.children[0].children.size() == 2) {
    RtlExpr other = x.children[0].children[0];
    RtlExpr in0 = x.children[0].children[1];
    RtlExpr in1 = x.children[1];
    if (IsConstantP(in0) && RtxClassOf(code) == 'c') {
      std::swap(in0, in1);
    }
    const RtlOp assoc_op =
        (code == RtlOp::kMinus)
            ? RtlOp::kPlus
            : ((code == RtlOp::kDiv || code == RtlOp::kUdiv) ? RtlOp::kMult : code);
    std::optional<RtlExpr> inner = SimplifyBinaryOperation(assoc_op, mode, in0, in1);
    if (!inner.has_value() && RtxClassOf(code) == 'c') {
      other = x.children[0].children[1];
      inner = SimplifyBinaryOperation(code, mode, x.children[0].children[0], x.children[1]);
    }
    if (inner.has_value()) {
      return GenBinaryCombine(code, mode, other, *inner);
    }
  }

  // `combine.c:3186-3911`: opcode-specific algebraic simplifications.
  switch (code) {
    case RtlOp::kMem:
      if (!x.children.empty()) {
        x.children[0] = MakeCompoundOperation(x.children[0], RtlOp::kMem, state, cfg);
      }
      break;
    case RtlOp::kSubreg:
      return SimplifyRtxSubreg(std::move(x), op0_mode, in_dest, cfg);
    case RtlOp::kNot:
    case RtlOp::kNeg:
    case RtlOp::kTruncate:
    case RtlOp::kFloatTruncate:
    case RtlOp::kConst:
    case RtlOp::kAbs:
    case RtlOp::kFfs:
    case RtlOp::kFloat:
      return SimplifyRtxUnaryAlu(std::move(x), state, cfg);
    case RtlOp::kPlus:
    case RtlOp::kMinus:
    case RtlOp::kMult:
    case RtlOp::kUdiv:
      return SimplifyRtxBinaryAlu(std::move(x), state, cfg);
    case RtlOp::kEq:
    case RtlOp::kNe:
    case RtlOp::kGt:
    case RtlOp::kGtu:
    case RtlOp::kGe:
    case RtlOp::kGeu:
    case RtlOp::kLt:
    case RtlOp::kLtu:
    case RtlOp::kLe:
    case RtlOp::kLeu:
      return SimplifyRtxComparison(std::move(x), state, cfg);
    case RtlOp::kIfThenElse:
      return SimplifyIfThenElse(x, state, cfg);
    case RtlOp::kZeroExtract:
    case RtlOp::kSignExtract:
    case RtlOp::kZeroExtend:
    case RtlOp::kSignExtend:
      if (in_dest) {
        return x;
      }
      return ExpandCompoundOperation(x, state, cfg);
    case RtlOp::kSet:
      return SimplifySet(x, state, cfg, stream_ctx);
    case RtlOp::kAnd:
    case RtlOp::kIor:
    case RtlOp::kXor:
      return SimplifyLogical(x, last, state, cfg);
    case RtlOp::kAshift:
    case RtlOp::kLshiftrt:
    case RtlOp::kAshiftrt:
    case RtlOp::kRotate:
    case RtlOp::kRotatert:
      if (x.children.size() == 2) {
        if (x.children[1].op == RtlOp::kConstInt) {
          return SimplifyShiftConst(&x, code, mode, x.children[0],
                                    static_cast<int>(x.children[1].int_val), state, cfg);
        }
        // `SHIFT_COUNT_TRUNCATED == 1` on MIPS (`combine.c:3900-3908`).
        if (x.children[1].op != RtlOp::kReg) {
          const int log_bits = ExactLog2U32(static_cast<UHostWideInt>(ModeBitSize(mode)));
          if (log_bits >= 0 && log_bits < kHostBitsPerWideInt) {
            x.children[1] = ForceToMode(x.children[1], mode, (UHostWideInt{1} << log_bits) - 1U,
                                        nullptr, false, state, cfg);
          }
        }
      }
      break;
    default:
      break;
  }
  return x;
}

// Verbatim `combine.c:2897` + `cse.c:3919, 3930` + `combine.c:3143-3183`:
// When `subst(..., unique_copy=0)` places the same `to` pointer into both
// operands of `XOR`/`AND` (directly or across associative `(op (op A B) C)`),
// `op0 == op1` holds in `simplify_binary_operation` even for non-canonically-
// shared compound `to` (such as `NOT`, `MEM`, `PLUS`, or non-fixed hard `REG`).
bool TryFoldSharedSubstOperands(RtlExpr* x, const RtlExpr& to) {
  if (x->children.size() != 2 || x->mode == RtlMachineMode::kCc) {
    return false;
  }
  const RtlOp op = x->op;
  if (op != RtlOp::kXor && op != RtlOp::kAnd) {
    return false;
  }
  const RtlMachineMode mode = x->mode;
  if (RtxEqualP(x->children[0], to) && RtxEqualP(x->children[1], to)) {
    *x = (op == RtlOp::kXor) ? RtlExpr::MakeConstInt(0) : to;
    return true;
  }
  if (IsIntModeForCombine(mode) && x->children[0].op == op && x->children[0].children.size() == 2 &&
      RtxEqualP(x->children[1], to)) {
    if (RtxEqualP(x->children[0].children[1], to)) {
      RtlExpr other = std::move(x->children[0].children[0]);
      *x = (op == RtlOp::kXor) ? std::move(other) : GenBinaryCombine(RtlOp::kAnd, mode, other, to);
      return true;
    }
    if (RtxEqualP(x->children[0].children[0], to)) {
      RtlExpr other = std::move(x->children[0].children[1]);
      *x = (op == RtlOp::kXor) ? std::move(other) : GenBinaryCombine(RtlOp::kAnd, mode, other, to);
      return true;
    }
  }
  return false;
}

RtlExpr Subst(const RtlExpr& x_in, const RtlExpr& from, const RtlExpr& to, bool in_dest,
              bool unique_copy, const CombineValueState& state, const CombineTargetConfig& cfg,
              int* n_occurrences_out, CombineStreamContext* stream_ctx) {
  int local_occ = 0;
  int& n_occ = (n_occurrences_out != nullptr) ? *n_occurrences_out : local_occ;

  RtlExpr x = x_in;
  RtlOp code = x.op;
  if (!in_dest && CombineRtxEqualP(x, from)) {
    ++n_occ;
    return to;
  }
  // `combine.c:2812-2814`: same regno, mismatched mode -> reject via `(clobber (const_int 0))`.
  if (!in_dest && code == RtlOp::kReg && from.op == RtlOp::kReg && x.RegNo() == from.RegNo()) {
    return MakeClobberZero(x.mode);
  }
  if (code != RtlOp::kMem && code != RtlOp::kLoSum && RtxClassOf(code) == 'o') {
    return x;
  }

  const bool skip_set_dest = code == RtlOp::kSet && !x.children.empty() &&
                             (x.children[0].op == RtlOp::kReg || x.children[0].op == RtlOp::kCc0 ||
                              x.children[0].op == RtlOp::kPc);
  RtlMachineMode op0_mode = RtlMachineMode::kVoid;
  if (!skip_set_dest && !x.children.empty() && code != RtlOp::kParallel && code != RtlOp::kUnspec &&
      code != RtlOp::kUnspecVolatile) {
    op0_mode = x.children[0].mode;
  }

  int child0_occ = 0;
  int child1_occ = 0;
  if (code == RtlOp::kParallel || code == RtlOp::kUnspec || code == RtlOp::kUnspecVolatile) {
    for (int j = static_cast<int>(x.children.size()) - 1; j >= 0; --j) {
      if (CombineRtxEqualP(x.children[j], from)) {
        ++n_occ;
        x.children[j] = to;
      } else {
        RtlExpr nw =
            Subst(x.children[j], from, to, false, unique_copy, state, cfg, &n_occ, stream_ctx);
        if (IsClobberZero(nw)) {
          return nw;
        }
        x.children[j] = std::move(nw);
      }
    }
  } else {
    const size_t start = skip_set_dest ? 1U : 0U;
    for (size_t i = start; i < x.children.size(); ++i) {
      const int occ_before_child = n_occ;
      if (CombineRtxEqualP(x.children[i], from)) {
        // Verbatim `combine.c:2885-2895` (`MODES_TIEABLE_P` guard).
        if (to.op == RtlOp::kSubreg && !to.children.empty() &&
            !ModesTieableP(to.mode, to.children[0].mode) &&
            !(code == RtlOp::kSubreg && ModesTieableP(x.mode, to.children[0].mode))) {
          return MakeClobberZero(RtlMachineMode::kVoid);
        }
        ++n_occ;
        x.children[i] = to;
      } else {
        const bool child_in_dest =
            (i == 0) && (code == RtlOp::kSet ||
                         (in_dest && (code == RtlOp::kSubreg || code == RtlOp::kStrictLowPart ||
                                      code == RtlOp::kZeroExtract)));
        RtlExpr nw = Subst(x.children[i], from, to, child_in_dest, unique_copy, state, cfg, &n_occ,
                           stream_ctx);
        if (IsClobberZero(nw)) {
          return nw;
        }
        x.children[i] = std::move(nw);
      }
      if (i == 0) {
        child0_occ = n_occ - occ_before_child;
      } else if (i == 1) {
        child1_occ = n_occ - occ_before_child;
      }
    }
  }

  // `combine.c:2933-2948`: up to 4 simplification passes while `GET_CODE(x)` changes.
  const bool may_share_to =
      !in_dest && !unique_copy && child0_occ >= 1 && child1_occ >= 1 && !IsSideEffectsP(to);
  for (int pass = 0; pass < 4; ++pass) {
    if (may_share_to && TryFoldSharedSubstOperands(&x, to)) {
      if (x.op == code) {
        break;
      }
      code = x.op;
      op0_mode = RtlMachineMode::kVoid;
      continue;
    }
    if (code != RtlOp::kConstInt && code != RtlOp::kReg && code != RtlOp::kClobber) {
      x = SimplifyRtx(x, op0_mode, pass == 3, in_dest, state, cfg, stream_ctx);
    }
    if (x.op == code) {
      break;
    }
    code = x.op;
    op0_mode = RtlMachineMode::kVoid;
  }
  return x;
}

}  // namespace rom_nom_nom::lifter::combine_model
