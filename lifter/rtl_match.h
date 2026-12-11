#ifndef ROM_NOM_NOM_LIFTER_RTL_MATCH_H_
#define ROM_NOM_NOM_LIFTER_RTL_MATCH_H_

#include <cstdint>

#include "core/rtl_expr.h"

namespace rom_nom_nom::lifter {

// Zero-allocation, flag-safe, structured `RtlExpr` AST matchers.
// None of these helpers perform substring scanning or heap allocation.

// Matches `(set dst src)`.
inline bool MatchSet(const RtlExpr& expr, const RtlExpr** dst, const RtlExpr** src) {
  if (expr.op != RtlOp::kSet || expr.children.size() != 2) {
    return false;
  }
  if (dst != nullptr) {
    *dst = &expr.children[0];
  }
  if (src != nullptr) {
    *src = &expr.children[1];
  }
  return true;
}

// Matches a MIPS hard register (`0 .. 67`), accepting any `RtlFlags` while
// rejecting virtual `argp` (`IsArgPointerReg()`) and pseudo registers (`>= 68`).
inline bool MatchHardReg(const RtlExpr& expr, int* regno, RtlMachineMode* mode = nullptr) {
  if (!expr.IsHardReg()) {
    return false;
  }
  if (regno != nullptr) {
    *regno = expr.RegNo();
  }
  if (mode != nullptr) {
    *mode = expr.mode;
  }
  return true;
}

// Matches a specific MIPS hard register `expected_regno` (`0 .. 67`), rejecting
// virtual `argp`.
inline bool MatchSpecificHardReg(const RtlExpr& expr, int expected_regno,
                                 RtlMachineMode* mode = nullptr) {
  int regno = -1;
  RtlMachineMode reg_mode = RtlMachineMode::kNone;
  if (!MatchHardReg(expr, &regno, &reg_mode) || regno != expected_regno) {
    return false;
  }
  if (mode != nullptr) {
    *mode = reg_mode;
  }
  return true;
}

// Matches a pseudo register (`>= 68`), accepting any `RtlFlags`.
inline bool MatchPseudoReg(const RtlExpr& expr, int* regno, RtlMachineMode* mode = nullptr) {
  if (!expr.IsPseudoReg()) {
    return false;
  }
  if (regno != nullptr) {
    *regno = expr.RegNo();
  }
  if (mode != nullptr) {
    *mode = expr.mode;
  }
  return true;
}

// Matches `(const_int val)`.
inline bool MatchConstInt(const RtlExpr& expr, int64_t* val) {
  if (expr.op != RtlOp::kConstInt) {
    return false;
  }
  if (val != nullptr) {
    *val = expr.int_val;
  }
  return true;
}

// Matches `(mem:mode addr)`. When `reject_volatile` is true, rejects `mem/v`.
inline bool MatchMem(const RtlExpr& expr, const RtlExpr** addr, RtlMachineMode* mode = nullptr,
                     bool reject_volatile = false) {
  if (expr.op != RtlOp::kMem || expr.children.size() != 1) {
    return false;
  }
  if (reject_volatile && expr.flags.volatil) {
    return false;
  }
  if (addr != nullptr) {
    *addr = &expr.children[0];
  }
  if (mode != nullptr) {
    *mode = expr.mode;
  }
  return true;
}

// Matches a unary RTL operator `(op op0)`.
inline bool MatchUnary(const RtlExpr& expr, RtlOp op, const RtlExpr** op0) {
  if (expr.op != op || expr.children.size() != 1) {
    return false;
  }
  if (op0 != nullptr) {
    *op0 = &expr.children[0];
  }
  return true;
}

// Matches a binary RTL operator `(op op0 op1)`.
inline bool MatchBinary(const RtlExpr& expr, RtlOp op, const RtlExpr** op0, const RtlExpr** op1) {
  if (expr.op != op || expr.children.size() != 2) {
    return false;
  }
  if (op0 != nullptr) {
    *op0 = &expr.children[0];
  }
  if (op1 != nullptr) {
    *op1 = &expr.children[1];
  }
  return true;
}

// Matches `(subreg:mode inner word)`.
inline bool MatchSubreg(const RtlExpr& expr, const RtlExpr** inner, int64_t* word = nullptr,
                        RtlMachineMode* mode = nullptr) {
  if (expr.op != RtlOp::kSubreg || expr.children.size() != 1) {
    return false;
  }
  if (inner != nullptr) {
    *inner = &expr.children[0];
  }
  if (word != nullptr) {
    *word = expr.int_val;
  }
  if (mode != nullptr) {
    *mode = expr.mode;
  }
  return true;
}

// Matches either bare `(reg expected_regno)` (offset `0`) or
// `(plus (reg expected_regno) (const_int off))`, rejecting virtual `argp`.
inline bool MatchRegPlusConst(const RtlExpr& expr, int expected_regno, int64_t* out_offset) {
  auto is_expected_reg = [expected_regno](const RtlExpr& node) {
    return node.IsReg() && !node.IsArgPointerReg() && node.RegNo() == expected_regno;
  };
  if (is_expected_reg(expr)) {
    if (out_offset != nullptr) {
      *out_offset = 0;
    }
    return true;
  }
  const RtlExpr* lhs = nullptr;
  const RtlExpr* rhs = nullptr;
  int64_t offset = 0;
  if (MatchBinary(expr, RtlOp::kPlus, &lhs, &rhs) && is_expected_reg(*lhs) &&
      MatchConstInt(*rhs, &offset)) {
    if (out_offset != nullptr) {
      *out_offset = offset;
    }
    return true;
  }
  return false;
}

// Matches `(clobber target)`.
inline bool MatchClobber(const RtlExpr& expr, const RtlExpr** target) {
  return MatchUnary(expr, RtlOp::kClobber, target);
}

// Matches `(use target)`.
inline bool MatchUse(const RtlExpr& expr, const RtlExpr** target) {
  return MatchUnary(expr, RtlOp::kUse, target);
}

// Unwraps nested `SUBREG`, `STRICT_LOW_PART`, `ZERO_EXTRACT`, and
// `SIGN_EXTRACT` wrappers to their underlying target expression.
inline const RtlExpr& UnwrapSubregOrExtract(const RtlExpr& expr) {
  const RtlExpr* cur = &expr;
  while ((cur->op == RtlOp::kSubreg || cur->op == RtlOp::kStrictLowPart ||
          cur->op == RtlOp::kZeroExtract || cur->op == RtlOp::kSignExtract) &&
         !cur->children.empty()) {
    cur = &cur->children[0];
  }
  return *cur;
}

}  // namespace rom_nom_nom::lifter

#endif  // ROM_NOM_NOM_LIFTER_RTL_MATCH_H_
