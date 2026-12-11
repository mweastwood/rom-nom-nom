#include "lifter/rtl_match.h"

#include <cstdint>
#include <string_view>

#include "core/rtl_expr.h"
#include "gtest/gtest.h"

namespace rom_nom_nom::lifter {
namespace {

RtlExpr MustParseExpr(std::string_view sexpr) {
  auto parsed = RtlExpr::Parse(sexpr);
  EXPECT_TRUE(parsed.ok()) << sexpr;
  return parsed.ok() ? *parsed : RtlExpr{};
}

TEST(RtlMatchTest, MatchSetPositiveAndNegative) {
  const RtlExpr set_expr = MustParseExpr("(set (reg:SI 2 v0) (const_int 42))");
  const RtlExpr* dst = nullptr;
  const RtlExpr* src = nullptr;
  ASSERT_TRUE(MatchSet(set_expr, &dst, &src));
  ASSERT_NE(dst, nullptr);
  ASSERT_NE(src, nullptr);
  EXPECT_TRUE(dst->IsHardReg());
  EXPECT_EQ(dst->RegNo(), 2);
  EXPECT_TRUE(src->IsConstInt());
  EXPECT_EQ(src->int_val, 42);

  // Null out-pointers are accepted.
  EXPECT_TRUE(MatchSet(set_expr, nullptr, nullptr));

  // Non-SET and malformed SET nodes are rejected.
  EXPECT_FALSE(MatchSet(MustParseExpr("(use (reg:SI 2 v0))"), &dst, &src));
  RtlExpr bad_set;
  bad_set.op = RtlOp::kSet;
  bad_set.children.push_back(RtlExpr::MakeReg(RtlMachineMode::kSi, 2));
  EXPECT_FALSE(MatchSet(bad_set, &dst, &src));
}

TEST(RtlMatchTest, MatchHardRegAcceptsFlagsAndRejectsArgpAndPseudos) {
  int regno = -1;
  RtlMachineMode mode = RtlMachineMode::kNone;

  // Plain hard reg.
  EXPECT_TRUE(MatchHardReg(MustParseExpr("(reg:DI 16 s0)"), &regno, &mode));
  EXPECT_EQ(regno, 16);
  EXPECT_EQ(mode, RtlMachineMode::kDi);

  // Flagged hard reg (`/v`, `/s`, `/u`, `/i`).
  EXPECT_TRUE(MatchHardReg(MustParseExpr("(reg/v/i:SF 32 $f0)"), &regno, &mode));
  EXPECT_EQ(regno, 32);
  EXPECT_EQ(mode, RtlMachineMode::kSf);

  // Specific hard reg match and mismatch.
  mode = RtlMachineMode::kNone;
  EXPECT_TRUE(MatchSpecificHardReg(MustParseExpr("(reg/u:SI 29 sp)"), 29, &mode));
  EXPECT_EQ(mode, RtlMachineMode::kSi);
  mode = RtlMachineMode::kNone;
  EXPECT_FALSE(MatchSpecificHardReg(MustParseExpr("(reg:SI 29 sp)"), 30, &mode));
  EXPECT_EQ(mode, RtlMachineMode::kNone);

  // Virtual `argp` (`reg 0 argp`) must be rejected even when checking reg 0.
  const RtlExpr argp = RtlExpr::MakeArgPointerReg(RtlMachineMode::kSi);
  EXPECT_FALSE(MatchHardReg(argp, &regno, &mode));
  EXPECT_FALSE(MatchSpecificHardReg(argp, 0, &mode));
  EXPECT_FALSE(MatchHardReg(MustParseExpr("(reg:SI 0 argp)"), &regno, &mode));

  // Real hardware `$zero` (`reg 0`) is accepted.
  EXPECT_TRUE(MatchSpecificHardReg(MustParseExpr("(reg:SI 0)"), 0, &mode));
  EXPECT_EQ(mode, RtlMachineMode::kSi);

  // Pseudo registers (`>= 68`) are rejected by hard-reg matchers.
  EXPECT_FALSE(MatchHardReg(MustParseExpr("(reg:SI 68)"), &regno, &mode));
  EXPECT_FALSE(MatchHardReg(MustParseExpr("(reg:SI 85)"), &regno, &mode));
  EXPECT_FALSE(MatchSpecificHardReg(MustParseExpr("(reg:SI 85)"), 85, &mode));
}

TEST(RtlMatchTest, MatchPseudoRegPositiveAndNegative) {
  int regno = -1;
  RtlMachineMode mode = RtlMachineMode::kNone;

  EXPECT_TRUE(MatchPseudoReg(MustParseExpr("(reg/v:DF 82)"), &regno, &mode));
  EXPECT_EQ(regno, 82);
  EXPECT_EQ(mode, RtlMachineMode::kDf);

  EXPECT_FALSE(MatchPseudoReg(MustParseExpr("(reg:SI 67)"), &regno, &mode));
  EXPECT_FALSE(MatchPseudoReg(RtlExpr::MakeArgPointerReg(), &regno, &mode));
  EXPECT_FALSE(MatchPseudoReg(MustParseExpr("(const_int 82)"), &regno, &mode));
}

TEST(RtlMatchTest, MatchConstIntAndMemIncludingVolatileRejection) {
  int64_t val = 0;
  EXPECT_TRUE(MatchConstInt(MustParseExpr("(const_int -128)"), &val));
  EXPECT_EQ(val, -128);
  EXPECT_FALSE(MatchConstInt(MustParseExpr("(reg:SI 4)"), &val));

  const RtlExpr plain_mem = MustParseExpr("(mem/s:HI (plus:SI (reg:SI 29 sp) (const_int 16)))");
  const RtlExpr vol_mem = MustParseExpr("(mem/v:SI (reg:SI 4 a0))");
  const RtlExpr* addr = nullptr;
  RtlMachineMode mode = RtlMachineMode::kNone;

  ASSERT_TRUE(MatchMem(plain_mem, &addr, &mode, /*reject_volatile=*/true));
  EXPECT_EQ(mode, RtlMachineMode::kHi);
  EXPECT_EQ(addr->op, RtlOp::kPlus);

  ASSERT_TRUE(MatchMem(vol_mem, &addr, &mode, /*reject_volatile=*/false));
  EXPECT_EQ(mode, RtlMachineMode::kSi);
  EXPECT_EQ(addr->RegNo(), 4);

  EXPECT_FALSE(MatchMem(vol_mem, &addr, &mode, /*reject_volatile=*/true));
  EXPECT_FALSE(MatchMem(MustParseExpr("(reg:SI 4)"), &addr, &mode));
}

TEST(RtlMatchTest, MatchUnaryBinarySubregClobberUse) {
  const RtlExpr* op0 = nullptr;
  const RtlExpr* op1 = nullptr;

  const RtlExpr neg_expr = MustParseExpr("(neg:SI (reg:SI 5))");
  ASSERT_TRUE(MatchUnary(neg_expr, RtlOp::kNeg, &op0));
  EXPECT_EQ(op0->RegNo(), 5);
  EXPECT_FALSE(MatchUnary(neg_expr, RtlOp::kNot, &op0));

  const RtlExpr plus_expr = MustParseExpr("(plus:SI (reg:SI 29 sp) (const_int -32))");
  ASSERT_TRUE(MatchBinary(plus_expr, RtlOp::kPlus, &op0, &op1));
  EXPECT_EQ(op0->RegNo(), 29);
  EXPECT_EQ(op1->int_val, -32);
  EXPECT_FALSE(MatchBinary(plus_expr, RtlOp::kMinus, &op0, &op1));
  EXPECT_FALSE(MatchUnary(plus_expr, RtlOp::kPlus, &op0));

  const RtlExpr subreg_expr = MustParseExpr("(subreg:QI (reg:SI 84) 3)");
  const RtlExpr* inner = nullptr;
  int64_t word = -1;
  RtlMachineMode mode = RtlMachineMode::kNone;
  ASSERT_TRUE(MatchSubreg(subreg_expr, &inner, &word, &mode));
  EXPECT_EQ(inner->RegNo(), 84);
  EXPECT_EQ(word, 3);
  EXPECT_EQ(mode, RtlMachineMode::kQi);
  EXPECT_FALSE(MatchSubreg(neg_expr, &inner, &word, &mode));

  const RtlExpr clobber_expr = MustParseExpr("(clobber (reg:DI 16))");
  const RtlExpr* target = nullptr;
  ASSERT_TRUE(MatchClobber(clobber_expr, &target));
  EXPECT_EQ(target->RegNo(), 16);
  EXPECT_FALSE(MatchUse(clobber_expr, &target));

  const RtlExpr use_expr = MustParseExpr("(use (reg:SI 2))");
  ASSERT_TRUE(MatchUse(use_expr, &target));
  EXPECT_EQ(target->RegNo(), 2);
  EXPECT_FALSE(MatchClobber(use_expr, &target));
}

TEST(RtlMatchTest, MatchRegPlusConstHandlesBareOffsetAndRejectsArgp) {
  int64_t off = -1;
  EXPECT_TRUE(MatchRegPlusConst(MustParseExpr("(reg:SI 29 sp)"), 29, &off));
  EXPECT_EQ(off, 0);

  EXPECT_TRUE(MatchRegPlusConst(MustParseExpr("(reg/f:SI 29 sp)"), 29, &off));
  EXPECT_EQ(off, 0);

  EXPECT_TRUE(
      MatchRegPlusConst(MustParseExpr("(plus:SI (reg:SI 29 sp) (const_int 24))"), 29, &off));
  EXPECT_EQ(off, 24);

  EXPECT_TRUE(
      MatchRegPlusConst(MustParseExpr("(plus:SI (reg:SI 13 t5) (const_int -8))"), 13, &off));
  EXPECT_EQ(off, -8);

  // Wrong regno, reversed operand order, or non-const offset rejected.
  EXPECT_FALSE(
      MatchRegPlusConst(MustParseExpr("(plus:SI (reg:SI 30 $fp) (const_int 24))"), 29, &off));
  EXPECT_FALSE(
      MatchRegPlusConst(MustParseExpr("(plus:SI (const_int 24) (reg:SI 29 sp))"), 29, &off));
  EXPECT_FALSE(MatchRegPlusConst(MustParseExpr("(plus:SI (reg:SI 29 sp) (reg:SI 4))"), 29, &off));

  // Virtual `argp` rejected both bare and in `(plus argp const_int)`.
  EXPECT_FALSE(MatchRegPlusConst(RtlExpr::MakeArgPointerReg(), 0, &off));
  const RtlExpr argp_plus = RtlExpr::MakeBinary(
      RtlOp::kPlus, RtlMachineMode::kSi, RtlExpr::MakeArgPointerReg(), RtlExpr::MakeConstInt(16));
  EXPECT_FALSE(MatchRegPlusConst(argp_plus, 0, &off));
}

TEST(RtlMatchTest, UnwrapSubregOrExtractMultiLevel) {
  const RtlExpr nested = MustParseExpr(
      "(strict_low_part (subreg:QI (zero_extract:SI (sign_extract:SI (reg:DI 18) "
      "(const_int 16) (const_int 0)) (const_int 8) (const_int 0)) 3))");
  const RtlExpr& unwrapped = UnwrapSubregOrExtract(nested);
  EXPECT_TRUE(unwrapped.IsHardReg());
  EXPECT_EQ(unwrapped.RegNo(), 18);
  EXPECT_EQ(unwrapped.mode, RtlMachineMode::kDi);

  // Non-wrapper expression returns itself.
  const RtlExpr plain = MustParseExpr("(mem:SI (reg:SI 29 sp))");
  EXPECT_EQ(&UnwrapSubregOrExtract(plain), &plain);
}

}  // namespace
}  // namespace rom_nom_nom::lifter
