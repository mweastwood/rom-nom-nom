#include "core/round_trip_test_cases.h"

#include <string>
#include <vector>

namespace rom_nom_nom {

const std::vector<RoundTripCompilerFlagProfile>& GetRoundTripCompilerFlagProfiles() {
  static const auto* const k_profiles = new std::vector<RoundTripCompilerFlagProfile>{
      RoundTripCompilerFlagProfile{
          .suffix = "O0_WaG",
          .c_flags = {"-O0", "-mips2", "-mcpu=r4000", "-Wa,-g"},
      },
      RoundTripCompilerFlagProfile{
          .suffix = "O1_WaG",
          .c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-g"},
      },
      RoundTripCompilerFlagProfile{
          .suffix = "O2_WaG",
          .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"},
      },
      RoundTripCompilerFlagProfile{
          .suffix = "O2_WaO2",
          .c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"},
      },
      RoundTripCompilerFlagProfile{
          .suffix = "O3_WaG",
          .c_flags = {"-O3", "-mips2", "-mcpu=r4000", "-Wa,-g"},
      },
      RoundTripCompilerFlagProfile{
          .suffix = "O2_G8_WaO1",
          .c_flags = {"-O2", "-G", "8", "-mips2", "-mcpu=r4000", "-Wa,-O1"},
      },
      RoundTripCompilerFlagProfile{
          .suffix = "O2_Mips1_UnsignedChar_WaO2",
          .c_flags = {"-O2", "-mips1", "-funsigned-char", "-Wa,-O2"},
      },
  };
  return *k_profiles;
}

const std::vector<RoundTripTestCase>& GetBaseRoundTripTestCases() {
  static const auto* const k_cases = new std::vector<RoundTripTestCase>{
      RoundTripTestCase{
          .test_name = "ArithmeticAddTwo",
          .function_name = "AddTwo",
          .original_c = R"(
s32 AddTwo(s32 a, s32 b) {
    return a + b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticSubTwo",
          .function_name = "SubTwo",
          .original_c = R"(
s32 SubTwo(s32 a, s32 b) {
    return a - b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticBitwiseAnd",
          .function_name = "BitwiseAnd",
          .original_c = R"(
s32 BitwiseAnd(s32 a, s32 b) {
    return a & b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticBitwiseOr",
          .function_name = "BitwiseOr",
          .original_c = R"(
s32 BitwiseOr(s32 a, s32 b) {
    return a | b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticBitwiseXor",
          .function_name = "BitwiseXor",
          .original_c = R"(
s32 BitwiseXor(s32 a, s32 b) {
    return a ^ b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticBitwiseNot",
          .function_name = "BitwiseNot",
          .original_c = R"(
s32 BitwiseNot(s32 a) {
    return ~a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticShiftLeftImm",
          .function_name = "ShiftLeftImm",
          .original_c = R"(
s32 ShiftLeftImm(s32 a) {
    return a << 4;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticShiftRightArithmeticImm",
          .function_name = "ShiftRightArithmeticImm",
          .original_c = R"(
s32 ShiftRightArithmeticImm(s32 a) {
    return a >> 3;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticShiftRightLogicalImm",
          .function_name = "ShiftRightLogicalImm",
          .original_c = R"(
u32 ShiftRightLogicalImm(u32 a) {
    return a >> 3;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticShiftLeftVariable",
          .function_name = "ShiftLeftVariable",
          .original_c = R"(
s32 ShiftLeftVariable(s32 a, s32 b) {
    return a << b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticAddImmediate",
          .function_name = "AddImmediate",
          .original_c = R"(
s32 AddImmediate(s32 a) {
    return a + 1234;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticLargeImmediate",
          .function_name = "LargeImmediate",
          .original_c = R"(
u32 LargeImmediate(u32 a) {
    return a + 0x12345678;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticNegate",
          .function_name = "Negate",
          .original_c = R"(
s32 Negate(s32 a) {
    return -a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticBitwiseAndNot",
          .function_name = "AndNot",
          .original_c = R"(
s32 AndNot(s32 a, s32 b) {
    return a & ~b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticBitwiseXorImm",
          .function_name = "XorImm",
          .original_c = R"(
s32 XorImm(s32 a) {
    return a ^ 0xFF;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticBitwiseAndImm",
          .function_name = "AndImm",
          .original_c = R"(
s32 AndImm(s32 a) {
    return a & 0x7F;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticBitwiseOrImm",
          .function_name = "OrImm",
          .original_c = R"(
s32 OrImm(s32 a) {
    return a | 0x8000;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticShiftRightVar",
          .function_name = "ShiftRightVar",
          .original_c = R"(
s32 ShiftRightVar(s32 a, s32 b) {
    return a >> b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticShiftRightLogicalVar",
          .function_name = "ShiftRightLogicalVar",
          .original_c = R"(
u32 ShiftRightLogicalVar(u32 a, u32 b) {
    return a >> b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticSubImmediate",
          .function_name = "SubImmediate",
          .original_c = R"(
s32 SubImmediate(s32 a) {
    return a - 50;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticCompoundAdd",
          .function_name = "CompoundAdd",
          .original_c = R"(
s32 CompoundAdd(s32 a, s32 b, s32 c) {
    return a + b + c;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticMultiOp",
          .function_name = "MultiOp",
          .original_c = R"(
s32 MultiOp(s32 a, s32 b, s32 c) {
    return (a + b) ^ c;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticMaskLowSixteen",
          .function_name = "MaskLowSixteen",
          .original_c = R"(
u32 MaskLowSixteen(u32 a) {
    return a & 0xFFFF;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticBitwiseNor",
          .function_name = "BitwiseNor",
          .original_c = R"(
s32 BitwiseNor(s32 a, s32 b) {
    return ~(a | b);
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticMulConstant",
          .function_name = "MulConstant",
          .original_c = R"(
s32 MulConstant(s32 a) {
    return a * 5;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticMulVar",
          .function_name = "MulVar",
          .original_c = R"(
s32 MulVar(s32 a, s32 b) {
    return a * b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticDivVar",
          .function_name = "DivVar",
          .original_c = R"(
s32 DivVar(s32 a, s32 b) {
    return a / b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticModVar",
          .function_name = "ModVar",
          .original_c = R"(
s32 ModVar(s32 a, s32 b) {
    return a % b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticDivUnsignedVar",
          .function_name = "DivUnsignedVar",
          .original_c = R"(
u32 DivUnsignedVar(u32 a, u32 b) {
    return a / b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticModUnsignedVar",
          .function_name = "ModUnsignedVar",
          .original_c = R"(
u32 ModUnsignedVar(u32 a, u32 b) {
    return a % b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticAddConstant",
          .function_name = "AddConstant",
          .original_c = R"(
s32 AddConstant(s32 a) {
    return a + 42;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticBitwiseXorLargeImm",
          .function_name = "XorLargeImm",
          .original_c = R"(
u32 XorLargeImm(u32 a) {
    return a ^ 0x12345678;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticBitwiseAndLargeImm",
          .function_name = "AndLargeImm",
          .original_c = R"(
u32 AndLargeImm(u32 a) {
    return a & 0x12345678;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticBitwiseOrLargeImm",
          .function_name = "OrLargeImm",
          .original_c = R"(
u32 OrLargeImm(u32 a) {
    return a | 0x12345678;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerLoadS8",
          .function_name = "LoadS8",
          .original_c = R"(
s32 LoadS8(s8* p) {
    return *p;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerStoreS8",
          .function_name = "StoreS8",
          .original_c = R"(
void StoreS8(s8* p, s8 v) {
    *p = v;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerLoadU8",
          .function_name = "LoadU8",
          .original_c = R"(
u32 LoadU8(u8* p) {
    return *p;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerStoreU8",
          .function_name = "StoreU8",
          .original_c = R"(
void StoreU8(u8* p, u8 v) {
    *p = v;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerLoadS16",
          .function_name = "LoadS16",
          .original_c = R"(
s32 LoadS16(s16* p) {
    return *p;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerStoreS16",
          .function_name = "StoreS16",
          .original_c = R"(
void StoreS16(s16* p, s16 v) {
    *p = v;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerLoadU16",
          .function_name = "LoadU16",
          .original_c = R"(
u32 LoadU16(u16* p) {
    return *p;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerStoreU16",
          .function_name = "StoreU16",
          .original_c = R"(
void StoreU16(u16* p, u16 v) {
    *p = v;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerLoadS32",
          .function_name = "LoadS32",
          .original_c = R"(
s32 LoadS32(s32* p) {
    return *p;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerStoreS32",
          .function_name = "StoreS32",
          .original_c = R"(
void StoreS32(s32* p, s32 v) {
    *p = v;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerCastU8ToU32",
          .function_name = "CastU8ToU32",
          .original_c = R"(
u32 CastU8ToU32(u32 a) {
    return (u8)a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerCastU16ToU32",
          .function_name = "CastU16ToU32",
          .original_c = R"(
u32 CastU16ToU32(u32 a) {
    return (u16)a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerCastS16ToS32",
          .function_name = "CastS16ToS32",
          .original_c = R"(
s32 CastS16ToS32(s32 a) {
    return (s16)a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerCastS8ToS32",
          .function_name = "CastS8ToS32",
          .original_c = R"(
s32 CastS8ToS32(s32 a) {
    return (s8)a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerCastU8ToS32",
          .function_name = "CastU8ToS32",
          .original_c = R"(
s32 CastU8ToS32(s32 a) {
    return (u8)a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerCastU16ToS32",
          .function_name = "CastU16ToS32",
          .original_c = R"(
s32 CastU16ToS32(s32 a) {
    return (u16)a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerLoadOffsetS32",
          .function_name = "LoadOffsetS32",
          .original_c = R"(
s32 LoadOffsetS32(s32* p) {
    return p[4];
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerStoreOffsetS32",
          .function_name = "StoreOffsetS32",
          .original_c = R"(
void StoreOffsetS32(s32* p, s32 v) {
    p[4] = v;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerLoadOffsetS16",
          .function_name = "LoadOffsetS16",
          .original_c = R"(
s32 LoadOffsetS16(s16* p) {
    return p[6];
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerStoreOffsetS16",
          .function_name = "StoreOffsetS16",
          .original_c = R"(
void StoreOffsetS16(s16* p, s16 v) {
    p[6] = v;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerLoadOffsetU8",
          .function_name = "LoadOffsetU8",
          .original_c = R"(
u32 LoadOffsetU8(u8* p) {
    return p[5];
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerStoreOffsetU8",
          .function_name = "StoreOffsetU8",
          .original_c = R"(
void StoreOffsetU8(u8* p, u8 v) {
    p[5] = v;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerStoreZero",
          .function_name = "StoreZero",
          .original_c = R"(
void StoreZero(s32* p) {
    *p = 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IntegerStoreImmediate",
          .function_name = "StoreImmediate",
          .original_c = R"(
void StoreImmediate(s32* p) {
    *p = 42;
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerDereference",
          .function_name = "PointerDeref",
          .original_c = R"(
s32 PointerDeref(s32* p) {
    return *p;
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerArrayIndexConst",
          .function_name = "ArrayIndexConst",
          .original_c = R"(
s32 ArrayIndexConst(s32* arr) {
    return arr[3];
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerArrayIndexVar",
          .function_name = "ArrayIndexVar",
          .original_c = R"(
s32 ArrayIndexVar(s32* arr, s32 idx) {
    return arr[idx];
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerArrayWrite",
          .function_name = "ArrayWrite",
          .original_c = R"(
void ArrayWrite(s32* arr, s32 idx, s32 val) {
    arr[idx] = val;
}
)",
      },
      RoundTripTestCase{
          .test_name = "StructFieldAccess_GetEntityId",
          .function_name = "GetEntityId",
          .original_c = R"(
s32 GetEntityId(Entity* e) {
    return e->id;
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct {
    s32 id;
    s16 x;
    s16 y;
    u32 flags;
} Entity;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "StructFieldAccess_GetEntityX",
          .function_name = "GetEntityX",
          .original_c = R"(
s32 GetEntityX(Entity* e) {
    return e->x;
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct {
    s32 id;
    s16 x;
    s16 y;
    u32 flags;
} Entity;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "StructFieldAccess_SetEntityY",
          .function_name = "SetEntityY",
          .original_c = R"(
void SetEntityY(Entity* e, s16 y) {
    e->y = y;
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct {
    s32 id;
    s16 x;
    s16 y;
    u32 flags;
} Entity;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "ArraySumFour",
          .function_name = "ArraySumFour",
          .original_c = R"(
s32 ArraySumFour(s32* arr) {
    return arr[0] + arr[1] + arr[2] + arr[3];
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArraySwapElements",
          .function_name = "ArraySwap",
          .original_c = R"(
void ArraySwap(s32* arr, s32 i, s32 j) {
    s32 tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
}
)",
      },
      RoundTripTestCase{
          .test_name = "StructNestedFieldAccess_GetActorPosX",
          .function_name = "GetActorPosX",
          .original_c = R"(
s16 GetActorPosX(Actor* a) {
    return a->pos.x;
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct {
    s16 x;
    s16 y;
} Vec2s;

typedef struct {
    s32 id;
    Vec2s pos;
    u32 flags;
} Actor;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "StructNestedFieldAccess_SetActorPosY",
          .function_name = "SetActorPosY",
          .original_c = R"(
void SetActorPosY(Actor* a, s16 y) {
    a->pos.y = y;
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct {
    s16 x;
    s16 y;
} Vec2s;

typedef struct {
    s32 id;
    Vec2s pos;
    u32 flags;
} Actor;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "StructBitwiseFlags_SetActorFlags",
          .function_name = "SetActorFlags",
          .original_c = R"(
void SetActorFlags(ActorFlags* a, u32 flag) {
    a->flags |= flag;
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct {
    s32 id;
    u32 flags;
} ActorFlags;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "StructBitwiseFlags_ClearActorFlags",
          .function_name = "ClearActorFlags",
          .original_c = R"(
void ClearActorFlags(ActorFlags* a, u32 flag) {
    a->flags &= ~flag;
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct {
    s32 id;
    u32 flags;
} ActorFlags;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "ArrayScaleElement",
          .function_name = "ArrayScaleElement",
          .original_c = R"(
void ArrayScaleElement(s32* arr, s32 idx, s32 scale) {
    arr[idx] *= scale;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArraySumTwo16",
          .function_name = "ArraySumTwo16",
          .original_c = R"(
s16 ArraySumTwo16(s16* arr) {
    return arr[0] + arr[1];
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArraySumTwoU8",
          .function_name = "ArraySumTwoU8",
          .original_c = R"(
u32 ArraySumTwoU8(u8* arr) {
    return arr[0] + arr[1];
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArrayWriteS16",
          .function_name = "ArrayWriteS16",
          .original_c = R"(
void ArrayWriteS16(s16* arr, s32 idx, s16 val) {
    arr[idx] = val;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArrayWriteU8",
          .function_name = "ArrayWriteU8",
          .original_c = R"(
void ArrayWriteU8(u8* arr, s32 idx, u8 val) {
    arr[idx] = val;
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerAdvance",
          .function_name = "PointerAdvance",
          .original_c = R"(
s32* PointerAdvance(s32* ptr, s32 count) {
    return ptr + count;
}
)",
      },
      RoundTripTestCase{
          .test_name = "StructPointDistance",
          .function_name = "PointDistance",
          .original_c = R"(
s32 PointDistance(Point2D* p) {
    return p->x + p->y;
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct {
    s32 x;
    s32 y;
} Point2D;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "StructPointCopy",
          .function_name = "PointCopy",
          .original_c = R"(
void PointCopy(Point2D* dst, Point2D* src) {
    dst->x = src->x;
    dst->y = src->y;
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct {
    s32 x;
    s32 y;
} Point2D;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "BranchSignum",
          .function_name = "Signum",
          .original_c = R"(
s32 Signum(s32 a) {
    if (a > 0) {
        return 1;
    } else if (a < 0) {
        return -1;
    } else {
        return 0;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchIfElseReturnConst",
          .function_name = "IfElseReturnConst",
          .original_c = R"(
s32 IfElseReturnConst(s32 a) {
    if (a > 0) {
        return 10;
    } else {
        return 20;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchIfElseAssign",
          .function_name = "IfElseAssign",
          .original_c = R"(
s32 IfElseAssign(s32 a, s32 b) {
    s32 res;
    if (a > 10) {
        res = a + b;
    } else {
        res = a - b;
    }
    return res;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchEarlyReturnIfZero",
          .function_name = "EarlyReturnIfZero",
          .original_c = R"(
s32 EarlyReturnIfZero(s32 a, s32 b) {
    if (a == 0) {
        return b;
    }
    return a + b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchMaxTwo",
          .function_name = "MaxTwo",
          .original_c = R"(
s32 MaxTwo(s32 a, s32 b) {
    if (a > b) {
        return a;
    } else {
        return b;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchInRange",
          .function_name = "InRange",
          .original_c = R"(
s32 InRange(s32 a, s32 min, s32 max) {
    if (a >= min && a <= max) {
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchIsOutside",
          .function_name = "IsOutside",
          .original_c = R"(
s32 IsOutside(s32 a, s32 min, s32 max) {
    if (a < min || a > max) {
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchAbs",
          .function_name = "AbsVal",
          .original_c = R"(
s32 AbsVal(s32 a) {
    if (a < 0) {
        return -a;
    }
    return a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchMinTwo",
          .function_name = "MinTwo",
          .original_c = R"(
s32 MinTwo(s32 a, s32 b) {
    if (a < b) {
        return a;
    } else {
        return b;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchIsPositive",
          .function_name = "IsPositive",
          .original_c = R"(
s32 IsPositive(s32 a) {
    if (a > 0) {
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchIsNegative",
          .function_name = "IsNegative",
          .original_c = R"(
s32 IsNegative(s32 a) {
    if (a < 0) {
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchIsZero",
          .function_name = "IsZero",
          .original_c = R"(
s32 IsZero(s32 a) {
    if (a == 0) {
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchIsNotZero",
          .function_name = "IsNotZero",
          .original_c = R"(
s32 IsNotZero(s32 a) {
    if (a != 0) {
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchCompareEqImm",
          .function_name = "CompareEqImm",
          .original_c = R"(
s32 CompareEqImm(s32 a) {
    if (a == 42) {
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchCompareNeImm",
          .function_name = "CompareNeImm",
          .original_c = R"(
s32 CompareNeImm(s32 a) {
    if (a != 42) {
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchCompareUnsigned",
          .function_name = "CompareUnsigned",
          .original_c = R"(
s32 CompareUnsigned(u32 a, u32 b) {
    if (a < b) {
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchCompareUnsignedImm",
          .function_name = "CompareUnsignedImm",
          .original_c = R"(
s32 CompareUnsignedImm(u32 a) {
    if (a < 100u) {
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchLogicalAnd",
          .function_name = "LogicalAnd",
          .original_c = R"(
s32 LogicalAnd(s32 a, s32 b) {
    if (a != 0 && b != 0) {
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchLogicalOr",
          .function_name = "LogicalOr",
          .original_c = R"(
s32 LogicalOr(s32 a, s32 b) {
    if (a != 0 || b != 0) {
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchCompareLess",
          .function_name = "CompareLess",
          .original_c = R"(
s32 CompareLess(s32 a, s32 b) {
    if (a < b) {
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchCompareGeImm",
          .function_name = "CompareGeImm",
          .original_c = R"(
s32 CompareGeImm(s32 a) {
    if (a >= 10) {
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchCompareLeImm",
          .function_name = "CompareLeImm",
          .original_c = R"(
s32 CompareLeImm(s32 a) {
    if (a <= 10) {
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchCompareGtImm",
          .function_name = "CompareGtImm",
          .original_c = R"(
s32 CompareGtImm(s32 a) {
    if (a > 10) {
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchNestedIf",
          .function_name = "NestedIf",
          .original_c = R"(
s32 NestedIf(s32 a, s32 b) {
    if (a > 0) {
        if (b > 0) {
            return 1;
        }
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchCompareGeZero",
          .function_name = "CompareGeZero",
          .original_c = R"(
s32 CompareGeZero(s32 a) {
    if (a >= 0) {
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchCompareLeZero",
          .function_name = "CompareLeZero",
          .original_c = R"(
s32 CompareLeZero(s32 a) {
    if (a <= 0) {
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchTernary",
          .function_name = "TernaryOp",
          .original_c = R"(
s32 TernaryOp(s32 cond, s32 a, s32 b) {
    return cond ? a : b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchLogicalNor",
          .function_name = "LogicalNor",
          .original_c = R"(
s32 LogicalNor(s32 a, s32 b) {
    if (!a && !b) {
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchCompareGreater",
          .function_name = "CompareGreater",
          .original_c = R"(
s32 CompareGreater(s32 a, s32 b) {
    if (a > b) {
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchMaskAndBranchUseRegister",
          .function_name = "MaskBranchAndReuse",
          .original_c = R"(
s32 MaskBranchAndReuse(u32 a) {
    u32 masked = a & 0xFF;
    if (masked > 10) {
        return masked + 5;
    }
    return masked;
}
)",
      },
      RoundTripTestCase{
          .test_name = "LoopDoWhileCountDown",
          .function_name = "DoWhileCountDown",
          .original_c = R"(
s32 DoWhileCountDown(s32 count) {
    s32 total = 0;
    do {
        total += count;
        count--;
    } while (count > 0);
    return total;
}
)",
      },
      RoundTripTestCase{
          .test_name = "LoopWhileLoop",
          .function_name = "WhileLoop",
          .original_c = R"(
s32 WhileLoop(s32 count) {
    s32 total = 0;
    while (count > 0) {
        total += count;
        count--;
    }
    return total;
}
)",
      },
      RoundTripTestCase{
          .test_name = "LoopForLoopSum",
          .function_name = "ForLoopSum",
          .original_c = R"(
s32 ForLoopSum(s32 arg0) {
    s32 v1;
    s32 arg1;
    arg1 = 0;
    for (v1 = 0; (v1 < arg0); v1++) {
        arg1 = (arg1 + v1);
    }
    return arg1;
}
)",
      },
      RoundTripTestCase{
          .test_name = "LoopArraySum",
          .function_name = "ArraySum",
          .original_c = R"(
s32 ArraySum(s32* arr, s32 n) {
    s32 sum = 0;
    s32 i;
    for (i = 0; i < n; i++) {
        sum += arr[i];
    }
    return sum;
}
)",
      },
      RoundTripTestCase{
          .test_name = "LoopCountUp",
          .function_name = "CountUp",
          .original_c = R"(
s32 CountUp(s32 n) {
    s32 sum = 0;
    s32 i;
    for (i = 0; i < n; i++) {
        sum += 2;
    }
    return sum;
}
)",
      },
      RoundTripTestCase{
          .test_name = "LoopWhileCountDown",
          .function_name = "WhileCountDown",
          .original_c = R"(
s32 WhileCountDown(s32 n) {
    s32 r = 0;
    while (n > 0) {
        r += n;
        n--;
    }
    return r;
}
)",
      },
      RoundTripTestCase{
          .test_name = "LoopDoWhileSum",
          .function_name = "DoWhileSum",
          .original_c = R"(
s32 DoWhileSum(s32 n) {
    s32 sum = 0;
    do {
        sum += n;
        n--;
    } while (n > 0);
    return sum;
}
)",
      },
      RoundTripTestCase{
          .test_name = "LoopCopyArray",
          .function_name = "CopyArray",
          .original_c = R"(
void CopyArray(s32* dst, s32* src, s32 n) {
    s32 i;
    for (i = 0; i < n; i++) {
        dst[i] = src[i];
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "LoopArrayScale",
          .function_name = "ArrayScale",
          .original_c = R"(
void ArrayScale(s32* arr, s32 n, s32 scale) {
    s32 i;
    for (i = 0; i < n; i++) {
        arr[i] = arr[i] + scale;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "CallDirectOneArg",
          .function_name = "CallDirectOneArg",
          .original_c = R"(
extern s32 CalleeOne(s32 a);

s32 CallDirectOneArg(s32 a) {
    return CalleeOne(a);
}
)",
      },
      RoundTripTestCase{
          .test_name = "CallDirectTwoArgs",
          .function_name = "CallDirectTwoArgs",
          .original_c = R"(
extern s32 CalleeTwo(s32 a, s32 b);

s32 CallDirectTwoArgs(s32 a, s32 b) {
    return CalleeTwo(a, b);
}
)",
      },
      RoundTripTestCase{
          .test_name = "CallNonTailAdd",
          .function_name = "CallNonTailAdd",
          .original_c = R"(
extern s32 CalleeOne(s32 a);

s32 CallNonTailAdd(s32 a) {
    return CalleeOne(a) + 1;
}
)",
      },
      RoundTripTestCase{
          .test_name = "CallPreserveArgAcrossCall",
          .function_name = "CallPreserveArgAcrossCall",
          .original_c = R"(
extern s32 CalleeOne(s32 a);

s32 CallPreserveArgAcrossCall(s32 a) {
    return CalleeOne(a) + a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "CallDirectThreeArgs",
          .function_name = "CallDirectThreeArgs",
          .original_c = R"(
extern s32 CalleeThree(s32 a, s32 b, s32 c);

s32 CallDirectThreeArgs(s32 a, s32 b, s32 c) {
    return CalleeThree(a, b, c);
}
)",
      },
      RoundTripTestCase{
          .test_name = "CallDirectFourArgs",
          .function_name = "CallDirectFourArgs",
          .original_c = R"(
extern s32 CalleeFour(s32 a, s32 b, s32 c, s32 d);

s32 CallDirectFourArgs(s32 a, s32 b, s32 c, s32 d) {
    return CalleeFour(a, b, c, d);
}
)",
      },
      RoundTripTestCase{
          .test_name = "CallArgAdd",
          .function_name = "CallArgAdd",
          .original_c = R"(
extern s32 CalleeOne(s32 a);

s32 CallArgAdd(s32 a) {
    return CalleeOne(a + 5);
}
)",
      },
      RoundTripTestCase{
          .test_name = "CallPassConstant",
          .function_name = "CallPassConstant",
          .original_c = R"(
extern s32 CalleeOne(s32 a);

s32 CallPassConstant(void) {
    return CalleeOne(100);
}
)",
      },
      RoundTripTestCase{
          .test_name = "CallChain",
          .function_name = "CallChain",
          .original_c = R"(
extern s32 CalleeOne(s32 a);

s32 CallChain(s32 a) {
    return CalleeOne(CalleeOne(a));
}
)",
      },
      RoundTripTestCase{
          .test_name = "CallVoidOneArg",
          .function_name = "CallVoidOneArg",
          .original_c = R"(
extern void CalleeVoid(s32 a);

void CallVoidOneArg(s32 a) {
    CalleeVoid(a);
}
)",
      },
      RoundTripTestCase{
          .test_name = "CallPassTwoConstants",
          .function_name = "PassTwoConstants",
          .original_c = R"(
extern s32 CalleeTwo(s32 a, s32 b);

s32 PassTwoConstants(void) {
    return CalleeTwo(10, 20);
}
)",
      },
      RoundTripTestCase{
          .test_name = "StackArrayWithCalls",
          .function_name = "StackArrayWithCalls",
          .original_c = R"(
extern s32 ProcessArray(s32* arr, s32 n);

s32 StackArrayWithCalls(s32 a, s32 b, s32 c, s32 d) {
    s32 buf[4];
    buf[0] = a;
    buf[1] = b;
    buf[2] = c;
    buf[3] = d;
    return ProcessArray(buf, 4);
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalReadS32",
          .function_name = "ReadGlobalS32",
          .original_c = R"(
extern s32 gGlobalS32;

s32 ReadGlobalS32(void) {
    return gGlobalS32;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalWriteS32",
          .function_name = "WriteGlobalS32",
          .original_c = R"(
extern s32 gGlobalS32;

void WriteGlobalS32(s32 v) {
    gGlobalS32 = v;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalReadU16",
          .function_name = "ReadGlobalU16",
          .original_c = R"(
extern u16 gGlobalU16;

u32 ReadGlobalU16(void) {
    return gGlobalU16;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalWriteS8",
          .function_name = "WriteGlobalS8",
          .original_c = R"(
extern s8 gGlobalS8;

void WriteGlobalS8(s8 v) {
    gGlobalS8 = v;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalReadS8",
          .function_name = "ReadGlobalS8",
          .original_c = R"(
extern s8 gGlobalS8;

s32 ReadGlobalS8(void) {
    return gGlobalS8;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalReadS16",
          .function_name = "ReadGlobalS16",
          .original_c = R"(
extern s16 gGlobalS16;

s32 ReadGlobalS16(void) {
    return gGlobalS16;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalReadU32",
          .function_name = "ReadGlobalU32",
          .original_c = R"(
extern u32 gGlobalU32;

u32 ReadGlobalU32(void) {
    return gGlobalU32;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalWriteU16",
          .function_name = "WriteGlobalU16",
          .original_c = R"(
extern u16 gGlobalU16;

void WriteGlobalU16(u16 v) {
    gGlobalU16 = v;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalWriteU32",
          .function_name = "WriteGlobalU32",
          .original_c = R"(
extern u32 gGlobalU32;

void WriteGlobalU32(u32 v) {
    gGlobalU32 = v;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalIncrementS32",
          .function_name = "GlobalIncrementS32",
          .original_c = R"(
extern s32 gGlobalS32;

void GlobalIncrementS32(void) {
    gGlobalS32++;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalAddAssignS32",
          .function_name = "GlobalAddAssignS32",
          .original_c = R"(
extern s32 gGlobalS32;

void GlobalAddAssignS32(s32 v) {
    gGlobalS32 += v;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalSubAssignS32",
          .function_name = "GlobalSubAssignS32",
          .original_c = R"(
extern s32 gGlobalS32;

void GlobalSubAssignS32(s32 v) {
    gGlobalS32 -= v;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalAndAssignU32",
          .function_name = "GlobalAndAssignU32",
          .original_c = R"(
extern u32 gGlobalU32;

void GlobalAndAssignU32(u32 mask) {
    gGlobalU32 &= mask;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalOrAssignU32",
          .function_name = "GlobalOrAssignU32",
          .original_c = R"(
extern u32 gGlobalU32;

void GlobalOrAssignU32(u32 mask) {
    gGlobalU32 |= mask;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalWriteZeroS32",
          .function_name = "WriteZeroS32",
          .original_c = R"(
extern s32 gGlobalS32;

void WriteZeroS32(void) {
    gGlobalS32 = 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalReadAddArg",
          .function_name = "ReadAddArg",
          .original_c = R"(
extern s32 gGlobalS32;

s32 ReadAddArg(s32 a) {
    return gGlobalS32 + a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatAdd",
          .function_name = "AddFloat",
          .original_c = R"(
f32 AddFloat(f32 a, f32 b) {
    return a + b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatSub",
          .function_name = "SubFloat",
          .original_c = R"(
f32 SubFloat(f32 a, f32 b) {
    return a - b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatMul",
          .function_name = "MulFloat",
          .original_c = R"(
f32 MulFloat(f32 a, f32 b) {
    return a * b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatDiv",
          .function_name = "DivFloat",
          .original_c = R"(
f32 DivFloat(f32 a, f32 b) {
    return a / b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatNeg",
          .function_name = "NegFloat",
          .original_c = R"(
f32 NegFloat(f32 a) {
    return -a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoubleAdd",
          .function_name = "AddDouble",
          .original_c = R"(
f64 AddDouble(f64 a, f64 b) {
    return a + b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoubleSub",
          .function_name = "SubDouble",
          .original_c = R"(
f64 SubDouble(f64 a, f64 b) {
    return a - b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoubleMul",
          .function_name = "MulDouble",
          .original_c = R"(
f64 MulDouble(f64 a, f64 b) {
    return a * b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatConvertIntToFloat",
          .function_name = "ConvertIntToFloat",
          .original_c = R"(
f32 ConvertIntToFloat(s32 a) {
    return (f32)a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatConvertFloatToInt",
          .function_name = "ConvertFloatToInt",
          .original_c = R"(
s32 ConvertFloatToInt(f32 a) {
    return (s32)a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatConvertFloatToDouble",
          .function_name = "ConvertFloatToDouble",
          .original_c = R"(
f64 ConvertFloatToDouble(f32 a) {
    return (f64)a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatConvertDoubleToFloat",
          .function_name = "ConvertDoubleToFloat",
          .original_c = R"(
f32 ConvertDoubleToFloat(f64 a) {
    return (f32)a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoubleDiv",
          .function_name = "DivDouble",
          .original_c = R"(
f64 DivDouble(f64 a, f64 b) {
    return a / b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoubleNeg",
          .function_name = "NegDouble",
          .original_c = R"(
f64 NegDouble(f64 a) {
    return -a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoubleConvertIntToDouble",
          .function_name = "ConvertIntToDouble",
          .original_c = R"(
f64 ConvertIntToDouble(s32 a) {
    return (f64)a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoubleConvertDoubleToInt",
          .function_name = "ConvertDoubleToInt",
          .original_c = R"(
s32 ConvertDoubleToInt(f64 a) {
    return (s32)a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatLoad",
          .function_name = "LoadFloat",
          .original_c = R"(
f32 LoadFloat(f32* ptr) {
    return *ptr;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatStore",
          .function_name = "StoreFloat",
          .original_c = R"(
void StoreFloat(f32* ptr, f32 val) {
    *ptr = val;
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoubleLoad",
          .function_name = "LoadDouble",
          .original_c = R"(
f64 LoadDouble(f64* ptr) {
    return *ptr;
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoubleStore",
          .function_name = "StoreDouble",
          .original_c = R"(
void StoreDouble(f64 val, f64* ptr) {
    *ptr = val;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticAddThree",
          .function_name = "AddThree",
          .original_c = R"(
s32 AddThree(s32 a, s32 b, s32 c) {
    return a + b + c;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticSubThree",
          .function_name = "SubThree",
          .original_c = R"(
s32 SubThree(s32 a, s32 b, s32 c) {
    return a - b - c;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticAverageTwo",
          .function_name = "AverageTwo",
          .original_c = R"(
s32 AverageTwo(s32 a, s32 b) {
    return (a + b) >> 1;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticAverageUnsigned",
          .function_name = "AverageUnsigned",
          .original_c = R"(
u32 AverageUnsigned(u32 a, u32 b) {
    return (a + b) >> 1;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticMulAdd",
          .function_name = "MulAdd",
          .original_c = R"(
s32 MulAdd(s32 a, s32 b, s32 c) {
    return a * b + c;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticMulSub",
          .function_name = "MulSub",
          .original_c = R"(
s32 MulSub(s32 a, s32 b, s32 c) {
    return a * b - c;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticMaskAndShift",
          .function_name = "MaskAndShift",
          .original_c = R"(
u32 MaskAndShift(u32 a) {
    return (a & 0xFF00) >> 8;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticShiftAndMask",
          .function_name = "ShiftAndMask",
          .original_c = R"(
u32 ShiftAndMask(u32 a) {
    return (a >> 4) & 0x0F;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticNand",
          .function_name = "Nand",
          .original_c = R"(
u32 Nand(u32 a, u32 b) {
    return ~(a & b);
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticUnpackHighS16",
          .function_name = "UnpackHighS16",
          .original_c = R"(
s32 UnpackHighS16(u32 packed) {
    return (s32)(packed >> 16);
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticUnpackLowS16",
          .function_name = "UnpackLowS16",
          .original_c = R"(
s32 UnpackLowS16(u32 packed) {
    return (s16)(packed & 0xFFFF);
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticRotateLeftOne",
          .function_name = "RotateLeftOne",
          .original_c = R"(
u32 RotateLeftOne(u32 a) {
    return (a << 1) | (a >> 31);
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticIsOdd",
          .function_name = "IsOdd",
          .original_c = R"(
s32 IsOdd(s32 a) {
    return a & 1;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticClearLowestBit",
          .function_name = "ClearLowestBit",
          .original_c = R"(
u32 ClearLowestBit(u32 a) {
    return a & (a - 1);
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArrayAccessIndexedOffset",
          .function_name = "IndexedOffset",
          .original_c = R"(
s32 IndexedOffset(s32* arr, s32 i) {
    return arr[i + 2];
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArrayWriteIndexedOffset",
          .function_name = "WriteIndexedOffset",
          .original_c = R"(
void WriteIndexedOffset(s32* arr, s32 i, s32 v) {
    arr[i + 2] = v;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArrayReadS8Indexed",
          .function_name = "ReadS8Indexed",
          .original_c = R"(
s32 ReadS8Indexed(s8* arr, s32 i) {
    return arr[i];
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArrayReadS16Indexed",
          .function_name = "ReadS16Indexed",
          .original_c = R"(
s32 ReadS16Indexed(s16* arr, s32 i) {
    return arr[i];
}
)",
      },
      RoundTripTestCase{
          .test_name = "StructPoint3DNormSq",
          .function_name = "Point3DNormSq",
          .original_c = R"(
s32 Point3DNormSq(Point3D* p) {
    return p->x * p->x + p->y * p->y + p->z * p->z;
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct {
    s32 x;
    s32 y;
    s32 z;
} Point3D;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "StructPoint3DGetZ",
          .function_name = "Point3DGetZ",
          .original_c = R"(
s32 Point3DGetZ(Point3D* p) {
    return p->z;
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct {
    s32 x;
    s32 y;
    s32 z;
} Point3D;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "StructPoint3DSet",
          .function_name = "Point3DSet",
          .original_c = R"(
void Point3DSet(Point3D* p, s32 x, s32 y, s32 z) {
    p->x = x;
    p->y = y;
    p->z = z;
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct {
    s32 x;
    s32 y;
    s32 z;
} Point3D;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "BranchIfElseAssignDiff",
          .function_name = "IfElseAssignDiff",
          .original_c = R"(
s32 IfElseAssignDiff(s32 a, s32 b) {
    s32 res;
    if (a < b) {
        res = b - a;
    } else {
        res = a - b;
    }
    return res;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchMaxThree",
          .function_name = "MaxThree",
          .original_c = R"(
s32 MaxThree(s32 a, s32 b, s32 c) {
    s32 m = a;
    if (b > m) {
        m = b;
    }
    if (c > m) {
        m = c;
    }
    return m;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchMinThree",
          .function_name = "MinThree",
          .original_c = R"(
s32 MinThree(s32 a, s32 b, s32 c) {
    s32 m = a;
    if (b < m) {
        m = b;
    }
    if (c < m) {
        m = c;
    }
    return m;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchThreeWayBranch",
          .function_name = "ThreeWayBranch",
          .original_c = R"(
s32 ThreeWayBranch(s32 a) {
    if (a > 0) {
        return 1;
    }
    if (a < 0) {
        return -1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchTestBitZero",
          .function_name = "TestBitZero",
          .original_c = R"(
s32 TestBitZero(u32 val) {
    if (val & 1) {
        return 10;
    }
    return 20;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchSelectPositive",
          .function_name = "SelectPositive",
          .original_c = R"(
s32 SelectPositive(s32 a, s32 fallback) {
    if (a <= 0) {
        return fallback;
    }
    return a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchSelectZero",
          .function_name = "SelectZero",
          .original_c = R"(
s32 SelectZero(s32 a, s32 fallback) {
    if (a == 0) {
        return fallback;
    }
    return a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "LoopSumArrayS16",
          .function_name = "SumArrayS16",
          .original_c = R"(
s32 SumArrayS16(s16* arr, s32 n) {
    s32 sum = 0;
    s32 i;
    for (i = 0; i < n; i++) {
        sum += arr[i];
    }
    return sum;
}
)",
      },
      RoundTripTestCase{
          .test_name = "LoopZeroArray",
          .function_name = "ZeroArray",
          .original_c = R"(
void ZeroArray(s32* arr, s32 n) {
    s32 i;
    for (i = 0; i < n; i++) {
        arr[i] = 0;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "LoopDoWhileDecrement",
          .function_name = "DoWhileDecrement",
          .original_c = R"(
s32 DoWhileDecrement(s32 val) {
    s32 count = 0;
    do {
        count++;
        val -= 2;
    } while (val > 0);
    return count;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticBitClear",
          .function_name = "BitClear",
          .original_c = R"(
u32 BitClear(u32 val, u32 mask) {
    return val & ~mask;
}
)",
      },
      RoundTripTestCase{
          .test_name = "CallTwoArgsAdd",
          .function_name = "CallTwoArgsAdd",
          .original_c = R"(
extern s32 CalleeTwo(s32 a, s32 b);

s32 CallTwoArgsAdd(s32 a, s32 b) {
    return CalleeTwo(a + 1, b + 2);
}
)",
      },
      RoundTripTestCase{
          .test_name = "CallWithGlobal",
          .function_name = "CallWithGlobal",
          .original_c = R"(
extern s32 gGlobalS32;
extern s32 CalleeOne(s32 a);

s32 CallWithGlobal(void) {
    return CalleeOne(gGlobalS32);
}
)",
      },
      RoundTripTestCase{
          .test_name = "CallSetGlobal",
          .function_name = "CallSetGlobal",
          .original_c = R"(
extern s32 gGlobalS32;
extern s32 CalleeOne(s32 a);

void CallSetGlobal(s32 a) {
    gGlobalS32 = CalleeOne(a);
}
)",
      },
      RoundTripTestCase{
          .test_name = "CallAddConstant",
          .function_name = "CallAddConstant",
          .original_c = R"(
extern s32 CalleeOne(s32 a);

s32 CallAddConstant(s32 a) {
    return CalleeOne(a) + 10;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalConditionalIncrement",
          .function_name = "GlobalConditionalIncrement",
          .original_c = R"(
extern s32 gGlobalS32;

void GlobalConditionalIncrement(s32 cond) {
    if (cond) {
        gGlobalS32++;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalArrayRead",
          .function_name = "GlobalArrayRead",
          .original_c = R"(
extern s32 gGlobalArray[4];

s32 GlobalArrayRead(s32 idx) {
    return gGlobalArray[idx];
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalArrayWrite",
          .function_name = "GlobalArrayWrite",
          .original_c = R"(
extern s32 gGlobalArray[4];

void GlobalArrayWrite(s32 idx, s32 val) {
    gGlobalArray[idx] = val;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatScale",
          .function_name = "FloatScale",
          .original_c = R"(
f32 FloatScale(f32 a, f32 scale) {
    return a * scale;
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoubleScale",
          .function_name = "DoubleScale",
          .original_c = R"(
f64 DoubleScale(f64 a, f64 scale) {
    return a * scale;
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoubleMulAdd",
          .function_name = "DoubleMulAdd",
          .original_c = R"(
f64 DoubleMulAdd(f64 a, f64 b, f64 c) {
    return a * b + c;
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoubleMulSub",
          .function_name = "DoubleMulSub",
          .original_c = R"(
f64 DoubleMulSub(f64 a, f64 b, f64 c) {
    return a * b - c;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatAbs",
          .function_name = "FloatAbs",
          .original_c = R"(
f32 FloatAbs(f32 a) {
    if (a < 0.0f) {
        return -a;
    }
    return a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerChainedSelfAssign",
          .function_name = "ChainedSelfAssign",
          .original_c = R"(
void ChainedSelfAssign(s32 a, s32 b, s32 c) {
    s32 v0;
    v0 = (a | b);
    v0 = (v0 | 0xA0000000);
    *(s32*)v0 = c;
}
)",
      },
      RoundTripTestCase{
          .test_name = "WriteScaledFloats",
          .function_name = "WriteScaledFloats",
          .original_c = R"(
void WriteScaledFloats(f32* out, f32 a, f32 b, f32 c) {
    out[0] = a + a;
    out[1] = b + b;
    out[2] = c + c;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ScaleAndOffsetFloat",
          .function_name = "ScaleAndOffsetFloat",
          .original_c = R"(
f32 ScaleAndOffsetFloat(s32 mode, f32 x, f32 scale, f32 bias) {
    return (x * scale) + bias;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatToUintSimple",
          .function_name = "FloatToUintSimple",
          .original_c = R"(
u32 FloatToUintSimple(f32 val) {
    return (u32)val;
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoubleToUintSimple",
          .function_name = "DoubleToUintSimple",
          .original_c = R"(
u32 DoubleToUintSimple(f64 val) {
    return (u32)val;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ConvertFloatAndDoubleToUint",
          .function_name = "ConvertFloatAndDoubleToUint",
          .original_c = R"(
void ConvertFloatAndDoubleToUint(f32 a, f64 b, u32* out) {
    out[0] = (u32)a;
    out[1] = (u32)b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ConditionalFloatToUint",
          .function_name = "ConditionalFloatToUint",
          .original_c = R"(
u32 ConditionalFloatToUint(f32 val, s32 cond) {
    u32 res = 0;
    if (cond) {
        res = (u32)val;
    }
    return res + 1;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SwitchWithSharedTail",
          .function_name = "SwitchWithSharedTail",
          .original_c = R"(
s32 SwitchWithSharedTail(s32 x) {
    s32 res;
    switch (x) {
        case 0:
            return 100;
        case 1:
            res = x + 10;
            break;
        case 2:
            res = x + 20;
            break;
        case 3:
            res = x + 30;
            break;
        case 4:
            res = x + 40;
            break;
        case 5:
            res = x + 50;
            break;
        default:
            res = -1;
            break;
    }
    return res * 2;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SwitchDecisionTreeFourCases",
          .function_name = "SwitchDecisionTreeFourCases",
          .original_c = R"(
s32 SwitchDecisionTreeFourCases(s32 x) {
    switch (x) {
        case 1:
            return 10;
        case 2:
            return 20;
        case 3:
            return 30;
        case 4:
            return 40;
        default:
            return 0;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArrayScaleMul5",
          .function_name = "ArrayScaleMul5",
          .original_c = R"(
void ArrayScaleMul5(s32* arr, s32 n) {
    s32 i;
    for (i = 0; i < n; i++) {
        arr[i] = arr[i] * 5;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArrayScaleMul9",
          .function_name = "ArrayScaleMul9",
          .original_c = R"(
void ArrayScaleMul9(s32* arr, s32 n) {
    s32 i;
    for (i = 0; i < n; i++) {
        arr[i] = arr[i] * 9;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArrayTransformMul5",
          .function_name = "ArrayTransformMul5",
          .original_c = R"(
void ArrayTransformMul5(s32* dst, s32* src, s32 n) {
    s32 i;
    for (i = 0; i < n; i++) {
        dst[i] = src[i] * 5;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerWalkUnrolled4",
          .function_name = "PointerWalkUnrolled4",
          .original_c = R"(
void PointerWalkUnrolled4(s32* dst, s32* src, s32 count) {
    while (count > 0) {
        *dst++ = *src++ * 5;
        *dst++ = *src++ * 9;
        *dst++ = *src++ * 20;
        *dst++ = *src++ * 68;
        count--;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerWalkUnrolled8",
          .function_name = "PointerWalkUnrolled8",
          .original_c = R"(
void PointerWalkUnrolled8(s32* dst, s32* src, s32 count) {
    while (count > 0) {
        *dst++ = *src++ * 5;
        *dst++ = *src++ * 9;
        *dst++ = *src++ * 20;
        *dst++ = *src++ * 68;
        *dst++ = *src++ * 7;
        *dst++ = *src++ * 3;
        *dst++ = *src++ * 5;
        *dst++ = *src++ * 9;
        count--;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerWalkScaleAdd",
          .function_name = "PointerWalkScaleAdd",
          .original_c = R"(
void PointerWalkScaleAdd(s32* dst, s32* src, s32 count) {
    while (count > 0) {
        *dst++ = (*src++ * 5) + 10;
        *dst++ = (*src++ * 9) - 20;
        *dst++ = (*src++ * 20) + 30;
        *dst++ = (*src++ * 68) - 40;
        *dst++ = (*src++ * 7) + 50;
        *dst++ = (*src++ * 3) - 60;
        count--;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerWalkScaleSub",
          .function_name = "PointerWalkScaleSub",
          .original_c = R"(
void PointerWalkScaleSub(s32* dst, s32* src, s32 count) {
    while (count > 0) {
        *dst++ = (*src++ * 3) + 15;
        *dst++ = (*src++ * 7) - 25;
        *dst++ = (*src++ * 5) + 35;
        *dst++ = (*src++ * 9) - 45;
        *dst++ = (*src++ * 20) + 55;
        *dst++ = (*src++ * 68) - 65;
        count--;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerWalkScaleBitwise",
          .function_name = "PointerWalkScaleBitwise",
          .original_c = R"(
void PointerWalkScaleBitwise(s32* dst, s32* src, s32 count) {
    while (count > 0) {
        *dst++ = (*src++ * 5) ^ 0xFF;
        *dst++ = (*src++ * 9) & 0x7FFF;
        *dst++ = (*src++ * 20) | 0x100;
        *dst++ = (*src++ * 68) ^ 0x5555;
        *dst++ = (*src++ * 7) & 0x3FFF;
        *dst++ = (*src++ * 3) | 0x80;
        count--;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerWalkInPlaceScale6",
          .function_name = "PointerWalkInPlaceScale6",
          .original_c = R"(
void PointerWalkInPlaceScale6(s32* p, s32 count) {
    while (count > 0) {
        *p = (*p * 5) + 12; p++;
        *p = (*p * 9) - 34; p++;
        *p = (*p * 20) + 56; p++;
        *p = (*p * 68) - 78; p++;
        *p = (*p * 7) + 90; p++;
        *p = (*p * 3) - 12; p++;
        count--;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "ShiftAddMul5And9",
          .function_name = "ShiftAddMul5And9",
          .original_c = R"(
s32 ShiftAddMul5And9(s32 x, s32 y) {
    s32 a = x * 5;
    s32 b = y * 9;
    return a + b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ShiftAddMul20And68",
          .function_name = "ShiftAddMul20And68",
          .original_c = R"(
s32 ShiftAddMul20And68(s32 x, s32 y) {
    s32 a = x * 20;
    s32 b = y * 68;
    return a - b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ShiftAddMul7And3",
          .function_name = "ShiftAddMul7And3",
          .original_c = R"(
s32 ShiftAddMul7And3(s32 x, s32 y) {
    return (x * 7) + (y * 3);
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerWalkScale8",
          .function_name = "PointerWalkScale8",
          .original_c = R"(
void PointerWalkScale8(s32* dst, s32* src, s32 count) {
    while (count > 0) {
        *dst++ = (*src++ * 5) + 10;
        *dst++ = (*src++ * 9) - 20;
        *dst++ = (*src++ * 20) + 30;
        *dst++ = (*src++ * 68) - 40;
        *dst++ = (*src++ * 7) + 50;
        *dst++ = (*src++ * 3) - 60;
        *dst++ = (*src++ * 5) + 70;
        *dst++ = (*src++ * 9) - 80;
        count--;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerWalkScale10",
          .function_name = "PointerWalkScale10",
          .original_c = R"(
void PointerWalkScale10(s32* dst, s32* src, s32 count) {
    while (count > 0) {
        *dst++ = (*src++ * 5) + 11;
        *dst++ = (*src++ * 9) - 22;
        *dst++ = (*src++ * 20) + 33;
        *dst++ = (*src++ * 68) - 44;
        *dst++ = (*src++ * 7) + 55;
        *dst++ = (*src++ * 3) - 66;
        *dst++ = (*src++ * 5) + 77;
        *dst++ = (*src++ * 9) - 88;
        *dst++ = (*src++ * 20) + 99;
        *dst++ = (*src++ * 68) - 100;
        count--;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerWalkScale12",
          .function_name = "PointerWalkScale12",
          .original_c = R"(
void PointerWalkScale12(s32* dst, s32* src, s32 count) {
    while (count > 0) {
        *dst++ = (*src++ * 5) + 1;
        *dst++ = (*src++ * 9) - 2;
        *dst++ = (*src++ * 20) + 3;
        *dst++ = (*src++ * 68) - 4;
        *dst++ = (*src++ * 7) + 5;
        *dst++ = (*src++ * 3) - 6;
        *dst++ = (*src++ * 5) + 7;
        *dst++ = (*src++ * 9) - 8;
        *dst++ = (*src++ * 20) + 9;
        *dst++ = (*src++ * 68) - 10;
        *dst++ = (*src++ * 7) + 11;
        *dst++ = (*src++ * 3) - 12;
        count--;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerWalkScale16",
          .function_name = "PointerWalkScale16",
          .original_c = R"(
void PointerWalkScale16(s32* dst, s32* src, s32 count) {
    while (count > 0) {
        *dst++ = (*src++ * 5) + 1;
        *dst++ = (*src++ * 9) - 2;
        *dst++ = (*src++ * 20) + 3;
        *dst++ = (*src++ * 68) - 4;
        *dst++ = (*src++ * 7) + 5;
        *dst++ = (*src++ * 3) - 6;
        *dst++ = (*src++ * 5) + 7;
        *dst++ = (*src++ * 9) - 8;
        *dst++ = (*src++ * 20) + 9;
        *dst++ = (*src++ * 68) - 10;
        *dst++ = (*src++ * 7) + 11;
        *dst++ = (*src++ * 3) - 12;
        *dst++ = (*src++ * 5) + 13;
        *dst++ = (*src++ * 9) - 14;
        *dst++ = (*src++ * 20) + 15;
        *dst++ = (*src++ * 68) - 16;
        count--;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerWalkInPlaceScale8",
          .function_name = "PointerWalkInPlaceScale8",
          .original_c = R"(
void PointerWalkInPlaceScale8(s32* p, s32 count) {
    while (count > 0) {
        *p = (*p * 5) + 10; p++;
        *p = (*p * 9) - 20; p++;
        *p = (*p * 20) + 30; p++;
        *p = (*p * 68) - 40; p++;
        *p = (*p * 7) + 50; p++;
        *p = (*p * 3) - 60; p++;
        *p = (*p * 5) + 70; p++;
        *p = (*p * 9) - 80; p++;
        count--;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerWalkInPlaceScale12",
          .function_name = "PointerWalkInPlaceScale12",
          .original_c = R"(
void PointerWalkInPlaceScale12(s32* p, s32 count) {
    while (count > 0) {
        *p = (*p * 5) + 1; p++;
        *p = (*p * 9) - 2; p++;
        *p = (*p * 20) + 3; p++;
        *p = (*p * 68) - 4; p++;
        *p = (*p * 7) + 5; p++;
        *p = (*p * 3) - 6; p++;
        *p = (*p * 5) + 7; p++;
        *p = (*p * 9) - 8; p++;
        *p = (*p * 20) + 9; p++;
        *p = (*p * 68) - 10; p++;
        *p = (*p * 7) + 11; p++;
        *p = (*p * 3) - 12; p++;
        count--;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerWalkScale14",
          .function_name = "PointerWalkScale14",
          .original_c = R"(
void PointerWalkScale14(s32* dst, s32* src, s32 count) {
    while (count > 0) {
        *dst++ = (*src++ * 5) + 1;
        *dst++ = (*src++ * 9) - 2;
        *dst++ = (*src++ * 20) + 3;
        *dst++ = (*src++ * 68) - 4;
        *dst++ = (*src++ * 7) + 5;
        *dst++ = (*src++ * 3) - 6;
        *dst++ = (*src++ * 5) + 7;
        *dst++ = (*src++ * 9) - 8;
        *dst++ = (*src++ * 20) + 9;
        *dst++ = (*src++ * 68) - 10;
        *dst++ = (*src++ * 7) + 11;
        *dst++ = (*src++ * 3) - 12;
        *dst++ = (*src++ * 5) + 13;
        *dst++ = (*src++ * 9) - 14;
        count--;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerWalkInPlaceScale10",
          .function_name = "PointerWalkInPlaceScale10",
          .original_c = R"(
void PointerWalkInPlaceScale10(s32* p, s32 count) {
    while (count > 0) {
        *p = (*p * 5) + 11; p++;
        *p = (*p * 9) - 22; p++;
        *p = (*p * 20) + 33; p++;
        *p = (*p * 68) - 44; p++;
        *p = (*p * 7) + 55; p++;
        *p = (*p * 3) - 66; p++;
        *p = (*p * 5) + 77; p++;
        *p = (*p * 9) - 88; p++;
        *p = (*p * 20) + 99; p++;
        *p = (*p * 68) - 100; p++;
        count--;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerWalkS16Scale6",
          .function_name = "PointerWalkS16Scale6",
          .original_c = R"(
void PointerWalkS16Scale6(s16* dst, s16* src, s32 count) {
    while (count > 0) {
        *dst++ = (*src++ * 5) + 10;
        *dst++ = (*src++ * 9) - 20;
        *dst++ = (*src++ * 20) + 30;
        *dst++ = (*src++ * 68) - 40;
        *dst++ = (*src++ * 7) + 50;
        *dst++ = (*src++ * 3) - 60;
        count--;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerWalkS16Scale8",
          .function_name = "PointerWalkS16Scale8",
          .original_c = R"(
void PointerWalkS16Scale8(s16* dst, s16* src, s32 count) {
    while (count > 0) {
        *dst++ = (*src++ * 5) + 10;
        *dst++ = (*src++ * 9) - 20;
        *dst++ = (*src++ * 20) + 30;
        *dst++ = (*src++ * 68) - 40;
        *dst++ = (*src++ * 7) + 50;
        *dst++ = (*src++ * 3) - 60;
        *dst++ = (*src++ * 5) + 70;
        *dst++ = (*src++ * 9) - 80;
        count--;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerWalkScaleShift6",
          .function_name = "PointerWalkScaleShift6",
          .original_c = R"(
void PointerWalkScaleShift6(s32* dst, s32* src, s32 count) {
    while (count > 0) {
        *dst++ = (*src++ * 5) >> 2;
        *dst++ = (*src++ * 9) >> 3;
        *dst++ = (*src++ * 20) >> 4;
        *dst++ = (*src++ * 68) >> 5;
        *dst++ = (*src++ * 7) >> 2;
        *dst++ = (*src++ * 3) >> 1;
        count--;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerWalkScaleShift8",
          .function_name = "PointerWalkScaleShift8",
          .original_c = R"(
void PointerWalkScaleShift8(s32* dst, s32* src, s32 count) {
    while (count > 0) {
        *dst++ = (*src++ * 5) >> 2;
        *dst++ = (*src++ * 9) >> 3;
        *dst++ = (*src++ * 20) >> 4;
        *dst++ = (*src++ * 68) >> 5;
        *dst++ = (*src++ * 7) >> 2;
        *dst++ = (*src++ * 3) >> 1;
        *dst++ = (*src++ * 5) >> 3;
        *dst++ = (*src++ * 9) >> 2;
        count--;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "TransformArrayWithClamp",
          .function_name = "TransformArrayWithClamp",
          .original_c = R"(
void TransformArrayWithClamp(s32* dst, const s32* src, s32 count, s32 scale, s32 min_val, s32 max_val) {
    while (count > 0) {
        s32 val = (*src++ * scale) >> 8;
        if (val > max_val) {
            val = max_val;
        } else if (val < min_val) {
            val = min_val;
        }
        *dst++ = val;
        count--;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "Vector3ProcessVertices",
          .function_name = "Vector3ProcessVertices",
          .original_c = R"(
void Vector3ProcessVertices(s32* dst, s32* src, s32 count) {
    while (count > 0) {
        *dst++ = ((*src++ * 5) >> 4) + 10;
        *dst++ = ((*src++ * 9) >> 4) - 20;
        *dst++ = ((*src++ * 17) >> 4) + 30;
        *dst++ = ((*src++ * 33) >> 5) - 40;
        *dst++ = ((*src++ * 65) >> 6) + 50;
        *dst++ = ((*src++ * 129) >> 7) - 60;
        count--;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "NestedLoopSum",
          .function_name = "NestedLoopSum",
          .original_c = R"(
s32 NestedLoopSum(s32* matrix, s32 rows, s32 cols) {
    s32 total = 0;
    while (rows > 0) {
        s32 c = cols;
        while (c > 0) {
            total += *matrix++;
            c--;
        }
        rows--;
    }
    return total;
}
)",
      },
      RoundTripTestCase{
          .test_name = "NestedLoopMatrixClamp",
          .function_name = "NestedLoopMatrixClamp",
          .original_c = R"(
s32 NestedLoopMatrixClamp(s32* matrix, s32 rows, s32 cols, s32 limit) {
    s32 total = 0;
    while (rows > 0) {
        s32 c = cols;
        while (c > 0) {
            s32 v = *matrix++;
            if (v > limit) {
                total += limit;
            } else {
                total += v;
            }
            c--;
        }
        rows--;
    }
    return total;
}
)",
      },
      RoundTripTestCase{
          .test_name = "PipelineProcess",
          .function_name = "PipelineProcess",
          .original_c = R"(
s32 PipelineProcess(s32* data, s32 count) {
    s32 total = 0;
    while (count > 0) {
        s32 v = *data++;
        if (v > 0) {
            total += v;
        } else {
            total -= v;
        }
        count--;
    }
    return total;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArrayClampValues",
          .function_name = "ArrayClampValues",
          .original_c = R"(
void ArrayClampValues(s32* dst, s32* src, s32 count, s32 min_val, s32 max_val) {
    while (count > 0) {
        s32 v = *src++;
        if (v < min_val) {
            v = min_val;
        } else if (v > max_val) {
            v = max_val;
        }
        *dst++ = v;
        count--;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "LinearSearchFirstNegative",
          .function_name = "LinearSearchFirstNegative",
          .original_c = R"(
s32 LinearSearchFirstNegative(const s32* arr, s32 count) {
    s32 idx = 0;
    while (count > 0) {
        if (*arr < 0) {
            return idx;
        }
        arr++;
        idx++;
        count--;
    }
    return -1;
}
)",
      },
      RoundTripTestCase{
          .test_name = "LinearSearchFirstMatchingTarget",
          .function_name = "LinearSearchFirstMatchingTarget",
          .original_c = R"(
s32 LinearSearchFirstMatchingTarget(const s32* arr, s32 count, s32 target) {
    s32 idx = 0;
    while (count > 0) {
        if (*arr == target) {
            return idx;
        }
        arr++;
        idx++;
        count--;
    }
    return -1;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ComputeChecksum32",
          .function_name = "ComputeChecksum32",
          .original_c = R"(
u32 ComputeChecksum32(const u32* data, s32 count) {
    u32 sum1 = 1;
    u32 sum2 = 0;
    while (count > 0) {
        sum1 += *data++;
        sum2 += sum1;
        count--;
    }
    return sum1 ^ sum2;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SubwordSpillSlotReadback",
          .function_name = "SubwordSpillSlotReadback",
          .original_c = R"(
void SubwordSpillSlotReadback(s32 flag, s32 value, u16* destination_one, u16* destination_two) {
    if (flag & 1) {
        *destination_one = (u16)value;
    }
    if (flag & 2) {
        *destination_two = (u16)value;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "LoopWithUnsigned8BitCounter",
          .function_name = "LoopWithUnsigned8BitCounter",
          .original_c = R"(
u32 LoopWithUnsigned8BitCounter(const u32* array) {
    u8 counter = 0;
    u32 accumulator = 0;
    while (counter < 8) {
        accumulator += array[counter];
        counter++;
    }
    return accumulator;
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoWhileLoopMultiStatementLatch",
          .function_name = "DoWhileLoopMultiStatementLatch",
          .original_c = R"(
s32 DoWhileLoopMultiStatementLatch(const s32* source, s32* destination, s32 count) {
    s32 total = 0;
    do {
        s32 value = *source++;
        *destination++ = value;
        total += value;
        count--;
    } while (count > 0);
    return total;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatToUintPrecededByFloatComputation",
          .function_name = "FloatToUintPrecededByFloatComputation",
          .original_c = R"(
u32 FloatToUintPrecededByFloatComputation(f32 first_float, f32 second_float, f32 scale_factor) {
    f32 computed_float = (first_float + second_float) * scale_factor;
    return (u32)computed_float;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SwitchCasesSharedIntermediateBeforeLatch",
          .function_name = "SwitchCasesSharedIntermediateBeforeLatch",
          .original_c = R"(
s32 SwitchCasesSharedIntermediateBeforeLatch(const s32* array, s32 selector, s32 count) {
    s32 total = 0;
    do {
        s32 value;
        switch (selector) {
            case 0:
                value = *array * 2;
                break;
            case 1:
                value = *array * 3;
                break;
            case 2:
                value = *array * 4;
                break;
            case 3:
                value = *array * 5;
                break;
            case 4:
                value = *array + 1;
                break;
            case 5:
                value = *array + 2;
                break;
            default:
                value = 0;
                break;
        }
        total += value;
        array++;
        count--;
    } while (count > 0);
    return total;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SixParameterCalleeWithStackArgs",
          .function_name = "SixParameterCalleeWithStackArgs",
          .original_c = R"(
s32 SixParameterCalleeWithStackArgs(s32 a, s32 b, s32 c, s32 d, s32 e, s32 f) {
    return (a + b) - (c + d) + (e * f);
}
)",
      },
      RoundTripTestCase{
          .test_name = "BitfieldShiftMaskAndBranch",
          .function_name = "BitfieldShiftMaskAndBranch",
          .original_c = R"(
s32 BitfieldShiftMaskAndBranch(const u16* flags_ptr, s32 fallback) {
    u16 raw = flags_ptr[2];
    u32 mode = (raw >> 3) & 3;
    if (mode == 1) {
        return (raw & 7) + 10;
    }
    return fallback;
}
)",
      },
      RoundTripTestCase{
          .test_name = "MultiCallConditionAndReturnFolding",
          .function_name = "MultiCallConditionAndReturnFolding",
          .original_c = R"(
extern s32 CheckPrimary(s32 x);
extern s32 CheckSecondary(s32 x);
extern s32 ComputeResult(s32 x);

s32 MultiCallConditionAndReturnFolding(s32 x) {
    if (CheckPrimary(x) != 0) {
        if (CheckSecondary(x + 1) != 0) {
            return ComputeResult(x);
        }
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "CallerPassingSixArgumentsOnStack",
          .function_name = "CallerPassingSixArgumentsOnStack",
          .original_c = R"(
extern s32 CombineSixValues(s32 a, s32 b, s32 c, s32 d, s32 e, s32 f);

s32 CallerPassingSixArgumentsOnStack(s32 x, s32 y) {
    return CombineSixValues(x, y, x + 1, y + 2, x + 3, y + 4);
}
)",
      },
      RoundTripTestCase{
          .test_name = "MultiCalleeSavedLoopAndAccumulate",
          .function_name = "MultiCalleeSavedLoopAndAccumulate",
          .original_c = R"(
extern s32 TransformElement(s32 val);

s32 MultiCalleeSavedLoopAndAccumulate(s32 start_val, s32 step_val, s32 limit) {
    s32 acc = 0;
    s32 cur = start_val;
    do {
        acc += TransformElement(cur);
        cur += step_val;
    } while (cur < limit);
    return acc;
}
)",
      },
      RoundTripTestCase{
          .test_name = "CalleeSavedInitializedBeforeMultipleCalls",
          .function_name = "CalleeSavedInitializedBeforeMultipleCalls",
          .original_c = R"(
extern s32 ComputeStep(s32 x);

s32 CalleeSavedInitializedBeforeMultipleCalls(s32 a, s32 b) {
    s32 first = a + 5;
    s32 second = b + 10;
    s32 r1 = ComputeStep(first + second);
    return r1 + first + second;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SwitchOnLoadedByteWithNonZeroLowerBound",
          .function_name = "SwitchOnLoadedByteWithNonZeroLowerBound",
          .original_c = R"(
s32 SwitchOnLoadedByteWithNonZeroLowerBound(const u8* state_ptr, s32 base) {
    s32 res;
    switch (state_ptr[3]) {
        case 2:
            return 100;
        case 3:
            res = base + 20;
            break;
        case 4:
            res = base + 30;
            break;
        case 5:
            res = base + 40;
            break;
        case 6:
            res = base + 50;
            break;
        case 7:
            res = base + 60;
            break;
        default:
            res = -1;
            break;
    }
    return res * 2;
}
)",
      },
      RoundTripTestCase{
          .test_name = "MultiArgCallWithLoadedStructFields",
          .function_name = "MultiArgCallWithLoadedStructFields",
          .original_c = R"(
typedef struct {
    s32 id;
    s32 x;
    s32 y;
    s32 flags;
} EntityState;

extern s32 UpdateEntityPosition(s32 id, s32 x, s32 y, s32 flags);

s32 MultiArgCallWithLoadedStructFields(EntityState* ent) {
    s32 res = UpdateEntityPosition(ent->id, ent->x, ent->y, ent->flags);
    ent->flags = res;
    return res;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SignExtendedShortCallReturnInBranch",
          .function_name = "SignExtendedShortCallReturnInBranch",
          .original_c = R"(
extern s16 QueryShortStatus(s32 channel);
extern void NotifyComplete(s32 channel);

s32 SignExtendedShortCallReturnInBranch(s32 channel) {
    if (QueryShortStatus(channel) == 1) {
        NotifyComplete(channel);
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SequentialIfsReusingLoadedFieldAndCalls",
          .function_name = "SequentialIfsReusingLoadedFieldAndCalls",
          .original_c = R"(
extern void TriggerEventA(s32 id, s32 param);
extern void TriggerEventB(s32 id, s32 param);

void SequentialIfsReusingLoadedFieldAndCalls(s32* state) {
    if (state[0] == 1) {
        TriggerEventA(state[1], 10);
    }
    if (state[2] == 2) {
        TriggerEventB(state[3], 20);
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "StoreThroughIndexedStructPointerArray",
          .function_name = "StoreThroughIndexedStructPointerArray",
          .original_c = R"(
typedef struct {
    s32 x;
    s32 y;
    s32 z;
} ActorSlot;

void StoreThroughIndexedStructPointerArray(ActorSlot** table, s32 new_x, s32 new_y, s32 new_z) {
    table[0]->x = new_x;
    table[1]->y = new_y;
    table[2]->z = new_z;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatIntConvertWithInterleavedStores",
          .function_name = "FloatIntConvertWithInterleavedStores",
          .original_c = R"(
s32 FloatIntConvertWithInterleavedStores(s32 count, f32 scale, s32* out_meta, f32* out_float) {
    f32 fcount;
    f32 scaled;
    fcount = (f32)count;
    *out_meta = count + 1;
    scaled = fcount * scale;
    *out_float = scaled;
    return (s32)scaled;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatParametersPreservedAcrossCall",
          .function_name = "FloatParametersPreservedAcrossCall",
          .original_c = R"(
extern void NotifyMatrixUpdated(s32* out_flag);

f32 FloatParametersPreservedAcrossCall(s32* out_flag, f32 a, f32 b, f32 c) {
    f32 prod = a * b;
    NotifyMatrixUpdated(out_flag);
    return prod + c;
}
)",
      },
      RoundTripTestCase{
          .test_name = "CalleeSavedFloatPassedInGprAndStackAcrossCalls",
          .function_name = "CalleeSavedFloatPassedInGprAndStackAcrossCalls",
          .original_c = R"(
extern void ApplyVectorTransform(s32 slot, f32 x, f32 y, f32 z, f32 w);

void CalleeSavedFloatPassedInGprAndStackAcrossCalls(s32 slot, f32* vec) {
    f32 x = vec[0];
    f32 y = vec[1];
    ApplyVectorTransform(slot, x, y, x, y);
    ApplyVectorTransform(slot + 1, y, x, y, x);
}
)",
      },
      RoundTripTestCase{
          .test_name = "RepeatedSameArgPassedToMultiArgCall",
          .function_name = "RepeatedSameArgPassedToMultiArgCall",
          .original_c = R"(
extern s32 DispatchQuad(s32 cmd, s32 a, s32 b, s32 c);

s32 RepeatedSameArgPassedToMultiArgCall(s32 val) {
    return DispatchQuad(101, val, val, val);
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalScalarHalfwordAndByteUpdatesAroundCall",
          .function_name = "GlobalScalarHalfwordAndByteUpdatesAroundCall",
          .original_c = R"(
extern u16 g_frame_counter;
extern u8 g_mode_flag;
extern void SyncSubsystem(s32 frame);

s32 GlobalScalarHalfwordAndByteUpdatesAroundCall(u16 next_val) {
    u16 cur = g_frame_counter;
    g_frame_counter = next_val;
    SyncSubsystem(cur);
    if (g_mode_flag != 0) {
        return g_frame_counter;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalArrayReadU16",
          .function_name = "GlobalArrayReadU16",
          .original_c = R"(
extern u16 g_table_u16[16];

u16 GlobalArrayReadU16(s32 idx) {
    return g_table_u16[idx];
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalArrayWriteU16",
          .function_name = "GlobalArrayWriteU16",
          .original_c = R"(
extern u16 g_table_u16[16];

void GlobalArrayWriteU16(s32 idx, u16 val) {
    g_table_u16[idx] = val;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalArrayReadU8",
          .function_name = "GlobalArrayReadU8",
          .original_c = R"(
extern u8 g_table_u8[32];

u8 GlobalArrayReadU8(s32 idx) {
    return g_table_u8[idx];
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalArrayWriteU8",
          .function_name = "GlobalArrayWriteU8",
          .original_c = R"(
extern u8 g_table_u8[32];

void GlobalArrayWriteU8(s32 idx, u8 val) {
    g_table_u8[idx] = val;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalArrayReadS16",
          .function_name = "GlobalArrayReadS16",
          .original_c = R"(
extern s16 g_table_s16[16];

s16 GlobalArrayReadS16(s32 idx) {
    return g_table_s16[idx];
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalArrayReadS8",
          .function_name = "GlobalArrayReadS8",
          .original_c = R"(
extern s8 g_table_s8[32];

s8 GlobalArrayReadS8(s32 idx) {
    return g_table_s8[idx];
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalArrayReadFloat",
          .function_name = "GlobalArrayReadFloat",
          .original_c = R"(
extern f32 g_table_f32[16];

f32 GlobalArrayReadFloat(s32 idx) {
    return g_table_f32[idx];
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalArrayWriteFloat",
          .function_name = "GlobalArrayWriteFloat",
          .original_c = R"(
extern f32 g_table_f32[16];

void GlobalArrayWriteFloat(s32 idx, f32 val) {
    g_table_f32[idx] = val;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalArrayReadModifyWriteAtIndex",
          .function_name = "GlobalArrayReadModifyWriteAtIndex",
          .original_c = R"(
extern s32 g_counters[16];

s32 GlobalArrayReadModifyWriteAtIndex(s32 idx, s32 delta) {
    g_counters[idx] += delta;
    return g_counters[idx];
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalPointerDereferenceLoadAndStore",
          .function_name = "GlobalPointerDereferenceLoadAndStore",
          .original_c = R"(
extern s32* g_active_buffer;

s32 GlobalPointerDereferenceLoadAndStore(s32 idx, s32 val) {
    s32 prev = g_active_buffer[idx];
    g_active_buffer[idx] = prev + val;
    return prev;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalArrayConditionalUpdateAroundCall",
          .function_name = "GlobalArrayConditionalUpdateAroundCall",
          .original_c = R"(
extern s32 g_slot_status[16];
extern void NotifySlotChanged(s32 idx, s32 status);

s32 GlobalArrayConditionalUpdateAroundCall(s32 idx, s32 next_status) {
    if (g_slot_status[idx] != next_status) {
        g_slot_status[idx] = next_status;
        NotifySlotChanged(idx, next_status);
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GlobalParallelArraysReadAndUpdate",
          .function_name = "GlobalParallelArraysReadAndUpdate",
          .original_c = R"(
extern s32 g_slot_ids[8];
extern s32 g_slot_states[8];
extern s32 g_slot_timers[8];

s32 GlobalParallelArraysReadAndUpdate(s32 idx, s32 new_state) {
    g_slot_states[idx] = new_state;
    g_slot_timers[idx] = 0;
    return g_slot_ids[idx];
}
)",
      },
      RoundTripTestCase{
          .test_name = "LinkedListSortedInsertVoid",
          .function_name = "LinkedListSortedInsertVoid",
          .original_c = R"(
void LinkedListSortedInsertVoid(ListNode* head, ListNode* node) {
    ListNode* prev = head;
    ListNode* curr = head->next;
    s32 pri = node->pri;
    while (curr->pri >= pri) {
        prev = curr;
        curr = curr->next;
    }
    node->next = prev->next;
    prev->next = node;
    node->head_ref = head;
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct ListNode {
    struct ListNode* next;
    s32 pri;
    struct ListNode* head_ref;
} ListNode;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "LinkedListPopFrontReturnNode",
          .function_name = "LinkedListPopFrontReturnNode",
          .original_c = R"(
ListNode* LinkedListPopFrontReturnNode(ListNode** head_ptr) {
    ListNode* node = *head_ptr;
    *head_ptr = node->next;
    return node;
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct ListNode {
    struct ListNode* next;
    s32 value;
} ListNode;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "LinkedListPushFrontVoid",
          .function_name = "LinkedListPushFrontVoid",
          .original_c = R"(
void LinkedListPushFrontVoid(ListNode** head_ptr, ListNode* node) {
    node->next = *head_ptr;
    *head_ptr = node;
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct ListNode {
    struct ListNode* next;
    s32 value;
} ListNode;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "LinkedListSumValuesWhileNotNull",
          .function_name = "LinkedListSumValuesWhileNotNull",
          .original_c = R"(
s32 LinkedListSumValuesWhileNotNull(ListNode* curr) {
    s32 sum = 0;
    while (curr != 0) {
        sum += curr->value;
        curr = curr->next;
    }
    return sum;
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct ListNode {
    struct ListNode* next;
    s32 value;
} ListNode;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "LinkedListFindNodeByKey",
          .function_name = "LinkedListFindNodeByKey",
          .original_c = R"(
ListNode* LinkedListFindNodeByKey(ListNode* curr, s32 key) {
    while (curr != 0) {
        if (curr->key == key) {
            return curr;
        }
        curr = curr->next;
    }
    return 0;
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct ListNode {
    struct ListNode* next;
    s32 key;
    s32 value;
} ListNode;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "LinkedListClearFlagsVoidLoop",
          .function_name = "LinkedListClearFlagsVoidLoop",
          .original_c = R"(
void LinkedListClearFlagsVoidLoop(ListNode* curr) {
    while (curr != 0) {
        curr->flags = 0;
        curr = curr->next;
    }
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct ListNode {
    struct ListNode* next;
    s32 flags;
} ListNode;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "PointerLoopUnpackAndScaleToFloatVoid",
          .function_name = "PointerLoopUnpackAndScaleToFloatVoid",
          .original_c = R"(
void PointerLoopUnpackAndScaleToFloatVoid(f32* dst, s32* src) {
    s32* end = src + 8;
    do {
        s32 w0 = src[0];
        s32 w1 = src[8];
        dst[0] = (f32)((w0 & 0xFFFF0000) | ((u32)w1 >> 16)) * 1.52587891e-05f;
        dst[1] = (f32)((w0 << 16) | (w1 & 0xFFFF)) * 1.52587891e-05f;
        src++;
        dst += 2;
    } while (src != end);
}
)",
      },
      RoundTripTestCase{
          .test_name = "StackBufferTwoCallsWithThreeFloatGprParamsAndThreeStackParams",
          .function_name = "StackBufferTwoCallsWithThreeFloatGprParamsAndThreeStackParams",
          .original_c = R"(
extern void UnpackBuffer(f32* dst, s32* src);
extern void ProcessUnpacked(f32* buf, f32 x, f32 y, f32 z, s32 a, s32 b, s32 c);

void StackBufferTwoCallsWithThreeFloatGprParamsAndThreeStackParams(
    s32* src, f32 x, f32 y, f32 z, s32 a, s32 b, s32 c) {
    f32 buf[16];
    UnpackBuffer(buf, src);
    ProcessUnpacked(buf, x, y, z, a, b, c);
}
)",
      },
      RoundTripTestCase{
          .test_name = "PreserveTwoFloatGprParamsAcrossCall",
          .function_name = "PreserveTwoFloatGprParamsAcrossCall",
          .original_c = R"(
extern s32 PrepareTarget(s32 id);
extern void ApplyFloatPair(s32 handle, f32 x, f32 y, s32 extra);

void PreserveTwoFloatGprParamsAcrossCall(s32 id, f32 x, f32 y, s32 extra) {
    s32 handle = PrepareTarget(id);
    ApplyFloatPair(handle, x, y, extra);
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerArrayCopyWithStrideVoidLoop",
          .function_name = "PointerArrayCopyWithStrideVoidLoop",
          .original_c = R"(
void PointerArrayCopyWithStrideVoidLoop(s32* dst, s32* src, s32 count) {
    if (count > 0) {
        s32* end = src + count;
        do {
            *dst = *src;
            src++;
            dst += 2;
        } while (src != end);
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "LinkedListCountMatchingNodes",
          .function_name = "LinkedListCountMatchingNodes",
          .original_c = R"(
s32 LinkedListCountMatchingNodes(ListNode* curr, s32 target_type) {
    s32 count = 0;
    while (curr != 0) {
        if (curr->type == target_type) {
            count++;
        }
        curr = curr->next;
    }
    return count;
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct ListNode {
    struct ListNode* next;
    s32 type;
} ListNode;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "LinkedListInvokeCallbackPerNode",
          .function_name = "LinkedListInvokeCallbackPerNode",
          .original_c = R"(
extern void OnVisitNode(s32 id, s32 ctx);

void LinkedListInvokeCallbackPerNode(ListNode* curr, s32 ctx) {
    while (curr != 0) {
        OnVisitNode(curr->id, ctx);
        curr = curr->next;
    }
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct ListNode {
    struct ListNode* next;
    s32 id;
} ListNode;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "LeafFunctionSavingCalleeSavedAtSpZero",
          .function_name = "LeafFunctionSavingCalleeSavedAtSpZero",
          .original_c = R"(
s32 LeafFunctionSavingCalleeSavedAtSpZero(s32* a, s32* b, s32* c, s32* d) {
    s32 sum = 0;
    s32 i = 0;
    while (i < 16) {
        s32 v0 = a[i];
        s32 v1 = b[i];
        s32 v2 = c[i];
        s32 v3 = d[i];
        s32 v4 = a[i + 1];
        s32 v5 = b[i + 1];
        s32 v6 = c[i + 1];
        s32 v7 = d[i + 1];
        sum += (v0 ^ v1) + (v2 ^ v3) + (v4 ^ v5) + (v6 ^ v7);
        i++;
    }
    return sum;
}
)",
      },
      RoundTripTestCase{
          .test_name = "StackLocalBufferWithMixedThreeCallSizes",
          .function_name = "StackLocalBufferWithMixedThreeCallSizes",
          .original_c = R"(
extern void CallSevenArgs(s32 a0, s32* out_buf, s32 a2, s32 a3, f32 a4, f32 a5, f32 a6);
extern void CallTenArgs(s32 a0, s32 a1, s32 a2, s32 a3, f32 a4, f32 a5, f32 a6, f32 a7, f32 a8, f32 a9);
extern void CallTwelveArgs(s32 a0, s32 a1, s32 a2, s32 a3, f32 a4, f32 a5, f32 a6, f32 a7, f32 a8, f32 a9, s32 a10, s32 a11);

s32 StackLocalBufferWithMixedThreeCallSizes(s32* p, s32 mode) {
    s32 local_buf[2];
    CallSevenArgs(p[0], local_buf, p[1], p[2], *(f32*)&p[3], *(f32*)&p[4], *(f32*)&p[5]);
    if (mode == 0) {
        CallTenArgs(local_buf[0], p[6], p[7], p[8], *(f32*)&p[9], *(f32*)&p[10], *(f32*)&p[11], *(f32*)&p[12], *(f32*)&p[13], *(f32*)&p[14]);
    } else {
        CallTwelveArgs(local_buf[0], p[6], p[7], p[8], *(f32*)&p[9], *(f32*)&p[10], *(f32*)&p[11], *(f32*)&p[12], *(f32*)&p[13], *(f32*)&p[14], p[15], p[16]);
    }
    return local_buf[0];
}
)",
      },
      RoundTripTestCase{
          .test_name = "CallWithSevenConstantAndStackArgsInsideBranch",
          .function_name = "CallWithSevenConstantAndStackArgsInsideBranch",
          .original_c = R"(
extern void InitConfigSevenArgs(s32 a0, s32 a1, s32 a2, s32 a3, s32 a4, s32 a5, s32 a6);
extern void PreStep(void);

void CallWithSevenConstantAndStackArgsInsideBranch(s32 flag, s8* state) {
    if (flag != 0) {
        PreStep();
        InitConfigSevenArgs(0, 8, 2, 64, 64, 256, 4096);
        state[0] = 0;
        state[1] = 0;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "CallWithSignExtendedHalfwordFifthArgInsideLoop",
          .function_name = "CallWithSignExtendedHalfwordFifthArgInsideLoop",
          .original_c = R"(
extern void SubmitRectFiveArgs(s32 handle, s32 x, s32 y, s32 w, s32 h);

void CallWithSignExtendedHalfwordFifthArgInsideLoop(s32 handle, s16* coords, s16* end) {
    while (coords != end) {
        s32 h = (s16)(coords[3] + 6);
        SubmitRectFiveArgs(handle, (s16)(coords[0] - 6), (s16)(coords[1] - 6), (s16)(coords[2] + 6), h);
        coords += 4;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatParamsAfterTwoPointerParamsWithCalls",
          .function_name = "FloatParamsAfterTwoPointerParamsWithCalls",
          .original_c = R"(
extern void ApplyForce(s32* dst, f32 fx, f32 fy);

void FloatParamsAfterTwoPointerParamsWithCalls(s32* dst, s32* src, f32 scale_x, f32 scale_y) {
    f32 x = (f32)src[0] * scale_x;
    f32 y = (f32)src[1] * scale_y;
    ApplyForce(dst, x, y);
}
)",
      },
      RoundTripTestCase{
          .test_name = "UnsignedByteLoadsConvertedToFloatStackArgs",
          .function_name = "UnsignedByteLoadsConvertedToFloatStackArgs",
          .original_c = R"(
extern void ComputePlane(s32* out_plane, f32 x0, f32 y0, f32 z0, f32 x1, f32 y1, f32 z1, f32 x2, f32 y2, f32 z2);

void UnsignedByteLoadsConvertedToFloatStackArgs(s32* out_plane, u8* pts) {
    ComputePlane(out_plane, (f32)pts[1], (f32)pts[2], (f32)pts[3], (f32)pts[4], (f32)pts[5], (f32)pts[6], (f32)pts[7], (f32)pts[8], (f32)pts[9]);
}
)",
      },
      RoundTripTestCase{
          .test_name = "VoidFunctionUpdatingPointerHeadWithoutReturn",
          .function_name = "VoidFunctionUpdatingPointerHeadWithoutReturn",
          .original_c = R"(
void VoidFunctionUpdatingPointerHeadWithoutReturn(ListNode** head) {
    ListNode* first = *head;
    if (first != 0) {
        *head = first->next;
    }
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct ListNode {
    struct ListNode* next;
    s32 val;
} ListNode;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "MultipleCallsWithFiveStackArgsInSwitchCases",
          .function_name = "MultipleCallsWithFiveStackArgsInSwitchCases",
          .original_c = R"(
extern s32 SetupLayerFiveArgs(s32 id, s32 a, s32 b, s32 addr, s32 extra);

s32 MultipleCallsWithFiveStackArgsInSwitchCases(s32 cmd) {
    s32 res = 0;
    if (cmd == 1) {
        res = SetupLayerFiveArgs(0, 14, 14, 0x1000, 0x2000);
    } else if (cmd == 2) {
        res = SetupLayerFiveArgs(0, 255, 255, 255, 255);
    } else if (cmd == 3) {
        res = SetupLayerFiveArgs(0, 0, 0, 0, 0);
    }
    return res;
}
)",
      },
      RoundTripTestCase{
          .test_name = "PreservePointerAcrossTwoVoidCallsBeforeStore",
          .function_name = "PreservePointerAcrossTwoVoidCallsBeforeStore",
          .original_c = R"(
extern void PrepareEntity(EntityState* e);
extern void NotifySystem(s32 mode);

void PreservePointerAcrossTwoVoidCallsBeforeStore(EntityState* e, s32 new_mode) {
    if (e->flags != 0) {
        PrepareEntity(e);
        NotifySystem(new_mode);
        e->mode = new_mode;
        e->timer = 0;
    }
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct EntityState {
    s32 flags;
    s32 timer;
    s32 mode;
} EntityState;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "SixParametersWithFourFloatStackAndRegisterArgs",
          .function_name = "SixParametersWithFourFloatStackAndRegisterArgs",
          .original_c = R"(
extern void WriteVec3(f32* dst, f32 x, f32 y, f32 z);

void SixParametersWithFourFloatStackAndRegisterArgs(f32* dst, s32 mode, f32 x0, f32 y0, f32 x1, f32 y1) {
    f32 dx = x1 - x0;
    f32 dy = y1 - y0;
    if (mode != 0) {
        WriteVec3(dst, dx, dy, dx + dy);
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "CallResultPassedToSecondCallAndStoredToGlobal",
          .function_name = "CallResultPassedToSecondCallAndStoredToGlobal",
          .original_c = R"(
extern s32 AllocateResource(s32 size);
extern void InitializeResource(s32 handle, s32 flags);

s32 CallResultPassedToSecondCallAndStoredToGlobal(s32 size, s32 flags) {
    s32 h = AllocateResource(size);
    gLastHandle = h;
    InitializeResource(h, flags);
    return h;
}
)",
          .options = {
              .extra_types_header = R"(
extern s32 gLastHandle;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "LoopCallingValidatorAndUpdatingStructFields",
          .function_name = "LoopCallingValidatorAndUpdatingStructFields",
          .original_c = R"(
extern s32 ComputeSlotBonus(s32 id, s32 score);

s32 LoopCallingValidatorAndUpdatingStructFields(SlotEntry* slots, s32 count) {
    s32 updated = 0;
    s32 i = 0;
    while (i < count) {
        if (slots[i].active != 0) {
            slots[i].bonus = ComputeSlotBonus(slots[i].id, slots[i].score);
            updated++;
        }
        i++;
    }
    return updated;
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct SlotEntry {
    s32 active;
    s32 id;
    s32 score;
    s32 bonus;
} SlotEntry;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "SignedDivisionByHundredAndAccumulateFloat",
          .function_name = "SignedDivisionByHundredAndAccumulateFloat",
          .original_c = R"(
f32 SignedDivisionByHundredAndAccumulateFloat(const u8* values, s32 idx) {
    s32 a = (values[idx] * 25) / 100;
    s32 b = (values[idx + 7] * 25) / 100;
    return (f32)a + (f32)b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "NestedIfElseChainWithCallsAndSharedCleanup",
          .function_name = "NestedIfElseChainWithCallsAndSharedCleanup",
          .original_c = R"(
extern s32 CheckConditionA(s32 x);
extern s32 CheckConditionB(s32 x);
extern void TriggerEventA(s32 a, s32 b);
extern void TriggerEventB(s32 a, s32 b);
extern void FinalizeStep(s32 status);

void NestedIfElseChainWithCallsAndSharedCleanup(s32 x, s32 y) {
    if (CheckConditionA(x) != 0) {
        TriggerEventA(x, 10);
        gCurrentPhase = 1;
    } else if (CheckConditionB(y) != 0) {
        TriggerEventB(y, 20);
        gCurrentPhase = 2;
    } else {
        gCurrentPhase = 0;
    }
    FinalizeStep(gCurrentPhase);
}
)",
          .options = {
              .extra_types_header = R"(
extern s32 gCurrentPhase;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "MultipleStructPointerStoresAfterHelperCall",
          .function_name = "MultipleStructPointerStoresAfterHelperCall",
          .original_c = R"(
extern s32 StepVelocity(s32 v, s32 accel);

void MultipleStructPointerStoresAfterHelperCall(ActorTransform* t, s32 ax, s32 ay, s32 az) {
    t->vx = StepVelocity(t->vx, ax);
    t->vy = StepVelocity(t->vy, ay);
    t->vz = StepVelocity(t->vz, az);
    t->x += t->vx;
    t->y += t->vy;
    t->z += t->vz;
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct ActorTransform {
    s32 x;
    s32 y;
    s32 z;
    s32 vx;
    s32 vy;
    s32 vz;
} ActorTransform;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "FourFloatStackArgumentsToMatrixHelper",
          .function_name = "FourFloatStackArgumentsToMatrixHelper",
          .original_c = R"(
extern void BuildTransformEightArgs(s32* mtx, s32 flags, f32 rx, f32 ry, f32 rz, f32 tx, f32 ty, f32 tz);

void FourFloatStackArgumentsToMatrixHelper(s32* mtx, const f32* params, s32 flags) {
    BuildTransformEightArgs(mtx, flags, params[0], params[1], params[2], params[3], params[4], params[5]);
}
)",
      },
      RoundTripTestCase{
          .test_name = "NonZeroLoFloatConstantScaling",
          .function_name = "NonZeroLoFloatConstantScaling",
          .original_c = R"(
f32 NonZeroLoFloatConstantScaling(f32 x, f32 y) {
    return x * 0.2f + y * 0.1f;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatTruncationStoredDirectlyToMemory",
          .function_name = "FloatTruncationStoredDirectlyToMemory",
          .original_c = R"(
void FloatTruncationStoredDirectlyToMemory(s32* out, f32 a, f32 b, f32 c) {
    out[0] = (s32)(a * b + c);
    out[1] = (s32)(a - b);
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatStackParametersUsedInArithmeticAndStore",
          .function_name = "FloatStackParametersUsedInArithmeticAndStore",
          .original_c = R"(
void FloatStackParametersUsedInArithmeticAndStore(
    f32* out, f32 a, f32 b, f32 c, f32 d, f32 e, f32 f) {
    out[0] = a + d;
    out[1] = b + e;
    out[2] = c + f;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatStackParametersPreservedAcrossHelperCall",
          .function_name = "FloatStackParametersPreservedAcrossHelperCall",
          .original_c = R"(
extern void PrepareFloatOutput(f32* out);

void FloatStackParametersPreservedAcrossHelperCall(
    f32* out, f32 a, f32 b, f32 c, f32 d, f32 e) {
    f32 sum0 = a + d;
    f32 sum1 = b + e;
    PrepareFloatOutput(out);
    out[0] = sum0;
    out[1] = sum1;
    out[2] = c;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatGprParamsWithFirstFloatRegReusedForStatusReturn",
          .function_name = "FloatGprParamsWithFirstFloatRegReusedForStatusReturn",
          .original_c = R"(
extern f32 gVecActorX[64];
extern f32 gVecActorY[64];
extern f32 gVecActorZ[64];
extern u16 gVecActorFlags[64];

s32 FloatGprParamsWithFirstFloatRegReusedForStatusReturn(u16 index, f32 x, f32 y, f32 z) {
    s32 result = 0;
    if (index < 64) {
        if (gVecActorFlags[index] & 1) {
            gVecActorX[index] = x;
            gVecActorY[index] = y;
            gVecActorZ[index] = z;
            result = 1;
        }
    }
    return result;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatGprParamsIncrementalUpdateWithStatusReturn",
          .function_name = "FloatGprParamsIncrementalUpdateWithStatusReturn",
          .original_c = R"(
s32 FloatGprParamsIncrementalUpdateWithStatusReturn(VecActor* a, f32 dx, f32 dy, f32 dz) {
    s32 result = 0;
    if (a != 0) {
        if (a->flags & 1) {
            a->x += dx;
            a->y += dy;
            a->z += dz;
            result = 1;
        }
    }
    return result;
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct VecActor {
    u16 flags;
    f32 x;
    f32 y;
    f32 z;
} VecActor;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "GlobalStoreBeforeFloatArgumentForwardingCall",
          .function_name = "GlobalStoreBeforeFloatArgumentForwardingCall",
          .original_c = R"(
extern u8 DispatchUniformScale(u16 id, f32 sx, f32 sy, f32 sz);

u8 GlobalStoreBeforeFloatArgumentForwardingCall(f32 scale) {
    gActiveMode = 2;
    return DispatchUniformScale(91, scale, scale, scale);
}
)",
          .options = {
              .extra_types_header = R"(
extern u8 gActiveMode;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "SixFloatStackParametersToMatrixInit",
          .function_name = "SixFloatStackParametersToMatrixInit",
          .original_c = R"(
void SixFloatStackParametersToMatrixInit(
    f32* m, s32 mode, f32 a, f32 b, f32 c, f32 d, f32 e, f32 f, f32 g, f32 h) {
    m[0] = a * d + g;
    m[1] = b * e + h;
    m[2] = c * f;
    if (mode != 0) {
        m[3] = 1.0f;
    } else {
        m[3] = 0.0f;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "CalleeSavedFloatCarriersAcrossTwoSqrtCalls",
          .function_name = "CalleeSavedFloatCarriersAcrossTwoSqrtCalls",
          .original_c = R"(
extern f32 HelperLength(f32 sq);

void CalleeSavedFloatCarriersAcrossTwoSqrtCalls(
    f32* out, f32 x0, f32 y0, f32 z0, f32 x1, f32 y1, f32 z1) {
    f32 dx = x1 - x0;
    f32 dy = y1 - y0;
    f32 dz = z1 - z0;
    f32 inv0 = HelperLength(dx * dx + dy * dy + dz * dz);
    f32 inv1;
    dx *= inv0;
    dy *= inv0;
    dz *= inv0;
    inv1 = HelperLength(dx * dx + dy * dy);
    out[0] = dx * inv1;
    out[1] = dy * inv1;
    out[2] = dz;
    out[3] = -(x0 * dx + y0 * dy + z0 * dz);
}
)",
      },
      RoundTripTestCase{
          .test_name = "ContinuedFractionIntToFloatLoopSinglePrecision",
          .function_name = "ContinuedFractionIntToFloatLoopSinglePrecision",
          .original_c = R"(
f32 ContinuedFractionIntToFloatLoopSinglePrecision(f32 x) {
    f32 acc = 0.0f;
    s32 k = 12;
    s32 odd = 25;
    do {
        s32 sq = k * k;
        k -= 4;
        odd -= 8;
        acc = ((f32)sq * x * x) / ((f32)odd + acc);
    } while (k != 0);
    return x / (1.0f + acc);
}
)",
      },
      RoundTripTestCase{
          .test_name = "ContinuedFractionIntToFloatLoopDoublePrecision",
          .function_name = "ContinuedFractionIntToFloatLoopDoublePrecision",
          .original_c = R"(
f64 ContinuedFractionIntToFloatLoopDoublePrecision(f64 x) {
    f64 acc = 0.0;
    s32 k = 12;
    s32 odd = 25;
    do {
        s32 sq = k * k;
        k -= 4;
        odd -= 8;
        acc = ((f64)sq * x * x) / ((f64)odd + acc);
    } while (k != 0);
    return x / (1.0 + acc);
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoublePrecisionConstantOffsetAdjustmentFromFloat",
          .function_name = "DoublePrecisionConstantOffsetAdjustmentFromFloat",
          .original_c = R"(
f32 DoublePrecisionConstantOffsetAdjustmentFromFloat(f32 val, f32 sign_ref) {
    if (val > 1.0f) {
        val = (f32)(gHalfPiDouble - (f64)val);
    }
    if (sign_ref < 0.0f) {
        val = (f32)(gPiDouble - (f64)val);
    }
    return val;
}
)",
          .options = {
              .extra_types_header = R"(
extern f64 gHalfPiDouble;
extern f64 gPiDouble;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "ConditionalMultiFloatStackArgHelperCalls",
          .function_name = "ConditionalMultiFloatStackArgHelperCalls",
          .original_c = R"(
extern void SetupPerspective(s32* mtx, u16* norm, f32 fovy, f32 aspect, f32 near_p, f32 far_p, f32 scale);
extern void SetupLookAt(s32* mtx, f32 ex, f32 ey, f32 ez, f32 ax, f32 ay, f32 az);

void ConditionalMultiFloatStackArgHelperCalls(CameraRig* rig, s32* mtx, u16* norm) {
    if (rig->mode == 1) {
        SetupPerspective(mtx, norm, rig->fovy, rig->aspect, rig->near_p, rig->far_p, 1.0f);
    }
    SetupLookAt(mtx, rig->eye_x, rig->eye_y, rig->eye_z, rig->at_x, rig->at_y, rig->at_z);
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct CameraRig {
    s32 mode;
    f32 fovy;
    f32 aspect;
    f32 near_p;
    f32 far_p;
    f32 eye_x;
    f32 eye_y;
    f32 eye_z;
    f32 at_x;
    f32 at_y;
    f32 at_z;
} CameraRig;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "PreserveFloatGprAndStackParamsInCalleeSavedAcrossCalls",
          .function_name = "PreserveFloatGprAndStackParamsInCalleeSavedAcrossCalls",
          .original_c = R"(
extern f32 EvalBasis(f32 u, f32 v);

void PreserveFloatGprAndStackParamsInCalleeSavedAcrossCalls(
    f32* out, f32 a, f32 b, f32 c, f32 d, f32 e) {
    f32 r0 = EvalBasis(a, b);
    f32 r1 = EvalBasis(c, d);
    out[0] = r0 + a * e;
    out[1] = r1 + b * d;
    out[2] = c + e;
}
)",
      },
      RoundTripTestCase{
          .test_name = "MultiStepShiftAddSubConstantMultiplications",
          .function_name = "MultiStepShiftAddSubConstantMultiplications",
          .original_c = R"(
void MultiStepShiftAddSubConstantMultiplications(s32* out, s32 x, s32 y, s32 z) {
    out[0] = x * 15;
    out[1] = y * 25;
    out[2] = z * 27;
    out[3] = x * 100;
    out[4] = y * 108;
    out[5] = z * 184;
    out[6] = x * 255;
    out[7] = y * 1000;
}
)",
      },
      RoundTripTestCase{
          .test_name = "UnsignedConstantDivisionsAndModulos",
          .function_name = "UnsignedConstantDivisionsAndModulos",
          .original_c = R"(
void UnsignedConstantDivisionsAndModulos(u32* out, u32 a, u32 b) {
    out[0] = a / 255u;
    out[1] = b % 10u;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SignedConstantDivisionsAndModulos",
          .function_name = "SignedConstantDivisionsAndModulos",
          .original_c = R"(
void SignedConstantDivisionsAndModulos(s32* out, s32 a, s32 b) {
    out[0] = a / 100;
    out[1] = b % 6;
}
)",
      },
      RoundTripTestCase{
          .test_name = "UnsignedScaleDivideAndFloatAccumulate",
          .function_name = "UnsignedScaleDivideAndFloatAccumulate",
          .original_c = R"(
f32 UnsignedScaleDivideAndFloatAccumulate(u8* tbl, s32 idx, f32 base) {
    u32 d0 = (u32)(tbl[idx] * 100) / 255u;
    return base + (f32)d0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "UnalignedStructBlock8Copy",
          .function_name = "UnalignedStructBlock8Copy",
          .original_c = R"(
void UnalignedStructBlock8Copy(UnalignedBlock8* dst, UnalignedBlock8* src) {
    *dst = *src;
}
)",
      },
      RoundTripTestCase{
          .test_name = "UnalignedStructBlock10And20Copy",
          .function_name = "UnalignedStructBlock10And20Copy",
          .original_c = R"(
typedef struct { u8 b[10]; } CustomBlock10;
typedef struct { u8 b[20]; } CustomBlock20;
void UnalignedStructBlock10And20Copy(CustomBlock10* dst10, CustomBlock10* src10,
                                     CustomBlock20* dst20, CustomBlock20* src20) {
    *dst10 = *src10;
    *dst20 = *src20;
}
)",
      },
      RoundTripTestCase{
          .test_name = "UnalignedStructBlock16CopyLoop",
          .function_name = "UnalignedStructBlock16CopyLoop",
          .original_c = R"(
void UnalignedStructBlock16CopyLoop(UnalignedBlock16* dst, UnalignedBlock16* src, s32 count) {
    s32 i = 0;
    do {
        *dst = *src;
        src++;
        dst++;
        i++;
    } while (i < count);
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatStackArgsWithGlobalHalfwordStore",
          .function_name = "FloatStackArgsWithGlobalHalfwordStore",
          .original_c = R"(
extern u16 D_800E7A0E;
void sink10(s32 a0, s32 a1, s32 a2, s32 a3, f32 f4, f32 f5, f32 f6, f32 f7, s32 s8, s32 s9);
void FloatStackArgsWithGlobalHalfwordStore(s32 id, f32* p) {
    D_800E7A0E = (u16)id;
    sink10(id, 0, 1, 2, p[0], p[1], p[2], p[3], 10, 20);
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatStackArgsWithInterleavedGlobalStore",
          .function_name = "FloatStackArgsWithInterleavedGlobalStore",
          .original_c = R"(
extern u16 D_800E7A0E;
void sink8(s32 a0, s32 a1, s32 a2, s32 a3, f32 f4, f32 f5, f32 f6, f32 f7);
void sink10(s32 a0, s32 a1, s32 a2, s32 a3, f32 f4, f32 f5, f32 f6, f32 f7, s32 s8, s32 s9);
void FloatStackArgsWithInterleavedGlobalStore(s32 id, s32 p) {
    if (id > 0) {
        D_800E7A0E = (u16)id;
        sink10(id, 0, 1, 2, *(f32*)(p + 8), *(f32*)(p + 12), *(f32*)(p + 16), *(f32*)(p + 20), 10, 20);
    } else {
        sink8(id, 0, 1, 2, *(f32*)p, *(f32*)(p + 4), *(f32*)(p + 8), *(f32*)(p + 12));
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "ManyStackArgsFifteenParamCall",
          .function_name = "ManyStackArgsFifteenParamCall",
          .original_c = R"(
s32 sink15(s32 a0, s32 a1, s32 a2, s32 a3,
           f32 f4, f32 f5, f32 f6, f32 f7, f32 f8, f32 f9, f32 f10, f32 f11,
           s32 s12, s32 s13, s32 s14);
s32 ManyStackArgsFifteenParamCall(s32 a0, f32* p, s32 extra) {
    return sink15(a0, 1, 2, 3, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], extra, 10, 20);
}
)",
      },
      RoundTripTestCase{
          .test_name = "PassFirstParamAddressToCallee",
          .function_name = "PassFirstParamAddressToCallee",
          .original_c = R"(
s32 ext_take_ptr(s32* p);
s32 PassFirstParamAddressToCallee(s32 a, s32 b) {
    return ext_take_ptr(&a) + b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "PassSecondParamAddressAndReadModified",
          .function_name = "PassSecondParamAddressAndReadModified",
          .original_c = R"(
void ext_init_second(s32 a, s32* b_out);
s32 PassSecondParamAddressAndReadModified(s32 a, s32 b) {
    ext_init_second(a, &b);
    return b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "PassTwoParamAddressesToCallee",
          .function_name = "PassTwoParamAddressesToCallee",
          .original_c = R"(
s32 ext_swap_or_add(s32* a, s32* b);
s32 PassTwoParamAddressesToCallee(s32 a, s32 b) {
    ext_swap_or_add(&a, &b);
    return a + b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatStackArgsConditionalDispatch",
          .function_name = "FloatStackArgsConditionalDispatch",
          .original_c = R"(
void sink9a(s32 a0, s32 a1, s32 a2, s32 a3, f32 f4, f32 f5, f32 f6, f32 f7, s32 s8);
void sink9b(s32 a0, s32 a1, s32 a2, s32 a3, f32 f4, f32 f5, f32 f6, f32 f7, s32 s8);
void FloatStackArgsConditionalDispatch(s32 id, f32* p, s32 flag) {
    if (flag != 0) {
        sink9a(id, 1, 2, 3, p[0], p[1], p[2], p[3], flag);
    } else {
        sink9b(id, 4, 5, 6, p[4], p[5], p[6], p[7], 0);
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "NineCalleeSavedRegistersAcrossMultipleCalls",
          .function_name = "NineCalleeSavedRegistersAcrossMultipleCalls",
          .original_c = R"(
s32 step_fn(s32 x);
void sink_nine(s32 a, s32 b, s32 c, s32 d);

s32 NineCalleeSavedRegistersAcrossMultipleCalls(s32* p, s32 a, s32 b, s32 c) {
    s32 s0 = p[0];
    s32 s1 = p[1];
    s32 s2 = p[2];
    s32 s3 = p[3];
    s32 s4 = p[4];
    s32 s5 = p[5];
    s32 s6 = p[6];
    s32 s7 = p[7];
    s32 v0 = step_fn(s0 + a);
    s32 v1 = step_fn(s1 + v0);
    sink_nine(s2 + v1, s3 + b, s4 + c, s5 - a);
    return s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7 + p[8];
}
)",
      },
      RoundTripTestCase{
          .test_name = "LoopWithNineLiveCalleeSavedValuesAndCall",
          .function_name = "LoopWithNineLiveCalleeSavedValuesAndCall",
          .original_c = R"(
s32 eval_slot(s32 idx, s32 val, s32 scale);

s32 LoopWithNineLiveCalleeSavedValuesAndCall(s32* arr, s32 count, s32 k0, s32 k1) {
    s32 a = arr[0];
    s32 b = arr[1];
    s32 c = arr[2];
    s32 d = arr[3];
    s32 sum = 0;
    s32 i = k0;
    while (i < count) {
        sum += eval_slot(i + a, i + b, i + c);
        i++;
    }
    return sum + a + b + c + d + k0 + k1;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SignedDivisionBy184InLoopWithCalls",
          .function_name = "SignedDivisionBy184InLoopWithCalls",
          .original_c = R"(
void process_pair(s32 q, s32 r);

void SignedDivisionBy184InLoopWithCalls(s32* data, s32 n) {
    s32 i = 0;
    if (n > 0) {
        s32* p = data;
        do {
            s32 v = *p;
            p++;
            i++;
            process_pair(v / 184, (v + 92) / 184);
        } while (i < n);
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "SignedDivisionWithBranchAndCall",
          .function_name = "SignedDivisionWithBranchAndCall",
          .original_c = R"(
s32 use_quotient(s32 q);

s32 SignedDivisionWithBranchAndCall(s32 x, s32 y) {
    s32 q = y / 100;
    if (q > x) {
        return use_quotient(q);
    }
    return q + y;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SignedDivisionBy60And3600StoreChain",
          .function_name = "SignedDivisionBy60And3600StoreChain",
          .original_c = R"(
void SignedDivisionBy60And3600StoreChain(s32 ticks, s32* out) {
    s32 min = ticks / 3600;
    s32 sec;
    out[0] = min;
    sec = ticks / 60;
    out[1] = sec - min * 60;
    out[2] = ticks - sec * 60;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SignedDivisionAndModuloBy240WithCall",
          .function_name = "SignedDivisionAndModuloBy240WithCall",
          .original_c = R"(
s32 combine_time(s32 q, s32 r);

s32 SignedDivisionAndModuloBy240WithCall(s32 frames, s32 offset) {
    s32 total = frames + offset;
    s32 q = total / 240;
    s32 r = total % 240;
    return combine_time(q, r);
}
)",
      },
      RoundTripTestCase{
          .test_name = "LoopHoistedByteStoresOnMatch",
          .function_name = "LoopHoistedByteStoresOnMatch",
          .original_c = R"(
void LoopHoistedByteStoresOnMatch(s8* p, s32 n) {
    s32 i = 0;
    if (n > 0) {
        do {
            s8 c = *p;
            if (c == 58) {
                *p = 47;
            } else if (c == 92) {
                *p = 46;
            }
            p++;
            i++;
        } while (i < n);
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "LoopHoistedHalfwordConstantStore",
          .function_name = "LoopHoistedHalfwordConstantStore",
          .original_c = R"(
void LoopHoistedHalfwordConstantStore(s16* p, s32 count) {
    s32 i = 0;
    if (count > 0) {
        do {
            s16 v = *p;
            if (v == 100) {
                *p = 3;
            } else if (v == 200) {
                *p = 7;
            }
            p++;
            i++;
        } while (i < count);
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "LoopHoistedBitwiseMaskAndCompare",
          .function_name = "LoopHoistedBitwiseMaskAndCompare",
          .original_c = R"(
s32 LoopHoistedBitwiseMaskAndCompare(u16* arr, s32 n) {
    s32 hits = 0;
    s32 i = 0;
    if (n > 0) {
        do {
            u16 v = *arr;
            if ((v & 7) == 5) {
                *arr = v | 8;
                hits++;
            }
            arr++;
            i++;
        } while (i < n);
    }
    return hits;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ScratchFoldingBeforeGotoSharedExitLabel",
          .function_name = "ScratchFoldingBeforeGotoSharedExitLabel",
          .original_c = R"(
void notify_error(s32 code);
s32 compute_step(s32 x);

s32 ScratchFoldingBeforeGotoSharedExitLabel(s32* p, s32 a, s32 b) {
    if (a < 0) {
        goto bail;
    }
    if (b < 0) {
        p[0] = a;
        goto bail;
    }
    p[1] = (a + b) << 2;
    p[2] = compute_step(a - b);
    return p[2];
bail:
    notify_error(a);
    return -1;
}
)",
      },
      RoundTripTestCase{
          .test_name = "MultipleCallsAndStoresBeforeSharedReturnLabel",
          .function_name = "MultipleCallsAndStoresBeforeSharedReturnLabel",
          .original_c = R"(
s32 fetch_val(s32* dst, s32 mode);
void commit_val(s32* dst, s32 v);

s32 MultipleCallsAndStoresBeforeSharedReturnLabel(s32* dst, s32 mode) {
    if (mode <= 0) {
        goto done;
    }
    if (mode == 1) {
        s32 x = fetch_val(dst, 1);
        dst[0] = x + 10;
        goto done;
    }
    dst[1] = fetch_val(dst, mode);
    commit_val(dst, dst[1] * 3);
    return 1;
done:
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "LoopHoistedThreeWayStateTransition",
          .function_name = "LoopHoistedThreeWayStateTransition",
          .original_c = R"(
s32 LoopHoistedThreeWayStateTransition(u8* states, s32 n) {
    s32 changed = 0;
    s32 i = 0;
    if (n > 0) {
        do {
            u8 s = *states;
            if (s == 1) {
                *states = 2;
                changed++;
            } else if (s == 2) {
                *states = 3;
                changed++;
            } else if (s == 3) {
                *states = 0;
            }
            states++;
            i++;
        } while (i < n);
    }
    return changed;
}
)",
      },
      RoundTripTestCase{
          .test_name = "NonLeafEntryCallFollowedByGotoBailoutAndScratchCompute",
          .function_name = "NonLeafEntryCallFollowedByGotoBailoutAndScratchCompute",
          .original_c = R"(
s32 validate_pair(s32 a, s32 b);

s32 NonLeafEntryCallFollowedByGotoBailoutAndScratchCompute(s32* hdr, s32 scale) {
    s32 status = validate_pair(hdr[0], scale);
    if (status < 0) {
        goto fail;
    }
    if (status == 0) {
        goto fail;
    }
    hdr[1] = status + hdr[2];
    hdr[3] = hdr[1] ^ hdr[4];
    return hdr[3];
fail:
    hdr[0] = -1;
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "MultiBranchCallDispatchWithSharedGotoErrorAndScratch",
          .function_name = "MultiBranchCallDispatchWithSharedGotoErrorAndScratch",
          .original_c = R"(
s32 op_alpha(s32 a, s32 b);

s32 MultiBranchCallDispatchWithSharedGotoErrorAndScratch(s32* state, s32 kind) {
    s32 r = op_alpha(state[0], kind);
    if (r < 0) {
        goto err;
    }
    if (r == 0) {
        goto err;
    }
    state[1] = r - state[2];
    state[3] = state[1] + state[4];
    return state[3];
err:
    state[0] = -2;
    return -1;
}
)",
      },
      RoundTripTestCase{
          .test_name = "MultiCalleeSavedWithEntryCallAndSharedGotoCleanup",
          .function_name = "MultiCalleeSavedWithEntryCallAndSharedGotoCleanup",
          .original_c = R"(
s32 step_value(s32 x, s32 y, s32 z);

s32 MultiCalleeSavedWithEntryCallAndSharedGotoCleanup(s32* p, s32 id, s32 mode) {
    s32 r = step_value(p[0], id, mode);
    if (r < 0) {
        goto cleanup;
    }
    if (r == 0) {
        goto cleanup;
    }
    p[1] = r + p[2];
    p[3] = p[1] ^ p[4];
    return p[3];
cleanup:
    p[0] = -1;
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "LoopWithMultipleHelperCallsAndScratchAccumulation",
          .function_name = "LoopWithMultipleHelperCallsAndScratchAccumulation",
          .original_c = R"(
s32 eval_item(s32 x, s32 idx);

s32 LoopWithMultipleHelperCallsAndScratchAccumulation(s32* items, s32 count) {
    s32 total = 0;
    while (count > 0) {
        s32 a = items[0];
        s32 b = items[1];
        s32 r = eval_item(a + 2, b - 1);
        total += (r ^ count);
        items += 2;
        count--;
    }
    return total;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ModifiedFirstParamWithExtraScratchArgsForHelperCall",
          .function_name = "ModifiedFirstParamWithExtraScratchArgsForHelperCall",
          .original_c = R"(
s32 transform_pair(s32 x, s32 y, s32 z);

s32 ModifiedFirstParamWithExtraScratchArgsForHelperCall(s32* buf, s32 count) {
    s32 total = 0;
    while (count > 0) {
        s32 a = buf[0];
        s32 b = buf[1];
        total += transform_pair(a + 1, b + 2, count);
        buf += 2;
        count--;
    }
    return total;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ThreeStepHelperCallAccumulationIntoReturnScratch",
          .function_name = "ThreeStepHelperCallAccumulationIntoReturnScratch",
          .original_c = R"(
s32 compute_step(s32 a, s32 b);

s32 ThreeStepHelperCallAccumulationIntoReturnScratch(s32* p, s32 k) {
    s32 r = compute_step(p[0], k + 1);
    if (r < 0) {
        return -1;
    }
    p[1] = r + p[2];
    p[3] = p[1] ^ k;
    return p[3] + p[4];
}
)",
      },
      RoundTripTestCase{
          .test_name = "FourArgHelperCallInLoopWithDualScratchUpdates",
          .function_name = "FourArgHelperCallInLoopWithDualScratchUpdates",
          .original_c = R"(
s32 blend_quad(s32 a, s32 b, s32 c, s32 d);

s32 FourArgHelperCallInLoopWithDualScratchUpdates(s32* arr, s32 n) {
    s32 sum = 0;
    while (n > 0) {
        s32 x = arr[0] + 4;
        s32 y = arr[1] - 4;
        sum += blend_quad(x, y, arr[2], n);
        arr += 3;
        n--;
    }
    return sum;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ConditionalHelperCallWithPostCallArrayWriteback",
          .function_name = "ConditionalHelperCallWithPostCallArrayWriteback",
          .original_c = R"(
s32 filter_entry(s32 val, s32 tag);

s32 ConditionalHelperCallWithPostCallArrayWriteback(s32* slot, s32 tag) {
    s32 v = filter_entry(slot[0], tag);
    if (v <= 0) {
        slot[0] = 0;
        return 0;
    }
    slot[1] = v + slot[2];
    slot[3] = slot[1] - tag;
    return slot[3];
}
)",
      },
      RoundTripTestCase{
          .test_name = "DualHelperCallsWithIntermediateStructFieldUpdates",
          .function_name = "DualHelperCallsWithIntermediateStructFieldUpdates",
          .original_c = R"(
s32 stage_one(s32 a, s32 b);
s32 stage_two(s32 a, s32 b);

s32 DualHelperCallsWithIntermediateStructFieldUpdates(s32* ctx, s32 arg) {
    s32 a;
    s32 b;
    a = stage_one(ctx[0], arg + 1);
    ctx[1] = a;
    b = stage_two(a + ctx[2], arg);
    ctx[3] = b;
    return b + ctx[0];
}
)",
      },
      RoundTripTestCase{
          .test_name = "LoopWithEarlyExitHelperCallAndScratchWriteback",
          .function_name = "LoopWithEarlyExitHelperCallAndScratchWriteback",
          .original_c = R"(
s32 check_slot(s32 val, s32 idx);

s32 LoopWithEarlyExitHelperCallAndScratchWriteback(s32* table, s32 len) {
    while (len > 0) {
        s32 res = check_slot(table[0], len);
        if (res != 0) {
            table[0] = res + len;
            return res;
        }
        table++;
        len--;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SignedModuloByFiveInConditionalBranch",
          .function_name = "SignedModuloByFiveInConditionalBranch",
          .original_c = R"(
void SignedModuloByFiveInConditionalBranch(s32* p, s32* out) {
    s32 v = p[0];
    if (v > 0) {
        out[0] = v % 5;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "SignedDivisionByThreeInLoopArrayIndexing",
          .function_name = "SignedDivisionByThreeInLoopArrayIndexing",
          .original_c = R"(
s32 SignedDivisionByThreeInLoopArrayIndexing(s32* p, u16* table) {
    s32 idx = p[0];
    return table[idx / 3];
}
)",
      },
      RoundTripTestCase{
          .test_name = "CalleeSavedFramePointerRegisterPreservationAcrossCalls",
          .function_name = "CalleeSavedFramePointerRegisterPreservationAcrossCalls",
          .original_c = R"(
s32 step_work(s32 a, s32 b);

s32 CalleeSavedFramePointerRegisterPreservationAcrossCalls(s32* p, s32 n) {
    s32 a = step_work(p[0], n);
    s32 b = step_work(p[1], a);
    p[2] = a + b;
    return p[2] + n;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SingleParamCopiedToSavedAndReusedAcrossBranchCall",
          .function_name = "SingleParamCopiedToSavedAndReusedAcrossBranchCall",
          .original_c = R"(
void notify_value(s32 v);

s32 SingleParamCopiedToSavedAndReusedAcrossBranchCall(s32* ctx) {
    if (ctx[0] != 0) {
        notify_value(ctx[1] + 3);
    }
    return ctx[2];
}
)",
      },
      RoundTripTestCase{
          .test_name = "MultiCallReturnValueAccumulationWithBranchUpdates",
          .function_name = "MultiCallReturnValueAccumulationWithBranchUpdates",
          .original_c = R"(
s32 query_state(s32 id, s32 mode);

s32 MultiCallReturnValueAccumulationWithBranchUpdates(s32* s, s32 id) {
    s32 a = query_state(id, s[0]);
    s[2] = a;
    if (a > 0) {
        s32 b = query_state(id + 1, s[1]);
        s[2] = a - b;
    }
    return s[2] + id;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatBitcastExponentExtractBranch",
          .function_name = "FloatBitcastExponentExtractBranch",
          .original_c = R"(
f32 FloatBitcastExponentExtractBranch(f32 x, f32 fallback) {
    s32 bits = *(s32*)&x;
    if (((bits >> 22) & 511) < 310) {
        return x * 0.5f;
    }
    return fallback;
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoublePolynomialHornerEvaluationWithParitySign",
          .function_name = "DoublePolynomialHornerEvaluationWithParitySign",
          .original_c = R"(
f32 DoublePolynomialHornerEvaluationWithParitySign(f64 x, f64 c1, f64 c2, s32 n) {
    f64 x2 = x * x;
    f64 poly = x + x * x2 * (c1 + x2 * c2);
    if ((n & 1) == 0) {
        return (f32)poly;
    }
    return -(f32)poly;
}
)",
      },
      RoundTripTestCase{
          .test_name = "TwoParamSaveBeforeZeroArgInitCall",
          .function_name = "TwoParamSaveBeforeZeroArgInitCall",
          .original_c = R"(
void init_subsystems(void);
s32 run_step(s32* buf, s32 mode);

s32 TwoParamSaveBeforeZeroArgInitCall(s32* buf, s32 mode) {
    init_subsystems();
    if (buf[0] != 0) {
        return run_step(buf, mode);
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "UnsignedShiftBitwiseOrBeforeSignedFloatCast",
          .function_name = "UnsignedShiftBitwiseOrBeforeSignedFloatCast",
          .original_c = R"(
f32 UnsignedShiftBitwiseOrBeforeSignedFloatCast(s32 a, s32 mask, u32 b) {
    s32 combined = (a & mask) | (b >> 16);
    return (f32)combined;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SwitchInsideIfBranchWithPostSwitchProcessing",
          .function_name = "SwitchInsideIfBranchWithPostSwitchProcessing",
          .original_c = R"(
s32 handle_a(void);
s32 handle_b(void);
s32 handle_c(void);
s32 handle_d(void);
s32 handle_e(void);
s32 handle_f(void);
void commit_id(s32 id);

s32 SwitchInsideIfBranchWithPostSwitchProcessing(s32 flags, s32 cmd) {
    s32 id = 65535;
    if ((flags & 1) == 0) {
        switch (cmd & 65535) {
        case 0:
            id = handle_a();
            break;
        case 1:
            id = handle_b();
            break;
        case 2:
            id = handle_c();
            break;
        case 3:
            id = handle_d();
            break;
        case 4:
            id = handle_e();
            break;
        case 5:
            id = handle_f();
            break;
        default:
            break;
        }
        if ((id & 65535) != 65535) {
            commit_id(id & 65535);
        }
    }
    return id & 65535;
}
)",
      },
      RoundTripTestCase{
          .test_name = "MultiValueSparseEqualityDispatchToSingleAction",
          .function_name = "MultiValueSparseEqualityDispatchToSingleAction",
          .original_c = R"(
void trigger_event(s32 code);

void MultiValueSparseEqualityDispatchToSingleAction(s32 id) {
    if (id == 428 || id == 523 || id == 950 || id == 1050 || id == 1200 || id == 1250) {
        trigger_event(75);
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "ShortCircuitAndWithStructFieldLoadsAndUpdate",
          .function_name = "ShortCircuitAndWithStructFieldLoadsAndUpdate",
          .original_c = R"(
typedef struct {
    s32 active;
    s32 state;
    s32 timer;
    s32 count;
} ActorSlot;

void tick_actor(ActorSlot* slot);

void ShortCircuitAndWithStructFieldLoadsAndUpdate(ActorSlot* slot) {
    if (slot->active != 0 && slot->state == 2 && slot->timer > 0) {
        slot->timer -= 1;
        tick_actor(slot);
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "ShortCircuitOrWithStructFieldLoadsAndCall",
          .function_name = "ShortCircuitOrWithStructFieldLoadsAndCall",
          .original_c = R"(
typedef struct {
    s32 flags;
    s32 health;
    s32 timer;
} EntityState;

void reset_entity(EntityState* e);

void ShortCircuitOrWithStructFieldLoadsAndCall(EntityState* e) {
    if (e->flags == 0 || e->health <= 0 || e->timer < 0) {
        reset_entity(e);
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "TwoCaseHighValueSwitchWithSharedTailAndDefaultExit",
          .function_name = "TwoCaseHighValueSwitchWithSharedTailAndDefaultExit",
          .original_c = R"(
void handle_mode_a(s32* p);
void handle_mode_b(s32* p);
void finalize_mode(s32* p);

void TwoCaseHighValueSwitchWithSharedTailAndDefaultExit(s32* p, s32 cmd) {
    if (cmd == 4097) {
        handle_mode_a(p);
        finalize_mode(p);
    } else if (cmd == 4098) {
        handle_mode_b(p);
        finalize_mode(p);
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "CalleeSavedSymbolAddressesAcrossMultipleCalls",
          .function_name = "CalleeSavedSymbolAddressesAcrossMultipleCalls",
          .original_c = R"(
extern s32 D_00DBA100;
extern s32 D_00DD38F0;
extern s32 D_00DD3910;

void submit_dma_chunk(s32 id, s32* a, s32* b, s32* c);

void CalleeSavedSymbolAddressesAcrossMultipleCalls(void) {
    submit_dma_chunk(1, &D_00DBA100, &D_00DD38F0, &D_00DD3910);
    submit_dma_chunk(2, &D_00DBA100, &D_00DD38F0, &D_00DD3910);
    submit_dma_chunk(3, &D_00DBA100, &D_00DD38F0, &D_00DD3910);
}
)",
      },
      RoundTripTestCase{
          .test_name = "TwoCaseHighValueSwitchWithSharedTailAndReturn",
          .function_name = "TwoCaseHighValueSwitchWithSharedTailAndReturn",
          .original_c = R"(
void handle_mode_a(s32* p);
void handle_mode_b(s32* p);
void finalize_mode(s32* p);

s32 TwoCaseHighValueSwitchWithSharedTailAndReturn(s32* p, s32 cmd) {
    if (cmd == 1025) {
        handle_mode_a(p);
        finalize_mode(p);
        return 1;
    } else if (cmd == 1026) {
        handle_mode_b(p);
        finalize_mode(p);
        return 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "MaskedByteCallReturnStoredAndPassedAcrossCalls",
          .function_name = "MaskedByteCallReturnStoredAndPassedAcrossCalls",
          .original_c = R"(
u8 fetch_byte_id(s32 slot);
void apply_byte_offset(s32 id, s32* table, s32 len);

void MaskedByteCallReturnStoredAndPassedAcrossCalls(s32* table, s32 slot) {
    s32 a;
    s32 b;
    a = fetch_byte_id(slot) & 255;
    table[0] = a;
    apply_byte_offset(a * 4, table, 6);
    b = fetch_byte_id(slot + 1) & 255;
    table[1] = b;
    apply_byte_offset(b * 4, table, 6);
}
)",
      },
      RoundTripTestCase{
          .test_name = "MaskedHalfwordCallReturnStoredAndPassedAcrossCalls",
          .function_name = "MaskedHalfwordCallReturnStoredAndPassedAcrossCalls",
          .original_c = R"(
u16 fetch_half_id(s32 slot);
void apply_half_offset(s32 id, s32* table, s32 len);

void MaskedHalfwordCallReturnStoredAndPassedAcrossCalls(s32* table, s32 slot) {
    s32 a;
    s32 b;
    a = fetch_half_id(slot) & 65535;
    table[0] = a;
    apply_half_offset(a * 8, table, 12);
    b = fetch_half_id(slot + 2) & 65535;
    table[1] = b;
    apply_half_offset(b * 8, table, 12);
}
)",
      },
      RoundTripTestCase{
          .test_name = "MaskedByteCallReturnStoredAndPassedAcrossThreeCalls",
          .function_name = "MaskedByteCallReturnStoredAndPassedAcrossThreeCalls",
          .original_c = R"(
u8 fetch_byte_id(s32 slot);
void apply_byte_offset(s32 id, s32* table, s32 len);

void MaskedByteCallReturnStoredAndPassedAcrossThreeCalls(s32* table, s32 slot) {
    s32 a;
    s32 b;
    s32 c;
    a = fetch_byte_id(slot) & 255;
    table[0] = a;
    apply_byte_offset(a * 4, table, 6);
    b = fetch_byte_id(slot + 1) & 255;
    table[1] = b;
    apply_byte_offset(b * 4, table, 6);
    c = fetch_byte_id(slot + 2) & 255;
    table[2] = c;
    apply_byte_offset(c * 4, table, 6);
}
)",
      },
      RoundTripTestCase{
          .test_name = "MaskedHalfwordCallReturnUsedInIndexedAddressCalculation",
          .function_name = "MaskedHalfwordCallReturnUsedInIndexedAddressCalculation",
          .original_c = R"(
u16 get_npc_half_slot(void);
s32 copy_npc_record(s32 dst_id, u8* src, s32 max_len);

s32 MaskedHalfwordCallReturnUsedInIndexedAddressCalculation(u8* base, s32 flag) {
    s32 idx;
    if (flag != 0) {
        idx = get_npc_half_slot() & 65535;
        return copy_npc_record(14, base + (idx * 32), 12);
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "MaskedCallReturnUsedInIndexedAddressCalculation",
          .function_name = "MaskedCallReturnUsedInIndexedAddressCalculation",
          .original_c = R"(
u8 get_npc_slot(void);
s32 copy_npc_name(s32 dst_id, u8* src, s32 max_len);

s32 MaskedCallReturnUsedInIndexedAddressCalculation(u8* base, s32 flag) {
    s32 idx;
    if (flag != 0) {
        idx = get_npc_slot() & 255;
        return copy_npc_name(14, base + (idx * 16), 6);
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "RomSegmentSymbolAddressesPassedToCall",
          .function_name = "RomSegmentSymbolAddressesPassedToCall",
          .original_c = R"(
extern u8 rom_asset_start[];
extern u8 rom_asset_end[];
void dma_read_rom(s32 slot, u8* rom_start, u8* rom_end, s32 mode);

void RomSegmentSymbolAddressesPassedToCall(s32 slot, s32 mode) {
    dma_read_rom(slot, rom_asset_start, rom_asset_end, mode);
}
)",
      },
      RoundTripTestCase{
          .test_name = "RomSegmentSymbolAddressesStoredToOutgoingStackArgs",
          .function_name = "RomSegmentSymbolAddressesStoredToOutgoingStackArgs",
          .original_c = R"(
extern u8 rom_bank_a[];
extern u8 rom_bank_b[];
extern u8 rom_bank_c[];
void load_rom_banks(s32 slot, u8* a, s32 count, u8* b, u8* c, s32 flags);

void RomSegmentSymbolAddressesStoredToOutgoingStackArgs(s32 slot, s32 count, s32 flags) {
    load_rom_banks(slot, rom_bank_a, count, rom_bank_b, rom_bank_c, flags);
}
)",
      },
      RoundTripTestCase{
          .test_name = "RomSegmentSymbolAddressPassedAcrossBranches",
          .function_name = "RomSegmentSymbolAddressPassedAcrossBranches",
          .original_c = R"(
extern u8 rom_sprite_table[];
extern u8 rom_palette_table[];
void setup_sprite_bank(s32 id, u8* table, u8* palette);
void clear_sprite_bank(u8* table);

void RomSegmentSymbolAddressPassedAcrossBranches(s32 id, s32 flag) {
    u8* tbl = rom_sprite_table;
    if (flag != 0) {
        clear_sprite_bank(tbl);
    }
    setup_sprite_bank(id, tbl, rom_palette_table);
}
)",
      },
      RoundTripTestCase{
          .test_name = "MultiCallHotTargetDispatcherWithBranches",
          .function_name = "MultiCallHotTargetDispatcherWithBranches",
          .original_c = R"(
s32 actor_check_active(s32 slot);
void actor_set_position(s32 slot, s32 x, s32 y, s32 z);
void actor_clear_slot(s32 slot);

s32 MultiCallHotTargetDispatcherWithBranches(s32 slot, s32 x, s32 y, s32 z) {
    if (actor_check_active(slot) != 0) {
        actor_set_position(slot, x, y, z);
        return 1;
    }
    actor_clear_slot(slot);
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "NineCalleeSavedRegistersAcrossCallsUsesFpS8",
          .function_name = "NineCalleeSavedRegistersAcrossCallsUsesFpS8",
          .original_c = R"(
s32 step_channel(s32 x);

s32 NineCalleeSavedRegistersAcrossCallsUsesFpS8(s32* p) {
    s32 a = p[0];
    s32 b = p[1];
    s32 c = p[2];
    s32 d = p[3];
    s32 e = p[4];
    s32 f = p[5];
    s32 g = p[6];
    s32 h = p[7];
    s32 r = step_channel(a);
    r += step_channel(b + a);
    r += step_channel(c + b);
    r += step_channel(d + c);
    r += step_channel(e + d);
    r += step_channel(f + e);
    r += step_channel(g + f);
    r += step_channel(h + g);
    return r + a + b + c + d + e + f + g + h;
}
)",
      },
      RoundTripTestCase{
          .test_name = "VoidFunctionWithIgnoredNonVoidCallOnOneBranchAndStoreTail",
          .function_name = "VoidFunctionWithIgnoredNonVoidCallOnOneBranchAndStoreTail",
          .original_c = R"(
extern u8 g_mode_state;
s32 set_loop_callback(s32 mode);
void play_mode_sfx(s32 sfx);

void VoidFunctionWithIgnoredNonVoidCallOnOneBranchAndStoreTail(s32 action) {
    if (g_mode_state != 0) {
        switch (action) {
            case 1:
                play_mode_sfx(10);
                set_loop_callback(4);
                break;
            case 2:
                g_mode_state = 2;
                play_mode_sfx(20);
                break;
        }
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "NonLeafTwoBranchReturnValuesInV0WithCalls",
          .function_name = "NonLeafTwoBranchReturnValuesInV0WithCalls",
          .original_c = R"(
void notify_slot(s32 slot, s32 val);

s32 NonLeafTwoBranchReturnValuesInV0WithCalls(s32* p, s32 mode) {
    s32 a = p[0];
    s32 b = p[1];
    s32 res;
    notify_slot(a, b);
    if (mode > 0) {
        res = p[2] + a;
        p[4] = res;
    } else {
        res = p[3] - b;
        p[5] = res;
    }
    return res + 1;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ModifiedParamWithLocalArgScratchUsedInSingleArgCall",
          .function_name = "ModifiedParamWithLocalArgScratchUsedInSingleArgCall",
          .original_c = R"(
s32 eval_item_key(s32 key);

s32 ModifiedParamWithLocalArgScratchUsedInSingleArgCall(s32* p) {
    s32 a = p[0];
    s32 b = p[1];
    s32 c = p[2];
    s32 v;
    if (a > b) {
        v = a + c;
        p[3] = v;
        p[4] = v ^ 1;
        return eval_item_key(b + c) + 1;
    }
    v = b - c;
    p[3] = v;
    p[4] = v ^ 1;
    return eval_item_key(a - c) + 1;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GprFloatParameterSavedInCalleeSavedFprWithLocalFloatArrayAndTwoArgCalls",
          .function_name = "GprFloatParameterSavedInCalleeSavedFprWithLocalFloatArrayAndTwoArgCalls",
          .original_c = R"(
void init_vec4(f32* v, s32 tag);

void GprFloatParameterSavedInCalleeSavedFprWithLocalFloatArrayAndTwoArgCalls(
    f32* out, f32 scale, f32 offset) {
    f32 buf_a[4];
    f32 buf_b[4];
    init_vec4(buf_a, 1);
    buf_a[0] = scale;
    buf_a[1] = offset;
    buf_a[2] = scale + offset;
    buf_a[3] = scale - offset;
    init_vec4(buf_b, 2);
    out[0] = buf_a[0] + buf_b[0] + scale;
    out[1] = buf_a[1] + buf_b[1] + offset;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SubwordStackBufferAccessRightBelowSavedRegisters",
          .function_name = "SubwordStackBufferAccessRightBelowSavedRegisters",
          .original_c = R"(
s32 consume_bytes(u8* buf, s32 a, s32 b, s32 c, s32 d, s32 e);

s32 SubwordStackBufferAccessRightBelowSavedRegisters(s32 x, s32 y) {
    u8 buf[40];
    buf[0] = (u8)x;
    buf[39] = (u8)y;
    return consume_bytes(buf, x, y, x + 1, y + 1, x + y) + x;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SwitchJumpTableWithNonMonotonicCaseOrder",
          .function_name = "SwitchJumpTableWithNonMonotonicCaseOrder",
          .original_c = R"(
void handle_step(s32 code, s32 val);

s32 SwitchJumpTableWithNonMonotonicCaseOrder(s32 cmd, s32 x) {
    s32 res = 0;
    switch (cmd) {
        case 5:
            handle_step(50, x + 5);
            res = x + 100;
            break;
        case 0:
            handle_step(10, x);
            res = x + 10;
            break;
        case 3:
            handle_step(30, x * 2);
            res = x + 30;
            break;
        case 1:
            handle_step(20, x - 1);
            res = x - 50;
            break;
        case 4:
            handle_step(40, x + 4);
            res = x + 40;
            break;
        case 2:
            handle_step(25, x ^ 3);
            res = x + 20;
            break;
        default:
            res = -1;
            break;
    }
    return res;
}
)",
      },
      RoundTripTestCase{
          .test_name = "EntryBlockDecisionTreeSwitchWithCalleeSavedRegisters",
          .function_name = "EntryBlockDecisionTreeSwitchWithCalleeSavedRegisters",
          .original_c = R"(
s32 step_action(s32 a, s32 b);

s32 EntryBlockDecisionTreeSwitchWithCalleeSavedRegisters(s32 x, s32 y, s32 mode) {
    s32 res = 0;
    switch (mode) {
        case 1:
            res = step_action(x + 1, y) + x;
            break;
        case 2:
            res = step_action(x + 2, y) + y;
            break;
        case 3:
            res = step_action(x + 3, y) - x;
            break;
        case 4:
            res = step_action(x + 4, y) - y;
            break;
    }
    return res;
}
)",
      },
      RoundTripTestCase{
          .test_name = "LeafWithModifiedParamAndMultipleCallerSavedScratch",
          .function_name = "LeafWithModifiedParamAndMultipleCallerSavedScratch",
          .original_c = R"(
s32 LeafWithModifiedParamAndMultipleCallerSavedScratch(s32* p, s32 n) {
    s32 sum = 0;
    while (n > 0) {
        s32 a = p[0];
        s32 b = p[1];
        if (a > b) {
            sum += (a - b) * 3;
        } else {
            sum += (b - a) * 2;
        }
        p += 2;
        n--;
    }
    return sum;
}
)",
      },
      RoundTripTestCase{
          .test_name = "DuplicateRomSegmentSymbolsAcrossMultipleCallsAvoidCse",
          .function_name = "DuplicateRomSegmentSymbolsAcrossMultipleCallsAvoidCse",
          .original_c = R"(
extern s32 D_00DBA100;
extern s32 D_00DBA100__dup2;

void submit_rom_chunk(s32 id, s32* rom_addr);

void DuplicateRomSegmentSymbolsAcrossMultipleCallsAvoidCse(void) {
    submit_rom_chunk(1, &D_00DBA100);
    submit_rom_chunk(2, &D_00DBA100__dup2);
}
)",
      },
      RoundTripTestCase{
          .test_name = "StructFieldAddAndConditionalNotifyCall",
          .function_name = "StructFieldAddAndConditionalNotifyCall",
          .original_c = R"(
typedef struct {
    s32 id;
    s32 count;
    u16 flags;
} NodeState;

void notify_node(s32 id, s32 val);

void StructFieldAddAndConditionalNotifyCall(NodeState* node, s32 delta) {
    node->count = node->count + delta;
    if (node->flags != 0) {
        notify_node(node->id, node->count);
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "WhileLoopZeroFillAndStructUnsignedByteStores",
          .function_name = "WhileLoopZeroFillAndStructUnsignedByteStores",
          .original_c = R"(
typedef struct {
    s32 count;
    u8 status;
    u8 limit;
    u16 mask;
} ChannelState;

void WhileLoopZeroFillAndStructUnsignedByteStores(ChannelState* ch, u8* buf) {
    s32 i = 0;
    while (i < ch->count) {
        *buf++ = 0;
        i = i + 1;
    }
    ch->mask = 65535;
    ch->status = 255;
    ch->limit = 127;
}
)",
      },
      RoundTripTestCase{
          .test_name = "NonLeafFloatScratchStoreBeforeHelperCall",
          .function_name = "NonLeafFloatScratchStoreBeforeHelperCall",
          .original_c = R"(
typedef struct {
    f32 x;
    f32 y;
    f32 sum;
    s32 tag;
} VecNode;

void notify_vec_updated(VecNode* node);

void NonLeafFloatScratchStoreBeforeHelperCall(VecNode* node, f32 scale) {
    node->sum = (node->x + node->y) * scale;
    notify_vec_updated(node);
}
)",
      },
      RoundTripTestCase{
          .test_name = "MultiParamSavedToCalleeRegistersAndReusedAcrossCalls",
          .function_name = "MultiParamSavedToCalleeRegistersAndReusedAcrossCalls",
          .original_c = R"(
typedef struct {
    u8* data;
    s32 len;
    s32 pos;
} StreamState;

void clear_buffer(u8* dst, s32 len);
s32 process_byte(u8* dst, s32 val);

s32 MultiParamSavedToCalleeRegistersAndReusedAcrossCalls(StreamState* st, u8* out) {
    s32 pos;
    s32 ch;
    clear_buffer(out, 300);
    pos = st->pos;
    if (pos < st->len) {
        st->pos = pos + 1;
        ch = st->data[pos];
    } else {
        ch = -1;
    }
    if (ch != -1) {
        return process_byte(out, ch);
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "HalfwordBitmaskClearAndStoreAfterHelperCall",
          .function_name = "HalfwordBitmaskClearAndStoreAfterHelperCall",
          .original_c = R"(
typedef struct {
    u16 flags;
    u16 state;
    s32 pad[12];
} ActorSlot;

extern ActorSlot g_actors[16];
void reset_actor_slot(s32 idx);

void HalfwordBitmaskClearAndStoreAfterHelperCall(s32 idx) {
    reset_actor_slot(idx);
    g_actors[idx].flags &= 0xFFEF;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ShortCircuitFloatAndStoreGlobal",
          .function_name = "ShortCircuitFloatAndStoreGlobal",
          .original_c = R"(
extern s32 g_ready_flag;

void ShortCircuitFloatAndStoreGlobal(f32 x, f32 y, f32 z) {
    if (x > 0.0f && y > 0.0f && z > 0.0f) {
        g_ready_flag = 0;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "ShortCircuitFloatOrStoreGlobal",
          .function_name = "ShortCircuitFloatOrStoreGlobal",
          .original_c = R"(
extern s32 g_error_flag;

void ShortCircuitFloatOrStoreGlobal(f32 x, f32 y, f32 z) {
    if (x < 0.0f || y < 0.0f || z < 0.0f) {
        g_error_flag = 0;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoublePrecisionCompareAndTruncateToInt",
          .function_name = "DoublePrecisionCompareAndTruncateToInt",
          .original_c = R"(
extern s32 g_clamped_int;

void DoublePrecisionCompareAndTruncateToInt(f64 a, f64 b) {
    if (a < b) {
        g_clamped_int = (s32)a;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoublePrecisionInA2A3AndStackParameters",
          .function_name = "DoublePrecisionInA2A3AndStackParameters",
          .original_c = R"(
f64 DoublePrecisionInA2A3AndStackParameters(s32 mode, f64 a, f64 b) {
    if (mode > 0) {
        return a + b;
    }
    return a - b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "CallerPassesDoubleInA2A3AndStackToHelper",
          .function_name = "CallerPassesDoubleInA2A3AndStackToHelper",
          .original_c = R"(
void combine_doubles(s32 mode, f64 a, f64 b);

void CallerPassesDoubleInA2A3AndStackToHelper(s32 mode, f64* values) {
    combine_doubles(mode, values[0], values[1]);
}
)",
      },
      RoundTripTestCase{
          .test_name = "ExtractFloatWordsFromDoubleOnStack",
          .function_name = "ExtractFloatWordsFromDoubleOnStack",
          .original_c = R"(
f32 ExtractFloatWordsFromDoubleOnStack(f64 x) {
    f64 local_d = x * 2.0;
    return *(f32*)&local_d + *(f32*)((u8*)&local_d + 4);
}
)",
      },
      RoundTripTestCase{
          .test_name = "StoreUintAsFloatAndDouble",
          .function_name = "StoreUintAsFloatAndDouble",
          .original_c = R"(
void StoreUintAsFloatAndDouble(u32 x, f32* out_f, f64* out_d) {
    *out_f = (f32)x;
    *out_d = (f64)x;
}
)",
      },
      RoundTripTestCase{
          .test_name = "TwoUintsToFloatAndDoubleRatio",
          .function_name = "TwoUintsToFloatAndDoubleRatio",
          .original_c = R"(
f64 TwoUintsToFloatAndDoubleRatio(u32 a, u32 b) {
    return (f64)a / (f64)(f32)b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "AddTwoUnsignedToDouble",
          .function_name = "AddTwoUnsignedToDouble",
          .original_c = R"(
f64 AddTwoUnsignedToDouble(u32 a, u32 b) {
    return (f64)a + (f64)b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ConvertTwoUnsignedToFloatAndStore",
          .function_name = "ConvertTwoUnsignedToFloatAndStore",
          .original_c = R"(
void ConvertTwoUnsignedToFloatAndStore(u32 a, u32 b, f32* out) {
    out[0] = (f32)a * 0.5f;
    out[1] = (f32)b * 0.25f;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ForLoopInclusiveUpperBoundStrideTwo",
          .function_name = "ForLoopInclusiveUpperBoundStrideTwo",
          .original_c = R"(
s32 ForLoopInclusiveUpperBoundStrideTwo(s32 limit) {
    s32 sum = 0;
    s32 i;
    for (i = 1; i <= limit; i += 2) {
        sum += (i ^ 3);
    }
    return sum;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ForLoopCountdownGreaterEqualOneStrideThree",
          .function_name = "ForLoopCountdownGreaterEqualOneStrideThree",
          .original_c = R"(
s32 ForLoopCountdownGreaterEqualOneStrideThree(s32 start) {
    s32 acc = 0;
    s32 i;
    for (i = start; i >= 1; i -= 3) {
        acc += (i * 2);
    }
    return acc;
}
)",
      },
      RoundTripTestCase{
          .test_name = "LeafWithMultipleScratchAndCalleeSavedRegisters",
          .function_name = "LeafWithMultipleScratchAndCalleeSavedRegisters",
          .original_c = R"(
s32 LeafWithMultipleScratchAndCalleeSavedRegisters(s32* p) {
    s32 x0 = p[0];
    s32 x1 = p[1];
    s32 x2 = p[2];
    s32 x3 = p[3];
    if (x0 > x1) {
        p[0] = x2 + x3;
        return x0 - x1;
    }
    p[1] = x0 ^ x2;
    return x1 + x3;
}
)",
      },
      RoundTripTestCase{
          .test_name = "LinkedListCursorInSecondParamWithFirstParamPreservedAcrossCall",
          .function_name = "LinkedListCursorInSecondParamWithFirstParamPreservedAcrossCall",
          .original_c = R"(
typedef struct ListNode {
    struct ListNode* next;
    s32 payload;
} ListNode;

void visit_payload(s32 ctx, s32 payload);

void LinkedListCursorInSecondParamWithFirstParamPreservedAcrossCall(s32 ctx, ListNode* cursor) {
    while (cursor != (ListNode*)0) {
        visit_payload(ctx, cursor->payload);
        cursor = cursor->next;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "SixCaseSparseDecisionTreeSwitch",
          .function_name = "SixCaseSparseDecisionTreeSwitch",
          .original_c = R"(
s32 step_op(s32 a, s32 b);

s32 SixCaseSparseDecisionTreeSwitch(s32 x, s32 y, s32 mode) {
    s32 res = 0;
    switch (mode) {
        case 10:
            res = step_op(x + 1, y) + x;
            break;
        case 20:
            res = step_op(x + 2, y) + y;
            break;
        case 30:
            res = step_op(x + 3, y) - x;
            break;
        case 40:
            res = step_op(x + 4, y) - y;
            break;
        case 50:
            res = step_op(x + 5, y) ^ x;
            break;
        case 60:
            res = step_op(x + 6, y) ^ y;
            break;
    }
    return res;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SecondIntParamSavedAndPassedWithThirdFloatGprParam",
          .function_name = "SecondIntParamSavedAndPassedWithThirdFloatGprParam",
          .original_c = R"(
s32 helper_pair(s32 a, s32 b);

f32 SecondIntParamSavedAndPassedWithThirdFloatGprParam(s32 a, s32 b, f32 c) {
    s32 r = helper_pair(a + 1, b);
    return (f32)(r + b) + c;
}
)",
      },
      RoundTripTestCase{
          .test_name = "CallResultComparedWithSltiBeforeConditionalCallWithSavedArg",
          .function_name = "CallResultComparedWithSltiBeforeConditionalCallWithSavedArg",
          .original_c = R"(
s32 poll_level(s32 ch);
void apply_level(s32 ch, s32 level);

void CallResultComparedWithSltiBeforeConditionalCallWithSavedArg(s32 ch) {
    s32 lvl = poll_level(ch);
    if (lvl < 5) {
        apply_level(ch, lvl);
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "ThreeCaseSwitchLoadedSelectorWithCrossJumpedCall",
          .function_name = "ThreeCaseSwitchLoadedSelectorWithCrossJumpedCall",
          .original_c = R"(
void dispatch_pair(s32 a, s32 b);

void ThreeCaseSwitchLoadedSelectorWithCrossJumpedCall(const s32* state_ptr) {
    switch (*state_ptr) {
        case 0:
            dispatch_pair(80, 104);
            break;
        case 1:
            dispatch_pair(88, 112);
            break;
        case 2:
            dispatch_pair(96, 120);
            break;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoWhileLoopWithUnsigned16BitIndexArrayFill",
          .function_name = "DoWhileLoopWithUnsigned16BitIndexArrayFill",
          .original_c = R"(
void DoWhileLoopWithUnsigned16BitIndexArrayFill(s32* words, s32 fill_val) {
    u16 i = 0;
    do {
        words[i] = fill_val;
        i++;
    } while (i < 4);
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoWhileLoopWithConditionalNarrowCounterIncrement",
          .function_name = "DoWhileLoopWithConditionalNarrowCounterIncrement",
          .original_c = R"(
s32 DoWhileLoopWithConditionalNarrowCounterIncrement(const u8* table, s32 target) {
    u8 count = 0;
    u8 i = 0;
    u8 key = (u8)target;
    do {
        const u8* row = table + (i * 48);
        if ((*(const u16*)(row + 16) & 1) != 0) {
            if (row[3] == key) {
                count++;
            }
        }
        i++;
    } while (i < 8);
    return count;
}
)",
      },
      RoundTripTestCase{
          .test_name = "TwoCaseSwitchWithPrologueDelaySlotAndStolenCaseConstant",
          .function_name = "TwoCaseSwitchWithPrologueDelaySlotAndStolenCaseConstant",
          .original_c = R"(
void setup_tex_mode(s32 a, s32 b);

void TwoCaseSwitchWithPrologueDelaySlotAndStolenCaseConstant(s32* state, s32 val) {
    switch (state[0]) {
        case 0:
            state[1] = 0;
            setup_tex_mode(val, 10);
            break;
        case 1:
            state[1] = 2;
            setup_tex_mode(val, 20);
            break;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "NestedIfRangeChecksOnSameVariableWithoutFoldRangeTestMerge",
          .function_name = "NestedIfRangeChecksOnSameVariableWithoutFoldRangeTestMerge",
          .original_c = R"(
void apply_slot_action(s32 idx);

void NestedIfRangeChecksOnSameVariableWithoutFoldRangeTestMerge(s32 idx) {
    if (idx < 2) {
        if (idx >= 0) {
            apply_slot_action(idx);
        }
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoWhileLoopWithPostDecrementNarrowCounterAndCall",
          .function_name = "DoWhileLoopWithPostDecrementNarrowCounterAndCall",
          .original_c = R"(
s32 update_layer_entry(s32 slot, s32 mode);

s32 DoWhileLoopWithPostDecrementNarrowCounterAndCall(u8* row, s32 mode) {
    s32 ret = 0;
    if ((*(u16*)(row + 12) & 1) != 0) {
        u8 count = row[10];
        s32 prev;
        do {
            update_layer_entry((u16)(*(u16*)(row + 8) + (u16)count), (u8)mode);
            prev = count;
            count--;
        } while (prev != 0);
        ret = 1;
    }
    return ret;
}
)",
      },
      RoundTripTestCase{
          .test_name = "UnpinsS0CopyFromUnmodifiedParameterBeforeCallAndPostCallStore",
          .function_name = "UnpinsS0CopyFromUnmodifiedParameterBeforeCallAndPostCallStore",
          .original_c = R"(
s32 step_interp(s16* state);

void UnpinsS0CopyFromUnmodifiedParameterBeforeCallAndPostCallStore(s16* state) {
    s32 old_val = state[0];
    if (step_interp(state) != 0) {
        if (old_val == state[0]) {
            state[2] = 0;
        }
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "LeafWithUnusedLocalStackBuffer",
          .function_name = "LeafWithUnusedLocalStackBuffer",
          .original_c = R"(
void LeafWithUnusedLocalStackBuffer(s32* out, s32 a, s32 b) {
    u8 unused[16];
    out[0] = a + b;
    out[1] = a - b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoWhileLoopWithFourNarrowFloatToUintByteCallArgs",
          .function_name = "DoWhileLoopWithFourNarrowFloatToUintByteCallArgs",
          .original_c = R"(
void apply_rgba_slot(u8 r, u8 g, u8 b, u8 a);

void DoWhileLoopWithFourNarrowFloatToUintByteCallArgs(ColorF* slots) {
    u16 i = 0;
    do {
        apply_rgba_slot((u8)(u32)slots[i].r, (u8)(u32)slots[i].g,
                        (u8)(u32)slots[i].b, (u8)(u32)slots[i].a);
        i++;
    } while (i < 4);
}
)",
          .options = {
              .extra_types_header = R"(
typedef struct ColorF {
    f32 r;
    f32 g;
    f32 b;
    f32 a;
} ColorF;
)",
          },
      },
      RoundTripTestCase{
          .test_name = "NineCalleeSavedRegistersPassedAsOutgoingStackArgsAcrossCalls",
          .function_name = "NineCalleeSavedRegistersPassedAsOutgoingStackArgsAcrossCalls",
          .original_c = R"(
s32 init_layer_state(void);
void apply_layer_config(s32 a0, s32 a1, s32 a2, s32 a3, s32 a4, s32 a5,
                        s32 a6, s32 a7, s32 a8, s32 a9);

void NineCalleeSavedRegistersPassedAsOutgoingStackArgsAcrossCalls(s32* cfg) {
    s32 s0 = cfg[0];
    s32 s1 = cfg[1];
    s32 s2 = cfg[2];
    s32 s3 = cfg[3];
    s32 s4 = cfg[4];
    s32 s5 = cfg[5];
    s32 s6 = cfg[6];
    s32 s7 = cfg[7];
    s32 r = init_layer_state();
    apply_layer_config(r, s0, s1, s2, s3, s4, s5, s6, s7, r);
    apply_layer_config(r + 1, s0, s1, s2, s3, s4, s5, s6, s7, r);
}
)",
      },
      RoundTripTestCase{
          .test_name = "CalleeSavedFloatWithTransientDoubleScaleAcrossCalls",
          .function_name = "CalleeSavedFloatWithTransientDoubleScaleAcrossCalls",
          .original_c = R"(
extern f64 g_scale_factor_d;
extern f32 EvalStepF(f32 u, f32 v);

void CalleeSavedFloatWithTransientDoubleScaleAcrossCalls(
    f32* out, f32 a, f32 b, f32 c) {
    f32 r0;
    f32 scaled_c;
    f32 r1;
    r0 = EvalStepF(a * 2.0f, b * 2.0f);
    scaled_c = (f32)((f64)c * g_scale_factor_d);
    r1 = EvalStepF(scaled_c, a);
    out[0] = r0 + scaled_c;
    out[1] = r1 + b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "DecisionTreeSwitchWithCrossJumpedCallTailAndEmptyDefault",
          .function_name = "DecisionTreeSwitchWithCrossJumpedCallTailAndEmptyDefault",
          .original_c = R"(
void notify_slot_event(s32 slot, s32 code);

void DecisionTreeSwitchWithCrossJumpedCallTailAndEmptyDefault(s32 mode, s32 slot) {
    switch (mode) {
        case 1:
            notify_slot_event(slot, 100);
            break;
        case 2:
            notify_slot_event(slot, 200);
            break;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "WhileCallLoopWithBranchLikelyExitByteClearAndReusedParamCounter",
          .function_name = "WhileCallLoopWithBranchLikelyExitByteClearAndReusedParamCounter",
          .original_c = R"(
typedef struct {
    s32 id;
    s32 pad;
    s32 flags;
    s32 mode;
} StreamReq;

typedef struct {
    u8 active;
    u8 pad[15];
    s32 total;
} StreamHandle;

void lock_stream_bus(s32 enable);
void reset_stream_bus(void);
StreamHandle* open_stream_handle(s32 id, s32 flags, s32 mode);
void report_stream_open_error(s32 id);
s32 read_stream_chunk(StreamHandle* h, s32* chunk_hdr);

s32 WhileCallLoopWithBranchLikelyExitByteClearAndReusedParamCounter(StreamReq* req) {
    StreamHandle* h;
    s32 count;
    s32 chunk[8];
    lock_stream_bus(1);
    reset_stream_bus();
    h = open_stream_handle(req->id, req->flags, req->mode);
    if (h == 0) {
        report_stream_open_error(req->id);
    }
    count = 0;
    while (read_stream_chunk(h, chunk) != 0) {
        count++;
        h->total = chunk[2];
    }
    h->active = 0;
    lock_stream_bus(0);
    return count;
}
)",
      },
      RoundTripTestCase{
          .test_name = "NarrowU16ParameterIndexedStructSetupAcrossCalls",
          .function_name = "NarrowU16ParameterIndexedStructSetupAcrossCalls",
          .original_c = R"(
extern u16 g_slot_flags[];
extern s32 g_slot_base[];
extern void init_slot_pos(s32 idx, s32 x, s32 y);
extern void init_slot_color(s32 idx, s32 r, s32 g, s32 b);
extern void enable_slot_render(s32 idx, s32 mode);

s32 NarrowU16ParameterIndexedStructSetupAcrossCalls(u16 idx, s32 base_val) {
    s32 res = 0;
    if (idx < 192) {
        if ((g_slot_flags[idx * 78] & 1) == 0) {
            g_slot_base[idx * 39] = base_val;
            g_slot_flags[idx * 78] = 1;
            init_slot_pos(idx, 0, 0);
            init_slot_color(idx, 255, 255, 255);
            enable_slot_render(idx, 3);
            res = 1;
        }
    }
    return res;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ChainedFallthroughStolenComparisonDelaySlotsInNestedGuards",
          .function_name = "ChainedFallthroughStolenComparisonDelaySlotsInNestedGuards",
          .original_c = R"(
extern u16 g_actor_flags[];
extern void dispatch_actor_update(s32 idx, s32 state, s32 flags);

void ChainedFallthroughStolenComparisonDelaySlotsInNestedGuards(
    s32 idx, s32 state, s32 mode) {
    if ((u32)idx < 192) {
        u16 flags = g_actor_flags[idx];
        if ((flags & 1) != 0) {
            if ((flags & 2) == 0) {
                if (mode != 254) {
                    if (mode < 255) {
                        if (mode != 253) {
                            dispatch_actor_update(idx, state, flags);
                        }
                    }
                }
            }
        }
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchLikelyDiamondWithSharedCallTailAndEarlyReturn",
          .function_name = "BranchLikelyDiamondWithSharedCallTailAndEarlyReturn",
          .original_c = R"(
extern s32 eval_slot_cost(s32 id, s32 bonus);
extern void commit_slot_cost(s32 id, s32 cost);

s32 BranchLikelyDiamondWithSharedCallTailAndEarlyReturn(s32* dst, s32 kind) {
    if (kind <= 0) {
        goto done;
    }
    if (kind == 2) {
        s32 c = eval_slot_cost((s32)dst, 2);
        dst[0] = c + 20;
        goto done;
    }
    dst[1] = eval_slot_cost((s32)dst, kind);
    commit_slot_cost((s32)dst, dst[1] * 5);
    return 1;
done:
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ShortCircuitOrWithBitmaskAndStructFieldChecks",
          .function_name = "ShortCircuitOrWithBitmaskAndStructFieldChecks",
          .original_c = R"(
typedef struct {
    u16 flags_a;
    u16 flags_b;
    s32 state;
    s32 timer;
} UnitSlot;

extern void deactivate_unit_slot(UnitSlot* u);

void ShortCircuitOrWithBitmaskAndStructFieldChecks(UnitSlot* u) {
    if ((u->flags_a & 4) != 0 || (u->flags_b & 8) != 0 || u->timer <= 0) {
        u->state = 0;
        deactivate_unit_slot(u);
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "DisjointBranchScratchAndNarrowParamAcrossCalls",
          .function_name = "DisjointBranchScratchAndNarrowParamAcrossCalls",
          .original_c = R"(
extern void notify_channel_event(s32 ch, s32 code);
extern void clear_channel_state(s32 ch);

s32 DisjointBranchScratchAndNarrowParamAcrossCalls(u16 ch, s32* table) {
    if (ch < 16) {
        s32 val = table[ch];
        if (val > 0) {
            notify_channel_event(ch, val + 1);
            return 1;
        }
        clear_channel_state(ch);
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "NestedIfCascadeWithSharedDefaultReturnAndElseBranch",
          .function_name = "NestedIfCascadeWithSharedDefaultReturnAndElseBranch",
          .original_c = R"(
typedef struct {
    u16 flags;
    u16 pad;
    s32* table;
} ActorRecord;

extern s32 resolve_actor_anim(s32 val_a, s32 val_b);

s32 NestedIfCascadeWithSharedDefaultReturnAndElseBranch(ActorRecord* actors, u16 idx, u16 anim_id) {
    s32 result = 0;
    if (idx < 192) {
        ActorRecord* rec = &actors[idx];
        if ((rec->flags & 1) != 0) {
            s32* tbl = rec->table;
            if (tbl[anim_id] != tbl[anim_id + 1]) {
                result = resolve_actor_anim(tbl[anim_id], tbl[anim_id + 1]);
            }
        }
    }
    return result & 255;
}
)",
      },
      RoundTripTestCase{
          .test_name = "NestedDoWhileEarlyExitToOuterLoopAndPostLoopStep",
          .function_name = "NestedDoWhileEarlyExitToOuterLoopAndPostLoopStep",
          .original_c = R"(
typedef struct CallbackNode {
    struct CallbackNode* next;
    s32 (*callback)(s32);
} CallbackNode;

extern s32 wait_for_event(s32* out_event);
extern CallbackNode* g_callback_head;

void NestedDoWhileEarlyExitToOuterLoopAndPostLoopStep(s32* event_slot) {
    while (wait_for_event(event_slot) != 0) {
        CallbackNode* cur = g_callback_head;
        if (cur == 0) {
            continue;
        }
        do {
            if (cur->callback != 0) {
                if (cur->callback(*event_slot) != 0) {
                    break;
                }
            }
            cur = cur->next;
        } while (cur != 0);
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "NonLeafWithMultipleUnusedCallReturnsAndStructInit",
          .function_name = "NonLeafWithMultipleUnusedCallReturnsAndStructInit",
          .original_c = R"(
extern s32 init_entity_pos(u16 idx, s32 x, s32 y);
extern s32 init_entity_color(u16 idx, s32 r, s32 g);
extern s32 init_entity_mode(u16 idx, s32 mode);
extern s32 g_entity_x[64];
extern s32 g_entity_y[64];
extern u16 g_entity_flags[128];

s32 NonLeafWithMultipleUnusedCallReturnsAndStructInit(u16 idx, s32 x, s32 y) {
    s32 ok = 0;
    if (idx < 64) {
        if ((g_entity_flags[idx * 2] & 1) == 0) {
            g_entity_x[idx] = x;
            g_entity_y[idx] = y;
            g_entity_flags[idx * 2] = 1;
            init_entity_pos(idx, x, y);
            init_entity_color(idx, 255, 255);
            init_entity_mode(idx, 2);
            ok = 1;
        }
    }
    return ok;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ConsolidatedPipelineCoalescesParamAndSinksSharedReturnTail",
          .function_name = "ConsolidatedPipelineCoalescesParamAndSinksSharedReturnTail",
          .original_c = R"(
extern void apply_left_action(s32 base, s32 arg);
extern void apply_right_action(s32 base, s32 arg);

s32 ConsolidatedPipelineCoalescesParamAndSinksSharedReturnTail(s32 base, s32 mode, s32 arg) {
    if (mode != 0) {
        apply_left_action(base, arg);
    } else {
        apply_right_action(base, arg);
    }
    return base + 4;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SwitchWithMergedCasesAndCrossJumpedNestedIfCallTail",
          .function_name = "SwitchWithMergedCasesAndCrossJumpedNestedIfCallTail",
          .original_c = R"(
extern u8 check_slot_active(u8 slot);
extern void clear_slot_entry(u8 slot);
extern void reset_all_slots(void);
extern void dispatch_slot_event(s32 mode, s32 code);
extern u8 g_active_mode;
extern u8 g_active_slot;
extern u16 g_slot_flags;

void SwitchWithMergedCasesAndCrossJumpedNestedIfCallTail(void) {
    switch (g_active_mode) {
    case 0:
        if (check_slot_active(g_active_slot) == 0) {
            dispatch_slot_event(0, 10);
        } else {
            dispatch_slot_event(0, 429);
        }
        break;
    case 1:
        clear_slot_entry(g_active_slot);
        g_slot_flags = 0;
        reset_all_slots();
        break;
    case 2:
        if (check_slot_active(g_active_slot) != 0) {
            dispatch_slot_event(0, 429);
        }
        break;
    case 3:
        if (check_slot_active(g_active_slot) != 0) {
            dispatch_slot_event(0, 429);
        }
        break;
    default:
        g_slot_flags = 0;
        g_active_mode = 0;
        break;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "SwitchWithChainedSharedStoreTails",
          .function_name = "SwitchWithChainedSharedStoreTails",
          .original_c = R"(
extern u8 g_season_char_0;
extern u8 g_season_char_1;
extern u8 g_season_char_2;
extern u8 g_season_char_3;
extern u8 g_season_char_4;
extern u8 g_season_char_5;

void SwitchWithChainedSharedStoreTails(s32 season) {
    switch (season & 0xFF) {
    case 1:
        g_season_char_0 = 0xB3;
        g_season_char_1 = 0xCA;
        g_season_char_2 = 0xCC;
        g_season_char_3 = 0xC3;
        g_season_char_4 = 0xC8;
        g_season_char_5 = 0xC1;
        break;
    case 2:
        g_season_char_0 = 0xB3;
        g_season_char_1 = 0xCF;
        g_season_char_2 = 0xC7;
        g_season_char_3 = 0xC7;
        g_season_char_4 = 0xBF;
        g_season_char_5 = 0xCC;
        break;
    case 3:
        g_season_char_0 = 0xA1;
        g_season_char_1 = 0xCA;
        g_season_char_2 = 0xCE;
        g_season_char_3 = 0xCF;
        g_season_char_4 = 0xC7;
        g_season_char_5 = 0xC8;
        break;
    case 4:
        g_season_char_0 = 0xB7;
        g_season_char_1 = 0xC3;
        g_season_char_2 = 0xC8;
        g_season_char_3 = 0xCE;
        g_season_char_4 = 0xBF;
        g_season_char_5 = 0xCC;
        break;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "CoalescedParameterWithFpCalleeSavedRegisterAcrossCalls",
          .function_name = "CoalescedParameterWithFpCalleeSavedRegisterAcrossCalls",
          .original_c = R"(
extern s32 eval_pair(s32 a, s32 b);

s32 CoalescedParameterWithFpCalleeSavedRegisterAcrossCalls(s32 x, s32 y, s32 z, s32 w) {
    s32 a0 = x + y;
    s32 a1 = y + z;
    s32 a2 = z + w;
    s32 a3 = w + x;
    s32 a4 = x - y;
    s32 a5 = y - z;
    s32 r = eval_pair(a0, a1);
    r += eval_pair(x, a2);
    r += eval_pair(y, a3);
    r += eval_pair(z, a4);
    r += eval_pair(w, a5);
    return r + x + y + z + w + a0 + a1 + a2 + a3 + a4 + a5;
}
)",
      },
      RoundTripTestCase{
          .test_name = "CalleeSavedDoubleInGprPairWithFpAcrossCalls",
          .function_name = "CalleeSavedDoubleInGprPairWithFpAcrossCalls",
          .original_c = R"(
extern f32 fallback_sqrtf(f32 x, s32 tag);
extern f64 g_unit_scale;

f32 CalleeSavedDoubleInGprPairWithFpAcrossCalls(f32 x, f32 y, s32 n) {
    register s32 temp_s0 asm("$16") = n + 1;
    register s32 temp_s1 asm("$17") = n + 2;
    register s32 temp_s2 asm("$18") = n + 3;
    register s32 temp_s3 asm("$19") = n + 4;
    register s32 temp_s4 asm("$20") = n + 5;
    register s32 temp_s5 asm("$21") = n + 6;
    register f64 temp_s6 asm("$22");
    s32 v8 = n + 7;
    register f32 f20 asm("$f20") = x + y;
    register f32 f22 asm("$f22") = x - y;
    register f32 f24 asm("$f24") = x * y;
    register f32 f26 asm("$f26") = f20 + f24;
    register f32 f28 asm("$f28") = f22 + f24;
    register f32 f30 asm("$f30") = f26 - f28;
    f32 r0 = fallback_sqrtf(f20, v8);
    f32 inv0;
    f32 r1;
    f32 inv1;
    temp_s6 = g_unit_scale;
    inv0 = (f32)(temp_s6 / (f64)r0);
    f20 = f20 * inv0 + f22 + f24 + f26 + f28 + f30;
    r1 = fallback_sqrtf(f20, temp_s0 + temp_s1 + temp_s2 + temp_s3 + temp_s4 + temp_s5 + v8);
    inv1 = (f32)(temp_s6 / (f64)r1);
    v8 = v8 + temp_s0;
    return f20 * inv1 + (f32)v8;
}
)",
      },
      RoundTripTestCase{
          .test_name = "PinnedCalleeSavedParamAndNarrowCastsAcrossCallWithBareDeref",
          .function_name = "PinnedCalleeSavedParamAndNarrowCastsAcrossCallWithBareDeref",
          .original_c = R"(
extern s32 prepare_slot_handle(s32 mode);
extern void notify_slot_pair(s32 a, s32 b);

s32 PinnedCalleeSavedParamAndNarrowCastsAcrossCallWithBareDeref(s32* node, s32 x, s32 y) {
    s32 r = prepare_slot_handle(1);
    node[1] = x;
    y = y & 2;
    *(s16*)(node + 2) = (s16)r;
    node[0] = r;
    if (y != 0) {
        notify_slot_pair(x, r);
    }
    return prepare_slot_handle(0);
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatExpressionPassedInSecondGprArgAfterHelperCall",
          .function_name = "FloatExpressionPassedInSecondGprArgAfterHelperCall",
          .original_c = R"(
extern void setup_channel(s32 ch);
extern s32 apply_channel_gain(s32 ch, f32 gain, s32 mode);

s32 FloatExpressionPassedInSecondGprArgAfterHelperCall(s32 ch, f32* gain_ptr, s32 mode) {
    setup_channel(ch + 1);
    return apply_channel_gain(ch, gain_ptr[0] * 0.5f, mode) + 1;
}
)",
      },
      RoundTripTestCase{
          .test_name = "CrossJumpedDiamondStoreTailInThreadStartBranches",
          .function_name = "CrossJumpedDiamondStoreTailInThreadStartBranches",
          .original_c = R"(
typedef struct {
    s32 next;
    s32 prio;
    s32 queue;
    s32 pad;
    u16 state;
} ThreadNode;

extern ThreadNode* g_run_queue;
extern ThreadNode* g_active_thread;
extern s32 disable_ints(void);
extern void restore_ints(s32 mask);
extern void enqueue_thread(s32 queue, ThreadNode* t);
extern ThreadNode* pop_thread(s32 queue);
extern void dispatch_thread(void);

void CrossJumpedDiamondStoreTailInThreadStartBranches(ThreadNode* t) {
    s32 mask = disable_ints();
    switch (t->state) {
    case 1:
        t->state = 4;
        enqueue_thread((s32)&g_run_queue, t);
        break;
    case 8:
        if (t->queue == 0 || t->queue == (s32)&g_run_queue) {
            t->state = 2;
            enqueue_thread((s32)&g_run_queue, t);
        } else {
            t->state = 8;
            enqueue_thread(t->queue, t);
            enqueue_thread((s32)&g_run_queue, pop_thread(t->queue));
        }
        break;
    default:
        restore_ints(mask);
        return;
    }
    if (g_active_thread == 0) {
        dispatch_thread();
    }
    restore_ints(mask);
}
)",
      },
      RoundTripTestCase{
          .test_name = "TargetStolenShortCircuitDiamondStoreTail",
          .function_name = "TargetStolenShortCircuitDiamondStoreTail",
          .original_c = R"(
typedef struct {
    s32 mode;
    s32 submode;
    u16 state;
    u16 flags;
    s32 timer;
} BoxState;

void TargetStolenShortCircuitDiamondStoreTail(BoxState* box, s32 step) {
    if (box->mode == 1) {
        if (box->submode == 0 || box->timer <= 0) {
            box->state = 2;
            box->flags |= 4;
            box->timer = 0;
        } else {
            box->timer -= step;
        }
    } else if (box->mode == 2) {
        box->state = 4;
        box->flags |= 4;
        box->timer = 0;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "VariableShiftBitmaskCheckWithTableUpdate",
          .function_name = "VariableShiftBitmaskCheckWithTableUpdate",
          .original_c = R"(
extern u8 g_bit_table[64];

s32 VariableShiftBitmaskCheckWithTableUpdate(s32 idx) {
    s32 res = 0;
    if (idx < 256) {
        s32 byte_idx = idx >> 3;
        s32 mask = 1 << (idx & 7);
        if (g_bit_table[byte_idx] & mask) {
            res = 1;
        }
    }
    return res;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ShortCircuitOrGuardWithConflictingFallthroughDelayLoad",
          .function_name = "ShortCircuitOrGuardWithConflictingFallthroughDelayLoad",
          .original_c = R"(
typedef struct {
    u8 active;
    u8 paused;
    u16 count;
    s32 value;
} ChannelSlot;

void ShortCircuitOrGuardWithConflictingFallthroughDelayLoad(ChannelSlot* slot, s32 delta) {
    if (slot->active == 0 || slot->paused != 0) {
        return;
    }
    slot->count += 1;
    slot->value += delta;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ZeroFrameLeafBitcastFloatFromCallerHomedGprParams",
          .function_name = "ZeroFrameLeafBitcastFloatFromCallerHomedGprParams",
          .original_c = R"(
f32 ZeroFrameLeafBitcastFloatFromCallerHomedGprParams(
    f32 x, f32 y, s32 a_bits, s32 b_bits, s32 c_bits, s32 d_bits) {
    f32 b = *(f32*)&b_bits;
    if (b != 0.0f) {
        f32 a = *(f32*)&a_bits;
        f32 c = *(f32*)&c_bits;
        f32 d = *(f32*)&d_bits;
        return (-(a * x) - (c * y) - d) / b;
    }
    return 0.0f;
}
)",
      },
      RoundTripTestCase{
          .test_name = "LoopWithHeaderCounterStealingAndExitUse",
          .function_name = "LoopWithHeaderCounterStealingAndExitUse",
          .original_c = R"(
s32 LoopWithHeaderCounterStealingAndExitUse(s32* arr, s32 limit) {
    s32 count = 0;
    while (1) {
        count++;
        if (arr[count] == limit) {
            break;
        }
        if (arr[count] < 0) {
            return -1;
        }
    }
    return count;
}
)",
      },
      RoundTripTestCase{
          .test_name = "CrossJumpedNestedBranchesWithSharedStoreTail",
          .function_name = "CrossJumpedNestedBranchesWithSharedStoreTail",
          .original_c = R"(
typedef struct {
    s32 mode;
    s32 submode;
    s32 timer;
    s32 value;
    s32 dirty;
} ControllerState;

s32 CrossJumpedNestedBranchesWithSharedStoreTail(ControllerState* st, s32 step) {
    if (st->mode == 1) {
        if (st->submode == 0) {
            st->value += step;
            st->dirty = 1;
        } else {
            st->timer += 1;
        }
    } else if (st->mode == 2) {
        st->value -= step;
        st->dirty = 1;
    }
    return st->value;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SixArgCallWithDisjointStructFieldLoadsAndStore",
          .function_name = "SixArgCallWithDisjointStructFieldLoadsAndStore",
          .original_c = R"(
typedef struct {
    s32 x;
    s32 y;
    s32 z;
    s32 w;
} Vec4i;

extern s32 SubmitSixArgs(s32 id, s32 a, s32 b, s32 c, s32 d, s32 e);

s32 SixArgCallWithDisjointStructFieldLoadsAndStore(s32 id, Vec4i* v) {
    v->x = id;
    return SubmitSixArgs(id, 1, 2, 3, v->y, v->z);
}
)",
      },
      RoundTripTestCase{
          .test_name = "PostLoopScratchWebReusedForPointerInitAndGlobalStore",
          .function_name = "PostLoopScratchWebReusedForPointerInitAndGlobalStore",
          .original_c = R"(
extern void InitHardwareSubsystem(s32 mode);
extern s32 g_tail_link;
extern s32 g_head_ptr;

void PostLoopScratchWebReusedForPointerInitAndGlobalStore(u8* table_base, s32 base_val, s32 step_val) {
    s32 i = 0;
    u8* cur = table_base;
    s32* tail;
    s32 first_addr;
    InitHardwareSubsystem(base_val);
    do {
        *(s32*)(cur + 0) = base_val + i;
        *(s32*)(cur + 4) = step_val;
        i++;
        cur += 8;
    } while ((u32)i < 8U);
    tail = &g_tail_link;
    first_addr = (s32)tail - 64;
    *tail = first_addr;
    g_head_ptr = first_addr;
}
)",
      },
      RoundTripTestCase{
          .test_name = "NestedLoopWithGlobalTableBaseAndSentinelComparison",
          .function_name = "NestedLoopWithGlobalTableBaseAndSentinelComparison",
          .original_c = R"(
extern u8 D_8016F500[];
extern u8 D_8018A728[];

void NestedLoopWithGlobalTableBaseAndSentinelComparison(void) {
    u8 row = 0;
    u8 col = 0;
    do {
        s32 offset = col * 20;
        u8* dst_base = D_8016F500 + offset;
        u8* src_base = D_8018A728 + offset;
        do {
            u8* dst = dst_base + row;
            u8* src = src_base + row;
            row++;
            *dst = *src;
        } while (row < 20);
        col++;
        row = 0;
    } while (col < 24);
}
)",
      },
      RoundTripTestCase{
          .test_name = "StoreFlagConditionalIncrementAndDecrementInLoop",
          .function_name = "StoreFlagConditionalIncrementAndDecrementInLoop",
          .original_c = R"(
s32 StoreFlagConditionalIncrementAndDecrementInLoop(s32* arr, s32 n, s32 target) {
    s32 score = 0;
    if (n > 0) {
        do {
            s32 val = *arr;
            if (val == target) {
                score++;
            }
            if (val < 0) {
                score--;
            }
            arr++;
            n--;
        } while (n != 0);
    }
    return score;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SparseSwitchBinaryDecisionTreeWithFiveCasesAndDefault",
          .function_name = "SparseSwitchBinaryDecisionTreeWithFiveCasesAndDefault",
          .original_c = R"(
s32 SparseSwitchBinaryDecisionTreeWithFiveCasesAndDefault(s32 code, s32 base) {
    switch (code) {
        case 10:
            return base + 1;
        case 50:
            return base + 5;
        case 100:
            return base + 10;
        case 200:
            return base + 20;
        case 500:
            return base + 50;
        default:
            return base - 1;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "ArithmeticAndBitwise",
          .function_name = "ArithmeticAndBitwise",
          .original_c = R"(
int ArithmeticAndBitwise(int a, int b, int c) {
  int mult_res = a * b;
  int div_res = (b != 0) ? (a / b) : 0;
  int rem_res = (c != 0) ? (a % c) : 0;
  int bit_res = (a & 0x0FFF) ^ ((b | 0x1234) & ~c);
  int shift_res = (a << 3) + (b >> 2);
  return mult_res + div_res + rem_res + bit_res + shift_res - 42;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ControlFlowLoops",
          .function_name = "ControlFlowLoops",
          .original_c = R"(
int ControlFlowLoops(int count, int limit) {
  int sum = 0;
  int i = 0;

  if (count <= 0 || limit <= 0) {
    return 0;
  }

  while (i < count) {
    if (i == limit) {
      break;
    }
    if ((i & 1) != 0) {
      sum += i * 3;
    } else {
      sum -= i / 2;
    }
    i++;
  }

  do {
    sum += count;
    count--;
  } while (count > limit);

  return sum;
}
)",
      },
      RoundTripTestCase{
          .test_name = "PointerAndMemoryAccess",
          .function_name = "PointerAndMemoryAccess",
          .original_c = R"(
int PointerAndMemoryAccess(struct Player* player, const int* offsets, int count) {
  int i;
  int accum = 0;

  if (!player || !offsets || count <= 0) {
    return -1;
  }

  player->x += 10;
  player->y -= 20;
  player->hp = (player->hp > 10) ? (short)(player->hp - 5) : (short)0;
  player->state = 1;
  player->flags |= 0x80;

  for (i = 0; i < count; i++) {
    accum += offsets[i];
  }

  return accum + player->x + player->y + player->hp;
}
)",
          .options = {
              .extra_types_header = R"(
struct Player {
  int x;
  int y;
  short hp;
  short max_hp;
  unsigned char state;
  unsigned char flags;
};
)",
          },
      },
      RoundTripTestCase{
          .test_name = "DenseSwitch",
          .function_name = "DenseSwitch",
          .original_c = R"(
int DenseSwitch(int val) {
  switch (val) {
    case 0:
      return 100;
    case 1:
      return 250;
    case 2:
      return 500;
    case 3:
      return 750;
    case 4:
      return 1000;
    case 5:
      return 2000;
    default:
      return -1;
  }
}
)",
      },
      RoundTripTestCase{
          .test_name = "FloatMath",
          .function_name = "FloatMath",
          .original_c = R"(
float FloatMath(float speed, float angle, float dt) {
  float vel = speed * angle;
  if (vel > 100.0f) {
    vel = 100.0f;
  } else if (vel < -100.0f) {
    vel = -100.0f;
  }
  return vel * dt + 0.5f;
}
)",
      },
      RoundTripTestCase{
          .test_name = "DoubleMath",
          .function_name = "DoubleMath",
          .original_c = R"(
double DoubleMath(double speed, double angle, double dt) {
  double vel = speed * angle;
  if (vel > 1000.0) {
    vel = 1000.0;
  } else if (vel < -1000.0) {
    vel = -1000.0;
  }
  return vel * dt + 2.5;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchLikelyLoop",
          .function_name = "BranchLikelyLoop",
          .original_c = R"(
int BranchLikelyLoop(const int* arr, int count) {
  int total = 0;
  int i;
  for (i = 0; i < count; i++) {
    if (arr[i] > 0) {
      total += arr[i];
    }
  }
  return total;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GeneralizedDelaySlotStealAndAnnullingLoadShift",
          .function_name = "GeneralizedDelaySlotStealAndAnnullingLoadShift",
          .original_c = R"(
s32 GeneralizedDelaySlotStealAndAnnullingLoadShift(s32* table, s32 idx, s32 flag, s32 fallback) {
    if (flag == 0 || idx < 0) {
        s32 shifted = fallback << 3;
        return table[0] + shifted;
    }
    return table[idx];
}
)",
      },
      RoundTripTestCase{
          .test_name = "GeneralizedCrossJumpMultiStatementSharedTail",
          .function_name = "GeneralizedCrossJumpMultiStatementSharedTail",
          .original_c = R"(
s32 GeneralizedCrossJumpMultiStatementSharedTail(s32 mode, s32* state, s32 x, s32 y) {
    if (mode > 0) {
        state[0] = x + 10;
        state[1] = y + 20;
        state[2] = x ^ y;
        return state[0] + state[1];
    } else {
        state[0] = x - 10;
        state[1] = y + 20;
        state[2] = x ^ y;
        return state[0] + state[1];
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "GeneralizedLongDistanceScheduledLoadFoldAcrossStores",
          .function_name = "GeneralizedLongDistanceScheduledLoadFoldAcrossStores",
          .original_c = R"(
void GeneralizedLongDistanceScheduledLoadFoldAcrossStores(s32* src, s32* dst) {
    s32 a = src[0];
    s32 b = src[1];
    dst[2] = 10;
    dst[3] = 20;
    dst[4] = 30;
    dst[5] = 40;
    dst[6] = 50;
    dst[0] = a + b;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GeneralizedLeafScratchRegisterWebSplitAcrossBranches",
          .function_name = "GeneralizedLeafScratchRegisterWebSplitAcrossBranches",
          .original_c = R"(
s32 GeneralizedLeafScratchRegisterWebSplitAcrossBranches(s32* p, s32 sel, s32 x, s32 y) {
    if (sel != 0) {
        s32 t = (x * 5) + y;
        p[0] = t;
        p[1] = t ^ x;
    } else {
        s32 u = (y * 9) - x;
        p[2] = u;
        p[3] = u + y;
    }
    return p[0] + p[2];
}
)",
      },
      RoundTripTestCase{
          .test_name = "GeneralizedNestedLoopInvariantAndStrideTwelveGiv",
          .function_name = "GeneralizedNestedLoopInvariantAndStrideTwelveGiv",
          .original_c = R"(
void GeneralizedNestedLoopInvariantAndStrideTwelveGiv(s32* grid, s32 cols) {
    s32 r = 0;
    do {
        s32 c;
        for (c = 0; c < cols; c++) {
            s32 idx = (c * 3) + r;
            grid[idx] = grid[idx] & 0x00FF00FF;
        }
        r += 24;
    } while (r < 96);
}
)",
      },
      RoundTripTestCase{
          .test_name = "GeneralizedStoreFlagConditionalOnCalleeSavedAndArgVars",
          .function_name = "GeneralizedStoreFlagConditionalOnCalleeSavedAndArgVars",
          .original_c = R"(
extern s32 StepHook(s32 val);
s32 GeneralizedStoreFlagConditionalOnCalleeSavedAndArgVars(s32 a, s32 b, s32 c) {
    s32 saved = StepHook(a);
    if (b > 10) {
        saved++;
    }
    if (c < 0) {
        a--;
    }
    return saved + a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GeneralizedCrossJumpTailWithFilledDelaySlots",
          .function_name = "GeneralizedCrossJumpTailWithFilledDelaySlots",
          .original_c = R"(
s32 GeneralizedCrossJumpTailWithFilledDelaySlots(s32 mode, s32 x, s32* out) {
    if (mode == 0) {
        out[0] = x + 1;
        out[1] = x + 2;
        out[2] = x + 3;
        return 1;
    }
    if (mode < 0) {
        return -1;
    }
    out[0] = x - 1;
    out[1] = x + 2;
    out[2] = x + 3;
    return 1;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GeneralizedSparseSwitchWith32BitConstantsAndZeroPivot",
          .function_name = "GeneralizedSparseSwitchWith32BitConstantsAndZeroPivot",
          .original_c = R"(
s32 GeneralizedSparseSwitchWith32BitConstantsAndZeroPivot(s32 cmd, s32 val) {
    switch (cmd) {
        case -200:
            return val - 10;
        case -50:
            return val - 5;
        case 100:
            return val + 5;
        case 0x12345:
            return val + 100;
        default:
            return val;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "GeneralizedShiftAddMulAndReusedScratchStoreFlag",
          .function_name = "GeneralizedShiftAddMulAndReusedScratchStoreFlag",
          .original_c = R"(
s32 GeneralizedShiftAddMulAndReusedScratchStoreFlag(s32 a, s32 b, s32 c, s32* out) {
    s32 acc = (a * 6) + (b * 14);
    if (a > 5) {
        acc++;
    }
    if (b < 20) {
        acc--;
    }
    if (c == 0) {
        acc++;
    }
    out[0] = acc;
    return acc;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GeneralizedDualGivForLoopWithTwoStrides",
          .function_name = "GeneralizedDualGivForLoopWithTwoStrides",
          .original_c = R"(
typedef struct {
    s32 x;
    s32 y;
    s32 z;
} Vec3i;
typedef struct {
    s32 a;
    s32 b;
    s32 c;
    s32 d;
    s32 e;
} Rec5i;
s32 GeneralizedDualGivForLoopWithTwoStrides(Vec3i* dst, Rec5i* src, s32 count) {
    s32 i;
    for (i = 0; i < count; i++) {
        dst[i].x = src[i].a + src[i].e;
        dst[i].y = src[i].b;
        dst[i].z = src[i].c;
    }
    return dst[0].x + src[0].a;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GeneralizedDisjointOffsetLoadsAndStores",
          .function_name = "GeneralizedDisjointOffsetLoadsAndStores",
          .original_c = R"(
typedef struct {
    s16 a;
    s16 b;
    s32 c;
    s32 d;
} Packet;
s32 GeneralizedDisjointOffsetLoadsAndStores(Packet* p, s32 delta) {
    s32 old_c = p->c;
    p->a = (s16)(p->b + 1);
    p->d = old_c + delta;
    return p->d;
}
)",
      },
      RoundTripTestCase{
          .test_name = "GeneralizedNarrowU8ConditionalStepAndCall",
          .function_name = "GeneralizedNarrowU8ConditionalStepAndCall",
          .original_c = R"(
extern s32 NotifyByteStep(s32 x);
u8 GeneralizedNarrowU8ConditionalStepAndCall(u8 val, s32 cond, s32 extra) {
    NotifyByteStep(extra);
    if (cond != 0) {
        val = (u8)(val + 1);
    }
    return val;
}
)",
      },
      RoundTripTestCase{
          .test_name = "NormalizePathSlashesAndCaseWithIntraLoopTargetStolenJoin",
          .function_name = "NormalizePathSlashesAndCaseWithIntraLoopTargetStolenJoin",
          .original_c = R"(
void NormalizePathSlashesAndCaseWithIntraLoopTargetStolenJoin(u8* buf, s32 len) {
    s32 has_lower = 0;
    if (len > 0) {
        u8* p = buf;
        u8* end = buf + len;
        do {
            if ((u32)(*p - 97) < 26) {
                has_lower = 1;
                break;
            }
            p++;
        } while (p < end);
    }
    if (len > 0) {
        u8* end = buf + len;
        do {
            u8 c = *buf;
            if (c == 92) {
                *buf = 47;
            } else if (has_lower == 0) {
                if ((u32)(c - 65) < 26) {
                    *buf = (u8)(c + 32);
                }
            }
            buf++;
        } while (buf < end);
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "ShortCircuitIfElseWithStructScaleAndFloatCompare",
          .function_name = "ShortCircuitIfElseWithStructScaleAndFloatCompare",
          .original_c = R"(
typedef struct {
    s32 a;
    s32 b;
    u8 flags;
    u8 pad[3];
} SlotRec12;

extern SlotRec12 g_slot_recs[];
extern void HandleInactiveSlot(u8* actor, s32 mode);
extern void HandleActiveSlot(u8* actor, s32 mode);

void ShortCircuitIfElseWithStructScaleAndFloatCompare(u8* actor, s32 mode, f32 cur, f32 limit) {
    if (cur < limit || (g_slot_recs[actor[70]].flags & 1) == 0) {
        HandleInactiveSlot(actor, mode);
    } else {
        HandleActiveSlot(actor, mode);
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "SearchMaskBitOrLoopWithSharedEpilogueReturns",
          .function_name = "SearchMaskBitOrLoopWithSharedEpilogueReturns",
          .original_c = R"(
extern u32 g_bit_masks[32];

s32 SearchMaskBitOrLoopWithSharedEpilogueReturns(u32 mask, s32 mode) {
    s32 idx;
    if (mode != 0) {
        if ((mask & 1) != 0) {
            return 0;
        }
        if ((mask & 2) != 0) {
            return 1;
        }
        return -1;
    }
    for (idx = 0; idx < 32; idx++) {
        if ((mask & ~g_bit_masks[idx]) == 0) {
            return idx;
        }
    }
    return -1;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BranchesWithCrossJumpedStoreAndIfReturnTail",
          .function_name = "BranchesWithCrossJumpedStoreAndIfReturnTail",
          .original_c = R"(
extern s32 g_lock_state;
extern s32 ProcessPrimaryEntry(s32* entry, s32 tag, s32 mode);
extern s32 ProcessFallbackEntry(s32* entry, s32 tag, s32 mode);

s32 BranchesWithCrossJumpedStoreAndIfReturnTail(s32* table, s32 tag, s32 mode) {
    s32 res;
    if (mode != 0) {
        if (*table == tag) {
            res = ProcessPrimaryEntry(table, tag, mode);
            g_lock_state = 0;
            return res;
        }
        res = ProcessFallbackEntry(table, tag, mode);
    } else {
        res = ProcessFallbackEntry(table, tag, 0);
    }
    g_lock_state = 0;
    return res;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IfElseSubtreesWithCrossJumpedConditionalStoreTail",
          .function_name = "IfElseSubtreesWithCrossJumpedConditionalStoreTail",
          .original_c = R"(
extern s32 CheckPrimarySlot(s32* slot, s32 mode);
extern s32 CheckSecondarySlot(s32* slot);

s32 IfElseSubtreesWithCrossJumpedConditionalStoreTail(s32* slot, s32 mode, s32 val) {
    if (mode != 0) {
        if (CheckPrimarySlot(slot, mode) == 0) {
            return -1;
        }
        slot[1] = val;
        slot[2] = 1;
        slot[3] = 0;
        return 0;
    } else if (val > 0) {
        if (CheckSecondarySlot(slot) == 0) {
            return -2;
        }
        slot[1] = val;
        slot[2] = 1;
        slot[3] = 0;
        return 0;
    }
    return 1;
}
)",
      },
      RoundTripTestCase{
          .test_name = "DecisionTreeSwitchWithSharedCrossSplitCaseAndBoundedLeaf",
          .function_name = "DecisionTreeSwitchWithSharedCrossSplitCaseAndBoundedLeaf",
          .original_c = R"(
extern void StepNpcSlot(void);
extern s32 InitNpcScript(s32 id, s32 arg1, s32 arg2);
extern u8 g_npc_flags[40];

s32 DecisionTreeSwitchWithSharedCrossSplitCaseAndBoundedLeaf(s16* cmd) {
    s32 i;
    switch (cmd[0]) {
    case 1:
        StepNpcSlot();
        return 0;
    case 12288:
        InitNpcScript(cmd[2], 0, 1);
        return 1;
    case 12289:
        g_npc_flags[cmd[4]] = 3;
        InitNpcScript(cmd[2], 0, 1);
        return 1;
    case 2:
    case 12290:
        for (i = 0; i < 4; i++) {
            g_npc_flags[i * 10] = 4;
        }
        InitNpcScript(cmd[2], 0, 1);
        return 1;
    case 12291:
        for (i = 0; i < 4; i++) {
            g_npc_flags[i * 10] &= 0x7F;
        }
        InitNpcScript(cmd[2], 0, 1);
        return 1;
    default:
        return 0;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "ShortCircuitFloatBoundsWithIndexedFallbackTable",
          .function_name = "ShortCircuitFloatBoundsWithIndexedFallbackTable",
          .original_c = R"(
extern u16 g_cam_flags;
extern f32 g_cam_min_x;
extern f32 g_cam_min_y;
extern f32 g_cam_clamp_x;
extern f32 g_cam_inner_x;
extern f32 g_cam_table[76];

f32 ShortCircuitFloatBoundsWithIndexedFallbackTable(u16 mode, u16 idx, f32 val) {
    f32 result = 0.0f;
    if (mode == 0) {
        if (g_cam_flags & 1) {
            if (g_cam_min_x < val && g_cam_min_y < val) {
                if (val < g_cam_clamp_x) {
                    if (!(val < g_cam_inner_x)) {
                        result = g_cam_clamp_x;
                    }
                } else {
                    result = g_cam_clamp_x;
                }
            } else {
                result = g_cam_table[idx * 19];
            }
        }
    }
    return result;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ByteFillAndWordPostIncrementWhileLoop",
          .function_name = "ByteFillAndWordPostIncrementWhileLoop",
          .original_c = R"(
s32 ByteFillAndWordPostIncrementWhileLoop(s32* dst, s32 val, s32 count) {
    s32 fill = (u8)val;
    s32* p = dst;
    while (count-- != 0) {
        *p++ = fill;
    }
    return fill;
}
)",
      },
      RoundTripTestCase{
          .test_name = "LoopWithNestedConditionAndMergedLatchIncrement",
          .function_name = "LoopWithNestedConditionAndMergedLatchIncrement",
          .original_c = R"(
extern void ResetVoiceChannel(s32 idx);

void LoopWithNestedConditionAndMergedLatchIncrement(s32* table, s32 target) {
    s32 i = 0;
    do {
        if (table[0] != 0) {
            if (table[1] == target) {
                ResetVoiceChannel(i);
                table[0] = 0;
            }
        }
        table += 4;
        i++;
    } while (i < 16);
}
)",
      },
      RoundTripTestCase{
          .test_name = "SpinWaitOnGlobalReadyFlag",
          .function_name = "SpinWaitOnGlobalReadyFlag",
          .original_c = R"(
extern volatile s32 g_ready_flag;
extern void ProcessReadyState(s32 arg);

void SpinWaitOnGlobalReadyFlag(s32 arg) {
    ProcessReadyState(arg);
    while (g_ready_flag != 0) {
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "CalleeSavedCallResultDereferencedAtZeroOffsetAcrossConditionalCall",
          .function_name = "CalleeSavedCallResultDereferencedAtZeroOffsetAcrossConditionalCall",
          .original_c = R"(
extern s32* AcquireSlotRecord(s32 id);
extern void NotifySlotChange(s32 mode);

s32 CalleeSavedCallResultDereferencedAtZeroOffsetAcrossConditionalCall(
    s32 id, s32 mode, s32 val) {
    s32* rec = AcquireSlotRecord(id + 1);
    if (rec == 0) {
        return 0;
    }
    if (mode != 0) {
        NotifySlotChange(mode);
    }
    *rec = val;
    rec[1] = id;
    return 1;
}
)",
      },
      RoundTripTestCase{
          .test_name = "StringCompareLoopEarlyReturnAndZeroTerminator",
          .function_name = "StringCompareLoopEarlyReturnAndZeroTerminator",
          .original_c = R"(
s32 StringCompareLoopEarlyReturnAndZeroTerminator(const u8* s1, const u8* s2) {
    u8 c1;
    u8 c2;
    do {
        c1 = *s1++;
        c2 = *s2++;
        if (c1 != c2) {
            return c1 - c2;
        }
    } while (c1 != 0);
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "DecimalDigitParseLoopWithPointerWriteback",
          .function_name = "DecimalDigitParseLoopWithPointerWriteback",
          .original_c = R"(
s32 DecimalDigitParseLoopWithPointerWriteback(const u8** str_ptr) {
    const u8* p = *str_ptr;
    u8 ch = *p;
    s32 acc = 0;
    while (ch != 0) {
        const u8* next = p + 1;
        *str_ptr = next;
        if ((u32)(ch - '0') >= 10u) {
            break;
        }
        acc = acc * 10 + (ch - '0');
        ch = *next;
        p = next;
    }
    return acc;
}
)",
      },
      RoundTripTestCase{
          .test_name = "DecisionTreeSwitchWithStoreCaseArms",
          .function_name = "DecisionTreeSwitchWithStoreCaseArms",
          .original_c = R"(
void DecisionTreeSwitchWithStoreCaseArms(s32* dst, s32 mode, s32 val) {
    switch (mode) {
        case 1:
            *dst = val;
            break;
        case 2:
            *dst = val + 1;
            break;
        case 4:
            *dst = 0;
            break;
        default:
            break;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "InfiniteLoopWithCallSplitExitGuard",
          .function_name = "InfiniteLoopWithCallSplitExitGuard",
          .original_c = R"(
extern s32 QueryPrimaryOwner(void);
extern s32 QueryFallbackOwner(void);
extern void WaitForOwnerRelease(s32 mode);

void InfiniteLoopWithCallSplitExitGuard(s32 target_owner) {
    while (1) {
        if (QueryPrimaryOwner() != target_owner) {
            if (QueryFallbackOwner() != target_owner) {
                break;
            }
        }
        WaitForOwnerRelease(1);
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "MultipleUnsignedConstantDivisionsAndCompare",
          .function_name = "MultipleUnsignedConstantDivisionsAndCompare",
          .original_c = R"(
extern u32 g_div_a;
extern u32 g_div_b;
extern u32 g_div_c;

s32 MultipleUnsignedConstantDivisionsAndCompare(void) {
    u32 qa = ((g_div_a * 100u) / 99999u) & 255u;
    u32 qb = ((g_div_b * 100u) / 9999u) & 255u;
    u32 qc = ((g_div_c * 100u) / 9999u) & 255u;
    s32 res = 0;
    if ((qc >= qb) | (qa >= qb)) {
        res = 1;
        if (qa >= qc) {
            res = 2;
        }
    }
    return res;
}
)",
      },
      RoundTripTestCase{
          .test_name = "TwoCalleeSavedLocalsDeclaredInReverseAppearanceOrder",
          .function_name = "TwoCalleeSavedLocalsDeclaredInReverseAppearanceOrder",
          .original_c = R"(
extern s32 StepFirst(s32 x);
extern s32 StepSecond(s32 y);
extern s32 CombineSteps(s32 a, s32 b);

s32 TwoCalleeSavedLocalsDeclaredInReverseAppearanceOrder(s32 x, s32 y) {
    s32 second_saved;
    s32 first_saved;
    first_saved = StepFirst(x);
    second_saved = StepSecond(y);
    return CombineSteps(first_saved, second_saved);
}
)",
      },
      // Category 1: 64-bit Integers (s64/u64, DImode) & Plain char Sign/Zero-Extension
      RoundTripTestCase{
          .test_name = "Int64AddSubAccum",
          .function_name = "Int64AddSubAccum",
          .original_c = R"(
s64 Int64AddSubAccum(s64 a, s64 b, s64 c) {
    s64 sum = a + b;
    return (sum - c) + 0x100000005LL;
}
)",
      },
      RoundTripTestCase{
          .test_name = "Int64BitwiseOps",
          .function_name = "Int64BitwiseOps",
          .original_c = R"(
u64 Int64BitwiseOps(u64 a, u64 b, u64 mask) {
    u64 x = (a & mask) | (b & ~mask);
    return x ^ 0x00ff00ff55aa55aaULL;
}
)",
      },
      RoundTripTestCase{
          .test_name = "Int64ShiftLeftConstAndVar",
          .function_name = "Int64ShiftLeftConstAndVar",
          .original_c = R"(
u64 Int64ShiftLeftConstAndVar(u64 x, s32 sh) {
    u64 fixed_hi = x << 37;
    u64 fixed_lo = x << 5;
    u64 dyn = x << (sh & 63);
    return (fixed_hi ^ fixed_lo) + dyn;
}
)",
      },
      RoundTripTestCase{
          .test_name = "Int64ShiftRightSignedAndUnsigned",
          .function_name = "Int64ShiftRightSignedAndUnsigned",
          .original_c = R"(
s64 Int64ShiftRightSignedAndUnsigned(s64 sx, u64 ux, s32 sh) {
    s64 s_dyn = sx >> (sh & 63);
    s64 s_wide = sx >> 35;
    u64 u_narrow = ux >> 13;
    return s_dyn + s_wide + (s64)u_narrow;
}
)",
      },
      RoundTripTestCase{
          .test_name = "Int64SignedCompareSelect",
          .function_name = "Int64SignedCompareSelect",
          .original_c = R"(
s32 Int64SignedCompareSelect(s64 a, s64 b) {
    if (a < b) {
        return (a < -10000000000LL) ? -2 : -1;
    }
    if (a > b) {
        return (a >= 10000000000LL) ? 2 : 1;
    }
    return 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "Int64UnsignedCompareRange",
          .function_name = "Int64UnsignedCompareRange",
          .original_c = R"(
s32 Int64UnsignedCompareRange(u64 val, u64 lo, u64 hi) {
    if (val < lo) {
        return -1;
    }
    if (val > hi) {
        return 1;
    }
    return (val == lo || val == hi) ? 2 : 0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "Int64MulLibcall",
          .function_name = "Int64MulLibcall",
          .original_c = R"(
s64 Int64MulLibcall(s64 a, s64 b, s32 scale) {
    s64 prod = a * b;
    return prod + ((s64)scale * 13LL);
}
)",
      },
      RoundTripTestCase{
          .test_name = "Int64SignedDivModLibcall",
          .function_name = "Int64SignedDivModLibcall",
          .original_c = R"(
s64 Int64SignedDivModLibcall(s64 num, s64 den) {
    s64 q;
    s64 r;
    if (den == 0LL) {
        return 0LL;
    }
    q = num / den;
    r = num % den;
    return (q << 2) + r;
}
)",
      },
      RoundTripTestCase{
          .test_name = "Int64UnsignedDivModLibcall",
          .function_name = "Int64UnsignedDivModLibcall",
          .original_c = R"(
u64 Int64UnsignedDivModLibcall(u64 num, u64 den) {
    u64 q;
    u64 r;
    if (den == 0ULL) {
        return num;
    }
    q = num / den;
    r = num % den;
    return q ^ (r << 8);
}
)",
      },
      RoundTripTestCase{
          .test_name = "Int64SignAndZeroExtendFrom32",
          .function_name = "Int64SignAndZeroExtendFrom32",
          .original_c = R"(
s64 Int64SignAndZeroExtendFrom32(s32 s, u32 u, s16 h) {
    s64 se = (s64)s;
    u64 ze = (u64)u;
    s64 he = (s64)h;
    return (se << 4) + (s64)ze - he;
}
)",
      },
      RoundTripTestCase{
          .test_name = "Int64FloatConversions",
          .function_name = "Int64FloatConversions",
          .original_c = R"(
s64 Int64FloatConversions(s64 ticks, f64 rate) {
    f64 scaled = (f64)ticks * rate;
    f32 approx = (f32)ticks * 0.5f;
    return (s64)scaled + (s64)approx;
}
)",
      },
      RoundTripTestCase{
          .test_name = "Int64StructArraySum",
          .function_name = "Int64StructArraySum",
          .original_c = R"(
s64 Int64StructArraySum(const s64* vals, s32 count, s64* out_max) {
    s64 sum = 0LL;
    s64 best = -9000000000000LL;
    s32 i;
    for (i = 0; i < count; i++) {
        s64 v = vals[i];
        sum += v;
        if (v > best) {
            best = v;
        }
    }
    if (out_max != 0) {
        *out_max = best;
    }
    return sum;
}
)",
      },
      RoundTripTestCase{
          .test_name = "PlainCharLoadPromoteAndCompare",
          .function_name = "PlainCharLoadPromoteAndCompare",
          .original_c = R"(
s32 PlainCharLoadPromoteAndCompare(const char* buf, s32 len, char limit) {
    s32 acc = 0;
    s32 i;
    for (i = 0; i < len; i++) {
        char c = buf[i];
        if (c > limit) {
            acc += (s32)c * 3;
        } else {
            acc -= (s32)c;
        }
    }
    return acc;
}
)",
      },
      // Category 2: C Bitfields (ZERO_EXTRACT / SIGN_EXTRACT, lwl/lwr)
      RoundTripTestCase{
          .test_name = "BitfieldUnsignedReadExtract",
          .function_name = "BitfieldUnsignedReadExtract",
          .original_c = R"(
struct InsnFields {
    u32 opcode : 6;
    u32 rs : 5;
    u32 rt : 5;
    u32 imm : 16;
};

u32 BitfieldUnsignedReadExtract(const struct InsnFields* f) {
    return (f->opcode << 16) + (f->rs * 33u) + f->rt + f->imm;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BitfieldSignedReadSignExtend",
          .function_name = "BitfieldSignedReadSignExtend",
          .original_c = R"(
struct DeltaVec {
    s32 dx : 10;
    s32 dy : 10;
    s32 dz : 12;
};

s32 BitfieldSignedReadSignExtend(const struct DeltaVec* v, s32 weight) {
    return (v->dx * weight) + (v->dy * 2) - v->dz;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BitfieldReadModifyWriteFlags",
          .function_name = "BitfieldReadModifyWriteFlags",
          .original_c = R"(
struct ChannelHeader {
    u32 active : 1;
    u32 mode : 3;
    u32 count : 12;
    u32 prio : 4;
    u32 reserved : 12;
};

u32 BitfieldReadModifyWriteFlags(struct ChannelHeader* ch, u32 new_mode, u32 step) {
    if (ch->active) {
        ch->count = ch->count + step;
        ch->mode = new_mode;
        if (ch->prio < 15u) {
            ch->prio = ch->prio + 1u;
        }
    } else {
        ch->active = 1u;
        ch->count = 1u;
    }
    return ch->count + (ch->prio << 12);
}
)",
      },
      RoundTripTestCase{
          .test_name = "BitfieldCrossByteUnalignedSpan",
          .function_name = "BitfieldCrossByteUnalignedSpan",
          .original_c = R"(
struct SpanRecord {
    u32 lead : 3;
    u32 payload : 19;
    s32 offset : 10;
};

s32 BitfieldCrossByteUnalignedSpan(struct SpanRecord* r, u32 add_payload, s32 bias) {
    u32 next_payload = (r->payload + add_payload) & 0x7ffffu;
    r->payload = next_payload;
    r->offset = r->offset + bias;
    return (s32)next_payload + r->offset + (s32)r->lead;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BitfieldSingleBitFlagPredicates",
          .function_name = "BitfieldSingleBitFlagPredicates",
          .original_c = R"(
struct FlagByte {
    u32 f0 : 1;
    u32 f1 : 1;
    u32 f2 : 1;
    u32 f3 : 1;
    u32 f4 : 1;
    u32 f5 : 1;
    u32 f6 : 1;
    u32 f7 : 1;
    u32 code : 24;
};

s32 BitfieldSingleBitFlagPredicates(struct FlagByte* fb) {
    s32 score = 0;
    if (fb->f0 && !fb->f1) {
        score += 10;
        fb->f2 = 1u;
    }
    if (fb->f3 || fb->f4) {
        score += 25;
        fb->f5 = 0u;
    }
    if (fb->f6 ^ fb->f7) {
        score += (s32)fb->code;
    }
    return score;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BitfieldMixedWidthPacketEncode",
          .function_name = "BitfieldMixedWidthPacketEncode",
          .original_c = R"(
struct AudioCmd {
    u32 cmd : 4;
    u32 voice : 5;
    s32 pan : 7;
    u32 pitch : 16;
    s32 gain : 11;
    u32 dry : 10;
    u32 wet : 11;
};

void BitfieldMixedWidthPacketEncode(struct AudioCmd* out, u32 cmd, u32 voice, s32 pan,
                                    u32 pitch, s32 gain) {
    out->cmd = cmd;
    out->voice = voice;
    out->pan = pan;
    out->pitch = pitch;
    out->gain = gain;
    out->dry = (gain > 0) ? (u32)gain : 0u;
    out->wet = (u32)(voice * 16u);
}
)",
      },
      RoundTripTestCase{
          .test_name = "BitfieldHalfwordBackedContainer",
          .function_name = "BitfieldHalfwordBackedContainer",
          .original_c = R"(
struct TileAttr {
    u16 pal : 4;
    u16 flip_x : 1;
    u16 flip_y : 1;
    s16 depth : 10;
    u16 tile_id;
};

s32 BitfieldHalfwordBackedContainer(struct TileAttr* t, s32 z_delta) {
    t->depth = (s16)(t->depth + z_delta);
    t->flip_x = !t->flip_x;
    return (s32)t->tile_id + ((s32)t->pal << 4) + (s32)t->depth;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BitfieldByteBackedStatus",
          .function_name = "BitfieldByteBackedStatus",
          .original_c = R"(
struct RegStatus8 {
    u8 ready : 1;
    u8 err : 2;
    u8 chan : 3;
    s8 trim : 2;
};

s32 BitfieldByteBackedStatus(struct RegStatus8* st, u8 new_chan) {
    if (!st->ready || st->err != 0u) {
        st->err = 0u;
        st->ready = 1u;
        return -1;
    }
    st->chan = new_chan;
    return (s32)st->chan * 8 + (s32)st->trim;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BitfieldArrayFilterAccumulate",
          .function_name = "BitfieldArrayFilterAccumulate",
          .original_c = R"(
struct ParticleSlot {
    u32 alive : 1;
    u32 group : 4;
    s32 vel : 13;
    u32 life : 14;
};

s32 BitfieldArrayFilterAccumulate(struct ParticleSlot* slots, s32 n, u32 target_group) {
    s32 sum_vel = 0;
    s32 i;
    for (i = 0; i < n; i++) {
        if (slots[i].alive && slots[i].group == target_group) {
            sum_vel += slots[i].vel;
            if (slots[i].life > 1u) {
                slots[i].life = slots[i].life - 1u;
            } else {
                slots[i].alive = 0u;
            }
        }
    }
    return sum_vel;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BitfieldPackedStructCopyModify",
          .function_name = "BitfieldPackedStructCopyModify",
          .original_c = R"(
struct PackedKey {
    u8 kind : 3;
    u8 bank : 5;
    u8 sub : 4;
    s8 adj : 4;
    u8 seq;
};

s32 BitfieldPackedStructCopyModify(struct PackedKey* dst, const struct PackedKey* src, u8 inc) {
    *dst = *src;
    dst->seq = (u8)(dst->seq + inc);
    dst->bank = (u8)(dst->bank ^ 3u);
    return (s32)dst->kind + (s32)dst->bank + (s32)dst->adj + (s32)dst->seq;
}
)",
      },
      // Category 3: union Types & Type Punning
      RoundTripTestCase{
          .test_name = "UnionFloatToU32RawBits",
          .function_name = "UnionFloatToU32RawBits",
          .original_c = R"(
union FloatBits {
    f32 f;
    u32 u;
};

s32 UnionFloatToU32RawBits(f32 x) {
    union FloatBits fb;
    u32 exp_bits;
    u32 mant_bits;
    fb.f = x;
    exp_bits = (fb.u >> 23) & 0xffu;
    mant_bits = fb.u & 0x7fffffu;
    return (s32)exp_bits - 127 + (mant_bits != 0u ? 1 : 0);
}
)",
      },
      RoundTripTestCase{
          .test_name = "UnionU32ToFloatScale",
          .function_name = "UnionU32ToFloatScale",
          .original_c = R"(
union BitsFloat {
    u32 u;
    f32 f;
};

f32 UnionU32ToFloatScale(f32 val, s32 exp_shift) {
    union BitsFloat bf;
    s32 biased;
    biased = (127 + exp_shift) & 0xff;
    bf.u = (u32)biased << 23;
    return val * bf.f;
}
)",
      },
      RoundTripTestCase{
          .test_name = "UnionDoubleSplitWords",
          .function_name = "UnionDoubleSplitWords",
          .original_c = R"(
union DoubleWords {
    f64 d;
    struct {
        u32 hi;
        u32 lo;
    } w;
};

u32 UnionDoubleSplitWords(f64 x, u32 clear_mask) {
    union DoubleWords dw;
    dw.d = x * 1.5;
    dw.w.lo = dw.w.lo & ~clear_mask;
    return dw.w.hi ^ dw.w.lo;
}
)",
      },
      RoundTripTestCase{
          .test_name = "UnionByteHalfWordView",
          .function_name = "UnionByteHalfWordView",
          .original_c = R"(
union LaneView {
    u32 word;
    u16 half[2];
    u8 byte[4];
};

u32 UnionByteHalfWordView(u8 b0, u8 b1, u16 h1) {
    union LaneView v;
    v.byte[0] = b0;
    v.byte[1] = b1;
    v.half[1] = h1;
    return v.word + (u32)v.half[0];
}
)",
      },
      RoundTripTestCase{
          .test_name = "UnionTaggedVariantEval",
          .function_name = "UnionTaggedVariantEval",
          .original_c = R"(
struct TaggedVal {
    s32 tag;
    union {
        s32 i_val;
        f32 f_val;
        struct {
            s16 lo;
            s16 hi;
        } pair;
    } data;
};

s32 UnionTaggedVariantEval(const struct TaggedVal* tv, s32 scale) {
    if (tv->tag == 0) {
        return tv->data.i_val * scale;
    }
    if (tv->tag == 1) {
        return (s32)(tv->data.f_val * (f32)scale);
    }
    return ((s32)tv->data.pair.lo + (s32)tv->data.pair.hi) * scale;
}
)",
      },
      RoundTripTestCase{
          .test_name = "UnionSubwordOverwriteModify",
          .function_name = "UnionSubwordOverwriteModify",
          .original_c = R"(
union RegCell {
    u32 full;
    u16 h[2];
    u8 b[4];
};

u32 UnionSubwordOverwriteModify(u32 init, const u8* patches, s32 count) {
    union RegCell cell;
    s32 i;
    cell.full = init;
    for (i = 0; i < count; i++) {
        cell.b[i & 3] = (u8)(cell.b[i & 3] ^ patches[i]);
        cell.h[1] = (u16)(cell.h[1] + 3u);
    }
    return cell.full;
}
)",
      },
      // Category 4: By-Value struct Args, struct Returns (struct_value_rtx), & Stack Locals
      RoundTripTestCase{
          .test_name = "StructByVal1ByteArg",
          .function_name = "StructByVal1ByteArg",
          .original_c = R"(
typedef struct {
    u8 val;
} Tiny1;

s32 StructByVal1ByteArg(Tiny1 a, s32 scale) {
    return (s32)a.val * scale + 7;
}
)",
      },
      RoundTripTestCase{
          .test_name = "StructByVal2ByteArg",
          .function_name = "StructByVal2ByteArg",
          .original_c = R"(
typedef struct {
    u8 hi;
    s8 lo;
} Tiny2;

s32 StructByVal2ByteArg(Tiny2 a, Tiny2 b) {
    s32 sum_hi = (s32)a.hi + (s32)b.hi;
    s32 diff_lo = (s32)a.lo - (s32)b.lo;
    return (sum_hi << 4) + diff_lo;
}
)",
      },
      RoundTripTestCase{
          .test_name = "StructByVal3ByteArg",
          .function_name = "StructByVal3ByteArg",
          .original_c = R"(
typedef struct {
    u8 r;
    u8 g;
    u8 b;
} Color3;

s32 StructByVal3ByteArg(Color3 c, s32 weight) {
    return ((s32)c.r * 3 + (s32)c.g * 6 + (s32)c.b) * weight;
}
)",
      },
      RoundTripTestCase{
          .test_name = "StructByVal8ByteTwoWords",
          .function_name = "StructByVal8ByteTwoWords",
          .original_c = R"(
typedef struct {
    s32 x;
    s32 y;
} Vec2i;

s32 StructByVal8ByteTwoWords(Vec2i a, Vec2i b) {
    return (a.x * b.x) + (a.y * b.y);
}
)",
      },
      RoundTripTestCase{
          .test_name = "StructByVal20ByteStraddlingStack",
          .function_name = "StructByVal20ByteStraddlingStack",
          .original_c = R"(
typedef struct {
    s32 v[5];
} Vec5i;

s32 StructByVal20ByteStraddlingStack(s32 bias, Vec5i item) {
    return bias + item.v[0] + item.v[1] * 2 + item.v[2] * 3 + item.v[3] * 4 + item.v[4] * 5;
}
)",
      },
      RoundTripTestCase{
          .test_name = "StructByValFloatVec3",
          .function_name = "StructByValFloatVec3",
          .original_c = R"(
typedef struct {
    f32 x;
    f32 y;
    f32 z;
} Vec3f;

f32 StructByValFloatVec3(Vec3f a, Vec3f b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
)",
      },
      RoundTripTestCase{
          .test_name = "StructReturnVec2iByValue",
          .function_name = "StructReturnVec2iByValue",
          .original_c = R"(
typedef struct {
    s32 x;
    s32 y;
} Pair2i;

Pair2i StructReturnVec2iByValue(s32 x, s32 y, s32 scale) {
    Pair2i out;
    out.x = x * scale + y;
    out.y = y * scale - x;
    return out;
}
)",
      },
      RoundTripTestCase{
          .test_name = "StructReturnMat2x2ByValue",
          .function_name = "StructReturnMat2x2ByValue",
          .original_c = R"(
typedef struct {
    f32 m00;
    f32 m01;
    f32 m10;
    f32 m11;
} Mat2x2;

Mat2x2 StructReturnMat2x2ByValue(const Mat2x2* a, const Mat2x2* b) {
    Mat2x2 r;
    r.m00 = a->m00 * b->m00 + a->m01 * b->m10;
    r.m01 = a->m00 * b->m01 + a->m01 * b->m11;
    r.m10 = a->m10 * b->m00 + a->m11 * b->m10;
    r.m11 = a->m10 * b->m01 + a->m11 * b->m11;
    return r;
}
)",
      },
      RoundTripTestCase{
          .test_name = "StructReturnSmall2ByteAndByValArg",
          .function_name = "StructReturnSmall2ByteAndByValArg",
          .original_c = R"(
typedef struct {
    u8 lo;
    u8 hi;
} BytePair;

BytePair StructReturnSmall2ByteAndByValArg(BytePair in, u8 step) {
    BytePair res;
    res.lo = (u8)(in.lo + step);
    res.hi = (u8)(in.hi ^ step);
    return res;
}
)",
      },
      RoundTripTestCase{
          .test_name = "StructCallerConsumingReturnedStruct",
          .function_name = "StructCallerConsumingReturnedStruct",
          .original_c = R"(
typedef struct {
    s32 px;
    s32 py;
    s32 pz;
} Pos3i;

extern Pos3i FetchEntityPos(s32 entity_id);

s32 StructCallerConsumingReturnedStruct(s32 id_a, s32 id_b) {
    Pos3i a = FetchEntityPos(id_a);
    Pos3i b = FetchEntityPos(id_b);
    return (a.px - b.px) + (a.py - b.py) + (a.pz - b.pz);
}
)",
      },
      RoundTripTestCase{
          .test_name = "StackLocalArrayHistogram",
          .function_name = "StackLocalArrayHistogram",
          .original_c = R"(
s32 StackLocalArrayHistogram(const u8* samples, s32 len) {
    s32 hist[16];
    s32 i;
    s32 best_idx = 0;
    for (i = 0; i < 16; i++) {
        hist[i] = 0;
    }
    for (i = 0; i < len; i++) {
        u32 bucket = (u32)samples[i] & 15u;
        hist[bucket] += 1;
    }
    for (i = 1; i < 16; i++) {
        if (hist[i] > hist[best_idx]) {
            best_idx = i;
        }
    }
    return (best_idx << 16) | hist[best_idx];
}
)",
      },
      RoundTripTestCase{
          .test_name = "StackLocalNestedStructAddressTaken",
          .function_name = "StackLocalNestedStructAddressTaken",
          .original_c = R"(
struct PacketBounds {
    s16 min_x;
    s16 max_x;
};

struct LocalFrameDesc {
    s32 magic;
    struct PacketBounds bounds;
    s32 flags;
};

extern s32 PopulateFrameDesc(struct LocalFrameDesc* desc, s32 seq);

s32 StackLocalNestedStructAddressTaken(s32 seq, s16 pad) {
    struct LocalFrameDesc desc;
    s32 rc;
    desc.magic = 0x1234;
    desc.bounds.min_x = (s16)(-pad);
    desc.bounds.max_x = pad;
    desc.flags = seq & 7;
    rc = PopulateFrameDesc(&desc, seq);
    return rc + desc.flags + (s32)desc.bounds.max_x - (s32)desc.bounds.min_x;
}
)",
      },
      // Category 5: High Register Pressure Forcing Real reload Spills & caller-save.c Saves
      RoundTripTestCase{
          .test_name = "HighPressureGpr16LiveLeaf",
          .function_name = "HighPressureGpr16LiveLeaf",
          .original_c = R"(
s32 HighPressureGpr16LiveLeaf(const s32* v, s32* out) {
    s32 a0 = v[0] + 1;
    s32 a1 = v[1] + 3;
    s32 a2 = v[2] ^ 5;
    s32 a3 = v[3] - 7;
    s32 a4 = v[4] + 11;
    s32 a5 = v[5] ^ 13;
    s32 a6 = v[6] - 17;
    s32 a7 = v[7] + 19;
    s32 b0 = v[8] ^ 23;
    s32 b1 = v[9] + 29;
    s32 b2 = v[10] - 31;
    s32 b3 = v[11] ^ 37;
    s32 b4 = v[12] + 41;
    s32 b5 = v[13] - 43;
    s32 b6 = v[14] ^ 47;
    s32 b7 = v[15] + 53;
    s32 m0 = (a0 ^ b7) + (a1 ^ b6) + (a2 ^ b5) + (a3 ^ b4);
    s32 m1 = (a4 ^ b3) + (a5 ^ b2) + (a6 ^ b1) + (a7 ^ b0);
    out[0] = (a0 + b0) ^ (a4 + b4) ^ m1;
    out[1] = (a1 + b1) ^ (a5 + b5) ^ m0;
    out[2] = (a2 + b2) ^ (a6 + b6) + (a3 - b3) + (a7 - b7);
    return m0 + m1 + a0 + a7 + b0 + b7;
}
)",
      },
      RoundTripTestCase{
          .test_name = "HighPressureGpr20LiveMatrixStencil",
          .function_name = "HighPressureGpr20LiveMatrixStencil",
          .original_c = R"(
s32 HighPressureGpr20LiveMatrixStencil(const s32* p, s32 stride) {
    const s32* r0 = p;
    const s32* r1 = p + stride;
    const s32* r2 = r1 + stride;
    const s32* r3 = r2 + stride;
    s32 x00 = r0[0] + 1, x01 = r0[1] + 2, x02 = r0[2] + 3, x03 = r0[3] + 4, x04 = r0[4] + 5;
    s32 x10 = r1[0] ^ 6, x11 = r1[1] ^ 7, x12 = r1[2] ^ 8, x13 = r1[3] ^ 9, x14 = r1[4] ^ 10;
    s32 x20 = r2[0] - 11, x21 = r2[1] - 12, x22 = r2[2] - 13, x23 = r2[3] - 14, x24 = r2[4] - 15;
    s32 x30 = r3[0] + 16, x31 = r3[1] + 17, x32 = r3[2] + 18, x33 = r3[3] + 19, x34 = r3[4] + 20;
    s32 d0 = (x00 ^ x34) + (x01 ^ x33) + (x02 ^ x32) + (x03 ^ x31) + (x04 ^ x30);
    s32 d1 = (x10 ^ x24) + (x11 ^ x23) + (x12 ^ x22) + (x13 ^ x21) + (x14 ^ x20);
    s32 c0 = (x00 + x10 + x20 + x30) ^ (x04 + x14 + x24 + x34);
    s32 c1 = (x01 + x11 + x21 + x31) ^ (x03 + x13 + x23 + x33);
    s32 c2 = (x02 - x12) + (x22 - x32);
    return d0 + d1 + c0 + c1 + c2;
}
)",
      },
      RoundTripTestCase{
          .test_name = "HighPressureGpr14LiveAcrossTwoCalls",
          .function_name = "HighPressureGpr14LiveAcrossTwoCalls",
          .original_c = R"(
extern s32 TransformStage(s32 x, s32 y);

s32 HighPressureGpr14LiveAcrossTwoCalls(const s32* in) {
    s32 v0 = in[0] + 3;
    s32 v1 = in[1] ^ 5;
    s32 v2 = in[2] - 7;
    s32 v3 = in[3] + 11;
    s32 v4 = in[4] ^ 13;
    s32 v5 = in[5] - 17;
    s32 v6 = in[6] + 19;
    s32 v7 = in[7] ^ 23;
    s32 v8 = in[8] - 29;
    s32 v9 = in[9] + 31;
    s32 v10 = in[10] ^ 37;
    s32 v11 = in[11] - 41;
    s32 v12 = in[12] + 43;
    s32 v13 = in[13] ^ 47;
    s32 c1 = TransformStage(v0 + v7, v1 + v8);
    s32 c2 = TransformStage(c1 ^ v2, v3 + v9);
    return c1 + c2 + (v0 ^ v13) + (v1 ^ v12) + (v2 ^ v11) + (v3 ^ v10) +
           (v4 ^ v9) + (v5 ^ v8) + (v6 ^ v7);
}
)",
      },
      RoundTripTestCase{
          .test_name = "HighPressureGpr18LiveInLoopWithCall",
          .function_name = "HighPressureGpr18LiveInLoopWithCall",
          .original_c = R"(
extern s32 SampleProbe(s32 iter, s32 acc);

s32 HighPressureGpr18LiveInLoopWithCall(const s32* base, s32 steps) {
    s32 k0 = base[0], k1 = base[1], k2 = base[2], k3 = base[3], k4 = base[4], k5 = base[5];
    s32 a0 = 1, a1 = 2, a2 = 3, a3 = 4, a4 = 5, a5 = 6;
    s32 b0 = 7, b1 = 8, b2 = 9, b3 = 10, b4 = 11, b5 = 12;
    s32 i;
    for (i = 0; i < steps; i++) {
        s32 p = SampleProbe(i, a0 + b5);
        a0 = (a0 + k0) ^ p;
        a1 = (a1 + k1) + a0;
        a2 = (a2 ^ k2) + a1;
        a3 = (a3 + k3) ^ a2;
        a4 = (a4 - k4) + a3;
        a5 = (a5 + k5) ^ a4;
        b0 = (b0 ^ a5) + k5;
        b1 = (b1 + b0) ^ k4;
        b2 = (b2 - b1) + k3;
        b3 = (b3 ^ b2) + k2;
        b4 = (b4 + b3) ^ k1;
        b5 = (b5 - b4) + k0;
    }
    return a0 + a1 + a2 + a3 + a4 + a5 + b0 + b1 + b2 + b3 + b4 + b5;
}
)",
      },
      RoundTripTestCase{
          .test_name = "HighPressureFpr10SingleFloatLiveLeaf",
          .function_name = "HighPressureFpr10SingleFloatLiveLeaf",
          .original_c = R"(
f32 HighPressureFpr10SingleFloatLiveLeaf(const f32* f, f32* out) {
    f32 x0 = f[0] * 1.25f + 0.5f;
    f32 x1 = f[1] * 1.5f - 0.25f;
    f32 x2 = f[2] * 0.75f + 1.0f;
    f32 x3 = f[3] * 2.0f - 1.5f;
    f32 x4 = f[4] + x0 * 0.125f;
    f32 x5 = f[5] - x1 * 0.125f;
    f32 x6 = f[6] + x2 * 0.25f;
    f32 x7 = f[7] - x3 * 0.25f;
    f32 x8 = f[8] * x4 + x5;
    f32 x9 = f[9] * x6 - x7;
    f32 cross = (x0 * x9) + (x1 * x8) + (x2 * x7) + (x3 * x6) + (x4 * x5);
    out[0] = (x0 + x5) * (x1 + x6) + (x2 + x7) * (x3 + x8);
    out[1] = (x4 - x9) + (x0 - x8) + (x1 - x7);
    return cross + x0 + x9;
}
)",
      },
      RoundTripTestCase{
          .test_name = "HighPressureFpr10DoubleFloatLiveLeaf",
          .function_name = "HighPressureFpr10DoubleFloatLiveLeaf",
          .original_c = R"(
f64 HighPressureFpr10DoubleFloatLiveLeaf(const f64* d, f64* out) {
    f64 d0 = d[0] + 1.5;
    f64 d1 = d[1] - 0.5;
    f64 d2 = d[2] * 2.25;
    f64 d3 = d[3] * 0.75;
    f64 d4 = d[4] + d0 * 0.5;
    f64 d5 = d[5] - d1 * 0.5;
    f64 d6 = d[6] + d2 * 0.25;
    f64 d7 = d[7] - d3 * 0.25;
    f64 d8 = d[8] * d4 + d5;
    f64 d9 = d[9] * d6 - d7;
    f64 mix = (d0 * d9) + (d1 * d8) + (d2 * d7) + (d3 * d6) + (d4 * d5);
    out[0] = (d0 + d4 + d8) - (d1 + d5 + d9);
    out[1] = (d2 + d6) * (d3 + d7);
    return mix;
}
)",
      },
      RoundTripTestCase{
          .test_name = "HighPressureFpr8LiveAcrossCalls",
          .function_name = "HighPressureFpr8LiveAcrossCalls",
          .original_c = R"(
extern f32 EvalSplineNode(f32 t, s32 idx);

f32 HighPressureFpr8LiveAcrossCalls(const f32* knots, f32 t) {
    f32 k0 = knots[0] + t;
    f32 k1 = knots[1] - t;
    f32 k2 = knots[2] * t;
    f32 k3 = knots[3] + 0.5f;
    f32 k4 = knots[4] - 0.25f;
    f32 k5 = knots[5] * 1.5f;
    f32 k6 = knots[6] + k0;
    f32 k7 = knots[7] + k1;
    f32 s0 = EvalSplineNode(k0 + k7, 0);
    f32 s1 = EvalSplineNode(s0 + k2, 1);
    return s0 * (k0 + k4) + s1 * (k1 + k5) + (k2 * k6) + (k3 * k7);
}
)",
      },
      RoundTripTestCase{
          .test_name = "HighPressureMixedGprAndFprAcrossCalls",
          .function_name = "HighPressureMixedGprAndFprAcrossCalls",
          .original_c = R"(
extern f32 StepPhysicsAxis(s32 id, f32 pos, f32 vel);

f32 HighPressureMixedGprAndFprAcrossCalls(const s32* ids, const f32* pv) {
    s32 i0 = ids[0] + 1, i1 = ids[1] + 2, i2 = ids[2] + 3, i3 = ids[3] + 4;
    s32 i4 = ids[4] ^ 5, i5 = ids[5] ^ 6, i6 = ids[6] ^ 7, i7 = ids[7] ^ 8;
    s32 i8 = ids[8] - 9, i9 = ids[9] - 10, i10 = ids[10] + 11, i11 = ids[11] + 12;
    f32 f0 = pv[0] + 1.0f, f1 = pv[1] - 1.0f, f2 = pv[2] * 2.0f, f3 = pv[3] * 0.5f;
    f32 f4 = pv[4] + f0, f5 = pv[5] + f1, f6 = pv[6] + f2, f7 = pv[7] + f3;
    f32 r0 = StepPhysicsAxis(i0 + i11, f0, f7);
    f32 r1 = StepPhysicsAxis(i1 + i10, r0 + f1, f6);
    s32 tag = (i0 ^ i6) + (i1 ^ i7) + (i2 ^ i8) + (i3 ^ i9) + (i4 ^ i10) + (i5 ^ i11);
    return r0 + r1 + (f2 * f5) + (f3 * f4) + (f32)tag;
}
)",
      },
      RoundTripTestCase{
          .test_name = "HighPressureSpillsPlusLocalStackArray",
          .function_name = "HighPressureSpillsPlusLocalStackArray",
          .original_c = R"(
extern void PermuteScratch8(s32* buf, s32 seed);

s32 HighPressureSpillsPlusLocalStackArray(const s32* src, s32 seed) {
    s32 buf[8];
    s32 s0 = src[0] + 1, s1 = src[1] + 2, s2 = src[2] + 3, s3 = src[3] + 4;
    s32 s4 = src[4] ^ 5, s5 = src[5] ^ 6, s6 = src[6] ^ 7, s7 = src[7] ^ 8;
    s32 s8 = src[8] - 9, s9 = src[9] - 10, s10 = src[10] + 11, s11 = src[11] + 12;
    s32 s12 = src[12] ^ 13, s13 = src[13] ^ 14;
    buf[0] = s0;
    buf[1] = s1;
    buf[2] = s2;
    buf[3] = s3;
    buf[4] = s4;
    buf[5] = s5;
    buf[6] = s6;
    buf[7] = s7;
    PermuteScratch8(buf, seed + s13);
    return (buf[0] ^ s13) + (buf[1] ^ s12) + (buf[2] ^ s11) + (buf[3] ^ s10) +
           (buf[4] ^ s9) + (buf[5] ^ s8) + (buf[6] + s7 + s0) + (buf[7] + s6 + s1) +
           s2 + s3 + s4 + s5;
}
)",
      },
      RoundTripTestCase{
          .test_name = "HighPressureSpillsPlus8OutgoingArgs",
          .function_name = "HighPressureSpillsPlus8OutgoingArgs",
          .original_c = R"(
extern s32 Dispatch8Args(s32 a0, s32 a1, s32 a2, s32 a3, s32 a4, s32 a5, s32 a6, s32 a7);

s32 HighPressureSpillsPlus8OutgoingArgs(const s32* in) {
    s32 x0 = in[0] + 10, x1 = in[1] + 20, x2 = in[2] + 30, x3 = in[3] + 40;
    s32 x4 = in[4] ^ 15, x5 = in[5] ^ 25, x6 = in[6] ^ 35, x7 = in[7] ^ 45;
    s32 x8 = in[8] - 5, x9 = in[9] - 15, x10 = in[10] - 25, x11 = in[11] - 35;
    s32 x12 = in[12] + 99, x13 = in[13] ^ 77;
    s32 res1 = Dispatch8Args(x0, x1, x2, x3, x4, x5, x6, x7);
    s32 res2 = Dispatch8Args(x13, x12, x11, x10, x9, x8, res1, x0 + x7);
    return res1 + res2 + (x1 ^ x12) + (x2 ^ x11) + (x3 ^ x10) + (x4 ^ x9) + (x5 ^ x8) + x6 + x13;
}
)",
      },
      RoundTripTestCase{
          .test_name = "HighPressureSpillsPlusMixedFpStackArgs",
          .function_name = "HighPressureSpillsPlusMixedFpStackArgs",
          .original_c = R"(
extern f64 BlendMixed7Args(s32 tag, f64 a, s32 mode, f64 b, s32 mask, f64 c, s32 bias);

f64 HighPressureSpillsPlusMixedFpStackArgs(const s32* iv, const f64* dv) {
    s32 i0 = iv[0] + 1, i1 = iv[1] + 2, i2 = iv[2] + 3, i3 = iv[3] + 4;
    s32 i4 = iv[4] ^ 5, i5 = iv[5] ^ 6, i6 = iv[6] ^ 7, i7 = iv[7] ^ 8;
    s32 i8 = iv[8] - 9, i9 = iv[9] - 10, i10 = iv[10] + 11, i11 = iv[11] + 12;
    f64 d0 = dv[0] + 1.0, d1 = dv[1] * 2.0, d2 = dv[2] - 0.5;
    f64 d3 = dv[3] + d0, d4 = dv[4] + d1, d5 = dv[5] + d2;
    f64 call_out = BlendMixed7Args(i0 + i11, d0, i1 + i10, d1, i2 + i9, d2, i3 + i8);
    s32 tail = (i4 ^ i7) + (i5 ^ i6) + i0 + i1 + i2 + i3 + i8 + i9 + i10 + i11;
    return call_out + d3 * d5 - d4 + (f64)tail;
}
)",
      },
      RoundTripTestCase{
          .test_name = "HighPressureDiamondBranchesWithLiveValues",
          .function_name = "HighPressureDiamondBranchesWithLiveValues",
          .original_c = R"(
extern s32 BranchHook(s32 v);

s32 HighPressureDiamondBranchesWithLiveValues(const s32* p, s32 sel) {
    s32 r0 = p[0] + 1, r1 = p[1] + 2, r2 = p[2] + 3, r3 = p[3] + 4;
    s32 r4 = p[4] ^ 5, r5 = p[5] ^ 6, r6 = p[6] ^ 7, r7 = p[7] ^ 8;
    s32 r8 = p[8] - 9, r9 = p[9] - 10, r10 = p[10] + 11, r11 = p[11] + 12;
    s32 r12 = p[12] ^ 13, r13 = p[13] ^ 14, r14 = p[14] + 15, r15 = p[15] + 16;
    s32 mid;
    if (sel > 0) {
        mid = BranchHook(r0 + r15) + (r1 ^ r14) - (r2 + r13);
    } else if (sel < 0) {
        mid = BranchHook(r3 ^ r12) - (r4 + r11) + (r5 ^ r10);
    } else {
        mid = (r6 + r9) ^ (r7 + r8);
    }
    return mid + (r0 ^ r8) + (r1 ^ r9) + (r2 ^ r10) + (r3 ^ r11) +
           (r4 ^ r12) + (r5 ^ r13) + (r6 ^ r14) + (r7 ^ r15);
}
)",
      },
      // Category 6: Variadic Functions (... / __builtin_next_arg without #defines)
      RoundTripTestCase{
          .test_name = "VariadicSumCountedInts",
          .function_name = "VariadicSumCountedInts",
          .original_c = R"(
s32 VariadicSumCountedInts(s32 count, ...) {
    char* ap = (char*)__builtin_next_arg(count);
    s32 total = 0;
    s32 i;
    for (i = 0; i < count; i++) {
        s32 v;
        ap = (char*)(((s32)ap + 3) & -4);
        v = *(s32*)(void*)ap;
        ap += 4;
        total += v;
    }
    return total;
}
)",
      },
      RoundTripTestCase{
          .test_name = "VariadicWeightedPairAccum",
          .function_name = "VariadicWeightedPairAccum",
          .original_c = R"(
s32 VariadicWeightedPairAccum(s32 base, s32 pairs, ...) {
    char* ap = (char*)__builtin_next_arg(pairs);
    s32 acc = base;
    s32 i;
    for (i = 0; i < pairs; i++) {
        s32 weight;
        s32 sample;
        ap = (char*)(((s32)ap + 3) & -4);
        weight = *(s32*)(void*)ap;
        ap += 4;
        ap = (char*)(((s32)ap + 3) & -4);
        sample = *(s32*)(void*)ap;
        ap += 4;
        acc += weight * sample;
    }
    return acc;
}
)",
      },
      RoundTripTestCase{
          .test_name = "VariadicTaggedMixedIntAndDouble",
          .function_name = "VariadicTaggedMixedIntAndDouble",
          .original_c = R"(
s32 VariadicTaggedMixedIntAndDouble(u32 type_mask, s32 count, ...) {
    char* ap = (char*)__builtin_next_arg(count);
    s32 sum = 0;
    s32 i;
    for (i = 0; i < count; i++) {
        if ((type_mask >> i) & 1u) {
            f64 dv;
            ap = (char*)(((s32)ap + 7) & -8);
            dv = *(f64*)(void*)ap;
            ap += 8;
            sum += (s32)(dv * 10.0);
        } else {
            s32 iv;
            ap = (char*)(((s32)ap + 3) & -4);
            iv = *(s32*)(void*)ap;
            ap += 4;
            sum += iv;
        }
    }
    return sum;
}
)",
      },
      RoundTripTestCase{
          .test_name = "VariadicFormatDispatchToSink",
          .function_name = "VariadicFormatDispatchToSink",
          .original_c = R"(
extern void EmitFormattedField(s32 spec, s32 val);

s32 VariadicFormatDispatchToSink(const char* fmt, ...) {
    char* ap = (char*)__builtin_next_arg(fmt);
    s32 emitted = 0;
    while (*fmt != 0) {
        char ch = *fmt++;
        if (ch == 'd' || ch == 'x') {
            s32 arg_val;
            ap = (char*)(((s32)ap + 3) & -4);
            arg_val = *(s32*)(void*)ap;
            ap += 4;
            EmitFormattedField((s32)ch, arg_val);
            emitted += 1;
        }
    }
    return emitted;
}
)",
      },
      RoundTripTestCase{
          .test_name = "VariadicCallerManyArguments",
          .function_name = "VariadicCallerManyArguments",
          .original_c = R"(
extern s32 FormatPacketSink(s32 channel, s32 tag, ...);

s32 VariadicCallerManyArguments(s32 a, s32 b, s32 c) {
    s32 r1 = FormatPacketSink(1, 10, a, b);
    s32 r2 = FormatPacketSink(2, 20, a + 1, b + 2, c + 3, a ^ b, b ^ c, 99);
    return r1 + r2;
}
)",
      },
      // Category 7: volatile Loads, Stores, Locals, & MMIO Structs
      RoundTripTestCase{
          .test_name = "VolatileMmioPollAndAck",
          .function_name = "VolatileMmioPollAndAck",
          .original_c = R"(
s32 VolatileMmioPollAndAck(volatile u32* status_reg, volatile u32* ack_reg, u32 busy_mask,
                           s32 max_spins) {
    s32 spins = 0;
    while ((*status_reg & busy_mask) != 0u) {
        spins += 1;
        if (spins >= max_spins) {
            return -1;
        }
    }
    *ack_reg = busy_mask | 1u;
    return spins;
}
)",
      },
      RoundTripTestCase{
          .test_name = "VolatileSubwordByteHalfwordAccess",
          .function_name = "VolatileSubwordByteHalfwordAccess",
          .original_c = R"(
u32 VolatileSubwordByteHalfwordAccess(volatile u8* port8, volatile u16* port16, u8 cmd) {
    u8 s0;
    u16 h0;
    *port8 = cmd;
    s0 = *port8;
    *port16 = (u16)(((u16)s0 << 8) | 0x5au);
    h0 = *port16;
    return ((u32)h0 << 4) ^ (u32)s0;
}
)",
      },
      RoundTripTestCase{
          .test_name = "VolatileStructHardwareRegs",
          .function_name = "VolatileStructHardwareRegs",
          .original_c = R"(
struct PiDmaHw {
    volatile u32 dram_addr;
    volatile u32 cart_addr;
    volatile u32 rd_len;
    volatile u32 wr_len;
    volatile u32 status;
};

u32 VolatileStructHardwareRegs(struct PiDmaHw* hw, u32 dram, u32 cart, u32 len) {
    while ((hw->status & 3u) != 0u) {
    }
    hw->dram_addr = dram & 0x00ffffffu;
    hw->cart_addr = cart;
    hw->wr_len = len - 1u;
    return hw->status;
}
)",
      },
      RoundTripTestCase{
          .test_name = "VolatileStackLocalAcrossCall",
          .function_name = "VolatileStackLocalAcrossCall",
          .original_c = R"(
extern s32 TriggerStep(s32 code);

s32 VolatileStackLocalAcrossCall(s32 seed) {
    volatile s32 checkpoint = seed + 4;
    s32 r = TriggerStep(checkpoint);
    checkpoint = checkpoint + r;
    checkpoint = checkpoint ^ 0x55;
    return checkpoint;
}
)",
      },
      RoundTripTestCase{
          .test_name = "VolatileBitmaskReadModifyWrite",
          .function_name = "VolatileBitmaskReadModifyWrite",
          .original_c = R"(
u32 VolatileBitmaskReadModifyWrite(volatile u32* ctrl, u32 set_bits, u32 clr_bits) {
    *ctrl = *ctrl | set_bits;
    *ctrl = *ctrl & ~clr_bits;
    *ctrl = *ctrl ^ 0x00000080u;
    return *ctrl;
}
)",
      },
      RoundTripTestCase{
          .test_name = "VolatileFloatSensorSample",
          .function_name = "VolatileFloatSensorSample",
          .original_c = R"(
f32 VolatileFloatSensorSample(const volatile f32* adc_a, const volatile f32* adc_b,
                              volatile f32* dac_out) {
    f32 a = *adc_a;
    f32 b = *adc_b;
    f32 avg = (a + b) * 0.5f;
    *dac_out = avg;
    return avg + *adc_a;
}
)",
      },
      // Category 8: String Literals ("..." in .rodata / .rdata / .sdata)
      RoundTripTestCase{
          .test_name = "StringLiteralPassToLogger",
          .function_name = "StringLiteralPassToLogger",
          .original_c = R"(
extern s32 WriteBootTrace(const char* tag, const char* detail, s32 code);

s32 StringLiteralPassToLogger(s32 status_code) {
    if (status_code == 0) {
        return WriteBootTrace("OK", "AUDIO_DMA_READY_COMPLETE", 0);
    }
    return WriteBootTrace("ERR", "AUDIO_DMA_TIMEOUT_FAILURE", status_code);
}
)",
      },
      RoundTripTestCase{
          .test_name = "StringLiteralTableSelectByIndex",
          .function_name = "StringLiteralTableSelectByIndex",
          .original_c = R"(
s32 StringLiteralTableSelectByIndex(s32 mode) {
    const char* label;
    s32 hash = 0;
    if (mode == 0) {
        label = "IDLE";
    } else if (mode == 1) {
        label = "ACTIVE_RUN";
    } else if (mode == 2) {
        label = "SUSPENDED_WAIT";
    } else {
        label = "ERR_OVERRUN_STATE";
    }
    while (*label != 0) {
        hash = (hash * 31) + (u8)(*label);
        label++;
    }
    return hash;
}
)",
      },
      RoundTripTestCase{
          .test_name = "StringLiteralInlinePrefixMatch",
          .function_name = "StringLiteralInlinePrefixMatch",
          .original_c = R"(
s32 StringLiteralInlinePrefixMatch(const char* header) {
    const char* magic = "N64_SAVE_SLOT_V2";
    s32 idx = 0;
    while (magic[idx] != 0) {
        if (header[idx] != magic[idx]) {
            return -idx - 1;
        }
        idx++;
    }
    return idx;
}
)",
      },
      RoundTripTestCase{
          .test_name = "StringLiteralCopyWithBounds",
          .function_name = "StringLiteralCopyWithBounds",
          .original_c = R"(
s32 StringLiteralCopyWithBounds(char* dst, s32 capacity, s32 alt) {
    const char* src = alt ? "FALLBACK_PROFILE_NAME" : "DEFAULT";
    s32 i = 0;
    if (capacity <= 0) {
        return 0;
    }
    while (i + 1 < capacity && src[i] != 0) {
        dst[i] = src[i];
        i++;
    }
    dst[i] = 0;
    return i;
}
)",
      },
      RoundTripTestCase{
          .test_name = "StringLiteralShortVsLongPair",
          .function_name = "StringLiteralShortVsLongPair",
          .original_c = R"(
extern s32 RegisterAssetKey(const char* short_ns, const char* full_path);

s32 StringLiteralShortVsLongPair(s32 bank) {
    if (bank < 4) {
        return RegisterAssetKey("BGM", "banks/sequence/castle_courtyard_theme");
    }
    return RegisterAssetKey("SFX", "banks/effects/player_footstep_stone");
}
)",
      },
      RoundTripTestCase{
          .test_name = "StringLiteralSwitchNameChecksum",
          .function_name = "StringLiteralSwitchNameChecksum",
          .original_c = R"(
u32 StringLiteralSwitchNameChecksum(s32 op) {
    const char* name;
    u32 sum = 2166136261u;
    switch (op) {
        case 0: name = "NOP"; break;
        case 1: name = "LOAD_VERTEX_BATCH"; break;
        case 2: name = "CULL_DISPLAY_LIST"; break;
        case 3: name = "SET_COMBINE_MODE"; break;
        case 4: name = "SYNC_PIPE"; break;
        default: name = "UNKNOWN_GFX_OPCODE"; break;
    }
    while (*name != 0) {
        sum = (sum ^ (u8)(*name)) * 16777619u;
        name++;
    }
    return sum;
}
)",
      },
      // Category 9: static Module-Internal Globals & Small-Data (-G 8 R_MIPS_GPREL16) Globals
      RoundTripTestCase{
          .test_name = "StaticBssScalarCounterStep",
          .function_name = "StaticBssScalarCounterStep",
          .original_c = R"(
static s32 s_tick_counter;
static s32 s_wrap_count;

s32 StaticBssScalarCounterStep(s32 delta, s32 period) {
    s_tick_counter += delta;
    if (s_tick_counter >= period) {
        s_tick_counter -= period;
        s_wrap_count += 1;
    }
    return (s_wrap_count << 16) ^ s_tick_counter;
}
)",
      },
      RoundTripTestCase{
          .test_name = "StaticDataInitializedScalars",
          .function_name = "StaticDataInitializedScalars",
          .original_c = R"(
static s32 s_rng_state = 0x13572468;
static s16 s_gain_bias = -24;

s32 StaticDataInitializedScalars(s32 input) {
    s_rng_state = (s_rng_state * 1103515245) + 12345;
    s_gain_bias = (s16)(s_gain_bias + (input & 7));
    return ((s_rng_state >> 16) & 0x7fff) + (s32)s_gain_bias;
}
)",
      },
      RoundTripTestCase{
          .test_name = "StaticRodataConstLookupTable",
          .function_name = "StaticRodataConstLookupTable",
          .original_c = R"(
static const s16 kAttenuationLut[12] = {
    1024, 960, 896, 820, 740, 650, 560, 470, 380, 290, 190, 96
};

s32 StaticRodataConstLookupTable(s32 dist_idx, s32 base_vol) {
    s32 clamped = dist_idx;
    if (clamped < 0) {
        clamped = 0;
    } else if (clamped > 11) {
        clamped = 11;
    }
    return (base_vol * (s32)kAttenuationLut[clamped]) >> 10;
}
)",
      },
      RoundTripTestCase{
          .test_name = "StaticStructModuleStateUpdate",
          .function_name = "StaticStructModuleStateUpdate",
          .original_c = R"(
struct MixerModuleState {
    s32 initialized;
    s32 active_voices;
    s32 master_vol;
    s32 peak_level;
};

static struct MixerModuleState s_mixer = {1, 0, 127, 0};

s32 StaticStructModuleStateUpdate(s32 voice_delta, s32 sample_peak) {
    if (!s_mixer.initialized) {
        s_mixer.initialized = 1;
        s_mixer.master_vol = 100;
    }
    s_mixer.active_voices += voice_delta;
    if (sample_peak > s_mixer.peak_level) {
        s_mixer.peak_level = sample_peak;
    }
    return s_mixer.active_voices * s_mixer.master_vol + s_mixer.peak_level;
}
)",
      },
      RoundTripTestCase{
          .test_name = "FunctionLocalStaticSequenceId",
          .function_name = "FunctionLocalStaticSequenceId",
          .original_c = R"(
s32 FunctionLocalStaticSequenceId(s32 reset_flag, s32 stride) {
    static s32 s_next_id = 1000;
    static s32 s_invocations;
    if (reset_flag) {
        s_next_id = 1000;
    } else {
        s_next_id += stride;
    }
    s_invocations += 1;
    return s_next_id + s_invocations;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SmallDataTentativeCommGlobals",
          .function_name = "SmallDataTentativeCommGlobals",
          .original_c = R"(
s32 g_comm_frame_idx;
s16 g_comm_substep;
u8 g_comm_ready_flag;

s32 SmallDataTentativeCommGlobals(s32 step) {
    if (!g_comm_ready_flag) {
        g_comm_ready_flag = 1u;
        g_comm_frame_idx = 0;
        g_comm_substep = 1;
    }
    g_comm_frame_idx += step;
    g_comm_substep = (s16)(g_comm_substep + 2);
    return g_comm_frame_idx + (s32)g_comm_substep;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SmallDataExternScalarGlobals",
          .function_name = "SmallDataExternScalarGlobals",
          .original_c = R"(
extern s32 g_gp_tempo;
extern s16 g_gp_transpose;
extern u8 g_gp_mute_mask;
extern s32 g_large_channel_table[32];

s32 SmallDataExternScalarGlobals(s32 ch) {
    s32 idx = ch & 31;
    if ((g_gp_mute_mask & (1u << (ch & 7))) != 0u) {
        return 0;
    }
    return g_large_channel_table[idx] + g_gp_tempo + (s32)g_gp_transpose;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SmallDataSdataEightBytePair",
          .function_name = "SmallDataSdataEightBytePair",
          .original_c = R"(
s64 g_sdata_clock = 0x0000000200000010LL;
static f64 s_sdata_ratio = 0.25;

s64 SmallDataSdataEightBytePair(s32 ticks) {
    g_sdata_clock += (s64)ticks;
    return g_sdata_clock + (s64)((f64)ticks * s_sdata_ratio);
}
)",
      },
      RoundTripTestCase{
          .test_name = "StaticLargeBssRingBuffer",
          .function_name = "StaticLargeBssRingBuffer",
          .original_c = R"(
static s32 s_ring_buf[16];
static s32 s_ring_write_idx;

s32 StaticLargeBssRingBuffer(s32 sample) {
    s32 pos = s_ring_write_idx & 15;
    s32 prev = s_ring_buf[(pos - 1) & 15];
    s_ring_buf[pos] = sample;
    s_ring_write_idx = (pos + 1) & 15;
    return sample + prev;
}
)",
      },
      // Category 10: Indirect Function-Pointer Calls (jalr)
      RoundTripTestCase{
          .test_name = "IndirectCallBinaryCallback",
          .function_name = "IndirectCallBinaryCallback",
          .original_c = R"(
typedef s32 (*BinOpFn)(s32, s32);

s32 IndirectCallBinaryCallback(BinOpFn fn, const s32* vals, s32 n, s32 init) {
    s32 acc = init;
    s32 i;
    for (i = 0; i < n; i++) {
        acc = fn(acc, vals[i]);
    }
    return acc;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IndirectCallVtableStructOps",
          .function_name = "IndirectCallVtableStructOps",
          .original_c = R"(
struct StreamDecoderVtable {
    s32 (*open)(void* ctx, s32 flags);
    s32 (*read_chunk)(void* ctx, u8* dst, s32 max_bytes);
    void (*close)(void* ctx);
};

s32 IndirectCallVtableStructOps(const struct StreamDecoderVtable* vt, void* ctx, u8* dst,
                                s32 len) {
    s32 rc = vt->open(ctx, 1);
    s32 got;
    if (rc < 0) {
        return rc;
    }
    got = vt->read_chunk(ctx, dst, len);
    vt->close(ctx);
    return got;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IndirectCallDispatchArray",
          .function_name = "IndirectCallDispatchArray",
          .original_c = R"(
typedef s32 (*ActionHandler)(s32 entity_id, s32 arg);

s32 IndirectCallDispatchArray(const ActionHandler* table, s32 table_len, s32 idx, s32 entity_id,
                              s32 arg) {
    ActionHandler fn;
    if (idx < 0 || idx >= table_len) {
        return -1;
    }
    fn = table[idx];
    if (fn == 0) {
        return 0;
    }
    return fn(entity_id, arg + idx);
}
)",
      },
      RoundTripTestCase{
          .test_name = "IndirectCallFloatTransformChain",
          .function_name = "IndirectCallFloatTransformChain",
          .original_c = R"(
typedef f32 (*FilterStepFn)(f32 sample, f32 coeff);

f32 IndirectCallFloatTransformChain(FilterStepFn step_a, FilterStepFn step_b, f32 x, f32 c0,
                                    f32 c1) {
    f32 y = step_a(x, c0);
    f32 z = step_b(y, c1);
    return y * 0.25f + z * 0.75f;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IndirectCallConditionalFallback",
          .function_name = "IndirectCallConditionalFallback",
          .original_c = R"(
typedef s32 (*ValidatorFn)(const u8* buf, s32 len);

s32 IndirectCallConditionalFallback(ValidatorFn primary, ValidatorFn fallback, const u8* buf,
                                    s32 len) {
    ValidatorFn chosen = (primary != 0) ? primary : fallback;
    s32 first = chosen(buf, len);
    if (first < 0 && fallback != 0 && chosen != fallback) {
        return fallback(buf, len);
    }
    return first;
}
)",
      },
      RoundTripTestCase{
          .test_name = "IndirectCallReturnedFunctionPointer",
          .function_name = "IndirectCallReturnedFunctionPointer",
          .original_c = R"(
typedef s32 (*KernelOpFn)(s32 a, s32 b, s32 c);
extern KernelOpFn ResolveKernelOp(s32 op_code);

s32 IndirectCallReturnedFunctionPointer(s32 op_code, s32 a, s32 b, s32 c) {
    KernelOpFn fn = ResolveKernelOp(op_code);
    if (fn == 0) {
        return -99;
    }
    return fn(a, b, c) + op_code;
}
)",
      },
      // Category 11: Multiple .rdata switch Jump Tables in One Function (>= 2 dense switches)
      RoundTripTestCase{
          .test_name = "TwoDenseSwitchesSequential",
          .function_name = "TwoDenseSwitchesSequential",
          .original_c = R"(
s32 TwoDenseSwitchesSequential(s32 cmd_a, s32 cmd_b, s32 val) {
    s32 stage1;
    s32 stage2;
    switch (cmd_a) {
        case 0: stage1 = val + 10; break;
        case 1: stage1 = val - 7; break;
        case 2: stage1 = val * 3; break;
        case 3: stage1 = val ^ 0x55; break;
        case 4: stage1 = val << 2; break;
        case 5: stage1 = val >> 1; break;
        case 6: stage1 = -val; break;
        default: stage1 = val; break;
    }
    switch (cmd_b) {
        case 0: stage2 = stage1 + 1; break;
        case 1: stage2 = stage1 + 4; break;
        case 2: stage2 = stage1 * 5; break;
        case 3: stage2 = stage1 ^ 0xaa; break;
        case 4: stage2 = stage1 - 19; break;
        case 5: stage2 = (stage1 << 1) + val; break;
        case 6: stage2 = stage1 & 0xfff; break;
        default: stage2 = 0; break;
    }
    return stage2;
}
)",
      },
      RoundTripTestCase{
          .test_name = "ThreeDenseSwitchesPipeline",
          .function_name = "ThreeDenseSwitchesPipeline",
          .original_c = R"(
s32 ThreeDenseSwitchesPipeline(s32 k0, s32 k1, s32 k2, s32 seed) {
    s32 x = seed;
    switch (k0) {
        case 0: x += 3; break;
        case 1: x -= 5; break;
        case 2: x ^= 11; break;
        case 3: x *= 7; break;
        case 4: x <<= 1; break;
        case 5: x >>= 2; break;
        default: x = 1; break;
    }
    switch (k1) {
        case 0: x = x + seed; break;
        case 1: x = x - seed; break;
        case 2: x = x ^ 0x33; break;
        case 3: x = x * 9; break;
        case 4: x = x + 42; break;
        case 5: x = ~x; break;
        default: x = 2; break;
    }
    switch (k2) {
        case 0: return x + 100;
        case 1: return x - 100;
        case 2: return x ^ 0xff;
        case 3: return x << 3;
        case 4: return x >> 1;
        case 5: return x * 3;
        default: return x;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "NestedDenseSwitchOuterAndInner",
          .function_name = "NestedDenseSwitchOuterAndInner",
          .original_c = R"(
s32 NestedDenseSwitchOuterAndInner(s32 group, s32 sub, s32 arg) {
    switch (group) {
        case 0:
            return arg + 1;
        case 1:
            switch (sub) {
                case 0: return arg * 2 + 1;
                case 1: return arg * 3 + 2;
                case 2: return arg * 5 + 3;
                case 3: return arg ^ 0x1f;
                case 4: return arg - 17;
                case 5: return (arg << 2) - 9;
                default: return -1;
            }
        case 2:
            return arg - 4;
        case 3:
            return arg ^ 0x77;
        case 4:
            return arg << 1;
        case 5:
            return arg >> 2;
        default:
            return 0;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "TwoDenseSwitchesInsideWhileLoop",
          .function_name = "TwoDenseSwitchesInsideWhileLoop",
          .original_c = R"(
s32 TwoDenseSwitchesInsideWhileLoop(const u8* code, s32 len, s32 init) {
    s32 acc = init;
    s32 pc = 0;
    while (pc + 1 < len) {
        u8 op1 = code[pc];
        u8 op2 = code[pc + 1];
        pc += 2;
        switch (op1) {
            case 0: acc += 1; break;
            case 1: acc += 5; break;
            case 2: acc -= 3; break;
            case 3: acc ^= 9; break;
            case 4: acc <<= 1; break;
            case 5: acc >>= 1; break;
            default: acc += (s32)op1; break;
        }
        switch (op2) {
            case 0: acc ^= 0x11; break;
            case 1: acc += 13; break;
            case 2: acc -= 7; break;
            case 3: acc *= 3; break;
            case 4: acc &= 0xffff; break;
            case 5: acc |= 4; break;
            default: break;
        }
    }
    return acc;
}
)",
      },
      RoundTripTestCase{
          .test_name = "TwoDenseSwitchesSharingHoistedGlobals",
          .function_name = "TwoDenseSwitchesSharingHoistedGlobals",
          .original_c = R"(
extern s32 g_switch_table_bias[8];
extern s32 NotifySwitchStage(s32 v);

s32 TwoDenseSwitchesSharingHoistedGlobals(s32 s0, s32 s1, s32 x) {
    s32 v;
    switch (s0) {
        case 0: v = x + g_switch_table_bias[0]; break;
        case 1: v = x + g_switch_table_bias[1]; break;
        case 2: v = x - g_switch_table_bias[2]; break;
        case 3: v = x ^ g_switch_table_bias[3]; break;
        case 4: v = NotifySwitchStage(x); break;
        case 5: v = x + g_switch_table_bias[5]; break;
        default: v = g_switch_table_bias[7]; break;
    }
    switch (s1) {
        case 0: return v + g_switch_table_bias[0];
        case 1: return v - g_switch_table_bias[1];
        case 2: return v ^ g_switch_table_bias[2];
        case 3: return NotifySwitchStage(v);
        case 4: return v + g_switch_table_bias[4];
        case 5: return v * 3 + g_switch_table_bias[6];
        default: return v;
    }
}
)",
      },
      RoundTripTestCase{
          .test_name = "TwoDenseSwitchesWithShiftedBaseIndex",
          .function_name = "TwoDenseSwitchesWithShiftedBaseIndex",
          .original_c = R"(
s32 TwoDenseSwitchesWithShiftedBaseIndex(s32 msg_a, s32 msg_b, s32 payload) {
    s32 r = payload;
    switch (msg_a) {
        case 100: r += 10; break;
        case 101: r -= 20; break;
        case 102: r ^= 30; break;
        case 103: r *= 3; break;
        case 104: r <<= 2; break;
        case 105: r >>= 1; break;
        case 106: r = ~r; break;
        default: r = -1; break;
    }
    switch (msg_b) {
        case 200: r += 1; break;
        case 201: r += 2; break;
        case 202: r -= 4; break;
        case 203: r ^= 8; break;
        case 204: r += 16; break;
        case 205: r -= 32; break;
        case 206: r ^= 64; break;
        default: break;
    }
    return r;
}
)",
      },
      RoundTripTestCase{
          .test_name = "TwoDenseSwitchesWithFallthroughAndEarlyReturn",
          .function_name = "TwoDenseSwitchesWithFallthroughAndEarlyReturn",
          .original_c = R"(
s32 TwoDenseSwitchesWithFallthroughAndEarlyReturn(s32 a, s32 b, s32 x) {
    s32 acc = x;
    switch (a) {
        case 0:
            acc += 4;
        case 1:
            acc *= 2;
            break;
        case 2:
            return -10;
        case 3:
            acc -= 9;
            break;
        case 4:
            acc ^= 0x3c;
            break;
        case 5:
            acc += 21;
            break;
        default:
            acc = 0;
            break;
    }
    switch (b) {
        case 0:
            acc += 1;
            break;
        case 1:
            acc += 2;
        case 2:
            acc += 3;
            break;
        case 3:
            return acc ^ 0xff;
        case 4:
            acc -= 11;
            break;
        case 5:
            acc <<= 1;
            break;
        default:
            break;
    }
    return acc;
}
)",
      },
      // Category 12: Unstructured Backward goto & Multi-Entry / Irreducible Control Flow
      RoundTripTestCase{
          .test_name = "BackwardGotoRetryLoop",
          .function_name = "BackwardGotoRetryLoop",
          .original_c = R"(
extern s32 TryAcquireSlot(s32 key, s32 attempt);

s32 BackwardGotoRetryLoop(s32 key, s32 max_retries) {
    s32 attempt = 0;
    s32 rc;
retry_acquire:
    rc = TryAcquireSlot(key + attempt, attempt);
    if (rc < 0) {
        attempt += 1;
        if (attempt <= max_retries) {
            goto retry_acquire;
        }
        return -1;
    }
    return rc + attempt;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BackwardGotoCrossedTwoLabelCycle",
          .function_name = "BackwardGotoCrossedTwoLabelCycle",
          .original_c = R"(
s32 BackwardGotoCrossedTwoLabelCycle(s32 start_in_b, s32 x, s32 limit) {
    s32 steps = 0;
    if (start_in_b) {
        goto state_b;
    }
state_a:
    x = (x * 3) + 1;
    steps += 1;
    if (steps >= limit) {
        return x;
    }
state_b:
    x = (x >> 1) ^ steps;
    steps += 1;
    if (steps < limit && (x & 1) != 0) {
        goto state_a;
    }
    if (steps < limit) {
        goto state_b;
    }
    return x + steps;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BackwardGotoNestedErrorCleanupAndRestart",
          .function_name = "BackwardGotoNestedErrorCleanupAndRestart",
          .original_c = R"(
extern void ReleaseLock(s32 handle);
extern s32 StepChunk(s32 handle, s32 idx);

s32 BackwardGotoNestedErrorCleanupAndRestart(s32 handle, s32 count) {
    s32 resets = 0;
    s32 sum;
    s32 i;
restart_batch:
    sum = 0;
    for (i = 0; i < count; i++) {
        s32 v = StepChunk(handle, i);
        if (v == -2 && resets < 2) {
            resets += 1;
            goto restart_batch;
        }
        if (v < 0) {
            goto fail_cleanup;
        }
        sum += v;
    }
    ReleaseLock(handle);
    return sum;

fail_cleanup:
    ReleaseLock(handle);
    return -1;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BackwardGotoThreeStateTokenizer",
          .function_name = "BackwardGotoThreeStateTokenizer",
          .original_c = R"(
s32 BackwardGotoThreeStateTokenizer(const u8* src, s32 len) {
    s32 i = 0;
    s32 tokens = 0;
scan_space:
    if (i >= len) {
        return tokens;
    }
    if (src[i] <= 32u) {
        i += 1;
        goto scan_space;
    }
    tokens += 1;
    if (src[i] >= 48u && src[i] <= 57u) {
        goto scan_digits;
    }
scan_word:
    i += 1;
    if (i < len && src[i] > 32u) {
        goto scan_word;
    }
    goto scan_space;

scan_digits:
    i += 1;
    if (i < len && src[i] >= 48u && src[i] <= 57u) {
        goto scan_digits;
    }
    goto scan_space;
}
)",
      },
      RoundTripTestCase{
          .test_name = "MultiEntryLoopJumpIntoMiddle",
          .function_name = "MultiEntryLoopJumpIntoMiddle",
          .original_c = R"(
s32 MultiEntryLoopJumpIntoMiddle(const s32* data, s32 n, s32 warm_start) {
    s32 i = 0;
    s32 acc = 0;
    if (n <= 0) {
        return 0;
    }
    if (warm_start) {
        acc = data[0];
        goto middle_of_loop;
    }
    while (i < n) {
        acc = (acc << 1) ^ data[i];
middle_of_loop:
        acc += i * 3;
        i += 1;
    }
    return acc;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BackwardGotoWithCalleeCallsInBothArms",
          .function_name = "BackwardGotoWithCalleeCallsInBothArms",
          .original_c = R"(
extern s32 StepEvenArm(s32 x);
extern s32 StepOddArm(s32 x);

s32 BackwardGotoWithCalleeCallsInBothArms(s32 x, s32 max_iters) {
    s32 iter = 0;
    if ((x & 1) != 0) {
        goto odd_arm;
    }
even_arm:
    x = StepEvenArm(x);
    iter += 1;
    if (iter >= max_iters) {
        return x;
    }
    if ((x & 1) == 0) {
        goto even_arm;
    }
odd_arm:
    x = StepOddArm(x);
    iter += 1;
    if (iter < max_iters) {
        goto even_arm;
    }
    return x;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BackwardGotoComputedCountdown",
          .function_name = "BackwardGotoComputedCountdown",
          .original_c = R"(
s32 BackwardGotoComputedCountdown(s32 outer, s32 inner, s32 seed) {
    s32 acc = seed;
    s32 o = outer;
    s32 j;
    if (o <= 0) {
        return acc;
    }
outer_head:
    j = inner;
inner_head:
    if (j > 0) {
        acc = (acc + o) ^ j;
        j -= 1;
        goto inner_head;
    }
    o -= 1;
    if (o > 0) {
        goto outer_head;
    }
    return acc;
}
)",
      },
      RoundTripTestCase{
          .test_name = "SwitchJumpingBackViaGotoDispatcher",
          .function_name = "SwitchJumpingBackViaGotoDispatcher",
          .original_c = R"(
s32 SwitchJumpingBackViaGotoDispatcher(s32 op, s32 val) {
    s32 hops = 0;
redispatch:
    hops += 1;
    if (hops > 8) {
        return val;
    }
    switch (op) {
        case 0:
            val += 5;
            op = 3;
            goto redispatch;
        case 1:
            val *= 2;
            op = 4;
            goto redispatch;
        case 2:
            val -= 7;
            op = 5;
            goto redispatch;
        case 3:
            return val + hops;
        case 4:
            return val ^ hops;
        case 5:
            return val - hops;
        default:
            op = 0;
            goto redispatch;
    }
}
)",
      },

      // Step 37 held-out generalization corpus (30 functions x 7 profiles = 210 cases).
      {
    .test_name = "SchedFpDivMulAddInterleave",
    .function_name = "SchedFpDivMulAddInterleave",
    .original_c = R"(
extern f32 fabsf(f32 x);

f32 SchedFpDivMulAddInterleave(const f32* fa, const f32* fb, const s32* ia, s32 idx) {
    s32 i0 = idx & 7;
    s32 i1 = (idx + 3) & 7;
    s32 i2 = (idx + 5) & 7;
    f32 x0 = fa[i0];
    f32 x1 = fa[i1];
    f32 y0 = fb[i0];
    f32 y1 = fb[i1];
    f32 d0 = fabsf(y0) + 0.5f;
    f32 d1 = fabsf(y1) + 0.75f;
    f32 q0 = x0 / d0;
    f32 q1 = x1 / d1;
    f32 p0 = x0 * y1;
    f32 p1 = x1 * y0;
    f32 p2 = (x0 + x1) * (y0 - y1);
    s32 k0 = ia[i0];
    s32 k1 = ia[i1];
    s32 k2 = ia[i2];
    s32 mix = ((k0 ^ k1) + (k2 << 2)) & 255;
    f32 scale = (f32)mix * 0.015625f;
    return (q0 + q1) * scale + (p0 - p1) + p2 * 0.25f;
}
)",
},
      {
    .test_name = "SchedDoubleDivSqrtPipeline",
    .function_name = "SchedDoubleDivSqrtPipeline",
    .original_c = R"(
extern f64 sqrt(f64 x);
extern f64 fabs(f64 x);

f64 SchedDoubleDivSqrtPipeline(const f64* da, const f32* fb, const s32* bias, s32 k) {
    s32 j0 = k & 3;
    s32 j1 = (k + 1) & 3;
    s32 j2 = (k + 2) & 3;
    f64 a0 = da[j0];
    f64 a1 = da[j1];
    f64 a2 = da[j2];
    f64 b0 = (f64)fb[j0];
    f64 b1 = (f64)fb[j1];
    f64 rad = a0 * a0 + b0 * b0 + 1.0;
    f64 root = sqrt(rad);
    f64 denom = fabs(a1) + 0.5;
    f64 quot = (a2 + b1) / denom;
    f64 prod = (a0 - a1) * (b0 + b1);
    f64 adj = (f64)(bias[j0] + bias[j1] - bias[j2]);
    return (root + quot) * 0.5 + prod - adj * 0.125;
}
)",
},
      {
    .test_name = "SchedIntDivMulLoadHazard",
    .function_name = "SchedIntDivMulLoadHazard",
    .original_c = R"(
s32 SchedIntDivMulLoadHazard(const s32* words, const s16* halves, const u8* bytes, s32 seed) {
    s32 idx = seed & 7;
    s32 w0 = words[idx];
    s32 w1 = words[(idx + 1) & 7];
    s32 w2 = words[(idx + 2) & 7];
    s32 h0 = (s32)halves[idx];
    s32 h1 = (s32)halves[(idx + 3) & 7];
    u32 b0 = (u32)bytes[idx];
    u32 b1 = (u32)bytes[(idx + 5) & 7];
    s32 sdiv_d = (h0 & 127) + 3;
    u32 udiv_d = (b0 & 63u) + 5u;
    s32 q_signed = w0 / sdiv_d;
    s32 r_signed = w1 % sdiv_d;
    u32 q_unsigned = ((u32)w2) / udiv_d;
    u32 r_unsigned = ((u32)w0 ^ b1) % udiv_d;
    s32 p0 = w0 * h1;
    s32 p1 = w1 * (s32)(b0 + 7u);
    s32 p2 = (w2 + h0) * (s32)(b1 + 11u);
    return (q_signed + r_signed) ^ (s32)(q_unsigned - r_unsigned) + p0 - p1 + p2;
}
)",
},
      {
    .test_name = "SchedMixedFloatIntConvertChain",
    .function_name = "SchedMixedFloatIntConvertChain",
    .original_c = R"(
s32 SchedMixedFloatIntConvertChain(const s32* in_i, const f32* in_f, s32 n, s32 mask) {
    s32 k0 = n & 3;
    s32 k1 = (n + 1) & 3;
    s32 k2 = (n + 2) & 3;
    s32 a0 = in_i[k0];
    s32 a1 = in_i[k1];
    s32 a2 = in_i[k2];
    f32 f0 = in_f[k0];
    f32 f1 = in_f[k1];
    f32 c0 = (f32)(a0 & 1023) * 0.25f + f0;
    f32 c1 = (f32)(a1 & 1023) * 0.125f - f1;
    f64 d0 = (f64)c0 * 1.5 + (f64)a2 * 0.0625;
    f64 d1 = d0 / ((f64)(c1 * c1) + 1.0);
    s32 back0 = (s32)(d1 * 16.0);
    s32 back1 = (s32)(c0 * c1 + 2.0f);
    u32 bits = (((u32)a0 >> 3) ^ ((u32)a1 << 5) ^ ((u32)a2 & 0xfffu)) & (u32)mask;
    return back0 + back1 + (s32)bits;
}
)",
},
      {
    .test_name = "SchedSqrtFloatQuadNorm",
    .function_name = "SchedSqrtFloatQuadNorm",
    .original_c = R"(
extern f32 sqrtf(f32 x);
extern f32 fabsf(f32 x);

struct QuadVec {
    f32 x;
    f32 y;
    f32 z;
    f32 w;
};

f32 SchedSqrtFloatQuadNorm(const struct QuadVec* in_v, struct QuadVec* out_v, f32 gain) {
    f32 vx = in_v->x;
    f32 vy = in_v->y;
    f32 vz = in_v->z;
    f32 vw = in_v->w;
    f32 len_sq = vx * vx + vy * vy + vz * vz + vw * vw + 0.25f;
    f32 len = sqrtf(len_sq);
    f32 inv = gain / (len + 0.0625f);
    f32 ox = vx * inv;
    f32 oy = vy * inv;
    f32 oz = vz * inv;
    f32 ow = vw * inv;
    out_v->x = ox;
    out_v->y = oy;
    out_v->z = oz;
    out_v->w = ow;
    return fabsf(ox) + fabsf(oy) + fabsf(oz) + fabsf(ow);
}
)",
},
      {
    .test_name = "AliasStackVsPointerVsGlobal",
    .function_name = "AliasStackVsPointerVsGlobal",
    .original_c = R"(
static s32 s_alias_acc_a = 17;
static s32 s_alias_acc_b = -9;
static const s32 kAliasWeights[6] = {3, 5, 7, 11, 13, 17};

s32 AliasStackVsPointerVsGlobal(const s32* in_buf, s32* out_buf, s32 sel) {
    s32 scratch[6];
    s32 i0 = sel & 3;
    s32 i1 = (sel + 1) & 3;
    s32 g0 = s_alias_acc_a;
    s32 g1 = s_alias_acc_b;
    scratch[0] = in_buf[0] + kAliasWeights[0];
    scratch[1] = in_buf[1] + kAliasWeights[1];
    scratch[2] = in_buf[2] + kAliasWeights[2];
    scratch[3] = in_buf[3] + kAliasWeights[3];
    out_buf[i0] = scratch[0] * kAliasWeights[4] + g0;
    s_alias_acc_a = g0 + scratch[1];
    out_buf[i1] = scratch[2] * kAliasWeights[5] + g1;
    s_alias_acc_b = g1 - scratch[3];
    scratch[4] = out_buf[0] + s_alias_acc_a;
    scratch[5] = out_buf[1] + s_alias_acc_b;
    return scratch[0] + scratch[2] + scratch[4] - scratch[5];
}
)",
},
      {
    .test_name = "AliasVolatileVsNonVolatileMix",
    .function_name = "AliasVolatileVsNonVolatileMix",
    .original_c = R"(
u32 AliasVolatileVsNonVolatileMix(volatile u32* hw_ctrl, volatile u32* hw_data,
                                  const f32* coeff, f32* state, u32 cmd) {
    u32 r0;
    u32 r1;
    u32 r2;
    f32 s0 = state[0];
    f32 s1 = state[1];
    f32 c0 = coeff[0];
    f32 c1 = coeff[1];
    f32 next0;
    f32 next1;
    r0 = *hw_ctrl;
    next0 = (s0 * c0 + s1 * c1) / (c0 * c0 + 1.0f);
    *hw_data = cmd ^ r0;
    r1 = *hw_ctrl;
    next1 = (s1 * c0 - s0 * c1) * 0.5f;
    *hw_ctrl = (r0 | r1) & 0xffffu;
    state[0] = next0;
    r2 = *hw_data;
    state[1] = next1;
    return (r0 ^ r1) + r2 + (u32)((s32)(next0 + next1));
}
)",
},
      {
    .test_name = "AliasStructVaryingVsFixedScalar",
    .function_name = "AliasStructVaryingVsFixedScalar",
    .original_c = R"(
struct NodeRecord {
    s32 weight;
    s32 offset;
    u16 tag;
    u16 flags;
};

static s32 s_fixed_bias = 31;
static s32 s_fixed_scale = 5;

s32 AliasStructVaryingVsFixedScalar(struct NodeRecord* rec, u8* byte_sink, s32 idx) {
    s32 i0 = idx & 7;
    s32 i1 = (idx + 1) & 7;
    s32 w0 = rec[i0].weight;
    s32 b = s_fixed_bias;
    rec[i0].offset = w0 + b;
    s_fixed_bias = b + 3;
    byte_sink[i0] = (u8)(w0 & 255);
    rec[i1].weight = rec[i0].offset * s_fixed_scale;
    s_fixed_scale = (s_fixed_scale ^ 3) + 1;
    byte_sink[i1] = (u8)(rec[i1].tag & 255u);
    return rec[i1].weight + rec[i0].offset + s_fixed_bias + (s32)byte_sink[i0];
}
)",
},
      {
    .test_name = "AliasPendingListFlushOver32",
    .function_name = "AliasPendingListFlushOver32",
    .original_c = R"(
static s32 s_flush_tap0 = 11;
static s32 s_flush_tap1 = 23;

s32 AliasPendingListFlushOver32(const s32* src, s32* dst, s32 k) {
    s32 tmp[10];
    s32 a0 = src[0];
    s32 a1 = src[1];
    s32 a2 = src[2];
    s32 a3 = src[3];
    s32 a4 = src[4];
    s32 a5 = src[5];
    s32 a6 = src[6];
    s32 a7 = src[7];
    s32 a8 = src[8];
    s32 a9 = src[9];
    tmp[0] = a0 + k;
    tmp[1] = a1 - k;
    tmp[2] = a2 ^ k;
    tmp[3] = a3 + a0;
    tmp[4] = a4 + a1;
    tmp[5] = a5 + a2;
    tmp[6] = a6 + a3;
    tmp[7] = a7 + a4;
    tmp[8] = a8 + a5;
    tmp[9] = a9 + a6;
    dst[0] = tmp[0] + s_flush_tap0;
    dst[1] = tmp[1] + s_flush_tap1;
    dst[2] = tmp[2] ^ tmp[0];
    dst[3] = tmp[3] ^ tmp[1];
    dst[4] = tmp[4] + tmp[2];
    dst[5] = tmp[5] + tmp[3];
    dst[6] = tmp[6] - tmp[4];
    dst[7] = tmp[7] - tmp[5];
    s_flush_tap0 = dst[0] + tmp[8];
    s_flush_tap1 = dst[1] + tmp[9];
    dst[8] = tmp[8] + dst[2] + src[10];
    dst[9] = tmp[9] + dst[3] + src[11];
    return dst[0] + dst[4] + dst[6] + dst[8] + dst[9] + s_flush_tap0 + s_flush_tap1;
}
)",
},
      {
    .test_name = "AliasConstReadonlyAndOffsetDisjoint",
    .function_name = "AliasConstReadonlyAndOffsetDisjoint",
    .original_c = R"(
static const f32 kFirTaps[8] = {
    0.125f, 0.25f, 0.375f, 0.5f, 0.375f, 0.25f, 0.125f, 0.0625f
};

f32 AliasConstReadonlyAndOffsetDisjoint(const f32* src, f32* dst, s16* tag_words, s32 phase) {
    f32 s0 = src[0];
    f32 s1 = src[1];
    f32 s2 = src[2];
    f32 s3 = src[3];
    f32 y0 = s0 * kFirTaps[0] + s1 * kFirTaps[1];
    f32 y1 = s1 * kFirTaps[2] + s2 * kFirTaps[3];
    f32 y2 = s2 * kFirTaps[4] + s3 * kFirTaps[5];
    f32 y3 = s3 * kFirTaps[6] + s0 * kFirTaps[7];
    dst[0] = y0;
    dst[1] = y1;
    dst[2] = y2;
    dst[3] = y3;
    tag_words[0] = (s16)(phase + 1);
    tag_words[1] = (s16)(phase - 1);
    dst[4] = (y0 + y2) / (y1 * y1 + 1.0f);
    dst[5] = (y1 - y3) * kFirTaps[phase & 7];
    return dst[0] + dst[3] + dst[4] + dst[5] + (f32)(tag_words[0] + tag_words[1]);
}
)",
},
      {
    .test_name = "CallCrossMixedGprFprChain",
    .function_name = "CallCrossMixedGprFprChain",
    .original_c = R"(
extern f32 ComputeGain(s32 id, f32 level, f64 dt, s32 mode, f32 damp, s32 tag);
extern f64 BlendSample(f64 base, f32 gain, s32 flags, s32 slot);
extern s32 CommitFrame(s32 id, f64 energy, f32 peak, s32 mode, s32 extra);

s32 CallCrossMixedGprFprChain(s32 id, const f32* samples, f64 dt, s32 mode) {
    f32 s0 = samples[0];
    f32 s1 = samples[1];
    f64 base_e = (f64)s0 * (f64)s1 + dt;
    f32 g = ComputeGain(id, s0 + s1, dt, mode, s1 * 0.5f, id ^ mode);
    f64 blended = BlendSample(base_e, g * 1.25f, mode + 1, id & 15);
    f32 peak = g + s0 * 0.25f - s1 * 0.125f;
    s32 status = CommitFrame(id, blended + dt, peak, mode, (s32)blended);
    return status + (s32)(peak * 8.0f) + id;
}
)",
},
      {
    .test_name = "CallCrossRegEquivConstants",
    .function_name = "CallCrossRegEquivConstants",
    .original_c = R"(
extern u32 MixTokenA(u32 x, f32 w);
extern u32 MixTokenB(u32 y, f64 z);

u32 CallCrossRegEquivConstants(u32 seed, f32 alpha, f64 beta) {
    u32 pre_only = (seed ^ 0x12345678u) + 0x76543210u;
    f32 pre_w = alpha * 1.25f + 0.375f;
    u32 r0 = MixTokenA(pre_only, pre_w);
    u32 mid_only = (r0 + 0x12345678u) ^ (seed << 3);
    f64 mid_z = beta * 3.141592653589793 + (f64)alpha * 1.25;
    u32 r1 = MixTokenB(mid_only, mid_z);
    u32 post = (r1 ^ 0x76543210u) + (r0 ^ 0x12345678u);
    return post + (u32)((s32)(alpha * 1.25f + (f32)(beta * 3.141592653589793)));
}
)",
},
      {
    .test_name = "CallCrossImmediateReturnCascade",
    .function_name = "CallCrossImmediateReturnCascade",
    .original_c = R"(
extern f64 FetchMetricD(s32 ch, f64 prev);
extern s32 SelectBucket(f64 ratio, s32 limit);
extern f32 EvalKernel7(s32 a0, s32 a1, s32 a2, s32 a3, s32 a4, s32 a5, s32 a6);
extern f32 FinalizeScore(f32 val, f64 ref_d);

f32 CallCrossImmediateReturnCascade(const s32* tbl, s32 ch, f64 denom_in, f32 bias) {
    f64 m0 = FetchMetricD(ch, denom_in);
    f64 ratio = m0 / (denom_in * denom_in + 1.0);
    s32 b = SelectBucket(ratio, 15) & 7;
    s32 t0 = tbl[b];
    s32 t1 = tbl[(b + 1) & 7];
    f32 k = EvalKernel7(ch, b, t0, t1, t0 ^ t1, t0 + b, ch - t1);
    return FinalizeScore(k + bias, m0 + ratio);
}
)",
},
      {
    .test_name = "CallCrossIndirectAndDirectMix",
    .function_name = "CallCrossIndirectAndDirectMix",
    .original_c = R"(
struct StageHooks {
    s32 (*transform)(s32 ctx, s32 val, f32 scale);
    s32 bias;
};

extern s32 PrepareStage(s32 ctx, s32 raw);
extern s64 RecordStage(s32 ctx, s64 acc, f32 weight);

s64 CallCrossIndirectAndDirectMix(const struct StageHooks* hooks, s32 ctx, s32 raw,
                                  f32 scale, s64 init_acc) {
    s32 pre = (raw * 3) ^ ctx;
    s32 s1 = PrepareStage(ctx, pre);
    f32 adj_scale = scale * 0.5f + 1.0f;
    s32 s2 = hooks->transform(ctx, s1 + hooks->bias, adj_scale);
    s64 combined = init_acc + (s64)s1 + ((s64)s2 << 4);
    s64 res = RecordStage(ctx, combined, adj_scale + scale);
    return res ^ (s64)s2;
}
)",
},
      {
    .test_name = "CallCrossLoopInvariantHoist",
    .function_name = "CallCrossLoopInvariantHoist",
    .original_c = R"(
extern f32 FilterPre(f32 x, s32 tag);
extern s32 QuantizePost(f32 y, f32 gain, s32 bias);

s32 CallCrossLoopInvariantHoist(const f32* in_arr, s32* out_arr, s32 count,
                                f32 gain, s32 bias) {
    s32 i;
    s32 total = 0;
    f32 inv_gain = gain * 0.75f + 0.125f;
    s32 salt = (bias ^ 0x13572468) + 19;
    for (i = 0; i < count; i++) {
        f32 raw = in_arr[i] * inv_gain;
        s32 local_tag = (i + salt) & 255;
        f32 f_val = FilterPre(raw, local_tag);
        f32 shaped = f_val * inv_gain + raw * 0.25f;
        s32 q = QuantizePost(shaped, gain, bias);
        out_arr[i] = q;
        total += q;
    }
    return total + salt;
}
)",
},
      {
    .test_name = "PressureWideGprLiveWeb",
    .function_name = "PressureWideGprLiveWeb",
    .original_c = R"(
s32 PressureWideGprLiveWeb(const s32* v, s32 k) {
    s32 r0 = v[0] + k;
    s32 r1 = v[1] - k;
    s32 r2 = v[2] ^ k;
    s32 r3 = v[3] * 3 + k;
    s32 r4 = v[4] * 5 - k;
    s32 r5 = v[5] * 7 + (k << 1);
    s32 r6 = v[6] * 9 - (k >> 1);
    s32 r7 = v[7] + (k ^ 0x55);
    s32 r8 = v[8] - (k ^ 0xaa);
    s32 r9 = v[9] * (k | 1);
    s32 r10 = v[10] + r0 * 3;
    s32 r11 = v[11] - r1 * 5;
    s32 r12 = v[12] ^ (r2 + r3);
    s32 r13 = v[13] + (r4 ^ r5);
    s32 a = (r0 + r7) ^ (r1 - r8) ^ (r2 + r9);
    s32 b = (r3 - r10) + (r4 ^ r11) + (r5 - r12);
    s32 c = (r6 + r13) ^ (r10 + r11) ^ (r12 - r13);
    return a + b + c + (r0 ^ r6 ^ r9);
}
)",
},
      {
    .test_name = "PressureWideFprDoubleWeb",
    .function_name = "PressureWideFprDoubleWeb",
    .original_c = R"(
f64 PressureWideFprDoubleWeb(const f64* x, const f64* y) {
    f64 d0 = x[0] * y[0] + 0.5;
    f64 d1 = x[1] * y[1] - 0.25;
    f64 d2 = x[2] + y[2] * 1.5;
    f64 d3 = x[3] - y[3] * 0.75;
    f64 d4 = (x[4] + 1.0) / (y[4] * y[4] + 1.0);
    f64 d5 = (x[5] - 1.0) / (y[5] * y[5] + 2.0);
    f64 d6 = x[6] * 1.25 + y[6];
    f64 d7 = x[7] * 0.75 - y[7];
    f64 d8 = (d0 + d2) * (d1 - d3);
    f64 d9 = (d4 - d6) * (d5 + d7);
    f64 s0 = d0 * d5 + d1 * d4;
    f64 s1 = d2 * d7 - d3 * d6;
    return s0 + s1 + d8 - d9 + (d0 - d7) * 0.125 + (d3 + d4) * 0.25;
}
)",
},
      {
    .test_name = "PressureCallerSaveExhaustion",
    .function_name = "PressureCallerSaveExhaustion",
    .original_c = R"(
extern s32 StepAccumulator(s32 acc, s32 iter);

s32 PressureCallerSaveExhaustion(const s32* init, s32 iters) {
    s32 v0 = init[0];
    s32 v1 = init[1];
    s32 v2 = init[2];
    s32 v3 = init[3];
    s32 v4 = init[4];
    s32 v5 = init[5];
    s32 v6 = init[6];
    s32 v7 = init[7];
    s32 v8 = init[8];
    s32 v9 = init[9];
    s32 v10 = init[10];
    s32 v11 = init[11];
    s32 i;
    s32 acc = 0;
    for (i = 0; i < iters; i++) {
        s32 pre = (v0 + v1) ^ (v2 + v3) ^ (v4 + v5);
        s32 mid = (v6 - v7) + (v8 - v9) + (v10 ^ v11);
        acc = StepAccumulator(acc + pre + mid, i);
        v0 += (acc & 7);
        v1 -= (acc & 3);
        v2 ^= v0;
        v3 += v1;
        v4 -= v2;
        v5 ^= v3;
        v6 += v4;
        v7 -= v5;
        v8 ^= v6;
        v9 += v7;
        v10 -= v8;
        v11 ^= v9;
    }
    return acc + v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11;
}
)",
},
      {
    .test_name = "PressureCallerSaveFloatExhaustion",
    .function_name = "PressureCallerSaveFloatExhaustion",
    .original_c = R"(
extern f32 RefineFloat(f32 x, s32 step);
extern f64 RefineDouble(f64 y, f32 z);

f64 PressureCallerSaveFloatExhaustion(const f32* fa, const f64* da, s32 n) {
    f32 f0 = fa[0];
    f32 f1 = fa[1];
    f32 f2 = fa[2];
    f32 f3 = fa[3];
    f32 f4 = fa[4];
    f32 f5 = fa[5];
    f32 f6 = fa[6];
    f32 f7 = fa[7];
    f32 f8 = fa[8];
    f64 d0 = da[0];
    f64 d1 = da[1];
    f64 d2 = da[2];
    f64 d3 = da[3];
    s32 i;
    for (i = 0; i < n; i++) {
        f32 t = RefineFloat((f0 + f1 + f2) / (f3 * f3 + 1.0f), i);
        f64 u = RefineDouble(d0 * d1 - d2 + d3, t + f4 - f5);
        f0 = f0 * 0.5f + t;
        f1 = f1 + f6 * 0.25f;
        f2 = f2 - f7 * 0.25f;
        f3 = f3 + f8 * 0.125f;
        f4 = f4 + t * 0.5f;
        f5 = f5 - t * 0.25f;
        f6 = f6 + f0 * 0.125f;
        f7 = f7 - f1 * 0.125f;
        f8 = f8 + f2 * 0.125f;
        d0 = d0 + u * 0.25;
        d1 = d1 - u * 0.125;
        d2 = d2 + (f64)f3 * 0.5;
        d3 = d3 - (f64)f4 * 0.5;
    }
    return d0 + d1 + d2 + d3 + (f64)(f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8);
}
)",
},
      {
    .test_name = "PressureMixedGprFprReloadSpill",
    .function_name = "PressureMixedGprFprReloadSpill",
    .original_c = R"(
extern f32 AdjustMix(s32 code, f32 x, f32 y);

f32 PressureMixedGprFprReloadSpill(const s32* ia, const s32* ib, const f32* fa,
                                   f32* out, s32 n, s32 flag) {
    s32 i0 = n & 3;
    s32 i1 = (n + 1) & 3;
    s32 i2 = (n + 2) & 3;
    s32 i3 = (n + 3) & 3;
    s32 a0 = ia[i0];
    s32 a1 = ia[i1];
    s32 b0 = ib[i2];
    s32 b1 = ib[i3];
    f32 x0 = fa[i0];
    f32 x1 = fa[i1];
    f32 x2 = fa[i2];
    f32 x3 = fa[i3];
    f32 x4 = x0 + x1;
    f32 x5 = x2 - x3;
    f32 x6 = x0 * x2;
    f32 x7 = x1 * x3;
    f32 x8 = (x4 - x5) * 0.5f;
    f32 x9 = (x6 + x7) * 0.25f;
    f32 adj;
    if (flag != 0) {
        x8 = x8 + x0 * 0.5f;
        a0 = a0 + b1;
    } else {
        x9 = x9 - x3 * 0.5f;
        b0 = b0 - a1;
    }
    adj = AdjustMix(a0 ^ b0, x4 + x6, x5 - x7);
    out[i0] = x0 + x8 + adj;
    out[i1] = x1 + x9 - adj;
    out[i2] = x2 + x4 + (f32)(a0 + a1);
    out[i3] = x3 + x5 + (f32)(b0 + b1);
    return out[i0] + out[i1] + out[i2] + out[i3] + x6 + x7;
}
)",
},
      {
    .test_name = "SplitLargeIntConstInterleave",
    .function_name = "SplitLargeIntConstInterleave",
    .original_c = R"(
u32 SplitLargeIntConstInterleave(const u32* in_w, u32* out_w, u32 seed) {
    u32 w0 = in_w[0];
    u32 w1 = in_w[1];
    u32 w2 = in_w[2];
    u32 w3 = in_w[3];
    u32 t0 = (w0 ^ 0x13579bdfu) + 0x2468ace1u;
    u32 t1 = (w1 + 0x9e3779b9u) * 0x85ebca6bu;
    u32 t2 = ((w2 ^ seed) * 0xc2b2ae35u) + 0x5a7c3e19u;
    u32 t3 = (w3 ^ 0x2468ace1u) + (t0 >> 7);
    out_w[0] = t0 ^ (t1 >> 13);
    out_w[1] = t1 + (t2 << 5);
    out_w[2] = t2 ^ (t3 >> 11);
    out_w[3] = (t3 + 0x9e3779b9u) ^ 0x13579bdfu;
    return out_w[0] ^ out_w[1] ^ out_w[2] ^ out_w[3];
}
)",
},
      {
    .test_name = "DiModeShiftAddSubInterleave",
    .function_name = "DiModeShiftAddSubInterleave",
    .original_c = R"(
u64 DiModeShiftAddSubInterleave(const u64* ua, const s64* sa, u64* out, s32 k) {
    u64 x0 = ua[0];
    u64 x1 = ua[1];
    s64 y0 = sa[0];
    s64 y1 = sa[1];
    u64 s_small = (x0 << 7) ^ (x1 >> 13);
    u64 s_large = (x0 << 37) | (x1 >> 41);
    s64 diff = (y0 - y1) + (s64)k;
    s64 ash = (diff >> 9) ^ (y0 >> 35);
    u64 comb = (s_small + s_large) ^ (~(u64)ash);
    u64 masked = (comb & x0) | ((comb ^ x1) - x0);
    out[0] = comb;
    out[1] = masked;
    return comb + masked;
}
)",
},
      {
    .test_name = "DiModeVarShiftAndCompare",
    .function_name = "DiModeVarShiftAndCompare",
    .original_c = R"(
s64 DiModeVarShiftAndCompare(s64 a, u64 b, s32 sh_l, s32 sh_r, const u32* mask_tbl) {
    s32 sl = sh_l & 63;
    s32 sr = sh_r & 63;
    u64 lv = ((u64)a) << sl;
    u64 rv = b >> sr;
    s64 ar = a >> sr;
    u64 acc = (lv ^ rv) + (u64)mask_tbl[sl & 3];
    if (ar < (s64)b) {
        acc += ((u64)(mask_tbl[0] ^ 0x3c6ef372u)) << 16;
    } else if (lv >= rv) {
        acc -= (u64)(mask_tbl[1] + 0x9e3779b9u);
    }
    if (acc == b) {
        return ar + 1;
    }
    return (s64)(acc ^ (u64)ar);
}
)",
},
      {
    .test_name = "DiModeMulDivModWithCalls",
    .function_name = "DiModeMulDivModWithCalls",
    .original_c = R"(
extern s64 FoldWideTick(s32 tag, s64 val, u64 extra);

s64 DiModeMulDivModWithCalls(s32 tag, s64 a, s64 b, u64 u) {
    s64 sdiv_d = (b & 0xfffLL) + 7LL;
    u64 umod_d = (u & 0xfffULL) + 11ULL;
    s64 prod = a * (b + 3LL);
    s64 quot = prod / sdiv_d;
    u64 rem = (u ^ (u64)a) % umod_d;
    s64 folded = FoldWideTick(tag, quot + (s64)rem, (u64)prod ^ rem);
    return folded + quot - (s64)rem;
}
)",
},
      {
    .test_name = "DiModeLargeConstAndWideningMul",
    .function_name = "DiModeLargeConstAndWideningMul",
    .original_c = R"(
u64 DiModeLargeConstAndWideningMul(const s32* sa, const u32* ua, u64* out, s32 n) {
    u64 acc = 0x123456789abcdef1ULL;
    s32 i;
    for (i = 0; i < n; i++) {
        s64 sp = (s64)sa[i] * (s64)(sa[i] ^ 0x13579bdf);
        u64 up = (u64)ua[i] * (u64)(ua[i] + 0x2468ace1u);
        u64 step = ((u64)sp + up) ^ 0xfedcba9876543217ULL;
        acc = (acc ^ step) + (up >> 17);
        out[i] = acc;
    }
    return acc;
}
)",
},
      {
    .test_name = "CfgSwitchWithFpAndLargeConst",
    .function_name = "CfgSwitchWithFpAndLargeConst",
    .original_c = R"(
extern f32 CommitSwitchSample(s32 op, f32 val, u32 tag);

f32 CfgSwitchWithFpAndLargeConst(s32 op, const f32* buf, u32 key) {
    f32 x = buf[0];
    f32 y = buf[1];
    f32 res = 0.0f;
    u32 tag = key ^ 0x13579bdfu;
    switch (op) {
        case 0:
            res = (x + y) / (y * y + 1.0f);
            tag += 0x2468ace1u;
            break;
        case 1:
            res = x * y * 1.5f;
        case 2:
            res = res + (x - y) * 0.25f;
            tag ^= 0x9e3779b9u;
            break;
        case 3:
            return (x * x - y) / (x * x + 2.0f);
        case 4:
            res = (f32)((s32)(key & 255u) * 3) + x;
            tag += 0x85ebca6bu;
            break;
        case 5:
            res = (y * 2.5f - x) / (x * x + 1.5f);
            break;
        case 6:
            res = x * 0.75f + y * 0.125f;
            tag ^= 0xc2b2ae35u;
            break;
        case 7:
            res = (x + 1.0f) * (y - 1.0f);
            break;
        default:
            res = x - y;
            break;
    }
    return CommitSwitchSample(op, res, tag);
}
)",
},
      {
    .test_name = "CfgNestedLoopEarlyExitSched",
    .function_name = "CfgNestedLoopEarlyExitSched",
    .original_c = R"(
f32 CfgNestedLoopEarlyExitSched(const f32* grid, s32 rows, s32 cols, f32 limit) {
    s32 r;
    s32 c;
    f32 total = 0.0f;
    for (r = 0; r < rows; r++) {
        f32 row_acc = 0.0f;
        s32 row_base = r * cols;
        for (c = 0; c < cols; c++) {
            f32 v = grid[row_base + c];
            f32 step;
            if (v < -1000.0f) {
                return -1.0f;
            }
            step = (v * 1.25f + 0.5f) / (v * v + 1.0f);
            row_acc += step;
            if (row_acc > limit) {
                break;
            }
        }
        total += row_acc * 0.5f;
    }
    return total;
}
)",
},
      {
    .test_name = "CfgDiamondChainSharedEpilogue",
    .function_name = "CfgDiamondChainSharedEpilogue",
    .original_c = R"(
struct DiamondOut {
    s32 code;
    f32 metric;
};

s32 CfgDiamondChainSharedEpilogue(s32 s_val, u32 u_val, f32 x, f32 thresh,
                                  struct DiamondOut* out) {
    s32 acc;
    f32 m;
    if (s_val < 0) {
        acc = (-s_val) + 17;
        m = x * 0.5f + 1.0f;
    } else {
        acc = (s_val ^ 0x13579bdf) + 17;
        m = x * 0.5f + 1.0f;
    }
    if (u_val > 0x00020000u) {
        acc = (acc << 2) ^ (s32)(u_val >> 5);
    } else {
        acc = (acc >> 1) + (s32)(u_val & 0xfffu);
    }
    if (m < thresh) {
        m = (m + thresh) / (thresh * thresh + 1.0f);
        acc += 31;
    } else {
        m = (m - thresh) * 0.75f;
        acc -= 19;
    }
    out->code = acc ^ 0x2468ace1;
    out->metric = m;
    return out->code;
}
)",
},
      {
    .test_name = "CfgStructUnionBitfieldPack",
    .function_name = "CfgStructUnionBitfieldPack",
    .original_c = R"(
union PacketWord {
    u32 raw_word;
    u8 bytes[4];
    struct {
        u32 kind : 4;
        s32 delta : 12;
        u32 flags : 6;
        u32 payload : 10;
    } bits;
};

u32 CfgStructUnionBitfieldPack(const u32* stream, u32* out_stream, s32 count) {
    u32 checksum = 0x5a7c3e19u;
    s32 i;
    for (i = 0; i < count; i++) {
        union PacketWord pw;
        s32 d;
        pw.raw_word = stream[i];
        d = pw.bits.delta;
        if (pw.bits.kind == 3u) {
            pw.bits.delta = (d >> 1) + 5;
            pw.bits.flags = (pw.bits.flags ^ 0x15u) & 0x3fu;
        } else if (d < 0) {
            pw.bits.payload = (pw.bits.payload + (u32)(-d)) & 0x3ffu;
            pw.bits.kind = (pw.bits.kind + 1u) & 0xfu;
        } else {
            pw.bits.payload = (pw.bits.payload ^ (u32)pw.bytes[0]) & 0x3ffu;
        }
        out_stream[i] = pw.raw_word;
        checksum = (checksum ^ pw.raw_word) + ((u32)pw.bytes[3] << 4);
    }
    return checksum;
}
)",
},
      {
    .test_name = "CfgVariadicSwitchDispatch",
    .function_name = "CfgVariadicSwitchDispatch",
    .original_c = R"(
extern s32 LogVariadicItem(s32 idx, s32 val, f64 running);

s32 CfgVariadicSwitchDispatch(s32 mode_count, const u8* ops, ...) {
    char* ap = (char*)__builtin_next_arg(ops);
    f64 f_acc = 0.0;
    s32 i_acc = 0;
    s32 i;
    for (i = 0; i < mode_count; i++) {
        u8 op = ops[i];
        switch (op) {
            case 0: {
                s32 iv;
                ap = (char*)(((s32)ap + 3) & -4);
                iv = *(s32*)(void*)ap;
                ap += 4;
                i_acc += iv;
                break;
            }
            case 1: {
                u32 uv;
                ap = (char*)(((s32)ap + 3) & -4);
                uv = *(u32*)(void*)ap;
                ap += 4;
                i_acc ^= (s32)(uv & 0xffffu);
                break;
            }
            case 2: {
                f64 dv;
                ap = (char*)(((s32)ap + 7) & -8);
                dv = *(f64*)(void*)ap;
                ap += 8;
                f_acc += dv * 1.25;
                break;
            }
            case 3: {
                s64 qv;
                ap = (char*)(((s32)ap + 7) & -8);
                qv = *(s64*)(void*)ap;
                ap += 8;
                i_acc += (s32)(qv ^ (qv >> 32));
                break;
            }
            case 4: {
                s32 arg;
                ap = (char*)(((s32)ap + 3) & -4);
                arg = *(s32*)(void*)ap;
                ap += 4;
                i_acc += LogVariadicItem(i, arg, f_acc);
                break;
            }
            case 5:
                f_acc = f_acc * 0.5 + (f64)i_acc * 0.125;
                break;
            default:
                i_acc += (s32)op;
                break;
        }
    }
    return i_acc + (s32)f_acc;
}
)",
},
      {
    .test_name = "LargeFrameBufferWithCalls",
    .function_name = "LargeFrameBufferWithCalls",
    .original_c = R"(
extern s32 TransformLargeBuffer(s32* buf, s32 len, f64 scale);

f64 LargeFrameBufferWithCalls(const s32* src, s32 count, f64 scale, f64 bias) {
    s32 buf[9000];
    s32 i;
    s32 sum = 0;
    f64 acc = bias;
    if (count > 9000) {
        count = 9000;
    }
    for (i = 0; i < count; i++) {
        buf[i] = src[i] + i;
    }
    buf[0] ^= count;
    buf[8999] = count * 3 + 7;
    sum = TransformLargeBuffer(buf, count, scale);
    acc += (f64)(buf[0] + buf[8999]) * scale;
    sum += TransformLargeBuffer(buf, 9000, acc);
    return acc + (f64)(sum + buf[4500]);
}
)",
},
      {
    .test_name = "LargeFrameLeafFpOnly",
    .function_name = "LargeFrameLeafFpOnly",
    .original_c = R"(
f64 LargeFrameLeafFpOnly(const f64* in, s32 n) {
    f64 buf[4500];
    f64 a0 = in[0];
    f64 a1 = in[1];
    f64 a2 = in[2];
    f64 a3 = in[3];
    f64 a4 = in[4];
    f64 a5 = in[5];
    f64 a6 = in[6];
    f64 a7 = in[7];
    f64 a8 = in[8];
    f64 a9 = in[9];
    f64 a10 = in[10];
    f64 a11 = in[11];
    s32 i;
    if (n > 4500) {
        n = 4500;
    }
    for (i = 0; i < n; i++) {
        f64 v = in[i];
        buf[i] = v * a0 + a1;
        a2 = a2 + v * 0.25;
        a3 = a3 - v * 0.125;
        a4 = a4 + v * a5;
        a6 = a6 - v * a7;
        a8 = a8 + v * a9;
        a10 = a10 + v * a11;
    }
    buf[4499] = a0 + a1 + a11;
    return buf[0] + buf[4499] + a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11;
}
)",
},
      {
    .test_name = "AllocaDynamicArrayWithCalls",
    .function_name = "AllocaDynamicArrayWithCalls",
    .original_c = R"(
extern f64 ScoreDynamicArray(const s32* arr, s32 len, f64 bias);

f64 AllocaDynamicArrayWithCalls(const s32* src, s32 n, f64 scale, f64 bias) {
    s32* dyn = (s32*)__builtin_alloca((u32)(n * 4));
    s32 i;
    s32 checksum = 0;
    f64 total = bias;
    for (i = 0; i < n; i++) {
        s32 v = src[i] * 3 + i;
        dyn[i] = v;
        checksum ^= v;
    }
    for (i = 0; i < 3; i++) {
        total += ScoreDynamicArray(dyn, n, total) * scale;
        dyn[0] += checksum + i;
    }
    return total + (f64)checksum;
}
)",
},
      {
    .test_name = "AllocaWithFixedBufAndStackArgs",
    .function_name = "AllocaWithFixedBufAndStackArgs",
    .original_c = R"(
extern s32 CombineFixedAndDyn(s32* fixed_buf, u8* dyn_buf, s32 a, s32 b, s32 c, s32 d);

s32 AllocaWithFixedBufAndStackArgs(const s32* in, s32 count, s32 dyn_bytes,
                                   s32 seed, f64 weight) {
    s32 fixed_buf[32];
    u8* dyn_buf = (u8*)__builtin_alloca((u32)dyn_bytes);
    s32 i;
    s32 acc = seed;
    for (i = 0; i < 32; i++) {
        fixed_buf[i] = in[i] ^ seed;
    }
    for (i = 0; i < dyn_bytes; i++) {
        dyn_buf[i] = (u8)((in[i & 31] + i) & 0xff);
    }
    acc += CombineFixedAndDyn(fixed_buf, dyn_buf, count, dyn_bytes, fixed_buf[31],
                              (s32)(weight * 4.0));
    acc += CombineFixedAndDyn(fixed_buf, dyn_buf, acc, seed, (s32)dyn_buf[0], fixed_buf[0]);
    return acc + (s32)(weight * (f64)fixed_buf[15]);
}
)",
},
      {
    .test_name = "LargeStructPointerOffsetReload",
    .function_name = "LargeStructPointerOffsetReload",
    .original_c = R"(
struct LargeTailRecord {
    u8 pad[33000];
    s32 tail_i;
    f32 tail_f;
    f64 tail_d;
};

f64 LargeStructPointerOffsetReload(struct LargeTailRecord* dst,
                                   const struct LargeTailRecord* src,
                                   s32 delta, f32 scale, s32 extra_i, f64 extra_d) {
    struct LargeTailRecord local_rec;
    s32 head_byte = (s32)src->pad[0] + (s32)src->pad[32999];
    s32 iv = src->tail_i + delta + head_byte + extra_i;
    f32 fv = src->tail_f * scale + 1.5f;
    f64 dv = src->tail_d + extra_d + (f64)iv * 0.25 + (f64)fv;
    local_rec.pad[0] = (u8)(iv & 0xff);
    local_rec.pad[32999] = (u8)((iv >> 8) & 0xff);
    local_rec.tail_i = iv ^ 0x55aa;
    local_rec.tail_f = fv * 0.5f;
    local_rec.tail_d = dv + 2.0;
    dst->pad[0] = local_rec.pad[0];
    dst->pad[32999] = local_rec.pad[32999];
    dst->tail_i = local_rec.tail_i + 1;
    dst->tail_f = local_rec.tail_f + scale;
    dst->tail_d = local_rec.tail_d + (f64)local_rec.tail_i;
    return dst->tail_d + (f64)dst->tail_i;
}
)",
},
      {
    .test_name = "BlockMoveUnalignedOddByteSizes",
    .function_name = "BlockMoveUnalignedOddByteSizes",
    .original_c = R"(
struct Unaligned11 {
    u8 b[11];
};
struct Unaligned19 {
    u8 b[19];
};

s32 BlockMoveUnalignedOddByteSizes(struct Unaligned11* dst11,
                                   const struct Unaligned11* src11,
                                   struct Unaligned19* dst19,
                                   const struct Unaligned19* src19) {
    *dst11 = *src11;
    *dst19 = *src19;
    return (s32)dst11->b[0] + (s32)dst11->b[10] + (s32)dst19->b[0] + (s32)dst19->b[18];
}
)",
},
      {
    .test_name = "BlockMoveHalfwordAlignedTail",
    .function_name = "BlockMoveHalfwordAlignedTail",
    .original_c = R"(
struct Half10 {
    s16 h[5];
};
struct Half18 {
    s16 h[9];
};

s32 BlockMoveHalfwordAlignedTail(struct Half10* dst10, const struct Half10* src10,
                                 struct Half18* dst18, const struct Half18* src18) {
    *dst10 = *src10;
    *dst18 = *src18;
    return (s32)dst10->h[0] + (s32)dst10->h[4] + (s32)dst18->h[0] + (s32)dst18->h[8];
}
)",
},
      {
    .test_name = "BlockMoveGlobalToGlobalConstAddr",
    .function_name = "BlockMoveGlobalToGlobalConstAddr",
    .original_c = R"(
struct GlobalBlock20 {
    s32 w[5];
};
struct GlobalBlock40 {
    s32 w[10];
};
struct GlobalUnaligned12 {
    u8 b[12];
};

extern struct GlobalBlock20 g_blk20_src;
extern struct GlobalBlock20 g_blk20_dst;
extern struct GlobalBlock40 g_blk40_src;
extern struct GlobalBlock40 g_blk40_dst;
extern struct GlobalUnaligned12 g_ublk12_src;
extern struct GlobalUnaligned12 g_ublk12_dst;

s32 BlockMoveGlobalToGlobalConstAddr(s32 mode) {
    if (mode == 0) {
        g_blk20_dst = g_blk20_src;
        return g_blk20_dst.w[4];
    } else if (mode == 1) {
        g_blk40_dst = g_blk40_src;
        return g_blk40_dst.w[9];
    }
    g_ublk12_dst = g_ublk12_src;
    return (s32)g_ublk12_dst.b[11];
}
)",
},
      {
    .test_name = "BlockMoveBeforeReturnAndBranch",
    .function_name = "BlockMoveBeforeReturnAndBranch",
    .original_c = R"(
struct Aligned16 {
    s32 w[4];
};
struct Unaligned12 {
    u8 b[12];
};

void BlockMoveBeforeReturnAndBranch(struct Aligned16* dst16,
                                    const struct Aligned16* src16,
                                    struct Unaligned12* dst12,
                                    const struct Unaligned12* src12,
                                    s32 sel) {
    if (sel > 0) {
        *dst12 = *src12;
        return;
    } else if (sel < 0) {
        *dst16 = *src16;
        return;
    }
    *dst16 = *src16;
}
)",
},
      {
    .test_name = "BlockMoveHighRegPressureSingleScratch",
    .function_name = "BlockMoveHighRegPressureSingleScratch",
    .original_c = R"(
struct Byte17 {
    u8 b[17];
};
struct Word20 {
    s32 w[5];
};
extern s32 TouchScratch(s32 a, s32 b);

s32 BlockMoveHighRegPressureSingleScratch(struct Byte17* d17, const struct Byte17* s17,
                                          struct Word20* d20, const struct Word20* s20,
                                          const s32* in) {
    s32 r0 = in[0];
    s32 r1 = in[1];
    s32 r2 = in[2];
    s32 r3 = in[3];
    s32 r4 = in[4];
    s32 r5 = in[5];
    s32 r6 = in[6];
    s32 r7 = in[7];
    s32 r8 = in[8];
    s32 r9 = in[9];
    s32 r10 = in[10];
    s32 r11 = in[11];
    *d17 = *s17;
    r0 += r1 ^ r2;
    r3 += r4 ^ r5;
    *d20 = *s20;
    r6 += TouchScratch(r0 + r3, r7 + r8);
    return r0 + r1 + r2 + r3 + r4 + r5 + r6 + r7 + r8 + r9 + r10 + r11 +
           (s32)d17->b[16] + d20->w[4];
}
)",
},
      {
    .test_name = "ReloadSpilledBasePointersNonZeroOffsets",
    .function_name = "ReloadSpilledBasePointersNonZeroOffsets",
    .original_c = R"(
extern s32 StepPtrs(s32 a, s32 b);

s32 ReloadSpilledBasePointersNonZeroOffsets(s32** table, s32 n) {
    s32* p0 = table[0];
    s32* p1 = table[1];
    s32* p2 = table[2];
    s32* p3 = table[3];
    s32* p4 = table[4];
    s32* p5 = table[5];
    s32* p6 = table[6];
    s32* p7 = table[7];
    s32* p8 = table[8];
    s32* p9 = table[9];
    s32* p10 = table[10];
    s32* p11 = table[11];
    s32* p12 = table[12];
    s32* p13 = table[13];
    s32 acc = StepPtrs(p0[1], p1[2]);
    acc += p0[3] + p1[4] + p2[5] + p3[6] + p4[7] + p5[8] + p6[9];
    acc += StepPtrs(acc, n);
    acc += p7[2] + p8[3] + p9[4] + p10[5] + p11[6] + p12[7] + p13[8];
    p0[2] = acc ^ p13[1];
    p1[3] = acc + p12[2];
    p2[4] = acc - p11[3];
    p3[5] = acc ^ p10[4];
    p4[6] = acc + p9[5];
    p5[7] = acc - p8[6];
    p6[8] = acc ^ p7[7];
    return acc + p0[5] + p7[9] + p13[3];
}
)",
},
      {
    .test_name = "ReloadSecondaryCrossClassHiLoFprGpr",
    .function_name = "ReloadSecondaryCrossClassHiLoFprGpr",
    .original_c = R"(
union Bits64 {
    f64 d;
    s64 q;
    u32 w[2];
};
union Bits32 {
    f32 f;
    s32 i;
};
extern f64 MixCrossClass(f64 x, s32 k);

f64 ReloadSecondaryCrossClassHiLoFprGpr(const s32* ia, const f64* da, s32 n) {
    s32 a0 = ia[0], a1 = ia[1], a2 = ia[2], a3 = ia[3];
    s32 a4 = ia[4], a5 = ia[5], a6 = ia[6], a7 = ia[7];
    s32 a8 = ia[8], a9 = ia[9], a10 = ia[10], a11 = ia[11];
    f64 f0 = da[0], f1 = da[1], f2 = da[2], f3 = da[3];
    f64 f4 = da[4], f5 = da[5], f6 = da[6], f7 = da[7];
    s32 p0 = a0 * a1;
    s32 q0 = a2 / (a3 | 1);
    s32 r0 = a2 % (a3 | 1);
    s32 p1 = a4 * a5;
    s32 q1 = a6 / (a7 | 1);
    s32 r1 = a6 % (a7 | 1);
    s32 p2 = a8 * a9;
    s32 q2 = a10 / (a11 | 1);
    union Bits64 u0, u1;
    union Bits32 v0;
    u0.d = f0 * f1 + (f64)p0 + (f64)q0;
    u0.q += ((s64)p1 << 32) | (u32)r0;
    u1.d = MixCrossClass(u0.d + f2 + f3 + f4 + f5 + f6 + f7, p2 + q1 + r1 + q2);
    v0.f = (f32)(u1.d + f0 - f1);
    u1.w[0] ^= (u32)(v0.i + p0 + p1 + p2 + q0 + q1 + q2 + r0 + r1 + a0 + a5 + a11 + n);
    return u1.d + u0.d + f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7;
}
)",
},
      {
    .test_name = "ReloadSubwordAndDiModeSubregSpillStress",
    .function_name = "ReloadSubwordAndDiModeSubregSpillStress",
    .original_c = R"(
extern s32 FoldSubword(s32 a, s32 b, s32 c);

s64 ReloadSubwordAndDiModeSubregSpillStress(const s8* sb, const u8* ub,
                                            const s16* sh, const u16* uh,
                                            const s64* qa, s32 n) {
    s8 b0 = sb[0], b1 = sb[1], b2 = sb[2];
    u8 u0 = ub[0], u1 = ub[1], u2 = ub[2];
    s16 h0 = sh[0], h1 = sh[1], h2 = sh[2];
    u16 w0 = uh[0], w1 = uh[1], w2 = uh[2];
    s64 q0 = qa[0], q1 = qa[1], q2 = qa[2], q3 = qa[3];
    s32 t = FoldSubword((s32)b0 + (s32)u0, (s32)h0 + (s32)w0, (s32)(q0 >> 32));
    s32 lo = (s32)(q0 & 0xffffffffLL) ^ (s32)(q1 & 0xffffffffLL);
    s32 hi = (s32)(q2 >> 32) + (s32)(q3 >> 32);
    s8 nb = (s8)(t + b1 + b2);
    u8 nu = (u8)(lo ^ u1 ^ u2);
    s16 nh = (s16)(hi + h1 - h2);
    u16 nw = (u16)(t ^ w1 ^ w2);
    s32 t2 = FoldSubword((s32)nb + (s32)nu, (s32)nh + (s32)nw, n);
    q0 += ((s64)t2 << 16) ^ (s64)(s32)b0 ^ (s64)(u32)u0;
    q1 -= ((s64)(s32)h0 << 8) + (s64)(u32)w0;
    q2 ^= (s64)b1 + (s64)u1 + (s64)h1 + (s64)w1;
    q3 += (s64)b2 + (s64)u2 + (s64)h2 + (s64)w2 + (s64)nb + (s64)nu + (s64)nh + (s64)nw;
    return q0 + q1 + q2 + q3;
}
)",
},
      {
    .test_name = "CallerSaveEndOfBlockJumpRestore",
    .function_name = "CallerSaveEndOfBlockJumpRestore",
    .original_c = R"(
extern s32 PingSide(s32 x);

f64 CallerSaveEndOfBlockJumpRestore(const s32* ia, const f64* da,
                                    s32 n, s32 cond, s32 cond2) {
    s32 v0 = ia[0], v1 = ia[1], v2 = ia[2], v3 = ia[3];
    s32 v4 = ia[4], v5 = ia[5], v6 = ia[6], v7 = ia[7];
    s32 v8 = ia[8], v9 = ia[9], v10 = ia[10], v11 = ia[11];
    f64 d0 = da[0], d1 = da[1], d2 = da[2], d3 = da[3];
    f64 d4 = da[4], d5 = da[5], d6 = da[6], d7 = da[7];
    f64 d8 = da[8], d9 = da[9];
    s32 i, res = 0;
    for (i = 0; i < n; i++) {
        v0 += i; v1 ^= i; v2 += i + 1; v3 ^= i + 2;
        v4 += i + 3; v5 ^= i + 4; v6 += i + 5; v7 ^= i + 6;
        v8 += i + 7; v9 ^= i + 8; v10 += i + 9; v11 ^= i + 10;
        d0 += 1.0; d1 += 2.0; d2 += 3.0; d3 += 4.0; d4 += 5.0;
        d5 += 6.0; d6 += 7.0; d7 += 8.0; d8 += 9.0; d9 += 10.0;
    }
    if (cond > 0) {
        res = PingSide(cond);
        if (cond2 > 0) {
            res += 7;
        } else {
            res -= 3;
        }
    }
    for (i = 0; i < n; i++) {
        v0 ^= i; v1 += i; v2 ^= i; v3 += i;
        v4 ^= i; v5 += i; v6 ^= i; v7 += i;
        v8 ^= i; v9 += i; v10 ^= i; v11 += i;
        d0 += 0.5; d1 += 0.5; d2 += 0.5; d3 += 0.5; d4 += 0.5;
        d5 += 0.5; d6 += 0.5; d7 += 0.5; d8 += 0.5; d9 += 0.5;
    }
    return (f64)(res + v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11) +
           d0 + d1 + d2 + d3 + d4 + d5 + d6 + d7 + d8 + d9;
}
)",
},
      {
    .test_name = "CallerSaveDiModeSubregUpdateAcrossCalls",
    .function_name = "CallerSaveDiModeSubregUpdateAcrossCalls",
    .original_c = R"(
union U64Pair {
    u64 q;
    u32 w[2];
};
extern u32 NextWord(u32 seed);

u64 CallerSaveDiModeSubregUpdateAcrossCalls(const u64* in, s32 n, u32 seed) {
    union U64Pair q0, q1, q2, q3, q4, q5;
    s32 i;
    u32 w0;
    q0.q = in[0]; q1.q = in[1]; q2.q = in[2];
    q3.q = in[3]; q4.q = in[4]; q5.q = in[5];
    for (i = 0; i < n; i++) {
        q0.w[1] ^= seed + (u32)i; q0.w[0] += (u32)i;
        q1.w[0] += seed ^ (u32)i; q1.w[1] ^= (u32)i;
        q2.w[1] ^= seed + (u32)i; q2.w[0] += (u32)i;
        q3.w[0] += seed ^ (u32)i; q3.w[1] ^= (u32)i;
        q4.w[1] ^= seed + (u32)i; q4.w[0] += (u32)i;
        q5.w[0] += seed ^ (u32)i; q5.w[1] ^= (u32)i;
    }
    w0 = NextWord(seed);
    q0.w[1] = w0;
    q3.w[0] = w0 ^ 1;
    q4.w[1] = w0 + 2;
    q5.w[0] = w0 ^ 3;
    for (i = 0; i < n; i++) {
        q0.w[1] += (u32)i; q1.w[0] ^= (u32)i;
        q2.w[1] += (u32)i; q3.w[0] ^= (u32)i;
        q4.w[1] += (u32)i; q5.w[0] ^= (u32)i;
    }
    return q0.q + q1.q + q2.q + q3.q + q4.q + q5.q;
}
)",
},
      {
    .test_name = "CallerSaveLargeFrameRegEquivAddress",
    .function_name = "CallerSaveLargeFrameRegEquivAddress",
    .original_c = R"(
extern s32 ProbeLarge(u8* buf, s32 x);

s32 CallerSaveLargeFrameRegEquivAddress(const s32* in, s32 n, s32 idx) {
    u8 big[33000];
    s32 v0 = in[0], v1 = in[1], v2 = in[2], v3 = in[3];
    s32 v4 = in[4], v5 = in[5], v6 = in[6], v7 = in[7];
    s32 v8 = in[8], v9 = in[9], v10 = in[10], v11 = in[11];
    s32 v12 = in[12], v13 = in[13];
    s32 sp0 = in[14], sp1 = in[15];
    s32 i, r;
    big[0] = (u8)sp0;
    big[32999] = (u8)sp1;
    for (i = 0; i < n; i++) {
        v0 += i; v1 ^= i; v2 += i; v3 ^= i;
        v4 += i; v5 ^= i; v6 += i; v7 ^= i;
        v8 += i; v9 ^= i; v10 += i; v11 ^= i;
        v12 += i; v13 ^= i;
    }
    r = ProbeLarge(big, sp0 + idx);
    r += sp0 ^ sp1;
    for (i = 0; i < n; i++) {
        v0 ^= i; v1 += i; v2 ^= i; v3 += i;
        v4 ^= i; v5 += i; v6 ^= i; v7 += i;
        v8 ^= i; v9 += i; v10 ^= i; v11 += i;
        v12 ^= i; v13 += i;
    }
    return r + v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13 +
           (s32)big[0] + (s32)big[32999];
}
)",
},
      {
    .test_name = "LocalAllocRegCopy2LeafTransform",
    .function_name = "LocalAllocRegCopy2LeafTransform",
    .original_c = R"(
union Copy2Word64 {
    u64 q;
    u32 w[2];
};

u64 LocalAllocRegCopy2LeafTransform(u64 x, u32 k, s32 n) {
    s32 i;
    for (i = 0; i < n; i++) {
        union Copy2Word64 u;
        u.q = x;
        u.w[1] = k + (u32)i;
        x = u.q;
        k ^= (u32)(x >> 32);
    }
    return x;
}
)",
},
      {
    .test_name = "LocalAllocRegCopy2CallCrossing",
    .function_name = "LocalAllocRegCopy2CallCrossing",
    .original_c = R"(
union Copy2CallWord64 {
    u64 q;
    u32 w[2];
};
extern u32 StepCopy2(u32 a);

u64 LocalAllocRegCopy2CallCrossing(u64 x, u32 k, s32 n) {
    s32 i;
    x ^= (u64)StepCopy2(k);
    for (i = 0; i < n; i++) {
        union Copy2CallWord64 u;
        u.q = x;
        u.w[1] = StepCopy2(k + (u32)i);
        x = u.q;
        k ^= (u32)(x >> 32);
    }
    return x;
}
)",
},
      {
    .test_name = "LocalAllocCrossBlockSingleUseEquivDelete",
    .function_name = "LocalAllocCrossBlockSingleUseEquivDelete",
    .original_c = R"(
extern s32 SinkOne(s32 x);
extern f64 SinkDouble(f64 d);

s32 LocalAllocCrossBlockSingleUseEquivDelete(s32 a0, s32 a1, s32 a2, s32 a3,
                                             s32 p4, s32 p5, s32 p6, f64 p7) {
    s32 acc = a0 + a1 + a2 + a3;
    s32 big_const = 0x12345678;
    if (acc > 0) {
        acc += SinkOne(p4);
    } else {
        acc -= SinkOne(p5);
    }
    if (a0 & 1) {
        acc ^= p6;
        acc += (s32)SinkDouble(p7);
    } else {
        acc += big_const;
    }
    return acc;
}
)",
},
      {
    .test_name = "LocalAllocSingleBlockMultiWordInterlock",
    .function_name = "LocalAllocSingleBlockMultiWordInterlock",
    .original_c = R"(
s64 LocalAllocSingleBlockMultiWordInterlock(const s64* qa, const f64* da,
                                            const s32* ia, s32 shift) {
    s64 q0 = qa[0], q1 = qa[1], q2 = qa[2];
    f64 d0 = da[0], d1 = da[1], d2 = da[2];
    s32 i0 = ia[0], i1 = ia[1], i2 = ia[2], i3 = ia[3];
    s64 s0 = (q0 << (shift & 15)) + (q1 >> 3);
    s64 s1 = (q1 - q2) ^ (((s64)i0 << 32) | (u32)i1);
    s64 s2 = (s0 + s1) * (s64)(i2 | 1);
    f64 f0 = (d0 * d1 + d2) - (f64)i3;
    f64 f1 = (f0 + d0) * (d1 - d2);
    return (s2 ^ (q0 + q2)) + (s64)f1;
}
)",
},
      {
    .test_name = "LocalAllocCopy1HardRegAndLiveLengthFloor",
    .function_name = "LocalAllocCopy1HardRegAndLiveLengthFloor",
    .original_c = R"(
extern s32 SinkFourArgs(s32 a, s32 b, s32 c, s32 d);

s32 LocalAllocCopy1HardRegAndLiveLengthFloor(const s32* p, s32 k, s32 m) {
    s32 x = p[0] * k + 3;
    s32 y = p[1] ^ k;
    s32 z = p[2] + m;
    s32 r0 = SinkFourArgs(x, x + 1, x ^ 7, y);
    s32 r1 = SinkFourArgs(z, z - 3, z ^ 11, y + r0);
    return r0 + r1 + y;
}
)",
},
      {
    .test_name = "ReorgChainedCondBranchesSharedTarget",
    .function_name = "ReorgChainedCondBranchesSharedTarget",
    .original_c = R"(
extern void ReorgPingVoid(void);
extern s32 ReorgSideCalc(s32 a, s32 b);

s32 ReorgChainedCondBranchesSharedTarget(s32 a, s32 b, s32 c, s32 d, s32* out) {
    s32 s0 = ReorgSideCalc(a, b);
    s32 s1 = ReorgSideCalc(c, d);
    if (a == 0) {
        goto shared_merge;
    }
    if (b == 0) {
        s0 += 13;
        *out = s0;
        goto alt_exit;
    }
    if (c < 0) {
        goto shared_merge;
    }
    if (d > 0) {
        ReorgPingVoid();
        goto shared_merge;
    }
    s1 ^= 0x35;
    goto alt_exit;

shared_merge:
    s0 = s0 + s1 + 7;
    s1 = (s1 << 2) ^ a;
    *out = s0;
alt_exit:
    return s0 + s1;
}
)",
},
      {
    .test_name = "ReorgPostCallDelaySlotSplitAndFill",
    .function_name = "ReorgPostCallDelaySlotSplitAndFill",
    .original_c = R"(
extern void ReorgBarrierVoid(void);
extern s32 ReorgStepVal(s32 v);

s64 ReorgPostCallDelaySlotSplitAndFill(s64 q0, s64 q1, s32 k, s32 flag) {
    s64 acc = q0;
    s32 extra = k;
    if (flag != 0) {
        ReorgBarrierVoid();
        acc = (~q0) ^ q1;
    } else {
        ReorgBarrierVoid();
        acc = (q0 + q1) - (s64)extra;
    }
    if (k > 3) {
        extra = ReorgStepVal(extra);
        ReorgBarrierVoid();
        acc = acc + (q0 & q1);
        extra = extra + 19;
    }
    return acc + (s64)extra;
}
)",
},
      {
    .test_name = "ReorgDiamondStealFallthroughAndMerge",
    .function_name = "ReorgDiamondStealFallthroughAndMerge",
    .original_c = R"(
s32 ReorgDiamondStealFallthroughAndMerge(s32 a, s32 b, s32 c, s32* dst) {
    s32 res = a + b;
    s32 tag = c;
    if (a > 0) {
        res = res * 3 + 5;
        tag = tag + 11;
    } else if (b > 0) {
        res = res * 3 + 5;
        tag = tag + 17;
    } else {
        res = (res ^ 0x1f) + 5;
        tag = tag + 11;
    }
    if (c == 0) {
        dst[0] = res;
        return res + 1;
    }
    if (c == 1) {
        dst[0] = res;
        return res + 2;
    }
    dst[0] = res;
    return res + tag;
}
)",
},
      {
    .test_name = "ReorgMultiArmRedundantAndThreadFill",
    .function_name = "ReorgMultiArmRedundantAndThreadFill",
    .original_c = R"(
s32 ReorgMultiArmRedundantAndThreadFill(const s32* arr, s32 n, s32 mode, s32 base) {
    s32 i = 0;
    s32 acc = base + 1;
    s32 aux = 0;
    while (i < n) {
        s32 v = arr[i];
        if (mode == 0) {
            acc = base + 1;
            aux = v + 3;
        } else if (mode == 1) {
            if (v > 0) {
                aux = v * 5;
                acc += aux;
            } else {
                aux = v - 7;
                acc ^= aux;
            }
        } else if (mode == 2) {
            aux = v + 3;
            acc -= aux;
        } else {
            acc = base + 1;
            aux = v ^ 9;
        }
        acc += aux;
        i++;
    }
    return acc + aux;
}
)",
},
      {
    .test_name = "ReorgRelaxDelaySlotsBranchesAndSkips",
    .function_name = "ReorgRelaxDelaySlotsBranchesAndSkips",
    .original_c = R"(
extern s32 ReorgCheckExternal(s32 x);

s32 ReorgRelaxDelaySlotsBranchesAndSkips(s32 a, s32 b, s32 c, s32* out0, s32* out1) {
    s32 best = a;
    if (b > best) {
        best = b;
    }
    if (c > best) {
        *out0 = c;
    }
    if (a < 0) {
        if (b < 0) {
            if (c < 0) {
                return best;
            }
            return a + b;
        }
        return ReorgCheckExternal(best);
    }
    if (b == 0) {
        *out1 = best + 1;
        return 0;
    }
    if (c == 0) {
        return best ^ 0x5a;
    }
    *out1 = best;
    return best + c;
}
)",
},
      {
    .test_name = "SchedDiModeArithShiftNegNotSplits",
    .function_name = "SchedDiModeArithShiftNegNotSplits",
    .original_c = R"(
s64 SchedDiModeArithShiftNegNotSplits(s64 a, s64 b, u64 c, u64 d, s32 sh) {
    s64 s0 = a + b;
    s64 s1 = a - b;
    s64 s2 = s0 + 17LL;
    s64 n0 = -s1;
    s64 c0 = ~s2;
    s64 nor0 = ~(s0 | s1);
    u64 u0 = (c + d) & (~d);
    u64 u1 = (c ^ d) | (c - d);
    u64 sh0 = (u0 << (sh & 7)) ^ (u1 >> ((sh + 3) & 7));
    s64 comb = (n0 + c0) ^ nor0;
    return comb + (s64)(sh0 + u0) - (s64)u1;
}
)",
},
      {
    .test_name = "SchedDiModeCompareBranchSelectBitwise",
    .function_name = "SchedDiModeCompareBranchSelectBitwise",
    .original_c = R"(
u64 SchedDiModeCompareBranchSelectBitwise(s64 a, s64 b, u64 x, u64 y, s32 rot) {
    u32 r = (u32)(rot & 31) + 1U;
    u64 rot_x = (x << r) | (x >> (64U - r));
    u64 rot_y = (y << 13) | (y >> 51);
    u64 mix = ~(rot_x | rot_y) ^ (x & y);
    s64 sel;
    if (a < b) {
        sel = (a ^ b) + (s64)mix;
    } else if (a == b) {
        sel = (~a) + (s64)rot_x;
    } else {
        sel = (a - b) | (s64)rot_y;
    }
    if (x >= y) {
        mix = (mix + (u64)sel) ^ (~x);
    } else {
        mix = (mix - (u64)sel) & (y | 0x10001ULL);
    }
    return mix ^ (u64)sel;
}
)",
},
      {
    .test_name = "SchedDfModeLoadStoreDivSqrtIntMix",
    .function_name = "SchedDfModeLoadStoreDivSqrtIntMix",
    .original_c = R"(
extern f64 sqrt(f64 x);

union DfRawBits {
    f64 d;
    u64 q;
};

f64 SchedDfModeLoadStoreDivSqrtIntMix(f64* out_d, const f64* in_d,
                                      s32* out_i, const s32* in_i, s32 k) {
    f64 d0 = in_d[0];
    f64 d1 = in_d[1];
    f64 d2 = in_d[2];
    f64 d3 = in_d[3];
    s32 i0 = in_i[0];
    s32 i1 = in_i[1] | 1;
    s32 i2 = in_i[2];
    s32 i3 = in_i[3] | 1;
    f64 sq0 = sqrt(d0 * d0 + d1 * d1 + 1.0);
    s32 q0 = i0 / i1;
    s32 r0 = i0 % i1;
    f64 dv0 = (d2 + d3) / (sq0 + 0.5);
    s32 p0 = (i2 * k) + (q0 * i3);
    s32 q1 = (i2 + r0) / i3;
    f64 dv1 = (d0 - d2) / (d1 * d1 + 2.0);
    f64 sq1 = sqrt(d2 * d2 + d3 * d3 + 4.0);
    union DfRawBits tmp;
    tmp.d = dv0 + dv1;
    out_d[0] = sq0 + dv0;
    out_d[1] = sq1 - dv1;
    out_d[2] = tmp.d;
    out_i[0] = p0 + q1;
    out_i[1] = r0 ^ q0;
    return out_d[0] + out_d[1] + tmp.d + (f64)(p0 - q1);
}
)",
},
      {
    .test_name = "SchedMixedDfSfDiSiConversionsPressure",
    .function_name = "SchedMixedDfSfDiSiConversionsPressure",
    .original_c = R"(
f64 SchedMixedDfSfDiSiConversionsPressure(const f64* da, const f32* fa,
                                          const s64* qa, const s32* ia,
                                          f32* out_f, s64* out_q, s32* out_i) {
    f64 d0 = da[0], d1 = da[1], d2 = da[2], d3 = da[3];
    f32 f0 = fa[0], f1 = fa[1], f2 = fa[2], f3 = fa[3];
    s64 q0 = qa[0], q1 = qa[1];
    s32 i0 = ia[0], i1 = ia[1], i2 = ia[2], i3 = ia[3];
    f32 tf0 = (f32)(d0 + d1) + f0;
    f32 tf1 = (f32)(d2 - d3) * f1;
    f64 ed0 = (f64)f2 + (f64)f3 + (f64)i0;
    f64 ed1 = (f64)tf0 * (f64)tf1 - (f64)i1;
    s32 fi0 = (s32)(d0 * 2.5 + ed0);
    s32 fi1 = (s32)(tf0 * 3.0f - f2);
    s64 nq0 = (q0 + (s64)fi0) ^ ((s64)i2 << 16);
    s64 nq1 = (q1 - (s64)fi1) + (s64)(s32)ed1;
    f32 sf_sum = (f32)i3 + tf0 + tf1 + (f32)ed0;
    out_f[0] = tf0;
    out_f[1] = sf_sum;
    out_q[0] = nq0;
    out_q[1] = nq1;
    out_i[0] = fi0 + (s32)nq0;
    out_i[1] = fi1 ^ (s32)(nq1 >> 32);
    return ed0 + ed1 + (f64)sf_sum + (f64)(s32)(nq0 + nq1);
}
)",
},
      {
    .test_name = "SchedPendingListsFlushVolatileAlias",
    .function_name = "SchedPendingListsFlushVolatileAlias",
    .original_c = R"(
struct SchedIoBlock {
    s32 a;
    s32 b;
    s32 c;
    s32 d;
};

extern s32 g_sched_alias0;
extern s32 g_sched_alias1;
static s32 s_sched_local0 = 7;
static s32 s_sched_local1 = 13;

u32 SchedPendingListsFlushVolatileAlias(volatile u32* mmio, s32* buf,
                                        struct SchedIoBlock* blk, s32 seed) {
    u32 v0, v1, v2, v3, v4, v5;
    s32 t0, t1, t2, t3;
    buf[0] = seed + 1;
    v0 = mmio[0];
    blk->a = (s32)v0 + buf[1];
    g_sched_alias0 = blk->a ^ 3;
    mmio[1] = (u32)g_sched_alias0;
    buf[2] = buf[0] + s_sched_local0;
    s_sched_local1 = buf[2] + blk->b;
    v1 = mmio[2];
    buf[3] = (s32)v1 + g_sched_alias1;
    blk->b = buf[3] - buf[1];
    g_sched_alias1 = blk->b + 5;
    mmio[3] = (u32)blk->b;
    buf[4] = buf[2] ^ buf[3];
    s_sched_local0 = buf[4] + blk->c;
    v2 = mmio[0];
    blk->c = (s32)v2 + buf[5];
    buf[5] = blk->c + g_sched_alias0;
    mmio[1] = (u32)buf[5];
    buf[6] = buf[4] + s_sched_local1;
    blk->d = buf[6] ^ blk->a;
    v3 = mmio[2];
    g_sched_alias0 = (s32)v3 + blk->d;
    buf[7] = g_sched_alias0 - buf[6];
    mmio[3] = (u32)buf[7];
    s_sched_local1 = buf[7] + buf[0];
    blk->a = s_sched_local1 ^ buf[2];
    v4 = mmio[0];
    buf[8] = (s32)v4 + blk->a;
    g_sched_alias1 = buf[8] + buf[3];
    mmio[1] = (u32)g_sched_alias1;
    blk->b = buf[8] ^ buf[4];
    buf[9] = blk->b + s_sched_local0;
    v5 = mmio[2];
    blk->c = (s32)v5 + buf[9];
    buf[10] = blk->c + blk->d;
    mmio[3] = (u32)buf[10];
    t0 = buf[0] + buf[5] + buf[10];
    t1 = blk->a + blk->b + blk->c + blk->d;
    t2 = g_sched_alias0 + g_sched_alias1;
    t3 = s_sched_local0 + s_sched_local1;
    buf[11] = t0 + t1;
    mmio[0] = (u32)(t2 ^ t3);
    return v0 + v1 + v2 + v3 + v4 + v5 + (u32)(t0 + t1 + t2 + t3);
}
)",
},
      {
    .test_name = "FinalOutputAddrConstExpressions",
    .function_name = "FinalOutputAddrConstExpressions",
    .original_c = R"(
struct AddrConstRecord {
    u8 head[16];
    s32 mid[8];
    s32 tail;
    s32 extra[4];
};

extern s32 g_addr_arr[32];
extern struct AddrConstRecord g_addr_rec;
extern s32 InspectConstPtrs(const s32* p0, const char* p1, const s32* p2);

static const s32* const kAddrConstPtrTable[4] = {
    &g_addr_arr[0],
    &g_addr_arr[17],
    &g_addr_rec.mid[3],
    &g_addr_rec.tail
};

s32 FinalOutputAddrConstExpressions(s32 idx, s32 delta) {
    static const s32 kLocalOffsets[4] = {3, 7, 11, 19};
    const s32* p_arr = &g_addr_arr[17];
    const char* p_tail = (const char*)&g_addr_rec.tail + 4;
    const s32* p_tab = kAddrConstPtrTable[idx & 3];
    s32 res = InspectConstPtrs(p_arr, p_tail, p_tab);
    return res + p_arr[0] + p_tab[0] + (s32)(u8)p_tail[0] + kLocalOffsets[idx & 3] + delta;
}
)",
},
      {
    .test_name = "FinalFunctionPointerDispatchTable",
    .function_name = "FinalFunctionPointerDispatchTable",
    .original_c = R"(
typedef s32 (*DispatchOpFn)(s32 a, s32 b);

extern s32 DispatchOpAdd(s32 a, s32 b);
extern s32 DispatchOpSub(s32 a, s32 b);
extern s32 DispatchOpXor(s32 a, s32 b);
extern s32 DispatchOpMix(s32 a, s32 b);
extern s32 g_dispatch_bias[8];

struct DispatchEntry {
    DispatchOpFn fn;
    const s32* bias_ptr;
};

static const DispatchOpFn kDirectOps[4] = {
    DispatchOpAdd,
    DispatchOpSub,
    DispatchOpXor,
    DispatchOpMix
};

static const struct DispatchEntry kRichOps[4] = {
    {DispatchOpAdd, &g_dispatch_bias[1]},
    {DispatchOpSub, &g_dispatch_bias[3]},
    {DispatchOpXor, &g_dispatch_bias[5]},
    {DispatchOpMix, &g_dispatch_bias[7]}
};

s32 FinalFunctionPointerDispatchTable(s32 sel, s32 x, s32 y) {
    s32 i = sel & 3;
    DispatchOpFn f0 = kDirectOps[i];
    const struct DispatchEntry* ent = &kRichOps[(sel >> 2) & 3];
    s32 r0 = f0(x, y);
    s32 r1 = ent->fn(r0, *ent->bias_ptr);
    return r0 + r1;
}
)",
},
      {
    .test_name = "FinalShortenBranchesSparseSwitchLongSpan",
    .function_name = "FinalShortenBranchesSparseSwitchLongSpan",
    .original_c = R"(
s32 FinalShortenBranchesSparseSwitchLongSpan(s32 code, s32 flag,
                                             volatile s32* out, const s32* in) {
    s32 acc = 0;
    switch (code) {
        case -12: acc = in[0] + 11; break;
        case -11: acc = in[1] * 3; break;
        case -10: acc = in[2] - 7; break;
        case -9:  acc = in[3] ^ 0x55; break;
        case -8:  acc = in[4] + in[0]; break;
        case -7:  acc = in[5] - in[1]; break;
        case -6:  acc = in[6] ^ in[2]; break;
        case -5:  acc = in[7] + 29; break;
        case 100: acc = in[0] * 7 + 1; break;
        case 200: acc = in[1] * 9 - 2; break;
        default:  acc = code ^ 0x13; break;
    }
    if (flag != 0) {
        s32 x0 = in[0] + acc;
        s32 x1 = in[1] ^ x0;
        s32 x2 = in[2] + x1;
        s32 x3 = in[3] - x2;
        out[0] = x0 * 3 + 1;
        out[1] = x1 * 5 + 2;
        out[2] = x2 * 7 + 3;
        out[3] = x3 * 9 + 4;
        out[4] = (x0 + x1) ^ 0x111;
        out[5] = (x1 + x2) ^ 0x222;
        out[6] = (x2 + x3) ^ 0x333;
        out[7] = (x3 + x0) ^ 0x444;
        out[8] = (x0 - x2) + in[4];
        out[9] = (x1 - x3) + in[5];
        out[10] = (x2 - x0) + in[6];
        out[11] = (x3 - x1) + in[7];
        out[12] = (x0 ^ in[4]) + 13;
        out[13] = (x1 ^ in[5]) + 17;
        out[14] = (x2 ^ in[6]) + 19;
        out[15] = (x3 ^ in[7]) + 23;
        out[16] = (x0 + in[7]) * 3;
        out[17] = (x1 + in[6]) * 5;
        out[18] = (x2 + in[5]) * 7;
        out[19] = (x3 + in[4]) * 9;
        out[20] = out[0] + out[1];
        out[21] = out[2] + out[3];
        out[22] = out[4] + out[5];
        out[23] = out[6] + out[7];
        acc = (x0 + x1 + x2 + x3) ^ out[23];
    }
    return acc + out[0];
}
)",
},
      {
    .test_name = "Jump2FourWayCrossJumpSharedTails",
    .function_name = "Jump2FourWayCrossJumpSharedTails",
    .original_c = R"(
struct CrossJumpResult {
    s32 tag;
    s32 code;
    f64 score;
};

extern f64 EvalCrossTail(s32 code, f64 x);

f64 Jump2FourWayCrossJumpSharedTails(s32 arm, s32 x, f64 scale,
                                     struct CrossJumpResult* out) {
    s32 code;
    f64 v;
    if (arm == 0) {
        code = x + 1;
        v = EvalCrossTail(code, scale * 1.5);
        out->tag = 10;
        out->code = code;
        out->score = v + scale;
        return out->score * 2.0;
    } else if (arm == 1) {
        code = x * 3;
        v = EvalCrossTail(code, scale * 1.5);
        out->tag = 10;
        out->code = code;
        out->score = v + scale;
        return out->score * 2.0;
    } else if (arm == 2) {
        code = x ^ 0x2a;
        v = EvalCrossTail(code, scale * 1.5);
        out->tag = 10;
        out->code = code;
        out->score = v + scale;
        return out->score * 2.0;
    } else {
        code = x - 7;
        v = EvalCrossTail(code, scale * 1.5);
        out->tag = 10;
        out->code = code;
        out->score = v + scale;
        return out->score * 2.0;
    }
}
)",
},
      // Checkpoint F3 Held-Out Blind Generalization Suite (28 functions across 7 categories)
      // Category 1: Large Frames, alloca, & Deep Stack Addressing
      {
    .test_name = "BlindF3LargeFrameCallChainWithFpState",
    .function_name = "BlindF3LargeFrameCallChainWithFpState",
    .original_c = R"(
extern s32 BlindF3FoldSlice(s32* slice, s32 len, f64 weight);
extern f64 BlindF3RefineMetric(s32 tag, f64 prev, f64 scale);

f64 BlindF3LargeFrameCallChainWithFpState(const s32* src, s32 count,
                                          f64 scale, f64 bias, s32 tag) {
    s32 work[9216];
    f64 stats[4];
    s32 i;
    s32 running_sum = tag;
    s32 fold_a;
    s32 fold_b;
    f64 weighted = bias;
    f64 peak = scale;
    if (count < 1) {
        count = 1;
    } else if (count > 9216) {
        count = 9216;
    }
    for (i = 0; i < count; i++) {
        s32 v = src[i & 63] * 3 + (i ^ tag);
        work[i] = v;
        running_sum += (v >> 2);
        if ((i & 15) == 0) {
            f64 sample = (f64)v * 0.0625;
            weighted += sample * scale;
            if (sample > peak) {
                peak = sample;
            }
        }
    }
    work[0] ^= running_sum;
    work[4608] = running_sum + count * 5;
    work[9215] = (tag << 4) - count;
    stats[0] = weighted;
    stats[1] = peak;
    fold_a = BlindF3FoldSlice(work, count, weighted);
    peak = BlindF3RefineMetric(tag + fold_a, peak, scale);
    stats[2] = peak + (f64)work[4608] * 0.5;
    fold_b = BlindF3FoldSlice(&work[4608], 4608, stats[2]);
    stats[3] = (f64)(fold_a + fold_b + work[0] + work[9215]) * scale;
    return stats[0] + stats[1] + stats[2] + stats[3] + (f64)running_sum;
}
)",
},
      {
    .test_name = "BlindF3AllocaBranchWithFixedStructAndStackArgs",
    .function_name = "BlindF3AllocaBranchWithFixedStructAndStackArgs",
    .original_c = R"(
struct BlindF3ScratchMeta {
    s32 tag;
    s32 count;
    u16 checksum;
    s16 delta;
    f64 factor;
};

extern s32 BlindF3CommitScratch(struct BlindF3ScratchMeta* meta,
                                const s32* fixed_ring,
                                const s32* dyn_buf,
                                s32 dyn_count,
                                s32 mode,
                                f64 weight,
                                f64 bias);

s32 BlindF3AllocaBranchWithFixedStructAndStackArgs(const s32* src, s32 raw_len,
                                                   s32 mode, f64 weight, f64 bias) {
    struct BlindF3ScratchMeta meta;
    s32 fixed_ring[24];
    s32* active_dyn;
    s32 alloc_n = (raw_len & 63) + 8;
    s32 i;
    s32 total = 0;
    meta.tag = mode ^ 0x2b;
    meta.count = alloc_n;
    meta.checksum = 0u;
    meta.delta = (s16)(raw_len & 255);
    meta.factor = weight * 1.5 + bias;
    for (i = 0; i < 24; i++) {
        fixed_ring[i] = src[i & 15] + i * 7 - mode;
        meta.checksum = (u16)(meta.checksum + (u16)(fixed_ring[i] & 0xff));
    }
    if ((mode & 1) != 0) {
        active_dyn = (s32*)__builtin_alloca((u32)(alloc_n * 4));
        for (i = 0; i < alloc_n; i++) {
            s32 val = src[i & 15] * 5 + fixed_ring[i % 24];
            active_dyn[i] = val ^ meta.tag;
            total += val;
        }
    } else {
        u8* byte_tmp = (u8*)__builtin_alloca((u32)(alloc_n * 2));
        active_dyn = fixed_ring;
        for (i = 0; i < alloc_n * 2; i++) {
            byte_tmp[i] = (u8)((src[i & 15] + i * 3) & 0xff);
            fixed_ring[i % 24] ^= (s32)byte_tmp[i];
            total += (s32)byte_tmp[i];
        }
        alloc_n = 24;
    }
    total += BlindF3CommitScratch(&meta, fixed_ring, active_dyn, alloc_n,
                                  mode, weight, bias);
    meta.delta = (s16)(meta.delta + (total & 63));
    total += BlindF3CommitScratch(&meta, fixed_ring, active_dyn, alloc_n,
                                  mode ^ 2, meta.factor, bias * 0.5);
    return total + (s32)meta.checksum + (s32)meta.delta + fixed_ring[23];
}
)",
},
      {
    .test_name = "BlindF3LargeOffsetStructArithmeticAndFp",
    .function_name = "BlindF3LargeOffsetStructArithmeticAndFp",
    .original_c = R"(
struct BlindF3PagedTable {
    u8 header_bytes[16400];
    s16 cells[8200];
    s16 tail_val;
    u8 tail_flags;
    u8 tail_pad;
    s32 tail_count;
    f32 gain;
    f64 energy;
};

f64 BlindF3LargeOffsetStructArithmeticAndFp(struct BlindF3PagedTable* dst,
                                            const struct BlindF3PagedTable* src,
                                            s32 step, f32 scale, f64 bias) {
    const u8* hdr_p = src->header_bytes + (step & 255);
    s16* dst_cell = dst->cells + (step & 127);
    const s16* src_cell = src->cells + (step & 127);
    s32 i;
    s32 acc_i = (s32)src->tail_val + src->tail_count;
    f32 local_gain = src->gain * scale;
    f64 total_energy = src->energy + bias;
    for (i = 0; i < 8; i++) {
        s16 c = (s16)(src_cell[i] + (s16)hdr_p[i * 4]);
        dst_cell[i] = (s16)(c - (s16)(i * 3));
        dst->header_bytes[(step + i) & 255] = (u8)((hdr_p[i] ^ src->tail_flags) + i);
        acc_i += (s32)c;
    }
    dst->cells[4096] = (s16)(src->cells[4096] + (s16)(acc_i & 0x7ff));
    if ((src->tail_flags & 4u) != 0u) {
        local_gain = local_gain * 1.25f + (f32)src->tail_val * 0.5f;
        total_energy += (f64)local_gain * 2.0;
    } else {
        local_gain = local_gain - 0.75f;
        total_energy -= (f64)acc_i * 0.125;
    }
    dst->tail_val = (s16)(src->tail_val + (s16)(acc_i & 255));
    dst->tail_flags = (u8)((src->tail_flags ^ 0x15u) | 1u);
    dst->tail_count = src->tail_count + acc_i;
    dst->gain = local_gain;
    dst->energy = total_energy + (f64)dst->cells[4096];
    return dst->energy + (f64)dst->gain + (f64)dst->tail_val;
}
)",
},
      {
    .test_name = "BlindF3LargeFrameLeafAccumulators",
    .function_name = "BlindF3LargeFrameLeafAccumulators",
    .original_c = R"(
f64 BlindF3LargeFrameLeafAccumulators(const f64* in_d, const s32* in_i, s32 n) {
    s32 ring[8400];
    f64 a0 = in_d[0];
    f64 a1 = in_d[1];
    f64 a2 = in_d[2];
    f64 a3 = in_d[3];
    f64 a4 = in_d[4];
    f64 a5 = in_d[5];
    f64 a6 = in_d[6];
    f64 a7 = in_d[7];
    f64 a8 = in_d[8];
    f64 a9 = in_d[9];
    s32 i;
    s32 span = n;
    if (span < 1) {
        span = 1;
    } else if (span > 8400) {
        span = 8400;
    }
    for (i = 0; i < span; i++) {
        s32 v = in_i[i & 31] + (i * 5);
        f64 d = in_d[i & 15];
        ring[i] = v ^ (i << 1);
        if ((v & 1) != 0) {
            a0 += d * a1;
            a2 -= d * 0.5;
            a4 += d * a5;
            a6 -= d * 0.25;
            a8 += d * a9;
        } else {
            a1 -= d * 0.125;
            a3 += d * a2;
            a5 -= d * a4;
            a7 += d * a6;
            a9 -= d * 0.75;
        }
    }
    ring[0] += ring[span - 1];
    ring[4200] = ring[0] ^ span;
    ring[8399] = ring[4200] + (s32)a0;
    return (a0 + a1 + a2 + a3 + a4) - (a5 + a6 + a7 + a8 + a9) +
           (f64)(ring[0] + ring[4200] + ring[8399]);
}
)",
},
      // Category 2: Struct Block Copies, Bitfields, & Unions
      {
    .test_name = "BlindF3OddStructCopyBitfieldEarlyExit",
    .function_name = "BlindF3OddStructCopyBitfieldEarlyExit",
    .original_c = R"(
struct BlindF3Blob11 {
    u8 b[11];
};
struct BlindF3Blob19 {
    u8 b[19];
};
struct BlindF3Blob27 {
    u8 b[27];
};
struct BlindF3CtrlBits {
    u32 opcode : 4;
    s32 trim : 10;
    u32 channel : 5;
    u32 enabled : 1;
    s32 offset : 12;
};

s32 BlindF3OddStructCopyBitfieldEarlyExit(struct BlindF3Blob11* dst11,
                                          const struct BlindF3Blob11* src11,
                                          struct BlindF3Blob19* dst19,
                                          const struct BlindF3Blob19* src19,
                                          struct BlindF3Blob27* dst27,
                                          const struct BlindF3Blob27* src27,
                                          struct BlindF3CtrlBits* ctrl) {
    s32 sum;
    *dst11 = *src11;
    sum = (s32)dst11->b[0] + (s32)dst11->b[10] + ctrl->trim;
    if (ctrl->enabled == 0u) {
        ctrl->trim = (s32)(ctrl->trim + 5);
        ctrl->opcode = (u32)((ctrl->opcode + 1u) & 15u);
        return sum - ctrl->offset;
    }
    *dst19 = *src19;
    ctrl->channel = (u32)((ctrl->channel + dst19->b[9]) & 31u);
    sum += (s32)dst19->b[0] + (s32)dst19->b[18];
    if (ctrl->trim + ctrl->offset < 0) {
        ctrl->offset = (s32)(ctrl->offset + 16);
        return sum ^ (s32)ctrl->channel;
    }
    *dst27 = *src27;
    ctrl->opcode = (u32)((ctrl->opcode ^ dst27->b[13]) & 15u);
    ctrl->trim = (s32)(ctrl->trim - (s32)(dst27->b[26] & 31u));
    return sum + (s32)dst27->b[0] + (s32)dst27->b[26] + ctrl->offset + (s32)ctrl->opcode;
}
)",
},
      {
    .test_name = "BlindF3HalfwordStructCopyGlobalAndCall",
    .function_name = "BlindF3HalfwordStructCopyGlobalAndCall",
    .original_c = R"(
struct BlindF3Half14 {
    s16 v[7];
};
struct BlindF3Half22 {
    s16 v[11];
};

extern struct BlindF3Half14 g_blind_f3_h14_src;
extern struct BlindF3Half14 g_blind_f3_h14_dst;
extern struct BlindF3Half22 g_blind_f3_h22_src;
extern struct BlindF3Half22 g_blind_f3_h22_dst;
extern s32 BlindF3AuditHalfBlocks(const struct BlindF3Half14* a,
                                  const struct BlindF3Half22* b,
                                  s32 tag);

s32 BlindF3HalfwordStructCopyGlobalAndCall(const struct BlindF3Half14* in14,
                                           struct BlindF3Half22* out22,
                                           s32 mode) {
    struct BlindF3Half14 local14;
    struct BlindF3Half22 local22;
    s32 score;
    g_blind_f3_h22_dst = g_blind_f3_h22_src;
    local14 = *in14;
    local14.v[3] = (s16)(local14.v[3] + (s16)(mode & 63));
    g_blind_f3_h14_dst = local14;
    local22 = g_blind_f3_h22_dst;
    local22.v[0] = (s16)(local22.v[0] ^ local14.v[0]);
    local22.v[10] = (s16)(local22.v[10] + local14.v[6]);
    *out22 = local22;
    score = BlindF3AuditHalfBlocks(&g_blind_f3_h14_dst, out22, mode);
    if (score < 0) {
        g_blind_f3_h14_dst = g_blind_f3_h14_src;
        score += (s32)g_blind_f3_h14_dst.v[6];
    } else {
        g_blind_f3_h22_dst = local22;
        score += (s32)g_blind_f3_h22_dst.v[5];
    }
    return score + (s32)out22->v[0] + (s32)out22->v[10];
}
)",
},
      {
    .test_name = "BlindF3TaggedUnionEndianPunLoop",
    .function_name = "BlindF3TaggedUnionEndianPunLoop",
    .original_c = R"(
union BlindF3Raw64 {
    f64 d;
    s64 q;
    u32 w[2];
    f32 f[2];
};

struct BlindF3TaggedAtom {
    u32 tag;
    u32 flags;
    union BlindF3Raw64 payload;
};

s64 BlindF3TaggedUnionEndianPunLoop(const struct BlindF3TaggedAtom* in_atoms,
                                    struct BlindF3TaggedAtom* out_atoms,
                                    s32 count, f64 bias) {
    s32 i;
    s32 limit = count;
    s64 q_acc = 0LL;
    f64 d_acc = bias;
    if (limit < 0) {
        limit = 0;
    } else if (limit > 32) {
        limit = 32;
    }
    for (i = 0; i < limit; i++) {
        struct BlindF3TaggedAtom cur = in_atoms[i];
        u32 kind = cur.tag & 3u;
        if (kind == 0u) {
            u32 hi = cur.payload.w[0];
            u32 lo = cur.payload.w[1];
            cur.payload.w[0] = hi ^ 0x80000000u;
            cur.payload.d = cur.payload.d * 0.5 + d_acc;
            d_acc += cur.payload.d;
            q_acc += (s64)(lo & 0xffffu);
        } else if (kind == 1u) {
            u32 hi = cur.payload.w[0];
            u32 lo = cur.payload.w[1];
            cur.payload.q = (cur.payload.q << 3) ^ ((s64)hi - (s64)lo);
            q_acc += cur.payload.q;
        } else if (kind == 2u) {
            f32 f0 = cur.payload.f[0];
            u32 bits1 = cur.payload.w[1];
            cur.payload.f[0] = f0 * 1.25f + (f32)i;
            cur.payload.w[1] = (bits1 & 0x7fffffffu) ^ 0x00100000u;
            d_acc += (f64)cur.payload.f[0];
            q_acc ^= (s64)cur.payload.w[0];
        } else {
            u32 tmp = cur.payload.w[0];
            cur.payload.w[0] = cur.payload.w[1];
            cur.payload.w[1] = tmp;
            cur.flags ^= 0x55u;
            q_acc -= (s64)tmp;
        }
        out_atoms[i] = cur;
    }
    return q_acc + (s64)(s32)d_acc;
}
)",
},
      {
    .test_name = "BlindF3StructArrayCopyDiamondSwitch",
    .function_name = "BlindF3StructArrayCopyDiamondSwitch",
    .original_c = R"(
struct BlindF3TileSlot {
    s32 id;
    s16 gx;
    s16 gy;
    u8 kind;
    u8 tier;
    s16 bonus;
    f32 score;
    s32 link;
};

s32 BlindF3StructArrayCopyDiamondSwitch(const struct BlindF3TileSlot* src,
                                        struct BlindF3TileSlot* dst,
                                        s32 n, f32 mult) {
    s32 i;
    s32 count = n;
    s32 checksum = 0;
    if (count < 0) {
        count = 0;
    } else if (count > 32) {
        count = 32;
    }
    for (i = 0; i < count; i++) {
        struct BlindF3TileSlot slot = src[i];
        if (slot.tier > 2u) {
            if (slot.gx < slot.gy) {
                slot.bonus = (s16)(slot.bonus + 12);
                slot.score = slot.score * mult + 1.5f;
            } else {
                slot.bonus = (s16)(slot.bonus - 4);
                slot.score = slot.score + 0.5f;
            }
        } else {
            if ((slot.id & 1) != 0) {
                slot.gx = (s16)(slot.gx + 2);
            } else {
                slot.gy = (s16)(slot.gy - 2);
            }
        }
        switch (slot.kind & 7u) {
            case 0:
                slot.link = slot.id + (s32)slot.bonus;
                break;
            case 1:
                slot.score = slot.score * 2.0f;
                slot.link ^= 0x11;
                break;
            case 2:
                slot.gx = (s16)(slot.gx + slot.gy);
                slot.tier = (u8)(slot.tier + 1u);
                break;
            case 3:
                slot.bonus = (s16)(-slot.bonus);
                break;
            case 4:
                if (i > 0) {
                    slot = dst[i - 1];
                    slot.id += i;
                }
                break;
            default:
                slot.link = (s32)slot.score + slot.gx;
                break;
        }
        dst[i] = slot;
        checksum += slot.id ^ slot.link ^ (s32)slot.bonus;
    }
    return checksum;
}
)",
},
      // Category 3: High Register Pressure, Multi-Class Spills, & Caller-Save Across Calls
      {
    .test_name = "BlindF3ManyLivePointersSpillsAndEarlyExits",
    .function_name = "BlindF3ManyLivePointersSpillsAndEarlyExits",
    .original_c = R"(
extern s32 BlindF3CombinePair(s32 a, s32 b);

s32 BlindF3ManyLivePointersSpillsAndEarlyExits(s32** ptrs, s32 idx_seed,
                                               s32 threshold, s32 flags) {
    s32* p0 = ptrs[0];
    s32* p1 = ptrs[1];
    s32* p2 = ptrs[2];
    s32* p3 = ptrs[3];
    s32* p4 = ptrs[4];
    s32* p5 = ptrs[5];
    s32* p6 = ptrs[6];
    s32* p7 = ptrs[7];
    s32* p8 = ptrs[8];
    s32* p9 = ptrs[9];
    s32* p10 = ptrs[10];
    s32* p11 = ptrs[11];
    s32 i0 = idx_seed & 7;
    s32 i1 = (idx_seed + 1) & 7;
    s32 i2 = (idx_seed + 2) & 7;
    s32 i3 = (idx_seed + 3) & 7;
    s32 r0 = BlindF3CombinePair(p0[i0], p1[i1]);
    s32 acc;
    s32 r1;
    s32 r2;
    if (r0 < threshold) {
        p2[1] = r0 + p11[i3];
        p3[2] = r0 ^ p10[i2];
        return r0 + p2[1] + p3[2] + p9[i0];
    }
    acc = r0 + p2[i0] + p3[i1] + p4[i2] + p5[i3];
    r1 = BlindF3CombinePair(acc, p6[i2] ^ p7[i3]);
    if ((flags & 1) != 0 && r1 == 0) {
        p4[3] = acc + p8[i1];
        p9[2] = acc - p7[i0];
        return acc ^ p4[3] ^ p9[2] ^ p11[i2];
    }
    r2 = BlindF3CombinePair(p8[i0] + r1, p9[i1] - r0);
    p0[2] = r2 + p11[i0];
    p5[4] = r1 ^ p10[i1];
    p7[3] = acc + r2;
    p10[1] = p6[i0] + r0;
    p11[2] = p1[i3] ^ r2;
    return acc + r0 + r1 + r2 + p0[2] + p5[4] + p7[3] + p10[1] + p11[2];
}
)",
},
      {
    .test_name = "BlindF3MixedTypesAcrossNestedIndirectCalls",
    .function_name = "BlindF3MixedTypesAcrossNestedIndirectCalls",
    .original_c = R"(
typedef f64 (*BlindF3MixFn)(s64 q, f64 d, f32 f, s32 k);

struct BlindF3CallbackSet {
    BlindF3MixFn step_a;
    BlindF3MixFn step_b;
    s32 bias;
};

extern s64 BlindF3Preprocess64(s64 v, s32 tag);
extern s32 BlindF3FinalizeMix(f64 d, s64 q, u16 u, s8 b);

f64 BlindF3MixedTypesAcrossNestedIndirectCalls(const struct BlindF3CallbackSet* cb,
                                               s64 q0, s64 q1, f64 d0, f64 d1,
                                               f32 f0, f32 f1, u16 u0, u16 u1,
                                               s8 c0, s8 c1) {
    s64 pre = BlindF3Preprocess64(q0 ^ q1, (s32)u0 + (s32)c0);
    f64 m0 = d0 + d1;
    f64 m1 = d0 - d1;
    f32 s0 = f0 * 1.5f + f1;
    u16 ku = (u16)(u0 + u1);
    s8 kc = (s8)(c0 - c1);
    s32 fin;
    if (cb->step_a != 0) {
        m0 = cb->step_a(pre, m0, s0, cb->bias + (s32)kc);
    }
    q1 = pre + (q1 >> 2);
    s0 = s0 * f1 - (f32)kc;
    if (cb->step_b != 0 && m0 > 0.0) {
        m1 = cb->step_b(q1, m1 + m0, s0, (s32)ku);
    } else {
        m1 = m1 * 0.5 + (f64)s0;
    }
    fin = BlindF3FinalizeMix(m0 + m1, q0 + q1, ku, kc);
    return m0 + m1 + (f64)fin + (f64)s0 + (f64)(s32)(q1 & 0xffffLL) + (f64)ku + (f64)kc;
}
)",
},
      {
    .test_name = "BlindF3VariadicAndNineArgStackCallChain",
    .function_name = "BlindF3VariadicAndNineArgStackCallChain",
    .original_c = R"(
extern f64 BlindF3NineArgReducer(s32 a0, f64 a1, s64 a2, s32 a3,
                                 f64 a4, s32 a5, s64 a6, u16 a7, s32 a8);

s32 BlindF3VariadicAndNineArgStackCallChain(s32 count, const u8* kinds, s32 seed, ...) {
    char* ap = (char*)__builtin_next_arg(seed);
    s32 i;
    s32 limit = count;
    s32 i_acc = seed;
    s64 q_acc = (s64)seed * 3LL;
    f64 d_acc = 1.25;
    u16 tag_u = (u16)(seed & 0xfff);
    f64 r0;
    f64 r1;
    if (limit < 0) {
        limit = 0;
    } else if (limit > 16) {
        limit = 16;
    }
    for (i = 0; i < limit; i++) {
        u8 k = kinds[i];
        if (k == 0u) {
            s32 iv;
            ap = (char*)(((s32)ap + 3) & -4);
            iv = *(s32*)(void*)ap;
            ap += 4;
            i_acc += iv;
            tag_u = (u16)(tag_u ^ (u16)(iv & 0xff));
        } else if (k == 1u) {
            f64 dv;
            ap = (char*)(((s32)ap + 7) & -8);
            dv = *(f64*)(void*)ap;
            ap += 8;
            d_acc += dv * 0.75;
        } else {
            s64 qv;
            ap = (char*)(((s32)ap + 7) & -8);
            qv = *(s64*)(void*)ap;
            ap += 8;
            q_acc += qv;
        }
    }
    r0 = BlindF3NineArgReducer(i_acc, d_acc, q_acc, limit, d_acc * 2.0,
                               seed ^ i_acc, q_acc - 7LL, tag_u, i_acc + 9);
    if (r0 > 0.0) {
        r1 = BlindF3NineArgReducer(i_acc + 1, r0, q_acc ^ 0x55LL, seed,
                                   d_acc - r0, limit + 3, q_acc + (s64)i_acc,
                                   (u16)(tag_u + 5u), -seed);
    } else {
        r1 = r0 * 0.5 + d_acc;
    }
    return i_acc + (s32)r0 + (s32)r1 + (s32)(q_acc ^ (q_acc >> 32)) + (s32)tag_u;
}
)",
},
      {
    .test_name = "BlindF3HeavyDivModSqrtAndSpilledSubwords",
    .function_name = "BlindF3HeavyDivModSqrtAndSpilledSubwords",
    .original_c = R"(
extern f64 sqrt(f64 x);
extern s32 BlindF3CheckStep(s32 q, f64 mag);

f64 BlindF3HeavyDivModSqrtAndSpilledSubwords(const s32* ia, const u32* ua,
                                             const f64* da, u8* out_b,
                                             s16* out_h, s32 seed) {
    u8 b0 = (u8)(ua[0] & 0xffu);
    u8 b1 = (u8)(ua[1] & 0xffu);
    u8 b2 = (u8)(ua[2] & 0xffu);
    u8 b3 = (u8)(ua[3] & 0xffu);
    s16 h0 = (s16)ia[0];
    s16 h1 = (s16)ia[1];
    s16 h2 = (s16)ia[2];
    s16 h3 = (s16)ia[3];
    u16 u0 = (u16)(ua[0] >> 8);
    u16 u1 = (u16)(ua[1] >> 8);
    s32 d0 = ia[4] | 1;
    s32 d1 = ia[5] | 1;
    u32 ud0 = ua[4] | 1u;
    u32 ud1 = ua[5] | 1u;
    s32 q0 = ia[0] / d0;
    s32 r0 = ia[0] % d0;
    s32 q1 = (ia[1] * seed) / d1;
    s32 r1 = (ia[1] + r0) % d1;
    u32 uq0 = ua[2] / ud0;
    u32 ur0 = ua[2] % ud0;
    u32 uq1 = (ua[3] + ur0) / ud1;
    f64 mag0 = sqrt(da[0] * da[0] + da[1] * da[1] + 1.0);
    f64 rat0 = (da[2] + da[3]) / (mag0 + 0.25);
    s32 chk0 = BlindF3CheckStep(q0 + q1 + (s32)uq0, mag0);
    f64 mag1 = sqrt(da[2] * da[2] + da[3] * da[3] + 2.0);
    f64 rat1 = (da[0] - da[1]) / (mag1 + 0.5);
    s32 chk1 = BlindF3CheckStep(r0 ^ r1 ^ (s32)uq1 ^ chk0, rat0 + rat1);
    b0 = (u8)(b0 + (u8)(q0 & 0xff));
    b1 = (u8)(b1 ^ (u8)(ur0 & 0xffu));
    b2 = (u8)(b2 + (u8)(chk0 & 0xff));
    b3 = (u8)(b3 ^ (u8)(chk1 & 0xff));
    h0 = (s16)(h0 + (s16)r0 + (s16)u0);
    h1 = (s16)(h1 - (s16)r1 + (s16)u1);
    h2 = (s16)(h2 + (s16)(chk0 & 0x3ff));
    h3 = (s16)(h3 ^ (s16)(chk1 & 0x3ff));
    out_b[0] = b0;
    out_b[1] = b1;
    out_b[2] = b2;
    out_b[3] = b3;
    out_h[0] = h0;
    out_h[1] = h1;
    out_h[2] = h2;
    out_h[3] = h3;
    return mag0 + mag1 + rat0 - rat1 +
           (f64)((s32)b0 + (s32)b1 + (s32)b2 + (s32)b3 + h0 + h1 + h2 + h3 + chk1);
}
)",
},
      // Category 4: 64-Bit (s64/u64) & Floating-Point (f32/f64) Arithmetic/Conversion Chains
      {
    .test_name = "BlindF3Int64ShiftRotateNegCompareBranch",
    .function_name = "BlindF3Int64ShiftRotateNegCompareBranch",
    .original_c = R"(
s64 BlindF3Int64ShiftRotateNegCompareBranch(s64 a, s64 b, u64 x, u64 y,
                                            s32 sh0, s32 sh1) {
    u32 r0 = (u32)(sh0 & 31) + 1u;
    u32 r1 = (u32)(sh1 & 31) + 1u;
    s64 s_const = (a << 5) ^ (b >> 37);
    u64 u_const = (x << 41) | (y >> 11);
    u64 rot_x = (x << r0) | (x >> (64u - r0));
    u64 rot_y = (y >> r1) | (y << (64u - r1));
    s64 neg_a = -a;
    s64 not_b = ~b;
    u64 var_u = (rot_x << (sh1 & 15)) ^ (rot_y >> (sh0 & 15));
    s64 res;
    if (a < b) {
        if (x > y) {
            res = (s_const + neg_a) ^ (s64)var_u;
        } else {
            res = (s_const - not_b) + (s64)u_const;
        }
    } else if (a == b) {
        res = (~s_const) + (s64)(rot_x ^ (~y));
    } else if (a >= -b) {
        if (x <= (y ^ 0x100000001ULL)) {
            res = (neg_a ^ not_b) + (s64)(var_u >> 7);
        } else {
            res = (a - b) - (s64)rot_y;
        }
    } else {
        res = (s_const >> (sh0 & 7)) + (s64)(x != 0ULL ? (rot_x + y) : ~u_const);
    }
    return res ^ (s64)(u_const & ~rot_y);
}
)",
},
      {
    .test_name = "BlindF3Int64MulCarryAndNarrowExtendLoop",
    .function_name = "BlindF3Int64MulCarryAndNarrowExtendLoop",
    .original_c = R"(
s64 BlindF3Int64MulCarryAndNarrowExtendLoop(const s32* i32s, const u32* u32s,
                                            const s16* i16s, const u16* u16s,
                                            const s8* i8s, const u8* u8s,
                                            s64* out, s32 count) {
    s32 i;
    s32 n = count;
    s64 acc = 0x0000000100000007LL;
    s64 prev = -19LL;
    if (n < 0) {
        n = 0;
    } else if (n > 32) {
        n = 32;
    }
    for (i = 0; i < n; i++) {
        s64 ext_i32 = (s64)i32s[i];
        u64 ext_u32 = (u64)u32s[i];
        s64 ext_i16 = (s64)i16s[i];
        s64 ext_u16 = (s64)u16s[i];
        s64 ext_i8 = (s64)i8s[i];
        u64 ext_u8 = (u64)u8s[i];
        s64 prod = (ext_i32 * (ext_i16 | 1LL)) + (ext_u16 * 37LL);
        s64 c0 = acc + prod + 0x7fffffffLL;
        s64 c1 = c0 - (s64)(ext_u32 << 1) + (ext_i8 * (s64)(ext_u8 + 3ULL));
        acc = (c1 ^ prev) + (prod >> 3);
        prev = c0 - c1;
        out[i] = acc;
    }
    return acc + prev;
}
)",
},
      {
    .test_name = "BlindF3DenseFpConversionAndComparePipeline",
    .function_name = "BlindF3DenseFpConversionAndComparePipeline",
    .original_c = R"(
f64 BlindF3DenseFpConversionAndComparePipeline(s32 si, u32 ui, f32 xf, f64 xd,
                                               f32* out_f, f64* out_d,
                                               s32* out_i, u32* out_u) {
    f32 from_si = (f32)si;
    f64 from_ui = (f64)ui;
    f32 neg_f = -xf;
    f64 neg_d = -xd;
    f32 abs_f = xf < 0.0f ? -xf : xf;
    f64 abs_d = xd < 0.0 ? -xd : xd;
    f64 promoted = (f64)(from_si + abs_f) + from_ui * 0.001;
    f32 narrowed = (f32)(abs_d + neg_d * 0.25) + neg_f;
    s32 trunc_from_d;
    s32 trunc_from_f;
    u32 ut_from_d;
    u32 ut_from_f;
    f64 score = promoted;
    if (abs_f == from_si) {
        score += 1.5;
    } else if (abs_f < from_si) {
        score -= (f64)narrowed;
    } else {
        score += (f64)(abs_f - from_si);
    }
    if (promoted <= abs_d) {
        narrowed = narrowed * 0.5f + 2.0f;
    } else if (promoted >= from_ui) {
        narrowed = narrowed - 1.25f;
    }
    if (xd != 0.0) {
        score += (abs_d + 1.0) * 0.5;
    }
    trunc_from_d = (s32)score;
    trunc_from_f = (s32)narrowed;
    ut_from_d = (u32)(abs_d + 4.0);
    ut_from_f = (u32)(abs_f + 2.0f);
    out_f[0] = narrowed;
    out_f[1] = (f32)ut_from_d;
    out_d[0] = score;
    out_d[1] = (f64)trunc_from_f;
    out_i[0] = trunc_from_d ^ trunc_from_f;
    out_u[0] = ut_from_d + ut_from_f;
    return score + (f64)narrowed + (f64)out_i[0];
}
)",
},
      {
    .test_name = "BlindF3MixedF64S64DotDivClampLoop",
    .function_name = "BlindF3MixedF64S64DotDivClampLoop",
    .original_c = R"(
f64 BlindF3MixedF64S64DotDivClampLoop(const f64* mat_a, const f64* vec_x,
                                     const s64* weights, const s32* divs,
                                     f64* out_v, s64* out_q, s32 rows) {
    s32 r;
    s32 c;
    s32 nr = rows;
    f64 total_d = 0.0;
    s64 total_q = 0LL;
    if (nr < 0) {
        nr = 0;
    } else if (nr > 8) {
        nr = 8;
    }
    for (r = 0; r < nr; r++) {
        f64 row_d = 0.0;
        s64 row_q = 0LL;
        const f64* row_ptr = &mat_a[r * 4];
        for (c = 0; c < 4; c++) {
            s32 d = divs[c] | 1;
            s32 w_lo = (s32)(weights[c] & 0x7fffffffLL);
            s32 quot = w_lo / d;
            s32 rem = w_lo % d;
            row_d += row_ptr[c] * vec_x[c] + (f64)rem * 0.125;
            row_q += (weights[c] * (s64)(r + 1)) + (s64)(quot * (c + 2));
        }
        if (row_d > 1000.0) {
            row_d = 1000.0;
        } else if (row_d < -1000.0) {
            row_d = -1000.0;
        }
        if (row_q > 500000LL) {
            row_q = 500000LL;
        } else if (row_q < -500000LL) {
            row_q = -500000LL;
        }
        out_v[r] = row_d;
        out_q[r] = row_q;
        total_d += row_d;
        total_q += row_q;
    }
    return total_d + (f64)(s32)(total_q ^ (total_q >> 32));
}
)",
},
      // Category 5: Control Flow, Switches, Jump Tables, & Shared Tails
      {
    .test_name = "BlindF3DenseSwitchLoopFallthroughSharedTails",
    .function_name = "BlindF3DenseSwitchLoopFallthroughSharedTails",
    .original_c = R"(
extern s32 BlindF3EmitOpResult(s32 op, s32 val, f32 weight);

s32 BlindF3DenseSwitchLoopFallthroughSharedTails(const u8* ops, const s32* vals,
                                                 s32* out_buf, s32 count,
                                                 f32 base_w) {
    s32 i = 0;
    s32 limit = count;
    s32 acc = 11;
    f32 w = base_w;
    f64 energy = 0.5;
    if (limit > 32) {
        limit = 32;
    }
    while (i < limit) {
        s32 op = (s32)ops[i];
        s32 v = vals[i];
        s32 emitted;
        switch (op) {
            case 0:
                acc += v + 3;
                out_buf[i] = acc;
                break;
            case 1:
                acc ^= (v << 1);
            case 2:
                w = w + 0.25f;
                acc += v - 5;
                out_buf[i] = acc;
                break;
            case 3:
                if (v == 0) {
                    i++;
                    continue;
                }
                acc -= v;
                out_buf[i] = acc;
                break;
            case 4:
                emitted = BlindF3EmitOpResult(op, acc + v, w * 1.5f);
                out_buf[i] = emitted ^ 0x1f;
                energy += (f64)w * 0.5;
                acc = emitted + (s32)energy;
                break;
            case 5:
                w = w * 0.75f + 1.0f;
            case 6:
                acc = (acc * 3) + v;
                out_buf[i] = acc;
                break;
            case 7:
                emitted = BlindF3EmitOpResult(op, acc + v, w * 1.5f);
                out_buf[i] = emitted ^ 0x1f;
                energy += (f64)w * 0.5;
                acc = emitted + (s32)energy;
                break;
            case 8:
                if (acc > 4096) {
                    out_buf[i] = acc;
                    break;
                }
                acc = (acc + v) ^ 0x33;
                out_buf[i] = acc;
                break;
            case 9:
                emitted = BlindF3EmitOpResult(op, acc + v, w * 1.5f);
                out_buf[i] = emitted ^ 0x1f;
                energy += (f64)w * 0.5;
                acc = emitted + (s32)energy;
                break;
            default:
                acc += op ^ v;
                out_buf[i] = acc;
                break;
        }
        if (op == 8 && acc > 4096) {
            break;
        }
        i++;
    }
    return acc + (s32)(w * 8.0f) + (s32)energy;
}
)",
},
      {
    .test_name = "BlindF3SparseNegativeSwitchLongBlocks",
    .function_name = "BlindF3SparseNegativeSwitchLongBlocks",
    .original_c = R"(
s32 BlindF3SparseNegativeSwitchLongBlocks(s32 code, s32 mode,
                                          volatile s32* trace, const s32* in) {
    s32 acc = 0;
    switch (code) {
        case -24: acc = in[0] + 17; break;
        case -23: acc = in[1] * 3 - 5; break;
        case -22: acc = in[2] ^ 0x41; break;
        case -21: acc = in[3] + in[0]; break;
        case -20: acc = in[4] - in[1]; break;
        case -19: acc = (in[5] << 2) ^ in[2]; break;
        case -18: acc = in[6] + in[7] + 9; break;
        case -17: acc = in[7] * 5 - in[3]; break;
        case 0:   acc = in[0] ^ in[4]; break;
        case 32:  acc = in[1] * 7 + 13; break;
        case 128: acc = in[2] * 9 - 21; break;
        case 512: acc = in[3] * 11 + 33; break;
        default:  acc = (code ^ 0x29) + in[0]; break;
    }
    if (mode == 1) {
        s32 a0 = in[0] + acc;
        s32 a1 = in[1] ^ a0;
        s32 a2 = in[2] + a1;
        s32 a3 = in[3] - a2;
        trace[0] = a0 * 3 + 1;
        trace[1] = a1 * 5 + 2;
        trace[2] = a2 * 7 + 3;
        trace[3] = a3 * 9 + 4;
        trace[4] = (a0 + a2) ^ 0x105;
        trace[5] = (a1 + a3) ^ 0x206;
        trace[6] = (a0 - a1) + in[4];
        trace[7] = (a2 - a3) + in[5];
        trace[8] = (a0 ^ in[6]) + 19;
        trace[9] = (a1 ^ in[7]) + 23;
        trace[10] = (a2 + in[4]) * 3;
        trace[11] = (a3 + in[5]) * 5;
        trace[12] = trace[0] + trace[1];
        trace[13] = trace[2] + trace[3];
        acc = (a0 + a1 + a2 + a3) ^ trace[13];
    } else if (mode == 2) {
        s32 b0 = in[4] - acc;
        s32 b1 = in[5] + b0;
        s32 b2 = in[6] ^ b1;
        s32 b3 = in[7] + b2;
        trace[0] = b0 * 5 - 1;
        trace[1] = b1 * 3 + 7;
        trace[2] = b2 ^ 0x307;
        trace[3] = b3 + in[0];
        trace[4] = (b0 + b1) - in[1];
        trace[5] = (b2 + b3) ^ in[2];
        trace[6] = (b0 ^ b3) + 41;
        trace[7] = (b1 ^ b2) + 43;
        trace[8] = trace[4] + trace[5];
        trace[9] = trace[6] - trace[7];
        acc = (b0 ^ b1 ^ b2 ^ b3) + trace[9];
    } else if (mode < 0) {
        trace[0] = acc ^ 0x77;
        trace[1] = acc + in[0] + in[7];
        acc = trace[0] - trace[1];
    } else {
        trace[0] = acc + 1;
        acc = acc * 3 + trace[0];
    }
    return acc + trace[0];
}
)",
},
      {
    .test_name = "BlindF3NestedDiamondsShortCircuitMultiReturn",
    .function_name = "BlindF3NestedDiamondsShortCircuitMultiReturn",
    .original_c = R"(
extern s32 BlindF3ProbeGate(s32 x, s32 y);

s32 BlindF3NestedDiamondsShortCircuitMultiReturn(s32 a, s32 b, s32 c, s32 d,
                                                 s32* out, const s32* in) {
    s32 acc = a + b;
    s32 tag = c ^ d;
    if (a > 0 && b > 0 && in[0] != 0) {
        out[0] = acc + in[0];
        if (c > d) {
            acc = acc * 3 + in[1];
            tag += 17;
        } else {
            acc = acc * 5 - in[2];
            tag -= 11;
        }
        if ((tag & 3) == 0) {
            out[1] = acc;
            return acc + tag;
        }
    } else {
        out[0] = acc - in[1];
        if (c < 0 || d < 0 || in[2] == 0) {
            acc ^= 0x5a;
            out[1] = acc + d;
            if (a + c < 0) {
                return BlindF3ProbeGate(acc, out[1]);
            }
        } else {
            acc += in[2] + in[3];
        }
    }
    if ((a == 0 || b == 0) && c != d) {
        out[2] = acc ^ tag;
        return out[2] + in[3];
    }
    if (d > 10 && acc > 0) {
        out[2] = acc + tag + 7;
        return out[2] * 2;
    }
    out[2] = acc - tag;
    return out[0] + out[2] + BlindF3ProbeGate(tag, d);
}
)",
},
      {
    .test_name = "BlindF3StateMachineGotoRetrySharedCleanup",
    .function_name = "BlindF3StateMachineGotoRetrySharedCleanup",
    .original_c = R"(
extern s32 BlindF3StageAcquire(s32 channel, s32 flags);
extern s32 BlindF3StageTransfer(s32 handle, s32* buf, s32 len);
extern void BlindF3StageRelease(s32 handle, s32 code);
extern s32 BlindF3StageLogError(s32 state, s32 err);

s32 BlindF3StateMachineGotoRetrySharedCleanup(s32 channel, s32* buf, s32 len,
                                              s32 flags, s32* out_status) {
    s32 state = 0;
    s32 handle = -1;
    s32 retries = 0;
    s32 total = 0;
    s32 err_code = 0;
    while (state < 3) {
retry_step:
        if (state == 0) {
            handle = BlindF3StageAcquire(channel, flags);
            if (handle < 0) {
                err_code = handle;
                retries++;
                if (retries < 4) {
                    flags ^= 1;
                    goto retry_step;
                }
                goto fail_cleanup;
            }
            state = 1;
        } else if (state == 1) {
            s32 n = BlindF3StageTransfer(handle, buf, len);
            if (n < 0) {
                err_code = n;
                retries++;
                if (retries < 4) {
                    len = (len > 4) ? (len - 4) : 4;
                    goto retry_step;
                }
                goto fail_cleanup;
            }
            total += n;
            state = (n < len) ? 1 : 2;
            if (retries >= 3) {
                state = 2;
            }
            retries++;
        } else {
            if (buf[0] == 0) {
                err_code = -99;
                goto fail_cleanup;
            }
            total += buf[0];
            state = 3;
        }
    }
    err_code = 0;
    goto done_cleanup;

fail_cleanup:
    total = BlindF3StageLogError(state, err_code);
done_cleanup:
    if (handle >= 0) {
        BlindF3StageRelease(handle, err_code);
    }
    *out_status = err_code;
    return total;
}
)",
},
      // Category 6: Memory Aliasing, volatile MMIO, & Address Constants
      {
    .test_name = "BlindF3VolatileMmioPollCopyWithTimeout",
    .function_name = "BlindF3VolatileMmioPollCopyWithTimeout",
    .original_c = R"(
struct BlindF3DmaRegs {
    volatile u32 ctrl;
    volatile u32 status;
    volatile u32 addr;
    volatile u32 len;
    volatile u32 ack;
};

s32 BlindF3VolatileMmioPollCopyWithTimeout(struct BlindF3DmaRegs* regs,
                                           u32* dst, const u32* src,
                                           s32 word_count, s32 max_spins) {
    s32 spins = 0;
    s32 i;
    s32 n = word_count;
    u32 csum = 0u;
    if (max_spins < 1) {
        max_spins = 1;
    } else if (max_spins > 64) {
        max_spins = 64;
    }
    if (n < 0) {
        n = 0;
    } else if (n > 32) {
        n = 32;
    }
    while ((regs->status & 0x00000003u) != 0u) {
        spins++;
        if (spins >= max_spins) {
            regs->ack = 0x80000001u;
            return -1;
        }
    }
    regs->ctrl = 0x00000010u;
    for (i = 0; i < n; i++) {
        u32 w = src[i];
        dst[i] = w ^ 0xa5a50001u;
        csum = (csum + w) ^ (regs->status & 0xffu);
        if ((i & 3) == 3) {
            regs->addr = (u32)(i * 4);
            regs->len = (u32)((n - i) * 4);
        }
    }
    regs->ctrl = 0x00000001u;
    spins = 0;
    while ((regs->status & 0x00000001u) != 0u) {
        spins++;
        if (spins >= max_spins) {
            regs->ack = 0x80000002u;
            return -2;
        }
    }
    regs->ack = 0x000000ffu;
    return (s32)((csum & 0x7fffffffu) + (u32)(n * 4));
}
)",
},
      {
    .test_name = "BlindF3LongStraightLineVolatileChecksum",
    .function_name = "BlindF3LongStraightLineVolatileChecksum",
    .original_c = R"(
extern s32 g_blind_f3_io_a;
extern s32 g_blind_f3_io_b;
static s32 s_blind_f3_io_acc = 19;

u32 BlindF3LongStraightLineVolatileChecksum(volatile u32* mmio, s32* buf,
                                            u16* half_buf, s32 seed) {
    u32 sum = (u32)seed;
    u32 m0, m1, m2, m3, m4, m5, m6;
    buf[0] = seed + 3;
    m0 = mmio[0];
    sum ^= m0;
    half_buf[0] = (u16)(m0 & 0xffffu);
    g_blind_f3_io_a = buf[0] + (s32)half_buf[0];
    mmio[1] = (u32)g_blind_f3_io_a;
    buf[1] = buf[0] ^ s_blind_f3_io_acc;
    m1 = mmio[2];
    sum += m1;
    half_buf[1] = (u16)(buf[1] + (s32)m1);
    g_blind_f3_io_b = (s32)half_buf[1] - g_blind_f3_io_a;
    mmio[3] = (u32)g_blind_f3_io_b;
    buf[2] = buf[1] + g_blind_f3_io_b;
    s_blind_f3_io_acc = buf[2] ^ 0x33;
    m2 = mmio[0];
    sum ^= (m2 << 1);
    half_buf[2] = (u16)(m2 >> 16);
    buf[3] = (s32)half_buf[2] + buf[2];
    mmio[1] = (u32)buf[3];
    g_blind_f3_io_a = buf[3] + s_blind_f3_io_acc;
    m3 = mmio[2];
    sum += m3;
    half_buf[3] = (u16)(g_blind_f3_io_a & 0xffff);
    buf[4] = (s32)m3 ^ g_blind_f3_io_b;
    mmio[3] = (u32)buf[4];
    buf[5] = buf[4] + (s32)half_buf[3];
    s_blind_f3_io_acc = buf[5] - buf[0];
    m4 = mmio[0];
    sum ^= m4;
    half_buf[4] = (u16)(buf[5] ^ (s32)m4);
    g_blind_f3_io_b = (s32)half_buf[4] + g_blind_f3_io_a;
    mmio[1] = (u32)g_blind_f3_io_b;
    buf[6] = g_blind_f3_io_b + buf[3];
    m5 = mmio[2];
    sum += m5;
    half_buf[5] = (u16)((m5 + (u32)buf[6]) & 0xffffu);
    buf[7] = (s32)half_buf[5] ^ s_blind_f3_io_acc;
    mmio[3] = (u32)buf[7];
    m6 = mmio[0];
    sum ^= m6;
    buf[8] = buf[7] + g_blind_f3_io_a + g_blind_f3_io_b + s_blind_f3_io_acc;
    mmio[1] = sum ^ (u32)buf[8];
    return sum + (u32)buf[8] + (u32)half_buf[5];
}
)",
},
      {
    .test_name = "BlindF3AddressConstExpressionsAndDispatch",
    .function_name = "BlindF3AddressConstExpressionsAndDispatch",
    .original_c = R"(
struct BlindF3NodeRec {
    u8 head[12];
    s32 slots[6];
    s32 payload[8];
    s32 footer;
};

typedef s32 (*BlindF3DispatchFn)(s32 x, s32 y);

extern s32 g_blind_f3_tbl[32];
extern struct BlindF3NodeRec g_blind_f3_node;
extern s32 BlindF3OpAlpha(s32 x, s32 y);
extern s32 BlindF3OpBeta(s32 x, s32 y);
extern s32 BlindF3OpGamma(s32 x, s32 y);
extern s32 BlindF3OpDelta(s32 x, s32 y);
extern s32 BlindF3InspectAddrs(const s32* p0, const char* p1, const s32* p2);

struct BlindF3DispatchSlot {
    BlindF3DispatchFn fn;
    const s32* target_ptr;
};

static const s32* const kBlindF3AddrTable[4] = {
    &g_blind_f3_tbl[13],
    &g_blind_f3_node.slots[2],
    &g_blind_f3_node.payload[1],
    &g_blind_f3_node.footer
};

static const struct BlindF3DispatchSlot kBlindF3DispatchTable[4] = {
    {BlindF3OpAlpha, &g_blind_f3_tbl[5]},
    {BlindF3OpBeta, &g_blind_f3_tbl[13]},
    {BlindF3OpGamma, &g_blind_f3_node.slots[4]},
    {BlindF3OpDelta, &g_blind_f3_node.payload[3]}
};

s32 BlindF3AddressConstExpressionsAndDispatch(s32 sel, s32 val) {
    static const s16 kLocalWeights[8] = {5, -3, 11, 7, -9, 13, 17, -1};
    const s32* p_tbl = &g_blind_f3_tbl[13];
    const char* p_pay = (const char*)&g_blind_f3_node.payload + 4;
    const s32* p_addr = kBlindF3AddrTable[sel & 3];
    const struct BlindF3DispatchSlot* slot = &kBlindF3DispatchTable[(sel >> 2) & 3];
    s32 r0 = BlindF3InspectAddrs(p_tbl, p_pay, p_addr);
    s32 r1 = slot->fn(r0 + val, *slot->target_ptr);
    return r0 + r1 + p_tbl[0] + p_addr[0] + (s32)(u8)p_pay[0] + (s32)kLocalWeights[sel & 7];
}
)",
},
      {
    .test_name = "BlindF3MultiPointerAliasStoreReloadCalls",
    .function_name = "BlindF3MultiPointerAliasStoreReloadCalls",
    .original_c = R"(
extern s32 BlindF3AliasSync(s32 a, f32 b);

f32 BlindF3MultiPointerAliasStoreReloadCalls(s32* pi, s16* ph, u8* pb,
                                             f32* pf, s32 seed) {
    s16 h0;
    u8 b0;
    s32 i0;
    f32 f0;
    s32 sync0;
    s32 sync1;
    pi[0] = seed + 0x1020304;
    h0 = ph[0];
    ph[1] = (s16)(h0 + (s16)(seed & 255));
    b0 = pb[2];
    pb[3] = (u8)((b0 ^ 0x5au) + 1u);
    i0 = pi[0];
    pf[0] = (f32)(i0 & 1023) * 0.25f + 1.5f;
    sync0 = BlindF3AliasSync(pi[0] + (s32)ph[1], pf[0]);
    ph[0] = (s16)(ph[0] ^ (s16)(sync0 & 0xfff));
    pb[0] = (u8)(pb[0] + pb[3]);
    f0 = pf[0] + (f32)pi[1];
    pi[1] = sync0 + (s32)ph[0] + (s32)pb[0];
    sync1 = BlindF3AliasSync(pi[1], f0);
    pf[1] = f0 * 0.5f + (f32)(sync1 & 255);
    return pf[0] + pf[1] + (f32)(pi[0] & 255) + (f32)ph[1] + (f32)pb[2];
}
)",
},
      // Category 7: Realistic N64-Style Mixed Kernels
      {
    .test_name = "BlindF3VertexTransformClipKernel",
    .function_name = "BlindF3VertexTransformClipKernel",
    .original_c = R"(
struct BlindF3RawVert {
    s16 x;
    s16 y;
    s16 z;
    u16 flags;
};

struct BlindF3ScreenVert {
    s16 sx;
    s16 sy;
    s16 sz;
    u8 clip_code;
    u8 visible;
    f32 inv_w;
};

s32 BlindF3VertexTransformClipKernel(const struct BlindF3RawVert* src,
                                     struct BlindF3ScreenVert* dst,
                                     const f32* mat, s32 count,
                                     f32 vp_scale_x, f32 vp_scale_y) {
    s32 i;
    s32 n = count;
    s32 visible_count = 0;
    u32 union_clip = 0u;
    if (n < 0) {
        n = 0;
    } else if (n > 64) {
        n = 64;
    }
    for (i = 0; i < n; i++) {
        f32 vx = (f32)src[i].x;
        f32 vy = (f32)src[i].y;
        f32 vz = (f32)src[i].z;
        f32 cx = vx * mat[0] + vy * mat[4] + vz * mat[8] + mat[12];
        f32 cy = vx * mat[1] + vy * mat[5] + vz * mat[9] + mat[13];
        f32 cz = vx * mat[2] + vy * mat[6] + vz * mat[10] + mat[14];
        f32 cw = vx * mat[3] + vy * mat[7] + vz * mat[11] + mat[15];
        u8 code = 0u;
        if (cx < -cw) { code |= 1u; }
        if (cx > cw) { code |= 2u; }
        if (cy < -cw) { code |= 4u; }
        if (cy > cw) { code |= 8u; }
        if (cz < 0.0f) { code |= 16u; }
        if (cz > cw) { code |= 32u; }
        union_clip |= (u32)code;
        dst[i].clip_code = code;
        if (cw <= 0.001f || (code & 0x3fu) != 0u) {
            dst[i].sx = 0;
            dst[i].sy = 0;
            dst[i].sz = 0;
            dst[i].visible = 0u;
            dst[i].inv_w = 0.0f;
        } else {
            f32 inv_w = 1.0f / cw;
            s32 px = (s32)(cx * inv_w * vp_scale_x);
            s32 py = (s32)(cy * inv_w * vp_scale_y);
            s32 pz = (s32)(cz * inv_w * 1024.0f);
            if (px < -2048) { px = -2048; } else if (px > 2047) { px = 2047; }
            if (py < -2048) { py = -2048; } else if (py > 2047) { py = 2047; }
            if (pz < 0) { pz = 0; } else if (pz > 4095) { pz = 4095; }
            dst[i].sx = (s16)px;
            dst[i].sy = (s16)py;
            dst[i].sz = (s16)pz;
            dst[i].visible = 1u;
            dst[i].inv_w = inv_w;
            visible_count++;
        }
    }
    return (visible_count << 8) | (s32)(union_clip & 0xffu);
}
)",
},
      {
    .test_name = "BlindF3BitstreamPacketParserKernel",
    .function_name = "BlindF3BitstreamPacketParserKernel",
    .original_c = R"(
struct BlindF3PacketOut {
    u16 msg_type;
    u16 seq_id;
    u32 payload_len;
    u32 arg0;
    u32 arg1;
    u32 checksum;
    s32 status;
};

s32 BlindF3BitstreamPacketParserKernel(const u8* buf, s32 len,
                                       struct BlindF3PacketOut* out) {
    const u8* cur = buf;
    const u8* end;
    u32 hdr_word;
    u32 csum = 2166136261u;
    s32 records = 0;
    out->arg0 = 0u;
    out->arg1 = 0u;
    out->status = 0;
    if (len < 8) {
        out->status = -1;
        return 0;
    }
    if (len > 256) {
        len = 256;
    }
    end = buf + len;
    hdr_word = ((u32)cur[0] << 24) | ((u32)cur[1] << 16) |
               ((u32)cur[2] << 8) | (u32)cur[3];
    out->msg_type = (u16)((hdr_word >> 20) & 0xfffu);
    out->seq_id = (u16)((hdr_word >> 8) & 0xfffu);
    out->payload_len = ((u32)cur[4] << 24) | ((u32)cur[5] << 16) |
                       ((u32)cur[6] << 8) | (u32)cur[7];
    cur += 8;
    while (cur + 2 <= end) {
        u16 tag = (u16)(((u32)cur[0] << 8) | (u32)cur[1]);
        u32 op = ((u32)tag >> 12) & 0xfu;
        u32 sub = (u32)tag & 0x0fffu;
        cur += 2;
        csum = (csum ^ (u32)tag) * 16777619u;
        switch (op) {
            case 0:
                out->arg0 += sub;
                break;
            case 1:
                if (cur + 2 > end) {
                    out->status = -2;
                    goto parse_done;
                }
                out->arg0 ^= ((u32)cur[0] << 8) | (u32)cur[1];
                cur += 2;
                break;
            case 2:
                if (cur + 4 > end) {
                    out->status = -3;
                    goto parse_done;
                }
                out->arg1 += ((u32)cur[0] << 24) | ((u32)cur[1] << 16) |
                             ((u32)cur[2] << 8) | (u32)cur[3];
                cur += 4;
                break;
            case 3:
                out->arg1 = (out->arg1 << 3) | (sub & 7u);
                break;
            case 4:
                if (cur < end) {
                    csum ^= (u32)(*cur++);
                }
                break;
            default:
                out->arg0 += op;
                out->arg1 ^= sub;
                break;
        }
        records++;
    }
parse_done:
    out->checksum = csum;
    return records;
}
)",
},
      {
    .test_name = "BlindF3AudioRingBufferFilterKernel",
    .function_name = "BlindF3AudioRingBufferFilterKernel",
    .original_c = R"(
extern s32 BlindF3NotifyAudioUnderrun(s32 channel, s32 avail, s32 needed);

s32 BlindF3AudioRingBufferFilterKernel(const s16* ring, s32 ring_mask,
                                       s32 read_pos, const s16* taps,
                                       s16* out_pcm, s32 out_len,
                                       volatile u32* ai_status, s32 channel) {
    s32 safe_mask = ring_mask & 255;
    s32 mod_len = safe_mask + 1;
    s32 pos = read_pos & safe_mask;
    s32 n = out_len;
    s32 i;
    s32 t;
    s32 prev_out = 0;
    s32 peak = 0;
    u32 st = *ai_status;
    if (n < 0) {
        n = 0;
    } else if (n > 64) {
        n = 64;
    }
    if ((st & 0x80000000u) == 0u && (s32)(st & 0xffffu) < n) {
        s32 adj = BlindF3NotifyAudioUnderrun(channel, (s32)(st & 0xffffu), n);
        prev_out = adj & 1023;
    }
    for (i = 0; i < n; i++) {
        s64 mac = 0LL;
        s32 sample;
        s32 abs_s;
        for (t = 0; t < 6; t++) {
            s32 idx = (pos - t) & safe_mask;
            mac += (s64)ring[idx] * (s64)taps[t];
        }
        sample = (s32)(mac >> 14) + ((prev_out * 3) >> 3);
        if (sample > 32767) {
            sample = 32767;
        } else if (sample < -32768) {
            sample = -32768;
        }
        out_pcm[i] = (s16)sample;
        prev_out = sample;
        abs_s = sample < 0 ? -sample : sample;
        if (abs_s > peak) {
            peak = abs_s;
        }
        pos = (pos + 1) % mod_len;
        if ((i & 15) == 15 && (*ai_status & 0x40000000u) != 0u) {
            peak += BlindF3NotifyAudioUnderrun(channel, i, n);
        }
    }
    return peak;
}
)",
},
      {
    .test_name = "BlindF3EntityTableUpdateSwapKernel",
    .function_name = "BlindF3EntityTableUpdateSwapKernel",
    .original_c = R"(
typedef s32 (*BlindF3EntityTickFn)(s32 id, f32 pos_y, s32 health);

struct BlindF3Entity {
    u32 active : 1;
    u32 kind : 3;
    u32 grounded : 1;
    s32 health : 11;
    u32 timer : 16;
    s32 id;
    f32 px;
    f32 py;
    f32 vx;
    f32 vy;
    f64 energy;
    BlindF3EntityTickFn on_tick;
};

s32 BlindF3EntityTableUpdateSwapKernel(struct BlindF3Entity* entities,
                                       s32 count, f32 dt, f32 gravity,
                                       s32* out_count) {
    s32 i = 0;
    s32 total_score = 0;
    if (count < 0) {
        count = 0;
    } else if (count > 32) {
        count = 32;
    }
    while (i < count) {
        struct BlindF3Entity* e = &entities[i];
        s32 tick_delta = 0;
        if (e->active == 0u) {
            entities[i] = entities[count - 1];
            count--;
            continue;
        }
        if (e->on_tick != 0) {
            tick_delta = e->on_tick(e->id, e->py, (s32)e->health);
        }
        e->vy -= gravity * dt;
        e->px += e->vx * dt;
        e->py += e->vy * dt;
        e->energy += (f64)(e->vx * e->vx + e->vy * e->vy) * 0.5;
        if (e->py < 0.0f) {
            e->py = 0.0f;
            e->vy = -e->vy * 0.5f;
            e->grounded = 1u;
        } else {
            e->grounded = 0u;
        }
        if (e->timer > 0u) {
            e->timer = (u32)(e->timer - 1u);
        }
        e->health = (s32)(e->health + tick_delta);
        if (e->health <= 0 || e->timer == 0u) {
            entities[i] = entities[count - 1];
            count--;
        } else {
            total_score += (s32)e->health + (s32)e->kind + (s32)e->energy;
            i++;
        }
    }
    *out_count = count;
    return total_score;
}
)",
},
      // Step 39 Blind Held-Out Corpus (Checkpoint F3: 15 kernels x 7 profiles = 105 cases)
      RoundTripTestCase{
          .test_name = "BlindF3Step39BitfieldMuxXorPacket",
          .function_name = "BlindF3Step39BitfieldMuxXorPacket",
          .original_c = R"(
struct BlindF3Step39PacketHdr {
    u32 mode : 3;
    s32 bias : 9;
    u32 tile : 6;
    s32 delta : 11;
    u32 parity : 3;
    u16 flags : 5;
    s16 pitch : 11;
    char tag;
    s8 s_ofs;
    u8 u_ofs;
    u8 pad;
};

u32 BlindF3Step39BitfieldMuxXorPacket(struct BlindF3Step39PacketHdr* pkts,
                                      const u32* raw_words,
                                      const u32* hdr_words,
                                      const s32* raw_signed,
                                      s32 count,
                                      u32 key) {
    s32 i;
    s32 limit = count;
    u32 acc = key;
    if (limit < 0) {
        limit = 0;
    } else if (limit > 24) {
        limit = 24;
    }
    for (i = 0; i < limit; i++) {
        struct BlindF3Step39PacketHdr* p = &pkts[i];
        u32 w = raw_words[i];
        s32 s = (s32)(w ^ key);
        u32 top_byte = hdr_words[i] >> 24;
        s32 top_half = raw_signed[i] >> 16;
        s32 ext10 = ((s & 0x3ff) ^ 0x200) - 0x200;
        u32 blended_or = (w & 0x0f0f0f0fu) | (acc & 0xf0f0f0f0u);
        u32 blended_xor = (w & 0x00ff00ffu) ^ (acc & 0x0f0f0f0fu);
        u32 rot = (blended_or << 11) | (blended_or >> 21);
        s32 sign_mask = s >> 31;
        s32 neg_lt = -(s < 0);
        u32 nonneg_bit = ((u32)s >> 31) ^ 1u;
        s32 masked_asr = (s >> 5) & 0x7f;
        s32 c_val = (s32)p->tag + (s32)p->s_ofs - (s32)p->u_ofs;
        p->bias = (s32)(p->bias + (ext10 >> 3) + (top_half & 15));
        p->delta = (s32)(p->delta - masked_asr + sign_mask);
        p->tile = (u32)((p->tile + (top_byte & 63u)) & 63u);
        p->parity = (u32)((p->parity ^ (nonneg_bit + (u32)(neg_lt & 3))) & 7u);
        p->pitch = (s16)(p->pitch + (s16)(c_val & 31));
        if (p->mode == 0u) {
            p->flags = (u16)((p->flags | 0x05u) & 0x1fu);
            acc = rot ^ blended_xor ^ (u32)p->bias;
        } else if (p->bias < 0) {
            p->flags = (u16)((p->flags ^ 0x0au) & 0x1fu);
            p->mode = (u32)((p->mode + 1u) & 7u);
            acc = (acc & 0x0000ffffu) | ((blended_xor ^ rot) & 0xffff0000u);
        } else {
            p->tag = (char)((p->tag + 3) & 0x7f);
            p->s_ofs = (s8)(p->s_ofs - (s8)(p->delta & 15));
            p->u_ofs = (u8)(p->u_ofs + (u8)(p->flags));
            acc += (rot ^ (u32)p->delta ^ (u32)(s32)p->pitch);
            if ((p->flags & 0x10u) != 0u && p->delta == 0) {
                break;
            }
        }
    }
    return acc;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BlindF3Step39DistributiveConstArithCodec",
          .function_name = "BlindF3Step39DistributiveConstArithCodec",
          .original_c = R"(
s32 BlindF3Step39DistributiveConstArithCodec(s32 a, s32 b, s32 c,
                                             u32 ua, u32 ub,
                                             s32* out_buf) {
    s32 d0 = (a + 19) * 13;
    s32 d1 = (a * 11) + (b * 11);
    s32 d2 = (a * 7) + (b * 15) - (c * 24) + ((a ^ b) * 37) +
             ((b + 3) * (-12)) + (c * 129);
    s32 sp2_q = a / 8;
    s32 sp2_r = b % 16;
    u32 up2_q = ua / 32u;
    u32 up2_r = ub % 64u;
    u32 udiv_sh = ((ua & 0x0fffffffu) << 3) / 8u;
    s32 snp_q0 = a / 3;
    s32 snp_r0 = b % 5;
    s32 snp_q1 = c / 10;
    u32 unp_q0 = ua / 7u;
    u32 unp_r0 = ub % 11u;
    u32 unp_q1 = (ua + ub) / 100u;
    s32 id_nor0 = ~(a | b);
    s32 id_nor1 = (~b) & (~c);
    s32 id_andnot = (~a) & c;
    s32 id_xora = (a ^ b) & a;
    s32 id_nxora = (~(b ^ c)) & b;
    s32 id_andxor = (a & c) ^ c;
    s32 id_xornn = (~a) ^ (~c);
    s32 id_xorn1 = (~b) ^ c;
    s32 id_xorc = (a ^ 0x5a5a) ^ 0x3c3c;
    s32 id_negp = -(a + 1);
    s32 id_negn = -(~b);
    s32 id_subm = c - (c & -32);
    s32 id_disj = (a & 1) + (a & 2);
    s32 inv_cmp = 1 - (a < b);
    s32 cond_add = (a < b) ? (c + 4) : c;
    s32 cond_mul = (a < c) * b + (a >= c) * d0;
    s32 le_zero = (((a - 1) | a) < 0) ? (b ^ 0x15) : (b + 7);
    s32 lo = (a < b) ? a : b;
    s32 hi = (b > c) ? b : c;
    s32 clamped = d1;
    u32 umin = (ua < ub) ? ua : ub;
    u32 umax = (ua > ub) ? ua : ub;
    s32 mix_id;
    s32 mix_div;
    if (clamped < lo) {
        clamped = lo;
    } else if (clamped > hi) {
        clamped = hi;
    }
    mix_id = (id_nor0 ^ id_nor1) + (id_andnot - id_xora) +
             (id_nxora ^ id_andxor) + (id_xornn + id_xorn1) +
             (id_xorc ^ id_negp ^ id_negn) + id_subm + id_disj;
    mix_div = (sp2_q + sp2_r + snp_q0 + snp_r0 + snp_q1) ^
              (s32)(up2_q + up2_r + udiv_sh + unp_q0 + unp_r0 + unp_q1);
    out_buf[0] = d0 + d1 + d2;
    out_buf[1] = mix_id;
    out_buf[2] = mix_div;
    out_buf[3] = clamped + cond_add + cond_mul + le_zero + inv_cmp + (s32)(umax - umin);
    return out_buf[0] ^ out_buf[1] ^ out_buf[2] ^ out_buf[3];
}
)",
      },
      RoundTripTestCase{
          .test_name = "BlindF3Step39SubwordSignExtendShiftMaskFilter",
          .function_name = "BlindF3Step39SubwordSignExtendShiftMaskFilter",
          .original_c = R"(
s32 BlindF3Step39SubwordSignExtendShiftMaskFilter(const char* c_in,
                                                  const s8* s8_in,
                                                  const u8* u8_in,
                                                  const s16* s16_in,
                                                  const u16* u16_in,
                                                  const u32* w_in,
                                                  s8* s8_out,
                                                  u16* u16_out,
                                                  s32 count) {
    s32 i;
    s32 n = count;
    s32 acc = 0;
    if (n < 0) {
        n = 0;
    } else if (n > 24) {
        n = 24;
    }
    for (i = 0; i < n; i++) {
        char ch = c_in[i];
        s8 sb = s8_in[i];
        u8 ub = u8_in[i];
        s16 sh = s16_in[i];
        u16 uh = u16_in[i];
        u32 w = w_in[i];
        s32 sw = (s32)w;
        s32 s_shift_fold = ((s32)((u32)(s32)sh << 4)) >> 6;
        u32 sign_of_asr = ((u32)(sw >> 5)) >> 31;
        u32 var_sh = ((3u << (ub & 7u)) << 4);
        u32 disj_sh = (((w & ~7u) + (u32)(ub & 7u)) >> 3);
        s32 plus_sh = (s32)((u32)((s32)sb + 13) << 3);
        s32 red_se8 = ((s32)(s8)sw) & 0x3f;
        s32 red_se16 = ((s32)(s16)sw) & 0xff;
        u32 not_shr = (~(w >> 4)) & 0x0fu;
        u32 ior_shr = ((w >> 3) | 0x5u) & 0x1fu;
        u32 xor_shr = ((w >> 5) ^ 0x3u) & 0x0fu;
        s32 neg_lsb = (-sw) & 1;
        s32 align_add = ((sw & ~15) + 19) & ~15;
        s32 bit = (s32)(ub & 31u);
        s32 delta = s_shift_fold + plus_sh + red_se8 + red_se16 + neg_lsb + (s32)ch;
        if ((w & 0x80000000u) != 0u) {
            delta += (s32)not_shr;
        }
        if ((w & 0x00040000u) != 0u) {
            delta ^= (s32)ior_shr;
        }
        if ((w & 0x40u) == 0x40u) {
            delta += (s32)xor_shr;
        }
        if ((s32)((u32)sw << 5) < 0) {
            delta -= (s32)sign_of_asr;
        }
        if (((w & 0xffu) << 3) < 256u && ((1u << bit) & w) != 0u) {
            delta += (s32)(var_sh & 0xfffu);
        }
        if (w >= 0x80000000u) {
            delta += (s32)(disj_sh & 0xffu);
        }
        if ((w ^ (u32)acc) <= 0x7fffffffu) {
            delta -= (s32)(uh & 0x3fu);
        }
        if ((u8)(ub - 32u) < 95u && (s16)(sh - 16) < 64) {
            delta ^= (s32)uh;
        }
        if (~(s32)sh < ~(s32)sb || (((sw >> 31) - sw) < 0)) {
            delta += align_add >> 4;
        }
        s8_out[i] = (s8)(delta & 0xff);
        u16_out[i] = (u16)((u32)uh ^ (u32)(delta & 0xffff));
        acc += delta + (s32)s8_out[i] + (s32)u16_out[i];
    }
    return acc;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BlindF3Step39Int64ShiftCarryComparePipeline",
          .function_name = "BlindF3Step39Int64ShiftCarryComparePipeline",
          .original_c = R"(
s64 BlindF3Step39Int64ShiftCarryComparePipeline(s64 a, s64 b,
                                                u64 ux, u64 uy,
                                                s32 i32, u32 u32v,
                                                s16 i16, u16 u16v,
                                                s8 i8, u8 u8v,
                                                s32 sh0, s32 sh1,
                                                u32* out_flags) {
    s32 s0 = sh0 & 63;
    s32 s1 = sh1 & 63;
    s32 s2 = (sh0 + sh1) & 63;
    s64 ext_s = (s64)i32 + (s64)((u64)(s64)i16 << 16) + (s64)i8;
    u64 ext_u = (u64)u32v + ((u64)u16v << 32) + (u64)u8v;
    s64 doubled = a + a;
    s64 carry_p = (a + b) + 19LL;
    s64 carry_n = (b - a) - 25LL;
    s64 carry_min = (a - 32768LL) + (100LL - b);
    s64 sh_const = (s64)((u64)a << 5) ^ (s64)((u64)b << 32) ^
                   (s64)((u64)a << 43) ^ (b >> 7) ^ (a >> 32) ^ (b >> 39);
    u64 ush_const = ((ux >> 11) | (uy >> 32)) ^ (ux >> 45);
    s64 sh_var = (s64)((u64)a << s0) ^ (b >> s1);
    u64 ush_var = (ux << s1) ^ (uy >> s2);
    s64 bit_ops = ~(a | b) ^ (~b & (s64)ux) ^ (-a);
    u32 flags = 0u;
    s64 acc = doubled + carry_p - carry_n + carry_min + ext_s;
    if (a < b) { flags |= 0x001u; acc += sh_const; }
    if (a <= b) { flags |= 0x002u; acc ^= bit_ops; }
    if (a > b) { flags |= 0x004u; acc -= sh_var; }
    if (a >= b) { flags |= 0x008u; acc += (s64)ext_u; }
    if (a == b) { flags |= 0x010u; acc = ~acc; }
    if (a != b) { flags |= 0x020u; acc += 1LL; }
    if (ux < uy) { flags |= 0x040u; acc ^= (s64)ush_const; }
    if (ux <= uy) { flags |= 0x080u; acc += (s64)ush_var; }
    if (ux > uy) { flags |= 0x100u; acc -= (s64)(ux & uy); }
    if (ux >= uy) { flags |= 0x200u; acc |= (s64)(ux ^ uy); }
    if (ux == uy) { flags |= 0x400u; acc ^= 0x0000000500000003LL; }
    if (ux != uy) { flags |= 0x800u; acc += (s64)(u32)(acc & 0xffffffffLL); }
    *out_flags = flags ^ (u32)(u16)acc ^ (u32)(u8)(acc >> 32);
    return acc;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BlindF3Step39Int64MulDivModLoopWithCalls",
          .function_name = "BlindF3Step39Int64MulDivModLoopWithCalls",
          .original_c = R"(
extern s64 BlindF3Step39TelemetryHook(s64 sum, u64 tag, f64 rate,
                                      s32 step, s32 mode, f32 gain);

s64 BlindF3Step39Int64MulDivModLoopWithCalls(const s64* s_in, const u64* u_in,
                                             const s32* divs, s64* s_out,
                                             s32 count, f64 rate, f32 gain) {
    s32 i;
    s32 k;
    s32 n = count;
    s64 s_acc = 0x0000000100000013LL;
    u64 u_acc = 0x0000000200000007ULL;
    f64 d_acc = rate;
    if (n < 1) {
        n = 1;
    } else if (n > 12) {
        n = 12;
    }
    for (i = 0; i < n; i++) {
        s64 sv = s_in[i];
        u64 uv = u_in[i];
        s64 sd = (s64)((divs[i & 7] & 0x3fff) | 3);
        u64 ud = (u64)((u32)(divs[(i + 3) & 7] & 0x3fff) | 5u);
        s64 sq = sv / sd;
        s64 sr = sv % sd;
        u64 uq = uv / ud;
        u64 ur = uv % ud;
        s64 prod = (sq + (s64)i) * (sr | 1LL);
        u64 uprod = (uq ^ 0x55ULL) * (ur + 3ULL);
        for (k = 0; k < 3; k++) {
            s64 step_q = (prod >> (k + 1)) + (s64)((u64)(s64)divs[(i + k) & 7] << 4);
            prod = prod + step_q - (s64)(uprod & 0xffffULL);
            uprod = (uprod << 2) ^ (u64)sd;
        }
        s_acc += prod + (s64)uq;
        u_acc ^= uprod + (u64)(sr & 0xffffffffLL);
        if ((i & 3) == 1) {
            f64 scaled = (f64)s_acc * 0.0001 + d_acc;
            f32 approx = (f32)s_acc * 0.00025f + gain;
            s64 hook = BlindF3Step39TelemetryHook(s_acc, u_acc, scaled, i,
                                                  divs[i & 7], approx);
            d_acc = scaled * 0.5 + (f64)(s32)(hook & 0x7fffLL);
            s_acc = (s_acc ^ hook) + (s64)d_acc;
        }
        s_out[i] = s_acc ^ (s64)u_acc;
    }
    return s_acc + (s64)u_acc + (s64)((f32)d_acc * gain);
}
)",
      },
      RoundTripTestCase{
          .test_name = "BlindF3Step39FpSpecialConstConversionsAndBranchTree",
          .function_name = "BlindF3Step39FpSpecialConstConversionsAndBranchTree",
          .original_c = R"(
extern f64 sqrt(f64 x);
extern f32 sqrtf(f32 x);
extern f64 fabs(f64 x);
extern f32 fabsf(f32 x);

f64 BlindF3Step39FpSpecialConstConversionsAndBranchTree(const s32* in_i,
                                                        const u32* in_u,
                                                        const s64* in_q,
                                                        f32 xf, f32 yf,
                                                        f64 xd, f64 yd,
                                                        s32* out_i,
                                                        u32* out_u,
                                                        s64* out_q,
                                                        f32* out_f) {
    f32 from_mem_sf = (f32)in_i[0];
    f64 from_mem_df = (f64)in_i[1];
    f32 from_u32_sf = (f32)in_u[0];
    f64 from_u32_df = (f64)in_u[1];
    f64 from_s64_df = (f64)in_q[0];
    f32 id_f0 = (f32)((f64)xf);
    f32 id_f1 = (f32)(-(f64)yf);
    f32 id_f2 = (f32)fabs((f64)xf);
    f32 sp_f = (xf + 0.0f) * 1.0f + (yf * -1.0f) + (id_f0 * 2.0f);
    f64 sp_d = (xd + 0.0) * 1.0 + (yd * -1.0) + (-(xd - yd)) * 2.0;
    f32 r_sf = sqrtf(xf * xf + yf * yf + 1.0f);
    f64 r_df = sqrt(xd * xd + yd * yd + 1.0);
    f32 abs_tern_f = (yf < 0.0f) ? -yf : yf;
    f64 acc = sp_d + from_mem_df + from_u32_df * 0.001 + from_s64_df * 0.0001;
    f32 facc = sp_f + from_mem_sf + from_u32_sf * 0.01f + id_f1 + id_f2;
    if (xf < yf) {
        if (xd <= yd) {
            acc = acc + r_df * 2.0;
            facc = facc - fabsf(xf - yf);
        } else if (xd == yd) {
            acc = -acc + 1.0;
            facc = facc * -1.0f;
        } else {
            acc = acc / (fabs(yd) + 1.0);
            facc = facc + r_sf;
        }
    } else if (xf == yf) {
        if (xd != 0.0) {
            acc = acc * 0.5 + fabs(xd);
        } else {
            acc = acc - 1.0;
        }
        facc = abs_tern_f + 2.0f;
    } else {
        if (xd >= yd) {
            acc = (acc > 512.0) ? 512.0 : ((acc < -512.0) ? -512.0 : acc);
        } else {
            acc = acc - r_df;
        }
        if (facc <= 0.0f) {
            facc = -facc + 1.0f;
        }
    }
    out_i[0] = (s32)acc;
    out_i[1] = (s32)facc;
    out_u[0] = (u32)(fabs(acc) + 2.0);
    out_u[1] = (u32)(fabsf(facc) + 1.0f);
    out_q[0] = (s64)acc;
    out_f[0] = facc;
    out_f[1] = (f32)acc;
    return acc + (f64)facc + (f64)out_i[0];
}
)",
      },
      RoundTripTestCase{
          .test_name = "BlindF3Step39FpGpRegisterPressureSpillCrossBank",
          .function_name = "BlindF3Step39FpGpRegisterPressureSpillCrossBank",
          .original_c = R"(
extern f64 sqrt(f64 x);
extern s32 BlindF3Step39ImpulseResolve(s32 id, f64 energy, f32 impulse, s32 flags);

union BlindF3Step39FloatBits {
    f32 f;
    u32 u;
};

f64 BlindF3Step39FpGpRegisterPressureSpillCrossBank(const f64* mat,
                                                    const f32* vel,
                                                    s32* state,
                                                    f64* out_d,
                                                    f32* out_f,
                                                    s32 seed) {
    f64 d0 = mat[0], d1 = mat[1], d2 = mat[2], d3 = mat[3];
    f64 d4 = mat[4], d5 = mat[5], d6 = mat[6], d7 = mat[7];
    f32 v0 = vel[0], v1 = vel[1], v2 = vel[2], v3 = vel[3];
    s32 g0 = state[0], g1 = state[1], g2 = state[2], g3 = state[3];
    s32 g4 = state[4], g5 = state[5];
    s32 dv0 = (g4 & 63) + 3;
    s32 dv1 = (g5 & 63) + 5;
    s32 q0 = g0 / dv0;
    s32 r0 = g1 % dv0;
    s32 q1 = (g2 + seed) / dv1;
    s32 r1 = (g3 - seed) % dv1;
    f64 norm0 = sqrt(d0 * d0 + d1 * d1 + d2 * d2 + 1.0);
    f64 norm1 = sqrt(d3 * d3 + d4 * d4 + d5 * d5 + 1.0);
    f64 e0 = (d0 * d3 + d1 * d4 + d2 * d5) / norm0;
    f64 e1 = (d6 * d7 - d1 * d2) / norm1;
    union BlindF3Step39FloatBits fb0;
    union BlindF3Step39FloatBits fb1;
    u32 exp0;
    u32 mant1;
    s32 res0;
    s32 res1;
    fb0.f = v0 * v2 + v1 * 1.5f;
    fb1.f = v1 * v3 - v0 * 0.5f;
    exp0 = (fb0.u >> 23) & 0xffu;
    mant1 = fb1.u & 0x007fffffu;
    fb0.u ^= 0x80000000u;
    res0 = BlindF3Step39ImpulseResolve(q0 ^ r0, e0 + e1, fb0.f, (s32)exp0);
    res1 = BlindF3Step39ImpulseResolve(q1 + r1, norm0 - norm1, fb1.f + v3, res0);
    state[0] = g0 + res0 + q0;
    state[1] = g1 - res1 + r0;
    state[2] = g2 ^ res0 ^ q1;
    state[3] = g3 + res1 - r1;
    state[4] = (s32)(exp0 ^ (mant1 & 0xfffu));
    out_d[0] = d0 + d4 + e0 * 2.0 + (f64)res0;
    out_d[1] = d1 + d5 + e1 * -1.0 + (f64)res1;
    out_d[2] = d2 + d6 + norm0 + d3;
    out_d[3] = d7 + norm1 + (f64)(g4 + g5);
    out_f[0] = fb0.f + v0 + v2 + (f32)(q0 & 255);
    out_f[1] = fb1.f + v1 + v3 + (f32)(r1 & 255);
    return out_d[0] + out_d[1] + out_d[2] + out_d[3] +
           (f64)(out_f[0] + out_f[1]) + (f64)(state[0] ^ state[2]);
}
)",
      },
      RoundTripTestCase{
          .test_name = "BlindF3Step39DenseAndSparseSwitchJumpTreeCrossJump",
          .function_name = "BlindF3Step39DenseAndSparseSwitchJumpTreeCrossJump",
          .original_c = R"(
struct BlindF3Step39SeqState {
    s32 acc;
    s32 pitch;
    u32 mask;
    s32 last_err;
};

extern s32 BlindF3Step39SeqEventCommit(s32 op, s32 acc, u32 mask);

s32 BlindF3Step39DenseAndSparseSwitchJumpTreeCrossJump(const u8* ops,
                                                       const s32* args,
                                                       s32 count,
                                                       s32 sparse_cmd,
                                                       struct BlindF3Step39SeqState* st) {
    s32 i = 0;
    s32 n = count;
    s32 acc = st->acc;
    s32 pitch = st->pitch;
    u32 mask = st->mask;
    if (n < 0) {
        n = 0;
    } else if (n > 20) {
        n = 20;
    }
    while (i < n) {
        s32 op = (s32)ops[i];
        s32 arg = args[i];
        s32 r;
        switch (op) {
            case 0: acc += arg + 5; break;
            case 1: acc = (acc ^ arg) + (pitch >> 2); break;
            case 2: mask |= (u32)(arg & 0xff);
            case 3:
                pitch += (arg & 63) - 16;
                acc -= pitch;
                break;
            case 4:
                r = BlindF3Step39SeqEventCommit(op, acc + arg, mask ^ 0x33u);
                st->last_err = r;
                acc = (r * 3) ^ (s32)mask;
                pitch += r & 15;
                break;
            case 5:
                if (arg == 0) {
                    i++;
                    continue;
                }
                mask = (mask & 0xffff0000u) | ((u32)arg & 0x0000ffffu);
                break;
            case 6: acc ^= 0x55aa;
            case 7:
                mask ^= (u32)arg;
                pitch = (pitch >> 1) + 7;
                break;
            case 8:
                r = BlindF3Step39SeqEventCommit(op, acc + arg, mask ^ 0x33u);
                st->last_err = r;
                acc = (r * 3) ^ (s32)mask;
                pitch += r & 15;
                break;
            case 9:
                r = BlindF3Step39SeqEventCommit(op, acc + arg, mask ^ 0x33u);
                st->last_err = r;
                acc = (r * 3) ^ (s32)mask;
                pitch += r & 15;
                break;
            default: acc = ~(acc | arg); break;
        }
        i++;
    }
    switch (sparse_cmd) {
        case -1024:
            st->acc = acc - 1024;
            st->pitch = pitch + 4;
            st->mask = mask ^ 0x11u;
            return st->acc + st->pitch;
        case -64:  acc = (acc >> 2) - 64; break;
        case -3:   acc ^= pitch * 3; break;
        case -2:   acc += (s32)(mask & 0xfffu); break;
        case -1:   acc = -acc; break;
        case 0:
            st->acc = acc - 1024;
            st->pitch = pitch + 4;
            st->mask = mask ^ 0x11u;
            return st->acc + st->pitch;
        case 17:   pitch += acc & 31; break;
        case 255:  mask |= 0xff00u; break;
        case 1024: acc += 1024; break;
        case 8192:
            st->acc = acc - 1024;
            st->pitch = pitch + 4;
            st->mask = mask ^ 0x11u;
            return st->acc + st->pitch;
        default:   acc ^= sparse_cmd; break;
    }
    st->acc = acc;
    st->pitch = pitch;
    st->mask = mask;
    return acc + pitch + (s32)(mask & 0xffffu);
}
)",
      },
      RoundTripTestCase{
          .test_name = "BlindF3Step39NestedLoopHoistSignFillInvariant",
          .function_name = "BlindF3Step39NestedLoopHoistSignFillInvariant",
          .original_c = R"(
struct BlindF3Step39FilterCfg {
    s32 scale;
    s32 bias;
    u32 mask_a;
    u32 mask_b;
    s32 base_delta;
    s16 min_clamp;
    s16 max_clamp;
    s8 kernel_w[4];
};

s64 BlindF3Step39NestedLoopHoistSignFillInvariant(const s16* grid,
                                                  s16* out_grid,
                                                  const struct BlindF3Step39FilterCfg* cfg,
                                                  s32 rows,
                                                  s32 cols) {
    s32 r;
    s32 c;
    s32 k;
    s32 nr = rows;
    s32 nc = cols;
    s64 total = 0LL;
    u32 hash = 0x2468ace1u;
    if (nr < 1) {
        nr = 1;
    } else if (nr > 4) {
        nr = 4;
    }
    if (nc < 1) {
        nc = 1;
    } else if (nc > 3) {
        nc = 3;
    }
    for (r = 0; r < nr; r++) {
        const s16* row_in = grid + (r * 6);
        s16* row_out = out_grid + (r * 6);
        for (c = 0; c < nc; c++) {
            s32 conv = cfg->bias;
            s32 lo = (s32)cfg->min_clamp;
            s32 hi = (s32)cfg->max_clamp;
            s64 inv_delta = (s64)cfg->base_delta;
            u32 mix_or;
            u32 mix_xor;
            for (k = 0; k < 4; k++) {
                s32 sample = (s32)row_in[c + k];
                s32 weight = (s32)cfg->kernel_w[k];
                conv += ((sample + 7) * 5 + (weight * cfg->scale)) >> 2;
                total += inv_delta + (s64)(sample * weight);
                hash = ((hash ^ 0x5a3c9e17u) + (u32)(conv & 0xfff)) ^ 0x13579bdfu;
            }
            if (conv < lo) {
                conv = lo;
            } else if (conv > hi) {
                conv = hi;
            }
            mix_or = ((u32)conv & cfg->mask_a) | (hash & cfg->mask_b);
            mix_xor = ((u32)conv & 0x00ffu) ^ (hash & 0x0ff0u);
            row_out[c] = (s16)((mix_or ^ mix_xor) & 0x7fffu);
            total += (s64)row_out[c];
        }
    }
    return total + (s64)(((s32)(hash & 0x7fffffffu) % 251) + ((s32)(hash >> 16) / 7));
}
)",
      },
      RoundTripTestCase{
          .test_name = "BlindF3Step39VolatileMmioStructAliasBarrier",
          .function_name = "BlindF3Step39VolatileMmioStructAliasBarrier",
          .original_c = R"(
struct BlindF3Step39DmaDev {
    volatile u32 status;
    volatile u32 cmd;
    volatile u32 dma_addr;
    volatile u32 dma_len;
    volatile u32 irq_ack;
    u16 queued;
    s16 err_delta;
    u8 state;
    u8 retries;
    u16 reserved;
    u32 flags : 6;
    s32 priority : 10;
    u32 channel : 16;
};

extern s32 BlindF3Step39DmaNotify(u32 channel, s32 status_code, u32 csum);

s32 BlindF3Step39VolatileMmioStructAliasBarrier(struct BlindF3Step39DmaDev* dev,
                                                u32* words,
                                                u16* halves,
                                                u8* bytes,
                                                s32 count,
                                                s32 max_wait) {
    s32 spins = 0;
    s32 retry_cnt = 0;
    s32 i;
    s32 n = count;
    s32 limit = max_wait;
    u32 csum = 0u;
    s32 err_code = 0;
    if (limit < 1) {
        limit = 1;
    } else if (limit > 16) {
        limit = 16;
    }
    if (n < 1) {
        n = 1;
    } else if (n > 12) {
        n = 12;
    }
retry_wait:
    while ((dev->status & 0x80000001u) != 0u) {
        spins++;
        if (spins >= limit) {
            dev->retries = (u8)(dev->retries + 1u);
            dev->err_delta = (s16)(dev->err_delta - 1);
            retry_cnt++;
            if (retry_cnt < 2) {
                dev->irq_ack = 0x00000001u;
                spins = 0;
                goto retry_wait;
            }
            err_code = -1;
            goto cleanup_exit;
        }
    }
    dev->state = 1u;
    dev->flags = (u32)((dev->flags | 0x09u) & 0x3fu);
    dev->cmd = 0x00000020u | (dev->channel & 0xffu);
    for (i = 0; i < n; i++) {
        u32 w = words[i];
        u16 h = halves[i];
        u8 b = bytes[i];
        u32 st_snap = dev->status;
        words[i] = (w ^ 0xa55a0001u) + (u32)h;
        halves[i] = (u16)((h ^ (u16)(st_snap & 0xffffu)) + (u16)b);
        bytes[i] = (u8)((b + (u8)(words[i] & 0xffu)) ^ dev->state);
        csum = (csum + words[i]) ^ (u32)halves[i] ^ (u32)bytes[i];
        dev->queued = (u16)(dev->queued + 1u);
        if ((st_snap & 0x00020000u) != 0u) {
            dev->dma_addr = (u32)(i * 4);
            dev->dma_len = (u32)((n - i) * 4);
            dev->priority = (s32)(dev->priority + 1);
        }
    }
    dev->cmd = 0x00000004u;
    if ((dev->status & 0x00000010u) != 0u) {
        err_code = -2;
        dev->state = 3u;
    } else {
        dev->state = 2u;
        dev->irq_ack = 0x000000ffu;
    }
cleanup_exit:
    csum ^= (u32)BlindF3Step39DmaNotify(dev->channel, err_code, csum);
    return (s32)(csum & 0x7fffffffu) + (s32)dev->queued + dev->priority + (s32)dev->err_delta;
}
)",
      },
      RoundTripTestCase{
          .test_name = "BlindF3Step39UnionTypePunningEndianCodec",
          .function_name = "BlindF3Step39UnionTypePunningEndianCodec",
          .original_c = R"(
union BlindF3Step39PunWord64 {
    u8 b[8];
    s8 sb[8];
    u16 h[4];
    s16 sh[4];
    u32 w[2];
    f32 f[2];
    f64 d;
    u64 q;
};

f64 BlindF3Step39UnionTypePunningEndianCodec(const union BlindF3Step39PunWord64* in_rec,
                                             union BlindF3Step39PunWord64* out_rec,
                                             s32 count,
                                             s32 mode) {
    s32 i;
    s32 n = count;
    u64 q_acc = 0x0102030405060708ULL;
    f64 d_acc = 0.25;
    if (n < 0) {
        n = 0;
    } else if (n > 12) {
        n = 12;
    }
    for (i = 0; i < n; i++) {
        union BlindF3Step39PunWord64 u = in_rec[i];
        s32 kind = (mode + i) & 3;
        switch (kind) {
            case 0: {
                u32 v0 = u.w[0];
                u32 v1 = u.w[1];
                u32 bswap0 = ((v0 & 0x000000ffu) << 24) |
                             ((v0 & 0x0000ff00u) << 8) |
                             ((v0 >> 8) & 0x0000ff00u) |
                             (v0 >> 24);
                u32 hrot1 = (v1 << 16) | (v1 >> 16);
                u.w[0] = bswap0;
                u.w[1] = hrot1;
                q_acc ^= u.q + (u64)(s64)u.sb[0] + (u64)u.b[7];
                break;
            }
            case 1: {
                u32 bits = u.w[0];
                u32 exp_field = (bits >> 23) & 0xffu;
                u32 new_exp = ((exp_field + 1u) & 0x7fu) | 0x40u;
                u.w[0] = (bits & 0x807fffffu) | (new_exp << 23);
                u.f[1] = u.f[0] * 0.5f + (f32)u.sh[2];
                d_acc += (f64)u.f[1];
                q_acc += (u64)u.h[1];
                break;
            }
            case 2: {
                u8 t0 = u.b[0];
                u8 t1 = u.b[1];
                u.b[0] = u.b[7];
                u.b[7] = t0;
                u.b[1] = (u8)(((t1 & 0x0fu) << 4) | ((t1 >> 4) & 0x0fu));
                u.sh[2] = (s16)(u.sh[2] + (s16)u.sb[3]);
                u.q = (u.q << 7) | (u.q >> 57);
                q_acc += u.q;
                break;
            }
            default: {
                u32 hi = u.w[0];
                u32 lo = u.w[1];
                u.w[0] = (lo & 0x000fffffu) | 0x3ff00000u;
                u.w[1] = hi ^ 0x55aa55aau;
                d_acc = (d_acc + u.d) * 0.5;
                q_acc ^= (u64)(u32)((s32)u.sh[0] + (s32)u.sh[1]);
                break;
            }
        }
        out_rec[i] = u;
    }
    return d_acc + (f64)(s32)(q_acc ^ (q_acc >> 32));
}
)",
      },
      RoundTripTestCase{
          .test_name = "BlindF3Step39DirectIndirectManyArgCallbackRouter",
          .function_name = "BlindF3Step39DirectIndirectManyArgCallbackRouter",
          .original_c = R"(
typedef f64 (*BlindF3Step39PassFn)(s32 ctx, f32 x, f64 y, s64 stamp,
                                   u16 flags, s8 layer, s32* out_code,
                                   f32 scale);

extern f64 BlindF3Step39PassAlpha(s32 ctx, f32 x, f64 y, s64 stamp,
                                  u16 flags, s8 layer, s32* out_code, f32 scale);
extern f64 BlindF3Step39PassBeta(s32 ctx, f32 x, f64 y, s64 stamp,
                                 u16 flags, s8 layer, s32* out_code, f32 scale);
extern f64 BlindF3Step39PassGamma(s32 ctx, f32 x, f64 y, s64 stamp,
                                  u16 flags, s8 layer, s32* out_code, f32 scale);
extern f64 BlindF3Step39PassDelta(s32 ctx, f32 x, f64 y, s64 stamp,
                                  u16 flags, s8 layer, s32* out_code, f32 scale);
extern s32 BlindF3Step39EvalFpFirst(f32 a, f32 b, s32 tag, f64 weight,
                                    s64 stamp, u8 mode, s16 bias);

struct BlindF3Step39RouterHooks {
    BlindF3Step39PassFn primary;
    BlindF3Step39PassFn fallback;
    s32 base_ctx;
    s16 bias;
    u8 mode;
    s8 layer;
};

static const BlindF3Step39PassFn kBf3s39PassTable[4] = {
    BlindF3Step39PassAlpha,
    BlindF3Step39PassBeta,
    BlindF3Step39PassGamma,
    BlindF3Step39PassDelta
};

f64 BlindF3Step39DirectIndirectManyArgCallbackRouter(const struct BlindF3Step39RouterHooks* hooks,
                                                     s32 sel, f32 x, f32 scale,
                                                     f64 y, s64 stamp,
                                                     u16 flags, s32* out_codes) {
    s32 i;
    s32 code_tmp = 0;
    s32 ctx = hooks->base_ctx ^ sel;
    s8 layer = hooks->layer;
    u8 mode = hooks->mode;
    s16 bias = hooks->bias;
    f64 total = y * 0.5;
    s64 cur_stamp = stamp;
    s32 pre = BlindF3Step39EvalFpFirst(x, scale, ctx, y, cur_stamp, mode, bias);
    out_codes[0] = pre;
    for (i = 0; i < 3; i++) {
        BlindF3Step39PassFn fn = kBf3s39PassTable[(sel + i) & 3];
        f64 r = fn(ctx + i, x + (f32)i, total, cur_stamp,
                   (u16)(flags ^ (u16)i), (s8)(layer + i), &code_tmp, scale);
        out_codes[i + 1] = code_tmp;
        total += r;
        cur_stamp += (s64)code_tmp + 17LL;
    }
    if (hooks->primary != 0 && total > 0.0) {
        total += hooks->primary(ctx, x * 2.0f, total, cur_stamp,
                                flags, layer, &code_tmp, scale * 0.5f);
        out_codes[4] = code_tmp;
    } else if (hooks->fallback != 0) {
        total -= hooks->fallback(ctx ^ 1, -x, y, cur_stamp - 5LL,
                                 (u16)(flags | 1u), layer, &code_tmp, scale);
        out_codes[4] = code_tmp;
    } else {
        out_codes[4] = BlindF3Step39EvalFpFirst(scale, x, pre, total,
                                                cur_stamp, mode, bias);
    }
    return total + (f64)out_codes[4] + (f64)(s32)(cur_stamp & 0xffffLL);
}
)",
      },
      RoundTripTestCase{
          .test_name = "BlindF3Step39LargeStructHugeOffsetAndSmallDataGp",
          .function_name = "BlindF3Step39LargeStructHugeOffsetAndSmallDataGp",
          .original_c = R"(
struct BlindF3Step39WorldArena {
    u8 tiles[16400];
    s16 heights[8400];
    s32 tail_tick;
    s16 tail_bias;
    u8 tail_mode;
    s8 tail_trim;
    f32 tail_gain;
    f64 tail_energy;
    s64 tail_hash;
};

extern s32 g_bf3s39_gp_tick;
extern s16 g_bf3s39_gp_bias;
extern u8 g_bf3s39_gp_mask;
extern s32 g_bf3s39_big_lut[48];
s64 g_bf3s39_gp_epoch;
static s32 s_bf3s39_gp_acc = 41;
static f64 s_bf3s39_gp_scale = 0.75;
static const s16 kBf3s39LargeWeights[24] = {
    12, -7, 19, 5, -11, 23, 3, -15,
    29, -4, 17, 8, -21, 14, 6, -9,
    31, -2, 13, 10, -18, 25, 1, -6
};

f64 BlindF3Step39LargeStructHugeOffsetAndSmallDataGp(struct BlindF3Step39WorldArena* dst,
                                                     const struct BlindF3Step39WorldArena* src,
                                                     s32 idx,
                                                     f32 gain_delta) {
    s32 k = idx & 7;
    const s32* lut_mid = &g_bf3s39_big_lut[24];
    const s16* wt_mid = &kBf3s39LargeWeights[12];
    s32 neg_lut = lut_mid[-5] + lut_mid[k - 8];
    s32 pos_lut = g_bf3s39_big_lut[k + 12];
    s32 wt_sum = (s32)wt_mid[-3] + (s32)wt_mid[k - 6] + (s32)kBf3s39LargeWeights[k + 8];
    s32 base_tick = src->tail_tick + g_bf3s39_gp_tick + s_bf3s39_gp_acc;
    s32 sub_mix = (s32)src->tail_bias + (s32)src->tail_mode + (s32)src->tail_trim +
                  (s32)g_bf3s39_gp_bias;
    f32 new_gain = src->tail_gain + gain_delta;
    f64 new_energy = src->tail_energy * s_bf3s39_gp_scale + (f64)new_gain;
    s64 new_hash = (src->tail_hash ^ g_bf3s39_gp_epoch) + (s64)(neg_lut + pos_lut);
    s32 i;
    for (i = 0; i < 4; i++) {
        u8 t = src->tiles[(k * 4) + i];
        s16 h = src->heights[4096 + k + i];
        dst->tiles[(k * 4) + i] = (u8)((t ^ g_bf3s39_gp_mask) + (u8)i);
        dst->heights[4096 + k + i] = (s16)(h + (s16)(wt_sum & 63));
        base_tick += (s32)t + (s32)h;
    }
    s_bf3s39_gp_acc = (base_tick ^ sub_mix) + wt_sum;
    g_bf3s39_gp_epoch += (s64)(s_bf3s39_gp_acc & 0xfff);
    dst->tail_tick = base_tick + neg_lut;
    dst->tail_bias = (s16)(src->tail_bias + (s16)(pos_lut & 255));
    dst->tail_mode = (u8)((src->tail_mode + 1u) & 15u);
    dst->tail_trim = (s8)(src->tail_trim - (s8)(k & 7));
    dst->tail_gain = new_gain;
    dst->tail_energy = new_energy + (f64)(sub_mix & 255);
    dst->tail_hash = new_hash + (s64)s_bf3s39_gp_acc;
    return dst->tail_energy + (f64)dst->tail_gain +
           (f64)(s32)(dst->tail_hash ^ (dst->tail_hash >> 32));
}
)",
      },
      RoundTripTestCase{
          .test_name = "BlindF3Step39BitfieldStructCopyAndStateMachine",
          .function_name = "BlindF3Step39BitfieldStructCopyAndStateMachine",
          .original_c = R"(
struct BlindF3Step39Chunk13 {
    u8 b[13];
};

struct BlindF3Step39Frame22 {
    s16 h[11];
};

struct BlindF3Step39SectorHdr {
    u32 version : 3;
    s32 offset_delta : 13;
    u32 crc_nib : 4;
    s32 gain : 8;
    u32 active : 1;
    u32 locked : 1;
    u32 dirty : 2;
};

extern s32 BlindF3Step39SectorProbe(const struct BlindF3Step39Chunk13* c, s32 attempt);
extern s32 BlindF3Step39SectorCommit(const struct BlindF3Step39Frame22* f, u32 crc);

s32 BlindF3Step39BitfieldStructCopyAndStateMachine(struct BlindF3Step39Chunk13* dst13,
                                                   const struct BlindF3Step39Chunk13* src13,
                                                   struct BlindF3Step39Frame22* dst22,
                                                   const struct BlindF3Step39Frame22* src22,
                                                   struct BlindF3Step39SectorHdr* hdr,
                                                   s32 seed) {
    struct BlindF3Step39Chunk13 local13;
    struct BlindF3Step39Frame22 local22;
    s32 attempt = 0;
    s32 probe_rc;
    u32 crc = (u32)seed;
    s32 result = 0;
    local13 = *src13;
    local22 = *src22;
    if (hdr->active == 0u) {
        hdr->dirty = 1u;
        hdr->gain = (s32)(hdr->gain - 3);
        *dst13 = local13;
        return hdr->offset_delta - (s32)hdr->version;
    }
state_retry:
    probe_rc = BlindF3Step39SectorProbe(&local13, attempt);
    if (probe_rc < 0) {
        attempt++;
        local13.b[attempt & 7] ^= (u8)(seed & 0xff);
        hdr->offset_delta = (s32)(hdr->offset_delta + (probe_rc / 6));
        if (attempt < 3 && hdr->locked == 0u) {
            goto state_retry;
        }
        goto state_abort;
    }
    crc = ((crc & 0x0f0f0f0fu) ^ ((u32)probe_rc & 0x33333333u)) |
          (((u32)local13.b[0] << 8) & 0x0000ff00u);
    local22.h[0] = (s16)(local22.h[0] + (s16)(probe_rc % 13));
    local22.h[10] = (s16)(local22.h[10] ^ (s16)(hdr->gain));
    if ((crc & 0x00010000u) != 0u && hdr->offset_delta < 0) {
        hdr->dirty = 2u;
        goto state_abort;
    }
    hdr->crc_nib = (u32)((crc ^ (crc >> 12)) & 0x0fu);
    hdr->version = (u32)((hdr->version + 1u) & 7u);
    hdr->dirty = 0u;
    *dst13 = local13;
    *dst22 = local22;
    result = BlindF3Step39SectorCommit(dst22, crc);
    if (result < 0) {
        goto state_abort;
    }
    return result + (s32)hdr->crc_nib + hdr->offset_delta + (s32)dst22->h[5];
state_abort:
    hdr->locked = 1u;
    hdr->gain = (s32)(hdr->gain + 1);
    *dst13 = local13;
    *dst22 = local22;
    return -((s32)hdr->version + (s32)hdr->dirty + (s32)local13.b[12]);
}
)",
      },
      RoundTripTestCase{
          .test_name = "BlindF3Step39HybridDspGeometryMicroKernel",
          .function_name = "BlindF3Step39HybridDspGeometryMicroKernel",
          .original_c = R"(
extern f64 sqrt(f64 x);
extern f32 fabsf(f32 x);

typedef s32 (*BlindF3Step39LodHookFn)(s32 lod, f32 dist, f64 energy,
                                      s64 accum, u32 mask, s16 pan, s8 bias);

struct BlindF3Step39VoiceNode {
    u32 flags : 5;
    s32 bias : 11;
    u32 lod : 4;
    s32 pan : 12;
    s16 pos[3];
    char label;
    u8 weight;
    s32 gain_raw;
    f32 radius;
    f64 energy;
};

static s32 s_bf3s39_frame_seq = 7;
static const s16 kBf3s39LodCurve[16] = {
    256, 240, 224, 204, 184, 162, 140, 118,
    96, 76, 58, 42, 28, 18, 10, 4
};

f64 BlindF3Step39HybridDspGeometryMicroKernel(struct BlindF3Step39VoiceNode* nodes,
                                              s32 count,
                                              volatile u32* hw_trace,
                                              BlindF3Step39LodHookFn on_lod,
                                              u32 mask_seed) {
    s32 i;
    s32 n = count;
    s64 q_acc = 0x0000000100000005LL;
    f64 d_total = 0.0;
    u32 mix_mask = mask_seed;
    if (n < 1) {
        n = 1;
    } else if (n > 8) {
        n = 8;
    }
    s_bf3s39_frame_seq += 1;
    for (i = 0; i < n; i++) {
        struct BlindF3Step39VoiceNode* v = &nodes[i];
        f64 gx = (f64)v->pos[0];
        f64 gy = (f64)v->pos[1];
        f64 gz = (f64)v->pos[2];
        f64 dist = sqrt(gx * gx + gy * gy + gz * gz + 1.0);
        f32 fdist = fabsf((f32)dist - v->radius * 1.0f) + 0.25f;
        f64 gain_d = (f64)v->gain_raw * 0.0625 + v->energy * 2.0 + 0.0;
        u32 u_dist = (u32)(dist + 1.0);
        u32 m_xor = (mix_mask & 0x0f0f0f0fu) ^ (u_dist & 0xf0f0f0f0u);
        u32 m_or = (mix_mask & 0x00ff00ffu) | (u_dist & 0xff00ff00u);
        s32 nor_tag = ~((s32)v->weight | (s32)v->label);
        s32 step_i = (v->pan / 3) + (v->bias % 12) + ((s32)v->pos[0] / 8) +
                     (s32)(u_dist % 16u);
        s32 lod_idx = (s32)(v->lod & 15u);
        s32 curve_w = (s32)kBf3s39LodCurve[lod_idx];
        q_acc += (s64)((u64)(s64)step_i << 7) - (q_acc >> 35) +
                 (s64)(curve_w * (s32)v->weight);
        switch (v->flags & 7u) {
            case 0:
                v->pan = (s32)(v->pan + (step_i & 31));
                d_total += gain_d * 0.5;
                break;
            case 1:
                v->bias = (s32)(v->bias - (nor_tag & 15));
                d_total -= (f64)(fdist * -1.0f);
                break;
            case 2:
                v->lod = (u32)((v->lod + 1u) & 15u);
                if (on_lod != 0) {
                    step_i += on_lod(lod_idx, fdist, gain_d, q_acc, m_xor,
                                     (s16)v->pan, (s8)(v->bias & 0x7f));
                }
                *hw_trace = m_xor ^ (u32)step_i;
                d_total += gain_d + (f64)step_i;
                break;
            case 3:
                if (q_acc < 0LL) {
                    q_acc = -q_acc;
                }
                d_total += (f64)(s32)(q_acc & 0x7fffLL);
                break;
            case 4:
                v->lod = (u32)((v->lod + 2u) & 15u);
                if (on_lod != 0) {
                    step_i += on_lod(lod_idx, fdist, gain_d, q_acc, m_xor,
                                     (s16)v->pan, (s8)(v->bias & 0x7f));
                }
                *hw_trace = m_xor ^ (u32)step_i;
                d_total += gain_d + (f64)step_i;
                break;
            default:
                *hw_trace = m_or ^ (u32)s_bf3s39_frame_seq;
                d_total += dist * 0.25;
                break;
        }
        v->energy = gain_d * 0.5 + (f64)fdist;
        mix_mask = (m_xor + m_or) ^ (u32)nor_tag;
    }
    return d_total + (f64)(s32)(q_acc ^ (q_acc >> 32)) + (f64)(s32)(mix_mask & 0xfffu);
}
)",
      },
  };
  return *k_cases;
}

const std::vector<RoundTripTestCase>& GetSharedRoundTripTestCases() {
  static const auto* const k_expanded_cases = []() {
    const auto& base_cases = GetBaseRoundTripTestCases();
    const auto& profiles = GetRoundTripCompilerFlagProfiles();
    auto* expanded = new std::vector<RoundTripTestCase>();
    expanded->reserve(base_cases.size() * profiles.size());
    for (const auto& base_case : base_cases) {
      for (const auto& profile : profiles) {
        RoundTripTestCase tc = base_case;
        tc.test_name = base_case.test_name + "_" + profile.suffix;
        tc.options.c_flags = profile.c_flags;
        expanded->push_back(std::move(tc));
      }
    }
    return expanded;
  }();
  return *k_expanded_cases;
}

}  // namespace rom_nom_nom
