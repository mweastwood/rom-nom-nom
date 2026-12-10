#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "core/compiler_flags.h"
#include "core/round_trip_test_cases.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/right_inverse_verifier.h"
#include "gcc_harness/shared_corpus_trace_loader.h"
#include "gcc_harness/subfunction_inverse_provider.h"
#include "gtest/gtest.h"
#include "lifter/fuzz_test_utils.h"
#include "lifter/invert_schedule_block.h"
#include "lifter/pass03_sched2_post_reload.h"
#include "lifter/sched_model.h"

extern "C" {
extern int rtx_equal_function_value_matters;
}  // extern "C"

namespace rom_nom_nom::lifter {
namespace {

using ::rom_nom_nom::gcc_harness::FunctionCompilationTrace;
using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;
using ::rom_nom_nom::gcc_harness::RightInverseResult;
using ::rom_nom_nom::gcc_harness::RightInverseVerifier;
using ::rom_nom_nom::gcc_harness::SubfunctionBoundarySnapshot;
using ::rom_nom_nom::gcc_harness::SubfunctionId;
using ::rom_nom_nom::gcc_harness::SubfunctionInverseProvider;

constexpr int kNumFuzzSeeds = 800;
constexpr int kNumMicroSeeds = 200;
constexpr int kNumMicroKernels = 20;
constexpr int kNumStratifiedCorpusSeeds = 150;
constexpr uint64_t kStage3Salt = 0x57A6E3F400ULL;

constexpr int kMipsSpReg = 29;
constexpr int kMipsFpReg = 30;
constexpr int kMipsRaReg = 31;
constexpr int kMipsHiReg = 64;
constexpr int kMipsLoReg = 65;
constexpr int kMipsAccumReg = 66;
constexpr int kShrinkTriggerConst = 42424;

class FuzzStage3InverseProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertScheduleBlock(
      const RtlControlFlowGraph& scheduled_cfg_x) const override {
    return lifter::InvertScheduleBlock(scheduled_cfg_x);
  }

  RtlControlFlowGraph InvertScheduleBlock(const RtlControlFlowGraph& scheduled_cfg_x,
                                          const CompilationProfile& profile) const override {
    return lifter::InvertScheduleBlock(scheduled_cfg_x, profile);
  }
};

enum class MutationFamily : int {
  kM31PrologueBodyInterleaving = 0,
  kM32FrameAndSavedRegPerturb = 1,
  kM33ReloadAndCallerSaveInterposition = 2,
  kM34PostReloadTopoPerm = 3,
  kM35HardRegRenameAndUnitMix = 4,
  kM36CpuAndOptProfileSweep = 5,
};

constexpr int kNumMutationFamilies = 6;

std::string_view MutationFamilyName(MutationFamily fam) {
  switch (fam) {
    case MutationFamily::kM31PrologueBodyInterleaving:
      return "M3_1_PrologueBodyInterleaving";
    case MutationFamily::kM32FrameAndSavedRegPerturb:
      return "M3_2_FrameAndSavedRegPerturb";
    case MutationFamily::kM33ReloadAndCallerSaveInterposition:
      return "M3_3_ReloadAndCallerSaveInterposition";
    case MutationFamily::kM34PostReloadTopoPerm:
      return "M3_4_PostReloadTopoPerm";
    case MutationFamily::kM35HardRegRenameAndUnitMix:
      return "M3_5_HardRegRenameAndUnitMix";
    case MutationFamily::kM36CpuAndOptProfileSweep:
      return "M3_6_CpuAndOptProfileSweep";
  }
  return "Unknown";
}

ParsedCompilerFlags ParseEffectiveFlags(const CompilationProfile& profile) {
  std::vector<std::string> tokens;
  tokens.reserve(profile.c_flags.size() + 1);
  tokens.push_back(absl::StrCat("-O", profile.optimize_level));
  tokens.insert(tokens.end(), profile.c_flags.begin(), profile.c_flags.end());
  return ParsedCompilerFlags::Parse(tokens);
}

std::vector<std::string> AppendNoSched2Flag(const std::vector<std::string>& base_flags) {
  std::vector<std::string> out = base_flags;
  out.push_back("-fno-schedule-insns2");
  return out;
}

void InsertSortedUnique(std::vector<int>* vec, int val) {
  auto it = std::lower_bound(vec->begin(), vec->end(), val);
  if (it == vec->end() || *it != val) {
    vec->insert(it, val);
  }
}

int Align8(int v) {
  return (v + 7) & ~7;
}

// =============================================================================
// 1. Seed Pool: 20 Clean-Room ANSI C89 Micro-Kernels + 150 Stratified Corpus
// =============================================================================

const std::vector<RoundTripTestCase>& GetSyntheticMicroKernels() {
  static const auto* const k_kernels = new std::vector<RoundTripTestCase>{
      // 01: Leaf function with callee-saved GPRs + independent entry loads/ALU
      //     forcing `sched2` prologue/body interleaving.
      {
          .test_name = "Mk01PrologueBodyInterleaveLeaf",
          .function_name = "Mk01PrologueBodyInterleaveLeaf",
          .original_c = R"(
s32 Mk01PrologueBodyInterleaveLeaf(const s32* p, s32 a, s32 b, s32 n) {
    s32 s0 = p[0] + a, s1 = p[1] + b, s2 = p[2] ^ a, s3 = p[3] - b;
    s32 s4 = p[4] + 7, s5 = p[5] - 3, s6 = p[6] ^ 11, s7 = p[7] + 19;
    s32 i;
    for (i = 0; i < n; ++i) {
        s32 x = p[i];
        s0 += x; s1 ^= s0; s2 += s1; s3 -= s2;
        s4 ^= s3; s5 += s4; s6 -= s5; s7 ^= s6;
    }
    return s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7;
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      },
      // 02: Non-leaf function with `$ra` + `$s*` + `$f20..$f24` saves and
      //     independent entry loads interleaved before the first call.
      {
          .test_name = "Mk02PrologueBodyInterleaveNonLeaf",
          .function_name = "Mk02PrologueBodyInterleaveNonLeaf",
          .original_c = R"(
extern s32 ExtCall02(s32 x, f32 f);
f32 Mk02PrologueBodyInterleaveNonLeaf(const s32* p, const f32* fp, s32 a, s32 b) {
    s32 v0 = p[0] + a;
    s32 v1 = p[1] - b;
    s32 v2 = p[2] ^ (a + b);
    f32 f0 = fp[0] * 1.5f;
    f32 f1 = fp[1] + 2.25f;
    s32 r = ExtCall02(v0 + v1, f0);
    return f0 + f1 + (f32)(r + v0 + v1 + v2);
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 03: Heavy callee-saved GPR (`$s0..$s7`) + FPR (`$f20..$f30`) frame.
      {
          .test_name = "Mk03CalleeSavedGprFprHeavyFrame",
          .function_name = "Mk03CalleeSavedGprFprHeavyFrame",
          .original_c = R"(
extern f64 ExtMix03(s32 x, f64 d);
f64 Mk03CalleeSavedGprFprHeavyFrame(const s32* p, const f64* ds, s32 n) {
    s32 g0 = p[0], g1 = p[1], g2 = p[2], g3 = p[3];
    s32 g4 = p[4], g5 = p[5], g6 = p[6], g7 = p[7];
    f64 d0 = ds[0], d1 = ds[1], d2 = ds[2], d3 = ds[3], d4 = ds[4], d5 = ds[5];
    s32 i;
    for (i = 0; i < n; ++i) {
        f64 r = ExtMix03(g0 + g1 + i, d0 + d1);
        g2 += (s32)r; g3 ^= g4; g5 += g6; g7 -= g2;
        d2 += r; d3 -= d4; d5 += d2;
    }
    return d0 + d1 + d2 + d3 + d4 + d5 + (f64)(g0 + g1 + g2 + g3 + g4 + g5 + g6 + g7);
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      },
      // 04: `> 32KB` non-leaf stack frame (`$12`/`$13` large-frame prologue).
      {
          .test_name = "Mk04LargeFrameOver32KbNonLeaf",
          .function_name = "Mk04LargeFrameOver32KbNonLeaf",
          .original_c = R"(
extern s32 ExtTouch04(s32* buf, s32 n);
s32 Mk04LargeFrameOver32KbNonLeaf(s32 a, s32 b, s32 c, s32 d, s32 e, s32 f) {
    s32 big_buf[8400];
    big_buf[0] = a + e;
    big_buf[4096] = b + f;
    big_buf[8399] = c ^ d;
    return ExtTouch04(big_buf, 8400) + big_buf[0] + big_buf[8399] + e + f;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 05: `> 32KB` leaf frame with callee-saved GPRs and high-latency loads.
      {
          .test_name = "Mk05LargeFrameLeafWithSavedGprs",
          .function_name = "Mk05LargeFrameLeafWithSavedGprs",
          .original_c = R"(
s32 Mk05LargeFrameLeafWithSavedGprs(const s32* p, s32 idx, s32 k) {
    s32 big_buf[8300];
    s32 s0 = p[0] + k, s1 = p[1] - k, s2 = p[2] ^ k, s3 = p[3] + 5;
    big_buf[idx & 4095] = s0 + s1;
    big_buf[(idx + 4096) & 8191] = s2 ^ s3;
    return big_buf[idx & 4095] + big_buf[(idx + 4096) & 8191] + s0 + s1 + s2 + s3;
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      },
      // 06: Dynamic `__builtin_alloca` forcing `frame_pointer_needed = true`.
      {
          .test_name = "Mk06AllocaDynamicFramePointer",
          .function_name = "Mk06AllocaDynamicFramePointer",
          .original_c = R"(
extern s32 ExtUseBuf06(s32* buf, s32 count);
s32 Mk06AllocaDynamicFramePointer(s32 n, s32 seed) {
    s32* dyn = (s32*)__builtin_alloca((u32)(n * 4 + 16));
    s32 i;
    for (i = 0; i < n; ++i) {
        dyn[i] = seed + i * 3;
    }
    return ExtUseBuf06(dyn, n) + dyn[0];
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 07: Explicit `-fno-omit-frame-pointer` with local buffer, spills, calls.
      {
          .test_name = "Mk07ExplicitFramePointerOmitOff",
          .function_name = "Mk07ExplicitFramePointerOmitOff",
          .original_c = R"(
extern s32 ExtFp07(s32* p, s32 x);
s32 Mk07ExplicitFramePointerOmitOff(s32 a, s32 b, s32 c, s32 d, s32 e) {
    s32 local[16];
    s32 s0 = a + 1, s1 = b + 2, s2 = c + 3, s3 = d + 4;
    s32 r;
    local[0] = s0; local[1] = s1; local[2] = e;
    r = ExtFp07(local, s2 + s3);
    return r + local[0] + local[1] + s0 + s1 + s2 + s3 + e;
}
)",
          .options = {.c_flags = {"-O2", "-fno-omit-frame-pointer"}},
      },
      // 08: Caller-save + spill reloads around multiple calls (`-fcaller-saves`).
      {
          .test_name = "Mk08CallerSaveAndSpillReloadCalls",
          .function_name = "Mk08CallerSaveAndSpillReloadCalls",
          .original_c = R"(
extern s32 ExtCall08(s32 x, f32 f, f64 d);
f64 Mk08CallerSaveAndSpillReloadCalls(const s32* p, f32 fa, f64 da, s32 n) {
    s32 a0 = p[0], a1 = p[1], a2 = p[2], a3 = p[3];
    s32 a4 = p[4], a5 = p[5], a6 = p[6], a7 = p[7];
    s32 a8 = p[8], a9 = p[9];
    f32 fb = fa + 1.5f;
    f64 db = da * 2.5;
    s32 i;
    for (i = 0; i < n; ++i) {
        s32 r1 = ExtCall08(a0 + a1 + i, fa, da);
        s32 r2 = ExtCall08(r1 ^ a2, fb, db);
        a3 += r1; a4 ^= r2; a5 += a6; a7 -= a8; a9 ^= a3;
    }
    return db + (f64)fb + (f64)(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9);
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-fcaller-saves"}},
      },
      // 09: Heavy spill reloads around calls with `-fno-caller-saves`.
      {
          .test_name = "Mk09NoCallerSavesSpillReloadCalls",
          .function_name = "Mk09NoCallerSavesSpillReloadCalls",
          .original_c = R"(
extern s32 ExtCall09(s32 x);
s32 Mk09NoCallerSavesSpillReloadCalls(const s32* p, s32 n) {
    s32 s0 = p[0], s1 = p[1], s2 = p[2], s3 = p[3];
    s32 s4 = p[4], s5 = p[5], s6 = p[6], s7 = p[7];
    s32 s8 = p[8], s9 = p[9], s10 = p[10], s11 = p[11];
    s32 i;
    for (i = 0; i < n; ++i) {
        s32 r = ExtCall09(s0 + i);
        s1 += r; s2 ^= r; s3 += s4; s5 -= s6; s7 ^= s8; s9 += s10; s11 -= s1;
    }
    return s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8 + s9 + s10 + s11;
}
)",
          .options = {.c_flags = {"-O2", "-fno-caller-saves"}},
      },
      // 10: Long-latency integer `imul` + `idiv`/`mod` (`HI`/`LO`) pipeline mix.
      {
          .test_name = "Mk10ImulIdivLongLatencyMix",
          .function_name = "Mk10ImulIdivLongLatencyMix",
          .original_c = R"(
s32 Mk10ImulIdivLongLatencyMix(const s32* p, s32 a, s32 b, s32 c, s32 d) {
    s32 q1 = a / b;
    s32 r1 = a % b;
    s32 m1 = (p[0] + c) * (p[1] - d);
    s32 m2 = (p[2] ^ a) * (p[3] + b);
    s32 q2 = (m1 + 17) / (c | 1);
    s32 r2 = (m1 + 17) % (c | 1);
    return (q1 + r1) ^ (m1 + m2) + (q2 - r2);
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      },
      // 11: Long-latency FP `fdiv` + `fsqrt` (`sqrtf`/`sqrt`) + `fmul`/`fadd`.
      {
          .test_name = "Mk11FdivFsqrtFpPipelineMix",
          .function_name = "Mk11FdivFsqrtFpPipelineMix",
          .original_c = R"(
f64 Mk11FdivFsqrtFpPipelineMix(const f32* fs, const f64* ds, f32 a, f64 b) {
    f32 sf0 = fs[0] / (a + 1.0f);
    f32 sf1 = __builtin_fsqrt((f64)(fs[1] + 4.0f));
    f64 df0 = ds[0] / (b + 2.0);
    f64 df1 = __builtin_fsqrt(ds[1] + 9.0);
    f32 sf2 = sf0 * fs[2] + sf1;
    f64 df2 = df0 * ds[2] - df1;
    return (f64)sf2 + df2 + (f64)(fs[3] / (sf2 + 1.0f));
}
)",
          .options = {.c_flags = {"-O2", "-mips2"}},
      },
      // 12: Cross-bank `mtc1`/`mfc1` (`xfer`) + int<->float conversions + punning.
      {
          .test_name = "Mk12CrossBankMtc1Mfc1UnionPun",
          .function_name = "Mk12CrossBankMtc1Mfc1UnionPun",
          .original_c = R"(
union PunF32_12 { f32 f; u32 u; };
union PunF64_12 { f64 d; u64 u; };
u32 Mk12CrossBankMtc1Mfc1UnionPun(f32 a, f64 b, s32 k, s32 cond) {
    union PunF32_12 pf;
    union PunF64_12 pd;
    u32 hi;
    u32 lo;
    pf.f = a + (f32)k;
    pd.d = b * 0.5 + (f64)a;
    hi = (u32)(pd.u >> 32);
    lo = (u32)(pd.u & 0xffffffffU);
    if (cond > 0) {
        return (pf.u ^ hi) + (u32)(s32)(b + (f64)a);
    }
    return (pf.u + lo) ^ (u32)(s32)(a * 3.0f);
}
)",
          .options = {.c_flags = {"-O2", "-mips2"}},
      },
      // 13: Multi-word `DI` (64-bit int) and `DF` (64-bit float) arithmetic + loads.
      {
          .test_name = "Mk13MultiWordDiDfArithmetic",
          .function_name = "Mk13MultiWordDiDfArithmetic",
          .original_c = R"(
s64 Mk13MultiWordDiDfArithmetic(const s64* a, const f64* d, s32 n) {
    s64 x0 = a[0], x1 = a[1], x2 = a[2];
    f64 f0 = d[0], f1 = d[1];
    s32 i;
    for (i = 0; i < n; ++i) {
        s64 cur = a[i];
        x0 += cur;
        x1 -= x0;
        x2 ^= ((s64)(s32)cur * (s64)(s32)x1);
        f0 = f0 * 1.25 + d[i];
        f1 = f1 - f0 * 0.5;
    }
    return x0 + x1 + x2 + (s64)(s32)(f0 + f1);
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      },
      // 14: Variadic function triggering MIPS prologue arg-home stores (`$a1..$a3`).
      {
          .test_name = "Mk14VariadicHomeArgStores",
          .function_name = "Mk14VariadicHomeArgStores",
          .original_c = R"(
s32 Mk14VariadicHomeArgStores(s32 count, ...) {
    char* ap = (char*)__builtin_next_arg(count);
    s32 total = 0;
    s32 i;
    for (i = 0; i < count; ++i) {
        s32 v;
        ap = (char*)(((s32)ap + 3) & -4);
        v = *(s32*)(void*)ap;
        ap += 4;
        total += v;
    }
    return total;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 15: Small (`< 4`-byte) by-value struct arguments triggering prologue shifts.
      {
          .test_name = "Mk15SmallStructByValueShifts",
          .function_name = "Mk15SmallStructByValueShifts",
          .original_c = R"(
struct Small2_15 { u8 a; u8 b; };
struct Small3_15 { u8 x; u8 y; u8 z; };
extern s32 ExtStruct15(s32 v);
s32 Mk15SmallStructByValueShifts(struct Small2_15 p, struct Small3_15 q, s32 k) {
    s32 s = (s32)p.a * 3 + (s32)p.b + (s32)q.x + (s32)q.y * 5 + (s32)q.z;
    return ExtStruct15(s + k) + (s32)p.b - (s32)q.z;
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      },
      // 16: Leaf multi-branch function with early return and shared exit.
      {
          .test_name = "Mk16LeafEarlyReturnAndSharedExit",
          .function_name = "Mk16LeafEarlyReturnAndSharedExit",
          .original_c = R"(
s32 Mk16LeafEarlyReturnAndSharedExit(const s32* p, s32 a, s32 b, s32 c) {
    s32 x = p[0] + a;
    if (a < 0) {
        return x ^ b;
    }
    if (b == 0) {
        return p[1] + c;
    }
    if (c > 10) {
        x += p[2] * 3;
    } else {
        x -= p[3] ^ b;
    }
    return x + a + b + c;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 17: Non-leaf switch table with mixed call and leaf arms.
      {
          .test_name = "Mk17NonLeafSwitchMultiReturn",
          .function_name = "Mk17NonLeafSwitchMultiReturn",
          .original_c = R"(
extern f64 ExtSw17(s32 op, f64 v);
f64 Mk17NonLeafSwitchMultiReturn(s32 op, f64 a, f64 b, s32 k) {
    f64 r = a * b;
    switch (op) {
        case 0: r += ExtSw17(k, a); break;
        case 1: r -= ExtSw17(k + 1, b); break;
        case 2: r *= a + 1.0; break;
        case 3: r /= (b + 2.0); break;
        case 4: r += (f64)(k ^ 0x55); break;
        default: r -= a - b; break;
    }
    return r + a + b;
}
)",
          .options = {.c_flags = {"-O2", "-mips2"}},
      },
      // 18: `-O0` prologue-only (`frame_pointer_needed = true`, `!RunsSched2()`).
      {
          .test_name = "Mk18O0PrologueOnlyNoSched2",
          .function_name = "Mk18O0PrologueOnlyNoSched2",
          .original_c = R"(
extern s32 ExtO018(s32 x);
s32 Mk18O0PrologueOnlyNoSched2(s32 a, s32 b, f32 x) {
    s32 t = a + b;
    f32 y = x * 2.0f + 1.0f;
    if (t > 0) {
        t += ExtO018(t);
    }
    return t + (s32)y;
}
)",
          .options = {.c_flags = {"-O0"}},
      },
      // 19: `-O1 -mips1 -mcpu=r3000` prologue-only with `mul`/`div` + `f64` + call.
      {
          .test_name = "Mk19O1Mips1R3000PrologueOnly",
          .function_name = "Mk19O1Mips1R3000PrologueOnly",
          .original_c = R"(
extern f64 ExtO119(f64 v, s32 k);
f64 Mk19O1Mips1R3000PrologueOnly(const s32* p, f64 x, f64 y, s32 n) {
    s32 prod = p[0] * (n + 3);
    s32 quot = prod / ((p[1] | 1));
    f64 d = x + y;
    s32 i;
    for (i = 0; i < n; ++i) {
        d += ExtO119(d * 0.5, p[i] + i);
    }
    return d + (f64)(prod + quot);
}
)",
          .options = {.c_flags = {"-O1", "-mips1", "-mcpu=r3000"}},
      },
      // 20: `-O3 -mips2` multi-block with entry-arg copies, calls, and `s64`/`f32`.
      {
          .test_name = "Mk20O3Mips2EntryArgsAndCalls",
          .function_name = "Mk20O3Mips2EntryArgsAndCalls",
          .original_c = R"(
extern s32 ExtO320(s32 a, s32 b, s32 c, s32 d, s32 e, s32 f);
s32 Mk20O3Mips2EntryArgsAndCalls(const s32* p, s32 a, s32 b, s32 n) {
    s32 s0 = a + p[0], s1 = b + p[1], s2 = p[2] ^ a, s3 = p[3] - b;
    s32 acc = 0;
    s32 i;
    for (i = 0; i < n; ++i) {
        acc += ExtO320(s0 + i, s1, s2, s3, a ^ i, b + acc);
        s0 += 1;
        s3 ^= acc;
    }
    return acc + s0 + s1 + s2 + s3;
}
)",
          .options = {.c_flags = {"-O3", "-mips2"}},
      },
  };
  return *k_kernels;
}

const std::vector<size_t>& GetCachedStratifiedCorpusIndices() {
  static const auto* const k_indices =
      new std::vector<size_t>(GetStratifiedCorpusCaseIndices(kNumStratifiedCorpusSeeds));
  return *k_indices;
}

struct CachedStage3Seed {
  std::string name;
  CompilationProfile base_profile;
  RtlControlFlowGraph greg_pre;
  bool valid = false;
};

int OptLevelFromFlags(const std::vector<std::string>& c_flags) {
  for (const std::string& f : c_flags) {
    if (f == "-O0") return 0;
    if (f == "-O1" || f == "-O") return 1;
    if (f == "-O2") return 2;
    if (f == "-O3") return 3;
  }
  return 2;
}

const CachedStage3Seed& GetCachedStage3Seed(int pool_idx, GccContext* trace_ctx,
                                            FunctionHooks* trace_hooks) {
  static auto* const k_cache = new absl::btree_map<int, CachedStage3Seed>();
  if (auto it = k_cache->find(pool_idx); it != k_cache->end()) {
    return it->second;
  }

  FunctionCompilationTrace live_trace;
  const FunctionCompilationTrace* trace_ptr = nullptr;
  std::string seed_name;
  if (pool_idx < kNumMicroKernels) {
    const RoundTripTestCase& tc = GetSyntheticMicroKernels()[static_cast<size_t>(pool_idx)];
    seed_name = tc.test_name;
    trace_ctx->BeginFunction("fuzz_stage3_seed");
    trace_hooks->ApplyCompilationProfile(
        {OptLevelFromFlags(tc.options.c_flags), tc.options.c_flags, {}});
    live_trace = trace_hooks->TraceForwardCompilation(tc);
    trace_ptr = &live_trace;
  } else {
    const auto& corpus_indices = GetCachedStratifiedCorpusIndices();
    const size_t c_idx = corpus_indices[static_cast<size_t>(pool_idx - kNumMicroKernels)];
    seed_name = GetSharedRoundTripTestCases()[c_idx].test_name;
    const absl::StatusOr<const FunctionCompilationTrace*> cached_trace =
        gcc_harness::GetCachedSharedCorpusTraceByIndex(c_idx);
    EXPECT_TRUE(cached_trace.ok()) << seed_name << ": " << cached_trace.status();
    if (!cached_trace.ok()) {
      CachedStage3Seed invalid;
      invalid.name = std::move(seed_name);
      auto [it, _] = k_cache->emplace(pool_idx, std::move(invalid));
      return it->second;
    }
    trace_ptr = *cached_trace;
  }
  const FunctionCompilationTrace& trace = *trace_ptr;

  CachedStage3Seed snap;
  snap.name = std::move(seed_name);
  snap.base_profile = trace.stage0_input.profile;

  for (const SubfunctionBoundarySnapshot& s : trace.subfunction_snapshots) {
    if (s.subfunction_id == SubfunctionId::kScheduleBlockSched2) {
      snap.greg_pre = s.pre_state;
      break;
    }
  }
  if (snap.greg_pre.rpo_blocks.empty()) {
    if (auto it = trace.pass_snapshots.find(RtlPassKind::kGreg); it != trace.pass_snapshots.end()) {
      snap.greg_pre = it->second;
    }
  }
  snap.greg_pre.pass = RtlPassKind::kGreg;
  snap.valid = !snap.greg_pre.rpo_blocks.empty();
  auto [it, _] = k_cache->emplace(pool_idx, std::move(snap));
  return it->second;
}

// =============================================================================
// 2. Deterministic Seed Plan (`seed = 0..799`, `std::mt19937_64`)
// =============================================================================

struct SeedPlan {
  int seed = 0;
  int pool_idx = 0;  // `[0, 20)` micro-kernel, `[20, 170)` stratified corpus
  std::vector<MutationFamily> families;
};

SeedPlan BuildSeedPlan(int seed) {
  SeedPlan plan;
  plan.seed = seed;
  std::mt19937_64 rng(kStage3Salt + static_cast<uint64_t>(seed));

  if (seed < kNumMicroSeeds) {
    plan.pool_idx = seed % kNumMicroKernels;
  } else {
    plan.pool_idx = kNumMicroKernels + ((seed - kNumMicroSeeds) % kNumStratifiedCorpusSeeds);
  }

  absl::btree_set<int> selected;
  selected.insert(seed % kNumMutationFamilies);
  const int extra_count = static_cast<int>(rng() % 3);  // 0, 1, or 2 extra families.
  for (int i = 0; i < extra_count; ++i) {
    selected.insert(static_cast<int>(rng() % kNumMutationFamilies));
  }

  // Canonical composition order:
  //   M3_6 (CPU/opt profile sweep) -> M3_2 (frame & saved-reg perturb) ->
  //   M3_3 (reload & caller-save interposition) -> M3_1 (prologue/body interleaving) ->
  //   M3_5 (hard-reg alpha-rename & functional-unit mix) -> M3_4 (post-reload topo perm).
  static constexpr MutationFamily kCompositionOrder[kNumMutationFamilies] = {
      MutationFamily::kM36CpuAndOptProfileSweep,
      MutationFamily::kM32FrameAndSavedRegPerturb,
      MutationFamily::kM33ReloadAndCallerSaveInterposition,
      MutationFamily::kM31PrologueBodyInterleaving,
      MutationFamily::kM35HardRegRenameAndUnitMix,
      MutationFamily::kM34PostReloadTopoPerm,
  };
  for (MutationFamily fam : kCompositionOrder) {
    if (selected.contains(static_cast<int>(fam))) {
      plan.families.push_back(fam);
    }
  }
  return plan;
}

// =============================================================================
// 3. Stage 3 Safe AST Inspection, Frame Layout, & Liveness Helpers
// =============================================================================

bool IsBlockJumpOrTerminator(const RtlExpr& pat) {
  if (pat.op == RtlOp::kReturn || pat.op == RtlOp::kBarrier || pat.op == RtlOp::kAddrVec ||
      pat.op == RtlOp::kAddrDiffVec) {
    return true;
  }
  if (pat.op == RtlOp::kSet && !pat.children.empty() && pat.children[0].op == RtlOp::kPc) {
    return true;
  }
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : pat.children) {
      if (IsBlockJumpOrTerminator(ch)) {
        return true;
      }
    }
  }
  return false;
}

bool IsCodeLabelOrNote(const RtlExpr& pat) {
  return pat.op == RtlOp::kCodeLabel || pat.op == RtlOp::kNote || pat.op == RtlOp::kBarrier;
}

bool IsReturnValueUseInsn(const RtlExpr& pat) {
  return pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber;
}

bool InsnTouchesHardReg(const RtlExpr& expr, int target_reg) {
  bool found = false;
  expr.Visit([&](const RtlExpr& n) {
    if (!found && n.IsHardReg() && n.RegNo() == target_reg) {
      found = true;
    }
  });
  return found;
}

bool CfgReferencesHardRegInBody(const RtlControlFlowGraph& cfg, int target_reg) {
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& raw : blk.instructions) {
      auto parsed = ParsePatternAndNotes(raw);
      if (parsed.ok() && InsnTouchesHardReg(parsed->pattern, target_reg)) {
        return true;
      }
    }
  }
  return false;
}

bool CfgCallsAlloca(const RtlControlFlowGraph& cfg) {
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& raw : blk.instructions) {
      auto parsed = ParsePatternAndNotes(raw);
      if (!parsed.ok()) {
        continue;
      }
      bool modifies_sp = false;
      auto check_set = [&](const RtlExpr& s) {
        if (s.op == RtlOp::kSet && s.children.size() == 2 && s.children[0].IsHardReg() &&
            s.children[0].RegNo() == kMipsSpReg) {
          modifies_sp = true;
        }
      };
      if (parsed->pattern.op == RtlOp::kParallel) {
        for (const RtlExpr& ch : parsed->pattern.children) {
          check_set(ch);
        }
      } else {
        check_set(parsed->pattern);
      }
      if (modifies_sp) {
        return true;
      }
    }
  }
  return false;
}

// Mirrors `config/mips/mips.c:4442-4575` (`compute_frame_size`) for O32 / EABI
// stack layout so frame mutations never collide with saved regs or stack args.
int EstimateMipsTotalFrameSize(const RtlControlFlowGraph& cfg, const CompilationProfile& profile) {
  const ParsedCompilerFlags flags = ParseEffectiveFlags(profile);
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  const int var_size = Align8(cfg.sideband.frame_size_bytes);
  int args_size = Align8(cfg.sideband.outgoing_args_size);
  const bool fp_needed = cfg.sideband.frame_pointer_needed || !flags.flag_omit_frame_pointer;
  const bool calls_alloca = CfgCallsAlloca(cfg) || (fp_needed && flags.flag_omit_frame_pointer);
  if (args_size == 0 && calls_alloca) {
    args_size = 16;
  }

  absl::btree_set<int> gp_saved(cfg.sideband.saved_gpr_regnos.begin(),
                                cfg.sideband.saved_gpr_regnos.end());
  if (fp_needed) {
    gp_saved.insert(kMipsFpReg);
  }
  // Any call implies `$ra` (`31`) saved by `MUST_SAVE_REGISTER`.
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& raw : blk.instructions) {
      auto parsed = ParsePatternAndNotes(raw);
      if (parsed.ok() && IsCallPattern(parsed->pattern)) {
        gp_saved.insert(kMipsRaReg);
        break;
      }
    }
  }
  const int gp_reg_size = static_cast<int>(gp_saved.size()) * 4;
  const int gp_rounded = Align8(gp_reg_size);

  absl::btree_set<int> fp_saved;
  const int fp_inc = (mm.TargetFloat64() || flags.flag_single_float) ? 1 : 2;
  for (int fpr : cfg.sideband.saved_fpr_regnos) {
    if (fpr >= 52 && fpr <= 63) {
      fp_saved.insert(fp_inc == 2 ? (fpr & ~1) : fpr);
    }
  }
  const int fp_reg_size = static_cast<int>(fp_saved.size()) * fp_inc * 4;
  const int fp_rounded = Align8(fp_reg_size);

  return var_size + args_size + gp_rounded + fp_rounded;
}

struct StackAccessSummary {
  bool references_sp_or_fp = false;
  bool has_non_const_stack_addr = false;
  bool has_incoming_stack_arg_ref = false;
  int max_local_offset = -1;
};

StackAccessSummary AnalyzeStackAccesses(const RtlControlFlowGraph& cfg,
                                        const CompilationProfile& profile) {
  StackAccessSummary sum;
  const int total_size = EstimateMipsTotalFrameSize(cfg, profile);
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& raw : blk.instructions) {
      auto parsed = ParsePatternAndNotes(raw);
      if (!parsed.ok()) {
        continue;
      }
      parsed->pattern.Visit([&](const RtlExpr& n) {
        if (n.IsHardReg() && (n.RegNo() == kMipsSpReg || n.RegNo() == kMipsFpReg)) {
          sum.references_sp_or_fp = true;
        }
        if (n.op != RtlOp::kMem || n.children.empty()) {
          return;
        }
        const RtlExpr& addr = n.children[0];
        if (addr.IsHardReg() && (addr.RegNo() == kMipsSpReg || addr.RegNo() == kMipsFpReg)) {
          if (total_size == 0) {
            sum.has_incoming_stack_arg_ref = true;
          } else {
            sum.max_local_offset = std::max(sum.max_local_offset, 0);
          }
          return;
        }
        if (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].IsHardReg() &&
            (addr.children[0].RegNo() == kMipsSpReg || addr.children[0].RegNo() == kMipsFpReg)) {
          if (addr.children[1].IsConstInt()) {
            const int off = static_cast<int>(addr.children[1].int_val);
            if (off >= total_size) {
              sum.has_incoming_stack_arg_ref = true;
            } else {
              sum.max_local_offset = std::max(sum.max_local_offset, off);
            }
          } else {
            sum.has_non_const_stack_addr = true;
          }
        }
      });
    }
  }
  return sum;
}

// Finds first safe body insertion index in `blk` (strictly after labels/notes
// and not inside a `REG_LIBCALL`..`REG_RETVAL` span).
size_t FindHeadInsertionIndex(const RtlBasicBlock& blk) {
  size_t pos = 0;
  while (pos < blk.instructions.size()) {
    auto parsed = ParsePatternAndNotes(blk.instructions[pos]);
    if (!parsed.ok() || IsCodeLabelOrNote(parsed->pattern)) {
      ++pos;
      continue;
    }
    break;
  }
  return pos;
}

// Finds a safe tail insertion index in `blk` (strictly before trailing
// terminators / return-value `(use ...)` / `REG_LIBCALL` spans / trailing notes
// so real instructions are never split across `NOTE_INSN_LOOP_BEG`/`END`, which
// triggers GCC 2.7.2's `sched.c:3118-3137` `reemit_notes` linked-list cycle bug
// when a post-note insn is scheduled ahead of a pre-note insn).
std::optional<size_t> FindSafeTailInsertionIndex(const RtlBasicBlock& blk) {
  const size_t head = FindHeadInsertionIndex(blk);
  size_t tail_end = blk.instructions.size();
  while (tail_end > head) {
    auto parsed = ParsePatternAndNotes(blk.instructions[tail_end - 1]);
    if (!parsed.ok() || IsCodeLabelOrNote(parsed->pattern)) {
      --tail_end;
      continue;
    }
    break;
  }
  int libcall_depth = 0;
  std::optional<size_t> best;
  for (size_t i = head; i < tail_end; ++i) {
    auto parsed = ParsePatternAndNotes(blk.instructions[i]);
    if (!parsed.ok()) {
      continue;
    }
    auto is_loop_boundary_note = [](const RtlExpr& pat) {
      if (pat.op != RtlOp::kNote) return false;
      for (const auto& item : pat.generic_items) {
        if (item.text == "NOTE_INSN_LOOP_BEG" || item.text == "NOTE_INSN_LOOP_END") return true;
      }
      return pat.str_val == "NOTE_INSN_LOOP_BEG" || pat.str_val == "NOTE_INSN_LOOP_END";
    };
    if (libcall_depth == 0 &&
        (IsBlockJumpOrTerminator(parsed->pattern) || IsReturnValueUseInsn(parsed->pattern) ||
         (i > head && is_loop_boundary_note(parsed->pattern)))) {
      return i;
    }
    if (libcall_depth == 0) {
      best = i;
    }
    for (const RtlRegNote& note : parsed->reg_notes) {
      if (note.kind == RtlMachineMode::kRegLibcall) ++libcall_depth;
      if (note.kind == RtlMachineMode::kRegRetval) --libcall_depth;
    }
    if (libcall_depth == 0) {
      best = i + 1;
    }
  }
  if (libcall_depth == 0) {
    return best.value_or(head);
  }
  return std::nullopt;
}

// Finds a safe insertion point not inside any `REG_LIBCALL`/`REG_RETVAL` span.
std::optional<std::pair<size_t, size_t>> FindSafeBodySite(const RtlControlFlowGraph& cfg,
                                                          std::mt19937_64* rng) {
  std::vector<std::pair<size_t, size_t>> sites;
  for (size_t b = 0; b < cfg.rpo_blocks.size(); ++b) {
    if (auto pos = FindSafeTailInsertionIndex(cfg.rpo_blocks[b]); pos.has_value()) {
      sites.emplace_back(b, *pos);
    }
  }
  if (sites.empty()) {
    return std::nullopt;
  }
  return sites[static_cast<size_t>((*rng)() % sites.size())];
}

// Collects all block indices reachable from block 0.
absl::btree_set<uint32_t> CollectReachableBlocks(const RtlControlFlowGraph& cfg) {
  absl::btree_set<uint32_t> reachable;
  if (cfg.rpo_blocks.empty()) {
    return reachable;
  }
  absl::btree_map<uint32_t, size_t> id_to_idx;
  for (size_t i = 0; i < cfg.rpo_blocks.size(); ++i) {
    id_to_idx[cfg.rpo_blocks[i].id] = i;
  }
  std::vector<uint32_t> stack = {cfg.rpo_blocks[0].id};
  reachable.insert(cfg.rpo_blocks[0].id);
  while (!stack.empty()) {
    const uint32_t cur = stack.back();
    stack.pop_back();
    auto it = id_to_idx.find(cur);
    if (it == id_to_idx.end()) {
      continue;
    }
    for (uint32_t succ : cfg.rpo_blocks[it->second].successors) {
      if (reachable.insert(succ).second) {
        stack.push_back(succ);
      }
    }
  }
  return reachable;
}

bool HasBalancedLibcallNotes(const RtlControlFlowGraph& cfg) {
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    int depth = 0;
    for (const std::string& raw : blk.instructions) {
      auto parsed = ParsePatternAndNotes(raw);
      if (!parsed.ok()) {
        continue;
      }
      for (const RtlRegNote& note : parsed->reg_notes) {
        if (note.kind == RtlMachineMode::kRegLibcall) ++depth;
        if (note.kind == RtlMachineMode::kRegRetval) --depth;
        if (depth < 0) {
          return false;
        }
      }
    }
    if (depth != 0) {
      return false;
    }
  }
  return true;
}

void RefreshStage3Liveness(RtlControlFlowGraph* cfg, const CompilationProfile& profile) {
  RefreshLivenessPreservingMemDeadNotes(cfg, profile, /*reload_completed=*/true,
                                        /*update_reg_notes=*/true);
  cfg->pass = RtlPassKind::kGreg;
}

bool IsCfgRecognizableUnderProfile(const RtlControlFlowGraph& cfg,
                                   const CompilationProfile& profile, GccContext* ctx,
                                   FunctionHooks* hooks) {
  ctx->BeginFunction("fuzz_stage3_cand_recog");
  hooks->ApplyCompilationProfile(profile);
  rtx_equal_function_value_matters = 0;
  ctx->MaterializeFromCfg(cfg);
  return hooks->ValidateMaterializedInsnsRecognizable();
}

// =============================================================================
// 4. All 6 Stage 3 Mutation Families (`M3_1..M3_6`)
// =============================================================================

// `M3_6_CpuAndOptProfileSweep`: sweeps `-O0`/`-O1` (prologue-only), `-O2`/`-O3`,
// `-mips1 -mcpu=r3000`, `-mips2 -mcpu=r4000`/`r4600`/`r4650`/`r6000`, validating
// each candidate profile with `recog` so CPU/opt-specific instructions remain legal.
bool MutateM36CpuAndOptProfileSweep(RtlControlFlowGraph* cfg, CompilationProfile* profile,
                                    std::mt19937_64* rng, GccContext* recog_ctx,
                                    FunctionHooks* recog_hooks) {
  static const auto* const k_candidates = new std::vector<CompilationProfile>{
      {.optimize_level = 0, .c_flags = {"-O0"}},
      {.optimize_level = 1, .c_flags = {"-O1"}},
      {.optimize_level = 2, .c_flags = {"-O2"}},
      {.optimize_level = 3, .c_flags = {"-O3"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mcpu=r3000"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4600"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4650"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r6000"}},
      // Fallbacks for `-O0` seeds with `!optimize`-only insns (`divsi3`/`modsi3`).
      {.optimize_level = 0, .c_flags = {"-O0", "-mips1", "-mcpu=r3000"}},
      {.optimize_level = 0, .c_flags = {"-O0", "-mips2", "-mcpu=r4000"}},
  };

  std::vector<size_t> order;
  order.reserve(k_candidates->size());
  for (size_t i = 0; i < k_candidates->size(); ++i) {
    order.push_back(i);
  }
  // Shuffle primary 9 candidates first; keep `-O0` CPU fallbacks after them.
  std::shuffle(order.begin(), order.begin() + 9, *rng);
  std::shuffle(order.begin() + 9, order.end(), *rng);

  const bool fp_used_in_body = CfgReferencesHardRegInBody(*cfg, kMipsFpReg);
  const bool calls_alloca = CfgCallsAlloca(*cfg);
  const bool had_fp = cfg->sideband.frame_pointer_needed;

  for (size_t idx : order) {
    CompilationProfile cand_prof = (*k_candidates)[idx];
    cand_prof.gp_symbol_sizes = profile->gp_symbol_sizes;
    if (cand_prof == *profile) {
      continue;
    }

    const ParsedCompilerFlags cand_flags = ParseEffectiveFlags(cand_prof);
    // Preserve `-fno-omit-frame-pointer` if the seed used `$fp` without alloca
    // and we sweep to an `-O >= 1` profile, so `MaterializeFromCfg` does not
    // misclassify a non-alloca frame pointer as `calls_alloca`.
    if (had_fp && !calls_alloca && cand_flags.flag_omit_frame_pointer) {
      cand_prof.c_flags.push_back("-fno-omit-frame-pointer");
    }

    RtlControlFlowGraph cand_cfg = *cfg;
    if (!cand_flags.flag_omit_frame_pointer) {
      // `-O0` forces `frame_pointer_needed = true`; skip if `$fp` is already
      // occupied as a scratch register.
      if (!had_fp && fp_used_in_body) {
        continue;
      }
      cand_cfg.sideband.frame_pointer_needed = true;
      InsertSortedUnique(&cand_cfg.sideband.saved_gpr_regnos, kMipsFpReg);
    }

    if (!IsCfgRecognizableUnderProfile(cand_cfg, cand_prof, recog_ctx, recog_hooks)) {
      continue;
    }

    *cfg = std::move(cand_cfg);
    *profile = std::move(cand_prof);
    RefreshStage3Liveness(cfg, *profile);
    return true;
  }
  return false;
}

// `M3_2_FrameAndSavedRegPerturb`: sweeps `frame_size_bytes` across
// `{0, 16, 256, 32760, 32768, 40960}` on safe frames, adds a free callee-saved
// GPR or even FPR with a live define-use, and optionally toggles
// `frame_pointer_needed`.
bool MutateM32FrameAndSavedRegPerturb(RtlControlFlowGraph* cfg, CompilationProfile* profile,
                                      std::mt19937_64* rng) {
  bool mutated = false;
  const ParsedCompilerFlags flags = ParseEffectiveFlags(*profile);
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(*profile);
  const StackAccessSummary stack = AnalyzeStackAccesses(*cfg, *profile);
  const bool calls_alloca = CfgCallsAlloca(*cfg);

  // (a) Sweep `frame_size_bytes` across `{0, 16, 256, 32760, 32768, 40960}`.
  const bool temp12_or_13_live_in = [&]() {
    auto it = cfg->sideband.basic_block_live_at_start.find(0);
    if (it == cfg->sideband.basic_block_live_at_start.end()) {
      return false;
    }
    return std::find(it->second.begin(), it->second.end(), 12) != it->second.end() ||
           std::find(it->second.begin(), it->second.end(), 13) != it->second.end();
  }();

  static constexpr int kFrameSizeTargets[] = {0, 16, 256, 32760, 32768, 40960};
  std::vector<int> legal_sizes;
  for (int sz : kFrameSizeTargets) {
    if (sz == cfg->sideband.frame_size_bytes) {
      continue;
    }
    if (sz >= 32760 && temp12_or_13_live_in) {
      continue;
    }
    if (!stack.references_sp_or_fp && !calls_alloca && !cfg->sideband.is_variadic &&
        cfg->sideband.prologue_args.empty()) {
      legal_sizes.push_back(sz);
    } else if (!stack.has_incoming_stack_arg_ref && !stack.has_non_const_stack_addr &&
               !calls_alloca && !cfg->sideband.is_variadic && sz > cfg->sideband.frame_size_bytes) {
      legal_sizes.push_back(sz);
    }
  }
  if (!legal_sizes.empty()) {
    const int chosen_sz = legal_sizes[static_cast<size_t>((*rng)() % legal_sizes.size())];
    cfg->sideband.frame_size_bytes = chosen_sz;
    mutated = true;
  }

  // (b) Add a free callee-saved GPR (`$s0..$s7`) or even FPR (`$f20..$f30`)
  //     with a live define-use pair.
  const absl::btree_set<int> used = CollectAllUsedHardRegsInCfg(*cfg, *profile);
  const std::vector<int> free_callee_gprs = PickFreeCalleeSavedGprs(used, 1);
  const std::vector<int> free_callee_fprs = PickFreeCalleeSavedFprs(used, 1);
  const std::vector<int> free_caller_gprs = PickFreeCallerSavedGprs(used, 1);
  const auto site = FindSafeBodySite(*cfg, rng);
  if (site.has_value() && (!free_callee_gprs.empty() || !free_callee_fprs.empty())) {
    const bool prefer_fpr =
        !free_callee_fprs.empty() && (free_callee_gprs.empty() || ((*rng)() % 2 == 1));
    std::vector<RtlInsn> insns;
    if (prefer_fpr) {
      const int f = free_callee_fprs[0];
      const std::string f_atom = FormatRegAtom(RtlMachineMode::kSf, f);
      insns.push_back(MakeRtlInsn(absl::StrCat("(set ", f_atom, " (const_double:SF (cc0) 0 0))")));
      insns.push_back(
          MakeRtlInsn(absl::StrCat("(set ", f_atom, " (plus:SF ", f_atom, " ", f_atom, "))")));
      InsertSortedUnique(&cfg->sideband.saved_fpr_regnos, f);
      if (!mm.TargetFloat64() && !flags.flag_single_float) {
        InsertSortedUnique(&cfg->sideband.saved_fpr_regnos, f + 1);
      }
    } else {
      const int s = free_callee_gprs[0];
      const std::string s_atom = FormatRegAtom(RtlMachineMode::kSi, s);
      const int k1 = 11 + static_cast<int>((*rng)() % 50);
      const int k2 = 3 + static_cast<int>((*rng)() % 19);
      insns.push_back(MakeRtlInsn(absl::StrCat("(set ", s_atom, " (const_int ", k1, "))")));
      if (!free_caller_gprs.empty()) {
        const std::string t_atom = FormatRegAtom(RtlMachineMode::kSi, free_caller_gprs[0]);
        insns.push_back(MakeRtlInsn(
            absl::StrCat("(set ", t_atom, " (plus:SI ", s_atom, " (const_int ", k2, ")))")));
      } else {
        insns.push_back(MakeRtlInsn(
            absl::StrCat("(set ", s_atom, " (plus:SI ", s_atom, " (const_int ", k2, ")))")));
      }
      InsertSortedUnique(&cfg->sideband.saved_gpr_regnos, s);
    }
    InsertInsnsAt(&cfg->rpo_blocks[site->first], site->second, insns);
    mutated = true;
  }

  // (c) Toggle `frame_pointer_needed` when legal.
  if (flags.flag_omit_frame_pointer && !calls_alloca && !cfg->sideband.frame_pointer_needed &&
      !used.contains(kMipsFpReg) && ((*rng)() % 2 == 0)) {
    cfg->sideband.frame_pointer_needed = true;
    InsertSortedUnique(&cfg->sideband.saved_gpr_regnos, kMipsFpReg);
    profile->c_flags.push_back("-fno-omit-frame-pointer");
    mutated = true;
  }

  if (mutated) {
    RefreshStage3Liveness(cfg, *profile);
  }
  return mutated;
}

// Rewrites all `(mem (plus (reg 29/30) (const_int off)))` with `off >= threshold`
// by `+delta` so bumping `frame_size_bytes` preserves incoming stack arguments.
void ShiftIncomingStackArgOffsets(RtlControlFlowGraph* cfg, int threshold, int delta) {
  auto shift_expr = [&](auto& self, RtlExpr* e) -> void {
    if (e->op == RtlOp::kMem && !e->children.empty()) {
      RtlExpr& addr = e->children[0];
      if (addr.op == RtlOp::kPlus && addr.children.size() == 2 && addr.children[0].IsHardReg() &&
          (addr.children[0].RegNo() == kMipsSpReg || addr.children[0].RegNo() == kMipsFpReg) &&
          addr.children[1].IsConstInt() && addr.children[1].int_val >= threshold) {
        addr.children[1].int_val += delta;
        return;
      }
      if (threshold == 0 && addr.IsHardReg() &&
          (addr.RegNo() == kMipsSpReg || addr.RegNo() == kMipsFpReg)) {
        RtlExpr plus;
        plus.op = RtlOp::kPlus;
        plus.mode = RtlMachineMode::kSi;
        plus.children.push_back(std::move(addr));
        plus.children.push_back(RtlExpr::MakeConstInt(delta));
        addr = std::move(plus);
        return;
      }
    }
    for (RtlExpr& ch : e->children) {
      self(self, &ch);
    }
  };
  for (RtlBasicBlock& blk : cfg->rpo_blocks) {
    bool blk_changed = false;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        continue;
      }
      shift_expr(shift_expr, &parsed->pattern);
      for (RtlRegNote& note : parsed->reg_notes) {
        shift_expr(shift_expr, &note.datum);
      }
      std::string formatted = FormatPn(*parsed);
      if (formatted != blk.instructions[i]) {
        blk.instructions[i] = std::move(formatted);
        blk_changed = true;
      }
    }
    if (blk_changed) {
      blk.SyncRtlInsnsFromInstructions();
    }
  }
}

// `M3_3_ReloadAndCallerSaveInterposition`: injects legal post-reload spill/reload
// and caller-save `sw`/`lw` sequences around `CALL_INSN`s (and safe spill/reload
// sequences on leaf functions so it is never vacuous).
bool MutateM33ReloadAndCallerSaveInterposition(RtlControlFlowGraph* cfg,
                                               const CompilationProfile& profile,
                                               std::mt19937_64* rng) {
  const absl::btree_set<int> used = CollectAllUsedHardRegsInCfg(*cfg, profile);
  const std::vector<int> free_gprs = PickFreeCallerSavedGprs(used, 2);
  if (free_gprs.empty()) {
    return false;
  }

  const bool calls_alloca = CfgCallsAlloca(*cfg);
  const ParsedCompilerFlags flags = ParseEffectiveFlags(profile);
  const bool fp_needed = cfg->sideband.frame_pointer_needed || !flags.flag_omit_frame_pointer;
  const int base_reg = fp_needed ? kMipsFpReg : kMipsSpReg;

  // Allocate a fresh collision-free 16-byte aligned spill region inside the
  // local frame `[args_size + old_var_size, args_size + old_var_size + 16)`.
  const int old_total = EstimateMipsTotalFrameSize(*cfg, profile);
  const int old_var = Align8(cfg->sideband.frame_size_bytes);
  int args_size = Align8(cfg->sideband.outgoing_args_size);
  if (args_size == 0 && (calls_alloca || (fp_needed && flags.flag_omit_frame_pointer))) {
    args_size = 16;
  }
  const int slot_off = args_size + old_var;
  if (slot_off + 12 >= 32760) {
    return false;
  }
  if (!calls_alloca && !cfg->sideband.is_variadic) {
    const StackAccessSummary stack = AnalyzeStackAccesses(*cfg, profile);
    if (stack.has_incoming_stack_arg_ref) {
      ShiftIncomingStackArgOffsets(cfg, old_total, /*delta=*/16);
    }
    cfg->sideband.frame_size_bytes = old_var + 16;
  } else {
    // Under `alloca` or variadic arg-home stores, only bump frame size if no
    // incoming stack-arg references depend on `old_total`.
    const StackAccessSummary stack = AnalyzeStackAccesses(*cfg, profile);
    if (stack.has_incoming_stack_arg_ref || cfg->sideband.is_variadic) {
      return false;
    }
    cfg->sideband.frame_size_bytes = old_var + 16;
  }

  const std::string base_atom = FormatRegAtom(RtlMachineMode::kSi, base_reg);
  const auto make_slot_mem = [&](int off) -> std::string {
    if (off == 0) {
      return absl::StrCat("(mem:SI ", base_atom, ")");
    }
    return absl::StrCat("(mem:SI (plus:SI ", base_atom, " (const_int ", off, ")))");
  };

  // Locate legal `CALL_INSN` sites (outside any `REG_LIBCALL`..`REG_RETVAL` span).
  std::vector<std::pair<size_t, size_t>> call_sites;
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const RtlBasicBlock& blk = cfg->rpo_blocks[b];
    int libcall_depth = 0;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        continue;
      }
      for (const RtlRegNote& note : parsed->reg_notes) {
        if (note.kind == RtlMachineMode::kRegLibcall) ++libcall_depth;
        if (note.kind == RtlMachineMode::kRegRetval) --libcall_depth;
      }
      if (libcall_depth == 0 && IsCallPattern(parsed->pattern)) {
        call_sites.emplace_back(b, i);
      }
    }
  }

  const int r1 = free_gprs[0];
  const std::string r1_atom = FormatRegAtom(RtlMachineMode::kSi, r1);
  const std::string mem1 = make_slot_mem(slot_off);
  const int k1 = 31 + static_cast<int>((*rng)() % 200);
  const int k2 = 7 + static_cast<int>((*rng)() % 60);

  if (!call_sites.empty()) {
    const auto [b_idx, call_idx] = call_sites[static_cast<size_t>((*rng)() % call_sites.size())];
    RtlBasicBlock& blk = cfg->rpo_blocks[b_idx];

    std::vector<RtlInsn> pre_call = {
        MakeRtlInsn(absl::StrCat("(set ", r1_atom, " (const_int ", k1, "))")),
        MakeRtlInsn(absl::StrCat("(set ", mem1, " ", r1_atom, ")")),
    };
    std::vector<RtlInsn> post_call = {
        MakeRtlInsn(absl::StrCat("(set ", r1_atom, " ", mem1, ")")),
        MakeRtlInsn(
            absl::StrCat("(set ", r1_atom, " (plus:SI ", r1_atom, " (const_int ", k2, ")))")),
    };
    if (free_gprs.size() >= 2) {
      const std::string r2_atom = FormatRegAtom(RtlMachineMode::kSi, free_gprs[1]);
      const std::string mem2 = make_slot_mem(slot_off + 4);
      pre_call.push_back(
          MakeRtlInsn(absl::StrCat("(set ", r2_atom, " (const_int ", k2 + 13, "))")));
      pre_call.push_back(MakeRtlInsn(absl::StrCat("(set ", mem2, " ", r2_atom, ")")));
      post_call.push_back(MakeRtlInsn(absl::StrCat("(set ", r2_atom, " ", mem2, ")")));
      post_call.push_back(
          MakeRtlInsn(absl::StrCat("(set ", r1_atom, " (xor:SI ", r1_atom, " ", r2_atom, "))")));
    }

    // Insert post-call first so `call_idx` stays valid for pre-call insertion.
    InsertInsnsAt(&blk, call_idx + 1, post_call);
    InsertInsnsAt(&blk, call_idx, pre_call);
    RefreshStage3Liveness(cfg, profile);
    return true;
  }

  // Leaf function: inject a genuine spill/reload + independent ALU pair.
  const auto site = FindSafeBodySite(*cfg, rng);
  if (!site.has_value()) {
    return false;
  }
  std::vector<RtlInsn> seq = {
      MakeRtlInsn(absl::StrCat("(set ", r1_atom, " (const_int ", k1, "))")),
      MakeRtlInsn(absl::StrCat("(set ", mem1, " ", r1_atom, ")")),
  };
  if (free_gprs.size() >= 2) {
    const std::string r2_atom = FormatRegAtom(RtlMachineMode::kSi, free_gprs[1]);
    seq.push_back(MakeRtlInsn(absl::StrCat("(set ", r2_atom, " (const_int ", k2, "))")));
    seq.push_back(MakeRtlInsn(absl::StrCat("(set ", r1_atom, " ", mem1, ")")));
    seq.push_back(
        MakeRtlInsn(absl::StrCat("(set ", r1_atom, " (plus:SI ", r1_atom, " ", r2_atom, "))")));
  } else {
    seq.push_back(MakeRtlInsn(absl::StrCat("(set ", r1_atom, " ", mem1, ")")));
    seq.push_back(MakeRtlInsn(
        absl::StrCat("(set ", r1_atom, " (plus:SI ", r1_atom, " (const_int ", k2, ")))")));
  }
  InsertInsnsAt(&cfg->rpo_blocks[site->first], site->second, seq);
  RefreshStage3Liveness(cfg, profile);
  return true;
}

// `M3_1_PrologueBodyInterleaving`: injects 1-4 independent body instructions
// at the head of block 0 so `sched2` actively interleaves prologue stores with
// independent entry-block computation.
bool MutateM31PrologueBodyInterleaving(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                       std::mt19937_64* rng) {
  if (cfg->rpo_blocks.empty()) {
    return false;
  }
  const absl::btree_set<int> used = CollectAllUsedHardRegsInCfg(*cfg, profile);
  const std::vector<int> free_gprs = PickFreeCallerSavedGprs(used, 3);
  if (free_gprs.empty()) {
    return false;
  }
  const int count = 1 + static_cast<int>((*rng)() % 4);  // 1..4 instructions.
  std::vector<RtlInsn> insns;
  insns.reserve(static_cast<size_t>(count));

  const std::string r0 = FormatRegAtom(RtlMachineMode::kSi, free_gprs[0]);
  const int c0 = 5 + static_cast<int>((*rng)() % 100);
  insns.push_back(MakeRtlInsn(absl::StrCat("(set ", r0, " (const_int ", c0, "))")));
  if (count >= 2) {
    const std::string r1 =
        FormatRegAtom(RtlMachineMode::kSi, free_gprs.size() >= 2 ? free_gprs[1] : free_gprs[0]);
    const int c1 = 17 + static_cast<int>((*rng)() % 100);
    insns.push_back(
        MakeRtlInsn(absl::StrCat("(set ", r1, " (plus:SI ", r0, " (const_int ", c1, ")))")));
  }
  if (count >= 3) {
    const std::string r2 =
        FormatRegAtom(RtlMachineMode::kSi, free_gprs.size() >= 3 ? free_gprs[2] : free_gprs[0]);
    const int c2 = 3 + static_cast<int>((*rng)() % 60);
    insns.push_back(MakeRtlInsn(absl::StrCat("(set ", r2, " (const_int ", c2, "))")));
  }
  if (count >= 4) {
    const std::string r1 =
        FormatRegAtom(RtlMachineMode::kSi, free_gprs.size() >= 2 ? free_gprs[1] : free_gprs[0]);
    const std::string r2 =
        FormatRegAtom(RtlMachineMode::kSi, free_gprs.size() >= 3 ? free_gprs[2] : free_gprs[0]);
    insns.push_back(MakeRtlInsn(absl::StrCat("(set ", r0, " (xor:SI ", r1, " ", r2, "))")));
  }

  const size_t insert_pos = FindHeadInsertionIndex(cfg->rpo_blocks[0]);
  InsertInsnsAt(&cfg->rpo_blocks[0], insert_pos, insns);
  RefreshStage3Liveness(cfg, profile);
  return true;
}

// `M3_5_HardRegRenameAndUnitMix`: applies `ApplyPostReloadHardRegAlphaRename`
// and injects CPU/profile-legal long-latency MIPS functional-unit mixes
// (`imul`, `idiv`, `fdiv` + `mtc1`, `fsqrt`).
bool MutateM35HardRegRenameAndUnitMix(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                      std::mt19937_64* rng) {
  bool mutated = ApplyPostReloadHardRegAlphaRename(cfg, profile, rng);

  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  const absl::btree_set<int> used = CollectAllUsedHardRegsInCfg(*cfg, profile);
  const std::vector<int> free_gprs = PickFreeCallerSavedGprs(used, 3);
  const std::vector<int> free_fprs = PickFreeCallerSavedFprs(used, 2);
  const bool hi_lo_free =
      !used.contains(kMipsHiReg) && !used.contains(kMipsLoReg) && !used.contains(kMipsAccumReg);
  const auto site = FindSafeBodySite(*cfg, rng);
  if (!site.has_value()) {
    if (mutated) {
      RefreshStage3Liveness(cfg, profile);
    }
    return mutated;
  }

  // Build list of legal unit-mix injectors for the current CPU/opt profile.
  std::vector<int> legal_mixes;
  if (free_gprs.size() >= 3 && hi_lo_free) {
    legal_mixes.push_back(0);  // imul
    legal_mixes.push_back(1);  // idiv
  }
  if (!free_gprs.empty() && free_fprs.size() >= 2) {
    legal_mixes.push_back(2);  // fdiv + mtc1 xfer
  }
  if (mm.MipsIsa() >= 2 && free_fprs.size() >= 2) {
    legal_mixes.push_back(3);  // fsqrt
  }

  if (!legal_mixes.empty()) {
    const int pick = legal_mixes[static_cast<size_t>((*rng)() % legal_mixes.size())];
    std::vector<RtlInsn> seq;
    if (pick == 0) {
      const std::string t0 = FormatRegAtom(RtlMachineMode::kSi, free_gprs[0]);
      const std::string t1 = FormatRegAtom(RtlMachineMode::kSi, free_gprs[1]);
      const std::string t2 = FormatRegAtom(RtlMachineMode::kSi, free_gprs[2]);
      seq.push_back(MakeRtlInsn(absl::StrCat("(set ", t0, " (const_int 13))")));
      seq.push_back(MakeRtlInsn(absl::StrCat("(set ", t1, " (const_int 29))")));
      bool target_mad = false;
      for (std::string_view tok : profile.c_flags) {
        if (tok == "-m4650" || tok == "-mmad") {
          target_mad = true;
        } else if (tok == "-mno-4650" || tok == "-mno-mad") {
          target_mad = false;
        }
      }
      if (mm.Cpu() == sched_model::MipsCpu::kR4000 || target_mad) {
        seq.push_back(MakeRtlInsn(absl::StrCat(
            "(parallel [(set ", t2, " (mult:SI ", t0, " ", t1,
            ")) (clobber (reg:SI 64 hi)) (clobber (reg:SI 65 lo)) (clobber (reg:SI 66 accum))])")));
      } else {
        seq.push_back(
            MakeRtlInsn(absl::StrCat("(parallel [(set (reg:SI 65 lo) (mult:SI ", t0, " ", t1,
                                     ")) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum))])")));
        seq.push_back(MakeRtlInsn(absl::StrCat("(set ", t2, " (reg:SI 65 lo))")));
      }
      seq.push_back(MakeRtlInsn(absl::StrCat("(set ", t2, " (plus:SI ", t2, " (const_int 1)))")));
    } else if (pick == 1) {
      const std::string t0 = FormatRegAtom(RtlMachineMode::kSi, free_gprs[0]);
      const std::string t1 = FormatRegAtom(RtlMachineMode::kSi, free_gprs[1]);
      const std::string t2 = FormatRegAtom(RtlMachineMode::kSi, free_gprs[2]);
      seq.push_back(MakeRtlInsn(absl::StrCat("(set ", t0, " (const_int 97))")));
      seq.push_back(MakeRtlInsn(absl::StrCat("(set ", t1, " (const_int 7))")));
      if (profile.optimize_level > 0) {
        seq.push_back(MakeRtlInsn(absl::StrCat(
            "(parallel [(set ", t2, " (div:SI ", t0, " ", t1, ")) (set ", t0, " (mod:SI ", t0, " ",
            t1,
            ")) (clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum))])")));
        seq.push_back(MakeRtlInsn(absl::StrCat("(set ", t2, " (plus:SI ", t2, " ", t0, "))")));
      } else {
        seq.push_back(MakeRtlInsn(absl::StrCat(
            "(parallel [(set ", t2, " (div:SI ", t0, " ", t1,
            ")) (clobber (reg:SI 65 lo)) (clobber (reg:SI 64 hi)) (clobber (reg:SI 66 accum))])")));
        seq.push_back(MakeRtlInsn(absl::StrCat("(set ", t2, " (plus:SI ", t2, " (const_int 1)))")));
      }
    } else if (pick == 2) {
      const std::string g_si = FormatRegAtom(RtlMachineMode::kSi, free_gprs[0]);
      const std::string g_sf = FormatRegAtom(RtlMachineMode::kSf, free_gprs[0]);
      const std::string f0 = FormatRegAtom(RtlMachineMode::kSf, free_fprs[0]);
      const std::string f1 = FormatRegAtom(RtlMachineMode::kSf, free_fprs[1]);
      seq.push_back(MakeRtlInsn(absl::StrCat("(set ", g_si, " (const_int 1024))")));
      seq.push_back(MakeRtlInsn(absl::StrCat("(set ", f0, " ", g_sf, ")")));
      seq.push_back(MakeRtlInsn(absl::StrCat("(set ", f1, " (const_double:SF (cc0) 0 0))")));
      seq.push_back(MakeRtlInsn(absl::StrCat("(set ", f0, " (div:SF ", f1, " ", f0, "))")));
      seq.push_back(MakeRtlInsn(absl::StrCat("(set ", f0, " (plus:SF ", f0, " ", f1, "))")));
    } else {
      const std::string f0 = FormatRegAtom(RtlMachineMode::kSf, free_fprs[0]);
      const std::string f1 = FormatRegAtom(RtlMachineMode::kSf, free_fprs[1]);
      seq.push_back(MakeRtlInsn(absl::StrCat("(set ", f0, " (const_double:SF (cc0) 0 0))")));
      seq.push_back(MakeRtlInsn(absl::StrCat("(set ", f1, " (sqrt:SF ", f0, "))")));
      seq.push_back(MakeRtlInsn(absl::StrCat("(set ", f1, " (plus:SF ", f1, " ", f0, "))")));
    }
    InsertInsnsAt(&cfg->rpo_blocks[site->first], site->second, seq);
    mutated = true;
  }

  if (mutated) {
    RefreshStage3Liveness(cfg, profile);
  }
  return mutated;
}

// `M3_4_PostReloadTopoPerm`: DAG-preserving intra-block topological permutation
// on `.09.greg` blocks using `sched_model::Analyze(..., Phase::kSched2)`,
// keeping terminators, `SCHED_GROUP_P` chains, mid-block loop notes, and
// `REG_LIBCALL`/`REG_RETVAL` spans intact, then refreshing `REG_DEAD` notes.
bool MutateM34PostReloadTopoPerm(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                 std::mt19937_64* rng) {
  const sched_model::MachineModel mm = sched_model::MachineModel::FromProfile(profile);
  const sched_model::RegFacts facts =
      sched_model::RegFacts::FromCfg(*cfg, profile, sched_model::Phase::kSched2);

  bool mutated = false;
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    const sched_model::ParsedSchedRegion region =
        sched_model::ParseBlockForSchedModel(blk, b, sched_model::Phase::kSched2);
    if (!region.valid || region.sched_block.size() < 2 || region.has_mid_block_loop_barrier) {
      continue;
    }

    const int n = static_cast<int>(region.sched_block.size());
    const sched_model::DepGraph graph =
        sched_model::Analyze(region.sched_block, facts, mm, sched_model::Phase::kSched2);

    // Build precedence DAG (`u -> v` means `u` must precede `v`).
    absl::btree_set<std::pair<int, int>> edges;
    for (int v = 0; v < n; ++v) {
      for (const sched_model::Link& link : graph.log_links[static_cast<size_t>(v)]) {
        if (link.target >= 0 && link.target < n && link.target != v) {
          edges.insert({link.target, v});
        }
      }
      if (graph.sched_group_p[static_cast<size_t>(v)] && v > 0) {
        edges.insert({v - 1, v});
      }
      if (region.sched_block[static_cast<size_t>(v)].kind == sched_model::Insn::Kind::kJump ||
          IsReturnValueUseInsn(region.sched_block[static_cast<size_t>(v)].pn.pattern)) {
        for (int u = 0; u < v; ++u) {
          edges.insert({u, v});
        }
        for (int w = v + 1; w < n; ++w) {
          edges.insert({v, w});
        }
      }
    }

    // Lock `REG_LIBCALL`..`REG_RETVAL` intervals strictly in original order.
    int libcall_depth = 0;
    for (int i = 0; i < n; ++i) {
      const auto& notes = region.sched_block[static_cast<size_t>(i)].pn.reg_notes;
      bool starts_lc = false;
      bool ends_lc = false;
      for (const RtlRegNote& note : notes) {
        if (note.kind == RtlMachineMode::kRegLibcall) starts_lc = true;
        if (note.kind == RtlMachineMode::kRegRetval) ends_lc = true;
      }
      if (starts_lc) ++libcall_depth;
      if (libcall_depth > 0 && i > 0) {
        edges.insert({i - 1, i});
      }
      if (libcall_depth > 0 && i + 1 < n) {
        edges.insert({i, i + 1});
      }
      if (ends_lc) --libcall_depth;
    }

    // Also preserve relative order of any `REG_DEAD (mem ...)` instruction vs
    // earlier/later instructions referencing the same stack slot (already
    // covered by `Analyze`, plus keep non-moving barrier safety).
    std::vector<int> indeg(static_cast<size_t>(n), 0);
    std::vector<std::vector<int>> adj(static_cast<size_t>(n));
    for (const auto& [u, v] : edges) {
      adj[static_cast<size_t>(u)].push_back(v);
      ++indeg[static_cast<size_t>(v)];
    }

    std::vector<int> ready;
    for (int i = 0; i < n; ++i) {
      if (indeg[static_cast<size_t>(i)] == 0) {
        ready.push_back(i);
      }
    }
    std::vector<int> perm;
    perm.reserve(static_cast<size_t>(n));
    while (!ready.empty()) {
      size_t pick_idx = static_cast<size_t>((*rng)() % ready.size());
      // Bias away from identity on the first multi-choice step so the
      // permutation genuinely exercises non-trivial pre-schedule orderings.
      if (ready.size() >= 2 && ready[pick_idx] == static_cast<int>(perm.size())) {
        pick_idx = (pick_idx + 1) % ready.size();
      }
      const int u = ready[pick_idx];
      ready.erase(ready.begin() + static_cast<std::ptrdiff_t>(pick_idx));
      perm.push_back(u);
      for (int v : adj[static_cast<size_t>(u)]) {
        if (--indeg[static_cast<size_t>(v)] == 0) {
          ready.push_back(v);
        }
      }
    }
    if (static_cast<int>(perm.size()) != n) {
      continue;
    }
    bool differs = false;
    for (int i = 0; i < n; ++i) {
      if (perm[static_cast<size_t>(i)] != i) {
        differs = true;
        break;
      }
    }
    if (!differs) {
      continue;
    }

    const bool had_synced_rtl = (blk.rtl_insns.size() == blk.instructions.size());
    std::vector<std::string> orig_insns = blk.instructions;
    std::vector<RtlInsn> orig_rtl = blk.rtl_insns;
    for (int pos = 0; pos < n; ++pos) {
      const size_t dst_idx = region.sched_orig_indices[static_cast<size_t>(pos)];
      const size_t src_idx =
          region.sched_orig_indices[static_cast<size_t>(perm[static_cast<size_t>(pos)])];
      blk.instructions[dst_idx] = orig_insns[src_idx];
      if (had_synced_rtl) {
        blk.rtl_insns[dst_idx] = orig_rtl[src_idx];
      }
    }
    if (!had_synced_rtl) {
      blk.SyncRtlInsnsFromInstructions();
    }
    mutated = true;
  }

  if (mutated) {
    RefreshStage3Liveness(cfg, profile);
  }
  return mutated;
}

struct MutationOutcome {
  RtlControlFlowGraph mutated_cfg;
  CompilationProfile mutated_profile;
  std::vector<MutationFamily> applied_families;
};

MutationOutcome ApplyMutationPlan(const RtlControlFlowGraph& base_cfg,
                                  const CompilationProfile& base_profile, const SeedPlan& plan,
                                  GccContext* recog_ctx, FunctionHooks* recog_hooks) {
  MutationOutcome out;
  out.mutated_cfg = base_cfg;
  out.mutated_profile = base_profile;
  std::mt19937_64 rng(kStage3Salt ^ (static_cast<uint64_t>(plan.seed) * 0x9E3779B97F4A7C15ULL));

  for (MutationFamily fam : plan.families) {
    bool applied = false;
    switch (fam) {
      case MutationFamily::kM36CpuAndOptProfileSweep:
        applied = MutateM36CpuAndOptProfileSweep(&out.mutated_cfg, &out.mutated_profile, &rng,
                                                 recog_ctx, recog_hooks);
        break;
      case MutationFamily::kM32FrameAndSavedRegPerturb:
        applied = MutateM32FrameAndSavedRegPerturb(&out.mutated_cfg, &out.mutated_profile, &rng);
        break;
      case MutationFamily::kM33ReloadAndCallerSaveInterposition:
        applied =
            MutateM33ReloadAndCallerSaveInterposition(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM31PrologueBodyInterleaving:
        applied = MutateM31PrologueBodyInterleaving(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM35HardRegRenameAndUnitMix:
        applied = MutateM35HardRegRenameAndUnitMix(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM34PostReloadTopoPerm:
        applied = MutateM34PostReloadTopoPerm(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
    }
    if (applied) {
      out.applied_families.push_back(fam);
    }
  }
  return out;
}

// =============================================================================
// 5. Oracles F4-A (Forward `sched_model` Parity + Subfunctions) & F4-B (Stage 3)
// =============================================================================

struct OracleFailure {
  bool failed = false;
  std::string oracle_name;
  std::string detail;
};

constexpr std::string_view kOracleSchedModelParity = "F4A_SchedModelParity";
constexpr std::string_view kOracleInvertScheduleBlock = "F4A_InvertScheduleBlock";
constexpr std::string_view kOracleInvertThreadPrologue = "F4A_InvertThreadPrologue";
constexpr std::string_view kOracleStage3RightInverse = "F4B_Pass03StageRightInverse";

OracleFailure EvaluateStage3Oracles(const RtlControlFlowGraph& y_prime,
                                    const CompilationProfile& profile, GccContext* ctx,
                                    FunctionHooks* hooks, const FuzzStage3InverseProvider& provider,
                                    std::string_view only_oracle = "") {
  const ParsedCompilerFlags flags = ParseEffectiveFlags(profile);
  const bool runs_sched2 = flags.RunsSched2();
  const bool want_model = only_oracle.empty() || only_oracle == kOracleSchedModelParity;
  const bool want_sched_inv = only_oracle.empty() || only_oracle == kOracleInvertScheduleBlock;
  const bool want_prologue_inv = only_oracle.empty() || only_oracle == kOracleInvertThreadPrologue;
  const bool want_stage = only_oracle.empty() || only_oracle == kOracleStage3RightInverse;

  // Run real in-process GCC Stage 3 forward pass (`thread_prologue_and_epilogue_insns`
  // + `schedule_insns(..., after_reload=1)` when `runs_sched2`) to obtain
  // guaranteed `x' = f_3(y') \in Im(f_3)`.
  ctx->BeginFunction("fuzz_stage3_full_fwd");
  hooks->ApplyCompilationProfile(profile);
  rtx_equal_function_value_matters = 0;
  const SubfunctionBoundarySnapshot full_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kScheduleBlockSched2, y_prime, {}, profile.optimize_level, profile.c_flags,
      profile.gp_symbol_sizes);
  const RtlControlFlowGraph& post_sched2_cfg = full_snap.post_state;
  if (post_sched2_cfg.rpo_blocks.empty()) {
    return {.failed = true,
            .oracle_name = std::string(kOracleStage3RightInverse),
            .detail = "Real GCC Stage 3 forward pass produced empty post_sched2_cfg"};
  }

  // Capture exact post-prologue / pre-`sched2` CFG whenever needed by F4-A.
  const std::vector<std::string> no_sched2_flags = AppendNoSched2Flag(profile.c_flags);
  RtlControlFlowGraph post_prologue_cfg;
  if (runs_sched2 && (want_model || want_prologue_inv)) {
    ctx->BeginFunction("fuzz_stage3_prologue_only");
    hooks->ApplyCompilationProfile(
        {profile.optimize_level, no_sched2_flags, profile.gp_symbol_sizes});
    rtx_equal_function_value_matters = 0;
    const SubfunctionBoundarySnapshot pro_snap = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kScheduleBlockSched2, y_prime, {}, profile.optimize_level, no_sched2_flags,
        profile.gp_symbol_sizes);
    post_prologue_cfg = pro_snap.post_state;
    if (post_prologue_cfg.rpo_blocks.empty()) {
      return {.failed = true,
              .oracle_name = std::string(kOracleSchedModelParity),
              .detail = "Real GCC prologue-only pass produced empty post_prologue_cfg"};
    }
  } else if (!runs_sched2) {
    post_prologue_cfg = post_sched2_cfg;
  }

  // 1. Oracle F4-A.1: Pure-forward `sched_model::RunScheduleInsns` bit-exact
  //    parity against real GCC `post_sched2_cfg` whenever `RunsSched2()`.
  if (runs_sched2 && want_model) {
    const RtlControlFlowGraph model_sched2 =
        sched_model::RunScheduleInsns(post_prologue_cfg, profile, sched_model::Phase::kSched2);
    const RtlCfgPassComparison cmp = model_sched2.CompareAgainst(post_sched2_cfg);
    if (!cmp.MatchesExactly()) {
      return {.failed = true,
              .oracle_name = std::string(kOracleSchedModelParity),
              .detail = absl::StrCat(cmp.mismatch_detail, "\npost_prologue:\n",
                                     post_prologue_cfg.FormatSummary(), "\nmodel_sched2:\n",
                                     model_sched2.FormatSummary(), "\ngcc_post_sched2:\n",
                                     post_sched2_cfg.FormatSummary())};
    }
  }

  // 2. Oracle F4-A.2: Subfunction `InvertScheduleBlock` right-inverse on
  //    `post_sched2_cfg` when `RunsSched2()`.
  if (runs_sched2 && want_sched_inv) {
    ctx->BeginFunction("fuzz_stage3_verify_sched_block");
    hooks->ApplyCompilationProfile(profile);
    rtx_equal_function_value_matters = 0;
    const RightInverseVerifier verifier(ctx, hooks, &provider);
    const RightInverseResult res = verifier.VerifySched2StageRightInverse(post_sched2_cfg);
    if (!res.matches) {
      return {.failed = true,
              .oracle_name = std::string(kOracleInvertScheduleBlock),
              .detail = res.diff_detail};
    }
  }

  // 3. Oracle F4-A.3: Subfunction `InvertThreadPrologueAndEpilogueInsns`
  //    right-inverse on `post_prologue_cfg`.
  if (want_prologue_inv) {
    const RtlControlFlowGraph stripped =
        InvertThreadPrologueAndEpilogueInsns(post_prologue_cfg, profile);
    if (stripped.rpo_blocks.empty()) {
      return {.failed = true,
              .oracle_name = std::string(kOracleInvertThreadPrologue),
              .detail = "InvertThreadPrologueAndEpilogueInsns returned empty CFG"};
    }
    ctx->BeginFunction("fuzz_stage3_verify_prologue");
    hooks->ApplyCompilationProfile(
        {profile.optimize_level, no_sched2_flags, profile.gp_symbol_sizes});
    rtx_equal_function_value_matters = 0;
    const SubfunctionBoundarySnapshot replay = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kScheduleBlockSched2, stripped, {}, profile.optimize_level, no_sched2_flags,
        profile.gp_symbol_sizes);
    const RtlCfgPassComparison cmp = replay.post_state.CompareAgainst(post_prologue_cfg);
    if (!cmp.MatchesExactly()) {
      return {
          .failed = true,
          .oracle_name = std::string(kOracleInvertThreadPrologue),
          .detail = absl::StrCat(cmp.mismatch_detail, "\nstripped:\n", stripped.FormatSummary(),
                                 "\nexpected post_prologue:\n", post_prologue_cfg.FormatSummary(),
                                 "\nactual replay:\n", replay.post_state.FormatSummary())};
    }
  }

  // 4. Oracle F4-B: Whole-stage Stage 3 right-inverse on `post_sched2_cfg`.
  if (want_stage) {
    const RtlControlFlowGraph lifted_greg = InvertPass03Sched2PostReload(post_sched2_cfg, profile);
    if (lifted_greg.rpo_blocks.empty()) {
      return {.failed = true,
              .oracle_name = std::string(kOracleStage3RightInverse),
              .detail = "InvertPass03Sched2PostReload returned empty CFG"};
    }
    ctx->BeginFunction("fuzz_stage3_verify_full");
    hooks->ApplyCompilationProfile(profile);
    rtx_equal_function_value_matters = 0;
    const SubfunctionBoundarySnapshot replay = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kScheduleBlockSched2, lifted_greg, {}, profile.optimize_level,
        profile.c_flags, profile.gp_symbol_sizes);
    const RtlCfgPassComparison cmp = replay.post_state.CompareAgainst(post_sched2_cfg);
    if (!cmp.MatchesExactly()) {
      return {.failed = true,
              .oracle_name = std::string(kOracleStage3RightInverse),
              .detail =
                  absl::StrCat(cmp.mismatch_detail, "\nlifted_greg:\n", lifted_greg.FormatSummary(),
                               "\nexpected post_sched2:\n", post_sched2_cfg.FormatSummary(),
                               "\nactual replay:\n", replay.post_state.FormatSummary())};
    }
  }

  return {};
}

// =============================================================================
// 6. Test Fixtures & Entrypoints (`seed = 0..799` + 2 Mandatory Meta-Tests)
// =============================================================================

class Pass03Sched2PostReloadFuzzTest : public ::testing::TestWithParam<int> {
 protected:
  static void SetUpTestSuite() {
    trace_ctx = new GccContext();
    trace_hooks = new FunctionHooks(trace_ctx);
    verify_ctx = new GccContext();
    verify_hooks = new FunctionHooks(verify_ctx);
    provider = new FuzzStage3InverseProvider();
  }

  static void TearDownTestSuite() {
    delete provider;
    provider = nullptr;
    delete verify_hooks;
    verify_hooks = nullptr;
    delete verify_ctx;
    verify_ctx = nullptr;
    delete trace_hooks;
    trace_hooks = nullptr;
    delete trace_ctx;
    trace_ctx = nullptr;
  }

  static GccContext* trace_ctx;
  static FunctionHooks* trace_hooks;
  static GccContext* verify_ctx;
  static FunctionHooks* verify_hooks;
  static FuzzStage3InverseProvider* provider;
};

GccContext* Pass03Sched2PostReloadFuzzTest::trace_ctx = nullptr;
FunctionHooks* Pass03Sched2PostReloadFuzzTest::trace_hooks = nullptr;
GccContext* Pass03Sched2PostReloadFuzzTest::verify_ctx = nullptr;
FunctionHooks* Pass03Sched2PostReloadFuzzTest::verify_hooks = nullptr;
FuzzStage3InverseProvider* Pass03Sched2PostReloadFuzzTest::provider = nullptr;

TEST_P(Pass03Sched2PostReloadFuzzTest, SeededStage3DifferentialAndRightInverseFuzz) {
  const int seed = GetParam();
  const SeedPlan plan = BuildSeedPlan(seed);
  const CachedStage3Seed& snap = GetCachedStage3Seed(plan.pool_idx, trace_ctx, trace_hooks);
  ASSERT_TRUE(snap.valid) << "Failed to capture Stage 3 seed snapshot for pool_idx="
                          << plan.pool_idx << " (" << snap.name << ")";

  const MutationOutcome outcome =
      ApplyMutationPlan(snap.greg_pre, snap.base_profile, plan, verify_ctx, verify_hooks);

  // Validate legality via real GCC `recog` before invoking oracles.
  verify_ctx->BeginFunction("fuzz_stage3_recog_check");
  verify_hooks->ApplyCompilationProfile(outcome.mutated_profile);
  rtx_equal_function_value_matters = 0;
  verify_ctx->MaterializeFromCfg(outcome.mutated_cfg);
  std::string bad_insn;
  ASSERT_TRUE(verify_hooks->ValidateMaterializedInsnsRecognizable(&bad_insn))
      << "Illegal mutated RTL on seed=" << seed << " (" << snap.name << "): " << bad_insn
      << "\nCFG:\n"
      << outcome.mutated_cfg.FormatSummary();

  const OracleFailure fail = EvaluateStage3Oracles(outcome.mutated_cfg, outcome.mutated_profile,
                                                   verify_ctx, verify_hooks, *provider);
  if (fail.failed) {
    std::string fams_str;
    for (MutationFamily f : outcome.applied_families) {
      if (!fams_str.empty()) absl::StrAppend(&fams_str, "+");
      absl::StrAppend(&fams_str, MutationFamilyName(f));
    }
    const RtlControlFlowGraph shrunk = GreedyShrinkRtlCfg(
        outcome.mutated_cfg, outcome.mutated_profile, /*reload_completed=*/true,
        [&](const RtlControlFlowGraph& cand) {
          if (CollectReachableBlocks(cand).size() != cand.rpo_blocks.size() ||
              !HasBalancedLibcallNotes(cand)) {
            return false;
          }
          RtlControlFlowGraph clean = cand;
          RefreshStage3Liveness(&clean, outcome.mutated_profile);
          if (!IsCfgRecognizableUnderProfile(clean, outcome.mutated_profile, verify_ctx,
                                             verify_hooks)) {
            return false;
          }
          const OracleFailure shrunk_fail =
              EvaluateStage3Oracles(clean, outcome.mutated_profile, verify_ctx, verify_hooks,
                                    *provider, fail.oracle_name);
          return shrunk_fail.failed && shrunk_fail.oracle_name == fail.oracle_name;
        },
        /*max_passes=*/4, /*max_checks=*/48);

    std::string flags_str;
    for (const std::string& tok : outcome.mutated_profile.c_flags) {
      if (!flags_str.empty()) absl::StrAppend(&flags_str, " ");
      absl::StrAppend(&flags_str, tok);
    }
    FAIL() << fail.oracle_name << " FAILED on seed=" << seed << " (pool_idx=" << plan.pool_idx
           << ", name=" << snap.name << ", opt=" << outcome.mutated_profile.optimize_level
           << ", flags=[" << flags_str << "], mutations=[" << fams_str << "])\nDetail:\n"
           << fail.detail << "\nShrunk reproducer (" << shrunk.TotalInsnCount() << " insns):\n"
           << shrunk.FormatSummary();
  }
}

INSTANTIATE_TEST_SUITE_P(Pass03Sched2PostReloadFuzz800Seeds, Pass03Sched2PostReloadFuzzTest,
                         ::testing::Range(0, kNumFuzzSeeds),
                         [](const ::testing::TestParamInfo<int>& info) {
                           return absl::StrFormat("Seed%04d", info.param);
                         });

// Meta-Test 1: proves all 20 clean-room micro-kernels, all 7 compilation profiles
// across the 150 stratified corpus snapshots, and all 6 mutation families
// (`M3_1..M3_6`) genuinely fire with non-vacuous, `recog`-valid mutations.
TEST(Pass03Sched2PostReloadFuzzCoverageTest, ExercisesAllSeedPoolsProfilesAndMutationFamilies) {
  EXPECT_EQ(GetSyntheticMicroKernels().size(), static_cast<size_t>(kNumMicroKernels));
  const auto& corpus_indices = GetCachedStratifiedCorpusIndices();
  EXPECT_EQ(corpus_indices.size(), static_cast<size_t>(kNumStratifiedCorpusSeeds));

  const auto& all_cases = GetSharedRoundTripTestCases();
  const auto& profiles = GetRoundTripCompilerFlagProfiles();
  absl::btree_map<size_t, int> profile_counts;
  for (size_t idx : corpus_indices) {
    ASSERT_LT(idx, all_cases.size());
    for (size_t p = 0; p < profiles.size(); ++p) {
      if (all_cases[idx].options.c_flags == profiles[p].c_flags) {
        ++profile_counts[p];
        break;
      }
    }
  }
  EXPECT_EQ(profile_counts.size(), profiles.size());
  for (size_t p = 0; p < profiles.size(); ++p) {
    EXPECT_GE(profile_counts[p], 21) << "Profile " << profiles[p].suffix << " under-represented";
  }

  absl::btree_set<int> micro_hits;
  absl::btree_set<int> corpus_hits;
  absl::btree_map<int, int> family_plan_counts;
  for (int seed = 0; seed < kNumFuzzSeeds; ++seed) {
    const SeedPlan plan = BuildSeedPlan(seed);
    if (plan.pool_idx < kNumMicroKernels) {
      micro_hits.insert(plan.pool_idx);
    } else {
      corpus_hits.insert(plan.pool_idx - kNumMicroKernels);
    }
    for (MutationFamily fam : plan.families) {
      ++family_plan_counts[static_cast<int>(fam)];
    }
  }
  EXPECT_EQ(micro_hits.size(), static_cast<size_t>(kNumMicroKernels));
  EXPECT_EQ(corpus_hits.size(), static_cast<size_t>(kNumStratifiedCorpusSeeds));
  for (int f = 0; f < kNumMutationFamilies; ++f) {
    EXPECT_GT(family_plan_counts[f], 150) << "Family " << f << " under-represented";
  }

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  for (int k = 0; k < kNumMicroKernels; ++k) {
    const CachedStage3Seed& mk = GetCachedStage3Seed(k, &ctx, &hooks);
    ASSERT_TRUE(mk.valid) << "Micro-kernel " << k << " (" << mk.name << ") invalid";
    EXPECT_GE(mk.greg_pre.TotalInsnCount(), 2u) << mk.name;
  }

  // Kernel 1 (`Mk02PrologueBodyInterleaveNonLeaf`) has a call, saved GPRs/FPRs,
  // and independent block-0 instructions so every single mutation family
  // (`M3_1..M3_6`) produces a non-vacuous, `recog`-valid mutation.
  const CachedStage3Seed& mk1 = GetCachedStage3Seed(/*pool_idx=*/1, &ctx, &hooks);
  ASSERT_TRUE(mk1.valid);
  for (int f = 0; f < kNumMutationFamilies; ++f) {
    SeedPlan single_plan;
    single_plan.seed = 300 + f * 23;
    single_plan.pool_idx = 1;
    single_plan.families = {static_cast<MutationFamily>(f)};
    const MutationOutcome out =
        ApplyMutationPlan(mk1.greg_pre, mk1.base_profile, single_plan, &ctx, &hooks);
    const bool sideband_changed =
        out.mutated_cfg.sideband.frame_size_bytes != mk1.greg_pre.sideband.frame_size_bytes ||
        out.mutated_cfg.sideband.frame_pointer_needed !=
            mk1.greg_pre.sideband.frame_pointer_needed ||
        out.mutated_cfg.sideband.saved_gpr_regnos != mk1.greg_pre.sideband.saved_gpr_regnos ||
        out.mutated_cfg.sideband.saved_fpr_regnos != mk1.greg_pre.sideband.saved_fpr_regnos;
    const bool changed = (!out.applied_families.empty()) &&
                         (out.mutated_profile != mk1.base_profile || sideband_changed ||
                          !out.mutated_cfg.CompareAgainst(mk1.greg_pre).MatchesExactly());
    EXPECT_TRUE(changed) << "Mutation family " << MutationFamilyName(static_cast<MutationFamily>(f))
                         << " was vacuous";

    ctx.BeginFunction("fuzz_stage3_meta_recog");
    hooks.ApplyCompilationProfile(out.mutated_profile);
    rtx_equal_function_value_matters = 0;
    ctx.MaterializeFromCfg(out.mutated_cfg);
    std::string bad_insn;
    EXPECT_TRUE(hooks.ValidateMaterializedInsnsRecognizable(&bad_insn))
        << "Mutation family " << MutationFamilyName(static_cast<MutationFamily>(f))
        << " emitted unrecognized RTL: " << bad_insn;
  }

  // Regression (`sched.c:2264-2268, 3025-3061, 3118-3137, 3223`):
  // `FindSafeTailInsertionIndex` must insert BEFORE trailing loop notes so
  // `reemit_notes` cannot cycle `PREV_INSN`, and before a terminator on a
  // normal note-free block.
  {
    RtlBasicBlock loop_tail_blk;
    loop_tail_blk.AddPatternOnly("(set (reg:SI 8 t0) (const_int 1))");
    loop_tail_blk.AddPatternOnly("(note NOTE_INSN_LOOP_BEG)");
    loop_tail_blk.AddPatternOnly("(note NOTE_INSN_LOOP_CONT)");
    EXPECT_EQ(FindSafeTailInsertionIndex(loop_tail_blk), 1u);

    RtlBasicBlock interior_note_blk;
    interior_note_blk.AddPatternOnly("(set (reg:SI 8 t0) (const_int 1))");
    interior_note_blk.AddPatternOnly("(note NOTE_INSN_LOOP_END)");
    interior_note_blk.AddPatternOnly("(set (pc) (label_ref L0))");
    EXPECT_EQ(FindSafeTailInsertionIndex(interior_note_blk), 1u);

    RtlBasicBlock plain_blk;
    plain_blk.AddPatternOnly("(set (reg:SI 8 t0) (const_int 1))");
    plain_blk.AddPatternOnly("(set (pc) (label_ref L0))");
    EXPECT_EQ(FindSafeTailInsertionIndex(plain_blk), 1u);
  }
}

bool CfgContainsTriggerConstInt(const RtlControlFlowGraph& cfg, int64_t target_val) {
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& raw : blk.instructions) {
      auto parsed = ParsePatternAndNotes(raw);
      if (!parsed.ok()) {
        continue;
      }
      bool found = false;
      parsed->pattern.Visit([&](const RtlExpr& e) {
        if (!found && e.IsConstInt() && e.int_val == target_val) {
          found = true;
        }
      });
      if (found) {
        return true;
      }
    }
  }
  return false;
}

// Meta-Test 2 (Oracle F4-C): verifies `GreedyShrinkRtlCfg` deterministically
// shrinks a synthetic failing `.09.greg` CFG down to a minimal reproducer.
TEST(Pass03Sched2PostReloadFuzzShrinkerTest, GreedyShrinkerReducesFailingInputToMinimalReproducer) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kGreg;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  static constexpr int kTempRegs[] = {8, 9, 10, 11, 12, 13, 14, 15, 24, 25};
  for (int i = 0; i < 10; ++i) {
    const std::string reg_atom = FormatRegAtom(RtlMachineMode::kSi, kTempRegs[i]);
    if (i == 5) {
      cfg.rpo_blocks[0].AddPatternOnly(
          absl::StrCat("(set ", reg_atom, " (const_int ", kShrinkTriggerConst, "))"));
    } else {
      cfg.rpo_blocks[0].AddPatternOnly(
          absl::StrCat("(set ", reg_atom, " (const_int ", i + 1, "))"));
    }
  }
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 13 t5))");
  cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2"}};
  RefreshStage3Liveness(&cfg, prof);

  const RtlControlFlowGraph shrunk =
      GreedyShrinkRtlCfg(cfg, prof, /*reload_completed=*/true, [](const RtlControlFlowGraph& cand) {
        return CfgContainsTriggerConstInt(cand, kShrinkTriggerConst);
      });
  EXPECT_LE(shrunk.TotalInsnCount(), 3u);
  EXPECT_TRUE(CfgContainsTriggerConstInt(shrunk, kShrinkTriggerConst));
}

}  // namespace
}  // namespace rom_nom_nom::lifter
