#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <queue>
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
#include "lifter/global_alloc_model.h"
#include "lifter/invert_alter_reg.h"
#include "lifter/invert_global_alloc.h"
#include "lifter/invert_reload.h"
#include "lifter/local_alloc_model.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/pass04_greg_reload.h"
#include "lifter/rtl_liveness.h"

extern "C" {
extern int caller_save_needed;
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

constexpr int kNumFuzzSeeds = 600;
constexpr int kNumMicroSeeds = 150;
constexpr int kNumMicroKernels = 20;
constexpr int kNumStratifiedCorpusSeeds = 150;
constexpr uint64_t kStage4Salt = 0x57A6E4F400ULL;

class FuzzStage4InverseProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertAlterReg(const RtlControlFlowGraph& allocated_cfg_x,
                                     int pseudo_regno) const override {
    return lifter::InvertAlterReg(allocated_cfg_x, pseudo_regno);
  }

  RtlControlFlowGraph InvertAlterReg(const RtlControlFlowGraph& allocated_cfg_x,
                                     const CompilationProfile& profile,
                                     int pseudo_regno) const override {
    return lifter::InvertAlterReg(allocated_cfg_x, profile, pseudo_regno);
  }

  RtlControlFlowGraph InvertReload(const RtlControlFlowGraph& reload_cfg_x) const override {
    absl::StatusOr<RtlControlFlowGraph> res = lifter::InvertReload(reload_cfg_x);
    return res.ok() ? *res : RtlControlFlowGraph{};
  }

  RtlControlFlowGraph InvertReload(const RtlControlFlowGraph& reload_cfg_x,
                                   const CompilationProfile& profile) const override {
    absl::StatusOr<RtlControlFlowGraph> res = lifter::InvertReload(reload_cfg_x, profile);
    return res.ok() ? *res : RtlControlFlowGraph{};
  }

  RtlControlFlowGraph InvertGlobalAlloc(const RtlControlFlowGraph& greg_cfg_x) const override {
    absl::StatusOr<RtlControlFlowGraph> res = lifter::InvertGlobalAlloc(greg_cfg_x);
    return res.ok() ? *res : RtlControlFlowGraph{};
  }

  RtlControlFlowGraph InvertGlobalAlloc(const RtlControlFlowGraph& greg_cfg_x,
                                        const CompilationProfile& profile) const override {
    absl::StatusOr<RtlControlFlowGraph> res = lifter::InvertGlobalAlloc(greg_cfg_x, profile);
    return res.ok() ? *res : RtlControlFlowGraph{};
  }
};

enum class MutationFamily : int {
  kM41LocalRenumberPerturb = 0,
  kM42PressureAndCallerSaveSpike = 1,
  kM43FrameAndEliminationOffsetPerturb = 2,
  kM44RegEquivAndSpillSlotReuse = 3,
  kM45PseudoAlphaRenameAndRefWeights = 4,
  kM46OptAndCallerSaveFlagSweep = 5,
};

constexpr int kNumMutationFamilies = 6;

std::string_view MutationFamilyName(MutationFamily fam) {
  switch (fam) {
    case MutationFamily::kM41LocalRenumberPerturb:
      return "M4_1_LocalRenumberPerturb";
    case MutationFamily::kM42PressureAndCallerSaveSpike:
      return "M4_2_PressureAndCallerSaveSpike";
    case MutationFamily::kM43FrameAndEliminationOffsetPerturb:
      return "M4_3_FrameAndEliminationOffsetPerturb";
    case MutationFamily::kM44RegEquivAndSpillSlotReuse:
      return "M4_4_RegEquivAndSpillSlotReuse";
    case MutationFamily::kM45PseudoAlphaRenameAndRefWeights:
      return "M4_5_PseudoAlphaRenameAndRefWeights";
    case MutationFamily::kM46OptAndCallerSaveFlagSweep:
      return "M4_6_OptAndCallerSaveFlagSweep";
  }
  return "Unknown";
}

// =============================================================================
// 1. Seed Pool: 20 Clean-Room ANSI C89 Micro-Kernels + 150 Stratified Corpus
// =============================================================================

const std::vector<RoundTripTestCase>& GetSyntheticMicroKernels() {
  static const auto* const k_kernels = new std::vector<RoundTripTestCase>{
      // 01: Multi-block high GPR pressure forcing `global_alloc` `SI` spills.
      {
          .test_name = "Mk01MultiBlockSiGlobalSpill",
          .function_name = "Mk01MultiBlockSiGlobalSpill",
          .original_c = R"(
s32 Mk01MultiBlockSiGlobalSpill(const s32* p, s32 n) {
    s32 v0 = p[0] + 1, v1 = p[1] + 2, v2 = p[2] + 3, v3 = p[3] + 4;
    s32 v4 = p[4] + 5, v5 = p[5] + 6, v6 = p[6] + 7, v7 = p[7] + 8;
    s32 v8 = p[8] + 9, v9 = p[9] + 10, v10 = p[10] + 11, v11 = p[11] + 12;
    s32 v12 = p[12] + 13, v13 = p[13] + 14;
    s32 i;
    for (i = 0; i < n; ++i) {
        s32 x = p[i];
        v0 += x; v1 ^= v0; v2 += v1; v3 -= v2;
        v4 ^= v3; v5 += v4; v6 -= v5; v7 ^= v6;
        v8 += v7; v9 -= v8; v10 ^= v9; v11 += v10;
        v12 -= v11; v13 ^= v12;
    }
    return v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 02: Multi-block `SF`/`DF` FPR pressure forcing FP spills & reloads.
      {
          .test_name = "Mk02MultiBlockSfDfGlobalSpill",
          .function_name = "Mk02MultiBlockSfDfGlobalSpill",
          .original_c = R"(
f64 Mk02MultiBlockSfDfGlobalSpill(const f32* fs, const f64* ds, s32 n) {
    f32 f0 = fs[0], f1 = fs[1], f2 = fs[2], f3 = fs[3];
    f32 f4 = fs[4], f5 = fs[5];
    f64 d0 = ds[0], d1 = ds[1], d2 = ds[2], d3 = ds[3];
    f64 d4 = ds[4], d5 = ds[5], d6 = ds[6];
    s32 i;
    for (i = 0; i < n; ++i) {
        f0 += f1; f1 *= fs[i]; f2 -= f3; f3 += f4; f4 -= f5; f5 += f0;
        d0 += d1; d1 -= d2; d2 += d3; d3 -= d4; d4 += d5; d5 -= d6; d6 += ds[i];
    }
    return (f64)(f0 + f1 + f2 + f3 + f4 + f5) + d0 + d1 + d2 + d3 + d4 + d5 + d6;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 03: Multi-block `DI` 64-bit pressure (`adddi3`/`subdi3` + spills).
      {
          .test_name = "Mk03MultiBlockDiGlobalSpill",
          .function_name = "Mk03MultiBlockDiGlobalSpill",
          .original_c = R"(
s64 Mk03MultiBlockDiGlobalSpill(const s64* a, s32 n) {
    s64 x0 = a[0], x1 = a[1], x2 = a[2], x3 = a[3];
    s64 x4 = a[4], x5 = a[5], x6 = a[6];
    s32 i;
    for (i = 0; i < n; ++i) {
        s64 cur = a[i];
        x0 += cur; x1 -= x0; x2 ^= x1;
        x3 += x2; x4 -= x3; x5 ^= x4; x6 += x5;
    }
    return x0 + x1 + x2 + x3 + x4 + x5 + x6;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 04: `caller-save.c` multi-call saves across mixed `SI`/`SF`/`DF`/`DI`.
      {
          .test_name = "Mk04CallerSaveMultiCallMixed",
          .function_name = "Mk04CallerSaveMultiCallMixed",
          .original_c = R"(
extern s32 ExtMix04(s32 x, f32 f, f64 d);
f64 Mk04CallerSaveMultiCallMixed(const s32* p, f32 fa, f64 da, s32 n) {
    s32 a0 = p[0], a1 = p[1], a2 = p[2], a3 = p[3];
    s32 a4 = p[4], a5 = p[5], a6 = p[6], a7 = p[7];
    s32 a8 = p[8], a9 = p[9];
    f32 fb = fa + 1.5f;
    f64 db = da * 2.5;
    s64 w = ((s64)a0 << 32) | (u32)a1;
    s32 i;
    for (i = 0; i < n; ++i) {
        s32 r = ExtMix04(a0 + a1 + i, fa, da);
        s32 r2 = ExtMix04(r ^ a2, fb, db);
        a3 += r; a4 ^= r2; a5 += a6; a7 -= a8; a9 ^= a3;
        w += (s64)r2;
    }
    return db + (f64)fb + (f64)(a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + (s32)w);
}
)",
          .options = {.c_flags = {"-O2", "-fcaller-saves"}},
      },
      // 05: Multi-call pressure with `-fno-caller-saves` (forces spills instead of saves).
      {
          .test_name = "Mk05NoCallerSavesMultiCall",
          .function_name = "Mk05NoCallerSavesMultiCall",
          .original_c = R"(
extern s32 ExtCall05(s32 x);
s32 Mk05NoCallerSavesMultiCall(const s32* p, s32 n) {
    s32 s0 = p[0], s1 = p[1], s2 = p[2], s3 = p[3];
    s32 s4 = p[4], s5 = p[5], s6 = p[6], s7 = p[7];
    s32 s8 = p[8], s9 = p[9];
    s32 i;
    for (i = 0; i < n; ++i) {
        s32 r = ExtCall05(s0 + i);
        s1 += r; s2 ^= r; s3 += s4; s5 -= s6; s7 ^= s8; s9 += s1;
    }
    return s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7 + s8 + s9;
}
)",
          .options = {.c_flags = {"-O2", "-fno-caller-saves"}},
      },
      // 06: > 32KB `INITIAL_ELIMINATION_OFFSET` large frame + spills + call.
      {
          .test_name = "Mk06LargeFrameOver32Kb",
          .function_name = "Mk06LargeFrameOver32Kb",
          .original_c = R"(
extern s32 ExtTouch06(s32* buf, s32 n);
s32 Mk06LargeFrameOver32Kb(s32 a, s32 b, s32 c, s32 d, s32 e, s32 f) {
    s32 big_buf[8400];
    big_buf[0] = a + e;
    big_buf[4096] = b + f;
    big_buf[8399] = c ^ d;
    return ExtTouch06(big_buf, 8400) + big_buf[0] + big_buf[8399] + e + f;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 07: `frame_pointer_needed` (`-fno-omit-frame-pointer`) + spills + calls.
      {
          .test_name = "Mk07FramePointerNeededSpills",
          .function_name = "Mk07FramePointerNeededSpills",
          .original_c = R"(
extern s32 ExtFp07(s32* p, s32 x);
s32 Mk07FramePointerNeededSpills(s32 a, s32 b, s32 c, s32 d, s32 e) {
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
      // 08: Large > 32KB frame combined with `-fno-omit-frame-pointer`.
      {
          .test_name = "Mk08LargeFrameWithFramePointer",
          .function_name = "Mk08LargeFrameWithFramePointer",
          .original_c = R"(
extern s32 ExtFp08(s32* p);
s32 Mk08LargeFrameWithFramePointer(s32 a, s32 b, s32 c, s32 d, s32 e, s32 f) {
    s32 buf[8300];
    buf[0] = a + b;
    buf[8299] = c + d + e + f;
    return ExtFp08(buf) + buf[0] + buf[8299] + e - f;
}
)",
          .options = {.c_flags = {"-O2", "-fno-omit-frame-pointer"}},
      },
      // 09: Spilled `REG_EQUIV (const_int)` pseudos under high pressure across calls.
      {
          .test_name = "Mk09RegEquivConstSpill",
          .function_name = "Mk09RegEquivConstSpill",
          .original_c = R"(
extern s32 ExtEq09(s32 a, s32 b);
s32 Mk09RegEquivConstSpill(const s32* p, s32 cond) {
    s32 k0 = 0x123456;
    s32 k1 = 0x765432;
    s32 v0 = p[0], v1 = p[1], v2 = p[2], v3 = p[3];
    s32 v4 = p[4], v5 = p[5], v6 = p[6], v7 = p[7];
    s32 v8 = p[8], v9 = p[9];
    s32 r = ExtEq09(v0 + k0, v1 + k1);
    if (cond > 0) {
        r += k0 ^ v2;
    } else {
        r += k1 ^ v3;
    }
    return r + v4 + v5 + v6 + v7 + v8 + v9 + k0 + k1;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 10: Spilled `REG_EQUIV (MEM)` incoming stack parameters (8 args).
      {
          .test_name = "Mk10RegEquivMemStackArgsSpill",
          .function_name = "Mk10RegEquivMemStackArgsSpill",
          .original_c = R"(
extern s32 ExtEq10(s32 x);
s32 Mk10RegEquivMemStackArgsSpill(s32 a, s32 b, s32 c, s32 d,
                                  s32 e, s32 f, s32 g, s32 h) {
    s32 t0 = a + 1, t1 = b + 2, t2 = c + 3, t3 = d + 4;
    s32 t4 = a ^ b, t5 = c ^ d, t6 = a - c, t7 = b - d;
    s32 r = ExtEq10(t0 + t1);
    if (r > 0) {
        return r + t0 + t1 + t2 + t3 + t4 + t5 + t6 + t7 + e + f + g + h;
    }
    return t0 - t7 + e * 3 + f * 5 + g * 7 + h;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 11: Disjoint high-pressure live webs triggering `alter_reg` spill-slot sharing.
      {
          .test_name = "Mk11DisjointWebsSpillSlotShare",
          .function_name = "Mk11DisjointWebsSpillSlotShare",
          .original_c = R"(
extern s32 ExtPhase11(s32 x);
s32 Mk11DisjointWebsSpillSlotShare(const s32* p, s32* out) {
    s32 res = 0;
    {
        s32 a0 = p[0], a1 = p[1], a2 = p[2], a3 = p[3];
        s32 a4 = p[4], a5 = p[5], a6 = p[6], a7 = p[7];
        s32 a8 = p[8], a9 = p[9], a10 = p[10], a11 = p[11];
        res += ExtPhase11(a0 + a1);
        out[0] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11;
    }
    {
        s32 b0 = p[12], b1 = p[13], b2 = p[14], b3 = p[15];
        s32 b4 = p[16], b5 = p[17], b6 = p[18], b7 = p[19];
        s32 b8 = p[20], b9 = p[21], b10 = p[22], b11 = p[23];
        res += ExtPhase11(b0 ^ b1);
        out[1] = b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7 + b8 + b9 + b10 + b11;
    }
    return res + out[0] + out[1];
}
)",
          .options = {.c_flags = {"-O2", "-fno-caller-saves"}},
      },
      // 12: Cross-bank FPR<->GPR secondary memory & `SUBREG` reloads.
      {
          .test_name = "Mk12CrossBankFprGprAndSubreg",
          .function_name = "Mk12CrossBankFprGprAndSubreg",
          .original_c = R"(
union PunF32 { f32 f; u32 u; };
union PunF64 { f64 d; u64 u; };
u32 Mk12CrossBankFprGprAndSubreg(f32 a, f64 b, s32 cond) {
    union PunF32 pf;
    union PunF64 pd;
    u32 hi;
    u32 lo;
    pf.f = a + 1.25f;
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
      // 13: `match_scratch` `smulsi3_highpart` across blocks under pressure.
      {
          .test_name = "Mk13MatchScratchSmulHighpart",
          .function_name = "Mk13MatchScratchSmulHighpart",
          .original_c = R"(
s32 Mk13MatchScratchSmulHighpart(const s32* p, s32 n) {
    s32 acc = 0;
    s32 i;
    for (i = 0; i < n; ++i) {
        s32 x = p[i];
        acc += (x / 7) + (x / 11) + (x / 13);
    }
    return acc;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 14: `match_scratch` `divmodsi4` / `udivmodsi4` + `HI`/`LO` reloads.
      {
          .test_name = "Mk14MatchScratchDivmodsi4",
          .function_name = "Mk14MatchScratchDivmodsi4",
          .original_c = R"(
s32 Mk14MatchScratchDivmodsi4(s32 a, s32 b, u32 c, u32 d, s32 cond) {
    s32 q = a / b;
    s32 r = a % b;
    u32 uq = c / d;
    u32 ur = c % d;
    if (cond > 0) {
        return (q + r) ^ (s32)(uq - ur);
    }
    return (q - r) + (s32)(uq ^ ur);
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 15: `match_scratch` `mulsidi3_internal` + `mulsi3_internal` (plus
      // `ffssi2` injected at the RTL level in `M4_2`).
      {
          .test_name = "Mk15MatchScratchMulAndWideMul",
          .function_name = "Mk15MatchScratchMulAndWideMul",
          .original_c = R"(
s64 Mk15MatchScratchMulAndWideMul(s32 a, s32 b, s32 c) {
    s64 w0 = (s64)a * (s64)b;
    s64 w1 = (s64)(a ^ c) * (s64)(b + 5);
    s32 p0 = a * (c + 3);
    s32 p1 = b * (c - 7);
    return w0 + w1 + (s64)(p0 ^ p1);
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 16: `match_scratch` `movstrsi_internal` 4-scratch block copy with live state.
      {
          .test_name = "Mk16MatchScratchMovstrsi",
          .function_name = "Mk16MatchScratchMovstrsi",
          .original_c = R"(
struct Blk16 { s32 words[8]; };
s32 Mk16MatchScratchMovstrsi(struct Blk16* dst, const struct Blk16* src, s32 cond) {
    s32 s0 = src->words[0], s1 = src->words[7];
    if (cond > 0) {
        *dst = *src;
    }
    return dst->words[3] + s0 + s1;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 17: `-O0` (`stupid_life_analysis` + `reload(..., global=0)`).
      {
          .test_name = "Mk17O0StupidLifeAnalysis",
          .function_name = "Mk17O0StupidLifeAnalysis",
          .original_c = R"(
extern s32 ExtO017(s32 x);
s32 Mk17O0StupidLifeAnalysis(s32 a, s32 b, f32 x) {
    s32 t = a + b;
    f32 y = x * 2.0f + 1.0f;
    if (t > 0) {
        t += ExtO017(t);
    }
    return t + (s32)y;
}
)",
          .options = {.c_flags = {"-O0"}},
      },
      // 18: `-O1 -mips1` multi-block pressure with `f64`, `s64`, and calls.
      {
          .test_name = "Mk18O1Mips1MultiBlockSpill",
          .function_name = "Mk18O1Mips1MultiBlockSpill",
          .original_c = R"(
extern f64 ExtO118(f64 v, s32 k);
f64 Mk18O1Mips1MultiBlockSpill(const s32* p, f64 x, f64 y, s32 n) {
    s64 acc = (s64)p[0] + (s64)p[1];
    f64 d = x + y;
    s32 i;
    for (i = 0; i < n; ++i) {
        d += ExtO118(d * 0.5, p[i] + i);
        acc += (s64)p[i];
    }
    return d + (f64)(s32)acc;
}
)",
          .options = {.c_flags = {"-O1", "-mips1"}},
      },
      // 19: `-O3 -mips2 -fcaller-saves` switch + FP arithmetic + calls.
      {
          .test_name = "Mk19O3Mips2CallerSavesSwitch",
          .function_name = "Mk19O3Mips2CallerSavesSwitch",
          .original_c = R"(
extern f64 ExtSw19(s32 op, f64 v);
f64 Mk19O3Mips2CallerSavesSwitch(s32 op, f64 a, f64 b, s32 k) {
    f64 r = a * b;
    switch (op) {
        case 0: r += ExtSw19(k, a); break;
        case 1: r -= ExtSw19(k + 1, b); break;
        case 2: r *= a + 1.0; break;
        case 3: r /= (b + 2.0); break;
        case 4: r += (f64)(k ^ 0x55); break;
        default: r -= a - b; break;
    }
    return r + a + b;
}
)",
          .options = {.c_flags = {"-O3", "-mips2", "-fcaller-saves"}},
      },
      // 20: `-O2 -mips1 -fcaller-saves` large outgoing call args (>= 24 bytes) + spills.
      {
          .test_name = "Mk20O2Mips1LargeOutgoingArgs",
          .function_name = "Mk20O2Mips1LargeOutgoingArgs",
          .original_c = R"(
extern s32 ExtSix20(s32 a, s32 b, s32 c, s32 d, s32 e, s32 f);
s32 Mk20O2Mips1LargeOutgoingArgs(const s32* p, s32 n) {
    s32 local[8];
    s32 s0 = p[0], s1 = p[1], s2 = p[2], s3 = p[3];
    s32 s4 = p[4], s5 = p[5], s6 = p[6], s7 = p[7];
    s32 acc = 0;
    s32 i;
    local[0] = s0; local[7] = s7;
    for (i = 0; i < n; ++i) {
        acc += ExtSix20(s0 + i, s1, s2, s3, s4 ^ i, s5 + s6);
        s0 += 1;
        s7 ^= acc;
    }
    return acc + local[0] + local[7] + s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7;
}
)",
          .options = {.c_flags = {"-O2", "-mips1", "-fcaller-saves"}},
      },
  };
  return *k_kernels;
}

const std::vector<size_t>& GetCachedStratifiedCorpusIndices() {
  static const auto* const k_indices =
      new std::vector<size_t>(GetStratifiedCorpusCaseIndices(kNumStratifiedCorpusSeeds));
  return *k_indices;
}

struct CachedStage4Seed {
  std::string name;
  CompilationProfile base_profile;
  RtlControlFlowGraph lreg_pre;
  bool valid = false;
};

int OptLevelFromFlags(const std::vector<std::string>& c_flags) {
  for (const std::string& f : c_flags) {
    if (f == "-O0") return 0;
    if (f == "-O1") return 1;
    if (f == "-O2") return 2;
    if (f == "-O3") return 3;
  }
  return 2;
}

const CachedStage4Seed& GetCachedStage4Seed(int pool_idx, GccContext* trace_ctx,
                                            FunctionHooks* trace_hooks) {
  static auto* const k_cache = new absl::btree_map<int, CachedStage4Seed>();
  if (auto it = k_cache->find(pool_idx); it != k_cache->end()) {
    return it->second;
  }

  FunctionCompilationTrace live_trace;
  const FunctionCompilationTrace* trace_ptr = nullptr;
  std::string seed_name;
  if (pool_idx < kNumMicroKernels) {
    const RoundTripTestCase& tc = GetSyntheticMicroKernels()[static_cast<size_t>(pool_idx)];
    seed_name = tc.test_name;
    trace_ctx->BeginFunction("fuzz_stage4_seed");
    trace_hooks->ApplyCompilationProfile(
        {OptLevelFromFlags(tc.options.c_flags), tc.options.c_flags, {}});
    regclass_init();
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
      CachedStage4Seed invalid;
      invalid.name = std::move(seed_name);
      auto [it, _] = k_cache->emplace(pool_idx, std::move(invalid));
      return it->second;
    }
    trace_ptr = *cached_trace;
  }
  const FunctionCompilationTrace& trace = *trace_ptr;

  CachedStage4Seed snap;
  snap.name = std::move(seed_name);
  snap.base_profile = trace.stage0_input.profile;

  for (const SubfunctionBoundarySnapshot& s : trace.subfunction_snapshots) {
    if (s.subfunction_id == SubfunctionId::kGlobalAlloc) {
      snap.lreg_pre = s.pre_state;
      break;
    }
  }
  if (snap.lreg_pre.rpo_blocks.empty()) {
    if (auto it = trace.pass_snapshots.find(RtlPassKind::kLreg); it != trace.pass_snapshots.end()) {
      snap.lreg_pre = it->second;
    }
  }
  snap.lreg_pre.pass = RtlPassKind::kLreg;
  if (snap.base_profile.optimize_level <= 0) {
    snap.lreg_pre.sideband.reg_renumber.clear();
  }
  snap.valid = !snap.lreg_pre.rpo_blocks.empty();
  auto [it, _] = k_cache->emplace(pool_idx, std::move(snap));
  return it->second;
}

// =============================================================================
// 2. Deterministic Seed Plan (`seed = 0..599`, `std::mt19937_64`)
// =============================================================================

struct SeedPlan {
  int seed = 0;
  int pool_idx = 0;  // `[0, 20)` micro-kernel, `[20, 170)` stratified corpus
  std::vector<MutationFamily> families;
};

SeedPlan BuildSeedPlan(int seed) {
  SeedPlan plan;
  plan.seed = seed;
  std::mt19937_64 rng(kStage4Salt + static_cast<uint64_t>(seed));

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

  // Canonical composition order: flag sweep (`M4_6`) -> frame/elimination
  // (`M4_3`) -> pressure/caller-save (`M4_2`) -> equiv/spill-reuse (`M4_4`) ->
  // local renumber (`M4_1`) -> alpha-rename & `reg_n_refs` weights (`M4_5`).
  static constexpr MutationFamily kCompositionOrder[kNumMutationFamilies] = {
      MutationFamily::kM46OptAndCallerSaveFlagSweep,
      MutationFamily::kM43FrameAndEliminationOffsetPerturb,
      MutationFamily::kM42PressureAndCallerSaveSpike,
      MutationFamily::kM44RegEquivAndSpillSlotReuse,
      MutationFamily::kM41LocalRenumberPerturb,
      MutationFamily::kM45PseudoAlphaRenameAndRefWeights,
  };
  for (MutationFamily fam : kCompositionOrder) {
    if (selected.contains(static_cast<int>(fam))) {
      plan.families.push_back(fam);
    }
  }
  return plan;
}

// =============================================================================
// 3. Stage 4 Safe Insertion, Frame, Liveness, & Pattern Inspection Helpers
// =============================================================================

bool IsBlockJumpOrTerminator(const RtlExpr& pat) {
  if (pat.op == RtlOp::kReturn || pat.op == RtlOp::kBarrier || pat.op == RtlOp::kAddrVec ||
      pat.op == RtlOp::kAddrDiffVec) {
    return true;
  }
  if (pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.children[0].op == RtlOp::kPc) {
    return true;
  }
  if (pat.op == RtlOp::kParallel) {
    for (const RtlExpr& ch : pat.children) {
      if (ch.op == RtlOp::kSet && ch.children.size() == 2 && ch.children[0].op == RtlOp::kPc) {
        return true;
      }
      if (ch.op == RtlOp::kReturn) {
        return true;
      }
    }
  }
  return false;
}

bool IsEntryParamCopy(const RtlExpr& pat) {
  if (pat.op != RtlOp::kSet || pat.children.size() != 2) {
    return false;
  }
  const RtlExpr& dst = pat.children[0];
  const RtlExpr& src = pat.children[1];
  if (!dst.IsReg() || dst.IsArgPointerReg() || dst.RegNo() < kFirstPseudoRegister) {
    return false;
  }
  if (src.IsReg() && !src.IsArgPointerReg()) {
    const int sr = src.RegNo();
    return (sr >= 4 && sr <= 7) || (sr >= 44 && sr <= 47);
  }
  return false;
}

std::optional<size_t> FindSafeInsertionIndex(const RtlBasicBlock& blk, size_t block_idx,
                                             std::mt19937_64* rng) {
  const size_t n = blk.instructions.size();
  size_t lo = 0;
  if (block_idx == 0) {
    while (lo < n) {
      if (ParseRtlLoopNoteKind(blk.instructions[lo]).has_value()) {
        break;
      }
      auto pn = ParsePatternAndNotes(blk.instructions[lo]);
      if (!pn.ok()) {
        ++lo;
        continue;
      }
      if (pn->pattern.op == RtlOp::kNote || pn->pattern.op == RtlOp::kCodeLabel ||
          IsEntryParamCopy(pn->pattern)) {
        ++lo;
      } else {
        break;
      }
    }
  }

  size_t hi = n;
  while (hi > lo) {
    if (ParseRtlLoopNoteKind(blk.instructions[hi - 1]).has_value()) {
      break;
    }
    auto pn = ParsePatternAndNotes(blk.instructions[hi - 1]);
    if (!pn.ok()) {
      break;
    }
    const RtlExpr& pat = pn->pattern;
    if (IsBlockJumpOrTerminator(pat) || pat.op == RtlOp::kUse) {
      --hi;
    } else {
      break;
    }
  }

  while (hi > lo) {
    auto pn_prev = ParsePatternAndNotes(blk.instructions[hi - 1]);
    if (pn_prev.ok() && pn_prev->pattern.op == RtlOp::kSet &&
        pn_prev->pattern.children.size() == 2 && pn_prev->pattern.children[0].IsReg() &&
        pn_prev->pattern.children[0].flags.integrated) {
      --hi;
    } else {
      break;
    }
  }

  int libcall_depth = 0;
  std::vector<size_t> candidates;
  for (size_t idx = lo; idx <= hi; ++idx) {
    bool splits_call_arg_group = false;
    if (idx > lo && idx < n) {
      auto prev_pn = ParsePatternAndNotes(blk.instructions[idx - 1]);
      if (prev_pn.ok() &&
          (prev_pn->pattern.op == RtlOp::kUse || prev_pn->pattern.op == RtlOp::kClobber)) {
        splits_call_arg_group = true;
      }
    }
    if (idx < n) {
      auto cur_pn = ParsePatternAndNotes(blk.instructions[idx]);
      if (cur_pn.ok() && cur_pn->pattern.IsCallPattern() && idx > lo) {
        splits_call_arg_group = true;
      }
    }
    if (libcall_depth == 0 && !splits_call_arg_group) {
      candidates.push_back(idx);
    }
    if (idx < hi) {
      auto pn = ParsePatternAndNotes(blk.instructions[idx]);
      if (pn.ok()) {
        for (const RtlRegNote& note : pn->reg_notes) {
          if (note.kind == RtlMachineMode::kRegLibcall) ++libcall_depth;
          if (note.kind == RtlMachineMode::kRegRetval && libcall_depth > 0) --libcall_depth;
        }
      }
    }
  }
  if (candidates.empty()) {
    return std::nullopt;
  }
  return candidates[(*rng)() % candidates.size()];
}

std::optional<std::pair<size_t, size_t>> PickSafeBlockAndPos(const RtlControlFlowGraph& cfg,
                                                             std::mt19937_64* rng) {
  std::vector<std::pair<size_t, size_t>> opts;
  for (size_t b = 0; b < cfg.rpo_blocks.size(); ++b) {
    if (auto pos = FindSafeInsertionIndex(cfg.rpo_blocks[b], b, rng); pos.has_value()) {
      opts.emplace_back(b, *pos);
    }
  }
  if (opts.empty()) {
    return std::nullopt;
  }
  return opts[(*rng)() % opts.size()];
}

absl::btree_set<size_t> CollectReachableBlocks(const RtlControlFlowGraph& cfg) {
  absl::btree_set<size_t> visited;
  if (cfg.rpo_blocks.empty()) {
    return visited;
  }
  std::queue<size_t> q;
  visited.insert(0);
  q.push(0);
  while (!q.empty()) {
    const size_t cur = q.front();
    q.pop();
    for (size_t succ : cfg.rpo_blocks[cur].successors) {
      if (succ < cfg.rpo_blocks.size() && visited.insert(succ).second) {
        q.push(succ);
      }
    }
  }
  return visited;
}

bool CfgCallsAlloca(const RtlControlFlowGraph& cfg) {
  int neg_const_sp_adjusts = 0;
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& raw : blk.instructions) {
      auto pn = ParsePatternAndNotes(raw);
      if (!pn.ok()) {
        continue;
      }
      bool found_alloca = false;
      pn->pattern.Visit([&](const RtlExpr& e) {
        if (e.IsReg() && !e.IsArgPointerReg() && e.RegNo() == kMipsFirstVirtualRegister + 2) {
          found_alloca = true;
        }
        if (e.op == RtlOp::kSet && e.children.size() == 2 && e.children[0].IsHardReg() &&
            e.children[0].RegNo() == 29 &&
            (e.children[1].op == RtlOp::kPlus || e.children[1].op == RtlOp::kMinus) &&
            e.children[1].children.size() == 2 && e.children[1].children[0].IsHardReg() &&
            e.children[1].children[0].RegNo() == 29) {
          const RtlExpr& op1 = e.children[1].children[1];
          if (!op1.IsConstInt() && (!op1.IsHardReg() || op1.RegNo() != 12)) {
            found_alloca = true;
          } else if (cfg.sideband.frame_pointer_needed && op1.IsConstInt() &&
                     ((e.children[1].op == RtlOp::kPlus && op1.int_val < 0) ||
                      (e.children[1].op == RtlOp::kMinus && op1.int_val > 0))) {
            ++neg_const_sp_adjusts;
            if (neg_const_sp_adjusts > 1) {
              found_alloca = true;
            }
          }
        }
      });
      if (found_alloca) {
        return true;
      }
    }
  }
  return false;
}

// Recomputes Stage 4 `.08.lreg` liveness while preserving legal `reg_renumber`
// entries (pruning any pseudo that is dead, conflicts with `$fp`, or crosses a
// call in a call-used hard reg when `-fno-caller-saves` is active).
void RefreshStage4Liveness(RtlControlFlowGraph* cfg, const CompilationProfile& profile) {
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(profile));
  if (profile.optimize_level <= 0) {
    cfg->sideband.reg_renumber.clear();
    cfg->sideband.basic_block_live_at_start.clear();
    cfg->sideband.reg_n_refs.clear();
    cfg->sideband.reg_n_sets.clear();
    cfg->sideband.reg_n_deaths.clear();
    cfg->sideband.reg_live_length.clear();
    cfg->sideband.reg_n_calls_crossed.clear();
    for (RtlBasicBlock& blk : cfg->rpo_blocks) {
      bool changed = false;
      for (size_t i = 0; i < blk.instructions.size(); ++i) {
        if (ParseRtlLoopNoteKind(blk.instructions[i]).has_value()) {
          continue;
        }
        auto pn = ParsePatternAndNotes(blk.instructions[i]);
        if (!pn.ok() || pn->reg_notes.empty()) {
          continue;
        }
        std::vector<RtlRegNote> kept;
        for (RtlRegNote& note : pn->reg_notes) {
          if (note.kind != RtlMachineMode::kRegDead && note.kind != RtlMachineMode::kRegUnused) {
            kept.push_back(std::move(note));
          }
        }
        if (kept.size() != pn->reg_notes.size()) {
          pn->reg_notes = std::move(kept);
          blk.instructions[i] = FormatPn(*pn);
          changed = true;
        }
      }
      if (changed) {
        blk.SyncRtlInsnsFromInstructions();
      }
    }
    cfg->sideband.max_regno = std::max(cfg->sideband.max_regno, NextFreshPseudo(*cfg));
    return;
  }

  absl::btree_map<int, int> saved_renumber;
  for (const auto& [p, hr] : cfg->sideband.reg_renumber) {
    if (p >= kFirstPseudoRegister && hr >= 0) {
      saved_renumber[p] = hr;
    }
  }
  RefreshLivenessPreservingMemDeadNotes(cfg, profile, /*reload_completed=*/false,
                                        /*update_reg_notes=*/true);

  const HardRegSet call_used = CallUsedRegSet(mips_cfg);
  const HardRegSet fixed = FixedRegSet(mips_cfg);
  const bool fp_reserved = cfg->sideband.frame_pointer_needed || !mips_cfg.omit_frame_pointer;
  cfg->sideband.reg_renumber.clear();
  for (const auto& [p, hr] : saved_renumber) {
    if (hr < 0 || hr >= kFirstPseudoRegister || fixed.TestBit(hr)) {
      continue;
    }
    if (fp_reserved && hr == kFramePointerRegnum) {
      continue;
    }
    const auto refs_it = cfg->sideband.reg_n_refs.find(p);
    if (refs_it == cfg->sideband.reg_n_refs.end() || refs_it->second <= 0) {
      continue;
    }
    const auto calls_it = cfg->sideband.reg_n_calls_crossed.find(p);
    const int calls = (calls_it != cfg->sideband.reg_n_calls_crossed.end()) ? calls_it->second : 0;
    if (calls > 0 && call_used.TestBit(hr) && !mips_cfg.caller_saves) {
      continue;
    }
    cfg->sideband.reg_renumber[p] = hr;
  }
}

struct LocalQtyGroup {
  std::vector<int> regs;
  std::vector<int> offsets;
};

// Collects all GCC 2.7.2 `local-alloc.c:1544-1565, 1722-1886` (`combine_regs` +
// `block_alloc`) coalesced pseudo quantities across all basic blocks of `cfg`.
std::vector<LocalQtyGroup> CollectLocalQtyGroups(const RtlControlFlowGraph& cfg,
                                                 const CompilationProfile& profile) {
  std::vector<LocalQtyGroup> groups;
  if (profile.optimize_level <= 0) {
    return groups;
  }
  RtlControlFlowGraph scratch = cfg;
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(profile));
  const MipsCfgRegAllocSummary summary = AnalyzeCfgForMipsRegAlloc(scratch, scratch, mips_cfg);
  for (size_t b = 0; b < scratch.rpo_blocks.size(); ++b) {
    auto model = BuildSingleBlockLocalAllocModel(
        b, &scratch, scratch, mips_cfg, summary.live_at_any_block_start, summary.pseudo_summaries,
        summary.pseudo_modes, summary.float_pseudo_reg_classes, /*bump_caller_saves_refs=*/false);
    if (!model.has_value()) {
      continue;
    }
    for (const LocalBlockQty& q : model->qtys) {
      if (q.first_reg < kFirstPseudoRegister || q.member_regs.empty()) {
        continue;
      }
      groups.push_back(LocalQtyGroup{.regs = q.member_regs, .offsets = q.member_offsets});
    }
  }
  return groups;
}

// Enforces `local-alloc.c:1544-1565, 1722-1886` quantity atomicity on `cfg->sideband.reg_renumber`:
// if a mutation cleared or shifted any member of a coalesced `LocalBlockQty`,
// erase the entire quantity from `reg_renumber` so `global_alloc` handles it atomically.
void EnforceLocalQtyAtomicityOnMutation(RtlControlFlowGraph* cfg,
                                        const CompilationProfile& profile) {
  if (profile.optimize_level <= 0 || cfg->sideband.reg_renumber.empty()) {
    return;
  }
  const std::vector<LocalQtyGroup> groups = CollectLocalQtyGroups(*cfg, profile);
  for (const LocalQtyGroup& grp : groups) {
    if (grp.regs.size() <= 1) {
      continue;
    }
    bool all_assigned = true;
    int base_hr = -1;
    for (size_t k = 0; k < grp.regs.size(); ++k) {
      const auto it = cfg->sideband.reg_renumber.find(grp.regs[k]);
      if (it == cfg->sideband.reg_renumber.end() || it->second < 0) {
        all_assigned = false;
        break;
      }
      const int cur_base = it->second - grp.offsets[k];
      if (k == 0) {
        base_hr = cur_base;
      } else if (cur_base != base_hr) {
        all_assigned = false;
        break;
      }
    }
    if (!all_assigned) {
      for (int p : grp.regs) {
        cfg->sideband.reg_renumber.erase(p);
      }
    }
  }
}

struct CfgGatedOps {
  bool has_opt_divmod = false;
  bool has_noopt_divmod = false;
  bool has_sqrt = false;
  bool has_mul_r4000 = false;
  bool has_mul_non_r4000 = false;
};

CfgGatedOps ScanCfgGatedOps(const RtlControlFlowGraph& cfg) {
  CfgGatedOps res;
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& raw : blk.instructions) {
      auto pn = ParsePatternAndNotes(raw);
      if (!pn.ok()) {
        continue;
      }
      const RtlExpr& pat = pn->pattern;
      pat.Visit([&](const RtlExpr& e) {
        if (e.op == RtlOp::kSqrt) {
          res.has_sqrt = true;
        }
      });
      if (pat.op == RtlOp::kParallel) {
        int divmod_sets = 0;
        int clobbers = 0;
        bool has_non_widening_mult = false;
        for (const RtlExpr& ch : pat.children) {
          if (ch.op == RtlOp::kClobber) {
            ++clobbers;
          }
          if (ch.op == RtlOp::kSet && ch.children.size() == 2) {
            const RtlOp sop = ch.children[1].op;
            if (sop == RtlOp::kDiv || sop == RtlOp::kMod || sop == RtlOp::kUdiv ||
                sop == RtlOp::kUmod) {
              ++divmod_sets;
            }
            if (sop == RtlOp::kMult && (ch.children[0].mode == RtlMachineMode::kSi ||
                                        (ch.children[0].mode == RtlMachineMode::kDi &&
                                         ch.children[1].children.size() == 2 &&
                                         ch.children[1].children[0].op != RtlOp::kSignExtend &&
                                         ch.children[1].children[0].op != RtlOp::kZeroExtend))) {
              has_non_widening_mult = true;
            }
          }
        }
        if (divmod_sets >= 2) {
          res.has_opt_divmod = true;
        } else if (divmod_sets == 1) {
          res.has_noopt_divmod = true;
        }
        if (has_non_widening_mult) {
          if (clobbers >= 3) {
            res.has_mul_r4000 = true;
          } else if (clobbers == 2) {
            res.has_mul_non_r4000 = true;
          }
        }
      }
    }
  }
  return res;
}

// Restores any post-`block_alloc` `(clobber (reg:M hr))` `match_scratch`
// clobbers back to `(clobber (scratch:M))` when sweeping to `-O0`.
void RestoreMatchScratchClobbersToScratch(RtlControlFlowGraph* cfg,
                                          const MipsTargetConfig& mips_cfg) {
  for (RtlBasicBlock& blk : cfg->rpo_blocks) {
    bool changed = false;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto pn = ParsePatternAndNotes(blk.instructions[i]);
      if (!pn.ok() || pn->pattern.op != RtlOp::kParallel ||
          !IsMipsMatchScratchParallel(pn->pattern)) {
        continue;
      }
      const std::vector<MipsMatchScratchSpec> specs =
          CollectMipsMatchScratchSpecs(pn->pattern, mips_cfg);
      bool insn_changed = false;
      for (const MipsMatchScratchSpec& sp : specs) {
        if (sp.allocated_hard_reg >= 0 && sp.parallel_child_idx < pn->pattern.children.size()) {
          RtlExpr& clob = pn->pattern.children[sp.parallel_child_idx];
          if (clob.op == RtlOp::kClobber && clob.children.size() == 1 &&
              clob.children[0].IsHardReg()) {
            RtlExpr scr;
            scr.op = RtlOp::kScratch;
            scr.mode = clob.children[0].mode;
            scr.raw_mode = clob.children[0].raw_mode;
            clob.children[0] = std::move(scr);
            insn_changed = true;
          }
        }
      }
      if (insn_changed) {
        blk.instructions[i] = FormatPn(*pn);
        changed = true;
      }
    }
    if (changed) {
      blk.SyncRtlInsnsFromInstructions();
    }
  }
}

// Returns true iff inserting a `CALL_INSN` at `(b, pos)` will not clobber any
// non-fixed call-used hard register live across `pos`.
bool IsCallInsertionSafeAt(const RtlControlFlowGraph& cfg, size_t b, size_t pos,
                           const CompilationProfile& profile) {
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(profile));
  const HardRegSet fixed = FixedRegSet(mips_cfg);
  const HardRegSet call_used = CallUsedRegSet(mips_cfg);
  auto is_clobbered_hard = [&](int r) {
    return r >= 0 && r < kFirstPseudoRegister && !fixed.TestBit(r) && call_used.TestBit(r);
  };

  if (profile.optimize_level > 0 && cfg.sideband.basic_block_live_at_start.empty()) {
    return false;
  }

  HardRegSet live;
  if (auto it = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(b));
      it != cfg.sideband.basic_block_live_at_start.end()) {
    for (int r : it->second) {
      if (is_clobbered_hard(r)) {
        live.SetBit(r);
      }
    }
  }

  const RtlBasicBlock& blk = cfg.rpo_blocks[b];
  for (size_t i = 0; i < pos && i < blk.instructions.size(); ++i) {
    auto pn = ParsePatternAndNotes(blk.instructions[i]);
    if (!pn.ok()) {
      continue;
    }
    if (pn->pattern.IsCallPattern()) {
      live.Clear();
    }
    for (const RtlRegNote& note : pn->reg_notes) {
      if (note.kind == RtlMachineMode::kRegDead && note.datum.IsReg() &&
          !note.datum.IsArgPointerReg() && note.datum.RegNo() < kFirstPseudoRegister) {
        const int r = note.datum.RegNo();
        const int nregs = HardRegnoNregs(r, {note.datum.mode, note.datum.raw_mode}, mips_cfg);
        for (int k = 0; k < nregs && r + k < kFirstPseudoRegister; ++k) {
          live.ClearBit(r + k);
        }
      }
    }
    NoteStores(pn->pattern, [&](const RtlExpr& dest, const RtlExpr& /*setter*/) {
      if (dest.IsReg() && !dest.IsArgPointerReg() && dest.RegNo() < kFirstPseudoRegister) {
        const int r = dest.RegNo();
        const int nregs = HardRegnoNregs(r, {dest.mode, dest.raw_mode}, mips_cfg);
        for (int k = 0; k < nregs && r + k < kFirstPseudoRegister; ++k) {
          if (is_clobbered_hard(r + k)) {
            live.SetBit(r + k);
          }
        }
      }
    });
    for (const RtlRegNote& note : pn->reg_notes) {
      if (note.kind == RtlMachineMode::kRegUnused && note.datum.IsReg() &&
          !note.datum.IsArgPointerReg() && note.datum.RegNo() < kFirstPseudoRegister) {
        const int r = note.datum.RegNo();
        const int nregs = HardRegnoNregs(r, {note.datum.mode, note.datum.raw_mode}, mips_cfg);
        for (int k = 0; k < nregs && r + k < kFirstPseudoRegister; ++k) {
          live.ClearBit(r + k);
        }
      }
    }
  }
  return live.IsEmpty();
}

// Repairs `.08.lreg` post-`local_alloc` in-image invariants after a mutator
// inserts non-const `CALL_INSN`s and refreshes liveness:
//  1. Clears `call_used` `reg_renumber` entries on pseudos that now cross a
//     call (`reg_n_calls_crossed > 0`), handing them to `global_alloc`.
//  2. Strips mutable (`!RTX_UNCHANGING_P`, non-`argp`) `REG_EQUIV (MEM)` notes
//     on pseudos that now cross a call (`local-alloc.c:583-585`,
//     `validate_equiv_mem`), preserving `const_int`/`const_double`/`mem/u` and
//     `assign_parms` incoming-arg (`argp + off`, `function.c:3803-3835`) notes.
void RepairPostCallInsertionInImageInvariants(RtlControlFlowGraph* cfg,
                                              const MipsTargetConfig& mips_cfg) {
  const HardRegSet call_used = CallUsedRegSet(mips_cfg);
  std::vector<int> to_clear;
  for (const auto& [p, hr] : cfg->sideband.reg_renumber) {
    if (hr >= 0 && call_used.TestBit(hr)) {
      const auto cit = cfg->sideband.reg_n_calls_crossed.find(p);
      if (cit != cfg->sideband.reg_n_calls_crossed.end() && cit->second > 0) {
        to_clear.push_back(p);
      }
    }
  }
  for (int p : to_clear) {
    cfg->sideband.reg_renumber.erase(p);
  }

  auto is_argp_mem = [](const RtlExpr& mem) {
    if (mem.op != RtlOp::kMem || mem.children.size() != 1) {
      return false;
    }
    const RtlExpr& addr = mem.children[0];
    return addr.IsArgPointerReg() ||
           (addr.op == RtlOp::kPlus && addr.children.size() == 2 &&
            addr.children[0].IsArgPointerReg() && addr.children[1].IsConstInt());
  };
  auto single_set_pseudo = [](const RtlExpr& pat) -> int {
    if (pat.op == RtlOp::kSet && pat.children.size() == 2 && pat.children[0].IsPseudoReg()) {
      return pat.children[0].RegNo();
    }
    if (pat.op == RtlOp::kParallel) {
      int dst_p = -1;
      for (const RtlExpr& ch : pat.children) {
        if (ch.op == RtlOp::kSet && ch.children.size() == 2) {
          if (dst_p >= 0 || !ch.children[0].IsPseudoReg()) {
            return -1;
          }
          dst_p = ch.children[0].RegNo();
        }
      }
      return dst_p;
    }
    return -1;
  };

  for (RtlBasicBlock& blk : cfg->rpo_blocks) {
    bool changed = false;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      if (ParseRtlLoopNoteKind(blk.instructions[i]).has_value()) {
        continue;
      }
      auto pn = ParsePatternAndNotes(blk.instructions[i]);
      if (!pn.ok() || pn->reg_notes.empty()) {
        continue;
      }
      const int dst_p = single_set_pseudo(pn->pattern);
      if (dst_p < kFirstPseudoRegister) {
        continue;
      }
      const auto cit = cfg->sideband.reg_n_calls_crossed.find(dst_p);
      if (cit == cfg->sideband.reg_n_calls_crossed.end() || cit->second <= 0) {
        continue;
      }
      std::vector<RtlRegNote> kept;
      kept.reserve(pn->reg_notes.size());
      for (RtlRegNote& note : pn->reg_notes) {
        const bool is_mutable_non_argp_mem_equiv =
            note.kind == RtlMachineMode::kRegEquiv && note.datum.op == RtlOp::kMem &&
            !note.datum.flags.unchanging && !is_argp_mem(note.datum);
        if (!is_mutable_non_argp_mem_equiv) {
          kept.push_back(std::move(note));
        }
      }
      if (kept.size() != pn->reg_notes.size()) {
        pn->reg_notes = std::move(kept);
        blk.instructions[i] = FormatPn(*pn);
        changed = true;
      }
    }
    if (changed) {
      blk.SyncRtlInsnsFromInstructions();
    }
  }
}

// Safely bumps `cfg->sideband.outgoing_args_size` to `target_out_args` (`>= old`),
// shifting any pre-existing `$fp`-relative local stack offsets by `delta` so
// `STARTING_FRAME_OFFSET` alignment remains exact. Returns false if an existing
// `$fp` reference cannot be safely shifted within signed 16-bit offset bounds.
bool TrySetOutgoingArgsSize(RtlControlFlowGraph* cfg, int target_out_args) {
  const int old_out = cfg->sideband.outgoing_args_size;
  if (target_out_args <= old_out) {
    return true;
  }
  const int delta = target_out_args - old_out;

  bool has_fp_ref = false;
  bool unshiftable = false;
  auto inspect_expr = [&](const RtlExpr& root) {
    auto walk = [&](auto& self, const RtlExpr& e, bool parent_is_plus_const) -> void {
      if (e.op == RtlOp::kPlus && e.children.size() == 2 && e.children[0].IsHardReg() &&
          e.children[0].RegNo() == kFramePointerRegnum && e.children[1].IsConstInt()) {
        has_fp_ref = true;
        const int64_t new_off = e.children[1].int_val + delta;
        if (new_off < -32768 || new_off > 32760) {
          unshiftable = true;
        }
        return;
      }
      if (e.IsHardReg() && e.RegNo() == kFramePointerRegnum && !parent_is_plus_const) {
        has_fp_ref = true;
        unshiftable = true;
        return;
      }
      for (const RtlExpr& ch : e.children) {
        self(self, ch, false);
      }
    };
    walk(walk, root, false);
  };

  for (const RtlBasicBlock& blk : cfg->rpo_blocks) {
    for (const std::string& raw : blk.instructions) {
      auto pn = ParsePatternAndNotes(raw);
      if (!pn.ok()) {
        continue;
      }
      inspect_expr(pn->pattern);
      for (const RtlRegNote& note : pn->reg_notes) {
        inspect_expr(note.datum);
      }
    }
  }
  if (unshiftable) {
    return false;
  }

  if (has_fp_ref) {
    auto shift_expr = [&](RtlExpr* root) {
      auto walk = [&](auto& self, RtlExpr* e) -> void {
        if (e->op == RtlOp::kPlus && e->children.size() == 2 && e->children[0].IsHardReg() &&
            e->children[0].RegNo() == kFramePointerRegnum && e->children[1].IsConstInt()) {
          e->children[1].int_val += delta;
          return;
        }
        for (RtlExpr& ch : e->children) {
          self(self, &ch);
        }
      };
      walk(walk, root);
    };
    for (RtlBasicBlock& blk : cfg->rpo_blocks) {
      bool changed = false;
      for (size_t i = 0; i < blk.instructions.size(); ++i) {
        auto pn = ParsePatternAndNotes(blk.instructions[i]);
        if (!pn.ok()) {
          continue;
        }
        const std::string before = blk.instructions[i];
        shift_expr(&pn->pattern);
        for (RtlRegNote& note : pn->reg_notes) {
          shift_expr(&note.datum);
        }
        const std::string after = FormatPn(*pn);
        if (after != before) {
          blk.instructions[i] = after;
          changed = true;
        }
      }
      if (changed) {
        blk.SyncRtlInsnsFromInstructions();
      }
    }
  }

  cfg->sideband.outgoing_args_size = target_out_args;
  return true;
}

// =============================================================================
// 4. All 6 Stage-4 Mutation Families (`M4_1 .. M4_6`)
// =============================================================================

// `M4_1_LocalRenumberPerturb`: clear a subset of `reg_renumber` (`-> -1`,
// handing to `global_alloc`) or assign legal free hard regs to single-block
// pseudos.
bool ApplyMutationM41(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                      std::mt19937_64* rng) {
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(profile));

  // Collect currently pre-assigned local pseudos.
  std::vector<int> assigned;
  for (const auto& [p, hr] : cfg->sideband.reg_renumber) {
    if (p >= kMipsFirstUserPseudoRegister && hr >= 0) {
      assigned.push_back(p);
    }
  }
  std::sort(assigned.begin(), assigned.end());

  const bool prefer_clear = !assigned.empty() && ((*rng)() % 2 == 0);
  if (prefer_clear && profile.optimize_level > 0) {
    std::shuffle(assigned.begin(), assigned.end(), *rng);
    const size_t drop_count = 1 + ((*rng)() % assigned.size());
    for (size_t i = 0; i < drop_count; ++i) {
      cfg->sideband.reg_renumber.erase(assigned[i]);
    }
    EnforceLocalQtyAtomicityOnMutation(cfg, profile);
    return true;
  }

  // Try assigning a completely free caller-saved GPR to an unallocated
  // single-block `SI` `LocalBlockQty` whose members do not cross a call or
  // require MD/FP regs (`local-alloc.c:1544-1565, 1722-1886`).
  absl::btree_set<int> used_hard = CollectAllUsedHardRegsInCfg(*cfg, profile);
  for (const auto& [p, hr] : cfg->sideband.reg_renumber) {
    if (hr >= 0 && hr < kFirstPseudoRegister) {
      used_hard.insert(hr);
      used_hard.insert(hr + 1);
    }
  }
  if (cfg->sideband.frame_pointer_needed || !mips_cfg.omit_frame_pointer) {
    used_hard.insert(kFramePointerRegnum);
  }
  const std::vector<int> free_gprs = PickFreeCallerSavedGprs(used_hard, 2);

  if (profile.optimize_level > 0 && !free_gprs.empty()) {
    const MipsCfgRegAllocSummary summary = AnalyzeCfgForMipsRegAlloc(*cfg, *cfg, mips_cfg);
    const std::vector<LocalQtyGroup> qty_groups = CollectLocalQtyGroups(*cfg, profile);
    std::vector<LocalQtyGroup> candidate_groups;
    for (const LocalQtyGroup& grp : qty_groups) {
      if (grp.regs.empty()) {
        continue;
      }
      bool all_ok = true;
      for (size_t k = 0; k < grp.regs.size(); ++k) {
        const int p = grp.regs[k];
        if (grp.offsets[k] != 0 || p < kMipsFirstUserPseudoRegister ||
            cfg->sideband.reg_renumber.contains(p)) {
          all_ok = false;
          break;
        }
        const auto ps_it = summary.pseudo_summaries.find(p);
        if (ps_it == summary.pseudo_summaries.end()) {
          all_ok = false;
          break;
        }
        const PseudoLivenessSummary& ps = ps_it->second;
        if (ps.blocks_referenced.size() != 1 || summary.live_at_any_block_start.contains(p) ||
            ps.single_reg_md_class != MipsRegClass::kNoRegs || ps.defined_by_di_mult ||
            summary.float_pseudo_reg_classes.contains(p)) {
          all_ok = false;
          break;
        }
        const auto m_it = summary.pseudo_modes.find(p);
        if (m_it == summary.pseudo_modes.end() || m_it->second.mode != RtlMachineMode::kSi) {
          all_ok = false;
          break;
        }
        const auto c_it = cfg->sideband.reg_n_calls_crossed.find(p);
        if (c_it != cfg->sideband.reg_n_calls_crossed.end() && c_it->second > 0) {
          all_ok = false;
          break;
        }
      }
      if (all_ok) {
        candidate_groups.push_back(grp);
      }
    }
    if (!candidate_groups.empty()) {
      const LocalQtyGroup& chosen = candidate_groups[(*rng)() % candidate_groups.size()];
      for (int p : chosen.regs) {
        cfg->sideband.reg_renumber[p] = free_gprs[0];
      }
      return true;
    }
  }

  // Fallback: if clearing is available at `-O > 0`, clear at least one entry
  // atomically with its `LocalBlockQty`; otherwise inject a clean 2-insn
  // single-block `SI` pseudo (and pre-assign it a free caller-saved GPR at `-O > 0`).
  if (!assigned.empty() && profile.optimize_level > 0) {
    cfg->sideband.reg_renumber.erase(assigned[(*rng)() % assigned.size()]);
    EnforceLocalQtyAtomicityOnMutation(cfg, profile);
    return true;
  }
  if (auto loc = PickSafeBlockAndPos(*cfg, rng); loc.has_value()) {
    const auto [b, pos] = *loc;
    const int p = NextFreshPseudo(*cfg);
    const std::string pr = FormatRegAtom(RtlMachineMode::kSi, p);
    std::vector<RtlInsn> snippet = {
        MakeRtlInsn(absl::StrCat("(set ", pr, " (mem:SI (symbol_ref:SI (\"__fuzz_m4_1_in\"))))")),
        MakeRtlInsn(absl::StrCat("(set (mem:SI (symbol_ref:SI (\"__fuzz_m4_1_out\"))) ", pr, ")")),
    };
    InsertInsnsAt(&cfg->rpo_blocks[b], pos, snippet);
    cfg->sideband.max_regno = std::max(cfg->sideband.max_regno, p + 1);
    RefreshStage4Liveness(cfg, profile);
    if (profile.optimize_level > 0 && !free_gprs.empty()) {
      cfg->sideband.reg_renumber[p] = free_gprs[0];
    }
    return true;
  }
  return false;
}

// `M4_2_PressureAndCallerSaveSpike`: inject `4..12` live `SI`/`SF`/`DF`/`DI`
// pseudos across regions/calls/branches forcing spills & `caller-save.c`.
bool ApplyMutationM42(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                      std::mt19937_64* rng) {
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(profile));
  const int total_count = 4 + static_cast<int>((*rng)() % 9);  // 4..12 pseudos.

  const absl::btree_set<size_t> reachable = CollectReachableBlocks(*cfg);
  std::vector<std::pair<size_t, size_t>> cross_targets;
  std::optional<size_t> b0_pos = FindSafeInsertionIndex(cfg->rpo_blocks[0], 0, rng);
  if (b0_pos.has_value() && cfg->rpo_blocks.size() >= 2) {
    for (size_t b = 1; b < cfg->rpo_blocks.size(); ++b) {
      if (!reachable.contains(b)) {
        continue;
      }
      if (auto pos_u = FindSafeInsertionIndex(cfg->rpo_blocks[b], b, rng); pos_u.has_value()) {
        cross_targets.emplace_back(b, *pos_u);
      }
    }
  }

  const bool do_multi_block = !cross_targets.empty() && ((*rng)() % 2 == 0);
  size_t def_b = 0;
  size_t def_pos = 0;
  size_t use_b = 0;
  size_t use_pos = 0;
  if (do_multi_block) {
    def_b = 0;
    def_pos = *b0_pos;
    const auto [tb, tpos] = cross_targets[(*rng)() % cross_targets.size()];
    use_b = tb;
    use_pos = tpos;
  } else {
    auto loc = PickSafeBlockAndPos(*cfg, rng);
    if (!loc.has_value()) {
      return false;
    }
    def_b = loc->first;
    def_pos = loc->second;
    use_b = def_b;
    use_pos = def_pos;
  }

  int next_p = NextFreshPseudo(*cfg);
  std::vector<RtlInsn> defs;
  std::vector<RtlInsn> uses;

  int remaining = total_count;
  // Optional `SF` pair (when hardware float enabled).
  if (!mips_cfg.soft_float && remaining >= 4 && ((*rng)() % 2 == 0)) {
    const std::string sf0 = FormatRegAtom(RtlMachineMode::kSf, next_p++);
    const std::string sf1 = FormatRegAtom(RtlMachineMode::kSf, next_p++);
    const std::string sfo = FormatRegAtom(RtlMachineMode::kSf, next_p++);
    defs.push_back(
        MakeRtlInsn(absl::StrCat("(set ", sf0, " (mem:SF (symbol_ref:SI (\"__fuzz_m4_2_f0\"))))")));
    defs.push_back(
        MakeRtlInsn(absl::StrCat("(set ", sf1, " (mem:SF (symbol_ref:SI (\"__fuzz_m4_2_f1\"))))")));
    uses.push_back(MakeRtlInsn(absl::StrCat("(set ", sfo, " (plus:SF ", sf0, " ", sf1, "))")));
    uses.push_back(
        MakeRtlInsn(absl::StrCat("(set (mem:SF (symbol_ref:SI (\"__fuzz_m4_2_fo\"))) ", sfo, ")")));
    remaining -= 2;
  }
  // Optional `DF` pair (when hardware double float enabled).
  if (!mips_cfg.soft_float && !mips_cfg.single_float && remaining >= 4 && ((*rng)() % 2 == 0)) {
    const std::string pb0 = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    const std::string pb1 = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    const std::string df0 = FormatRegAtom(RtlMachineMode::kDf, next_p++);
    const std::string df1 = FormatRegAtom(RtlMachineMode::kDf, next_p++);
    const std::string dfo = FormatRegAtom(RtlMachineMode::kDf, next_p++);
    defs.push_back(
        MakeRtlInsn(absl::StrCat("(set ", pb0, " (symbol_ref:SI (\"__fuzz_m4_2_d0\")))")));
    defs.push_back(
        MakeRtlInsn(absl::StrCat("(set ", pb1, " (symbol_ref:SI (\"__fuzz_m4_2_d1\")))")));
    defs.push_back(MakeRtlInsn(absl::StrCat("(set ", df0, " (mem:DF ", pb0, "))")));
    defs.push_back(MakeRtlInsn(absl::StrCat("(set ", df1, " (mem:DF ", pb1, "))")));
    uses.push_back(MakeRtlInsn(absl::StrCat("(set ", dfo, " (plus:DF ", df0, " ", df1, "))")));
    uses.push_back(MakeRtlInsn(absl::StrCat("(set (mem:DF ", pb0, ") ", dfo, ")")));
    remaining -= 2;
  }
  // Optional `DI` pair (on 32-bit GP targets).
  if (!mips_cfg.gp_64bit && remaining >= 4 && ((*rng)() % 2 == 0)) {
    const std::string pb0 = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    const std::string pb1 = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    const std::string d0 = FormatRegAtom(RtlMachineMode::kDi, next_p++);
    const std::string d1 = FormatRegAtom(RtlMachineMode::kDi, next_p++);
    const std::string d2 = FormatRegAtom(RtlMachineMode::kDi, next_p++);
    const std::string clob = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    defs.push_back(
        MakeRtlInsn(absl::StrCat("(set ", pb0, " (symbol_ref:SI (\"__fuzz_m4_2_di0\")))")));
    defs.push_back(
        MakeRtlInsn(absl::StrCat("(set ", pb1, " (symbol_ref:SI (\"__fuzz_m4_2_di1\")))")));
    defs.push_back(MakeRtlInsn(absl::StrCat("(set ", d0, " (mem:DI ", pb0, "))")));
    defs.push_back(MakeRtlInsn(absl::StrCat("(set ", d1, " (mem:DI ", pb1, "))")));
    uses.push_back(MakeRtlInsn(absl::StrCat("(parallel[ (set ", d2, " (plus:DI ", d0, " ", d1,
                                            ")) (clobber ", clob, ") ] )")));
    uses.push_back(MakeRtlInsn(absl::StrCat("(set (mem:DI ", pb0, ") ", d2, ")")));
    remaining -= 2;
  }

  // Remaining `SI` live pseudos (always at least 2).
  const int si_count = std::max(2, remaining);
  std::vector<std::string> si_regs;
  for (int i = 0; i < si_count; ++i) {
    const std::string r = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    si_regs.push_back(r);
    defs.push_back(MakeRtlInsn(
        absl::StrCat("(set ", r, " (mem:SI (symbol_ref:SI (\"__fuzz_m4_2_s", i, "\"))))")));
  }
  std::string acc = si_regs[0];
  for (int i = 1; i < si_count; ++i) {
    const std::string nxt = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    uses.push_back(
        MakeRtlInsn(absl::StrCat("(set ", nxt, " (plus:SI ", acc, " ", si_regs[i], "))")));
    acc = nxt;
  }
  if ((*rng)() % 4 == 0) {
    const std::string pffs = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    uses.push_back(
        MakeRtlInsn(absl::StrCat("(parallel[ (set ", pffs, " (ffs:SI ", acc,
                                 ")) (clobber (scratch:SI)) (clobber (scratch:SI)) ] )")));
    acc = pffs;
  }
  uses.push_back(
      MakeRtlInsn(absl::StrCat("(set (mem:SI (symbol_ref:SI (\"__fuzz_m4_2_so\"))) ", acc, ")")));

  // Optionally interpose 1–2 `CALL_INSN`s between `defs` and `uses` to stress
  // `caller-save.c` and callee-saved register exhaustion.
  const bool inject_call = !do_multi_block &&
                           IsCallInsertionSafeAt(*cfg, def_b, def_pos, profile) &&
                           ((*rng)() % 3 != 0) && TrySetOutgoingArgsSize(cfg, 16);
  if (inject_call) {
    const int num_calls = 1 + static_cast<int>((*rng)() % 2);
    for (int c = 0; c < num_calls; ++c) {
      defs.push_back(
          MakeRtlInsn(absl::StrCat("(parallel[ (call (mem:SI (symbol_ref:SI (\"__fuzz_m4_2_call", c,
                                   "\"))) (const_int 0)) (clobber (reg:SI 31 ra)) ] )"),
                      /*call_fusage=*/{}, /*has_explicit_fusage=*/true));
    }
    cfg->sideband.is_leaf_function = false;
  }

  if (do_multi_block) {
    InsertInsnsAt(&cfg->rpo_blocks[use_b], use_pos, uses);
    InsertInsnsAt(&cfg->rpo_blocks[def_b], def_pos, defs);
  } else {
    defs.insert(defs.end(), uses.begin(), uses.end());
    InsertInsnsAt(&cfg->rpo_blocks[def_b], def_pos, defs);
  }

  cfg->sideband.max_regno = std::max(cfg->sideband.max_regno, next_p);
  RefreshStage4Liveness(cfg, profile);
  if (inject_call && profile.optimize_level > 0) {
    RepairPostCallInsertionInImageInvariants(cfg, mips_cfg);
  }
  return true;
}

// `M4_3_FrameAndEliminationOffsetPerturb`: sweep `frame_size_bytes`
// (`+64, +256, +32768`) & `outgoing_args_size` (`16/24/32`) across the 32KB
// `INITIAL_ELIMINATION_OFFSET` cliff, plus optional `frame_pointer_needed`.
bool ApplyMutationM43(RtlControlFlowGraph* cfg, CompilationProfile* profile, std::mt19937_64* rng) {
  static constexpr int kFrameDeltas[] = {64, 256, 32768};
  const int delta = kFrameDeltas[(*rng)() % 3];
  const int rounded_base = (std::max(0, cfg->sideband.frame_size_bytes) + 7) & ~7;
  cfg->sideband.frame_size_bytes = rounded_base + delta;

  // Sweep `outgoing_args_size` across `{16, 24, 32}` when safely shiftable.
  static constexpr int kOutgoingSizes[] = {16, 24, 32};
  const int desired_out = kOutgoingSizes[(*rng)() % 3];
  if (desired_out > cfg->sideband.outgoing_args_size) {
    (void)TrySetOutgoingArgsSize(cfg, desired_out);
  }

  // Optionally force `frame_pointer_needed = true` paired with
  // `-fno-omit-frame-pointer` (so GCC treats it cleanly as non-alloca FP!).
  if (!cfg->sideband.frame_pointer_needed && profile->optimize_level > 0 && ((*rng)() % 2 == 0)) {
    cfg->sideband.frame_pointer_needed = true;
    profile->c_flags.push_back("-fno-omit-frame-pointer");
    std::vector<int> erase_fp;
    for (const auto& [p, hr] : cfg->sideband.reg_renumber) {
      if (hr == kFramePointerRegnum) {
        erase_fp.push_back(p);
      }
    }
    for (int p : erase_fp) {
      cfg->sideband.reg_renumber.erase(p);
    }
  }

  // Anchor the enlarged local frame with a volatile local store at
  // `starting_frame_offset` (`$fp + outgoing_args_size`, representing a real
  // local stack object) AND inject an `(mem:SI (plus:SI (reg:SI 0 argp)
  // (const_int 16)))` read so `INITIAL_ELIMINATION_OFFSET(ARG_POINTER_REGNUM,
  // SP/FP)` is actively exercised across the 32KB cliff.
  if (auto loc = PickSafeBlockAndPos(*cfg, rng); loc.has_value()) {
    const auto [b, pos] = *loc;
    const int p = NextFreshPseudo(*cfg);
    const std::string pr = FormatRegAtom(RtlMachineMode::kSi, p);
    const std::string argp_s = RtlExpr::MakeArgPointerReg().ToGccPrintRtlString();
    const std::string fp_s = FormatRegAtom(RtlMachineMode::kSi, kFramePointerRegnum);
    const int base_off = cfg->sideband.outgoing_args_size;
    const std::string local_addr =
        (base_off == 0) ? fp_s : absl::StrCat("(plus:SI ", fp_s, " (const_int ", base_off, "))");
    std::vector<RtlInsn> snippet = {
        MakeRtlInsn(absl::StrCat("(set (mem/v:SI ", local_addr, ") (const_int 0))")),
        MakeRtlInsn(absl::StrCat("(set ", pr, " (mem:SI (plus:SI ", argp_s, " (const_int 16))))")),
        MakeRtlInsn(absl::StrCat("(set (mem:SI (symbol_ref:SI (\"__fuzz_m4_3_arg\"))) ", pr, ")")),
    };
    InsertInsnsAt(&cfg->rpo_blocks[b], pos, snippet);
    cfg->sideband.max_regno = std::max(cfg->sideband.max_regno, p + 1);
    RefreshStage4Liveness(cfg, *profile);
  }
  return true;
}

// `M4_4_RegEquivAndSpillSlotReuse`: inject `REG_EQUIV (const_int/mem)` pseudos
// + disjoint high-pressure live webs triggering `alter_reg` spill-slot sharing.
bool ApplyMutationM44(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                      std::mt19937_64* rng) {
  auto loc = PickSafeBlockAndPos(*cfg, rng);
  if (!loc.has_value()) {
    return false;
  }
  const auto [b, pos] = *loc;
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(profile));
  const bool call_safe =
      IsCallInsertionSafeAt(*cfg, b, pos, profile) && TrySetOutgoingArgsSize(cfg, 16);

  int next_p = NextFreshPseudo(*cfg);
  std::vector<RtlInsn> snippet;

  // Choose web width: 10 live pseudos across a call exhausts all 8 callee-saved
  // GPRs (`$s0..$s7`); 20 live pseudos without a call exhausts all allocatable
  // GPRs even in a leaf function. Two sequential disjoint webs force
  // `alter_reg` spill-slot reuse!
  const int web_width = call_safe ? 10 : 20;
  const std::string argp_s = RtlExpr::MakeArgPointerReg().ToGccPrintRtlString();

  for (int phase = 0; phase < 2; ++phase) {
    std::vector<std::string> live_regs;

    // 1. `REG_EQUIV (const_int)` pseudo (rematerializable on spill).
    const int k_const = (phase == 0) ? 0x13579 : 41;
    const std::string p_ceq = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set ", p_ceq, " (const_int ", k_const,
                                 ")) (expr_list:REG_EQUIV (const_int ", k_const, ") (nil))")));
    live_regs.push_back(p_ceq);

    // 2. `REG_EQUIV (MEM)` pseudo (stack-arg invariant memory location).
    const int arg_off = 16 + phase * 4;
    const std::string p_meq = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    const std::string mem_s =
        absl::StrCat("(mem:SI (plus:SI ", argp_s, " (const_int ", arg_off, ")))");
    snippet.push_back(MakeRtlInsn(
        absl::StrCat("(set ", p_meq, " ", mem_s, ") (expr_list:REG_EQUIV ", mem_s, " (nil))")));
    live_regs.push_back(p_meq);

    // 3. Remaining non-equiv `SI` pseudos forcing genuine stack spills.
    for (int i = 2; i < web_width; ++i) {
      const std::string pr = FormatRegAtom(RtlMachineMode::kSi, next_p++);
      snippet.push_back(MakeRtlInsn(absl::StrCat(
          "(set ", pr, " (mem:SI (symbol_ref:SI (\"__fuzz_m4_4_p", phase, "_", i, "\"))))")));
      live_regs.push_back(pr);
    }

    if (call_safe) {
      snippet.push_back(
          MakeRtlInsn(absl::StrCat("(parallel[ (call (mem:SI (symbol_ref:SI (\"__fuzz_m4_4_call",
                                   phase, "\"))) (const_int 0)) (clobber (reg:SI 31 ra)) ] )"),
                      /*call_fusage=*/{}, /*has_explicit_fusage=*/true));
      cfg->sideband.is_leaf_function = false;
    }

    std::string acc = live_regs[0];
    for (size_t i = 1; i < live_regs.size(); ++i) {
      const std::string nxt = FormatRegAtom(RtlMachineMode::kSi, next_p++);
      snippet.push_back(
          MakeRtlInsn(absl::StrCat("(set ", nxt, " (plus:SI ", acc, " ", live_regs[i], "))")));
      acc = nxt;
    }
    snippet.push_back(MakeRtlInsn(
        absl::StrCat("(set (mem:SI (symbol_ref:SI (\"__fuzz_m4_4_out", phase, "\"))) ", acc, ")")));
  }

  InsertInsnsAt(&cfg->rpo_blocks[b], pos, snippet);
  cfg->sideband.max_regno = std::max(cfg->sideband.max_regno, next_p);
  RefreshStage4Liveness(cfg, profile);
  if (call_safe && profile.optimize_level > 0) {
    RepairPostCallInsertionInImageInvariants(cfg, mips_cfg);
  }
  return true;
}

// `M4_5_PseudoAlphaRenameAndRefWeights`: alpha-rename pseudos `>= 72` across
// RTL + all sideband maps (`ApplyPseudoAlphaRename`) and perturb `reg_n_refs`
// shifting `allocno_compare`.
bool ApplyMutationM45(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                      std::mt19937_64* rng) {
  bool mutated = ApplyPseudoAlphaRename(cfg, rng);

  if (profile.optimize_level > 0 && !cfg->sideband.reg_n_refs.empty()) {
    std::vector<int> global_pseudos;
    std::vector<int> all_active_pseudos;
    for (const auto& [r, refs] : cfg->sideband.reg_n_refs) {
      if (r < kMipsFirstUserPseudoRegister || refs <= 0) {
        continue;
      }
      const auto ll_it = cfg->sideband.reg_live_length.find(r);
      if (ll_it == cfg->sideband.reg_live_length.end() || ll_it->second <= 0) {
        continue;
      }
      all_active_pseudos.push_back(r);
      if (!cfg->sideband.reg_renumber.contains(r)) {
        global_pseudos.push_back(r);
      }
    }
    std::vector<int>& pool = !global_pseudos.empty() ? global_pseudos : all_active_pseudos;
    std::sort(pool.begin(), pool.end());
    if (!pool.empty()) {
      static constexpr int kLoopScaleFactors[] = {2, 4, 8, 10, 16};
      const size_t n_to_bump = std::min<size_t>(pool.size(), 1 + ((*rng)() % 4));
      std::shuffle(pool.begin(), pool.end(), *rng);
      for (size_t i = 0; i < n_to_bump; ++i) {
        const int r = pool[i];
        const int cur = cfg->sideband.reg_n_refs[r];
        const int factor = kLoopScaleFactors[(*rng)() % 5];
        const int next_val = std::min(4096, std::max(cur + 2, cur * factor));
        if (next_val != cur) {
          cfg->sideband.reg_n_refs[r] = next_val;
          mutated = true;
        }
      }
    }
  }
  return mutated;
}

// `stupid.c:30-43, 200-239`: `-O0` (`stupid_life_analysis`) models each pseudo
// strictly as a linear `[first_mention, last_mention]` SUID interval without
// CFG backedge extension; real `-O0` keeps loop-carried variables in stack
// slots rather than pseudos. Sweeping an `-O > 0` CFG with pseudos live across
// a backward edge to `-O0` causes `stupid_life_analysis` to overwrite live
// registers inside the loop body.
bool HasPseudoLiveAcrossBackedge(const RtlControlFlowGraph& cfg) {
  for (size_t b = 0; b < cfg.rpo_blocks.size(); ++b) {
    for (size_t succ : cfg.rpo_blocks[b].successors) {
      if (succ <= b) {
        const auto it = cfg.sideband.basic_block_live_at_start.find(static_cast<int>(succ));
        if (it != cfg.sideband.basic_block_live_at_start.end()) {
          for (int r : it->second) {
            if (r >= kFirstPseudoRegister) {
              return true;
            }
          }
        }
      }
    }
  }
  return false;
}

// `M4_6_OptAndCallerSaveFlagSweep`: sweep `-O0` (`stupid_life_analysis`),
// `-O1`/`-O2`/`-O3`, `-fno-caller-saves` vs `-fcaller-saves`, `-mips1`/`-mips2`.
bool ApplyMutationM46(RtlControlFlowGraph* cfg, CompilationProfile* profile, std::mt19937_64* rng) {
  const CfgGatedOps gated = ScanCfgGatedOps(*cfg);
  const bool calls_alloca = CfgCallsAlloca(*cfg);
  const bool has_loop_pseudo = HasPseudoLiveAcrossBackedge(*cfg);
  const std::vector<CompilationProfile> all_profiles = {
      {.optimize_level = 0, .c_flags = {"-O0"}},
      {.optimize_level = 0, .c_flags = {"-O0", "-mips2", "-mcpu=r4000"}},
      {.optimize_level = 1, .c_flags = {"-O1"}},
      {.optimize_level = 1, .c_flags = {"-O1", "-mips1"}},
      {.optimize_level = 1, .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-fcaller-saves"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-fno-caller-saves"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-fcaller-saves", "-mips1"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-fno-caller-saves", "-mips1"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-fcaller-saves", "-mips2", "-mcpu=r4000"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-fno-caller-saves", "-mips2", "-mcpu=r4000"}},
      {.optimize_level = 3, .c_flags = {"-O3", "-fcaller-saves"}},
      {.optimize_level = 3, .c_flags = {"-O3", "-fno-caller-saves"}},
      {.optimize_level = 3, .c_flags = {"-O3", "-mips2", "-mcpu=r4000"}},
  };

  std::vector<CompilationProfile> legal;
  for (const CompilationProfile& cand : all_profiles) {
    if (cand == *profile) {
      continue;
    }
    if ((gated.has_opt_divmod || has_loop_pseudo) && cand.optimize_level == 0) {
      continue;
    }
    if (gated.has_noopt_divmod && cand.optimize_level > 0) {
      continue;
    }
    const bool is_mips2 =
        std::find(cand.c_flags.begin(), cand.c_flags.end(), "-mips2") != cand.c_flags.end();
    if (gated.has_sqrt && !is_mips2) {
      continue;
    }
    const bool is_r4000 =
        std::find(cand.c_flags.begin(), cand.c_flags.end(), "-mcpu=r4000") != cand.c_flags.end();
    if (gated.has_mul_r4000 && !is_r4000) {
      continue;
    }
    if (gated.has_mul_non_r4000 && is_r4000) {
      continue;
    }
    legal.push_back(cand);
  }
  if (legal.empty()) {
    return false;
  }

  const CompilationProfile prev = *profile;
  const MipsTargetConfig prev_mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(prev));
  *profile = legal[(*rng)() % legal.size()];
  profile->gp_symbol_sizes = prev.gp_symbol_sizes;

  if (profile->optimize_level == 0) {
    // At `-O0`, `local_alloc` never ran: restore pre-allocated `match_scratch`
    // clobber hard regs back to `(scratch:M)` and set `frame_pointer_needed`.
    RestoreMatchScratchClobbersToScratch(cfg, prev_mips_cfg);
    cfg->sideband.frame_pointer_needed = true;
  } else {
    const ParsedCompilerFlags new_flags = ParseProfileFlags(*profile);
    if (!calls_alloca && new_flags.flag_omit_frame_pointer) {
      cfg->sideband.frame_pointer_needed = false;
    }
  }

  RefreshStage4Liveness(cfg, *profile);
  return true;
}

struct MutationOutcome {
  RtlControlFlowGraph mutated_cfg;
  CompilationProfile mutated_profile;
  std::vector<MutationFamily> applied_families;
};

MutationOutcome ApplyMutationPlan(const RtlControlFlowGraph& base_cfg,
                                  const CompilationProfile& base_profile, const SeedPlan& plan) {
  MutationOutcome out;
  out.mutated_cfg = base_cfg;
  out.mutated_profile = base_profile;
  std::mt19937_64 rng(kStage4Salt ^ (static_cast<uint64_t>(plan.seed) * 0x9E3779B97F4A7C15ULL));

  for (MutationFamily fam : plan.families) {
    bool did = false;
    switch (fam) {
      case MutationFamily::kM41LocalRenumberPerturb:
        did = ApplyMutationM41(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM42PressureAndCallerSaveSpike:
        did = ApplyMutationM42(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM43FrameAndEliminationOffsetPerturb:
        did = ApplyMutationM43(&out.mutated_cfg, &out.mutated_profile, &rng);
        break;
      case MutationFamily::kM44RegEquivAndSpillSlotReuse:
        did = ApplyMutationM44(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM45PseudoAlphaRenameAndRefWeights:
        did = ApplyMutationM45(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM46OptAndCallerSaveFlagSweep:
        did = ApplyMutationM46(&out.mutated_cfg, &out.mutated_profile, &rng);
        break;
    }
    if (did) {
      EnforceLocalQtyAtomicityOnMutation(&out.mutated_cfg, out.mutated_profile);
      out.applied_families.push_back(fam);
    }
  }
  return out;
}

// =============================================================================
// 5. Oracles F4-A (Pure-Forward `global_alloc_model` Parity + Per-Subfunction
//    Right-Inverses), F4-B (Whole-Stage `VerifyGlobalReloadStageRightInverse`),
//    and F4-C (`GreedyShrinkRtlCfg`)
// =============================================================================

struct OracleFailure {
  bool failed = false;
  std::string oracle_name;
  std::string detail;
};

// Pure-forward `global_alloc_model` runner (passes an empty `greg_cfg` — zero
// target peeking!).
absl::btree_map<int, int> RunPureForwardGlobalAllocModel(const RtlControlFlowGraph& pre_state,
                                                         const CompilationProfile& profile) {
  RtlControlFlowGraph out = pre_state;
  RtlControlFlowGraph liveness_cfg = pre_state;
  ReconstructRtlLiveness(&liveness_cfg, profile,
                         {.reload_completed = false,
                          .update_reg_notes = true,
                          .preserve_phantom_pseudos = true,
                          .apply_post_sched_and_equiv_live_length = true,
                          .include_call_reg_notes = true});
  if (out.sideband.reg_n_refs.empty()) {
    out.sideband.max_regno = liveness_cfg.sideband.max_regno;
    out.sideband.basic_block_live_at_start = liveness_cfg.sideband.basic_block_live_at_start;
    out.sideband.reg_n_refs = liveness_cfg.sideband.reg_n_refs;
    out.sideband.reg_n_sets = liveness_cfg.sideband.reg_n_sets;
    out.sideband.reg_n_deaths = liveness_cfg.sideband.reg_n_deaths;
    out.sideband.reg_live_length = liveness_cfg.sideband.reg_live_length;
    out.sideband.reg_n_calls_crossed = liveness_cfg.sideband.reg_n_calls_crossed;
  }

  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(profile));
  const MipsCfgRegAllocSummary summary = AnalyzeCfgForMipsRegAlloc(out, liveness_cfg, mips_cfg);
  const RtlControlFlowGraph empty_greg;
  const GlobalAllocModel model = BuildGlobalAllocModel(
      out, liveness_cfg, empty_greg, mips_cfg, summary.pseudo_summaries, summary.pseudo_modes,
      summary.float_pseudo_reg_classes, summary.scratch_hard_regs);

  absl::btree_map<int, int> predicted;
  if (model.max_allocno > 0) {
    const std::vector<int> order = SortAllocnoOrder(model);
    const SimResult sim = SimulateGlobalAlloc(model, order, /*simulate_reload_spills=*/false);
    for (int p = kFirstPseudoRegister; p < static_cast<int>(sim.reg_renumber.size()); ++p) {
      if (sim.reg_renumber[p] >= 0) {
        predicted[p] = sim.reg_renumber[p];
      }
    }
  } else {
    for (const auto& [p, hr] : out.sideband.reg_renumber) {
      if (p >= kFirstPseudoRegister && hr >= 0) {
        predicted[p] = hr;
      }
    }
  }
  return predicted;
}

std::string FormatRenumberAndStats(const RtlControlFlowGraph& cfg) {
  std::string out = "renumber={";
  absl::btree_map<int, int> ordered(cfg.sideband.reg_renumber.begin(),
                                    cfg.sideband.reg_renumber.end());
  bool first = true;
  for (const auto& [p, hr] : ordered) {
    if (!first) absl::StrAppend(&out, ", ");
    first = false;
    const auto rit = cfg.sideband.reg_n_refs.find(p);
    const auto lit = cfg.sideband.reg_live_length.find(p);
    const int refs = (rit != cfg.sideband.reg_n_refs.end()) ? rit->second : 0;
    const int len = (lit != cfg.sideband.reg_live_length.end()) ? lit->second : 0;
    absl::StrAppend(&out, absl::StrFormat("r%d->%d(n=%d,l=%d)", p, hr, refs, len));
  }
  absl::StrAppend(&out, "}");
  return out;
}

OracleFailure EvaluateStage4Oracles(const RtlControlFlowGraph& y_prime,
                                    const CompilationProfile& profile, GccContext* ctx,
                                    FunctionHooks* hooks, const FuzzStage4InverseProvider& provider,
                                    std::string_view only_oracle = "") {
  constexpr std::string_view kOracleModel = "Oracle F4-A (Pure-Forward global_alloc_model Parity)";
  constexpr std::string_view kOracleGlobal = "Oracle F4-A (VerifyGlobalAllocRightInverse)";
  constexpr std::string_view kOracleReload = "Oracle F4-A (VerifyReloadRightInverse)";
  constexpr std::string_view kOracleAlter = "Oracle F4-A (VerifyAlterRegRightInverse)";
  constexpr std::string_view kOracleStage = "Oracle F4-B (VerifyGlobalReloadStageRightInverse)";

  const bool want_model = only_oracle.empty() || only_oracle == kOracleModel;
  const bool want_global = only_oracle.empty() || only_oracle == kOracleGlobal;
  const bool want_reload = only_oracle.empty() || only_oracle == kOracleReload;
  const bool want_alter = only_oracle.empty() || only_oracle == kOracleAlter;
  const bool want_stage = only_oracle.empty() || only_oracle == kOracleStage;

  // 1. Construct guaranteed in-image `kGlobalAlloc` target via live GCC 2.7.2.
  ctx->BeginFunction("fuzz_stage4_global_fwd");
  hooks->ApplyCompilationProfile(profile);
  regclass_init();
  const SubfunctionBoundarySnapshot global_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kGlobalAlloc, y_prime, {}, profile.optimize_level, profile.c_flags,
      profile.gp_symbol_sizes);
  const RtlControlFlowGraph& post_global_cfg = global_snap.post_state;

  // 2. Oracle F4-A (part 1): at `-O > 0`, pure-forward `global_alloc_model`
  //    (empty `greg_cfg`, zero target peeking) must match real GCC
  //    `kGlobalAlloc` `reg_renumber` exactly!
  if (want_model && profile.optimize_level > 0) {
    const absl::btree_map<int, int> predicted = RunPureForwardGlobalAllocModel(y_prime, profile);
    absl::btree_map<int, int> actual;
    for (const auto& [p, hr] : post_global_cfg.sideband.reg_renumber) {
      if (p >= kFirstPseudoRegister && hr >= 0) {
        actual[p] = hr;
      }
    }
    if (predicted != actual) {
      std::string diffs;
      for (const auto& [p, hr] : actual) {
        auto it = predicted.find(p);
        const int pred_hr = (it != predicted.end()) ? it->second : -1;
        if (pred_hr != hr) {
          absl::StrAppend(&diffs, absl::StrFormat(" r%d(pred=%d!=gcc=%d)", p, pred_hr, hr));
        }
      }
      for (const auto& [p, pred_hr] : predicted) {
        if (!actual.contains(p)) {
          absl::StrAppend(&diffs, absl::StrFormat(" r%d(pred=%d!=gcc=-1)", p, pred_hr));
        }
      }
      return {.failed = true,
              .oracle_name = std::string(kOracleModel),
              .detail = absl::StrCat("reg_renumber mismatch:", diffs, "\nlreg_pre:\n",
                                     y_prime.FormatSummary())};
    }
  }

  // 3a. Oracle F4-A (part 2a): `VerifyGlobalAllocRightInverse`.
  if (want_global) {
    ctx->BeginFunction("fuzz_stage4_verify_global");
    hooks->ApplyCompilationProfile(profile);
    regclass_init();
    const RightInverseVerifier verifier(ctx, hooks, &provider);
    const RightInverseResult global_res = verifier.VerifyGlobalAllocRightInverse(post_global_cfg);
    if (!global_res.matches) {
      const RtlControlFlowGraph lifted_g = provider.InvertGlobalAlloc(post_global_cfg, profile);
      return {.failed = true,
              .oracle_name = std::string(kOracleGlobal),
              .detail = absl::StrCat(global_res.diff_detail,
                                     "\ny_prime: ", FormatRenumberAndStats(y_prime),
                                     "\npost_global: ", FormatRenumberAndStats(post_global_cfg),
                                     "\nlifted_global: ", FormatRenumberAndStats(lifted_g))};
    }
  }

  if (!want_reload && !want_alter && !want_stage) {
    return {};
  }

  // Construct guaranteed in-image `kReload` target.
  ctx->BeginFunction("fuzz_stage4_reload_fwd");
  hooks->ApplyCompilationProfile(profile);
  regclass_init();
  const SubfunctionBoundarySnapshot reload_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kReload, post_global_cfg, {}, profile.optimize_level, profile.c_flags,
      profile.gp_symbol_sizes);
  const RtlControlFlowGraph& post_reload_cfg = reload_snap.post_state;

  // 3b. Oracle F4-A (part 2b): `VerifyReloadRightInverse`.
  if (want_reload) {
    ctx->BeginFunction("fuzz_stage4_verify_reload");
    hooks->ApplyCompilationProfile(profile);
    regclass_init();
    const RightInverseVerifier verifier(ctx, hooks, &provider);
    const RightInverseResult reload_res = verifier.VerifyReloadRightInverse(post_reload_cfg);
    if (!reload_res.matches) {
      return {.failed = true,
              .oracle_name = std::string(kOracleReload),
              .detail = reload_res.diff_detail};
    }
  }

  if (!want_alter && !want_stage) {
    return {};
  }

  // Construct guaranteed in-image `kAlterReg` (`.09.greg`) target.
  ctx->BeginFunction("fuzz_stage4_alter_fwd");
  hooks->ApplyCompilationProfile(profile);
  regclass_init();
  const SubfunctionBoundarySnapshot alter_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kAlterReg, post_reload_cfg, {}, profile.optimize_level, profile.c_flags,
      profile.gp_symbol_sizes);
  const RtlControlFlowGraph& post_alter_greg_cfg = alter_snap.post_state;

  // 3c. Oracle F4-A (part 2c): `VerifyAlterRegRightInverse`.
  if (want_alter) {
    ctx->BeginFunction("fuzz_stage4_verify_alter");
    hooks->ApplyCompilationProfile(profile);
    regclass_init();
    const RightInverseVerifier verifier(ctx, hooks, &provider);
    const RightInverseResult alter_res = verifier.VerifyAlterRegRightInverse(post_alter_greg_cfg);
    if (!alter_res.matches) {
      return {.failed = true,
              .oracle_name = std::string(kOracleAlter),
              .detail = alter_res.diff_detail};
    }
  }

  // 4. Oracle F4-B: whole-stage `VerifyGlobalReloadStageRightInverse` on
  //    `InvertPass04GregReload(x', profile)`, where `x' = f_4(y')` is
  //    constructed by the genuine full Stage 4 forward pass (`RunGlobalAlloc()`
  //    at `-O > 0` keeping `global.c:573-580`'s live allocno/conflict tables
  //    across `reload`, and `stupid_life_analysis` + `RunReload(0)` at `-O0`).
  if (want_stage) {
    ctx->BeginFunction("fuzz_stage4_full_fwd");
    hooks->ApplyCompilationProfile(profile);
    const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(profile));
    const HardRegSet call_used = CallUsedRegSet(mips_cfg);
    bool local_caller_save_needed = false;
    if (mips_cfg.caller_saves) {
      for (const auto& [p, hr] : y_prime.sideband.reg_renumber) {
        if (p >= kFirstPseudoRegister && hr >= 0 && hr < kFirstPseudoRegister &&
            call_used.TestBit(hr)) {
          const auto cit = y_prime.sideband.reg_n_calls_crossed.find(p);
          if (cit != y_prime.sideband.reg_n_calls_crossed.end() && cit->second > 0) {
            local_caller_save_needed = true;
            break;
          }
        }
      }
    }
    ctx->MaterializeFromCfg(y_prime);
    rtx_equal_function_value_matters = 0;
    std::vector<char> saved_pointer_flags;
    if (regno_pointer_flag != nullptr && regno_pointer_flag_length > 0) {
      saved_pointer_flags.assign(
          regno_pointer_flag, regno_pointer_flag + static_cast<size_t>(regno_pointer_flag_length));
    }
    if (profile.optimize_level > 0) {
      regclass_init();
      caller_save_needed = local_caller_save_needed ? 1 : 0;
      hooks->RunGlobalAlloc();
    } else {
      // `RunReload(..., /*global=*/0)` preserves any pre-populated
      // `reg_renumber` across `stupid_life_analysis`; `-O0` `y_prime` must
      // enter with an empty `reg_renumber` so `stupid_life_analysis` runs live.
      if (!y_prime.sideband.reg_renumber.empty()) {
        ADD_FAILURE() << "Expected empty y_prime.sideband.reg_renumber at -O0 before RunReload";
        return {.failed = true,
                .oracle_name = std::string(kOracleStage),
                .detail = "Expected empty y_prime.sideband.reg_renumber at -O0 before RunReload"};
      }
      hooks->RunReload(ctx->GetInsns(), /*global=*/0);
    }
    if (regno_pointer_flag != nullptr && regno_pointer_flag_length > 0) {
      std::memset(regno_pointer_flag, 0, static_cast<size_t>(regno_pointer_flag_length));
      const size_t copy_len =
          std::min(saved_pointer_flags.size(), static_cast<size_t>(regno_pointer_flag_length));
      if (copy_len > 0) {
        std::memcpy(regno_pointer_flag, saved_pointer_flags.data(), copy_len);
      }
    }
    const RtlControlFlowGraph stage4_greg_cfg =
        ctx->DematerializeToCfg(ctx->GetInsns(), RtlPassKind::kGreg);

    const RtlControlFlowGraph lifted_lreg = InvertPass04GregReload(stage4_greg_cfg, profile);
    ctx->BeginFunction("fuzz_stage4_verify_stage");
    hooks->ApplyCompilationProfile(profile);
    regclass_init();
    const RightInverseVerifier verifier(ctx, hooks, &provider);
    const RightInverseResult stage_res =
        verifier.VerifyGlobalReloadStageRightInverse(stage4_greg_cfg, lifted_lreg);
    if (!stage_res.matches) {
      return {.failed = true,
              .oracle_name = std::string(kOracleStage),
              .detail = stage_res.diff_detail};
    }
  }

  return {};
}

// =============================================================================
// 6. Test Fixtures & Entrypoints (`seed = 0..599` + 2 Mandatory Meta-Tests)
// =============================================================================

class Pass04GregReloadFuzzTest : public ::testing::TestWithParam<int> {
 protected:
  static void SetUpTestSuite() {
    trace_ctx = new GccContext();
    trace_hooks = new FunctionHooks(trace_ctx);
    verify_ctx = new GccContext();
    verify_hooks = new FunctionHooks(verify_ctx);
    provider = new FuzzStage4InverseProvider();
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
  static FuzzStage4InverseProvider* provider;
};

GccContext* Pass04GregReloadFuzzTest::trace_ctx = nullptr;
FunctionHooks* Pass04GregReloadFuzzTest::trace_hooks = nullptr;
GccContext* Pass04GregReloadFuzzTest::verify_ctx = nullptr;
FunctionHooks* Pass04GregReloadFuzzTest::verify_hooks = nullptr;
FuzzStage4InverseProvider* Pass04GregReloadFuzzTest::provider = nullptr;

TEST_P(Pass04GregReloadFuzzTest, SeededStage4DifferentialAndRightInverseFuzz) {
  const int seed = GetParam();
  const SeedPlan plan = BuildSeedPlan(seed);
  const CachedStage4Seed& snap = GetCachedStage4Seed(plan.pool_idx, trace_ctx, trace_hooks);
  ASSERT_TRUE(snap.valid) << "Failed to capture Stage 4 seed snapshot for pool_idx="
                          << plan.pool_idx << " (" << snap.name << ")";

  const MutationOutcome outcome = ApplyMutationPlan(snap.lreg_pre, snap.base_profile, plan);

  // Validate legality via real GCC `recog` before invoking oracles.
  verify_ctx->BeginFunction("fuzz_stage4_recog_check");
  verify_hooks->ApplyCompilationProfile(outcome.mutated_profile);
  regclass_init();
  verify_ctx->MaterializeFromCfg(outcome.mutated_cfg);
  std::string bad_insn;
  ASSERT_TRUE(verify_hooks->ValidateMaterializedInsnsRecognizable(&bad_insn))
      << "Illegal mutated RTL on seed=" << seed << " (" << snap.name << "): " << bad_insn
      << "\nCFG:\n"
      << outcome.mutated_cfg.FormatSummary();

  const OracleFailure fail = EvaluateStage4Oracles(outcome.mutated_cfg, outcome.mutated_profile,
                                                   verify_ctx, verify_hooks, *provider);
  if (fail.failed) {
    std::string fams_str;
    for (MutationFamily f : outcome.applied_families) {
      if (!fams_str.empty()) absl::StrAppend(&fams_str, "+");
      absl::StrAppend(&fams_str, MutationFamilyName(f));
    }
    auto sanitize_shrunk = [&](const RtlControlFlowGraph& raw_cand,
                               RtlControlFlowGraph* out_cand) -> bool {
      if (CollectReachableBlocks(raw_cand).size() != raw_cand.rpo_blocks.size()) {
        return false;
      }
      // Reject candidates with unbalanced `REG_LIBCALL`/`REG_RETVAL` pairs or
      // orphaned `REG_NO_CONFLICT` notes (which cause GCC `reload.c` aborts).
      for (const RtlBasicBlock& blk : raw_cand.rpo_blocks) {
        int libcall_depth = 0;
        for (const std::string& insn_s : blk.instructions) {
          auto pn = ParsePatternAndNotes(insn_s);
          if (!pn.ok()) {
            continue;
          }
          for (const RtlRegNote& note : pn->reg_notes) {
            if (note.kind == RtlMachineMode::kRegLibcall) ++libcall_depth;
            if (note.kind == RtlMachineMode::kRegRetval) --libcall_depth;
            if (libcall_depth < 0) return false;
          }
        }
        if (libcall_depth != 0) {
          return false;
        }
      }
      *out_cand = raw_cand;
      // Clear stale `reg_renumber` assignments that may conflict after arbitrary
      // instruction deletion in `GreedyShrinkRtlCfg`, then refresh Stage 4 liveness.
      out_cand->sideband.reg_renumber.clear();
      RefreshStage4Liveness(out_cand, outcome.mutated_profile);
      // Reject shrunk candidates where instruction deletion left a pseudo
      // referenced without a defining set (`reg_n_sets == 0` or `reg_n_refs == 0`),
      // or left a `REG_EQUIV` note on a multi-set/non-single-set pseudo (which
      // violates `reload.c:5150-5160` invariants).
      for (const RtlBasicBlock& blk : out_cand->rpo_blocks) {
        for (const std::string& insn_s : blk.instructions) {
          auto pn = ParsePatternAndNotes(insn_s);
          if (!pn.ok()) {
            continue;
          }
          bool bad_pseudo = false;
          pn->pattern.Visit([&](const RtlExpr& e) {
            if (bad_pseudo || !e.IsPseudoReg()) {
              return;
            }
            const int p = e.RegNo();
            const auto sit = out_cand->sideband.reg_n_sets.find(p);
            const auto rit = out_cand->sideband.reg_n_refs.find(p);
            const auto lit = out_cand->sideband.reg_live_length.find(p);
            if (sit == out_cand->sideband.reg_n_sets.end() || sit->second <= 0 ||
                rit == out_cand->sideband.reg_n_refs.end() || rit->second <= 0 ||
                lit == out_cand->sideband.reg_live_length.end() || lit->second == 0) {
              bad_pseudo = true;
            }
          });
          if (bad_pseudo) {
            return false;
          }
          bool has_reg_equiv = false;
          bool has_reg_unused = false;
          for (const RtlRegNote& note : pn->reg_notes) {
            note.datum.Visit([&](const RtlExpr& e) {
              if (bad_pseudo || !e.IsPseudoReg()) {
                return;
              }
              const int p = e.RegNo();
              const auto sit = out_cand->sideband.reg_n_sets.find(p);
              const auto rit = out_cand->sideband.reg_n_refs.find(p);
              const auto lit = out_cand->sideband.reg_live_length.find(p);
              if (sit == out_cand->sideband.reg_n_sets.end() || sit->second <= 0 ||
                  rit == out_cand->sideband.reg_n_refs.end() || rit->second <= 0 ||
                  lit == out_cand->sideband.reg_live_length.end() || lit->second == 0) {
                bad_pseudo = true;
              }
            });
            if (bad_pseudo) {
              return false;
            }
            if (note.kind == RtlMachineMode::kRegUnused) {
              has_reg_unused = true;
            }
            if (note.kind == RtlMachineMode::kRegEquiv) {
              has_reg_equiv = true;
              if (pn->pattern.op != RtlOp::kSet || pn->pattern.children.size() != 2 ||
                  !pn->pattern.children[0].IsPseudoReg()) {
                return false;
              }
              bool equiv_has_pseudo = false;
              note.datum.Visit([&](const RtlExpr& e) {
                if (e.IsPseudoReg()) {
                  equiv_has_pseudo = true;
                }
              });
              if (equiv_has_pseudo) {
                return false;
              }
              const int dp = pn->pattern.children[0].RegNo();
              const auto sit = out_cand->sideband.reg_n_sets.find(dp);
              if (sit == out_cand->sideband.reg_n_sets.end() || sit->second != 1) {
                return false;
              }
            }
          }
          if (has_reg_equiv && has_reg_unused) {
            return false;
          }
        }
      }
      for (const auto& [p, refs] : out_cand->sideband.reg_n_refs) {
        if (p < kFirstPseudoRegister || refs <= 0) {
          continue;
        }
        const auto lit = out_cand->sideband.reg_live_length.find(p);
        if (lit == out_cand->sideband.reg_live_length.end() || lit->second == 0) {
          return false;
        }
      }
      return true;
    };
    const RtlControlFlowGraph shrunk = GreedyShrinkRtlCfg(
        outcome.mutated_cfg, outcome.mutated_profile, /*reload_completed=*/false,
        [&](const RtlControlFlowGraph& cand) {
          RtlControlFlowGraph clean_cand;
          if (!sanitize_shrunk(cand, &clean_cand)) {
            return false;
          }
          verify_ctx->BeginFunction("fuzz_stage4_shrink_check");
          verify_hooks->ApplyCompilationProfile(outcome.mutated_profile);
          regclass_init();
          verify_ctx->MaterializeFromCfg(clean_cand);
          if (!verify_hooks->ValidateMaterializedInsnsRecognizable()) {
            return false;
          }
          const OracleFailure shrunk_fail =
              EvaluateStage4Oracles(clean_cand, outcome.mutated_profile, verify_ctx, verify_hooks,
                                    *provider, fail.oracle_name);
          return shrunk_fail.failed && shrunk_fail.oracle_name == fail.oracle_name;
        },
        /*max_passes=*/4, /*max_checks=*/48);
    FAIL() << fail.oracle_name << " FAILED on seed=" << seed << " (pool_idx=" << plan.pool_idx
           << ", name=" << snap.name << ", opt=" << outcome.mutated_profile.optimize_level
           << ", mutations=[" << fams_str << "])\nDetail:\n"
           << fail.detail << "\nShrunk reproducer (" << shrunk.TotalInsnCount() << " insns):\n"
           << shrunk.FormatSummary();
  }
}

INSTANTIATE_TEST_SUITE_P(Pass04GregReloadFuzz600Seeds, Pass04GregReloadFuzzTest,
                         ::testing::Range(0, kNumFuzzSeeds),
                         [](const ::testing::TestParamInfo<int>& info) {
                           return absl::StrFormat("Seed%04d", info.param);
                         });

// Meta-Test 1: proves all 20 clean-room micro-kernels, all 7 compilation profiles
// across the 150 stratified corpus snapshots, and all 6 mutation families
// (`M4_1..M4_6`) genuinely fire with non-vacuous, `recog`-valid mutations.
TEST(Pass04GregReloadFuzzCoverageTest, ExercisesAllSeedPoolsProfilesAndMutationFamilies) {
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
    EXPECT_GT(family_plan_counts[f], 100) << "Family " << f << " under-represented";
  }

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  for (int k = 0; k < kNumMicroKernels; ++k) {
    const CachedStage4Seed& mk = GetCachedStage4Seed(k, &ctx, &hooks);
    ASSERT_TRUE(mk.valid) << "Micro-kernel " << k << " (" << mk.name << ") invalid";
    EXPECT_GE(mk.lreg_pre.TotalInsnCount(), 2u) << mk.name;
  }

  // Kernel 0 (`Mk01MultiBlockSiGlobalSpill`) has a multi-block `-O2` CFG with
  // both local and global pseudos so all 6 mutation families (`M4_1..M4_6`)
  // produce real, non-vacuous, `recog`-valid mutations.
  const CachedStage4Seed& mk0 = GetCachedStage4Seed(/*pool_idx=*/0, &ctx, &hooks);
  ASSERT_TRUE(mk0.valid);
  for (int f = 0; f < kNumMutationFamilies; ++f) {
    SeedPlan single_plan;
    single_plan.seed = 200 + f * 17;
    single_plan.pool_idx = 0;
    single_plan.families = {static_cast<MutationFamily>(f)};
    const MutationOutcome out = ApplyMutationPlan(mk0.lreg_pre, mk0.base_profile, single_plan);
    const bool sideband_changed =
        out.mutated_cfg.sideband.reg_renumber != mk0.lreg_pre.sideband.reg_renumber ||
        out.mutated_cfg.sideband.reg_n_refs != mk0.lreg_pre.sideband.reg_n_refs ||
        out.mutated_cfg.sideband.frame_size_bytes != mk0.lreg_pre.sideband.frame_size_bytes ||
        out.mutated_cfg.sideband.outgoing_args_size != mk0.lreg_pre.sideband.outgoing_args_size ||
        out.mutated_cfg.sideband.frame_pointer_needed != mk0.lreg_pre.sideband.frame_pointer_needed;
    const bool changed = (!out.applied_families.empty()) &&
                         (out.mutated_profile != mk0.base_profile || sideband_changed ||
                          !out.mutated_cfg.CompareAgainst(mk0.lreg_pre).MatchesExactly());
    EXPECT_TRUE(changed) << "Mutation family " << MutationFamilyName(static_cast<MutationFamily>(f))
                         << " was vacuous";

    ctx.BeginFunction("fuzz_stage4_meta_recog");
    hooks.ApplyCompilationProfile(out.mutated_profile);
    regclass_init();
    ctx.MaterializeFromCfg(out.mutated_cfg);
    std::string bad_insn;
    EXPECT_TRUE(hooks.ValidateMaterializedInsnsRecognizable(&bad_insn))
        << "Mutation family " << MutationFamilyName(static_cast<MutationFamily>(f))
        << " emitted unrecognized RTL: " << bad_insn;
  }
}

// Meta-Test 2 (Oracle F4-C): verifies `GreedyShrinkRtlCfg` deterministically
// shrinks a synthetic failing `.08.lreg` CFG down to a minimal reproducer.
TEST(Pass04GregReloadFuzzShrinkerTest, GreedyShrinkerReducesFailingInputToMinimalReproducer) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kLreg;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  for (int i = 0; i < 12; ++i) {
    const int pseudo = 72 + i;
    if (i == 6) {
      cfg.rpo_blocks[0].AddPatternOnly(
          absl::StrCat("(set (reg:SI ", pseudo, ") (const_int 42424))"));
    } else {
      cfg.rpo_blocks[0].AddPatternOnly(
          absl::StrCat("(set (reg:SI ", pseudo, ") (const_int ", i + 1, "))"));
    }
  }
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 78))");
  cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2"}};
  RefreshStage4Liveness(&cfg, prof);

  const RtlControlFlowGraph shrunk = GreedyShrinkRtlCfg(
      cfg, prof, /*reload_completed=*/false, [](const RtlControlFlowGraph& cand) {
        for (const std::string& insn : cand.rpo_blocks[0].instructions) {
          if (insn.find("42424") != std::string::npos) {
            return true;
          }
        }
        return false;
      });
  EXPECT_LE(shrunk.TotalInsnCount(), 3u);
  bool has_trigger = false;
  for (const std::string& insn : shrunk.rpo_blocks[0].instructions) {
    if (insn.find("42424") != std::string::npos) {
      has_trigger = true;
    }
  }
  EXPECT_TRUE(has_trigger);
}

}  // namespace
}  // namespace rom_nom_nom::lifter
