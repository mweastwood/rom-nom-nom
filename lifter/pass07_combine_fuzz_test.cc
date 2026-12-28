#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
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
#include "absl/strings/str_join.h"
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
#include "lifter/combine_model.h"
#include "lifter/fuzz_test_utils.h"
#include "lifter/invert_simplify_rtx.h"
#include "lifter/invert_subst.h"
#include "lifter/invert_try_combine.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/pass06_sched1_pre_alloc.h"
#include "lifter/pass07_combine.h"
#include "lifter/pipeline_search.h"
#include "lifter/rtl_liveness.h"
#include "lifter/stages_0_6_pipeline.h"

extern "C" {
extern int g_rtx_equal_function_value_matters asm("rtx_equal_function_value_matters");
}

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

constexpr int kNumFuzzSeeds = 1000;
constexpr int kNumMicroSeeds = 200;
constexpr int kNumMicroKernels = 20;
constexpr int kNumStratifiedCorpusSeeds = 150;
constexpr uint64_t kStage7Salt = 0x57A6E7F400ULL;
constexpr int64_t kShrinkTriggerConst = 42424;

class FuzzStage7InverseProvider final : public SubfunctionInverseProvider {
 public:
  std::string InvertSimplifyRtx(std::string_view simplified_rtx_x) const override {
    return lifter::InvertSimplifyRtx(simplified_rtx_x);
  }

  SubstInverseSpec InvertSubst(std::string_view subst_rtx_x) const override {
    return lifter::InvertSubst(subst_rtx_x);
  }

  RtlControlFlowGraph InvertTryCombine(const RtlControlFlowGraph& combine_cfg_x) const override {
    return lifter::InvertPass07Combine(combine_cfg_x);
  }

  RtlControlFlowGraph InvertTryCombine(const RtlControlFlowGraph& combine_cfg_x,
                                       const CompilationProfile& profile) const override {
    return lifter::InvertPass07Combine(combine_cfg_x, profile);
  }

  RtlControlFlowGraph InvertScheduleBlock(
      const RtlControlFlowGraph& scheduled_cfg_x) const override {
    return lifter::InvertPass06Sched1PreAlloc(scheduled_cfg_x);
  }

  RtlControlFlowGraph InvertScheduleBlock(const RtlControlFlowGraph& scheduled_cfg_x,
                                          const CompilationProfile& profile) const override {
    return lifter::InvertPass06Sched1PreAlloc(scheduled_cfg_x, profile);
  }
};

enum class MutationFamily : int {
  kM71ShiftMaskBitfieldChain = 0,
  kM72CompoundMemAddrAndNarrowLoad = 1,
  kM73CompareSccAndLargeIntArith = 2,
  kM74CrossBlockLiveAndCallPressure = 3,
  kM75PseudoAlphaRenameAndReorder = 4,
  kM76ProfileAndArchFlagSweep = 5,
};

constexpr int kNumMutationFamilies = 6;

std::string_view MutationFamilyName(MutationFamily fam) {
  switch (fam) {
    case MutationFamily::kM71ShiftMaskBitfieldChain:
      return "M7_1_ShiftMaskBitfieldChain";
    case MutationFamily::kM72CompoundMemAddrAndNarrowLoad:
      return "M7_2_CompoundMemAddrAndNarrowLoad";
    case MutationFamily::kM73CompareSccAndLargeIntArith:
      return "M7_3_CompareSccAndLargeIntArith";
    case MutationFamily::kM74CrossBlockLiveAndCallPressure:
      return "M7_4_CrossBlockLiveAndCallPressure";
    case MutationFamily::kM75PseudoAlphaRenameAndReorder:
      return "M7_5_PseudoAlphaRenameAndReorder";
    case MutationFamily::kM76ProfileAndArchFlagSweep:
      return "M7_6_ProfileAndArchFlagSweep";
  }
  return "Unknown";
}

// =============================================================================
// 1. Seed Pool: 20 Clean-Room ANSI C89 Micro-Kernels + 150 Stratified Corpus
// =============================================================================

const std::vector<RoundTripTestCase>& GetSyntheticMicroKernels() {
  static const auto* const k_kernels = new std::vector<RoundTripTestCase>{
      // 01: Shift, mask, & bitfield extraction chains.
      {
          .test_name = "Mk01ShiftMaskBitfieldExtract",
          .function_name = "Mk01ShiftMaskBitfieldExtract",
          .original_c = R"(
u32 Mk01ShiftMaskBitfieldExtract(u32 a, u32 b, s32 c) {
    u32 f0 = (a >> 5) & 0xffU;
    u32 f1 = (b << 12) >> 20;
    s32 s0 = (c << 16) >> 16;
    u32 nonneg = ((u32)c >> 31) ^ 1U;
    u32 packed = (a & 0xffU) | ((b & 0xffU) << 8);
    return f0 + f1 + (u32)s0 + nonneg + packed;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 02: Sign-extending narrow loads (`lb` / `lh`) feeding ALU & sched1.
      {
          .test_name = "Mk02SignExtendNarrowLoads",
          .function_name = "Mk02SignExtendNarrowLoads",
          .original_c = R"(
s32 Mk02SignExtendNarrowLoads(const s8* bp, const s16* hp, s32 bias) {
    s32 b0 = bp[0];
    s32 b1 = bp[3];
    s32 h0 = hp[0];
    s32 h1 = hp[2];
    s32 t0 = (b0 + h0) ^ bias;
    s32 t1 = (b1 - h1) + (bias << 1);
    return t0 + t1;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 03: Zero-extending narrow loads (`lbu` / `lhu`) & narrow stores (`sb` / `sh`).
      {
          .test_name = "Mk03ZeroExtendNarrowLoadsStores",
          .function_name = "Mk03ZeroExtendNarrowLoadsStores",
          .original_c = R"(
u32 Mk03ZeroExtendNarrowLoadsStores(const u8* src_b, const u16* src_h, u8* dst_b, u16* dst_h) {
    u32 v0 = src_b[1];
    u32 v1 = src_h[3];
    u32 mix = (v0 << 3) ^ v1;
    dst_b[0] = (u8)mix;
    dst_b[1] = 0;
    dst_h[0] = (u16)(v0 + v1);
    dst_h[2] = 0;
    return mix + v0 + v1;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 04: Compound memory addresses (`base + offset`, `sym + idx`, stack refs).
      {
          .test_name = "Mk04CompoundMemAddrBaseOffSymIdx",
          .function_name = "Mk04CompoundMemAddrBaseOffSymIdx",
          .original_c = R"(
extern s32 g_comb_tbl04[64];
s32 Mk04CompoundMemAddrBaseOffSymIdx(s32* base, s32 idx, s32 val) {
    s32 local[4];
    local[0] = base[4] + val;
    local[1] = g_comb_tbl04[idx] ^ base[12];
    base[20] = local[0] + local[1];
    g_comb_tbl04[idx + 1] = local[1] - 3;
    return local[0] + local[1] + g_comb_tbl04[5];
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 05: `mult`, `div`, `mod`, & constant division (`smulsi3_highpart`).
      {
          .test_name = "Mk05MulDivModHighpart",
          .function_name = "Mk05MulDivModHighpart",
          .original_c = R"(
s32 Mk05MulDivModHighpart(s32 a, s32 b, u32 u, u32 v) {
    s32 prod = a * (b + 5);
    s32 q = a / b;
    s32 r = a % b;
    u32 uq = u / v;
    u32 ur = u % v;
    s32 cdiv = (a / 7) + (b / 13);
    return prod + q + r + (s32)(uq ^ ur) + cdiv;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 06: Compare, SCC (`lt`/`le`/`gt`/`ltu`/`leu`/`eq`/`ne`), & branch fusion.
      {
          .test_name = "Mk06CompareSccAndBranchFusion",
          .function_name = "Mk06CompareSccAndBranchFusion",
          .original_c = R"(
s32 Mk06CompareSccAndBranchFusion(s32 a, s32 b, u32 u) {
    s32 s0 = (a <= 10);
    s32 s1 = (u <= 255U);
    s32 s2 = ((a ^ b) == 0);
    s32 s3 = !(a < b);
    if (a <= 20) {
        return s0 + s1 + s2 + s3 + 3;
    }
    return (s0 ^ s1) - s2 + s3;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 07: Large-int constant folding, `norsi3`, & algebraic unary folds.
      {
          .test_name = "Mk07LargeIntConstFoldAndNor",
          .function_name = "Mk07LargeIntConstFoldAndNor",
          .original_c = R"(
u32 Mk07LargeIntConstFoldAndNor(u32 a, u32 b) {
    u32 k0 = a ^ 0x12345678U;
    u32 k1 = ((b & 0x00010000U) != 0U) ? (k0 + 0x00020004U) : (k0 - 17U);
    u32 nor_v = ~(a | b);
    u32 inv_a = ~(a - 1U);
    return k1 + nor_v + inv_a;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 08: 64-bit `DImode` arithmetic, shifts, & widening multiply.
      {
          .test_name = "Mk08DiMode64BitOps",
          .function_name = "Mk08DiMode64BitOps",
          .original_c = R"(
s64 Mk08DiMode64BitOps(s64 a, s64 b, s32 x, s32 y) {
    s64 wide = (s64)x * (s64)y;
    s64 sum = (a + b) + wide;
    s64 sh = (sum << 3) ^ (a >> 4);
    return sh + (s64)(x + 9);
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 09: `SFmode` float ops, `floatsisf2(mem)`, `fix_truncsfsi2`, & FP branch.
      {
          .test_name = "Mk09FloatSfOpsAndConversions",
          .function_name = "Mk09FloatSfOpsAndConversions",
          .original_c = R"(
f32 Mk09FloatSfOpsAndConversions(const s32* ip, s32* out_i, f32 x, f32 y) {
    f32 fi = (f32)ip[0];
    f32 acc = (fi + x) * (y - 1.5f);
    *out_i = (s32)acc;
    if (acc < y) {
        return acc + fi;
    }
    return acc - x;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 10: `DFmode` double ops, conversions (`f32 <-> f64`, `s32 <-> f64`), & compare.
      {
          .test_name = "Mk10DoubleDfOpsAndConversions",
          .function_name = "Mk10DoubleDfOpsAndConversions",
          .original_c = R"(
f64 Mk10DoubleDfOpsAndConversions(const s32* ip, s32* out_i, f32 f, f64 d) {
    f64 fd = (f64)ip[1] + (f64)f;
    f64 prod = fd * d;
    f32 trunc_f = (f32)(prod - 2.25);
    *out_i = (s32)prod;
    if (prod > d) {
        return prod + (f64)trunc_f;
    }
    return fd - (f64)trunc_f;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 11: Multi-block diamond CFG with cross-block live pseudos & merged loads.
      {
          .test_name = "Mk11MultiBlockDiamondCrossLive",
          .function_name = "Mk11MultiBlockDiamondCrossLive",
          .original_c = R"(
s32 Mk11MultiBlockDiamondCrossLive(const u8* p, s32 cond, s32 x) {
    s32 base = (s32)p[0] + x;
    s32 aux = (x >> 2) & 0x3f;
    s32 res;
    if (cond > 0) {
        res = base + (s32)p[1] + (aux << 3);
    } else {
        res = base - (s32)p[2] - aux;
    }
    return res + base + aux;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 12: Nested loop with `NOTE_INSN_LOOP_*`, live pseudos, & stride indexing.
      {
          .test_name = "Mk12NestedLoopLiveAndAddr",
          .function_name = "Mk12NestedLoopLiveAndAddr",
          .original_c = R"(
s32 Mk12NestedLoopLiveAndAddr(const s8* a, const u16* b, s32 n, s32 m) {
    s32 total = 0;
    s32 i, j;
    for (i = 0; i < n; ++i) {
        s32 row = (s32)a[i] << 2;
        for (j = 0; j < m; ++j) {
            total += (row ^ (s32)b[j]) + ((i + j) & 0x1f);
        }
    }
    return total;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 13: Multiple external calls with live pseudos across calls & `REG_DEAD`.
      {
          .test_name = "Mk13CallsWithLivePseudosAcross",
          .function_name = "Mk13CallsWithLivePseudosAcross",
          .original_c = R"(
extern s32 ExtCallee13A(s32 x);
extern s32 ExtCallee13B(s32 x, s32 y);
s32 Mk13CallsWithLivePseudosAcross(const u8* p, s32 a, s32 b) {
    s32 live0 = ((s32)p[0] + a) ^ 0x55;
    s32 live1 = (b >> 3) & 0xff;
    s32 r0 = ExtCallee13A(live0 + 1);
    s32 r1 = ExtCallee13B(r0 ^ live1, live0);
    return live0 + live1 + r0 + r1;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 14: `__builtin_alloca` & stack frame refs (`alloca` alignment fold).
      {
          .test_name = "Mk14AllocaAndStackFrameRefs",
          .function_name = "Mk14AllocaAndStackFrameRefs",
          .original_c = R"(
extern s32 ExtConsume14(s32* buf, s32 n);
s32 Mk14AllocaAndStackFrameRefs(s32 n, s32 seed) {
    s32 fixed[4];
    s32* dyn = (s32*)__builtin_alloca((u32)((n + 1) * 4));
    fixed[0] = seed + 7;
    fixed[1] = seed ^ 13;
    dyn[0] = fixed[0] + fixed[1];
    dyn[1] = (seed >> 4) & 0xff;
    return ExtConsume14(dyn, n) + fixed[0] + fixed[1];
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 15: `volatile` memory loads & stores interspersed with combinable ops.
      {
          .test_name = "Mk15VolatileMemoryBarriers",
          .function_name = "Mk15VolatileMemoryBarriers",
          .original_c = R"(
u32 Mk15VolatileMemoryBarriers(volatile u32* reg, volatile u8* byte_reg, u32 a, u32 b) {
    u32 x = (a >> 4) & 0xffU;
    u32 v0 = *reg;
    u32 y = ((b << 8) >> 12) + x;
    u32 v1;
    *byte_reg = (u8)y;
    v1 = *byte_reg;
    *reg = v0 ^ y;
    return v0 + v1 + y;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 16: High `sched1` reordering pressure + `combine` on R4000 pipeline.
      {
          .test_name = "Mk16BitwiseAndSched1Pressure",
          .function_name = "Mk16BitwiseAndSched1Pressure",
          .original_c = R"(
s32 Mk16BitwiseAndSched1Pressure(const s8* p, const u16* q, s32 a, s32 b) {
    s32 t0 = (s32)p[0] + (a & 0xff);
    s32 t1 = (s32)q[1] ^ (b >> 3);
    s32 t2 = (s32)p[2] - (a << 2);
    s32 t3 = (s32)q[3] + (b & 0xfff);
    s32 u0 = ~(t0 | t1);
    s32 u1 = (t2 <= 7) ? (t3 ^ 0x33) : (t3 + 9);
    return u0 + u1 + t0 + t1;
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      },
      // 17: `-O1` (`combine` active, `sched1` inactive, `!flag_expensive_optimizations`).
      {
          .test_name = "Mk17O1CombineWithoutSched1",
          .function_name = "Mk17O1CombineWithoutSched1",
          .original_c = R"(
s32 Mk17O1CombineWithoutSched1(const s8* p, const u16* q, s32 x) {
    s32 a = (s32)p[0] + (s32)q[1];
    s32 b = (x >> 3) & 0x7f;
    if (x <= 15) {
        return a + b + 11;
    }
    return (a ^ b) - 5;
}
)",
          .options = {.c_flags = {"-O1"}},
      },
      // 18: `-O0` (`!RunsOptimizerPasses()`, exact Stage 7 & Stage 6 passthrough).
      {
          .test_name = "Mk18O0PassthroughExact",
          .function_name = "Mk18O0PassthroughExact",
          .original_c = R"(
s32 Mk18O0PassthroughExact(const u8* p, s32 a, s32 b) {
    s32 t = (s32)p[0] + a;
    s32 u = (b >> 2) & 0xff;
    return t + u;
}
)",
          .options = {.c_flags = {"-O0"}},
      },
      // 19: `-O2 -mips3 -mgp64 -mfp64` (64-bit GP64/FP64 `combine` + `sched1`).
      {
          .test_name = "Mk19Mips3Gp64Fp64Ops",
          .function_name = "Mk19Mips3Gp64Fp64Ops",
          .original_c = R"(
s64 Mk19Mips3Gp64Fp64Ops(const u32* up, const s32* sp, s64 a, f64 d) {
    u64 z = (u64)up[0] + (u64)up[1];
    s64 s = (s64)sp[0] + (a >> 5);
    s64 mix = ((s64)z ^ s) + (s64)(s32)(d * 2.5);
    return mix;
}
)",
          .options = {.c_flags = {"-O2", "-mips3", "-mgp64", "-mfp64"}},
      },
      // 20: `-O3 -mips1 -mmad` (multiply-accumulate + narrow loads + branch).
      {
          .test_name = "Mk20O3Mips1MadAndBranches",
          .function_name = "Mk20O3Mips1MadAndBranches",
          .original_c = R"(
s32 Mk20O3Mips1MadAndBranches(const u8* p, s32 a, s32 b, s32 acc) {
    s32 m0 = acc + a * b;
    s32 v = (s32)p[0] + (s32)p[2];
    if (v <= 30) {
        return m0 + v * 3;
    }
    return (m0 ^ v) - (a & 0xff);
}
)",
          .options = {.c_flags = {"-O3", "-mips1", "-mmad"}},
      },
  };
  return *k_kernels;
}

const std::vector<size_t>& GetCachedStratifiedCorpusIndices() {
  static const auto* const k_indices =
      new std::vector<size_t>(GetStratifiedCorpusCaseIndices(kNumStratifiedCorpusSeeds));
  return *k_indices;
}

struct CachedStage7Seed {
  std::string name;
  CompilationProfile base_profile;
  RtlControlFlowGraph flow_pre;
  std::optional<SubfunctionBoundarySnapshot> snap_simplify;
  std::optional<SubfunctionBoundarySnapshot> snap_subst;
  std::optional<SubfunctionBoundarySnapshot> snap_try_combine;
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

const CachedStage7Seed& GetCachedStage7Seed(int pool_idx, GccContext* trace_ctx,
                                            FunctionHooks* trace_hooks) {
  static auto* const k_cache = new absl::btree_map<int, CachedStage7Seed>();
  if (auto it = k_cache->find(pool_idx); it != k_cache->end()) {
    return it->second;
  }

  FunctionCompilationTrace live_trace;
  const FunctionCompilationTrace* trace_ptr = nullptr;
  std::string seed_name;
  if (pool_idx < kNumMicroKernels) {
    const RoundTripTestCase& tc = GetSyntheticMicroKernels()[static_cast<size_t>(pool_idx)];
    seed_name = tc.test_name;
    trace_ctx->BeginFunction("fuzz_stage7_seed");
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
      CachedStage7Seed invalid;
      invalid.name = std::move(seed_name);
      auto [it, _] = k_cache->emplace(pool_idx, std::move(invalid));
      return it->second;
    }
    trace_ptr = *cached_trace;
  }
  const FunctionCompilationTrace& trace = *trace_ptr;

  CachedStage7Seed snap;
  snap.name = std::move(seed_name);
  snap.base_profile = trace.stage0_input.profile;

  if (auto it = trace.pass_snapshots.find(RtlPassKind::kFlow); it != trace.pass_snapshots.end()) {
    snap.flow_pre = it->second;
  }
  for (const SubfunctionBoundarySnapshot& s : trace.subfunction_snapshots) {
    if (s.subfunction_id == SubfunctionId::kSimplifyRtx && !snap.snap_simplify.has_value()) {
      snap.snap_simplify = s;
    } else if (s.subfunction_id == SubfunctionId::kSubst && !snap.snap_subst.has_value()) {
      snap.snap_subst = s;
    } else if (s.subfunction_id == SubfunctionId::kTryCombine &&
               !snap.snap_try_combine.has_value()) {
      snap.snap_try_combine = s;
      if (snap.flow_pre.rpo_blocks.empty()) {
        snap.flow_pre = s.pre_state;
      }
    }
  }
  snap.flow_pre.pass = RtlPassKind::kFlow;
  snap.flow_pre.sideband.reg_renumber.clear();
  snap.valid = !snap.flow_pre.rpo_blocks.empty();
  auto [it, _] = k_cache->emplace(pool_idx, std::move(snap));
  return it->second;
}

// =============================================================================
// 2. Deterministic Seed Plan (`seed = 0..999`, `std::mt19937_64`)
// =============================================================================

struct SeedPlan {
  int seed = 0;
  int pool_idx = 0;  // `[0, 20)` micro-kernel, `[20, 170)` stratified corpus
  std::vector<MutationFamily> families;
};

SeedPlan BuildSeedPlan(int seed) {
  SeedPlan plan;
  plan.seed = seed;
  std::mt19937_64 rng(kStage7Salt + static_cast<uint64_t>(seed));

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

  // Canonical composition order: flag sweep first (`M7_6`), then structural
  // injections (`M7_1..M7_4`), then alpha-rename + safe reorder (`M7_5`).
  static constexpr MutationFamily kCompositionOrder[kNumMutationFamilies] = {
      MutationFamily::kM76ProfileAndArchFlagSweep,
      MutationFamily::kM71ShiftMaskBitfieldChain,
      MutationFamily::kM72CompoundMemAddrAndNarrowLoad,
      MutationFamily::kM73CompareSccAndLargeIntArith,
      MutationFamily::kM74CrossBlockLiveAndCallPressure,
      MutationFamily::kM75PseudoAlphaRenameAndReorder,
  };
  for (MutationFamily fam : kCompositionOrder) {
    if (selected.contains(static_cast<int>(fam))) {
      plan.families.push_back(fam);
    }
  }
  return plan;
}

// =============================================================================
// 3. Structured RTL Builders, Safe Insertion, & Recog Helpers
// =============================================================================

RtlInsn MakeExprInsn(const RtlExpr& pat, const std::vector<RtlRegNote>& notes = {}) {
  return MakeRtlInsn(CanonicalizeRtlPattern(
      FormatGccPrintRtlPatternAndNotes(pat, notes, /*bracketed=*/false, /*call_fusage=*/{})));
}

RtlInsn MakeCallExprInsn(const RtlExpr& pat, std::vector<RtlExpr> call_fusage) {
  return MakeRtlInsn(CanonicalizeRtlPattern(pat.ToGccPrintRtlString()), std::move(call_fusage),
                     /*has_explicit_fusage=*/true);
}

RtlExpr MakeMemSym(RtlMachineMode mode, std::string_view sym, RtlFlags flags = {}) {
  return RtlExpr::MakeMem(mode, RtlExpr::MakeSymbolRef(RtlMachineMode::kSi, std::string(sym)),
                          flags);
}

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

// Returns all safe insertion indices in `blk` (after entry param copies, before
// trailing jump/return/`(use ...)`/return-value `/i` sets, never splitting
// `REG_LIBCALL..REG_RETVAL` or call-argument setup).
std::vector<size_t> CollectSafeInsertionIndices(const RtlBasicBlock& blk, size_t block_idx) {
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
  return candidates;
}

std::optional<size_t> FindSafeInsertionIndex(const RtlBasicBlock& blk, size_t block_idx,
                                             std::mt19937_64* rng) {
  const std::vector<size_t> cands = CollectSafeInsertionIndices(blk, block_idx);
  if (cands.empty()) {
    return std::nullopt;
  }
  return cands[(*rng)() % cands.size()];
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

void RefreshStage7Liveness(RtlControlFlowGraph* cfg, const CompilationProfile& profile) {
  cfg->pass = RtlPassKind::kFlow;
  cfg->sideband.reg_renumber.clear();
  if (ParseProfileFlags(profile).RunsOptimizerPasses()) {
    RefreshLivenessPreservingMemDeadNotes(cfg, profile, /*reload_completed=*/false,
                                          /*update_reg_notes=*/true);
    return;
  }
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
}

bool ValidateCfgRecogForProfile(const RtlControlFlowGraph& cfg, const CompilationProfile& profile,
                                GccContext* ctx, FunctionHooks* hooks, std::string* out_err) {
  const combine_model::CombineTargetConfig target_cfg =
      combine_model::CombineTargetConfig::FromProfile(profile);
  for (size_t b = 0; b < cfg.rpo_blocks.size(); ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    for (size_t k = 0; k < blk.instructions.size(); ++k) {
      if (ParseRtlLoopNoteKind(blk.instructions[k]).has_value()) {
        continue;
      }
      const absl::StatusOr<RtlPatternAndNotes> pn = ParsePatternAndNotes(blk.instructions[k]);
      if (!pn.ok()) {
        if (out_err != nullptr) {
          *out_err = absl::StrCat("Parse failed at block ", b, " insn ", k);
        }
        return false;
      }
      const RtlExpr& pat = pn->pattern;
      if (pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber || pat.op == RtlOp::kReturn ||
          pat.op == RtlOp::kNote || pat.op == RtlOp::kCodeLabel || pat.op == RtlOp::kBarrier ||
          pat.op == RtlOp::kAddrVec || pat.op == RtlOp::kAddrDiffVec ||
          pat.op == RtlOp::kAsmOperands || pat.op == RtlOp::kAsmInput) {
        continue;
      }
      if (combine_model::IsVolatileRefsP(pat)) {
        continue;
      }
      if (combine_model::RecogMipsInsnForCombine(pat, target_cfg).insn_code < 0) {
        if (out_err != nullptr) {
          *out_err = absl::StrCat("RecogMipsInsnForCombine rejected block ", b, " insn ", k, ": ",
                                  blk.instructions[k]);
        }
        return false;
      }
    }
  }

  ctx->BeginFunction("fuzz_stage7_recog_check");
  hooks->ApplyCompilationProfile(profile);
  regclass_init();
  reload_completed = 0;
  ctx->MaterializeFromCfg(cfg);
  std::string gcc_bad;
  if (!hooks->ValidateMaterializedInsnsRecognizable(&gcc_bad)) {
    if (out_err != nullptr) {
      *out_err = absl::StrCat("Live GCC recog rejected insn: ", gcc_bad);
    }
    return false;
  }
  return true;
}

// =============================================================================
// 4. Six Non-Vacuous, `recog`-Validated Mutation Families (`M7_1..M7_6`)
// =============================================================================

// `M7_1_ShiftMaskBitfieldChain`: injects legal 2-3 insn shift/mask/extend/bitwise
// chains on fresh pseudos sunk to memory so `combine_instructions` merges them.
bool ApplyMutationM71(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                      std::mt19937_64* rng) {
  auto loc = PickSafeBlockAndPos(*cfg, rng);
  if (!loc.has_value()) {
    return false;
  }
  const auto [b, pos] = *loc;
  int next_p = NextFreshPseudo(*cfg);
  auto fresh_si = [&]() { return RtlExpr::MakeReg(RtlMachineMode::kSi, next_p++); };

  std::vector<RtlInsn> snippet;
  const RtlExpr a = fresh_si();
  snippet.push_back(
      MakeExprInsn(RtlExpr::MakeSet(a, MakeMemSym(RtlMachineMode::kSi, "__m71_in0"))));

  const int variant = static_cast<int>((*rng)() % 5);
  RtlExpr final_val = a;
  if (variant == 0) {
    // `(a >> k) & mask` -> `make_extraction` / `zero_extract` / `lshiftrt`.
    const int k = 1 + static_cast<int>((*rng)() % 16);
    static constexpr int64_t kMasks[] = {0xff, 0x7f, 0x3f, 0x1ff};
    const int64_t mask = kMasks[(*rng)() % 4];
    const RtlExpr t = fresh_si();
    const RtlExpr d = fresh_si();
    snippet.push_back(
        MakeExprInsn(RtlExpr::MakeSet(t, RtlExpr::MakeBinary(RtlOp::kLshiftrt, RtlMachineMode::kSi,
                                                             a, RtlExpr::MakeConstInt(k)))));
    snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(
        d, RtlExpr::MakeBinary(RtlOp::kAnd, RtlMachineMode::kSi, t, RtlExpr::MakeConstInt(mask)))));
    final_val = d;
  } else if (variant == 1) {
    // `(a << k1) >> k2` (arithmetic or logical right shift).
    const int k1 = 1 + static_cast<int>((*rng)() % 24);
    const int k2 = 1 + static_cast<int>((*rng)() % 24);
    const RtlOp rshift = ((*rng)() % 2 == 0) ? RtlOp::kAshiftrt : RtlOp::kLshiftrt;
    const RtlExpr t = fresh_si();
    const RtlExpr d = fresh_si();
    snippet.push_back(
        MakeExprInsn(RtlExpr::MakeSet(t, RtlExpr::MakeBinary(RtlOp::kAshift, RtlMachineMode::kSi, a,
                                                             RtlExpr::MakeConstInt(k1)))));
    snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(
        d, RtlExpr::MakeBinary(rshift, RtlMachineMode::kSi, t, RtlExpr::MakeConstInt(k2)))));
    final_val = d;
  } else if (variant == 2) {
    // `t = a | b; d = ~t` -> combines into MIPS `norsi3`.
    const RtlExpr b_reg = fresh_si();
    const RtlExpr t = fresh_si();
    const RtlExpr d = fresh_si();
    snippet.push_back(
        MakeExprInsn(RtlExpr::MakeSet(b_reg, MakeMemSym(RtlMachineMode::kSi, "__m71_in1"))));
    snippet.push_back(MakeExprInsn(
        RtlExpr::MakeSet(t, RtlExpr::MakeBinary(RtlOp::kIor, RtlMachineMode::kSi, a, b_reg))));
    snippet.push_back(
        MakeExprInsn(RtlExpr::MakeSet(d, RtlExpr::MakeUnary(RtlOp::kNot, RtlMachineMode::kSi, t))));
    final_val = d;
  } else if (variant == 3) {
    // `(a >> 31) ^ 1` -> combines into `(ge:SI a 0)`.
    const RtlExpr t = fresh_si();
    const RtlExpr d = fresh_si();
    snippet.push_back(
        MakeExprInsn(RtlExpr::MakeSet(t, RtlExpr::MakeBinary(RtlOp::kLshiftrt, RtlMachineMode::kSi,
                                                             a, RtlExpr::MakeConstInt(31)))));
    snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(
        d, RtlExpr::MakeBinary(RtlOp::kXor, RtlMachineMode::kSi, t, RtlExpr::MakeConstInt(1)))));
    final_val = d;
  } else {
    // `nonzero_bits` mask redundancy / `PLUS -> IOR`: `t = a & 0xff; d = (t & 0xfff) | (t +
    // 0x100)`.
    const RtlExpr t = fresh_si();
    const RtlExpr d = fresh_si();
    snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(
        t, RtlExpr::MakeBinary(RtlOp::kAnd, RtlMachineMode::kSi, a, RtlExpr::MakeConstInt(0xff)))));
    if ((*rng)() % 2 == 0) {
      snippet.push_back(
          MakeExprInsn(RtlExpr::MakeSet(d, RtlExpr::MakeBinary(RtlOp::kAnd, RtlMachineMode::kSi, t,
                                                               RtlExpr::MakeConstInt(0xfff)))));
    } else {
      snippet.push_back(
          MakeExprInsn(RtlExpr::MakeSet(d, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, t,
                                                               RtlExpr::MakeConstInt(0x100)))));
    }
    final_val = d;
  }

  snippet.push_back(
      MakeExprInsn(RtlExpr::MakeSet(MakeMemSym(RtlMachineMode::kSi, "__m71_sink"), final_val)));
  InsertInsnsAt(&cfg->rpo_blocks[b], pos, snippet);
  cfg->sideband.max_regno = std::max(cfg->sideband.max_regno, next_p);
  RefreshStage7Liveness(cfg, profile);
  return true;
}

// `M7_2_CompoundMemAddrAndNarrowLoad`: injects legal compound address/narrow
// load chains (`base + const_int`, `zero_extend`/`sign_extend`, `$sp + off`,
// `symbol_ref + base`, `DImode` extends on 64-bit profiles) feeding consumers.
bool ApplyMutationM72(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                      std::mt19937_64* rng) {
  auto loc = PickSafeBlockAndPos(*cfg, rng);
  if (!loc.has_value()) {
    return false;
  }
  const auto [b, pos] = *loc;
  const combine_model::CombineTargetConfig tcfg =
      combine_model::CombineTargetConfig::FromProfile(profile);
  int next_p = NextFreshPseudo(*cfg);
  auto fresh_reg = [&](RtlMachineMode m) { return RtlExpr::MakeReg(m, next_p++); };

  std::vector<RtlInsn> snippet;
  const int variant = static_cast<int>((*rng)() % 4);
  if (variant == 0) {
    // 3-insn sign-extending narrow load (`lb` / `lh`) with compound `base + off`.
    const bool is_qi = ((*rng)() % 2 == 0);
    const RtlMachineMode nm = is_qi ? RtlMachineMode::kQi : RtlMachineMode::kHi;
    const int shift_k = is_qi ? 24 : 16;
    const int64_t off = static_cast<int64_t>(1 + ((*rng)() % 8)) * 4;
    const RtlExpr base = fresh_reg(RtlMachineMode::kSi);
    const RtlExpr addr = fresh_reg(RtlMachineMode::kSi);
    const RtlExpr narrow = fresh_reg(nm);
    const RtlExpr shl = fresh_reg(RtlMachineMode::kSi);
    const RtlExpr ext = fresh_reg(RtlMachineMode::kSi);
    snippet.push_back(
        MakeExprInsn(RtlExpr::MakeSet(base, MakeMemSym(RtlMachineMode::kSi, "__m72_ptr"))));
    snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(
        addr,
        RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, base, RtlExpr::MakeConstInt(off)))));
    snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(narrow, RtlExpr::MakeMem(nm, addr))));
    snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(
        shl, RtlExpr::MakeBinary(RtlOp::kAshift, RtlMachineMode::kSi,
                                 RtlExpr::MakeSubreg(RtlMachineMode::kSi, narrow, 0),
                                 RtlExpr::MakeConstInt(shift_k)))));
    snippet.push_back(MakeExprInsn(
        RtlExpr::MakeSet(ext, RtlExpr::MakeBinary(RtlOp::kAshiftrt, RtlMachineMode::kSi, shl,
                                                  RtlExpr::MakeConstInt(shift_k)))));
    snippet.push_back(
        MakeExprInsn(RtlExpr::MakeSet(MakeMemSym(RtlMachineMode::kSi, "__m72_sink"), ext)));
  } else if (variant == 1) {
    // 2-insn zero-extending narrow load (`lbu` / `lhu`) + compound address.
    const bool is_qi = ((*rng)() % 2 == 0);
    const RtlMachineMode nm = is_qi ? RtlMachineMode::kQi : RtlMachineMode::kHi;
    const int64_t off = static_cast<int64_t>(1 + ((*rng)() % 12)) * 4;
    const RtlExpr base = fresh_reg(RtlMachineMode::kSi);
    const RtlExpr addr = fresh_reg(RtlMachineMode::kSi);
    const RtlExpr narrow = fresh_reg(nm);
    const RtlExpr ext = fresh_reg(RtlMachineMode::kSi);
    const RtlExpr consumer = fresh_reg(RtlMachineMode::kSi);
    snippet.push_back(
        MakeExprInsn(RtlExpr::MakeSet(base, MakeMemSym(RtlMachineMode::kSi, "__m72_ptr"))));
    snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(
        addr,
        RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, base, RtlExpr::MakeConstInt(off)))));
    snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(narrow, RtlExpr::MakeMem(nm, addr))));
    snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(
        ext, RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kSi, narrow))));
    snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(
        consumer,
        RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, ext, RtlExpr::MakeConstInt(7)))));
    snippet.push_back(
        MakeExprInsn(RtlExpr::MakeSet(MakeMemSym(RtlMachineMode::kSi, "__m72_sink"), consumer)));
  } else if (variant == 2) {
    // 3-insn large int offset or `symbol_ref` + base compound memory address.
    const RtlExpr base = fresh_reg(RtlMachineMode::kSi);
    const RtlExpr off_reg = fresh_reg(RtlMachineMode::kSi);
    const RtlExpr addr = fresh_reg(RtlMachineMode::kSi);
    const RtlExpr val = fresh_reg(RtlMachineMode::kSi);
    snippet.push_back(
        MakeExprInsn(RtlExpr::MakeSet(base, MakeMemSym(RtlMachineMode::kSi, "__m72_ptr"))));
    if ((*rng)() % 2 == 0) {
      snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(off_reg, RtlExpr::MakeConstInt(70000))));
    } else {
      snippet.push_back(MakeExprInsn(
          RtlExpr::MakeSet(off_reg, RtlExpr::MakeSymbolRef(RtlMachineMode::kSi, "__m72_tbl"))));
    }
    snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(
        addr, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, base, off_reg))));
    snippet.push_back(
        MakeExprInsn(RtlExpr::MakeSet(val, RtlExpr::MakeMem(RtlMachineMode::kSi, addr))));
    snippet.push_back(
        MakeExprInsn(RtlExpr::MakeSet(MakeMemSym(RtlMachineMode::kSi, "__m72_sink"), val)));
  } else if (tcfg.target_64bit) {
    // 64-bit `zero_extendsidi2` / `extendsidi2` from `MEM:SI`.
    const RtlExpr base = fresh_reg(RtlMachineMode::kSi);
    const RtlExpr t1 = fresh_reg(RtlMachineMode::kSi);
    const RtlExpr t2 = fresh_reg(RtlMachineMode::kDi);
    const RtlExpr dst = fresh_reg(RtlMachineMode::kDi);
    const RtlOp rshift = ((*rng)() % 2 == 0) ? RtlOp::kLshiftrt : RtlOp::kAshiftrt;
    snippet.push_back(
        MakeExprInsn(RtlExpr::MakeSet(base, MakeMemSym(RtlMachineMode::kSi, "__m72_ptr"))));
    snippet.push_back(
        MakeExprInsn(RtlExpr::MakeSet(t1, RtlExpr::MakeMem(RtlMachineMode::kSi, base))));
    snippet.push_back(MakeExprInsn(
        RtlExpr::MakeSet(t2, RtlExpr::MakeBinary(RtlOp::kAshift, RtlMachineMode::kDi,
                                                 RtlExpr::MakeSubreg(RtlMachineMode::kDi, t1, 0),
                                                 RtlExpr::MakeConstInt(32)))));
    snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(
        dst, RtlExpr::MakeBinary(rshift, RtlMachineMode::kDi, t2, RtlExpr::MakeConstInt(32)))));
    snippet.push_back(
        MakeExprInsn(RtlExpr::MakeSet(MakeMemSym(RtlMachineMode::kDi, "__m72_sink64"), dst)));
  } else {
    // `$sp + 4` compound load (stresses `PLUS -> IOR` on aligned `$sp`).
    const RtlExpr sp = RtlExpr::MakeReg(RtlMachineMode::kSi, 29);
    const RtlExpr addr = fresh_reg(RtlMachineMode::kSi);
    const RtlExpr val = fresh_reg(RtlMachineMode::kSi);
    snippet.push_back(
        MakeExprInsn(RtlExpr::MakeSet(addr, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi,
                                                                sp, RtlExpr::MakeConstInt(4)))));
    snippet.push_back(
        MakeExprInsn(RtlExpr::MakeSet(val, RtlExpr::MakeMem(RtlMachineMode::kSi, addr))));
    snippet.push_back(
        MakeExprInsn(RtlExpr::MakeSet(MakeMemSym(RtlMachineMode::kSi, "__m72_sink"), val)));
  }

  InsertInsnsAt(&cfg->rpo_blocks[b], pos, snippet);
  cfg->sideband.max_regno = std::max(cfg->sideband.max_regno, next_p);
  RefreshStage7Liveness(cfg, profile);
  return true;
}

// `M7_3_CompareSccAndLargeIntArith`: injects legal compare/SCC/arithmetic/large-int
// chains triggering both `combine` simplification and `sched1` reordering.
bool ApplyMutationM73(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                      std::mt19937_64* rng) {
  auto loc = PickSafeBlockAndPos(*cfg, rng);
  if (!loc.has_value()) {
    return false;
  }
  const auto [b, pos] = *loc;
  int next_p = NextFreshPseudo(*cfg);
  auto fresh_si = [&]() { return RtlExpr::MakeReg(RtlMachineMode::kSi, next_p++); };

  std::vector<RtlInsn> snippet;
  const RtlExpr a = fresh_si();
  const RtlExpr b_reg = fresh_si();
  snippet.push_back(
      MakeExprInsn(RtlExpr::MakeSet(a, MakeMemSym(RtlMachineMode::kSi, "__m73_in0"))));
  snippet.push_back(
      MakeExprInsn(RtlExpr::MakeSet(b_reg, MakeMemSym(RtlMachineMode::kSi, "__m73_in1"))));

  const int variant = static_cast<int>((*rng)() % 4);
  RtlExpr final_val = a;
  if (variant == 0) {
    // `c = bound + 1; d = lt/ltu(a, c)` -> `sle_si_const` / `sleu_si_const`.
    static constexpr int64_t kBounds[] = {0, 1, 10, 255, 32766};
    const int64_t bound = kBounds[(*rng)() % 5];
    const RtlOp cmp_op = ((*rng)() % 2 == 0) ? RtlOp::kLt : RtlOp::kLtu;
    const RtlExpr c_reg = fresh_si();
    const RtlExpr d = fresh_si();
    snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(c_reg, RtlExpr::MakeConstInt(bound + 1))));
    snippet.push_back(MakeExprInsn(
        RtlExpr::MakeSet(d, RtlExpr::MakeBinary(cmp_op, RtlMachineMode::kSi, a, c_reg))));
    final_val = d;
  } else if (variant == 1) {
    // `STORE_FLAG_VALUE == 1` SCC inversion: `t = lt/gt/ltu/gtu(a, b); d = xor(t, 1) / eq(t, 0)`.
    static constexpr RtlOp kSccOps[] = {RtlOp::kLt, RtlOp::kGt, RtlOp::kLtu, RtlOp::kGtu};
    const RtlOp scc_op = kSccOps[(*rng)() % 4];
    const RtlExpr t = fresh_si();
    const RtlExpr d = fresh_si();
    snippet.push_back(MakeExprInsn(
        RtlExpr::MakeSet(t, RtlExpr::MakeBinary(scc_op, RtlMachineMode::kSi, a, b_reg))));
    if ((*rng)() % 2 == 0) {
      snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(
          d, RtlExpr::MakeBinary(RtlOp::kXor, RtlMachineMode::kSi, t, RtlExpr::MakeConstInt(1)))));
    } else {
      snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(
          d, RtlExpr::MakeBinary(RtlOp::kEq, RtlMachineMode::kSi, t, RtlExpr::MakeConstInt(0)))));
    }
    final_val = d;
  } else if (variant == 2) {
    // 3-insn `large_int` `movsi` `define_split` & `AND`/`XOR` combine.
    if ((*rng)() % 2 == 0) {
      const RtlExpr t1 = fresh_si();
      const RtlExpr t2 = fresh_si();
      const RtlExpr t3 = fresh_si();
      const RtlExpr d = fresh_si();
      snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(t1, RtlExpr::MakeConstInt(32768))));
      snippet.push_back(
          MakeExprInsn(RtlExpr::MakeSet(t2, RtlExpr::MakeBinary(RtlOp::kAshift, RtlMachineMode::kSi,
                                                                t1, RtlExpr::MakeConstInt(1)))));
      snippet.push_back(MakeExprInsn(
          RtlExpr::MakeSet(t3, RtlExpr::MakeBinary(RtlOp::kAnd, RtlMachineMode::kSi, a, t2))));
      snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(
          d, RtlExpr::MakeBinary(RtlOp::kNe, RtlMachineMode::kSi, t3, RtlExpr::MakeConstInt(0)))));
      final_val = d;
    } else {
      const RtlExpr t1 = fresh_si();
      const RtlExpr t2 = fresh_si();
      const RtlExpr d = fresh_si();
      snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(t1, RtlExpr::MakeConstInt(0x12340000))));
      snippet.push_back(MakeExprInsn(
          RtlExpr::MakeSet(t2, RtlExpr::MakeBinary(RtlOp::kIor, RtlMachineMode::kSi, t1,
                                                   RtlExpr::MakeConstInt(0x5678)))));
      snippet.push_back(MakeExprInsn(
          RtlExpr::MakeSet(d, RtlExpr::MakeBinary(RtlOp::kXor, RtlMachineMode::kSi, a, t2))));
      final_val = d;
    }
  } else {
    // Dual independent combinable chains to trigger BOTH `combine` AND `sched1` reordering!
    const RtlExpr t1 = fresh_si();
    const RtlExpr d1 = fresh_si();
    const RtlExpr t2 = fresh_si();
    const RtlExpr d2 = fresh_si();
    const RtlExpr d = fresh_si();
    const int64_t c1 = 1 + static_cast<int64_t>((*rng)() % 31);
    const int64_t c2 = 1 + static_cast<int64_t>((*rng)() % 31);
    snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(
        t1, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, a, RtlExpr::MakeConstInt(c1)))));
    snippet.push_back(
        MakeExprInsn(RtlExpr::MakeSet(d1, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, t1,
                                                              RtlExpr::MakeConstInt(c2)))));
    snippet.push_back(
        MakeExprInsn(RtlExpr::MakeSet(t2, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi,
                                                              b_reg, RtlExpr::MakeConstInt(-1)))));
    snippet.push_back(MakeExprInsn(
        RtlExpr::MakeSet(d2, RtlExpr::MakeUnary(RtlOp::kNot, RtlMachineMode::kSi, t2))));
    snippet.push_back(MakeExprInsn(
        RtlExpr::MakeSet(d, RtlExpr::MakeBinary(RtlOp::kXor, RtlMachineMode::kSi, d1, d2))));
    final_val = d;
  }

  snippet.push_back(
      MakeExprInsn(RtlExpr::MakeSet(MakeMemSym(RtlMachineMode::kSi, "__m73_sink"), final_val)));
  InsertInsnsAt(&cfg->rpo_blocks[b], pos, snippet);
  cfg->sideband.max_regno = std::max(cfg->sideband.max_regno, next_p);
  RefreshStage7Liveness(cfg, profile);
  return true;
}

std::vector<size_t> CollectReachableNonEntryBlocks(const RtlControlFlowGraph& cfg) {
  std::vector<size_t> reachable;
  if (cfg.rpo_blocks.size() < 2) {
    return reachable;
  }
  absl::btree_set<size_t> visited;
  std::queue<size_t> q;
  visited.insert(0);
  q.push(0);
  while (!q.empty()) {
    const size_t cur = q.front();
    q.pop();
    if (cur > 0) {
      reachable.push_back(cur);
    }
    for (size_t succ : cfg.rpo_blocks[cur].successors) {
      if (succ < cfg.rpo_blocks.size() && visited.insert(succ).second) {
        q.push(succ);
      }
    }
  }
  return reachable;
}

bool HasAnyCallerSavedHardRegReferencedAfter(const RtlBasicBlock& blk, size_t start_idx) {
  bool found = false;
  for (size_t i = start_idx; i < blk.instructions.size() && !found; ++i) {
    if (ParseRtlLoopNoteKind(blk.instructions[i]).has_value()) {
      continue;
    }
    auto pn = ParsePatternAndNotes(blk.instructions[i]);
    if (!pn.ok()) {
      continue;
    }
    pn->pattern.Visit([&](const RtlExpr& n) {
      if (!n.IsHardReg()) {
        return;
      }
      const int r = n.RegNo();
      // Caller-saved GPRs (`$v0..$t9`, `$ra`) and caller-saved FPRs (`$f0..$f19`).
      const bool caller_gpr = (r >= 2 && r <= 15) || r == 24 || r == 25 || r == 31;
      const bool caller_fpr = (r >= 32 && r <= 51);
      if (caller_gpr || caller_fpr) {
        found = true;
      }
    });
  }
  return found;
}

// `M7_4_CrossBlockLiveAndCallPressure`: stresses multi-block live-in/out
// pseudos, `REG_DEAD`/`REG_UNUSED` notes, and cross-call live pseudos.
bool ApplyMutationM74(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                      std::mt19937_64* rng) {
  if (cfg->rpo_blocks.empty()) {
    return false;
  }
  int next_p = NextFreshPseudo(*cfg);
  auto fresh_si = [&]() { return RtlExpr::MakeReg(RtlMachineMode::kSi, next_p++); };

  // Mode 1: Multi-block CFG -> inject cross-block live pseudos defined in entry
  // block 0 and consumed in a reachable downstream block `b_use > 0`.
  const std::vector<size_t> reachable = CollectReachableNonEntryBlocks(*cfg);
  if (!reachable.empty()) {
    std::vector<size_t> usable_targets;
    for (size_t b : reachable) {
      if (!CollectSafeInsertionIndices(cfg->rpo_blocks[b], b).empty()) {
        usable_targets.push_back(b);
      }
    }
    const auto def_pos = FindSafeInsertionIndex(cfg->rpo_blocks[0], 0, rng);
    if (def_pos.has_value() && !usable_targets.empty()) {
      const size_t use_b = usable_targets[(*rng)() % usable_targets.size()];
      const auto use_pos = FindSafeInsertionIndex(cfg->rpo_blocks[use_b], use_b, rng);
      if (use_pos.has_value()) {
        const RtlExpr raw = fresh_si();
        const RtlExpr p_live0 = fresh_si();
        const RtlExpr p_live1 = fresh_si();
        std::vector<RtlInsn> def_insns = {
            MakeExprInsn(RtlExpr::MakeSet(raw, MakeMemSym(RtlMachineMode::kSi, "__m74_x0"))),
            MakeExprInsn(
                RtlExpr::MakeSet(p_live0, RtlExpr::MakeBinary(RtlOp::kAnd, RtlMachineMode::kSi, raw,
                                                              RtlExpr::MakeConstInt(0xff)))),
            MakeExprInsn(
                RtlExpr::MakeSet(p_live1, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi,
                                                              raw, RtlExpr::MakeConstInt(9)))),
        };
        const RtlExpr u0 = fresh_si();
        const RtlExpr u1 = fresh_si();
        std::vector<RtlInsn> use_insns = {
            MakeExprInsn(
                RtlExpr::MakeSet(u0, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, p_live0,
                                                         RtlExpr::MakeConstInt(0x100)))),
            MakeExprInsn(RtlExpr::MakeSet(
                u1, RtlExpr::MakeBinary(RtlOp::kXor, RtlMachineMode::kSi, u0, p_live1))),
            MakeExprInsn(RtlExpr::MakeSet(MakeMemSym(RtlMachineMode::kSi, "__m74_sink"), u1)),
        };
        InsertInsnsAt(&cfg->rpo_blocks[use_b], *use_pos, use_insns);
        InsertInsnsAt(&cfg->rpo_blocks[0], *def_pos, def_insns);
        cfg->sideband.max_regno = std::max(cfg->sideband.max_regno, next_p);
        RefreshStage7Liveness(cfg, profile);
        return true;
      }
    }
  }

  // Mode 2: Existing `CALL_INSN` in a block -> bracket it with live pseudos
  // defined before the call and consumed after the call.
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const RtlBasicBlock& blk = cfg->rpo_blocks[b];
    const std::vector<size_t> safe = CollectSafeInsertionIndices(blk, b);
    if (safe.size() < 2) {
      continue;
    }
    std::optional<size_t> call_idx;
    for (size_t i = 0; i < blk.instructions.size(); ++i) {
      auto pn = ParsePatternAndNotes(blk.instructions[i]);
      if (pn.ok() && pn->pattern.IsCallPattern()) {
        call_idx = i;
        break;
      }
    }
    if (!call_idx.has_value()) {
      continue;
    }
    std::optional<size_t> pre_pos;
    std::optional<size_t> post_pos;
    for (size_t s : safe) {
      if (s <= *call_idx && !pre_pos.has_value()) {
        pre_pos = s;
      }
      if (s > *call_idx) {
        post_pos = s;
        break;
      }
    }
    if (pre_pos.has_value() && post_pos.has_value()) {
      const RtlExpr a = fresh_si();
      const RtlExpr live_k = fresh_si();
      const RtlExpr live_v = fresh_si();
      std::vector<RtlInsn> pre_insns = {
          MakeExprInsn(RtlExpr::MakeSet(a, MakeMemSym(RtlMachineMode::kSi, "__m74_c0"))),
          MakeExprInsn(RtlExpr::MakeSet(live_k, RtlExpr::MakeConstInt(19))),
          MakeExprInsn(
              RtlExpr::MakeSet(live_v, RtlExpr::MakeBinary(RtlOp::kAnd, RtlMachineMode::kSi, a,
                                                           RtlExpr::MakeConstInt(0xff)))),
      };
      const RtlExpr after_t = fresh_si();
      std::vector<RtlInsn> post_insns = {
          MakeExprInsn(RtlExpr::MakeSet(
              after_t, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, live_v, live_k))),
          MakeExprInsn(RtlExpr::MakeSet(MakeMemSym(RtlMachineMode::kSi, "__m74_sink"), after_t)),
      };
      InsertInsnsAt(&cfg->rpo_blocks[b], *post_pos, post_insns);
      InsertInsnsAt(&cfg->rpo_blocks[b], *pre_pos, pre_insns);
      cfg->sideband.max_regno = std::max(cfg->sideband.max_regno, next_p);
      RefreshStage7Liveness(cfg, profile);
      return true;
    }
  }

  // Mode 3: Single-block leaf CFG -> inject either a safe void `CALL_INSN`
  // bracketed by live pseudos (when no caller-saved hard regs are live across
  // `pos`) or a `volatile` + overlapping `REG_DEAD` pressure chain.
  auto loc = PickSafeBlockAndPos(*cfg, rng);
  if (!loc.has_value()) {
    return false;
  }
  const auto [b, pos] = *loc;
  const RtlExpr a = fresh_si();
  const RtlExpr live_c = fresh_si();
  const RtlExpr live_p = fresh_si();
  const RtlExpr post1 = fresh_si();
  const RtlExpr post2 = fresh_si();
  std::vector<RtlInsn> snippet;
  snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(a, MakeMemSym(RtlMachineMode::kSi, "__m74_in"))));
  snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(live_c, RtlExpr::MakeConstInt(27))));
  snippet.push_back(
      MakeExprInsn(RtlExpr::MakeSet(live_p, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi,
                                                                a, RtlExpr::MakeConstInt(5)))));
  if (cfg->rpo_blocks.size() == 1 &&
      !HasAnyCallerSavedHardRegReferencedAfter(cfg->rpo_blocks[b], pos)) {
    const RtlExpr call_expr = RtlExpr::MakeCall(
        MakeMemSym(RtlMachineMode::kQi, "__m74_void_callee"), RtlExpr::MakeConstInt(0));
    const RtlExpr clob_ra = RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, 31));
    snippet.push_back(MakeCallExprInsn(RtlExpr::MakeParallel({call_expr, clob_ra}), {}));
  } else {
    RtlFlags vol_flags;
    vol_flags.volatil = true;
    const RtlExpr v_tmp = fresh_si();
    snippet.push_back(MakeExprInsn(
        RtlExpr::MakeSet(v_tmp, MakeMemSym(RtlMachineMode::kSi, "__m74_vol", vol_flags))));
    snippet.push_back(MakeExprInsn(
        RtlExpr::MakeSet(MakeMemSym(RtlMachineMode::kSi, "__m74_vol", vol_flags), v_tmp)));
  }
  snippet.push_back(MakeExprInsn(RtlExpr::MakeSet(
      post1, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, live_p, live_c))));
  snippet.push_back(MakeExprInsn(
      RtlExpr::MakeSet(post2, RtlExpr::MakeBinary(RtlOp::kXor, RtlMachineMode::kSi, post1, a))));
  snippet.push_back(
      MakeExprInsn(RtlExpr::MakeSet(MakeMemSym(RtlMachineMode::kSi, "__m74_sink"), post2)));

  InsertInsnsAt(&cfg->rpo_blocks[b], pos, snippet);
  cfg->sideband.max_regno = std::max(cfg->sideband.max_regno, next_p);
  RefreshStage7Liveness(cfg, profile);
  return true;
}

struct InsnDeps {
  bool eligible = false;
  absl::btree_set<int> defs;
  absl::btree_set<int> uses;
  bool reads_mem = false;
  bool writes_mem = false;
};

InsnDeps AnalyzeSimpleInsnForSwap(const RtlBasicBlock& blk, size_t idx) {
  InsnDeps deps;
  if (idx >= blk.instructions.size() || ParseRtlLoopNoteKind(blk.instructions[idx]).has_value()) {
    return deps;
  }
  auto pn = ParsePatternAndNotes(blk.instructions[idx]);
  if (!pn.ok()) {
    return deps;
  }
  for (const RtlRegNote& note : pn->reg_notes) {
    if (note.kind == RtlMachineMode::kRegLibcall || note.kind == RtlMachineMode::kRegRetval) {
      return deps;
    }
  }
  const RtlExpr& pat = pn->pattern;
  if (!pat.IsSet() || pat.children.size() != 2 || IsBlockJumpOrTerminator(pat) ||
      IsEntryParamCopy(pat) || pat.IsCallPattern() || combine_model::IsVolatileRefsP(pat)) {
    return deps;
  }
  const RtlExpr& dst = pat.SetDest();
  const RtlExpr& src = pat.SetSrc();
  if (!dst.IsPseudoReg() || dst.flags.integrated) {
    return deps;
  }
  bool has_side_effect_or_hard_cc = false;
  src.Visit([&](const RtlExpr& e) {
    if (e.op == RtlOp::kCall || e.op == RtlOp::kAsmOperands || e.op == RtlOp::kUnspecVolatile ||
        e.op == RtlOp::kPc || e.op == RtlOp::kCc0) {
      has_side_effect_or_hard_cc = true;
    }
    if (e.op == RtlOp::kMem) {
      deps.reads_mem = true;
    }
    if (e.IsReg() && !e.IsArgPointerReg()) {
      deps.uses.insert(e.RegNo());
    }
  });
  if (has_side_effect_or_hard_cc) {
    return deps;
  }
  deps.defs.insert(dst.RegNo());
  deps.eligible = true;
  return deps;
}

bool AreIndependentForAdjacentSwap(const InsnDeps& a, const InsnDeps& b) {
  if (!a.eligible || !b.eligible) {
    return false;
  }
  if ((a.writes_mem && (b.reads_mem || b.writes_mem)) ||
      (b.writes_mem && (a.reads_mem || a.writes_mem))) {
    return false;
  }
  for (int r : a.defs) {
    if (b.defs.contains(r) || b.uses.contains(r)) {
      return false;
    }
  }
  for (int r : b.defs) {
    if (a.uses.contains(r)) {
      return false;
    }
  }
  return true;
}

// `M7_5_PseudoAlphaRenameAndReorder`: applies `ApplyPseudoAlphaRename` and swaps
// an independent adjacent pair of pure pseudo-defining instructions to stress
// `combine` `LOG_LINKS` and `sched1` ordering.
bool ApplyMutationM75(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                      std::mt19937_64* rng) {
  bool mutated = ApplyPseudoAlphaRename(cfg, rng);

  std::vector<std::pair<size_t, size_t>> swappable;
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const RtlBasicBlock& blk = cfg->rpo_blocks[b];
    if (blk.instructions.size() < 2) {
      continue;
    }
    int libcall_depth = 0;
    for (size_t i = 0; i + 1 < blk.instructions.size(); ++i) {
      auto pn = ParsePatternAndNotes(blk.instructions[i]);
      if (pn.ok()) {
        for (const RtlRegNote& note : pn->reg_notes) {
          if (note.kind == RtlMachineMode::kRegLibcall) ++libcall_depth;
          if (note.kind == RtlMachineMode::kRegRetval && libcall_depth > 0) --libcall_depth;
        }
      }
      if (libcall_depth != 0) {
        continue;
      }
      const InsnDeps d0 = AnalyzeSimpleInsnForSwap(blk, i);
      const InsnDeps d1 = AnalyzeSimpleInsnForSwap(blk, i + 1);
      if (AreIndependentForAdjacentSwap(d0, d1)) {
        swappable.emplace_back(b, i);
      }
    }
  }
  if (!swappable.empty()) {
    const auto [b, i] = swappable[(*rng)() % swappable.size()];
    RtlBasicBlock& blk = cfg->rpo_blocks[b];
    std::swap(blk.instructions[i], blk.instructions[i + 1]);
    if (i + 1 < blk.rtl_insns.size()) {
      std::swap(blk.rtl_insns[i], blk.rtl_insns[i + 1]);
    } else {
      blk.SyncRtlInsnsFromInstructions();
    }
    mutated = true;
  }

  if (mutated) {
    RefreshStage7Liveness(cfg, profile);
  }
  return mutated;
}

const std::vector<CompilationProfile>& GetSweptProfiles() {
  static const auto* const k_profiles = new std::vector<CompilationProfile>{
      {.optimize_level = 0, .c_flags = {"-O0"}},
      {.optimize_level = 1, .c_flags = {"-O1"}},
      {.optimize_level = 2, .c_flags = {"-O2"}},
      {.optimize_level = 3, .c_flags = {"-O3"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips3"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips3", "-mgp64", "-mfp64"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mmad"}},
  };
  return *k_profiles;
}

bool CfgUsesWideDiOrDfMode(const RtlControlFlowGraph& cfg) {
  bool uses_wide = false;
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& raw : blk.instructions) {
      if (ParseRtlLoopNoteKind(raw).has_value()) {
        continue;
      }
      auto pn = ParsePatternAndNotes(raw);
      if (!pn.ok()) {
        continue;
      }
      pn->pattern.Visit([&](const RtlExpr& e) {
        if (e.mode == RtlMachineMode::kDi || e.mode == RtlMachineMode::kDf) {
          uses_wide = true;
        }
      });
      if (uses_wide) {
        return true;
      }
    }
  }
  return false;
}

// `M7_6_ProfileAndArchFlagSweep`: sweeps across `-O0`, `-O1`, `-O2`, `-O3`,
// `-mips1`, `-mips3`, `-mips3 -mgp64 -mfp64`, and `-mips1 -mmad`, validating
// each candidate profile via `RecogMipsInsnForCombine` and live GCC `recog`
// (`ValidateMaterializedInsnsRecognizable`) so 0 seeds are ever skipped.
bool ApplyMutationM76(RtlControlFlowGraph* cfg, CompilationProfile* profile, std::mt19937_64* rng,
                      GccContext* check_ctx, FunctionHooks* check_hooks) {
  const combine_model::CombineTargetConfig cur_tcfg =
      combine_model::CombineTargetConfig::FromProfile(*profile);
  const bool has_wide = CfgUsesWideDiOrDfMode(*cfg);
  const auto& all_profiles = GetSweptProfiles();

  std::vector<CompilationProfile> legal;
  for (const CompilationProfile& base_cand : all_profiles) {
    CompilationProfile cand = base_cand;
    cand.gp_symbol_sizes = profile->gp_symbol_sizes;
    if (cand == *profile) {
      continue;
    }
    const combine_model::CombineTargetConfig cand_tcfg =
        combine_model::CombineTargetConfig::FromProfile(cand);
    // Avoid changing 32-bit vs 64-bit GP/FP register widths when the CFG
    // already embeds `DI`/`DF` hard registers or multi-word subregs.
    if (has_wide && (cand_tcfg.target_64bit != cur_tcfg.target_64bit ||
                     cand_tcfg.target_float64 != cur_tcfg.target_float64)) {
      continue;
    }
    if (ValidateCfgRecogForProfile(*cfg, cand, check_ctx, check_hooks, /*out_err=*/nullptr)) {
      legal.push_back(std::move(cand));
    }
  }
  if (legal.empty()) {
    return false;
  }
  *profile = legal[(*rng)() % legal.size()];
  RefreshStage7Liveness(cfg, *profile);
  return true;
}

struct MutationOutcome {
  RtlControlFlowGraph mutated_cfg;
  CompilationProfile mutated_profile;
  std::vector<MutationFamily> applied_families;
};

MutationOutcome ApplyMutationPlan(const RtlControlFlowGraph& base_cfg,
                                  const CompilationProfile& base_profile, const SeedPlan& plan,
                                  GccContext* check_ctx, FunctionHooks* check_hooks) {
  MutationOutcome out;
  out.mutated_cfg = base_cfg;
  out.mutated_profile = base_profile;
  std::mt19937_64 rng(kStage7Salt ^ (static_cast<uint64_t>(plan.seed) * 0x9E3779B97F4A7C15ULL));

  for (MutationFamily fam : plan.families) {
    bool did = false;
    switch (fam) {
      case MutationFamily::kM76ProfileAndArchFlagSweep:
        did =
            ApplyMutationM76(&out.mutated_cfg, &out.mutated_profile, &rng, check_ctx, check_hooks);
        break;
      case MutationFamily::kM71ShiftMaskBitfieldChain:
        did = ApplyMutationM71(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM72CompoundMemAddrAndNarrowLoad:
        did = ApplyMutationM72(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM73CompareSccAndLargeIntArith:
        did = ApplyMutationM73(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM74CrossBlockLiveAndCallPressure:
        did = ApplyMutationM74(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM75PseudoAlphaRenameAndReorder:
        did = ApplyMutationM75(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
    }
    if (did) {
      out.applied_families.push_back(fam);
    }
  }
  return out;
}

// =============================================================================
// 5. Live-GCC Forward Ground Truth & Oracles F4-A / F4-B / F4-C
// =============================================================================

struct LiveForwardGroundTruth {
  RtlControlFlowGraph combine_out;
  RtlControlFlowGraph sched1_out;
};

RtlControlFlowGraph RunLiveGccCombineInstructions(const RtlControlFlowGraph& flow_in,
                                                  const CompilationProfile& profile,
                                                  GccContext* ctx, FunctionHooks* hooks) {
  if (!ParseProfileFlags(profile).RunsOptimizerPasses()) {
    RtlControlFlowGraph passthrough = flow_in;
    passthrough.pass = RtlPassKind::kCombine;
    return passthrough;
  }
  ctx->BeginFunction("fuzz_stage7_fwd_combine");
  hooks->ApplyCompilationProfile(profile);
  regclass_init();
  reload_completed = 0;
  ctx->MaterializeFromCfg(flow_in);
  g_rtx_equal_function_value_matters = 0;
  hooks->RunCombineInstructions();
  return ctx->DematerializeToCfg(ctx->GetInsns(), RtlPassKind::kCombine);
}

RtlControlFlowGraph RunLiveGccSched1(const RtlControlFlowGraph& combine_in,
                                     const CompilationProfile& profile, GccContext* ctx,
                                     FunctionHooks* hooks) {
  const ParsedCompilerFlags flags = ParseProfileFlags(profile);
  if (!flags.RunsOptimizerPasses() || !flags.RunsSched1()) {
    RtlControlFlowGraph passthrough = combine_in;
    passthrough.pass = RtlPassKind::kSched;
    return passthrough;
  }
  ctx->BeginFunction("fuzz_stage7_fwd_sched1");
  hooks->ApplyCompilationProfile(profile);
  regclass_init();
  reload_completed = 0;
  ctx->MaterializeFromCfg(combine_in);
  g_rtx_equal_function_value_matters = 0;
  hooks->RunScheduleInsns();
  return ctx->DematerializeToCfg(ctx->GetInsns(), RtlPassKind::kSched);
}

LiveForwardGroundTruth ComputeLiveForwardGroundTruth(const RtlControlFlowGraph& flow_in,
                                                     const CompilationProfile& profile,
                                                     GccContext* ctx, FunctionHooks* hooks) {
  LiveForwardGroundTruth gt;
  gt.combine_out = RunLiveGccCombineInstructions(flow_in, profile, ctx, hooks);
  gt.sched1_out = RunLiveGccSched1(gt.combine_out, profile, ctx, hooks);
  return gt;
}

struct OracleStats {
  bool failed = false;
  std::string oracle_name;
  std::string detail;
  bool combine_rewrote_cfg = false;
  bool sched1_rewrote_cfg = false;
  bool inv_expanded_insns = false;
  size_t num_choice_points = 0;
  bool exercised_alt1 = false;
  bool alt1_changed_cfg = false;
  size_t pipeline_backtracks = 0;
  size_t pipeline_stage_evals = 0;
};

OracleStats EvaluateStage7Oracles(const RtlControlFlowGraph& flow_in,
                                  const CompilationProfile& profile, GccContext* ctx,
                                  FunctionHooks* hooks, const FuzzStage7InverseProvider& provider,
                                  bool verify_subfunction_boundaries) {
  OracleStats stats;
  const ParsedCompilerFlags flags = ParseProfileFlags(profile);
  const LiveForwardGroundTruth gt = ComputeLiveForwardGroundTruth(flow_in, profile, ctx, hooks);
  stats.combine_rewrote_cfg = !gt.combine_out.CompareAgainst(flow_in).MatchesExactly();
  stats.sched1_rewrote_cfg = !gt.sched1_out.CompareAgainst(gt.combine_out).MatchesExactly();

  // ---------------------------------------------------------------------------
  // Oracle F4-A (Part 1): Standalone `InvertPass07Combine` + live GCC verify.
  // ---------------------------------------------------------------------------
  const RtlControlFlowGraph lifted_flow = InvertPass07Combine(gt.combine_out, profile);
  if (lifted_flow.rpo_blocks.empty() || lifted_flow.pass != RtlPassKind::kFlow) {
    stats.failed = true;
    stats.oracle_name = "Oracle F4-A (InvertPass07Combine Empty/BadPass)";
    stats.detail = absl::StrCat("InvertPass07Combine failed on combine_out:\n",
                                gt.combine_out.FormatSummary());
    return stats;
  }
  stats.inv_expanded_insns = lifted_flow.TotalInsnCount() > gt.combine_out.TotalInsnCount();

  if (!flags.RunsOptimizerPasses()) {
    const RtlCfgPassComparison cmp = lifted_flow.CompareAgainst(gt.combine_out);
    if (!cmp.MatchesExactly()) {
      stats.failed = true;
      stats.oracle_name = "Oracle F4-A (-O0 Exact Passthrough)";
      stats.detail = cmp.mismatch_detail;
      return stats;
    }
  }
  {
    ctx->BeginFunction("fuzz_stage7_verify_standalone");
    hooks->ApplyCompilationProfile(profile);
    regclass_init();
    const RightInverseVerifier verifier(ctx, hooks, &provider);
    const RightInverseResult res =
        verifier.VerifyCombineStageRightInverse(gt.combine_out, lifted_flow);
    if (!res.matches) {
      stats.failed = true;
      stats.oracle_name = "Oracle F4-A (VerifyCombineStageRightInverse / Standalone)";
      stats.detail =
          absl::StrCat("Diff: ", res.diff_detail, "\nlifted_flow:\n", lifted_flow.FormatSummary(),
                       "\ncombine_out:\n", gt.combine_out.FormatSummary());
      return stats;
    }
  }

  // ---------------------------------------------------------------------------
  // Oracle F4-A (Part 2): Choice-Aware `InvertPass07CombineWithChoices`
  // (`require_both_dispatch_modes = true`) + `alt = 1` exercise.
  // ---------------------------------------------------------------------------
  const StageStepOutput step =
      InvertPass07CombineWithChoices(gt.combine_out, profile, /*assignments=*/{}, /*guidance=*/{},
                                     /*require_both_dispatch_modes=*/true);
  if (!step.ok || step.cfg.pass != RtlPassKind::kFlow) {
    stats.failed = true;
    stats.oracle_name = "Oracle F4-A (InvertPass07CombineWithChoices alt=0)";
    stats.detail = absl::StrCat("Conflict: ", step.conflict.reason, "\ncombine_out:\n",
                                gt.combine_out.FormatSummary());
    return stats;
  }
  {
    ctx->BeginFunction("fuzz_stage7_verify_choices_alt0");
    hooks->ApplyCompilationProfile(profile);
    regclass_init();
    const RightInverseVerifier verifier(ctx, hooks, &provider);
    const RightInverseResult res =
        verifier.VerifyCombineStageRightInverse(gt.combine_out, step.cfg);
    if (!res.matches) {
      stats.failed = true;
      stats.oracle_name = "Oracle F4-A (VerifyCombineStageRightInverse / Choices alt=0)";
      stats.detail =
          absl::StrCat("Diff: ", res.diff_detail, "\nstep.cfg:\n", step.cfg.FormatSummary());
      return stats;
    }
  }
  stats.num_choice_points = step.choice_points.size();
  const ChoicePoint* first_multi_cp = nullptr;
  for (const ChoicePoint& cp : step.choice_points) {
    if (cp.num_alternatives >= 2) {
      first_multi_cp = &cp;
      break;
    }
  }
  if (first_multi_cp != nullptr) {
    stats.exercised_alt1 = true;
    StageAssignments alt1_assign;
    alt1_assign[first_multi_cp->choice_id] = 1;
    const StageStepOutput alt1_step =
        InvertPass07CombineWithChoices(gt.combine_out, profile, alt1_assign, /*guidance=*/{},
                                       /*require_both_dispatch_modes=*/true);
    if (!alt1_step.ok || alt1_step.cfg.pass != RtlPassKind::kFlow) {
      stats.failed = true;
      stats.oracle_name = "Oracle F4-A (InvertPass07CombineWithChoices alt=1)";
      stats.detail = absl::StrCat("Choice ", first_multi_cp->debug_label,
                                  " alt=1 conflict: ", alt1_step.conflict.reason);
      return stats;
    }
    stats.alt1_changed_cfg = !alt1_step.cfg.CompareAgainst(step.cfg).MatchesExactly();
    ctx->BeginFunction("fuzz_stage7_verify_choices_alt1");
    hooks->ApplyCompilationProfile(profile);
    regclass_init();
    const RightInverseVerifier verifier(ctx, hooks, &provider);
    const RightInverseResult alt1_res =
        verifier.VerifyCombineStageRightInverse(gt.combine_out, alt1_step.cfg);
    if (!alt1_res.matches) {
      stats.failed = true;
      stats.oracle_name = "Oracle F4-A (VerifyCombineStageRightInverse / Choices alt=1)";
      stats.detail = absl::StrCat("Choice ", first_multi_cp->debug_label,
                                  " alt=1 diff: ", alt1_res.diff_detail);
      return stats;
    }
  }

  // ---------------------------------------------------------------------------
  // Oracle F4-A (Part 3): Live subfunction boundary checks (`kSimplifyRtx`,
  // `kSubst`, `kTryCombine`) directly on mutated `flow_in`.
  // ---------------------------------------------------------------------------
  if (verify_subfunction_boundaries) {
    static constexpr SubfunctionId kStage7Subs[] = {
        SubfunctionId::kSimplifyRtx,
        SubfunctionId::kSubst,
        SubfunctionId::kTryCombine,
    };
    for (SubfunctionId sub_id : kStage7Subs) {
      ctx->BeginFunction("fuzz_stage7_subfn_fwd");
      hooks->ApplyCompilationProfile(profile);
      regclass_init();
      const SubfunctionBoundarySnapshot sub_snap = hooks->ExecuteSubfunctionBoundary(
          sub_id, flow_in, {}, profile.optimize_level, profile.c_flags, profile.gp_symbol_sizes);

      ctx->BeginFunction("fuzz_stage7_subfn_verify");
      hooks->ApplyCompilationProfile(profile);
      regclass_init();
      const RightInverseVerifier verifier(ctx, hooks, &provider);
      const RightInverseResult sub_res = verifier.VerifySubfunctionBoundaryRightInverse(sub_snap);
      if (!sub_res.matches) {
        stats.failed = true;
        stats.oracle_name = absl::StrCat("Oracle F4-A (VerifySubfunctionBoundaryRightInverse / ",
                                         gcc_harness::SubfunctionIdName(sub_id), ")");
        stats.detail = absl::StrCat("Diff: ", sub_res.diff_detail, "\npost_state:\n",
                                    sub_snap.post_state.FormatSummary());
        return stats;
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Oracle F4-B: Two-Stage Stage 6->7 `PipelineSolver` Composition.
  // ---------------------------------------------------------------------------
  const PipelineSolver solver = MakeStages0To6PipelineSolver(profile, RtlPassKind::kFlow,
                                                             {.start_pass = RtlPassKind::kSched});
  const PipelineSearchResult solve_res = solver.SolveFromCfg(gt.sched1_out);
  stats.pipeline_backtracks = solve_res.stats.backtracks;
  stats.pipeline_stage_evals = solve_res.stats.stage_evals;

  if (!solve_res.ok || solve_res.stage_cfgs.size() != 2 ||
      !solve_res.stage_cfgs.contains(PipelineStage::kStage6Sched1PreAlloc) ||
      !solve_res.stage_cfgs.contains(PipelineStage::kStage7Combine)) {
    stats.failed = true;
    stats.oracle_name = "Oracle F4-B (Stage 6->7 PipelineSolver SolveFromCfg)";
    stats.detail = absl::StrCat("ok=", solve_res.ok, " stages=", solve_res.stage_cfgs.size(),
                                " backtracks=", solve_res.stats.backtracks,
                                " last_conflict=", solve_res.last_conflict.reason,
                                "\nsched1_out:\n", gt.sched1_out.FormatSummary());
    return stats;
  }

  const RtlControlFlowGraph& p6 = solve_res.stage_cfgs.at(PipelineStage::kStage6Sched1PreAlloc);
  const RtlControlFlowGraph& p7 = solve_res.stage_cfgs.at(PipelineStage::kStage7Combine);
  if (p6.pass != RtlPassKind::kCombine || p7.pass != RtlPassKind::kFlow) {
    stats.failed = true;
    stats.oracle_name = "Oracle F4-B (Stage 6->7 PassKind Contract)";
    stats.detail =
        absl::StrCat("p6.pass=", static_cast<int>(p6.pass), " p7.pass=", static_cast<int>(p7.pass));
    return stats;
  }

  if (!flags.RunsOptimizerPasses()) {
    const RtlCfgPassComparison o0_cmp = p7.CompareAgainst(gt.sched1_out);
    if (!o0_cmp.MatchesExactly()) {
      stats.failed = true;
      stats.oracle_name = "Oracle F4-B (-O0 Two-Stage Exact Passthrough)";
      stats.detail = o0_cmp.mismatch_detail;
      return stats;
    }
  } else {
    if (flags.RunsSched1()) {
      ctx->BeginFunction("fuzz_stage7_verify_p6_sched1");
      hooks->ApplyCompilationProfile(profile);
      regclass_init();
      const RightInverseVerifier verifier(ctx, hooks, &provider);
      const RightInverseResult s6_res = verifier.VerifySched1StageRightInverse(gt.sched1_out, p6);
      if (!s6_res.matches) {
        stats.failed = true;
        stats.oracle_name = "Oracle F4-B (VerifySched1StageRightInverse / p6)";
        stats.detail = absl::StrCat("Diff: ", s6_res.diff_detail, "\np6:\n", p6.FormatSummary(),
                                    "\nsched1_out:\n", gt.sched1_out.FormatSummary());
        return stats;
      }
    }
    {
      ctx->BeginFunction("fuzz_stage7_verify_p7_combine");
      hooks->ApplyCompilationProfile(profile);
      regclass_init();
      const RightInverseVerifier verifier(ctx, hooks, &provider);
      const RightInverseResult s7_res = verifier.VerifyCombineStageRightInverse(p6, p7);
      if (!s7_res.matches) {
        stats.failed = true;
        stats.oracle_name = "Oracle F4-B (VerifyCombineStageRightInverse / p7)";
        stats.detail = absl::StrCat("Diff: ", s7_res.diff_detail, "\np7:\n", p7.FormatSummary(),
                                    "\np6:\n", p6.FormatSummary());
        return stats;
      }
    }
  }

  // Live two-stage forward replay (`p7` -> live GCC `combine` -> live GCC `sched1`)
  // must reproduce `sched1_out` bit-for-bit without intermediate substitution!
  const LiveForwardGroundTruth replayed = ComputeLiveForwardGroundTruth(p7, profile, ctx, hooks);
  const RtlCfgPassComparison two_stage_cmp = replayed.sched1_out.CompareAgainst(gt.sched1_out);
  if (!two_stage_cmp.MatchesExactly()) {
    stats.failed = true;
    stats.oracle_name = "Oracle F4-B (Live Two-Stage Forward Replay p7->combine->sched1)";
    stats.detail =
        absl::StrCat("Diff: ", two_stage_cmp.mismatch_detail, "\np7:\n", p7.FormatSummary(),
                     "\nreplayed.sched1_out:\n", replayed.sched1_out.FormatSummary(),
                     "\nexpected sched1_out:\n", gt.sched1_out.FormatSummary());
    return stats;
  }

  return stats;
}

// =============================================================================
// 6. Test Fixtures & Entrypoints (`seed = 0..999` + 2 Mandatory Meta-Tests)
// =============================================================================

class Pass07CombineFuzzTest : public ::testing::TestWithParam<int> {
 protected:
  static void SetUpTestSuite() {
    trace_ctx = new GccContext();
    trace_hooks = new FunctionHooks(trace_ctx);
    verify_ctx = new GccContext();
    verify_hooks = new FunctionHooks(verify_ctx);
    provider = new FuzzStage7InverseProvider();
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
  static FuzzStage7InverseProvider* provider;
};

GccContext* Pass07CombineFuzzTest::trace_ctx = nullptr;
FunctionHooks* Pass07CombineFuzzTest::trace_hooks = nullptr;
GccContext* Pass07CombineFuzzTest::verify_ctx = nullptr;
FunctionHooks* Pass07CombineFuzzTest::verify_hooks = nullptr;
FuzzStage7InverseProvider* Pass07CombineFuzzTest::provider = nullptr;

TEST_P(Pass07CombineFuzzTest, SeededStage7DifferentialAndTwoStageFuzz) {
  const int seed = GetParam();
  const SeedPlan plan = BuildSeedPlan(seed);
  const CachedStage7Seed& snap = GetCachedStage7Seed(plan.pool_idx, trace_ctx, trace_hooks);
  ASSERT_TRUE(snap.valid) << "Failed to capture Stage 7 seed snapshot for pool_idx="
                          << plan.pool_idx << " (" << snap.name << ")";

  const MutationOutcome outcome =
      ApplyMutationPlan(snap.flow_pre, snap.base_profile, plan, verify_ctx, verify_hooks);

  // Validate legality via real GCC `recog` before invoking oracles (0 skipped seeds!).
  verify_ctx->BeginFunction("fuzz_stage7_recog_gate");
  verify_hooks->ApplyCompilationProfile(outcome.mutated_profile);
  regclass_init();
  reload_completed = 0;
  verify_ctx->MaterializeFromCfg(outcome.mutated_cfg);
  std::string bad_insn;
  ASSERT_TRUE(verify_hooks->ValidateMaterializedInsnsRecognizable(&bad_insn))
      << "Illegal mutated RTL on seed=" << seed << " (" << snap.name << ", flags=["
      << absl::StrJoin(outcome.mutated_profile.c_flags, " ") << "]): " << bad_insn << "\nCFG:\n"
      << outcome.mutated_cfg.FormatSummary();

  const OracleStats stats =
      EvaluateStage7Oracles(outcome.mutated_cfg, outcome.mutated_profile, verify_ctx, verify_hooks,
                            *provider, /*verify_subfunction_boundaries=*/true);
  if (stats.failed) {
    std::string fams_str;
    for (MutationFamily f : outcome.applied_families) {
      if (!fams_str.empty()) absl::StrAppend(&fams_str, "+");
      absl::StrAppend(&fams_str, MutationFamilyName(f));
    }
    const RtlControlFlowGraph shrunk = GreedyShrinkRtlCfg(
        outcome.mutated_cfg, outcome.mutated_profile, /*reload_completed=*/false,
        [&](const RtlControlFlowGraph& cand) {
          if (!ValidateCfgRecogForProfile(cand, outcome.mutated_profile, verify_ctx, verify_hooks,
                                          /*out_err=*/nullptr)) {
            return false;
          }
          const OracleStats sub =
              EvaluateStage7Oracles(cand, outcome.mutated_profile, verify_ctx, verify_hooks,
                                    *provider, /*verify_subfunction_boundaries=*/true);
          return sub.failed && sub.oracle_name == stats.oracle_name;
        });
    FAIL() << stats.oracle_name << " FAILED on seed=" << seed << " (pool_idx=" << plan.pool_idx
           << ", name=" << snap.name << ", opt=" << outcome.mutated_profile.optimize_level
           << ", flags=[" << absl::StrJoin(outcome.mutated_profile.c_flags, " ") << "], mutations=["
           << fams_str << "])\nDetail:\n"
           << stats.detail << "\nShrunk reproducer (" << shrunk.rpo_blocks.size() << " blocks, "
           << shrunk.TotalInsnCount() << " insns):\n"
           << shrunk.FormatSummary();
  }

  RecordProperty("opt_level", outcome.mutated_profile.optimize_level);
  RecordProperty("flags", absl::StrJoin(outcome.mutated_profile.c_flags, " "));
  RecordProperty("combine_rewrote_cfg", stats.combine_rewrote_cfg ? 1 : 0);
  RecordProperty("sched1_rewrote_cfg", stats.sched1_rewrote_cfg ? 1 : 0);
  RecordProperty("inv_expanded_insns", stats.inv_expanded_insns ? 1 : 0);
  RecordProperty("num_choice_points", static_cast<int>(stats.num_choice_points));
  RecordProperty("exercised_alt1", stats.exercised_alt1 ? 1 : 0);
  RecordProperty("alt1_changed_cfg", stats.alt1_changed_cfg ? 1 : 0);
  RecordProperty("pipeline_backtracks", static_cast<int>(stats.pipeline_backtracks));
  RecordProperty("pipeline_stage_evals", static_cast<int>(stats.pipeline_stage_evals));
}

INSTANTIATE_TEST_SUITE_P(Pass07CombineFuzz1000Seeds, Pass07CombineFuzzTest,
                         ::testing::Range(0, kNumFuzzSeeds),
                         [](const ::testing::TestParamInfo<int>& info) {
                           return absl::StrFormat("Seed%04d", info.param);
                         });

// Meta-Test 1: proves all 20 clean-room micro-kernels, all 150 stratified corpus
// indices across all 7 base profiles, all 6 mutation families (`M7_1..M7_6`),
// all 8 swept compiler/arch profiles, and non-trivial live `combine` rewrites
// genuinely fire with `recog`-valid RTL.
TEST(Pass07CombineFuzzCoverageTest, ExercisesAllSeedPoolsProfilesAndMutationFamilies) {
  EXPECT_EQ(GetSyntheticMicroKernels().size(), static_cast<size_t>(kNumMicroKernels));
  const auto& corpus_indices = GetCachedStratifiedCorpusIndices();
  EXPECT_EQ(corpus_indices.size(), static_cast<size_t>(kNumStratifiedCorpusSeeds));

  const auto& all_cases = GetSharedRoundTripTestCases();
  const auto& base_profiles = GetRoundTripCompilerFlagProfiles();
  absl::btree_map<size_t, int> base_profile_counts;
  for (size_t idx : corpus_indices) {
    ASSERT_LT(idx, all_cases.size());
    for (size_t p = 0; p < base_profiles.size(); ++p) {
      if (all_cases[idx].options.c_flags == base_profiles[p].c_flags) {
        ++base_profile_counts[p];
        break;
      }
    }
  }
  EXPECT_EQ(base_profile_counts.size(), base_profiles.size());
  for (size_t p = 0; p < base_profiles.size(); ++p) {
    EXPECT_GE(base_profile_counts[p], 21)
        << "Base profile " << base_profiles[p].suffix << " under-represented";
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
    EXPECT_GT(family_plan_counts[f], 200) << "Family " << f << " under-represented";
  }

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  FuzzStage7InverseProvider provider;
  int live_combine_rewrites = 0;
  int live_choice_points = 0;
  int live_inv_expansions = 0;
  for (int k = 0; k < kNumMicroKernels; ++k) {
    const CachedStage7Seed& mk = GetCachedStage7Seed(k, &ctx, &hooks);
    ASSERT_TRUE(mk.valid) << "Micro-kernel " << k << " (" << mk.name << ") invalid";
    EXPECT_GE(mk.flow_pre.TotalInsnCount(), 2u) << mk.name;
    const LiveForwardGroundTruth gt =
        ComputeLiveForwardGroundTruth(mk.flow_pre, mk.base_profile, &ctx, &hooks);
    if (!gt.combine_out.CompareAgainst(mk.flow_pre).MatchesExactly()) {
      ++live_combine_rewrites;
    }
    const StageStepOutput step = InvertPass07CombineWithChoices(
        gt.combine_out, mk.base_profile, {}, {}, /*require_both_dispatch_modes=*/true);
    EXPECT_TRUE(step.ok) << mk.name << ": " << step.conflict.reason;
    if (!step.choice_points.empty()) {
      ++live_choice_points;
    }
    if (step.cfg.TotalInsnCount() > gt.combine_out.TotalInsnCount()) {
      ++live_inv_expansions;
    }
  }
  EXPECT_GE(live_combine_rewrites, 12) << "Expected non-trivial live GCC combine activity";
  EXPECT_GE(live_choice_points, 10) << "Expected Stage 7 ChoicePoints across micro-kernels";
  EXPECT_GE(live_inv_expansions, 8) << "Expected genuine Stage 7 Tier-1 expansions";

  // Verify every single mutation family (`M7_1..M7_6`) fires non-vacuously and
  // emits `recog`-valid RTL on multi-block `-O2` kernel 10 (`Mk11MultiBlockDiamondCrossLive`).
  const CachedStage7Seed& mk11 = GetCachedStage7Seed(/*pool_idx=*/10, &ctx, &hooks);
  ASSERT_TRUE(mk11.valid);
  for (int f = 0; f < kNumMutationFamilies; ++f) {
    SeedPlan single_plan;
    single_plan.seed = 400 + f * 17;
    single_plan.pool_idx = 10;
    single_plan.families = {static_cast<MutationFamily>(f)};
    const MutationOutcome out =
        ApplyMutationPlan(mk11.flow_pre, mk11.base_profile, single_plan, &ctx, &hooks);
    const bool changed = (!out.applied_families.empty()) &&
                         (out.mutated_profile != mk11.base_profile ||
                          !out.mutated_cfg.CompareAgainst(mk11.flow_pre).MatchesExactly());
    EXPECT_TRUE(changed) << "Mutation family " << MutationFamilyName(static_cast<MutationFamily>(f))
                         << " was vacuous";
    std::string bad_insn;
    EXPECT_TRUE(
        ValidateCfgRecogForProfile(out.mutated_cfg, out.mutated_profile, &ctx, &hooks, &bad_insn))
        << "Mutation family " << MutationFamilyName(static_cast<MutationFamily>(f))
        << " emitted unrecognized RTL: " << bad_insn;
  }

  // Verify ALL 8 swept compiler/arch profiles in `M7_6` are reachable and `recog`-valid.
  absl::btree_set<std::string> swept_flag_keys;
  const CachedStage7Seed& mk1 = GetCachedStage7Seed(/*pool_idx=*/0, &ctx, &hooks);
  const CachedStage7Seed& mk17 = GetCachedStage7Seed(/*pool_idx=*/16, &ctx, &hooks);
  ASSERT_TRUE(mk1.valid);
  ASSERT_TRUE(mk17.valid);
  for (int trial = 0; trial < 90; ++trial) {
    SeedPlan sweep_plan;
    sweep_plan.seed = trial;
    const int mod = trial % 3;
    sweep_plan.pool_idx = (mod == 0) ? 0 : ((mod == 1) ? 10 : 16);
    sweep_plan.families = {MutationFamily::kM76ProfileAndArchFlagSweep};
    const CachedStage7Seed& base = (mod == 0) ? mk1 : ((mod == 1) ? mk11 : mk17);
    const MutationOutcome out =
        ApplyMutationPlan(base.flow_pre, base.base_profile, sweep_plan, &ctx, &hooks);
    swept_flag_keys.insert(absl::StrJoin(out.mutated_profile.c_flags, " "));
  }
  for (const CompilationProfile& expected : GetSweptProfiles()) {
    const std::string key = absl::StrJoin(expected.c_flags, " ");
    EXPECT_TRUE(swept_flag_keys.contains(key))
        << "Swept profile [" << key << "] was never exercised by M7_6";
  }

  // Also check unmutated subfunction snapshots on `mk11` via
  // `VerifySubfunctionBoundaryRightInverse`.
  ASSERT_TRUE(mk11.snap_simplify.has_value());
  ASSERT_TRUE(mk11.snap_subst.has_value());
  ASSERT_TRUE(mk11.snap_try_combine.has_value());
  for (const SubfunctionBoundarySnapshot* snap :
       {&*mk11.snap_simplify, &*mk11.snap_subst, &*mk11.snap_try_combine}) {
    ctx.BeginFunction("fuzz_stage7_meta_subfn");
    hooks.ApplyCompilationProfile(mk11.base_profile);
    regclass_init();
    const RightInverseVerifier verifier(&ctx, &hooks, &provider);
    const RightInverseResult res = verifier.VerifySubfunctionBoundaryRightInverse(*snap);
    EXPECT_TRUE(res.matches) << gcc_harness::SubfunctionIdName(snap->subfunction_id) << ": "
                             << res.diff_detail;
  }
}

bool CfgContainsConstIntVal(const RtlControlFlowGraph& cfg, int64_t target_val) {
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& raw : blk.instructions) {
      auto pn = ParsePatternAndNotes(raw);
      if (!pn.ok()) {
        continue;
      }
      bool hit = false;
      pn->pattern.Visit([&](const RtlExpr& e) {
        if (e.IsConstInt() && e.IntVal() == target_val) {
          hit = true;
        }
      });
      if (hit) {
        return true;
      }
    }
  }
  return false;
}

// Meta-Test 2 (Oracle F4-C): verifies `GreedyShrinkRtlCfg` deterministically
// shrinks a synthetic failing `.05.flow` CFG down to `<= 3` insns preserving
// the triggering AST node.
TEST(Pass07CombineFuzzShrinkerTest, GreedyShrinkerReducesFailingInputToMinimalReproducer) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kFlow;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  for (int i = 0; i < 12; ++i) {
    const int pseudo = 72 + i;
    const int64_t val = (i == 6) ? kShrinkTriggerConst : static_cast<int64_t>(i + 1);
    cfg.rpo_blocks[0].AddInsn(MakeExprInsn(RtlExpr::MakeSet(
        RtlExpr::MakeReg(RtlMachineMode::kSi, pseudo), RtlExpr::MakeConstInt(val))));
  }
  RtlExpr ret_reg = RtlExpr::MakeReg(RtlMachineMode::kSi, 2);
  ret_reg.flags.integrated = true;
  cfg.rpo_blocks[0].AddInsn(
      MakeExprInsn(RtlExpr::MakeSet(ret_reg, RtlExpr::MakeReg(RtlMachineMode::kSi, 78))));
  cfg.rpo_blocks[0].AddInsn(MakeExprInsn(RtlExpr::MakeUse(ret_reg)));
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2"}};
  RefreshStage7Liveness(&cfg, prof);

  const RtlControlFlowGraph shrunk = GreedyShrinkRtlCfg(
      cfg, prof, /*reload_completed=*/false, [](const RtlControlFlowGraph& cand) {
        return CfgContainsConstIntVal(cand, kShrinkTriggerConst);
      });
  EXPECT_LE(shrunk.TotalInsnCount(), 3u);
  EXPECT_TRUE(CfgContainsConstIntVal(shrunk, kShrinkTriggerConst));
}

}  // namespace
}  // namespace rom_nom_nom::lifter
