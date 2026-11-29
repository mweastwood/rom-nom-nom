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
#include "lifter/invert_do_cross_jump.h"
#include "lifter/pass02_jump2_cross_jump.h"
#include "lifter/rtl_cfg_utils.h"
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
constexpr uint64_t kStage2Salt = 0x57A6E2F400ULL;

constexpr int kMipsSpReg = 29;
constexpr int kMipsFpReg = 30;
constexpr int kMipsRaReg = 31;
constexpr int kShrinkTriggerConst = 24242;

class FuzzStage2InverseProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertDoCrossJump(const RtlControlFlowGraph& jump2_cfg_x) const override {
    return lifter::InvertPass02Jump2CrossJump(jump2_cfg_x);
  }

  RtlControlFlowGraph InvertDoCrossJump(const RtlControlFlowGraph& jump2_cfg_x,
                                        const CompilationProfile& profile) const override {
    return lifter::InvertPass02Jump2CrossJump(jump2_cfg_x, profile);
  }
};

enum class MutationFamily : int {
  kM21SharedSuffixCrossJumpInjection = 0,
  kM22NoopMoveInjection = 1,
  kM23JumpChainAndEmptyBlock = 2,
  kM24UnreachableDeadBlock = 3,
  kM25ReturnAndSwitchTailPerturb = 4,
  kM26ProfileAndHardRegRename = 5,
};

constexpr int kNumMutationFamilies = 6;

std::string_view MutationFamilyName(MutationFamily fam) {
  switch (fam) {
    case MutationFamily::kM21SharedSuffixCrossJumpInjection:
      return "M2_1_SharedSuffixCrossJumpInjection";
    case MutationFamily::kM22NoopMoveInjection:
      return "M2_2_NoopMoveInjection";
    case MutationFamily::kM23JumpChainAndEmptyBlock:
      return "M2_3_JumpChainAndEmptyBlock";
    case MutationFamily::kM24UnreachableDeadBlock:
      return "M2_4_UnreachableDeadBlock";
    case MutationFamily::kM25ReturnAndSwitchTailPerturb:
      return "M2_5_ReturnAndSwitchTailPerturb";
    case MutationFamily::kM26ProfileAndHardRegRename:
      return "M2_6_ProfileAndHardRegRename";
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

int OptLevelFromFlags(const std::vector<std::string>& c_flags) {
  for (const std::string& f : c_flags) {
    if (f == "-O0") return 0;
    if (f == "-O1" || f == "-O") return 1;
    if (f == "-O2") return 2;
    if (f == "-O3") return 3;
  }
  return 2;
}

void InsertSortedUnique(std::vector<int>* vec, int val) {
  auto it = std::lower_bound(vec->begin(), vec->end(), val);
  if (it == vec->end() || *it != val) {
    vec->insert(it, val);
  }
}

// =============================================================================
// 1. Seed Pool: 20 Clean-Room ANSI C89 Micro-Kernels + 150 Stratified Corpus
// =============================================================================

const std::vector<RoundTripTestCase>& GetSyntheticMicroKernels() {
  static const auto* const k_kernels = new std::vector<RoundTripTestCase>{
      // 01: Classic 2-arm diamond with shared arithmetic + store tail before join.
      {
          .test_name = "Mk01TwoArmDiamondSharedTail",
          .function_name = "Mk01TwoArmDiamondSharedTail",
          .original_c = R"(
s32 Mk01TwoArmDiamondSharedTail(s32* out, s32 sel, s32 a, s32 b) {
    s32 v;
    if (sel == 0) {
        v = (a + 7) ^ 0x15;
        v = (v << 2) + b;
        out[0] = v;
        return v + 3;
    } else {
        v = (b - 9) ^ 0x15;
        v = (v << 2) + b;
        out[0] = v;
        return v + 3;
    }
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      },
      // 02: 3-arm converging if/else-if/else with shared cross-jumped tail.
      {
          .test_name = "Mk02ThreeArmCascadedCrossJump",
          .function_name = "Mk02ThreeArmCascadedCrossJump",
          .original_c = R"(
s32 Mk02ThreeArmCascadedCrossJump(s32* dst, s32 mode, s32 x, s32 y) {
    s32 t;
    if (mode == 0) {
        t = x + 11;
    } else if (mode == 1) {
        t = y - 17;
    } else {
        t = (x ^ y) + 23;
    }
    t = (t * 3) ^ 0x33;
    dst[0] = t;
    dst[1] = t + y;
    return t + dst[0];
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 03: 2-arm diamond sharing call setup + call + post-call return tail.
      {
          .test_name = "Mk03SharedTailBeforeCallAndReturn",
          .function_name = "Mk03SharedTailBeforeCallAndReturn",
          .original_c = R"(
extern s32 ExtSink03(s32 x, s32 y, f64 d);
s32 Mk03SharedTailBeforeCallAndReturn(s32 sel, s32 a, f64 d) {
    if (sel > 0) {
        return ExtSink03(a + 5, 42, d * 1.5) + 9;
    }
    return ExtSink03(a - 5, 42, d + 2.25) + 9;
}
)",
          .options = {.c_flags = {"-O2", "-mips2"}},
      },
      // 04: Zero-frame leaf short-circuit disjunction triggering `HAVE_return`.
      {
          .test_name = "Mk04ZeroFrameLeafShortCircuitReturn",
          .function_name = "Mk04ZeroFrameLeafShortCircuitReturn",
          .original_c = R"(
s32 Mk04ZeroFrameLeafShortCircuitReturn(s32 a, s32 b, s32 c) {
    if (a == 0) {
        return b != 0;
    }
    if (b < 0) {
        return c != 0;
    }
    return (a ^ c) != 0;
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      },
      // 05: Zero-frame leaf with multiple early returns and fallthrough return.
      {
          .test_name = "Mk05ZeroFrameLeafMultiEarlyReturn",
          .function_name = "Mk05ZeroFrameLeafMultiEarlyReturn",
          .original_c = R"(
s32 Mk05ZeroFrameLeafMultiEarlyReturn(const s32* p, s32 k) {
    if (k < 0) return -1;
    if (k == 0) return p[0];
    if (k == 1) return p[1] + 5;
    if (k == 2) return p[2] ^ 7;
    return p[0] + p[1] + k;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 06: Non-zero-frame function with callee-saved regs + multiple early returns.
      {
          .test_name = "Mk06NonZeroFrameSharedEpilogueJump",
          .function_name = "Mk06NonZeroFrameSharedEpilogueJump",
          .original_c = R"(
extern s32 ExtWork06(s32 x, s32 y);
s32 Mk06NonZeroFrameSharedEpilogueJump(const s32* p, s32 a, s32 b) {
    s32 s0 = p[0] + a;
    s32 s1 = p[1] - b;
    if (a < 0) {
        return ExtWork06(s0, 1) + s1;
    }
    if (b < 0) {
        return ExtWork06(s1, 2) + s0;
    }
    return ExtWork06(s0 ^ s1, 3) + s0 + s1;
}
)",
          .options = {.c_flags = {"-O2", "-mips2"}},
      },
      // 07: Switch `ADDR_VEC` tablejump with shared trailing sequences across arms.
      {
          .test_name = "Mk07SwitchAddrVecSharedTails",
          .function_name = "Mk07SwitchAddrVecSharedTails",
          .original_c = R"(
s32 Mk07SwitchAddrVecSharedTails(s32* out, s32 op, s32 a, s32 b) {
    s32 v = a;
    switch (op) {
        case 0: v = a + 1; out[0] = v ^ b; break;
        case 1: v = a + 2; out[0] = v ^ b; break;
        case 2: v = b + 3; out[0] = v ^ b; break;
        case 3: v = a - b; out[1] = v + 7; break;
        case 4: v = a ^ b; out[1] = v + 7; break;
        case 5: v = b << 2; out[0] = v ^ b; break;
        default: v = 0; break;
    }
    return v + out[0];
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      },
      // 08: Non-leaf switch `ADDR_VEC` with calls and shared tails.
      {
          .test_name = "Mk08SwitchWithCallsAndEarlyReturns",
          .function_name = "Mk08SwitchWithCallsAndEarlyReturns",
          .original_c = R"(
extern s32 ExtSw08(s32 x, s32 y);
s32 Mk08SwitchWithCallsAndEarlyReturns(s32 op, s32 a, s32 b) {
    switch (op) {
        case 0: return ExtSw08(a + 1, b) + 11;
        case 1: return ExtSw08(a - 1, b) + 11;
        case 2: return ExtSw08(b + 2, a) + 11;
        case 3: return a + b + 3;
        case 4: return a - b + 3;
        default: return ExtSw08(a, b) ^ 5;
    }
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 09: Entry-arg `SI` copy surviving loop & branch (noop self-move restoration).
      {
          .test_name = "Mk09EntryArgNoopSelfMoveGprSi",
          .function_name = "Mk09EntryArgNoopSelfMoveGprSi",
          .original_c = R"(
s32 Mk09EntryArgNoopSelfMoveGprSi(const s32* p, s32 n, s32 seed, s32 stride) {
    s32 acc = seed;
    s32 i;
    for (i = 0; i < n; ++i) {
        acc += p[i * stride];
        if ((acc & 1) != 0) {
            acc ^= seed;
        }
    }
    return acc + stride;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 10: 64-bit `DI` and `DF` entry args across loops and branches.
      {
          .test_name = "Mk10EntryArgNoopSelfMoveDiDf",
          .function_name = "Mk10EntryArgNoopSelfMoveDiDf",
          .original_c = R"(
s64 Mk10EntryArgNoopSelfMoveDiDf(s64 a, s64 b, f64 x, s32 cond) {
    s64 r = a;
    if (cond > 0) {
        r = a + b + (s64)(s32)(x * 2.0);
    } else {
        r = a - b + (s64)(s32)(x * 2.0);
    }
    return r + a;
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      },
      // 11: Single-precision `SF` cross-branch computation + call.
      {
          .test_name = "Mk11EntryArgNoopSelfMoveSfFpr",
          .function_name = "Mk11EntryArgNoopSelfMoveSfFpr",
          .original_c = R"(
extern f32 ExtFp11(f32 x, f32 y);
f32 Mk11EntryArgNoopSelfMoveSfFpr(f32 a, f32 b, s32 cond) {
    f32 t;
    if (cond != 0) {
        t = a * 1.5f + b;
    } else {
        t = a * 0.5f + b;
    }
    return ExtFp11(t, b) + t * 2.0f;
}
)",
          .options = {.c_flags = {"-O2", "-mips2"}},
      },
      // 12: Multi-call with `mul`/`div` (`HI`/`LO` MD output) & mixed GPR/FPR args.
      {
          .test_name = "Mk12CallArgAndMdOutputNoopMoves",
          .function_name = "Mk12CallArgAndMdOutputNoopMoves",
          .original_c = R"(
extern s32 ExtMd12(s32 x, f32 f, f64 d);
s32 Mk12CallArgAndMdOutputNoopMoves(s32 a, s32 b, f32 f, f64 d) {
    s32 q = a / (b | 1);
    s32 m = a * (b + 3);
    s32 r1 = ExtMd12(q + m, f, d);
    s32 r2 = ExtMd12(r1 ^ m, f + 1.0f, d * 0.5);
    return r1 + r2 + q;
}
)",
          .options = {.c_flags = {"-O2", "-mips1"}},
      },
      // 13: Nested `if`/`while` with `continue`/`break` creating jump chains.
      {
          .test_name = "Mk13EmptyForwardingAndJumpChains",
          .function_name = "Mk13EmptyForwardingAndJumpChains",
          .original_c = R"(
s32 Mk13EmptyForwardingAndJumpChains(const s32* p, s32 n) {
    s32 i = 0;
    s32 sum = 0;
    while (i < n) {
        s32 v = p[i++];
        if (v == 0) {
            continue;
        }
        if (v < 0) {
            if (v < -100) {
                break;
            }
            sum -= v;
            continue;
        }
        sum += v;
    }
    return sum;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 14: Branch-around-jump and negated condition diamond with shared store.
      {
          .test_name = "Mk14BranchAroundJumpAndDiamond",
          .function_name = "Mk14BranchAroundJumpAndDiamond",
          .original_c = R"(
void Mk14BranchAroundJumpAndDiamond(s32* dst, s32 a, s32 b, s32 c) {
    s32 r = 0;
    if (a > 0 && b > 0) {
        r = a + b + 4;
    } else if (c != 0) {
        r = c * 2 + 4;
    } else {
        r = -1;
    }
    dst[0] = r;
    dst[1] = r ^ 0x55;
}
)",
          .options = {.c_flags = {"-O2", "-mips2"}},
      },
      // 15: Cascaded pure fallthrough store tails into struct pointer.
      {
          .test_name = "Mk15ChainedPureFallthroughStoreTails",
          .function_name = "Mk15ChainedPureFallthroughStoreTails",
          .original_c = R"(
struct Pair15 { s32 x; s32 y; s32 z; };
void Mk15ChainedPureFallthroughStoreTails(struct Pair15* p, s32 sel, s32 a, s32 b) {
    if (sel == 0) {
        p->x = a;
        p->y = b;
        p->z = 1;
        return;
    }
    if (sel == 1) {
        p->x = b;
        p->y = b;
        p->z = 1;
        return;
    }
    p->x = a ^ b;
    p->y = b;
    p->z = 1;
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      },
      // 16: `-O1` early return value moves before conditional jump.
      {
          .test_name = "Mk16EarlyReturnValueNoopMoves",
          .function_name = "Mk16EarlyReturnValueNoopMoves",
          .original_c = R"(
s32 Mk16EarlyReturnValueNoopMoves(const s32* p, s32 a, s32 b) {
    s32 res = p[0] + a;
    if (a == b) {
        return res;
    }
    if (a > b) {
        res = p[1] - b;
        return res;
    }
    return res + p[2];
}
)",
          .options = {.c_flags = {"-O1"}},
      },
      // 17: `-O1 -mips1 -mcpu=r3000` converging branches + mul/div without `sched2`.
      {
          .test_name = "Mk17O1Mips1CrossJumpAndNoop",
          .function_name = "Mk17O1Mips1CrossJumpAndNoop",
          .original_c = R"(
s32 Mk17O1Mips1CrossJumpAndNoop(s32* out, s32 sel, s32 a, s32 b) {
    s32 v;
    if (sel != 0) {
        v = a * (b + 1);
    } else {
        v = a / (b | 1);
    }
    out[0] = v + 7;
    out[1] = v - 3;
    return v;
}
)",
          .options = {.c_flags = {"-O1", "-mips1", "-mcpu=r3000"}},
      },
      // 18: `-O0` unoptimized multi-branch + switch + call (`optimize_level == 0`).
      {
          .test_name = "Mk18O0UnoptimizedControlFlow",
          .function_name = "Mk18O0UnoptimizedControlFlow",
          .original_c = R"(
extern s32 ExtO018(s32 x);
s32 Mk18O0UnoptimizedControlFlow(s32 op, s32 a, s32 b) {
    s32 r = a + b;
    switch (op) {
        case 0: r += 1; break;
        case 1: r -= 2; break;
        case 2: r ^= 3; break;
        case 3: r = ExtO018(r); break;
        default: r = b; break;
    }
    return r;
}
)",
          .options = {.c_flags = {"-O0"}},
      },
      // 19: `-O3 -mips2` loop + diamond with shared arithmetic/store tail + calls.
      {
          .test_name = "Mk19O3Mips2LoopAndCrossJump",
          .function_name = "Mk19O3Mips2LoopAndCrossJump",
          .original_c = R"(
extern s32 ExtO319(s32 x);
s32 Mk19O3Mips2LoopAndCrossJump(s32* buf, s32 n, s32 k) {
    s32 i;
    s32 acc = 0;
    for (i = 0; i < n; ++i) {
        s32 x = buf[i];
        if ((x & 3) == 0) {
            x = (x + k) ^ 0x11;
            buf[i] = x;
            acc += x;
        } else if ((x & 3) == 1) {
            x = (x - k) ^ 0x11;
            buf[i] = x;
            acc += x;
        } else {
            acc += ExtO319(x);
        }
    }
    return acc;
}
)",
          .options = {.c_flags = {"-O3", "-mips2"}},
      },
      // 20: Mixed FP/GPR diamond with `const_double`, calls, and shared return.
      {
          .test_name = "Mk20SharedReturnWithFpAndCalls",
          .function_name = "Mk20SharedReturnWithFpAndCalls",
          .original_c = R"(
extern f64 ExtFp20(f64 a, f64 b);
f64 Mk20SharedReturnWithFpAndCalls(f64 x, f64 y, s32 sel) {
    f64 r;
    if (sel == 0) {
        r = ExtFp20(x + 1.25, y);
        return r * 2.0 + 0.5;
    }
    if (sel == 1) {
        r = ExtFp20(x - 1.25, y);
        return r * 2.0 + 0.5;
    }
    r = x * y;
    return r * 2.0 + 0.5;
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      },
  };
  return *k_kernels;
}

const std::vector<size_t>& GetCachedStratifiedCorpusIndices() {
  static const auto* const k_indices =
      new std::vector<size_t>(GetStratifiedCorpusCaseIndices(kNumStratifiedCorpusSeeds));
  return *k_indices;
}

struct CachedStage2Seed {
  std::string name;
  CompilationProfile base_profile;
  RtlControlFlowGraph sched2_pre;
  bool valid = false;
};

const CachedStage2Seed& GetCachedStage2Seed(int pool_idx, GccContext* trace_ctx,
                                            FunctionHooks* trace_hooks) {
  static auto* const k_cache = new absl::btree_map<int, CachedStage2Seed>();
  if (auto it = k_cache->find(pool_idx); it != k_cache->end()) {
    return it->second;
  }

  FunctionCompilationTrace live_trace;
  const FunctionCompilationTrace* trace_ptr = nullptr;
  std::string seed_name;
  if (pool_idx < kNumMicroKernels) {
    const RoundTripTestCase& tc = GetSyntheticMicroKernels()[static_cast<size_t>(pool_idx)];
    seed_name = tc.test_name;
    trace_ctx->BeginFunction("fuzz_stage2_seed");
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
      CachedStage2Seed invalid;
      invalid.name = std::move(seed_name);
      auto [it, _] = k_cache->emplace(pool_idx, std::move(invalid));
      return it->second;
    }
    trace_ptr = *cached_trace;
  }
  const FunctionCompilationTrace& trace = *trace_ptr;

  CachedStage2Seed snap;
  snap.name = std::move(seed_name);
  snap.base_profile = trace.stage0_input.profile;

  for (const SubfunctionBoundarySnapshot& s : trace.subfunction_snapshots) {
    if (s.subfunction_id == SubfunctionId::kDoCrossJump) {
      snap.sched2_pre = s.pre_state;
      break;
    }
  }
  if (snap.sched2_pre.rpo_blocks.empty()) {
    if (auto it = trace.pass_snapshots.find(RtlPassKind::kSched2);
        it != trace.pass_snapshots.end()) {
      snap.sched2_pre = it->second;
    }
  }
  snap.sched2_pre.pass = RtlPassKind::kSched2;
  snap.valid = !snap.sched2_pre.rpo_blocks.empty();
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
  std::mt19937_64 rng(kStage2Salt + static_cast<uint64_t>(seed));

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
  //   M2_6 (profile sweep + hard-reg rename) -> M2_1 (shared suffix cross-jump) ->
  //   M2_5 (return & switch tail perturb) -> M2_2 (noop move injection) ->
  //   M2_3 (jump chain & empty block) -> M2_4 (unreachable dead block).
  static constexpr MutationFamily kCompositionOrder[kNumMutationFamilies] = {
      MutationFamily::kM26ProfileAndHardRegRename,
      MutationFamily::kM21SharedSuffixCrossJumpInjection,
      MutationFamily::kM25ReturnAndSwitchTailPerturb,
      MutationFamily::kM22NoopMoveInjection,
      MutationFamily::kM23JumpChainAndEmptyBlock,
      MutationFamily::kM24UnreachableDeadBlock,
  };
  for (MutationFamily fam : kCompositionOrder) {
    if (selected.contains(static_cast<int>(fam))) {
      plan.families.push_back(fam);
    }
  }
  return plan;
}

// =============================================================================
// 3. Stage 2 Safe AST Inspection, CFG Rebuilding, & Liveness Helpers
// =============================================================================

bool IsCodeLabelOrNote(const RtlExpr& pat) {
  return pat.op == RtlOp::kCodeLabel || pat.op == RtlOp::kNote || pat.op == RtlOp::kBarrier;
}

bool IsReturnValueUseOrClobber(const RtlExpr& pat) {
  return pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber;
}

bool CfgContainsReturnOp(const RtlControlFlowGraph& cfg) {
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& raw : blk.instructions) {
      const auto parsed = ParsePatternAndNotes(raw);
      if (!parsed.ok()) {
        continue;
      }
      bool found = false;
      parsed->pattern.Visit([&](const RtlExpr& node) {
        if (node.op == RtlOp::kReturn) {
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

bool CfgReferencesHardReg(const RtlControlFlowGraph& cfg, int target_reg) {
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& raw : blk.instructions) {
      const auto parsed = ParsePatternAndNotes(raw);
      if (parsed.ok() && SubtreeReferencesHardReg(parsed->pattern, target_reg)) {
        return true;
      }
    }
  }
  return false;
}

bool CfgHasCallOrSpAdjust(const RtlControlFlowGraph& cfg) {
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& raw : blk.instructions) {
      const auto parsed = ParsePatternAndNotes(raw);
      if (!parsed.ok()) {
        continue;
      }
      if (ContainsCallInExpr(parsed->pattern)) {
        return true;
      }
      std::vector<int> defs;
      CollectDefinedRegs(parsed->pattern, &defs);
      if (std::find(defs.begin(), defs.end(), kMipsSpReg) != defs.end()) {
        return true;
      }
    }
  }
  return false;
}

bool IsZeroFrameLeafCfg(const RtlControlFlowGraph& cfg) {
  return cfg.sideband.frame_size_bytes == 0 && !cfg.sideband.frame_pointer_needed &&
         cfg.sideband.outgoing_args_size == 0 && cfg.sideband.saved_gpr_regnos.empty() &&
         cfg.sideband.saved_fpr_regnos.empty() && !CfgHasCallOrSpAdjust(cfg);
}

bool HasBalancedLibcallNotes(const RtlControlFlowGraph& cfg) {
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    int depth = 0;
    for (const std::string& raw : blk.instructions) {
      const auto parsed = ParsePatternAndNotes(raw);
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

// Finds the first safe post-prologue body index in `blk` (strictly after notes,
// labels, and block-0 prologue `$sp` adjust / stack saves).
size_t FindPostPrologueSafeStart(const RtlBasicBlock& blk, bool is_entry_block) {
  size_t pos = 0;
  while (pos < blk.instructions.size()) {
    const auto parsed = ParsePatternAndNotes(blk.instructions[pos]);
    if (!parsed.ok() || IsCodeLabelOrNote(parsed->pattern)) {
      ++pos;
      continue;
    }
    if (is_entry_block) {
      int saved_reg = -1;
      int64_t sp_off = 0;
      if (IsPrologueStackRegSave(parsed->pattern, &saved_reg, &sp_off)) {
        ++pos;
        continue;
      }
      std::vector<int> defs;
      CollectDefinedRegs(parsed->pattern, &defs);
      if (std::find(defs.begin(), defs.end(), kMipsSpReg) != defs.end() ||
          std::find(defs.begin(), defs.end(), kMipsFpReg) != defs.end()) {
        ++pos;
        continue;
      }
    }
    break;
  }
  return pos;
}

// Finds a safe tail insertion index in `blk` (strictly before trailing jumps,
// returns, return-value `(use ...)`, epilogue `$sp` restores, and outside
// `REG_LIBCALL`..`REG_RETVAL` spans).
std::optional<size_t> FindSafeTailInsertionIndex(const RtlBasicBlock& blk, bool is_entry_block) {
  const size_t head = FindPostPrologueSafeStart(blk, is_entry_block);
  int libcall_depth = 0;
  std::optional<size_t> best;
  for (size_t i = head; i < blk.instructions.size(); ++i) {
    const auto parsed = ParsePatternAndNotes(blk.instructions[i]);
    if (!parsed.ok()) {
      continue;
    }
    if (libcall_depth == 0) {
      if (IsAnyJumpOrReturnTopExpr(parsed->pattern) || IsReturnValueUseOrClobber(parsed->pattern)) {
        return i;
      }
      std::vector<int> defs;
      CollectDefinedRegs(parsed->pattern, &defs);
      if (std::find(defs.begin(), defs.end(), kMipsSpReg) != defs.end() ||
          std::find(defs.begin(), defs.end(), kMipsRaReg) != defs.end()) {
        return i;
      }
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

void RebuildIdsAndPredecessors(RtlControlFlowGraph* cfg) {
  const std::vector<std::vector<size_t>> preds = BuildPredecessors(*cfg);
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    cfg->rpo_blocks[b].id = static_cast<uint32_t>(b);
    cfg->rpo_blocks[b].predecessors = preds[b];
    if (cfg->rpo_blocks[b].rtl_insns.size() != cfg->rpo_blocks[b].instructions.size()) {
      cfg->rpo_blocks[b].SyncRtlInsnsFromInstructions();
    }
  }
}

void CanonicalizeAndRefreshStage2(RtlControlFlowGraph* cfg, const CompilationProfile& profile) {
  RebuildIdsAndPredecessors(cfg);
  SynchronizeCanonicalLabels(cfg, CanonicalLabelSyncOptions{.strip_call_fusage_on_rewrite = false});
  RebuildIdsAndPredecessors(cfg);
  RefreshLivenessPreservingMemDeadNotes(cfg, profile, /*reload_completed=*/true,
                                        /*update_reg_notes=*/true);
  cfg->pass = RtlPassKind::kSched2;
}

bool IsCfgRecognizableUnderProfile(const RtlControlFlowGraph& cfg,
                                   const CompilationProfile& profile, GccContext* ctx,
                                   FunctionHooks* hooks) {
  ctx->BeginFunction("fuzz_stage2_cand_recog");
  hooks->ApplyCompilationProfile(profile);
  rtx_equal_function_value_matters = 0;
  ctx->MaterializeFromCfg(cfg);
  return hooks->ValidateMaterializedInsnsRecognizable();
}

// Builds a `1..6` instruction `recog`-valid ALU suffix operating exclusively on
// caller-saved scratch GPRs (`r0`, optional `r1`).
std::vector<RtlInsn> BuildScratchSharedSuffix(int r0, int r1, int len, std::mt19937_64* rng) {
  const int clamped = std::clamp(len, 1, 6);
  const std::string a = FormatRegAtom(RtlMachineMode::kSi, r0);
  const std::string b = FormatRegAtom(RtlMachineMode::kSi, r1);
  const int k1 = 3 + static_cast<int>((*rng)() % 29);
  const int k2 = 5 + static_cast<int>((*rng)() % 31);
  const int k3 = 1 + static_cast<int>((*rng)() % 3);

  std::vector<RtlInsn> seq;
  seq.reserve(static_cast<size_t>(clamped));
  seq.push_back(MakeRtlInsn(absl::StrCat("(set ", a, " (plus:SI ", a, " (const_int ", k1, ")))")));
  if (clamped >= 2) {
    seq.push_back(MakeRtlInsn(absl::StrCat("(set ", b, " (xor:SI ", a, " (const_int ", k2, ")))")));
  }
  if (clamped >= 3) {
    seq.push_back(
        MakeRtlInsn(absl::StrCat("(set ", a, " (ashift:SI ", a, " (const_int ", k3, ")))")));
  }
  if (clamped >= 4) {
    seq.push_back(MakeRtlInsn(absl::StrCat("(set ", b, " (plus:SI ", b, " ", a, "))")));
  }
  if (clamped >= 5) {
    seq.push_back(MakeRtlInsn(absl::StrCat("(set ", a, " (ior:SI ", a, " (const_int 7)))")));
  }
  if (clamped >= 6) {
    seq.push_back(MakeRtlInsn(absl::StrCat("(set ", b, " (minus:SI ", b, " ", a, "))")));
  }
  return seq;
}

// =============================================================================
// 4. All 6 Stage 2 Mutation Families (`M2_1..M2_6`)
// =============================================================================

// Returns true if `cfg` contains a MIPS `div`/`mod` `parallel` whose `mips.md`
// recognition predicate (`config/mips/mips.md:1295-1483`: single-output
// `divsi3`/`udivsi3`/`modsi3`/`umodsi3` require `!optimize`; dual-output
// `divmodsi4`/`udivmodsi4` require `optimize`) conflicts with `cand_opt_level`.
bool HasOptLevelMismatchDivMod(const RtlControlFlowGraph& cfg, int cand_opt_level) {
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& raw : blk.instructions) {
      const auto parsed = ParsePatternAndNotes(raw);
      if (!parsed.ok() || parsed->pattern.op != RtlOp::kParallel) {
        continue;
      }
      int div_mod_sets = 0;
      for (const RtlExpr& ch : parsed->pattern.children) {
        if (ch.IsSet() && ch.children.size() == 2) {
          const RtlOp sop = ch.SetSrc().op;
          if (sop == RtlOp::kDiv || sop == RtlOp::kUdiv || sop == RtlOp::kMod ||
              sop == RtlOp::kUmod) {
            ++div_mod_sets;
          }
        }
      }
      if (div_mod_sets == 1 && cand_opt_level > 0) {
        return true;
      }
      if (div_mod_sets >= 2 && cand_opt_level == 0) {
        return true;
      }
    }
  }
  return false;
}

// `M2_6_ProfileAndHardRegRename`: sweeps `-O0`/`-O1`/`-O2`/`-O3`/`-mips1`/
// `-mips2` (validated via `recog`) and applies free hard-reg alpha-renaming.
bool MutateM26ProfileAndHardRegRename(RtlControlFlowGraph* cfg, CompilationProfile* profile,
                                      std::mt19937_64* rng, GccContext* recog_ctx,
                                      FunctionHooks* recog_hooks) {
  static const auto* const k_candidates = new std::vector<CompilationProfile>{
      {.optimize_level = 0, .c_flags = {"-O0"}},
      {.optimize_level = 1, .c_flags = {"-O1"}},
      {.optimize_level = 2, .c_flags = {"-O2"}},
      {.optimize_level = 3, .c_flags = {"-O3"}},
      {.optimize_level = 1, .c_flags = {"-O1", "-mips1", "-mcpu=r3000"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mcpu=r3000"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      {.optimize_level = 3, .c_flags = {"-O3", "-mips2", "-mcpu=r4000"}},
      {.optimize_level = 0, .c_flags = {"-O0", "-mips1", "-mcpu=r3000"}},
      {.optimize_level = 0, .c_flags = {"-O0", "-mips2", "-mcpu=r4000"}},
  };

  std::vector<size_t> order;
  order.reserve(k_candidates->size());
  for (size_t i = 0; i < k_candidates->size(); ++i) {
    order.push_back(i);
  }
  std::shuffle(order.begin(), order.begin() + 8, *rng);
  std::shuffle(order.begin() + 8, order.end(), *rng);

  bool mutated = false;
  const bool fp_used = CfgReferencesHardReg(*cfg, kMipsFpReg);
  const bool had_fp = cfg->sideband.frame_pointer_needed;

  for (size_t idx : order) {
    CompilationProfile cand_prof = (*k_candidates)[idx];
    cand_prof.gp_symbol_sizes = profile->gp_symbol_sizes;
    if (cand_prof == *profile) {
      continue;
    }
    if (HasOptLevelMismatchDivMod(*cfg, cand_prof.optimize_level)) {
      continue;
    }
    const ParsedCompilerFlags cand_flags = ParseEffectiveFlags(cand_prof);
    if (had_fp && cand_flags.flag_omit_frame_pointer) {
      cand_prof.c_flags.push_back("-fno-omit-frame-pointer");
    }
    RtlControlFlowGraph cand_cfg = *cfg;
    if (!cand_flags.flag_omit_frame_pointer) {
      if (!had_fp && fp_used) {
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
    mutated = true;
    break;
  }

  if (ApplyPostReloadHardRegAlphaRename(cfg, *profile, rng)) {
    mutated = true;
  }

  if (mutated) {
    CanonicalizeAndRefreshStage2(cfg, *profile);
  }
  return mutated;
}

// `M2_1_SharedSuffixCrossJumpInjection`: appends identical `1..6`-insn suffixes
// to `2..3` converging predecessors before a join/return block (triggering
// `jump.c:1978-2000, 2371-2584` `find_cross_jump` + `do_cross_jump`), or
// synthesizes a `2..3`-arm converging diamond on free scratch GPRs.
bool MutateM21SharedSuffixCrossJumpInjection(RtlControlFlowGraph* cfg,
                                             const CompilationProfile& profile,
                                             std::mt19937_64* rng) {
  const absl::btree_set<int> used = CollectAllUsedHardRegsInCfg(*cfg, profile);
  const std::vector<int> free_gprs = PickFreeCallerSavedGprs(used, 3);
  if (free_gprs.empty()) {
    return false;
  }

  const int suffix_len = 1 + static_cast<int>((*rng)() % 6);
  const std::vector<std::vector<size_t>> preds = BuildPredecessors(*cfg);

  // Mode A: look for an existing join block with >= 2 converging simple-jump or
  // fallthrough predecessors.
  struct JoinCand {
    size_t join_b = 0;
    std::vector<std::pair<size_t, size_t>> arm_sites;
  };
  std::vector<JoinCand> join_cands;
  for (size_t join_b = 1; join_b < cfg->rpo_blocks.size(); ++join_b) {
    if (preds[join_b].size() < 2) {
      continue;
    }
    std::vector<std::pair<size_t, size_t>> eligible_arms;
    for (size_t pb : preds[join_b]) {
      const RtlBasicBlock& pblk = cfg->rpo_blocks[pb];
      if (pblk.successors.size() != 1 || pblk.successors[0] != join_b ||
          !pblk.addr_vec_targets.empty()) {
        continue;
      }
      const bool falls_through = (pb + 1 == join_b);
      const bool ends_simple_jump =
          !pblk.instructions.empty() && IsSimpleUncondJumpInsn(pblk.instructions.back());
      if (!falls_through && !ends_simple_jump) {
        continue;
      }
      auto pos = FindSafeTailInsertionIndex(pblk, /*is_entry_block=*/pb == 0);
      if (!pos.has_value()) {
        continue;
      }
      eligible_arms.emplace_back(pb, *pos);
    }
    if (eligible_arms.size() >= 2) {
      join_cands.push_back({join_b, std::move(eligible_arms)});
    }
  }

  const bool prefer_existing = !join_cands.empty() && (free_gprs.size() < 2 || ((*rng)() % 2 == 0));
  if (prefer_existing) {
    const JoinCand& chosen = join_cands[static_cast<size_t>((*rng)() % join_cands.size())];
    const size_t num_arms =
        std::min<size_t>(chosen.arm_sites.size(), ((*rng)() % 2 == 0) ? 2u : 3u);
    const int r1 = (free_gprs.size() >= 2) ? free_gprs[1] : free_gprs[0];
    const std::vector<RtlInsn> shared_suffix =
        BuildScratchSharedSuffix(free_gprs[0], r1, suffix_len, rng);
    const std::string r0_atom = FormatRegAtom(RtlMachineMode::kSi, free_gprs[0]);
    for (size_t a_idx = 0; a_idx < num_arms; ++a_idx) {
      const auto [pb, pos] = chosen.arm_sites[a_idx];
      std::vector<RtlInsn> insns;
      insns.reserve(shared_suffix.size() + 1);
      // Distinct per-arm initializer so arms diverge before the shared suffix.
      insns.push_back(MakeRtlInsn(absl::StrCat("(set ", r0_atom, " (const_int ",
                                               100 + static_cast<int>(a_idx) * 17, "))")));
      insns.insert(insns.end(), shared_suffix.begin(), shared_suffix.end());
      InsertInsnsAt(&cfg->rpo_blocks[pb], pos, insns);
    }
    CanonicalizeAndRefreshStage2(cfg, profile);
    return true;
  }

  // Mode B: synthesize a fresh 2-arm or 3-arm converging diamond on free GPRs.
  if (free_gprs.size() < 2) {
    return false;
  }
  const int r_cond = free_gprs[0];
  const int r0 = free_gprs[1];
  const int r1 = (free_gprs.size() >= 3) ? free_gprs[2] : r0;

  // Pick a non-empty block with a safe interior/tail split site (not splitting
  // an empty trailing block or leaving a tablejump header without its body).
  std::vector<std::pair<size_t, size_t>> split_sites;
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const RtlBasicBlock& blk = cfg->rpo_blocks[b];
    if (blk.instructions.empty() || !blk.addr_vec_targets.empty()) {
      continue;
    }
    auto pos = FindSafeTailInsertionIndex(blk, /*is_entry_block=*/b == 0);
    if (pos.has_value() && *pos < blk.instructions.size()) {
      split_sites.emplace_back(b, *pos);
    }
  }
  if (split_sites.empty()) {
    return false;
  }

  const auto [split_b, split_pos] = split_sites[static_cast<size_t>((*rng)() % split_sites.size())];
  const bool three_arm = ((*rng)() % 2 == 1);
  const std::vector<RtlInsn> shared_suffix = BuildScratchSharedSuffix(r0, r1, suffix_len, rng);

  // Split `split_b` at `split_pos`: keep `[0, split_pos)` in `split_b`, move
  // `[split_pos, end)` into `join_blk`.
  RtlBasicBlock& orig = cfg->rpo_blocks[split_b];
  if (orig.rtl_insns.size() != orig.instructions.size()) {
    orig.SyncRtlInsnsFromInstructions();
  }
  RtlBasicBlock join_blk;
  join_blk.has_label = true;
  join_blk.instructions.assign(orig.instructions.begin() + static_cast<ptrdiff_t>(split_pos),
                               orig.instructions.end());
  join_blk.rtl_insns.assign(orig.rtl_insns.begin() + static_cast<ptrdiff_t>(split_pos),
                            orig.rtl_insns.end());
  join_blk.successors = orig.successors;
  join_blk.has_trailing_barrier = orig.has_trailing_barrier;

  orig.instructions.resize(split_pos);
  orig.rtl_insns.resize(split_pos);
  orig.has_trailing_barrier = false;

  const std::string cond_atom = FormatRegAtom(RtlMachineMode::kSi, r_cond);
  const std::string r0_atom = FormatRegAtom(RtlMachineMode::kSi, r0);
  // Layout inserted right after `split_b`:
  //   2-arm: `split_b` -> [arm0, arm1, join] (`split_b+1`, `split_b+2`, `split_b+3`)
  //   3-arm: `split_b` -> [arm0, check2, arm1, arm2, join] (`+1..+5`)
  const size_t insert_count = three_arm ? 5u : 3u;
  const size_t join_idx = split_b + insert_count;

  // Shift all existing successor/addr_vec indices > `split_b` by `insert_count`.
  auto shift_target = [split_b, insert_count](size_t& idx) {
    if (idx > split_b) {
      idx += insert_count;
    }
  };
  for (RtlBasicBlock& blk : cfg->rpo_blocks) {
    for (size_t& s : blk.successors) shift_target(s);
    for (size_t& t : blk.addr_vec_targets) shift_target(t);
  }
  for (size_t& s : join_blk.successors) shift_target(s);

  auto make_arm = [&](int arm_id, bool falls_through_to_join) {
    RtlBasicBlock arm;
    arm.has_label = (arm_id > 0);
    arm.AddInsn(
        MakeRtlInsn(absl::StrCat("(set ", r0_atom, " (const_int ", 30 + arm_id * 19, "))")));
    for (const RtlInsn& insn : shared_suffix) {
      arm.AddInsn(insn);
    }
    if (!falls_through_to_join) {
      arm.AddInsn(MakeRtlInsn("(set (pc) (label_ref L_syn_join))"));
      arm.has_trailing_barrier = true;
    }
    arm.successors = {join_idx};
    return arm;
  };

  std::vector<RtlBasicBlock> inserted;
  inserted.reserve(insert_count);
  orig.AddInsn(
      MakeRtlInsn(absl::StrCat("(set ", cond_atom, " (and:SI (reg:SI 29 sp) (const_int 16)))")));
  orig.AddInsn(MakeRtlInsn(absl::StrCat("(set (pc) (if_then_else (eq:SI ", cond_atom,
                                        " (const_int 0)) (label_ref L_syn_arm1) (pc)))")));
  if (!three_arm) {
    orig.successors = {split_b + 2, split_b + 1};
    inserted.push_back(make_arm(0, /*falls_through_to_join=*/false));
    inserted.push_back(make_arm(1, /*falls_through_to_join=*/true));
    inserted.push_back(std::move(join_blk));
  } else {
    orig.successors = {split_b + 2, split_b + 1};
    inserted.push_back(make_arm(0, /*falls_through_to_join=*/false));

    RtlBasicBlock check2;
    check2.has_label = true;
    check2.AddInsn(
        MakeRtlInsn(absl::StrCat("(set ", cond_atom, " (and:SI (reg:SI 29 sp) (const_int 8)))")));
    check2.AddInsn(MakeRtlInsn(absl::StrCat("(set (pc) (if_then_else (eq:SI ", cond_atom,
                                            " (const_int 0)) (label_ref L_syn_arm2) (pc)))")));
    check2.successors = {split_b + 4, split_b + 3};
    inserted.push_back(std::move(check2));

    RtlBasicBlock arm1 = make_arm(1, /*falls_through_to_join=*/false);
    arm1.has_label = false;
    inserted.push_back(std::move(arm1));
    inserted.push_back(make_arm(2, /*falls_through_to_join=*/true));
    inserted.push_back(std::move(join_blk));
  }

  cfg->rpo_blocks.insert(cfg->rpo_blocks.begin() + static_cast<ptrdiff_t>(split_b + 1),
                         std::make_move_iterator(inserted.begin()),
                         std::make_move_iterator(inserted.end()));
  CanonicalizeAndRefreshStage2(cfg, profile);
  return true;
}

// `M2_2_NoopMoveInjection`: injects `1..4` legal `(set (reg:M r) (reg:M r))`
// self-moves (`SI`/`SF`/`DF`/`DI`) in entry, interior, cross-jumped, and
// pre-return positions (`jump.c:432-463`).
bool MutateM22NoopMoveInjection(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                std::mt19937_64* rng) {
  const absl::btree_set<int> used = CollectAllUsedHardRegsInCfg(*cfg, profile);
  const std::vector<int> free_gprs = PickFreeCallerSavedGprs(used, 4);
  const std::vector<int> free_fprs = PickFreeCallerSavedFprs(used, 2);

  // Find a free even GPR pair for `DI` self-moves.
  std::optional<int> free_di_gpr;
  static constexpr int kCallerEvenGprPairs[] = {8, 10, 12, 14, 24};
  for (int r : kCallerEvenGprPairs) {
    if (!used.contains(r) && !used.contains(r + 1)) {
      free_di_gpr = r;
      break;
    }
  }

  // Build candidate self-move patterns across `SI`, `SF`, `DF`, `DI`.
  std::vector<std::string> noop_patterns;
  if (!free_gprs.empty()) {
    const std::string a = FormatRegAtom(RtlMachineMode::kSi, free_gprs[0]);
    noop_patterns.push_back(absl::StrCat("(set ", a, " ", a, ")"));
  } else {
    // `$a0` (`4`) is always a valid SI hard register for a noop self-move.
    noop_patterns.push_back("(set (reg:SI 4 a0) (reg:SI 4 a0))");
  }
  if (!free_fprs.empty()) {
    const std::string sf = FormatRegAtom(RtlMachineMode::kSf, free_fprs[0]);
    const std::string df = FormatRegAtom(RtlMachineMode::kDf, free_fprs[0]);
    noop_patterns.push_back(absl::StrCat("(set ", sf, " ", sf, ")"));
    noop_patterns.push_back(absl::StrCat("(set ", df, " ", df, ")"));
  }
  if (free_di_gpr.has_value()) {
    const std::string di = FormatRegAtom(RtlMachineMode::kDi, *free_di_gpr);
    noop_patterns.push_back(absl::StrCat("(set ", di, " ", di, ")"));
  }
  if (noop_patterns.empty()) {
    return false;
  }

  // Collect distinct target sites: entry (0), interior, cross-jump pred, pre-return.
  std::vector<std::pair<size_t, size_t>> sites;
  // 1. Entry position (block 0 post-prologue).
  if (!cfg->rpo_blocks.empty()) {
    const size_t entry_pos = FindPostPrologueSafeStart(cfg->rpo_blocks[0], /*is_entry_block=*/true);
    if (entry_pos <= cfg->rpo_blocks[0].instructions.size()) {
      sites.emplace_back(0, entry_pos);
    }
  }
  // 2. Converging predecessor / cross-jump tail positions.
  const std::vector<std::vector<size_t>> preds = BuildPredecessors(*cfg);
  for (size_t b = 1; b < cfg->rpo_blocks.size(); ++b) {
    if (preds[b].size() >= 2) {
      for (size_t pb : preds[b]) {
        if (auto pos = FindSafeTailInsertionIndex(cfg->rpo_blocks[pb], pb == 0); pos.has_value()) {
          sites.emplace_back(pb, *pos);
        }
      }
    }
  }
  // 3. Pre-return / exit block position and interior positions.
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const RtlBasicBlock& blk = cfg->rpo_blocks[b];
    if (auto pos = FindSafeTailInsertionIndex(blk, b == 0); pos.has_value()) {
      sites.emplace_back(b, *pos);
    }
    const size_t head = FindPostPrologueSafeStart(blk, b == 0);
    if (head < blk.instructions.size()) {
      sites.emplace_back(b, head);
    }
  }
  if (sites.empty()) {
    return false;
  }

  std::shuffle(sites.begin(), sites.end(), *rng);
  const size_t count = std::min<size_t>(sites.size(), 1u + static_cast<size_t>((*rng)() % 4));
  // Insert in reverse (block, index) order so earlier indices stay valid.
  std::vector<std::pair<size_t, size_t>> chosen(sites.begin(),
                                                sites.begin() + static_cast<ptrdiff_t>(count));
  std::sort(chosen.begin(), chosen.end(), [](const auto& a, const auto& b) { return a > b; });

  for (size_t k = 0; k < chosen.size(); ++k) {
    const auto [b, pos] = chosen[k];
    const std::string& pat =
        noop_patterns[(k + static_cast<size_t>((*rng)())) % noop_patterns.size()];
    const std::vector<RtlInsn> single = {MakeRtlInsn(pat)};
    InsertInsnsAt(&cfg->rpo_blocks[b], pos, single);
  }

  CanonicalizeAndRefreshStage2(cfg, profile);
  return true;
}

// `M2_3_JumpChainAndEmptyBlock`: inserts empty forwarding blocks
// (`jump -> target`), jump-to-next-insn (`jump -> L_{b+1}`), and
// branch-around-jump sequences (`jump.c:664-669, 1739-1745`).
bool MutateM23JumpChainAndEmptyBlock(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                     std::mt19937_64* rng) {
  const int sub_kind = static_cast<int>((*rng)() % 3);
  bool mutated = false;

  // Sub-kind 0: Empty forwarding block on an existing unconditional/conditional
  // jump target (or fallback to jump-to-next-insn).
  if (sub_kind == 0) {
    std::vector<size_t> jmp_blocks;
    for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
      const RtlBasicBlock& blk = cfg->rpo_blocks[b];
      if (blk.instructions.empty() || !blk.addr_vec_targets.empty()) {
        continue;
      }
      const auto parsed = ParsePatternAndNotes(blk.instructions.back());
      if (!parsed.ok()) {
        continue;
      }
      if (IsSimpleUncondJumpExpr(parsed->pattern) && blk.successors.size() == 1) {
        jmp_blocks.push_back(b);
      } else if (IsCondJumpExpr(parsed->pattern) && blk.successors.size() == 2) {
        jmp_blocks.push_back(b);
      }
    }
    if (!jmp_blocks.empty()) {
      const size_t src_b = jmp_blocks[static_cast<size_t>((*rng)() % jmp_blocks.size())];
      const RtlBasicBlock& src_blk = cfg->rpo_blocks[src_b];
      const size_t target_b = src_blk.successors[0];
      // Ensure the final existing block ends with a barrier (or jump) before
      // appending the forwarding block, otherwise place the forwarding block
      // only if the last block does not fall through.
      const RtlBasicBlock& last_blk = cfg->rpo_blocks.back();
      const bool last_has_barrier =
          last_blk.has_trailing_barrier || (!last_blk.instructions.empty() && [&]() {
            auto p = ParsePatternAndNotes(last_blk.instructions.back());
            return p.ok() && IsUncondJumpOrReturnOrTableJumpTopExpr(p->pattern);
          }());
      if (last_has_barrier && target_b < cfg->rpo_blocks.size()) {
        const size_t fwd_idx = cfg->rpo_blocks.size();
        RtlBasicBlock fwd_blk;
        fwd_blk.has_label = true;
        fwd_blk.AddInsn(MakeRtlInsn("(set (pc) (label_ref L_fwd_tgt))"));
        fwd_blk.has_trailing_barrier = true;
        fwd_blk.successors = {target_b};
        cfg->rpo_blocks.push_back(std::move(fwd_blk));
        cfg->rpo_blocks[src_b].successors[0] = fwd_idx;
        mutated = true;
      }
    }
  }

  // Sub-kind 1: Branch-around-jump (`if (cond) goto L_skip; goto L_tramp;`).
  if (!mutated && sub_kind == 1) {
    const absl::btree_set<int> used = CollectAllUsedHardRegsInCfg(*cfg, profile);
    const std::vector<int> free_gprs = PickFreeCallerSavedGprs(used, 1);
    std::vector<std::pair<size_t, size_t>> sites;
    for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
      const RtlBasicBlock& blk = cfg->rpo_blocks[b];
      if (blk.instructions.empty() || !blk.addr_vec_targets.empty()) {
        continue;
      }
      if (auto pos = FindSafeTailInsertionIndex(blk, b == 0);
          pos.has_value() && *pos < blk.instructions.size()) {
        sites.emplace_back(b, *pos);
      }
    }
    if (!free_gprs.empty() && !sites.empty()) {
      const auto [split_b, split_pos] = sites[static_cast<size_t>((*rng)() % sites.size())];
      const std::string r_atom = FormatRegAtom(RtlMachineMode::kSi, free_gprs[0]);
      RtlBasicBlock& orig = cfg->rpo_blocks[split_b];
      if (orig.rtl_insns.size() != orig.instructions.size()) {
        orig.SyncRtlInsnsFromInstructions();
      }
      RtlBasicBlock tail_blk;
      tail_blk.has_label = true;
      tail_blk.instructions.assign(orig.instructions.begin() + static_cast<ptrdiff_t>(split_pos),
                                   orig.instructions.end());
      tail_blk.rtl_insns.assign(orig.rtl_insns.begin() + static_cast<ptrdiff_t>(split_pos),
                                orig.rtl_insns.end());
      tail_blk.successors = orig.successors;
      tail_blk.has_trailing_barrier = orig.has_trailing_barrier;

      orig.instructions.resize(split_pos);
      orig.rtl_insns.resize(split_pos);
      orig.has_trailing_barrier = false;

      // Insert 2 blocks after `split_b`:
      //   `split_b`:    `r = sp & 16; if (r == 0) goto tail_blk;` -> succs {split_b+2, split_b+1}
      //   `split_b+1`:  `(set (pc) (label_ref tail_blk))` (branch-around-jump!) -> succs
      //   {split_b+2} `split_b+2`:  `tail_blk`
      constexpr size_t kIns = 2;
      auto shift = [split_b](size_t& idx) {
        if (idx > split_b) {
          idx += kIns;
        }
      };
      for (RtlBasicBlock& blk : cfg->rpo_blocks) {
        for (size_t& s : blk.successors) shift(s);
        for (size_t& t : blk.addr_vec_targets) shift(t);
      }
      for (size_t& s : tail_blk.successors) shift(s);

      orig.AddInsn(
          MakeRtlInsn(absl::StrCat("(set ", r_atom, " (and:SI (reg:SI 29 sp) (const_int 16)))")));
      orig.AddInsn(MakeRtlInsn(absl::StrCat("(set (pc) (if_then_else (eq:SI ", r_atom,
                                            " (const_int 0)) (label_ref L_baj_skip) (pc)))")));
      orig.successors = {split_b + 2, split_b + 1};

      RtlBasicBlock tramp_blk;
      tramp_blk.has_label = false;
      tramp_blk.AddInsn(MakeRtlInsn("(set (pc) (label_ref L_baj_skip))"));
      tramp_blk.has_trailing_barrier = true;
      tramp_blk.successors = {split_b + 2};

      cfg->rpo_blocks.insert(cfg->rpo_blocks.begin() + static_cast<ptrdiff_t>(split_b + 1),
                             std::move(tramp_blk));
      cfg->rpo_blocks.insert(cfg->rpo_blocks.begin() + static_cast<ptrdiff_t>(split_b + 2),
                             std::move(tail_blk));
      mutated = true;
    }
  }

  // Sub-kind 2 (and guaranteed fallback): Jump-to-next-insn (`jump -> L_{b+1}`).
  if (!mutated) {
    // First try an existing pure fallthrough edge `b -> b + 1`.
    std::vector<size_t> ft_blocks;
    for (size_t b = 0; b + 1 < cfg->rpo_blocks.size(); ++b) {
      const RtlBasicBlock& blk = cfg->rpo_blocks[b];
      if (blk.successors.size() == 1 && blk.successors[0] == b + 1 &&
          blk.addr_vec_targets.empty() && !blk.instructions.empty()) {
        const auto last = ParsePatternAndNotes(blk.instructions.back());
        if (last.ok() && !IsAnyJumpOrReturnTopExpr(last->pattern)) {
          ft_blocks.push_back(b);
        }
      }
    }
    if (!ft_blocks.empty()) {
      const size_t b = ft_blocks[static_cast<size_t>((*rng)() % ft_blocks.size())];
      cfg->rpo_blocks[b].AddInsn(MakeRtlInsn("(set (pc) (label_ref L_next_ft))"));
      cfg->rpo_blocks[b].has_trailing_barrier = true;
      cfg->rpo_blocks[b + 1].has_label = true;
      mutated = true;
    } else {
      // Split block `0` (or any block with safe interior split point) into
      // `[head + jump L_next]` followed immediately by `[L_next: tail]`.
      for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
        RtlBasicBlock& orig = cfg->rpo_blocks[b];
        if (orig.instructions.size() < 2 || !orig.addr_vec_targets.empty()) {
          continue;
        }
        auto pos = FindSafeTailInsertionIndex(orig, b == 0);
        if (!pos.has_value() || *pos == 0 || *pos >= orig.instructions.size()) {
          continue;
        }
        if (orig.rtl_insns.size() != orig.instructions.size()) {
          orig.SyncRtlInsnsFromInstructions();
        }
        RtlBasicBlock tail;
        tail.has_label = true;
        tail.instructions.assign(orig.instructions.begin() + static_cast<ptrdiff_t>(*pos),
                                 orig.instructions.end());
        tail.rtl_insns.assign(orig.rtl_insns.begin() + static_cast<ptrdiff_t>(*pos),
                              orig.rtl_insns.end());
        tail.successors = orig.successors;
        tail.has_trailing_barrier = orig.has_trailing_barrier;

        orig.instructions.resize(*pos);
        orig.rtl_insns.resize(*pos);
        auto shift = [b](size_t& idx) {
          if (idx > b) {
            idx += 1;
          }
        };
        for (RtlBasicBlock& blk : cfg->rpo_blocks) {
          for (size_t& s : blk.successors) shift(s);
          for (size_t& t : blk.addr_vec_targets) shift(t);
        }
        for (size_t& s : tail.successors) shift(s);

        orig.AddInsn(MakeRtlInsn("(set (pc) (label_ref L_split_next))"));
        orig.has_trailing_barrier = true;
        orig.successors = {b + 1};
        cfg->rpo_blocks.insert(cfg->rpo_blocks.begin() + static_cast<ptrdiff_t>(b + 1),
                               std::move(tail));
        mutated = true;
        break;
      }
    }
  }

  if (mutated) {
    CanonicalizeAndRefreshStage2(cfg, profile);
  }
  return mutated;
}

// `M2_4_UnreachableDeadBlock`: appends `1..2` unreachable dead blocks after an
// unconditional jump + `BARRIER` so `jump2` deletes the dead blocks.
bool MutateM24UnreachableDeadBlock(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                   std::mt19937_64* rng) {
  if (cfg->rpo_blocks.empty()) {
    return false;
  }
  const absl::btree_set<int> used = CollectAllUsedHardRegsInCfg(*cfg, profile);
  const std::vector<int> free_gprs = PickFreeCallerSavedGprs(used, 1);
  const int scratch_r = free_gprs.empty() ? 8 : free_gprs[0];
  const std::string r_atom = FormatRegAtom(RtlMachineMode::kSi, scratch_r);

  const size_t dead_count = 1u + static_cast<size_t>((*rng)() % 2);
  auto build_dead_block = [&](size_t idx) {
    RtlBasicBlock dead;
    dead.has_label = false;
    dead.AddInsn(MakeRtlInsn(
        absl::StrCat("(set ", r_atom, " (const_int ", 55 + static_cast<int>(idx) * 13, "))")));
    dead.AddInsn(
        MakeRtlInsn(absl::StrCat("(set ", r_atom, " (plus:SI ", r_atom, " (const_int 7)))")));
    dead.has_trailing_barrier = true;
    return dead;
  };

  // Check whether the last block already ends with an unconditional jump/return
  // (so `MaterializeFromCfg` emits a trailing `BARRIER`).
  const size_t last_b = cfg->rpo_blocks.size() - 1;
  const bool last_is_uncond = [&]() {
    const RtlBasicBlock& blk = cfg->rpo_blocks[last_b];
    if (blk.has_trailing_barrier) {
      return true;
    }
    if (blk.instructions.empty()) {
      return false;
    }
    const auto p = ParsePatternAndNotes(blk.instructions.back());
    return p.ok() && IsUncondJumpOrReturnOrTableJumpTopExpr(p->pattern);
  }();

  std::vector<size_t> dead_indices;
  if (last_is_uncond) {
    for (size_t k = 0; k < dead_count; ++k) {
      dead_indices.push_back(cfg->rpo_blocks.size());
      cfg->rpo_blocks.push_back(build_dead_block(k));
    }
  } else {
    // Split `last_b` at a safe tail index so `last_b` jumps unconditionally
    // over `dead_count` dead blocks to a new `exit_blk` holding the tail.
    RtlBasicBlock& orig = cfg->rpo_blocks[last_b];
    auto pos = FindSafeTailInsertionIndex(orig, /*is_entry_block=*/last_b == 0);
    if (!pos.has_value() || *pos >= orig.instructions.size()) {
      return false;
    }
    if (orig.rtl_insns.size() != orig.instructions.size()) {
      orig.SyncRtlInsnsFromInstructions();
    }
    RtlBasicBlock exit_blk;
    exit_blk.has_label = true;
    exit_blk.instructions.assign(orig.instructions.begin() + static_cast<ptrdiff_t>(*pos),
                                 orig.instructions.end());
    exit_blk.rtl_insns.assign(orig.rtl_insns.begin() + static_cast<ptrdiff_t>(*pos),
                              orig.rtl_insns.end());
    exit_blk.successors = orig.successors;
    exit_blk.has_trailing_barrier = orig.has_trailing_barrier;

    orig.instructions.resize(*pos);
    orig.rtl_insns.resize(*pos);
    orig.AddInsn(MakeRtlInsn("(set (pc) (label_ref L_over_dead))"));
    orig.has_trailing_barrier = true;
    const size_t exit_idx = last_b + 1 + dead_count;
    orig.successors = {exit_idx};

    for (size_t k = 0; k < dead_count; ++k) {
      dead_indices.push_back(cfg->rpo_blocks.size());
      cfg->rpo_blocks.push_back(build_dead_block(k));
    }
    cfg->rpo_blocks.push_back(std::move(exit_blk));
  }

  CanonicalizeAndRefreshStage2(cfg, profile);
  // At `-O > 0`, mark dead blocks `has_label = true` AFTER canonical label sync
  // so `PrepareReorgState`'s `find_basic_blocks` preserves them for `jump2`
  // itself to delete (`jump.c:178-194, 241-248`).
  if (profile.optimize_level > 0) {
    for (size_t di : dead_indices) {
      if (di < cfg->rpo_blocks.size()) {
        cfg->rpo_blocks[di].has_label = true;
      }
    }
  }
  return true;
}

// `M2_5_ReturnAndSwitchTailPerturb`: toggles zero-frame interior `return` vs
// shared epilogue jump (`jump.c:290-303, 657-661, 2065-2079`) and injects
// identical trailing insns across switch `ADDR_VEC` arms.
bool MutateM25ReturnAndSwitchTailPerturb(RtlControlFlowGraph* cfg,
                                         const CompilationProfile& profile, std::mt19937_64* rng) {
  const absl::btree_set<int> used = CollectAllUsedHardRegsInCfg(*cfg, profile);
  const std::vector<int> free_gprs = PickFreeCallerSavedGprs(used, 2);
  bool mutated = false;

  // (a) Switch `ADDR_VEC` shared-tail injection across converging case arms.
  if (!free_gprs.empty()) {
    for (size_t sw_b = 0; sw_b < cfg->rpo_blocks.size(); ++sw_b) {
      const RtlBasicBlock& sw_blk = cfg->rpo_blocks[sw_b];
      if (sw_blk.addr_vec_targets.size() < 2) {
        continue;
      }
      // Group unique switch arm blocks by their sole successor `join_b`.
      absl::btree_map<size_t, std::vector<std::pair<size_t, size_t>>> by_join;
      absl::btree_set<size_t> seen_arms;
      for (size_t arm_b : sw_blk.addr_vec_targets) {
        if (arm_b == sw_b || arm_b >= cfg->rpo_blocks.size() || !seen_arms.insert(arm_b).second) {
          continue;
        }
        const RtlBasicBlock& ablk = cfg->rpo_blocks[arm_b];
        if (ablk.successors.size() != 1 || !ablk.addr_vec_targets.empty()) {
          continue;
        }
        const size_t join_b = ablk.successors[0];
        const bool ends_simple_jump =
            !ablk.instructions.empty() && IsSimpleUncondJumpInsn(ablk.instructions.back());
        if (arm_b + 1 != join_b && !ends_simple_jump) {
          continue;
        }
        if (auto pos = FindSafeTailInsertionIndex(ablk, arm_b == 0); pos.has_value()) {
          by_join[join_b].emplace_back(arm_b, *pos);
        }
      }
      for (const auto& [join_b, arms] : by_join) {
        if (arms.size() < 2) {
          continue;
        }
        const int len = 1 + static_cast<int>((*rng)() % 3);
        const int r1 = (free_gprs.size() >= 2) ? free_gprs[1] : free_gprs[0];
        const std::vector<RtlInsn> shared = BuildScratchSharedSuffix(free_gprs[0], r1, len, rng);
        const std::string r0_atom = FormatRegAtom(RtlMachineMode::kSi, free_gprs[0]);
        const size_t count = std::min<size_t>(arms.size(), 3u);
        for (size_t k = 0; k < count; ++k) {
          const auto [arm_b, pos] = arms[k];
          std::vector<RtlInsn> insns;
          insns.push_back(MakeRtlInsn(absl::StrCat("(set ", r0_atom, " (const_int ",
                                                   200 + static_cast<int>(k) * 11, "))")));
          insns.insert(insns.end(), shared.begin(), shared.end());
          InsertInsnsAt(&cfg->rpo_blocks[arm_b], pos, insns);
        }
        mutated = true;
        break;
      }
      if (mutated) {
        break;
      }
    }
  }

  // (b) Toggle zero-frame interior `return` vs shared epilogue jump (or add an
  // early jump to the exit/epilogue block on non-zero-frame functions).
  const bool zero_frame = IsZeroFrameLeafCfg(*cfg);
  if (zero_frame && profile.optimize_level > 0 && !mutated) {
    // Look for an interior simple jump targeting the trailing exit block and
    // toggle it to explicit MIPS `return_internal`, or vice versa.
    const size_t last_b = cfg->rpo_blocks.size() - 1;
    const bool last_is_bare_exit = [&]() {
      const RtlBasicBlock& last = cfg->rpo_blocks[last_b];
      if (!last.successors.empty()) {
        return false;
      }
      for (const std::string& raw : last.instructions) {
        const auto p = ParsePatternAndNotes(raw);
        if (!p.ok()) return false;
        if (!IsReturnValueUseOrClobber(p->pattern) && !IsReturnExpr(p->pattern)) {
          return false;
        }
      }
      return true;
    }();
    if (last_is_bare_exit) {
      for (size_t b = 0; b < last_b; ++b) {
        RtlBasicBlock& blk = cfg->rpo_blocks[b];
        if (!blk.instructions.empty() && IsSimpleUncondJumpInsn(blk.instructions.back()) &&
            blk.successors.size() == 1 && blk.successors[0] == last_b &&
            cfg->rpo_blocks[last_b].instructions.empty()) {
          blk.instructions.back() = "(parallel[ (return) (use (reg:SI 31 ra)) ] )";
          blk.SyncRtlInsnsFromInstructions();
          blk.successors.clear();
          blk.has_trailing_barrier = true;
          mutated = true;
          break;
        }
      }
    }
  }

  // Fallback for any CFG (zero-frame leaf or non-zero-frame): split before the
  // trailing exit/epilogue tail with a guarded branch jumping to the shared
  // exit label so `jump2` exercises `HAVE_return` or shared-epilogue cross-jump.
  if (!mutated && !free_gprs.empty()) {
    const size_t last_b = cfg->rpo_blocks.size() - 1;
    RtlBasicBlock& orig = cfg->rpo_blocks[last_b];
    auto pos = FindSafeTailInsertionIndex(orig, /*is_entry_block=*/last_b == 0);
    if (pos.has_value() && *pos < orig.instructions.size() && orig.addr_vec_targets.empty()) {
      if (orig.rtl_insns.size() != orig.instructions.size()) {
        orig.SyncRtlInsnsFromInstructions();
      }
      const std::string r_atom = FormatRegAtom(RtlMachineMode::kSi, free_gprs[0]);
      RtlBasicBlock exit_blk;
      exit_blk.has_label = true;
      exit_blk.instructions.assign(orig.instructions.begin() + static_cast<ptrdiff_t>(*pos),
                                   orig.instructions.end());
      exit_blk.rtl_insns.assign(orig.rtl_insns.begin() + static_cast<ptrdiff_t>(*pos),
                                orig.rtl_insns.end());
      exit_blk.successors = orig.successors;
      exit_blk.has_trailing_barrier = orig.has_trailing_barrier;

      orig.instructions.resize(*pos);
      orig.rtl_insns.resize(*pos);
      orig.has_trailing_barrier = false;
      orig.AddInsn(
          MakeRtlInsn(absl::StrCat("(set ", r_atom, " (and:SI (reg:SI 29 sp) (const_int 16)))")));
      orig.AddInsn(MakeRtlInsn(absl::StrCat("(set (pc) (if_then_else (eq:SI ", r_atom,
                                            " (const_int 0)) (label_ref L_ep_shared) (pc)))")));
      orig.successors = {last_b + 2, last_b + 1};

      RtlBasicBlock mid_blk;
      mid_blk.has_label = false;
      mid_blk.AddInsn(MakeRtlInsn(absl::StrCat("(set ", r_atom, " (const_int 19))")));
      mid_blk.AddInsn(
          MakeRtlInsn(absl::StrCat("(set ", r_atom, " (plus:SI ", r_atom, " (const_int 3)))")));
      mid_blk.successors = {last_b + 2};

      cfg->rpo_blocks.push_back(std::move(mid_blk));
      cfg->rpo_blocks.push_back(std::move(exit_blk));
      mutated = true;
    }
  }

  if (mutated) {
    CanonicalizeAndRefreshStage2(cfg, profile);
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
  std::mt19937_64 rng(kStage2Salt ^ (static_cast<uint64_t>(plan.seed) * 0x9E3779B97F4A7C15ULL));

  for (MutationFamily fam : plan.families) {
    bool applied = false;
    switch (fam) {
      case MutationFamily::kM26ProfileAndHardRegRename:
        applied = MutateM26ProfileAndHardRegRename(&out.mutated_cfg, &out.mutated_profile, &rng,
                                                   recog_ctx, recog_hooks);
        break;
      case MutationFamily::kM21SharedSuffixCrossJumpInjection:
        applied =
            MutateM21SharedSuffixCrossJumpInjection(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM25ReturnAndSwitchTailPerturb:
        applied = MutateM25ReturnAndSwitchTailPerturb(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM22NoopMoveInjection:
        applied = MutateM22NoopMoveInjection(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM23JumpChainAndEmptyBlock:
        applied = MutateM23JumpChainAndEmptyBlock(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM24UnreachableDeadBlock:
        applied = MutateM24UnreachableDeadBlock(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
    }
    if (applied) {
      out.applied_families.push_back(fam);
    }
  }
  return out;
}

// =============================================================================
// 5. Oracles F4-A (Structural + Subfunction) & F4-B (Whole-Stage Stage 2)
// =============================================================================

struct OracleFailure {
  bool failed = false;
  std::string oracle_name;
  std::string detail;
};

constexpr std::string_view kOracleStructural = "F4A_Stage2StructuralInvariants";
constexpr std::string_view kOracleSubfunction = "F4A_InvertDoCrossJumpSubfunction";
constexpr std::string_view kOracleStageRightInverse = "F4B_Pass02StageRightInverse";

std::string ValidateCanonicalStage2Cfg(const RtlControlFlowGraph& cfg) {
  if (cfg.rpo_blocks.empty()) {
    return "lifted CFG has zero basic blocks";
  }
  const size_t n = cfg.rpo_blocks.size();
  const std::vector<std::vector<size_t>> expected_preds = BuildPredecessors(cfg);

  // Collect canonical label tokens defined in linear RPO block order.
  absl::btree_set<std::string> defined_labels;
  size_t next_lbl = 0;
  for (size_t b = 0; b < n; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    if (blk.id != b) {
      return absl::StrFormat("block %zu has non-canonical id=%u", b, blk.id);
    }
    if (blk.rtl_insns.size() != blk.instructions.size()) {
      return absl::StrFormat("block %zu rtl_insns.size()=%zu != instructions.size()=%zu", b,
                             blk.rtl_insns.size(), blk.instructions.size());
    }
    for (size_t s : blk.successors) {
      if (s >= n) {
        return absl::StrFormat("block %zu has out-of-range successor %zu (n=%zu)", b, s, n);
      }
    }
    for (size_t t : blk.addr_vec_targets) {
      if (t >= n) {
        return absl::StrFormat("block %zu has out-of-range addr_vec_target %zu (n=%zu)", b, t, n);
      }
    }
    std::vector<size_t> actual_p = blk.predecessors;
    std::vector<size_t> exp_p = expected_preds[b];
    std::sort(actual_p.begin(), actual_p.end());
    std::sort(exp_p.begin(), exp_p.end());
    if (actual_p != exp_p) {
      return absl::StrFormat("block %zu predecessors mismatch (actual=%zu vs expected=%zu)", b,
                             actual_p.size(), exp_p.size());
    }
    if (blk.has_label) {
      defined_labels.insert(absl::StrCat("L", next_lbl++));
    }
    if (!blk.addr_vec_targets.empty()) {
      defined_labels.insert(absl::StrCat("L", next_lbl++));
    }
  }

  // Verify every `(label_ref ...)` resolves to a defined canonical label and
  // every non-fallthrough jump / tablejump target has `has_label == true`.
  for (size_t b = 0; b < n; ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    for (size_t t : blk.addr_vec_targets) {
      if (!cfg.rpo_blocks[t].has_label) {
        return absl::StrFormat("addr_vec target block %zu missing has_label", t);
      }
    }
    for (const std::string& raw : blk.instructions) {
      const auto parsed = ParsePatternAndNotes(raw);
      if (!parsed.ok()) {
        return absl::StrFormat("block %zu has unparseable RTL insn: %s", b, raw);
      }
      std::string bad_ref;
      parsed->pattern.Visit([&](const RtlExpr& node) {
        if (bad_ref.empty() && node.op == RtlOp::kLabelRef && !node.str_val.empty() &&
            !defined_labels.contains(node.str_val)) {
          bad_ref = node.str_val;
        }
      });
      if (!bad_ref.empty()) {
        return absl::StrFormat("block %zu references undefined label %s", b, bad_ref);
      }
    }
  }
  return "";
}

OracleFailure EvaluateStage2Oracles(const RtlControlFlowGraph& y_prime,
                                    const CompilationProfile& profile, GccContext* ctx,
                                    FunctionHooks* hooks, const FuzzStage2InverseProvider& provider,
                                    std::string_view only_oracle = "") {
  const bool want_struct = only_oracle.empty() || only_oracle == kOracleStructural;
  const bool want_subfn = only_oracle.empty() || only_oracle == kOracleSubfunction;
  const bool want_stage = only_oracle.empty() || only_oracle == kOracleStageRightInverse;

  // Run genuine in-process GCC forward `jump2` (`toplev.c:3140-3142`:
  // `jump_optimize(insns, 1, 1, 0)` when `optimize > 0`) to guarantee
  // `x' = f_2(y') \in Im(f_2)`.
  ctx->BeginFunction("fuzz_stage2_full_fwd");
  hooks->ApplyCompilationProfile(profile);
  rtx_equal_function_value_matters = 0;
  const SubfunctionBoundarySnapshot fwd_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kDoCrossJump, y_prime, {}, profile.optimize_level, profile.c_flags,
      profile.gp_symbol_sizes);
  const RtlControlFlowGraph& post_jump2 = fwd_snap.post_state;
  if (post_jump2.rpo_blocks.empty()) {
    return {.failed = true,
            .oracle_name = std::string(kOracleStageRightInverse),
            .detail = "Real GCC Stage 2 forward pass produced empty post_jump2"};
  }

  const RtlControlFlowGraph lifted_sched2 = InvertPass02Jump2CrossJump(post_jump2, profile);
  if (lifted_sched2.rpo_blocks.empty()) {
    return {.failed = true,
            .oracle_name = std::string(kOracleStructural),
            .detail = "InvertPass02Jump2CrossJump returned empty CFG"};
  }

  // 1. Oracle F4-A.1: Structural invariants (`pass == kSched2`, zero unexpanded
  //    `kReturn` on zero-frame leaves when `jump2` expanded `HAVE_return`, and
  //    canonical `id` / `predecessors` / `label` invariants).
  if (want_struct) {
    if (lifted_sched2.pass != RtlPassKind::kSched2) {
      return {.failed = true,
              .oracle_name = std::string(kOracleStructural),
              .detail = absl::StrCat("lifted.pass != kSched2 (got ",
                                     static_cast<int>(lifted_sched2.pass), ")")};
    }
    if (profile.optimize_level > 0 && IsZeroFrameLeafCfg(y_prime) &&
        !CfgContainsReturnOp(y_prime) && CfgContainsReturnOp(post_jump2) &&
        CfgContainsReturnOp(lifted_sched2)) {
      return {.failed = true,
              .oracle_name = std::string(kOracleStructural),
              .detail = absl::StrCat("Unexpanded kReturn survived on zero-frame leaf after jump2 "
                                     "HAVE_return expansion\npost_jump2:\n",
                                     post_jump2.FormatSummary(), "\nlifted_sched2:\n",
                                     lifted_sched2.FormatSummary())};
    }
    const std::string cfg_err = ValidateCanonicalStage2Cfg(lifted_sched2);
    if (!cfg_err.empty()) {
      return {.failed = true,
              .oracle_name = std::string(kOracleStructural),
              .detail = absl::StrCat("Canonical CFG violation: ", cfg_err, "\nlifted_sched2:\n",
                                     lifted_sched2.FormatSummary())};
    }
  }

  // 2. Oracle F4-A.2: `InvertDoCrossJump` subfunction right-inverse via
  //    `ExecuteSubfunctionBoundary(kDoCrossJump, ...)` across all `-O0..-O3`.
  if (want_subfn) {
    ctx->BeginFunction("fuzz_stage2_subfn_replay");
    hooks->ApplyCompilationProfile(profile);
    rtx_equal_function_value_matters = 0;
    const SubfunctionBoundarySnapshot replay = hooks->ExecuteSubfunctionBoundary(
        SubfunctionId::kDoCrossJump, lifted_sched2, {}, profile.optimize_level, profile.c_flags,
        profile.gp_symbol_sizes);
    const RtlCfgPassComparison cmp = replay.post_state.CompareAgainst(post_jump2);
    if (!cmp.MatchesExactly()) {
      return {.failed = true,
              .oracle_name = std::string(kOracleSubfunction),
              .detail = absl::StrCat(cmp.mismatch_detail, "\nlifted_sched2:\n",
                                     lifted_sched2.FormatSummary(), "\nexpected post_jump2:\n",
                                     post_jump2.FormatSummary(), "\nactual replay:\n",
                                     replay.post_state.FormatSummary())};
    }
  }

  // 3. Oracle F4-B: Whole-stage Stage 2 right-inverse via
  //    `VerifyJump2CrossJumpStageRightInverse(x', InvertPass02Jump2CrossJump(x', profile))`.
  if (want_stage && profile.optimize_level > 0) {
    ctx->BeginFunction("fuzz_stage2_verify_full");
    hooks->ApplyCompilationProfile(profile);
    rtx_equal_function_value_matters = 0;
    const RightInverseVerifier verifier(ctx, hooks, &provider);
    const RightInverseResult res =
        verifier.VerifyJump2CrossJumpStageRightInverse(post_jump2, lifted_sched2);
    if (!res.matches) {
      return {
          .failed = true,
          .oracle_name = std::string(kOracleStageRightInverse),
          .detail = absl::StrCat(res.diff_detail, "\nlifted_sched2:\n",
                                 lifted_sched2.FormatSummary(), "\nexpected post_jump2:\n",
                                 res.expected_summary, "\nactual replay:\n", res.actual_summary)};
    }
  }

  return {};
}

// =============================================================================
// 6. Test Fixtures & Entrypoints (`seed = 0..799` + 2 Mandatory Meta-Tests)
// =============================================================================

class Pass02Jump2CrossJumpFuzzTest : public ::testing::TestWithParam<int> {
 protected:
  static void SetUpTestSuite() {
    trace_ctx = new GccContext();
    trace_hooks = new FunctionHooks(trace_ctx);
    verify_ctx = new GccContext();
    verify_hooks = new FunctionHooks(verify_ctx);
    provider = new FuzzStage2InverseProvider();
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
  static FuzzStage2InverseProvider* provider;
};

GccContext* Pass02Jump2CrossJumpFuzzTest::trace_ctx = nullptr;
FunctionHooks* Pass02Jump2CrossJumpFuzzTest::trace_hooks = nullptr;
GccContext* Pass02Jump2CrossJumpFuzzTest::verify_ctx = nullptr;
FunctionHooks* Pass02Jump2CrossJumpFuzzTest::verify_hooks = nullptr;
FuzzStage2InverseProvider* Pass02Jump2CrossJumpFuzzTest::provider = nullptr;

TEST_P(Pass02Jump2CrossJumpFuzzTest, SeededStage2DifferentialAndRightInverseFuzz) {
  const int seed = GetParam();
  const SeedPlan plan = BuildSeedPlan(seed);
  const CachedStage2Seed& snap = GetCachedStage2Seed(plan.pool_idx, trace_ctx, trace_hooks);
  ASSERT_TRUE(snap.valid) << "Failed to capture Stage 2 seed snapshot for pool_idx="
                          << plan.pool_idx << " (" << snap.name << ")";

  const MutationOutcome outcome =
      ApplyMutationPlan(snap.sched2_pre, snap.base_profile, plan, verify_ctx, verify_hooks);

  // Validate legality via real GCC `recog` before invoking oracles.
  verify_ctx->BeginFunction("fuzz_stage2_recog_check");
  verify_hooks->ApplyCompilationProfile(outcome.mutated_profile);
  rtx_equal_function_value_matters = 0;
  verify_ctx->MaterializeFromCfg(outcome.mutated_cfg);
  std::string bad_insn;
  ASSERT_TRUE(verify_hooks->ValidateMaterializedInsnsRecognizable(&bad_insn))
      << "Illegal mutated RTL on seed=" << seed << " (" << snap.name << "): " << bad_insn
      << "\nCFG:\n"
      << outcome.mutated_cfg.FormatSummary();

  const OracleFailure fail = EvaluateStage2Oracles(outcome.mutated_cfg, outcome.mutated_profile,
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
          if (!HasBalancedLibcallNotes(cand)) {
            return false;
          }
          RtlControlFlowGraph clean = cand;
          CanonicalizeAndRefreshStage2(&clean, outcome.mutated_profile);
          if (!IsCfgRecognizableUnderProfile(clean, outcome.mutated_profile, verify_ctx,
                                             verify_hooks)) {
            return false;
          }
          const OracleFailure shrunk_fail =
              EvaluateStage2Oracles(clean, outcome.mutated_profile, verify_ctx, verify_hooks,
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

INSTANTIATE_TEST_SUITE_P(Pass02Jump2CrossJumpFuzz800Seeds, Pass02Jump2CrossJumpFuzzTest,
                         ::testing::Range(0, kNumFuzzSeeds),
                         [](const ::testing::TestParamInfo<int>& info) {
                           return absl::StrFormat("Seed%04d", info.param);
                         });

// Meta-Test 1: proves all 20 clean-room micro-kernels, all 7 compilation profiles
// across the 150 stratified corpus snapshots, and all 6 mutation families
// (`M2_1..M2_6`) fire non-vacuously with `recog`-valid mutations.
TEST(Pass02Jump2CrossJumpFuzzCoverageTest, ExercisesAllSeedPoolsProfilesAndMutationFamilies) {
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
    const CachedStage2Seed& mk = GetCachedStage2Seed(k, &ctx, &hooks);
    ASSERT_TRUE(mk.valid) << "Micro-kernel " << k << " (" << mk.name << ") invalid";
    EXPECT_GE(mk.sched2_pre.TotalInsnCount(), 2u) << mk.name;
  }

  // Kernel 6 (`Mk07SwitchAddrVecSharedTails`) has a switch `ADDR_VEC`, multiple
  // converging arms, and free caller-saved regs so every single mutation family
  // (`M2_1..M2_6`) produces a non-vacuous, `recog`-valid mutation.
  const CachedStage2Seed& mk_sw = GetCachedStage2Seed(/*pool_idx=*/6, &ctx, &hooks);
  ASSERT_TRUE(mk_sw.valid);
  for (int f = 0; f < kNumMutationFamilies; ++f) {
    SeedPlan single_plan;
    single_plan.seed = 400 + f * 29;
    single_plan.pool_idx = 6;
    single_plan.families = {static_cast<MutationFamily>(f)};
    const MutationOutcome out =
        ApplyMutationPlan(mk_sw.sched2_pre, mk_sw.base_profile, single_plan, &ctx, &hooks);
    const bool changed = (!out.applied_families.empty()) &&
                         (out.mutated_profile != mk_sw.base_profile ||
                          !out.mutated_cfg.CompareAgainst(mk_sw.sched2_pre).MatchesExactly());
    EXPECT_TRUE(changed) << "Mutation family " << MutationFamilyName(static_cast<MutationFamily>(f))
                         << " was vacuous";

    ctx.BeginFunction("fuzz_stage2_meta_recog");
    hooks.ApplyCompilationProfile(out.mutated_profile);
    rtx_equal_function_value_matters = 0;
    ctx.MaterializeFromCfg(out.mutated_cfg);
    std::string bad_insn;
    EXPECT_TRUE(hooks.ValidateMaterializedInsnsRecognizable(&bad_insn))
        << "Mutation family " << MutationFamilyName(static_cast<MutationFamily>(f))
        << " emitted unrecognized RTL: " << bad_insn;
  }

  // Also assert `M2_5_ReturnAndSwitchTailPerturb` fires non-vacuously on a
  // zero-frame leaf (`Mk04ZeroFrameLeafShortCircuitReturn`, `pool_idx = 3`).
  const CachedStage2Seed& mk_leaf = GetCachedStage2Seed(/*pool_idx=*/3, &ctx, &hooks);
  ASSERT_TRUE(mk_leaf.valid);
  SeedPlan leaf_plan;
  leaf_plan.seed = 505;
  leaf_plan.pool_idx = 3;
  leaf_plan.families = {MutationFamily::kM25ReturnAndSwitchTailPerturb};
  const MutationOutcome leaf_out =
      ApplyMutationPlan(mk_leaf.sched2_pre, mk_leaf.base_profile, leaf_plan, &ctx, &hooks);
  EXPECT_FALSE(leaf_out.applied_families.empty());
  EXPECT_FALSE(leaf_out.mutated_cfg.CompareAgainst(mk_leaf.sched2_pre).MatchesExactly());
}

bool CfgContainsTriggerConstInt(const RtlControlFlowGraph& cfg, int64_t target_val) {
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& raw : blk.instructions) {
      const auto parsed = ParsePatternAndNotes(raw);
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
// shrinks a synthetic failing `.10.sched2` CFG down to a minimal reproducer using
// parsed `RtlExpr` AST inspection (zero raw string scanning).
TEST(Pass02Jump2CrossJumpFuzzShrinkerTest, GreedyShrinkerReducesFailingInputToMinimalReproducer) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kSched2;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  static constexpr int kTempRegs[] = {8, 9, 10, 11, 12, 13, 14, 15, 24, 25};
  for (int i = 0; i < 10; ++i) {
    const std::string reg_atom = FormatRegAtom(RtlMachineMode::kSi, kTempRegs[i]);
    if (i == 4) {
      cfg.rpo_blocks[0].AddPatternOnly(
          absl::StrCat("(set ", reg_atom, " (const_int ", kShrinkTriggerConst, "))"));
    } else {
      cfg.rpo_blocks[0].AddPatternOnly(
          absl::StrCat("(set ", reg_atom, " (const_int ", i + 1, "))"));
    }
  }
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 12 t4))");
  cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2"}};
  CanonicalizeAndRefreshStage2(&cfg, prof);

  const RtlControlFlowGraph shrunk =
      GreedyShrinkRtlCfg(cfg, prof, /*reload_completed=*/true, [](const RtlControlFlowGraph& cand) {
        return CfgContainsTriggerConstInt(cand, kShrinkTriggerConst);
      });
  EXPECT_LE(shrunk.TotalInsnCount(), 3u);
  EXPECT_TRUE(CfgContainsTriggerConstInt(shrunk, kShrinkTriggerConst));
}

}  // namespace
}  // namespace rom_nom_nom::lifter
