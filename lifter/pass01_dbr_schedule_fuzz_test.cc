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
#include "lifter/invert_fill_eager_delay_slots.h"
#include "lifter/invert_fill_simple_delay_slots.h"
#include "lifter/invert_make_return_insns.h"
#include "lifter/invert_relax_delay_slots.h"
#include "lifter/pass00_final_and_gas.h"
#include "lifter/pass01_dbr_schedule.h"
#include "lifter/reorg_model.h"
#include "lifter/rtl_cfg_utils.h"
#include "lifter/rtl_liveness.h"

extern "C" {
extern int rtx_equal_function_value_matters;
int GccNumDelaySlots(rtx_def* insn) asm("num_delay_slots");
int GccEligibleForDelay(rtx_def* delay_insn, int slot, rtx_def* candidate_insn,
                        int flags) asm("eligible_for_delay");
int GccEligibleForAnnulFalse(rtx_def* delay_insn, int slot, rtx_def* candidate_insn,
                             int flags) asm("eligible_for_annul_false");
}  // extern "C"

namespace rom_nom_nom::lifter {
namespace {

using ::rom_nom_nom::gcc_harness::FunctionCompilationTrace;
using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;
using ::rom_nom_nom::gcc_harness::RightInverseResult;
using ::rom_nom_nom::gcc_harness::RightInverseVerifier;
using ::rom_nom_nom::gcc_harness::Rtx;
using ::rom_nom_nom::gcc_harness::SubfunctionBoundarySnapshot;
using ::rom_nom_nom::gcc_harness::SubfunctionId;
using ::rom_nom_nom::gcc_harness::SubfunctionInverseProvider;

constexpr int kNumFuzzSeeds = 800;
constexpr int kNumMicroSeeds = 200;
constexpr int kNumMicroKernels = 20;
constexpr int kNumStratifiedCorpusSeeds = 150;
constexpr uint64_t kStage1Salt = 0x57A6E1F400ULL;

constexpr int kMipsSpReg = 29;
constexpr int kMipsFpReg = 30;
constexpr int kMipsRaReg = 31;
constexpr int kShrinkTriggerConst = 13131;

class FuzzStage1InverseProvider final : public SubfunctionInverseProvider {
 public:
  void SetActiveProfile(const CompilationProfile& profile) { active_profile_ = profile; }

  RtlControlFlowGraph InvertFinalAndGasFunction(
      absl::Span<const uint32_t> machine_words_x) const override {
    return lifter::InvertFinalAndGasFunction(machine_words_x);
  }

  RtlControlFlowGraph InvertFinalAndGasFunction(const Stage0FunctionInput& input_x) const override {
    return lifter::InvertFinalAndGasFunction(input_x);
  }

  RtlControlFlowGraph InvertMakeReturnInsns(
      const RtlControlFlowGraph& dbr_return_cfg_x) const override {
    return lifter::InvertMakeReturnInsns(dbr_return_cfg_x, active_profile_);
  }

  RtlControlFlowGraph InvertRelaxDelaySlots(
      const RtlControlFlowGraph& dbr_relaxed_cfg_x) const override {
    return lifter::InvertRelaxDelaySlots(dbr_relaxed_cfg_x, active_profile_);
  }

  RtlControlFlowGraph InvertFillEagerDelaySlots(
      const RtlControlFlowGraph& dbr_eager_cfg_x) const override {
    return lifter::InvertFillEagerDelaySlots(dbr_eager_cfg_x, active_profile_);
  }

  RtlControlFlowGraph InvertFillEagerDelaySlots(const RtlControlFlowGraph& dbr_eager_cfg_x,
                                                const CompilationProfile& profile) const override {
    return lifter::InvertFillEagerDelaySlots(dbr_eager_cfg_x, profile);
  }

  RtlControlFlowGraph InvertFillSimpleDelaySlots(
      const RtlControlFlowGraph& dbr_simple_cfg_x) const override {
    return lifter::InvertFillSimpleDelaySlots(dbr_simple_cfg_x, active_profile_);
  }

  RtlControlFlowGraph InvertFillSimpleDelaySlots(const RtlControlFlowGraph& dbr_simple_cfg_x,
                                                 const CompilationProfile& profile) const override {
    return lifter::InvertFillSimpleDelaySlots(dbr_simple_cfg_x, profile);
  }

  RtlControlFlowGraph InvertDbrSchedule(const RtlControlFlowGraph& dbr_cfg_x) const override {
    return lifter::InvertPass01DbrSchedule(dbr_cfg_x, active_profile_);
  }

  RtlControlFlowGraph InvertDbrSchedule(const RtlControlFlowGraph& dbr_cfg_x,
                                        const CompilationProfile& profile) const override {
    return lifter::InvertPass01DbrSchedule(dbr_cfg_x, profile);
  }

 private:
  CompilationProfile active_profile_{.optimize_level = 2, .c_flags = {"-O2"}};
};

enum class MutationFamily : int {
  kM11DelaySlotCandidateInjection = 0,
  kM12BranchPolarityAndTrampoline = 1,
  kM13RedundantInsnAndReturnTail = 2,
  kM14HazardAndMayTrapInjection = 3,
  kM15IsaAndOptProfileSweep = 4,
  kM16PostReloadHardRegRename = 5,
};

constexpr int kNumMutationFamilies = 6;

std::string_view MutationFamilyName(MutationFamily fam) {
  switch (fam) {
    case MutationFamily::kM11DelaySlotCandidateInjection:
      return "M1_1_DelaySlotCandidateInjection";
    case MutationFamily::kM12BranchPolarityAndTrampoline:
      return "M1_2_BranchPolarityAndTrampoline";
    case MutationFamily::kM13RedundantInsnAndReturnTail:
      return "M1_3_RedundantInsnAndReturnTail";
    case MutationFamily::kM14HazardAndMayTrapInjection:
      return "M1_4_HazardAndMayTrapInjection";
    case MutationFamily::kM15IsaAndOptProfileSweep:
      return "M1_5_IsaAndOptProfileSweep";
    case MutationFamily::kM16PostReloadHardRegRename:
      return "M1_6_PostReloadHardRegRename";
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

// `PrepareReorgState` (called by `ExecuteSubfunctionBoundary`) populates GCC's
// global `unfilled_slots_obstack` without freeing it afterwards, whereas
// `dbr_schedule` (`reorg.c:4218-4238`) appends to it when
// `unfilled_firstobj != 0`. Running `RunMakeReturnInsns` on a trivial
// 0-delay-slot CFG re-initializes `unfilled_slots_obstack` cleanly empty
// before invoking `RunDbrSchedule` / `VerifyDbrStageRightInverse`.
void ResetUnfilledSlotsObstack(GccContext* ctx, FunctionHooks* hooks) {
  RtlControlFlowGraph noop_cfg;
  noop_cfg.pass = RtlPassKind::kDbr;
  noop_cfg.rpo_blocks.resize(1);
  noop_cfg.rpo_blocks[0].AddPatternOnly("(set (reg:SI 2 v0) (const_int 0))");
  ctx->MaterializeFromCfg(noop_cfg);
  hooks->RunMakeReturnInsns();
}

// =============================================================================
// 1. Seed Pool: 20 Clean-Room ANSI C89 Micro-Kernels + 150 Stratified Corpus
// =============================================================================

const std::vector<RoundTripTestCase>& GetSyntheticMicroKernels() {
  static const auto* const k_kernels = new std::vector<RoundTripTestCase>{
      // 01: Backward simple delay slots before branch, call, and return.
      {
          .test_name = "Mk01BackwardSimpleDelaySlots",
          .function_name = "Mk01BackwardSimpleDelaySlots",
          .original_c = R"(
extern s32 ExtDbr01(s32 x, s32 y);
s32 Mk01BackwardSimpleDelaySlots(s32 a, s32 b, s32 sel) {
    s32 u = a + 7;
    s32 v = b ^ 0x15;
    if (sel != 0) {
        return ExtDbr01(u, v) + 3;
    }
    return (u << 1) + v;
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      },
      // 02: Eager target-thread stealing across likely-taken branches.
      {
          .test_name = "Mk02EagerTargetThreadSteal",
          .function_name = "Mk02EagerTargetThreadSteal",
          .original_c = R"(
s32 Mk02EagerTargetThreadSteal(s32* out, s32 a, s32 b) {
    s32 r = 0;
    if (a != 0) {
        r = b + 17;
        out[0] = r;
    } else {
        r = b - 11;
        out[1] = r;
    }
    return r ^ a;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 03: Eager fallthrough-thread stealing on unlikely-taken `eq 0` branches.
      {
          .test_name = "Mk03EagerFallthroughSteal",
          .function_name = "Mk03EagerFallthroughSteal",
          .original_c = R"(
s32 Mk03EagerFallthroughSteal(s32* out, s32 cond, s32 x, s32 y) {
    if (cond == 0) {
        out[0] = x + 3;
        return x;
    }
    out[1] = y + 9;
    return (y << 2) ^ x;
}
)",
          .options = {.c_flags = {"-O2", "-mips2"}},
      },
      // 04: `-mips2 -mcpu=r4000` trapping target load triggering annulled branch-likely.
      {
          .test_name = "Mk04Mips2AnnulledBranchLikely",
          .function_name = "Mk04Mips2AnnulledBranchLikely",
          .original_c = R"(
s32 Mk04Mips2AnnulledBranchLikely(const s32* p, s32 cond, s32 fallback) {
    if (cond != 0) {
        return p[0] + p[1] + 5;
    }
    return fallback ^ 0x2a;
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      },
      // 05: Short conditional skip triggering `reorg.c:1143` `optimize_skip`.
      {
          .test_name = "Mk05OptimizeSkipShortBranch",
          .function_name = "Mk05OptimizeSkipShortBranch",
          .original_c = R"(
s32 Mk05OptimizeSkipShortBranch(s32* out, s32 cond, s32 x, s32 y) {
    s32 acc = x + y;
    if (cond > 0) {
        acc = x ^ 0x33;
    }
    if (y == 0) {
        out[0] = acc;
    }
    return acc + 1;
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      },
      // 06: Conditional branch around unconditional jump (`reorg.c:3788-3852`).
      {
          .test_name = "Mk06RelaxCondAroundUncondJump",
          .function_name = "Mk06RelaxCondAroundUncondJump",
          .original_c = R"(
s32 Mk06RelaxCondAroundUncondJump(const s32* p, s32 a, s32 b) {
    s32 v = p[0];
    if (a != 0) {
        while (v > 0) {
            v -= 1;
            if (v == b) {
                return 7;
            }
        }
        return v;
    }
    return -1;
}
)",
          .options = {.c_flags = {"-O2", "-mips1"}},
      },
      // 07: Jump-to-jump trampoline chains (`reorg.c:3884-3899`).
      {
          .test_name = "Mk07RelaxJumpToJumpTrampoline",
          .function_name = "Mk07RelaxJumpToJumpTrampoline",
          .original_c = R"(
s32 Mk07RelaxJumpToJumpTrampoline(const s32* p, s32 n) {
    s32 i = 0;
    s32 sum = 0;
    while (i < n) {
        s32 x = p[i++];
        if (x == 0) continue;
        if (x < 0) {
            if (x < -50) break;
            sum -= x;
            continue;
        }
        sum += x;
    }
    return sum;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 08: Zero-frame leaf with multiple early returns (`reorg.c:4058-4173`).
      {
          .test_name = "Mk08MakeReturnZeroFrameLeaf",
          .function_name = "Mk08MakeReturnZeroFrameLeaf",
          .original_c = R"(
s32 Mk08MakeReturnZeroFrameLeaf(const s32* p, s32 k, s32 b) {
    if (k < 0) return -1;
    if (k == 0) return p[0] + b;
    if (k == 1) return p[1] - b;
    if (k == 2) return p[2] ^ 7;
    return (p[0] + p[1]) ^ k;
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      },
      // 09: Non-zero-frame function with callee-saved regs and epilogue delay slot.
      {
          .test_name = "Mk09NonZeroFrameEpilogueDelaySlot",
          .function_name = "Mk09NonZeroFrameEpilogueDelaySlot",
          .original_c = R"(
extern s32 ExtDbr09(s32 x, s32 y);
s32 Mk09NonZeroFrameEpilogueDelaySlot(const s32* p, s32 a, s32 b) {
    s32 s0 = p[0] + a;
    s32 s1 = p[1] - b;
    if (a < 0) {
        return ExtDbr09(s0, 1) + s1;
    }
    return ExtDbr09(s1, 2) + s0 + s1;
}
)",
          .options = {.c_flags = {"-O2", "-mips2"}},
      },
      // 10: Redundant idempotent init across branch & arms (`reorg.c:1953-2141`).
      {
          .test_name = "Mk10RedundantInsnAcrossBranch",
          .function_name = "Mk10RedundantInsnAcrossBranch",
          .original_c = R"(
s32 Mk10RedundantInsnAcrossBranch(s32* out, s32 sel, s32 a) {
    s32 k = 42;
    if (sel == 0) {
        out[0] = k;
        return a + k;
    }
    out[1] = 42;
    return (a ^ 42) + 1;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 11: 32-bit `large_int` and 64-bit `s64` triggering forward-scan `try_split`.
      {
          .test_name = "Mk11LargeIntAndMovdiForwardSplit",
          .function_name = "Mk11LargeIntAndMovdiForwardSplit",
          .original_c = R"(
extern s32 ExtDbr11(s32 x, s64 w);
s32 Mk11LargeIntAndMovdiForwardSplit(s32 cond, s64 a, s64 b) {
    s64 r = (cond != 0) ? (a + b) : (a - b);
    if (cond > 0) {
        return ExtDbr11(0x12345678, r) + 0x00123456;
    }
    return (s32)(r ^ 0x12345678L);
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      },
      // 12: Counted loop with backedge and loop-top compensation (`NOTE_INSN_LOOP_BEG`).
      {
          .test_name = "Mk12LoopBackedgeAndCompensation",
          .function_name = "Mk12LoopBackedgeAndCompensation",
          .original_c = R"(
s32 Mk12LoopBackedgeAndCompensation(const s32* p, s32 n, s32 seed) {
    s32 i;
    s32 acc = seed;
    for (i = 0; i < n; ++i) {
        s32 v = p[i];
        if ((v & 1) != 0) {
            acc += v + 3;
        } else {
            acc ^= v;
        }
    }
    return acc;
}
)",
          .options = {.c_flags = {"-O2", "-mips2"}},
      },
      // 13: Dense 6-case `switch` (`ADDR_VEC` tablejump) with per-arm delay slots.
      {
          .test_name = "Mk13SwitchAddrVecDelaySlots",
          .function_name = "Mk13SwitchAddrVecDelaySlots",
          .original_c = R"(
s32 Mk13SwitchAddrVecDelaySlots(s32* out, s32 op, s32 a, s32 b) {
    s32 v = a;
    switch (op) {
        case 0: v = a + 1; out[0] = v; break;
        case 1: v = a - 2; out[0] = v; break;
        case 2: v = b + 3; out[0] = v; break;
        case 3: v = a ^ b; out[1] = v; break;
        case 4: v = a | b; out[1] = v; break;
        case 5: v = b << 2; out[0] = v; break;
        default: v = 0; break;
    }
    return v + out[0];
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      },
      // 14: Calls with mixed GPR/FP arguments and FP condition branches.
      {
          .test_name = "Mk14CallWithMultiArgAndFpDelay",
          .function_name = "Mk14CallWithMultiArgAndFpDelay",
          .original_c = R"(
extern f32 ExtDbrFp14(f32 x, f32 y, s32 k);
f32 Mk14CallWithMultiArgAndFpDelay(f32 a, f32 b, s32 k) {
    if (a < b) {
        return ExtDbrFp14(a + 1.5f, b, k + 1) * 2.0f;
    }
    return ExtDbrFp14(b, a - 0.5f, k - 1) + 1.0f;
}
)",
          .options = {.c_flags = {"-O2", "-mips2"}},
      },
      // 15: `-mips1 -mcpu=r3000` load-delay hazards (`dslot == no` for loads).
      {
          .test_name = "Mk15Mips1LoadDelayIneligible",
          .function_name = "Mk15Mips1LoadDelayIneligible",
          .original_c = R"(
s32 Mk15Mips1LoadDelayIneligible(const s32* p, s32* q, s32 sel) {
    s32 x = p[0];
    s32 y = p[1];
    if (sel != 0) {
        q[0] = x + y;
        return x;
    }
    q[1] = x - y;
    return y;
}
)",
          .options = {.c_flags = {"-O2", "-mips1", "-mcpu=r3000"}},
      },
      // 16: Integer multiply/divide (`HI`/`LO`) before branches and returns.
      {
          .test_name = "Mk16MulDivAndHiLoDelaySlots",
          .function_name = "Mk16MulDivAndHiLoDelaySlots",
          .original_c = R"(
s32 Mk16MulDivAndHiLoDelaySlots(s32 a, s32 b, s32 sel) {
    s32 q = a / (b | 1);
    s32 m = a * (b + 3);
    if (sel > 0) {
        return q + m + 5;
    }
    return (q ^ m) - 2;
}
)",
          .options = {.c_flags = {"-O2", "-mips1"}},
      },
      // 17: `-O1 -mips2 -mcpu=r4000` (runs `dbr_schedule` without `sched2`).
      {
          .test_name = "Mk17O1DbrWithoutSched2",
          .function_name = "Mk17O1DbrWithoutSched2",
          .original_c = R"(
extern s32 ExtDbr17(s32 x);
s32 Mk17O1DbrWithoutSched2(const s32* p, s32 a, s32 b) {
    s32 res = p[0] + a;
    if (a == b) {
        return ExtDbr17(res);
    }
    if (a > b) {
        res = p[1] - b;
        return res;
    }
    return res + p[2];
}
)",
          .options = {.c_flags = {"-O1", "-mips2", "-mcpu=r4000"}},
      },
      // 18: `-O0` unoptimized control flow (`RunsDbrSchedule == false`).
      {
          .test_name = "Mk18O0DbrDisabledPassthrough",
          .function_name = "Mk18O0DbrDisabledPassthrough",
          .original_c = R"(
extern s32 ExtDbr18(s32 x);
s32 Mk18O0DbrDisabledPassthrough(s32 op, s32 a, s32 b) {
    s32 r = a + b;
    switch (op) {
        case 0: r += 1; break;
        case 1: r -= 2; break;
        case 2: r ^= 3; break;
        case 3: r = ExtDbr18(r); break;
        default: r = b; break;
    }
    return r;
}
)",
          .options = {.c_flags = {"-O0"}},
      },
      // 19: `-O3 -mips2` loop + multi-branch with calls exercising 2-pass reorg.
      {
          .test_name = "Mk19O3Mips2TwoPassLoopAndIf",
          .function_name = "Mk19O3Mips2TwoPassLoopAndIf",
          .original_c = R"(
extern s32 ExtDbr19(s32 x);
s32 Mk19O3Mips2TwoPassLoopAndIf(s32* buf, s32 n, s32 k) {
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
            acc += ExtDbr19(x);
        }
    }
    return acc;
}
)",
          .options = {.c_flags = {"-O3", "-mips2"}},
      },
      // 20: Floating-point clamp with shared `(use (reg/i:DF 32 $f0))` bridge.
      {
          .test_name = "Mk20SharedUseBridgeAndFloatCompare",
          .function_name = "Mk20SharedUseBridgeAndFloatCompare",
          .original_c = R"(
f64 Mk20SharedUseBridgeAndFloatCompare(f64 x, f64 lo, f64 hi, s32 bypass) {
    f64 out = 0.0;
    if (!bypass) {
        if (x >= lo) {
            if (x < hi) {
                out = x * 1.5;
            } else {
                out = hi;
            }
        } else {
            out = lo;
        }
    }
    return out;
}
)",
          .options = {.c_flags = {"-O1", "-mips2", "-mcpu=r4000"}},
      },
  };
  return *k_kernels;
}

const std::vector<size_t>& GetCachedStratifiedCorpusIndices() {
  static const auto* const k_indices =
      new std::vector<size_t>(GetStratifiedCorpusCaseIndices(kNumStratifiedCorpusSeeds));
  return *k_indices;
}

struct CachedStage1Seed {
  std::string name;
  CompilationProfile base_profile;
  RtlControlFlowGraph jump2_pre;
  bool valid = false;
};

const CachedStage1Seed& GetCachedStage1Seed(int pool_idx, GccContext* trace_ctx,
                                            FunctionHooks* trace_hooks) {
  static auto* const k_cache = new absl::btree_map<int, CachedStage1Seed>();
  if (auto it = k_cache->find(pool_idx); it != k_cache->end()) {
    return it->second;
  }

  FunctionCompilationTrace live_trace;
  const FunctionCompilationTrace* trace_ptr = nullptr;
  std::string seed_name;
  if (pool_idx < kNumMicroKernels) {
    const RoundTripTestCase& tc = GetSyntheticMicroKernels()[static_cast<size_t>(pool_idx)];
    seed_name = tc.test_name;
    trace_ctx->BeginFunction("fuzz_stage1_seed");
    trace_hooks->ApplyCompilationProfile(
        {OptLevelFromFlags(tc.options.c_flags), tc.options.c_flags, {}});
    live_trace = trace_hooks->TraceForwardCompilation(tc);
    // Reset `function.c`'s static `prologue`/`epilogue` UID arrays populated
    // by `thread_prologue_and_epilogue_insns` during `TraceForwardCompilation`
    // (`function.c:5537-5611`) so later `RunDbrSchedule` calls on fresh CFGs
    // never collide with stale UIDs inside `reposition_prologue_and_epilogue_notes`.
    RtlControlFlowGraph reset_cfg;
    reset_cfg.pass = RtlPassKind::kGreg;
    reset_cfg.rpo_blocks.resize(1);
    reset_cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (const_int 0))");
    reset_cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
    reset_cfg.rpo_blocks[0].AddPatternOnly("(parallel[ (return) (use (reg:SI 31 ra)) ] )");
    reset_cfg.rpo_blocks[0].has_trailing_barrier = true;
    trace_hooks->ExecuteSubfunctionBoundary(SubfunctionId::kScheduleBlockSched2, reset_cfg, {}, 2,
                                            {"-O2"});
    trace_ptr = &live_trace;
  } else {
    const auto& corpus_indices = GetCachedStratifiedCorpusIndices();
    const size_t c_idx = corpus_indices[static_cast<size_t>(pool_idx - kNumMicroKernels)];
    seed_name = GetSharedRoundTripTestCases()[c_idx].test_name;
    const absl::StatusOr<const FunctionCompilationTrace*> cached_trace =
        gcc_harness::GetCachedSharedCorpusTraceByIndex(c_idx);
    EXPECT_TRUE(cached_trace.ok()) << seed_name << ": " << cached_trace.status();
    if (!cached_trace.ok()) {
      CachedStage1Seed invalid;
      invalid.name = std::move(seed_name);
      auto [it, _] = k_cache->emplace(pool_idx, std::move(invalid));
      return it->second;
    }
    trace_ptr = *cached_trace;
  }
  const FunctionCompilationTrace& trace = *trace_ptr;

  CachedStage1Seed snap;
  snap.name = std::move(seed_name);
  snap.base_profile = trace.stage0_input.profile;

  for (const SubfunctionBoundarySnapshot& s : trace.subfunction_snapshots) {
    if (s.subfunction_id == SubfunctionId::kFillSimpleDelaySlots) {
      snap.jump2_pre = s.pre_state;
      break;
    }
  }
  if (snap.jump2_pre.rpo_blocks.empty()) {
    if (auto it = trace.pass_snapshots.find(RtlPassKind::kJump2);
        it != trace.pass_snapshots.end()) {
      snap.jump2_pre = it->second;
    }
  }
  snap.jump2_pre.pass = RtlPassKind::kJump2;
  snap.valid = !snap.jump2_pre.rpo_blocks.empty();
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
  std::mt19937_64 rng(kStage1Salt + static_cast<uint64_t>(seed));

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
  //   M1_5 (ISA & opt sweep) -> M1_6 (hard-reg rename) ->
  //   M1_2 (branch polarity & trampoline) -> M1_1 (delay-slot candidate injection) ->
  //   M1_3 (redundant insn & return tail) -> M1_4 (hazard & may-trap injection).
  static constexpr MutationFamily kCompositionOrder[kNumMutationFamilies] = {
      MutationFamily::kM15IsaAndOptProfileSweep,
      MutationFamily::kM16PostReloadHardRegRename,
      MutationFamily::kM12BranchPolarityAndTrampoline,
      MutationFamily::kM11DelaySlotCandidateInjection,
      MutationFamily::kM13RedundantInsnAndReturnTail,
      MutationFamily::kM14HazardAndMayTrapInjection,
  };
  for (MutationFamily fam : kCompositionOrder) {
    if (selected.contains(static_cast<int>(fam))) {
      plan.families.push_back(fam);
    }
  }
  return plan;
}

// =============================================================================
// 3. Stage 1 Safe AST Inspection, CFG Rebuilding, & Liveness Helpers
// =============================================================================

bool IsCodeLabelOrNote(const RtlExpr& pat) {
  return pat.op == RtlOp::kCodeLabel || pat.op == RtlOp::kNote || pat.op == RtlOp::kBarrier;
}

bool IsReturnValueUseOrClobber(const RtlExpr& pat) {
  return pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber;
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
// returns, return-value `(use ...)`, epilogue `$sp`/`$ra` restores, and outside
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

// Finds the index of a `CALL_INSN` in `blk` outside `REG_LIBCALL`..`REG_RETVAL`
// spans (if any), suitable for injecting delay-slot candidates directly before
// the call (`fill_simple_delay_slots(non_jumps_p = 1)`).
std::optional<size_t> FindSafeCallInsertionIndex(const RtlBasicBlock& blk, bool is_entry_block) {
  const size_t head = FindPostPrologueSafeStart(blk, is_entry_block);
  int libcall_depth = 0;
  for (size_t i = head; i < blk.instructions.size(); ++i) {
    const auto parsed = ParsePatternAndNotes(blk.instructions[i]);
    if (!parsed.ok()) {
      continue;
    }
    if (libcall_depth == 0 && ContainsCallInExpr(parsed->pattern) &&
        parsed->pattern.op != RtlOp::kSequence) {
      return i;
    }
    for (const RtlRegNote& note : parsed->reg_notes) {
      if (note.kind == RtlMachineMode::kRegLibcall) ++libcall_depth;
      if (note.kind == RtlMachineMode::kRegRetval) --libcall_depth;
    }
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

void CanonicalizeAndRefreshStage1(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                  const absl::btree_set<int>& fresh_regs = {},
                                  bool full_note_refresh = false) {
  RebuildIdsAndPredecessors(cfg);
  SynchronizeCanonicalLabels(cfg, CanonicalLabelSyncOptions{.strip_call_fusage_on_rewrite = false});
  RebuildIdsAndPredecessors(cfg);
  if (profile.optimize_level <= 0) {
    cfg->sideband.basic_block_live_at_start.clear();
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
    cfg->pass = RtlPassKind::kJump2;
    return;
  }
  if (full_note_refresh) {
    RefreshLivenessPreservingMemDeadNotes(cfg, profile, /*reload_completed=*/true,
                                          /*update_reg_notes=*/true);
    if (ParseEffectiveFlags(profile).RunsSched1()) {
      CanonicalizeCfgLivenessNoteOrder(cfg, profile, /*sched_note_order=*/true,
                                       /*reload_completed=*/true);
    }
    cfg->pass = RtlPassKind::kJump2;
    return;
  }
  // Always refresh `basic_block_live_at_start` without fabricating non-GCC
  // `(REG_DEAD (reg scr))` notes onto pre-existing `-O1` reload-spill scratch
  // registers (`PRESERVE_DEATH_INFO_REGNO_P` is undefined on MIPS).
  RefreshLivenessPreservingMemDeadNotes(cfg, profile, /*reload_completed=*/true,
                                        /*update_reg_notes=*/false);
  if (!fresh_regs.empty()) {
    RtlControlFlowGraph annotated = *cfg;
    RefreshLivenessPreservingMemDeadNotes(&annotated, profile, /*reload_completed=*/true,
                                          /*update_reg_notes=*/true);
    if (ParseEffectiveFlags(profile).RunsSched1()) {
      CanonicalizeCfgLivenessNoteOrder(&annotated, profile, /*sched_note_order=*/true,
                                       /*reload_completed=*/true);
    }
    for (size_t b = 0; b < cfg->rpo_blocks.size() && b < annotated.rpo_blocks.size(); ++b) {
      RtlBasicBlock& dst_blk = cfg->rpo_blocks[b];
      const RtlBasicBlock& src_blk = annotated.rpo_blocks[b];
      bool block_changed = false;
      for (size_t i = 0; i < dst_blk.instructions.size() && i < src_blk.instructions.size(); ++i) {
        auto dst_pn = ParsePatternAndNotes(dst_blk.instructions[i]);
        auto src_pn = ParsePatternAndNotes(src_blk.instructions[i]);
        if (!dst_pn.ok() || !src_pn.ok()) {
          continue;
        }
        bool insn_changed = false;
        for (const RtlRegNote& fn : src_pn->reg_notes) {
          if ((fn.kind != RtlMachineMode::kRegDead && fn.kind != RtlMachineMode::kRegUnused) ||
              !fn.datum.IsReg() || fn.datum.IsArgPointerReg() ||
              !fresh_regs.contains(fn.datum.RegNo())) {
            continue;
          }
          const bool exists = std::any_of(
              dst_pn->reg_notes.begin(), dst_pn->reg_notes.end(), [&](const RtlRegNote& ex) {
                return ex.kind == fn.kind && ex.datum.IsReg() && !ex.datum.IsArgPointerReg() &&
                       ex.datum.RegNo() == fn.datum.RegNo();
              });
          if (!exists) {
            dst_pn->reg_notes.push_back(fn);
            insn_changed = true;
          }
        }
        if (insn_changed) {
          dst_blk.instructions[i] = FormatPn(*dst_pn);
          block_changed = true;
        }
      }
      if (block_changed) {
        dst_blk.SyncRtlInsnsFromInstructions();
      }
    }
  }
  cfg->pass = RtlPassKind::kJump2;
}

bool IsCfgRecognizableUnderProfile(const RtlControlFlowGraph& cfg,
                                   const CompilationProfile& profile, GccContext* ctx,
                                   FunctionHooks* hooks) {
  ctx->BeginFunction("fuzz_stage1_cand_recog");
  hooks->ApplyCompilationProfile(profile);
  rtx_equal_function_value_matters = 0;
  ctx->MaterializeFromCfg(cfg);
  return hooks->ValidateMaterializedInsnsRecognizable();
}

// Returns true if `cfg` contains a MIPS `div`/`mod` `parallel` whose `mips.md`
// recognition predicate (`config/mips/mips.md:1295-1483`) conflicts with
// `cand_opt_level`.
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

// Returns the logical complement of a reversible integer comparison `RtlOp`
// (`eq <-> ne`, `lt <-> ge`, `le <-> gt`, `ltu <-> geu`, `leu <-> gtu`).
std::optional<RtlOp> InvertIntComparisonOp(RtlOp op) {
  switch (op) {
    case RtlOp::kEq:
      return RtlOp::kNe;
    case RtlOp::kNe:
      return RtlOp::kEq;
    case RtlOp::kLt:
      return RtlOp::kGe;
    case RtlOp::kGe:
      return RtlOp::kLt;
    case RtlOp::kLe:
      return RtlOp::kGt;
    case RtlOp::kGt:
      return RtlOp::kLe;
    case RtlOp::kLtu:
      return RtlOp::kGeu;
    case RtlOp::kGeu:
      return RtlOp::kLtu;
    case RtlOp::kLeu:
      return RtlOp::kGtu;
    case RtlOp::kGtu:
      return RtlOp::kLeu;
    default:
      return std::nullopt;
  }
}

// Builds `1..3` delay-slot-eligible (`dslot == no && length == 1`, verified
// via `reorg_model::IsEligibleForMipsDelaySlot`) ALU insns on free scratch GPRs.
std::vector<RtlInsn> BuildDelayEligibleInsns(int r0, int r1, int count,
                                             const CompilationProfile& profile,
                                             std::mt19937_64* rng) {
  const int n = std::clamp(count, 1, 3);
  const std::string a = FormatRegAtom(RtlMachineMode::kSi, r0);
  const std::string b = FormatRegAtom(RtlMachineMode::kSi, r1);
  const int k1 = 3 + static_cast<int>((*rng)() % 29);
  const int k2 = 5 + static_cast<int>((*rng)() % 31);
  const int k3 = 1 + static_cast<int>((*rng)() % 3);

  const std::vector<std::string> candidates = {
      absl::StrCat("(set ", a, " (const_int ", k1, "))"),
      absl::StrCat("(set ", b, " (plus:SI ", a, " (const_int ", k2, ")))"),
      absl::StrCat("(set ", a, " (ashift:SI ", b, " (const_int ", k3, ")))"),
  };

  const MipsDelaySlotOptions opts = MakeMipsDelaySlotOptions(profile, MipsDelaySlotKind::kBranch,
                                                             MipsDelaySlotAnnulMode::kNormal);
  std::vector<RtlInsn> out;
  out.reserve(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    const auto parsed = ParsePatternAndNotes(candidates[static_cast<size_t>(i)]);
    if (parsed.ok() && IsEligibleForMipsDelaySlot(parsed->pattern, opts)) {
      out.push_back(MakeRtlInsn(candidates[static_cast<size_t>(i)]));
    }
  }
  return out;
}

// =============================================================================
// 4. All 6 Stage 1 Mutation Families (`M1_1..M1_6`)
// =============================================================================

// `M1_5_IsaAndOptProfileSweep`: sweeps `-mips1 -mcpu=r3000` vs `-mips2 -mcpu=r4000`
// and `-O0`/`-O1` vs `-O2`/`-O3` (validated via real GCC `recog`).
bool MutateM15IsaAndOptProfileSweep(RtlControlFlowGraph* cfg, CompilationProfile* profile,
                                    std::mt19937_64* rng, GccContext* recog_ctx,
                                    FunctionHooks* recog_hooks) {
  static const auto* const k_candidates = new std::vector<CompilationProfile>{
      {.optimize_level = 1, .c_flags = {"-O1", "-mips1", "-mcpu=r3000"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-mcpu=r3000"}},
      {.optimize_level = 1, .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      {.optimize_level = 3, .c_flags = {"-O3", "-mips2", "-mcpu=r4000"}},
      {.optimize_level = 2, .c_flags = {"-O2"}},
      {.optimize_level = 0, .c_flags = {"-O0", "-mips1", "-mcpu=r3000"}},
      {.optimize_level = 0, .c_flags = {"-O0", "-mips2", "-mcpu=r4000"}},
  };

  std::vector<size_t> order;
  order.reserve(k_candidates->size());
  for (size_t i = 0; i < k_candidates->size(); ++i) {
    order.push_back(i);
  }
  // Prefer `-O1`/`-O2`/`-O3` sweeps first while still exercising `-O0` cleanly.
  std::shuffle(order.begin(), order.begin() + 6, *rng);
  std::shuffle(order.begin() + 6, order.end(), *rng);
  if (((*rng)() % 5) == 0) {
    std::swap(order[0], order[6]);
  }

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
    if (!cand_flags.flag_omit_frame_pointer && !had_fp) {
      // Post-prologue `.11.jump2` CFGs already have prologue/epilogue RTL
      // materialized; never force `frame_pointer_needed = true` onto a
      // frame-pointerless CFG whose prologue did not save `$fp`.
      continue;
    }
    RtlControlFlowGraph cand_cfg = *cfg;
    if (!IsCfgRecognizableUnderProfile(cand_cfg, cand_prof, recog_ctx, recog_hooks)) {
      continue;
    }
    const int prev_opt_level = profile->optimize_level;
    const bool prev_runs_sched1 = ParseEffectiveFlags(*profile).RunsSched1();
    *cfg = std::move(cand_cfg);
    *profile = std::move(cand_prof);
    CanonicalizeAndRefreshStage1(
        cfg, *profile, {},
        /*full_note_refresh=*/prev_opt_level <= 0 && profile->optimize_level > 0);
    if (profile->optimize_level > 0 && prev_opt_level > 0 &&
        prev_runs_sched1 != cand_flags.RunsSched1()) {
      CanonicalizeCfgLivenessNoteOrder(cfg, *profile, /*sched_note_order=*/cand_flags.RunsSched1(),
                                       /*reload_completed=*/true);
    }
    return true;
  }
  return false;
}

// `M1_6_PostReloadHardRegRename`: alpha-renames free caller/callee GPRs and
// even FPR pairs via `ApplyPostReloadHardRegAlphaRename`.
bool MutateM16PostReloadHardRegRename(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                      std::mt19937_64* rng) {
  if (!ApplyPostReloadHardRegAlphaRename(cfg, profile, rng)) {
    return false;
  }
  CanonicalizeAndRefreshStage1(cfg, profile);
  return true;
}

// `M1_1_DelaySlotCandidateInjection`: injects `1..3` delay-eligible insns
// (`dslot == no && length == 1`) before branches/calls/returns (backward fill,
// `reorg.c:2901-2955`) or at target/fallthrough start (eager/steal fill,
// `reorg.c:3258-3620`), refreshing liveness.
bool MutateM11DelaySlotCandidateInjection(RtlControlFlowGraph* cfg,
                                          const CompilationProfile& profile, std::mt19937_64* rng) {
  const absl::btree_set<int> used = CollectAllUsedHardRegsInCfg(*cfg, profile);
  const std::vector<int> free_gprs = PickFreeCallerSavedGprs(used, 2);
  if (free_gprs.empty()) {
    return false;
  }
  const int r0 = free_gprs[0];
  const int r1 = (free_gprs.size() >= 2) ? free_gprs[1] : r0;
  const int count = 1 + static_cast<int>((*rng)() % 3);

  // Collect backward-fill sites (before branches/calls/returns) and eager-steal
  // sites (at start of branch target/fallthrough blocks).
  std::vector<std::pair<size_t, size_t>> backward_sites;
  std::vector<std::pair<size_t, size_t>> eager_sites;
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const RtlBasicBlock& blk = cfg->rpo_blocks[b];
    if (blk.instructions.empty() || !blk.addr_vec_targets.empty()) {
      continue;
    }
    if (auto call_pos = FindSafeCallInsertionIndex(blk, b == 0); call_pos.has_value()) {
      backward_sites.emplace_back(b, *call_pos);
    }
    if (auto tail_pos = FindSafeTailInsertionIndex(blk, b == 0); tail_pos.has_value()) {
      backward_sites.emplace_back(b, *tail_pos);
    }
    const auto last = ParsePatternAndNotes(blk.instructions.back());
    if (last.ok() && IsCondJumpExpr(last->pattern) && blk.successors.size() == 2) {
      for (size_t succ : blk.successors) {
        if (succ > 0 && succ < cfg->rpo_blocks.size() &&
            cfg->rpo_blocks[succ].addr_vec_targets.empty()) {
          const size_t head = FindPostPrologueSafeStart(cfg->rpo_blocks[succ], false);
          if (head <= cfg->rpo_blocks[succ].instructions.size()) {
            eager_sites.emplace_back(succ, head);
          }
        }
      }
    }
  }

  const int mode = static_cast<int>((*rng)() % 3);  // 0: backward, 1: eager, 2: both
  bool injected = false;
  if ((mode == 0 || mode == 2 || eager_sites.empty()) && !backward_sites.empty()) {
    const auto [b, pos] = backward_sites[static_cast<size_t>((*rng)() % backward_sites.size())];
    const std::vector<RtlInsn> insns = BuildDelayEligibleInsns(r0, r1, count, profile, rng);
    if (!insns.empty()) {
      InsertInsnsAt(&cfg->rpo_blocks[b], pos, insns);
      injected = true;
    }
  }
  if ((mode == 1 || mode == 2) && !eager_sites.empty()) {
    const auto [b, pos] = eager_sites[static_cast<size_t>((*rng)() % eager_sites.size())];
    const std::vector<RtlInsn> insns = BuildDelayEligibleInsns(r0, r1, count, profile, rng);
    if (!insns.empty()) {
      InsertInsnsAt(&cfg->rpo_blocks[b], pos, insns);
      injected = true;
    }
  }
  if (injected) {
    CanonicalizeAndRefreshStage1(cfg, profile, {r0, r1});
  }
  return injected;
}

// `M1_2_BranchPolarityAndTrampoline`: inserts cond-branch-around-uncond-jump
// (`reorg.c:3788-3852`), jump-to-jump trampoline (`reorg.c:3884-3899`), or
// inverts a conditional branch's polarity and swaps its successors.
bool MutateM12BranchPolarityAndTrampoline(RtlControlFlowGraph* cfg,
                                          const CompilationProfile& profile, std::mt19937_64* rng) {
  const int sub_kind = static_cast<int>((*rng)() % 3);
  bool mutated = false;

  // Sub-kind 0: Jump-to-jump trampoline (`reorg.c:3884-3899`).
  if (sub_kind == 0) {
    const RtlBasicBlock& last_blk = cfg->rpo_blocks.back();
    const bool last_has_barrier =
        last_blk.has_trailing_barrier || (!last_blk.instructions.empty() && [&]() {
          auto p = ParsePatternAndNotes(last_blk.instructions.back());
          return p.ok() && IsUncondJumpOrReturnOrTableJumpTopExpr(p->pattern);
        }());
    if (last_has_barrier) {
      std::vector<size_t> jmp_blocks;
      for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
        const RtlBasicBlock& blk = cfg->rpo_blocks[b];
        if (blk.instructions.empty() || !blk.addr_vec_targets.empty()) {
          continue;
        }
        const auto p = ParsePatternAndNotes(blk.instructions.back());
        if (!p.ok()) continue;
        if ((IsSimpleUncondJumpExpr(p->pattern) && blk.successors.size() == 1) ||
            (IsCondJumpExpr(p->pattern) && blk.successors.size() == 2)) {
          jmp_blocks.push_back(b);
        }
      }
      if (!jmp_blocks.empty()) {
        const size_t src_b = jmp_blocks[static_cast<size_t>((*rng)() % jmp_blocks.size())];
        const size_t tgt_b = cfg->rpo_blocks[src_b].successors[0];
        if (tgt_b < cfg->rpo_blocks.size()) {
          const size_t tramp_idx = cfg->rpo_blocks.size();
          RtlBasicBlock tramp;
          tramp.has_label = true;
          tramp.AddInsn(MakeRtlInsn("(set (pc) (label_ref L_tramp_tgt))"));
          tramp.has_trailing_barrier = true;
          tramp.successors = {tgt_b};
          cfg->rpo_blocks.push_back(std::move(tramp));
          cfg->rpo_blocks[src_b].successors[0] = tramp_idx;
          mutated = true;
        }
      }
    }
  }

  // Sub-kind 1: Invert an existing integer conditional branch's polarity and
  // swap its taken/fallthrough arms via a fallthrough unconditional jump.
  if (!mutated && sub_kind == 1) {
    std::vector<size_t> cond_blocks;
    for (size_t b = 0; b + 1 < cfg->rpo_blocks.size(); ++b) {
      const RtlBasicBlock& blk = cfg->rpo_blocks[b];
      if (blk.instructions.empty() || !blk.addr_vec_targets.empty() || blk.successors.size() != 2 ||
          blk.successors[1] != b + 1) {
        continue;
      }
      const auto p = ParsePatternAndNotes(blk.instructions.back());
      if (!p.ok() || !IsCondJumpExpr(p->pattern)) {
        continue;
      }
      const RtlExpr& ite = p->pattern.SetSrc();
      if (ite.children.size() != 3 || ite.children[0].children.size() != 2 ||
          ite.children[0].children[0].mode == RtlMachineMode::kCc) {
        continue;
      }
      if (InvertIntComparisonOp(ite.children[0].op).has_value()) {
        cond_blocks.push_back(b);
      }
    }
    if (!cond_blocks.empty()) {
      const size_t b = cond_blocks[static_cast<size_t>((*rng)() % cond_blocks.size())];
      const auto p = ParsePatternAndNotes(cfg->rpo_blocks[b].instructions.back());
      if (p.ok()) {
        RtlPatternAndNotes inv_pn = *p;
        RtlExpr& ite = inv_pn.pattern.children[1];
        const std::optional<RtlOp> inv_op = InvertIntComparisonOp(ite.children[0].op);
        if (inv_op.has_value()) {
          ite.children[0].op = *inv_op;
          // Shift all target indices > `b` by +1 to make room for the
          // unconditional jump block at `b + 1` carrying the old taken target.
          const size_t old_taken = cfg->rpo_blocks[b].successors[0];
          const size_t new_old_taken = (old_taken > b) ? (old_taken + 1) : old_taken;
          const size_t new_old_ft = b + 2;
          for (RtlBasicBlock& blk : cfg->rpo_blocks) {
            for (size_t& s : blk.successors) {
              if (s > b) ++s;
            }
            for (size_t& t : blk.addr_vec_targets) {
              if (t > b) ++t;
            }
          }
          cfg->rpo_blocks[b].instructions.back() = FormatPn(inv_pn);
          cfg->rpo_blocks[b].SyncRtlInsnsFromInstructions();
          cfg->rpo_blocks[b].successors = {new_old_ft, b + 1};

          RtlBasicBlock ft_jmp;
          ft_jmp.has_label = false;
          ft_jmp.AddInsn(MakeRtlInsn("(set (pc) (label_ref L_inv_taken))"));
          ft_jmp.has_trailing_barrier = true;
          ft_jmp.successors = {new_old_taken};
          cfg->rpo_blocks.insert(cfg->rpo_blocks.begin() + static_cast<ptrdiff_t>(b + 1),
                                 std::move(ft_jmp));
          cfg->rpo_blocks[new_old_ft].has_label = true;
          mutated = true;
        }
      }
    }
  }

  // Sub-kind 2 (and guaranteed fallback): Synthesize a textbook conditional
  // branch around an unconditional jump (`reorg.c:3788-3852`) on a free GPR:
  //   `split_b`:    `r = sp & 16; if (r == 0) goto skip_blk;` -> `{+2, +1}`
  //   `split_b+1`:  `(set (pc) (label_ref join_blk))` + BARRIER -> `{+3}`
  //   `split_b+2`:  `L_skip: r = r + 7` (falls through to `join_blk`) -> `{+3}`
  //   `split_b+3`:  `L_join: <tail>`
  absl::btree_set<int> fresh_regs;
  if (!mutated) {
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
      const auto site = sites[static_cast<size_t>((*rng)() % sites.size())];
      const size_t split_b = site.first;
      const size_t split_pos = site.second;
      fresh_regs.insert(free_gprs[0]);
      const std::string r_atom = FormatRegAtom(RtlMachineMode::kSi, free_gprs[0]);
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

      constexpr size_t kIns = 3;
      auto shift = [split_b](size_t& idx) {
        if (idx > split_b) {
          idx += kIns;
        }
      };
      for (RtlBasicBlock& blk : cfg->rpo_blocks) {
        for (size_t& s : blk.successors) shift(s);
        for (size_t& t : blk.addr_vec_targets) shift(t);
      }
      for (size_t& s : join_blk.successors) shift(s);

      orig.AddInsn(
          MakeRtlInsn(absl::StrCat("(set ", r_atom, " (and:SI (reg:SI 29 sp) (const_int 16)))")));
      orig.AddInsn(MakeRtlInsn(absl::StrCat("(set (pc) (if_then_else (eq:SI ", r_atom,
                                            " (const_int 0)) (label_ref L_baj_skip) (pc)))")));
      orig.successors = {split_b + 2, split_b + 1};

      RtlBasicBlock tramp_blk;
      tramp_blk.has_label = false;
      tramp_blk.AddInsn(MakeRtlInsn("(set (pc) (label_ref L_baj_join))"));
      tramp_blk.has_trailing_barrier = true;
      tramp_blk.successors = {split_b + 3};

      RtlBasicBlock skip_blk;
      skip_blk.has_label = true;
      skip_blk.AddInsn(
          MakeRtlInsn(absl::StrCat("(set ", r_atom, " (plus:SI ", r_atom, " (const_int 7)))")));
      skip_blk.successors = {split_b + 3};

      std::vector<RtlBasicBlock> inserted;
      inserted.reserve(kIns);
      inserted.push_back(std::move(tramp_blk));
      inserted.push_back(std::move(skip_blk));
      inserted.push_back(std::move(join_blk));
      cfg->rpo_blocks.insert(cfg->rpo_blocks.begin() + static_cast<ptrdiff_t>(split_b + 1),
                             std::make_move_iterator(inserted.begin()),
                             std::make_move_iterator(inserted.end()));
      mutated = true;
    }
  }

  if (mutated) {
    CanonicalizeAndRefreshStage1(cfg, profile, fresh_regs);
  }
  return mutated;
}

// `M1_3_RedundantInsnAndReturnTail`: duplicates an idempotent register init
// across a branch and its target/fallthrough (`reorg.c:1953-2141`
// `redundant_insn`), or toggles zero-frame jump-to-epilogue vs explicit return
// (`reorg.c:4058-4173` `make_return_insns`).
bool MutateM13RedundantInsnAndReturnTail(RtlControlFlowGraph* cfg,
                                         const CompilationProfile& profile, std::mt19937_64* rng) {
  const absl::btree_set<int> used = CollectAllUsedHardRegsInCfg(*cfg, profile);
  const std::vector<int> free_gprs = PickFreeCallerSavedGprs(used, 1);
  bool mutated = false;
  const bool prefer_return_tail = ((*rng)() % 3 == 0);

  // Mode A: Toggle zero-frame interior jump-to-epilogue vs explicit
  // `return_internal` (exercising `make_return_insns`, `reorg.c:4058-4173`).
  if (prefer_return_tail && IsZeroFrameLeafCfg(*cfg) && profile.optimize_level > 0 &&
      cfg->rpo_blocks.size() >= 2) {
    const size_t last_b = cfg->rpo_blocks.size() - 1;
    const RtlBasicBlock& last_blk = cfg->rpo_blocks[last_b];
    const bool last_is_bare_exit = last_blk.successors.empty() && [&]() {
      for (const std::string& raw : last_blk.instructions) {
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
            last_blk.instructions.empty()) {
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

  // Mode B: Duplicate an idempotent `(set r (const_int K))` before a
  // conditional branch AND at the start of its target/fallthrough arms so
  // `reorg.c:1953-2141` (`redundant_insn`) fires when filling the delay slot.
  if (!mutated && !free_gprs.empty()) {
    const std::string r_atom = FormatRegAtom(RtlMachineMode::kSi, free_gprs[0]);
    const int k_val = 11 + static_cast<int>((*rng)() % 47);
    const std::string init_pat = absl::StrCat("(set ", r_atom, " (const_int ", k_val, "))");
    const std::string use_pat =
        absl::StrCat("(set ", r_atom, " (plus:SI ", r_atom, " (const_int 3)))");

    std::vector<size_t> cond_blocks;
    for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
      const RtlBasicBlock& blk = cfg->rpo_blocks[b];
      if (blk.instructions.empty() || !blk.addr_vec_targets.empty() || blk.successors.size() != 2) {
        continue;
      }
      const auto last = ParsePatternAndNotes(blk.instructions.back());
      if (!last.ok() || !IsCondJumpExpr(last->pattern)) {
        continue;
      }
      const size_t tgt = blk.successors[0];
      const size_t ft = blk.successors[1];
      if (tgt != b && ft != b && tgt != 0 && ft != 0 && tgt < cfg->rpo_blocks.size() &&
          ft < cfg->rpo_blocks.size() && cfg->rpo_blocks[tgt].addr_vec_targets.empty() &&
          cfg->rpo_blocks[ft].addr_vec_targets.empty()) {
        cond_blocks.push_back(b);
      }
    }

    if (!cond_blocks.empty()) {
      const size_t b = cond_blocks[static_cast<size_t>((*rng)() % cond_blocks.size())];
      const auto pos = FindSafeTailInsertionIndex(cfg->rpo_blocks[b], b == 0);
      if (pos.has_value()) {
        const size_t tgt = cfg->rpo_blocks[b].successors[0];
        const size_t ft = cfg->rpo_blocks[b].successors[1];
        const std::vector<RtlInsn> pre_insns = {MakeRtlInsn(init_pat)};
        const std::vector<RtlInsn> arm_insns = {MakeRtlInsn(init_pat), MakeRtlInsn(use_pat)};
        InsertInsnsAt(&cfg->rpo_blocks[b], *pos, pre_insns);
        const size_t tgt_pos = FindPostPrologueSafeStart(cfg->rpo_blocks[tgt], false);
        InsertInsnsAt(&cfg->rpo_blocks[tgt], tgt_pos, arm_insns);
        if (ft != tgt) {
          const size_t ft_pos = FindPostPrologueSafeStart(cfg->rpo_blocks[ft], false);
          InsertInsnsAt(&cfg->rpo_blocks[ft], ft_pos, arm_insns);
        }
        mutated = true;
      }
    }
  }

  // Fallback for single-block CFGs: insert a guarded branch carrying a
  // redundant idempotent init before the branch and on both successors.
  if (!mutated && !free_gprs.empty()) {
    const size_t last_b = cfg->rpo_blocks.size() - 1;
    RtlBasicBlock& orig = cfg->rpo_blocks[last_b];
    if (auto pos = FindSafeTailInsertionIndex(orig, last_b == 0);
        pos.has_value() && *pos < orig.instructions.size() && orig.addr_vec_targets.empty()) {
      if (orig.rtl_insns.size() != orig.instructions.size()) {
        orig.SyncRtlInsnsFromInstructions();
      }
      const std::string r_atom = FormatRegAtom(RtlMachineMode::kSi, free_gprs[0]);
      const int k_val = 23 + static_cast<int>((*rng)() % 31);
      RtlBasicBlock exit_blk;
      exit_blk.has_label = true;
      exit_blk.AddInsn(MakeRtlInsn(absl::StrCat("(set ", r_atom, " (const_int ", k_val, "))")));
      exit_blk.instructions.insert(exit_blk.instructions.end(),
                                   orig.instructions.begin() + static_cast<ptrdiff_t>(*pos),
                                   orig.instructions.end());
      exit_blk.rtl_insns.insert(exit_blk.rtl_insns.end(),
                                orig.rtl_insns.begin() + static_cast<ptrdiff_t>(*pos),
                                orig.rtl_insns.end());
      exit_blk.successors = orig.successors;
      exit_blk.has_trailing_barrier = orig.has_trailing_barrier;

      orig.instructions.resize(*pos);
      orig.rtl_insns.resize(*pos);
      orig.has_trailing_barrier = false;
      orig.AddInsn(
          MakeRtlInsn(absl::StrCat("(set ", r_atom, " (and:SI (reg:SI 29 sp) (const_int 16)))")));
      orig.AddInsn(MakeRtlInsn(absl::StrCat("(set (pc) (if_then_else (eq:SI ", r_atom,
                                            " (const_int 0)) (label_ref L_red_exit) (pc)))")));
      orig.successors = {last_b + 2, last_b + 1};

      RtlBasicBlock ft_blk;
      ft_blk.has_label = false;
      ft_blk.AddInsn(MakeRtlInsn(absl::StrCat("(set ", r_atom, " (const_int ", k_val, "))")));
      ft_blk.AddInsn(
          MakeRtlInsn(absl::StrCat("(set ", r_atom, " (plus:SI ", r_atom, " (const_int 5)))")));
      ft_blk.successors = {last_b + 2};

      cfg->rpo_blocks.push_back(std::move(ft_blk));
      cfg->rpo_blocks.push_back(std::move(exit_blk));
      mutated = true;
    }
  }

  if (mutated) {
    absl::btree_set<int> fresh_regs;
    if (!free_gprs.empty()) {
      fresh_regs.insert(free_gprs[0]);
    }
    CanonicalizeAndRefreshStage1(cfg, profile, fresh_regs);
  }
  return mutated;
}

// `M1_4_HazardAndMayTrapInjection`: injects a register-dependency hazard before
// a conditional branch (blocking backward `fill_simple_delay_slots`) or a
// trapping `MEM` load at a branch target (`reorg.c:3376-3377` `may_trap_p`,
// forcing `-mips2` annulled `jump_insn/u` + `insn/s`).
bool MutateM14HazardAndMayTrapInjection(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                        std::mt19937_64* rng) {
  const absl::btree_set<int> used = CollectAllUsedHardRegsInCfg(*cfg, profile);
  const std::vector<int> free_gprs = PickFreeCallerSavedGprs(used, 2);
  if (free_gprs.empty()) {
    return false;
  }
  const int r0 = free_gprs[0];
  const int r1 = (free_gprs.size() >= 2) ? free_gprs[1] : r0;
  const std::string r0_atom = FormatRegAtom(RtlMachineMode::kSi, r0);
  const std::string r1_atom = FormatRegAtom(RtlMachineMode::kSi, r1);
  const bool inject_may_trap = ((*rng)() % 2 == 0);
  bool mutated = false;

  // Mode A: Trapping `MEM` load at a conditional branch's target (`(mem:SI r0)`
  // where `r0 != $sp/$fp` so `rtx_addr_can_trap_p` is true, forcing `-mips2`
  // annulled branch-likely or preventing non-annulled speculative steal).
  if (inject_may_trap) {
    std::vector<size_t> cond_blocks;
    for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
      const RtlBasicBlock& blk = cfg->rpo_blocks[b];
      if (blk.instructions.empty() || !blk.addr_vec_targets.empty() || blk.successors.size() != 2) {
        continue;
      }
      const auto last = ParsePatternAndNotes(blk.instructions.back());
      if (!last.ok() || !IsCondJumpExpr(last->pattern)) {
        continue;
      }
      const size_t tgt = blk.successors[0];
      if (tgt != b && tgt != 0 && tgt < cfg->rpo_blocks.size() &&
          cfg->rpo_blocks[tgt].addr_vec_targets.empty()) {
        cond_blocks.push_back(b);
      }
    }
    if (!cond_blocks.empty()) {
      const size_t b = cond_blocks[static_cast<size_t>((*rng)() % cond_blocks.size())];
      const auto pos = FindSafeTailInsertionIndex(cfg->rpo_blocks[b], b == 0);
      if (pos.has_value()) {
        const size_t tgt = cfg->rpo_blocks[b].successors[0];
        // Initialize base pointer `r0 = $sp` before branch (`r0` is not `$sp`
        // itself, so `rtlanal.c:121-156` `rtx_addr_can_trap_p` returns true on
        // `(mem:SI (reg:SI r0))` while keeping register liveness defined!).
        const std::vector<RtlInsn> ptr_init = {
            MakeRtlInsn(absl::StrCat("(set ", r0_atom, " (reg:SI 29 sp))")),
        };
        const std::vector<RtlInsn> trap_load = {
            MakeRtlInsn(absl::StrCat("(set ", r1_atom, " (mem:SI ", r0_atom, "))")),
            MakeRtlInsn(absl::StrCat("(set ", r1_atom, " (plus:SI ", r1_atom, " (const_int 1)))")),
        };
        InsertInsnsAt(&cfg->rpo_blocks[b], *pos, ptr_init);
        const size_t tgt_pos = FindPostPrologueSafeStart(cfg->rpo_blocks[tgt], false);
        InsertInsnsAt(&cfg->rpo_blocks[tgt], tgt_pos, trap_load);
        mutated = true;
      }
    }
  }

  // Mode B (and fallback for single-block CFGs): Synthesize a guarded branch
  // with a register-dependency hazard right before the branch AND a trapping
  // `MEM` load on the taken arm (`r0 = $sp; r1 = (r0 & 16); if (r1 != 0) goto L_trap;`).
  if (!mutated) {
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
    if (!sites.empty()) {
      const auto site = sites[static_cast<size_t>((*rng)() % sites.size())];
      const size_t split_b = site.first;
      const size_t split_pos = site.second;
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

      constexpr size_t kIns = 3;
      auto shift = [split_b](size_t& idx) {
        if (idx > split_b) {
          idx += kIns;
        }
      };
      for (RtlBasicBlock& blk : cfg->rpo_blocks) {
        for (size_t& s : blk.successors) shift(s);
        for (size_t& t : blk.addr_vec_targets) shift(t);
      }
      for (size_t& s : join_blk.successors) shift(s);

      // Load-use + condition-register hazard directly before the branch prevents
      // backward simple fill, forcing `fill_eager_delay_slots` to look at the
      // trapping `MEM` load at `taken_blk` (`L_trap`).
      orig.AddInsn(MakeRtlInsn(absl::StrCat("(set ", r0_atom, " (reg:SI 29 sp))")));
      orig.AddInsn(MakeRtlInsn(absl::StrCat("(set ", r1_atom, " (mem:SI ", r0_atom, "))")));
      orig.AddInsn(MakeRtlInsn(absl::StrCat("(set (pc) (if_then_else (ne:SI ", r1_atom,
                                            " (const_int 0)) (label_ref L_trap_arm) (pc)))")));
      orig.successors = {split_b + 2, split_b + 1};

      RtlBasicBlock ft_blk;
      ft_blk.has_label = false;
      ft_blk.AddInsn(MakeRtlInsn(absl::StrCat("(set ", r1_atom, " (const_int 9))")));
      ft_blk.AddInsn(MakeRtlInsn("(set (pc) (label_ref L_trap_join))"));
      ft_blk.has_trailing_barrier = true;
      ft_blk.successors = {split_b + 3};

      RtlBasicBlock taken_blk;
      taken_blk.has_label = true;
      taken_blk.AddInsn(MakeRtlInsn(absl::StrCat("(set ", r1_atom, " (mem:SI ", r0_atom, "))")));
      taken_blk.AddInsn(
          MakeRtlInsn(absl::StrCat("(set ", r1_atom, " (plus:SI ", r1_atom, " (const_int 7)))")));
      taken_blk.successors = {split_b + 3};

      std::vector<RtlBasicBlock> inserted;
      inserted.reserve(kIns);
      inserted.push_back(std::move(ft_blk));
      inserted.push_back(std::move(taken_blk));
      inserted.push_back(std::move(join_blk));
      cfg->rpo_blocks.insert(cfg->rpo_blocks.begin() + static_cast<ptrdiff_t>(split_b + 1),
                             std::make_move_iterator(inserted.begin()),
                             std::make_move_iterator(inserted.end()));
      mutated = true;
    }
  }

  if (mutated) {
    CanonicalizeAndRefreshStage1(cfg, profile, {r0, r1});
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
  std::mt19937_64 rng(kStage1Salt ^ (static_cast<uint64_t>(plan.seed) * 0x9E3779B97F4A7C15ULL));

  for (MutationFamily fam : plan.families) {
    bool applied = false;
    switch (fam) {
      case MutationFamily::kM15IsaAndOptProfileSweep:
        applied = MutateM15IsaAndOptProfileSweep(&out.mutated_cfg, &out.mutated_profile, &rng,
                                                 recog_ctx, recog_hooks);
        break;
      case MutationFamily::kM16PostReloadHardRegRename:
        applied = MutateM16PostReloadHardRegRename(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM12BranchPolarityAndTrampoline:
        applied = MutateM12BranchPolarityAndTrampoline(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM11DelaySlotCandidateInjection:
        applied = MutateM11DelaySlotCandidateInjection(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM13RedundantInsnAndReturnTail:
        applied = MutateM13RedundantInsnAndReturnTail(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM14HazardAndMayTrapInjection:
        applied = MutateM14HazardAndMayTrapInjection(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
    }
    if (applied) {
      out.applied_families.push_back(fam);
    }
  }
  return out;
}

// =============================================================================
// 5. Oracles F4-A (Delay-Eligibility Parity + 4 Subfunctions + Structural) &
//    F4-B (2-Pass `VerifyDbrStageRightInverse` + Every-4th-Seed Suffix Chain)
// =============================================================================

struct OracleFailure {
  bool failed = false;
  std::string oracle_name;
  std::string detail;
};

constexpr std::string_view kOracleDelayEligibility = "F4A_ReorgModelDelayEligibilityParity";
constexpr std::string_view kOracleStructural = "F4A_Stage1StructuralInvariants";
constexpr std::string_view kOracleSubfunctions = "F4A_Stage1SubfunctionRightInverses";
constexpr std::string_view kOracleStageRightInverse = "F4B_Pass01TwoPassDbrRightInverse";
constexpr std::string_view kOracleSuffixRightInverse = "F4B_Stage0To1SuffixRightInverse";

std::string ValidateCanonicalStage1Cfg(const RtlControlFlowGraph& cfg, bool dbr_ran) {
  if (cfg.rpo_blocks.empty()) {
    return "lifted CFG has zero basic blocks";
  }
  if (cfg.pass != RtlPassKind::kJump2) {
    return absl::StrCat("lifted.pass != kJump2 (got ", static_cast<int>(cfg.pass), ")");
  }
  const size_t n = cfg.rpo_blocks.size();
  const std::vector<std::vector<size_t>> expected_preds = BuildPredecessors(cfg);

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
      if (dbr_ran && parsed->pattern.op == RtlOp::kSequence) {
        return absl::StrFormat("block %zu still contains unpacked SEQUENCE after Stage 1: %s", b,
                               raw);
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

// Oracle F4-A.1: Direct differential parity between
// `reorg_model::IsEligibleForMipsDelaySlot` and real GCC 2.7.2's
// `insn-attrtab.c:eligible_for_delay` / `eligible_for_annul_false` on EVERY
// active `INSN` in `y_prime` plus every `SEQUENCE` slot emitted in `x_dbr`.
std::string CheckDelayEligibilityParity(const RtlControlFlowGraph& y_prime,
                                        const RtlControlFlowGraph& x_dbr,
                                        const CompilationProfile& profile, GccContext* ctx,
                                        FunctionHooks* hooks) {
  // 1. Check every `SEQUENCE` actually emitted by GCC `dbr_schedule` in `x_dbr`.
  for (size_t b = 0; b < x_dbr.rpo_blocks.size(); ++b) {
    for (const std::string& raw : x_dbr.rpo_blocks[b].instructions) {
      const auto parsed = ParsePatternAndNotes(raw);
      if (!parsed.ok() || parsed->pattern.op != RtlOp::kSequence ||
          parsed->pattern.children.size() < 2) {
        continue;
      }
      const RtlExpr& head_wrap = parsed->pattern.children[0];
      const RtlExpr& slot_wrap = parsed->pattern.children[1];
      if (head_wrap.children.empty() || slot_wrap.children.empty()) {
        continue;
      }
      const RtlExpr& head_pat = head_wrap.children[0];
      const RtlExpr& slot_pat = slot_wrap.children[0];
      MipsDelaySlotKind kind = MipsDelaySlotKind::kJump;
      if (head_wrap.op == RtlOp::kCallInsn || ContainsCallInExpr(head_pat)) {
        kind = MipsDelaySlotKind::kCall;
      } else if (IsCondJumpExpr(head_pat)) {
        kind = MipsDelaySlotKind::kBranch;
      }
      const bool annul_false = head_wrap.flags.unchanging && slot_wrap.flags.in_struct;
      const MipsDelaySlotAnnulMode annul_mode =
          annul_false ? MipsDelaySlotAnnulMode::kAnnulFalse : MipsDelaySlotAnnulMode::kNormal;
      const MipsDelaySlotOptions opts = MakeMipsDelaySlotOptions(profile, kind, annul_mode);
      if (!IsEligibleForMipsDelaySlot(slot_pat, opts)) {
        return absl::StrFormat(
            "reorg_model rejected real GCC filled delay slot in block %zu (kind=%d, annul=%d): %s",
            b, static_cast<int>(kind), static_cast<int>(annul_mode), raw);
      }
    }
  }

  // 2. Direct per-insn parity against GCC `insn-attrtab.c:eligible_for_delay`
  //    and `eligible_for_annul_false` (`config/mips/mips.md:125-138`) on every
  //    materialized plain `INSN` in `y_prime`.
  ctx->BeginFunction("fuzz_stage1_elig_parity");
  hooks->ApplyCompilationProfile(profile);
  reload_completed = 1;
  Rtx head = ctx->MaterializeFromCfg(y_prime);
  rtx_equal_function_value_matters = 0;

  Rtx sample_branch = nullptr;
  Rtx sample_jump = nullptr;
  Rtx sample_call = nullptr;
  std::vector<Rtx> plain_insns;
  for (Rtx insn = head; insn != nullptr; insn = insn->fld[2].rtx) {
    Rtx pat = insn->fld[3].rtx;
    if (pat == nullptr) {
      continue;
    }
    if (insn->code == kJumpInsn) {
      if (pat->code == kAddrVec || pat->code == kAddrDiffVec) {
        continue;
      }
      if (GccNumDelaySlots(insn) > 0) {
        if (pat->code == kSet && pat->fld[1].rtx != nullptr &&
            pat->fld[1].rtx->code == kIfThenElse) {
          if (sample_branch == nullptr) sample_branch = insn;
        } else {
          if (sample_jump == nullptr) sample_jump = insn;
        }
      }
    } else if (insn->code == kCallInsn) {
      if (GccNumDelaySlots(insn) > 0 && sample_call == nullptr) {
        sample_call = insn;
      }
    } else if (insn->code == kInsn) {
      if (pat->code != kUse && pat->code != kClobber && pat->code != kSequence &&
          pat->code != kAddrVec && pat->code != kAddrDiffVec) {
        plain_insns.push_back(insn);
      }
    }
  }

  for (Rtx cand : plain_insns) {
    const std::string pat_str = ctx->FormatRtx(cand->fld[3].rtx);
    const auto parsed = ParsePatternAndNotes(pat_str);
    if (!parsed.ok()) {
      continue;
    }
    auto check_pair = [&](Rtx bearer, MipsDelaySlotKind kind, MipsDelaySlotAnnulMode annul_mode,
                          int gcc_val) -> std::string {
      if (bearer == nullptr) {
        return "";
      }
      const bool gcc_elig = (gcc_val != 0);
      const bool model_elig = IsEligibleForMipsDelaySlot(
          parsed->pattern, MakeMipsDelaySlotOptions(profile, kind, annul_mode));
      if (model_elig != gcc_elig) {
        return absl::StrFormat(
            "IsEligibleForMipsDelaySlot mismatch vs GCC insn-attrtab.c (kind=%d, annul=%d, "
            "model=%d, gcc=%d) on pat: %s",
            static_cast<int>(kind), static_cast<int>(annul_mode), model_elig ? 1 : 0,
            gcc_elig ? 1 : 0, pat_str);
      }
      return "";
    };
    if (sample_branch != nullptr) {
      if (std::string err =
              check_pair(sample_branch, MipsDelaySlotKind::kBranch, MipsDelaySlotAnnulMode::kNormal,
                         GccEligibleForDelay(sample_branch, 0, cand, 0));
          !err.empty()) {
        return err;
      }
      if (std::string err = check_pair(sample_branch, MipsDelaySlotKind::kBranch,
                                       MipsDelaySlotAnnulMode::kAnnulFalse,
                                       GccEligibleForAnnulFalse(sample_branch, 0, cand, 0));
          !err.empty()) {
        return err;
      }
    }
    if (sample_jump != nullptr) {
      if (std::string err =
              check_pair(sample_jump, MipsDelaySlotKind::kJump, MipsDelaySlotAnnulMode::kNormal,
                         GccEligibleForDelay(sample_jump, 0, cand, 0));
          !err.empty()) {
        return err;
      }
    }
    if (sample_call != nullptr) {
      if (std::string err =
              check_pair(sample_call, MipsDelaySlotKind::kCall, MipsDelaySlotAnnulMode::kNormal,
                         GccEligibleForDelay(sample_call, 0, cand, 0));
          !err.empty()) {
        return err;
      }
    }
  }
  return "";
}

bool CfgHasFilledCallDelaySlot(const RtlControlFlowGraph& cfg) {
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& raw : blk.instructions) {
      const auto parsed = ParsePatternAndNotes(raw);
      if (parsed.ok() && parsed->pattern.op == RtlOp::kSequence &&
          !parsed->pattern.children.empty() &&
          (parsed->pattern.children[0].op == RtlOp::kCallInsn ||
           ContainsCallInExpr(parsed->pattern.children[0]))) {
        return true;
      }
    }
  }
  return false;
}

OracleFailure EvaluateStage1Oracles(const RtlControlFlowGraph& y_prime,
                                    const CompilationProfile& profile, bool run_suffix_oracle,
                                    GccContext* ctx, FunctionHooks* hooks,
                                    FuzzStage1InverseProvider* provider,
                                    std::string_view only_oracle = "") {
  const bool want_elig = only_oracle.empty() || only_oracle == kOracleDelayEligibility;
  const bool want_struct = only_oracle.empty() || only_oracle == kOracleStructural;
  const bool want_subfns = only_oracle.empty() || only_oracle == kOracleSubfunctions;
  const bool want_stage = only_oracle.empty() || only_oracle == kOracleStageRightInverse;
  const bool want_suffix =
      run_suffix_oracle && (only_oracle.empty() || only_oracle == kOracleSuffixRightInverse);

  const bool dbr_enabled = RunsDbrSchedule(profile);
  provider->SetActiveProfile(profile);

  // Step 1: Produce guaranteed in-image 4-subfunction boundary snapshots
  // (`kFillSimpleDelaySlots -> kFillEagerDelaySlots -> kRelaxDelaySlots ->
  // kMakeReturnInsns`) from `y_prime` via real GCC hooks.
  std::vector<SubfunctionBoundarySnapshot> sub_snaps;
  RtlControlFlowGraph one_pass_dbr = y_prime;
  one_pass_dbr.pass = RtlPassKind::kDbr;
  if (want_subfns || want_suffix) {
    static constexpr SubfunctionId kStage1Subs[4] = {
        SubfunctionId::kFillSimpleDelaySlots,
        SubfunctionId::kFillEagerDelaySlots,
        SubfunctionId::kRelaxDelaySlots,
        SubfunctionId::kMakeReturnInsns,
    };
    RtlControlFlowGraph cur = y_prime;
    for (SubfunctionId sub_id : kStage1Subs) {
      ctx->BeginFunction("fuzz_stage1_sub_fwd");
      hooks->ApplyCompilationProfile(profile);
      rtx_equal_function_value_matters = 0;
      SubfunctionBoundarySnapshot snap = hooks->ExecuteSubfunctionBoundary(
          sub_id, cur, {}, profile.optimize_level, profile.c_flags, profile.gp_symbol_sizes);
      cur = snap.post_state;
      sub_snaps.push_back(std::move(snap));
    }
    one_pass_dbr = cur;
    ResetUnfilledSlotsObstack(ctx, hooks);
  }

  // Step 2: Produce genuine real 2-pass `MAX_REORG_PASSES = 2` (`reorg.c:1090,
  // 4326-4355`) output `x_dbr = f_1(y') \in Im(f_1)` via `RunDbrSchedule`.
  RtlControlFlowGraph x_dbr = y_prime;
  if (dbr_enabled) {
    ResetUnfilledSlotsObstack(ctx, hooks);
    ctx->BeginFunction("fuzz_stage1_2pass_fwd");
    hooks->ApplyCompilationProfile(profile);
    ctx->MaterializeFromCfg(y_prime);
    rtx_equal_function_value_matters = 0;
    hooks->RunDbrSchedule();
    x_dbr = ctx->DematerializeToCfg(nullptr, RtlPassKind::kDbr);
    ResetUnfilledSlotsObstack(ctx, hooks);
  } else {
    x_dbr.pass = RtlPassKind::kDbr;
  }
  if (x_dbr.rpo_blocks.empty()) {
    return {.failed = true,
            .oracle_name = std::string(kOracleStageRightInverse),
            .detail = "Real GCC Stage 1 forward pass produced empty x_dbr"};
  }

  const RtlControlFlowGraph lifted_jump2 = InvertPass01DbrSchedule(x_dbr, profile);

  // Oracle F4-A.1: `reorg_model` delay-eligibility parity vs GCC `insn-attrtab.c`.
  if (want_elig) {
    const std::string elig_err = CheckDelayEligibilityParity(y_prime, x_dbr, profile, ctx, hooks);
    if (!elig_err.empty()) {
      return {.failed = true,
              .oracle_name = std::string(kOracleDelayEligibility),
              .detail = absl::StrCat(elig_err, "\ny_prime:\n", y_prime.FormatSummary())};
    }
  }

  // Oracle F4-A.2: Structural invariants on `lifted_jump2`.
  if (want_struct) {
    const std::string struct_err = ValidateCanonicalStage1Cfg(lifted_jump2, dbr_enabled);
    if (!struct_err.empty()) {
      return {.failed = true,
              .oracle_name = std::string(kOracleStructural),
              .detail = absl::StrCat("Canonical Stage 1 CFG violation: ", struct_err,
                                     "\nlifted_jump2:\n", lifted_jump2.FormatSummary())};
    }
  }

  // Oracle F4-A.3: All 4 Stage 1 subfunction right-inverses at their exact
  // subfunction boundaries (`VerifySubfunctionBoundaryRightInverse`, plus direct
  // `Verify*RightInverse` checks when `dbr_enabled`).
  if (want_subfns) {
    const RightInverseVerifier verifier(ctx, hooks, provider);
    for (const SubfunctionBoundarySnapshot& snap : sub_snaps) {
      ctx->BeginFunction("fuzz_stage1_sub_verify");
      hooks->ApplyCompilationProfile(profile);
      rtx_equal_function_value_matters = 0;
      const RightInverseResult sub_res = verifier.VerifySubfunctionBoundaryRightInverse(snap);
      if (!sub_res.matches) {
        return {.failed = true,
                .oracle_name = std::string(kOracleSubfunctions),
                .detail =
                    absl::StrCat(gcc_harness::SubfunctionIdName(snap.subfunction_id),
                                 " boundary mismatch: ", sub_res.diff_detail, "\npre_state:\n",
                                 snap.pre_state.FormatSummary(), "\nexpected:\n",
                                 sub_res.expected_summary, "\nactual:\n", sub_res.actual_summary)};
      }
      if (dbr_enabled) {
        ctx->BeginFunction("fuzz_stage1_sub_direct_verify");
        hooks->ApplyCompilationProfile(profile);
        rtx_equal_function_value_matters = 0;
        RightInverseResult direct_res;
        bool ran_direct = true;
        switch (snap.subfunction_id) {
          case SubfunctionId::kFillSimpleDelaySlots:
            // `VerifyFillSimpleDelaySlotsRightInverse` replays only
            // `non_jumps_p = 0` (jumps), so invoke it directly when no call
            // delay slot was filled by `non_jumps_p = 1`.
            if (!CfgHasFilledCallDelaySlot(snap.post_state)) {
              direct_res = verifier.VerifyFillSimpleDelaySlotsRightInverse(snap.post_state);
            } else {
              ran_direct = false;
            }
            break;
          case SubfunctionId::kFillEagerDelaySlots:
            direct_res = verifier.VerifyFillEagerDelaySlotsRightInverse(snap.post_state);
            break;
          case SubfunctionId::kRelaxDelaySlots:
            direct_res = verifier.VerifyRelaxDelaySlotsRightInverse(snap.post_state);
            break;
          case SubfunctionId::kMakeReturnInsns:
            direct_res = verifier.VerifyMakeReturnInsnsRightInverse(snap.post_state);
            break;
          default:
            ran_direct = false;
            break;
        }
        if (ran_direct && !direct_res.matches) {
          return {.failed = true,
                  .oracle_name = std::string(kOracleSubfunctions),
                  .detail = absl::StrCat(gcc_harness::SubfunctionIdName(snap.subfunction_id),
                                         " direct verifier mismatch: ", direct_res.diff_detail,
                                         "\npre_state:\n", snap.pre_state.FormatSummary(),
                                         "\nexpected:\n", direct_res.expected_summary,
                                         "\nactual:\n", direct_res.actual_summary)};
        }
      }
    }
    ResetUnfilledSlotsObstack(ctx, hooks);
  }

  // Oracle F4-B.1: Real 2-pass `VerifyDbrStageRightInverse(x_dbr, lifted_jump2)`.
  if (want_stage) {
    if (dbr_enabled) {
      ResetUnfilledSlotsObstack(ctx, hooks);
      ctx->BeginFunction("fuzz_stage1_verify_2pass");
      hooks->ApplyCompilationProfile(profile);
      rtx_equal_function_value_matters = 0;
      const RightInverseVerifier verifier(ctx, hooks, provider);
      const RightInverseResult res = verifier.VerifyDbrStageRightInverse(x_dbr, lifted_jump2);
      ResetUnfilledSlotsObstack(ctx, hooks);
      if (!res.matches) {
        return {.failed = true,
                .oracle_name = std::string(kOracleStageRightInverse),
                .detail = absl::StrCat(res.diff_detail, "\ny_prime:\n", y_prime.FormatSummary(),
                                       "\nlifted_jump2:\n", lifted_jump2.FormatSummary(),
                                       "\nexpected x_dbr:\n", res.expected_summary,
                                       "\nactual replay:\n", res.actual_summary)};
      }
    } else {
      const RtlCfgPassComparison cmp = lifted_jump2.CompareAgainst(y_prime);
      if (!cmp.MatchesExactly()) {
        return {.failed = true,
                .oracle_name = std::string(kOracleStageRightInverse),
                .detail = absl::StrCat("-O0 dbr passthrough mismatch: ", cmp.mismatch_detail,
                                       "\ny_prime:\n", y_prime.FormatSummary(), "\nlifted_jump2:\n",
                                       lifted_jump2.FormatSummary())};
      }
    }
  }

  // Oracle F4-B.2 (every 4th seed): Assemble into `stage0_x'` via real `RunFinal`
  // + `RunGasMdAssembleWithMetadata` and verify `VerifySuffixRightInverse(kJump2, stage0_x')`.
  if (want_suffix) {
    const bool same_as_one_pass =
        !dbr_enabled || x_dbr.CompareAgainst(one_pass_dbr).MatchesExactly();
    const RtlControlFlowGraph& suffix_src = same_as_one_pass ? x_dbr : one_pass_dbr;
    ctx->BeginFunction("fuzz_stage1_suffix_emit");
    hooks->ApplyCompilationProfile(profile);
    ctx->MaterializeFromCfg(suffix_src);
    rtx_equal_function_value_matters = 0;
    const std::string emitted_asm = hooks->RunFinal();
    Stage0FunctionInput stage0_x = hooks->RunGasMdAssembleWithMetadata(emitted_asm);
    stage0_x.profile = profile;
    if (stage0_x.machine_words.empty()) {
      return {.failed = true,
              .oracle_name = std::string(kOracleSuffixRightInverse),
              .detail =
                  absl::StrCat("RunFinal + GAS produced empty machine_words\nasm:\n", emitted_asm)};
    }
    ResetUnfilledSlotsObstack(ctx, hooks);
    const RightInverseVerifier verifier(ctx, hooks, provider);
    const RightInverseResult suf_res =
        verifier.VerifySuffixRightInverse(RtlPassKind::kJump2, stage0_x);
    ResetUnfilledSlotsObstack(ctx, hooks);
    if (!suf_res.matches) {
      return {
          .failed = true,
          .oracle_name = std::string(kOracleSuffixRightInverse),
          .detail = absl::StrCat(suf_res.diff_detail, "\nasm:\n", emitted_asm, "\nexpected:\n",
                                 suf_res.expected_summary, "\nactual:\n", suf_res.actual_summary)};
    }

    // If real GCC pass 2 genuinely diverged from pass 1 on this seed, also verify
    // full 2-pass Stage 0 -> Stage 1 -> `RunDbrSchedule` -> `RunFinal` -> GAS.
    if (!same_as_one_pass) {
      ctx->BeginFunction("fuzz_stage1_2pass_suffix_emit");
      hooks->ApplyCompilationProfile(profile);
      ctx->MaterializeFromCfg(x_dbr);
      rtx_equal_function_value_matters = 0;
      const std::string asm_2p = hooks->RunFinal();
      Stage0FunctionInput stage0_2p = hooks->RunGasMdAssembleWithMetadata(asm_2p);
      stage0_2p.profile = profile;

      const RtlControlFlowGraph s0_dbr = InvertFinalAndGasFunction(stage0_2p);
      const RtlControlFlowGraph s1_jump2 = InvertPass01DbrSchedule(s0_dbr, profile);
      ResetUnfilledSlotsObstack(ctx, hooks);
      ctx->BeginFunction("fuzz_stage1_2pass_suffix_replay");
      hooks->ApplyCompilationProfile(profile);
      ctx->MaterializeFromCfg(s1_jump2);
      rtx_equal_function_value_matters = 0;
      hooks->RunDbrSchedule();
      const std::string replay_asm = hooks->RunFinal();
      const Stage0FunctionInput replay_s0 = hooks->RunGasMdAssembleWithMetadata(replay_asm);
      ResetUnfilledSlotsObstack(ctx, hooks);
      if (replay_s0.machine_words != stage0_2p.machine_words) {
        return {.failed = true,
                .oracle_name = std::string(kOracleSuffixRightInverse),
                .detail = absl::StrCat("2-pass Stage 0..1 suffix machine_words mismatch\norig:\n",
                                       asm_2p, "\nreplay:\n", replay_asm)};
      }
    }
  }

  return {};
}

// =============================================================================
// 6. Test Fixtures & Entrypoints (`seed = 0..799` + 2 Mandatory Meta-Tests)
// =============================================================================

class Pass01DbrScheduleFuzzTest : public ::testing::TestWithParam<int> {
 protected:
  static void SetUpTestSuite() {
    trace_ctx = new GccContext();
    trace_hooks = new FunctionHooks(trace_ctx);
    verify_ctx = new GccContext();
    verify_hooks = new FunctionHooks(verify_ctx);
    provider = new FuzzStage1InverseProvider();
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
  static FuzzStage1InverseProvider* provider;
};

GccContext* Pass01DbrScheduleFuzzTest::trace_ctx = nullptr;
FunctionHooks* Pass01DbrScheduleFuzzTest::trace_hooks = nullptr;
GccContext* Pass01DbrScheduleFuzzTest::verify_ctx = nullptr;
FunctionHooks* Pass01DbrScheduleFuzzTest::verify_hooks = nullptr;
FuzzStage1InverseProvider* Pass01DbrScheduleFuzzTest::provider = nullptr;

TEST_P(Pass01DbrScheduleFuzzTest, SeededStage1DifferentialAndRightInverseFuzz) {
  const int seed = GetParam();
  const SeedPlan plan = BuildSeedPlan(seed);
  const CachedStage1Seed& snap = GetCachedStage1Seed(plan.pool_idx, trace_ctx, trace_hooks);
  ASSERT_TRUE(snap.valid) << "Failed to capture Stage 1 seed snapshot for pool_idx="
                          << plan.pool_idx << " (" << snap.name << ")";

  const MutationOutcome outcome =
      ApplyMutationPlan(snap.jump2_pre, snap.base_profile, plan, verify_ctx, verify_hooks);

  // Validate legality via real GCC `recog` before invoking oracles.
  verify_ctx->BeginFunction("fuzz_stage1_recog_check");
  verify_hooks->ApplyCompilationProfile(outcome.mutated_profile);
  rtx_equal_function_value_matters = 0;
  verify_ctx->MaterializeFromCfg(outcome.mutated_cfg);
  std::string bad_insn;
  ASSERT_TRUE(verify_hooks->ValidateMaterializedInsnsRecognizable(&bad_insn))
      << "Illegal mutated RTL on seed=" << seed << " (" << snap.name << "): " << bad_insn
      << "\nCFG:\n"
      << outcome.mutated_cfg.FormatSummary();

  const bool run_suffix_oracle = (seed % 4 == 0);
  const OracleFailure fail =
      EvaluateStage1Oracles(outcome.mutated_cfg, outcome.mutated_profile, run_suffix_oracle,
                            verify_ctx, verify_hooks, provider);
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
          CanonicalizeAndRefreshStage1(&clean, outcome.mutated_profile);
          if (!IsCfgRecognizableUnderProfile(clean, outcome.mutated_profile, verify_ctx,
                                             verify_hooks)) {
            return false;
          }
          const OracleFailure shrunk_fail =
              EvaluateStage1Oracles(clean, outcome.mutated_profile, run_suffix_oracle, verify_ctx,
                                    verify_hooks, provider, fail.oracle_name);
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

INSTANTIATE_TEST_SUITE_P(Pass01DbrScheduleFuzz800Seeds, Pass01DbrScheduleFuzzTest,
                         ::testing::Range(0, kNumFuzzSeeds),
                         [](const ::testing::TestParamInfo<int>& info) {
                           return absl::StrFormat("Seed%04d", info.param);
                         });

// Meta-Test 1: proves all 20 clean-room micro-kernels, all 7 compilation profiles
// across the 150 stratified corpus snapshots, and all 6 mutation families
// (`M1_1..M1_6`) fire non-vacuously with `recog`-valid mutations.
TEST(Pass01DbrScheduleFuzzCoverageTest, ExercisesAllSeedPoolsProfilesAndMutationFamilies) {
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
  int suffix_seed_count = 0;
  for (int seed = 0; seed < kNumFuzzSeeds; ++seed) {
    if (seed % 4 == 0) {
      ++suffix_seed_count;
    }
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
  EXPECT_EQ(suffix_seed_count, kNumFuzzSeeds / 4);
  for (int f = 0; f < kNumMutationFamilies; ++f) {
    EXPECT_GT(family_plan_counts[f], 150) << "Family " << f << " under-represented";
  }

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  for (int k = 0; k < kNumMicroKernels; ++k) {
    const CachedStage1Seed& mk = GetCachedStage1Seed(k, &ctx, &hooks);
    ASSERT_TRUE(mk.valid) << "Micro-kernel " << k << " (" << mk.name << ") invalid";
    EXPECT_GE(mk.jump2_pre.TotalInsnCount(), 2u) << mk.name;
  }

  // Verify every single mutation family (`M1_1..M1_6`) produces a non-vacuous,
  // `recog`-valid mutation on the clean-room micro-kernel pool.
  for (int f = 0; f < kNumMutationFamilies; ++f) {
    bool fired_non_vacuously = false;
    for (int k = 0; k < kNumMicroKernels; ++k) {
      const CachedStage1Seed& mk = GetCachedStage1Seed(k, &ctx, &hooks);
      SeedPlan single_plan;
      single_plan.seed = 300 + f * 31 + k;
      single_plan.pool_idx = k;
      single_plan.families = {static_cast<MutationFamily>(f)};
      const MutationOutcome out =
          ApplyMutationPlan(mk.jump2_pre, mk.base_profile, single_plan, &ctx, &hooks);
      const bool changed = (!out.applied_families.empty()) &&
                           (out.mutated_profile != mk.base_profile ||
                            !out.mutated_cfg.CompareAgainst(mk.jump2_pre).MatchesExactly());
      if (!changed) {
        continue;
      }
      ctx.BeginFunction("fuzz_stage1_meta_recog");
      hooks.ApplyCompilationProfile(out.mutated_profile);
      rtx_equal_function_value_matters = 0;
      ctx.MaterializeFromCfg(out.mutated_cfg);
      std::string bad_insn;
      EXPECT_TRUE(hooks.ValidateMaterializedInsnsRecognizable(&bad_insn))
          << "Mutation family " << MutationFamilyName(static_cast<MutationFamily>(f))
          << " emitted unrecognized RTL on " << mk.name << ": " << bad_insn;
      fired_non_vacuously = true;
      break;
    }
    EXPECT_TRUE(fired_non_vacuously)
        << "Mutation family " << MutationFamilyName(static_cast<MutationFamily>(f))
        << " was vacuous across all micro-kernels";
  }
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
// shrinks a synthetic failing `.11.jump2` CFG down to a minimal reproducer using
// parsed `RtlExpr` AST inspection (zero raw string scanning).
TEST(Pass01DbrScheduleFuzzShrinkerTest, GreedyShrinkerReducesFailingInputToMinimalReproducer) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kJump2;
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
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};
  CanonicalizeAndRefreshStage1(&cfg, prof);

  const RtlControlFlowGraph shrunk =
      GreedyShrinkRtlCfg(cfg, prof, /*reload_completed=*/true, [](const RtlControlFlowGraph& cand) {
        return CfgContainsTriggerConstInt(cand, kShrinkTriggerConst);
      });
  EXPECT_LE(shrunk.TotalInsnCount(), 3u);
  EXPECT_TRUE(CfgContainsTriggerConstInt(shrunk, kShrinkTriggerConst));
}

}  // namespace
}  // namespace rom_nom_nom::lifter
