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
#include "lifter/invert_block_alloc.h"
#include "lifter/invert_update_equiv_regs.h"
#include "lifter/local_alloc_model.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/pass05_lreg_local_alloc.h"
#include "lifter/rtl_liveness.h"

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
constexpr uint64_t kStage5Salt = 0x57A6E5F400ULL;

class FuzzStage5InverseProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertBlockAlloc(const RtlControlFlowGraph& lreg_cfg_x) const override {
    absl::StatusOr<RtlControlFlowGraph> res = lifter::InvertBlockAlloc(lreg_cfg_x);
    return res.ok() ? *res : RtlControlFlowGraph{};
  }

  RtlControlFlowGraph InvertBlockAlloc(const RtlControlFlowGraph& lreg_cfg_x,
                                       const CompilationProfile& profile) const override {
    absl::StatusOr<RtlControlFlowGraph> res = lifter::InvertBlockAlloc(lreg_cfg_x, profile);
    return res.ok() ? *res : RtlControlFlowGraph{};
  }

  RtlControlFlowGraph InvertUpdateEquivRegs(const RtlControlFlowGraph& lreg_cfg_x) const override {
    absl::StatusOr<RtlControlFlowGraph> res = lifter::InvertUpdateEquivRegs(lreg_cfg_x);
    return res.ok() ? *res : RtlControlFlowGraph{};
  }

  RtlControlFlowGraph InvertUpdateEquivRegs(const RtlControlFlowGraph& lreg_cfg_x,
                                            const CompilationProfile& profile) const override {
    absl::StatusOr<RtlControlFlowGraph> res = lifter::InvertUpdateEquivRegs(lreg_cfg_x, profile);
    return res.ok() ? *res : RtlControlFlowGraph{};
  }
};

enum class MutationFamily : int {
  kM51RegCopyChainOpt1AndOpt2 = 0,
  kM52RegEquivInitUseSubst = 1,
  kM53LocalPressureAndCoalesce = 2,
  kM54ScratchAndClobberInjection = 3,
  kM55PseudoRenameAndLoopDepth = 4,
  kM56OptAndExpensiveOptsSweep = 5,
};

constexpr int kNumMutationFamilies = 6;

std::string_view MutationFamilyName(MutationFamily fam) {
  switch (fam) {
    case MutationFamily::kM51RegCopyChainOpt1AndOpt2:
      return "M5_1_RegCopyChainOpt1AndOpt2";
    case MutationFamily::kM52RegEquivInitUseSubst:
      return "M5_2_RegEquivInitUseSubst";
    case MutationFamily::kM53LocalPressureAndCoalesce:
      return "M5_3_LocalPressureAndCoalesce";
    case MutationFamily::kM54ScratchAndClobberInjection:
      return "M5_4_ScratchAndClobberInjection";
    case MutationFamily::kM55PseudoRenameAndLoopDepth:
      return "M5_5_PseudoRenameAndLoopDepth";
    case MutationFamily::kM56OptAndExpensiveOptsSweep:
      return "M5_6_OptAndExpensiveOptsSweep";
  }
  return "Unknown";
}

// =============================================================================
// 1. Seed Pool: 20 Clean-Room ANSI C89 Micro-Kernels + 150 Stratified Corpus
// =============================================================================

const std::vector<RoundTripTestCase>& GetSyntheticMicroKernels() {
  static const auto* const k_kernels = new std::vector<RoundTripTestCase>{
      // 01: Pseudo-to-pseudo `optimize_reg_copy_1` chain.
      {
          .test_name = "Mk01Copy1PseudoChain",
          .function_name = "Mk01Copy1PseudoChain",
          .original_c = R"(
s32 Mk01Copy1PseudoChain(s32 a, s32 b, s32* out) {
    s32 x = a + b;
    s32 y = x;
    s32 z = (x ^ 7) + (x << 1);
    *out = z;
    return y + z;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 02: Hard-reg `$a0`/`$a1` `optimize_reg_copy_1` with external call.
      {
          .test_name = "Mk02Copy1HardArgAcrossCall",
          .function_name = "Mk02Copy1HardArgAcrossCall",
          .original_c = R"(
extern s32 ExtCallee02(s32 x);
s32 Mk02Copy1HardArgAcrossCall(s32 a, s32 b) {
    s32 saved_a = a;
    s32 saved_b = b;
    s32 r = ExtCallee02(a + b);
    return saved_a + saved_b + r;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 03: `optimize_reg_copy_2` (`d = s; d = f(d); s = d`).
      {
          .test_name = "Mk03Copy2UpdateCycle",
          .function_name = "Mk03Copy2UpdateCycle",
          .original_c = R"(
s32 Mk03Copy2UpdateCycle(s32 a, s32 b, s32 n) {
    s32 acc = a;
    s32 i;
    for (i = 0; i < n; ++i) {
        s32 next = acc + b;
        b = acc ^ i;
        acc = next;
    }
    return acc + b;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 04: Cross-block single-use constant `REG_EQUIV` init deletion (`local-alloc.c:1079-1115`).
      {
          .test_name = "Mk04CrossBlockEquivConstDelete",
          .function_name = "Mk04CrossBlockEquivConstDelete",
          .original_c = R"(
s32 Mk04CrossBlockEquivConstDelete(s32 cond, s32* out) {
    s32 k = 12345;
    if (cond > 0) {
        *out = k;
        return 1;
    }
    return 0;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 05: Cross-block single-use stack parameter `REG_EQUIV (MEM)`.
      {
          .test_name = "Mk05CrossBlockEquivStackParam",
          .function_name = "Mk05CrossBlockEquivStackParam",
          .original_c = R"(
s32 Mk05CrossBlockEquivStackParam(s32 a, s32 b, s32 c, s32 d, s32 e, s32 f) {
    s32 sum = a + b + c + d;
    if (sum != 0) {
        return sum + e;
    }
    return f - d;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 06: `validate_equiv_mem` load + non-aliasing stack store.
      {
          .test_name = "Mk06EquivMemLoadNoAlias",
          .function_name = "Mk06EquivMemLoadNoAlias",
          .original_c = R"(
s32 Mk06EquivMemLoadNoAlias(const s32* p, s32 a) {
    volatile s32 local = a;
    s32 v = p[0];
    s32 t = v + (s32)local;
    return t ^ v;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 07: `validate_equiv_mem` load + potentially aliasing pointer store.
      {
          .test_name = "Mk07EquivMemLoadWithAlias",
          .function_name = "Mk07EquivMemLoadWithAlias",
          .original_c = R"(
s32 Mk07EquivMemLoadWithAlias(s32* p, s32* q, s32 x) {
    s32 v = *p;
    *q = x;
    return v + *p;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 08: Rule A store-derived `REG_EQUIV` + Rule B load `REG_EQUIV`.
      {
          .test_name = "Mk08EquivMemStoreDerived",
          .function_name = "Mk08EquivMemStoreDerived",
          .original_c = R"(
struct Node08 {
    struct Node08* next;
    s32 value;
};
struct Node08* Mk08EquivMemStoreDerived(struct Node08** head) {
    struct Node08* first = *head;
    *head = first->next;
    return first;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 09: `smulsi3_highpart` `match_scratch` (division by non-power-of-two constants).
      {
          .test_name = "Mk09ScratchSmulHighpart",
          .function_name = "Mk09ScratchSmulHighpart",
          .original_c = R"(
s32 Mk09ScratchSmulHighpart(s32 a, s32 b) {
    return (a / 7) + (b / 11) + (a / 13);
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 10: `divmodsi4` / `udivmodsi4` `match_scratch`.
      {
          .test_name = "Mk10ScratchDivmodsi4",
          .function_name = "Mk10ScratchDivmodsi4",
          .original_c = R"(
s32 Mk10ScratchDivmodsi4(s32 a, s32 b, u32 c, u32 d) {
    s32 q = a / b;
    s32 r = a % b;
    u32 uq = c / d;
    u32 ur = c % d;
    return q + r + (s32)(uq ^ ur);
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 11: `mulsi3_internal` + `mulsidi3_internal` + `ffssi2` `match_scratch`.
      {
          .test_name = "Mk11ScratchFfsAndMul",
          .function_name = "Mk11ScratchFfsAndMul",
          .original_c = R"(
s64 Mk11ScratchFfsAndMul(s32 a, s32 b) {
    s64 wide = (s64)a * (s64)b;
    s32 prod = a * (b + 3);
    return wide + (s64)prod;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 12: `movstrsi_internal` `match_scratch` block copy.
      {
          .test_name = "Mk12ScratchMovstrsiBlk",
          .function_name = "Mk12ScratchMovstrsiBlk",
          .original_c = R"(
struct Blk12 {
    s32 words[6];
};
s32 Mk12ScratchMovstrsiBlk(struct Blk12* dst, const struct Blk12* src) {
    *dst = *src;
    return dst->words[0] + src->words[5];
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 13: Tied `adddi3_internal_1` / `subdi3_internal` 64-bit operands.
      {
          .test_name = "Mk13TiedAdddi3Subdi3",
          .function_name = "Mk13TiedAdddi3Subdi3",
          .original_c = R"(
s64 Mk13TiedAdddi3Subdi3(s64 a, s64 b, s64 c) {
    s64 s = a + b;
    s64 d = s - c;
    return (s + d) ^ (a + 5LL);
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 14: Overlapping single-block `SF`/`DF` float pseudos + FP compares.
      {
          .test_name = "Mk14SingleBlockSfDfPressure",
          .function_name = "Mk14SingleBlockSfDfPressure",
          .original_c = R"(
f64 Mk14SingleBlockSfDfPressure(f32 a, f32 b, f64 x, f64 y) {
    f32 f0 = a + b;
    f32 f1 = a - b;
    f32 f2 = f0 * f1;
    f64 d0 = x + y;
    f64 d1 = x * y;
    f64 d2 = (d0 - d1) + (f64)f2;
    return d2 + (f64)(f0 + f1);
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 15: `SF`/`DF` memory moves + union bit-pun (`SUBREG:SI` -> `GR_REGS` vs `FP_REGS`).
      {
          .test_name = "Mk15SfDfMemMoveAndSubreg",
          .function_name = "Mk15SfDfMemMoveAndSubreg",
          .original_c = R"(
union FloatBits15 {
    f32 f;
    u32 u;
};
u32 Mk15SfDfMemMoveAndSubreg(const f32* in, f32* out) {
    union FloatBits15 fb;
    f32 v = *in;
    *out = v;
    fb.f = v;
    return fb.u & 0x7fffffffU;
}
)",
          .options = {.c_flags = {"-O2", "-mips2"}},
      },
      // 16: Nested loop depth weighting (`reg_n_refs` + `NOTE_INSN_LOOP_BEG`/`END`).
      {
          .test_name = "Mk16LoopDepthWeighting",
          .function_name = "Mk16LoopDepthWeighting",
          .original_c = R"(
s32 Mk16LoopDepthWeighting(const s32* a, s32 n, s32 m) {
    s32 total = 0;
    s32 i, j;
    for (i = 0; i < n; ++i) {
        s32 row = a[i];
        for (j = 0; j < m; ++j) {
            total += (row ^ j) + a[j];
        }
    }
    return total;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 17: Call-crossing callee-saved vs caller-saves (`local-alloc.c:2209`).
      {
          .test_name = "Mk17CallCrossingCallerSaves",
          .function_name = "Mk17CallCrossingCallerSaves",
          .original_c = R"(
extern s32 ExtCallee17(s32 x);
s32 Mk17CallCrossingCallerSaves(s32 a, s32 b, s32 c) {
    s32 t0 = a + 3;
    s32 t1 = b * 5;
    s32 t2 = c ^ 9;
    s32 r0 = ExtCallee17(t0);
    s32 r1 = ExtCallee17(t1 + r0);
    return t0 + t1 + t2 + r0 + r1;
}
)",
          .options = {.c_flags = {"-O2"}},
      },
      // 18: `-O1` (`!flag_expensive_optimizations` skips `copy_1`/`copy_2` & pass-2 `regclass`).
      {
          .test_name = "Mk18O1NoExpensiveOpts",
          .function_name = "Mk18O1NoExpensiveOpts",
          .original_c = R"(
s32 Mk18O1NoExpensiveOpts(s32* a, s32 b, s32 c) {
    s32 x = a[0];
    s32 y = x + b;
    a[1] = y;
    if (c > 0) {
        return y + x + 17;
    }
    return y - c;
}
)",
          .options = {.c_flags = {"-O1"}},
      },
      // 19: `-O0` (`stupid_life_analysis` path).
      {
          .test_name = "Mk19O0StupidAlloc",
          .function_name = "Mk19O0StupidAlloc",
          .original_c = R"(
s32 Mk19O0StupidAlloc(s32 a, s32 b, f32 x) {
    s32 t = a + b;
    f32 y = x + 1.0f;
    return t + (s32)y;
}
)",
          .options = {.c_flags = {"-O0"}},
      },
      // 20: `-O3 -mips2` (`mem_move_cost_6 == true`, `alt_class == GR_REGS`, diamond CFG).
      {
          .test_name = "Mk20O3Mips2DiamondFpAndDi",
          .function_name = "Mk20O3Mips2DiamondFpAndDi",
          .original_c = R"(
f64 Mk20O3Mips2DiamondFpAndDi(s32 cond, f64 x, f64 y, s32 a, s32 b) {
    f64 acc = x * y;
    s64 p = (s64)a * (s64)b;
    if (cond > 0) {
        acc += (f64)(s32)(p >> 16);
    } else {
        acc -= (f64)(s32)(p & 0xffff);
    }
    return acc + x;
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

struct CachedStage5Seed {
  std::string name;
  CompilationProfile base_profile;
  RtlControlFlowGraph sched_pre;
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

const CachedStage5Seed& GetCachedStage5Seed(int pool_idx, GccContext* trace_ctx,
                                            FunctionHooks* trace_hooks) {
  static auto* const k_cache = new absl::btree_map<int, CachedStage5Seed>();
  if (auto it = k_cache->find(pool_idx); it != k_cache->end()) {
    return it->second;
  }

  FunctionCompilationTrace live_trace;
  const FunctionCompilationTrace* trace_ptr = nullptr;
  std::string seed_name;
  if (pool_idx < kNumMicroKernels) {
    const RoundTripTestCase& tc = GetSyntheticMicroKernels()[static_cast<size_t>(pool_idx)];
    seed_name = tc.test_name;
    trace_ctx->BeginFunction("fuzz_stage5_seed");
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
      CachedStage5Seed invalid;
      invalid.name = std::move(seed_name);
      auto [it, _] = k_cache->emplace(pool_idx, std::move(invalid));
      return it->second;
    }
    trace_ptr = *cached_trace;
  }
  const FunctionCompilationTrace& trace = *trace_ptr;

  CachedStage5Seed snap;
  snap.name = std::move(seed_name);
  snap.base_profile = trace.stage0_input.profile;

  for (const SubfunctionBoundarySnapshot& s : trace.subfunction_snapshots) {
    if (s.subfunction_id == SubfunctionId::kUpdateEquivRegs) {
      snap.sched_pre = s.pre_state;
      break;
    }
  }
  if (snap.sched_pre.rpo_blocks.empty()) {
    for (const SubfunctionBoundarySnapshot& s : trace.subfunction_snapshots) {
      if (s.subfunction_id == SubfunctionId::kBlockAlloc) {
        snap.sched_pre = s.pre_state;
        break;
      }
    }
  }
  if (snap.sched_pre.rpo_blocks.empty()) {
    if (auto it = trace.pass_snapshots.find(RtlPassKind::kSched);
        it != trace.pass_snapshots.end()) {
      snap.sched_pre = it->second;
    } else if (auto it2 = trace.pass_snapshots.find(RtlPassKind::kCombine);
               it2 != trace.pass_snapshots.end()) {
      snap.sched_pre = it2->second;
    }
  }
  snap.sched_pre.sideband.reg_renumber.clear();
  snap.valid = !snap.sched_pre.rpo_blocks.empty();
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
  std::mt19937_64 rng(kStage5Salt + static_cast<uint64_t>(seed));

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

  // Canonical composition order: flag sweep first (`M5_6`), then structural
  // injections (`M5_1..M5_4`), then alpha-rename + loop notes (`M5_5`).
  static constexpr MutationFamily kCompositionOrder[kNumMutationFamilies] = {
      MutationFamily::kM56OptAndExpensiveOptsSweep,   MutationFamily::kM51RegCopyChainOpt1AndOpt2,
      MutationFamily::kM52RegEquivInitUseSubst,       MutationFamily::kM53LocalPressureAndCoalesce,
      MutationFamily::kM54ScratchAndClobberInjection, MutationFamily::kM55PseudoRenameAndLoopDepth,
  };
  for (MutationFamily fam : kCompositionOrder) {
    if (selected.contains(static_cast<int>(fam))) {
      plan.families.push_back(fam);
    }
  }
  return plan;
}

// =============================================================================
// 3. Stage 5 Safe Insertion & Pattern Inspection Helpers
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

// Returns a safe insertion index in `blk` (after entry param copies, before
// trailing jump/return/`(use ...)`, never splitting `REG_LIBCALL..REG_RETVAL`
// or `(use ...)` -> `CALL_INSN` sequences).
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

  // Also avoid inserting after a `(set (reg/i:M 2/$f0) ...)` return-value
  // setter (whether followed by `(use (reg/i ...))` in this block or via
  // fallthrough/jump to the epilogue block).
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
        // Avoid splitting argument setup immediately before a call.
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

// Picks a block and safe insertion index in `cfg`.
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

void RefreshStage5Liveness(RtlControlFlowGraph* cfg, const CompilationProfile& profile) {
  cfg->sideband.reg_renumber.clear();
  if (profile.optimize_level > 0) {
    RefreshLivenessPreservingMemDeadNotes(cfg, profile, /*reload_completed=*/false,
                                          /*update_reg_notes=*/true);
    return;
  }
  // At `-O0`, strip flow-only liveness notes/sidebands cleanly.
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
          // `mul{si,di}3_r4000` (`config/mips/mips.md:860-867, 924-931`) has 3
          // scratch clobbers and requires `mips_cpu == PROCESSOR_R4000`;
          // `mul{si,di}3_internal` (`848-854, 912-918`) has 2 and requires `!=`.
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

// =============================================================================
// 4. All 6 Stage-5 Mutation Families (`M5_1 .. M5_6`)
// =============================================================================

// Returns true iff inserting a `CALL_INSN` at `(b, pos)` will not clobber any
// non-fixed call-used hard register (`$v0-$t9`, `$f0-$f19`, `$hi`, `$lo`,
// `$hilo`) that is live across `pos`.
bool IsCallInsertionSafeAt(const RtlControlFlowGraph& cfg, size_t b, size_t pos,
                           const CompilationProfile& profile) {
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(profile));
  const HardRegSet fixed = FixedRegSet(mips_cfg);
  const HardRegSet call_used = CallUsedRegSet(mips_cfg);
  auto is_clobbered_hard = [&](int r) {
    return r >= 0 && r < kFirstPseudoRegister && !fixed.TestBit(r) && call_used.TestBit(r);
  };

  if (cfg.sideband.basic_block_live_at_start.empty()) {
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
      live = {};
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
  return live.lo == 0 && live.hi == 0;
}

// `M5_1_RegCopyChainOpt1AndOpt2`: inject legal `optimize_reg_copy_1` (pseudo &
// hard-reg `$a0` source across calls) and `optimize_reg_copy_2`
// (`d=s [DEAD s]; d=f(d); s=d [DEAD d]`) chains.
bool ApplyMutationM51(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                      std::mt19937_64* rng) {
  auto loc = PickSafeBlockAndPos(*cfg, rng);
  if (!loc.has_value()) {
    return false;
  }
  const auto [b, pos] = *loc;
  const absl::btree_set<int> used_hard = CollectAllUsedHardRegsInCfg(*cfg, profile);
  const bool a0_unused = !used_hard.contains(4);
  const bool call_safe = IsCallInsertionSafeAt(*cfg, b, pos, profile);

  int next_p = NextFreshPseudo(*cfg);
  const int mode = static_cast<int>((*rng)() % 3);
  std::vector<RtlInsn> snippet;

  if (mode == 0) {
    // Pseudo-to-pseudo `optimize_reg_copy_1` multi-insn span (optionally across call).
    const std::string ps = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    const std::string pd = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    const std::string pt = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set ", ps, " (mem:SI (symbol_ref:SI (\"__fuzz_m5_1_in\"))))")));
    snippet.push_back(MakeRtlInsn(absl::StrCat("(set ", pd, " ", ps, ")")));
    snippet.push_back(MakeRtlInsn(absl::StrCat("(set ", pt, " (plus:SI ", ps, " (const_int 3)))")));
    if (call_safe && ((*rng)() % 2 == 0)) {
      snippet.push_back(MakeRtlInsn(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"__fuzz_m5_1_callee\"))) (const_int 0)) "
          "(clobber (reg:SI 31 ra)) ] )",
          /*call_fusage=*/{}, /*has_explicit_fusage=*/true));
      cfg->sideband.is_leaf_function = false;
    }
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set (mem:SI (symbol_ref:SI (\"__fuzz_m5_1_o1\"))) ", pt, ")")));
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set (mem:SI (symbol_ref:SI (\"__fuzz_m5_1_o2\"))) ", ps, ")")));
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set (mem:SI (symbol_ref:SI (\"__fuzz_m5_1_o3\"))) ", pd, ")")));
  } else if (mode == 1 && a0_unused) {
    // Hard-reg `$a0` source `optimize_reg_copy_1`, with post-copy call to stress
    // `rtlanal.c:454-465` (`reg_set_p(CALL_INSN, hard_reg)`) + `dest` crossing call.
    const std::string pd = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    const std::string pt = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    snippet.push_back(
        MakeRtlInsn("(set (reg:SI 4 a0) (mem:SI (symbol_ref:SI (\"__fuzz_m5_1_a0\"))))"));
    snippet.push_back(MakeRtlInsn(absl::StrCat("(set ", pd, " (reg:SI 4 a0))")));
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set ", pt, " (plus:SI (reg:SI 4 a0) (const_int 5)))")));
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set (mem:SI (symbol_ref:SI (\"__fuzz_m5_1_o1\"))) ", pt, ")")));
    if (call_safe && ((*rng)() % 2 == 0)) {
      snippet.push_back(MakeRtlInsn(
          "(parallel[ (call (mem:SI (symbol_ref:SI (\"__fuzz_m5_1_callee\"))) (const_int 0)) "
          "(clobber (reg:SI 31 ra)) ] )",
          /*call_fusage=*/{}, /*has_explicit_fusage=*/true));
      cfg->sideband.is_leaf_function = false;
    }
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set (mem:SI (symbol_ref:SI (\"__fuzz_m5_1_o2\"))) ", pd, ")")));
  } else {
    // `optimize_reg_copy_2`: `d = s [DEAD s]; d = d + 7; s = d [DEAD d]`.
    const std::string ps = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    const std::string pd = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set ", ps, " (mem:SI (symbol_ref:SI (\"__fuzz_m5_1_c2\"))))")));
    snippet.push_back(MakeRtlInsn(absl::StrCat("(set ", pd, " ", ps, ")")));
    snippet.push_back(MakeRtlInsn(absl::StrCat("(set ", pd, " (plus:SI ", pd, " (const_int 7)))")));
    snippet.push_back(MakeRtlInsn(absl::StrCat("(set ", ps, " ", pd, ")")));
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set (mem:SI (symbol_ref:SI (\"__fuzz_m5_1_c2o\"))) ", ps, ")")));
  }

  InsertInsnsAt(&cfg->rpo_blocks[b], pos, snippet);
  cfg->sideband.max_regno = std::max(cfg->sideband.max_regno, next_p);
  RefreshStage5Liveness(cfg, profile);
  return true;
}

// `M5_2_RegEquivInitUseSubst`: inject single-block `REG_EQUAL->REG_EQUIV`,
// cross-block `reg_n_refs == 2` `REG_EQUIV` (`local-alloc.c:1079-1115` init
// deletion), and `validate_equiv_mem` load/store with & without aliasing stores.
bool ApplyMutationM52(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                      std::mt19937_64* rng) {
  int next_p = NextFreshPseudo(*cfg);
  const int submode = static_cast<int>((*rng)() % 3);

  // Sub-mode 2: cross-block `reg_n_refs == 2` `REG_EQUIV` init deletion
  // (`local-alloc.c:1079-1115`) when CFG has >= 2 blocks and block 0 dominates `b_use`.
  if (submode == 2 && cfg->rpo_blocks.size() >= 2) {
    auto pos0 = FindSafeInsertionIndex(cfg->rpo_blocks[0], 0, rng);
    // Pick a target block `b_use > 0` outside loops (so `reg_n_refs == 2`).
    int loop_depth = 0;
    std::vector<std::pair<size_t, size_t>> use_targets;
    for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
      int block_entry_depth = loop_depth;
      for (const std::string& raw : cfg->rpo_blocks[b].instructions) {
        if (auto lk = ParseRtlLoopNoteKind(raw); lk.has_value()) {
          if (*lk == RtlLoopNoteKind::kLoopBeg) ++loop_depth;
          if (*lk == RtlLoopNoteKind::kLoopEnd && loop_depth > 0) --loop_depth;
        }
      }
      if (b > 0 && block_entry_depth == 0 && loop_depth == 0) {
        if (auto pos_u = FindSafeInsertionIndex(cfg->rpo_blocks[b], b, rng); pos_u.has_value()) {
          use_targets.emplace_back(b, *pos_u);
        }
      }
    }
    if (pos0.has_value() && !use_targets.empty()) {
      const auto [b_use, pos_u] = use_targets[(*rng)() % use_targets.size()];
      const int k_val = 11 + static_cast<int>((*rng)() % 40);
      const std::string pcb = FormatRegAtom(RtlMachineMode::kSi, next_p++);
      const std::string pu = FormatRegAtom(RtlMachineMode::kSi, next_p++);
      RtlInsn def_insn =
          MakeRtlInsn(absl::StrCat("(set ", pcb, " (const_int ", k_val,
                                   ")) (expr_list:REG_EQUAL (const_int ", k_val, ") (nil))"));
      std::vector<RtlInsn> use_snippet = {
          MakeRtlInsn(
              absl::StrCat("(set ", pu, " (mem:SI (symbol_ref:SI (\"__fuzz_m5_2_cb_in\"))))")),
          MakeRtlInsn(absl::StrCat("(set ", pu, " (plus:SI ", pu, " ", pcb, "))")),
          MakeRtlInsn(
              absl::StrCat("(set (mem:SI (symbol_ref:SI (\"__fuzz_m5_2_cb_out\"))) ", pu, ")")),
      };
      InsertInsnsAt(&cfg->rpo_blocks[0], *pos0, absl::MakeConstSpan(&def_insn, 1));
      InsertInsnsAt(&cfg->rpo_blocks[b_use], pos_u, use_snippet);
      cfg->sideband.max_regno = std::max(cfg->sideband.max_regno, next_p);
      RefreshStage5Liveness(cfg, profile);
      return true;
    }
  }

  auto loc = PickSafeBlockAndPos(*cfg, rng);
  if (!loc.has_value()) {
    return false;
  }
  const auto [b, pos] = *loc;
  std::vector<RtlInsn> snippet;

  if (submode == 1) {
    // Combined Rule B load `REG_EQUIV (MEM)` + Rule A store-derived `REG_EQUIV (MEM)`.
    const std::string pv = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set ", pv, " (mem:SI (symbol_ref:SI (\"__fuzz_m5_2_ld\"))))")));
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set (mem:SI (symbol_ref:SI (\"__fuzz_m5_2_st\"))) ", pv, ")")));
  } else {
    // Single-block `REG_EQUAL <const>` -> `REG_EQUIV <const>` + `validate_equiv_mem`
    // load with either aliasing or non-aliasing intervening store.
    const int k_val = 23 + static_cast<int>((*rng)() % 100);
    const bool aliasing_store = ((*rng)() % 2 == 0);
    const std::string pc = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    const std::string pm = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    const std::string pr = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set ", pc, " (const_int ", k_val,
                                 ")) (expr_list:REG_EQUAL (const_int ", k_val, ") (nil))")));
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set ", pm, " (mem:SI (symbol_ref:SI (\"__fuzz_m5_2_a\"))))")));
    const std::string store_sym = aliasing_store ? "\"__fuzz_m5_2_a\"" : "\"__fuzz_m5_2_b\"";
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set (mem:SI (symbol_ref:SI (", store_sym, "))) ", pc, ")")));
    snippet.push_back(MakeRtlInsn(absl::StrCat("(set ", pr, " (plus:SI ", pm, " ", pc, "))")));
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set (mem:SI (symbol_ref:SI (\"__fuzz_m5_2_out\"))) ", pr, ")")));
  }

  InsertInsnsAt(&cfg->rpo_blocks[b], pos, snippet);
  cfg->sideband.max_regno = std::max(cfg->sideband.max_regno, next_p);
  RefreshStage5Liveness(cfg, profile);
  return true;
}

// `M5_3_LocalPressureAndCoalesce`: inject `2..10` overlapping single-block
// `SI`/`SF`/`DF`/`DI` pseudos with copy chains & tied `adddi3_internal_1` operands.
bool ApplyMutationM53(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                      std::mt19937_64* rng) {
  auto loc = PickSafeBlockAndPos(*cfg, rng);
  if (!loc.has_value()) {
    return false;
  }
  const auto [b, pos] = *loc;
  const MipsTargetConfig mips_cfg = ExtractMipsTargetConfig(ParseProfileFlags(profile));
  int next_p = NextFreshPseudo(*cfg);
  std::vector<RtlInsn> snippet;

  // 2..6 overlapping `SI` pseudos + copy chain (`combine_regs`).
  const int si_count = 2 + static_cast<int>((*rng)() % 5);
  std::vector<std::string> si_regs;
  for (int i = 0; i < si_count; ++i) {
    const std::string r = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    si_regs.push_back(r);
    snippet.push_back(MakeRtlInsn(
        absl::StrCat("(set ", r, " (mem:SI (symbol_ref:SI (\"__fuzz_m5_3_s", i, "\"))))")));
  }
  const std::string si_copy = FormatRegAtom(RtlMachineMode::kSi, next_p++);
  snippet.push_back(MakeRtlInsn(absl::StrCat("(set ", si_copy, " ", si_regs[0], ")")));
  std::string acc = si_copy;
  for (int i = 1; i < si_count; ++i) {
    const std::string nxt = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set ", nxt, " (plus:SI ", acc, " ", si_regs[i], "))")));
    acc = nxt;
  }
  snippet.push_back(
      MakeRtlInsn(absl::StrCat("(set (mem:SI (symbol_ref:SI (\"__fuzz_m5_3_so\"))) ", acc, ")")));

  // Overlapping `SF` & `DF` pseudos (when hardware float is enabled).
  if (!mips_cfg.soft_float) {
    const std::string sf0 = FormatRegAtom(RtlMachineMode::kSf, next_p++);
    const std::string sf1 = FormatRegAtom(RtlMachineMode::kSf, next_p++);
    const std::string sf2 = FormatRegAtom(RtlMachineMode::kSf, next_p++);
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set ", sf0, " (mem:SF (symbol_ref:SI (\"__fuzz_m5_3_f0\"))))")));
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set ", sf1, " (mem:SF (symbol_ref:SI (\"__fuzz_m5_3_f1\"))))")));
    snippet.push_back(MakeRtlInsn(absl::StrCat("(set ", sf2, " (plus:SF ", sf0, " ", sf1, "))")));
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set (mem:SF (symbol_ref:SI (\"__fuzz_m5_3_fo\"))) ", sf2, ")")));

    if (!mips_cfg.single_float && ((*rng)() % 2 == 0)) {
      const std::string pb0 = FormatRegAtom(RtlMachineMode::kSi, next_p++);
      const std::string pb1 = FormatRegAtom(RtlMachineMode::kSi, next_p++);
      const std::string df0 = FormatRegAtom(RtlMachineMode::kDf, next_p++);
      const std::string df1 = FormatRegAtom(RtlMachineMode::kDf, next_p++);
      const std::string df2 = FormatRegAtom(RtlMachineMode::kDf, next_p++);
      snippet.push_back(
          MakeRtlInsn(absl::StrCat("(set ", pb0, " (symbol_ref:SI (\"__fuzz_m5_3_df0\")))")));
      snippet.push_back(
          MakeRtlInsn(absl::StrCat("(set ", pb1, " (symbol_ref:SI (\"__fuzz_m5_3_df1\")))")));
      snippet.push_back(MakeRtlInsn(absl::StrCat("(set ", df0, " (mem:DF ", pb0, "))")));
      snippet.push_back(MakeRtlInsn(absl::StrCat("(set ", df1, " (mem:DF ", pb1, "))")));
      snippet.push_back(MakeRtlInsn(absl::StrCat("(set ", df2, " (plus:DF ", df0, " ", df1, "))")));
      snippet.push_back(MakeRtlInsn(absl::StrCat("(set (mem:DF ", pb0, ") ", df2, ")")));
    }
  }

  // Tied `adddi3_internal_1` (`config/mips/mips.md:407-422`) on 32-bit GP targets.
  if (!mips_cfg.gp_64bit && ((*rng)() % 2 == 0)) {
    const std::string p_b0 = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    const std::string p_b1 = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    const std::string d0 = FormatRegAtom(RtlMachineMode::kDi, next_p++);
    const std::string d1 = FormatRegAtom(RtlMachineMode::kDi, next_p++);
    const std::string d2 = FormatRegAtom(RtlMachineMode::kDi, next_p++);
    const std::string clob = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set ", p_b0, " (symbol_ref:SI (\"__fuzz_m5_3_di0\")))")));
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set ", p_b1, " (symbol_ref:SI (\"__fuzz_m5_3_di1\")))")));
    snippet.push_back(MakeRtlInsn(absl::StrCat("(set ", d0, " (mem:DI ", p_b0, "))")));
    snippet.push_back(MakeRtlInsn(absl::StrCat("(set ", d1, " (mem:DI ", p_b1, "))")));
    snippet.push_back(MakeRtlInsn(absl::StrCat("(parallel[ (set ", d2, " (plus:DI ", d0, " ", d1,
                                               ")) (clobber ", clob, ") ] )")));
    snippet.push_back(MakeRtlInsn(absl::StrCat("(set (mem:DI ", p_b0, ") ", d2, ")")));
  }

  InsertInsnsAt(&cfg->rpo_blocks[b], pos, snippet);
  cfg->sideband.max_regno = std::max(cfg->sideband.max_regno, next_p);
  RefreshStage5Liveness(cfg, profile);
  return true;
}

// `M5_4_ScratchAndClobberInjection`: inject legal `match_scratch` patterns
// (`smulsi3_highpart`, `divmodsi4`/`divsi3`, `ffssi2`, `movstrsi_internal`).
bool ApplyMutationM54(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                      std::mt19937_64* rng) {
  auto loc = PickSafeBlockAndPos(*cfg, rng);
  if (!loc.has_value()) {
    return false;
  }
  const auto [b, pos] = *loc;
  int next_p = NextFreshPseudo(*cfg);
  std::vector<RtlInsn> snippet;

  const int kind = static_cast<int>((*rng)() % 4);
  if (kind == 0) {
    // `smulsi3_highpart` (`config/mips/mips.md:986-998`).
    const std::string pa = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    const std::string pb = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    const std::string ph = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set ", pa, " (mem:SI (symbol_ref:SI (\"__fuzz_m5_4_a\"))))")));
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set ", pb, " (mem:SI (symbol_ref:SI (\"__fuzz_m5_4_b\"))))")));
    snippet.push_back(MakeRtlInsn(
        absl::StrCat("(parallel[ (set ", ph, " (truncate:SI (lshiftrt:DI (mult:DI (sign_extend:DI ",
                     pa, ") (sign_extend:DI ", pb,
                     ")) (const_int 32)))) (clobber (scratch:SI)) (clobber (scratch:SI)) ] )")));
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set (mem:SI (symbol_ref:SI (\"__fuzz_m5_4_o\"))) ", ph, ")")));
  } else if (kind == 1) {
    // `divmodsi4` (`optimize`, `config/mips/mips.md:1285-1295`) or `divsi3` (`!optimize`,
    // `config/mips/mips.md:1385-1396`).
    const std::string pa = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    const std::string pb = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    const std::string pq = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set ", pa, " (mem:SI (symbol_ref:SI (\"__fuzz_m5_4_a\"))))")));
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set ", pb, " (mem:SI (symbol_ref:SI (\"__fuzz_m5_4_b\"))))")));
    if (profile.optimize_level > 0) {
      const std::string pr = FormatRegAtom(RtlMachineMode::kSi, next_p++);
      const std::string ps = FormatRegAtom(RtlMachineMode::kSi, next_p++);
      snippet.push_back(MakeRtlInsn(absl::StrCat("(parallel[ (set ", pq, " (div:SI ", pa, " ", pb,
                                                 ")) (set ", pr, " (mod:SI ", pa, " ", pb,
                                                 ")) (clobber (scratch:SI)) (clobber (scratch:SI)) "
                                                 "(clobber (scratch:SI)) ] )")));
      snippet.push_back(MakeRtlInsn(absl::StrCat("(set ", ps, " (plus:SI ", pq, " ", pr, "))")));
      snippet.push_back(
          MakeRtlInsn(absl::StrCat("(set (mem:SI (symbol_ref:SI (\"__fuzz_m5_4_o\"))) ", ps, ")")));
    } else {
      snippet.push_back(MakeRtlInsn(absl::StrCat("(parallel[ (set ", pq, " (div:SI ", pa, " ", pb,
                                                 ")) (clobber (scratch:SI)) (clobber (scratch:SI)) "
                                                 "(clobber (scratch:SI)) ] )")));
      snippet.push_back(
          MakeRtlInsn(absl::StrCat("(set (mem:SI (symbol_ref:SI (\"__fuzz_m5_4_o\"))) ", pq, ")")));
    }
  } else if (kind == 2) {
    // `ffssi2` (`config/mips/mips.md:1596-1601`).
    const std::string pin = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    const std::string pout = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set ", pin, " (mem:SI (symbol_ref:SI (\"__fuzz_m5_4_in\"))))")));
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(parallel[ (set ", pout, " (ffs:SI ", pin,
                                 ")) (clobber (scratch:SI)) (clobber (scratch:SI)) ] )")));
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set (mem:SI (symbol_ref:SI (\"__fuzz_m5_4_o\"))) ", pout, ")")));
  } else {
    // `movstrsi_internal` (`config/mips/mips.md:3587-3601`).
    const std::string pdst = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    const std::string psrc = FormatRegAtom(RtlMachineMode::kSi, next_p++);
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set ", pdst, " (symbol_ref:SI (\"__fuzz_m5_4_dst\")))")));
    snippet.push_back(
        MakeRtlInsn(absl::StrCat("(set ", psrc, " (symbol_ref:SI (\"__fuzz_m5_4_src\")))")));
    snippet.push_back(MakeRtlInsn(
        absl::StrCat("(parallel[ (set (mem:BLK ", pdst, ") (mem:BLK ", psrc,
                     ")) (clobber (scratch:SI)) (clobber (scratch:SI)) (clobber (scratch:SI)) "
                     "(clobber (scratch:SI)) (use (const_int 16)) (use (const_int 4)) (use "
                     "(const_int 0)) ] )")));
  }

  InsertInsnsAt(&cfg->rpo_blocks[b], pos, snippet);
  cfg->sideband.max_regno = std::max(cfg->sideband.max_regno, next_p);
  RefreshStage5Liveness(cfg, profile);
  return true;
}

// `M5_5_PseudoRenameAndLoopDepth`: alpha-rename pseudos `>= 72` and
// wrap/unwrap balanced `NOTE_INSN_LOOP_BEG`/`END` notes.
bool ApplyMutationM55(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                      std::mt19937_64* rng) {
  bool mutated = ApplyPseudoAlphaRename(cfg, rng);

  // Either unwrap an existing balanced intra-block `LOOP_BEG`/`LOOP_END` pair
  // or wrap a safe contiguous non-empty body span inside balanced loop notes.
  bool did_loop_note = false;
  if ((*rng)() % 2 == 0) {
    for (RtlBasicBlock& blk : cfg->rpo_blocks) {
      size_t beg_idx = 0;
      bool has_beg = false;
      for (size_t i = 0; i < blk.instructions.size(); ++i) {
        auto lk = ParseRtlLoopNoteKind(blk.instructions[i]);
        if (!lk.has_value()) {
          continue;
        }
        if (*lk == RtlLoopNoteKind::kLoopBeg) {
          beg_idx = i;
          has_beg = true;
        } else if (*lk == RtlLoopNoteKind::kLoopEnd && has_beg) {
          blk.instructions.erase(blk.instructions.begin() + static_cast<ptrdiff_t>(i));
          blk.instructions.erase(blk.instructions.begin() + static_cast<ptrdiff_t>(beg_idx));
          blk.SyncRtlInsnsFromInstructions();
          did_loop_note = true;
          break;
        } else {
          has_beg = false;
        }
      }
      if (did_loop_note) {
        break;
      }
    }
  }
  if (!did_loop_note) {
    if (auto loc = PickSafeBlockAndPos(*cfg, rng); loc.has_value()) {
      const auto [b, pos] = *loc;
      RtlBasicBlock& blk = cfg->rpo_blocks[b];
      // Find a clean single-instruction span `[span_lo, span_hi)` to wrap.
      size_t span_lo = pos;
      if (span_lo >= blk.instructions.size() && !blk.instructions.empty()) {
        span_lo = blk.instructions.size() - 1;
      }
      if (span_lo < blk.instructions.size()) {
        auto pn = ParsePatternAndNotes(blk.instructions[span_lo]);
        if (pn.ok() && !IsBlockJumpOrTerminator(pn->pattern) && pn->pattern.op != RtlOp::kUse &&
            pn->pattern.op != RtlOp::kNote && pn->pattern.op != RtlOp::kCodeLabel &&
            !ParseRtlLoopNoteKind(blk.instructions[span_lo]).has_value()) {
          RtlInsn end_note =
              MakeRtlInsn(std::string(RtlLoopNoteKindToSexpr(RtlLoopNoteKind::kLoopEnd)));
          RtlInsn beg_note =
              MakeRtlInsn(std::string(RtlLoopNoteKindToSexpr(RtlLoopNoteKind::kLoopBeg)));
          InsertInsnsAt(&blk, span_lo + 1, absl::MakeConstSpan(&end_note, 1));
          InsertInsnsAt(&blk, span_lo, absl::MakeConstSpan(&beg_note, 1));
          did_loop_note = true;
        }
      }
    }
  }

  if (mutated || did_loop_note) {
    RefreshStage5Liveness(cfg, profile);
    return true;
  }
  return false;
}

// `M5_6_OptAndExpensiveOptsSweep`: sweep `-O0`, `-O1`
// (`!flag_expensive_optimizations`), `-O2`, `-O3`, `-mips1`, `-mips2`, and
// R4000 variants while respecting `mips.md` ISA/CPU/opt guards.
bool ApplyMutationM56(RtlControlFlowGraph* cfg, CompilationProfile* profile, std::mt19937_64* rng) {
  const CfgGatedOps gated = ScanCfgGatedOps(*cfg);
  const std::vector<CompilationProfile> all_profiles = {
      {.optimize_level = 0, .c_flags = {"-O0"}},
      {.optimize_level = 1, .c_flags = {"-O1"}},
      {.optimize_level = 2, .c_flags = {"-O2"}},
      {.optimize_level = 3, .c_flags = {"-O3"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips2"}},
      {.optimize_level = 0, .c_flags = {"-O0", "-mips2", "-mcpu=r4000"}},
      {.optimize_level = 1, .c_flags = {"-O1", "-mips2", "-mcpu=r4000"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}},
      {.optimize_level = 3, .c_flags = {"-O3", "-mips2", "-mcpu=r4000"}},
  };
  std::vector<CompilationProfile> legal;
  for (const CompilationProfile& cand : all_profiles) {
    if (cand == *profile) {
      continue;
    }
    if (gated.has_opt_divmod && cand.optimize_level == 0) {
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
    // Mirrors `config/mips/mips.c:3195-3254` (`override_options`): `mips_cpu ==
    // PROCESSOR_R4000` only when `-mcpu=r4000` (or `-mips3`) is selected.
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
  *profile = legal[(*rng)() % legal.size()];
  profile->gp_symbol_sizes = prev.gp_symbol_sizes;
  RefreshStage5Liveness(cfg, *profile);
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
  std::mt19937_64 rng(kStage5Salt ^ (static_cast<uint64_t>(plan.seed) * 0x9E3779B97F4A7C15ULL));

  for (MutationFamily fam : plan.families) {
    bool did = false;
    switch (fam) {
      case MutationFamily::kM51RegCopyChainOpt1AndOpt2:
        did = ApplyMutationM51(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM52RegEquivInitUseSubst:
        did = ApplyMutationM52(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM53LocalPressureAndCoalesce:
        did = ApplyMutationM53(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM54ScratchAndClobberInjection:
        did = ApplyMutationM54(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM55PseudoRenameAndLoopDepth:
        did = ApplyMutationM55(&out.mutated_cfg, out.mutated_profile, &rng);
        break;
      case MutationFamily::kM56OptAndExpensiveOptsSweep:
        did = ApplyMutationM56(&out.mutated_cfg, &out.mutated_profile, &rng);
        break;
    }
    if (did) {
      out.applied_families.push_back(fam);
    }
  }
  return out;
}

// =============================================================================
// 5. Oracles F4-A (Forward `local_alloc_model` Parity + Per-Subfunction
//    Right-Inverse), F4-B (Whole-Stage `VerifyLocalAllocStageRightInverse`),
//    and F4-C (`GreedyShrinkRtlCfg`)
// =============================================================================

struct OracleFailure {
  bool failed = false;
  std::string oracle_name;
  std::string detail;
};

// Pure-forward `local_alloc_model` runner (zero target `reg_renumber` peeking!).
absl::btree_map<int, int> RunPureForwardLocalAllocModel(const RtlControlFlowGraph& pre_block_cfg,
                                                        const CompilationProfile& profile) {
  RtlControlFlowGraph out = pre_block_cfg;
  out.sideband.reg_renumber.clear();
  RtlControlFlowGraph liveness_cfg = pre_block_cfg;
  liveness_cfg.sideband.reg_renumber.clear();
  ReconstructRtlLiveness(&liveness_cfg, profile,
                         {.reload_completed = false,
                          .update_reg_notes = true,
                          .preserve_phantom_pseudos = true,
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

  absl::btree_map<int, int> predicted;
  for (size_t b = 0; b < out.rpo_blocks.size(); ++b) {
    std::optional<LocalBlockAllocModel> model = BuildSingleBlockLocalAllocModel(
        b, &out, liveness_cfg, mips_cfg, summary.live_at_any_block_start, summary.pseudo_summaries,
        summary.pseudo_modes, summary.float_pseudo_reg_classes,
        /*bump_caller_saves_refs=*/false);
    if (!model.has_value()) {
      continue;
    }
    absl::btree_map<int, int> sim_hr;
    SimulateLocalBlockAlloc(*model, /*custom_pass2_order=*/nullptr, &sim_hr);
    for (const auto& [p, hr] : sim_hr) {
      if (hr >= 0) {
        predicted[p] = hr;
      }
    }
  }
  return predicted;
}

RtlControlFlowGraph RunGccForwardLocalAllocStage(const RtlControlFlowGraph& pre_cfg,
                                                 const CompilationProfile& profile, GccContext* ctx,
                                                 FunctionHooks* hooks,
                                                 const FuzzStage5InverseProvider& provider) {
  ctx->BeginFunction("fuzz_stage5_fwd_stage");
  hooks->ApplyCompilationProfile(profile);
  regclass_init();
  const RightInverseVerifier verifier(ctx, hooks, &provider);
  RtlControlFlowGraph gcc_out;
  const bool run_opt = (profile.optimize_level > 0);
  (void)verifier.VerifyRtlPassRightInverse(
      pre_cfg, [](const RtlControlFlowGraph& x) { return x; },
      [run_opt, &gcc_out](GccContext* c, FunctionHooks* h) {
        if (run_opt) {
          h->RunLocalAlloc();
        }
        gcc_out = c->DematerializeToCfg(c->GetInsns(), RtlPassKind::kLreg);
      },
      RtlPassKind::kLreg);
  return gcc_out;
}

OracleFailure EvaluateStage5Oracles(const RtlControlFlowGraph& y_prime,
                                    const CompilationProfile& profile, GccContext* ctx,
                                    FunctionHooks* hooks,
                                    const FuzzStage5InverseProvider& provider) {
  // 1. Construct guaranteed in-image post-`update_equiv_regs` and post-`block_alloc`
  //    targets via real in-process GCC 2.7.2 hooks.
  ctx->BeginFunction("fuzz_stage5_equiv_fwd");
  hooks->ApplyCompilationProfile(profile);
  regclass_init();
  const SubfunctionBoundarySnapshot equiv_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kUpdateEquivRegs, y_prime, {}, profile.optimize_level, profile.c_flags,
      profile.gp_symbol_sizes);
  const RtlControlFlowGraph& equiv_cfg = equiv_snap.post_state;

  ctx->BeginFunction("fuzz_stage5_block_fwd");
  hooks->ApplyCompilationProfile(profile);
  regclass_init();
  const SubfunctionBoundarySnapshot block_snap = hooks->ExecuteSubfunctionBoundary(
      SubfunctionId::kBlockAlloc, equiv_cfg, {}, profile.optimize_level, profile.c_flags,
      profile.gp_symbol_sizes);
  const RtlControlFlowGraph& block_lreg_cfg = block_snap.post_state;

  // 2. Oracle F4-A (part 1): at `-O > 0`, pure-forward `local_alloc_model`
  //    (zero target peeking) must match real GCC `kBlockAlloc` `reg_renumber` exactly!
  if (profile.optimize_level > 0) {
    const absl::btree_map<int, int> predicted = RunPureForwardLocalAllocModel(equiv_cfg, profile);
    absl::btree_map<int, int> actual;
    for (const auto& [p, hr] : block_lreg_cfg.sideband.reg_renumber) {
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
              .oracle_name = "Oracle F4-A (Pure-Forward local_alloc_model Parity)",
              .detail = absl::StrCat("reg_renumber mismatch:", diffs, "\nequiv_cfg:\n",
                                     equiv_cfg.FormatSummary())};
    }
  }

  // 3. Oracle F4-A (part 2): per-subfunction right-inverse verification.
  {
    ctx->BeginFunction("fuzz_stage5_verify_equiv");
    hooks->ApplyCompilationProfile(profile);
    regclass_init();
    const RightInverseVerifier verifier(ctx, hooks, &provider);
    const RightInverseResult equiv_res = verifier.VerifyUpdateEquivRegsRightInverse(equiv_cfg);
    if (!equiv_res.matches) {
      return {.failed = true,
              .oracle_name = "Oracle F4-A (VerifyUpdateEquivRegsRightInverse)",
              .detail = equiv_res.diff_detail};
    }
  }
  {
    ctx->BeginFunction("fuzz_stage5_verify_block");
    hooks->ApplyCompilationProfile(profile);
    regclass_init();
    const RightInverseVerifier verifier(ctx, hooks, &provider);
    const RightInverseResult block_res = verifier.VerifyBlockAllocRightInverse(block_lreg_cfg);
    if (!block_res.matches) {
      return {.failed = true,
              .oracle_name = "Oracle F4-A (VerifyBlockAllocRightInverse)",
              .detail = block_res.diff_detail};
    }
  }

  // 4. Oracle F4-B: whole-stage `VerifyLocalAllocStageRightInverse` on
  //    `InvertPass05LregLocalAlloc(x', profile)`.
  const RtlControlFlowGraph stage_lreg_cfg =
      RunGccForwardLocalAllocStage(y_prime, profile, ctx, hooks, provider);
  const RtlControlFlowGraph lifted_sched = InvertPass05LregLocalAlloc(stage_lreg_cfg, profile);
  {
    ctx->BeginFunction("fuzz_stage5_verify_stage");
    hooks->ApplyCompilationProfile(profile);
    regclass_init();
    const RightInverseVerifier verifier(ctx, hooks, &provider);
    const RightInverseResult stage_res =
        verifier.VerifyLocalAllocStageRightInverse(stage_lreg_cfg, lifted_sched);
    if (!stage_res.matches) {
      return {.failed = true,
              .oracle_name = "Oracle F4-B (VerifyLocalAllocStageRightInverse)",
              .detail = stage_res.diff_detail};
    }
  }

  return {};
}

// =============================================================================
// 6. Test Fixtures & Entrypoints (`seed = 0..799` + 2 Mandatory Meta-Tests)
// =============================================================================

class Pass05LregLocalAllocFuzzTest : public ::testing::TestWithParam<int> {
 protected:
  static void SetUpTestSuite() {
    trace_ctx = new GccContext();
    trace_hooks = new FunctionHooks(trace_ctx);
    verify_ctx = new GccContext();
    verify_hooks = new FunctionHooks(verify_ctx);
    provider = new FuzzStage5InverseProvider();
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
  static FuzzStage5InverseProvider* provider;
};

GccContext* Pass05LregLocalAllocFuzzTest::trace_ctx = nullptr;
FunctionHooks* Pass05LregLocalAllocFuzzTest::trace_hooks = nullptr;
GccContext* Pass05LregLocalAllocFuzzTest::verify_ctx = nullptr;
FunctionHooks* Pass05LregLocalAllocFuzzTest::verify_hooks = nullptr;
FuzzStage5InverseProvider* Pass05LregLocalAllocFuzzTest::provider = nullptr;

TEST_P(Pass05LregLocalAllocFuzzTest, SeededStage5DifferentialAndRightInverseFuzz) {
  const int seed = GetParam();
  const SeedPlan plan = BuildSeedPlan(seed);
  const CachedStage5Seed& snap = GetCachedStage5Seed(plan.pool_idx, trace_ctx, trace_hooks);
  ASSERT_TRUE(snap.valid) << "Failed to capture Stage 5 seed snapshot for pool_idx="
                          << plan.pool_idx << " (" << snap.name << ")";

  const MutationOutcome outcome = ApplyMutationPlan(snap.sched_pre, snap.base_profile, plan);

  // Validate legality via real GCC `recog` before invoking oracles.
  verify_ctx->BeginFunction("fuzz_stage5_recog_check");
  verify_hooks->ApplyCompilationProfile(outcome.mutated_profile);
  regclass_init();
  verify_ctx->MaterializeFromCfg(outcome.mutated_cfg);
  std::string bad_insn;
  ASSERT_TRUE(verify_hooks->ValidateMaterializedInsnsRecognizable(&bad_insn))
      << "Illegal mutated RTL on seed=" << seed << " (" << snap.name << "): " << bad_insn
      << "\nCFG:\n"
      << outcome.mutated_cfg.FormatSummary();

  const OracleFailure fail = EvaluateStage5Oracles(outcome.mutated_cfg, outcome.mutated_profile,
                                                   verify_ctx, verify_hooks, *provider);
  if (fail.failed) {
    std::string fams_str;
    for (MutationFamily f : outcome.applied_families) {
      if (!fams_str.empty()) absl::StrAppend(&fams_str, "+");
      absl::StrAppend(&fams_str, MutationFamilyName(f));
    }
    const RtlControlFlowGraph shrunk = GreedyShrinkRtlCfg(
        outcome.mutated_cfg, outcome.mutated_profile, /*reload_completed=*/false,
        [&](const RtlControlFlowGraph& cand) {
          verify_ctx->BeginFunction("fuzz_stage5_shrink_check");
          verify_hooks->ApplyCompilationProfile(outcome.mutated_profile);
          regclass_init();
          verify_ctx->MaterializeFromCfg(cand);
          if (!verify_hooks->ValidateMaterializedInsnsRecognizable()) {
            return false;
          }
          const OracleFailure shrunk_fail = EvaluateStage5Oracles(
              cand, outcome.mutated_profile, verify_ctx, verify_hooks, *provider);
          return shrunk_fail.failed && shrunk_fail.oracle_name == fail.oracle_name;
        });
    FAIL() << fail.oracle_name << " FAILED on seed=" << seed << " (pool_idx=" << plan.pool_idx
           << ", name=" << snap.name << ", opt=" << outcome.mutated_profile.optimize_level
           << ", mutations=[" << fams_str << "])\nDetail:\n"
           << fail.detail << "\nShrunk reproducer (" << shrunk.TotalInsnCount() << " insns):\n"
           << shrunk.FormatSummary();
  }
}

INSTANTIATE_TEST_SUITE_P(Pass05LregLocalAllocFuzz800Seeds, Pass05LregLocalAllocFuzzTest,
                         ::testing::Range(0, kNumFuzzSeeds),
                         [](const ::testing::TestParamInfo<int>& info) {
                           return absl::StrFormat("Seed%04d", info.param);
                         });

// Meta-Test 1: proves all 20 clean-room micro-kernels, all 7 compilation profiles
// across the 150 stratified corpus snapshots, and all 6 mutation families
// (`M5_1..M5_6`) genuinely fire with non-vacuous mutations.
TEST(Pass05LregLocalAllocFuzzCoverageTest, ExercisesAllSeedPoolsProfilesAndMutationFamilies) {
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
    const CachedStage5Seed& mk = GetCachedStage5Seed(k, &ctx, &hooks);
    ASSERT_TRUE(mk.valid) << "Micro-kernel " << k << " (" << mk.name << ") invalid";
    EXPECT_GE(mk.sched_pre.TotalInsnCount(), 2u) << mk.name;
  }

  // Kernel 3 (`Mk04CrossBlockEquivConstDelete`) has a 2-block CFG at `-O2` so
  // all 6 mutation families (including cross-block `M5_2` and flag sweep `M5_6`)
  // produce real, `recog`-valid non-vacuous mutations.
  const CachedStage5Seed& mk4 = GetCachedStage5Seed(/*pool_idx=*/3, &ctx, &hooks);
  ASSERT_TRUE(mk4.valid);
  for (int f = 0; f < kNumMutationFamilies; ++f) {
    SeedPlan single_plan;
    single_plan.seed = 300 + f * 13;
    single_plan.pool_idx = 3;
    single_plan.families = {static_cast<MutationFamily>(f)};
    const MutationOutcome out = ApplyMutationPlan(mk4.sched_pre, mk4.base_profile, single_plan);
    const bool changed = (!out.applied_families.empty()) &&
                         (out.mutated_profile != mk4.base_profile ||
                          !out.mutated_cfg.CompareAgainst(mk4.sched_pre).MatchesExactly());
    EXPECT_TRUE(changed) << "Mutation family " << MutationFamilyName(static_cast<MutationFamily>(f))
                         << " was vacuous";

    ctx.BeginFunction("fuzz_stage5_meta_recog");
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
// shrinks a synthetic failing `.07.sched` CFG down to a minimal reproducer.
TEST(Pass05LregLocalAllocFuzzShrinkerTest, GreedyShrinkerReducesFailingInputToMinimalReproducer) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kSched;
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
  RefreshStage5Liveness(&cfg, prof);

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
