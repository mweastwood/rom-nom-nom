#include <algorithm>
#include <array>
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
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_split.h"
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
#include "lifter/invert_final_scan_insn.h"
#include "lifter/invert_function_prologue_epilogue.h"
#include "lifter/invert_gas_append_insn.h"
#include "lifter/invert_gas_macro.h"
#include "lifter/invert_gas_mips_ip.h"
#include "lifter/pass00_final_and_gas.h"
#include "lifter/rtl_cfg_utils.h"
#include "lifter/stage0_test_utils.h"

namespace rom_nom_nom::lifter {
namespace {

using ::rom_nom_nom::gcc_harness::FunctionCompilationTrace;
using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;
using ::rom_nom_nom::gcc_harness::PrologueEpilogueFrameSpec;
using ::rom_nom_nom::gcc_harness::RightInverseResult;
using ::rom_nom_nom::gcc_harness::RightInverseVerifier;
using ::rom_nom_nom::gcc_harness::SubfunctionInverseProvider;

constexpr int kNumFuzzSeeds = 600;
constexpr int kNumMicroSeeds = 150;
constexpr int kNumMicroKernels = 20;
constexpr int kNumStratifiedCorpusSeeds = 150;
constexpr uint64_t kStage0Salt = 0x57A6E0F400ULL;
constexpr int64_t kShrinkTriggerConst = 27183;
constexpr uint32_t kShrinkTriggerWord = 0x24826a2fu;  // addiu $2,$4,27183

class FuzzStage0InverseProvider final : public SubfunctionInverseProvider {
 public:
  void SetActiveProfile(const CompilationProfile& profile) { active_profile_ = profile; }

  std::string InvertGasMipsIp(uint32_t word_x) const override {
    return rom_nom_nom::InvertGasMipsIp(word_x);
  }

  std::string InvertGasMacro(absl::Span<const uint32_t> macro_words_x) const override {
    return rom_nom_nom::InvertGasMacro(macro_words_x);
  }

  std::vector<std::string> InvertGasAppendInsn(absl::Span<const uint32_t> words_x) const override {
    return rom_nom_nom::InvertGasAppendInsn(words_x, active_profile_.c_flags);
  }

  std::vector<std::string> InvertGasAppendInsn(
      absl::Span<const uint32_t> words_x, absl::Span<const std::string> c_flags) const override {
    return rom_nom_nom::InvertGasAppendInsn(words_x, c_flags);
  }

  std::string InvertFinalScanInsn(std::string_view asm_line_x) const override {
    return lifter::InvertFinalScanInsn(asm_line_x);
  }

  PrologueEpilogueFrameSpec InvertFunctionPrologueEpilogue(
      std::string_view asm_text_x) const override {
    const auto spec = lifter::InvertFunctionPrologueEpilogue(asm_text_x);
    return {
        .var_size = spec.var_size,
        .saved_gpr_mask = spec.saved_gpr_mask,
        .saved_fpr_mask = spec.saved_fpr_mask,
    };
  }

  RtlControlFlowGraph InvertFinalAndGasFunction(
      absl::Span<const uint32_t> machine_words_x) const override {
    return lifter::InvertFinalAndGasFunction(machine_words_x);
  }

  RtlControlFlowGraph InvertFinalAndGasFunction(const Stage0FunctionInput& input_x) const override {
    return lifter::InvertFinalAndGasFunction(input_x);
  }

 private:
  CompilationProfile active_profile_{.optimize_level = 2, .c_flags = {"-O2"}};
};

enum class MutationFamily : int {
  kM01InstConstRegPerturb = 0,
  kM02BranchAndDelaySlotPerturb = 1,
  kM03RelocAndAddendPerturb = 2,
  kM04GasFlagSweep = 3,
  kM05LinkedRomLayoutBake = 4,
  kM06PaddingAndPoolReorder = 5,
};

constexpr int kNumMutationFamilies = 6;

std::string_view MutationFamilyName(MutationFamily fam) {
  switch (fam) {
    case MutationFamily::kM01InstConstRegPerturb:
      return "M0_1_InstConstRegPerturb";
    case MutationFamily::kM02BranchAndDelaySlotPerturb:
      return "M0_2_BranchAndDelaySlotPerturb";
    case MutationFamily::kM03RelocAndAddendPerturb:
      return "M0_3_RelocAndAddendPerturb";
    case MutationFamily::kM04GasFlagSweep:
      return "M0_4_GasFlagSweep";
    case MutationFamily::kM05LinkedRomLayoutBake:
      return "M0_5_LinkedRomLayoutBake";
    case MutationFamily::kM06PaddingAndPoolReorder:
      return "M0_6_PaddingAndPoolReorder";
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
    if (f == "-O0") {
      return 0;
    }
    if (f == "-O1" || f == "-O") {
      return 1;
    }
    if (f == "-O2") {
      return 2;
    }
    if (f == "-O3") {
      return 3;
    }
  }
  return 2;
}

// =============================================================================
// 1. Seed Pool: 20 Clean-Room ANSI C89 Micro-Kernels + 150 Stratified Corpus
// =============================================================================

const std::vector<RoundTripTestCase>& GetSyntheticMicroKernels() {
  static const auto* const k_kernels = new std::vector<RoundTripTestCase>{
      // 01: 16/32-bit integer constants across GAS `li` macro cliffs.
      {
          .test_name = "Mk01GasConstCliffs",
          .function_name = "Mk01GasConstCliffs",
          .original_c = R"(
int Mk01GasConstCliffs(int x, int sel) {
  int v = 0;
  if (sel == 0) {
    v = x + 32767;
  } else if (sel == 1) {
    v = x ^ 0x12345678;
  } else if (sel == 2) {
    v = x - (-32768);
  } else {
    v = (x & 0xffff) | 0x12340000;
  }
  return v + (int)0x80008000u;
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"}},
      },
      // 02: Signed & unsigned division/remainder GAS macros (`M_DIV_3`/`M_REMU_3`).
      {
          .test_name = "Mk02DivRemMacros",
          .function_name = "Mk02DivRemMacros",
          .original_c = R"(
int Mk02DivRemMacros(int a, int b, unsigned int ua, unsigned int ub) {
  int q = a / b;
  int r = a % b;
  unsigned int uq = ua / ub;
  unsigned int ur = ua % ub;
  return q + r + (int)(uq ^ ur);
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"}},
      },
      // 03: Multi-callee `jal`, 6 outgoing args (`outgoing_args_size == 24`), saved GPRs.
      {
          .test_name = "Mk03MultiCalleeSixArgs",
          .function_name = "Mk03MultiCalleeSixArgs",
          .original_c = R"(
extern int ExtStage0Alpha(int);
extern int ExtStage0Beta(int, int, int, int, int, int);
int Mk03MultiCalleeSixArgs(int a, int b, int c) {
  int x = ExtStage0Alpha(a + b);
  int y = ExtStage0Beta(x, b, c, a + 1, b + 2, c + 3);
  return x + y + a - c;
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}},
      },
      // 04: Dense switch jump table (`.rodata` `addr_vec`).
      {
          .test_name = "Mk04SwitchJumpTable",
          .function_name = "Mk04SwitchJumpTable",
          .original_c = R"(
int Mk04SwitchJumpTable(int op, int x, int y) {
  switch (op) {
    case 0: return x + y;
    case 1: return x - y;
    case 2: return x ^ (y << 1);
    case 3: return (x & y) + 17;
    case 4: return (x | y) - 9;
    case 5: return x * 5 + y;
    default: return y ^ 0x55;
  }
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}},
      },
      // 05: Dual switch jump tables inside a loop (multi-JT ordering).
      {
          .test_name = "Mk05DualSwitchLoop",
          .function_name = "Mk05DualSwitchLoop",
          .original_c = R"(
extern int ExtStage0Step(int, int);
int Mk05DualSwitchLoop(int n, const int* ops, const int* vals) {
  int acc = 3;
  int i;
  for (i = 0; i < n; ++i) {
    switch (ops[i]) {
      case 0: acc += vals[i]; break;
      case 1: acc -= vals[i]; break;
      case 2: acc ^= vals[i]; break;
      case 3: acc = ExtStage0Step(acc, vals[i]); break;
      case 4: acc += 11; break;
      case 5: acc -= 13; break;
      default: acc += 1; break;
    }
    switch (vals[i] & 7) {
      case 0: acc += 20; break;
      case 1: acc -= 30; break;
      case 2: acc ^= 0x33; break;
      case 3: acc += 40; break;
      case 4: acc -= 50; break;
      case 5: acc = ExtStage0Step(vals[i], acc); break;
      default: break;
    }
  }
  return acc;
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"}},
      },
      // 06: `-G 8` small-data globals (`R_MIPS_GPREL16`) + large array (`HI16/LO16`).
      {
          .test_name = "Mk06GpSmallDataAndLargeArray",
          .function_name = "Mk06GpSmallDataAndLargeArray",
          .original_c = R"(
int g_mk06_word;
short g_mk06_half;
unsigned char g_mk06_byte;
extern int g_mk06_table[32];
int Mk06GpSmallDataAndLargeArray(int idx) {
  int k = idx & 31;
  g_mk06_word += (int)g_mk06_half + (int)g_mk06_byte;
  return g_mk06_table[k] + g_mk06_word;
}
)",
          .options = {.c_flags = {"-O2", "-G", "8", "-mips2", "-mcpu=r4000", "-Wa,-O1"}},
      },
      // 07: `-G 0` global struct fields & indexed arrays with addends (`%hi`/`%lo`).
      {
          .test_name = "Mk07GlobalStructAddends",
          .function_name = "Mk07GlobalStructAddends",
          .original_c = R"(
struct Mk07State {
  int head;
  int count;
  int flags;
  int sum;
  double scale;
};
extern struct Mk07State g_mk07_state;
extern int g_mk07_buf[16];
int Mk07GlobalStructAddends(int idx, int delta) {
  int v = g_mk07_state.count + g_mk07_state.flags + g_mk07_buf[idx & 15];
  g_mk07_state.sum = v + delta;
  return g_mk07_state.sum + (int)(g_mk07_state.scale * 2.5);
}
)",
          .options = {.c_flags = {"-O2", "-G", "0", "-mips2", "-mcpu=r4000", "-Wa,-O2"}},
      },
      // 08: Single & double FP constant pools (`.lit4`/`.lit8`/`.rdata`) + saved `$f20`.
      {
          .test_name = "Mk08FpPoolsAndSavedFpr",
          .function_name = "Mk08FpPoolsAndSavedFpr",
          .original_c = R"(
extern double ExtStage0Fp(double);
double Mk08FpPoolsAndSavedFpr(double x, float y, int flag) {
  double a = x * 3.141592653589793 + (double)(y * 1.25f + 0.5f);
  double b = a + 2.718281828459045;
  double r = ExtStage0Fp(a);
  if (flag != 0) {
    return r + b;
  }
  return r - b * 1.414213562373095;
}
)",
          .options = {.c_flags = {"-O2", "-G", "8", "-mips2", "-mcpu=r4000", "-Wa,-g"}},
      },
      // 09: `-mips1` FP `trunc.w.s`/`trunc.w.d` (`M_TRUNCWS`/`M_TRUNCWD`) & paired `lwc1`/`swc1`.
      {
          .test_name = "Mk09Mips1TruncAndPairedDouble",
          .function_name = "Mk09Mips1TruncAndPairedDouble",
          .original_c = R"(
int Mk09Mips1TruncAndPairedDouble(const double* in, double* out, float f) {
  double d = in[0] + in[1] * 1.5;
  out[0] = d;
  return (int)d + (int)(f * 3.5f);
}
)",
          .options = {.c_flags = {"-O2", "-mips1", "-Wa,-O2"}},
      },
      // 10: `-mips2` annulled branch-likely (`insn/u`) + filled/unfilled delay slots.
      {
          .test_name = "Mk10AnnulledBranchLikely",
          .function_name = "Mk10AnnulledBranchLikely",
          .original_c = R"(
int Mk10AnnulledBranchLikely(const int* p, int cond, int alt) {
  int acc = alt + 3;
  if (cond != 0) {
    acc = p[0] + p[1] + 5;
  }
  if (cond > 4) {
    acc ^= p[2];
  }
  return acc;
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"}},
      },
      // 11: `-O0` unoptimized stack locals + volatile store + call (`reconstruct_o0_final_scan`).
      {
          .test_name = "Mk11O0LocalsAndCall",
          .function_name = "Mk11O0LocalsAndCall",
          .original_c = R"(
extern int ExtStage0O0(int);
int Mk11O0LocalsAndCall(int a, int b) {
  int lx = a + 7;
  int ly = b * 3;
  int r = ExtStage0O0(lx);
  volatile int sink = r + ly;
  return r + ly + (sink & 1);
}
)",
          .options = {.c_flags = {"-O0", "-mips2", "-mcpu=r4000", "-Wa,-g"}},
      },
      // 12: `-O1` loop + branches (no `sched2`).
      {
          .test_name = "Mk12O1LoopBranches",
          .function_name = "Mk12O1LoopBranches",
          .original_c = R"(
int Mk12O1LoopBranches(const int* arr, int n, int lim) {
  int sum = 0;
  int i;
  for (i = 0; i < n; ++i) {
    int v = arr[i];
    if (v > lim) {
      sum += v;
    } else {
      sum -= 1;
    }
  }
  return sum;
}
)",
          .options = {.c_flags = {"-O1", "-mips2", "-mcpu=r4000", "-Wa,-O1"}},
      },
      // 13: 64-bit `long long` (`DImode`) arithmetic (`adddi3`/`subdi3`/`ashldi3`/`muldi3`).
      {
          .test_name = "Mk13LongLongDiIdioms",
          .function_name = "Mk13LongLongDiIdioms",
          .original_c = R"(
long long Mk13LongLongDiIdioms(long long a, long long b, int c) {
  long long s = (a + b) ^ ((long long)c << 3);
  long long p = a * b;
  return (s - p) + (long long)(unsigned int)c;
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"}},
      },
      // 14: Struct block copy (`movstrsi_internal` + delay-slot split).
      {
          .test_name = "Mk14StructBlockCopy",
          .function_name = "Mk14StructBlockCopy",
          .original_c = R"(
struct Mk14Chunk {
  int a, b, c, d, e, f;
};
void Mk14StructBlockCopy(struct Mk14Chunk* dst, const struct Mk14Chunk* src) {
  *dst = *src;
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"}},
      },
      // 15: Byte/halfword signed & unsigned memory loads & stores (`-mips1 -Wa,-g`).
      {
          .test_name = "Mk15SubwordMemOps",
          .function_name = "Mk15SubwordMemOps",
          .original_c = R"(
int Mk15SubwordMemOps(signed char* sb, unsigned char* ub, short* sh, unsigned short* uh) {
  int v = (int)sb[0] + (int)ub[1] + (int)sh[2] + (int)uh[3];
  sb[1] = (signed char)v;
  sh[0] = (short)(v >> 2);
  return v;
}
)",
          .options = {.c_flags = {"-O2", "-mips1", "-Wa,-g"}},
      },
      // 16: `-mcpu=r4600` FP compare/branch + `cvt.s.w` + `mflo` hazards.
      {
          .test_name = "Mk16R4600FpCompareAndHazards",
          .function_name = "Mk16R4600FpCompareAndHazards",
          .original_c = R"(
float Mk16R4600FpCompareAndHazards(int a, int b, float x, float y) {
  float fa = (float)(a * b);
  if (fa < x) {
    return fa + y;
  }
  return x - y * 2.0f;
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4600", "-Wa,-O2"}},
      },
      // 17: Leaf with multiple early returns & shared epilogue jumps.
      {
          .test_name = "Mk17MultiEarlyReturnLeaf",
          .function_name = "Mk17MultiEarlyReturnLeaf",
          .original_c = R"(
int Mk17MultiEarlyReturnLeaf(const int* p, int k, int b) {
  if (k < 0) return -1;
  if (k == 0) return p[0] + b;
  if (k == 1) return p[1] - b;
  if (k == 2) return p[2] ^ 0x1234;
  return (p[0] + p[3]) ^ k;
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"}},
      },
      // 18: Indirect call via function pointer (`jalr`).
      {
          .test_name = "Mk18IndirectCallJalr",
          .function_name = "Mk18IndirectCallJalr",
          .original_c = R"(
typedef int (*Mk18Fn)(int, int);
int Mk18IndirectCallJalr(Mk18Fn fn, int a, int b) {
  int r = fn(a + 1, b - 1);
  return r + fn(b, a);
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-g"}},
      },
      // 19: Stack local array + callee-saved frame.
      {
          .test_name = "Mk19LocalArrayStackFrame",
          .function_name = "Mk19LocalArrayStackFrame",
          .original_c = R"(
extern void ExtStage0Fill(int*, int);
int Mk19LocalArrayStackFrame(int n, int seed) {
  int buf[16];
  int i;
  int acc = seed;
  ExtStage0Fill(buf, 16);
  for (i = 0; i < (n & 15); ++i) {
    acc = (acc * 3) ^ buf[i];
  }
  return acc;
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"}},
      },
      // 20: Volatile MMIO spin/read loop + shifts & bitfields.
      {
          .test_name = "Mk20VolatileMmioAndBitops",
          .function_name = "Mk20VolatileMmioAndBitops",
          .original_c = R"(
unsigned int Mk20VolatileMmioAndBitops(volatile unsigned int* reg, unsigned int mask, int n) {
  unsigned int acc = 0u;
  int i;
  for (i = 0; i < n; ++i) {
    unsigned int s = *reg;
    if ((s & mask) != 0u) {
      acc |= ((s >> 4) & 0xffu) << (i & 7);
    }
  }
  return acc;
}
)",
          .options = {.c_flags = {"-O2", "-mips2", "-mcpu=r4000", "-Wa,-O2"}},
      },
  };
  return *k_kernels;
}

const std::vector<size_t>& GetCachedStratifiedCorpusIndices() {
  static const auto* const k_indices =
      new std::vector<size_t>(GetStratifiedCorpusCaseIndices(kNumStratifiedCorpusSeeds));
  return *k_indices;
}

struct CachedStage0Seed {
  bool valid = false;
  std::string name;
  RtlControlFlowGraph dbr_cfg;
  CompilationProfile base_profile;
  Stage0FunctionInput base_stage0;
};

const CachedStage0Seed& GetCachedStage0Seed(int pool_idx, GccContext* ctx, FunctionHooks* hooks) {
  static auto* const k_cache = new absl::btree_map<int, CachedStage0Seed>();
  if (auto it = k_cache->find(pool_idx); it != k_cache->end()) {
    return it->second;
  }

  CachedStage0Seed entry;
  if (pool_idx < kNumMicroKernels) {
    const RoundTripTestCase& mk = GetSyntheticMicroKernels()[static_cast<size_t>(pool_idx)];
    entry.name = mk.test_name;
    const FunctionCompilationTrace trace = hooks->TraceForwardCompilation(
        mk.original_c, mk.function_name, mk.options.c_flags, mk.test_name);
    if (auto it = trace.pass_snapshots.find(RtlPassKind::kDbr);
        it != trace.pass_snapshots.end() && !it->second.rpo_blocks.empty() &&
        !trace.stage0_input.machine_words.empty()) {
      entry.dbr_cfg = it->second;
      entry.base_profile = trace.stage0_input.profile;
      entry.base_profile.optimize_level = OptLevelFromFlags(mk.options.c_flags);
      entry.base_stage0 = trace.stage0_input;
      entry.valid = true;
    }
  } else {
    const size_t corpus_slot = static_cast<size_t>(pool_idx - kNumMicroKernels);
    const size_t tc_idx = GetCachedStratifiedCorpusIndices()[corpus_slot];
    const RoundTripTestCase& tc = GetSharedRoundTripTestCases()[tc_idx];
    entry.name = tc.test_name;
    const auto trace_or = gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
    if (trace_or.ok()) {
      const FunctionCompilationTrace& trace = **trace_or;
      if (auto it = trace.pass_snapshots.find(RtlPassKind::kDbr);
          it != trace.pass_snapshots.end() && !it->second.rpo_blocks.empty() &&
          !trace.stage0_input.machine_words.empty()) {
        entry.dbr_cfg = it->second;
        entry.base_profile = trace.stage0_input.profile;
        entry.base_profile.optimize_level = OptLevelFromFlags(tc.options.c_flags);
        entry.base_stage0 = trace.stage0_input;
        entry.valid = true;
      }
    }
  }
  (void)ctx;
  return (*k_cache)[pool_idx] = std::move(entry);
}

struct SeedPlan {
  int seed = 0;
  int pool_idx = 0;
  std::vector<MutationFamily> families;
};

SeedPlan BuildSeedPlan(int seed) {
  SeedPlan plan;
  plan.seed = seed;
  if (seed < kNumMicroSeeds) {
    plan.pool_idx = seed % kNumMicroKernels;
  } else {
    plan.pool_idx = kNumMicroKernels + ((seed - kNumMicroSeeds) % kNumStratifiedCorpusSeeds);
  }
  std::mt19937_64 rng(kStage0Salt ^ (static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ULL));
  const MutationFamily primary = static_cast<MutationFamily>(seed % kNumMutationFamilies);
  plan.families.push_back(primary);
  if ((rng() % 3) != 0) {
    MutationFamily secondary = static_cast<MutationFamily>(
        (static_cast<int>(primary) + 1 + (rng() % 5)) % kNumMutationFamilies);
    if (secondary != primary) {
      plan.families.push_back(secondary);
    }
  }
  // Run profile/CFG mutations before linked-ROM layout and padding/pool mutations.
  std::sort(plan.families.begin(), plan.families.end(), [](MutationFamily a, MutationFamily b) {
    auto rank = [](MutationFamily f) {
      switch (f) {
        case MutationFamily::kM04GasFlagSweep:
          return 0;
        case MutationFamily::kM01InstConstRegPerturb:
          return 1;
        case MutationFamily::kM02BranchAndDelaySlotPerturb:
          return 2;
        case MutationFamily::kM03RelocAndAddendPerturb:
          return 3;
        case MutationFamily::kM05LinkedRomLayoutBake:
          return 4;
        case MutationFamily::kM06PaddingAndPoolReorder:
          return 5;
      }
      return 6;
    };
    return rank(a) < rank(b);
  });
  return plan;
}

// =============================================================================
// 2. Stage 0 CFG Inspection & Legality Helpers
// =============================================================================

bool IsBranchOrReturnExpr(const RtlExpr& pat) {
  if (pat.op == RtlOp::kSequence) {
    return true;
  }
  if (pat.op == RtlOp::kReturn) {
    return true;
  }
  if (pat.IsSet() && pat.SetDest().op == RtlOp::kPc) {
    return true;
  }
  if (pat.op == RtlOp::kParallel && !pat.children.empty()) {
    return IsBranchOrReturnExpr(pat.children[0]);
  }
  return false;
}

bool IsStackOrFrameTouch(const RtlExpr& pat) {
  bool touches = false;
  pat.Visit([&](const RtlExpr& n) {
    if (!touches && n.IsHardReg() &&
        (n.RegNo() == 29 || n.RegNo() == 30 || n.RegNo() == 31 || n.RegNo() == 28)) {
      touches = true;
    }
  });
  return touches;
}

bool HasMips2OnlyFeatureInCfg(const RtlControlFlowGraph& cfg) {
  for (const RtlBasicBlock& blk : cfg.rpo_blocks) {
    for (const std::string& raw : blk.instructions) {
      const auto parsed = ParsePatternAndNotes(raw);
      if (!parsed.ok()) {
        continue;
      }
      bool needs_mips2 = false;
      const RtlExpr& p = parsed->pattern;
      if ((p.op == RtlOp::kJumpInsn && p.flags.unchanging) ||
          (p.op == RtlOp::kSequence && p.children.size() >= 2 &&
           (p.children[0].flags.unchanging || p.children[1].flags.unchanging))) {
        needs_mips2 = true;
      }
      p.Visit([&](const RtlExpr& n) {
        if (needs_mips2) {
          return;
        }
        if (n.op == RtlOp::kSqrt || n.op == RtlOp::kFix || n.op == RtlOp::kUnsignedFix) {
          needs_mips2 = true;
        }
      });
      if (needs_mips2) {
        return true;
      }
    }
  }
  return false;
}

bool IsCfgRecognizableUnderProfile(const RtlControlFlowGraph& cfg,
                                   const CompilationProfile& profile, GccContext* ctx,
                                   FunctionHooks* hooks) {
  ctx->BeginFunction("fuzz_stage0_recog");
  hooks->ApplyCompilationProfile(profile);
  regclass_init();
  ctx->MaterializeFromCfg(cfg);
  return hooks->ValidateMaterializedInsnsRecognizable();
}

size_t FindSafeInsertionPos(const RtlBasicBlock& blk, bool is_entry) {
  const size_t n = blk.instructions.size();
  size_t lo = 0;
  if (is_entry) {
    for (size_t i = 0; i < n; ++i) {
      const auto parsed = ParsePatternAndNotes(blk.instructions[i]);
      if (!parsed.ok()) {
        break;
      }
      if (IsBranchOrReturnExpr(parsed->pattern) || IsCallPattern(parsed->pattern)) {
        break;
      }
      if (IsStackOrFrameTouch(parsed->pattern)) {
        lo = i + 1;
      }
    }
  }
  size_t hi = n;
  while (hi > lo) {
    const auto parsed = ParsePatternAndNotes(blk.instructions[hi - 1]);
    if (!parsed.ok()) {
      break;
    }
    const RtlExpr& p = parsed->pattern;
    if (IsBranchOrReturnExpr(p) || p.op == RtlOp::kUse || p.op == RtlOp::kClobber ||
        IsStackOrFrameTouch(p)) {
      --hi;
      continue;
    }
    break;
  }
  return hi;
}

void CanonicalizeCfgBlockLinks(RtlControlFlowGraph* cfg) {
  const size_t n = cfg->rpo_blocks.size();
  for (size_t b = 0; b < n; ++b) {
    cfg->rpo_blocks[b].id = static_cast<uint32_t>(b);
    cfg->rpo_blocks[b].predecessors.clear();
    if (cfg->rpo_blocks[b].rtl_insns.size() != cfg->rpo_blocks[b].instructions.size()) {
      cfg->rpo_blocks[b].SyncRtlInsnsFromInstructions();
    }
  }
  for (size_t b = 0; b < n; ++b) {
    for (size_t s : cfg->rpo_blocks[b].successors) {
      if (s < n) {
        auto& preds = cfg->rpo_blocks[s].predecessors;
        if (std::find(preds.begin(), preds.end(), b) == preds.end()) {
          preds.push_back(b);
        }
      }
    }
  }
}

bool HasNegativeRelocAddend(const Stage0FunctionInput& input) {
  for (const Stage0Relocation& rel : input.relocations) {
    if (rel.addend < 0) {
      return true;
    }
  }
  return false;
}

// =============================================================================
// 3. Six Mutation Families (`M0_1` .. `M0_6`)
// =============================================================================

constexpr std::array<int64_t, 10> kGasConstCliffs = {
    0, 1, -1, 32767, -32768, 32768, 65535, 0x12340000, 0x12345678, -2147450880,
};

bool MutateM01InstConstRegPerturb(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                  std::mt19937_64* rng, GccContext* ctx, FunctionHooks* hooks) {
  bool mutated = false;
  const uint64_t mode = (*rng)() % 3;

  // Sub-mode 0: Perturb an eligible `const_int` immediate across GAS `li` macro cliffs.
  if (mode == 0) {
    std::vector<std::pair<size_t, size_t>> const_sites;
    for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
      const RtlBasicBlock& blk = cfg->rpo_blocks[b];
      const size_t start = (b == 0) ? FindSafeInsertionPos(blk, /*is_entry=*/true) : 0;
      const size_t scan_lo = (b == 0) ? std::min(start, blk.instructions.size()) : 0;
      for (size_t i = 0; i < blk.instructions.size(); ++i) {
        auto parsed = ParsePatternAndNotes(blk.instructions[i]);
        if (!parsed.ok()) {
          continue;
        }
        if (b == 0 && i < scan_lo && IsStackOrFrameTouch(parsed->pattern)) {
          continue;
        }
        if (!parsed->pattern.IsSet() || !parsed->pattern.SetDest().IsHardReg() ||
            parsed->pattern.SetDest().mode != RtlMachineMode::kSi ||
            !parsed->pattern.SetSrc().IsConstInt()) {
          continue;
        }
        const int r = parsed->pattern.SetDest().RegNo();
        if (r < 2 || r > 25 || r == 12 || r == 13) {
          continue;
        }
        const_sites.emplace_back(b, i);
      }
    }
    if (!const_sites.empty()) {
      const auto [b, i] = const_sites[static_cast<size_t>((*rng)() % const_sites.size())];
      RtlControlFlowGraph cand = *cfg;
      auto parsed = ParsePatternAndNotes(cand.rpo_blocks[b].instructions[i]);
      if (parsed.ok()) {
        const int64_t old_val = parsed->pattern.SetSrc().int_val;
        int64_t new_val = kGasConstCliffs[static_cast<size_t>((*rng)() % kGasConstCliffs.size())];
        if (new_val == old_val) {
          new_val = (old_val == 0x12345678) ? 32768 : 0x12345678;
        }
        parsed->pattern.children[1].int_val = new_val;
        // Strip stale `REG_EQUAL`/`REG_EQUIV` note that may mention the old constant.
        std::vector<RtlRegNote> kept_notes;
        for (RtlRegNote& rn : parsed->reg_notes) {
          if (rn.kind != RtlMachineMode::kRegEqual && rn.kind != RtlMachineMode::kRegEquiv) {
            kept_notes.push_back(std::move(rn));
          }
        }
        parsed->reg_notes = std::move(kept_notes);
        const std::string updated = FormatPn(*parsed);
        cand.rpo_blocks[b].instructions[i] = updated;
        if (i < cand.rpo_blocks[b].rtl_insns.size()) {
          cand.rpo_blocks[b].rtl_insns[i].canonical_pattern = updated;
        }
        if (IsCfgRecognizableUnderProfile(cand, profile, ctx, hooks)) {
          *cfg = std::move(cand);
          mutated = true;
        }
      }
    }
  }

  // Sub-mode 1: Alpha-rename free scratch GPRs/FPRs in the post-reload CFG.
  if (!mutated && mode == 1) {
    RtlControlFlowGraph cand = *cfg;
    if (ApplyPostReloadHardRegAlphaRename(&cand, profile, rng) &&
        IsCfgRecognizableUnderProfile(cand, profile, ctx, hooks)) {
      *cfg = std::move(cand);
      mutated = true;
    }
  }

  // Sub-mode 2 (and guaranteed fallback): Inject legal ALU/shift/const-cliff insns on a free
  // caller-saved scratch GPR (plus FP add if a free FPR pair exists).
  if (!mutated) {
    const absl::btree_set<int> used = CollectAllUsedHardRegsInCfg(*cfg, profile);
    const std::vector<int> free_gprs = PickFreeCallerSavedGprs(used, 2);
    if (!free_gprs.empty() && !cfg->rpo_blocks.empty()) {
      const int t0 = free_gprs[0];
      const std::string t0_atom = FormatRegAtom(RtlMachineMode::kSi, t0);
      const int64_t cliff = kGasConstCliffs[static_cast<size_t>((*rng)() % kGasConstCliffs.size())];
      std::vector<RtlInsn> injected;
      injected.push_back(MakeRtlInsn(absl::StrCat("(set ", t0_atom, " (const_int ", cliff, "))")));
      injected.push_back(
          MakeRtlInsn(absl::StrCat("(set ", t0_atom, " (ashift:SI ", t0_atom, " (const_int 3)))")));
      if (free_gprs.size() >= 2) {
        const std::string t1_atom = FormatRegAtom(RtlMachineMode::kSi, free_gprs[1]);
        injected.push_back(
            MakeRtlInsn(absl::StrCat("(set ", t1_atom, " (plus:SI ", t0_atom, " (const_int 7)))")));
      }
      const size_t pos = FindSafeInsertionPos(cfg->rpo_blocks[0], /*is_entry=*/true);
      RtlControlFlowGraph cand = *cfg;
      InsertInsnsAt(&cand.rpo_blocks[0], pos, injected);
      if (IsCfgRecognizableUnderProfile(cand, profile, ctx, hooks)) {
        *cfg = std::move(cand);
        mutated = true;
      }
    }
  }

  return mutated;
}

std::optional<RtlOp> FlipBranchCompareOp(RtlOp op, bool rhs_is_zero) {
  switch (op) {
    case RtlOp::kEq:
      return RtlOp::kNe;
    case RtlOp::kNe:
      return RtlOp::kEq;
    case RtlOp::kLt:
      return rhs_is_zero ? std::optional<RtlOp>(RtlOp::kGe) : std::nullopt;
    case RtlOp::kGe:
      return rhs_is_zero ? std::optional<RtlOp>(RtlOp::kLt) : std::nullopt;
    case RtlOp::kLe:
      return rhs_is_zero ? std::optional<RtlOp>(RtlOp::kGt) : std::nullopt;
    case RtlOp::kGt:
      return rhs_is_zero ? std::optional<RtlOp>(RtlOp::kLe) : std::nullopt;
    default:
      return std::nullopt;
  }
}

bool MutateM02BranchAndDelaySlotPerturb(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                        std::mt19937_64* rng, GccContext* ctx,
                                        FunctionHooks* hooks) {
  const ParsedCompilerFlags flags = ParseEffectiveFlags(profile);
  bool mutated = false;

  // Sub-mode A: Flip conditional branch polarity (`eq`<->`ne`, `lt`<->`ge`, `le`<->`gt`)
  // or toggle `insn/u` annulled delay slot on `-mips2` conditional `SEQUENCE` branches.
  std::vector<size_t> cond_blocks;
  std::vector<size_t> seq_cond_blocks;
  for (size_t b = 0; b < cfg->rpo_blocks.size(); ++b) {
    const RtlBasicBlock& blk = cfg->rpo_blocks[b];
    if (blk.instructions.empty() || !blk.addr_vec_targets.empty()) {
      continue;
    }
    const auto parsed = ParsePatternAndNotes(blk.instructions.back());
    if (!parsed.ok()) {
      continue;
    }
    const RtlExpr& p = parsed->pattern;
    if (p.IsSet() && p.SetDest().op == RtlOp::kPc && p.SetSrc().op == RtlOp::kIfThenElse &&
        p.SetSrc().children.size() == 3) {
      const RtlExpr& cmp = p.SetSrc().children[0];
      if (cmp.children.size() == 2 && cmp.children[0].IsHardReg() && cmp.children[0].RegNo() < 32) {
        const bool rhs_zero = cmp.children[1].IsConstInt() && cmp.children[1].int_val == 0;
        if (FlipBranchCompareOp(cmp.op, rhs_zero).has_value()) {
          cond_blocks.push_back(b);
        }
      }
    } else if (p.op == RtlOp::kSequence && p.children.size() == 2 &&
               p.children[0].op == RtlOp::kJumpInsn && !p.children[0].children.empty() &&
               p.children[1].op == RtlOp::kInsn && !p.children[1].children.empty()) {
      const RtlExpr& jpat = p.children[0].children[0];
      if (jpat.IsSet() && jpat.SetDest().op == RtlOp::kPc &&
          jpat.SetSrc().op == RtlOp::kIfThenElse && jpat.SetSrc().children.size() == 3) {
        seq_cond_blocks.push_back(b);
      }
    }
  }

  const uint64_t choice = (*rng)() % 3;
  if (choice == 0 && !seq_cond_blocks.empty() && flags.mips_isa >= 2) {
    // Toggle `jump_insn/u` + `insn/s` (`INSN_ANNULLED_BRANCH_P` / `INSN_FROM_TARGET_P`)
    // on a conditional `SEQUENCE` branch (`beq`<->`beql`, `bne`<->`bnel`).
    const size_t b = seq_cond_blocks[static_cast<size_t>((*rng)() % seq_cond_blocks.size())];
    RtlControlFlowGraph cand = *cfg;
    auto parsed = ParsePatternAndNotes(cand.rpo_blocks[b].instructions.back());
    if (parsed.ok() && parsed->pattern.op == RtlOp::kSequence &&
        parsed->pattern.children.size() == 2) {
      const bool next_annul = !parsed->pattern.children[0].flags.unchanging;
      parsed->pattern.children[0].flags.unchanging = next_annul;
      parsed->pattern.children[1].flags.in_struct = next_annul;
      const std::string updated = FormatPn(*parsed);
      cand.rpo_blocks[b].instructions.back() = updated;
      cand.rpo_blocks[b].rtl_insns.back().canonical_pattern = updated;
      if (IsCfgRecognizableUnderProfile(cand, profile, ctx, hooks)) {
        *cfg = std::move(cand);
        mutated = true;
      }
    }
  }

  if (!mutated && choice <= 1 && !cond_blocks.empty()) {
    // Flip conditional branch polarity (`beq`<->`bne`, `bltz`<->`bgez`, `blez`<->`bgtz`).
    const size_t b = cond_blocks[static_cast<size_t>((*rng)() % cond_blocks.size())];
    RtlControlFlowGraph cand = *cfg;
    auto parsed = ParsePatternAndNotes(cand.rpo_blocks[b].instructions.back());
    if (parsed.ok()) {
      RtlExpr& cmp = parsed->pattern.children[1].children[0];
      const bool rhs_zero = cmp.children[1].IsConstInt() && cmp.children[1].int_val == 0;
      if (const auto flipped = FlipBranchCompareOp(cmp.op, rhs_zero); flipped.has_value()) {
        cmp.op = *flipped;
        const std::string updated = FormatPn(*parsed);
        cand.rpo_blocks[b].instructions.back() = updated;
        cand.rpo_blocks[b].rtl_insns.back().canonical_pattern = updated;
        if (IsCfgRecognizableUnderProfile(cand, profile, ctx, hooks)) {
          *cfg = std::move(cand);
          mutated = true;
        }
      }
    }
  }

  // Sub-mode B (and guaranteed fallback): Fill a conditional branch into a `.set noreorder`
  // `SEQUENCE` (or inject a guarded conditional branch + delay slot with optional `jump_insn/u`).
  if (!mutated) {
    const absl::btree_set<int> used = CollectAllUsedHardRegsInCfg(*cfg, profile);
    const std::vector<int> free_gprs = PickFreeCallerSavedGprs(used, 2);
    if (!free_gprs.empty() && !cfg->rpo_blocks.empty()) {
      const int t0 = free_gprs[0];
      const std::string t0_atom = FormatRegAtom(RtlMachineMode::kSi, t0);
      const int t1 = (free_gprs.size() >= 2) ? free_gprs[1] : t0;
      const std::string t1_atom = FormatRegAtom(RtlMachineMode::kSi, t1);
      const size_t split_pos = FindSafeInsertionPos(cfg->rpo_blocks[0], /*is_entry=*/true);
      RtlControlFlowGraph cand = *cfg;
      RtlBasicBlock& orig = cand.rpo_blocks[0];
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
      join_blk.addr_vec_targets = orig.addr_vec_targets;
      join_blk.has_trailing_barrier = orig.has_trailing_barrier;

      orig.instructions.resize(split_pos);
      orig.rtl_insns.resize(split_pos);
      orig.addr_vec_targets.clear();
      orig.has_trailing_barrier = false;

      // Shift existing successor and jump-table indices > 0 by +2 (fallthrough + join).
      for (RtlBasicBlock& blk : cand.rpo_blocks) {
        for (size_t& s : blk.successors) {
          if (s > 0) {
            s += 2;
          }
        }
        for (size_t& t : blk.addr_vec_targets) {
          if (t > 0) {
            t += 2;
          }
        }
      }
      for (size_t& s : join_blk.successors) {
        if (s > 0) {
          s += 2;
        }
      }
      for (size_t& t : join_blk.addr_vec_targets) {
        if (t > 0) {
          t += 2;
        }
      }

      orig.AddInsn(MakeRtlInsn(absl::StrCat("(set ", t0_atom, " (const_int 0))")));
      const bool wrap_sequence = (profile.optimize_level > 0) && (((*rng)() % 2) == 0);
      const bool annul_delay = wrap_sequence && (flags.mips_isa >= 2) && (((*rng)() % 2) == 0);
      if (wrap_sequence) {
        const std::string jump_tag = annul_delay ? "jump_insn/u" : "jump_insn";
        const std::string insn_tag = annul_delay ? "insn/s" : "insn";
        orig.AddInsn(
            MakeRtlInsn(absl::StrCat("(sequence[ (", jump_tag, " (set (pc) (if_then_else (eq:SI ",
                                     t0_atom, " (const_int 0)) (label_ref L_fuzz_join) (pc)))) (",
                                     insn_tag, " (set ", t1_atom, " (const_int 42))) ] )")));
      } else {
        orig.AddInsn(MakeRtlInsn(absl::StrCat("(set (pc) (if_then_else (eq:SI ", t0_atom,
                                              " (const_int 0)) (label_ref L_fuzz_join) (pc)))")));
      }
      orig.successors = {2, 1};

      RtlBasicBlock ft_blk;
      ft_blk.has_label = false;
      ft_blk.AddInsn(MakeRtlInsn(absl::StrCat("(set ", t1_atom, " (const_int 19))")));
      ft_blk.successors = {2};

      cand.rpo_blocks.insert(cand.rpo_blocks.begin() + 1, std::move(ft_blk));
      cand.rpo_blocks.insert(cand.rpo_blocks.begin() + 2, std::move(join_blk));
      CanonicalizeCfgBlockLinks(&cand);
      if (IsCfgRecognizableUnderProfile(cand, profile, ctx, hooks)) {
        *cfg = std::move(cand);
        mutated = true;
      }
    }
  }
  return mutated;
}

bool MutateM03RelocAndAddendPerturb(RtlControlFlowGraph* cfg, CompilationProfile* profile,
                                    bool allow_negative_addend, std::mt19937_64* rng,
                                    GccContext* ctx, FunctionHooks* hooks) {
  static constexpr std::array<int64_t, 5> kAllAddends = {0, 4, -4, 32764, 32768};
  static constexpr std::array<int64_t, 4> kNonNegAddends = {0, 4, 32764, 32768};

  const absl::btree_set<int> used = CollectAllUsedHardRegsInCfg(*cfg, *profile);
  const std::vector<int> free_gprs = PickFreeCallerSavedGprs(used, 1);
  if (free_gprs.empty() || cfg->rpo_blocks.empty()) {
    return false;
  }

  const int t0 = free_gprs[0];
  const std::string t0_atom = FormatRegAtom(RtlMachineMode::kSi, t0);
  const bool toggle_g8 = ((*rng)() % 2) == 0;
  const int64_t off =
      toggle_g8 ? (((*rng)() % 2 == 0) ? 0 : 4)
                : (allow_negative_addend
                       ? kAllAddends[static_cast<size_t>((*rng)() % kAllAddends.size())]
                       : kNonNegAddends[static_cast<size_t>((*rng)() % kNonNegAddends.size())]);

  CompilationProfile cand_prof = *profile;
  // Strip any existing `-G <n>` flag pair and set `-G 8` or `-G 0` explicitly.
  std::vector<std::string> clean_flags;
  clean_flags.reserve(cand_prof.c_flags.size() + 2);
  for (size_t i = 0; i < cand_prof.c_flags.size(); ++i) {
    if (cand_prof.c_flags[i] == "-G" && i + 1 < cand_prof.c_flags.size()) {
      ++i;
      continue;
    }
    if (absl::StartsWith(cand_prof.c_flags[i], "-G") && cand_prof.c_flags[i].size() > 2) {
      continue;
    }
    clean_flags.push_back(cand_prof.c_flags[i]);
  }
  clean_flags.push_back("-G");
  clean_flags.push_back(toggle_g8 ? "8" : "0");
  cand_prof.c_flags = std::move(clean_flags);

  constexpr std::string_view kFuzzGlobalSym = "g_fuzz_stage0_sym";
  if (toggle_g8) {
    cand_prof.gp_symbol_sizes[std::string(kFuzzGlobalSym)] = (off == 0) ? 4u : 8u;
  } else {
    cand_prof.gp_symbol_sizes.erase(std::string(kFuzzGlobalSym));
  }

  const std::string sym_atom = toggle_g8
                                   ? absl::StrCat("(symbol_ref/v:SI (\"", kFuzzGlobalSym, "\"))")
                                   : absl::StrCat("(symbol_ref:SI (\"", kFuzzGlobalSym, "\"))");
  const std::string addr_expr =
      (off == 0) ? sym_atom
                 : absl::StrCat("(const:SI (plus:SI ", sym_atom, " (const_int ", off, ")))");

  RtlControlFlowGraph cand = *cfg;
  const size_t pos = FindSafeInsertionPos(cand.rpo_blocks[0], /*is_entry=*/true);
  const std::vector<RtlInsn> injected = {
      MakeRtlInsn(absl::StrCat("(set ", t0_atom, " (mem:SI ", addr_expr, "))")),
  };
  InsertInsnsAt(&cand.rpo_blocks[0], pos, injected);
  if (!IsCfgRecognizableUnderProfile(cand, cand_prof, ctx, hooks)) {
    return false;
  }
  *cfg = std::move(cand);
  *profile = std::move(cand_prof);
  return true;
}

bool MutateM04GasFlagSweep(const RtlControlFlowGraph& cfg, CompilationProfile* profile,
                           std::mt19937_64* rng, GccContext* ctx, FunctionHooks* hooks) {
  static constexpr std::array<std::string_view, 3> kWaFlags = {"-Wa,-g", "-Wa,-O1", "-Wa,-O2"};
  static constexpr std::array<std::string_view, 2> kMips2CpuFlags = {"-mcpu=r4000", "-mcpu=r4600"};

  const bool needs_mips2 = HasMips2OnlyFeatureInCfg(cfg);
  const ParsedCompilerFlags orig_flags = ParseEffectiveFlags(*profile);

  // Strip old `-Wa,*`, `-mips*`, `-mcpu=*` flags while preserving `-O*`, `-G`, etc.
  std::vector<std::string> base_flags;
  base_flags.reserve(profile->c_flags.size() + 3);
  for (const std::string& f : profile->c_flags) {
    if (absl::StartsWith(f, "-Wa,") || absl::StartsWith(f, "-mips") ||
        absl::StartsWith(f, "-mcpu=")) {
      continue;
    }
    base_flags.push_back(f);
  }

  for (int attempt = 0; attempt < 6; ++attempt) {
    const std::string_view wa = kWaFlags[static_cast<size_t>((*rng)() % kWaFlags.size())];
    const bool try_mips1 = !needs_mips2 && (((*rng)() % 3) == 0);
    const std::string_view isa = try_mips1 ? "-mips1" : "-mips2";
    const std::string_view cpu =
        try_mips1 ? std::string_view("-mcpu=r3000")
                  : kMips2CpuFlags[static_cast<size_t>((*rng)() % kMips2CpuFlags.size())];

    CompilationProfile cand_prof = *profile;
    cand_prof.c_flags = base_flags;
    cand_prof.c_flags.emplace_back(isa);
    cand_prof.c_flags.emplace_back(cpu);
    cand_prof.c_flags.emplace_back(wa);
    if (cand_prof.c_flags == profile->c_flags && attempt < 5) {
      continue;
    }
    if (cand_prof.c_flags == profile->c_flags) {
      // Force a distinct `-Wa,` choice on final attempt so `M0_4` is never vacuous.
      cand_prof.c_flags.back() = (orig_flags.gas_opt_level == 0) ? "-Wa,-O2" : "-Wa,-g";
    }
    if (IsCfgRecognizableUnderProfile(cfg, cand_prof, ctx, hooks)) {
      *profile = std::move(cand_prof);
      return true;
    }
  }
  return false;
}

LinkedRomBakeOptions BuildLinkedRomBakeOptionsForSeed(std::mt19937_64* rng) {
  LinkedRomBakeOptions opts;
  const uint64_t layout = (*rng)() % 4;
  opts.same_hi_page_for_globals = (((*rng)() % 2) == 0);
  opts.reverse_jump_tables = (((*rng)() % 2) == 0);
  opts.strip_table_and_pool_labels = (((*rng)() % 2) == 0);
  switch (layout) {
    case 0:
      // Straddles 64KB `%hi` page boundary `0x801f8000` on text + data.
      opts.base_vram = 0x801f7ff0u;
      opts.rodata_base_vram = 0x801e7000u;
      opts.func_base_vram = 0x801c0000u;
      opts.gp_vram = 0x801a0000u;
      opts.data_base_vram = opts.same_hi_page_for_globals ? 0u : 0x801d7ff0u;
      break;
    case 1:
      // Straddles 64KB `%hi` page boundary on text + shifted `$gp` (`0x80107ff0`).
      opts.base_vram = 0x801f7ff0u;
      opts.rodata_base_vram = 0x80097000u;
      opts.func_base_vram = 0x800b0000u;
      opts.gp_vram = 0x80107ff0u;
      opts.data_base_vram = opts.same_hi_page_for_globals ? 0u : 0x800a7ff0u;
      break;
    case 2:
      // High KSEG0 text + distinct pages + reversed tables.
      opts.base_vram = 0x803f7ff0u;
      opts.rodata_base_vram = 0x80237000u;
      opts.func_base_vram = 0x80240000u;
      opts.gp_vram = 0x80280000u;
      opts.data_base_vram = opts.same_hi_page_for_globals ? 0u : 0x80297ff0u;
      break;
    default:
      // Standard N64 KSEG0 layout (`0x80020000` / `0x80060000`).
      opts.base_vram = 0x80020000u;
      opts.rodata_base_vram = 0x80030000u;
      opts.func_base_vram = 0x80040000u;
      opts.gp_vram = 0x80060000u;
      opts.data_base_vram = 0u;
      break;
  }
  return opts;
}

Stage0FunctionInput ApplyM06PoolAndTableReorder(const Stage0FunctionInput& base_input,
                                                std::mt19937_64* rng, bool* out_reordered) {
  Stage0FunctionInput out = base_input;
  bool reordered = false;
  if (out.constant_pool.size() >= 2) {
    const std::string first_lbl = out.constant_pool[0].label_name;
    std::shuffle(out.constant_pool.begin(), out.constant_pool.end(), *rng);
    if (out.constant_pool[0].label_name == first_lbl) {
      std::swap(out.constant_pool[0], out.constant_pool[1]);
    }
    reordered = true;
  }
  if (out.jump_tables.size() >= 2) {
    const std::string first_lbl = out.jump_tables[0].label_name;
    std::shuffle(out.jump_tables.begin(), out.jump_tables.end(), *rng);
    if (out.jump_tables[0].label_name == first_lbl) {
      std::swap(out.jump_tables[0], out.jump_tables[1]);
    }
    reordered = true;
  }
  if (out_reordered != nullptr) {
    *out_reordered = reordered;
  }
  return out;
}

Stage0FunctionInput ApplyM06SectionAlignPad(const Stage0FunctionInput& base_input,
                                            int* out_pad_words) {
  Stage0FunctionInput out = base_input;
  const size_t n = out.machine_words.size();
  int pad_words = 0;
  // Binutils 2.6 MIPS ELF `.text` 16-byte section alignment
  // (`gas/config/tc-mips.c:1124-1125`:
  // `bfd_set_section_alignment(stdoutput, text_section, 4)`) appends 1..3
  // trailing `nop` words when `n % 4 != 0` after a final branch/jump + delay
  // slot.
  if (n >= 2 && (n % 4) != 0 && IsBranchOrJumpWord(out.machine_words[n - 2])) {
    pad_words = static_cast<int>(4u - (n % 4u));
    for (int i = 0; i < pad_words; ++i) {
      out.machine_words.push_back(0x00000000u);
    }
  }
  if (out_pad_words != nullptr) {
    *out_pad_words = pad_words;
  }
  return out;
}

struct MutationOutcome {
  RtlControlFlowGraph mutated_cfg;
  CompilationProfile mutated_profile;
  std::vector<MutationFamily> applied_families;
  bool run_linked_rom_bake = false;
  LinkedRomBakeOptions linked_rom_opts;
  bool run_pad_and_pool_reorder = false;
};

MutationOutcome ApplyMutationPlan(const RtlControlFlowGraph& base_cfg,
                                  const CompilationProfile& base_profile, const SeedPlan& plan,
                                  GccContext* ctx, FunctionHooks* hooks) {
  MutationOutcome out;
  out.mutated_cfg = base_cfg;
  out.mutated_profile = base_profile;
  std::mt19937_64 rng(kStage0Salt ^ (static_cast<uint64_t>(plan.seed) * 0x9E3779B97F4A7C15ULL));

  const bool has_m05 = std::find(plan.families.begin(), plan.families.end(),
                                 MutationFamily::kM05LinkedRomLayoutBake) != plan.families.end();

  for (MutationFamily fam : plan.families) {
    bool applied = false;
    switch (fam) {
      case MutationFamily::kM01InstConstRegPerturb:
        applied =
            MutateM01InstConstRegPerturb(&out.mutated_cfg, out.mutated_profile, &rng, ctx, hooks);
        break;
      case MutationFamily::kM02BranchAndDelaySlotPerturb:
        applied = MutateM02BranchAndDelaySlotPerturb(&out.mutated_cfg, out.mutated_profile, &rng,
                                                     ctx, hooks);
        break;
      case MutationFamily::kM03RelocAndAddendPerturb:
        applied =
            MutateM03RelocAndAddendPerturb(&out.mutated_cfg, &out.mutated_profile,
                                           /*allow_negative_addend=*/!has_m05, &rng, ctx, hooks);
        break;
      case MutationFamily::kM04GasFlagSweep:
        applied = MutateM04GasFlagSweep(out.mutated_cfg, &out.mutated_profile, &rng, ctx, hooks);
        break;
      case MutationFamily::kM05LinkedRomLayoutBake:
        out.run_linked_rom_bake = true;
        out.linked_rom_opts = BuildLinkedRomBakeOptionsForSeed(&rng);
        applied = true;
        break;
      case MutationFamily::kM06PaddingAndPoolReorder:
        out.run_pad_and_pool_reorder = true;
        applied = true;
        break;
    }
    if (applied) {
      out.applied_families.push_back(fam);
    }
  }
  return out;
}

// =============================================================================
// 4. Oracles F4-A (`mips_ip`, `append_insn`, `final_scan_insn`) &
//    F4-B (`VerifyFinalAndGasStageRightInverse`, Linked-ROM + Suffix, Pad Invariance)
// =============================================================================

struct OracleFailure {
  bool failed = false;
  bool stage0_word_level = false;
  uint32_t failing_word = 0;
  std::string oracle_name;
  std::string detail;
  Stage0FunctionInput failing_stage0;
};

constexpr std::string_view kOracleGasMipsIp = "F4A_GasMipsIpRightInverse";
constexpr std::string_view kOracleGasAppendInsn = "F4A_GasAppendInsnRightInverse";
constexpr std::string_view kOracleFinalScanInsn = "F4A_FinalScanInsnRightInverse";
constexpr std::string_view kOracleStage0Reloc = "F4B_Stage0RelocRightInverse";
constexpr std::string_view kOracleStage0Linked = "F4B_Stage0LinkedRomRightInverse";
constexpr std::string_view kOracleStage0Suffix = "F4B_Stage0LinkedRomSuffixRightInverse";
constexpr std::string_view kOracleStage0PadInvariance = "F4B_Stage0TrailingPadAndPoolInvariance";

bool IsSafeSingleInsnForFinalScanOracle(std::string_view line) {
  const std::string_view s = absl::StripAsciiWhitespace(line);
  if (s.empty() || s[0] == '.' || s[0] == '#' || s[0] == '$' || absl::EndsWith(s, ":")) {
    return false;
  }
  if (absl::StrContains(s, "#") || absl::StrContains(s, "$L") || absl::StrContains(s, ".L") ||
      absl::StrContains(s, "%hi") || absl::StrContains(s, "%lo") ||
      absl::StrContains(s, "%gp_rel")) {
    return false;
  }
  const size_t sep = s.find_first_of(" \t");
  const std::string_view mnem = (sep == std::string_view::npos) ? s : s.substr(0, sep);
  // Skip control-flow, calls, and multi-insn macros (`div`/`rem`/`la`/`li.s`/`li.d`/`l.d`/`s.d`).
  static constexpr std::array<std::string_view, 22> kNativeSingleMnems = {
      "addu", "addiu", "subu",  "and", "andi", "or",  "ori",  "xor",  "xori", "nor",   "slt",
      "slti", "sltu",  "sltiu", "sll", "srl",  "sra", "sllv", "srlv", "srav", "add.s", "sub.s",
  };
  for (std::string_view allowed : kNativeSingleMnems) {
    if (mnem == allowed) {
      return true;
    }
  }
  return false;
}

std::vector<uint32_t> ExtractRelocFreeAppendInsnSlice(const Stage0FunctionInput& input) {
  if (input.relocations.empty() && input.jump_tables.empty() && input.constant_pool.empty()) {
    return input.machine_words;
  }
  absl::btree_set<size_t> reloc_words;
  for (const Stage0Relocation& r : input.relocations) {
    reloc_words.insert(r.word_index);
  }
  std::vector<uint32_t> best_slice;
  std::vector<uint32_t> cur;
  for (size_t i = 0; i < input.machine_words.size(); ++i) {
    const uint32_t w = input.machine_words[i];
    const bool is_br_or_jump = IsBranchOrJumpWord(w);
    if (reloc_words.contains(i) || is_br_or_jump) {
      if (cur.size() > best_slice.size()) {
        best_slice = cur;
      }
      cur.clear();
      if (is_br_or_jump) {
        ++i;  // Skip paired delay slot too.
      }
      continue;
    }
    cur.push_back(w);
  }
  if (cur.size() > best_slice.size()) {
    best_slice = cur;
  }
  if (best_slice.size() > 16u) {
    best_slice.resize(16u);
  }
  return best_slice;
}

OracleFailure EvaluateStage0Oracles(const RtlControlFlowGraph& mutated_cfg,
                                    const CompilationProfile& mutated_profile,
                                    const MutationOutcome& outcome, int seed, GccContext* ctx,
                                    FunctionHooks* hooks, FuzzStage0InverseProvider* provider,
                                    std::string_view only_oracle = "") {
  provider->SetActiveProfile(mutated_profile);
  RightInverseVerifier verifier(ctx, hooks, provider);

  // Forward-execute genuine GCC 2.7.2 `final` + Binutils 2.6 `md_assemble` on `mutated_cfg`.
  ctx->BeginFunction("fuzz_stage0_forward");
  hooks->ApplyCompilationProfile(mutated_profile);
  regclass_init();
  ctx->MaterializeFromCfg(mutated_cfg);
  const std::string asm_text = hooks->RunFinal();
  Stage0FunctionInput x_reloc = hooks->RunGasMdAssembleWithMetadata(asm_text);
  x_reloc.profile = mutated_profile;
  if (x_reloc.machine_words.empty()) {
    return {.failed = true,
            .oracle_name = std::string(kOracleStage0Reloc),
            .detail = "Forward RunFinal + RunGasMdAssembleWithMetadata produced 0 machine words"};
  }

  // F4-A1: `VerifyGasMipsIpRightInverse` on sampled distinct words from `x_reloc`.
  if (only_oracle.empty() || only_oracle == kOracleGasMipsIp) {
    hooks->ApplyCompilationProfile(mutated_profile);
    absl::btree_set<uint32_t> checked_words;
    for (uint32_t w : x_reloc.machine_words) {
      if (!checked_words.insert(w).second) {
        continue;
      }
      const RightInverseResult res = verifier.VerifyGasMipsIpRightInverse(w);
      if (!res.matches) {
        return {.failed = true,
                .stage0_word_level = true,
                .failing_word = w,
                .oracle_name = std::string(kOracleGasMipsIp),
                .detail = res.diff_detail,
                .failing_stage0 = x_reloc};
      }
      if (checked_words.size() >= 6u) {
        break;
      }
    }
  }

  // F4-A2: `VerifyGasAppendInsnRightInverse` on relocation-free pure-word stream or slice.
  if (only_oracle.empty() || only_oracle == kOracleGasAppendInsn) {
    const std::vector<uint32_t> pure_slice = ExtractRelocFreeAppendInsnSlice(x_reloc);
    if (!pure_slice.empty()) {
      hooks->ApplyCompilationProfile(mutated_profile);
      const RightInverseResult res = verifier.VerifyGasAppendInsnRightInverse(pure_slice);
      if (!res.matches) {
        Stage0FunctionInput slice_in;
        slice_in.machine_words = pure_slice;
        slice_in.profile = mutated_profile;
        return {.failed = true,
                .stage0_word_level = true,
                .oracle_name = std::string(kOracleGasAppendInsn),
                .detail = res.diff_detail,
                .failing_stage0 = std::move(slice_in)};
      }
    }
  }

  // F4-A3: `VerifyFinalScanInsnRightInverse` on sampled single-insn lines emitted by `RunFinal`.
  if (only_oracle.empty() || only_oracle == kOracleFinalScanInsn) {
    hooks->ApplyCompilationProfile(mutated_profile);
    int checked_lines = 0;
    for (std::string_view raw_line : absl::StrSplit(asm_text, '\n')) {
      if (!IsSafeSingleInsnForFinalScanOracle(raw_line)) {
        continue;
      }
      const std::string_view clean_line = absl::StripAsciiWhitespace(raw_line);
      const RightInverseResult res = verifier.VerifyFinalScanInsnRightInverse(clean_line);
      if (!res.matches) {
        return {.failed = true,
                .oracle_name = std::string(kOracleFinalScanInsn),
                .detail = res.diff_detail};
      }
      if (++checked_lines >= 4) {
        break;
      }
    }
  }

  // F4-B1: Whole-stage `VerifyFinalAndGasStageRightInverse(x_reloc)`.
  if (only_oracle.empty() || only_oracle == kOracleStage0Reloc) {
    const RightInverseResult res = verifier.VerifyFinalAndGasStageRightInverse(x_reloc);
    if (!res.matches) {
      return {.failed = true,
              .stage0_word_level = true,
              .oracle_name = std::string(kOracleStage0Reloc),
              .detail = res.diff_detail,
              .failing_stage0 = x_reloc};
    }
  }

  // F4-B2: Linked-ROM `VerifyFinalAndGasStageRightInverse(x_linked)` +
  // `VerifySuffixRightInverse(kDbr, x_linked)` on distinct linked-ROM inputs.
  const bool should_check_linked =
      !HasNegativeRelocAddend(x_reloc) && (outcome.run_linked_rom_bake || (seed % 3 == 0));
  if (should_check_linked && (only_oracle.empty() || only_oracle == kOracleStage0Linked ||
                              only_oracle == kOracleStage0Suffix)) {
    const Stage0FunctionInput x_linked = BakeLinkedRomStage0Input(x_reloc, outcome.linked_rom_opts);
    if (HasDistinctLinkedRomRepresentation(x_reloc, x_linked)) {
      if (only_oracle.empty() || only_oracle == kOracleStage0Linked) {
        const RightInverseResult res = verifier.VerifyFinalAndGasStageRightInverse(x_linked);
        if (!res.matches) {
          return {.failed = true,
                  .stage0_word_level = true,
                  .oracle_name = std::string(kOracleStage0Linked),
                  .detail = res.diff_detail,
                  .failing_stage0 = x_linked};
        }
      }
      if (only_oracle.empty() || only_oracle == kOracleStage0Suffix) {
        const RightInverseResult res =
            verifier.VerifySuffixRightInverse(RtlPassKind::kDbr, x_linked);
        if (!res.matches) {
          return {.failed = true,
                  .stage0_word_level = true,
                  .oracle_name = std::string(kOracleStage0Suffix),
                  .detail = res.diff_detail,
                  .failing_stage0 = x_linked};
        }
      }
    }
  }

  // F4-B3: Trailing 16-byte alignment padding & constant-pool/jump-table reorder invariance
  // (`M0_6`).
  if (outcome.run_pad_and_pool_reorder &&
      (only_oracle.empty() || only_oracle == kOracleStage0PadInvariance)) {
    std::mt19937_64 pad_rng(kStage0Salt ^ (static_cast<uint64_t>(seed) * 0xBF58476D1CE4E5B9ULL));
    const RtlControlFlowGraph lifted_base = InvertFinalAndGasFunction(x_reloc);
    bool reordered = false;
    const Stage0FunctionInput x_reordered =
        ApplyM06PoolAndTableReorder(x_reloc, &pad_rng, &reordered);
    if (reordered) {
      const RtlControlFlowGraph lifted_reordered = InvertFinalAndGasFunction(x_reordered);
      const auto cmp = lifted_reordered.CompareAgainst(lifted_base);
      if (!cmp.MatchesExactly() || lifted_reordered.sideband != lifted_base.sideband) {
        return {.failed = true,
                .oracle_name = std::string(kOracleStage0PadInvariance),
                .detail = absl::StrCat("Pool/jump-table reorder altered lifted CFG or sideband:\n",
                                       cmp.mismatch_detail),
                .failing_stage0 = x_reordered};
      }
      const RightInverseResult reord_res = verifier.VerifyFinalAndGasStageRightInverse(x_reordered);
      if (!reord_res.matches) {
        return {.failed = true,
                .oracle_name = std::string(kOracleStage0PadInvariance),
                .detail = absl::StrCat("Reordered Stage0 input failed right-inverse:\n",
                                       reord_res.diff_detail),
                .failing_stage0 = x_reordered};
      }
    }
    int pad_words = 0;
    const Stage0FunctionInput x_padded = ApplyM06SectionAlignPad(x_reordered, &pad_words);
    if (pad_words > 0) {
      const RtlControlFlowGraph lifted_padded = InvertFinalAndGasFunction(x_padded);
      const auto cmp = lifted_padded.CompareAgainst(lifted_base);
      if (!cmp.MatchesExactly() || lifted_padded.sideband != lifted_base.sideband) {
        return {
            .failed = true,
            .oracle_name = std::string(kOracleStage0PadInvariance),
            .detail = absl::StrCat("Trailing 16-byte alignment pad (", pad_words,
                                   " nops) altered lifted CFG or sideband:\n", cmp.mismatch_detail),
            .failing_stage0 = x_padded};
      }
    }
  }

  return {};
}

// =============================================================================
// 5. Test Fixtures & Entrypoints (`seed = 0..599` + 2 Mandatory Meta-Tests)
// =============================================================================

class Pass00FinalAndGasFuzzTest : public ::testing::TestWithParam<int> {
 protected:
  static void SetUpTestSuite() {
    trace_ctx = new GccContext();
    trace_hooks = new FunctionHooks(trace_ctx);
    verify_ctx = new GccContext();
    verify_hooks = new FunctionHooks(verify_ctx);
    provider = new FuzzStage0InverseProvider();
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
  static FuzzStage0InverseProvider* provider;
};

GccContext* Pass00FinalAndGasFuzzTest::trace_ctx = nullptr;
FunctionHooks* Pass00FinalAndGasFuzzTest::trace_hooks = nullptr;
GccContext* Pass00FinalAndGasFuzzTest::verify_ctx = nullptr;
FunctionHooks* Pass00FinalAndGasFuzzTest::verify_hooks = nullptr;
FuzzStage0InverseProvider* Pass00FinalAndGasFuzzTest::provider = nullptr;

TEST_P(Pass00FinalAndGasFuzzTest, SeededStage0DifferentialAndRightInverseFuzz) {
  const int seed = GetParam();
  const SeedPlan plan = BuildSeedPlan(seed);
  const CachedStage0Seed& snap = GetCachedStage0Seed(plan.pool_idx, trace_ctx, trace_hooks);
  ASSERT_TRUE(snap.valid) << "Failed to capture Stage 0 seed snapshot for pool_idx="
                          << plan.pool_idx << " (" << snap.name << ")";

  const MutationOutcome outcome =
      ApplyMutationPlan(snap.dbr_cfg, snap.base_profile, plan, verify_ctx, verify_hooks);

  verify_ctx->BeginFunction("fuzz_stage0_recog_check");
  verify_hooks->ApplyCompilationProfile(outcome.mutated_profile);
  regclass_init();
  verify_ctx->MaterializeFromCfg(outcome.mutated_cfg);
  std::string bad_insn;
  ASSERT_TRUE(verify_hooks->ValidateMaterializedInsnsRecognizable(&bad_insn))
      << "Illegal mutated RTL on seed=" << seed << " (" << snap.name << "): " << bad_insn
      << "\nCFG:\n"
      << outcome.mutated_cfg.FormatSummary();

  const OracleFailure fail =
      EvaluateStage0Oracles(outcome.mutated_cfg, outcome.mutated_profile, outcome, seed, verify_ctx,
                            verify_hooks, provider);
  if (fail.failed) {
    std::string fams_str;
    for (MutationFamily f : outcome.applied_families) {
      if (!fams_str.empty()) {
        absl::StrAppend(&fams_str, "+");
      }
      absl::StrAppend(&fams_str, MutationFamilyName(f));
    }
    std::string flags_str;
    for (const std::string& tok : outcome.mutated_profile.c_flags) {
      if (!flags_str.empty()) {
        absl::StrAppend(&flags_str, " ");
      }
      absl::StrAppend(&flags_str, tok);
    }

    std::string shrink_summary;
    if (fail.oracle_name == kOracleGasMipsIp) {
      shrink_summary = absl::StrFormat("Minimal failing word: 0x%08x", fail.failing_word);
    } else if (fail.stage0_word_level && !fail.failing_stage0.machine_words.empty()) {
      provider->SetActiveProfile(fail.failing_stage0.profile);
      RightInverseVerifier shrink_verifier(verify_ctx, verify_hooks, provider);
      const Stage0FunctionInput shrunk_s0 = GreedyShrinkStage0Input(
          fail.failing_stage0,
          [&](const Stage0FunctionInput& cand) {
            verify_hooks->ApplyCompilationProfile(cand.profile);
            if (fail.oracle_name == kOracleGasAppendInsn) {
              return !shrink_verifier.VerifyGasAppendInsnRightInverse(cand.machine_words).matches;
            }
            if (fail.oracle_name == kOracleStage0Suffix) {
              return !shrink_verifier.VerifySuffixRightInverse(RtlPassKind::kDbr, cand).matches;
            }
            return !shrink_verifier.VerifyFinalAndGasStageRightInverse(cand).matches;
          },
          /*max_passes=*/4, /*max_checks=*/48);
      shrink_summary = absl::StrCat("Shrunk Stage0 words (", shrunk_s0.machine_words.size(),
                                    " words from ", fail.failing_stage0.machine_words.size(), ")");
    } else {
      const RtlControlFlowGraph shrunk_cfg = GreedyShrinkRtlCfg(
          outcome.mutated_cfg, outcome.mutated_profile, /*reload_completed=*/true,
          [&](const RtlControlFlowGraph& cand) {
            if (!IsCfgRecognizableUnderProfile(cand, outcome.mutated_profile, verify_ctx,
                                               verify_hooks)) {
              return false;
            }
            const OracleFailure f2 =
                EvaluateStage0Oracles(cand, outcome.mutated_profile, outcome, seed, verify_ctx,
                                      verify_hooks, provider, fail.oracle_name);
            return f2.failed && f2.oracle_name == fail.oracle_name;
          },
          /*max_passes=*/4, /*max_checks=*/48);
      shrink_summary = absl::StrCat("Shrunk CFG (", shrunk_cfg.TotalInsnCount(), " insns):\n",
                                    shrunk_cfg.FormatSummary());
    }

    FAIL() << fail.oracle_name << " FAILED on seed=" << seed << " (pool_idx=" << plan.pool_idx
           << ", name=" << snap.name << ", opt=" << outcome.mutated_profile.optimize_level
           << ", flags=[" << flags_str << "], mutations=[" << fams_str << "])\nDetail:\n"
           << fail.detail << "\n"
           << shrink_summary;
  }
}

INSTANTIATE_TEST_SUITE_P(Pass00FinalAndGasFuzz600Seeds, Pass00FinalAndGasFuzzTest,
                         ::testing::Range(0, kNumFuzzSeeds),
                         [](const ::testing::TestParamInfo<int>& info) {
                           return absl::StrFormat("Seed%04d", info.param);
                         });

// Meta-Test 1: proves all 20 clean-room micro-kernels, all 7 compilation profiles
// across the 150 stratified corpus snapshots, and all 6 mutation families
// (`M0_1..M0_6`) execute non-vacuously with valid mutated inputs.
TEST(Pass00FinalAndGasFuzzCoverageTest, ExercisesAllSeedPoolsProfilesAndMutationFamilies) {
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
    EXPECT_GT(family_plan_counts[f], 120) << "Family " << f << " under-represented";
  }

  GccContext ctx;
  FunctionHooks hooks(&ctx);
  for (int k = 0; k < kNumMicroKernels; ++k) {
    const CachedStage0Seed& mk = GetCachedStage0Seed(k, &ctx, &hooks);
    ASSERT_TRUE(mk.valid) << "Micro-kernel " << k << " (" << mk.name << ") invalid";
    EXPECT_GE(mk.base_stage0.machine_words.size(), 2u) << mk.name;
  }

  // Verify every single mutation family (`M0_1..M0_6`) produces a non-vacuous,
  // `recog`-valid mutation on the clean-room micro-kernel pool.
  for (int f = 0; f < kNumMutationFamilies; ++f) {
    const MutationFamily fam = static_cast<MutationFamily>(f);
    bool fired_non_vacuously = false;
    bool m06_pad_fired = false;
    bool m06_reorder_fired = false;
    for (int k = 0; k < kNumMicroKernels; ++k) {
      const CachedStage0Seed& mk = GetCachedStage0Seed(k, &ctx, &hooks);
      SeedPlan single_plan;
      single_plan.seed = 400 + f * 37 + k;
      single_plan.pool_idx = k;
      single_plan.families = {fam};
      const MutationOutcome out =
          ApplyMutationPlan(mk.dbr_cfg, mk.base_profile, single_plan, &ctx, &hooks);
      if (out.applied_families.empty()) {
        continue;
      }
      if (fam == MutationFamily::kM05LinkedRomLayoutBake) {
        const Stage0FunctionInput linked =
            BakeLinkedRomStage0Input(mk.base_stage0, out.linked_rom_opts);
        if (!HasDistinctLinkedRomRepresentation(mk.base_stage0, linked)) {
          continue;
        }
        fired_non_vacuously = true;
        break;
      }
      if (fam == MutationFamily::kM06PaddingAndPoolReorder) {
        std::mt19937_64 pad_rng(12345u + static_cast<uint64_t>(k));
        bool reordered = false;
        const Stage0FunctionInput reordered_in =
            ApplyM06PoolAndTableReorder(mk.base_stage0, &pad_rng, &reordered);
        if (reordered) {
          EXPECT_TRUE(reordered_in.constant_pool != mk.base_stage0.constant_pool ||
                      reordered_in.jump_tables != mk.base_stage0.jump_tables);
          m06_reorder_fired = true;
        }
        int pad_words = 0;
        const Stage0FunctionInput padded = ApplyM06SectionAlignPad(reordered_in, &pad_words);
        EXPECT_EQ(padded.machine_words.size(),
                  mk.base_stage0.machine_words.size() + static_cast<size_t>(pad_words));
        if (pad_words > 0) {
          EXPECT_EQ(padded.machine_words.size() % 4u, 0u);
          m06_pad_fired = true;
        }
        if (m06_pad_fired && m06_reorder_fired) {
          fired_non_vacuously = true;
          break;
        }
        continue;
      }
      const bool changed = (out.mutated_profile != mk.base_profile) ||
                           !out.mutated_cfg.CompareAgainst(mk.dbr_cfg).MatchesExactly();
      if (!changed) {
        continue;
      }
      EXPECT_TRUE(IsCfgRecognizableUnderProfile(out.mutated_cfg, out.mutated_profile, &ctx, &hooks))
          << "Mutation family " << MutationFamilyName(fam) << " emitted unrecognized RTL on "
          << mk.name;
      fired_non_vacuously = true;
      break;
    }
    if (fam == MutationFamily::kM06PaddingAndPoolReorder) {
      EXPECT_TRUE(m06_pad_fired) << "M0_6 alignment padding never fired across micro-kernels";
      EXPECT_TRUE(m06_reorder_fired) << "M0_6 pool/JT reorder never fired across micro-kernels";
    }
    EXPECT_TRUE(fired_non_vacuously)
        << "Mutation family " << MutationFamilyName(fam) << " was vacuous across all micro-kernels";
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

// Meta-Test 2 (Oracle F4-C): verifies BOTH `GreedyShrinkRtlCfg` and
// `GreedyShrinkStage0Input` deterministically shrink failing inputs down to
// minimal reproducers.
TEST(Pass00FinalAndGasFuzzShrinkerTest, GreedyShrinkerReducesFailingInputToMinimalReproducer) {
  // 1. RTL CFG shrinker (`GreedyShrinkRtlCfg`) using parsed `RtlExpr` AST inspection.
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kDbr;
  cfg.rpo_blocks.resize(1);
  cfg.rpo_blocks[0].id = 0;
  static constexpr int kTempRegs[] = {8, 9, 10, 11, 12, 13, 14, 15, 24, 25};
  for (int i = 0; i < 10; ++i) {
    const std::string reg_atom = FormatRegAtom(RtlMachineMode::kSi, kTempRegs[i]);
    const int64_t val = (i == 5) ? kShrinkTriggerConst : (i + 1);
    cfg.rpo_blocks[0].AddPatternOnly(absl::StrCat("(set ", reg_atom, " (const_int ", val, "))"));
  }
  cfg.rpo_blocks[0].AddPatternOnly("(set (reg/i:SI 2 v0) (reg:SI 13 t5))");
  cfg.rpo_blocks[0].AddPatternOnly("(use (reg/i:SI 2 v0))");
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips2", "-mcpu=r4000"}};

  const RtlControlFlowGraph shrunk_cfg =
      GreedyShrinkRtlCfg(cfg, prof, /*reload_completed=*/true, [](const RtlControlFlowGraph& cand) {
        return CfgContainsTriggerConstInt(cand, kShrinkTriggerConst);
      });
  EXPECT_LE(shrunk_cfg.TotalInsnCount(), 3u);
  EXPECT_TRUE(CfgContainsTriggerConstInt(shrunk_cfg, kShrinkTriggerConst));

  // 2. Stage 0 machine-word shrinker (`GreedyShrinkStage0Input`).
  Stage0FunctionInput s0_in;
  s0_in.profile = prof;
  s0_in.machine_words = {
      0x24080001u,         // addiu $8,$0,1
      0x24090002u,         // addiu $9,$0,2
      0x240a0003u,         // addiu $10,$0,3
      0x240b0004u,         // addiu $11,$0,4
      0x240c0005u,         // addiu $12,$0,5
      kShrinkTriggerWord,  // addiu $2,$4,27183 (trigger)
      0x240d0006u,         // addiu $13,$0,6
      0x240e0007u,         // addiu $14,$0,7
      0x03e00008u,         // jr $31
      0x00000000u,         // nop
  };
  const Stage0FunctionInput shrunk_s0 =
      GreedyShrinkStage0Input(s0_in, [](const Stage0FunctionInput& cand) {
        return std::find(cand.machine_words.begin(), cand.machine_words.end(),
                         kShrinkTriggerWord) != cand.machine_words.end();
      });
  EXPECT_LE(shrunk_s0.machine_words.size(), 3u);
  EXPECT_NE(
      std::find(shrunk_s0.machine_words.begin(), shrunk_s0.machine_words.end(), kShrinkTriggerWord),
      shrunk_s0.machine_words.end());
}

}  // namespace
}  // namespace rom_nom_nom::lifter
