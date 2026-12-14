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
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/right_inverse_verifier.h"
#include "gcc_harness/subfunction_inverse_provider.h"
#include "gtest/gtest.h"
#include "lifter/combine_model.h"
#include "lifter/invert_try_combine.h"
#include "lifter/mips_reg_alloc_common.h"
#include "lifter/pipeline_search.h"
#include "lifter/rtl_liveness.h"

extern "C" {
extern int g_rtx_equal_function_value_matters asm("rtx_equal_function_value_matters");
}

namespace rom_nom_nom::lifter::combine_model {
namespace {

using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;
using ::rom_nom_nom::gcc_harness::RightInverseResult;
using ::rom_nom_nom::gcc_harness::RightInverseVerifier;
using ::rom_nom_nom::gcc_harness::SubfunctionBoundarySnapshot;
using ::rom_nom_nom::gcc_harness::SubfunctionId;
using ::rom_nom_nom::gcc_harness::SubfunctionInverseProvider;

constexpr int kNumFuzzSeeds = 1000;
constexpr uint64_t kCombineFuzzSalt = 0xC0AB1AE000F4ULL;
constexpr int kBasePtrPseudo = 72;
constexpr int kFirstAllocPseudo = 73;

class FuzzTryCombineProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertTryCombine(const RtlControlFlowGraph& x) const override {
    return lifter::InvertTryCombine(x);
  }

  RtlControlFlowGraph InvertTryCombine(const RtlControlFlowGraph& x,
                                       const CompilationProfile& profile) const override {
    return lifter::InvertTryCombine(x, profile);
  }
};

// =============================================================================
// 1. Compiler Profile Matrix (9 Real Profiles) & Deterministic Seed Plan
// =============================================================================

struct ProfileSpec {
  std::string_view label;
  CompilationProfile profile;
};

const std::vector<ProfileSpec>& GetFuzzCompilerProfiles() {
  static const auto* const k_profiles = new std::vector<ProfileSpec>{
      {"O0", {.optimize_level = 0, .c_flags = {"-O0"}}},
      {"O1", {.optimize_level = 1, .c_flags = {"-O1"}}},
      {"O2", {.optimize_level = 2, .c_flags = {"-O2"}}},
      {"O3", {.optimize_level = 3, .c_flags = {"-O3"}}},
      {"mips1_O2", {.optimize_level = 2, .c_flags = {"-mips1", "-O2"}}},
      {"mips3_O2", {.optimize_level = 2, .c_flags = {"-mips3", "-O2"}}},
      {"mips3_gp64_fp64_O2",
       {.optimize_level = 2, .c_flags = {"-mips3", "-mgp64", "-mfp64", "-O2"}}},
      {"mips4_O2", {.optimize_level = 2, .c_flags = {"-mips4", "-O2"}}},
      {"mips1_mmad_O2", {.optimize_level = 2, .c_flags = {"-mips1", "-mmad", "-O2"}}},
  };
  return *k_profiles;
}

enum class TopologyKind : int {
  kStraightLine = 0,
  kFallthroughChain = 1,
  kDiamond = 2,
  kLoop = 3,
  kFoldedJumpUnreachable = 4,
};

constexpr int kNumTopologies = 5;

std::string_view TopologyName(TopologyKind kind) {
  switch (kind) {
    case TopologyKind::kStraightLine:
      return "StraightLine";
    case TopologyKind::kFallthroughChain:
      return "FallthroughChain";
    case TopologyKind::kDiamond:
      return "Diamond";
    case TopologyKind::kLoop:
      return "Loop";
    case TopologyKind::kFoldedJumpUnreachable:
      return "FoldedJumpUnreachable";
  }
  return "Unknown";
}

enum class ConstructFamily : int {
  kNarrowLoadStore = 0,
  kCompoundMemAddr = 1,
  kIntArithAndLargeInt = 2,
  kShiftMaskBitfield = 3,
  kSccAndCompare = 4,
  kDivModAndMul = 5,
  kFloatAndFix = 6,
  kMips4AndMad = 7,
  kVolatileAndCallBarrier = 8,
  kDiModeOps = 9,
};

constexpr int kNumConstructFamilies = 10;

struct SeedPlan {
  int seed = 0;
  size_t profile_idx = 0;
  TopologyKind topology = TopologyKind::kStraightLine;
  ConstructFamily primary_family = ConstructFamily::kNarrowLoadStore;
  bool populate_flow_state = true;
  bool attach_reg_notes = false;
  bool use_phantom_pointers = false;
  bool use_uservar_pointer = false;
  bool use_fp_branch = false;
};

SeedPlan BuildSeedPlan(int seed) {
  const auto& profiles = GetFuzzCompilerProfiles();
  SeedPlan plan;
  plan.seed = seed;
  plan.profile_idx = static_cast<size_t>(seed) % profiles.size();
  plan.topology =
      static_cast<TopologyKind>((seed / static_cast<int>(profiles.size())) % kNumTopologies);
  plan.primary_family = static_cast<ConstructFamily>(
      (seed / static_cast<int>(profiles.size() * kNumTopologies)) % kNumConstructFamilies);

  std::mt19937_64 rng(kCombineFuzzSalt + static_cast<uint64_t>(seed));
  const CompilationProfile& prof = profiles[plan.profile_idx].profile;
  plan.populate_flow_state = (prof.optimize_level > 0) && ((rng() % 7) != 0);
  plan.attach_reg_notes = (rng() % 2) == 0;
  plan.use_phantom_pointers = (rng() % 2) == 0;
  plan.use_uservar_pointer = (rng() % 4) == 0;
  plan.use_fp_branch = (rng() % 4) == 0;
  return plan;
}

// =============================================================================
// 2. Structured `RtlExpr` Builders & Stateful Procedural Block Synthesizer
// =============================================================================

RtlExpr MakeCcFpReg(bool rev) {
  RtlExpr r = RtlExpr::MakeReg(RtlMachineMode::kUnknown, 67);
  r.raw_mode = rev ? "CC_REV_FP" : "CC_FP";
  return r;
}

RtlExpr MakeCcFpBinary(RtlOp op, bool rev, RtlExpr lhs, RtlExpr rhs) {
  RtlExpr e = RtlExpr::MakeBinary(op, RtlMachineMode::kUnknown, std::move(lhs), std::move(rhs));
  e.raw_mode = rev ? "CC_REV_FP" : "CC_FP";
  return e;
}

RtlExpr MakeConstPlusSym(std::string_view sym, int64_t offset) {
  RtlExpr sym_expr = RtlExpr::MakeSymbolRef(RtlMachineMode::kSi, std::string(sym));
  if (offset == 0) {
    return sym_expr;
  }
  return RtlExpr::MakeUnary(
      RtlOp::kConst, RtlMachineMode::kSi,
      RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, std::move(sym_expr),
                          RtlExpr::MakeConstInt(offset)));
}

RtlExpr MakeClobberScratch(RtlMachineMode mode) {
  return RtlExpr::MakeClobber(RtlExpr::MakeScratch(mode));
}

RtlInsn FormatInsnExpr(const RtlExpr& pat, const std::vector<RtlRegNote>& notes = {}) {
  RtlInsn insn;
  insn.canonical_pattern = CanonicalizeRtlPattern(
      FormatGccPrintRtlPatternAndNotes(pat, notes, /*bracketed=*/false, /*call_fusage=*/{}));
  return insn;
}

RtlInsn FormatCallInsn(const RtlExpr& pat, std::vector<RtlExpr> call_fusage) {
  RtlInsn insn;
  insn.canonical_pattern = CanonicalizeRtlPattern(pat.ToGccPrintRtlString());
  insn.has_explicit_call_fusage = true;
  insn.call_fusage = std::move(call_fusage);
  return insn;
}

struct GeneratedFuzzCase {
  RtlControlFlowGraph pre_cfg;
  CompilationProfile profile;
  std::string profile_label;
  SeedPlan plan;
  absl::btree_set<int> emitted_families;
  bool emitted_const_equal = false;
  bool emitted_nonconst_equal = false;
  bool emitted_reg_equiv = false;
  bool emitted_volatile_mem = false;
  bool emitted_call_fusage = false;
  bool emitted_live_ptr = false;
  bool emitted_phantom_ptr = false;
  bool emitted_norsi_pair = false;
  absl::btree_set<RtlOp> emitted_cmp_ops;
};

class ProceduralCfgBuilder {
 public:
  ProceduralCfgBuilder(const CombineTargetConfig& cfg, std::mt19937_64* rng,
                       GeneratedFuzzCase* meta)
      : cfg_(cfg), rng_(rng), meta_(meta) {}

  int AllocPseudo(RtlMachineMode mode) {
    const int r = next_reg_++;
    reg_modes_[r] = mode;
    return r;
  }

  RtlExpr MakePseudo(RtlMachineMode mode) { return RtlExpr::MakeReg(mode, AllocPseudo(mode)); }

  int NextRegNo() const { return next_reg_; }

  uint64_t NextU64() { return (*rng_)(); }
  int PickRange(int lo, int hi) {
    return lo + static_cast<int>((*rng_)() % static_cast<uint64_t>(hi - lo + 1));
  }

  template <typename T>
  const T& PickFrom(const std::vector<T>& items) {
    return items[static_cast<size_t>((*rng_)() % items.size())];
  }

  // Picks a register from `pool` whose regno differs from `avoid.regno` when
  // `pool` contains at least one distinct register. Avoids emitting non-CSE
  // self-comparisons `(minus/xor/eq r r)` that can trip GCC 2.7.2's upstream
  // `simplify_if_then_else` (`combine.c:4014, 4050`) stale-`comparison_p` bug.
  RtlExpr PickDistinct(const std::vector<RtlExpr>& pool, const RtlExpr& avoid) {
    std::vector<size_t> candidates;
    candidates.reserve(pool.size());
    for (size_t i = 0; i < pool.size(); ++i) {
      if (!pool[i].IsReg() || !avoid.IsReg() || pool[i].RegNo() != avoid.RegNo()) {
        candidates.push_back(i);
      }
    }
    if (candidates.empty()) return PickFrom(pool);
    return pool[candidates[static_cast<size_t>((*rng_)() % candidates.size())]];
  }

  RtlExpr PickSi(const std::vector<RtlExpr>& pool) { return PickFrom(pool); }
  RtlExpr PickPtr(const std::vector<RtlExpr>& ptr_pool) { return PickFrom(ptr_pool); }

  // Emits a `SET` or `PARALLEL` instruction, optionally attaching a constant
  // or non-constant `REG_EQUAL` / `REG_EQUIV` note when `allow_notes` is true.
  void EmitInsn(RtlBasicBlock* blk, const RtlExpr& pat, std::vector<RtlRegNote> notes = {},
                bool allow_random_note = false, const std::vector<RtlExpr>* si_pool = nullptr) {
    if (allow_random_note && meta_->plan.attach_reg_notes && notes.empty() && pat.IsSet() &&
        pat.SetDest().IsPseudoReg() && pat.SetDest().mode == RtlMachineMode::kSi &&
        (NextU64() % 2 == 0)) {
      const int kind = PickRange(0, 2);
      if (kind == 0) {
        notes.push_back(RtlRegNote{
            .kind = RtlMachineMode::kRegEqual,
            .list_op = RtlOp::kExprList,
            .datum = RtlExpr::MakeConstInt(PickRange(-200, 200)),
        });
        meta_->emitted_const_equal = true;
      } else if (kind == 1 && si_pool != nullptr && si_pool->size() >= 2) {
        const RtlExpr& a = (*si_pool)[NextU64() % si_pool->size()];
        const RtlExpr& b = (*si_pool)[NextU64() % si_pool->size()];
        notes.push_back(RtlRegNote{
            .kind = RtlMachineMode::kRegEqual,
            .list_op = RtlOp::kExprList,
            .datum = RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, a, b),
        });
        meta_->emitted_nonconst_equal = true;
      } else {
        notes.push_back(RtlRegNote{
            .kind = RtlMachineMode::kRegEquiv,
            .list_op = RtlOp::kExprList,
            .datum = RtlExpr::MakeConstInt(PickRange(1, 500)),
        });
        meta_->emitted_reg_equiv = true;
      }
    }
    blk->AddInsn(FormatInsnExpr(pat, notes));
  }

  // Family 0: Narrow signed/unsigned loads (`lb`/`lh`/`lbu`/`lhu`) & stores (`sb`/`sh`).
  void EmitNarrowLoadStore(RtlBasicBlock* blk, std::vector<RtlExpr>* si_pool,
                           const std::vector<RtlExpr>& ptr_pool, std::vector<RtlExpr>* di_pool) {
    meta_->emitted_families.insert(static_cast<int>(ConstructFamily::kNarrowLoadStore));
    const RtlExpr base = PickPtr(ptr_pool);
    const int off = PickRange(0, 3) * 4;
    const RtlExpr addr = (off == 0) ? base
                                    : RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, base,
                                                          RtlExpr::MakeConstInt(off));
    const int variant = PickRange(0, 5);
    if (variant == 0 || variant == 1) {
      // 3-insn sign-extended narrow load (`lb` / `lh`): `load -> ashift -> ashiftrt`.
      const bool is_qi = (variant == 0);
      const RtlMachineMode nm = is_qi ? RtlMachineMode::kQi : RtlMachineMode::kHi;
      const int shift_k = is_qi ? 24 : 16;
      const RtlExpr t1 = MakePseudo(nm);
      const RtlExpr t2 = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr dst = MakePseudo(RtlMachineMode::kSi);
      EmitInsn(blk, RtlExpr::MakeSet(t1, RtlExpr::MakeMem(nm, addr)));
      EmitInsn(blk, RtlExpr::MakeSet(
                        t2, RtlExpr::MakeBinary(RtlOp::kAshift, RtlMachineMode::kSi,
                                                RtlExpr::MakeSubreg(RtlMachineMode::kSi, t1, 0),
                                                RtlExpr::MakeConstInt(shift_k))));
      EmitInsn(blk,
               RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(RtlOp::kAshiftrt, RtlMachineMode::kSi, t2,
                                                         RtlExpr::MakeConstInt(shift_k))),
               {}, /*allow_random_note=*/true, si_pool);
      si_pool->push_back(dst);
    } else if (variant == 2 || variant == 3) {
      // 2-insn zero-extended narrow load (`lbu` / `lhu`): `load -> zero_extend`.
      const bool is_qi = (variant == 2);
      const RtlMachineMode nm = is_qi ? RtlMachineMode::kQi : RtlMachineMode::kHi;
      const RtlExpr t1 = MakePseudo(nm);
      const RtlExpr dst = MakePseudo(RtlMachineMode::kSi);
      EmitInsn(blk, RtlExpr::MakeSet(t1, RtlExpr::MakeMem(nm, addr)));
      EmitInsn(
          blk,
          RtlExpr::MakeSet(dst, RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kSi, t1)),
          {}, /*allow_random_note=*/true, si_pool);
      si_pool->push_back(dst);
    } else if (variant == 4) {
      // Narrow `QI -> HI` zero_extend + use, or narrow store (`sb`/`sh`/store-0).
      if (NextU64() % 2 == 0) {
        const RtlExpr t1 = MakePseudo(RtlMachineMode::kQi);
        const RtlExpr h1 = MakePseudo(RtlMachineMode::kHi);
        const RtlExpr dst = MakePseudo(RtlMachineMode::kSi);
        EmitInsn(blk, RtlExpr::MakeSet(t1, RtlExpr::MakeMem(RtlMachineMode::kQi, addr)));
        EmitInsn(blk, RtlExpr::MakeSet(
                          h1, RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kHi, t1)));
        EmitInsn(blk, RtlExpr::MakeSet(
                          dst, RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kSi, h1)));
        si_pool->push_back(dst);
      } else {
        const bool store_zero = (NextU64() % 2 == 0);
        const RtlMachineMode nm = (NextU64() % 2 == 0) ? RtlMachineMode::kQi : RtlMachineMode::kHi;
        if (store_zero) {
          const RtlExpr z = MakePseudo(nm);
          EmitInsn(blk, RtlExpr::MakeSet(z, RtlExpr::MakeConstInt(0)));
          EmitInsn(blk, RtlExpr::MakeSet(RtlExpr::MakeMem(nm, addr), z));
        } else {
          const RtlExpr src = PickSi(*si_pool);
          const RtlExpr narrow = MakePseudo(nm);
          EmitInsn(blk, RtlExpr::MakeSet(narrow, RtlExpr::MakeSubreg(nm, src, 0)));
          EmitInsn(blk, RtlExpr::MakeSet(RtlExpr::MakeMem(nm, addr), narrow));
        }
      }
    } else if (cfg_.target_64bit && di_pool != nullptr) {
      // 3-insn 64-bit `zero_extendsidi2` / `extendsidi2` from `MEM:SI`.
      const RtlExpr t1 = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr t2 = MakePseudo(RtlMachineMode::kDi);
      const RtlExpr dst = MakePseudo(RtlMachineMode::kDi);
      const RtlOp rshift = (NextU64() % 2 == 0) ? RtlOp::kLshiftrt : RtlOp::kAshiftrt;
      EmitInsn(blk, RtlExpr::MakeSet(t1, RtlExpr::MakeMem(RtlMachineMode::kSi, addr)));
      EmitInsn(blk, RtlExpr::MakeSet(
                        t2, RtlExpr::MakeBinary(RtlOp::kAshift, RtlMachineMode::kDi,
                                                RtlExpr::MakeSubreg(RtlMachineMode::kDi, t1, 0),
                                                RtlExpr::MakeConstInt(32))));
      EmitInsn(blk, RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(rshift, RtlMachineMode::kDi, t2,
                                                              RtlExpr::MakeConstInt(32))));
      di_pool->push_back(dst);
    } else {
      // Fallback 2-insn `lbu` on 32-bit profiles.
      const RtlExpr t1 = MakePseudo(RtlMachineMode::kQi);
      const RtlExpr dst = MakePseudo(RtlMachineMode::kSi);
      EmitInsn(blk, RtlExpr::MakeSet(t1, RtlExpr::MakeMem(RtlMachineMode::kQi, addr)));
      EmitInsn(blk, RtlExpr::MakeSet(
                        dst, RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kSi, t1)));
      si_pool->push_back(dst);
    }
  }

  // Family 1: Compound `MEM(PLUS ...)` addresses (small int, large int, symbol/const, `$sp+4`).
  void EmitCompoundMemAddr(RtlBasicBlock* blk, std::vector<RtlExpr>* si_pool,
                           const std::vector<RtlExpr>& ptr_pool) {
    meta_->emitted_families.insert(static_cast<int>(ConstructFamily::kCompoundMemAddr));
    const int kind = PickRange(0, 4);
    const RtlExpr base =
        (kind == 4) ? RtlExpr::MakeReg(RtlMachineMode::kSi, 29) : PickPtr(ptr_pool);
    const bool is_store = (NextU64() % 3 == 0);
    if (kind == 0 || kind == 4) {
      // Small int offset (kind 4 specifically uses `$sp + 4` to stress `PLUS -> IOR`!).
      const int64_t off = (kind == 4) ? 4 : static_cast<int64_t>(PickRange(1, 32) * 4);
      const RtlExpr addr_reg = MakePseudo(RtlMachineMode::kSi);
      EmitInsn(blk,
               RtlExpr::MakeSet(addr_reg, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi,
                                                              base, RtlExpr::MakeConstInt(off))));
      if (is_store) {
        EmitInsn(blk, RtlExpr::MakeSet(RtlExpr::MakeMem(RtlMachineMode::kSi, addr_reg),
                                       PickSi(*si_pool)));
      } else {
        const RtlExpr dst = MakePseudo(RtlMachineMode::kSi);
        EmitInsn(blk, RtlExpr::MakeSet(dst, RtlExpr::MakeMem(RtlMachineMode::kSi, addr_reg)));
        si_pool->push_back(dst);
      }
    } else if (kind == 1) {
      // 3-insn large int offset: `t1 = 70000; t2 = base + t1; mem(t2)`.
      const int64_t big_off = (NextU64() % 2 == 0) ? 70000 : 131076;
      const RtlExpr t1 = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr t2 = MakePseudo(RtlMachineMode::kSi);
      EmitInsn(blk, RtlExpr::MakeSet(t1, RtlExpr::MakeConstInt(big_off)));
      EmitInsn(blk, RtlExpr::MakeSet(
                        t2, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, base, t1)));
      if (is_store) {
        EmitInsn(blk,
                 RtlExpr::MakeSet(RtlExpr::MakeMem(RtlMachineMode::kSi, t2), PickSi(*si_pool)));
      } else {
        const RtlExpr dst = MakePseudo(RtlMachineMode::kSi);
        EmitInsn(blk, RtlExpr::MakeSet(dst, RtlExpr::MakeMem(RtlMachineMode::kSi, t2)));
        si_pool->push_back(dst);
      }
    } else {
      // 3-insn `symbol_ref` or `const(plus sym off)`: `t1 = sym; t2 = base + t1; mem(t2)`.
      const int64_t sym_off = (kind == 3) ? static_cast<int64_t>(PickRange(1, 8) * 4) : 0;
      const RtlExpr sym = MakeConstPlusSym((NextU64() % 2 == 0) ? "g_buf" : "g_tbl", sym_off);
      const RtlExpr t1 = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr t2 = MakePseudo(RtlMachineMode::kSi);
      EmitInsn(blk, RtlExpr::MakeSet(t1, sym));
      EmitInsn(blk, RtlExpr::MakeSet(
                        t2, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, base, t1)));
      if (is_store) {
        EmitInsn(blk,
                 RtlExpr::MakeSet(RtlExpr::MakeMem(RtlMachineMode::kSi, t2), PickSi(*si_pool)));
      } else {
        const RtlExpr dst = MakePseudo(RtlMachineMode::kSi);
        EmitInsn(blk, RtlExpr::MakeSet(dst, RtlExpr::MakeMem(RtlMachineMode::kSi, t2)));
        si_pool->push_back(dst);
      }
    }
  }

  // Family 2: Mixed `SI` arithmetic, `norsi3` De Morgan test, `large_int` 3->2 splits,
  // and `added_sets_2` live-`i2dest` chains.
  void EmitIntArithAndLargeInt(RtlBasicBlock* blk, std::vector<RtlExpr>* si_pool) {
    meta_->emitted_families.insert(static_cast<int>(ConstructFamily::kIntArithAndLargeInt));
    const RtlExpr a = PickSi(*si_pool);
    const RtlExpr b = PickSi(*si_pool);
    const int variant = PickRange(0, 5);
    if (variant == 0) {
      // 2-insn const-foldable arithmetic (`t = a + c1; d = t + c2`, optionally keeping `t` live!).
      const RtlExpr t = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr d = MakePseudo(RtlMachineMode::kSi);
      const int c1 = PickRange(-40, 40);
      const int c2 = PickRange(-40, 40);
      EmitInsn(blk, RtlExpr::MakeSet(t, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, a,
                                                            RtlExpr::MakeConstInt(c1))));
      EmitInsn(blk,
               RtlExpr::MakeSet(d, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, t,
                                                       RtlExpr::MakeConstInt(c2))),
               {}, /*allow_random_note=*/true, si_pool);
      if (NextU64() % 3 == 0) {
        // Keep `t` live in pool to trigger `added_sets_2` / live-`i2dest` checks!
        si_pool->push_back(t);
      }
      si_pool->push_back(d);
    } else if (variant == 1) {
      // `norsi3` `(ior a b)` + `(not t)` -> exercises verbatim `combine.c:3379` De Morgan!
      const RtlExpr t = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr d = MakePseudo(RtlMachineMode::kSi);
      EmitInsn(blk,
               RtlExpr::MakeSet(t, RtlExpr::MakeBinary(RtlOp::kIor, RtlMachineMode::kSi, a, b)));
      EmitInsn(blk, RtlExpr::MakeSet(d, RtlExpr::MakeUnary(RtlOp::kNot, RtlMachineMode::kSi, t)));
      si_pool->push_back(d);
      meta_->emitted_norsi_pair = true;
    } else if (variant == 2) {
      // 3-insn `large_int` `movsi` `define_split` (`mips.md:3208`) or `FindSplitPoint` `case AND:`.
      if (NextU64() % 2 == 0) {
        const RtlExpr t1 = MakePseudo(RtlMachineMode::kSi);
        const RtlExpr t2 = MakePseudo(RtlMachineMode::kSi);
        const RtlExpr t3 = MakePseudo(RtlMachineMode::kSi);
        const RtlExpr dst = MakePseudo(RtlMachineMode::kSi);
        EmitInsn(blk, RtlExpr::MakeSet(t1, RtlExpr::MakeConstInt(32768)));
        EmitInsn(blk, RtlExpr::MakeSet(t2, RtlExpr::MakeBinary(RtlOp::kAshift, RtlMachineMode::kSi,
                                                               t1, RtlExpr::MakeConstInt(1))));
        EmitInsn(blk, RtlExpr::MakeSet(
                          t3, RtlExpr::MakeBinary(RtlOp::kAnd, RtlMachineMode::kSi, a, t2)));
        EmitInsn(blk, RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(RtlOp::kNe, RtlMachineMode::kSi, t3,
                                                                RtlExpr::MakeConstInt(0))));
        si_pool->push_back(dst);
      } else {
        const RtlExpr t1 = MakePseudo(RtlMachineMode::kSi);
        const RtlExpr t2 = MakePseudo(RtlMachineMode::kSi);
        const RtlExpr dst = MakePseudo(RtlMachineMode::kSi);
        EmitInsn(blk, RtlExpr::MakeSet(t1, RtlExpr::MakeConstInt(0x12340000)));
        EmitInsn(blk, RtlExpr::MakeSet(t2, RtlExpr::MakeBinary(RtlOp::kIor, RtlMachineMode::kSi, t1,
                                                               RtlExpr::MakeConstInt(0x5678))));
        EmitInsn(blk, RtlExpr::MakeSet(
                          dst, RtlExpr::MakeBinary(RtlOp::kXor, RtlMachineMode::kSi, a, t2)));
        si_pool->push_back(dst);
      }
    } else if (variant == 3) {
      // Algebraic unary/binary: `(plus a -1) -> not` -> `neg`, or `(plus a 1) -> neg` -> `not`.
      const RtlExpr t = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr d = MakePseudo(RtlMachineMode::kSi);
      if (NextU64() % 2 == 0) {
        EmitInsn(blk, RtlExpr::MakeSet(t, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, a,
                                                              RtlExpr::MakeConstInt(-1))));
        EmitInsn(blk, RtlExpr::MakeSet(d, RtlExpr::MakeUnary(RtlOp::kNot, RtlMachineMode::kSi, t)));
      } else {
        EmitInsn(blk, RtlExpr::MakeSet(t, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, a,
                                                              RtlExpr::MakeConstInt(1))));
        EmitInsn(blk, RtlExpr::MakeSet(d, RtlExpr::MakeUnary(RtlOp::kNeg, RtlMachineMode::kSi, t)));
      }
      si_pool->push_back(d);
    } else if (variant == 4) {
      // Direct `norsi3` instruction in `.05.flow` + consumer.
      const RtlExpr d = MakePseudo(RtlMachineMode::kSi);
      EmitInsn(blk, RtlExpr::MakeSet(
                        d, RtlExpr::MakeUnary(
                               RtlOp::kNot, RtlMachineMode::kSi,
                               RtlExpr::MakeBinary(RtlOp::kIor, RtlMachineMode::kSi, a, b))));
      si_pool->push_back(d);
      meta_->emitted_norsi_pair = true;
    } else {
      // Fan-in 3-insn pair: `t1 = c1; t2 = c2; d = (a ^ t1) + t2` or `d = t1 + t2`.
      const RtlExpr t1 = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr t2 = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr d = MakePseudo(RtlMachineMode::kSi);
      EmitInsn(blk,
               RtlExpr::MakeSet(t1, RtlExpr::MakeBinary(RtlOp::kXor, RtlMachineMode::kSi, a,
                                                        RtlExpr::MakeConstInt(PickRange(1, 255)))));
      EmitInsn(blk, RtlExpr::MakeSet(t2, RtlExpr::MakeConstInt(PickRange(1, 500))));
      EmitInsn(blk,
               RtlExpr::MakeSet(d, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, t1, t2)));
      si_pool->push_back(d);
    }
  }

  // Family 3: Shifts, masks, & bitfield extracts (`simplify_shift_const`,
  // `simplify_and_const_int`, `make_compound_operation`, `force_to_mode`).
  void EmitShiftMaskBitfield(RtlBasicBlock* blk, std::vector<RtlExpr>* si_pool) {
    meta_->emitted_families.insert(static_cast<int>(ConstructFamily::kShiftMaskBitfield));
    const RtlExpr a = PickSi(*si_pool);
    const RtlExpr b = PickSi(*si_pool);
    const int variant = PickRange(0, 4);
    if (variant == 0) {
      // `(a >> k) & mask` -> `make_extraction` / `zero_extract` / `lshiftrt`.
      const int k = PickRange(1, 16);
      const int mask = (NextU64() % 2 == 0) ? 0xff : ((1 << PickRange(3, 8)) - 1);
      const RtlExpr t = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr d = MakePseudo(RtlMachineMode::kSi);
      EmitInsn(blk, RtlExpr::MakeSet(t, RtlExpr::MakeBinary(RtlOp::kLshiftrt, RtlMachineMode::kSi,
                                                            a, RtlExpr::MakeConstInt(k))));
      EmitInsn(blk, RtlExpr::MakeSet(d, RtlExpr::MakeBinary(RtlOp::kAnd, RtlMachineMode::kSi, t,
                                                            RtlExpr::MakeConstInt(mask))));
      si_pool->push_back(d);
    } else if (variant == 1) {
      // `(a << k1) >> k2` (signed or unsigned) -> shift merging / sign-bit copies.
      const int k1 = PickRange(1, 24);
      const int k2 = PickRange(1, 24);
      const RtlOp rshift = (NextU64() % 2 == 0) ? RtlOp::kAshiftrt : RtlOp::kLshiftrt;
      const RtlExpr t = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr d = MakePseudo(RtlMachineMode::kSi);
      EmitInsn(blk, RtlExpr::MakeSet(t, RtlExpr::MakeBinary(RtlOp::kAshift, RtlMachineMode::kSi, a,
                                                            RtlExpr::MakeConstInt(k1))));
      EmitInsn(blk, RtlExpr::MakeSet(d, RtlExpr::MakeBinary(rshift, RtlMachineMode::kSi, t,
                                                            RtlExpr::MakeConstInt(k2))));
      si_pool->push_back(d);
    } else if (variant == 2) {
      // Cascaded `nonzero_bits` mask redundancy: `t1 = a & 0xff; t2 = t1 & 0xfff` / `t1 | 0x100`.
      const RtlExpr t1 = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr d = MakePseudo(RtlMachineMode::kSi);
      EmitInsn(blk, RtlExpr::MakeSet(t1, RtlExpr::MakeBinary(RtlOp::kAnd, RtlMachineMode::kSi, a,
                                                             RtlExpr::MakeConstInt(0xff))));
      if (NextU64() % 2 == 0) {
        EmitInsn(blk, RtlExpr::MakeSet(d, RtlExpr::MakeBinary(RtlOp::kAnd, RtlMachineMode::kSi, t1,
                                                              RtlExpr::MakeConstInt(0xfff))));
      } else {
        EmitInsn(blk, RtlExpr::MakeSet(d, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, t1,
                                                              RtlExpr::MakeConstInt(0x100))));
      }
      si_pool->push_back(d);
    } else if (variant == 3) {
      // `(a << k) + (b << k)` or distributive bitfield `(a & 0xff) | ((b & 0xff) << 8)`.
      const RtlExpr t1 = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr t2 = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr t3 = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr d = MakePseudo(RtlMachineMode::kSi);
      EmitInsn(blk, RtlExpr::MakeSet(t1, RtlExpr::MakeBinary(RtlOp::kAnd, RtlMachineMode::kSi, a,
                                                             RtlExpr::MakeConstInt(0xff))));
      EmitInsn(blk, RtlExpr::MakeSet(t2, RtlExpr::MakeBinary(RtlOp::kAnd, RtlMachineMode::kSi, b,
                                                             RtlExpr::MakeConstInt(0xff))));
      EmitInsn(blk, RtlExpr::MakeSet(t3, RtlExpr::MakeBinary(RtlOp::kAshift, RtlMachineMode::kSi,
                                                             t2, RtlExpr::MakeConstInt(8))));
      EmitInsn(blk,
               RtlExpr::MakeSet(d, RtlExpr::MakeBinary(RtlOp::kIor, RtlMachineMode::kSi, t1, t3)));
      si_pool->push_back(d);
    } else {
      // Sign-bit extraction `(a >> 31) ^ 1` -> `(ge a 0)` (`combine.c:4741-4745`!).
      const RtlExpr t = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr d = MakePseudo(RtlMachineMode::kSi);
      EmitInsn(blk, RtlExpr::MakeSet(t, RtlExpr::MakeBinary(RtlOp::kLshiftrt, RtlMachineMode::kSi,
                                                            a, RtlExpr::MakeConstInt(31))));
      EmitInsn(blk, RtlExpr::MakeSet(d, RtlExpr::MakeBinary(RtlOp::kXor, RtlMachineMode::kSi, t,
                                                            RtlExpr::MakeConstInt(1))));
      si_pool->push_back(d);
    }
  }

  // Family 4: SCC comparisons (`lt`/`le`/`gt`/`ltu`/`leu`/`gtu`/`eq`/`ne`) &
  // `STORE_FLAG_VALUE == 1` collapses (`combine.c:3713-3760, 8938-9029`).
  void EmitSccAndCompare(RtlBasicBlock* blk, std::vector<RtlExpr>* si_pool) {
    meta_->emitted_families.insert(static_cast<int>(ConstructFamily::kSccAndCompare));
    const RtlExpr a = PickSi(*si_pool);
    const RtlExpr b = PickDistinct(*si_pool, a);
    const int variant = PickRange(0, 4);
    if (variant == 0 || variant == 1) {
      // `t = c + 1; d = lt/ltu(a, t)` -> `sle_si_const` / `sleu_si_const`!
      const bool is_unsigned = (variant == 1);
      static constexpr int kBounds[] = {0, 1, 10, 255, 32766, 32767};
      const int c = kBounds[NextU64() % 6];
      const RtlOp cmp_op = is_unsigned ? RtlOp::kLtu : RtlOp::kLt;
      meta_->emitted_cmp_ops.insert(cmp_op);
      meta_->emitted_cmp_ops.insert(is_unsigned ? RtlOp::kLeu : RtlOp::kLe);
      const RtlExpr t = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr d = MakePseudo(RtlMachineMode::kSi);
      EmitInsn(blk, RtlExpr::MakeSet(t, RtlExpr::MakeConstInt(c + 1)));
      EmitInsn(blk, RtlExpr::MakeSet(d, RtlExpr::MakeBinary(cmp_op, RtlMachineMode::kSi, a, t)), {},
               /*allow_random_note=*/true, si_pool);
      si_pool->push_back(d);
    } else if (variant == 2) {
      // `STORE_FLAG_VALUE == 1` collapse: `t = lt/gt/ltu/gtu(a, b); d = xor(t, 1) / eq(t, 0) /
      // ne(t, 0)`.
      static constexpr RtlOp kSccOps[] = {RtlOp::kLt, RtlOp::kGt, RtlOp::kLtu, RtlOp::kGtu};
      const RtlOp scc_op = kSccOps[NextU64() % 4];
      meta_->emitted_cmp_ops.insert(scc_op);
      const RtlExpr t = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr d = MakePseudo(RtlMachineMode::kSi);
      EmitInsn(blk, RtlExpr::MakeSet(t, RtlExpr::MakeBinary(scc_op, RtlMachineMode::kSi, a, b)));
      const int wrap = PickRange(0, 3);
      if (wrap == 0) {
        EmitInsn(blk, RtlExpr::MakeSet(d, RtlExpr::MakeBinary(RtlOp::kXor, RtlMachineMode::kSi, t,
                                                              RtlExpr::MakeConstInt(1))));
      } else if (wrap == 1) {
        meta_->emitted_cmp_ops.insert(RtlOp::kEq);
        EmitInsn(blk, RtlExpr::MakeSet(d, RtlExpr::MakeBinary(RtlOp::kEq, RtlMachineMode::kSi, t,
                                                              RtlExpr::MakeConstInt(0))));
      } else if (wrap == 2) {
        meta_->emitted_cmp_ops.insert(RtlOp::kNe);
        EmitInsn(blk, RtlExpr::MakeSet(d, RtlExpr::MakeBinary(RtlOp::kNe, RtlMachineMode::kSi, t,
                                                              RtlExpr::MakeConstInt(0))));
      } else {
        EmitInsn(blk, RtlExpr::MakeSet(d, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, t,
                                                              RtlExpr::MakeConstInt(-1))));
      }
      si_pool->push_back(d);
    } else if (variant == 3) {
      // `seq_si_zero` / `sne_si_zero` from `(xor a b)` or `(minus a b)`.
      const RtlOp pre_op = (NextU64() % 2 == 0) ? RtlOp::kXor : RtlOp::kMinus;
      const RtlOp cmp_op = (NextU64() % 2 == 0) ? RtlOp::kEq : RtlOp::kNe;
      meta_->emitted_cmp_ops.insert(cmp_op);
      const RtlExpr t = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr d = MakePseudo(RtlMachineMode::kSi);
      EmitInsn(blk, RtlExpr::MakeSet(t, RtlExpr::MakeBinary(pre_op, RtlMachineMode::kSi, a, b)));
      EmitInsn(blk, RtlExpr::MakeSet(d, RtlExpr::MakeBinary(cmp_op, RtlMachineMode::kSi, t,
                                                            RtlExpr::MakeConstInt(0))));
      si_pool->push_back(d);
    } else {
      // Direct `le`/`leu` with small constant + `plus` consumer.
      const RtlOp cmp_op = (NextU64() % 2 == 0) ? RtlOp::kLe : RtlOp::kLeu;
      meta_->emitted_cmp_ops.insert(cmp_op);
      const RtlExpr d = MakePseudo(RtlMachineMode::kSi);
      EmitInsn(blk,
               RtlExpr::MakeSet(d, RtlExpr::MakeBinary(cmp_op, RtlMachineMode::kSi, a,
                                                       RtlExpr::MakeConstInt(PickRange(1, 50)))));
      si_pool->push_back(d);
    }
  }

  // Family 5: `divmodsi4` / `udivmodsi4` & `mulsi3_internal` (`PARALLEL` + `i3_subst_into_i2`).
  void EmitDivModAndMul(RtlBasicBlock* blk, std::vector<RtlExpr>* si_pool) {
    meta_->emitted_families.insert(static_cast<int>(ConstructFamily::kDivModAndMul));
    const RtlExpr a = PickSi(*si_pool);
    const RtlExpr b = PickSi(*si_pool);
    const int variant = PickRange(0, 3);
    if (variant == 0 || (variant == 1 && cfg_.optimize_level > 0)) {
      if (cfg_.optimize_level > 0) {
        // `divmodsi4` / `udivmodsi4` with optional adjacent copy (`i3_subst_into_i2`!) or
        // constant divisor `1` (testing clobber-strip + unused-SET drop!).
        const bool is_unsigned = (NextU64() % 2 == 0);
        const RtlOp div_op = is_unsigned ? RtlOp::kUdiv : RtlOp::kDiv;
        const RtlOp mod_op = is_unsigned ? RtlOp::kUmod : RtlOp::kMod;
        RtlExpr divisor = b;
        if (variant == 1 && (NextU64() % 3 == 0)) {
          divisor = MakePseudo(RtlMachineMode::kSi);
          EmitInsn(blk, RtlExpr::MakeSet(divisor, RtlExpr::MakeConstInt(1)));
        }
        const RtlExpr q = MakePseudo(RtlMachineMode::kSi);
        const RtlExpr r = MakePseudo(RtlMachineMode::kSi);
        EmitInsn(
            blk,
            RtlExpr::MakeParallel({
                RtlExpr::MakeSet(q, RtlExpr::MakeBinary(div_op, RtlMachineMode::kSi, a, divisor)),
                RtlExpr::MakeSet(r, RtlExpr::MakeBinary(mod_op, RtlMachineMode::kSi, a, divisor)),
                MakeClobberScratch(RtlMachineMode::kSi),
                MakeClobberScratch(RtlMachineMode::kSi),
                MakeClobberScratch(RtlMachineMode::kSi),
            }));
        const int use_mode = PickRange(0, 2);
        if (use_mode == 0) {
          // Quotient copied immediately -> exercises `i3_subst_into_i2` (`combine.c:1273-1334`).
          const RtlExpr dst = MakePseudo(RtlMachineMode::kSi);
          EmitInsn(blk, RtlExpr::MakeSet(dst, q));
          si_pool->push_back(dst);
        } else if (use_mode == 1) {
          // Remainder only -> quotient gets `REG_UNUSED`.
          const RtlExpr dst = MakePseudo(RtlMachineMode::kSi);
          EmitInsn(blk, RtlExpr::MakeSet(dst, r));
          si_pool->push_back(dst);
        } else {
          // Both quotient and remainder live!
          const RtlExpr dst = MakePseudo(RtlMachineMode::kSi);
          EmitInsn(blk, RtlExpr::MakeSet(
                            dst, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, q, r)));
          si_pool->push_back(dst);
        }
      } else {
        // At `-O0`, MIPS uses single-SET `divsi3` (`mips.md:1385`, `!optimize`).
        const RtlExpr q = MakePseudo(RtlMachineMode::kSi);
        EmitInsn(
            blk,
            RtlExpr::MakeParallel({
                RtlExpr::MakeSet(q, RtlExpr::MakeBinary(RtlOp::kDiv, RtlMachineMode::kSi, a, b)),
                MakeClobberScratch(RtlMachineMode::kSi),
                MakeClobberScratch(RtlMachineMode::kSi),
                MakeClobberScratch(RtlMachineMode::kSi),
            }));
        si_pool->push_back(q);
      }
    } else {
      // `mulsi3_internal` (2 scratches on `!is_r4000`) / `mulsi3_r4000` (3 scratches on
      // `is_r4000`).
      const RtlExpr p = MakePseudo(RtlMachineMode::kSi);
      std::vector<RtlExpr> elems = {
          RtlExpr::MakeSet(p, RtlExpr::MakeBinary(RtlOp::kMult, RtlMachineMode::kSi, a, b)),
          MakeClobberScratch(RtlMachineMode::kSi),
          MakeClobberScratch(RtlMachineMode::kSi),
      };
      if (cfg_.is_r4000) {
        elems.push_back(MakeClobberScratch(RtlMachineMode::kSi));
      }
      EmitInsn(blk, RtlExpr::MakeParallel(std::move(elems)));
      if (NextU64() % 2 == 0) {
        const RtlExpr dst = MakePseudo(RtlMachineMode::kSi);
        EmitInsn(blk, RtlExpr::MakeSet(dst, p));
        si_pool->push_back(dst);
      } else {
        si_pool->push_back(p);
      }
    }
  }

  // Family 6: `SF`/`DF` arithmetic, `floatsi{sf,df}2(mem)`, and `fix_trunc{sf,df}si2 -> mem`
  // (`i3_subst_into_i2`).
  void EmitFloatAndFix(RtlBasicBlock* blk, std::vector<RtlExpr>* si_pool,
                       const std::vector<RtlExpr>& ptr_pool, std::vector<RtlExpr>* sf_pool,
                       std::vector<RtlExpr>* df_pool) {
    meta_->emitted_families.insert(static_cast<int>(ConstructFamily::kFloatAndFix));
    const RtlExpr base = PickPtr(ptr_pool);
    const int off = PickRange(0, 3) * 8;
    const RtlExpr addr = (off == 0) ? base
                                    : RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, base,
                                                          RtlExpr::MakeConstInt(off));
    const int variant = PickRange(0, 4);
    if (variant == 0 || variant == 1) {
      // `load:SI` -> `floatsi{sf,df}2`: combines to `(float:{SF,DF} (mem:SI addr))`!
      const bool is_df = (variant == 1);
      const RtlMachineMode fm = is_df ? RtlMachineMode::kDf : RtlMachineMode::kSf;
      const RtlExpr t = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr f = MakePseudo(fm);
      EmitInsn(blk, RtlExpr::MakeSet(t, RtlExpr::MakeMem(RtlMachineMode::kSi, addr)));
      EmitInsn(blk, RtlExpr::MakeSet(f, RtlExpr::MakeUnary(RtlOp::kFloat, fm, t)));
      if (is_df) {
        df_pool->push_back(f);
      } else {
        sf_pool->push_back(f);
      }
    } else if (variant == 2 || variant == 3) {
      // `fix_trunc{sf,df}si2` -> adjacent store to `MEM:SI` (`i3_subst_into_i2`!).
      const bool is_df = (variant == 3);
      const RtlMachineMode fm = is_df ? RtlMachineMode::kDf : RtlMachineMode::kSf;
      const RtlExpr fsrc = is_df ? PickFrom(*df_pool) : PickFrom(*sf_pool);
      const RtlExpr t = MakePseudo(RtlMachineMode::kSi);
      EmitInsn(blk,
               RtlExpr::MakeParallel({
                   RtlExpr::MakeSet(t, RtlExpr::MakeUnary(RtlOp::kFix, RtlMachineMode::kSi, fsrc)),
                   MakeClobberScratch(RtlMachineMode::kSi),
                   MakeClobberScratch(fm),
               }));
      if (NextU64() % 3 != 0) {
        EmitInsn(blk, RtlExpr::MakeSet(RtlExpr::MakeMem(RtlMachineMode::kSi, addr), t));
      } else {
        si_pool->push_back(t);
      }
    } else {
      // FP binary / unary / extend / truncate.
      const bool is_df = (NextU64() % 2 == 0);
      if (is_df) {
        const RtlExpr f1 = PickFrom(*df_pool);
        const RtlExpr f2 = PickFrom(*df_pool);
        const RtlExpr d = MakePseudo(RtlMachineMode::kDf);
        const int op_sel = PickRange(0, 3);
        if (op_sel == 0) {
          EmitInsn(blk, RtlExpr::MakeSet(
                            d, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kDf, f1, f2)));
        } else if (op_sel == 1) {
          EmitInsn(blk, RtlExpr::MakeSet(
                            d, RtlExpr::MakeBinary(RtlOp::kMult, RtlMachineMode::kDf, f1, f2)));
        } else if (op_sel == 2) {
          const RtlExpr s = PickFrom(*sf_pool);
          EmitInsn(blk, RtlExpr::MakeSet(
                            d, RtlExpr::MakeUnary(RtlOp::kFloatExtend, RtlMachineMode::kDf, s)));
        } else {
          EmitInsn(blk,
                   RtlExpr::MakeSet(d, RtlExpr::MakeUnary(RtlOp::kNeg, RtlMachineMode::kDf, f1)));
        }
        df_pool->push_back(d);
      } else {
        const RtlExpr f1 = PickFrom(*sf_pool);
        const RtlExpr f2 = PickFrom(*sf_pool);
        const RtlExpr d = MakePseudo(RtlMachineMode::kSf);
        if (NextU64() % 2 == 0) {
          EmitInsn(blk, RtlExpr::MakeSet(
                            d, RtlExpr::MakeBinary(RtlOp::kMinus, RtlMachineMode::kSf, f1, f2)));
        } else {
          const RtlExpr dfv = PickFrom(*df_pool);
          EmitInsn(blk, RtlExpr::MakeSet(d, RtlExpr::MakeUnary(RtlOp::kFloatTruncate,
                                                               RtlMachineMode::kSf, dfv)));
        }
        sf_pool->push_back(d);
      }
    }
  }

  // Family 7: MIPS4 `fmadd`/`msub`/`nmadd`/`nmsub` (`mips_isa >= 4`) &
  // R4650 `madsi` (`target_mad`), with valid FP/int fallback on other ISAs.
  void EmitMips4AndMad(RtlBasicBlock* blk, std::vector<RtlExpr>* si_pool,
                       std::vector<RtlExpr>* sf_pool, std::vector<RtlExpr>* df_pool) {
    meta_->emitted_families.insert(static_cast<int>(ConstructFamily::kMips4AndMad));
    if (cfg_.mips_isa >= 4 && cfg_.target_hard_float) {
      const bool is_df = (NextU64() % 2 == 0);
      const RtlMachineMode fm = is_df ? RtlMachineMode::kDf : RtlMachineMode::kSf;
      auto* pool = is_df ? df_pool : sf_pool;
      const RtlExpr f1 = PickFrom(*pool);
      const RtlExpr f2 = PickFrom(*pool);
      const RtlExpr f3 = PickFrom(*pool);
      const RtlExpr prod = MakePseudo(fm);
      const RtlExpr dst = MakePseudo(fm);
      EmitInsn(blk, RtlExpr::MakeSet(prod, RtlExpr::MakeBinary(RtlOp::kMult, fm, f1, f2)));
      const int kind = PickRange(0, 3);
      if (kind == 0) {
        // `madd.{s,d}`: `prod + f3`
        EmitInsn(blk, RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(RtlOp::kPlus, fm, prod, f3)));
      } else if (kind == 1) {
        // `msub.{s,d}`: `prod - f3`
        EmitInsn(blk, RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(RtlOp::kMinus, fm, prod, f3)));
      } else if (kind == 2) {
        // `nmsub.{s,d}`: `f3 - prod`
        EmitInsn(blk, RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(RtlOp::kMinus, fm, f3, prod)));
      } else {
        // `nmadd.{s,d}` (3-insn): `prod = f1 * f2; sum = prod + f3; dst = -sum`
        const RtlExpr sum = MakePseudo(fm);
        EmitInsn(blk, RtlExpr::MakeSet(sum, RtlExpr::MakeBinary(RtlOp::kPlus, fm, prod, f3)));
        EmitInsn(blk, RtlExpr::MakeSet(dst, RtlExpr::MakeUnary(RtlOp::kNeg, fm, sum)));
      }
      pool->push_back(dst);
      return;
    }
    if (cfg_.target_mad) {
      // R4650 `madsi`: `mulsi3_internal` feeding `(set acc (plus t acc))`.
      const RtlExpr a = PickSi(*si_pool);
      const RtlExpr b = PickSi(*si_pool);
      const RtlExpr acc = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr prod = MakePseudo(RtlMachineMode::kSi);
      EmitInsn(blk, RtlExpr::MakeSet(acc, PickSi(*si_pool)));
      EmitInsn(
          blk,
          RtlExpr::MakeParallel({
              RtlExpr::MakeSet(prod, RtlExpr::MakeBinary(RtlOp::kMult, RtlMachineMode::kSi, a, b)),
              MakeClobberScratch(RtlMachineMode::kSi),
              MakeClobberScratch(RtlMachineMode::kSi),
          }));
      EmitInsn(blk, RtlExpr::MakeSet(
                        acc, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, prod, acc)));
      si_pool->push_back(acc);
      return;
    }
    // Non-MIPS4 / non-MAD fallback: FP multiply-add chain (must NOT fuse on MIPS1/3).
    const RtlExpr f1 = PickFrom(*df_pool);
    const RtlExpr f2 = PickFrom(*df_pool);
    const RtlExpr f3 = PickFrom(*df_pool);
    const RtlExpr prod = MakePseudo(RtlMachineMode::kDf);
    const RtlExpr dst = MakePseudo(RtlMachineMode::kDf);
    EmitInsn(blk, RtlExpr::MakeSet(prod,
                                   RtlExpr::MakeBinary(RtlOp::kMult, RtlMachineMode::kDf, f1, f2)));
    EmitInsn(blk, RtlExpr::MakeSet(
                      dst, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kDf, prod, f3)));
    df_pool->push_back(dst);
  }

  // Family 8: `volatile` memory (`mem/v`) + `CALL_INSN` with explicit `call_fusage`
  // + constant vs non-constant values crossing the call barrier (`combine.c:929`).
  void EmitVolatileAndCallBarrier(RtlBasicBlock* blk, std::vector<RtlExpr>* si_pool,
                                  const std::vector<RtlExpr>& ptr_pool) {
    meta_->emitted_families.insert(static_cast<int>(ConstructFamily::kVolatileAndCallBarrier));
    const RtlExpr base = PickPtr(ptr_pool);
    const int variant = PickRange(0, 2);
    if (variant == 0 || variant == 2) {
      // `mem/v` load or store interleaved with a combinable pair!
      RtlFlags vol_flags;
      vol_flags.volatil = true;
      const RtlMachineMode vm = (NextU64() % 2 == 0) ? RtlMachineMode::kSi : RtlMachineMode::kQi;
      const RtlExpr vmem = RtlExpr::MakeMem(vm, base, vol_flags);
      const RtlExpr c_tmp = MakePseudo(RtlMachineMode::kSi);
      EmitInsn(blk, RtlExpr::MakeSet(c_tmp, RtlExpr::MakeConstInt(PickRange(3, 50))));
      if (NextU64() % 2 == 0) {
        const RtlExpr vdst = MakePseudo(vm);
        EmitInsn(blk, RtlExpr::MakeSet(vdst, vmem));
        if (vm == RtlMachineMode::kSi) {
          const RtlExpr out = MakePseudo(RtlMachineMode::kSi);
          EmitInsn(blk, RtlExpr::MakeSet(out, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi,
                                                                  vdst, c_tmp)));
          si_pool->push_back(out);
        } else {
          const RtlExpr ext = MakePseudo(RtlMachineMode::kSi);
          EmitInsn(blk, RtlExpr::MakeSet(ext, RtlExpr::MakeUnary(RtlOp::kZeroExtend,
                                                                 RtlMachineMode::kSi, vdst)));
          const RtlExpr out = MakePseudo(RtlMachineMode::kSi);
          EmitInsn(blk, RtlExpr::MakeSet(out, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi,
                                                                  ext, c_tmp)));
          si_pool->push_back(out);
        }
      } else {
        const RtlExpr val = (vm == RtlMachineMode::kSi)
                                ? PickSi(*si_pool)
                                : RtlExpr::MakeSubreg(vm, PickSi(*si_pool), 0);
        EmitInsn(blk, RtlExpr::MakeSet(vmem, val));
        const RtlExpr out = MakePseudo(RtlMachineMode::kSi);
        EmitInsn(blk, RtlExpr::MakeSet(out, RtlExpr::MakeBinary(RtlOp::kXor, RtlMachineMode::kSi,
                                                                PickSi(*si_pool), c_tmp)));
        si_pool->push_back(out);
      }
      meta_->emitted_volatile_mem = true;
    }
    if (variant == 1 || variant == 2) {
      // `CALL_INSN` with explicit `call_fusage` (`(use $a0)` / `(use $a1)`),
      // plus both a constant and a non-constant producer before the call used after!
      const RtlExpr pre_const = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr pre_nonconst = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr arg0 = RtlExpr::MakeReg(RtlMachineMode::kSi, 4);
      const RtlExpr arg1 = RtlExpr::MakeReg(RtlMachineMode::kSi, 5);
      EmitInsn(blk, RtlExpr::MakeSet(pre_const, RtlExpr::MakeConstInt(PickRange(5, 99))));
      EmitInsn(blk,
               RtlExpr::MakeSet(pre_nonconst,
                                RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi,
                                                    PickSi(*si_pool), RtlExpr::MakeConstInt(3))));
      EmitInsn(blk, RtlExpr::MakeSet(arg0, PickSi(*si_pool)));
      std::vector<RtlExpr> fusage = {RtlExpr::MakeUse(arg0)};
      if (NextU64() % 2 == 0) {
        EmitInsn(blk, RtlExpr::MakeSet(arg1, PickSi(*si_pool)));
        fusage.push_back(RtlExpr::MakeUse(arg1));
      }
      const RtlExpr call_expr = RtlExpr::MakeCall(
          RtlExpr::MakeMem(RtlMachineMode::kQi,
                           RtlExpr::MakeSymbolRef(RtlMachineMode::kSi, "ext_fuzz_fn")),
          RtlExpr::MakeConstInt(0));
      const bool returns_val = (NextU64() % 2 == 0);
      const RtlExpr v0 = RtlExpr::MakeReg(RtlMachineMode::kSi, 2);
      const RtlExpr clob_ra = RtlExpr::MakeClobber(RtlExpr::MakeReg(RtlMachineMode::kSi, 31));
      if (returns_val) {
        blk->AddInsn(FormatCallInsn(
            RtlExpr::MakeParallel({RtlExpr::MakeSet(v0, call_expr), clob_ra}), std::move(fusage)));
      } else {
        blk->AddInsn(
            FormatCallInsn(RtlExpr::MakeParallel({call_expr, clob_ra}), std::move(fusage)));
      }
      const RtlExpr post1 = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr post2 = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr call_base = returns_val ? v0 : PickSi(*si_pool);
      EmitInsn(blk, RtlExpr::MakeSet(post1, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi,
                                                                call_base, pre_const)));
      EmitInsn(blk, RtlExpr::MakeSet(post2, RtlExpr::MakeBinary(RtlOp::kXor, RtlMachineMode::kSi,
                                                                post1, pre_nonconst)));
      si_pool->push_back(post2);
      meta_->emitted_call_fusage = true;
    }
  }

  // Family 9: `DImode` operations (both `TARGET_64BIT` combiner-only idioms and
  // 32-bit `-mips1` `DImode` 32-bit `HOST_WIDE_INT` short-circuit patterns!).
  void EmitDiModeOps(RtlBasicBlock* blk, std::vector<RtlExpr>* si_pool,
                     std::vector<RtlExpr>* di_pool) {
    meta_->emitted_families.insert(static_cast<int>(ConstructFamily::kDiModeOps));
    const RtlExpr d1 = PickFrom(*di_pool);
    const RtlExpr d2 = PickFrom(*di_pool);
    if (cfg_.target_64bit) {
      const int variant = PickRange(0, 3);
      if (variant == 0) {
        // `addsi3_internal_2` / `subsi3_internal_2` (`sign_extend:DI(plus/minus:SI)`).
        const RtlExpr a = PickSi(*si_pool);
        const RtlExpr b = PickSi(*si_pool);
        const RtlOp op = (NextU64() % 2 == 0) ? RtlOp::kPlus : RtlOp::kMinus;
        const RtlExpr t1 = MakePseudo(RtlMachineMode::kSi);
        const RtlExpr t2 = MakePseudo(RtlMachineMode::kDi);
        const RtlExpr dst = MakePseudo(RtlMachineMode::kDi);
        EmitInsn(blk, RtlExpr::MakeSet(t1, RtlExpr::MakeBinary(op, RtlMachineMode::kSi, a, b)));
        EmitInsn(blk, RtlExpr::MakeSet(
                          t2, RtlExpr::MakeBinary(RtlOp::kAshift, RtlMachineMode::kDi,
                                                  RtlExpr::MakeSubreg(RtlMachineMode::kDi, t1, 0),
                                                  RtlExpr::MakeConstInt(32))));
        EmitInsn(blk,
                 RtlExpr::MakeSet(dst, RtlExpr::MakeBinary(RtlOp::kAshiftrt, RtlMachineMode::kDi,
                                                           t2, RtlExpr::MakeConstInt(32))));
        di_pool->push_back(dst);
      } else if (variant == 1) {
        // `truncate:SI(shift:DI)`: `t = d1 >> k; s = truncate:SI(t)`.
        const RtlOp sop = (NextU64() % 2 == 0) ? RtlOp::kAshiftrt : RtlOp::kLshiftrt;
        const RtlExpr t = MakePseudo(RtlMachineMode::kDi);
        const RtlExpr s = MakePseudo(RtlMachineMode::kSi);
        EmitInsn(blk,
                 RtlExpr::MakeSet(t, RtlExpr::MakeBinary(sop, RtlMachineMode::kDi, d1,
                                                         RtlExpr::MakeConstInt(PickRange(1, 32)))));
        EmitInsn(blk,
                 RtlExpr::MakeSet(s, RtlExpr::MakeUnary(RtlOp::kTruncate, RtlMachineMode::kSi, t)));
        si_pool->push_back(s);
      } else if (variant == 2) {
        // `zero_extend:SI(truncate:QI/HI(d1))`.
        const RtlMachineMode nm = (NextU64() % 2 == 0) ? RtlMachineMode::kQi : RtlMachineMode::kHi;
        const RtlExpr t = MakePseudo(nm);
        const RtlExpr s = MakePseudo(RtlMachineMode::kSi);
        EmitInsn(blk, RtlExpr::MakeSet(t, RtlExpr::MakeUnary(RtlOp::kTruncate, nm, d1)));
        EmitInsn(blk, RtlExpr::MakeSet(
                          s, RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kSi, t)));
        si_pool->push_back(s);
      } else {
        // `DImode` arithmetic & logical chain.
        const RtlExpr t = MakePseudo(RtlMachineMode::kDi);
        const RtlExpr dst = MakePseudo(RtlMachineMode::kDi);
        EmitInsn(blk, RtlExpr::MakeSet(t, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kDi, d1,
                                                              RtlExpr::MakeConstInt(17))));
        EmitInsn(blk, RtlExpr::MakeSet(
                          dst, RtlExpr::MakeBinary(RtlOp::kXor, RtlMachineMode::kDi, t, d2)));
        di_pool->push_back(dst);
      }
    } else {
      // 32-bit `-mips1` `DImode` (`!TARGET_64BIT`): `anddi3`/`iordi3`/`xordi3` and `adddi3`
      // (`PARALLEL` with `(clobber (reg:SI <scratch>))`).
      const RtlExpr t = MakePseudo(RtlMachineMode::kDi);
      const RtlExpr dst = MakePseudo(RtlMachineMode::kDi);
      if (NextU64() % 2 == 0) {
        EmitInsn(blk, RtlExpr::MakeSet(
                          t, RtlExpr::MakeBinary(RtlOp::kXor, RtlMachineMode::kDi, d1, d2)));
        EmitInsn(blk, RtlExpr::MakeSet(
                          dst, RtlExpr::MakeBinary(RtlOp::kIor, RtlMachineMode::kDi, t, d1)));
      } else {
        const RtlExpr clob = MakePseudo(RtlMachineMode::kSi);
        EmitInsn(blk, RtlExpr::MakeParallel({
                          RtlExpr::MakeSet(t, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kDi,
                                                                  d1, RtlExpr::MakeConstInt(7))),
                          RtlExpr::MakeClobber(clob),
                      }));
        EmitInsn(blk, RtlExpr::MakeSet(
                          dst, RtlExpr::MakeBinary(RtlOp::kAnd, RtlMachineMode::kDi, t, d2)));
      }
      di_pool->push_back(dst);
    }
  }

  void EmitFamily(ConstructFamily fam, RtlBasicBlock* blk, std::vector<RtlExpr>* si_pool,
                  const std::vector<RtlExpr>& ptr_pool, std::vector<RtlExpr>* di_pool,
                  std::vector<RtlExpr>* sf_pool, std::vector<RtlExpr>* df_pool) {
    switch (fam) {
      case ConstructFamily::kNarrowLoadStore:
        EmitNarrowLoadStore(blk, si_pool, ptr_pool, di_pool);
        break;
      case ConstructFamily::kCompoundMemAddr:
        EmitCompoundMemAddr(blk, si_pool, ptr_pool);
        break;
      case ConstructFamily::kIntArithAndLargeInt:
        EmitIntArithAndLargeInt(blk, si_pool);
        break;
      case ConstructFamily::kShiftMaskBitfield:
        EmitShiftMaskBitfield(blk, si_pool);
        break;
      case ConstructFamily::kSccAndCompare:
        EmitSccAndCompare(blk, si_pool);
        break;
      case ConstructFamily::kDivModAndMul:
        EmitDivModAndMul(blk, si_pool);
        break;
      case ConstructFamily::kFloatAndFix:
        EmitFloatAndFix(blk, si_pool, ptr_pool, sf_pool, df_pool);
        break;
      case ConstructFamily::kMips4AndMad:
        EmitMips4AndMad(blk, si_pool, sf_pool, df_pool);
        break;
      case ConstructFamily::kVolatileAndCallBarrier:
        EmitVolatileAndCallBarrier(blk, si_pool, ptr_pool);
        break;
      case ConstructFamily::kDiModeOps:
        EmitDiModeOps(blk, si_pool, di_pool);
        break;
    }
  }

  // Emits a conditional branch ending `blk` targeting `label_tok`.
  // Covers all 10 integer comparison ops (`eq`/`ne`/`lt`/`le`/`gt`/`ge`/`ltu`/`leu`/`gtu`/`geu`),
  // branch-equality folds (`xor`/`minus` + `branch_zero`), SCC + `branch_zero`, and FP `CC_FP`.
  void EmitConditionalBranch(RtlBasicBlock* blk, std::string_view label_tok,
                             const std::vector<RtlExpr>& si_pool,
                             const std::vector<RtlExpr>& df_pool, bool prefer_fp) {
    const RtlExpr target_lbl = RtlExpr::MakeSymbolicLabelRef(std::string(label_tok));
    const bool invert_arms = (NextU64() % 2 == 0);
    const RtlExpr then_e = invert_arms ? RtlExpr::MakePc() : target_lbl;
    const RtlExpr else_e = invert_arms ? target_lbl : RtlExpr::MakePc();

    if (prefer_fp && cfg_.target_hard_float && !df_pool.empty()) {
      const RtlExpr f1 = PickFrom(df_pool);
      const RtlExpr f2 = PickDistinct(df_pool, f1);
      // Per `mips.md:5574-5785` & `mips.h:3032-3035` (`SELECT_CC_MODE`):
      // only `NE` uses `CC_REV_FP`; `EQ`/`LT`/`LE`/`GT`/`GE` all use `CC_FP`.
      static constexpr std::pair<RtlOp, bool> kFpCmps[] = {
          {RtlOp::kEq, false}, {RtlOp::kLt, false}, {RtlOp::kLe, false},
          {RtlOp::kNe, true},  {RtlOp::kGt, false}, {RtlOp::kGe, false},
      };
      const auto [op, rev] = kFpCmps[NextU64() % 6];
      meta_->emitted_cmp_ops.insert(op);
      const RtlExpr cc = MakeCcFpReg(rev);
      EmitInsn(blk, RtlExpr::MakeSet(cc, MakeCcFpBinary(op, rev, f1, f2)));
      const RtlOp br_op = (NextU64() % 2 == 0) ? RtlOp::kNe : RtlOp::kEq;
      EmitInsn(blk, RtlExpr::MakeSet(RtlExpr::MakePc(),
                                     RtlExpr::MakeIfThenElse(
                                         MakeCcFpBinary(br_op, rev, cc, RtlExpr::MakeConstInt(0)),
                                         then_e, else_e, RtlMachineMode::kNone)));
      return;
    }

    const RtlExpr a = PickSi(si_pool);
    const RtlExpr b = PickDistinct(si_pool, a);
    const int style = PickRange(0, 3);
    if (style == 0) {
      // `xor` or `minus` feeding `branch_zero` -> folds to `branch_equality`!
      const RtlOp pre_op = (NextU64() % 2 == 0) ? RtlOp::kXor : RtlOp::kMinus;
      const RtlOp br_op = (NextU64() % 2 == 0) ? RtlOp::kEq : RtlOp::kNe;
      meta_->emitted_cmp_ops.insert(br_op);
      const RtlExpr t = MakePseudo(RtlMachineMode::kSi);
      EmitInsn(blk, RtlExpr::MakeSet(t, RtlExpr::MakeBinary(pre_op, RtlMachineMode::kSi, a, b)));
      EmitInsn(blk, RtlExpr::MakeSet(
                        RtlExpr::MakePc(),
                        RtlExpr::MakeIfThenElse(RtlExpr::MakeBinary(br_op, RtlMachineMode::kSi, t,
                                                                    RtlExpr::MakeConstInt(0)),
                                                then_e, else_e, RtlMachineMode::kNone)));
    } else if (style == 1) {
      // Direct `branch_zero` over all 10 comparison ops (including `ltu`/`leu`/`gtu`/`geu`!).
      // For `ltu`/`geu` vs `0`, keep `(label_ref, pc)` arm order so GCC 2.7.2's
      // `simplify_if_then_else` (`combine.c:4014, 4050`) does not reverse a
      // tautology into `const_true_rtx`/`const0_rtx` with stale `comparison_p`.
      static constexpr RtlOp kAllCmps[] = {
          RtlOp::kEq, RtlOp::kNe,  RtlOp::kLt,  RtlOp::kLe,  RtlOp::kGt,
          RtlOp::kGe, RtlOp::kLtu, RtlOp::kLeu, RtlOp::kGtu, RtlOp::kGeu,
      };
      const RtlOp cmp_op = kAllCmps[NextU64() % 10];
      meta_->emitted_cmp_ops.insert(cmp_op);
      const bool force_direct = (cmp_op == RtlOp::kLtu || cmp_op == RtlOp::kGeu);
      const RtlExpr arm_then = force_direct ? target_lbl : then_e;
      const RtlExpr arm_else = force_direct ? RtlExpr::MakePc() : else_e;
      EmitInsn(blk, RtlExpr::MakeSet(
                        RtlExpr::MakePc(),
                        RtlExpr::MakeIfThenElse(RtlExpr::MakeBinary(cmp_op, RtlMachineMode::kSi, a,
                                                                    RtlExpr::MakeConstInt(0)),
                                                arm_then, arm_else, RtlMachineMode::kNone)));
    } else if (style == 2) {
      // SCC feeding `branch_zero` (`combine.c:9369-9404`).
      static constexpr RtlOp kSccCmps[] = {RtlOp::kLt,  RtlOp::kGt, RtlOp::kLtu,
                                           RtlOp::kGtu, RtlOp::kLe, RtlOp::kLeu};
      const RtlOp scc_op = kSccCmps[NextU64() % 6];
      meta_->emitted_cmp_ops.insert(scc_op);
      const RtlExpr t = MakePseudo(RtlMachineMode::kSi);
      const RtlExpr rhs = (scc_op == RtlOp::kLe || scc_op == RtlOp::kLeu)
                              ? RtlExpr::MakeConstInt(PickRange(1, 30))
                              : b;
      EmitInsn(blk, RtlExpr::MakeSet(t, RtlExpr::MakeBinary(scc_op, RtlMachineMode::kSi, a, rhs)));
      const RtlOp br_op = (NextU64() % 2 == 0) ? RtlOp::kNe : RtlOp::kEq;
      EmitInsn(blk, RtlExpr::MakeSet(
                        RtlExpr::MakePc(),
                        RtlExpr::MakeIfThenElse(RtlExpr::MakeBinary(br_op, RtlMachineMode::kSi, t,
                                                                    RtlExpr::MakeConstInt(0)),
                                                then_e, else_e, RtlMachineMode::kNone)));
    } else {
      // Direct `branch_equality` (`eq`/`ne` between two regs).
      const RtlOp br_op = (NextU64() % 2 == 0) ? RtlOp::kEq : RtlOp::kNe;
      meta_->emitted_cmp_ops.insert(br_op);
      EmitInsn(blk, RtlExpr::MakeSet(RtlExpr::MakePc(),
                                     RtlExpr::MakeIfThenElse(
                                         RtlExpr::MakeBinary(br_op, RtlMachineMode::kSi, a, b),
                                         then_e, else_e, RtlMachineMode::kNone)));
    }
  }

 private:
  const CombineTargetConfig& cfg_;
  std::mt19937_64* rng_ = nullptr;
  GeneratedFuzzCase* meta_ = nullptr;
  int next_reg_ = kFirstAllocPseudo;
  absl::btree_map<int, RtlMachineMode> reg_modes_;
};

// =============================================================================
// 3. Multi-Block Legal MIPS `.05.flow` CFG Synthesizer (`seed = 0..999`)
// =============================================================================

void EmitBlockExitReturn(ProceduralCfgBuilder* builder, RtlBasicBlock* blk,
                         const std::vector<RtlExpr>& si_pool, const std::vector<RtlExpr>& di_pool,
                         const std::vector<RtlExpr>& sf_pool, const std::vector<RtlExpr>& df_pool,
                         const CombineTargetConfig& cfg) {
  // Fold tail values into `$v0` so every generated chain stays live!
  RtlExpr acc = si_pool.back();
  const size_t fold_start = (si_pool.size() > 4) ? (si_pool.size() - 4) : 0;
  for (size_t i = fold_start; i + 1 < si_pool.size(); ++i) {
    const RtlExpr next_acc = builder->MakePseudo(RtlMachineMode::kSi);
    builder->EmitInsn(
        blk, RtlExpr::MakeSet(
                 next_acc, RtlExpr::MakeBinary(RtlOp::kXor, RtlMachineMode::kSi, acc, si_pool[i])));
    acc = next_acc;
  }
  if (di_pool.size() > 2) {
    const RtlExpr d_last = di_pool.back();
    const RtlExpr low_si = builder->MakePseudo(RtlMachineMode::kSi);
    if (cfg.target_64bit) {
      builder->EmitInsn(
          blk, RtlExpr::MakeSet(low_si,
                                RtlExpr::MakeUnary(RtlOp::kTruncate, RtlMachineMode::kSi, d_last)));
    } else {
      builder->EmitInsn(
          blk, RtlExpr::MakeSet(low_si, RtlExpr::MakeSubreg(RtlMachineMode::kSi, d_last, 1)));
    }
    const RtlExpr next_acc = builder->MakePseudo(RtlMachineMode::kSi);
    builder->EmitInsn(
        blk, RtlExpr::MakeSet(next_acc,
                              RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, acc, low_si)));
    acc = next_acc;
  }
  const RtlExpr v0 = RtlExpr::MakeReg(RtlMachineMode::kSi, 2);
  builder->EmitInsn(blk, RtlExpr::MakeSet(v0, acc));
  builder->EmitInsn(blk, RtlExpr::MakeUse(v0));
  if (sf_pool.size() > 2) {
    const RtlExpr f0_sf = RtlExpr::MakeReg(RtlMachineMode::kSf, 32);
    builder->EmitInsn(blk, RtlExpr::MakeSet(f0_sf, sf_pool.back()));
    builder->EmitInsn(blk, RtlExpr::MakeUse(f0_sf));
  } else if (df_pool.size() > 2) {
    const RtlExpr f0_df = RtlExpr::MakeReg(RtlMachineMode::kDf, 32);
    builder->EmitInsn(blk, RtlExpr::MakeSet(f0_df, df_pool.back()));
    builder->EmitInsn(blk, RtlExpr::MakeUse(f0_df));
  }
}

void RebuildCfgPredecessorsAndLabels(RtlControlFlowGraph* cfg) {
  const size_t n = cfg->rpo_blocks.size();
  for (size_t b = 0; b < n; ++b) {
    cfg->rpo_blocks[b].id = static_cast<uint32_t>(b);
    cfg->rpo_blocks[b].predecessors.clear();
  }
  for (size_t b = 0; b < n; ++b) {
    for (size_t s : cfg->rpo_blocks[b].successors) {
      if (s < n) {
        cfg->rpo_blocks[s].predecessors.push_back(b);
      }
    }
  }
}

GeneratedFuzzCase GenerateCombineFuzzInput(int seed) {
  GeneratedFuzzCase out;
  out.plan = BuildSeedPlan(seed);
  const ProfileSpec& spec = GetFuzzCompilerProfiles()[out.plan.profile_idx];
  out.profile = spec.profile;
  out.profile_label = std::string(spec.label);
  const CombineTargetConfig cfg = CombineTargetConfig::FromProfile(out.profile);
  std::mt19937_64 rng(kCombineFuzzSalt + 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(seed + 1));
  ProceduralCfgBuilder bld(cfg, &rng, &out);

  out.pre_cfg.pass = RtlPassKind::kFlow;

  // Shared entry registers copied into typed pseudos in block 0 so calls never
  // clobber live base pointers or cross-block values.
  RtlFlags ptr_flags;
  ptr_flags.volatil = out.plan.use_uservar_pointer;
  const RtlExpr base_ptr = RtlExpr::MakeReg(RtlMachineMode::kSi, kBasePtrPseudo, ptr_flags);
  const RtlExpr in_a0 = RtlExpr::MakeReg(RtlMachineMode::kSi, 4);
  const RtlExpr in_a1 = RtlExpr::MakeReg(RtlMachineMode::kSi, 5);
  const RtlExpr in_a2 = RtlExpr::MakeReg(RtlMachineMode::kSi, 6);
  const RtlExpr in_a3 = RtlExpr::MakeReg(RtlMachineMode::kSi, 7);

  const RtlExpr s_p1 = bld.MakePseudo(RtlMachineMode::kSi);
  const RtlExpr s_p2 = bld.MakePseudo(RtlMachineMode::kSi);
  const RtlExpr s_p3 = bld.MakePseudo(RtlMachineMode::kSi);
  const RtlExpr di_p1 = bld.MakePseudo(RtlMachineMode::kDi);
  const RtlExpr di_p2 = bld.MakePseudo(RtlMachineMode::kDi);
  const RtlExpr sf_p1 = bld.MakePseudo(RtlMachineMode::kSf);
  const RtlExpr sf_p2 = bld.MakePseudo(RtlMachineMode::kSf);
  const RtlExpr df_p1 = bld.MakePseudo(RtlMachineMode::kDf);
  const RtlExpr df_p2 = bld.MakePseudo(RtlMachineMode::kDf);

  std::vector<RtlExpr> ptr_pool = {base_ptr};
  std::vector<RtlExpr> si_pool = {s_p1, s_p2, s_p3};
  std::vector<RtlExpr> di_pool = {di_p1, di_p2};
  std::vector<RtlExpr> sf_pool = {sf_p1, sf_p2};
  std::vector<RtlExpr> df_pool = {df_p1, df_p2};

  auto init_entry_block = [&](RtlBasicBlock* b0) {
    bld.EmitInsn(b0, RtlExpr::MakeSet(base_ptr, in_a0));
    bld.EmitInsn(b0, RtlExpr::MakeSet(s_p1, in_a1));
    bld.EmitInsn(b0, RtlExpr::MakeSet(s_p2, in_a2));
    bld.EmitInsn(b0, RtlExpr::MakeSet(s_p3, in_a3));
    if (!out.plan.use_uservar_pointer) {
      out.pre_cfg.sideband.pointer_regnos.push_back(kBasePtrPseudo);
      out.emitted_live_ptr = true;
    }
    // Load DI/SF/DF seeds from `base_ptr` offsets when those families may fire.
    const RtlExpr di_addr1 =
        RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, base_ptr, RtlExpr::MakeConstInt(16));
    const RtlExpr di_addr2 =
        RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, base_ptr, RtlExpr::MakeConstInt(24));
    bld.EmitInsn(b0, RtlExpr::MakeSet(di_p1, RtlExpr::MakeMem(RtlMachineMode::kDi, di_addr1)));
    bld.EmitInsn(b0, RtlExpr::MakeSet(di_p2, RtlExpr::MakeMem(RtlMachineMode::kDi, di_addr2)));
    const RtlExpr sf_addr1 =
        RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, base_ptr, RtlExpr::MakeConstInt(32));
    const RtlExpr sf_addr2 =
        RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, base_ptr, RtlExpr::MakeConstInt(36));
    bld.EmitInsn(b0, RtlExpr::MakeSet(sf_p1, RtlExpr::MakeMem(RtlMachineMode::kSf, sf_addr1)));
    bld.EmitInsn(b0, RtlExpr::MakeSet(sf_p2, RtlExpr::MakeMem(RtlMachineMode::kSf, sf_addr2)));
    const RtlExpr df_addr1 =
        RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, base_ptr, RtlExpr::MakeConstInt(40));
    const RtlExpr df_addr2 =
        RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi, base_ptr, RtlExpr::MakeConstInt(48));
    bld.EmitInsn(b0, RtlExpr::MakeSet(df_p1, RtlExpr::MakeMem(RtlMachineMode::kDf, df_addr1)));
    bld.EmitInsn(b0, RtlExpr::MakeSet(df_p2, RtlExpr::MakeMem(RtlMachineMode::kDf, df_addr2)));
  };

  auto emit_random_body = [&](RtlBasicBlock* blk, int count, bool include_primary,
                              std::vector<RtlExpr>* blk_si, std::vector<RtlExpr>* blk_di,
                              std::vector<RtlExpr>* blk_sf, std::vector<RtlExpr>* blk_df) {
    for (int i = 0; i < count; ++i) {
      const ConstructFamily fam =
          (include_primary && i == 0)
              ? out.plan.primary_family
              : static_cast<ConstructFamily>(bld.NextU64() % kNumConstructFamilies);
      bld.EmitFamily(fam, blk, blk_si, ptr_pool, blk_di, blk_sf, blk_df);
    }
  };

  switch (out.plan.topology) {
    case TopologyKind::kStraightLine: {
      out.pre_cfg.rpo_blocks.resize(1);
      RtlBasicBlock& b0 = out.pre_cfg.rpo_blocks[0];
      init_entry_block(&b0);
      emit_random_body(&b0, bld.PickRange(3, 5), /*include_primary=*/true, &si_pool, &di_pool,
                       &sf_pool, &df_pool);
      EmitBlockExitReturn(&bld, &b0, si_pool, di_pool, sf_pool, df_pool, cfg);
      break;
    }

    case TopologyKind::kFallthroughChain: {
      // Genuine if-then fallthrough chain: `b0` branches conditionally over `b1`
      // to `b2` (`L0`), and `b1` falls through straight into `b2` with no label
      // or barrier. `b0` also defines `cross_narrow` (`reg_n_sets == 1`) used
      // across block boundaries.
      out.pre_cfg.rpo_blocks.resize(3);
      RtlBasicBlock& b0 = out.pre_cfg.rpo_blocks[0];
      RtlBasicBlock& b1 = out.pre_cfg.rpo_blocks[1];
      RtlBasicBlock& b2 = out.pre_cfg.rpo_blocks[2];
      b0.successors = {2, 1};
      b1.successors = {2};
      b2.has_label = true;

      init_entry_block(&b0);
      // Cross-block single-set narrowed value (`reg_n_sets == 1`) used in `b1` & `b2`.
      const RtlExpr cross_narrow = bld.MakePseudo(RtlMachineMode::kSi);
      bld.EmitInsn(&b0, RtlExpr::MakeSet(
                            cross_narrow,
                            RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kSi,
                                               RtlExpr::MakeMem(RtlMachineMode::kQi, base_ptr))));
      si_pool.push_back(cross_narrow);
      const RtlExpr cross_acc = bld.MakePseudo(RtlMachineMode::kSi);
      bld.EmitInsn(&b0, RtlExpr::MakeSet(cross_acc, s_p1));
      emit_random_body(&b0, 2, /*include_primary=*/true, &si_pool, &di_pool, &sf_pool, &df_pool);
      bld.EmitConditionalBranch(&b0, "L0", si_pool, df_pool, out.plan.use_fp_branch);

      std::vector<RtlExpr> b1_si = si_pool;
      std::vector<RtlExpr> b1_di = di_pool;
      std::vector<RtlExpr> b1_sf = sf_pool;
      std::vector<RtlExpr> b1_df = df_pool;
      emit_random_body(&b1, 2, /*include_primary=*/false, &b1_si, &b1_di, &b1_sf, &b1_df);
      const RtlExpr cross_use = bld.MakePseudo(RtlMachineMode::kSi);
      bld.EmitInsn(
          &b1, RtlExpr::MakeSet(cross_use,
                                RtlExpr::MakeBinary(RtlOp::kAnd, RtlMachineMode::kSi, cross_narrow,
                                                    RtlExpr::MakeConstInt(0xfff))));
      bld.EmitInsn(&b1,
                   RtlExpr::MakeSet(cross_acc, RtlExpr::MakeBinary(RtlOp::kXor, RtlMachineMode::kSi,
                                                                   cross_use, b1_si.back())));

      std::vector<RtlExpr> b2_si = si_pool;
      b2_si.push_back(cross_acc);
      emit_random_body(&b2, 2, /*include_primary=*/false, &b2_si, &di_pool, &sf_pool, &df_pool);
      EmitBlockExitReturn(&bld, &b2, b2_si, di_pool, sf_pool, df_pool, cfg);
      break;
    }

    case TopologyKind::kDiamond: {
      // b0 -> {b2 (L0), b1 (fallthrough)}, b1 -> b3 (L1), b2 -> b3 (fallthrough).
      out.pre_cfg.rpo_blocks.resize(4);
      RtlBasicBlock& b0 = out.pre_cfg.rpo_blocks[0];
      RtlBasicBlock& b1 = out.pre_cfg.rpo_blocks[1];
      RtlBasicBlock& b2 = out.pre_cfg.rpo_blocks[2];
      RtlBasicBlock& b3 = out.pre_cfg.rpo_blocks[3];
      b0.successors = {2, 1};
      b1.successors = {3};
      b1.has_trailing_barrier = true;
      b2.has_label = true;
      b2.successors = {3};
      b3.has_label = true;

      init_entry_block(&b0);
      const RtlExpr join_acc = bld.MakePseudo(RtlMachineMode::kSi);
      bld.EmitInsn(&b0, RtlExpr::MakeSet(join_acc, s_p1));
      emit_random_body(&b0, 2, /*include_primary=*/true, &si_pool, &di_pool, &sf_pool, &df_pool);
      bld.EmitConditionalBranch(&b0, "L0", si_pool, df_pool, out.plan.use_fp_branch);

      // Arm 1 (b1): copies entry pool so no values defined in b1 leak into b2.
      std::vector<RtlExpr> b1_si = si_pool;
      std::vector<RtlExpr> b1_di = di_pool;
      std::vector<RtlExpr> b1_sf = sf_pool;
      std::vector<RtlExpr> b1_df = df_pool;
      emit_random_body(&b1, 2, /*include_primary=*/false, &b1_si, &b1_di, &b1_sf, &b1_df);
      bld.EmitInsn(&b1, RtlExpr::MakeSet(join_acc, b1_si.back()));
      bld.EmitInsn(&b1, RtlExpr::MakeSet(RtlExpr::MakePc(), RtlExpr::MakeSymbolicLabelRef("L1")));

      // Arm 2 (b2): falls through into b3.
      std::vector<RtlExpr> b2_si = si_pool;
      std::vector<RtlExpr> b2_di = di_pool;
      std::vector<RtlExpr> b2_sf = sf_pool;
      std::vector<RtlExpr> b2_df = df_pool;
      emit_random_body(&b2, 2, /*include_primary=*/false, &b2_si, &b2_di, &b2_sf, &b2_df);
      bld.EmitInsn(&b2, RtlExpr::MakeSet(join_acc, b2_si.back()));

      // Join block (b3): reads `join_acc` (2 sets -> cross-block `reg_n_sets == 2`!).
      std::vector<RtlExpr> b3_si = si_pool;
      b3_si.push_back(join_acc);
      emit_random_body(&b3, 1, /*include_primary=*/false, &b3_si, &di_pool, &sf_pool, &df_pool);
      EmitBlockExitReturn(&bld, &b3, b3_si, di_pool, sf_pool, df_pool, cfg);
      break;
    }

    case TopologyKind::kLoop: {
      // b0 (preheader) -> b1 (loop header: L0, uses `loop_val` defined in b2!)
      // b1 -> {b3 (exit: L1), b2 (latch)}, b2 -> b1 (L0).
      // Specifically exercises `kGranularPass` vs `kGccCombineInstructions`
      // pre-pass `set_nonzero_bits_and_sign_copies` on `loop_val`!
      out.pre_cfg.rpo_blocks.resize(4);
      RtlBasicBlock& b0 = out.pre_cfg.rpo_blocks[0];
      RtlBasicBlock& b1 = out.pre_cfg.rpo_blocks[1];
      RtlBasicBlock& b2 = out.pre_cfg.rpo_blocks[2];
      RtlBasicBlock& b3 = out.pre_cfg.rpo_blocks[3];
      b0.successors = {1};
      b1.has_label = true;
      b1.successors = {3, 2};
      b2.successors = {1};
      b2.has_trailing_barrier = true;
      b3.has_label = true;

      init_entry_block(&b0);
      const RtlExpr loop_cnt = bld.MakePseudo(RtlMachineMode::kSi);
      const RtlExpr loop_acc = bld.MakePseudo(RtlMachineMode::kSi);
      const RtlExpr loop_byte = bld.MakePseudo(RtlMachineMode::kSi);
      bld.EmitInsn(&b0, RtlExpr::MakeSet(loop_cnt, s_p1));
      bld.EmitInsn(&b0, RtlExpr::MakeSet(loop_acc, s_p2));
      if (bld.NextU64() % 2 == 0) {
        // Initialize `loop_byte` ONLY in b2 (single set after b1 -> exercises
        // `kGccCombineInstructions` pre-pass `set_nonzero_bits_and_sign_copies`
        // divergence vs `kGranularPass`!).
        b0.AddLoopNote(RtlLoopNoteKind::kLoopBeg);
      } else {
        bld.EmitInsn(&b0, RtlExpr::MakeSet(loop_byte, RtlExpr::MakeConstInt(0)));
        b0.AddLoopNote(RtlLoopNoteKind::kLoopBeg);
      }
      emit_random_body(&b0, 1, /*include_primary=*/true, &si_pool, &di_pool, &sf_pool, &df_pool);

      // Loop header (b1): masks `loop_byte & 255` and branches to exit `L1`.
      std::vector<RtlExpr> b1_si = si_pool;
      b1_si.push_back(loop_cnt);
      b1_si.push_back(loop_acc);
      const RtlExpr masked = bld.MakePseudo(RtlMachineMode::kSi);
      bld.EmitInsn(&b1, RtlExpr::MakeSet(
                            masked, RtlExpr::MakeBinary(RtlOp::kAnd, RtlMachineMode::kSi, loop_byte,
                                                        RtlExpr::MakeConstInt(255))));
      b1_si.push_back(masked);
      emit_random_body(&b1, 1, /*include_primary=*/false, &b1_si, &di_pool, &sf_pool, &df_pool);
      bld.EmitInsn(&b1,
                   RtlExpr::MakeSet(loop_acc, RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi,
                                                                  loop_acc, b1_si.back())));
      bld.EmitConditionalBranch(&b1, "L1", {loop_cnt, masked, loop_acc}, df_pool,
                                /*prefer_fp=*/false);

      // Loop latch (b2): defines `loop_byte = zero_extend(mem:QI base)`, decrements `loop_cnt`,
      // and jumps back to header `L0`.
      std::vector<RtlExpr> b2_si = si_pool;
      b2_si.push_back(loop_cnt);
      b2_si.push_back(loop_acc);
      bld.EmitInsn(
          &b2, RtlExpr::MakeSet(
                   loop_byte, RtlExpr::MakeUnary(RtlOp::kZeroExtend, RtlMachineMode::kSi,
                                                 RtlExpr::MakeMem(RtlMachineMode::kQi, base_ptr))));
      emit_random_body(&b2, 2, /*include_primary=*/false, &b2_si, &di_pool, &sf_pool, &df_pool);
      bld.EmitInsn(&b2, RtlExpr::MakeSet(loop_cnt,
                                         RtlExpr::MakeBinary(RtlOp::kPlus, RtlMachineMode::kSi,
                                                             loop_cnt, RtlExpr::MakeConstInt(-1))));
      bld.EmitInsn(&b2, RtlExpr::MakeSet(RtlExpr::MakePc(), RtlExpr::MakeSymbolicLabelRef("L0")));

      // Exit block (b3):
      b3.AddLoopNote(RtlLoopNoteKind::kLoopEnd);
      std::vector<RtlExpr> b3_si = si_pool;
      b3_si.push_back(loop_acc);
      b3_si.push_back(masked);
      EmitBlockExitReturn(&bld, &b3, b3_si, di_pool, sf_pool, df_pool, cfg);
      break;
    }

    case TopologyKind::kFoldedJumpUnreachable: {
      // b0 computes constant `k = 1` and branches `if (k != 0) goto L0` over b1 to b2!
      // At `-O > 0`, `combine` folds the jump in b0 to unconditional `(set (pc) (label_ref L0))`
      // + `BARRIER` (`combine.c:2357-2360`), leaving b1 unreachable in `.06.combine`!
      out.pre_cfg.rpo_blocks.resize(3);
      RtlBasicBlock& b0 = out.pre_cfg.rpo_blocks[0];
      RtlBasicBlock& b1 = out.pre_cfg.rpo_blocks[1];
      RtlBasicBlock& b2 = out.pre_cfg.rpo_blocks[2];
      b0.successors = {2, 1};
      b1.successors = {2};
      b2.has_label = true;

      init_entry_block(&b0);
      emit_random_body(&b0, 2, /*include_primary=*/true, &si_pool, &di_pool, &sf_pool, &df_pool);
      const RtlExpr k_const = bld.MakePseudo(RtlMachineMode::kSi);
      bld.EmitInsn(&b0, RtlExpr::MakeSet(k_const, RtlExpr::MakeConstInt(1)));
      bld.EmitInsn(&b0, RtlExpr::MakeSet(RtlExpr::MakePc(),
                                         RtlExpr::MakeIfThenElse(
                                             RtlExpr::MakeBinary(RtlOp::kNe, RtlMachineMode::kSi,
                                                                 k_const, RtlExpr::MakeConstInt(0)),
                                             RtlExpr::MakeSymbolicLabelRef("L0"), RtlExpr::MakePc(),
                                             RtlMachineMode::kNone)));

      // Block 1 (becomes unreachable after combine folds b0's branch!):
      std::vector<RtlExpr> b1_si = si_pool;
      std::vector<RtlExpr> b1_di = di_pool;
      std::vector<RtlExpr> b1_sf = sf_pool;
      std::vector<RtlExpr> b1_df = df_pool;
      emit_random_body(&b1, 2, /*include_primary=*/false, &b1_si, &b1_di, &b1_sf, &b1_df);
      bld.EmitInsn(&b1, RtlExpr::MakeSet(s_p1, b1_si.back()));

      // Block 2 (target `L0`):
      emit_random_body(&b2, 2, /*include_primary=*/false, &si_pool, &di_pool, &sf_pool, &df_pool);
      EmitBlockExitReturn(&bld, &b2, si_pool, di_pool, sf_pool, df_pool, cfg);
      break;
    }
  }

  RebuildCfgPredecessorsAndLabels(&out.pre_cfg);

  // Add 1-2 unused phantom pointer pseudos to `sideband.pointer_regnos` on half
  // the seeds to stress phantom reclamation vs non-pollution.
  int max_regno = bld.NextRegNo();
  if (out.plan.use_phantom_pointers) {
    const int num_phantoms = bld.PickRange(1, 2);
    for (int i = 0; i < num_phantoms; ++i) {
      out.pre_cfg.sideband.pointer_regnos.push_back(max_regno++);
    }
    out.emitted_phantom_ptr = true;
  }
  std::sort(out.pre_cfg.sideband.pointer_regnos.begin(), out.pre_cfg.sideband.pointer_regnos.end());
  out.pre_cfg.sideband.max_regno = max_regno;

  // Compute consistent `.05.flow` liveness & `REG_DEAD`/`REG_UNUSED` notes on
  // `populate_flow_state` seeds (leaving ~1/7 of `-O > 0` seeds note-free to
  // exercise `!HasExistingFlowState` / `CaptureExistingFlowState` `valid == false`).
  if (out.plan.populate_flow_state) {
    // Authentic `.05.flow` (`flow.c:950-1018, 1478-1518`) eliminates dead pure
    // stores before `combine` while keeping `REG_UNUSED` on volatile loads and
    // multi-output `PARALLEL`s (`divmodsi4`). Prune dead pure single-set insns
    // to a fixpoint so `populate_flow_state == true` seeds mirror real `.05.flow`.
    RtlLivenessOptions lopts;
    lopts.reload_completed = false;
    lopts.update_reg_notes = true;
    lopts.preserve_phantom_pseudos = false;
    lopts.include_call_reg_notes = false;
    lopts.model_dead_insn_elimination = false;
    for (int iter = 0; iter < 8; ++iter) {
      ReconstructRtlLiveness(&out.pre_cfg, out.profile, lopts);
      bool pruned_any = false;
      for (RtlBasicBlock& blk : out.pre_cfg.rpo_blocks) {
        std::vector<RtlInsn> kept;
        kept.reserve(blk.rtl_insns.size());
        for (const RtlInsn& insn : blk.rtl_insns) {
          bool is_dead_pure = false;
          if (!insn.loop_note_kind.has_value()) {
            if (absl::StatusOr<RtlPatternAndNotes> pn = insn.ParseExprAndNotes(); pn.ok()) {
              const RtlExpr& pat = pn->pattern;
              auto is_unused_pseudo_set = [&](const RtlExpr& s) {
                if (!s.IsSet() || !s.SetDest().IsPseudoReg()) {
                  return false;
                }
                for (const RtlRegNote& note : pn->reg_notes) {
                  if (note.kind == RtlMachineMode::kRegUnused && note.datum.IsReg() &&
                      note.datum.RegNo() == s.SetDest().RegNo()) {
                    return true;
                  }
                }
                return false;
              };
              if (!pat.IsCallPattern() && !IsVolatileRefsP(pat)) {
                if (pat.IsSet()) {
                  is_dead_pure = is_unused_pseudo_set(pat);
                } else if (pat.op == RtlOp::kParallel && !pat.children.empty()) {
                  bool has_set = false;
                  bool all_dead_or_clobber = true;
                  for (const RtlExpr& ch : pat.children) {
                    if (ch.op == RtlOp::kClobber) {
                      continue;
                    }
                    if (ch.IsSet()) {
                      has_set = true;
                      if (!is_unused_pseudo_set(ch)) {
                        all_dead_or_clobber = false;
                        break;
                      }
                    } else {
                      all_dead_or_clobber = false;
                      break;
                    }
                  }
                  is_dead_pure = has_set && all_dead_or_clobber;
                }
              }
            }
          }
          if (is_dead_pure) {
            pruned_any = true;
          } else {
            kept.push_back(insn);
          }
        }
        if (kept.size() != blk.rtl_insns.size()) {
          blk.instructions.clear();
          blk.rtl_insns.clear();
          for (const RtlInsn& insn : kept) {
            blk.AddInsn(insn);
          }
        }
      }
      if (!pruned_any) {
        break;
      }
    }
    out.pre_cfg.sideband.max_regno = std::max(out.pre_cfg.sideband.max_regno, max_regno);
  }
  return out;
}

// =============================================================================
// 4. Dual Oracles (Zero Weakening) & Auto-Shrinking Diagnostics
// =============================================================================

struct OracleOutcome {
  bool failed = false;
  std::string oracle_name;
  std::string detail;
  size_t forward_granular_merges = 0;
  size_t forward_full_merges = 0;
  size_t inv_granular_merges = 0;
  size_t inv_full_merges = 0;
  bool inv_granular_expanded = false;
  bool inv_full_expanded = false;
  bool dual_mode_diverged = false;
};

// Runs live GCC 2.7.2 `ExecuteCombinePassGranular` (`kGranularPass`) or
// `RunCombineInstructions` (`kGccCombineInstructions`) on `pre_cfg`.
RtlControlFlowGraph RunLiveGccCombine(const RtlControlFlowGraph& pre_cfg,
                                      const CompilationProfile& profile, DispatchMode mode,
                                      GccContext* ctx, FunctionHooks* hooks) {
  if (mode == DispatchMode::kGranularPass) {
    return hooks
        ->ExecuteSubfunctionBoundary(SubfunctionId::kTryCombine, pre_cfg, {},
                                     profile.optimize_level, profile.c_flags,
                                     profile.gp_symbol_sizes)
        .post_state;
  }
  ctx->BeginFunction("combine_fuzz_full_fwd");
  hooks->ApplyCompilationProfile(profile);
  reload_completed = 0;
  ctx->MaterializeFromCfg(pre_cfg);
  // Mirror `toplev.c:2779` & `function_hooks.cc:7069`: post-RTL-generation
  // passes always run with `rtx_equal_function_value_matters = 0` (must be
  // set AFTER `MaterializeFromCfg`, which resets it to 1 via `BeginFunction`).
  g_rtx_equal_function_value_matters = 0;
  if (profile.optimize_level > 0) {
    hooks->RunCombineInstructions();
  }
  return ctx->DematerializeToCfg(nullptr, RtlPassKind::kCombine);
}

// Validates that every real instruction in `cfg` is recognized by BOTH live GCC
// `recog` (`ValidateMaterializedInsnsRecognizable`) AND `RecogMipsInsnForCombine`
// (for non-volatile real insns, since `combine.c:491` uses `volatile_ok = 0`).
bool ValidateCfgRecogValid(const RtlControlFlowGraph& cfg, const CompilationProfile& profile,
                           GccContext* ctx, FunctionHooks* hooks, std::string* out_err) {
  ctx->BeginFunction("combine_fuzz_recog_check");
  hooks->ApplyCompilationProfile(profile);
  reload_completed = 0;
  ctx->MaterializeFromCfg(cfg);
  std::string gcc_bad;
  if (!hooks->ValidateMaterializedInsnsRecognizable(&gcc_bad)) {
    if (out_err != nullptr) {
      *out_err = absl::StrCat("Live GCC recog rejected insn: ", gcc_bad);
    }
    return false;
  }

  const CombineTargetConfig target_cfg = CombineTargetConfig::FromProfile(profile);
  for (size_t b = 0; b < cfg.rpo_blocks.size(); ++b) {
    const RtlBasicBlock& blk = cfg.rpo_blocks[b];
    for (size_t k = 0; k < blk.rtl_insns.size(); ++k) {
      if (blk.rtl_insns[k].loop_note_kind.has_value()) {
        continue;
      }
      const absl::StatusOr<RtlPatternAndNotes> pn = blk.rtl_insns[k].ParseExprAndNotes();
      if (!pn.ok()) {
        if (out_err != nullptr) {
          *out_err =
              absl::StrCat("Parse failed at block ", b, " insn ", k, ": ", pn.status().message());
        }
        return false;
      }
      const RtlExpr& pat = pn->pattern;
      if (pat.op == RtlOp::kUse || pat.op == RtlOp::kClobber || pat.op == RtlOp::kReturn ||
          pat.op == RtlOp::kAddrVec || pat.op == RtlOp::kAddrDiffVec ||
          pat.op == RtlOp::kAsmOperands || pat.op == RtlOp::kAsmInput) {
        continue;
      }
      if (IsVolatileRefsP(pat)) {
        continue;
      }
      if (RecogMipsInsnForCombine(pat, target_cfg).insn_code < 0) {
        if (out_err != nullptr) {
          *out_err = absl::StrCat("RecogMipsInsnForCombine rejected block ", b, " insn ", k, ": ",
                                  blk.rtl_insns[k].canonical_pattern);
        }
        return false;
      }
    }
  }
  return true;
}

OracleOutcome EvaluateCombineOracles(const RtlControlFlowGraph& pre_cfg,
                                     const CompilationProfile& profile, GccContext* ctx,
                                     FunctionHooks* hooks, const FuzzTryCombineProvider& provider) {
  OracleOutcome out;

  // -------------------------------------------------------------------------
  // Oracle 1: Forward Model Parity (kGranularPass AND kGccCombineInstructions)
  // -------------------------------------------------------------------------
  const RtlControlFlowGraph post_gran =
      RunLiveGccCombine(pre_cfg, profile, DispatchMode::kGranularPass, ctx, hooks);
  const CombineReplayResult fwd_gran =
      VerifyCombineReplay(pre_cfg, post_gran, profile, DispatchMode::kGranularPass);
  if (!fwd_gran.exact_match || !fwd_gran.mismatched_blocks.empty() ||
      !fwd_gran.pointer_regnos_match) {
    out.failed = true;
    out.oracle_name = "Oracle 1 (Forward Parity / kGranularPass)";
    out.detail = absl::StrCat("CompareAgainst diff: ", fwd_gran.first_diff_detail,
                              "\nExpected (live GCC kGranularPass):\n", post_gran.FormatSummary());
    return out;
  }
  out.forward_granular_merges = fwd_gran.successes.size();

  const RtlControlFlowGraph post_full =
      RunLiveGccCombine(pre_cfg, profile, DispatchMode::kGccCombineInstructions, ctx, hooks);
  const CombineReplayResult fwd_full =
      VerifyCombineReplay(pre_cfg, post_full, profile, DispatchMode::kGccCombineInstructions);
  if (!fwd_full.exact_match || !fwd_full.mismatched_blocks.empty() ||
      !fwd_full.pointer_regnos_match) {
    out.failed = true;
    out.oracle_name = "Oracle 1 (Forward Parity / kGccCombineInstructions)";
    out.detail =
        absl::StrCat("CompareAgainst diff: ", fwd_full.first_diff_detail,
                     "\nExpected (live GCC kGccCombineInstructions):\n", post_full.FormatSummary());
    return out;
  }
  out.forward_full_merges = fwd_full.successes.size();
  out.dual_mode_diverged = !post_gran.CompareAgainst(post_full).MatchesExactly();

  // -------------------------------------------------------------------------
  // Oracle 2A: Right-Inverse & Non-Triviality on `post_gran` (kGranularPass)
  // -------------------------------------------------------------------------
  const StageStepOutput step_gran =
      InvertTryCombineWithChoices(post_gran, profile, /*assignments=*/{}, /*guidance=*/{});
  if (!step_gran.ok || step_gran.cfg.pass != RtlPassKind::kFlow) {
    out.failed = true;
    out.oracle_name = "Oracle 2 (InvertTryCombine / kGranularPass)";
    out.detail = absl::StrCat("InvertTryCombineWithChoices failed: ", step_gran.conflict.reason,
                              "\npost_gran:\n", post_gran.FormatSummary());
    return out;
  }
  const RtlControlFlowGraph& cand_pre_gran = step_gran.cfg;
  {
    std::string recog_err;
    if (!ValidateCfgRecogValid(cand_pre_gran, profile, ctx, hooks, &recog_err)) {
      out.failed = true;
      out.oracle_name = "Oracle 2 (Recog-Validity of cand_pre / kGranularPass)";
      out.detail = absl::StrCat(recog_err, "\ncand_pre_gran:\n", cand_pre_gran.FormatSummary());
      return out;
    }
  }
  {
    const RightInverseVerifier verifier(ctx, hooks, &provider);
    SubfunctionBoundarySnapshot snap;
    snap.subfunction_id = SubfunctionId::kTryCombine;
    snap.optimize_level = profile.optimize_level;
    snap.c_flags = profile.c_flags;
    snap.gp_symbol_sizes = profile.gp_symbol_sizes;
    snap.post_state = post_gran;
    const RightInverseResult live_res = verifier.VerifySubfunctionBoundaryRightInverse(snap);
    if (!live_res.matches) {
      out.failed = true;
      out.oracle_name = "Oracle 2 (Live GCC Replay / kGranularPass)";
      out.detail =
          absl::StrCat("Diff: ", live_res.diff_detail, "\ncand_pre_gran:\n",
                       cand_pre_gran.FormatSummary(), "\npost_gran:\n", post_gran.FormatSummary());
      return out;
    }
  }
  const CombineReplayResult model_inv_gran =
      VerifyCombineReplay(cand_pre_gran, post_gran, profile, DispatchMode::kGranularPass);
  if (!model_inv_gran.exact_match) {
    out.failed = true;
    out.oracle_name = "Oracle 2 (combine_model Agreement / kGranularPass)";
    out.detail = absl::StrCat("Diff: ", model_inv_gran.first_diff_detail, "\ncand_pre_gran:\n",
                              cand_pre_gran.FormatSummary());
    return out;
  }
  out.inv_granular_expanded = cand_pre_gran.TotalInsnCount() > post_gran.TotalInsnCount();
  out.inv_granular_merges = model_inv_gran.successes.size();

  // -------------------------------------------------------------------------
  // Oracle 2B: Right-Inverse & Non-Triviality on `post_full` (kGccCombineInstructions)
  // -------------------------------------------------------------------------
  const StageStepOutput step_full =
      out.dual_mode_diverged
          ? InvertTryCombineWithChoices(post_full, profile, /*assignments=*/{}, /*guidance=*/{})
          : step_gran;
  if (!step_full.ok || step_full.cfg.pass != RtlPassKind::kFlow) {
    out.failed = true;
    out.oracle_name = "Oracle 2 (InvertTryCombine / kGccCombineInstructions)";
    out.detail = absl::StrCat("InvertTryCombineWithChoices failed: ", step_full.conflict.reason,
                              "\npost_full:\n", post_full.FormatSummary());
    return out;
  }
  const RtlControlFlowGraph& cand_pre_full = step_full.cfg;
  if (out.dual_mode_diverged) {
    std::string recog_err;
    if (!ValidateCfgRecogValid(cand_pre_full, profile, ctx, hooks, &recog_err)) {
      out.failed = true;
      out.oracle_name = "Oracle 2 (Recog-Validity of cand_pre / kGccCombineInstructions)";
      out.detail = absl::StrCat(recog_err, "\ncand_pre_full:\n", cand_pre_full.FormatSummary());
      return out;
    }
  }
  {
    const RightInverseVerifier verifier(ctx, hooks, &provider);
    hooks->ApplyCompilationProfile(profile);
    const RightInverseResult live_res = verifier.VerifyCombineStageRightInverse(post_full);
    if (!live_res.matches) {
      out.failed = true;
      out.oracle_name = "Oracle 2 (Live GCC Replay / kGccCombineInstructions)";
      out.detail =
          absl::StrCat("Diff: ", live_res.diff_detail, "\ncand_pre_full:\n",
                       cand_pre_full.FormatSummary(), "\npost_full:\n", post_full.FormatSummary());
      return out;
    }
  }
  const CombineReplayResult model_inv_full =
      VerifyCombineReplay(cand_pre_full, post_full, profile, DispatchMode::kGccCombineInstructions);
  if (!model_inv_full.exact_match) {
    out.failed = true;
    out.oracle_name = "Oracle 2 (combine_model Agreement / kGccCombineInstructions)";
    out.detail = absl::StrCat("Diff: ", model_inv_full.first_diff_detail, "\ncand_pre_full:\n",
                              cand_pre_full.FormatSummary());
    return out;
  }
  out.inv_full_expanded = cand_pre_full.TotalInsnCount() > post_full.TotalInsnCount();
  out.inv_full_merges = model_inv_full.successes.size();
  return out;
}

bool IsJumpOrTerminatorInsn(const RtlInsn& insn) {
  if (insn.loop_note_kind.has_value()) {
    return false;
  }
  const absl::StatusOr<RtlExpr> pat = insn.ParseExpr();
  if (!pat.ok()) {
    return false;
  }
  if (pat->op == RtlOp::kReturn || pat->op == RtlOp::kAddrVec || pat->op == RtlOp::kAddrDiffVec) {
    return true;
  }
  return pat->IsSet() && pat->SetDest().op == RtlOp::kPc;
}

// Deterministic delta-shrinker (blocks first, then instructions) for failing
// `.05.flow` CFGs (`step38_design.md` §6.3).
RtlControlFlowGraph ShrinkFailingCombineCfg(
    const RtlControlFlowGraph& failing_cfg, const CompilationProfile& profile,
    bool refresh_flow_state, absl::FunctionRef<bool(const RtlControlFlowGraph&)> still_fails,
    int max_checks = 96) {
  RtlControlFlowGraph best = failing_cfg;
  int checks = 0;

  auto refresh_liveness = [&](RtlControlFlowGraph* cfg) {
    if (!refresh_flow_state || profile.optimize_level <= 0) {
      return;
    }
    const int prev_max = cfg->sideband.max_regno;
    RtlLivenessOptions lopts;
    lopts.reload_completed = false;
    lopts.update_reg_notes = true;
    lopts.preserve_phantom_pseudos = false;
    lopts.include_call_reg_notes = false;
    lopts.model_dead_insn_elimination = false;
    ReconstructRtlLiveness(cfg, profile, lopts);
    cfg->sideband.max_regno = std::max(cfg->sideband.max_regno, prev_max);
  };

  // Phase 1: Block-level shrinking — try isolating each single block `b` first.
  if (best.rpo_blocks.size() > 1) {
    for (size_t b = 0; b < best.rpo_blocks.size() && checks < max_checks; ++b) {
      RtlControlFlowGraph single = best;
      single.rpo_blocks = {best.rpo_blocks[b]};
      single.rpo_blocks[0].id = 0;
      single.rpo_blocks[0].successors.clear();
      single.rpo_blocks[0].predecessors.clear();
      single.rpo_blocks[0].has_label = false;
      single.rpo_blocks[0].has_trailing_barrier = false;
      while (!single.rpo_blocks[0].rtl_insns.empty() &&
             IsJumpOrTerminatorInsn(single.rpo_blocks[0].rtl_insns.back())) {
        single.rpo_blocks[0].rtl_insns.pop_back();
        single.rpo_blocks[0].instructions.pop_back();
      }
      if (single.rpo_blocks[0].rtl_insns.empty()) {
        continue;
      }
      refresh_liveness(&single);
      ++checks;
      if (still_fails(single)) {
        best = std::move(single);
        break;
      }
    }
  }

  // Phase 2: Instruction-level shrinking — coarse-to-fine deletion (`4, 2, 1`).
  for (size_t chunk : {size_t{4}, size_t{2}, size_t{1}}) {
    for (int pass = 0; pass < 6 && best.TotalInsnCount() > 2 && checks < max_checks; ++pass) {
      bool shrunk_this_pass = false;
      for (size_t b = 0; b < best.rpo_blocks.size() && checks < max_checks; ++b) {
        size_t rev = best.rpo_blocks[b].rtl_insns.size();
        while (rev > 0 && checks < max_checks) {
          const size_t del_count = std::min(chunk, rev);
          const size_t start = rev - del_count;
          rev = start;
          if (best.rpo_blocks[b].rtl_insns.size() <= del_count) {
            continue;
          }
          bool touches_jump = false;
          if (best.rpo_blocks.size() > 1) {
            for (size_t k = start; k < start + del_count; ++k) {
              if (IsJumpOrTerminatorInsn(best.rpo_blocks[b].rtl_insns[k])) {
                touches_jump = true;
                break;
              }
            }
          }
          if (touches_jump) {
            continue;
          }
          RtlControlFlowGraph cand = best;
          cand.rpo_blocks[b].instructions.erase(
              cand.rpo_blocks[b].instructions.begin() + static_cast<std::ptrdiff_t>(start),
              cand.rpo_blocks[b].instructions.begin() +
                  static_cast<std::ptrdiff_t>(start + del_count));
          cand.rpo_blocks[b].rtl_insns.erase(
              cand.rpo_blocks[b].rtl_insns.begin() + static_cast<std::ptrdiff_t>(start),
              cand.rpo_blocks[b].rtl_insns.begin() +
                  static_cast<std::ptrdiff_t>(start + del_count));
          refresh_liveness(&cand);
          ++checks;
          if (still_fails(cand)) {
            best = std::move(cand);
            shrunk_this_pass = true;
            if (best.TotalInsnCount() <= 2) {
              break;
            }
          }
        }
      }
      if (!shrunk_this_pass) {
        break;
      }
    }
  }
  return best;
}

// =============================================================================
// 5. Test Fixtures & Entrypoints (`seed = 0..999` across 32 Shards + Meta-Tests)
// =============================================================================

class CombineModelFuzzTest : public ::testing::TestWithParam<int> {
 protected:
  static void SetUpTestSuite() {
    ctx = new GccContext();
    hooks = new FunctionHooks(ctx);
    provider = new FuzzTryCombineProvider();
  }

  static void TearDownTestSuite() {
    delete provider;
    provider = nullptr;
    delete hooks;
    hooks = nullptr;
    delete ctx;
    ctx = nullptr;
  }

  static GccContext* ctx;
  static FunctionHooks* hooks;
  static FuzzTryCombineProvider* provider;
};

GccContext* CombineModelFuzzTest::ctx = nullptr;
FunctionHooks* CombineModelFuzzTest::hooks = nullptr;
FuzzTryCombineProvider* CombineModelFuzzTest::provider = nullptr;

TEST_P(CombineModelFuzzTest, SeededDifferentialCombineAndRightInverseFuzz) {
  const int seed = GetParam();
  const GeneratedFuzzCase gen = GenerateCombineFuzzInput(seed);

  // Every generated seed must be 100% legal, `recog`-recognized `.05.flow` RTL
  // (0 skipped seeds!).
  std::string recog_err;
  ASSERT_TRUE(ValidateCfgRecogValid(gen.pre_cfg, gen.profile, ctx, hooks, &recog_err))
      << "Illegal generated `.05.flow` CFG on seed=" << seed << " (profile=" << gen.profile_label
      << ", topology=" << TopologyName(gen.plan.topology) << "): " << recog_err << "\nCFG:\n"
      << gen.pre_cfg.FormatSummary();

  const OracleOutcome outcome =
      EvaluateCombineOracles(gen.pre_cfg, gen.profile, ctx, hooks, *provider);
  if (outcome.failed) {
    const RtlControlFlowGraph shrunk = ShrinkFailingCombineCfg(
        gen.pre_cfg, gen.profile, /*refresh_flow_state=*/gen.plan.populate_flow_state,
        [&](const RtlControlFlowGraph& cand) {
          if (!ValidateCfgRecogValid(cand, gen.profile, ctx, hooks, /*out_err=*/nullptr)) {
            return false;
          }
          const OracleOutcome sub =
              EvaluateCombineOracles(cand, gen.profile, ctx, hooks, *provider);
          return sub.failed && sub.oracle_name == outcome.oracle_name;
        });
    FAIL() << outcome.oracle_name << " FAILED on seed=" << seed << " (profile=" << gen.profile_label
           << ", flags=[" << absl::StrJoin(gen.profile.c_flags, " ")
           << "], topology=" << TopologyName(gen.plan.topology)
           << ", populate_flow_state=" << gen.plan.populate_flow_state << ")\n"
           << outcome.detail << "\nShrunk minimal reproducer (" << shrunk.rpo_blocks.size()
           << " blocks, " << shrunk.TotalInsnCount() << " insns):\n"
           << shrunk.FormatSummary();
  }

  RecordProperty("profile", gen.profile_label);
  RecordProperty("opt_level", gen.profile.optimize_level);
  RecordProperty("topology", std::string(TopologyName(gen.plan.topology)));
  RecordProperty("forward_granular_merges", static_cast<int>(outcome.forward_granular_merges));
  RecordProperty("forward_full_merges", static_cast<int>(outcome.forward_full_merges));
  RecordProperty("inv_granular_expanded", outcome.inv_granular_expanded ? 1 : 0);
  RecordProperty("inv_granular_merges", static_cast<int>(outcome.inv_granular_merges));
  RecordProperty("inv_full_expanded", outcome.inv_full_expanded ? 1 : 0);
  RecordProperty("inv_full_merges", static_cast<int>(outcome.inv_full_merges));
  RecordProperty("dual_mode_diverged", outcome.dual_mode_diverged ? 1 : 0);
}

INSTANTIATE_TEST_SUITE_P(CombineModelFuzz1000Seeds, CombineModelFuzzTest,
                         ::testing::Range(0, kNumFuzzSeeds),
                         [](const ::testing::TestParamInfo<int>& info) {
                           return absl::StrFormat("Seed%04d", info.param);
                         });

// Meta-Test 1: Verifies full coverage of all 9 profiles, 5 CFG topologies,
// 10 construct families, all 10 comparison ops, volatile/call/note/pointer
// sidebands, AND aggregate non-triviality (live forward combines > 0, genuine
// Tier-1 `InvertTryCombine` expansions > 0, verified replay merges > 0, 0 skipped).
TEST(CombineModelFuzzCoverageAndNonTrivialityTest, ExercisesAllFeaturesAndNonTriviality) {
  const auto& profiles = GetFuzzCompilerProfiles();
  absl::btree_map<size_t, int> profile_counts;
  absl::btree_map<int, int> topology_counts;
  absl::btree_map<int, int> family_counts;
  absl::btree_set<RtlOp> all_cmps;
  int const_equal_cnt = 0;
  int nonconst_equal_cnt = 0;
  int equiv_cnt = 0;
  int vol_cnt = 0;
  int call_cnt = 0;
  int live_ptr_cnt = 0;
  int phantom_ptr_cnt = 0;
  int norsi_cnt = 0;
  int no_flow_state_cnt = 0;

  for (int seed = 0; seed < kNumFuzzSeeds; ++seed) {
    const GeneratedFuzzCase gen = GenerateCombineFuzzInput(seed);
    ++profile_counts[gen.plan.profile_idx];
    ++topology_counts[static_cast<int>(gen.plan.topology)];
    for (int f : gen.emitted_families) {
      ++family_counts[f];
    }
    all_cmps.insert(gen.emitted_cmp_ops.begin(), gen.emitted_cmp_ops.end());
    if (gen.emitted_const_equal) ++const_equal_cnt;
    if (gen.emitted_nonconst_equal) ++nonconst_equal_cnt;
    if (gen.emitted_reg_equiv) ++equiv_cnt;
    if (gen.emitted_volatile_mem) ++vol_cnt;
    if (gen.emitted_call_fusage) ++call_cnt;
    if (gen.emitted_live_ptr) ++live_ptr_cnt;
    if (gen.emitted_phantom_ptr) ++phantom_ptr_cnt;
    if (gen.emitted_norsi_pair) ++norsi_cnt;
    if (gen.profile.optimize_level > 0 && !gen.plan.populate_flow_state) ++no_flow_state_cnt;
  }

  for (size_t p = 0; p < profiles.size(); ++p) {
    EXPECT_GE(profile_counts[p], 100) << "Profile " << profiles[p].label << " under-covered";
  }
  for (int t = 0; t < kNumTopologies; ++t) {
    EXPECT_GE(topology_counts[t], 150) << "Topology " << t << " under-covered";
  }
  for (int f = 0; f < kNumConstructFamilies; ++f) {
    EXPECT_GE(family_counts[f], 100) << "Construct family " << f << " under-covered";
  }
  for (RtlOp cmp : {RtlOp::kEq, RtlOp::kNe, RtlOp::kLt, RtlOp::kLe, RtlOp::kGt, RtlOp::kGe,
                    RtlOp::kLtu, RtlOp::kLeu, RtlOp::kGtu, RtlOp::kGeu}) {
    EXPECT_TRUE(all_cmps.contains(cmp)) << "Missing comparison op " << static_cast<int>(cmp);
  }
  EXPECT_GT(const_equal_cnt, 20);
  EXPECT_GT(nonconst_equal_cnt, 20);
  EXPECT_GT(equiv_cnt, 20);
  EXPECT_GT(vol_cnt, 100);
  EXPECT_GT(call_cnt, 100);
  EXPECT_GT(live_ptr_cnt, 500);
  EXPECT_GT(phantom_ptr_cnt, 400);
  EXPECT_GT(norsi_cnt, 50);
  EXPECT_GT(no_flow_state_cnt, 50);

  // Stratified live execution check across all 9 profiles x 5 topologies (45 seeds)
  // confirming strictly positive live forward combines, genuine Tier-1 inversions,
  // and dual-mode (`kGranularPass` vs `kGccCombineInstructions`) divergence.
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  FuzzTryCombineProvider provider;
  size_t total_fwd_gran = 0;
  size_t total_fwd_full = 0;
  size_t total_inv_expanded = 0;
  size_t total_inv_merges = 0;
  size_t total_dual_diverged = 0;
  for (int seed = 0; seed < static_cast<int>(profiles.size() * kNumTopologies); ++seed) {
    const GeneratedFuzzCase gen = GenerateCombineFuzzInput(seed);
    std::string err;
    ASSERT_TRUE(ValidateCfgRecogValid(gen.pre_cfg, gen.profile, &ctx, &hooks, &err))
        << "seed=" << seed << ": " << err;
    const OracleOutcome res =
        EvaluateCombineOracles(gen.pre_cfg, gen.profile, &ctx, &hooks, provider);
    ASSERT_FALSE(res.failed) << "seed=" << seed << ": " << res.oracle_name << "\n" << res.detail;
    total_fwd_gran += res.forward_granular_merges;
    total_fwd_full += res.forward_full_merges;
    if (res.inv_granular_expanded || res.inv_full_expanded) {
      ++total_inv_expanded;
    }
    total_inv_merges += res.inv_granular_merges + res.inv_full_merges;
    if (res.dual_mode_diverged) {
      ++total_dual_diverged;
    }
  }
  EXPECT_GT(total_fwd_gran, 40u);
  EXPECT_GT(total_fwd_full, 40u);
  EXPECT_GT(total_inv_expanded, 10u);
  EXPECT_GT(total_inv_merges, 20u);
  EXPECT_GT(total_dual_diverged, 0u);
}

// Meta-Test 2: Verifies `ShrinkFailingCombineCfg` deterministically shrinks a
// multi-block failing `.05.flow` CFG (blocks first, then instructions) to a
// minimal reproducer containing the triggering pattern.
TEST(CombineModelFuzzShrinkerTest, DeltaShrinkerIsolatesBlockAndMinimalInsns) {
  const CompilationProfile prof{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kFlow;
  cfg.rpo_blocks.resize(2);
  cfg.rpo_blocks[0].id = 0;
  cfg.rpo_blocks[0].successors = {1};
  for (int i = 0; i < 6; ++i) {
    cfg.rpo_blocks[0].AddPatternOnly(
        absl::StrCat("(set (reg:SI ", 72 + i, ") (const_int ", i + 1, "))"));
  }
  cfg.rpo_blocks[1].id = 1;
  cfg.rpo_blocks[1].predecessors = {0};
  for (int i = 0; i < 8; ++i) {
    const int val = (i == 4) ? 29876 : (i + 10);
    cfg.rpo_blocks[1].AddPatternOnly(
        absl::StrCat("(set (reg:SI ", 80 + i, ") (const_int ", val, "))"));
  }
  cfg.rpo_blocks[1].AddPatternOnly("(set (reg:SI 2 v0) (reg:SI 84))");
  cfg.rpo_blocks[1].AddPatternOnly("(use (reg:SI 2 v0))");
  cfg.sideband.max_regno = 90;

  const RtlControlFlowGraph shrunk = ShrinkFailingCombineCfg(
      cfg, prof, /*refresh_flow_state=*/true, [](const RtlControlFlowGraph& cand) {
        for (const RtlBasicBlock& blk : cand.rpo_blocks) {
          for (const RtlInsn& insn : blk.rtl_insns) {
            const absl::StatusOr<RtlExpr> e = insn.ParseExpr();
            if (e.ok() && e->IsSet() && e->SetSrc().IsConstInt() && e->SetSrc().IntVal() == 29876) {
              return true;
            }
          }
        }
        return false;
      });
  EXPECT_EQ(shrunk.rpo_blocks.size(), 1u);
  EXPECT_LE(shrunk.TotalInsnCount(), 2u);
}

}  // namespace
}  // namespace rom_nom_nom::lifter::combine_model
