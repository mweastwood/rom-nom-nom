#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_map.h"
#include "absl/container/btree_set.h"
#include "absl/functional/function_ref.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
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
#include "lifter/invert_instantiate_virtual_regs.h"
#include "lifter/pipeline_search.h"
#include "lifter/virtual_regs_model.h"

extern "C" {
void GRegclassInit(void) asm("regclass_init");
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
using ::rom_nom_nom::lifter::combine_model::CombineTargetConfig;
using ::rom_nom_nom::lifter::virtual_regs_model::ComputeVirtualRegsOffsets;
using ::rom_nom_nom::lifter::virtual_regs_model::RunInstantiateVirtualRegsPass;
using ::rom_nom_nom::lifter::virtual_regs_model::VerifyInstantiateVirtualRegsReplay;
using ::rom_nom_nom::lifter::virtual_regs_model::VirtualRegsOffsets;
using ::rom_nom_nom::lifter::virtual_regs_model::VirtualRegsPassResult;
using ::rom_nom_nom::lifter::virtual_regs_model::VirtualRegsReplayResult;

constexpr int kNumFuzzSeeds = 1000;
constexpr int kNumProceduralSeeds = 600;
constexpr int kNumCorpusSeeds = kNumFuzzSeeds - kNumProceduralSeeds;
constexpr uint64_t kIvrFuzzSalt = 0x54D1F0221054ULL;

constexpr uint8_t kVirtualRegsChoiceNamespace = 0xD1;
constexpr uint8_t kChoiceKindSpMem = 1;
constexpr uint8_t kChoiceKindSpVal = 2;
constexpr uint8_t kChoiceKindSplit = 3;
constexpr uint8_t kChoiceKindFp = 4;

class FuzzVirtualRegsProvider final : public SubfunctionInverseProvider {
 public:
  RtlControlFlowGraph InvertInstantiateVirtualRegs(const RtlControlFlowGraph& x) const override {
    return lifter::InvertInstantiateVirtualRegs(x);
  }

  RtlControlFlowGraph InvertInstantiateVirtualRegs(
      const RtlControlFlowGraph& x, const CompilationProfile& profile) const override {
    return lifter::InvertInstantiateVirtualRegs(x, profile);
  }
};

class FixedCfgVirtualRegsProvider final : public SubfunctionInverseProvider {
 public:
  explicit FixedCfgVirtualRegsProvider(RtlControlFlowGraph pre_cfg)
      : pre_cfg_(std::move(pre_cfg)) {}

  RtlControlFlowGraph InvertInstantiateVirtualRegs(
      const RtlControlFlowGraph& /*x*/) const override {
    return pre_cfg_;
  }

  RtlControlFlowGraph InvertInstantiateVirtualRegs(
      const RtlControlFlowGraph& /*x*/, const CompilationProfile& /*profile*/) const override {
    return pre_cfg_;
  }

 private:
  RtlControlFlowGraph pre_cfg_;
};

// =============================================================================
// 1. 11-Profile Matrix & 10-Scenario Procedural Taxonomy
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
      {"O2_mabicalls", {.optimize_level = 2, .c_flags = {"-O2", "-mabicalls"}}},
      {"O2_mdebuga", {.optimize_level = 2, .c_flags = {"-O2", "-mdebuga"}}},
      {"O2_fno_omit_fp", {.optimize_level = 2, .c_flags = {"-O2", "-fno-omit-frame-pointer"}}},
  };
  return *k_profiles;
}

enum class IvrScenarioKind : int {
  kAllFourVregsArgpZeroAndMultiBlock = 0,
  kSplitS1OverflowNeg32768ZeroAndPic = 1,
  kSplitS2aAndS2bBareVirtualRegs = 2,
  kSplitS3MdebugaModesNestedPreserveForceMem = 3,
  kSplitS4SetVirtualDest = 4,
  kMultiSplitConsumerMovstrsiAndMatchDup = 5,
  kCombinedSpMemValueAllocaAndCallFusage = 6,
  kSubregBareFpRegNotesAndVolatileMem = 7,
  kAsmOperandsAndTrailingClobberStripping = 8,
  kMultiBlockCombinedStressAndCdbjIsolation = 9,
};

constexpr int kNumIvrScenarios = 10;

std::string_view ScenarioName(IvrScenarioKind kind) {
  switch (kind) {
    case IvrScenarioKind::kAllFourVregsArgpZeroAndMultiBlock:
      return "AllFourVregsMultiBlock";
    case IvrScenarioKind::kSplitS1OverflowNeg32768ZeroAndPic:
      return "SplitS1ZeroAndPic";
    case IvrScenarioKind::kSplitS2aAndS2bBareVirtualRegs:
      return "SplitS2aS2bBare";
    case IvrScenarioKind::kSplitS3MdebugaModesNestedPreserveForceMem:
      return "SplitS3MdebugaNested";
    case IvrScenarioKind::kSplitS4SetVirtualDest:
      return "SplitS4SetDest";
    case IvrScenarioKind::kMultiSplitConsumerMovstrsiAndMatchDup:
      return "MultiSplitMovstrsiMatchDup";
    case IvrScenarioKind::kCombinedSpMemValueAllocaAndCallFusage:
      return "CombinedSpCallFusage";
    case IvrScenarioKind::kSubregBareFpRegNotesAndVolatileMem:
      return "SubregFpNotesVolatile";
    case IvrScenarioKind::kAsmOperandsAndTrailingClobberStripping:
      return "AsmOperandsClobberStrip";
    case IvrScenarioKind::kMultiBlockCombinedStressAndCdbjIsolation:
      return "MultiBlockStressCdbj";
  }
  return "Unknown";
}

struct GeneratedIvrFuzzCase {
  int seed = 0;
  bool is_corpus_mutated = false;
  size_t profile_idx = 0;
  std::string profile_label;
  CompilationProfile profile;
  IvrScenarioKind scenario = IvrScenarioKind::kAllFourVregsArgpZeroAndMultiBlock;
  std::string source_label;
  RtlControlFlowGraph pre_cfg;
  bool check_block0_suppression = false;
  bool has_pic_flag = false;
  bool has_no_force_mem_flag = false;
  bool has_mdebuga_flag = false;
  bool has_mabicalls_flag = false;
  bool has_asm_operands = false;
  bool has_call_fusage = false;
  bool has_reg_note_set = false;
};

bool HasFlag(const CompilationProfile& profile, std::string_view flag) {
  for (const std::string& f : profile.c_flags) {
    if (f == flag) {
      return true;
    }
  }
  return false;
}

void AppendFlagIfMissing(CompilationProfile* profile, std::string_view flag) {
  if (!HasFlag(*profile, flag)) {
    profile->c_flags.emplace_back(flag);
  }
}

RtlExpr MustParseExpr(std::string_view sexpr) {
  absl::StatusOr<RtlExpr> parsed = RtlExpr::Parse(sexpr);
  EXPECT_TRUE(parsed.ok()) << "Failed to parse: " << sexpr << " (" << parsed.status() << ")";
  return parsed.value_or(RtlExpr::MakeNil());
}

// =============================================================================
// 2. Live GCC Replay, Recog, & Provenance Helpers
// =============================================================================

RtlControlFlowGraph RunLiveGccInstantiateVirtualRegs(GccContext* ctx, FunctionHooks* hooks,
                                                     const RtlControlFlowGraph& pre_cfg,
                                                     const CompilationProfile& profile) {
  hooks->ApplyCompilationProfile(profile);
  return hooks->RunInstantiateVirtualRegs(*ctx, pre_cfg);
}

bool ValidateCfgRecogValid(const RtlControlFlowGraph& cfg, const CompilationProfile& profile,
                           GccContext* ctx, FunctionHooks* hooks, std::string* err) {
  ctx->BeginFunction("ivr_fuzz_recog_check");
  hooks->ApplyCompilationProfile(profile);
  GRegclassInit();
  ctx->MaterializeFromCfg(cfg);
  return hooks->ValidateMaterializedInsnsRecognizable(err);
}

std::string VerifyCandidatePreAgainstPost(GccContext* ctx, FunctionHooks* hooks,
                                          const RtlControlFlowGraph& cand_pre,
                                          const RtlControlFlowGraph& post_x,
                                          const CompilationProfile& profile, std::string_view tag) {
  FixedCfgVirtualRegsProvider fixed_provider(cand_pre);
  RightInverseVerifier fixed_verifier(ctx, hooks, &fixed_provider);

  hooks->ApplyCompilationProfile(profile);
  const RightInverseResult direct_res =
      fixed_verifier.VerifyInstantiateVirtualRegsRightInverse(post_x);
  if (!direct_res.matches) {
    return absl::StrCat(tag, " [direct]: ", direct_res.diff_detail);
  }

  const RtlControlFlowGraph replayed =
      RunLiveGccInstantiateVirtualRegs(ctx, hooks, cand_pre, profile);
  if (replayed.sideband.max_regno != post_x.sideband.max_regno) {
    return absl::StrCat(tag, " [max_regno]: got=", replayed.sideband.max_regno,
                        " exp=", post_x.sideband.max_regno);
  }
  if (replayed.sideband.pointer_regnos != post_x.sideband.pointer_regnos) {
    return absl::StrCat(tag, " [pointer_regnos mismatch]");
  }
  return "";
}

std::string CheckProvenance(const StageStepOutput& step, const RtlControlFlowGraph& post_x) {
  const size_t n_blocks = post_x.rpo_blocks.size();
  if (step.cfg.rpo_blocks.size() != n_blocks) {
    return absl::StrCat("Block count mismatch: got=", step.cfg.rpo_blocks.size(),
                        " exp=", n_blocks);
  }
  if (step.output_block_to_input_blocks.size() != n_blocks) {
    return "output_block_to_input_blocks size mismatch";
  }
  if (step.output_insn_to_input_insn.size() != n_blocks) {
    return "output_insn_to_input_insn size mismatch";
  }
  for (size_t b = 0; b < n_blocks; ++b) {
    if (step.output_block_to_input_blocks[b] != absl::btree_set<size_t>{b}) {
      return absl::StrCat("Non-identity block provenance at B", b);
    }
    const auto& insn_prov = step.output_insn_to_input_insn[b];
    if (insn_prov.size() != step.cfg.rpo_blocks[b].instructions.size()) {
      return absl::StrCat("Insn provenance size mismatch at B", b);
    }
    std::optional<size_t> prev_idx;
    const size_t post_len = post_x.rpo_blocks[b].instructions.size();
    for (size_t j = 0; j < insn_prov.size(); ++j) {
      if (!insn_prov[j].has_value() || *insn_prov[j] >= post_len) {
        return absl::StrCat("Out-of-range insn provenance at B", b, " j=", j);
      }
      if (prev_idx.has_value() && *insn_prov[j] <= *prev_idx) {
        return absl::StrCat("Non-monotonic insn provenance at B", b, " j=", j);
      }
      prev_idx = *insn_prov[j];
    }
  }
  return "";
}

// =============================================================================
// 3. Procedural Pre-`instantiate_virtual_regs` CFG Builder (Seeds 0..599)
// =============================================================================

class ProceduralIvrCfgBuilder {
 public:
  ProceduralIvrCfgBuilder(std::mt19937_64* rng, GeneratedIvrFuzzCase* out)
      : rng_(rng), out_(out), cfg_(&out->pre_cfg) {
    cfg_->pass = RtlPassKind::kRtl;
    cfg_->sideband.pointer_regnos = {kPtrReg};
  }

  static constexpr int kPtrReg = 72;
  static constexpr int kIdxReg = 73;
  static constexpr int kValReg = 74;
  static constexpr int kAuxReg = 75;

  int AllocPseudo() { return next_reg_++; }
  int AllocLabelNum() { return next_lbl_++; }
  uint64_t NextU64() { return (*rng_)(); }
  int PickRange(int lo, int hi) {
    return lo + static_cast<int>((*rng_)() % static_cast<uint64_t>(hi - lo + 1));
  }
  template <typename T>
  T PickOne(absl::Span<const T> items) {
    return items[static_cast<size_t>((*rng_)() % items.size())];
  }

  VirtualRegsOffsets CurrentOffsets() const {
    const CombineTargetConfig tcfg = CombineTargetConfig::FromProfile(out_->profile);
    return ComputeVirtualRegsOffsets(cfg_->sideband, tcfg);
  }

  size_t AddBlock(bool has_label = false) {
    const size_t idx = cfg_->rpo_blocks.size();
    cfg_->rpo_blocks.emplace_back();
    cfg_->rpo_blocks.back().id = static_cast<uint32_t>(idx);
    cfg_->rpo_blocks.back().has_label = has_label;
    return idx;
  }

  void EmitPrologueInits(size_t b) {
    RtlBasicBlock& blk = cfg_->rpo_blocks[b];
    blk.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 4 a0))", kPtrReg));
    blk.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 5 a1))", kIdxReg));
    blk.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 6 a2))", kValReg));
    blk.AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 7 a3))", kAuxReg));
  }

  void EmitReturnTail(size_t b, int ret_reg = kValReg) {
    RtlBasicBlock& blk = cfg_->rpo_blocks[b];
    blk.AddPatternOnly(absl::StrFormat("(set (reg/i:SI 2 v0) (reg:SI %d))", ret_reg));
    blk.AddPatternOnly("(use (reg/i:SI 2 v0))");
  }

  void EmitCondBranch(size_t from_b, size_t taken_b, size_t fall_b, int lbl_num,
                      int reg = kAuxReg) {
    RtlBasicBlock& blk = cfg_->rpo_blocks[from_b];
    const char* op = ((NextU64() & 1U) == 0U) ? "ne" : "eq";
    blk.AddPatternOnly(absl::StrFormat(
        "(set (pc) (if_then_else (%s:SI (reg:SI %d) (const_int 0)) (label_ref L%d) (pc)))", op, reg,
        lbl_num));
    blk.successors = {taken_b, fall_b};
    cfg_->rpo_blocks[taken_b].has_label = true;
  }

  void EmitSimpleJump(size_t from_b, size_t target_b, int lbl_num) {
    RtlBasicBlock& blk = cfg_->rpo_blocks[from_b];
    blk.AddPatternOnly(absl::StrFormat("(set (pc) (label_ref L%d))", lbl_num));
    blk.successors = {target_b};
    blk.has_trailing_barrier = true;
    cfg_->rpo_blocks[target_b].has_label = true;
  }

  void Finalize() {
    cfg_->sideband.max_regno = next_reg_;
    out_->has_pic_flag = HasFlag(out_->profile, "-fpic");
    out_->has_no_force_mem_flag = HasFlag(out_->profile, "-fno-force-mem");
    out_->has_mdebuga_flag = HasFlag(out_->profile, "-mdebuga");
    out_->has_mabicalls_flag = HasFlag(out_->profile, "-mabicalls");
  }

  // Scenario 1: All 4 virtual regs (68..71) + `$0` vs `argp` + multi-block CFGs
  // with varied `outgoing_args_size` & `-mabicalls`.
  void BuildAllFourVregsArgpZeroAndMultiBlock() {
    static constexpr int kOutSizes[] = {0, 16, 24, 32, 64, 32752, 32768, 40000};
    cfg_->sideband.outgoing_args_size = PickOne<int>(kOutSizes);
    if ((NextU64() % 3) == 0) {
      AppendFlagIfMissing(&out_->profile, "-mabicalls");
    }
    const VirtualRegsOffsets off = CurrentOffsets();

    const size_t b0 = AddBlock();
    const size_t b1 = AddBlock();
    const size_t b2 = AddBlock(/*has_label=*/true);
    const size_t b3 = AddBlock(/*has_label=*/true);
    EmitPrologueInits(b0);

    const int p_in0 = AllocPseudo();
    const int p_in1 = AllocPseudo();
    const int p_zero = AllocPseudo();
    const int p_var0 = AllocPseudo();
    const int p_var1 = AllocPseudo();
    const int p_dyn = AllocPseudo();

    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (mem:SI (reg:SI 68)))", p_in0));
    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (mem:SI (plus:SI (reg:SI 68) (const_int %d))))", p_in1,
                        PickRange(4, 32)));
    cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 0 $0))", p_zero));
    EmitCondBranch(b0, b2, b1, AllocLabelNum());

    cfg_->rpo_blocks[b1].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (mem:SI (reg:SI 69)))", p_var0));
    cfg_->rpo_blocks[b1].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (mem:SI (plus:SI (reg:SI 69) (const_int %d))))", p_var1,
                        -off.var_offset));
    cfg_->rpo_blocks[b1].AddPatternOnly(
        absl::StrFormat("(set (mem:SI (reg:SI 71)) (reg:SI %d))", p_in0));
    EmitSimpleJump(b1, b3, AllocLabelNum());

    cfg_->rpo_blocks[b2].AddPatternOnly(absl::StrFormat(
        "(set (reg:SI %d) (plus:SI (reg:SI 70) (const_int %d)))", p_dyn, PickRange(0, 16) * 4));
    cfg_->rpo_blocks[b2].AddPatternOnly(
        absl::StrFormat("(set (mem:SI (plus:SI (reg:SI 71) (const_int %d))) (reg:SI %d))",
                        PickRange(4, 24), p_in1));
    cfg_->rpo_blocks[b2].successors = {b3};

    cfg_->rpo_blocks[b3].AddPatternOnly(absl::StrFormat(
        "(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))", kValReg, p_in0, p_zero));
    EmitReturnTail(b3, kValReg);
  }

  // Scenario 2: Split S1 (`addsi3` large-int overflow, `-32768`, `c_pre == 0` at `32768`,
  // `-fpic` scratch).
  void BuildSplitS1OverflowNeg32768ZeroAndPic() {
    const int variant = PickRange(0, 3);
    if (variant == 2) {
      cfg_->sideband.outgoing_args_size = 32768;
    } else {
      static constexpr int kSizes[] = {16, 24, 32, 32768};
      cfg_->sideband.outgoing_args_size = PickOne<int>(kSizes);
    }
    if (variant == 3 || (NextU64() % 3) == 0) {
      AppendFlagIfMissing(&out_->profile, "-fpic");
    }
    const VirtualRegsOffsets off = CurrentOffsets();

    const size_t b0 = AddBlock();
    EmitPrologueInits(b0);

    // Large-int overflow: `32760 + var_offset > 32767`.
    const int p1 = AllocPseudo();
    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI 69) (const_int %d)))", p1,
                        32768 - off.var_offset + PickRange(0, 200)));
    // Exact `-32768` boundary (`addsi3` rejects `-32768`).
    const int p2 = AllocPseudo();
    cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
        "(set (reg:SI %d) (plus:SI (reg:SI 69) (const_int %d)))", p2, -32768 - off.var_offset));
    // Class B1: `c_pre == 0` at `var_offset >= 32768` with 2 uses of `p3` so S2b cannot absorb it.
    if (off.var_offset >= 32768) {
      const int p3 = AllocPseudo();
      cfg_->rpo_blocks[b0].AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI 69) (const_int 0)))", p3));
      cfg_->rpo_blocks[b0].AddPatternOnly(
          absl::StrFormat("(set (mem:SI (reg:SI %d)) (reg:SI %d))", kPtrReg, p3));
      cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
          "(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))", kValReg, kValReg, p3));
    }
    // `-fpic` S1 scratch with `pic_address_needs_scratch` (`const (plus (symbol_ref) 40000)`).
    if (HasFlag(out_->profile, "-fpic")) {
      const int p4 = AllocPseudo();
      cfg_->rpo_blocks[b0].AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI 69) "
                          "(const:SI (plus:SI (symbol_ref:SI (\"g_s1_pic\")) (const_int %d)))))",
                          p4, 40000 + PickRange(0, 128) * 4));
      cfg_->rpo_blocks[b0].AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))", kValReg, p1, p4));
    } else {
      cfg_->rpo_blocks[b0].AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))", kValReg, p1, p2));
    }
    // Keep `p1` and `p2` multi-used so S1 stays cleanly distinct from S2.
    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(set (mem:SI (reg:SI %d)) (reg:SI %d))", kPtrReg, p1));
    cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
        "(set (mem:SI (plus:SI (reg:SI %d) (const_int 4))) (reg:SI %d))", kPtrReg, p2));
    EmitReturnTail(b0, kValReg);
  }

  // Scenario 3: Split S2a & S2b (bare `69`/`70` stored to `MEM`, indexed `(plus 69 reg)`,
  // `offset > 32767`, `alloca` results).
  void BuildSplitS2aAndS2bBareVirtualRegs() {
    static constexpr int kSizes[] = {16, 24, 32, 32768, 40000};
    cfg_->sideband.outgoing_args_size = PickOne<int>(kSizes);

    const size_t b0 = AddBlock();
    EmitPrologueInits(b0);

    // Dynamic `alloca`-style stack pointer adjust.
    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(set (reg:SI 29 sp) (minus:SI (reg:SI 29 sp) (reg:SI %d)))", kAuxReg));

    // Bare `69` and `70` stored directly to `MEM`.
    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(set (mem:SI (reg:SI %d)) (reg:SI 69))", kPtrReg));
    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(set (mem:SI (plus:SI (reg:SI %d) (const_int 4))) (reg:SI 70))", kPtrReg));

    // Indexed `(plus 69 reg)` and `(plus 70 reg)`.
    const int p_idx69 = AllocPseudo();
    const int p_idx70 = AllocPseudo();
    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI 69) (reg:SI %d)))", p_idx69, kIdxReg));
    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI 70) (reg:SI %d)))", p_idx70, kIdxReg));

    // Direct `alloca` result copy `(set dst (reg 70))`.
    const int p_alloca = AllocPseudo();
    cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 70))", p_alloca));

    cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
        "(set (reg:SI %d) (xor:SI (reg:SI %d) (reg:SI %d)))", kValReg, p_idx69, p_idx70));
    cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
        "(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))", kValReg, kValReg, p_alloca));
    EmitReturnTail(b0, kValReg);
  }

  // Scenario 4: Split S3 (`-mdebuga` large `MEM` displacements across `QI/HI/SI/DI/SF/DF/BLK`,
  // burnt pseudo, nested `(plus (plus VIRT foo) CONST)`, `preserve_subexpressions_p()`,
  // `flag_force_mem`, `-32768` double `REG_EQUAL`).
  void BuildSplitS3MdebugaModesNestedPreserveForceMem() {
    cfg_->sideband.outgoing_args_size = PickOne<int>({16, 24, 32});
    if ((NextU64() & 1U) == 0U) {
      AppendFlagIfMissing(&out_->profile, "-mdebuga");
    }
    if ((NextU64() & 1U) == 0U) {
      AppendFlagIfMissing(&out_->profile, "-fno-force-mem");
    }
    const VirtualRegsOffsets off = CurrentOffsets();

    const size_t b0 = AddBlock();
    EmitPrologueInits(b0);

    // Pick 2 distinct modes from `{QI, HI, SI, DI, SF, DF, BLK}` for large-offset `MEM`.
    const int mode_kind = PickRange(0, 6);
    const int big_off = 32760 + PickRange(0, 8) * 8;
    if (mode_kind == 0) {
      const int p = AllocPseudo();
      cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
          "(set (reg:QI %d) (mem:QI (plus:SI (reg:SI 69) (const_int %d))))", p, big_off));
    } else if (mode_kind == 1) {
      const int p = AllocPseudo();
      cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
          "(set (reg:HI %d) (mem:HI (plus:SI (reg:SI 69) (const_int %d))))", p, big_off));
    } else if (mode_kind == 2) {
      const int p = AllocPseudo();
      cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
          "(set (reg:SI %d) (mem:SI (plus:SI (reg:SI 69) (const_int %d))))", p, big_off));
    } else if (mode_kind == 3) {
      const int p = AllocPseudo();
      cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
          "(set (reg:DI %d) (mem:DI (plus:SI (reg:SI 69) (const_int %d))))", p, big_off));
    } else if (mode_kind == 4) {
      const int p = AllocPseudo();
      cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
          "(set (reg:SF %d) (mem:SF (plus:SI (reg:SI 69) (const_int %d))))", p, big_off));
    } else if (mode_kind == 5) {
      const int p = AllocPseudo();
      cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
          "(set (reg:DF %d) (mem:DF (plus:SI (reg:SI 69) (const_int %d))))", p, big_off));
    } else {
      cfg_->rpo_blocks[b0].AddPatternOnly(
          absl::StrFormat("(parallel[ (set (mem:BLK (plus:SI (reg:SI 69) (const_int %d))) "
                          "(mem:BLK (reg:SI %d))) (clobber (scratch:SI)) (clobber (scratch:SI)) "
                          "(clobber (scratch:SI)) (clobber (scratch:SI)) (use (const_int 16)) "
                          "(use (const_int 4)) (use (const_int 0)) ] )",
                          big_off, kPtrReg));
    }

    // `preserve_subexpressions_p()` on `SYMBOL_REF` vs `SYMBOL_REF /v`.
    const int p_sym = AllocPseudo();
    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (mem:SI (plus:SI (reg:SI 69) (%s:SI (\"g_s3_sym\")))))",
                        p_sym, ((NextU64() & 1U) == 0U) ? "symbol_ref" : "symbol_ref/v"));

    // Nested `(plus (plus 69 foo) CONST)` with `flag_force_mem` (`MEM`), `MINUS`, `MULT`,
    // or `-32768` double `REG_EQUAL`.
    const int nested_kind = PickRange(0, 3);
    const int p_nest = AllocPseudo();
    if (nested_kind == 0) {
      cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
          "(set (reg:SI %d) (mem:SI (plus:SI (plus:SI (reg:SI 69) (mem:SI (reg:SI %d))) "
          "(const_int 4))))",
          p_nest, kPtrReg));
    } else if (nested_kind == 1) {
      cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
          "(set (reg:SI %d) (mem:SI (plus:SI (plus:SI (reg:SI 69) (reg:SI %d)) (const_int %d))))",
          p_nest, kIdxReg, -32768 - off.var_offset));
    } else if (nested_kind == 2) {
      cfg_->rpo_blocks[b0].AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (mem:SI (plus:SI (plus:SI (reg:SI 69) "
                          "(mult:SI (reg:SI %d) (const_int %d))) (const_int 4))))",
                          p_nest, kIdxReg, PickOne<int>({3, 4, 12})));
    } else {
      cfg_->rpo_blocks[b0].AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (mem:SI (plus:SI (plus:SI (reg:SI 69) "
                          "(minus:SI (reg:SI %d) (const_int 8))) (const_int 4))))",
                          p_nest, kIdxReg));
    }

    cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
        "(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))", kValReg, p_sym, p_nest));
    EmitReturnTail(b0, kValReg);
  }

  // Scenario 5: Split S4 (`SET_DEST == virtual_reg`, `REG` and `PLUS` sources,
  // `offset == 0`, `offset > 0`, `offset == 32768` `-32768` double `REG_EQUAL`).
  void BuildSplitS4SetVirtualDest() {
    const int size_mode = PickRange(0, 3);
    const bool has_abi = HasFlag(out_->profile, "-mabicalls");
    if (size_mode == 0) {
      cfg_->sideband.outgoing_args_size = 0;
    } else if (size_mode == 1) {
      cfg_->sideband.outgoing_args_size = 16;
    } else if (size_mode == 2) {
      cfg_->sideband.outgoing_args_size = 32;
    } else {
      // Hit exact `var_offset == 32768` (or `dynamic_offset == 32768`) -> `-32768` double
      // `REG_EQUAL`!
      cfg_->sideband.outgoing_args_size = (has_abi && (NextU64() & 1U) == 0U) ? 32760 : 32768;
    }

    const size_t b0 = AddBlock();
    EmitPrologueInits(b0);

    // 1. `SET_DEST == 69` with `REG` src.
    cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat("(set (reg:SI 69) (reg:SI %d))", kPtrReg));
    // 2. `SET_DEST == 70` with `PLUS` src.
    cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
        "(set (reg:SI 70) (plus:SI (reg:SI %d) (const_int %d)))", kIdxReg, PickRange(4, 24)));
    // 3. `SET_DEST == 68` or `71` with `REG` or `PLUS` src (offset == 0!).
    const int vzero = ((NextU64() & 1U) == 0U) ? 68 : 71;
    if ((NextU64() & 1U) == 0U) {
      cfg_->rpo_blocks[b0].AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI %d) (const_int 8)))", vzero, kAuxReg));
    } else {
      cfg_->rpo_blocks[b0].AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (reg:SI %d))", vzero, kAuxReg));
    }
    EmitReturnTail(b0, kValReg);
  }

  // Scenario 6: Multi-split single consumer (`(plus (reg 69) (reg 70))`,
  // `movstrsi` under `-mdebuga`, `match_dup` `divmodsi4` / `madsi`).
  void BuildMultiSplitConsumerMovstrsiAndMatchDup() {
    cfg_->sideband.outgoing_args_size = PickOne<int>({16, 24, 32});
    const bool use_mdebuga = ((NextU64() % 3) != 0);
    if (use_mdebuga) {
      AppendFlagIfMissing(&out_->profile, "-mdebuga");
    }
    const bool use_mad = ((NextU64() % 3) == 0) && !HasFlag(out_->profile, "-mips3") &&
                         !HasFlag(out_->profile, "-mips4");
    if (use_mad) {
      AppendFlagIfMissing(&out_->profile, "-mmad");
    }

    const size_t b0 = AddBlock();
    EmitPrologueInits(b0);

    // 1. Two S2 splits on a single consumer: `(plus (reg 69) (reg 70))`.
    const int p_both = AllocPseudo();
    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI 69) (reg:SI 70)))", p_both));

    // 2. S3 + S2 on a single store under `-mdebuga`.
    cfg_->rpo_blocks[b0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 69) (const_int 32760))) (reg:SI 69))");

    // 3. `movstrsi_internal` with TWO large `MEM:BLK` offsets under `-mdebuga` (2 S3 splits!).
    cfg_->rpo_blocks[b0].AddPatternOnly(
        "(parallel[ (set (mem:BLK (plus:SI (reg:SI 69) (const_int 32760))) "
        "(mem:BLK (plus:SI (reg:SI 70) (const_int 32760)))) "
        "(clobber (scratch:SI)) (clobber (scratch:SI)) "
        "(clobber (scratch:SI)) (clobber (scratch:SI)) "
        "(use (const_int 16)) (use (const_int 4)) (use (const_int 0)) ] )");

    // 4. `match_dup` `divmodsi4` (valid when `optimize_level > 0`, `mips.md:1295`) and/or `madsi`.
    if (out_->profile.optimize_level > 0) {
      const int p_q = AllocPseudo();
      const int p_r = AllocPseudo();
      cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
          "(parallel[ (set (reg:SI %d) (div:SI (reg:SI 69) (reg:SI %d))) "
          "(set (reg:SI %d) (mod:SI (reg:SI 69) (reg:SI %d))) "
          "(clobber (scratch:SI)) (clobber (scratch:SI)) (clobber (scratch:SI)) ] )",
          p_q, kIdxReg, p_r, kIdxReg));
      cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
          "(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))", kValReg, p_q, p_r));
    }
    if (use_mad) {
      cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
          "(parallel[ (set (reg:SI %d) (plus:SI (mult:SI (reg:SI 69) (reg:SI 70)) (reg:SI %d))) "
          "(clobber (scratch:SI)) (clobber (scratch:SI)) ] )",
          kValReg, kValReg));
    }

    cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
        "(set (reg:SI %d) (xor:SI (reg:SI %d) (reg:SI %d)))", kValReg, kValReg, p_both));
    EmitReturnTail(b0, kValReg);
  }

  // Scenario 7: Combined `MEM($sp)` + non-`MEM` `$sp` + native `$sp` adjust + `alloca` +
  // `call_fusage` invariance + `CALL_INSN` `REG_NOTES` drop.
  void BuildCombinedSpMemValueAllocaAndCallFusage() {
    cfg_->sideband.outgoing_args_size = PickOne<int>({0, 16, 24, 32});
    out_->has_call_fusage = true;

    const size_t b0 = AddBlock();
    EmitPrologueInits(b0);

    // Native `$sp` adjust (`alloca`-style).
    cfg_->rpo_blocks[b0].AddPatternOnly(
        "(set (reg:SI 29 sp) (plus:SI (reg:SI 29 sp) (const_int -32)))");
    // Combined `MEM($sp)` AND non-`MEM` `$sp` in the same instruction.
    cfg_->rpo_blocks[b0].AddPatternOnly(
        "(set (mem:SI (plus:SI (reg:SI 71) (const_int 16))) (reg:SI 29 sp))");
    // `alloca` result + `REG_EQUAL` carrying `MEM($sp)`.
    const int p_dyn = AllocPseudo();
    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (reg:SI 70)) "
                        "(expr_list:REG_EQUAL (mem:SI (plus:SI (reg:SI 71) (const_int 8))) (nil))",
                        p_dyn));
    // Arg setup + `CALL_INSN` with `call_fusage` containing virtual reg `69` AND pre-pass
    // `REG_NOTES` (which GCC dematerialization drops while keeping `call_fusage` verbatim!).
    cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat("(set (reg:SI 4 a0) (reg:SI %d))", p_dyn));
    RtlInsn call_insn;
    call_insn.canonical_pattern =
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"fuzz_callee\"))) "
        "(const_int 16))) (clobber (reg:SI 31 ra)) ] ) "
        "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))";
    call_insn.has_explicit_call_fusage = true;
    call_insn.call_fusage = {MustParseExpr("(use (reg:SI 4 a0))"),
                             MustParseExpr("(use (reg:SI 69))")};
    cfg_->rpo_blocks[b0].AddInsn(std::move(call_insn));

    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (reg:SI 2 v0))", kValReg));
    EmitReturnTail(b0, kValReg);
  }

  // Scenario 8: `SUBREG($fp)`/`SUBREG($sp)` + bare `$fp` with `var_offset != 0` +
  // `REG_NOTES` (`REG_EQUIV`, `REG_EQUAL`, `SET` inside `REG_NOTES`, `MEM /v` `volatile_ok = 1`).
  void BuildSubregBareFpRegNotesAndVolatileMem() {
    cfg_->sideband.outgoing_args_size = PickOne<int>({0, 16, 24, 32});
    const VirtualRegsOffsets off = CurrentOffsets();
    out_->has_reg_note_set = true;

    const size_t b0 = AddBlock();
    EmitPrologueInits(b0);

    // `SUBREG($fp)` and `SUBREG($sp)`: virtual when offset == 0, native when offset != 0.
    const int p_sub_fp = AllocPseudo();
    const int p_sub_sp = AllocPseudo();
    if (off.var_offset == 0) {
      cfg_->rpo_blocks[b0].AddPatternOnly(
          absl::StrFormat("(set (reg:QI %d) (subreg:QI (reg:SI 69) 0))", p_sub_fp));
    } else {
      cfg_->rpo_blocks[b0].AddPatternOnly(
          absl::StrFormat("(set (reg:QI %d) (subreg:QI (reg:SI 30 $fp) 0))", p_sub_fp));
    }
    if (off.dynamic_offset == 0) {
      cfg_->rpo_blocks[b0].AddPatternOnly(
          absl::StrFormat("(set (reg:QI %d) (subreg:QI (reg:SI 70) 0))", p_sub_sp));
    } else {
      cfg_->rpo_blocks[b0].AddPatternOnly(
          absl::StrFormat("(set (reg:QI %d) (subreg:QI (reg:SI 29 sp) 0))", p_sub_sp));
    }

    // Bare `$fp` with `var_offset != 0` (from `(plus 69 -var_offset)` zero-simplification)
    // triggering `kFramePointerOrigin`!
    const int p_bare_fp = AllocPseudo();
    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (mem:SI (plus:SI (reg:SI 69) (const_int %d))))",
                        p_bare_fp, -off.var_offset));

    // `MEM /v` (`volatile_ok = 1`) + `REG_EQUIV` and `REG_EQUAL` with out-of-range `MEM`.
    const int p_vol = AllocPseudo();
    cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
        "(set (reg:SI %d) (mem/v:SI (plus:SI (reg:SI 69) (const_int 4)))) "
        "(expr_list:REG_EQUIV (mem:SI (plus:SI (reg:SI 68) (const_int 16))) "
        "(expr_list:REG_EQUAL (mem:SI (plus:SI (reg:SI 69) (const_int 40000))) (nil)))",
        p_vol));

    // Class B3: `SET` inside `REG_NOTES` (`$fp`, `argp`, `$sp` destinations must stay unrewritten).
    const int p_nset0 = AllocPseudo();
    const int p_nset1 = AllocPseudo();
    cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
        "(set (reg:SI %d) (reg:SI %d)) "
        "(expr_list:REG_EQUAL (set (reg:SI 30 $fp) (plus:SI (reg:SI 69) (const_int 4))) (nil))",
        p_nset0, kPtrReg));
    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (reg:SI %d)) "
                        "(expr_list:REG_EQUAL (set (reg:SI 0 argp) (reg:SI %d)) (nil))",
                        p_nset1, kIdxReg, kIdxReg));

    cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
        "(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))", kValReg, p_bare_fp, p_vol));
    EmitReturnTail(b0, kValReg);
  }

  // Scenario 9: Single- and multi-output `PARALLEL` `ASM_OPERANDS` (with shared input
  // vectors) + trailing `CLOBBER` stripping.
  void BuildAsmOperandsAndTrailingClobberStripping() {
    cfg_->sideband.outgoing_args_size = PickOne<int>({16, 24, 32});
    if ((NextU64() & 1U) == 0U) {
      AppendFlagIfMissing(&out_->profile, "-mdebuga");
    }
    out_->has_asm_operands = true;

    const size_t b0 = AddBlock();
    EmitPrologueInits(b0);

    // 1. Single-output `ASM_OPERANDS` with volatile `MEM` virtual reg.
    const int p_asm1 = AllocPseudo();
    const int asm_off = ((NextU64() & 1U) == 0U) ? 4 : 32760;
    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (asm_operands:SI (\"nop\") (\"=r\") 0 "
                        "[ (mem/v:SI (plus:SI (reg:SI 69) (const_int %d))) ] "
                        "[ (asm_input:SI (\"m\")) ] (\"fuzz.c\") 1))",
                        p_asm1, asm_off));

    // 2. Multi-output `PARALLEL` `ASM_OPERANDS` with shared input vector (in-place or `-mdebuga`
    // S3).
    const int p_asm2a = AllocPseudo();
    const int p_asm2b = AllocPseudo();
    const int multi_off = ((NextU64() & 1U) == 0U) ? 8 : 32760;
    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(parallel[ "
                        "(set (reg:SI %d) (asm_operands/v:SI (\"nop\") (\"=r\") 0 "
                        "[ (mem:SI (plus:SI (reg:SI 69) (const_int %d))) ] "
                        "[ (asm_input:SI (\"m\")) ] (\"fuzz.c\") 2)) "
                        "(set (reg:SI %d) (asm_operands/v:SI (\"nop\") (\"=r\") 1 "
                        "[ (mem:SI (plus:SI (reg:SI 69) (const_int %d))) ] "
                        "[ (asm_input:SI (\"m\")) ] (\"fuzz.c\") 2)) "
                        "] )",
                        p_asm2a, multi_off, p_asm2b, multi_off));

    // 3. Trailing `CLOBBER` stripping on `PARALLEL` (`recog.c:251-279`).
    const int p_clob_dst = AllocPseudo();
    const int p_clob_tmp = AllocPseudo();
    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(parallel[ (set (reg:SI %d) (mem:SI (plus:SI (reg:SI 69) (const_int 8)))) "
                        "(clobber (reg:SI %d)) ] )",
                        p_clob_dst, p_clob_tmp));

    cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
        "(set (reg:SI %d) (plus:SI (reg:SI %d) (reg:SI %d)))", kValReg, p_asm1, p_asm2a));
    cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
        "(set (reg:SI %d) (xor:SI (reg:SI %d) (reg:SI %d)))", kValReg, kValReg, p_clob_dst));
    EmitReturnTail(b0, kValReg);
  }

  // Scenario 10: Multi-block combined stress mixing all 4 virtual regs, `> 8` suffix
  // splits across multiple blocks, `guidance.suppress_choice_blocks`, and CDBJ isolation.
  void BuildMultiBlockCombinedStressAndCdbjIsolation() {
    cfg_->sideband.outgoing_args_size = PickOne<int>({16, 24, 32});
    out_->check_block0_suppression = true;
    const VirtualRegsOffsets off = CurrentOffsets();

    const size_t b0 = AddBlock();
    const size_t b1 = AddBlock();
    const size_t b2 = AddBlock(/*has_label=*/true);
    EmitPrologueInits(b0);

    // Block 0: all 4 vregs, bare `$fp`, `MEM($sp)`, non-`MEM` `$sp`, + 3 splits.
    const int p0_a = AllocPseudo();
    const int p0_b = AllocPseudo();
    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (mem:SI (reg:SI 68)))", p0_a));
    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(set (mem:SI (plus:SI (reg:SI 71) (const_int 4))) (reg:SI %d))", p0_a));
    cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 70))", p0_b));
    cfg_->rpo_blocks[b0].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (mem:SI (plus:SI (reg:SI 69) (const_int %d))))", kValReg,
                        -off.var_offset));
    for (int k = 0; k < 3; ++k) {
      cfg_->rpo_blocks[b0].AddPatternOnly(absl::StrFormat(
          "(set (mem:SI (plus:SI (reg:SI %d) (const_int %d))) (reg:SI 69))", kPtrReg, k * 4));
    }
    EmitCondBranch(b0, b2, b1, AllocLabelNum());

    // Block 1: `MEM($sp)`, non-`MEM` `$sp`, bare `$fp`, + 4 splits.
    const int p1_sp = AllocPseudo();
    cfg_->rpo_blocks[b1].AddPatternOnly(
        absl::StrFormat("(set (mem:SI (plus:SI (reg:SI 71) (const_int 8))) (reg:SI %d))", kValReg));
    cfg_->rpo_blocks[b1].AddPatternOnly(absl::StrFormat("(set (reg:SI %d) (reg:SI 70))", p1_sp));
    cfg_->rpo_blocks[b1].AddPatternOnly(
        absl::StrFormat("(set (reg:SI %d) (mem:SI (plus:SI (reg:SI 69) (const_int %d))))", kAuxReg,
                        -off.var_offset));
    for (int k = 0; k < 4; ++k) {
      cfg_->rpo_blocks[b1].AddPatternOnly(
          absl::StrFormat("(set (mem:SI (plus:SI (reg:SI %d) (const_int %d))) (reg:SI %d))",
                          kPtrReg, (k + 4) * 4, (k % 2 == 0) ? 69 : 70));
    }
    cfg_->rpo_blocks[b1].successors = {b2};

    // Block 2: `MEM($sp)` + 3..5 splits (total 10..12 > 8 suffix splits!).
    const int tail_splits = PickRange(3, 5);
    cfg_->rpo_blocks[b2].AddPatternOnly(
        absl::StrFormat("(set (mem:SI (reg:SI 71)) (reg:SI %d))", kValReg));
    for (int k = 0; k < tail_splits; ++k) {
      cfg_->rpo_blocks[b2].AddPatternOnly(absl::StrFormat(
          "(set (mem:SI (plus:SI (reg:SI %d) (const_int %d))) (reg:SI 69))", kPtrReg, (k + 8) * 4));
    }
    EmitReturnTail(b2, kValReg);
  }

 private:
  std::mt19937_64* rng_;
  GeneratedIvrFuzzCase* out_;
  RtlControlFlowGraph* cfg_;
  int next_reg_ = 76;
  int next_lbl_ = 0;
};

GeneratedIvrFuzzCase GenerateProceduralSeed(int seed) {
  const auto& profiles = GetFuzzCompilerProfiles();
  GeneratedIvrFuzzCase out;
  out.seed = seed;
  out.is_corpus_mutated = false;
  // `gcd(11, 10) == 1`, so every `(profile, scenario)` pair is visited uniformly!
  out.profile_idx = static_cast<size_t>(seed) % profiles.size();
  out.profile_label = std::string(profiles[out.profile_idx].label);
  out.profile = profiles[out.profile_idx].profile;
  out.scenario = static_cast<IvrScenarioKind>(seed % kNumIvrScenarios);
  out.source_label = absl::StrFormat("proc_%s_%s", out.profile_label, ScenarioName(out.scenario));

  std::mt19937_64 rng(kIvrFuzzSalt + static_cast<uint64_t>(seed));
  ProceduralIvrCfgBuilder bld(&rng, &out);
  switch (out.scenario) {
    case IvrScenarioKind::kAllFourVregsArgpZeroAndMultiBlock:
      bld.BuildAllFourVregsArgpZeroAndMultiBlock();
      break;
    case IvrScenarioKind::kSplitS1OverflowNeg32768ZeroAndPic:
      bld.BuildSplitS1OverflowNeg32768ZeroAndPic();
      break;
    case IvrScenarioKind::kSplitS2aAndS2bBareVirtualRegs:
      bld.BuildSplitS2aAndS2bBareVirtualRegs();
      break;
    case IvrScenarioKind::kSplitS3MdebugaModesNestedPreserveForceMem:
      bld.BuildSplitS3MdebugaModesNestedPreserveForceMem();
      break;
    case IvrScenarioKind::kSplitS4SetVirtualDest:
      bld.BuildSplitS4SetVirtualDest();
      break;
    case IvrScenarioKind::kMultiSplitConsumerMovstrsiAndMatchDup:
      bld.BuildMultiSplitConsumerMovstrsiAndMatchDup();
      break;
    case IvrScenarioKind::kCombinedSpMemValueAllocaAndCallFusage:
      bld.BuildCombinedSpMemValueAllocaAndCallFusage();
      break;
    case IvrScenarioKind::kSubregBareFpRegNotesAndVolatileMem:
      bld.BuildSubregBareFpRegNotesAndVolatileMem();
      break;
    case IvrScenarioKind::kAsmOperandsAndTrailingClobberStripping:
      bld.BuildAsmOperandsAndTrailingClobberStripping();
      break;
    case IvrScenarioKind::kMultiBlockCombinedStressAndCdbjIsolation:
      bld.BuildMultiBlockCombinedStressAndCdbjIsolation();
      break;
  }
  bld.Finalize();
  return out;
}

// =============================================================================
// 4. Stratified Real-Corpus Pre-`instantiate_virtual_regs` Mutation (Seeds 600..999)
// =============================================================================

void ApplyCorpusPreIvrMutations(RtlControlFlowGraph* cfg, const CompilationProfile& profile,
                                std::mt19937_64* rng, GeneratedIvrFuzzCase* out) {
  if (cfg->rpo_blocks.empty()) {
    return;
  }
  // 1. Vary `outgoing_args_size` across canonical and 32KB-boundary values.
  static constexpr int kMutSizes[] = {-1, 0, 16, 24, 32, 64, 32752, 32768};
  const int picked = kMutSizes[static_cast<size_t>((*rng)() % std::size(kMutSizes))];
  if (picked >= 0) {
    cfg->sideband.outgoing_args_size = picked;
  }
  const VirtualRegsOffsets off =
      ComputeVirtualRegsOffsets(cfg->sideband, CombineTargetConfig::FromProfile(profile));

  int next_p = NextFreshPseudo(*cfg);
  // Find a safe insertion block/pos (non-jump instruction in block 0, or beginning of block 0).
  RtlBasicBlock& blk0 = cfg->rpo_blocks[0];
  size_t ins_pos = 0;
  while (ins_pos < blk0.instructions.size() &&
         ParseRtlLoopNoteKind(blk0.instructions[ins_pos]).has_value()) {
    ++ins_pos;
  }

  std::vector<RtlInsn> injected;
  const int mut_kind = static_cast<int>((*rng)() % 5);
  if (mut_kind == 0) {
    // Inject all-4-vreg reads/writes + S1 large offset.
    const int p1 = next_p++;
    const int p2 = next_p++;
    injected.push_back(MakeRtlInsn(absl::StrFormat("(set (reg:SI %d) (mem:SI (reg:SI 68)))", p1)));
    injected.push_back(
        MakeRtlInsn(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI 69) (const_int %d)))", p2,
                                    32768 - off.var_offset + 16)));
    injected.push_back(MakeRtlInsn(
        absl::StrFormat("(set (mem:SI (plus:SI (reg:SI 71) (const_int 4))) (reg:SI %d))", p2)));
  } else if (mut_kind == 1) {
    // Inject S2a/S2b bare virtual-reg store + S4 virtual dest.
    const int p1 = next_p++;
    injected.push_back(MakeRtlInsn(absl::StrFormat("(set (reg:SI %d) (reg:SI 4 a0))", p1)));
    injected.push_back(MakeRtlInsn(absl::StrFormat("(set (mem:SI (reg:SI %d)) (reg:SI 69))", p1)));
    injected.push_back(MakeRtlInsn(absl::StrFormat("(set (reg:SI 70) (reg:SI %d))", p1)));
  } else if (mut_kind == 2) {
    // Inject S3 nested PLUS + `MEM /v` + `REG_EQUAL` with `SET` (Class B3).
    const int p1 = next_p++;
    const int p2 = next_p++;
    out->has_reg_note_set = true;
    injected.push_back(MakeRtlInsn(absl::StrFormat("(set (reg:SI %d) (reg:SI 5 a1))", p1)));
    injected.push_back(MakeRtlInsn(absl::StrFormat(
        "(set (reg:SI %d) (mem/v:SI (plus:SI (plus:SI (reg:SI 69) (reg:SI %d)) (const_int 4)))) "
        "(expr_list:REG_EQUAL (set (reg:SI 30 $fp) (reg:SI %d)) (nil))",
        p2, p1, p1)));
  } else if (mut_kind == 3) {
    // Inject `CALL_INSN` with `call_fusage` containing virtual reg `69` and dropped `REG_NOTES`.
    out->has_call_fusage = true;
    const int p1 = next_p++;
    injected.push_back(MakeRtlInsn(absl::StrFormat("(set (reg:SI %d) (reg:SI 70))", p1)));
    injected.push_back(MakeRtlInsn(absl::StrFormat("(set (reg:SI 4 a0) (reg:SI %d))", p1)));
    injected.push_back(
        MakeRtlInsn("(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"mut_callee\"))) "
                    "(const_int 16))) (clobber (reg:SI 31 ra)) ] ) "
                    "(expr_list:REG_DEAD (reg:SI 4 a0) (nil))",
                    {MustParseExpr("(use (reg:SI 4 a0))"), MustParseExpr("(use (reg:SI 69))")},
                    /*has_explicit_fusage=*/true));
  } else {
    // Inject bare `$fp` (via zero-simplification) + multi-split `(plus 69 70)`.
    const int p1 = next_p++;
    const int p2 = next_p++;
    injected.push_back(MakeRtlInsn(absl::StrFormat(
        "(set (reg:SI %d) (mem:SI (plus:SI (reg:SI 69) (const_int %d))))", p1, -off.var_offset)));
    injected.push_back(
        MakeRtlInsn(absl::StrFormat("(set (reg:SI %d) (plus:SI (reg:SI 69) (reg:SI 70)))", p2)));
  }

  InsertInsnsAt(&blk0, ins_pos, injected);
  cfg->sideband.max_regno = std::max(cfg->sideband.max_regno, next_p);
  out->has_pic_flag = HasFlag(profile, "-fpic");
  out->has_no_force_mem_flag = HasFlag(profile, "-fno-force-mem");
  out->has_mdebuga_flag = HasFlag(profile, "-mdebuga");
  out->has_mabicalls_flag = HasFlag(profile, "-mabicalls");
}

CompilationProfile StripMdebugaForRecogCheck(CompilationProfile prof) {
  prof.c_flags.erase(std::remove(prof.c_flags.begin(), prof.c_flags.end(), "-mdebuga"),
                     prof.c_flags.end());
  return prof;
}

GeneratedIvrFuzzCase GenerateCorpusMutatedSeed(int seed, GccContext* ctx, FunctionHooks* hooks) {
  static const auto* const k_indices =
      new std::vector<size_t>(GetStratifiedCorpusCaseIndices(kNumCorpusSeeds));
  const auto& all_cases = GetSharedRoundTripTestCases();
  const auto& profiles = GetFuzzCompilerProfiles();

  const size_t corpus_slot = static_cast<size_t>(seed - kNumProceduralSeeds);
  const RoundTripTestCase& tc = all_cases[(*k_indices)[corpus_slot]];
  const absl::StatusOr<const FunctionCompilationTrace*> cached =
      gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
  EXPECT_TRUE(cached.ok()) << tc.test_name << ": " << cached.status();

  const SubfunctionBoundarySnapshot* ivr_snap = nullptr;
  for (const SubfunctionBoundarySnapshot& snap : (*cached)->subfunction_snapshots) {
    if (snap.subfunction_id == SubfunctionId::kInstantiateVirtualRegs) {
      ivr_snap = &snap;
      break;
    }
  }
  EXPECT_NE(ivr_snap, nullptr) << tc.test_name;

  GeneratedIvrFuzzCase out;
  out.seed = seed;
  out.is_corpus_mutated = true;
  out.profile_idx = static_cast<size_t>(seed) % profiles.size();
  out.profile_label = std::string(profiles[out.profile_idx].label);
  out.profile = profiles[out.profile_idx].profile;
  out.source_label = absl::StrCat("corpus_", tc.test_name);
  out.pre_cfg = ivr_snap->pre_state;
  out.pre_cfg.pass = RtlPassKind::kRtl;

  // Preserve ISA `recog` compatibility when a swept ISA flag rejects an existing
  // corpus instruction (e.g., `-mips2` corpus insn tested under `-mips1`), while
  // always retaining `-O<N>`, `-mabicalls`, `-mdebuga`, `-fno-omit-frame-pointer`.
  if (ctx != nullptr && hooks != nullptr) {
    std::string recog_err;
    const CompilationProfile probe_prof = StripMdebugaForRecogCheck(out.profile);
    if (!ValidateCfgRecogValid(ivr_snap->post_state, probe_prof, ctx, hooks, &recog_err)) {
      CompilationProfile compat;
      compat.optimize_level = out.profile.optimize_level;
      compat.gp_symbol_sizes = ivr_snap->gp_symbol_sizes;
      for (const std::string& f : ivr_snap->c_flags) {
        if (f != "-O0" && f != "-O1" && f != "-O2" && f != "-O3") {
          compat.c_flags.push_back(f);
        }
      }
      compat.c_flags.push_back(absl::StrCat("-O", out.profile.optimize_level));
      for (const std::string& f : out.profile.c_flags) {
        if (f == "-mabicalls" || f == "-mdebuga" || f == "-fno-omit-frame-pointer") {
          AppendFlagIfMissing(&compat, f);
        }
      }
      if (ValidateCfgRecogValid(ivr_snap->post_state, StripMdebugaForRecogCheck(compat), ctx, hooks,
                                &recog_err)) {
        out.profile = std::move(compat);
      } else {
        out.profile = CompilationProfile{
            .optimize_level = ivr_snap->optimize_level,
            .c_flags = ivr_snap->c_flags,
            .gp_symbol_sizes = ivr_snap->gp_symbol_sizes,
        };
      }
    }
  }

  std::mt19937_64 rng(kIvrFuzzSalt + static_cast<uint64_t>(seed));
  ApplyCorpusPreIvrMutations(&out.pre_cfg, out.profile, &rng, &out);
  return out;
}

GeneratedIvrFuzzCase GenerateIvrFuzzInput(int seed, GccContext* ctx = nullptr,
                                          FunctionHooks* hooks = nullptr) {
  if (seed < kNumProceduralSeeds) {
    return GenerateProceduralSeed(seed);
  }
  return GenerateCorpusMutatedSeed(seed, ctx, hooks);
}

// =============================================================================
// 5. Full Per-Seed Differential Oracle & Deterministic Auto-Shrinker
// =============================================================================

struct IvrOracleOutcome {
  bool failed = false;
  std::string oracle_name;
  std::string detail;
  size_t emitted_splits = 0;
  size_t choice_points = 0;
  size_t choice_alts_verified = 0;
  absl::btree_set<uint8_t> seen_choice_kinds;
  bool verified_suppression = false;
  bool verified_cdbj_disjoint = false;
};

IvrOracleOutcome EvaluateIvrOracles(const GeneratedIvrFuzzCase& gen, GccContext* ctx,
                                    FunctionHooks* hooks, RightInverseVerifier* verifier) {
  IvrOracleOutcome out;
  const RtlControlFlowGraph& pre_cfg = gen.pre_cfg;
  const CompilationProfile& profile = gen.profile;

  // 1) Live GCC forward pass vs deterministic `virtual_regs_model::RunInstantiateVirtualRegsPass`.
  const RtlControlFlowGraph live_post =
      RunLiveGccInstantiateVirtualRegs(ctx, hooks, pre_cfg, profile);
  const VirtualRegsPassResult model_res = RunInstantiateVirtualRegsPass(pre_cfg, profile);
  if (!model_res.ok) {
    out.failed = true;
    out.oracle_name = "fwd_model_status";
    out.detail = model_res.error_detail;
    return out;
  }
  const RtlCfgPassComparison fwd_cmp = model_res.post_cfg.CompareAgainst(live_post);
  if (!fwd_cmp.MatchesExactly()) {
    out.failed = true;
    out.oracle_name = "fwd_rtl_parity";
    out.detail = fwd_cmp.mismatch_detail;
    return out;
  }
  if (model_res.post_cfg.sideband.max_regno != live_post.sideband.max_regno) {
    out.failed = true;
    out.oracle_name = "fwd_max_regno";
    out.detail = absl::StrCat("model=", model_res.post_cfg.sideband.max_regno,
                              " gcc=", live_post.sideband.max_regno);
    return out;
  }
  if (model_res.post_cfg.sideband.pointer_regnos != live_post.sideband.pointer_regnos) {
    out.failed = true;
    out.oracle_name = "fwd_pointer_regnos";
    out.detail = "pointer_regnos mismatch";
    return out;
  }
  const VirtualRegsReplayResult fwd_replay =
      VerifyInstantiateVirtualRegsReplay(pre_cfg, live_post, profile);
  if (!fwd_replay.exact_match) {
    out.failed = true;
    out.oracle_name = "fwd_replay_helper";
    out.detail = fwd_replay.first_diff_detail;
    return out;
  }
  for (size_t n : model_res.emitted_insns_per_block) {
    out.emitted_splits += n;
  }

  // 2) `InvertInstantiateVirtualRegsWithChoices` default (`alt == 0`) + provenance +
  //    live `RightInverseVerifier` (BOTH boundary and direct entry points).
  const StageStepOutput step0 = InvertInstantiateVirtualRegsWithChoices(live_post, profile, {});
  if (!step0.ok) {
    out.failed = true;
    out.oracle_name = "ri_with_choices_default";
    out.detail = step0.conflict.reason;
    return out;
  }
  if (std::string prov_err = CheckProvenance(step0, live_post); !prov_err.empty()) {
    out.failed = true;
    out.oracle_name = "ri_provenance";
    out.detail = prov_err;
    return out;
  }

  SubfunctionBoundarySnapshot snap;
  snap.subfunction_id = SubfunctionId::kInstantiateVirtualRegs;
  snap.optimize_level = profile.optimize_level;
  snap.c_flags = profile.c_flags;
  snap.gp_symbol_sizes = profile.gp_symbol_sizes;
  snap.pre_state = pre_cfg;
  snap.post_state = live_post;
  const RightInverseResult boundary_res = verifier->VerifySubfunctionBoundaryRightInverse(snap);
  if (!boundary_res.matches) {
    out.failed = true;
    out.oracle_name = "ri_boundary";
    out.detail = boundary_res.diff_detail;
    return out;
  }

  hooks->ApplyCompilationProfile(profile);
  const RightInverseResult direct_res =
      verifier->VerifyInstantiateVirtualRegsRightInverse(live_post);
  if (!direct_res.matches) {
    out.failed = true;
    out.oracle_name = "ri_direct";
    out.detail = direct_res.diff_detail;
    return out;
  }

  if (std::string err =
          VerifyCandidatePreAgainstPost(ctx, hooks, step0.cfg, live_post, profile, "default_alt0");
      !err.empty()) {
    out.failed = true;
    out.oracle_name = "ri_alt0_live";
    out.detail = err;
    return out;
  }

  // 3) Every emitted `ChoicePoint`: metadata, strictly empty `hard_regs`, CDBJ
  //    disjoint-block isolation, and live `RightInverseVerifier` on ALL alternatives (<= 8).
  out.choice_points = step0.choice_points.size();
  std::vector<const ChoicePoint*> single_block_choices;
  for (const ChoicePoint& cp : step0.choice_points) {
    const uint8_t ns = static_cast<uint8_t>(cp.choice_id >> 56);
    const uint8_t kind = static_cast<uint8_t>(cp.choice_id & 0xFFu);
    out.seen_choice_kinds.insert(kind);
    if (cp.stage != PipelineStage::kStage13Expand || ns != kVirtualRegsChoiceNamespace ||
        cp.num_alternatives < 2 || cp.scope.block_indices.empty()) {
      out.failed = true;
      out.oracle_name = "choice_metadata";
      out.detail = absl::StrCat("Invalid ChoicePoint metadata: ", cp.debug_label);
      return out;
    }
    if (!cp.scope.hard_regs.empty()) {
      out.failed = true;
      out.oracle_name = "choice_nonempty_hard_regs";
      out.detail = absl::StrCat("ChoicePoint ", cp.debug_label, " has non-empty hard_regs");
      return out;
    }
    if (kind == kChoiceKindSplit && cp.num_alternatives > 8) {
      out.failed = true;
      out.oracle_name = "choice_split_cap";
      out.detail = absl::StrCat("Split ChoicePoint exceeded 8 alternatives: ", cp.num_alternatives);
      return out;
    }
    if (cp.scope.block_indices.size() == 1 && cp.scope.pseudo_regs.empty()) {
      single_block_choices.push_back(&cp);
    }

    const size_t alt_limit = std::min<size_t>(cp.num_alternatives, 8);
    for (size_t alt = 0; alt < alt_limit; ++alt) {
      StageAssignments assign;
      assign[cp.choice_id] = alt;
      const StageStepOutput step_alt =
          InvertInstantiateVirtualRegsWithChoices(live_post, profile, assign);
      if (!step_alt.ok) {
        out.failed = true;
        out.oracle_name = "choice_alt_status";
        out.detail = absl::StrCat(cp.debug_label, " alt=", alt, ": ", step_alt.conflict.reason);
        return out;
      }
      if (std::string err =
              VerifyCandidatePreAgainstPost(ctx, hooks, step_alt.cfg, live_post, profile,
                                            absl::StrCat(cp.debug_label, "_alt", alt));
          !err.empty()) {
        out.failed = true;
        out.oracle_name = "choice_alt_live_replay";
        out.detail = err;
        return out;
      }
      ++out.choice_alts_verified;
    }
  }

  // Verify CDBJ disjoint-block isolation: single-block choices on different blocks never overlap.
  for (size_t i = 0; i < single_block_choices.size(); ++i) {
    for (size_t j = i + 1; j < single_block_choices.size(); ++j) {
      const ChoicePoint* a = single_block_choices[i];
      const ChoicePoint* b = single_block_choices[j];
      if (*a->scope.block_indices.begin() != *b->scope.block_indices.begin()) {
        out.verified_cdbj_disjoint = true;
        if (a->scope.OverlapsScope(b->scope)) {
          out.failed = true;
          out.oracle_name = "cdbj_disjoint_overlap";
          out.detail = absl::StrCat(a->debug_label, " overlapped ", b->debug_label);
          return out;
        }
      }
    }
  }

  // 4) Block-0 choice suppression check (Class B2 multi-block split + per-block isolation).
  if (gen.check_block0_suppression) {
    StageGuidance sup_b0;
    sup_b0.suppress_choice_blocks.insert(0);
    const StageStepOutput step_sup =
        InvertInstantiateVirtualRegsWithChoices(live_post, profile, {}, sup_b0);
    if (!step_sup.ok) {
      out.failed = true;
      out.oracle_name = "suppress_b0_status";
      out.detail = step_sup.conflict.reason;
      return out;
    }
    for (const ChoicePoint& cp : step_sup.choice_points) {
      if (cp.scope.block_indices.contains(0)) {
        out.failed = true;
        out.oracle_name = "suppress_b0_leak";
        out.detail = absl::StrCat("Choice ", cp.debug_label, " leaked into suppressed block 0");
        return out;
      }
    }
    if (std::string err = VerifyCandidatePreAgainstPost(ctx, hooks, step_sup.cfg, live_post,
                                                        profile, "suppress_b0");
        !err.empty()) {
      out.failed = true;
      out.oracle_name = "suppress_b0_live_replay";
      out.detail = err;
      return out;
    }
    out.verified_suppression = true;
  }

  return out;
}

bool IsJumpOrReturnPattern(const RtlExpr& pat) {
  if (pat.op == RtlOp::kReturn || pat.op == RtlOp::kAddrVec || pat.op == RtlOp::kAddrDiffVec) {
    return true;
  }
  if (pat.IsSet() && pat.SetDest().op == RtlOp::kPc) {
    return true;
  }
  if (pat.IsParallel()) {
    for (const RtlExpr& ch : pat.children) {
      if (ch.op == RtlOp::kReturn || (ch.IsSet() && ch.SetDest().op == RtlOp::kPc)) {
        return true;
      }
    }
  }
  return false;
}

// Deterministic greedy CFG shrinker for `.00.rtl` pre/post `instantiate_virtual_regs`
// CFGs (preserves `sideband.outgoing_args_size`, `REG_EQUAL`/`REG_EQUIV` notes, and
// `call_fusage` verbatim without synthesizing post-`flow` `REG_DEAD` notes).
RtlControlFlowGraph ShrinkFailingIvrCfg(
    const RtlControlFlowGraph& failing_cfg,
    absl::FunctionRef<bool(const RtlControlFlowGraph&)> still_fails, int max_passes = 6,
    int max_checks = 96) {
  RtlControlFlowGraph best = failing_cfg;
  int checks = 0;

  // 1. Try collapsing a multi-block CFG to single block 0 (stripping trailing jump).
  if (best.rpo_blocks.size() > 1 && checks < max_checks) {
    RtlControlFlowGraph single = best;
    single.rpo_blocks.resize(1);
    single.rpo_blocks[0].successors.clear();
    single.rpo_blocks[0].predecessors.clear();
    single.rpo_blocks[0].addr_vec_targets.clear();
    if (!single.rpo_blocks[0].instructions.empty() &&
        !ParseRtlLoopNoteKind(single.rpo_blocks[0].instructions.back()).has_value()) {
      auto parsed = ParsePatternAndNotes(single.rpo_blocks[0].instructions.back());
      if (parsed.ok() && IsJumpOrReturnPattern(parsed->pattern)) {
        single.rpo_blocks[0].instructions.pop_back();
        if (!single.rpo_blocks[0].rtl_insns.empty()) {
          single.rpo_blocks[0].rtl_insns.pop_back();
        }
      }
    }
    ++checks;
    if (!single.rpo_blocks[0].instructions.empty() && still_fails(single)) {
      best = std::move(single);
    }
  }

  // 2. Greedily delete coarse (4-insn) then single (1-insn) chunks from each block.
  for (size_t chunk : {size_t{4}, size_t{1}}) {
    for (int pass = 0; pass < max_passes && best.TotalInsnCount() > 2 && checks < max_checks;
         ++pass) {
      bool shrunk = false;
      for (size_t b = 0; b < best.rpo_blocks.size() && checks < max_checks; ++b) {
        size_t rev = best.rpo_blocks[b].instructions.size();
        while (rev > 0 && checks < max_checks) {
          const size_t del_count = std::min(chunk, rev);
          const size_t start = rev - del_count;
          rev = start;
          if (best.rpo_blocks[b].instructions.size() <= del_count) {
            continue;
          }
          bool touches_protected = false;
          for (size_t k = start; k < start + del_count; ++k) {
            if (ParseRtlLoopNoteKind(best.rpo_blocks[b].instructions[k]).has_value()) {
              touches_protected = true;
              break;
            }
            if (best.rpo_blocks.size() > 1) {
              auto parsed = ParsePatternAndNotes(best.rpo_blocks[b].instructions[k]);
              if (parsed.ok() && IsJumpOrReturnPattern(parsed->pattern)) {
                touches_protected = true;
                break;
              }
            }
          }
          if (touches_protected) {
            continue;
          }
          RtlControlFlowGraph cand = best;
          cand.rpo_blocks[b].instructions.erase(
              cand.rpo_blocks[b].instructions.begin() + static_cast<std::ptrdiff_t>(start),
              cand.rpo_blocks[b].instructions.begin() +
                  static_cast<std::ptrdiff_t>(start + del_count));
          if (start + del_count <= cand.rpo_blocks[b].rtl_insns.size()) {
            cand.rpo_blocks[b].rtl_insns.erase(
                cand.rpo_blocks[b].rtl_insns.begin() + static_cast<std::ptrdiff_t>(start),
                cand.rpo_blocks[b].rtl_insns.begin() +
                    static_cast<std::ptrdiff_t>(start + del_count));
          }
          ++checks;
          if (still_fails(cand)) {
            best = std::move(cand);
            shrunk = true;
          }
        }
      }
      if (!shrunk) {
        break;
      }
    }
  }
  return best;
}

// =============================================================================
// 6. 1,000-Seed Fixed-Seed Differential Fuzz Test Suite (32 Shards, 0 Skipped)
// =============================================================================

class InvertInstantiateVirtualRegsFuzzTest : public ::testing::TestWithParam<int> {
 protected:
  static void SetUpTestSuite() {
    ctx = new GccContext();
    hooks = new FunctionHooks(ctx);
    provider = new FuzzVirtualRegsProvider();
    verifier = new RightInverseVerifier(ctx, hooks, provider);
  }

  static void TearDownTestSuite() {
    delete verifier;
    delete provider;
    delete hooks;
    delete ctx;
    verifier = nullptr;
    provider = nullptr;
    hooks = nullptr;
    ctx = nullptr;
  }

  static GccContext* ctx;
  static FunctionHooks* hooks;
  static FuzzVirtualRegsProvider* provider;
  static RightInverseVerifier* verifier;
};

GccContext* InvertInstantiateVirtualRegsFuzzTest::ctx = nullptr;
FunctionHooks* InvertInstantiateVirtualRegsFuzzTest::hooks = nullptr;
FuzzVirtualRegsProvider* InvertInstantiateVirtualRegsFuzzTest::provider = nullptr;
RightInverseVerifier* InvertInstantiateVirtualRegsFuzzTest::verifier = nullptr;

TEST_P(InvertInstantiateVirtualRegsFuzzTest,
       InstantiateVirtualRegsForwardParityLiveRightInverseAndChoices) {
  const int seed = GetParam();
  const GeneratedIvrFuzzCase gen = GenerateIvrFuzzInput(seed, ctx, hooks);
  ASSERT_FALSE(gen.pre_cfg.rpo_blocks.empty()) << "seed=" << seed;
  ASSERT_GT(gen.pre_cfg.TotalInsnCount(), 0u) << "seed=" << seed;

  const IvrOracleOutcome outcome = EvaluateIvrOracles(gen, ctx, hooks, verifier);
  if (outcome.failed) {
    const RtlControlFlowGraph shrunk =
        ShrinkFailingIvrCfg(gen.pre_cfg, [&](const RtlControlFlowGraph& cand) {
          GeneratedIvrFuzzCase sub = gen;
          sub.pre_cfg = cand;
          const IvrOracleOutcome sub_res = EvaluateIvrOracles(sub, ctx, hooks, verifier);
          return sub_res.failed && sub_res.oracle_name == outcome.oracle_name;
        });
    FAIL() << "seed=" << seed << " (" << gen.source_label << ", profile=" << gen.profile_label
           << ") failed oracle [" << outcome.oracle_name << "]: " << outcome.detail
           << "\n--- Shrunk pre-instantiate_virtual_regs CFG (" << shrunk.rpo_blocks.size()
           << " blocks, " << shrunk.TotalInsnCount()
           << " insns, outgoing_args_size=" << shrunk.sideband.outgoing_args_size << ") ---\n"
           << shrunk.FormatSummary();
  }

  RecordProperty("is_corpus", gen.is_corpus_mutated ? 1 : 0);
  RecordProperty("profile", gen.profile_label);
  RecordProperty("outgoing_args_size", gen.pre_cfg.sideband.outgoing_args_size);
  RecordProperty("emitted_splits", static_cast<int>(outcome.emitted_splits));
  RecordProperty("choice_points", static_cast<int>(outcome.choice_points));
  RecordProperty("choice_alts_verified", static_cast<int>(outcome.choice_alts_verified));
  RecordProperty("verified_suppression", outcome.verified_suppression ? 1 : 0);
  RecordProperty("verified_cdbj_disjoint", outcome.verified_cdbj_disjoint ? 1 : 0);
}

INSTANTIATE_TEST_SUITE_P(InvertInstantiateVirtualRegsFuzz1000Seeds,
                         InvertInstantiateVirtualRegsFuzzTest, ::testing::Range(0, kNumFuzzSeeds),
                         [](const ::testing::TestParamInfo<int>& info) {
                           return absl::StrFormat("Seed%04d", info.param);
                         });

// =============================================================================
// 7. Dedicated Meta-Tests: Coverage/Out-of-Image Rejection & Shrinker Non-Triviality
// =============================================================================

TEST(InvertInstantiateVirtualRegsFuzzMetaTest,
     SeedDeterminismZeroSkipCoverageAndOutOfImageRejection) {
  const auto& profiles = GetFuzzCompilerProfiles();
  absl::btree_map<size_t, int> profile_counts;
  absl::btree_map<int, int> scenario_counts;
  int proc_count = 0;
  int corpus_count = 0;

  for (int seed = 0; seed < kNumFuzzSeeds; ++seed) {
    const GeneratedIvrFuzzCase gen = GenerateIvrFuzzInput(seed);
    ASSERT_FALSE(gen.pre_cfg.rpo_blocks.empty()) << "seed=" << seed;
    ASSERT_GT(gen.pre_cfg.TotalInsnCount(), 0u) << "seed=" << seed;
    ++profile_counts[gen.profile_idx];
    if (gen.is_corpus_mutated) {
      ++corpus_count;
    } else {
      ++proc_count;
      ++scenario_counts[static_cast<int>(gen.scenario)];
    }
    if (seed % 50 == 0) {
      const GeneratedIvrFuzzCase again = GenerateIvrFuzzInput(seed);
      EXPECT_TRUE(gen.pre_cfg.CompareAgainst(again.pre_cfg).MatchesExactly())
          << "Non-deterministic generation on seed=" << seed;
      EXPECT_EQ(gen.profile.c_flags, again.profile.c_flags) << "seed=" << seed;
      EXPECT_EQ(gen.pre_cfg.sideband.outgoing_args_size, again.pre_cfg.sideband.outgoing_args_size)
          << "seed=" << seed;
    }
  }

  EXPECT_EQ(proc_count, kNumProceduralSeeds);
  EXPECT_EQ(corpus_count, kNumCorpusSeeds);
  for (size_t p = 0; p < profiles.size(); ++p) {
    EXPECT_GE(profile_counts[p], 90) << "Profile " << profiles[p].label << " under-covered";
  }
  for (int sc = 0; sc < kNumIvrScenarios; ++sc) {
    EXPECT_EQ(scenario_counts[sc], 60) << "Scenario " << sc << " expected 60 seeds";
  }

  // Live stratified coverage verification across all 11 profiles x 10 scenarios (110 seeds)
  // plus 22 corpus seeds.
  GccContext ctx;
  FunctionHooks hooks(&ctx);
  FuzzVirtualRegsProvider provider;
  RightInverseVerifier verifier(&ctx, &hooks, &provider);

  size_t total_splits = 0;
  size_t total_cps = 0;
  size_t total_alts = 0;
  int total_pic = 0;
  int total_no_force_mem = 0;
  int total_mdebuga = 0;
  int total_mabicalls = 0;
  int total_asm = 0;
  int total_fusage = 0;
  int total_note_set = 0;
  int total_suppressed = 0;
  int total_cdbj = 0;
  absl::btree_set<uint8_t> seen_kinds;

  std::vector<int> sample_seeds;
  for (int s = 0; s < 110; ++s) {
    sample_seeds.push_back(s);  // Visits all 11 profiles x 10 scenarios!
  }
  for (int s = 0; s < 22; ++s) {
    sample_seeds.push_back(kNumProceduralSeeds + s * 17);
  }
  for (int seed : sample_seeds) {
    const GeneratedIvrFuzzCase gen = GenerateIvrFuzzInput(seed, &ctx, &hooks);
    const IvrOracleOutcome res = EvaluateIvrOracles(gen, &ctx, &hooks, &verifier);
    ASSERT_FALSE(res.failed) << "seed=" << seed << " [" << res.oracle_name << "]: " << res.detail;
    total_splits += res.emitted_splits;
    total_cps += res.choice_points;
    total_alts += res.choice_alts_verified;
    seen_kinds.insert(res.seen_choice_kinds.begin(), res.seen_choice_kinds.end());
    if (gen.has_pic_flag) ++total_pic;
    if (gen.has_no_force_mem_flag) ++total_no_force_mem;
    if (gen.has_mdebuga_flag) ++total_mdebuga;
    if (gen.has_mabicalls_flag) ++total_mabicalls;
    if (gen.has_asm_operands) ++total_asm;
    if (gen.has_call_fusage) ++total_fusage;
    if (gen.has_reg_note_set) ++total_note_set;
    if (res.verified_suppression) ++total_suppressed;
    if (res.verified_cdbj_disjoint) ++total_cdbj;
  }

  EXPECT_GT(total_splits, 0u);
  EXPECT_GT(total_cps, 0u);
  EXPECT_GT(total_alts, 0u);
  EXPECT_EQ(seen_kinds, (absl::btree_set<uint8_t>{kChoiceKindSpMem, kChoiceKindSpVal,
                                                  kChoiceKindSplit, kChoiceKindFp}));
  EXPECT_GT(total_pic, 0);
  EXPECT_GT(total_no_force_mem, 0);
  EXPECT_GT(total_mdebuga, 0);
  EXPECT_GT(total_mabicalls, 0);
  EXPECT_GT(total_asm, 0);
  EXPECT_GT(total_fusage, 0);
  EXPECT_GT(total_note_set, 0);
  EXPECT_GT(total_suppressed, 0);
  EXPECT_GT(total_cdbj, 0);

  // Out-of-image rejection matrix (minimal 1-block & global `ConflictWitness` verification).
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // 1. Residual virtual reg `69` in block 1 `PATTERN` -> 1-block blame `{1}`, `{69}`.
  {
    RtlControlFlowGraph bad;
    bad.pass = RtlPassKind::kRtl;
    bad.rpo_blocks.resize(2);
    bad.rpo_blocks[0].id = 0;
    bad.rpo_blocks[0].successors = {1};
    bad.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (const_int 1))");
    bad.rpo_blocks[1].id = 1;
    bad.rpo_blocks[1].AddPatternOnly("(set (reg:SI 73) (mem:SI (reg:SI 69)))");
    const StageStepOutput step = InvertInstantiateVirtualRegsWithChoices(bad, o2, {});
    EXPECT_FALSE(step.ok);
    EXPECT_EQ(step.conflict.failing_stage, PipelineStage::kStage13Expand);
    EXPECT_FALSE(step.conflict.is_global_conflict);
    EXPECT_EQ(step.conflict.blamed_blocks, (absl::btree_set<size_t>{1}));
    EXPECT_EQ(step.conflict.blamed_pseudos, (absl::btree_set<int>{69}));
  }

  // 2. Residual virtual reg `71` inside block 0 `REG_NOTES` -> 1-block blame `{0}`, `{71}`.
  {
    RtlControlFlowGraph bad;
    bad.pass = RtlPassKind::kRtl;
    bad.rpo_blocks.resize(1);
    bad.rpo_blocks[0].id = 0;
    bad.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 72) (const_int 0)) (expr_list:REG_EQUAL (reg:SI 71) (nil))");
    const StageStepOutput step = InvertInstantiateVirtualRegsWithChoices(bad, o2, {});
    EXPECT_FALSE(step.ok);
    EXPECT_FALSE(step.conflict.is_global_conflict);
    EXPECT_EQ(step.conflict.blamed_blocks, (absl::btree_set<size_t>{0}));
    EXPECT_EQ(step.conflict.blamed_pseudos, (absl::btree_set<int>{71}));
  }

  // 3. `CALL_INSN` carrying `REG_NOTES` -> out-of-image 1-block blame `{0}`.
  {
    RtlControlFlowGraph bad;
    bad.pass = RtlPassKind::kRtl;
    bad.rpo_blocks.resize(1);
    bad.rpo_blocks[0].id = 0;
    bad.rpo_blocks[0].AddPatternOnly(
        "(parallel[ (set (reg:SI 2 v0) (call (mem:SI (symbol_ref:SI (\"c\"))) (const_int 16))) "
        "(clobber (reg:SI 31 ra)) ] ) (expr_list:REG_DEAD (reg:SI 4 a0) (nil))");
    const StageStepOutput step = InvertInstantiateVirtualRegsWithChoices(bad, o2, {});
    EXPECT_FALSE(step.ok);
    EXPECT_FALSE(step.conflict.is_global_conflict);
    EXPECT_EQ(step.conflict.blamed_blocks, (absl::btree_set<size_t>{0}));
  }

  // 4. Negative `outgoing_args_size` -> global conflict.
  {
    RtlControlFlowGraph bad;
    bad.pass = RtlPassKind::kRtl;
    bad.sideband.outgoing_args_size = -16;
    bad.rpo_blocks.resize(1);
    bad.rpo_blocks[0].id = 0;
    bad.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (const_int 1))");
    const StageStepOutput step = InvertInstantiateVirtualRegsWithChoices(bad, o2, {});
    EXPECT_FALSE(step.ok);
    EXPECT_TRUE(step.conflict.is_global_conflict);
  }
}

TEST(InvertInstantiateVirtualRegsFuzzMetaTest, ShrinkerNonTrivialityReducesMultiBlockFailingCfg) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};

  // 1) Multi-block pre-`instantiate_virtual_regs` CFG shrunk to 1 block and <= 3 insns
  //    on a synthetic failing predicate while preserving `outgoing_args_size`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kRtl;
    cfg.sideband.outgoing_args_size = 32;
    cfg.sideband.max_regno = 92;
    cfg.rpo_blocks.resize(3);

    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].successors = {1};
    for (int i = 0; i < 8; ++i) {
      const int off = (i == 4) ? 27182 : (i * 4);
      cfg.rpo_blocks[0].AddPatternOnly(absl::StrFormat(
          "(set (reg:SI %d) (mem:SI (plus:SI (reg:SI 69) (const_int %d))))", 72 + i, off));
    }
    cfg.rpo_blocks[0].AddPatternOnly("(set (pc) (label_ref L0))");

    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    cfg.rpo_blocks[1].successors = {2};
    for (int i = 0; i < 5; ++i) {
      cfg.rpo_blocks[1].AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (const_int %d))", 80 + i, i + 100));
    }

    cfg.rpo_blocks[2].id = 2;
    for (int i = 0; i < 4; ++i) {
      cfg.rpo_blocks[2].AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (const_int %d))", 85 + i, i + 200));
    }

    const RtlControlFlowGraph shrunk =
        ShrinkFailingIvrCfg(cfg, [](const RtlControlFlowGraph& cand) {
          for (const RtlBasicBlock& blk : cand.rpo_blocks) {
            for (const std::string& pat : blk.instructions) {
              auto pn = ParsePatternAndNotes(pat);
              if (pn.ok()) {
                bool found = false;
                pn->pattern.Visit([&](const RtlExpr& e) {
                  if (e.IsConstInt() && e.IntVal() == 27182) {
                    found = true;
                  }
                });
                if (found) {
                  return true;
                }
              }
            }
          }
          return false;
        });
    EXPECT_LT(shrunk.rpo_blocks.size(), cfg.rpo_blocks.size());
    EXPECT_EQ(shrunk.rpo_blocks.size(), 1u);
    EXPECT_LE(shrunk.TotalInsnCount(), 3u);
    EXPECT_EQ(shrunk.sideband.outgoing_args_size, 32);
  }

  // 2) Genuine out-of-image multi-block post-pass CFG (residual virtual reg `69` in block 1)
  //    shrunk strictly while preserving `!InvertInstantiateVirtualRegsWithChoices(cand, o2,
  //    {}).ok`.
  {
    RtlControlFlowGraph bad;
    bad.pass = RtlPassKind::kRtl;
    bad.sideband.outgoing_args_size = 16;
    bad.sideband.max_regno = 90;
    bad.rpo_blocks.resize(2);

    bad.rpo_blocks[0].id = 0;
    bad.rpo_blocks[0].successors = {1};
    for (int i = 0; i < 6; ++i) {
      bad.rpo_blocks[0].AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (const_int %d))", 72 + i, i + 10));
    }

    bad.rpo_blocks[1].id = 1;
    bad.rpo_blocks[1].has_label = true;
    for (int i = 0; i < 4; ++i) {
      bad.rpo_blocks[1].AddPatternOnly(
          absl::StrFormat("(set (reg:SI %d) (const_int %d))", 80 + i, i + 50));
    }
    bad.rpo_blocks[1].AddPatternOnly("(set (reg:SI 85) (mem:SI (reg:SI 69)))");
    bad.rpo_blocks[1].AddPatternOnly("(set (reg:SI 86) (const_int 99))");

    ASSERT_FALSE(InvertInstantiateVirtualRegsWithChoices(bad, o2, {}).ok);
    const RtlControlFlowGraph shrunk =
        ShrinkFailingIvrCfg(bad, [&](const RtlControlFlowGraph& cand) {
          return !InvertInstantiateVirtualRegsWithChoices(cand, o2, {}).ok;
        });
    EXPECT_LT(shrunk.TotalInsnCount(), bad.TotalInsnCount());
    EXPECT_LE(shrunk.TotalInsnCount(), 3u);
    EXPECT_FALSE(InvertInstantiateVirtualRegsWithChoices(shrunk, o2, {}).ok);
  }
}

}  // namespace
}  // namespace rom_nom_nom::lifter
