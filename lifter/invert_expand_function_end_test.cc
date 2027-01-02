#include "lifter/invert_expand_function_end.h"

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/btree_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "core/c_ast.h"
#include "core/round_trip_test_cases.h"
#include "core/rtl_cfg.h"
#include "core/rtl_expr.h"
#include "gcc_harness/function_hooks.h"
#include "gcc_harness/gcc_context.h"
#include "gcc_harness/right_inverse_verifier.h"
#include "gcc_harness/shared_corpus_trace_loader.h"
#include "gcc_harness/subfunction_inverse_provider.h"
#include "gtest/gtest.h"
#include "lifter/expand_function_end_model.h"
#include "lifter/pipeline_search.h"

namespace rom_nom_nom::lifter {
namespace {

using ::rom_nom_nom::gcc_harness::ExpandFunctionEndInput;
using ::rom_nom_nom::gcc_harness::FunctionCompilationTrace;
using ::rom_nom_nom::gcc_harness::FunctionHooks;
using ::rom_nom_nom::gcc_harness::GccContext;
using ::rom_nom_nom::gcc_harness::RightInverseResult;
using ::rom_nom_nom::gcc_harness::RightInverseVerifier;
using ::rom_nom_nom::gcc_harness::SubfunctionBoundarySnapshot;
using ::rom_nom_nom::gcc_harness::SubfunctionId;
using ::rom_nom_nom::gcc_harness::SubfunctionInverseProvider;

constexpr uint8_t kExpandFunctionEndChoiceNamespace = 0xD2;
constexpr uint8_t kChoiceKindRetainEndLabel = 1;
constexpr uint8_t kChoiceKindObeyUseCount = 2;

uint8_t ChoiceNamespace(uint64_t choice_id) {
  return static_cast<uint8_t>(choice_id >> 56);
}

uint8_t ChoiceKindByte(uint64_t choice_id) {
  return static_cast<uint8_t>(choice_id & 0xFFu);
}

RtlExpr MustParse(std::string_view sexpr) {
  absl::StatusOr<RtlExpr> parsed = RtlExpr::Parse(sexpr);
  EXPECT_TRUE(parsed.ok()) << "Failed to parse: " << sexpr << " (" << parsed.status() << ")";
  return parsed.value_or(RtlExpr::MakeNil());
}

CType MakeRecord(std::string tag, std::vector<CRecordField> fields, bool is_union = false,
                 bool is_packed = false) {
  auto rec = std::make_shared<CRecordType>();
  rec->tag = std::move(tag);
  rec->is_union = is_union;
  rec->is_packed = is_packed;
  rec->fields = std::move(fields);
  return CType::Record(std::move(rec));
}

FunctionDeclaration MakeFn(CType ret_type, std::vector<CParameter> params = {},
                           std::string name = "harness_func") {
  return FunctionDeclaration(std::move(ret_type), std::move(name), std::move(params),
                             std::make_unique<CompoundStatement>());
}

RtlControlFlowGraph MakeSingleBlockBodyCfg(absl::Span<const std::string_view> patterns,
                                           bool has_label = false,
                                           bool has_trailing_barrier = false,
                                           int max_regno = kMipsFirstUserPseudoRegister,
                                           std::vector<int> pointer_regnos = {}) {
  RtlControlFlowGraph cfg;
  cfg.pass = RtlPassKind::kRtl;
  cfg.sideband.max_regno = max_regno;
  cfg.sideband.pointer_regnos = std::move(pointer_regnos);
  RtlBasicBlock blk;
  blk.id = 0;
  blk.has_label = has_label;
  blk.has_trailing_barrier = has_trailing_barrier;
  for (std::string_view p : patterns) {
    blk.AddPatternOnly(std::string(p));
  }
  cfg.rpo_blocks.push_back(std::move(blk));
  return cfg;
}

class ProductionExpandFunctionEndInverseProvider final : public SubfunctionInverseProvider {
 public:
  absl::StatusOr<ExpandFunctionEndInput> InvertExpandFunctionEnd(
      const RtlControlFlowGraph& x) const override {
    return InvertExpandFunctionEnd(x, CompilationProfile{});
  }

  absl::StatusOr<ExpandFunctionEndInput> InvertExpandFunctionEnd(
      const RtlControlFlowGraph& x, const CompilationProfile& profile) const override {
    absl::StatusOr<ExpandFunctionEndPreImage> lifted = lifter::InvertExpandFunctionEnd(x, profile);
    if (!lifted.ok()) {
      return lifted.status();
    }
    ExpandFunctionEndInput out;
    out.body_cfg = std::move(lifted->body_cfg);
    out.func_decl = std::move(lifted->func_decl);
    out.save_expr_regnos = std::move(lifted->save_expr_regnos);
    out.save_expr_birth_insn_index = lifted->save_expr_birth_insn_index;
    return out;
  }
};

class FixedPreimageExpandFunctionEndInverseProvider final : public SubfunctionInverseProvider {
 public:
  FixedPreimageExpandFunctionEndInverseProvider(RtlControlFlowGraph body_cfg,
                                                FunctionDeclaration func_decl,
                                                std::vector<int> save_expr_regnos = {},
                                                size_t save_expr_birth_insn_index = 0)
      : body_cfg_(std::move(body_cfg)),
        func_decl_(std::move(func_decl)),
        save_expr_regnos_(std::move(save_expr_regnos)),
        save_expr_birth_insn_index_(save_expr_birth_insn_index) {}

  absl::StatusOr<ExpandFunctionEndInput> InvertExpandFunctionEnd(
      const RtlControlFlowGraph& /*x*/) const override {
    ExpandFunctionEndInput out;
    out.body_cfg = body_cfg_;
    out.func_decl = func_decl_.Clone();
    out.save_expr_regnos = save_expr_regnos_;
    out.save_expr_birth_insn_index = save_expr_birth_insn_index_;
    return out;
  }

  absl::StatusOr<ExpandFunctionEndInput> InvertExpandFunctionEnd(
      const RtlControlFlowGraph& x, const CompilationProfile& /*profile*/) const override {
    return InvertExpandFunctionEnd(x);
  }

 private:
  RtlControlFlowGraph body_cfg_;
  FunctionDeclaration func_decl_;
  std::vector<int> save_expr_regnos_;
  size_t save_expr_birth_insn_index_ = 0;
};

bool BlocksStructurallyEqual(const RtlBasicBlock& a, const RtlBasicBlock& b) {
  return a.instructions == b.instructions && a.successors == b.successors &&
         a.has_label == b.has_label && a.has_trailing_barrier == b.has_trailing_barrier &&
         a.addr_vec_targets == b.addr_vec_targets;
}

void ExpectPairwiseChoiceScopeCoverage(absl::Span<const RtlControlFlowGraph> alt_cfgs,
                                       absl::Span<const ChoiceScope> alt_scopes,
                                       std::string_view label) {
  ASSERT_EQ(alt_cfgs.size(), alt_scopes.size()) << label;
  for (size_t a = 0; a < alt_cfgs.size(); ++a) {
    for (size_t b = a + 1; b < alt_cfgs.size(); ++b) {
      const size_t na = alt_cfgs[a].rpo_blocks.size();
      const size_t nb = alt_cfgs[b].rpo_blocks.size();
      const size_t common = std::min(na, nb);
      for (size_t i = 0; i < common; ++i) {
        if (!BlocksStructurallyEqual(alt_cfgs[a].rpo_blocks[i], alt_cfgs[b].rpo_blocks[i])) {
          EXPECT_TRUE(alt_scopes[a].block_indices.contains(i))
              << label << " alt=" << a << " vs alt=" << b << " missing mutated block " << i
              << " on alt=" << a;
          EXPECT_TRUE(alt_scopes[b].block_indices.contains(i))
              << label << " alt=" << a << " vs alt=" << b << " missing mutated block " << i
              << " on alt=" << b;
        }
      }
      for (size_t i = common; i < na; ++i) {
        EXPECT_TRUE(alt_scopes[a].block_indices.contains(i))
            << label << " alt=" << a << " missing extra block " << i;
      }
      for (size_t i = common; i < nb; ++i) {
        EXPECT_TRUE(alt_scopes[b].block_indices.contains(i))
            << label << " alt=" << b << " missing extra block " << i;
      }
    }
  }
}

class InvertExpandFunctionEndTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    ctx = new GccContext();
    hooks = new FunctionHooks(ctx);
    provider = new ProductionExpandFunctionEndInverseProvider();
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

  static RtlControlFlowGraph RunLiveForward(const RtlControlFlowGraph& body_cfg,
                                            const FunctionDeclaration& func_decl,
                                            const CompilationProfile& profile,
                                            absl::Span<const int> save_expr_regnos = {},
                                            size_t save_expr_birth_insn_index = 0) {
    hooks->ApplyCompilationProfile(profile);
    return hooks->RunExpandFunctionEnd(*ctx, body_cfg, func_decl, save_expr_regnos,
                                       save_expr_birth_insn_index);
  }

  static void VerifyPreimageLive(const ExpandFunctionEndPreImage& preimage,
                                 const RtlControlFlowGraph& expected_post_cfg,
                                 const CompilationProfile& profile, std::string_view label) {
    hooks->ApplyCompilationProfile(profile);
    FixedPreimageExpandFunctionEndInverseProvider fixed(
        preimage.body_cfg, preimage.func_decl.Clone(), preimage.save_expr_regnos,
        preimage.save_expr_birth_insn_index);
    RightInverseVerifier fixed_verifier(ctx, hooks, &fixed);
    const RightInverseResult res =
        fixed_verifier.VerifyExpandFunctionEndRightInverse(expected_post_cfg);
    EXPECT_TRUE(res.matches) << label << ": " << res.diff_detail;
  }

  static void VerifyProductionAndAllChoicesLive(const RtlControlFlowGraph& post_cfg,
                                                const CompilationProfile& profile,
                                                std::string_view label) {
    hooks->ApplyCompilationProfile(profile);
    const RightInverseResult prod_res = verifier->VerifyExpandFunctionEndRightInverse(post_cfg);
    EXPECT_TRUE(prod_res.matches) << label << " [prod]: " << prod_res.diff_detail;

    ExpandFunctionEndPreImage base_pre;
    const StageStepOutput base = InvertExpandFunctionEndWithChoices(
        post_cfg, profile, /*assignments=*/{}, /*guidance=*/{}, &base_pre);
    ASSERT_TRUE(base.ok) << label << ": " << base.conflict.reason;
    EXPECT_EQ(base.output_block_to_input_blocks.size(), base.cfg.rpo_blocks.size()) << label;
    EXPECT_EQ(base.output_insn_to_input_insn.size(), base.cfg.rpo_blocks.size()) << label;
    for (size_t b = 0; b < base.cfg.rpo_blocks.size(); ++b) {
      EXPECT_EQ(base.output_insn_to_input_insn[b].size(),
                base.cfg.rpo_blocks[b].instructions.size())
          << label << " block " << b;
    }
    VerifyPreimageLive(base_pre, post_cfg, profile, absl::StrCat(label, " [default]"));

    for (const ChoicePoint& cp : base.choice_points) {
      EXPECT_EQ(cp.stage, PipelineStage::kStage13Expand) << label << " " << cp.debug_label;
      EXPECT_EQ(ChoiceNamespace(cp.choice_id), kExpandFunctionEndChoiceNamespace)
          << label << " " << cp.debug_label;
      EXPECT_TRUE(cp.scope.hard_regs.empty())
          << label << " " << cp.debug_label << " must keep hard_regs empty for CDBJ";
      EXPECT_GE(cp.num_alternatives, 2u) << label << " " << cp.debug_label;
      std::vector<RtlControlFlowGraph> alt_cfgs;
      std::vector<ChoiceScope> alt_scopes;
      alt_cfgs.reserve(cp.num_alternatives);
      alt_scopes.reserve(cp.num_alternatives);
      for (size_t alt = 0; alt < cp.num_alternatives; ++alt) {
        StageAssignments assign;
        assign[cp.choice_id] = alt;
        ExpandFunctionEndPreImage alt_pre;
        const StageStepOutput step = InvertExpandFunctionEndWithChoices(post_cfg, profile, assign,
                                                                        /*guidance=*/{}, &alt_pre);
        ASSERT_TRUE(step.ok) << label << " " << cp.debug_label << " alt=" << alt << ": "
                             << step.conflict.reason;
        bool saw_same_choice_id = false;
        ChoiceScope alt_scope;
        for (const ChoicePoint& alt_cp : step.choice_points) {
          if (alt_cp.choice_id == cp.choice_id) {
            saw_same_choice_id = true;
            EXPECT_EQ(alt_cp.num_alternatives, cp.num_alternatives)
                << label << " " << cp.debug_label << " alt=" << alt;
            EXPECT_TRUE(alt_cp.scope.hard_regs.empty());
            alt_scope = alt_cp.scope;
          }
        }
        EXPECT_TRUE(saw_same_choice_id)
            << label << " choice_id must stay invariant across alt=" << alt;
        alt_cfgs.push_back(step.cfg);
        alt_scopes.push_back(std::move(alt_scope));
        VerifyPreimageLive(alt_pre, post_cfg, profile,
                           absl::StrCat(label, " ", cp.debug_label, " alt=", alt));
      }
      ExpectPairwiseChoiceScopeCoverage(alt_cfgs, alt_scopes,
                                        absl::StrCat(label, " ", cp.debug_label));
    }
  }

  static GccContext* ctx;
  static FunctionHooks* hooks;
  static ProductionExpandFunctionEndInverseProvider* provider;
  static RightInverseVerifier* verifier;
};

GccContext* InvertExpandFunctionEndTest::ctx = nullptr;
FunctionHooks* InvertExpandFunctionEndTest::hooks = nullptr;
ProductionExpandFunctionEndInverseProvider* InvertExpandFunctionEndTest::provider = nullptr;
RightInverseVerifier* InvertExpandFunctionEndTest::verifier = nullptr;

// =============================================================================
// 1. Scalar Return Types & Float ABI Variants + Canonical ReturnType Recovery
// =============================================================================

TEST_F(InvertExpandFunctionEndTest, ScalarReturnTypesAndFloatAbisRecoverCanonicalReturnType) {
  const CompilationProfile o2_m1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile o2_soft{.optimize_level = 2,
                                   .c_flags = {"-O2", "-mips1", "-msoft-float"}};
  const CompilationProfile o2_single{.optimize_level = 2,
                                     .c_flags = {"-O2", "-mips3", "-msingle-float"}};
  const CompilationProfile o2_l64{.optimize_level = 2, .c_flags = {"-O2", "-mips3", "-mlong64"}};

  struct ScalarCase {
    const char* name;
    CompilationProfile profile;
    CType decl_ret;
    std::vector<std::string_view> insns;
    std::string expected_recovered_type;
  };
  CType ptr_s32 = CType::S32();
  ptr_s32.pointer_depth = 1;
  const std::vector<ScalarCase> cases = {
      {"void", o2_m1, CType::Void(), {"(set (reg:SI 72) (const_int 1))"}, "void"},
      {"s8_promoted_si",
       o2_m1,
       CType::S8(),
       {"(set (reg/i:SI 2 v0) (const_int 7))", "(use (reg/i:SI 2 v0))"},
       "s32"},
      {"qi_direct",
       o2_m1,
       CType::S8(),
       {"(set (reg/i:QI 2 v0) (const_int 7))", "(use (reg/i:QI 2 v0))"},
       "s8"},
      {"hi_direct",
       o2_m1,
       CType::S16(),
       {"(set (reg/i:HI 2 v0) (const_int 9))", "(use (reg/i:HI 2 v0))"},
       "s16"},
      {"s32",
       o2_m1,
       CType::S32(),
       {"(set (reg/i:SI 2 v0) (reg:SI 72))", "(use (reg/i:SI 2 v0))"},
       "s32"},
      {"u32",
       o2_m1,
       CType::U32(),
       {"(set (reg/i:SI 2 v0) (reg:SI 72))", "(use (reg/i:SI 2 v0))"},
       "s32"},
      {"s64",
       o2_m1,
       CType::S64(),
       {"(set (reg/i:DI 2 v0) (reg:DI 72))", "(use (reg/i:DI 2 v0))"},
       "s64"},
      {"u64",
       o2_m1,
       CType::U64(),
       {"(set (reg/i:DI 2 v0) (reg:DI 72))", "(use (reg/i:DI 2 v0))"},
       "s64"},
      {"f32_hard",
       o2_m1,
       CType::F32(),
       {"(set (reg/i:SF 32 $f0) (reg:SF 72))", "(use (reg/i:SF 32 $f0))"},
       "f32"},
      {"f64_hard",
       o2_m1,
       CType::F64(),
       {"(set (reg/i:DF 32 $f0) (reg:DF 72))", "(use (reg/i:DF 32 $f0))"},
       "f64"},
      {"f32_soft",
       o2_soft,
       CType::F32(),
       {"(set (reg/i:SF 2 v0) (reg:SF 72))", "(use (reg/i:SF 2 v0))"},
       "f32"},
      {"f64_soft",
       o2_soft,
       CType::F64(),
       {"(set (reg/i:DF 2 v0) (reg:DF 72))", "(use (reg/i:DF 2 v0))"},
       "f64"},
      {"f32_single",
       o2_single,
       CType::F32(),
       {"(set (reg/i:SF 32 $f0) (reg:SF 72))", "(use (reg/i:SF 32 $f0))"},
       "f32"},
      {"f64_single",
       o2_single,
       CType::F64(),
       {"(set (reg/i:DF 2 v0) (reg:DF 72))", "(use (reg/i:DF 2 v0))"},
       "f64"},
      {"ptr_32",
       o2_m1,
       ptr_s32,
       {"(set (reg/i:SI 2 v0) (reg:SI 72))", "(use (reg/i:SI 2 v0))"},
       "s32"},
      {"ptr_l64",
       o2_l64,
       ptr_s32,
       {"(set (reg/i:DI 2 v0) (reg:DI 72))", "(use (reg/i:DI 2 v0))"},
       "s64"},
  };

  for (const ScalarCase& sc : cases) {
    const RtlControlFlowGraph body = MakeSingleBlockBodyCfg(sc.insns, false, false, 73);
    const RtlControlFlowGraph post = RunLiveForward(body, MakeFn(sc.decl_ret), sc.profile);
    VerifyProductionAndAllChoicesLive(post, sc.profile, sc.name);

    absl::StatusOr<ExpandFunctionEndPreImage> lifted =
        InvertExpandFunctionEnd(post, sc.profile, absl::StrCat("fn_", sc.name));
    ASSERT_TRUE(lifted.ok()) << sc.name << ": " << lifted.status();
    EXPECT_EQ(lifted->func_decl.Name(), absl::StrCat("fn_", sc.name)) << sc.name;
    EXPECT_EQ(lifted->func_decl.ReturnType().name, sc.expected_recovered_type) << sc.name;
    EXPECT_EQ(lifted->func_decl.ReturnType().record_type, nullptr) << sc.name;
  }
}

// =============================================================================
// 2. Struct/Union Returns (1B..20B) Across Profiles + Sticky Flags on Reg 72
// =============================================================================

TEST_F(InvertExpandFunctionEndTest, StructAndUnionReturnsAcrossProfilesAndStickyReg72Flags) {
  const CType s1 = MakeRecord("S1", {{.name = "a", .type = CType::S8()}});
  const CType s4 = MakeRecord("S4", {{.name = "a", .type = CType::S32()}});
  const CType s8 = MakeRecord("S8", {{.name = "a", .type = CType::S64()}});
  const CType u8 = MakeRecord("U8", {{.name = "a", .type = CType::S64()}}, /*is_union=*/true);
  const CType s12 = MakeRecord("S12", {{.name = "a", .type = CType::S32()},
                                       {.name = "b", .type = CType::S32()},
                                       {.name = "c", .type = CType::S32()}});
  const CType s20 = MakeRecord("S20", {{.name = "a", .type = CType::S32()},
                                       {.name = "b", .type = CType::S32()},
                                       {.name = "c", .type = CType::S32()},
                                       {.name = "d", .type = CType::S32()},
                                       {.name = "e", .type = CType::S32()}});

  const std::vector<CompilationProfile> profiles = {
      {.optimize_level = 0, .c_flags = {"-O0", "-mips1"}},
      {.optimize_level = 1, .c_flags = {"-O1", "-mips1"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1"}},
      {.optimize_level = 3, .c_flags = {"-O3", "-mips3"}},
      {.optimize_level = 0, .c_flags = {"-O0", "-mips3", "-mlong64"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips3", "-mlong64"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-freg-struct-return"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips1", "-fpcc-struct-return"}},
      {.optimize_level = 2, .c_flags = {"-O2", "-mips3", "-freg-struct-return"}},
  };

  for (size_t pi = 0; pi < profiles.size(); ++pi) {
    const CompilationProfile& prof = profiles[pi];
    const auto cfg = expand_function_end_model::ExpandFunctionEndTargetConfig::FromProfile(prof);
    const bool is_di = (cfg.Pmode() == RtlMachineMode::kDi);
    const std::string reg72_init =
        is_di ? "(set (reg/v:DI 72) (reg:DI 4 a0))" : "(set (reg/v:SI 72) (reg:SI 4 a0))";
    const RtlControlFlowGraph body = MakeSingleBlockBodyCfg({reg72_init}, false, false, 73);

    for (const auto& [name, ty] : std::vector<std::pair<const char*, CType>>{
             {"s1", s1}, {"s4", s4}, {"s8", s8}, {"u8", u8}, {"s12", s12}, {"s20", s20}}) {
      const RtlControlFlowGraph post = RunLiveForward(body, MakeFn(ty), prof);
      const std::string label = absl::StrCat(name, "_p", pi);
      VerifyProductionAndAllChoicesLive(post, prof, label);

      absl::StatusOr<ExpandFunctionEndPreImage> lifted = InvertExpandFunctionEnd(post, prof);
      ASSERT_TRUE(lifted.ok()) << label << ": " << lifted.status();
      const bool expect_agg = expand_function_end_model::AggregateValueP(ty, cfg);
      if (expect_agg) {
        EXPECT_NE(lifted->func_decl.ReturnType().record_type, nullptr) << label;
      } else {
        EXPECT_EQ(lifted->func_decl.ReturnType().record_type, nullptr) << label;
      }
    }
  }

  // F2 Item #4: sticky `/u`, `/s`, `/i` flags on pseudo 72 from `ParseRtx` sharing.
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile o0{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};
  for (std::string_view sticky_insn :
       {"(set (reg/v/u:SI 72) (reg:SI 4 a0))", "(set (reg/v/s:SI 72) (reg:SI 4 a0))",
        "(set (reg/v/i:SI 72) (reg:SI 4 a0))", "(set (reg/s/v/u/i:SI 72) (reg:SI 4 a0))"}) {
    const RtlControlFlowGraph body = MakeSingleBlockBodyCfg({sticky_insn}, false, false, 73);
    const RtlControlFlowGraph post_o2 = RunLiveForward(body, MakeFn(s20), o2);
    const RtlControlFlowGraph post_o0 = RunLiveForward(body, MakeFn(s20), o0);
    VerifyProductionAndAllChoicesLive(post_o2, o2, absl::StrCat("sticky_o2_", sticky_insn));
    VerifyProductionAndAllChoicesLive(post_o0, o0, absl::StrCat("sticky_o0_", sticky_insn));
  }
}

// =============================================================================
// 3. Coalesced End-of-Body Labels, Switch Targets, Loops, Empty Void Bodies
// =============================================================================

TEST_F(InvertExpandFunctionEndTest, CoalescedEndLabelsSwitchTargetsLoopsAndEmptyVoid) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const FunctionDeclaration void_fn = MakeFn(CType::Void());

  // 3a. Empty void body (`N == 1`): Kind 1 choice (`alt == 0` strip label, `alt == 1` keep label).
  {
    RtlControlFlowGraph empty_body;
    empty_body.pass = RtlPassKind::kRtl;
    empty_body.sideband.max_regno = 72;
    const RtlControlFlowGraph post = RunLiveForward(empty_body, void_fn, o2);
    ASSERT_EQ(post.rpo_blocks.size(), 1u);
    VerifyProductionAndAllChoicesLive(post, o2, "empty_void_body");

    const StageStepOutput step = InvertExpandFunctionEndWithChoices(post, o2, {});
    ASSERT_TRUE(step.ok);
    ASSERT_EQ(step.choice_points.size(), 1u);
    EXPECT_EQ(ChoiceKindByte(step.choice_points[0].choice_id), kChoiceKindRetainEndLabel);
    EXPECT_EQ(step.choice_points[0].num_alternatives, 2u);
    EXPECT_FALSE(step.cfg.rpo_blocks[0].has_label);

    StageAssignments retain_assign;
    retain_assign[step.choice_points[0].choice_id] = 1;
    const StageStepOutput step_retain = InvertExpandFunctionEndWithChoices(post, o2, retain_assign);
    ASSERT_TRUE(step_retain.ok);
    EXPECT_TRUE(step_retain.cfg.rpo_blocks[0].has_label);
  }

  // 3b. `if (c) return;` (conditional jump skips `return;`, unconditional jump targets `B_end`).
  {
    RtlControlFlowGraph body;
    body.pass = RtlPassKind::kRtl;
    body.sideband.max_regno = 73;
    body.rpo_blocks.resize(3);
    body.rpo_blocks[0].id = 0;
    body.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq (reg:SI 72) (const_int 0)) (label_ref L0) (pc)))");
    body.rpo_blocks[0].successors = {1, 2};
    body.rpo_blocks[1].id = 1;
    body.rpo_blocks[1].AddPatternOnly("(set (pc) (label_ref L1))");
    body.rpo_blocks[1].has_trailing_barrier = true;
    body.rpo_blocks[2].id = 2;
    body.rpo_blocks[2].has_label = true;
    body.rpo_blocks[2].AddPatternOnly("(set (reg:SI 72) (const_int 99))");

    const RtlControlFlowGraph post = RunLiveForward(body, void_fn, o2);
    VerifyProductionAndAllChoicesLive(post, o2, "if_cond_early_return");
  }

  // 3c. `switch` `addr_vec_targets` targeting `B_end`: uniquely forces retain (no Kind 1 choice).
  {
    RtlControlFlowGraph body;
    body.pass = RtlPassKind::kRtl;
    body.sideband.max_regno = 74;
    body.rpo_blocks.resize(3);
    body.rpo_blocks[0].id = 0;
    body.rpo_blocks[0].AddPatternOnly("(parallel [(set (pc) (reg:SI 72)) (use (label_ref L0))])");
    body.rpo_blocks[0].has_trailing_barrier = true;
    body.rpo_blocks[0].addr_vec_targets = {1, 2};
    body.rpo_blocks[0].successors = {1, 2};
    body.rpo_blocks[1].id = 1;
    body.rpo_blocks[1].has_label = true;
    body.rpo_blocks[1].AddPatternOnly("(set (reg:SI 73) (const_int 11))");
    body.rpo_blocks[1].successors = {2};
    body.rpo_blocks[2].id = 2;
    body.rpo_blocks[2].has_label = true;

    const RtlControlFlowGraph post = RunLiveForward(body, void_fn, o2);
    VerifyProductionAndAllChoicesLive(post, o2, "switch_addr_vec_targets_end");

    const StageStepOutput step = InvertExpandFunctionEndWithChoices(post, o2, {});
    ASSERT_TRUE(step.ok);
    EXPECT_TRUE(step.choice_points.empty());
    EXPECT_EQ(step.cfg.rpo_blocks.size(), post.rpo_blocks.size());
  }

  // 3d. Non-final `label_ref` targeting `B_end`: uniquely forces retain (no Kind 1 choice).
  {
    RtlControlFlowGraph body;
    body.pass = RtlPassKind::kRtl;
    body.sideband.max_regno = 73;
    body.rpo_blocks.resize(2);
    body.rpo_blocks[0].id = 0;
    body.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (label_ref L0))");
    body.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int 4)))");
    body.rpo_blocks[0].successors = {1};
    body.rpo_blocks[1].id = 1;
    body.rpo_blocks[1].has_label = true;

    const RtlControlFlowGraph post = RunLiveForward(body, void_fn, o2);
    VerifyProductionAndAllChoicesLive(post, o2, "non_final_label_ref_end");

    const StageStepOutput step = InvertExpandFunctionEndWithChoices(post, o2, {});
    ASSERT_TRUE(step.ok);
    EXPECT_TRUE(step.choice_points.empty());
    EXPECT_EQ(step.cfg.rpo_blocks.size(), post.rpo_blocks.size());
  }

  // 3e. `if/else`, `do-while`, and `while` ending in `NOTE_INSN_LOOP_END`.
  {
    RtlControlFlowGraph loop_body;
    loop_body.pass = RtlPassKind::kRtl;
    loop_body.sideband.max_regno = 74;
    loop_body.rpo_blocks.resize(2);
    loop_body.rpo_blocks[0].id = 0;
    loop_body.rpo_blocks[0].has_label = true;
    loop_body.rpo_blocks[0].AddLoopNote(RtlLoopNoteKind::kLoopBeg);
    loop_body.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int 1)))");
    loop_body.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (ne (reg:SI 72) (const_int 10)) (label_ref L0) (pc)))");
    loop_body.rpo_blocks[0].successors = {0, 1};
    loop_body.rpo_blocks[1].id = 1;
    loop_body.rpo_blocks[1].AddLoopNote(RtlLoopNoteKind::kLoopEnd);

    const RtlControlFlowGraph post = RunLiveForward(loop_body, void_fn, o2);
    VerifyProductionAndAllChoicesLive(post, o2, "while_loop_end_note");
  }
}

// =============================================================================
// 4. -O0 obey_regdecls USEs, Pure-USE Block Deletion, call_fusage, Kind 2 Choice
// =============================================================================

TEST_F(InvertExpandFunctionEndTest, O0ObeyRegdeclsUsesBlockDeletionCallFusageAndKind2Choice) {
  const CompilationProfile o0_m1{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};
  const CompilationProfile o0_m3{.optimize_level = 0, .c_flags = {"-O0", "-mips3"}};
  const CType s20 = MakeRecord("S20O0", {{.name = "a", .type = CType::S32()},
                                         {.name = "b", .type = CType::S32()},
                                         {.name = "c", .type = CType::S32()},
                                         {.name = "d", .type = CType::S32()},
                                         {.name = "e", .type = CType::S32()}});
  const CType blk3 = MakeRecord("Blk3", {{.name = "a", .type = CType::S8()},
                                         {.name = "b", .type = CType::S8()},
                                         {.name = "c", .type = CType::S8()}});

  // 4a. Struct return + `s8`/`s16` params at `-O0` (`k = 3`: reg 72 + 73 + 74).
  {
    const FunctionDeclaration fn = MakeFn(s20, {{CType::S8(), "a"}, {CType::S16(), "b"}});
    const RtlControlFlowGraph body =
        MakeSingleBlockBodyCfg({"(set (reg/v:SI 72) (reg:SI 4 a0))"}, false, false, 75);
    const RtlControlFlowGraph post = RunLiveForward(body, fn, o0_m1);
    VerifyProductionAndAllChoicesLive(post, o0_m1, "o0_struct_ret_plus_s8_s16");
  }

  // 4b. Unmentioned `-mips3 -O0` small 3-byte `BLKmode` arg-reg shift pseudo (`(use (reg:DI 72))`).
  {
    const FunctionDeclaration fn = MakeFn(CType::Void(), {{blk3, "s"}});
    const RtlControlFlowGraph body =
        MakeSingleBlockBodyCfg({"(set (reg:SI 75) (const_int 1))"}, false, false, 76);
    const RtlControlFlowGraph post = RunLiveForward(body, fn, o0_m3);
    VerifyProductionAndAllChoicesLive(post, o0_m3, "o0_mips3_unmentioned_blk3_di_use");
  }

  // 4c. Pure-USE block deletion after unconditional jump/barrier (`N = 3` -> `M = 1`).
  {
    const FunctionDeclaration fn = MakeFn(CType::Void(), {{CType::S8(), "a"}});
    const RtlControlFlowGraph body = MakeSingleBlockBodyCfg(
        {"(set (reg:SI 73) (const_int 1))", "(set (pc) (label_ref L0))"}, /*has_label=*/false,
        /*has_trailing_barrier=*/true, /*max_regno=*/74);
    const RtlControlFlowGraph post = RunLiveForward(body, fn, o0_m1);
    ASSERT_EQ(post.rpo_blocks.size(), 3u);
    VerifyProductionAndAllChoicesLive(post, o0_m1, "o0_pure_use_after_uncond_jump_barrier");

    const StageStepOutput step = InvertExpandFunctionEndWithChoices(post, o0_m1, {});
    ASSERT_TRUE(step.ok);
    // Default `alt == 0` strips both `B_end` (`2`) AND pure-USE `B_1` (`1`).
    ASSERT_EQ(step.cfg.rpo_blocks.size(), 1u);
    EXPECT_EQ(step.output_block_to_input_blocks[0], absl::btree_set<size_t>({0u, 1u, 2u}));
  }

  // 4d. Pure-USE block deletion after CONDITIONAL jump (`N = 4` -> `M = 2`, pruning fallthrough).
  {
    const FunctionDeclaration fn = MakeFn(CType::Void(), {{CType::S8(), "a"}});
    RtlControlFlowGraph body;
    body.pass = RtlPassKind::kRtl;
    body.sideband.max_regno = 74;
    body.rpo_blocks.resize(2);
    body.rpo_blocks[0].id = 0;
    body.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (const_int 0))");
    body.rpo_blocks[0].successors = {1};
    body.rpo_blocks[1].id = 1;
    body.rpo_blocks[1].has_label = true;
    body.rpo_blocks[1].AddPatternOnly("(set (reg:SI 73) (plus:SI (reg:SI 73) (const_int 1)))");
    body.rpo_blocks[1].AddPatternOnly(
        "(set (pc) (if_then_else (ne (reg:SI 73) (const_int 10)) (label_ref L0) (pc)))");
    body.rpo_blocks[1].successors = {1};

    const RtlControlFlowGraph post = RunLiveForward(body, fn, o0_m1);
    ASSERT_EQ(post.rpo_blocks.size(), 4u);
    VerifyProductionAndAllChoicesLive(post, o0_m1, "o0_pure_use_after_cond_jump");

    const StageStepOutput step = InvertExpandFunctionEndWithChoices(post, o0_m1, {});
    ASSERT_TRUE(step.ok);
    ASSERT_EQ(step.cfg.rpo_blocks.size(), 2u);
    EXPECT_EQ(step.cfg.rpo_blocks[1].successors, std::vector<size_t>({1u}));
    EXPECT_EQ(step.output_block_to_input_blocks[1], absl::btree_set<size_t>({1u, 2u, 3u}));
  }

  // 4e. `call_fusage` preservation (both non-empty and explicit-empty) when stripping trailing USEs
  //     from a block containing a `CALL_INSN` (must NEVER call `SyncRtlInsnsFromInstructions()`!).
  {
    const FunctionDeclaration fn = MakeFn(CType::Void(), {{CType::S8(), "a"}});
    RtlControlFlowGraph body;
    body.pass = RtlPassKind::kRtl;
    body.sideband.max_regno = 74;
    RtlBasicBlock blk;
    blk.id = 0;
    {
      RtlInsn call1;
      call1.canonical_pattern =
          "(set (reg:SI 2 v0) (call (mem:QI (symbol_ref:SI (\"ext_a\"))) (const_int 16)))";
      call1.has_explicit_call_fusage = true;
      call1.call_fusage = {MustParse("(use (reg:SI 4 a0))")};
      blk.AddInsn(std::move(call1));
    }
    {
      RtlInsn call2;
      call2.canonical_pattern = "(call (mem:QI (symbol_ref:SI (\"ext_b\"))) (const_int 0))";
      call2.has_explicit_call_fusage = true;
      call2.call_fusage = {};
      blk.AddInsn(std::move(call2));
    }
    body.rpo_blocks.push_back(std::move(blk));

    const RtlControlFlowGraph post = RunLiveForward(body, fn, o0_m1);
    VerifyProductionAndAllChoicesLive(post, o0_m1, "o0_strip_uses_preserves_call_fusage");

    absl::StatusOr<ExpandFunctionEndPreImage> lifted = InvertExpandFunctionEnd(post, o0_m1);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    ASSERT_EQ(lifted->body_cfg.rpo_blocks[0].rtl_insns.size(), 2u);
    EXPECT_TRUE(lifted->body_cfg.rpo_blocks[0].rtl_insns[0].has_explicit_call_fusage);
    EXPECT_EQ(lifted->body_cfg.rpo_blocks[0].rtl_insns[0].call_fusage.size(), 1u);
    EXPECT_TRUE(lifted->body_cfg.rpo_blocks[0].rtl_insns[1].has_explicit_call_fusage);
    EXPECT_TRUE(lifted->body_cfg.rpo_blocks[0].rtl_insns[1].call_fusage.empty());
  }

  // 4f. Ambiguous `expand_end_bindings` vs `expand_function_end` Kind 2 choice (`k = 1` vs `k =
  // 0`).
  {
    // Body has `(use (reg:SI 72))` from `expand_end_bindings` and 0 `s8` params ->
    // indistinguishable post-pass from 1 `s8` param with no `expand_end_bindings` USE!
    const FunctionDeclaration fn_void = MakeFn(CType::Void());
    const RtlControlFlowGraph body = MakeSingleBlockBodyCfg(
        {"(set (reg:SI 72) (const_int 5))", "(use (reg:SI 72))"}, false, false, 73);
    const RtlControlFlowGraph post = RunLiveForward(body, fn_void, o0_m1);
    VerifyProductionAndAllChoicesLive(post, o0_m1, "o0_ambiguous_end_bindings_kind2");

    const StageStepOutput step = InvertExpandFunctionEndWithChoices(post, o0_m1, {});
    ASSERT_TRUE(step.ok);
    ASSERT_EQ(step.choice_points.size(), 1u);
    EXPECT_EQ(ChoiceKindByte(step.choice_points[0].choice_id), kChoiceKindObeyUseCount);
    EXPECT_EQ(step.choice_points[0].num_alternatives, 2u);
    EXPECT_EQ(step.choice_points[0].scope.pseudo_regs, absl::btree_set<int>({72}));
    EXPECT_TRUE(step.choice_points[0].scope.hard_regs.empty());

    // `alt == 1` selects `k = 0` (keeping `(use (reg:SI 72))` in `body_cfg`), which ALSO exposes
    // Kind 1 (`kRetainCoalescedEndLabel`) while preserving Kind 2's exact `choice_id`!
    StageAssignments alt1_assign;
    alt1_assign[step.choice_points[0].choice_id] = 1;
    const StageStepOutput step_k0 = InvertExpandFunctionEndWithChoices(post, o0_m1, alt1_assign);
    ASSERT_TRUE(step_k0.ok);
    ASSERT_EQ(step_k0.choice_points.size(), 2u);
    EXPECT_EQ(step_k0.choice_points[0].choice_id, step.choice_points[0].choice_id);
    EXPECT_EQ(ChoiceKindByte(step_k0.choice_points[1].choice_id), kChoiceKindRetainEndLabel);
    EXPECT_EQ(step_k0.cfg.rpo_blocks[0].instructions.size(), 2u);

    // When `cid2` selects `k = 0` AND `cid1` selects `alt = 1` (retaining empty labeled `B_end`
    // at index 1), `cid2`'s scope must cover BOTH output block 0 (where the controlled USE sits)
    // and output block 1 (`output_boundary_blk`).
    StageAssignments k0_retain_assign = alt1_assign;
    k0_retain_assign[step_k0.choice_points[1].choice_id] = 1;
    const StageStepOutput step_k0_retain =
        InvertExpandFunctionEndWithChoices(post, o0_m1, k0_retain_assign);
    ASSERT_TRUE(step_k0_retain.ok);
    ASSERT_EQ(step_k0_retain.cfg.rpo_blocks.size(), 2u);
    ASSERT_EQ(step_k0_retain.choice_points.size(), 2u);
    EXPECT_EQ(step_k0_retain.choice_points[0].choice_id, step.choice_points[0].choice_id);
    EXPECT_EQ(step_k0_retain.choice_points[0].scope.block_indices, absl::btree_set<size_t>({0, 1}));
    EXPECT_EQ(step_k0_retain.choice_points[1].scope.block_indices, absl::btree_set<size_t>({0, 1}));
    VerifyProductionAndAllChoicesLive(post, o0_m1, "o0_ambiguous_kind2_retain_scope");
  }
}

TEST_F(InvertExpandFunctionEndTest,
       AdversarialRound1ChoiceScopesSaveExprRegisterParmsBlk5Mint64AndCallFusageLabelRef) {
  const CompilationProfile o0_m1{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};
  const CompilationProfile o2_m1{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile o0_m3_eb{.optimize_level = 0, .c_flags = {"-O0", "-mips3", "-meb"}};
  const CompilationProfile o0_mint64_el{.optimize_level = 0,
                                        .c_flags = {"-O0", "-mips3", "-mint64", "-mel"}};

  // 1a. HIGH-1 Kind 1 multi-predecessor CDBJ scope: `int foo(int x) { if (x) return 1; return 2; }`
  {
    const RtlControlFlowGraph post = hooks->CompileCSourceToInitialRtlCfg(
        "int MultiReturnScope(int x) { if (x) return 1; return 2; }\n", "MultiReturnScope",
        o2_m1.c_flags);
    ASSERT_GE(post.rpo_blocks.size(), 4u);
    VerifyProductionAndAllChoicesLive(post, o2_m1, "high1_kind1_multi_pred_scope");
  }

  // 1b. HIGH-1 Kind 2 predecessor scope when empty `B_{last_idx - 1}` is popped on `k > 0`.
  {
    const FunctionDeclaration s8_fn = MakeFn(CType::Void(), {{CType::S8(), "c"}});
    RtlControlFlowGraph body;
    body.pass = RtlPassKind::kRtl;
    body.sideband.max_regno = 74;
    body.rpo_blocks.resize(2);
    body.rpo_blocks[0].id = 0;
    body.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq (reg:SI 73) (const_int 0)) (label_ref L0) (pc)))");
    body.rpo_blocks[0].successors = {1};
    body.rpo_blocks[1].id = 1;
    body.rpo_blocks[1].has_label = true;
    const RtlControlFlowGraph post = RunLiveForward(body, s8_fn, o0_m1);
    VerifyProductionAndAllChoicesLive(post, o0_m1, "high1_kind2_pop_prev_pred_scope");
  }

  // 2a. HIGH-3 Repro A: Real live `cc1 -O0 -mips1` struct return with 1 and 2 `SAVE_EXPR`s.
  {
    const std::string c_src = R"(
extern int idx(void);
struct Big { int a, b, c, d, e; };
struct Big FooWithRealSaveExpr1(int *p) {
  struct Big r;
  p[idx()] += 1;
  r.a = *p;
  return r;
}
struct Big FooWithRealSaveExpr2(int *p, int *q) {
  struct Big r;
  p[idx()] += 1;
  q[idx()] += 2;
  r.a = *p + *q;
  return r;
}
)";
    const RtlControlFlowGraph post1 =
        hooks->CompileCSourceToInitialRtlCfg(c_src, "FooWithRealSaveExpr1", o0_m1.c_flags);
    VerifyProductionAndAllChoicesLive(post1, o0_m1, "high3_real_save_expr_1_struct_o0");
    ExpandFunctionEndPreImage pre1;
    const StageStepOutput step1 = InvertExpandFunctionEndWithChoices(post1, o0_m1, {}, {}, &pre1);
    ASSERT_TRUE(step1.ok) << step1.conflict.reason;
    EXPECT_FALSE(pre1.save_expr_regnos.empty());

    const RtlControlFlowGraph post2 =
        hooks->CompileCSourceToInitialRtlCfg(c_src, "FooWithRealSaveExpr2", o0_m1.c_flags);
    VerifyProductionAndAllChoicesLive(post2, o0_m1, "high3_real_save_expr_2_struct_o0");
    ExpandFunctionEndPreImage pre2;
    const StageStepOutput step2 = InvertExpandFunctionEndWithChoices(post2, o0_m1, {}, {}, &pre2);
    ASSERT_TRUE(step2.ok) << step2.conflict.reason;
    EXPECT_GE(pre2.save_expr_regnos.size(), 2u);
  }

  // 2b. HIGH-3 Repro B: Real live `cc1` and synthetic unmentioned `register` params at `-O0`.
  {
    const std::string c_src = R"(
struct Big { int a, b, c, d, e; };
struct Big FooWithUnusedRegParm(register int x) {
  struct Big r;
  r.a = 0;
  return r;
}
)";
    const RtlControlFlowGraph post_cc1 =
        hooks->CompileCSourceToInitialRtlCfg(c_src, "FooWithUnusedRegParm", o0_m1.c_flags);
    VerifyProductionAndAllChoicesLive(post_cc1, o0_m1, "high3_cc1_unused_reg_parm_o0");

    // Synthetic unmentioned `register int`, `register float`, `register double`, `register char`.
    const CType big20 = MakeRecord("BigReg20", {{.name = "a", .type = CType::S32()},
                                                {.name = "b", .type = CType::S32()},
                                                {.name = "c", .type = CType::S32()},
                                                {.name = "d", .type = CType::S32()},
                                                {.name = "e", .type = CType::S32()}});
    const FunctionDeclaration fn_unmentioned_reg =
        MakeFn(big20, {{CType::S32(), "rx", /*is_register=*/true},
                       {CType::F32(), "rf", /*is_register=*/true},
                       {CType::S8(), "rc", /*is_register=*/true}});
    const RtlControlFlowGraph body_min =
        MakeSingleBlockBodyCfg({"(set (reg:SI 80) (const_int 1))"}, false, false, 81);
    const RtlControlFlowGraph post_synth = RunLiveForward(body_min, fn_unmentioned_reg, o0_m1);
    VerifyProductionAndAllChoicesLive(post_synth, o0_m1, "high3_synth_unmentioned_reg_parms_o0");
  }

  // 3. MEDIUM-1: `-O0 -mips3 -meb` unmentioned 5-byte `BLKmode` param keeps
  //    `returns_aggregate_in_memory == false` and `prologue_args.empty()` on replay.
  {
    const CType big20 = MakeRecord("BigBlk5", {{.name = "a", .type = CType::S32()},
                                               {.name = "b", .type = CType::S32()},
                                               {.name = "c", .type = CType::S32()},
                                               {.name = "d", .type = CType::S32()},
                                               {.name = "e", .type = CType::S32()}});
    const CType blk5 = MakeRecord("S5", {{.name = "b0", .type = CType::S8()},
                                         {.name = "b1", .type = CType::S8()},
                                         {.name = "b2", .type = CType::S8()},
                                         {.name = "b3", .type = CType::S8()},
                                         {.name = "b4", .type = CType::S8()}});
    const RtlControlFlowGraph body =
        MakeSingleBlockBodyCfg({"(set (reg:SI 75) (const_int 1))"}, false, false, 76);
    const RtlControlFlowGraph post = RunLiveForward(body, MakeFn(big20, {{blk5, "s"}}), o0_m3_eb);
    ASSERT_FALSE(post.sideband.returns_aggregate_in_memory);
    ASSERT_TRUE(post.sideband.prologue_args.empty());
    VerifyProductionAndAllChoicesLive(post, o0_m3_eb, "medium1_mips3_blk5_sideband");
    const auto lifted = InvertExpandFunctionEnd(post, o0_m3_eb);
    ASSERT_TRUE(lifted.ok()) << lifted.status();
    const RtlControlFlowGraph replayed =
        RunLiveForward(lifted->body_cfg, lifted->func_decl, o0_m3_eb, lifted->save_expr_regnos,
                       lifted->save_expr_birth_insn_index);
    EXPECT_FALSE(replayed.sideband.returns_aggregate_in_memory);
    EXPECT_TRUE(replayed.sideband.prologue_args.empty());
  }

  // 4. MEDIUM-3: `-O0 -mips3 -mint64 -mel` `s8` parameter promotes to `DImode`.
  {
    const CType big40 = MakeRecord("BigMint64", {{.name = "a", .type = CType::S32()},
                                                 {.name = "b", .type = CType::S32()},
                                                 {.name = "c", .type = CType::S32()},
                                                 {.name = "d", .type = CType::S32()},
                                                 {.name = "e", .type = CType::S32()}});
    const RtlControlFlowGraph body =
        MakeSingleBlockBodyCfg({"(set (reg:DI 75) (const_int 1))"}, false, false, 76);
    const RtlControlFlowGraph post_v =
        RunLiveForward(body, MakeFn(CType::Void(), {{CType::S8(), "c"}}), o0_mint64_el);
    VerifyProductionAndAllChoicesLive(post_v, o0_mint64_el, "medium3_mint64_mel_void_s8");
    const RtlControlFlowGraph post_s =
        RunLiveForward(body, MakeFn(big40, {{CType::S8(), "c"}}), o0_mint64_el);
    VerifyProductionAndAllChoicesLive(post_s, o0_mint64_el, "medium3_mint64_mel_struct_s8");
  }

  // 5. LOW-2: Bogus `(label_ref L99)` inside `call_fusage` is rejected cleanly.
  {
    RtlControlFlowGraph bad_post;
    bad_post.pass = RtlPassKind::kRtl;
    bad_post.sideband.max_regno = 73;
    RtlBasicBlock b0;
    b0.id = 0;
    RtlInsn call_insn;
    call_insn.canonical_pattern = "(call (mem:QI (symbol_ref:SI (\"f\"))) (const_int 0))";
    call_insn.has_explicit_call_fusage = true;
    call_insn.call_fusage = {
        *RtlExpr::Parse("(use (label_ref:SI L99))"),
    };
    b0.AddInsn(std::move(call_insn));
    b0.successors = {1};
    RtlBasicBlock b1;
    b1.id = 1;
    b1.has_label = true;
    b1.predecessors = {0};
    bad_post.rpo_blocks.push_back(std::move(b0));
    bad_post.rpo_blocks.push_back(std::move(b1));
    const StageStepOutput bad_step = InvertExpandFunctionEndWithChoices(bad_post, o2_m1, {});
    EXPECT_FALSE(bad_step.ok);
    EXPECT_EQ(bad_step.conflict.blamed_blocks, absl::btree_set<size_t>({0u}));
  }
}

TEST_F(InvertExpandFunctionEndTest, AdversarialRound2Mint64DpPartitionAndSaveExprAtMaxParmReg) {
  const CompilationProfile o0_m1{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};
  const CompilationProfile o0_mint64_eb{.optimize_level = 0,
                                        .c_flags = {"-O0", "-mips3", "-mint64"}};
  const CompilationProfile o0_mint64_el{.optimize_level = 0,
                                        .c_flags = {"-O0", "-mips3", "-mint64", "-mel"}};

  const CType big40 = MakeRecord("Big40R2", {{.name = "a", .type = CType::S32()},
                                             {.name = "b", .type = CType::S32()},
                                             {.name = "c", .type = CType::S32()},
                                             {.name = "d", .type = CType::S32()},
                                             {.name = "e", .type = CType::S32()}});
  const CType blk5 = MakeRecord("S5R2", {{.name = "a", .type = CType::S8()},
                                         {.name = "b", .type = CType::S8()},
                                         {.name = "c", .type = CType::S8()},
                                         {.name = "d", .type = CType::S8()},
                                         {.name = "e", .type = CType::S8()}});

  // 1. HIGH-R2-1 Repro A: `-O0 -mips3 -mint64` (default `-meb`) with a single mentioned
  //    5-byte `BLKmode` param (`struct Big foo(struct S5 s)` and `void foo(struct S5 s)`).
  {
    const RtlControlFlowGraph body73 =
        MakeSingleBlockBodyCfg({"(set (reg:DI 73) (const_int 1))"}, false, false, 74);
    const RtlControlFlowGraph post_big =
        RunLiveForward(body73, MakeFn(big40, {{blk5, "s"}}), o0_mint64_eb);
    VerifyProductionAndAllChoicesLive(post_big, o0_mint64_eb, "r2_high1_repro_a_big_s5_mentioned");

    const RtlControlFlowGraph body72 =
        MakeSingleBlockBodyCfg({"(set (reg:DI 72) (const_int 1))"}, false, false, 73);
    const RtlControlFlowGraph post_void =
        RunLiveForward(body72, MakeFn(CType::Void(), {{blk5, "s"}}), o0_mint64_eb);
    VerifyProductionAndAllChoicesLive(post_void, o0_mint64_eb,
                                      "r2_high1_repro_a_void_s5_mentioned");
    const StageStepOutput void_step =
        InvertExpandFunctionEndWithChoices(post_void, o0_mint64_eb, {});
    ASSERT_TRUE(void_step.ok) << void_step.conflict.reason;
    ASSERT_EQ(void_step.choice_points.size(), 1u);
    EXPECT_EQ(void_step.choice_points[0].num_alternatives, 2u);
  }

  // 2. HIGH-R2-1 Repro B: `-O0 -mips3 -mint64` (default `-meb`) mixed `(struct S5, char)`
  //    with pseudo `74` mentioned (`extra_params = 3`: `[73:DI, 74:DI (mentioned), 75:QI]`).
  {
    const RtlControlFlowGraph body74 =
        MakeSingleBlockBodyCfg({"(set (reg:DI 74) (const_int 1))"}, false, false, 76);
    const RtlControlFlowGraph post =
        RunLiveForward(body74, MakeFn(big40, {{blk5, "s"}, {CType::S8(), "c"}}), o0_mint64_eb);
    VerifyProductionAndAllChoicesLive(post, o0_mint64_eb, "r2_high1_repro_b_mixed_s5_char");
  }

  // 3. HIGH-R2-2 Repro: `SAVE_EXPR` pseudo equals `max_parm_reg` (`73`) in `struct Big foo()`:
  //    must succeed under `-O0 -mips3 -mint64 -mel` (where 1 non-`/v` param slot is impossible)
  //    and cleanly strip the birth USE under `-O0 -mips1`.
  {
    const RtlControlFlowGraph body_el =
        MakeSingleBlockBodyCfg({"(set (reg:DI 73) (const_int 1))"}, false, false, 74);
    const RtlControlFlowGraph post_el =
        RunLiveForward(body_el, MakeFn(big40, {}), o0_mint64_el, /*save_expr_regnos=*/{73},
                       /*save_expr_birth_insn_index=*/0);
    VerifyProductionAndAllChoicesLive(post_el, o0_mint64_el, "r2_high2_mint64_mel_save_expr_73");
    const absl::StatusOr<ExpandFunctionEndPreImage> pre_el =
        InvertExpandFunctionEnd(post_el, o0_mint64_el);
    ASSERT_TRUE(pre_el.ok()) << pre_el.status();
    EXPECT_EQ(pre_el->save_expr_regnos, std::vector<int>({73}));
    EXPECT_EQ(pre_el->body_cfg.rpo_blocks[0].instructions.size(), 1u);

    const RtlControlFlowGraph body_m1 =
        MakeSingleBlockBodyCfg({"(set (reg:SI 73) (const_int 1))"}, false, false, 74);
    const RtlControlFlowGraph post_m1 =
        RunLiveForward(body_m1, MakeFn(big40, {}), o0_m1, /*save_expr_regnos=*/{73},
                       /*save_expr_birth_insn_index=*/0);
    VerifyProductionAndAllChoicesLive(post_m1, o0_m1, "r2_high2_mips1_save_expr_73");
    const absl::StatusOr<ExpandFunctionEndPreImage> pre_m1 =
        InvertExpandFunctionEnd(post_m1, o0_m1);
    ASSERT_TRUE(pre_m1.ok()) << pre_m1.status();
    EXPECT_EQ(pre_m1->save_expr_regnos, std::vector<int>({73}));
    EXPECT_EQ(pre_m1->body_cfg.rpo_blocks[0].instructions.size(), 1u);
  }

  // 4. Real `cc1 -O0 -mips1` `SAVE_EXPR` function with zero parameter USEs (`m == 0`,
  //    `max_parm_reg == 72`) recovers `save_expr_regnos` and strips the birth USE cleanly.
  {
    RoundTripTestCase tc;
    tc.test_name = "r2_real_cc1_zero_parm_save_expr";
    tc.function_name = "FooZeroParmSaveExpr";
    tc.original_c = R"C(
int idx(void);
void FooZeroParmSaveExpr(int *p) {
    p[idx()] += 1;
}
)C";
    tc.options.c_flags = o0_m1.c_flags;
    const SubfunctionBoundarySnapshot snap =
        hooks->CaptureSubfunctionBoundary(SubfunctionId::kInstantiateVirtualRegs, tc);
    ASSERT_FALSE(snap.pre_state.rpo_blocks.empty());
    VerifyProductionAndAllChoicesLive(snap.pre_state, o0_m1, tc.test_name);
    const absl::StatusOr<ExpandFunctionEndPreImage> pre =
        InvertExpandFunctionEnd(snap.pre_state, o0_m1);
    ASSERT_TRUE(pre.ok()) << pre.status();
    EXPECT_FALSE(pre->save_expr_regnos.empty());
  }
}

TEST_F(InvertExpandFunctionEndTest, AdversarialRound3RegisterScalarAggregatesAndMgp32Mint64) {
  const CompilationProfile o0_m1{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};
  const CompilationProfile o0_m1_pack{.optimize_level = 0,
                                      .c_flags = {"-O0", "-mips1", "-fpack-struct"}};
  const CompilationProfile o0_mint64_eb{.optimize_level = 0,
                                        .c_flags = {"-O0", "-mips3", "-mint64"}};
  const CompilationProfile o0_mint64_el{.optimize_level = 0,
                                        .c_flags = {"-O0", "-mips3", "-mint64", "-mel"}};
  const CompilationProfile o0_mint64_pack{.optimize_level = 0,
                                          .c_flags = {"-O0", "-mips3", "-mint64", "-fpack-struct"}};
  const CompilationProfile o0_mgp32_mint64{.optimize_level = 0,
                                           .c_flags = {"-O0", "-mips3", "-mgp32", "-mint64"}};

  const CType big = MakeRecord("BigR3", {{.name = "a", .type = CType::S32()},
                                         {.name = "b", .type = CType::S32()},
                                         {.name = "c", .type = CType::S32()},
                                         {.name = "d", .type = CType::S32()},
                                         {.name = "e", .type = CType::S32()}});
  const CType s1 = MakeRecord("S1R3", {{.name = "a", .type = CType::S8()}});
  const CType s2 = MakeRecord("S2R3", {{.name = "a", .type = CType::S16()}});
  const CType s3 = MakeRecord("S3R3", {{.name = "a", .type = CType::S8()},
                                       {.name = "b", .type = CType::S8()},
                                       {.name = "c", .type = CType::S8()}});
  const CType s4 = MakeRecord("S4R3", {{.name = "a", .type = CType::F32()}});
  auto u2_rec = std::make_shared<CRecordType>();
  u2_rec->tag = "U2PackedR3";
  u2_rec->is_union = true;
  u2_rec->fields = {{.name = "a", .type = CType::S16(), .bitfield_width = 16}};
  const CType u2_packed = CType::Record(std::move(u2_rec));
  auto s4_bf_rec = std::make_shared<CRecordType>();
  s4_bf_rec->tag = "S4BfPackedR3";
  s4_bf_rec->fields = {{.name = "a", .type = CType::S64(), .bitfield_width = 32}};
  const CType s4_packed_bf = CType::Record(std::move(s4_bf_rec));

  // 1. MEDIUM-R3-1: `register struct S1` (`QI /v`) and `register struct S2` / `union U2`
  //    (`HI /v`) unmentioned under default `-O0 -mips1` and `-O0 -mips1 -fpack-struct`.
  {
    const RtlControlFlowGraph body_m1 =
        MakeSingleBlockBodyCfg({"(set (reg:SI 75) (const_int 1))"}, false, false, 76);

    const RtlControlFlowGraph post_s1 =
        RunLiveForward(body_m1, MakeFn(big, {CParameter{s1, "s", /*is_register=*/true}}), o0_m1);
    VerifyProductionAndAllChoicesLive(post_s1, o0_m1, "r3_reg_struct_s1_o0_m1");

    const RtlControlFlowGraph post_s2 =
        RunLiveForward(body_m1, MakeFn(big, {CParameter{s2, "s", /*is_register=*/true}}), o0_m1);
    VerifyProductionAndAllChoicesLive(post_s2, o0_m1, "r3_reg_struct_s2_o0_m1");

    const RtlControlFlowGraph post_s1_pack = RunLiveForward(
        body_m1, MakeFn(big, {CParameter{s1, "s", /*is_register=*/true}}), o0_m1_pack);
    VerifyProductionAndAllChoicesLive(post_s1_pack, o0_m1_pack, "r3_reg_struct_s1_o0_m1_pack");

    const RtlControlFlowGraph post_u2_pack = RunLiveForward(
        body_m1, MakeFn(big, {CParameter{u2_packed, "s", /*is_register=*/true}}), o0_m1_pack);
    VerifyProductionAndAllChoicesLive(post_u2_pack, o0_m1_pack, "r3_reg_union_u2_o0_m1_pack");

    // `void foo(register struct S1 s, char c)` must expose Kind 2 (`k = 2` and `k = 0`).
    const RtlControlFlowGraph post_void_s1_c = RunLiveForward(
        body_m1,
        MakeFn(CType::Void(), {CParameter{s1, "s", /*is_register=*/true}, {CType::S8(), "c"}}),
        o0_m1);
    VerifyProductionAndAllChoicesLive(post_void_s1_c, o0_m1, "r3_void_reg_s1_char_o0_m1");
    const StageStepOutput step_void = InvertExpandFunctionEndWithChoices(post_void_s1_c, o0_m1, {});
    ASSERT_TRUE(step_void.ok) << step_void.conflict.reason;
    ASSERT_EQ(step_void.choice_points.size(), 1u);
    EXPECT_EQ(step_void.choice_points[0].num_alternatives, 2u);
  }

  // 2. MEDIUM-R3-1: `register struct S4` (`SI /v`) unmentioned under `-O0 -mips3 -mint64`
  //    (both `-meb`, `-mel`, and `-fpack-struct`).
  {
    const RtlControlFlowGraph body_di =
        MakeSingleBlockBodyCfg({"(set (reg:DI 75) (const_int 1))"}, false, false, 76);

    const RtlControlFlowGraph post_eb = RunLiveForward(
        body_di, MakeFn(big, {CParameter{s4, "s", /*is_register=*/true}}), o0_mint64_eb);
    VerifyProductionAndAllChoicesLive(post_eb, o0_mint64_eb, "r3_reg_struct_s4_o0_mint64_eb");

    const RtlControlFlowGraph post_el = RunLiveForward(
        body_di, MakeFn(big, {CParameter{s4, "s", /*is_register=*/true}}), o0_mint64_el);
    VerifyProductionAndAllChoicesLive(post_el, o0_mint64_el, "r3_reg_struct_s4_o0_mint64_el");

    const RtlControlFlowGraph post_pack =
        RunLiveForward(body_di, MakeFn(big, {CParameter{s4_packed_bf, "s", /*is_register=*/true}}),
                       o0_mint64_pack);
    VerifyProductionAndAllChoicesLive(post_pack, o0_mint64_pack,
                                      "r3_reg_struct_s4_bf_o0_mint64_pack");
  }

  // 3. LOW-R3-1: `-O0 -mips3 -mgp32 -mint64` (`!target_64bit && target_int64 && target_big_endian`)
  //    with hidden return pointer (`Pmode = DI`, 2 arg words) + 3-byte `BLKmode` param (`WordMode =
  //    SI`).
  {
    const RtlControlFlowGraph body_di =
        MakeSingleBlockBodyCfg({"(set (reg:DI 75) (const_int 1))"}, false, false, 76);
    const RtlControlFlowGraph post =
        RunLiveForward(body_di, MakeFn(big, {{s3, "s"}}), o0_mgp32_mint64);
    VerifyProductionAndAllChoicesLive(post, o0_mgp32_mint64, "r3_mgp32_mint64_big_s3");
  }
}

TEST_F(InvertExpandFunctionEndTest, TrailingDoWhileFallthroughExposesKind1AndStripsEndOnAlt0) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const FunctionDeclaration void_fn = MakeFn(CType::Void());

  // Trailing `do-while` loop whose conditional back-edge jumps to `L0` (block 0) and
  // falls through directly to `B_end` (`last_idx == 1`). The fallthrough edge MUST NOT
  // falsely block stripping `B_end`.
  {
    RtlControlFlowGraph body;
    body.pass = RtlPassKind::kRtl;
    body.sideband.max_regno = 73;
    RtlBasicBlock blk;
    blk.id = 0;
    blk.has_label = true;
    blk.AddPatternOnly("(set (reg:SI 72) (plus:SI (reg:SI 72) (const_int -1)))");
    blk.AddPatternOnly(
        "(set (pc) (if_then_else (ne (reg:SI 72) (const_int 0)) (label_ref L0) (pc)))");
    blk.successors = {0};
    body.rpo_blocks.push_back(std::move(blk));

    const RtlControlFlowGraph post = RunLiveForward(body, void_fn, o2);
    ASSERT_EQ(post.rpo_blocks.size(), 2u);
    ASSERT_EQ(post.rpo_blocks[0].successors, (std::vector<size_t>{0u, 1u}));
    VerifyProductionAndAllChoicesLive(post, o2, "trailing_do_while_fallthrough_o2");

    // `alt == 0` must strip `B_end` (`selected_retain_end == false`) and emit Kind 1 with 2 alts.
    ExpandFunctionEndPreImage alt0_pre;
    const StageStepOutput step0 =
        InvertExpandFunctionEndWithChoices(post, o2, {}, /*guidance=*/{}, &alt0_pre);
    ASSERT_TRUE(step0.ok) << step0.conflict.reason;
    EXPECT_EQ(step0.cfg.rpo_blocks.size(), 1u);
    EXPECT_EQ(alt0_pre.body_cfg.rpo_blocks.size(), 1u);
    ASSERT_EQ(step0.choice_points.size(), 1u);
    EXPECT_EQ(ChoiceKindByte(step0.choice_points[0].choice_id), kChoiceKindRetainEndLabel);
    EXPECT_EQ(step0.choice_points[0].num_alternatives, 2u);
    EXPECT_TRUE(step0.choice_points[0].scope.hard_regs.empty());

    // `alt == 1` retains empty labeled `B_end` and also replays live.
    StageAssignments alt1_assign;
    alt1_assign[step0.choice_points[0].choice_id] = 1;
    ExpandFunctionEndPreImage alt1_pre;
    const StageStepOutput step1 =
        InvertExpandFunctionEndWithChoices(post, o2, alt1_assign, /*guidance=*/{}, &alt1_pre);
    ASSERT_TRUE(step1.ok) << step1.conflict.reason;
    EXPECT_EQ(step1.cfg.rpo_blocks.size(), 2u);
    EXPECT_TRUE(step1.cfg.rpo_blocks[1].has_label);
    EXPECT_TRUE(step1.cfg.rpo_blocks[1].instructions.empty());
  }

  // Contrast: conditional jump in block 0 explicitly targeting `end_label` (`L0`, block 2)
  // while falling through to block 1 (`s = 1 != 2`) MUST still force `selected_retain_end == true`.
  {
    RtlControlFlowGraph body;
    body.pass = RtlPassKind::kRtl;
    body.sideband.max_regno = 73;
    body.rpo_blocks.resize(3);
    body.rpo_blocks[0].id = 0;
    body.rpo_blocks[0].AddPatternOnly(
        "(set (pc) (if_then_else (eq (reg:SI 72) (const_int 0)) (label_ref L0) (pc)))");
    body.rpo_blocks[0].successors = {2, 1};
    body.rpo_blocks[1].id = 1;
    body.rpo_blocks[1].AddPatternOnly("(set (reg:SI 72) (const_int 5))");
    body.rpo_blocks[1].successors = {2};
    body.rpo_blocks[2].id = 2;
    body.rpo_blocks[2].has_label = true;

    const RtlControlFlowGraph post = RunLiveForward(body, void_fn, o2);
    ASSERT_EQ(post.rpo_blocks.size(), 3u);
    VerifyProductionAndAllChoicesLive(post, o2, "cond_jump_to_end_with_fallthrough_o2");

    const StageStepOutput step = InvertExpandFunctionEndWithChoices(post, o2, {});
    ASSERT_TRUE(step.ok) << step.conflict.reason;
    EXPECT_TRUE(step.choice_points.empty());
    EXPECT_EQ(step.cfg.rpo_blocks.size(), 3u);
  }

  // Contrast: a trailing NON-jump instruction referencing `end_label` (e.g., taking the
  // address of `L_end` via `label_ref`) MUST force `B_end` to be retained rather than
  // exposing a broken `alt == 0` strip alternative.
  {
    RtlControlFlowGraph body;
    body.pass = RtlPassKind::kRtl;
    body.sideband.max_regno = 74;
    body.rpo_blocks.resize(2);
    body.rpo_blocks[0].id = 0;
    body.rpo_blocks[0].AddPatternOnly("(set (reg:SI 73) (label_ref:SI L0))");
    body.rpo_blocks[0].successors = {1};
    body.rpo_blocks[1].id = 1;
    body.rpo_blocks[1].has_label = true;

    const RtlControlFlowGraph post = RunLiveForward(body, void_fn, o2);
    ASSERT_EQ(post.rpo_blocks.size(), 2u);
    VerifyProductionAndAllChoicesLive(post, o2, "non_jump_final_insn_label_ref_end_o2");

    const StageStepOutput step = InvertExpandFunctionEndWithChoices(post, o2, {});
    ASSERT_TRUE(step.ok) << step.conflict.reason;
    EXPECT_TRUE(step.choice_points.empty());
    EXPECT_EQ(step.cfg.rpo_blocks.size(), 2u);
  }
}

TEST_F(InvertExpandFunctionEndTest, Mips3LittleEndianAndPseudoMentionedOnlyInNotesOrCallFusage) {
  const CompilationProfile o0_m3_el{.optimize_level = 0, .c_flags = {"-O0", "-mips3", "-mel"}};
  const CompilationProfile o0_m3_eb{.optimize_level = 0, .c_flags = {"-O0", "-mips3", "-meb"}};
  const CType s20 = MakeRecord("S20Mel", {{.name = "a", .type = CType::S32()},
                                          {.name = "b", .type = CType::S32()},
                                          {.name = "c", .type = CType::S32()},
                                          {.name = "d", .type = CType::S32()},
                                          {.name = "e", .type = CType::S32()}});
  const CType blk3 = MakeRecord("Blk3Mel", {{.name = "a", .type = CType::S8()},
                                            {.name = "b", .type = CType::S8()},
                                            {.name = "c", .type = CType::S8()}});

  // 1. Under `-mips3 -mel -O0` (`BYTES_BIG_ENDIAN == 0`), a 3-byte `BLKmode` param allocates 0
  //    shift pseudos, while an `s8` param with `reg:DI 72` mentioned in body recovers `s8`.
  {
    const RtlControlFlowGraph body_blk3 =
        MakeSingleBlockBodyCfg({"(set (reg:SI 75) (const_int 1))"}, false, false, 76);
    const RtlControlFlowGraph post_blk3 =
        RunLiveForward(body_blk3, MakeFn(CType::Void(), {{blk3, "s"}}), o0_m3_el);
    VerifyProductionAndAllChoicesLive(post_blk3, o0_m3_el, "mips3_mel_o0_blk3_zero_uses");

    // Body has unmentioned `(use (reg:DI 72))` (from `expand_end_bindings`, NOT `assign_parms`).
    // Because `target_big_endian == false`, `BuildCandidateFuncDecl` must NOT synthesize
    // `MakeCanonicalSmallBlk3ParamType()`, so `k = 0` keeps `(use (reg:DI 72))` in `body_cfg`.
    const RtlControlFlowGraph body_end_bind = MakeSingleBlockBodyCfg(
        {"(set (reg:SI 75) (const_int 1))", "(use (reg:DI 72))"}, false, false, 76);
    const RtlControlFlowGraph post_end_bind =
        RunLiveForward(body_end_bind, MakeFn(CType::Void()), o0_m3_el);
    VerifyProductionAndAllChoicesLive(post_end_bind, o0_m3_el, "mips3_mel_o0_unmentioned_di_use");
    absl::StatusOr<ExpandFunctionEndPreImage> lifted_eb =
        InvertExpandFunctionEnd(post_end_bind, o0_m3_el);
    ASSERT_TRUE(lifted_eb.ok()) << lifted_eb.status();
    EXPECT_TRUE(lifted_eb->func_decl.Parameters().empty());
    EXPECT_EQ(lifted_eb->body_cfg.rpo_blocks[0].instructions.size(), 2u);
  }

  // 2. Pseudo `73` (`DI`) mentioned ONLY in `REG_NOTES` (`REG_EQUAL`), paired with `returns_struct`
  //    (pseudo `72` `/v`) so falsely choosing `MakeCanonicalSmallBlk3ParamType()` would either
  //    break `-mel` replay OR pollute `returns_aggregate_in_memory` on `-meb`!
  {
    const FunctionDeclaration fn = MakeFn(s20, {{CType::S8(), "c"}});
    const RtlControlFlowGraph body = MakeSingleBlockBodyCfg(
        {"(set (reg/v:SI 72) (reg:SI 4 a0))",
         "(set (reg:SI 75) (const_int 7)) (expr_list:REG_EQUAL (reg:DI 73) (nil))"},
        false, false, 76);

    for (const auto& [tag, prof] : std::vector<std::pair<const char*, CompilationProfile>>{
             {"m3_el", o0_m3_el}, {"m3_eb", o0_m3_eb}}) {
      const RtlControlFlowGraph post = RunLiveForward(body, fn, prof);
      VerifyProductionAndAllChoicesLive(post, prof, absl::StrCat("pseudo_only_in_reg_notes_", tag));
      absl::StatusOr<ExpandFunctionEndPreImage> lifted = InvertExpandFunctionEnd(post, prof);
      ASSERT_TRUE(lifted.ok()) << tag << ": " << lifted.status();
      ASSERT_EQ(lifted->func_decl.Parameters().size(), 1u) << tag;
      EXPECT_EQ(lifted->func_decl.Parameters()[0].type.name, "s8") << tag;
      EXPECT_EQ(lifted->func_decl.Parameters()[0].type.record_type, nullptr) << tag;
    }
  }

  // 3. Pseudo `73` (`DI`) mentioned ONLY in `call_fusage`, tested under both `-mips3 -mel -O0`
  //    and `-mips3 -meb -O0`.
  {
    const FunctionDeclaration fn = MakeFn(s20, {{CType::S8(), "c"}});
    RtlControlFlowGraph body;
    body.pass = RtlPassKind::kRtl;
    body.sideband.max_regno = 76;
    RtlBasicBlock blk;
    blk.id = 0;
    blk.AddPatternOnly("(set (reg/v:SI 72) (reg:SI 4 a0))");
    RtlInsn call_insn;
    call_insn.canonical_pattern =
        "(set (reg:SI 2 v0) (call (mem:QI (symbol_ref:SI (\"ext_fusage\"))) (const_int 16)))";
    call_insn.has_explicit_call_fusage = true;
    call_insn.call_fusage = {MustParse("(use (reg:DI 73))")};
    blk.AddInsn(std::move(call_insn));
    body.rpo_blocks.push_back(std::move(blk));

    for (const auto& [tag, prof] : std::vector<std::pair<const char*, CompilationProfile>>{
             {"m3_el", o0_m3_el}, {"m3_eb", o0_m3_eb}}) {
      const RtlControlFlowGraph post = RunLiveForward(body, fn, prof);
      VerifyProductionAndAllChoicesLive(post, prof,
                                        absl::StrCat("pseudo_only_in_call_fusage_", tag));
      absl::StatusOr<ExpandFunctionEndPreImage> lifted = InvertExpandFunctionEnd(post, prof);
      ASSERT_TRUE(lifted.ok()) << tag << ": " << lifted.status();
      ASSERT_EQ(lifted->func_decl.Parameters().size(), 1u) << tag;
      EXPECT_EQ(lifted->func_decl.Parameters()[0].type.name, "s8") << tag;
      EXPECT_EQ(lifted->func_decl.Parameters()[0].type.record_type, nullptr) << tag;
    }
  }
}

// =============================================================================
// 5. `suppress_choice_blocks` + Explicit Non-Zero Assignment Override + Provenance
// =============================================================================

TEST_F(InvertExpandFunctionEndTest, SuppressChoiceBlocksHonorsExplicitNonZeroAssignments) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile o0{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};

  // Kind 1 suppression on `last_idx = 1`.
  {
    const RtlControlFlowGraph body =
        MakeSingleBlockBodyCfg({"(set (reg:SI 72) (const_int 42))"}, false, false, 73);
    const RtlControlFlowGraph post = RunLiveForward(body, MakeFn(CType::Void()), o2);
    ASSERT_EQ(post.rpo_blocks.size(), 2u);

    const StageStepOutput unsuppressed = InvertExpandFunctionEndWithChoices(post, o2, {});
    ASSERT_TRUE(unsuppressed.ok);
    ASSERT_EQ(unsuppressed.choice_points.size(), 1u);
    const uint64_t cid1 = unsuppressed.choice_points[0].choice_id;
    EXPECT_EQ(unsuppressed.cfg.rpo_blocks.size(), 1u);
    EXPECT_EQ(unsuppressed.output_block_to_input_blocks[0], absl::btree_set<size_t>({0u, 1u}));

    StageGuidance suppress_end;
    suppress_end.suppress_choice_blocks.insert(1);
    const StageStepOutput suppressed =
        InvertExpandFunctionEndWithChoices(post, o2, /*assignments=*/{}, suppress_end);
    ASSERT_TRUE(suppressed.ok);
    EXPECT_TRUE(suppressed.choice_points.empty());
    EXPECT_EQ(suppressed.cfg.rpo_blocks.size(), 1u);

    // Explicit non-zero assignment MUST override `suppress_choice_blocks`!
    StageAssignments explicit_alt1;
    explicit_alt1[cid1] = 1;
    const StageStepOutput overridden =
        InvertExpandFunctionEndWithChoices(post, o2, explicit_alt1, suppress_end);
    ASSERT_TRUE(overridden.ok);
    ASSERT_EQ(overridden.choice_points.size(), 1u);
    EXPECT_EQ(overridden.choice_points[0].choice_id, cid1);
    EXPECT_EQ(overridden.cfg.rpo_blocks.size(), 2u);
    EXPECT_EQ(overridden.output_block_to_input_blocks[1], absl::btree_set<size_t>({1u}));
  }

  // Kind 2 suppression on `last_idx - 1 = 0`.
  {
    const RtlControlFlowGraph body = MakeSingleBlockBodyCfg(
        {"(set (reg:SI 72) (const_int 1))", "(use (reg:SI 72))"}, false, false, 73);
    const RtlControlFlowGraph post = RunLiveForward(body, MakeFn(CType::Void()), o0);
    ASSERT_EQ(post.rpo_blocks.size(), 2u);

    const StageStepOutput unsuppressed = InvertExpandFunctionEndWithChoices(post, o0, {});
    ASSERT_TRUE(unsuppressed.ok);
    ASSERT_EQ(unsuppressed.choice_points.size(), 1u);
    const uint64_t cid2 = unsuppressed.choice_points[0].choice_id;
    EXPECT_EQ(unsuppressed.cfg.rpo_blocks[0].instructions.size(), 1u);

    StageGuidance suppress_use;
    suppress_use.suppress_choice_blocks.insert(0);
    const StageStepOutput suppressed =
        InvertExpandFunctionEndWithChoices(post, o0, /*assignments=*/{}, suppress_use);
    ASSERT_TRUE(suppressed.ok);
    EXPECT_TRUE(suppressed.choice_points.empty());
    EXPECT_EQ(suppressed.cfg.rpo_blocks[0].instructions.size(), 1u);

    // Explicit non-zero assignment MUST override `suppress_choice_blocks`!
    StageAssignments explicit_alt1;
    explicit_alt1[cid2] = 1;
    const StageStepOutput overridden =
        InvertExpandFunctionEndWithChoices(post, o0, explicit_alt1, suppress_use);
    ASSERT_TRUE(overridden.ok);
    EXPECT_EQ(overridden.cfg.rpo_blocks[0].instructions.size(), 2u);
  }
}

// =============================================================================
// 6. Negative / Out-of-Image Inputs & Minimal `ConflictWitness` Verification
// =============================================================================

TEST_F(InvertExpandFunctionEndTest, OutOfImageInputsFailWithMinimalConflictWitness) {
  const CompilationProfile o2{.optimize_level = 2, .c_flags = {"-O2", "-mips1"}};
  const CompilationProfile o0{.optimize_level = 0, .c_flags = {"-O0", "-mips1"}};
  const CompilationProfile o2_l64{.optimize_level = 2, .c_flags = {"-O2", "-mips3", "-mlong64"}};

  auto expect_blocks_conflict = [](const StageStepOutput& step,
                                   const absl::btree_set<size_t>& expected_blocks,
                                   std::string_view label) {
    EXPECT_FALSE(step.ok) << label;
    EXPECT_EQ(step.conflict.failing_stage, PipelineStage::kStage13Expand) << label;
    EXPECT_FALSE(step.conflict.is_global_conflict) << label;
    EXPECT_EQ(step.conflict.blamed_blocks, expected_blocks)
        << label << ": " << step.conflict.reason;
    EXPECT_FALSE(step.conflict.reason.empty()) << label;
  };

  // 6a. Empty CFG -> global conflict.
  {
    RtlControlFlowGraph empty;
    const StageStepOutput step = InvertExpandFunctionEndWithChoices(empty, o2, {});
    EXPECT_FALSE(step.ok);
    EXPECT_EQ(step.conflict.failing_stage, PipelineStage::kStage13Expand);
    EXPECT_TRUE(step.conflict.is_global_conflict);
    EXPECT_FALSE(InvertExpandFunctionEnd(empty, o2).ok());
  }

  // 6b. Missing `has_label` on `B_end`.
  {
    RtlControlFlowGraph cfg =
        MakeSingleBlockBodyCfg({"(set (reg:SI 72) (const_int 1))"}, /*has_label=*/false);
    expect_blocks_conflict(InvertExpandFunctionEndWithChoices(cfg, o2, {}), {0u},
                           "missing_has_label");
  }

  // 6c. `has_trailing_barrier` on `B_end`.
  {
    RtlControlFlowGraph cfg =
        MakeSingleBlockBodyCfg({}, /*has_label=*/true, /*has_trailing_barrier=*/true);
    expect_blocks_conflict(InvertExpandFunctionEndWithChoices(cfg, o2, {}), {0u},
                           "trailing_barrier_on_end");
  }

  // 6d. Wrong `B_end` instructions (1 insn, wrong dst reg, missing `/i`, missing `/v`,
  // `REG_NOTES`).
  for (const auto& [label, end_insns] :
       std::vector<std::pair<const char*, std::vector<std::string_view>>>{
           {"single_insn", {"(set (reg/i:SI 2 v0) (reg/v:SI 72))"}},
           {"wrong_dst_reg", {"(set (reg/i:SI 3 v1) (reg/v:SI 72))", "(use (reg/i:SI 3 v1))"}},
           {"missing_i_flag", {"(set (reg:SI 2 v0) (reg/v:SI 72))", "(use (reg/i:SI 2 v0))"}},
           {"missing_v_flag_on_72", {"(set (reg/i:SI 2 v0) (reg:SI 72))", "(use (reg/i:SI 2 v0))"}},
           {"reg_notes_on_end_insn",
            {"(set (reg/i:SI 2 v0) (reg/v:SI 72)) (expr_list:REG_DEAD (reg/v:SI 72) (nil))",
             "(use (reg/i:SI 2 v0))"}},
       }) {
    RtlControlFlowGraph cfg = MakeSingleBlockBodyCfg(end_insns, /*has_label=*/true);
    expect_blocks_conflict(InvertExpandFunctionEndWithChoices(cfg, o2, {}), {0u}, label);
  }

  // 6e. Wrong mode `SI` under `-mlong64` (expects `DI`) and `DI` under 32-bit (expects `SI`).
  {
    RtlControlFlowGraph si_struct_end = MakeSingleBlockBodyCfg(
        {"(set (reg/i:SI 2 v0) (reg/v:SI 72))", "(use (reg/i:SI 2 v0))"}, /*has_label=*/true);
    expect_blocks_conflict(InvertExpandFunctionEndWithChoices(si_struct_end, o2_l64, {}), {0u},
                           "si_under_mlong64");

    RtlControlFlowGraph di_struct_end = MakeSingleBlockBodyCfg(
        {"(set (reg/i:DI 2 v0) (reg/v:DI 72))", "(use (reg/i:DI 2 v0))"}, /*has_label=*/true);
    expect_blocks_conflict(InvertExpandFunctionEndWithChoices(di_struct_end, o2, {}), {0u},
                           "di_under_32bit");
  }

  // 6f. Missing `-O0` reg-72 USE for struct return (`N == 1` and `N == 2`).
  {
    RtlControlFlowGraph one_blk = MakeSingleBlockBodyCfg(
        {"(set (reg/i:SI 2 v0) (reg/v:SI 72))", "(use (reg/i:SI 2 v0))"}, /*has_label=*/true);
    expect_blocks_conflict(InvertExpandFunctionEndWithChoices(one_blk, o0, {}), {0u},
                           "o0_struct_ret_single_block");

    RtlControlFlowGraph two_blk;
    two_blk.pass = RtlPassKind::kRtl;
    two_blk.sideband.max_regno = 73;
    two_blk.rpo_blocks.resize(2);
    two_blk.rpo_blocks[0].id = 0;
    two_blk.rpo_blocks[0].AddPatternOnly("(set (reg/v:SI 72) (reg:SI 4 a0))");
    two_blk.rpo_blocks[0].successors = {1};
    two_blk.rpo_blocks[1].id = 1;
    two_blk.rpo_blocks[1].has_label = true;
    two_blk.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (reg/v:SI 72))");
    two_blk.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
    expect_blocks_conflict(InvertExpandFunctionEndWithChoices(two_blk, o0, {}), {0u, 1u},
                           "o0_struct_ret_missing_use_72");
  }

  // 6g. Non-canonical label token `L99`.
  {
    RtlControlFlowGraph cfg;
    cfg.pass = RtlPassKind::kRtl;
    cfg.rpo_blocks.resize(2);
    cfg.rpo_blocks[0].id = 0;
    cfg.rpo_blocks[0].AddPatternOnly("(set (pc) (label_ref L99))");
    cfg.rpo_blocks[0].has_trailing_barrier = true;
    cfg.rpo_blocks[0].successors = {1};
    cfg.rpo_blocks[1].id = 1;
    cfg.rpo_blocks[1].has_label = true;
    expect_blocks_conflict(InvertExpandFunctionEndWithChoices(cfg, o2, {}), {0u},
                           "non_canonical_L99");
  }

  // 6h. Malformed RTL & invalid `REG_NOTES` kind.
  {
    RtlControlFlowGraph bad_rtl;
    bad_rtl.pass = RtlPassKind::kRtl;
    bad_rtl.rpo_blocks.resize(2);
    bad_rtl.rpo_blocks[0].id = 0;
    bad_rtl.rpo_blocks[0].AddPatternOnly("(set (reg:SI 72) (broken");
    bad_rtl.rpo_blocks[0].successors = {1};
    bad_rtl.rpo_blocks[1].id = 1;
    bad_rtl.rpo_blocks[1].has_label = true;
    expect_blocks_conflict(InvertExpandFunctionEndWithChoices(bad_rtl, o2, {}), {0u},
                           "malformed_rtl");

    RtlControlFlowGraph bad_note;
    bad_note.pass = RtlPassKind::kRtl;
    bad_note.rpo_blocks.resize(2);
    bad_note.rpo_blocks[0].id = 0;
    bad_note.rpo_blocks[0].AddPatternOnly(
        "(set (reg:SI 72) (const_int 1)) (expr_list:SI (reg:SI 72) (nil))");
    bad_note.rpo_blocks[0].successors = {1};
    bad_note.rpo_blocks[1].id = 1;
    bad_note.rpo_blocks[1].has_label = true;
    expect_blocks_conflict(InvertExpandFunctionEndWithChoices(bad_note, o2, {}), {0u},
                           "invalid_reg_note_kind");
  }

  // 6i. Forged sticky `/u` flag on `B_end`'s reg 72 absent from `body_cfg`.
  {
    RtlControlFlowGraph forged;
    forged.pass = RtlPassKind::kRtl;
    forged.sideband.max_regno = 73;
    forged.rpo_blocks.resize(2);
    forged.rpo_blocks[0].id = 0;
    forged.rpo_blocks[0].AddPatternOnly("(set (reg/v:SI 72) (reg:SI 4 a0))");
    forged.rpo_blocks[0].successors = {1};
    forged.rpo_blocks[1].id = 1;
    forged.rpo_blocks[1].has_label = true;
    forged.rpo_blocks[1].AddPatternOnly("(set (reg/i:SI 2 v0) (reg/v/u:SI 72))");
    forged.rpo_blocks[1].AddPatternOnly("(use (reg/i:SI 2 v0))");
    expect_blocks_conflict(InvertExpandFunctionEndWithChoices(forged, o2, {}), {1u},
                           "forged_sticky_u_flag_on_72");
  }

  // 6j. Invalid negative sideband `pointer_regnos` and `/f` vs empty `pointer_regnos` mismatch
  //     -> global conflict.
  {
    RtlControlFlowGraph neg_ptr =
        MakeSingleBlockBodyCfg({}, /*has_label=*/true, /*has_trailing_barrier=*/false, 73, {-1});
    const StageStepOutput step_neg = InvertExpandFunctionEndWithChoices(neg_ptr, o2, {});
    EXPECT_FALSE(step_neg.ok);
    EXPECT_EQ(step_neg.conflict.failing_stage, PipelineStage::kStage13Expand);
    EXPECT_TRUE(step_neg.conflict.is_global_conflict);

    RtlControlFlowGraph missing_ptr_sideband;
    missing_ptr_sideband.pass = RtlPassKind::kRtl;
    missing_ptr_sideband.sideband.max_regno = 76;
    missing_ptr_sideband.rpo_blocks.resize(2);
    missing_ptr_sideband.rpo_blocks[0].id = 0;
    missing_ptr_sideband.rpo_blocks[0].AddPatternOnly("(set (reg/f:SI 75) (reg:SI 4 a0))");
    missing_ptr_sideband.rpo_blocks[0].successors = {1};
    missing_ptr_sideband.rpo_blocks[1].id = 1;
    missing_ptr_sideband.rpo_blocks[1].has_label = true;
    const StageStepOutput step_ptr =
        InvertExpandFunctionEndWithChoices(missing_ptr_sideband, o2, {});
    EXPECT_FALSE(step_ptr.ok);
    EXPECT_EQ(step_ptr.conflict.failing_stage, PipelineStage::kStage13Expand);
    EXPECT_TRUE(step_ptr.conflict.is_global_conflict);
  }
}

// =============================================================================
// 7. Full 4,928-Case Shared Corpus Live RightInverseVerifier Sweep (32 Shards)
// =============================================================================

class InvertExpandFunctionEndCorpusTest : public InvertExpandFunctionEndTest,
                                          public ::testing::WithParamInterface<RoundTripTestCase> {
};

TEST_P(InvertExpandFunctionEndCorpusTest, LiveRightInverseAndChoicesPassOnSharedCorpus) {
  const RoundTripTestCase& tc = GetParam();
  const absl::StatusOr<const FunctionCompilationTrace*> cached_trace =
      gcc_harness::GetCachedSharedCorpusTrace(tc.test_name);
  ASSERT_TRUE(cached_trace.ok()) << tc.test_name << ": " << cached_trace.status();
  const FunctionCompilationTrace& trace = **cached_trace;

  const SubfunctionBoundarySnapshot* snap = nullptr;
  for (const SubfunctionBoundarySnapshot& s : trace.subfunction_snapshots) {
    if (s.subfunction_id == SubfunctionId::kInstantiateVirtualRegs) {
      snap = &s;
      break;
    }
  }
  ASSERT_NE(snap, nullptr) << tc.test_name << ": missing kInstantiateVirtualRegs snapshot";

  const CompilationProfile profile{
      .optimize_level = snap->optimize_level,
      .c_flags = snap->c_flags,
      .gp_symbol_sizes = snap->gp_symbol_sizes,
  };
  const RtlControlFlowGraph& post_cfg = snap->pre_state;

  hooks->ApplyCompilationProfile(profile);
  const RightInverseResult res = verifier->VerifyExpandFunctionEndRightInverse(post_cfg);
  ASSERT_TRUE(res.matches) << tc.test_name << ": " << res.diff_detail;

  const StageStepOutput step = InvertExpandFunctionEndWithChoices(post_cfg, profile, {});
  ASSERT_TRUE(step.ok) << tc.test_name << ": " << step.conflict.reason;
  EXPECT_EQ(step.output_block_to_input_blocks.size(), step.cfg.rpo_blocks.size()) << tc.test_name;
  EXPECT_EQ(step.output_insn_to_input_insn.size(), step.cfg.rpo_blocks.size()) << tc.test_name;
  for (const ChoicePoint& cp : step.choice_points) {
    EXPECT_EQ(cp.stage, PipelineStage::kStage13Expand) << tc.test_name;
    EXPECT_EQ(ChoiceNamespace(cp.choice_id), kExpandFunctionEndChoiceNamespace) << tc.test_name;
    EXPECT_TRUE(cp.scope.hard_regs.empty()) << tc.test_name;
    EXPECT_GE(cp.num_alternatives, 2u) << tc.test_name;
  }
}

INSTANTIATE_TEST_SUITE_P(AllSharedCorpusCases, InvertExpandFunctionEndCorpusTest,
                         ::testing::ValuesIn(GetSharedRoundTripTestCases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

// =============================================================================
// 8. Blind Held-Out Checkpoint F3 Suite (20 Independent C89 Functions x 7 Profiles)
// =============================================================================

struct BlindEfeF3TestCase {
  const char* function_name;
  const char* c_source;
};

static const BlindEfeF3TestCase kBlindEfeF3TestCases[20] = {
    // 1. Empty void function: minimal expand_function_end with zero body insns.
    {"BlindEfeF3_EmptyVoid", R"C(
void BlindEfeF3_EmptyVoid(void) {
}
)C"},

    // 2. Straight-line fallthrough void (no return): ptr/volatile mutations + *p++ += SAVE_EXPR
    // USEs at -O0.
    {"BlindEfeF3_StraightLineFallthrough", R"C(
struct BlindEfeF3StraightState {
    u32 accum;
    u32 checksum;
    u32 last_word;
};

void BlindEfeF3_StraightLineFallthrough(
    struct BlindEfeF3StraightState *state,
    volatile u32 *mmio_reg,
    u32 seed,
    u32 mask) {
    u32 scratch[4];
    u32 *cursor;
    u32 mixed;
    u32 hw_val;

    hw_val = *mmio_reg;
    scratch[0] = seed ^ hw_val;
    scratch[1] = (seed + mask) ^ 0x5A3C961BU;
    scratch[2] = (hw_val >> 5) | (seed << 3);
    scratch[3] = mask ^ 0x0F0F0F0FU;

    cursor = scratch;
    *cursor++ += (mask & 0xFFFFU);
    *cursor++ ^= (seed >> 4);
    *cursor += scratch[0] + scratch[1];

    mixed = (scratch[0] ^ scratch[1]) + (scratch[2] ^ scratch[3]);
    state->accum = (state->accum + mixed) ^ mask;
    state->checksum = (state->checksum << 1) ^ (mixed >> 7);
    state->last_word = scratch[2];
    *mmio_reg = state->accum ^ state->checksum;
}
)C"},

    // 3. Non-leaf void ending with `if (cond) return;`: coalesced L_after_if + return_label.
    {"BlindEfeF3_VoidEndIfReturn", R"C(
struct BlindEfeF3Telemetry {
    u32 words[4];
    u32 status;
    u32 ticks;
};

extern u32 BlindEfeF3ExtScramble(u32 val, u32 salt);

void BlindEfeF3_VoidEndIfReturn(
    struct BlindEfeF3Telemetry *tel,
    volatile u32 *ctrl_reg,
    u32 cmd,
    u32 limit) {
    u32 idx;
    u32 bound;
    u32 acc;
    u32 cur;

    if (tel == 0 || ctrl_reg == 0) {
        return;
    }

    bound = (limit & 3U) + 1U;
    acc = tel->status ^ cmd;

    for (idx = 0U; idx < bound; idx = idx + 1U) {
        cur = tel->words[idx];
        cur = BlindEfeF3ExtScramble(cur ^ acc, idx + cmd);
        tel->words[idx] = cur;
        acc = (acc + (cur >> 3)) ^ (cur << 5);
    }

    tel->ticks = tel->ticks + bound;
    tel->status = acc;
    *ctrl_reg = acc ^ tel->ticks;

    if ((acc & 7U) == (cmd & 7U)) {
        return;
    }
}
)C"},

    // 4. Non-leaf void ending with if/else where then-branch returns early and else-branch falls
    // through.
    {"BlindEfeF3_VoidIfElseMixedExit", R"C(
struct BlindEfeF3Channel {
    s32 gain;
    u32 phase;
    u32 output;
    u32 flags;
};

extern s32 BlindEfeF3ExtClampGain(s32 raw_gain, u32 flags);

void BlindEfeF3_VoidIfElseMixedExit(
    struct BlindEfeF3Channel *ch,
    volatile u32 *dac_reg,
    u32 mode,
    s32 delta) {
    s32 next_gain;
    u32 base_phase;
    u32 scaled;

    if (ch == 0 || dac_reg == 0) {
        return;
    }

    base_phase = ch->phase + (mode << 4);
    next_gain = BlindEfeF3ExtClampGain((ch->gain & 0x0FFF) + (delta & 0x0FFF), ch->flags);
    ch->gain = next_gain;

    if ((mode & 1U) != 0U) {
        scaled = base_phase ^ (u32)(next_gain & 0xFFFF);
        if ((ch->flags & 4U) != 0U) {
            ch->output = scaled ^ 0xA5A50001U;
            *dac_reg = ch->output;
            return;
        }
        ch->phase = base_phase + 0x100U;
        ch->output = (scaled >> 2) + ch->phase;
        *dac_reg = ch->output;
        return;
    } else {
        scaled = (base_phase >> 3) ^ ((u32)(next_gain & 0xFFFF) << 2);
        ch->phase = base_phase ^ scaled;
        ch->flags = (ch->flags | 2U) ^ (mode & 8U);
        ch->output = scaled + (ch->flags << 1);
        *dac_reg = ch->output;
    }
}
)C"},

    // 5. Non-leaf void ending with 8-case jump-table switch targeting coalesced L_after_switch +
    // return_label.
    {"BlindEfeF3_VoidTrailingSwitch", R"C(
struct BlindEfeF3Dispatch {
    u32 regs[4];
    u32 irq_mask;
    u32 last_op;
};

extern u32 BlindEfeF3ExtParity(u32 x);

void BlindEfeF3_VoidTrailingSwitch(
    struct BlindEfeF3Dispatch *dev,
    volatile u32 *port,
    u32 opcode,
    u32 arg) {
    u32 val;
    u32 aux;

    if (dev == 0 || port == 0) {
        return;
    }

    val = dev->regs[0] ^ arg;
    aux = *port;
    dev->last_op = opcode;

    switch (opcode) {
    case 0U:
        dev->regs[0] = val + aux;
        *port = dev->regs[0];
        break;
    case 1U:
        dev->regs[1] = (val >> 4) ^ (aux << 2);
        dev->irq_mask = dev->irq_mask | 1U;
        break;
    case 2U:
        dev->regs[2] = BlindEfeF3ExtParity(val ^ aux);
        *port = dev->regs[2] ^ dev->irq_mask;
        break;
    case 3U:
        if ((aux & 1U) != 0U) {
            dev->regs[3] = val ^ 0x13579BDFU;
            return;
        }
        dev->regs[3] = val + 0x2468ACE0U;
        break;
    case 4U:
        dev->irq_mask = (dev->irq_mask ^ arg) & 0xFFFFU;
        dev->regs[0] = dev->regs[1] + dev->irq_mask;
        break;
    case 5U:
        break;
    case 6U:
        dev->regs[1] = BlindEfeF3ExtParity(dev->regs[2] + arg);
        dev->regs[2] = dev->regs[1] ^ aux;
        break;
    case 7U:
        *port = (dev->regs[0] ^ dev->regs[3]) + arg;
        dev->irq_mask = dev->irq_mask & 0xFF00U;
        break;
    default:
        break;
    }
}
)C"},

    // 6. Leaf void ending with do-while loop: conditional back-edge falling through directly to
    // return_label.
    {"BlindEfeF3_VoidTrailingDoWhile", R"C(
struct BlindEfeF3Ring {
    u32 slots[8];
    u32 head;
    u32 crc;
};

void BlindEfeF3_VoidTrailingDoWhile(
    struct BlindEfeF3Ring *ring,
    volatile u32 *status_reg,
    u32 count,
    u32 key) {
    u32 remaining;
    u32 pos;
    u32 acc;
    u32 sample;

    if (ring == 0 || status_reg == 0) {
        return;
    }

    remaining = (count & 7U) + 1U;
    pos = ring->head & 7U;
    acc = ring->crc ^ key;

    do {
        sample = ring->slots[pos] ^ (*status_reg & 0xFFFFU);
        if ((sample & 3U) == 3U) {
            acc = (acc >> 1) ^ 0xEDB88320U;
            pos = (pos + 1U) & 7U;
            remaining = remaining - 1U;
            continue;
        }
        acc = ((acc << 3) | (acc >> 29)) ^ sample;
        ring->slots[pos] = acc;
        pos = (pos + 1U) & 7U;
        ring->head = pos;
        ring->crc = acc;
        remaining = remaining - 1U;
    } while (remaining != 0U && (acc & 0xFFU) != 0xA5U);
}
)C"},

    // 7. Non-leaf void ending with while loop: NOTE_INSN_LOOP_END immediately before return_label.
    {"BlindEfeF3_VoidTrailingWhile", R"C(
struct BlindEfeF3Queue {
    u32 items[8];
    u32 total;
    u32 processed;
};

extern u32 BlindEfeF3ExtStepHash(u32 state, u32 input);

void BlindEfeF3_VoidTrailingWhile(
    struct BlindEfeF3Queue *q,
    volatile u32 *ack_reg,
    u32 max_steps,
    u32 seed) {
    u32 idx;
    u32 limit;
    u32 running;
    u32 cur;

    if (q == 0 || ack_reg == 0) {
        return;
    }

    limit = max_steps & 7U;
    idx = 0U;
    running = q->total ^ seed;

    while (idx < limit) {
        cur = q->items[idx];
        running = BlindEfeF3ExtStepHash(running, cur ^ idx);
        if ((running & 0x10U) != 0U) {
            q->items[idx] = running ^ cur;
            *ack_reg = running;
        } else {
            q->items[idx] = (running >> 2) + cur;
        }
        q->total = running;
        q->processed = q->processed + 1U;
        idx = idx + 1U;
    }
}
)C"},

    // 8. Leaf void with multiple `goto done;` + early `return;` + trailing user label `done: ;` at
    // function end.
    {"BlindEfeF3_VoidTrailingGotoLabel", R"C(
struct BlindEfeF3Packet {
    u32 payload[8];
    u32 header;
    u32 error_code;
};

void BlindEfeF3_VoidTrailingGotoLabel(
    struct BlindEfeF3Packet *pkt,
    volatile u32 *ctrl,
    u32 flags,
    u32 count) {
    u32 idx;
    u32 limit;
    u32 sum;
    u32 word;

    if (pkt == 0 || ctrl == 0) {
        return;
    }

    if ((flags & 0x8000U) != 0U) {
        pkt->error_code = 1U;
        goto done;
    }

    limit = count & 7U;
    sum = pkt->header ^ flags;

    for (idx = 0U; idx < limit; idx = idx + 1U) {
        word = pkt->payload[idx];
        if (word == 0xFFFFFFFFU) {
            pkt->error_code = idx + 2U;
            *ctrl = sum;
            goto done;
        }
        sum = (sum + word) ^ (word >> 6);
        pkt->payload[idx] = sum;
        if ((sum & 0xFFU) == 0U) {
            pkt->header = sum;
            goto done;
        }
    }

    pkt->header = sum ^ limit;
    pkt->error_code = 0U;
    *ctrl = pkt->header;

done:
    ;
}
)C"},

    // 9. Void with char/s8/u8/s16/u16 subword params + register locals + SAVE_EXPR: -O0
    // obey_regdecls tempreg USEs & -funsigned-char.
    {"BlindEfeF3_VoidSubwordParms", R"C(
struct BlindEfeF3SubwordOut {
    s32 signed_mix;
    u32 unsigned_mix;
    u16 crc16;
    u8 tag;
};

void BlindEfeF3_VoidSubwordParms(
    struct BlindEfeF3SubwordOut *out,
    char ch_arg,
    s8 delta8,
    u8 flags8,
    s16 bias16,
    u16 mask16) {
    register s32 reg_acc;
    register u32 reg_bits;
    u16 lanes[4];
    u16 *lane_ptr;
    s32 widened_ch;

    if (out == 0) {
        return;
    }

    widened_ch = (s32)ch_arg;
    reg_acc = widened_ch + (s32)delta8 + (s32)bias16;
    reg_bits = ((u32)flags8 << 8) | (u32)mask16;

    lanes[0] = (u16)(reg_bits & 0xFFFFU);
    lanes[1] = (u16)((reg_bits >> 4) & 0xFFFFU);
    lanes[2] = (u16)((u32)(reg_acc & 0xFFFF));
    lanes[3] = (u16)(((u32)mask16 ^ (u32)flags8) & 0xFFFFU);

    lane_ptr = lanes;
    *lane_ptr++ += (u16)flags8;
    *lane_ptr++ ^= mask16;
    *lane_ptr += lanes[0];

    if (reg_acc < 0) {
        reg_acc = -reg_acc;
    }

    out->signed_mix = reg_acc + (s32)delta8;
    out->unsigned_mix = reg_bits ^ ((u32)lanes[1] << 16) ^ (u32)lanes[2];
    out->crc16 = (u16)(((u32)lanes[0] + (u32)lanes[1] + (u32)lanes[2] + (u32)lanes[3]) & 0xFFFFU);
    out->tag = (u8)(((u32)flags8 ^ (u32)mask16 ^ (u32)(u8)ch_arg) & 0xFFU);
}
)C"},

    // 10. Non-leaf s32 return with multiple early returns inside nested loops, 6-case switch, and
    // extern calls.
    {"BlindEfeF3_IntMultiEarlyReturn", R"C(
struct BlindEfeF3Grid {
    s32 cells[8];
    u32 mask;
    s32 bias;
};

extern s32 BlindEfeF3ExtScore(s32 a, s32 b);
extern u32 BlindEfeF3ExtMixTag(u32 tag);

s32 BlindEfeF3_IntMultiEarlyReturn(
    const struct BlindEfeF3Grid *grid,
    u32 cmd,
    s32 rows,
    s32 target) {
    s32 r;
    s32 max_r;
    s32 inner;
    s32 acc;
    s32 val;
    s32 scored;
    u32 tag;

    if (grid == 0) {
        return -1;
    }

    max_r = rows & 7;
    if (max_r == 0) {
        return grid->bias & 0xFFFF;
    }

    acc = grid->bias & 0x0FFF;
    tag = grid->mask ^ cmd;

    for (r = 0; r < max_r; r = r + 1) {
        inner = 0;
        while (inner < 4) {
            val = grid->cells[(r + inner) & 7] & 0x0FFF;
            switch ((cmd + (u32)inner) & 7U) {
            case 0U:
                acc = acc + val;
                break;
            case 1U:
                acc = acc - (val >> 1);
                break;
            case 2U:
                scored = BlindEfeF3ExtScore(acc, val);
                if (scored > 30000 || scored < -30000) {
                    return scored;
                }
                acc = scored;
                break;
            case 3U:
                tag = BlindEfeF3ExtMixTag(tag ^ (u32)val);
                if ((tag & 0x1FU) == 0x15U) {
                    return (s32)(tag & 0x7FFFU);
                }
                break;
            case 4U:
                acc = (acc & 0x7FFF) + (s32)(tag & 0xFFU);
                break;
            case 5U:
                if (val == (target & 0x0FFF)) {
                    return (r * 16) + inner + acc;
                }
                acc = acc ^ (val & 0xFF);
                break;
            default:
                acc = ((acc & 0x7FFF) >> 1) + (val & 0x3F);
                break;
            }
            if (acc == target) {
                return acc + r;
            }
            inner = inner + 1;
        }
        if ((tag & 3U) == 2U && acc < 0) {
            return acc - inner;
        }
    }

    return BlindEfeF3ExtScore(acc & 0x7FFF, (s32)(tag & 0x7FFFU));
}
)C"},

    // 11. Non-leaf s64 64-bit return (DImode) with variable shifts, 64-bit extern call, and
    // conditional early returns.
    {"BlindEfeF3_Int64ShiftsEarlyReturn", R"C(
struct BlindEfeF3WideData {
    u64 lanes[4];
    s64 offset;
};

extern u64 BlindEfeF3ExtMix64(u64 a, u64 b);

s64 BlindEfeF3_Int64ShiftsEarlyReturn(
    const struct BlindEfeF3WideData *data,
    u64 seed,
    u32 shift_amt,
    s32 rounds) {
    u64 acc;
    u64 cur;
    u64 hi_const;
    u32 sh;
    u32 inv_sh;
    s32 i;
    s32 limit;

    hi_const = (((u64)0x9E3779B9U) << 32) | (u64)0x7F4A7C15U;

    if (data == 0) {
        return (s64)(seed ^ hi_const);
    }

    sh = (shift_amt & 31U) + 1U;
    inv_sh = 64U - sh;
    acc = seed ^ (u64)data->offset;

    if (rounds <= 0) {
        acc = ((acc << sh) | (acc >> inv_sh)) + hi_const;
        return (s64)acc;
    }

    limit = rounds & 7;
    if (limit == 0) {
        limit = 4;
    }

    for (i = 0; i < limit; i = i + 1) {
        cur = data->lanes[i & 3];
        acc = acc + ((cur << sh) ^ (cur >> inv_sh));
        acc = BlindEfeF3ExtMix64(acc, hi_const ^ (u64)(u32)i);
        if ((acc & (u64)0x3FU) == (u64)0x2AU) {
            return (s64)(acc ^ cur);
        }
        sh = ((sh + 5U) & 31U) + 1U;
        inv_sh = 64U - sh;
    }

    if ((shift_amt & 0x80U) != 0U) {
        return (s64)(acc >> 1);
    }

    return (s64)(acc + (u64)data->offset);
}
)C"},

    // 12. Non-leaf f32 FP return (SFmode, $f0) with FP-leading params ($f12/$f14), branches, extern
    // call, and loop.
    {"BlindEfeF3_FloatBranchLoopCall", R"C(
struct BlindEfeF3Coeff4 {
    f32 weights[4];
    f32 floor_val;
    f32 ceil_val;
};

extern f32 BlindEfeF3ExtFilterF32(f32 x, f32 gain);

f32 BlindEfeF3_FloatBranchLoopCall(
    f32 start,
    f32 gain,
    s32 steps,
    const struct BlindEfeF3Coeff4 *cfg) {
    f32 acc;
    f32 w;
    f32 denom;
    s32 i;
    s32 limit;

    if (cfg == 0) {
        return start * gain;
    }

    acc = start;
    if (acc < cfg->floor_val) {
        return cfg->floor_val + (gain * 0.5f);
    }

    limit = steps & 7;
    for (i = 0; i < limit; i = i + 1) {
        w = cfg->weights[i & 3];
        acc = BlindEfeF3ExtFilterF32(acc + w, gain);
        if (acc > cfg->ceil_val) {
            return cfg->ceil_val;
        }
        if (acc < cfg->floor_val) {
            denom = (gain * gain) + 1.0f;
            acc = (acc + cfg->floor_val) / denom;
        } else {
            acc = (acc * 0.875f) + (w * 0.125f);
        }
    }

    if (acc < 0.0f) {
        return -acc;
    }

    return acc + (gain * 0.25f);
}
)C"},

    // 13. Non-leaf f64 FP return (DFmode, $f0/$f1) with GP-leading + aligned f64 params, branches,
    // extern call, and loop.
    {"BlindEfeF3_DoubleBranchLoopCall", R"C(
struct BlindEfeF3Spline {
    f64 knots[4];
    f64 scale;
};

extern f64 BlindEfeF3ExtStepF64(f64 v, f64 dt);

f64 BlindEfeF3_DoubleBranchLoopCall(
    s32 mode,
    f64 base,
    f64 step,
    const struct BlindEfeF3Spline *sp) {
    f64 cur;
    f64 k;
    f64 norm;
    s32 i;
    s32 count;

    if (sp == 0) {
        return base + step;
    }

    cur = base * sp->scale;
    if ((mode & 1) != 0) {
        if (cur > 100.0) {
            return cur * 0.5;
        }
    }

    count = (s32)(((u32)mode >> 1) & 7U);
    for (i = 0; i < count; i = i + 1) {
        k = sp->knots[i & 3];
        cur = BlindEfeF3ExtStepF64(cur + k, step);
        if ((mode & 16) != 0 && cur < -50.0) {
            return cur - k;
        }
        norm = (cur * cur) + 4.0;
        cur = cur + ((step * k) / norm);
    }

    if ((mode & 32) != 0) {
        return (cur * 0.25) - step;
    }

    return cur + sp->scale;
}
)C"},

    // 14. Leaf s8 subword return with char/s8/u8/s16/u16 subword params and register locals (-O0
    // expand_end_bindings vs expand_function_end USE boundary).
    {"BlindEfeF3_SubwordReturnRegLocals", R"C(
s8 BlindEfeF3_SubwordReturnRegLocals(
    char tag_ch,
    s8 lo_s8,
    u8 hi_u8,
    s16 gain_s16,
    u16 mask_u16) {
    register s32 acc;
    register u16 bits;
    s32 i;
    s32 rounds;

    acc = (s32)tag_ch + (s32)lo_s8 + ((s32)gain_s16 / 16);
    bits = (u16)(((u32)hi_u8 << 3) ^ (u32)mask_u16);

    if ((u32)bits == 0U) {
        return lo_s8;
    }

    rounds = (s32)((u32)hi_u8 & 7U) + 1;
    for (i = 0; i < rounds; i = i + 1) {
        if (((u32)bits & 1U) != 0U) {
            acc = acc + (s32)((u32)bits & 0x1FU);
            bits = (u16)(((u32)bits >> 1) ^ 0xA001U);
        } else {
            acc = acc - (i + 1);
            bits = (u16)((u32)bits >> 1);
        }
        if (acc > 120) {
            return (s8)120;
        }
        if (acc < -120) {
            return (s8)-120;
        }
    }

    if (((u32)mask_u16 & 0x8000U) != 0U) {
        acc = -acc;
    }

    if (acc > 127) {
        acc = 127;
    } else if (acc < -128) {
        acc = -128;
    }

    return (s8)acc;
}
)C"},

    // 15. Leaf pointer return (struct Node*) with volatile accesses and register parameters
    // (register s32, register u16).
    {"BlindEfeF3_PtrReturnVolatileRegParms", R"C(
struct BlindEfeF3Node {
    struct BlindEfeF3Node *next;
    u32 id;
    s32 weight;
    u16 tag;
};

struct BlindEfeF3Node *BlindEfeF3_PtrReturnVolatileRegParms(
    struct BlindEfeF3Node *head,
    volatile u32 *hw_status,
    register s32 min_weight,
    register u16 want_tag) {
    struct BlindEfeF3Node *cur;
    struct BlindEfeF3Node *best;
    u32 steps;
    u32 status;

    if (head == 0 || hw_status == 0) {
        return 0;
    }

    cur = head;
    best = 0;
    steps = 0U;

    while (cur != 0 && steps < 8U) {
        status = *hw_status;
        if ((status & 1U) != 0U && cur->tag == want_tag) {
            return cur;
        }
        if (cur->weight >= min_weight) {
            if (best == 0 || cur->weight > best->weight) {
                best = cur;
            }
            if ((cur->id ^ status) == (u32)want_tag) {
                *hw_status = cur->id;
                return cur;
            }
        }
        cur = cur->next;
        steps = steps + 1U;
    }

    if (best != 0) {
        *hw_status = best->id ^ (u32)want_tag;
        return best;
    }

    return head;
}
)C"},

    // 16. 3-byte BLKmode struct return with s8/u8 params + 3-byte struct param by value (-O0
    // function_result_decl + tempreg + move_block_from_reg ordering).
    {"BlindEfeF3_SmallStructRgbByVal", R"C(
struct BlindEfeF3Rgb3 {
    u8 r;
    u8 g;
    u8 b;
};

struct BlindEfeF3Rgb3 BlindEfeF3_SmallStructRgbByVal(
    struct BlindEfeF3Rgb3 base_col,
    s8 dr,
    u8 dg,
    s8 db,
    u8 mode) {
    register s32 tmp_r;
    register s32 tmp_g;
    register s32 tmp_b;
    struct BlindEfeF3Rgb3 out;

    if (((u32)mode & 1U) != 0U) {
        out.r = base_col.b;
        out.g = base_col.g;
        out.b = base_col.r;
        return out;
    }

    tmp_r = (s32)base_col.r + (s32)dr;
    tmp_g = (s32)base_col.g + (s32)dg;
    tmp_b = (s32)base_col.b + (s32)db;

    if (tmp_r < 0) {
        tmp_r = 0;
    } else if (tmp_r > 255) {
        tmp_r = 255;
    }

    if (tmp_g > 255) {
        tmp_g = 255;
    }

    if (tmp_b < 0) {
        tmp_b = 0;
    } else if (tmp_b > 255) {
        tmp_b = 255;
    }

    out.r = (u8)tmp_r;
    out.g = (u8)tmp_g;
    out.b = (u8)tmp_b;

    if (((u32)mode & 2U) != 0U) {
        return base_col;
    }

    return out;
}
)C"},

    // 17. Non-leaf 8-byte struct return with while loop, multiple early returns, and `if (c) return
    // alt;` falling through to `return acc;`.
    {"BlindEfeF3_Struct8WhileEarlyReturn", R"C(
struct BlindEfeF3Pair8 {
    u32 hi;
    u32 lo;
};

extern u32 BlindEfeF3ExtAdvance(u32 a, u32 b);

struct BlindEfeF3Pair8 BlindEfeF3_Struct8WhileEarlyReturn(
    u32 init_hi,
    u32 init_lo,
    u32 count,
    u32 flags) {
    struct BlindEfeF3Pair8 acc;
    struct BlindEfeF3Pair8 alt;
    u32 remaining;
    u32 step;

    acc.hi = init_hi;
    acc.lo = init_lo;
    alt.hi = init_lo ^ 0x55AA55AAU;
    alt.lo = init_hi ^ 0xAA55AA55U;

    if ((flags & 1U) != 0U) {
        return alt;
    }

    remaining = count & 7U;
    while (remaining != 0U) {
        step = BlindEfeF3ExtAdvance(acc.hi, acc.lo ^ remaining);
        acc.hi = acc.lo ^ step;
        acc.lo = (acc.lo + step) ^ (flags << 2);
        if ((acc.hi & 0xFFU) == 0x7EU) {
            return acc;
        }
        if ((acc.lo & 0xFFU) == 0xE7U) {
            alt.hi = acc.hi ^ alt.lo;
            alt.lo = acc.lo + remaining;
            return alt;
        }
        remaining = remaining - 1U;
    }

    if ((flags & 2U) != 0U) {
        return alt;
    }

    return acc;
}
)C"},

    // 18. Non-leaf 20-byte BLKmode Vec5 struct return with if/else, struct-returning helper call,
    // volatile read, early return, and `goto done; done: return result;`.
    {"BlindEfeF3_Struct20BlkCallVolatile", R"C(
struct BlindEfeF3Vec5 {
    s32 v[5];
};

extern struct BlindEfeF3Vec5 BlindEfeF3ExtFetchVec5(u32 id, s32 scale);

struct BlindEfeF3Vec5 BlindEfeF3_Struct20BlkCallVolatile(
    const struct BlindEfeF3Vec5 *src,
    volatile u32 *mmio_in,
    u32 selector,
    s32 bias) {
    struct BlindEfeF3Vec5 fetched;
    struct BlindEfeF3Vec5 result;
    u32 hw;
    s32 clamped_bias;
    s32 i;

    clamped_bias = bias & 0x0FFF;
    for (i = 0; i < 5; i = i + 1) {
        result.v[i] = clamped_bias + i;
    }

    if (src == 0 || mmio_in == 0) {
        return result;
    }

    hw = *mmio_in;
    fetched = BlindEfeF3ExtFetchVec5(selector ^ hw, clamped_bias);

    if ((selector & 1U) != 0U) {
        for (i = 0; i < 5; i = i + 1) {
            result.v[i] = (fetched.v[i] & 0xFFFF) + (src->v[i] & 0xFFFF);
        }
        if ((hw & 4U) != 0U) {
            return result;
        }
        goto done;
    } else {
        for (i = 0; i < 5; i = i + 1) {
            result.v[i] = (fetched.v[i] & 0xFFFF) - (src->v[i] & 0xFFFF) + clamped_bias;
        }
        if ((hw & 8U) != 0U) {
            return fetched;
        }
    }

    result.v[0] = result.v[0] ^ (s32)(hw & 0xFFU);

done:
    return result;
}
)C"},

    // 19. Leaf 4-byte SImode union return (PCC struct return via hidden $a0) with 6-case switch,
    // s16 param, early return, and `goto finish; finish: return out;`.
    {"BlindEfeF3_Union4SwitchSubword", R"C(
union BlindEfeF3Word4 {
    s32 as_s32;
    u32 as_u32;
    f32 as_f32;
    u8 bytes[4];
};

union BlindEfeF3Word4 BlindEfeF3_Union4SwitchSubword(
    u32 raw_word,
    s16 ctrl_s16,
    u32 mode) {
    union BlindEfeF3Word4 out;
    union BlindEfeF3Word4 alt;
    u32 uctrl;

    out.as_u32 = raw_word;
    alt.as_u32 = raw_word ^ 0xA5A55A5AU;
    uctrl = (u32)(ctrl_s16 & 0xFFFF);

    if (ctrl_s16 < 0 && (mode & 0x80U) != 0U) {
        alt.as_u32 = alt.as_u32 + uctrl;
        return alt;
    }

    switch (mode & 7U) {
    case 0U:
        out.as_u32 = (raw_word << 3) ^ uctrl;
        break;
    case 1U:
        out.as_s32 = (s32)ctrl_s16 * 17;
        goto finish;
    case 2U:
        out.as_f32 = (f32)ctrl_s16 * 0.25f;
        goto finish;
    case 3U:
        out.bytes[0] = (u8)(raw_word & 0xFFU);
        out.bytes[1] = (u8)((raw_word >> 8) & 0xFFU);
        out.bytes[2] = (u8)(uctrl & 0xFFU);
        out.bytes[3] = (u8)((uctrl >> 8) & 0xFFU);
        break;
    case 4U:
        out.as_u32 = (raw_word >> 5) | (uctrl << 16);
        goto finish;
    case 5U:
        alt.as_s32 = (s32)ctrl_s16 + 1024;
        return alt;
    default:
        out.as_u32 = raw_word ^ (uctrl | (uctrl << 16));
        break;
    }

    out.as_u32 = out.as_u32 ^ (mode & 0xFFU);

finish:
    return out;
}
)C"},

    // 20. Dense N64-style multi-feature kernel: 16-byte Mat2x2 struct return, s8/s16 params,
    // register locals, switch, nested loops, u64/f32/f64 math, volatile MMIO, extern call, early
    // returns, and trailing goto finish.
    {"BlindEfeF3_DenseN64StructKernel", R"C(
struct BlindEfeF3Mat2x2 {
    f32 m00;
    f32 m01;
    f32 m10;
    f32 m11;
};

struct BlindEfeF3TransformCfg {
    f32 coeffs[4];
    u64 nonce;
    u32 flags;
};

extern f32 BlindEfeF3ExtKernelStep(f32 x, u32 tag);

struct BlindEfeF3Mat2x2 BlindEfeF3_DenseN64StructKernel(
    const struct BlindEfeF3TransformCfg *cfg,
    volatile u32 *vi_status,
    s8 axis_mode,
    s16 damp_q8,
    u32 iters) {
    register s32 outer_i;
    register u32 bit_state;
    struct BlindEfeF3Mat2x2 mat;
    u64 wide_hash;
    f64 accum_d;
    f32 damp_f;
    f32 step_v;
    u32 hw_word;
    s32 outer_lim;
    s32 inner_j;

    mat.m00 = 1.0f;
    mat.m01 = 0.0f;
    mat.m10 = 0.0f;
    mat.m11 = 1.0f;

    if (cfg == 0 || vi_status == 0) {
        return mat;
    }

    hw_word = *vi_status;
    bit_state = cfg->flags ^ hw_word ^ (u32)(damp_q8 & 0xFFFF);
    wide_hash = cfg->nonce ^ ((((u64)hw_word) << 32) | (u64)bit_state);
    damp_f = (f32)damp_q8 * 0.00390625f;
    accum_d = (f64)damp_f + 1.0;

    if ((bit_state & 0x80000000U) != 0U) {
        mat.m00 = cfg->coeffs[0] * damp_f;
        mat.m11 = cfg->coeffs[3] * damp_f;
        return mat;
    }

    outer_lim = (s32)(iters & 3U) + 1;
    for (outer_i = 0; outer_i < outer_lim; outer_i = outer_i + 1) {
        inner_j = 0;
        while (inner_j < 3) {
            wide_hash = (wide_hash << 7) ^ (wide_hash >> 5) ^ (u64)(u32)(outer_i + inner_j + 1);
            bit_state = bit_state ^ (u32)(wide_hash & (u64)0xFFFFFFFFU);
            step_v = BlindEfeF3ExtKernelStep(cfg->coeffs[(outer_i + inner_j) & 3] + damp_f, bit_state);

            switch (((u32)(axis_mode & 7) + (u32)inner_j) & 7U) {
            case 0U:
                mat.m00 = mat.m00 + (step_v * 0.25f);
                accum_d = accum_d + ((f64)step_v * 0.125);
                break;
            case 1U:
                mat.m01 = mat.m01 - (step_v * 0.125f);
                break;
            case 2U:
                mat.m10 = mat.m10 + (step_v * 0.5f);
                if ((bit_state & 0x1FU) == 0x0BU) {
                    mat.m11 = (f32)accum_d;
                    return mat;
                }
                break;
            case 3U:
                mat.m11 = (mat.m11 * 0.75f) + (step_v * 0.25f);
                break;
            case 4U:
                mat.m00 = mat.m00 + (mat.m01 * 0.5f);
                mat.m10 = mat.m10 - (mat.m11 * 0.25f);
                accum_d = (accum_d * 0.5) + 0.5;
                break;
            case 5U:
                if (accum_d > 50.0) {
                    goto finish;
                }
                mat.m01 = mat.m01 + damp_f;
                break;
            default:
                mat.m11 = mat.m11 + (f32)(accum_d * 0.0625);
                break;
            }
            inner_j = inner_j + 1;
        }
    }

    mat.m00 = mat.m00 + (f32)(accum_d * 0.125);
    mat.m11 = mat.m11 - ((f32)(u32)(wide_hash & (u64)0xFFU) * 0.00390625f);

finish:
    return mat;
}
)C"},
};

const std::vector<RoundTripTestCase>& GetBlindHeldOutEfeF3Cases() {
  static const auto* const k_expanded = []() {
    const auto& profiles = GetRoundTripCompilerFlagProfiles();
    auto* expanded = new std::vector<RoundTripTestCase>();
    expanded->reserve(std::size(kBlindEfeF3TestCases) * profiles.size());
    for (const BlindEfeF3TestCase& base : kBlindEfeF3TestCases) {
      for (const RoundTripCompilerFlagProfile& prof : profiles) {
        RoundTripTestCase tc;
        tc.test_name = absl::StrCat(base.function_name, "_", prof.suffix);
        tc.function_name = base.function_name;
        tc.original_c = base.c_source;
        tc.options.c_flags = prof.c_flags;
        expanded->push_back(std::move(tc));
      }
    }
    return expanded;
  }();
  return *k_expanded;
}

class InvertExpandFunctionEndBlindHeldOutF3Test
    : public InvertExpandFunctionEndTest,
      public ::testing::WithParamInterface<RoundTripTestCase> {
 protected:
  static void ExpectForwardModelLiveParity(const ExpandFunctionEndPreImage& preimage,
                                           const CompilationProfile& profile,
                                           std::string_view label) {
    const RtlControlFlowGraph live_post =
        RunLiveForward(preimage.body_cfg, preimage.func_decl, profile, preimage.save_expr_regnos,
                       preimage.save_expr_birth_insn_index);
    const expand_function_end_model::ExpandFunctionEndPassResult model_res =
        expand_function_end_model::RunExpandFunctionEndPass(preimage.body_cfg, preimage.func_decl,
                                                            profile, preimage.save_expr_regnos,
                                                            preimage.save_expr_birth_insn_index);
    ASSERT_TRUE(model_res.ok) << label << " [fwd_model ok]: " << model_res.error_detail;
    const RtlCfgPassComparison cmp = model_res.post_cfg.CompareAgainst(live_post);
    EXPECT_TRUE(cmp.MatchesExactly()) << label << " [fwd_model rtl]: " << cmp.mismatch_detail;
    ASSERT_EQ(model_res.post_cfg.rpo_blocks.size(), live_post.rpo_blocks.size())
        << label << " [fwd_model block_count]";
    for (size_t b = 0; b < live_post.rpo_blocks.size(); ++b) {
      EXPECT_EQ(model_res.post_cfg.rpo_blocks[b].has_label, live_post.rpo_blocks[b].has_label)
          << label << " [fwd_model has_label B" << b << "]";
      EXPECT_EQ(model_res.post_cfg.rpo_blocks[b].has_trailing_barrier,
                live_post.rpo_blocks[b].has_trailing_barrier)
          << label << " [fwd_model barrier B" << b << "]";
      EXPECT_EQ(model_res.post_cfg.rpo_blocks[b].addr_vec_targets,
                live_post.rpo_blocks[b].addr_vec_targets)
          << label << " [fwd_model addr_vec B" << b << "]";
    }
    EXPECT_EQ(model_res.post_cfg.sideband.max_regno, live_post.sideband.max_regno)
        << label << " [fwd_model max_regno]";
    EXPECT_EQ(model_res.post_cfg.sideband.pointer_regnos, live_post.sideband.pointer_regnos)
        << label << " [fwd_model pointer_regnos]";
    EXPECT_EQ(model_res.post_cfg.sideband.is_variadic, live_post.sideband.is_variadic)
        << label << " [fwd_model is_variadic]";
    EXPECT_EQ(model_res.post_cfg.sideband.returns_aggregate_in_memory,
              live_post.sideband.returns_aggregate_in_memory)
        << label << " [fwd_model returns_agg]";
  }
};

TEST_P(InvertExpandFunctionEndBlindHeldOutF3Test,
       BlindHeldOutF3LiveRightInverseAllChoicesAndForwardModelParity) {
  const RoundTripTestCase& tc = GetParam();
  const SubfunctionBoundarySnapshot captured =
      hooks->CaptureSubfunctionBoundary(SubfunctionId::kInstantiateVirtualRegs, tc);
  ASSERT_EQ(captured.subfunction_id, SubfunctionId::kInstantiateVirtualRegs)
      << tc.test_name << ": missing kInstantiateVirtualRegs snapshot";
  ASSERT_FALSE(captured.pre_state.rpo_blocks.empty())
      << tc.test_name << ": empty pre_state (cc1 compile failure?)";

  const CompilationProfile profile{
      .optimize_level = captured.optimize_level,
      .c_flags = captured.c_flags,
      .gp_symbol_sizes = captured.gp_symbol_sizes,
  };
  const RtlControlFlowGraph& post_cfg = captured.pre_state;

  // (a) Production live `RightInverseVerifier::VerifyExpandFunctionEndRightInverse`.
  hooks->ApplyCompilationProfile(profile);
  const RightInverseResult prod_res = verifier->VerifyExpandFunctionEndRightInverse(post_cfg);
  EXPECT_TRUE(prod_res.matches) << tc.test_name << " [prod_ri]: " << prod_res.diff_detail;

  // (b) `InvertExpandFunctionEndWithChoices` default + provenance + live replay + forward model
  //     live parity + ALL choice alternatives live replay & model parity.
  ExpandFunctionEndPreImage base_pre;
  const StageStepOutput base = InvertExpandFunctionEndWithChoices(
      post_cfg, profile, /*assignments=*/{}, /*guidance=*/{}, &base_pre);
  EXPECT_TRUE(base.ok) << tc.test_name << " [choices_default]: " << base.conflict.reason;

  size_t total_choice_alts = 0;
  if (base.ok) {
    EXPECT_EQ(base.output_block_to_input_blocks.size(), base.cfg.rpo_blocks.size())
        << tc.test_name << " [block_prov]";
    EXPECT_EQ(base.output_insn_to_input_insn.size(), base.cfg.rpo_blocks.size())
        << tc.test_name << " [insn_prov]";
    for (size_t b = 0; b < base.cfg.rpo_blocks.size(); ++b) {
      EXPECT_EQ(base.output_insn_to_input_insn[b].size(),
                base.cfg.rpo_blocks[b].instructions.size())
          << tc.test_name << " [insn_prov B" << b << "]";
    }
    VerifyPreimageLive(base_pre, post_cfg, profile, absl::StrCat(tc.test_name, " [default]"));
    ExpectForwardModelLiveParity(base_pre, profile, absl::StrCat(tc.test_name, " [default]"));

    for (const ChoicePoint& cp : base.choice_points) {
      EXPECT_EQ(cp.stage, PipelineStage::kStage13Expand)
          << tc.test_name << " [cp_stage] " << cp.debug_label;
      EXPECT_EQ(ChoiceNamespace(cp.choice_id), kExpandFunctionEndChoiceNamespace)
          << tc.test_name << " [cp_ns] " << cp.debug_label;
      EXPECT_TRUE(cp.scope.hard_regs.empty())
          << tc.test_name << " [cp_hard_regs] " << cp.debug_label;
      EXPECT_GE(cp.num_alternatives, 2u) << tc.test_name << " [cp_num_alts] " << cp.debug_label;
      total_choice_alts += cp.num_alternatives;
      std::vector<RtlControlFlowGraph> alt_cfgs;
      std::vector<ChoiceScope> alt_scopes;
      for (size_t alt = 0; alt < cp.num_alternatives; ++alt) {
        StageAssignments assign;
        assign[cp.choice_id] = alt;
        ExpandFunctionEndPreImage alt_pre;
        const StageStepOutput step = InvertExpandFunctionEndWithChoices(post_cfg, profile, assign,
                                                                        /*guidance=*/{}, &alt_pre);
        EXPECT_TRUE(step.ok) << tc.test_name << " [cp_alt] " << cp.debug_label << " alt=" << alt
                             << ": " << step.conflict.reason;
        if (step.ok) {
          bool saw_same_choice_id = false;
          ChoiceScope alt_scope;
          for (const ChoicePoint& alt_cp : step.choice_points) {
            if (alt_cp.choice_id == cp.choice_id) {
              saw_same_choice_id = true;
              EXPECT_EQ(alt_cp.num_alternatives, cp.num_alternatives)
                  << tc.test_name << " " << cp.debug_label << " alt=" << alt;
              EXPECT_TRUE(alt_cp.scope.hard_regs.empty());
              alt_scope = alt_cp.scope;
            }
          }
          EXPECT_TRUE(saw_same_choice_id)
              << tc.test_name << " choice_id must stay invariant across alt=" << alt;
          alt_cfgs.push_back(step.cfg);
          alt_scopes.push_back(std::move(alt_scope));
          const std::string alt_label =
              absl::StrCat(tc.test_name, " ", cp.debug_label, " alt=", alt);
          VerifyPreimageLive(alt_pre, post_cfg, profile, alt_label);
          ExpectForwardModelLiveParity(alt_pre, profile, alt_label);
        }
      }
      ExpectPairwiseChoiceScopeCoverage(alt_cfgs, alt_scopes,
                                        absl::StrCat(tc.test_name, " ", cp.debug_label));
    }
  }

  RecordProperty("opt_level", profile.optimize_level);
  RecordProperty("post_blocks", static_cast<int>(post_cfg.rpo_blocks.size()));
  RecordProperty("choice_points", static_cast<int>(base.choice_points.size()));
  RecordProperty("choice_alternatives_total", static_cast<int>(total_choice_alts));
}

INSTANTIATE_TEST_SUITE_P(BlindEfeF3HeldOut20, InvertExpandFunctionEndBlindHeldOutF3Test,
                         ::testing::ValuesIn(GetBlindHeldOutEfeF3Cases()),
                         [](const ::testing::TestParamInfo<RoundTripTestCase>& info) {
                           return info.param.test_name;
                         });

}  // namespace
}  // namespace rom_nom_nom::lifter
