#include "lifter/invert_expand_function_end.h"

#include <cstddef>
#include <cstdint>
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
    return out;
  }
};

class FixedPreimageExpandFunctionEndInverseProvider final : public SubfunctionInverseProvider {
 public:
  FixedPreimageExpandFunctionEndInverseProvider(RtlControlFlowGraph body_cfg,
                                                FunctionDeclaration func_decl)
      : body_cfg_(std::move(body_cfg)), func_decl_(std::move(func_decl)) {}

  absl::StatusOr<ExpandFunctionEndInput> InvertExpandFunctionEnd(
      const RtlControlFlowGraph& /*x*/) const override {
    ExpandFunctionEndInput out;
    out.body_cfg = body_cfg_;
    out.func_decl = func_decl_.Clone();
    return out;
  }

  absl::StatusOr<ExpandFunctionEndInput> InvertExpandFunctionEnd(
      const RtlControlFlowGraph& x, const CompilationProfile& /*profile*/) const override {
    return InvertExpandFunctionEnd(x);
  }

 private:
  RtlControlFlowGraph body_cfg_;
  FunctionDeclaration func_decl_;
};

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
                                            const CompilationProfile& profile) {
    hooks->ApplyCompilationProfile(profile);
    return hooks->RunExpandFunctionEnd(*ctx, body_cfg, func_decl);
  }

  static void VerifyPreimageLive(const ExpandFunctionEndPreImage& preimage,
                                 const RtlControlFlowGraph& expected_post_cfg,
                                 const CompilationProfile& profile, std::string_view label) {
    hooks->ApplyCompilationProfile(profile);
    FixedPreimageExpandFunctionEndInverseProvider fixed(preimage.body_cfg,
                                                        preimage.func_decl.Clone());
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
      for (size_t alt = 0; alt < cp.num_alternatives; ++alt) {
        StageAssignments assign;
        assign[cp.choice_id] = alt;
        ExpandFunctionEndPreImage alt_pre;
        const StageStepOutput step = InvertExpandFunctionEndWithChoices(post_cfg, profile, assign,
                                                                        /*guidance=*/{}, &alt_pre);
        ASSERT_TRUE(step.ok) << label << " " << cp.debug_label << " alt=" << alt << ": "
                             << step.conflict.reason;
        bool saw_same_choice_id = false;
        for (const ChoicePoint& alt_cp : step.choice_points) {
          if (alt_cp.choice_id == cp.choice_id) {
            saw_same_choice_id = true;
            EXPECT_EQ(alt_cp.num_alternatives, cp.num_alternatives)
                << label << " " << cp.debug_label << " alt=" << alt;
            EXPECT_TRUE(alt_cp.scope.hard_regs.empty());
          }
        }
        EXPECT_TRUE(saw_same_choice_id)
            << label << " choice_id must stay invariant across alt=" << alt;
        VerifyPreimageLive(alt_pre, post_cfg, profile,
                           absl::StrCat(label, " ", cp.debug_label, " alt=", alt));
      }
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

}  // namespace
}  // namespace rom_nom_nom::lifter
